//! GPU capability probing and render-profile selection (SPEC 7.4).
//!
//! The renderer targets many architectures (Vulkan, DX12, Metal, WebGPU, GL).
//! Rather than special-casing vendor strings, it probes the adapter once into a
//! [`GpuCapabilities`] struct and derives a [`RenderProfile`]; all precision and
//! execution choices flow from the profile, not from the adapter name.
//!
//! Only the *selection logic* is exercised natively here (unit tests below). The
//! precision micro-benchmark that decides native `f64` vs emulated double-float
//! is a stub until the f64 solve kernel lands (deferred in M4) -- see
//! [`run_precision_benchmark`].

/// Adapter capabilities captured at startup. Fields mirror SPEC 7.4; only the
/// ones the current pipeline can act on (or surface in the debug overlay) are
/// probed. Reuses `wgpu` enums directly to avoid a redundant mapping layer.
#[derive(Clone, Debug)]
pub struct GpuCapabilities {
    pub adapter_name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    /// `SHADER_F64` feature present. Detected only; the f64 solve path is
    /// deferred (M4), so this does not yet gate a real kernel.
    pub shader_f64: bool,
    /// `SHADER_F16` feature present (palette LUT / bandwidth headroom).
    pub shader_f16: bool,
    pub timestamp_query: bool,
    /// Compute shaders available. False only on WebGL2 (`Backend::Gl`), which
    /// would need the fragment fallback. The current pipeline is fragment-only,
    /// so this is informational today.
    pub compute: bool,
    pub max_texture_dim: u32,
    pub max_storage_buffer_bytes: u64,
}

impl GpuCapabilities {
    /// Probe a live adapter into a capability record.
    pub fn probe(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        let features = adapter.features();
        let limits = adapter.limits();
        Self {
            adapter_name: info.name.clone(),
            backend: info.backend,
            device_type: info.device_type,
            shader_f64: features.contains(wgpu::Features::SHADER_F64),
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            timestamp_query: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            compute: info.backend != wgpu::Backend::Gl,
            max_texture_dim: limits.max_texture_dimension_2d,
            max_storage_buffer_bytes: limits.max_storage_buffer_binding_size as u64,
        }
    }
}

/// Delta mantissa precision. Range is always carried by floatexp on top (SPEC
/// 3.6); this selects only the mantissa representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionProfile {
    /// Native `f64`. Chosen only when the adapter advertises `SHADER_F64` *and*
    /// the micro-benchmark shows it beats double-float (rare on consumer parts).
    F64,
    /// Two `f32` (~14 digits). Default everywhere: Intel Arc/Xe, Apple Silicon,
    /// consumer NVIDIA/AMD, WebGPU.
    DoubleFloat,
    /// Three `f32` (~21 digits). Reserved for depth-driven promotion when
    /// double-float bands on an `f64`-less adapter; [`RenderProfile::select`]
    /// does not return this yet (no triple-float kernel exists).
    TripleFloat,
}

/// How the per-pixel iteration is dispatched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionProfile {
    /// Compute-capable backend (Vulkan/DX12/Metal/WebGPU). Also the path the
    /// current fragment-shader pipeline runs on -- the distinction only matters
    /// once a compute variant or the WebGL2 fallback exists.
    Compute,
    /// WebGL2: no compute shaders. Would iterate in a fragment shader with
    /// ping-pong state textures. Not yet implemented (M5b).
    FragmentFallback,
}

/// Outcome of the startup precision micro-benchmark (SPEC 7.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchVerdict {
    F64Faster,
    DoubleFloatFaster,
    /// Benchmark did not run (no f64 kernel to time, or `SHADER_F64` absent).
    NotRun,
}

/// The resolved render profile driving precision and dispatch choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderProfile {
    pub precision: PrecisionProfile,
    pub execution: ExecutionProfile,
}

impl RenderProfile {
    /// Derive the profile from capabilities and the benchmark verdict.
    ///
    /// `F64` is selected only when the adapter both advertises `SHADER_F64` and
    /// the benchmark confirms it wins -- never on the feature flag alone, since
    /// consumer GPUs throttle `f64` well below the emulated path (SPEC 15).
    pub fn select(caps: &GpuCapabilities, bench: BenchVerdict) -> Self {
        let precision = match (caps.shader_f64, bench) {
            (true, BenchVerdict::F64Faster) => PrecisionProfile::F64,
            _ => PrecisionProfile::DoubleFloat,
        };
        let execution = if caps.compute {
            ExecutionProfile::Compute
        } else {
            ExecutionProfile::FragmentFallback
        };
        Self {
            precision,
            execution,
        }
    }

    /// Short overlay label, e.g. `"DoubleFloat / Compute"`.
    pub fn label(&self) -> String {
        format!("{:?} / {:?}", self.precision, self.execution)
    }
}

/// Time the f64 solve kernel against the double-float kernel and report which
/// wins (SPEC 7.4). The f64 kernel now exists (`shaders/solve_f64.wgsl`, gated
/// behind `build_solve_pipeline_f64`), but this decision runs at startup with
/// only [`GpuCapabilities`] in hand: it returns [`BenchVerdict::NotRun`] on any
/// adapter that lacks `SHADER_F64` (so [`RenderProfile::select`] picks
/// `DoubleFloat`), which is every adapter available in this environment (Intel
/// Arc iGPU, `SHADER_F64=false`).
///
/// **UNVERIFIED / deferred**: the actual timed df-vs-f64 dispatch needs a live
/// device plus both solve pipelines, and -- crucially -- an f64-capable GPU to
/// run on, none of which exists here. On an `SHADER_F64` adapter the timed
/// comparison would be added post-device (build both pipelines, dispatch a small
/// tile with each, compare elapsed via `TIMESTAMP_QUERY`) and return
/// `F64Faster`/`DoubleFloatFaster`; it cannot be written and validated without
/// that hardware, so it is intentionally left as an honest stub rather than
/// shipping an untestable timing path (see TODO.md "native f64 path").
pub fn run_precision_benchmark(caps: &GpuCapabilities) -> BenchVerdict {
    if !caps.shader_f64 {
        return BenchVerdict::NotRun;
    }
    // f64 adapter present: a real timed benchmark belongs here. Unreachable in
    // this environment; left NotRun so DoubleFloat (the safe default) is chosen
    // until the timed dispatch can be implemented and validated on f64 hardware.
    BenchVerdict::NotRun
}

/// Probe the default high-performance adapter with no surface, for tests and
/// diagnostics. Returns `None` when no adapter is available (headless CI without
/// a GPU). Mirrors the surfaceless adapter setup in [`crate::headless`]. Native
/// only: uses `pollster` to block on the async adapter request.
#[cfg(not(target_arch = "wasm32"))]
pub fn probe_default_adapter() -> Option<GpuCapabilities> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    Some(GpuCapabilities::probe(&adapter))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(shader_f64: bool, compute: bool) -> GpuCapabilities {
        GpuCapabilities {
            adapter_name: "test".to_string(),
            backend: wgpu::Backend::Vulkan,
            device_type: wgpu::DeviceType::IntegratedGpu,
            shader_f64,
            shader_f16: false,
            timestamp_query: false,
            compute,
            max_texture_dim: 8192,
            max_storage_buffer_bytes: 1 << 27,
        }
    }

    #[test]
    fn select_no_f64_feature_is_double_float_for_any_verdict() {
        for v in [
            BenchVerdict::F64Faster,
            BenchVerdict::DoubleFloatFaster,
            BenchVerdict::NotRun,
        ] {
            let p = RenderProfile::select(&caps(false, true), v);
            assert_eq!(p.precision, PrecisionProfile::DoubleFloat);
        }
    }

    #[test]
    fn select_f64_feature_without_passing_benchmark_stays_double_float() {
        let p = RenderProfile::select(&caps(true, true), BenchVerdict::NotRun);
        assert_eq!(p.precision, PrecisionProfile::DoubleFloat);
        let p = RenderProfile::select(&caps(true, true), BenchVerdict::DoubleFloatFaster);
        assert_eq!(p.precision, PrecisionProfile::DoubleFloat);
    }

    #[test]
    fn select_f64_feature_and_winning_benchmark_picks_f64() {
        let p = RenderProfile::select(&caps(true, true), BenchVerdict::F64Faster);
        assert_eq!(p.precision, PrecisionProfile::F64);
    }

    #[test]
    fn select_execution_tracks_compute_capability() {
        let p = RenderProfile::select(&caps(false, true), BenchVerdict::NotRun);
        assert_eq!(p.execution, ExecutionProfile::Compute);
        let p = RenderProfile::select(&caps(false, false), BenchVerdict::NotRun);
        assert_eq!(p.execution, ExecutionProfile::FragmentFallback);
    }

    #[test]
    fn benchmark_is_not_run_without_f64_kernel() {
        assert_eq!(
            run_precision_benchmark(&caps(true, true)),
            BenchVerdict::NotRun
        );
    }

    #[test]
    fn label_is_readable() {
        let p = RenderProfile::select(&caps(false, true), BenchVerdict::NotRun);
        assert_eq!(p.label(), "DoubleFloat / Compute");
    }
}
