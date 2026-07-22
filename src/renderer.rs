//! wgpu render pipeline. Two passes (SPEC 6, 7.2): a **solve** pass iterates the
//! fractal and writes a smooth iteration count (`mu`) to an r32float texture,
//! and a **shade** pass maps `mu` to colour via the palette LUT. Solve runs only
//! when the view geometry changes; shade runs every frame, so palette cycling
//! and edits never re-solve the fractal. The solve shader has two tiers: direct
//! f32 (A) at shallow zoom and delta-against-reference perturbation (B) at depth
//! (SPEC 3.3); tier B iterates its delta in double-float (two f32) for depth.

use std::sync::Arc;

use winit::window::Window;

use crate::caps::{run_precision_benchmark, GpuCapabilities, RenderProfile};
use crate::color::{self, Palette};
use crate::formula::Formula;
use crate::reference::{select_reference, select_tier, ReferenceOrbit, Tier};
use crate::series::SeriesApprox;
use crate::view::{Resolution, ViewState};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Uniforms {
    center: [f32; 2],
    resolution: [f32; 2],
    // `scale` as floatexp (SPEC 3.6): value = (scale_m[0]+scale_m[1]) * 2^scale_exp.
    // The mantissa is a double-float; the i32 exponent gives the range tier B
    // needs so deep-zoom `scale`/`dc` do not underflow f32 past ~1e35.
    scale_m: [f32; 2],
    max_iter: f32,
    bailout2: f32,
    color_offset: f32,
    color_density: f32,
    tier: f32,
    ref_len: f32,
    scale_exp: i32,
    // Fractal power `p = p_re + p_im*i` (SPEC 13.6). Integer power is derived
    // in-shader from `p_re` when `p_im == 0` and `p_re` is a whole number.
    p_re: f32,
    p_im: f32,
    // Distance-estimate shading toggle (M8): 0 = off; !=0 makes the solve pass
    // track the derivative dz/dc and write the DE channel, and the shade pass
    // darken near-boundary pixels. Completes the 64-byte block.
    de_shading: f32,
    // Fractal formula discriminant (FORMULAS.md Tier 1; 0 = power Mandelbrot,
    // the default). Selects the solve kernel; `fpad` keeps the following `vec4`
    // blocks 16-byte aligned (this quartet occupies offsets 64..80).
    formula: u32,
    fpad: [u32; 3],
    // Series approximation (tier C, integer p, SPEC 3.5). The coefficients A/B/C
    // of `d ~= A*dc + B*dc^2 + C*dc^3` are floatexp complex: each mantissa is a
    // double-float packed (re_hi, re_lo, im_hi, im_lo); the i32 exponents live in
    // `sa_exp0`/`sa_exp1`. `sa_exp1[2]` holds `n_skip` (0 = SA off, plain tier B).
    // The `[f32;4]`/`[i32;4]` blocks land on 16-byte offsets (the `_pad` above
    // fills to 64), matching the WGSL `vec4` alignment.
    sa_a_m: [f32; 4],
    sa_b_m: [f32; 4],
    sa_c_m: [f32; 4],
    sa_exp0: [i32; 4],
    sa_exp1: [i32; 4],
    // View centre `C` as a double-float complex (re_hi, re_lo, im_hi, im_lo),
    // ~48-bit mantissa. Only the Magnet perturbation kernel reads this: `C` sits
    // nonlinearly inside its recurrence, so it needs more than the `f32` `center`
    // field carries. Appended as a fresh 16-byte `vec4` block (offset 160), so it
    // does not disturb the `sa_exp1[3]` debug-flag packing or any existing offset.
    center_df: [f32; 4],
    // Reference offset `centre - reference point` as a double-float complex
    // (re_hi, re_lo, im_hi, im_lo), plane units. Tier B adds it into each pixel's
    // `dc` so deltas are measured from the (possibly off-centre) reference point
    // chosen by `reference::select_reference`. Zero for a centre reference.
    // Appended as a fresh 16-byte `vec4` block (offset 176) -> struct is 192 B.
    ref_off_df: [f32; 4],
}

/// Split a complex `f64` coefficient into floatexp GPU form: a packed
/// double-float mantissa `[re_hi, re_lo, im_hi, im_lo]` and the two i32
/// exponents `[re_e, im_e]` (SPEC 3.6). Coefficients grow like `1/dc^k` at depth,
/// so they need the floatexp exponent range rather than raw `f32`.
fn pack_coeff(re: f64, im: f64) -> ([f32; 4], [i32; 2]) {
    let (rm, re_e) = crate::reference::f64_to_floatexp(re);
    let (im_m, im_e) = crate::reference::f64_to_floatexp(im);
    ([rm[0], rm[1], im_m[0], im_m[1]], [re_e, im_e])
}

impl Uniforms {
    /// Build the uniforms for a frame. `tier` selects the solver and `ref_len`
    /// is the reference orbit length (tier B only; 0 for tier A).
    pub(crate) fn build(
        view: &ViewState,
        params: &RenderParams,
        width: u32,
        height: u32,
        tier: Tier,
        ref_len: u32,
        sa: Option<&SeriesApprox>,
        ref_center_off: [f64; 2],
    ) -> Self {
        let c = view.center_f64();
        // Encode `scale` as floatexp: a normalized double-float mantissa plus an
        // i32 exponent. Tier B builds `dc` from this without underflowing f32,
        // so deep-zoom pixel steps keep both their range and their low bits. The
        // CPU scale is already floatexp, so this only splits its mantissa hi/lo.
        let (scale_m, scale_exp) = view.scale.to_floatexp_df();
        // Debug/validation flags packed into the free 4th slot of `sa_exp1`
        // (bit 0 = disable rebasing, bit 1 = report the Pauldelbrot glitch flag).
        // Reusing the pad slot keeps the uniform layout byte-for-byte unchanged.
        let debug_flags = (params.no_rebase as i32) | ((params.glitch_report as i32) << 1);
        // Series-approximation seed (tier C). Absent -> n_skip 0 -> plain tier B.
        let (sa_a_m, sa_b_m, sa_c_m, sa_exp0, sa_exp1) = match sa {
            Some(s) => {
                let (a_m, a_e) = pack_coeff(s.a.0, s.a.1);
                let (b_m, b_e) = pack_coeff(s.b.0, s.b.1);
                let (c_m, c_e) = pack_coeff(s.c.0, s.c.1);
                (
                    a_m,
                    b_m,
                    c_m,
                    [a_e[0], a_e[1], b_e[0], b_e[1]],
                    [c_e[0], c_e[1], s.n_skip as i32, debug_flags],
                )
            }
            None => ([0.0; 4], [0.0; 4], [0.0; 4], [0; 4], [0, 0, 0, debug_flags]),
        };
        Self {
            center: [c.re as f32, c.im as f32],
            resolution: [width as f32, height as f32],
            scale_m,
            max_iter: params.max_iter as f32,
            bailout2: params.bailout * params.bailout,
            color_offset: params.color_offset,
            color_density: params.color_density,
            tier: match tier {
                Tier::Direct => 0.0,
                Tier::Perturb => 1.0,
            },
            ref_len: ref_len as f32,
            scale_exp,
            p_re: params.p_re,
            p_im: params.p_im,
            de_shading: if params.de_shading { 1.0 } else { 0.0 },
            formula: params.formula.id(),
            fpad: [0; 3],
            sa_a_m,
            sa_b_m,
            sa_c_m,
            sa_exp0,
            sa_exp1,
            center_df: {
                // center_df carries the reference point = centre - ref_center_off
                // (Magnet reads it as its parameter C; ref_center_off is 0 for a
                // centre reference, leaving this the view centre as before).
                let rp_re = c.re - ref_center_off[0];
                let rp_im = c.im - ref_center_off[1];
                let cr = crate::reference::split_f64(rp_re);
                let ci = crate::reference::split_f64(rp_im);
                [cr[0], cr[1], ci[0], ci[1]]
            },
            ref_off_df: {
                let rr = crate::reference::split_f64(ref_center_off[0]);
                let ri = crate::reference::split_f64(ref_center_off[1]);
                [rr[0], rr[1], ri[0], ri[1]]
            },
        }
    }
}

/// The geometry-relevant subset of the uniforms. When this is unchanged from the
/// last solve *and* the view has not moved, the `mu` texture is still valid and
/// the solve pass is skipped (colour-only changes -- cycling, density, palette
/// -- do not re-solve). The centre is intentionally excluded: at deep zoom its
/// `f32` form is constant, so view motion is signalled explicitly instead.
#[derive(Clone, Copy, PartialEq)]
struct SolveKey {
    resolution: [f32; 2],
    max_iter: f32,
    bailout2: f32,
    tier: u32,
    // `p` is geometry: changing it re-solves and recomputes the reference orbit.
    p_re: f32,
    p_im: f32,
    // DE shading changes the solve output (the DE channel), so toggling it must
    // force a re-solve even when the geometry is unchanged.
    de_shading: u32,
    // Formula is geometry: changing it re-solves and recomputes the reference orbit.
    formula: u32,
}

impl SolveKey {
    fn from_uniforms(u: &Uniforms) -> Self {
        Self {
            resolution: u.resolution,
            max_iter: u.max_iter,
            bailout2: u.bailout2,
            tier: u.tier as u32,
            p_re: u.p_re,
            p_im: u.p_im,
            de_shading: u.de_shading as u32,
            formula: u.formula,
        }
    }
}

/// Format of the intermediate `mu` target: `.x` = smooth iteration count,
/// `.y` = exterior distance estimate in pixels (M8 DE shading), `.z` = per-pixel
/// Pauldelbrot glitch flag (SPEC 3.4; 0/1, only populated when `glitch_report` is
/// set), `.w` unused. Rgba32Float so the glitch instrumentation rides alongside
/// mu/de in one pass; shade reads only `.x`/`.y`, so colour output is unchanged.
pub(crate) const MU_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// Bind group layout for the solve pass: uniforms plus the reference orbit
/// storage buffer (read by tier B; bound but unused in tier A).
pub(crate) fn solve_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("solve-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// Build the solve bind group (uniforms + the reference orbit `Z_n` and its
/// per-step power `Z_n^p` storage buffers).
pub(crate) fn solve_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    ref_buffer: &wgpu::Buffer,
    ref_pow_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("solve-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: ref_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ref_pow_buffer.as_entire_binding(),
            },
        ],
    })
}

/// Create a reference orbit storage buffer holding `capacity` `vec4<f32>`
/// entries (double-float complex `Z_n`; min 1 so the binding is never
/// zero-sized).
pub(crate) fn create_ref_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reference-orbit"),
        size: (capacity.max(1) * std::mem::size_of::<[f32; 4]>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Bind group layout for the shade pass: uniforms, the `mu` texture (sampled
/// 1:1 via `textureLoad`, so unfilterable), the palette LUT, and its sampler.
pub(crate) fn shade_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shade-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D1,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

/// Build the solve pipeline (renders `mu` into an [`MU_FORMAT`] target).
pub(crate) fn build_solve_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("solve-shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/solve.wgsl").into()),
    });
    build_fullscreen_pipeline(device, layout, &shader, MU_FORMAT, "solve-pipeline")
}

/// Build the **UNVERIFIED** native-`f64` solve pipeline (SPEC 7.4,
/// `RenderProfile::F64`). Only ever called when the adapter advertises
/// `SHADER_F64` and the benchmark selected `F64` -- never on this project's dev
/// GPU (Intel Arc, `SHADER_F64=false`), so `shaders/solve_f64.wgsl` is compiled
/// into the binary but never handed to the GPU here. Untested: no f64 adapter
/// available (see the header of `solve_f64.wgsl`).
pub(crate) fn build_solve_pipeline_f64(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("solve-shader-f64"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/solve_f64.wgsl").into()),
    });
    build_fullscreen_pipeline(device, layout, &shader, MU_FORMAT, "solve-pipeline-f64")
}

/// Build the shade pipeline (renders colour into the surface/target format).
pub(crate) fn build_shade_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shade-shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/shade.wgsl").into()),
    });
    build_fullscreen_pipeline(device, layout, &shader, format, "shade-pipeline")
}

/// Shared full-screen-triangle pipeline builder (`vs_main`/`fs_main`).
fn build_fullscreen_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: "vs_main",
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: "fs_main",
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// Create the intermediate `mu` texture (screen-sized, [`MU_FORMAT`]).
pub(crate) fn create_mu_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mu-texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: MU_FORMAT,
        // COPY_SRC lets the renderer read the glitch channel back for the debug
        // overlay (per-solve glitch count); RENDER_ATTACHMENT + TEXTURE_BINDING
        // are the solve-write / shade-read usages.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Create and populate the palette LUT texture.
pub(crate) fn create_lut(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    palette: &Palette,
) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("palette-lut"),
        size: wgpu::Extent3d {
            width: LUT_SIZE as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D1,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    upload_palette(queue, &texture, palette);
    texture
}

/// Filtering sampler for the LUT.
pub(crate) fn lut_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("lut-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// Build the shade bind group (uniforms + mu view + lut view + sampler).
pub(crate) fn shade_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    mu_view: &wgpu::TextureView,
    lut_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shade-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(mu_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Tunables that live outside the geometric view.
#[derive(Clone, Copy)]
pub struct RenderParams {
    pub max_iter: u32,
    pub bailout: f32,
    pub color_offset: f32,
    pub color_density: f32,
    /// Fractal power `p = p_re + p_im*i` for `z -> z^p + c` (SPEC 1). Default
    /// `2 + 0i` (Mandelbrot); `p_im == 0` with a whole `p_re >= 2` selects the
    /// integer fast path (multibrot).
    pub p_re: f32,
    pub p_im: f32,
    /// Fractal formula (FORMULAS.md Tier 1). Default [`Formula::PowerMandelbrot`]
    /// (`z -> z^p + c`); the abs-fold variants ignore `p` (they are quadratic).
    pub formula: Formula,
    /// Distance-estimate boundary shading (M8). Off by default so the plain
    /// smooth-count image and all golden/oracle comparisons are unaffected; the
    /// snapshot bin and the interactive app turn it on.
    pub de_shading: bool,
    /// Debug/validation: disable Zhuoran rebasing in the tier-B kernels. Off by
    /// default. Used only to *provoke* Pauldelbrot glitches so the glitch counter
    /// can be shown to rise (rebasing normally keeps it ~0). Not a user control.
    pub no_rebase: bool,
    /// Debug/validation: make the tier-B solve write the per-pixel Pauldelbrot
    /// glitch flag into the mu target's `.z` channel (SPEC 3.4). Off by default;
    /// the display/DE/oracle paths never set it, so their output is unchanged.
    pub glitch_report: bool,
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            max_iter: 512,
            bailout: 256.0,
            color_offset: 0.0,
            color_density: 0.03,
            p_re: 2.0,
            p_im: 0.0,
            formula: Formula::PowerMandelbrot,
            de_shading: false,
            no_rebase: false,
            glitch_report: false,
        }
    }
}

const LUT_SIZE: usize = 2048;

/// Adapter backends to consider, per target. Native prefers the OS-native
/// backend (Vulkan/DX12/Metal); the browser uses WebGPU. WebGL2 (`GL`) is the
/// deferred M5b fragment fallback and is intentionally excluded here so a
/// missing-WebGPU browser fails loudly rather than silently degrading.
fn preferred_backends() -> wgpu::Backends {
    #[cfg(target_arch = "wasm32")]
    {
        wgpu::Backends::BROWSER_WEBGPU
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        wgpu::Backends::PRIMARY
    }
}

pub struct Renderer {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    pub window: Arc<Window>,
    pub caps: GpuCapabilities,
    pub profile: RenderProfile,

    solve_pipeline: wgpu::RenderPipeline,
    solve_bgl: wgpu::BindGroupLayout,
    solve_bind_group: wgpu::BindGroup,
    shade_pipeline: wgpu::RenderPipeline,
    shade_bgl: wgpu::BindGroupLayout,
    shade_bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    /// Reference orbit for tier B (perturbation); `ref_capacity` entries.
    ref_buffer: wgpu::Buffer,
    /// Per-step power `Z_n^p` (complex/fractional tier B); same capacity.
    ref_pow_buffer: wgpu::Buffer,
    ref_capacity: usize,
    /// Length of the reference orbit used by the last solve (0 in tier A). For
    /// the debug overlay.
    ref_len: u32,
    mu_texture: wgpu::Texture,
    lut_texture: wgpu::Texture,
    lut_sampler: wgpu::Sampler,
    /// Geometry of the last solve; `None` forces a re-solve next frame.
    solved_key: Option<SolveKey>,
    egui_renderer: egui_wgpu::Renderer,
}

impl Renderer {
    /// Native entry point. Blocks on the async init; the browser entry awaits
    /// [`Renderer::new_async`] directly instead (no blocking executor on web).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(window: Arc<Window>) -> Self {
        pollster::block_on(Self::new_async(window))
    }

    /// Async init core. All `wgpu` awaits live here so a WASM caller can drive
    /// initialization without a blocking executor (the browser has none).
    pub async fn new_async(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: preferred_backends(),
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).expect("surface");
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("no suitable GPU adapter");

        let gpu_caps = GpuCapabilities::probe(&adapter);
        let profile = RenderProfile::select(&gpu_caps, run_precision_benchmark(&gpu_caps));
        log::info!(
            "adapter: {} ({:?}) backend={:?} SHADER_F64={} profile={}",
            gpu_caps.adapter_name,
            gpu_caps.device_type,
            gpu_caps.backend,
            gpu_caps.shader_f64,
            profile.label()
        );

        // Request SHADER_F64 only when the adapter advertises it (SPEC 7.4). On
        // adapters without it (the Intel Arc iGPU here) this is empty -- exactly
        // the verified double-float path, unchanged. The f64 solve pipeline is
        // only built when the profile actually resolves to F64 (see below).
        let mut required_features = wgpu::Features::empty();
        if gpu_caps.shader_f64 {
            required_features |= wgpu::Features::SHADER_F64;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("device"),
                    required_features,
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .expect("device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // --- palette LUT (sRGB-encoded 1D texture, hardware-decoded to linear) ---
        let lut_texture = create_lut(&device, &queue, &Palette::default_cyclic());
        let lut_view = lut_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let lut_sampler = lut_sampler(&device);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mu_texture = create_mu_texture(&device, config.width, config.height);
        let mu_view = mu_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let ref_capacity = RenderParams::default().max_iter as usize;
        let ref_buffer = create_ref_buffer(&device, ref_capacity);
        let ref_pow_buffer = create_ref_buffer(&device, ref_capacity);

        let solve_bgl = solve_bind_group_layout(&device);
        let solve_bind_group = solve_bind_group(
            &device,
            &solve_bgl,
            &uniform_buffer,
            &ref_buffer,
            &ref_pow_buffer,
        );
        // Profile-driven kernel selection (SPEC 7.4): F64 picks the native-f64
        // pipeline, everything else the emulated double-float/floatexp path. On
        // this GPU the profile is DoubleFloat, so the verified df pipeline is
        // used exactly as before; the F64 branch is UNVERIFIED (no f64 adapter).
        let solve_pipeline = match profile.precision {
            crate::caps::PrecisionProfile::F64 => build_solve_pipeline_f64(&device, &solve_bgl),
            _ => build_solve_pipeline(&device, &solve_bgl),
        };

        let shade_bgl = shade_bind_group_layout(&device);
        let shade_bind_group = shade_bind_group(
            &device,
            &shade_bgl,
            &uniform_buffer,
            &mu_view,
            &lut_view,
            &lut_sampler,
        );
        let shade_pipeline = build_shade_pipeline(&device, &shade_bgl, format);

        // egui overlay renders into the same sRGB surface after the shade pass.
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        Self {
            surface,
            device,
            queue,
            config,
            window,
            caps: gpu_caps,
            profile,
            solve_pipeline,
            solve_bgl,
            solve_bind_group,
            shade_pipeline,
            shade_bgl,
            shade_bind_group,
            uniform_buffer,
            ref_buffer,
            ref_pow_buffer,
            ref_capacity,
            ref_len: 0,
            mu_texture,
            lut_texture,
            lut_sampler,
            solved_key: None,
            egui_renderer,
        }
    }

    /// Re-bake and upload a palette into the existing LUT texture. The shade
    /// bind group keeps its LUT view (same texture), so no rebuild is needed.
    /// Colour-only change: the mu texture stays valid and solve is not re-run.
    pub fn set_palette(&self, palette: &Palette) {
        upload_palette(&self.queue, &self.lut_texture, palette);
    }

    /// Length of the reference orbit used by the last tier-B solve (0 in tier A).
    pub fn reference_len(&self) -> u32 {
        self.ref_len
    }

    /// Count the Pauldelbrot-glitched pixels in the last solve (SPEC 3.4), for
    /// the debug overlay. Reads the `.z` glitch channel of the persistent `mu`
    /// texture (populated when the caller renders with `glitch_report`). Zhuoran
    /// rebasing keeps this ~0; a non-zero count flags a mis-referenced region.
    /// Native only (blocking map); it stalls briefly, so call it on solves only.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_glitch_count(&self) -> u32 {
        let (w, h) = (self.config.width, self.config.height);
        let bpp = std::mem::size_of::<[f32; 4]>() as u32;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = (w * bpp).div_ceil(align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("glitch-readback"),
            size: (padded_bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("glitch-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.mu_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &readback,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().expect("map channel").expect("map failed");
        let mapped = slice.get_mapped_range();
        let mut count = 0u32;
        for row in 0..h {
            let start = (row * padded_bpr) as usize;
            let px: &[[f32; 4]] = bytemuck::cast_slice(&mapped[start..start + (w * bpp) as usize]);
            count += px.iter().filter(|p| p[2] > 0.5).count() as u32;
        }
        drop(mapped);
        readback.unmap();
        count
    }

    pub fn resolution(&self) -> Resolution {
        Resolution {
            w: self.config.width as f32,
            h: self.config.height as f32,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            // The mu texture is screen-sized: recreate it and the shade bind
            // group that views it, and force a re-solve.
            self.mu_texture = create_mu_texture(&self.device, width, height);
            let mu_view = self
                .mu_texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let lut_view = self
                .lut_texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.shade_bind_group = shade_bind_group(
                &self.device,
                &self.shade_bgl,
                &self.uniform_buffer,
                &mu_view,
                &lut_view,
                &self.lut_sampler,
            );
            self.solved_key = None;
        }
    }

    /// Upload a reference orbit (`Z_n` and its per-step power `Z_n^p`) to the
    /// storage buffers, growing (and rebinding) them if the orbit is longer than
    /// the current capacity. Each entry is a double-float complex packed as
    /// `[re_hi, re_lo, im_hi, im_lo]`; the two slices have equal length.
    fn upload_reference(&mut self, quads: &[[f32; 4]], pow_quads: &[[f32; 4]]) {
        if quads.len() > self.ref_capacity {
            self.ref_capacity = quads.len();
            self.ref_buffer = create_ref_buffer(&self.device, self.ref_capacity);
            self.ref_pow_buffer = create_ref_buffer(&self.device, self.ref_capacity);
            self.solve_bind_group = solve_bind_group(
                &self.device,
                &self.solve_bgl,
                &self.uniform_buffer,
                &self.ref_buffer,
                &self.ref_pow_buffer,
            );
        }
        self.queue
            .write_buffer(&self.ref_buffer, 0, bytemuck::cast_slice(quads));
        self.queue
            .write_buffer(&self.ref_pow_buffer, 0, bytemuck::cast_slice(pow_quads));
    }

    /// Render one frame: solve (only if the view moved or a solve parameter
    /// changed) then shade, then the egui overlay described by `egui_output`.
    /// `view_changed` is set by the caller on any pan/zoom, so a re-solve fires
    /// even at deep zoom where the `f32` centre no longer distinguishes frames.
    pub fn render(
        &mut self,
        view: &ViewState,
        params: &RenderParams,
        view_changed: bool,
        egui_ctx: &egui::Context,
        egui_output: egui::FullOutput,
    ) {
        // Formula/power-aware tier pick (reference::select_tier): maps without a
        // tier-B kernel (Tier 4 SinZ/ExpZ) stay on tier A; the power map with a
        // non-integer p switches to tier B early because its f32 direct kernel
        // (cpow_c) is fuzzy; integer p and the other families follow zoom depth.
        let tier = select_tier(
            params.formula,
            view.zoom_log10(),
            f64::from(params.p_re),
            f64::from(params.p_im),
        );
        let probe = Uniforms::build(
            view,
            params,
            self.config.width,
            self.config.height,
            tier,
            0,
            None,
            [0.0, 0.0],
        );
        let key = SolveKey::from_uniforms(&probe);
        let need_solve = view_changed || self.solved_key != Some(key);

        // Tier B needs a reference orbit for this centre; recompute+upload it
        // only when we are actually going to solve.
        let uniforms = if need_solve && tier == Tier::Perturb {
            // Reference-point selection: anchor the reference on a long-bounded
            // point within the view (not necessarily the centre) so boundary
            // views do not fuzz (reference::select_reference).
            let ref_choice = select_reference(
                &view.center,
                view.scale.to_f64(),
                self.config.width,
                self.config.height,
                params.max_iter as usize,
                (params.bailout * params.bailout) as f64,
                params.p_re as f64,
                params.p_im as f64,
                params.formula,
            );
            let orbit = ReferenceOrbit::compute(
                &ref_choice.point,
                params.max_iter as usize,
                params.p_re as f64,
                params.p_im as f64,
                params.formula,
            );
            self.upload_reference(
                &orbit.as_df_quads(),
                &orbit.second_buffer_quads(params.formula),
            );
            self.ref_len = orbit.len() as u32;
            // Series approximation (tier C, integer p): skip the near-uniform
            // early iterations by seeding each pixel's delta from the series.
            // Declines for the abs-fold formulas (non-holomorphic).
            let sa = SeriesApprox::for_view(
                &orbit,
                params.p_re as f64,
                params.p_im as f64,
                view.scale.to_f64(),
                self.config.width,
                self.config.height,
                params.formula,
                ref_choice.center_off_re,
                ref_choice.center_off_im,
            );
            Uniforms::build(
                view,
                params,
                self.config.width,
                self.config.height,
                tier,
                self.ref_len,
                sa.as_ref(),
                [ref_choice.center_off_re, ref_choice.center_off_im],
            )
        } else {
            if tier == Tier::Direct {
                self.ref_len = 0;
            }
            probe
        };
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(e) => {
                log::error!("surface error: {e:?}");
                return;
            }
        };
        let view_tex = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });

        // --- solve pass (writes mu; only when geometry changed) ---
        // Split into horizontal bands, each its own submit with a device.poll
        // between, so no single submit exceeds the GPU watchdog (TDR) budget.
        // A full-screen tier-B (perturbation) solve -- especially the heavy
        // complex/fractional-power kernel -- can run far past the ~2s Windows TDR
        // limit in one dispatch and lose the device (M8 TDR chunking did this for
        // the headless path only). Bands write disjoint pixels via the scissor
        // rect (band 0 clears the whole target, the rest load it), so the result
        // is bit-identical to a single dispatch. The band count is adaptive in
        // width*height*max_iter so per-submit cost stays bounded at any
        // resolution/depth; only geometry-change frames pay it (cycling skips
        // the solve entirely).
        if need_solve {
            // Worst-case pixel-iterations per submit before splitting. Tuned well
            // under the TDR budget for the expensive complex tier-B kernel.
            const SOLVE_BAND_BUDGET: u64 = 50_000_000;
            let mu_view = self
                .mu_texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let h = self.config.height.max(1);
            let work = u64::from(self.config.width)
                * u64::from(self.config.height)
                * u64::from(params.max_iter.max(1));
            let bands = ((work / SOLVE_BAND_BUDGET).max(1) as u32).min(h);
            for band in 0..bands {
                let y0 = band * h / bands;
                let y1 = (band + 1) * h / bands;
                let load = if band == 0 {
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut enc =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("solve-band-enc"),
                        });
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("solve-band"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &mu_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&self.solve_pipeline);
                    pass.set_bind_group(0, &self.solve_bind_group, &[]);
                    pass.set_scissor_rect(0, y0, self.config.width, y1 - y0);
                    pass.draw(0..3, 0..1);
                }
                self.queue.submit(Some(enc.finish()));
                self.device.poll(wgpu::Maintain::Wait);
            }
            self.solved_key = Some(key);
        }

        // --- shade pass (mu -> colour; every frame for free cycling) ---
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shade-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view_tex,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.shade_pipeline);
            pass.set_bind_group(0, &self.shade_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // --- egui overlay pass (loads, drawing on top of the shaded fractal) ---
        let ppp = egui_output.pixels_per_point;
        let tris = egui_ctx.tessellate(egui_output.shapes, ppp);
        for (id, delta) in &egui_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: ppp,
        };
        let user_bufs = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &tris,
            &screen,
        );
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view_tex,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, &tris, &screen);
        }
        for id in &egui_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(
            user_bufs
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        frame.present();
    }
}

/// Bake a palette and upload it to the LUT texture as sRGB bytes.
fn upload_palette(queue: &wgpu::Queue, texture: &wgpu::Texture, palette: &Palette) {
    let linear = palette.bake_lut(LUT_SIZE);
    let mut bytes = Vec::with_capacity(LUT_SIZE * 4);
    for px in &linear {
        let srgb = color::linear_to_srgb([px[0], px[1], px[2]]);
        bytes.push((srgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push((srgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push((srgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        bytes.push(255);
    }
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4 * LUT_SIZE as u32),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: LUT_SIZE as u32,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}
