# Fractal Generator — Technical Specification

> Status: draft v1. Target: a GPU-accelerated, deep-zoom fractal explorer for
> `z -> z^p + c` (`p in C`), running native and in the browser from one Rust
> codebase.

---

## 1. Goals

- Render the Mandelbrot family `z -> z^p + c` where `p = a + bi` is an arbitrary
  complex number. `p = 2` is the primary, fastest case.
- **Extreme zoom**: effectively unlimited for integer powers (perturbation +
  series approximation), and to ~1e300 for arbitrary complex powers
  (perturbation).
- **Interactive**: mouse-driven zoom-to-cursor, pan, and box-select at
  real-time frame rates for shallow zoom and interactive (sub-second progressive)
  frames at depth.
- **Real-time colour**: palette cycling and palette editing that never trigger a
  recompute of the fractal.
- **Two targets from one codebase**: native desktop (wgpu on Vulkan/DX12/Metal)
  and browser (WebGPU / WASM).

## 1a. Reference host profile (dev/target machine)

Measured on the primary dev machine; drives default path selection.

- **GPU: Intel Arc / Xe-LPG (integrated)** in a Core Ultra 7 165H, ~8 Xe-cores,
  2 GB shared VRAM.
- **CPU: Core Ultra 7 165H, 16 cores / 22 threads** — ample for the MPFR/MPC
  reference orbit and SA coefficient work.
- **68 GB RAM, 1920x1200 display.**

This host is simply **one instance** of the capability-driven profile system in
7.4 — it is not special-cased. It resolves to `RenderProfile { Compute,
DoubleFloat }`: Intel client GPUs do not expose usable native FP64
(`shaderFloat64` absent/punitive), so the **f32 + double-float + floatexp** path
is selected here, exactly as it is for WebGPU, Apple Silicon, and consumer
NVIDIA/AMD. The native-`f64` profile (7.4) lights up only on adapters that both
advertise `SHADER_F64` and win the startup micro-benchmark. Because this common
profile is also the browser profile, building it first (see milestones)
front-loads the widest portability. Consequences for this host:

- Build and validate the emulated (f32/double-float) delta path **first** — it
  runs identically on this iGPU and on WebGPU. The `f64` path is deferred and
  feature-gated.
- Double-float carries no relative penalty here (no fast `f64` to lose to).
- Modest FP32 throughput + shared memory: keep working resolution and workgroups
  moderate; progressive/centre-out rendering (9.6) is load-bearing, not polish.
- Lean on the 16-core CPU for the reference orbit and SA; it will not be the
  bottleneck relative to the iGPU.
- Still feature-detect `SHADER_F64` at startup and enable the f64 path if any
  adapter offers it — just never assume it.

## 2. Non-goals (v1)

- 3D fractals, Julia-set morphing UI, animation/keyframe export (keep hooks open,
  don't build).
- Distributed/network rendering.
- Arbitrary formula editor. The kernel is fixed to `z^p + c`.

---

## 3. Mathematical foundation

### 3.1 Iteration and escape

For each pixel we map screen -> complex plane to get `c`, then iterate
`z_{n+1} = z_n^p + c` from `z_0 = 0`. Escape when `|z_n| > R` (bailout radius,
default `R = 2^8` for smooth shading headroom). The set membership is "did not
escape within `max_iter`".

### 3.2 Smooth (continuous) iteration count

Banding is removed with the normalized escape rate. For general power `p`:

```
mu = n - log_|p|( log|z_n| / log R )
   = n - ln( ln|z_n| / ln R ) / ln|p|
```

For `p = 2` this reduces to the familiar `mu = n + 1 - log2(log|z_n|)`. `mu` is a
smooth real value; **it is the only thing the compute stage produces per pixel.**
All colour is a function of `mu` computed later (see 6).

### 3.3 Perturbation (the deep-zoom core)

Direct evaluation fails past ~1e13 because adjacent pixels differ by less than a
`double` ulp. Perturbation computes **one** high-precision reference orbit `Z_n`
at the view centre, then treats every pixel as a small delta `d_n = z_n - Z_n`
iterated in low precision.

General complex-power delta recurrence (derived; no truncation required):

```
d_{n+1} = (Z_n + d_n)^p - Z_n^p + dc
        = Z_n^p * [ (1 + d_n/Z_n)^p - 1 ] + dc

Let u_n = d_n / Z_n:
d_{n+1} = Z_n^p * expm1( p * log1p(u_n) ) + dc
```

Key properties exploited by the implementation:

- **`Z_n^p = Z_{n+1} - C`** is already a stored reference value -> the per-pixel
  step needs no high-precision `pow`.
- **`p = 2` fast path**: `d_{n+1} = 2*Z_n*d_n + d_n^2 + dc` (no `log1p`/`expm1`).
- Small integer `p`: expand via binomial (finite, cheap).
- Arbitrary complex `p`: use the `expm1`/`log1p` closed form with the
  cancellation-stable complex primitives in 3.6.
- **Branch safety**: `log1p(u)` is only evaluated for `|u| < 1` (guaranteed by
  rebasing, 3.4), so `1 + u` stays in the right half-plane and the principal
  branch never crosses a cut. All branch-cut handling lives in the high-precision
  reference orbit.

Derivative recurrence (for distance estimation / interior checks, optional):

```
dz_{n+1} = p * Z_n^{p-1} * dz_n + 1
```

### 3.4 Glitches and rebasing (Zhuoran)

When `|Z_n + d_n|` approaches 0 the low-precision `d_n` loses all significance
(Pauldelbrot criterion: glitch when `|Z_n + d_n| < tol * |Z_n|`). The modern,
robust fix is **rebasing** rather than spawning secondary references:

```
if |Z_m + d_n| < |d_n|:      # perturbed point closer to origin than to reference
    d_n <- Z_m + d_n         # promote full value to the delta
    m   <- 0                 # rewind reference index to start
```

Rebasing keeps `|u_n| < 1`, which is exactly what makes the `log1p`/`expm1` form
valid, so it is mandatory, not optional. `m` (per-pixel reference index) must be
tracked per pixel.

### 3.5 Series approximation (integer powers only)

To skip the first thousands of near-identical delta iterations, approximate
`d_n ~= A_n*dc + B_n*dc^2 + C_n*dc^3` with coefficients `A,B,C` derived once from
the reference. Advance all pixels to iteration `k` in one step, validated against
a probe pixel at the corner. **Integer-power only**; arbitrary complex `p` skips
SA and relies on plain perturbation (still reaches ~1e300). SA is a tier-C
optimization, gated behind `p in Z`.

### 3.6 Extended-range and cancellation-stable primitives

Two numerical problems, two solutions:

1. **`dc` underflows `f64` past ~1e300.** Represent deltas (`d`, `dc`, and the
   pixel step) as **floatexp**: `{ mantissa: f32|f64, exp: i32 }` with custom
   `mul`/`add`/`normalize`. This decouples zoom depth from the float exponent
   range and is what enables unlimited zoom. Iteration count still limits
   arbitrary-`p` runs; range does not.

2. **Complex `log1p`/`expm1` cancellation** for small `u`:
   - `expm1(x+iy)`: real `= expm1(x)*cos(y) - 2*sin^2(y/2)`,
     imag `= (expm1(x)+1)*sin(y)`.
   - `log1p(w)` via stable magnitude/argument handling for `|w| << 1`.
   These are implemented once in WGSL and reused.

---

## 4. Numeric tiers (auto-selected by zoom)

| Tier | Depth | Method | Powers |
|------|-------|--------|--------|
| A | <= ~1e13 (f64) / ~1e5 (f32) | direct per-pixel iteration | all |
| B | <= ~1e300 | perturbation + rebasing + floatexp | all |
| C | unlimited | tier B + series approximation | integer only |

Tier is chosen from the current zoom and `p`. A hysteresis band avoids flapping
at the boundary. The active tier is surfaced in the UI (debug overlay).

---

## 5. Precision backend abstraction

The reference orbit is CPU-side and needs high-precision **complex** arithmetic
(`Z_{n+1} = Z_n^p + C`, using `exp(p*log Z)` for non-integer `p`). Because
`rug`/GMP does not target WASM cleanly, define a trait and two impls:

```
trait RefComplex: Clone {
    fn from_parts(re: &Decimal, im: &Decimal, prec_bits: u32) -> Self;
    fn add(&self, o: &Self) -> Self;
    fn mul(&self, o: &Self) -> Self;
    fn powc(&self, p: &Self) -> Self;     // exp(p * log(self)); integer fast path
    fn abs2(&self) -> HighFloat;          // for bailout test
    fn to_f64_parts(&self) -> (f64, f64); // downcast for GPU upload
}
```

- **Native**: `rug::Complex` (MPC on MPFR/GMP). Precision in bits scales with
  zoom depth (`prec_bits ~= 64 + log2(zoom) + guard`).
- **Web (WASM)**: pure-Rust big float (`astro-float` or `dashu-float`) wrapped
  into a re/im complex; `powc` built from big-float `exp`/`log`/`atan2`.

Reference `Z_n` values are bounded (`|Z_n| <= R`), so they downcast to the GPU as
`f64` (native) or double-float / `f32` pairs (web) without range issues; only
their *precision* mattered, and that was consumed producing a correct orbit.

---

## 6. Colour system (decoupled from compute)

**Architectural rule: the compute stage writes a `mu` buffer (`f32` per pixel);
colour is a separate GPU pass over that buffer.** Consequences: palette editing
and colour cycling run at display refresh with zero recompute, even at 1e300.

- **Palette model**: ordered control points `{ pos: f32 in [0,1], color: OKLab }`
  plus `cyclic: bool`. Baked to a 1D LUT texture (default 2048 entries) on edit.
- **Interpolation**: in **OKLab** (or linear-RGB), never sRGB, to avoid muddy
  midtones. Cubic (Catmull-Rom) between control points, optional.
- **Mapping**: `color = LUT[ frac( mu * density + offset ) ]` where `density`
  controls stripe frequency and `offset` is animated for cycling.
- **Cycling**: `offset += cycle_speed * dt` in the colour pass. Direction and
  speed are UI controls. Cycling is pure LUT-offset; no buffer rewrite.
- **Interior colour**: separate solid/gradient for non-escaping pixels
  (`mu == max_iter`).
- **Palette I/O**: JSON `{ name, cyclic, stops: [{pos, r, g, b}], density }`.
  Ships with a few defaults; user palettes saved to disk (native) / IndexedDB
  (web).

Grounding for the perceptual side: use the `dataviz` skill's palette guidance
(OKLab interpolation, contrast) when authoring default palettes.

---

## 7. Architecture

### 7.1 Crate / module layout

```
fractal-gen/
  crates/
    fractal-core/     # tier logic, view state, math params (no GPU, no UI)
    fractal-ref/      # reference-orbit engine + RefComplex backends (native/web)
    fractal-gpu/      # wgpu device, buffers, pipelines, WGSL shaders
    fractal-color/    # palette model, OKLab, LUT baking
    fractal-app/      # winit + egui shell, input handling, orchestration
  shaders/            # *.wgsl (perturb, direct, colour)
```

`fractal-app` compiles to a native binary and to WASM (`wasm-bindgen`,
canvas surface). `fractal-ref` selects backend by target via cfg.

### 7.2 Frame pipeline

```
[input: zoom/pan/param change]
        |
        v
1. Reference orbit  (CPU, MPFR/MPC)      -> Z_n[], Z_n^p[], derivative[]  (only when centre/p/depth changes)
        |
        v
2. (integer p) Series approx coeffs      -> A,B,C ; skip-to iteration k
        |
        v
3. GPU compute (perturb or direct)       -> mu buffer (f32) + glitch buffer
        |  progressive: coarse -> fine tiles, centre-out
        v
4. Glitch resolve pass (rebasing on GPU) -> corrected mu
        |
        v
5. GPU colour pass (mu -> RGBA via LUT)  -> framebuffer     (runs every frame for cycling)
        |
        v
6. egui overlay (controls, palette editor, debug)
```

Steps 1-4 run only when geometry/params change. Step 5 runs every frame
(cycling). Panning without crossing the reference-recompute threshold reuses the
reference orbit; only the `dc` grid shifts.

### 7.3 GPU buffers

- `reference`: storage buffer of `Z_n` (+ `Z_n^p`) as `vec2` mantissa pairs, length
  `= ref_iter_count`. Uploaded on recompute.
- `mu`: storage texture / buffer, `r32float`, screen-sized.
- `glitch`: `r32uint` flags + per-pixel reference index `m`.
- `palette_lut`: `rgba16float` 1D texture, re-baked on palette edit.
- `uniforms`: view transform, `dc` origin (floatexp), `p`, `R`, `max_iter`,
  tier flags, colour params (`density`, `offset`, cycle state).

### 7.4 GPU portability: capability probing and profiles

The renderer targets many architectures via wgpu backends (Vulkan, DX12, Metal,
WebGPU, and GL/WebGL2). It does **not** hard-code any vendor. At startup it probes
the adapter into a `GpuCapabilities` struct and derives a `RenderProfile`; all
shader/pipeline choices flow from the profile, not from vendor strings.

```
struct GpuCapabilities {
    backend: Backend,              // Vulkan | Dx12 | Metal | BrowserWebGpu | Gl
    compute: bool,                 // false only on WebGL2 -> fragment fallback
    shader_f64: bool,              // SHADER_F64 feature present AND non-punitive
    f16: bool,                     // SHADER_F16 (palette LUT / bandwidth)
    subgroups: bool,               // wave/subgroup ops (reductions, periodicity)
    timestamp_query: bool,         // adaptive-iteration frame budgeting
    unified_memory: bool,          // Apple / iGPU -> avoid staging copies
    max_workgroup_invocations: u32,
    max_storage_buffer_bytes: u64,
    max_texture_dim: u32,
}
```

**Precision profile** (independent of vendor; picked by `shader_f64` + a
one-time micro-benchmark, since native `f64` is often *slower* than emulation on
consumer parts):

| Profile | Mantissa | Range | When |
|---------|----------|-------|------|
| `F64` | native `f64` | floatexp(`f64`) | `shader_f64` present *and* benchmark shows it beats double-float (e.g. datacenter GPUs) |
| `DoubleFloat` | two `f32` (~14 digits) | floatexp(`f32`) | default everywhere else: Intel Arc/Xe, Apple Silicon, consumer NVIDIA/AMD, WebGPU |
| `TripleFloat` | three `f32` (~21 digits) | floatexp(`f32`) | extreme depth on `f64`-less adapters when double-float bands |

**Execution profile**:

- `Compute`: Vulkan/DX12/Metal/WebGPU. Perturbation runs in a compute shader
  writing the `mu` storage buffer/texture. Primary path.
- `FragmentFallback`: **WebGL2 has no compute shaders.** The iteration runs in a
  fragment shader rendering a full-screen quad into an `r32float` render target
  (`EXT_color_buffer_float`); ping-pong textures carry per-pixel state
  (`d`, `mu`, `m`) across passes. Feature-reduced (no subgroup periodicity), but
  keeps the app alive on old/locked-down browsers.

**Shader authoring**: one WGSL source per stage with a small `Real`/`Cplx`
abstraction (`real_mul`, `cplx_mul`, `fe_add`, ...) whose bodies are swapped per
precision profile via `naga-oil` includes / preprocessor variants. The
perturbation *algorithm* is written once; only the number type changes. The
fragment fallback is a separate GLSL/WGSL-to-GL variant of the same algorithm.

### 7.5 Robustness across architectures

- **TDR / watchdog timeouts.** Long single dispatches trigger GPU reset (~2 s on
  Windows, similar on browsers). Iterations are **chunked across dispatches**
  with a bounded per-dispatch iteration budget; state persists in buffers between
  chunks. This is required on weak GPUs and mobile, harmless on strong ones.
- **Memory model.** `unified_memory` adapters (Apple Silicon, iGPUs) map buffers
  directly and skip staging copies; discrete adapters use staged uploads for the
  reference orbit. Chosen by capability, not vendor.
- **Precision degradation is graceful.** If depth exceeds the active precision
  profile's limit, auto-promote `DoubleFloat -> TripleFloat`, and surface the
  effective max zoom for the current adapter in the debug overlay rather than
  rendering garbage.
- **No compute + no float-render-target** (ancient WebGL): refuse with a clear
  message; do not attempt integer-encoded fallbacks.

---

## 8. Interaction / UX

- **Mouse wheel**: zoom toward cursor. New centre = complex point under cursor;
  zoom factor per notch configurable (default 1.25x, Shift = faster). Triggers
  reference recompute when the shift exceeds the reuse threshold.
- **Left drag**: pan (shift `dc` origin; reuse reference until threshold).
- **Right-drag / box-select**: zoom to rectangle.
- **Keyboard**: `+/-` zoom, arrows pan, `[`/`]` cycle-speed, `space`
  pause-cycle, `r` reset view, `s` save palette, screenshot key.
- **Progressive feedback**: render a coarse (e.g. 1/8) pass immediately, refine
  to full res; centre-out tile order so the cursor region sharpens first.
- **Debug overlay**: current tier, zoom (as `10^k`), ref iteration count, MPFR
  precision bits, glitched-pixel count, frame timing.

---

## 9. Performance strategies (menu; not all needed for v1)

Ordered roughly by impact:

1. **GPU perturbation** (the core): all per-pixel work parallel on the GPU;
   reference orbit is the only serial cost.
2. **floatexp + reference reuse**: unlock depth without recompute on pan.
3. **Series approximation** (integer `p`): skip thousands of early iterations.
4. **Cardioid + period-2 bulb rejection**: analytically exclude the two largest
   interior regions before iterating (`p = 2`).
5. **Periodicity / interior detection** (Fractint-style): detect cycling points
   to stop early instead of iterating to `max_iter`.
6. **Progressive + tiled, centre-out**: perceived latency; abandon in-flight
   tiles on new input.
7. **Workgroup tuning**: 8x8 or 16x16 tiles; coalesce reference buffer reads;
   keep `Z_n` in shared memory per workgroup when it fits.
8. **Colour/compute split**: cycling never recomputes (already in the design).
9. **Adaptive `max_iter`**: scale with zoom depth; cap by frame budget with
   progressive continuation across frames.
10. **f64-when-free**: use native `f64` path to avoid double-float overhead when
    the adapter supports it.

---

## 10. Precision / depth budget (reference)

| Zoom | `dc` magnitude | Delta repr | MPFR bits (ref) | Notes |
|------|----------------|------------|-----------------|-------|
| 1e0 | ~1e0 | f64/f32 direct | 64 | tier A |
| 1e13 | ~1e-13 | f64 direct (native) | 64 | f64 limit |
| 1e30 | ~1e-30 | double-float / f64 | ~128 | tier B |
| 1e300 | ~1e-300 | **floatexp** | ~1100 | f64 exponent limit crossed |
| 1e1000 | ~1e-1000 | floatexp | ~3400 | integer `p` + SA only |

`prec_bits ~= ceil(log2(zoom)) + 64` guard.

---

## 11. Application state

```
ViewState { center: HighComplex, zoom_log10: f64, p: (f64,f64), max_iter: u32, R: f64 }
RenderState { tier: Tier, ref_orbit: Arc<RefOrbit>, sa_coeffs: Option<SaCoeffs> }
ColorState { palette: Palette, density: f32, offset: f32, cycle_speed: f32, interior: Color }
```

`center` and `p` in high precision; everything else plain. Reference recompute is
keyed on `(center, p, zoom bucket)`; colour changes never invalidate it.

---

## 12. Tech stack

- `wgpu` (GPU), `winit` (windowing, native + web), `egui` + `egui-wgpu` +
  `egui-winit` (UI / palette editor), `bytemuck` (POD buffers), `glam` (math).
- Native precision: `rug` (GMP/MPFR/MPC).
- Web precision: `astro-float` or `dashu-float` + custom complex wrapper.
- Web glue: `wasm-bindgen`, `web-sys`, `console_error_panic_hook`.
- Shader tooling: `naga` (+ `naga-oil` for shader includes/variants).

---

## 13. Milestones

1. **M1 - Tier A, `p=2`, native.** Direct GPU iteration, smooth colour to a fixed
   palette, wheel-zoom + pan. Proves the wgpu pipeline and colour split.
2. **M2 - Palette system + cycling.** OKLab LUT, editor UI, JSON I/O, animated
   offset. No recompute on colour change.
3. **M3 - Perturbation + rebasing (`p=2`), f32/double-float path.** Reach the
   double-float depth limit on the Arc iGPU. Reference engine with MPFR. Glitch
   overlay for validation. (This is the path that also runs in-browser.)
4. **M4 - floatexp.** Unlimited-range deltas on the emulated path -> ~1e300.
   Optional: feature-gated native `f64` variant for discrete adapters.
5. **M5 - Browser target + capability profiles.** WASM build, WebGPU surface,
   pure-Rust precision backend, IndexedDB palettes. Formalize `GpuCapabilities`
   probing + `RenderProfile` selection (7.4) and the startup f64-vs-doublefloat
   micro-benchmark. Shares the M3/M4 shader path directly.
   - **M5b (optional) - WebGL2 fragment fallback.** Full-screen-quad iteration
     into an `r32float` target with ping-pong state, for browsers/devices without
     WebGPU compute.
6. **M6 - Arbitrary complex `p`.** `log1p`/`expm1` kernel, complex reference
   orbit, branch handling. Tier B for all `p`.
7. **M7 - Series approximation (integer `p`).** Tier C, deep-zoom skip.
8. **M8 - Polish.** Distance estimation shading, periodicity checks, adaptive
   iterations, screenshot/export.

---

## 14. Testing strategy

- **`fractal-core` / `fractal-color`**: pure unit tests (TDD). Escape-rate
  formula, tier selection + hysteresis, OKLab round-trip, LUT baking, palette
  JSON round-trip, `center/zoom` <-> pixel mapping.
- **`fractal-ref`**: reference orbit correctness vs known values; `powc` vs
  high-precision oracle; native vs web backend agreement within tolerance.
- **Numerics**: perturbed `double`/floatexp result vs direct high-precision
  compute for sample pixels at increasing depth (regression on known
  coordinates); rebasing keeps `|u| < 1`.
- **GPU**: golden-image tests (headless wgpu) for a set of coordinates/powers;
  compare f32 vs f64 paths within tolerance.
- **Glitch**: assert glitched-pixel count is ~0 after rebasing on known
  glitch-prone locations (e.g. deep minibrot approaches).

---

## 15. Risks / open questions

- **Browser `f32` quality at extreme depth.** Double-float mantissa may still
  band past some depth in-browser; may need to cap web zoom below native or add
  triple-float. Validate at M5.
- **`f64` throttling on consumer GPUs.** The "f64-when-free" path may be slower
  than the f32/double-float path on some cards; benchmark and pick per-adapter.
- **Complex-`p` branch cuts** produce real discontinuities in the image — must be
  documented as correct behaviour, not treated as glitches by the rebasing logic.
- **SA validity for `p != 2` integers** (multibrots): coefficient derivation and
  probe validation need per-power verification.
- **Reference recompute latency at depth** (MPFR at thousands of bits) may stall
  interaction; mitigate with async recompute + reuse of the prior orbit for the
  progressive coarse pass.
- **Native `f64` is not always a win.** Consumer NVIDIA/AMD advertise
  `SHADER_F64` but throttle it (~1/16-1/32 rate), often slower than double-float.
  The startup micro-benchmark (7.4) must decide, not the feature flag alone.
- **WebGL2 fragment fallback divergence.** No compute, no subgroups, and
  per-invocation limits force iteration chunking that can drift from the compute
  path; needs its own golden-image tests, and some deep-zoom features may be
  capped on that backend.
- **Mobile / tile-based GPUs** (Apple, Adreno, Mali) dislike long fragment loops
  and large storage buffers; chunk aggressively and cap resolution by capability.
```
