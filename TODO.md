# fractal-gen — TODO / handoff

Carry-on notes after `/clear`. Full design is in `SPEC.md`; this file is the
"where we are + what's next" summary.

## Current status (2026-07-18) — at a glance

**Tests: 114 unit + 35 headless GPU, all green.** Native `cargo test` +
`cargo build --release` and `cargo build --release --target
wasm32-unknown-unknown --lib` all clean. **Nothing is committed — the repo is
not yet git-initialised; all work below is in the working tree.**

**Done + verified headlessly:** M1-M8 (naive f32 -> perturbation double-float ->
floatexp -> capability profiles + WASM build -> integer/complex/fractional
powers -> series-approx tier C -> polish), the two verifiable deferred optionals
(CPU-side floatexp `scale` to ~1e350, Pauldelbrot glitch sentinel + overlay
count), 5 new cyclic colour builtins, a generative audio pad (pure synth
tested), and **all 4 FORMULAS.md formula tiers**.

**Formula catalogue (13 variants via the `Formula` enum, default = Mandelbrot):**
- *Deep-zoom (tier A/B, oracle-validated):* PowerMandelbrot `z^p+c` (0, +tier-C
  series approx for integer p), BurningShip (1), Tricorn (2), Celtic (3),
  Buffalo (4), Heart (5), Perpendicular (6), Phoenix (7), Polynomial
  `z^2+kz^3+c` (8).
- *Direct-tier "gallery mode" (`has_deep_zoom()=false`, oracle-validated, no
  deep zoom by design):* Nova/Newton (9), Magnet I (10), SinZ `c*sin z` (11),
  ExpZ `c*exp z` (12).

**The f32 rounding / "fuzziness" issue -- FIXED for deep zoom (M3/M4).** The
naive tier-A path is pure f32 and goes fuzzy/rounded past ~1e5 zoom. That is the
core-engine-on-float32 problem: it is FIXED by auto-switching to tier B, which
iterates a small per-pixel delta in **double-float (2x f32 ~= 48-bit mantissa)**
carrying a **floatexp** exponent, against a high-precision astro-float BigFloat
CPU reference orbit. So the core deep-zoom math is no longer naive f32 --
structure stays crisp to ~1e30 (double-float) and the range extends to ~1e350
(floatexp). Two residuals, both deferred, neither a bug: (a) chaotic boundary
pixels at *extreme* depth still exceed 48-bit double-float -> fix is
triple-float; (b) a native GPU `f64` fast path is gated off because this iGPU
reports `SHADER_F64=false` (needs a discrete GPU). Separately, M8
distance-estimation shading removes boundary *aliasing* speckle (different axis;
default on).

**Moderate-zoom fractional/complex-power "fuzz" -- fundamental precision limit
(2026-07-21, investigated + documented, not fixed).** Non-integer powers
(e.g. p=2.1, p=2.01+0.19i) show scattered wrong pixels ("fuzz") at shallow/
moderate zoom near the set boundary. A tier-A-vs-tier-B zoom sweep at a fixed
centre proved this is NOT a tier or reference-choice problem: BOTH the direct
(f32) and perturbation (double-float) tiers disagree with the exact BigFloat
oracle by large, ~equal amounts at shallow zoom (worst ~480-730 at 10^1.6-2.4)
and BOTH are crisp past ~10^3 (worst ~0.002). The cause is chaotic escape-time
sensitivity of near-boundary pixels exceeding f32/double-float resolution over a
wide view -- inherent, not a bug. A trial that (a) forced non-integer powers
onto tier B early and (b) added Pauldelbrot/KF reference-point selection was
REVERTED after the sweep, because it did not address the cause (a brute force
over all in-view references for the wide p=2.1 view could not get below ~472).
The real fix needs triple-float, multi-reference + glitch correction, or native
f64 -- all deferred (see below). Workaround: zoom past ~10^3 for crisp
fractional-power detail. `reference::select_reference` remains as an inert
centre-returning stub (removable later); `Uniforms.ref_off_df` is a fixed 0.

**Kept from that investigation (independent, genuine fixes):** (1) the
interactive `render()` solve pass is now **banded** (adaptive band count in
`width*height*max_iter`, each its own submit + `device.poll`) so a heavy tier-B
frame no longer trips the Windows GPU watchdog (TDR) and loses the device -- the
headless path already banded (M8); this extends it to the windowed app. (2) The
debug overlay shows a live `center:` line (`HpComplex::to_f64_parts`).

**What remains (none doable/verifiable headlessly on this box):**
1. *Blocked on hardware/browser:* live in-browser WebGPU validation
   (`web/BROWSER_TESTING.md` checklist ready; needs Chrome/Edge 113+); native
   `f64` solve path (scaffold shipped, gated off, needs a discrete GPU); M5b
   WebGL2 fallback (design-only, needs a browser).
2. *Research-grade descoped:* tier-B deep zoom for the rational maps
   (Nova/Magnet -- convergence orbits need a different perturbation
   formulation); DE shading for the non-holomorphic kernels (abs-family,
   Phoenix, polynomial, complex-p -- currently write `de=0`); triple-float for
   extreme-depth boundary pixels; true per-iteration TDR state-machine chunking.
3. *Housekeeping:* git init + logical per-milestone commits.

Detailed per-milestone entries (with verification numbers, files changed, and
descope rationale) follow below in the order they were completed.

## What this is

GPU fractal explorer for `z -> z^p + c` (`p` complex), Rust + wgpu, targeting
native **and** browser. Deep zoom via perturbation + MPFR reference orbit.
Colour is decoupled from compute so palette cycling never recomputes.

## Build / run / test

```bash
export PATH="$HOME/.cargo/bin:$PATH"     # rustc/cargo not on PATH by default
cd /c/Users/cbrennan.AMERICAS/Workspace/fractal-gen

cargo test                # 114 unit + 35 headless GPU tests (~90s; GPU oracle tests are slow)
cargo run --release       # windowed app + egui editor (desktop only, not headless)
cargo run --release --bin snapshot [out.bmp]   # render one frame to BMP (no UI)

bash web/build.sh                     # build wasm + bindings into web/pkg/
python -m http.server -d web 8000     # serve; open http://localhost:8000/ (WebGPU browser)
```

To view a BMP from a headless session, convert with PIL (`py313` env):
`python -c "from PIL import Image; Image.open('snapshot.bmp').save('snapshot.png')"`

Windowed controls: wheel = zoom-to-cursor, left-drag = pan, right-drag = zoom to
an aspect-locked rectangle (box matches the screen ratio; released box fills the
view), space = pause cycling, `[`/`]` = cycle speed, `+`/`-` = max_iter,
`Ctrl`+`-` = zoom out (centered), `r` = reset view, `a` = toggle generative
audio pad (default off). Left panel (egui)
holds the palette editor, colour params, save/load, and the debug overlay;
pointer/keys over the panel are consumed and do not move the fractal.

## Environment facts (verified)

- Rust 1.89.0, target `x86_64-pc-windows-msvc`, at `~/.cargo/bin` (not on PATH).
- Locked deps: `wgpu 22`, `winit 0.30`, `pollster 0.3`, `bytemuck 1`.
- GPU: **Intel Arc / Xe-LPG (integrated)**. Runtime `SHADER_F64=false` — confirms
  the spec's primary profile `{Compute, DoubleFloat}`. Do NOT rely on GPU f64.
- CPU: Core Ultra 7 165H, 16C/22T — ample for the MPFR reference orbit.
- crates.io reachable through the corporate network (builds fetch fine).

## Status: M1 DONE (tier A, p=2, native, verified)

Verified via unit tests, headless pixel-readback tests, and a rendered image
(correct Mandelbrot with OKLab shading).

File map:
- `src/view.rs` — `ViewState` (center/scale in f64), pixel<->complex, zoom, pan. tested.
- `src/color.rs` — palette, sRGB/linear/OKLab, `bake_lut`. tested.
- `shaders/fractal.wgsl` — full-screen-triangle fragment shader, direct `z^2+c`
  in **f32**, smooth iteration count, LUT sample.
- `src/renderer.rs` — wgpu pipeline; shared builders (`bind_group_layout`,
  `build_pipeline`, `create_lut`, `lut_sampler`, `Uniforms::build`); LUT is an
  sRGB `Rgba8UnormSrgb` 1D texture (filterable, no extra features/deps).
- `src/headless.rs` — offscreen render + readback (`render_to_rgba`), used by tests.
- `src/main.rs` — winit `ApplicationHandler` app + input + colour cycling.
- `src/lib.rs` — exposes modules (crate ident `fractal_gen`).
- `tests/render.rs` — 3 GPU golden tests.
- `src/bin/snapshot.rs` — dependency-free BMP writer.

Design seams already in place for later tiers:
- Colour = uniform `color_offset`/`color_density` only; cycling is free.
- center/scale in f64 on CPU, downcast to f32 for the shader — this is exactly
  where the perturbation reference orbit + per-pixel deltas will replace the
  naive f32 path (M3).

Known M1 limitations (expected): f32 zoom limited to ~1e5; windowed app not yet
driven live from a headless session (offscreen path exercises the same
shader/pipeline).

## Status: M2 DONE (palette editor UI + JSON I/O, native, verified)

Verified via 19 unit tests (incl. palette JSON round-trip + on-disk save/load,
all builtins bake NaN-free), 3 headless GPU golden tests, release build (egui
0.29 links against wgpu 22), and a regression snapshot (fractal unchanged). The
interactive egui overlay itself must be exercised on the desktop (headless
sessions can't display the surface).

New deps (locked): `egui 0.29`, `egui-wgpu 0.29`, `egui-winit 0.29` (the only
train matching wgpu 22 -- 0.28 pulls wgpu 0.20, 0.30 pulls wgpu 23), plus
`serde`/`serde_json`.

New/changed files:
- `src/palette_io.rs` (new) -- `PaletteDoc`/`StopDoc` serde types, `to_palette`/
  `from_parts`, `save`/`load`/`list`, boundary validation (>=2 stops, clamp+sort
  positions). On-disk schema is exactly SPEC `{name, cyclic, stops:[{pos,r,g,b}],
  density}`. User palettes live in `palettes/` (created on first save).
- `src/color.rs` -- added `ember()`/`ice()`/`twilight()` + `builtins()` returning
  `(name, Palette, density)`; the editor's load dropdown lists these + on-disk.
- `src/renderer.rs` -- stores `lut_texture` + `adapter_name`; `set_palette()`
  re-uploads into the existing LUT (bind group unchanged); `render()` grew an
  egui overlay pass (`LoadOp::Load`, `forget_lifetime` for the 'static pass) and
  now takes `&egui::Context` + `egui::FullOutput`.
- `src/main.rs` -- owns `egui::Context` + `egui_winit::State`; feeds every event
  to egui and skips fractal nav when `consumed`; builds the left control panel
  (debug overlay, colour params, stop editor, save/load); re-bakes on `dirty`.

Headless/snapshot paths (`src/headless.rs`, `src/bin/snapshot.rs`) are unchanged
-- they use `render_to_rgba`, which has no egui.

## Status: M3 DONE (perturbation + rebasing, double-float deep zoom, verified)

Deep-zoom core (SPEC 3.3-3.4). One high-precision reference orbit `Z_n` at the
view centre on the CPU; every GPU pixel iterates a small delta
`d_{n+1} = 2*Z_n*d_n + d_n^2 + dc` (p=2) with **Zhuoran rebasing**, in
**double-float** (two f32, ~48-bit) so structure holds to ~1e30. Solve/shade are
decoupled (SPEC 6): solve writes a `mu` r32float texture only on geometry change,
shade maps mu->RGBA every frame so palette cycling never re-solves.

Precision backend is **astro-float** (pure Rust), not `rug`/MPFR: MPFR needs the
MSYS2 GNU toolchain and won't build on this `x86_64-pc-windows-msvc` target;
astro-float builds cleanly and the same backend targets WASM (M5). Layout stays a
flat single crate (deferred the SPEC 7.1 workspace split to M5, YAGNI).

Verified via 40 unit tests + 5 headless GPU tests, incl.:
- `perturbation_matches_direct_at_moderate_zoom` -- tier B vs tier A at ~30x
  (class agreement 99.75%, mean colour diff 2.4/255).
- `perturbation_mu_matches_hp_oracle_at_deep_zoom` -- at ~1e8 zoom (past the f32
  tier-A limit) the GPU double-float `mu` matches a full BigFloat orbit oracle:
  64/64 pixels classify correctly, 61/64 match to <1 iteration (the 3 outliers
  are boundary pixels where a sub-pixel coord shift flips the chaotic count).
- A 1e12-zoom snapshot shows crisp continuous seahorse spirals (throwaway,
  removed) -- 7 orders past the ~1e5 f32 limit.

Debug overlay (main.rs) shows tier, zoom, precision bits (`prec_bits`), and the
reference orbit length. Rebasing makes Pauldelbrot glitches ~0 (the oracle's
perfect classification is the evidence), so the explicit glitch sentinel + live
per-solve glitch-count readback were deferred: they would repaint pixels on a
mis-tuned tolerance and add a blocking readback for a debug counter, against
KISS/YAGNI. Revisit alongside floatexp in M4 if deep validation needs it.

Key files: `src/reference.rs` (`HpComplex`, `ReferenceOrbit`, `as_df_quads`,
`prec_bits`, `tier_for_zoom`, `smooth_mu_hp` oracle), `shaders/solve.wgsl` (tier
A/B + double-float primitives), `shaders/shade.wgsl` (mu->RGBA), `src/renderer.rs`
(two-pass, reference buffer, `geom_dirty`, `reference_len`), `src/headless.rs`
(`render_to_rgba_tier`, `render_mu_tier`), `src/main.rs` (tier + overlay).

## Status: M4 DONE (floatexp deltas, deep zoom past the f32 wall, verified)

floatexp scope only; native `f64` path deferred (see "Next up"). The tier-B
delta now carries an explicit `i32` exponent (SPEC 3.6), decoupling zoom depth
from f32's ~1e-38 underflow: `scale`/`dc`/`d`/`z` are held as **floatexp-of-
double-float** = `(m.x + m.y) * 2^e` with `m` a normalized double-float
(|m.x| in [0.5,1)) and `e: i32`. At shallow tier-B depth `e ~= 0` so the type is
bit-for-bit the M3 double-float (no precision regression); at extreme depth `e`
carries the range. One unified tier-B path -- no hysteresis. The reference orbit
`Z_n` is bounded (|Z_n|<=256) so it stays plain double-float in the storage
buffer and is promoted to floatexp (`e=0`) on read.

Center precision now **tracks zoom**: `ViewState` sets the HP centre precision to
`prec_bits(zoom).max(CENTER_PREC_MIN=128)` on every scale change (replacing the
fixed `CENTER_PREC=320`), so the reference orbit and the CPU oracle stay exact at
any depth. `scale` stays `f64` on the CPU (good to ~1e-300; only the GPU delta
needed the exponent range).

Verified via 43 unit tests + 6 headless GPU tests, incl.:
- `frexp` / `f64_to_floatexp` round-trip (incl. subnormal, 1e-200, 2.7e-303).
- `perturbation_mu_matches_hp_oracle_beyond_double_float` -- at **1e50** zoom the
  raw f32 `scale` (~2.7e-53) underflows to zero, so only floatexp keeps tier B
  alive; the GPU `mu` matches a full BigFloat oracle (64/64 classify, 64/64 to
  worst 0.000). floatexp's exponent (`~-167`) tracked through ~3084 iterations.
- The M3 1e8 oracle and ~30x tests stay green (df->floatexp is a no-op at e~=0).
- A boundary-straddling snapshot at **~3e46** zoom (bisection-descended centre,
  throwaway, removed) shows crisp branching filaments + bulbs -- structure the
  pre-floatexp f32 `scale` (exactly 0 there) could not produce.

New/changed: `src/reference.rs` (`frexp`, `f64_to_floatexp`, `HpComplex::
set_prec`), `src/view.rs` (`prec_for_scale`, `update_prec`, `CENTER_PREC_MIN`),
`shaders/solve.wgsl` (`FE`/`FEC` floatexp primitives on top of the `df_*`
helpers via WGSL `frexp`/`ldexp`; `solve_perturb` rewritten in floatexp; removed
the now-unused `DFC` delta struct), `src/renderer.rs` (`Uniforms` carries
`scale_m: [f32;2]` + `scale_exp: i32`, 64-byte `#[repr(C)]` matching WGSL).

## Status: M5 slice 1 DONE (capability profiles + async-ready init, native, verified)

First slice of M5 (SPEC 7.4): the vendor-neutral `GpuCapabilities` probe +
`RenderProfile` selection, plus the init refactor that unblocks a future WASM
entry point. No new dependencies; no WASM toolchain installed yet (deferred to
slice 2, see below).

- `src/caps.rs` (new): `GpuCapabilities` (adapter name, backend, device type,
  `shader_f64`/`shader_f16`/`timestamp_query`, `compute`, max texture dim, max
  storage bytes) with `probe(&adapter)`; `PrecisionProfile {F64, DoubleFloat,
  TripleFloat}` + `ExecutionProfile {Compute, FragmentFallback}`; `RenderProfile
  ::select(caps, bench)` (pure). Precision picks `F64` **only** when
  `shader_f64 && bench == F64Faster` -- never on the feature flag alone (SPEC 15
  consumer-GPU throttling); default is `DoubleFloat` everywhere, matching the
  Arc iGPU. `run_precision_benchmark` is an honest **stub** returning `NotRun`:
  the f64 solve kernel was deferred in M4, so there is nothing to time yet; the
  timed df-vs-f64 dispatch wires in when that kernel lands. Also
  `probe_default_adapter()` (surfaceless) for tests/diagnostics.
- `src/renderer.rs`: `Renderer::new` now wraps an `async fn new_async` (the two
  `pollster::block_on`s became `.await`s inside it), so a browser caller can
  drive init without a blocking executor. After adapter creation it probes caps
  and selects the profile; the ad-hoc `shader_f64`/`adapter_name` fields are
  replaced by `pub caps: GpuCapabilities` + `pub profile: RenderProfile`.
  Backends/features/limits are unchanged (the WebGPU/GL backend seam and
  actually requesting f64 belong to slice 2 -- untestable here).
- `src/main.rs`: debug overlay now shows adapter, backend/device-type,
  `shader_f64`, and the selected profile label.

Verified: 49 unit tests (43 + 6 new `caps` selection/label/stub tests) + 7
headless GPU tests (6 + `probe_reports_sane_capabilities`) all green; release
build warning-free; a snapshot renders the unchanged Mandelbrot (the async split
is behavior-preserving). Full in-browser WebGPU validation is out of scope for a
headless session and deferred with the WASM compile.

## Status: M5 slice 2 DONE (WASM/browser build compiles + binds; runtime deferred)

The browser target builds clean and generates wasm-bindgen web bindings. What is
**not** yet done is live in-browser validation -- that needs a WebGPU browser and
cannot happen in a headless session (same constraint as slice 1). The deliverable
here is a clean-compiling wasm artifact + bindings + a runnable page.

Installed (approved): `rustup target add wasm32-unknown-unknown`;
`cargo install wasm-bindgen-cli --version 0.2.126` (must match the `wasm-bindgen`
crate in `Cargo.lock`). New web crates: `wasm-bindgen`, `wasm-bindgen-futures`,
`js-sys`, `web-sys` (Document/Window/Element/HtmlCanvasElement/Storage),
`console_error_panic_hook`, `console_log`, `web-time`, and `getrandom` with the
`js` feature (transitive via ahash/wgpu).

Changes:
- `Cargo.toml`: `crate-type = ["cdylib", "rlib"]`; per-target dep tables
  (native: pollster/env_logger + `egui-winit` default features re-enabled; wasm:
  the web crates above). `egui-winit` base declaration is `default-features =
  false` so the wasm build skips `arboard` (native clipboard, no wasm support);
  the native target edge re-enables defaults (cargo unions features per active
  target, and only one target is active at a time).
- `src/app.rs` (new): the `App`/`ApplicationHandler`/egui UI moved out of
  `main.rs` into the lib so the wasm cdylib can drive the same event loop.
  `#[cfg(target_arch = "wasm32")]` splits for timing (`std::time::Instant` ->
  `web_time::Instant`), window/canvas (`WindowAttributesExtWebSys::with_append`),
  and async renderer creation (`spawn_local` of `Renderer::new_async(window)`
  into a shared `Rc<RefCell<Option<Renderer>>>` slot, installed in
  `about_to_wait` when ready). Native `run()` (env_logger + `run_app`); wasm
  `#[wasm_bindgen(start)] start()` (panic hook + console_log + `spawn_app`).
- `src/main.rs`: thin shim calling `fractal_gen::app::run()`.
- `src/persist.rs` (new): palette persistence behind one `list`/`save`/`load`
  API. Native delegates to `palette_io` (the `palettes/` dir); wasm uses
  `localStorage` via web-sys (key prefix `fractal-palette:`) -- localStorage, not
  IndexedDB, because palettes are small JSON blobs (KISS; IndexedDB's async byte
  store buys nothing here). `snapshot` bin + `headless` stay native-only.
- `src/renderer.rs`: `preferred_backends()` seam (wasm `BROWSER_WEBGPU`, native
  `PRIMARY`); `new` split into native blocking wrapper + `new_async`.
- `web/index.html` (imports `./pkg/fractal_gen.js` and calls the default `init`;
  the `start` entry auto-runs and winit appends its own canvas to `<body>`),
  `web/build.sh` (cargo build --release --target wasm32 --lib, then
  `wasm-bindgen --target web`), `web/pkg/` (generated bindings, ~3.6 MB wasm).

Verified: `cargo build --release --target wasm32-unknown-unknown --lib` finishes
clean; `wasm-bindgen` emits `fractal_gen.js` (default `init` export) +
`fractal_gen_bg.wasm`; native `cargo test` stays green (49 unit + 7 GPU). To run:
`bash web/build.sh` then `python -m http.server -d web 8000` and open
`http://localhost:8000/` in a WebGPU browser (Chrome/Edge 113+).

Remaining for M5 (needs a browser; out of scope headless):
- Live WebGPU render validation: canvas surface, input, egui overlay, palette
  save/load via localStorage. **Build-verified + manual plan written; live run
  is the honest remaining gap.** See below.
- Validate SPEC 15 open question: browser f32/double-float banding at extreme
  depth (may need triple-float or a web zoom cap).
- M5b (optional): WebGL2 fragment fallback (`FragmentFallback` execution
  profile) with ping-pong state textures. Design written up under "M5b WebGL2
  fallback design" below; BLOCKED (needs a browser), no code shipped.

Build-verification pass (2026-07-17, headless): re-ran `bash web/build.sh`
after all the M6b/M7/M8/deferred work -- the wasm target still compiles clean
and warning-free. `wasm-bindgen 0.2.126` (matches Cargo.lock) emits
`web/pkg/fractal_gen.js` (`__wbg_init as default`, so `index.html`'s
`import init` + `init()` is correct; `start()` auto-runs) and
`fractal_gen_bg.wasm` (**3.79 MB**). Native `cargo test --release` green:
**81 unit + 22 GPU**. The M8 `mu`-target widening to `Rgba32Float` needs no
WebGPU feature: it is read via `textureLoad` (`filterable: false`), so
`float32-filterable` is not required, and `required_limits` is
`wgpu::Limits::default()` (== WebGPU baseline). No native-only code leaked into
the wasm build (screenshot `s` key, `read_glitch_count`, `headless`, `snapshot`
bin are all `cfg(not(wasm32))`); `getrandom` has the `js` feature.
**Not verifiable headlessly** (needs Chrome/Edge 113+): everything that renders
to or reads from a live WebGPU surface -- the full checklist and pass criteria
are in `web/BROWSER_TESTING.md`. Two highest-value browser observations to
capture: WebGPU acceptance of the `Rgba32Float` render target, and the SPEC 15
banding depth (the zoom at which double-float first bands in-browser, if it
does).

### Deferred/optional items — status

- **CPU-side floatexp `scale` -- DONE (verified).** See "Deferred items DONE"
  below. `ViewState.scale` is now `reference::FloatExp`; views past ~1e300 zoom
  keep a live scale where an `f64` scale underflowed to 0.
- **Explicit Pauldelbrot glitch sentinel + glitch-count overlay -- DONE
  (verified).** See below. Instrumentation only; rebasing keeps the count ~0.
- **Native `f64` solve path (SPEC 7.4) -- design + gated buildable scaffold only;
  UNVERIFIED (no f64 GPU here).** See "Native f64 path" below.
- **M5b WebGL2 fragment fallback -- design only; BLOCKED (needs a browser).**
  See "M5b WebGL2 fallback design" below.

## Status: Deferred items DONE (CPU floatexp scale + glitch sentinel, verified)

Two of the four deferred/optional items are real, verifiable headless work and
are implemented with TDD.

**1. CPU-side floatexp `scale` (SPEC 3.6).** Previously `scale` was `f64` on the
CPU (good only to ~1e-300; past ~1e321 zoom it underflows to exactly 0, so every
pixel's `dc` is 0 and all structure dies; `prec_for_scale`'s `DEFAULT/scale`
ratio also goes non-finite). `scale` is now `reference::FloatExp` = `mantissa:
f64 * 2^exp:i32`, reusing the existing `frexp` machinery. New:
- `reference::FloatExp` (`from_f64`/`to_f64`/`mul_f64`/`ldexp`/`log10`/
  `to_floatexp_df`/`from_default_zoom`).
- `HpComplex::add_scaled` (adds `off * scale` at full precision by folding the
  floatexp exponent into the BigFloat via astro-float `set_exponent` -- `add_f64`
  could not express a sub-`f64` offset) + `to_floatexp_parts` (the inverse read).
- `ViewState`: `scale: FloatExp`; `at_scale`/`at_zoom`/`zoom_scale`; pan/zoom now
  use `add_scaled`, so deep-zoom navigation keeps the cursor point fixed past the
  f64 underflow. `zoom_log10`/precision derive from the floatexp scale.
- `series::for_view` declines (SA no-op) when the `f64` image radius underflows
  (SA coefficients are `f64`, good only to ~1e100 anyway).

Verified: unit RED/GREEN (`add_scaled` no-op stub -> the sub-`f64`-offset test
failed re={0,0} vs {0.625,-1097}; real impl passes) plus `FloatExp` round-trip/
log10/`from_default_zoom`/`to_floatexp_df` units. New GPU oracle test
`floatexp_scale_keeps_tier_b_alive_past_f64_underflow` at **1e350** zoom asserts
`view.scale.to_f64() == 0.0` (an f64 scale is provably dead), yet the GPU tier-B
`mu` matches the BigFloat oracle at the identical pixel coordinates (built via
`add_scaled`): **class_ok 16/16, escaped 16, close 16, worst 0.000**.

**2. Explicit Pauldelbrot glitch sentinel + glitch-count overlay (SPEC 3.4).**
`solve.wgsl` (both the integer and complex tier-B kernels) now checks the
Pauldelbrot criterion `|Z_m + d|^2 < GLITCH_TOL2 * |Z_m|^2` (tol=1e-3) each
iteration, after the rebase decision, and marks the pixel glitched. The mu target
widened `Rg32Float -> Rgba32Float`: `.z` carries the per-pixel glitch flag
(`.w` unused); shade still reads only `.x`/`.y`, so every rendered image is
byte-identical. Two debug flags ride in the previously-unused `sa_exp1.w` uniform
slot (**zero layout change**): bit 0 disables rebasing, bit 1 reports the glitch
flag. `headless::render_glitch_count_tier` counts glitched pixels;
`Renderer::read_glitch_count` + a `glitches:` debug-overlay line surface the
per-solve count live (the app renders with `glitch_report` on; shade ignores the
channel). This is validation/instrumentation -- rebasing keeps the count ~0.

Verified: unit-level not applicable (GPU kernel); GPU RED/GREEN -- with glitch
detection disabled the provocation gave bad=1 (fails `bad>100`, RED); real impl
`glitch_count_zero_on_good_reference_positive_without_rebasing` (~1e5 seahorse):
**good (rebasing on) = 0**, **bad (rebasing off) = 1159 / 4096** (GREEN). A 1e8
view is too tight to provoke glitches (dc so small every pixel tracks the
reference); ~1e5 is deep enough that rebasing is essential yet dc is large enough
that disabling it lets true orbits dip far below the reference.

No regression: full suite **78 unit + 22 headless GPU** green; every prior oracle
number unchanged (p2 1e8 60/64 worst 51.248, p2 1e50 64/64 0.000, p3 1e8 64/64
0.000, SA p2 n_skip=39, SA p3 n_skip=160, frac-p2.5 64/64 0.000, complex-p2+0.15i
64/64 0.002, complex-p direct 46/47, DE tier A 56/56, DE tier B 24/26).

### Native f64 path (SPEC 7.4) — design + gated scaffold, UNVERIFIED

**Blocked here:** the dev GPU is an Intel Arc iGPU with `SHADER_F64=false`, so an
f64 shader cannot be created, dispatched, or validated on this machine -- it
cannot satisfy the completion gate's "demonstrate it works". Per the emulated
floatexp path being PRIMARY (SPEC 2), f64 is only a gated optimization for
discrete NVIDIA/AMD. The scaffold is committed but **UNVERIFIED**:
- `shaders/solve_f64.wgsl` (new): native-`f64` tier A (all `p`) + tier B integer
  perturbation with rebasing + the Pauldelbrot glitch check, same uniform layout
  and bindings as `solve.wgsl`. Plain f64 reaches ~1e300 without a floatexp
  mantissa; floatexp(f64) beyond that and the complex/fractional f64 delta are
  future work (complex tier B currently falls back to direct f64). Header marks
  it UNVERIFIED; it is compiled in via `include_str!` but never handed to the GPU
  on a non-f64 adapter.
- `renderer::build_solve_pipeline_f64` + profile-driven selection in `new_async`
  (`PrecisionProfile::F64 -> f64 pipeline`, else the verified df pipeline).
- `SHADER_F64` requested only when `caps.shader_f64` (a no-op on this iGPU, so the
  verified df init is byte-for-byte unchanged).
- `caps::run_precision_benchmark` returns `NotRun` unless `shader_f64`; the
  actual timed df-vs-f64 dispatch needs a live device + both pipelines + an f64
  GPU to run on, so it is documented and left as an honest stub (not shipped as
  an untestable timing path).

The verified double-float path is not disturbed: all F64 branches are
unreachable without `SHADER_F64`, and the full test suite stays green. `cargo
build` (native) and `cargo build --target wasm32-unknown-unknown --lib` both
compile clean with the scaffold in place.

**To finish (needs a discrete f64 GPU):** implement the post-device timed
benchmark, validate `solve_f64.wgsl` renders correctly (oracle match), add the
f64 complex/fractional delta + floatexp(f64) for >1e300.

### M5b WebGL2 fallback design — BLOCKED (needs a browser)

WebGL2 has no compute shaders, and even the fragment path cannot be validated in
a headless session (no browser/WebGL2 surface). This is design-only; no code
shipped (a large untestable path would violate KISS/YAGNI). `ExecutionProfile::
FragmentFallback` and the caps probe (`compute == false` on `Backend::Gl`)
already exist; `RenderProfile::select` already routes to it.

Design (what M5b would add, mirroring the r32float single-pass solve into a
ping-pong state machine):
- **Why:** WebGPU is absent on old/locked-down browsers; WebGL2 + `EXT_color_
  buffer_float` keeps the app alive there.
- **Ping-pong state layout.** The tier-B per-pixel delta iteration cannot finish
  in one fragment invocation (WebGL2 has no compute, no persistent per-invocation
  loops long enough under browser watchdogs). Carry per-pixel state across passes
  in **two sets of float render targets** (read set A -> write set B, swap):
  - `state0` `RGBA32F`: `d` (delta, floatexp mantissa hi/lo in `.xy` for re, ...)
    -- realistically two `RG32F`/`RGBA32F` targets for `d.re`/`d.im` double-float
    plus a target for the floatexp exponents and the per-pixel reference index
    `m` and iteration `n` (packed).
  - `state1` `RGBA32F`: `z`/running `mu`/derivative `dz`/glitch flag.
  Each pass runs a fixed chunk of iterations per pixel (bounded to dodge the TDR/
  browser watchdog, reusing the M8 banding idea but across passes), samples the
  read set, advances the delta with the *same* WGSL `fe_*`/`df_*` primitives, and
  writes the write set. A cheap "all pixels escaped/interior" early-out uses an
  occlusion-style reduction (or a fixed pass count from `max_iter`).
- **renderer.rs changes.** Add an `ExecutionProfile::FragmentFallback` branch:
  allocate the ping-pong target pairs, a per-chunk pipeline that reads/writes
  them, loop `ceil(max_iter / chunk)` passes swapping A/B, then feed the final
  `mu` target into the existing shade pass (unchanged). The reference orbit and
  SA upload are identical. `preferred_backends()` would include `GL`, and init
  would branch on `profile.execution`.
- **Feature loss:** no subgroup periodicity; the interior/periodicity check would
  fall back to the plain revisit test carried in state. Same numerics as the
  compute/fragment single-pass path, just time-sliced.
- **Cannot be built blind:** WebGL2 float-target quirks (no blending, clamped
  precision, `EXT_color_buffer_float` availability, MRT limits) need a real
  browser to shake out, so this stays design-only until then.

### M5 — browser target + capability profiles
Slice 1 (capability profiles + async-ready init) and slice 2 (WASM build +
bindings) are both DONE above. Only live in-browser validation and the optional
M5b WebGL2 fallback remain -- see "Remaining for M5" under slice 2.

## Status: M6a DONE (integer powers / multibrot, deep zoom, verified)

`z -> z^p + c` generalized from hardcoded `p=2` to any integer power `p in
{2..8}` (multibrot), both tiers, `p=2` bit-unchanged. Power is geometry: it lives
in `RenderParams` (`p_re, p_im`), flows through `Uniforms` + `SolveKey` (a change
forces an orbit recompute + re-solve), and into `ReferenceOrbit::compute`.

- `src/reference.rs`: `ReferenceOrbit::compute` and the `smooth_mu_hp` oracle take
  `(p_re, p_im)`; integer powers iterate `Z^k` via repeated complex multiply
  (`hp_cpow_int`/`hp_cmul`; `k=2` reproduces the old `re^2-im^2`/`2re*im` step
  value-for-value). `smooth_mu_pn(n, m2, base=Re(p))` replaces the p=2 formula and
  is bit-identical at `base=2` (`2.0.ln() == LN_2`); continuous for any base since
  `log_base(base*x) = 1 + log_base(x)`.
- `shaders/solve.wgsl`: tier A iterates `z^P` (`cpow_int`); tier B uses the
  cancellation-free **finite binomial** delta
  `d' = sum_{j=1..P} C(P,j) Z_m^{P-j} d^j + dc` (`P=2` reduces term-for-term to
  `2 Z_m d + d^2 + dc`). `smooth_mu` takes the base.
- `src/app.rs`: power control in the panel + `power:` debug-overlay line.

Verified: 54 unit + 9 GPU tests (later 58+10 with M6b). p=3 tier-A-vs-tier-B at
moderate zoom `class_frac=0.0005, mean_diff=1.20`; p=3 deep oracle at ~1e8
`64/64 escaped, all match, worst=0.000`; both p=2 deep-zoom oracle tests (1e8,
1e50) still pass at original tolerances; p=2 snapshot unchanged.

## Status: M6b part 1 DONE — arbitrary complex `p` on the direct tier (verified)

Complex `p = a + bi` renders correctly on the **direct tier** (moderate zoom).
The deep-zoom (tier B) perturbation kernel for fractional/complex `p` followed in
M6b part 2 (see "M6b DONE" below). Integer `p` keeps full deep-zoom tier B from
M6a.

- `src/reference.rs`: `HpComplex::powc(p_re, p_im)` = principal-branch
  `exp(p*log z)` built from astro-float `ln/exp/sin/cos` + a hand-rolled
  `hp_atan2` (astro-float 0.9.5 has no `atan2`). The reference orbit and oracle
  use it for non-integer/complex `p`. `is_integer_power(p_re, p_im)` gates tiers.
- `shaders/solve.wgsl`: `cpow_c` (f32 `exp(p*log z)` via native
  `exp/log/sin/cos/atan2`); `solve_direct` dispatches integer vs complex.
- `src/renderer.rs` + `src/headless.rs`: tier selection forces `Direct` for
  non-integer `p` so it never silently runs the integer-only binomial.
- `src/app.rs`: Re/Im `DragValue`s + quick 2/3/4/5 buttons.

Verified: `powc` units (`1^p=1`, `4^0.5=2`, `i^i=e^{-pi/2}`, matches integer
repeated-multiply at whole `p`); complex-p (`2+0.15i`) direct-tier `mu` matches
the BigFloat `powc` oracle at moderate zoom (`class_ok 64/64`, `46/47` escaping
pixels within 2 counts; the one outlier is a branch-cut seam). Branch cuts are
real image discontinuities (principal branch), not glitches.

## Status: M6b DONE (deep-zoom tier B for fractional/complex `p`, verified)

Fractional/complex `p` now deep-zooms on tier B (perturbation), not just the
direct tier. The delta is the closed form
`d' = Z_m^p * expm1(p*log1p(d/Z_m)) + dc`, with the post-rebase `Z_m = 0` step
degenerating to `d' = d^p + dc` (principal complex power). `p = 2` and integer
`p` are byte-unchanged (they keep the finite-binomial kernel).

Key numerics solved this pass:
- **`Z_n^p` stored in the reference.** `ReferenceOrbit` now carries `zp_re/zp_im`
  (`= Z_{n+1}-C`, the delta's leading coefficient) and `as_zpow_df_quads`; a
  second storage buffer (`reference_p`, `@binding(2)`) uploads it. Precomputing
  it at the reference's working precision avoids an in-shader `pow` (which would
  inject ~1e-7 error every iteration).
- **Double-float complex transcendentals in WGSL.** `df_div`/`fe_div`, complex
  `fec_log1p`/`fec_expm1` (SPEC 3.6 cancellation-stable forms), `fec_div`,
  `fec_arg`, and a `fec_pow_p` for the `d^p` rebase step. Each real transcendental
  (`fe_ln`/`fe_exp`/`fe_sin`/`fe_cos`/`fe_log1p`/`fe_expm1`/`fe_atan`) evaluates in
  **three regimes**: truly tiny -> floatexp series (exact to any depth, no
  underflow); O(1)-but-<1 -> **double-float Taylor/atanh** (~1e-13); `|x|>=1`
  (rare, near escape) -> native f32. The first cut used native f32 in the
  moderate regime -- its ~1e-7 per-step error amplified catastrophically over
  ~1000-step lingering orbits (fine for `p=2`, fatal for complex `p`). `fe_sincos`
  does mod-2pi + [-pi/2,pi/2] range reduction (the `p_im*ln|Z|` phase, SPEC 3.6).
- **Branch-cut correction.** The factored `Z_m^p*(1+w)^p` follows the analytic
  continuation, but the fractal uses the principal power each step; when
  `Arg(Z_m+d)` leaves `(-pi,pi]` the two differ by `exp(-2*pi*i*k*p)`. For real
  `p` that factor has unit magnitude (harmless phase); for complex `p` it rescales
  the delta and drifts it by orders of magnitude. The kernel folds the `2*pi*k`
  wrap into `q` before `expm1`.

Files: `src/reference.rs` (`zp_re/zp_im`, `as_zpow_df_quads`), `shaders/solve.wgsl`
(the df transcendental suite, `solve_perturb_complex`, integer/complex dispatch),
`src/renderer.rs` + `src/headless.rs` (`reference_p` buffer + binding; tier is now
`tier_for_zoom` for **all** `p`, no longer forcing complex `p` to direct).

Verified (60 unit + 13 headless GPU tests):
- `fractional_p_perturbation_matches_hp_oracle_at_deep_zoom` -- p=2.5 at **1e8**:
  64/64 classify, 64/64 within 1.0, worst **0.000** vs the BigFloat oracle.
- `complex_p_perturbation_matches_hp_oracle_at_deep_zoom` -- p=2+0.15i at **1e6**:
  64/64 classify, 64/64 within 1.0, worst **0.002**.
- `complex_p_auto_tier_deep_zoom_renders_structure` -- full render_to_rgba path.
- `as_zpow_df_quads_*` unit tests (p=2 gives `Z_n^2`; complex matches `powc`).
- All prior oracle/deep tests unchanged at original tolerances: p2 1e8
  (60/64<1.0, worst 51.2), p2 1e50 (64/64, 0.000), p3 1e8 (64/64, 0.000),
  complex-p direct moderate (46/47<2.0).

Residual limitation (documented, not a bug): a window camped **on** the complex
boundary escapes only after thousands of iterations, below the ~48-bit
double-float delta's resolution, so those pixels can't match the exact oracle
(the same reason p2's 1e8 test has ~3 boundary outliers, amplified for complex
`p`). The complex oracle test therefore uses a boundary-adjacent window whose
escapes (~n<=190) the delta resolves exactly. Extreme depth for complex `p` with
`p_im != 0` is also iteration-limited by the phase range reduction, but that is
past any headlessly reachable zoom. Triple-float (SPEC 7.4) would lift the
boundary-resolution limit if ever needed.

## Status: M7 DONE (series approximation -> tier C, integer p, verified)

Series approximation (SPEC 3.5) skips the first `n_skip` near-uniform per-pixel
delta iterations by seeding each GPU pixel's delta from a truncated power series
in its initial offset `dc`: `d ~= A*dc + B*dc^2 + C*dc^3`. **Integer `p` only**
(fractional/complex `p` stays on tier B -- SA for transcendental `p` is out of
scope, SPEC 3.5). SA is a pure optimization: it reproduces the plain tier-B
result and is a strict no-op when the zoom is too shallow to skip.

- **Coefficient recurrence (CPU, `f64`).** The order-3 coefficients follow from
  matching powers of `dc` in the integer-`p` binomial delta:
  `A'=1+p*Z^{p-1}*A`, `B'=p*Z^{p-1}*B + C(p,2)*Z^{p-2}*A^2`,
  `C'=p*Z^{p-1}*C + C(p,2)*Z^{p-2}*2AB + C(p,3)*Z^{p-3}*A^3` (reduces to the
  classic `2ZA+1`/`2ZB+A^2`/`2ZC+2AB` at `p=2`). Computed from the stored `f64`
  reference orbit (bounded `|Z_n|<=256`), consistent with the GPU's double-float
  delta. `d_n = z_n(c) - Z_n(center)` as a power series in `dc` is exact, so
  seeding is mathematically sound regardless of numerical rebasing.
- **Skip selection.** `n_skip` is the largest `n` where the last retained term
  `|C_n|*r^3` stays `<= 1e-10 * |A_n|*r` over the image region radius
  `r = max|dc|` (half-diagonal * scale). Conservative (the dropped order-4+ tail
  is far smaller still). No skip below `MIN_SKIP=8` -> `None` (plain tier B runs).
- **Coefficients as floatexp.** At depth the coefficients grow like `1/dc^k` and
  exceed `f32` range, so they upload as floatexp complex (double-float mantissa +
  i32 exponent) in the uniform; the shader evaluates the series in `FEC`. `f64`
  CPU coefficients cover zoom to ~1e100 for order 3 (past headless reach); deeper
  would need floatexp CPU coefficients (future work).
- **GPU seeding.** `solve_perturb` (integer path) seeds `d = sa_seed(dc)` and
  starts at `n = m = n_skip` when `n_skip > 0` (CPU guarantees `n_skip < ref_len`
  so `Z_{n_skip}` exists; `m` tracks `n` until the first rebase). The complex
  path is untouched.

Files: `src/series.rs` (new -- `SeriesApprox {n_skip,a,b,c}`, `coeffs_at`,
`compute`, `for_view`); `src/lib.rs` (`pub mod series`); `src/renderer.rs`
(`Uniforms` grew `sa_a_m/sa_b_m/sa_c_m` + `sa_exp0/sa_exp1`, 64->144 bytes;
`pack_coeff`; `build` takes `Option<&SeriesApprox>`; `render` computes SA via
`for_view` on solve); `shaders/solve.wgsl` (uniform mirror, `sa_seed`, seed in
`solve_perturb`); `src/headless.rs` (`render_to_rgba_tier` uses SA;
`render_mu_tier` [SA off] / `render_mu_tier_sa` [SA on] over a shared
`render_mu_tier_opt`); `tests/render.rs` (3 GPU tests + `compare_sa`).

Verified (67 unit + 16 headless GPU tests, all green):
- `series::*` (7 units): p2 & p3 coefficient recurrences vs independent hand
  recurrences; the core validity test (series reproduces the true iterated delta
  at `n_skip` to <1e-6 rel, p2 & p3); shallow-zoom declines to skip;
  fractional/complex `p` -> `None`.
- `series_approx_matches_tier_b_and_oracle_p3` -- p=3 @ ~1e8: **n_skip=160**,
  64/64 classify, 64/64 within 1.0 vs the BigFloat oracle (**worst 0.000**), and
  SA == plain tier B on 64/64 (worst 0.000).
- `series_approx_matches_tier_b_and_oracle_p2` -- p=2 @ ~1e8: **n_skip=39**,
  64/64 classify, 60/64 within 1.0 vs oracle (worst 44.8 -- the same boundary
  behaviour as the plain tier-B p2 1e8 test, 60/64 / worst 51.2), SA == plain
  tier B on 61/64 (3 boundary pixels flip -- the ~48-bit delta chaos limit, not
  an SA error).
- `series_approx_is_noop_when_too_shallow` -- @ ~30x SA declines and the SA-on
  mu field is **bit-for-bit** identical to plain tier B.
- No regression: p2 1e8 (60/64, worst 51.248), p2 1e50 (64/64, 0.000), p3 1e8
  (64/64, 0.000), frac-p2.5 1e8 (64/64, 0.000), complex-p2+0.15i 1e6 (64/64,
  0.002), complex-p direct moderate (46/47, 5.498) -- all unchanged.

M7 remaining / residual limitations (documented, not bugs):
- Fixed order 3 with a conservative `1e-10` tolerance gives a modest `n_skip`
  (39 at p2 1e8). Higher order and/or an SFT-style probe-pixel validity check
  would push `n_skip` higher; deferred as YAGNI (SA already skips 40-160 iters).
- CPU coefficients are `f64` (range good to ~1e100 for order 3); extreme depth
  would need floatexp CPU coefficients.
- The windowed `render()` product path uses SA but is not headlessly testable
  (needs a surface); `render_to_rgba`/`_tier` mirror it and are tested.
- Boundary pixels at p2 1e8 remain limited by the ~48-bit double-float delta
  (same story as plain tier B); SA neither fixes nor worsens it. Triple-float
  (SPEC 7.4) would lift it if ever needed.

## Status: M8 DONE (polish: DE shading, interior detection, adaptive iter, TDR chunking, export)

Five polish sub-features (SPEC 8/9.5/9.9/7.5, milestone 8). The `mu` target was
widened `R32Float -> Rg32Float`: `.x` = smooth count (unchanged), `.y` = exterior
distance estimate in pixels. DE/interior data lives in the solve output and is
consumed by shade, so palette cycling is still free (no re-solve).

1. **Distance-estimation (DE) shading.** The solve pass tracks the derivative
   `dz = dz/dc` (`dz' = p*z^{p-1}*dz + 1`, SPEC 3.3) alongside the orbit and writes
   `de_px = |z|*ln|z| / (|dz|*scale)` to the `.y` channel. Tier A (direct) computes
   it in `f32`; tier B **integer** perturbation computes it in floatexp **in log
   space** (`ln_de = ln|z| + ln(ln|z|) - ln|dz| - ln(scale)`, then `exp`) to keep
   range at depth, seeding `dz` from the **series derivative** `A + 2B*dc + 3C*dc^2`
   under SA (tier C). Shade darkens pixels within ~1px of the boundary
   (`col *= clamp(de_px,0,1)`) for anti-aliased, filament-enhanced edges. Gated by a
   `de_shading` flag (default **off** so all prior golden/oracle images are
   byte-unchanged; the app defaults it on with a UI checkbox, `snapshot` bin on).
   The complex/fractional tier-B kernel writes `de = 0` (DE there is **M8 remaining**).
2. **Periodicity / interior detection.** Brent cycle detection in the direct and
   integer-perturb kernels: compare the full value `z` to a saved earlier orbit
   point at power-of-two intervals; a revisit within `|dz| < 1e-8` (eps^2 = 1e-16),
   gated on `chk_valid`, flags the pixel interior and stops early. The threshold sits
   far below where any exterior orbit coincidentally revisits, so escaping-pixel `mu`
   is byte-unchanged (all oracle `worst`/`close` numbers identical to pre-M8).
3. **Adaptive max_iter.** `reference::adaptive_max_iter(zoom_log10)` = `256 +
   320*zoom` capped at `2^20`, monotonic non-decreasing. The app applies it as a
   **floor** on any geometry change (the `+` key still raises further; the budget
   never shrinks mid-descent).
4. **TDR iteration chunking.** The solve pass is dispatched as N horizontal bands
   (scissor rect), each in its own command buffer + submit with a `device.poll`
   between, so no single GPU operation runs long enough to trip the Windows
   watchdog (SPEC 7.5). Bands write disjoint pixels (first clears the target, the
   rest load), so the result is **bit-identical** to the single dispatch. Wired into
   the headless RGBA path (4 bands, so every golden test exercises it), the mu
   readback path (`render_mu_tier_chunked`), and the live `render()`. **Note /
   partial:** this bounds per-**submit** cost, not the worst single pixel's iteration
   count -- true per-iteration state-machine chunking (floatexp ping-pong state
   across all three kernels) is milestone-sized and left as **M8 remaining**; the
   current single-dispatch solve completes within TDR limits at all tested depths
   (max_iter 4000, no device loss) on the Arc iGPU, and banding shortens each submit.
5. **Screenshot / export.** BMP kept (a PNG encoder would need a new crate -- not
   installed). The `snapshot` bin's BMP writer was hoisted to a reusable
   `export` module (`encode_bmp` pure + `write_bmp` native); the app gained an `s`
   key that renders the current view via the headless path and writes a timestamped
   BMP. `encode_bmp` round-trips dimensions + pixels; `write_bmp` writes a readable
   file (both unit-tested).

Files changed:
- `src/reference.rs`: `smooth_and_de_direct` (f64 DE oracle), `adaptive_max_iter`
  + `BASE_MAX_ITER`.
- `shaders/solve.wgsl`: `fs_main` returns `vec2<f32>` (mu, de_px); `de_shading`
  uniform (replaced `_pad`); `solve_direct`/`solve_perturb` track dz + Brent
  periodicity + DE; `sa_seed_deriv`; `fec_sub`; `PERIOD_EPS2`. Complex kernel
  returns `(mu, 0)`.
- `shaders/shade.wgsl`: reads rg32 `.x`/`.y`; DE boundary darkening gated by
  `de_shading`; uniform struct extended to reach that field.
- `src/renderer.rs`: `MU_FORMAT = Rg32Float`; `Uniforms.de_shading`; `RenderParams
  .de_shading`; `SolveKey.de_shading` (toggle forces re-solve).
- `src/headless.rs`: rg32 readback (`render_rg_tier` / `render_rg_tier_opt`
  returning `[f32;2]`), `render_mu_tier_chunked`, `run_banded_solve`; RGBA path
  banded (SOLVE_BANDS=4).
- `src/export.rs` (new); `src/lib.rs` (`pub mod export`); `src/bin/snapshot.rs`
  (uses `export::write_bmp`, de_shading on, seahorse view); `src/app.rs`
  (adaptive-iter floor, DE checkbox default-on, `s` screenshot key).

Verified (73 unit + 20 headless GPU tests, all green):
- `smooth_and_de_direct` units: interior -> None; DE shrinks toward the boundary;
  DE ~= true distance (c=1.25 gives DE in [0.5,2.0]).
- `de_channel_matches_direct_oracle` (tier A): 56/56 sampled exterior pixels within
  0.1 rel of the oracle (worst 0.0000); interior pixel DE = 0.
- `de_perturb_matches_direct_oracle_at_moderate_zoom` (tier B integer, ~30x): 24/26
  within 0.15 rel (worst 0.84 on two near-boundary slow-escape pixels where floatexp
  and the f64 oracle legitimately diverge -- a shading heuristic, not a count).
- `interior_detected_and_exterior_not`: c=-1 (period-2 bulb) flagged interior; a
  far-exterior point escapes finite.
- `adaptive_max_iter_is_monotonic_in_zoom`: base at zoom<=0, monotonic, capped.
- `chunked_solve_matches_unchunked`: 8-band solve == single dispatch, bit-identical,
  at ~1e8.
- `encode_bmp_roundtrips_dimensions_and_pixels`, `write_bmp_creates_readable_file`.
- **No regression:** every prior oracle test unchanged at original tolerances --
  p2 1e8 (60/64, worst 51.248), p2 1e50 (64/64, 0.000), p3 1e8 (64/64, 0.000),
  SA p2 (n_skip=39, 60/64, sa_vs_b 61), SA p3 (n_skip=160, 64/64), frac-p2.5 1e8
  (64/64, 0.000), complex-p2+0.15i 1e6 (64/64, 0.002), complex-p direct (46/47).
- Snapshots (seahorse valley, `de_shading` on vs off): DE-off shows aliased
  salt-and-pepper speckle across the filament band; DE-on renders it as crisp
  anti-aliased dark filament lacework, with a clean solid-black interior (no
  periodicity artifacts). WASM lib still compiles clean.

M8 remaining (documented, not bugs):
- DE for the complex/fractional tier-B kernel (writes `de = 0` today): needs the
  `z^{p-1}` derivative via `exp((p-1)log z)` in floatexp.
- True per-iteration TDR chunking with persistent per-pixel floatexp state
  (ping-pong state textures across the three kernels) -- milestone-sized; the
  banded-submit approach bounds per-submit cost but not the worst single pixel.
- DE strength/curve is a fixed `clamp(de_px,0,1)`; a UI slider is future polish.

### M8 (superseded by "M8 DONE" above) — polish: distance-estimation shading,
periodicity/interior detection, adaptive max_iter, TDR iteration chunking,
screenshot/export.

## Status: colour palettes expanded (5 new cyclic builtins, verified)

Added five new aesthetically-distinct **cyclic** builtin palettes to
`src/color.rs`, wired into `builtins()` so they appear in the app's load
dropdown and are usable for free colour cycling (colour stays decoupled from
compute -- mu texture -> LUT, no re-solve). All are seamless (first stop ==
last stop in OKLab) so the offset cycles without a visible seam. Grounded in
established cyclic/perceptual colormap work (Kovesi CET-C, Karpov's cyclic-map
survey, the matplotlib magma/inferno lineage, Moreland diverging pairings):

- **Spectrum** -- full perceptual hue wheel at near-constant lightness,
  generated in OKLCh (`oklch_srgb` helper) and gamut-clamped to sRGB; the last
  stop repeats hue 0 so the wheel joins seamlessly.
- **Inferno** -- cyclic magma/inferno: near-black indigo -> purple -> crimson ->
  orange -> amber peak -> back to near-black.
- **Neon** -- cool aurora: deep teal -> green-cyan -> bright aqua -> orchid ->
  deep violet -> teal.
- **Cosmic** -- gold/deep-blue diverging pairing closed into a loop: navy ->
  royal blue -> periwinkle -> pale gold -> gold -> deep amber -> navy.
- **Contour** -- near-monochrome slate with a narrow symmetric bright cyan-white
  band at the midpoint, for crisp iso-iteration contours.

TDD (RED/GREEN via `cargo test`): RED#1 `builtins_expose_new_cyclic_palettes`
failed (only 4 builtins); RED#2 `cyclic_builtins_join_seamlessly` failed on
Spectrum (missing hue wrap -> endpoint OKLab differed); both GREEN after wiring
+ fixing. New tests: membership, cyclic continuity over all builtins, and
`palette_io::test_builtins_roundtrip_through_palettedoc` (JSON model round-trip);
the existing `all_builtins_bake_without_nan` auto-covers the new palettes
(finite across a 512-entry LUT).

Test count: **78 -> 81 unit** (+3) + 22 headless GPU, all green. No regression:
ember/ice/twilight and every golden/oracle test unchanged. Visual check:
gradient strips (tiled 2x -- seams invisible) and per-palette fractal renders
of the seahorse valley confirm each palette is distinct and reads well on real
geometry.

## Status: Audio DONE (generative pad driven by view state, verified pure synth)

Optional generative-audio "pad" that evolves with the view. **Default OFF**
(silent until toggled). Not in SPEC -- a self-contained, clearly-optional
feature. The DSP/mapping is pure and unit-tested; the device I/O is gated and
honestly un-verified headlessly (it would make sound / needs a browser).

**Architecture (split for testability):**
- `src/audio.rs` (new, pure -- no device, no platform deps; compiles on both
  targets): `ViewAudioState` (zoom_log10, palette_phase, reference_len,
  max_iter) -> `SynthParams::from_view` (deterministic mapping), and `Synth` --
  a tiny additive+subtractive pad (3 sine oscillators: root, detuned root,
  sub-octave -> one-pole low-pass -> master gain) with per-sample parameter
  smoothing and persistent oscillator/filter state so buffers join seamlessly.
  `encode_wav_mono` (native) hand-writes a 44-byte WAV header (no crate, like
  `export.rs`'s BMP writer). This module is where the TDD lives.
- `src/audio_engine.rs` (new, thin platform layer, cfg-split): **native** = a
  `cpal` output stream whose callback pulls from a shared `Arc<Mutex<Synth>>`
  (F32/I16/U16 formats); **wasm** = a Web Audio node graph (3 `OscillatorNode`s
  -> `BiquadFilterNode` low-pass -> `GainNode` -> destination) driven by the
  same `SynthParams::from_view` mapping via `AudioParam::set_target_at_time`.
  Both expose `new()->Option`, `set_enabled`, `update(ViewAudioState)`.
- `src/app.rs`: `audio: Option<AudioEngine>` + `audio_on` (default false);
  created once in `resumed`; UI checkbox "generative pad (key: a)" + the `a`
  key toggle; driven every frame from `view_audio_state()`; a debug-overlay
  line ("audio: off / on (NNN Hz) / unavailable").

**Mapping (KISS):** zoom depth -> fundamental (one octave lower every 3 decades,
clamped 27.5-880 Hz); palette phase (color_offset) -> low-pass cutoff (exp sweep
220-5000 Hz across one turn); reference-orbit busyness (reference_len/max_iter)
-> oscillator detune (up to 3%). Master gain 0.5 when on.

**Deps added:** `cpal = "0.18"` under the **native** target table only (wasm
never pulls it -- verified: the wasm build compiles clean). web-sys **feature
flags** added (AudioContext/BaseAudioContext/AudioContextState/AudioNode/
AudioParam/AudioDestinationNode/OscillatorNode/OscillatorType/GainNode/
BiquadFilterNode/BiquadFilterType) -- no new crate.

**TDD (cargo test, RED then GREEN) on the pure module:** stub `from_view`
(constants) + stub `render` (phase-resetting, 1.5x overshoot, ignores enabled)
-> 6 behaviour tests failed on real assertions (deep 220 !< shallow 220; cutoff
1000 !> 1000; detune 1 !> 1; sample 12 out of range 1.027; seam 0.956 click;
disabled not silent). Real impl -> all GREEN (0.02s):
- `test_from_view_deeper_zoom_lowers_base_pitch` -- guards zoom->pitch monotonic.
- `test_from_view_palette_phase_raises_cutoff` -- guards palette-phase->filter.
- `test_from_view_busier_orbit_increases_detune` -- guards orbit->detune.
- `test_render_samples_finite_and_in_range` -- guards NaN/clipping (finite, [-1,1]).
- `test_render_continuous_across_buffer_boundary` -- guards zipper/click (seam
  < 0.05 even with a large mid-stream target jump).
- `test_render_disabled_is_exact_silence` -- guards the OFF default (all zeros).
Plus `test_encode_wav_mono_has_valid_header` and `writes_wav_preview_sweep`
(dumps `tmp/audio_preview.wav`, 3s mono 16-bit 44.1kHz -- verified with Python's
`wave`; sanity waveform of the pad sweeping zoom + palette phase).

**Test counts:** 81 -> **89 unit** (+8 audio) + **22 GPU**, all green. No
regression (every prior oracle number unchanged). Native `cargo build --release`
and `cargo build --release --target wasm32-unknown-unknown --lib` both clean.

**NOT verifiable headlessly (honest gap):** actual sound output. The cpal output
stream (native) and the Web Audio graph (in-browser) touch real hardware / need
a browser gesture to start -- they cannot be exercised in a headless session
without making noise or a WebGPU/Web Audio browser. Only the pure synth (mapping
+ sample generation, the entire DSP) is unit-tested; the platform layer has
compile-only evidence (both builds clean). The WAV dump is the headless proxy
for the generated waveform.

## Status: Formulas Tier 4 DONE (SinZ + ExpZ transcendental, DIRECT-tier gallery mode, oracle-validated)

FORMULAS.md Tier 4 transcendental maps, shipped as **direct tier (A) "gallery
mode" only** -- NO deep zoom, by design (FORMULAS.md Tier 4: the orbit is
unbounded and there is no finite `|z|>R` escape radius, so perturbation deep zoom
does not apply). Both are pinned to tier A at every zoom via
`has_deep_zoom()=false` (same gate as the Tier 3 rational maps). All prior
formulas + the Mandelbrot default stay byte-unchanged (escape/abs/phoenix/poly/
nova/magnet kernels and the shade path untouched). Full suite green.

### What was added
- **SinZ (id 11)**: `z -> c*sin(z)`, `z_0 = pi/2` (the critical point of `sin`,
  where `cos = 0`) -- the standard sine parameter plane.
- **ExpZ (id 12)**: `z -> c*exp(z)`, `z_0 = 0` (the asymptotic value) -- the
  classic exponential map.

### Transcendental bailout + count formula (documented)
There is no `|z|>R` escape radius, so escape is detected on the direction each
map blows up:
- **SinZ**: `sin`/`cos` grow like `e^|Im z|`, so bail when `|Im z| > 50`.
- **ExpZ**: `exp` grows in the real direction, so bail when `Re z > 50`.

`50` is well below the `f32` overflow of the next iterate (`e^50 ~ 5e21`, times
`|c|`, stays under `f32::MAX ~ 3.4e38`), so no NaN/Inf. Exact smooth-escape is
not well-defined for transcendental maps, so the colour count is a **continuous
crossing count**: track the boundary value (`|Im z|` / `Re z`) of the previous
and current iterate; on crossing threshold `R`, `mu = i + clamp((R - prev)/(cur -
prev), 0, 1)`. Interior / never-crossing -> `MU_INTERIOR` (black). Encoded into
the single `mu` scalar, so `shade.wgsl` is untouched. New f32 complex primitives
in WGSL: `csin(z) = (sin x cosh y, cos x sinh y)`, `cexp(z) = e^x (cos y, sin y)`
(cosh/sinh from `exp`); mirrored on the CPU oracle by `hp_csin`/`hp_cexp` built
from astro-float `sin`/`cos`/`exp`.

### Verification
- **Oracle path** (f32 GPU direct kernel vs BigFloat CPU oracle, 48x48 grid,
  max_iter 200): SinZ class agreement (escaped vs interior) **256/256 (100%)**,
  early escapers (count<8) **216/216** within 1.0 (worst 0.0089); ExpZ class
  **254/256 (99.2%)**, early **29/29** matched (worst 0.0006). Transcendental
  maps are chaotic/expanding, so f32 vs f64 orbits diverge for deep escapers --
  count agreement is validated on early escapers; deep pixels are covered by the
  near-perfect classification agreement.
- **No regression**: full suite green -- **114 unit** (was 107) **+ 35 GPU** (was
  32), 0 failures. New: 1 formula-enum Tier-4 guard, 6 reference oracle tests
  (escape/interior/grid-structure per map), 3 GPU tests (2 oracle-agreement + 1
  render-structure). All prior tests unchanged and green (other formulas
  byte-identical).
- **Visual** (`FORMULA=sinz|expz snapshot`, 1280x960, inspected): sinz renders
  the classic sine parameter plane -- a periodic row of black interior bulbs
  along the real axis with symmetric radiating lightning filigree; expz renders
  the classic exponential map -- a large black bounded region with an intricate
  fractal boundary and a feathered exponential cascade of banded plumes.

### Files changed (Tier 4)
`src/formula.rs` (SinZ/ExpZ variants + id/flags/label/ALL[13] + `has_deep_zoom`
false + 1 guard test), `src/reference.rs` (`hp_csin`/`hp_cexp`, `sinz_mu_hp`/
`expz_mu_hp` oracles routed at top of `smooth_mu_hp`, `trans_cross_frac`, Tier 4
bailout constants + 6 tests), `shaders/solve.wgsl` (`csin`/`cexp`/
`trans_cross_frac` + `solve_direct_sinz`/`solve_direct_expz` + fs_main tier-A
routes 11u/12u), `src/bin/snapshot.rs` (sinz/expz cases), `tests/render.rs` (3
tests). `renderer.rs`/`headless.rs` unchanged -- the existing `has_deep_zoom()`
tier gate auto-pins both to tier A. `ReferenceOrbit::compute` unchanged (tier A
never uploads an orbit for these, same as Nova/Magnet).

## Status: Formulas Tier 3 PARTIAL (Nova + Magnet, direct-tier root-convergence, oracle-validated; tier-B deep zoom descoped)

FORMULAS.md Tier 3 research-grade rational maps, shipped on the **direct tier (A)
only**, oracle-validated. All Tier 1-2 formulas + the Mandelbrot default stay
byte-unchanged (escape kernels and the shade path untouched). Full suite green:
107 unit (was 101) + 32 GPU (was 29), 0 failures.

### What was added

- **Nova / relaxed Newton** `z -> z - (z^3 - 1)/(3 z^2) + c`, `z_0 = 1` (p=3, a=1),
  id 9. A *rational root-basin* map: no escape radius. The orbit converges to a
  `c`-shifted cube root of unity; the pixel is coloured by **which root + a smooth
  convergence count**. Kernel `solve_direct_nova` (f32) + oracle `nova_mu_hp`
  (BigFloat).
- **Magnet I** `z -> ((z^2 + c - 1)/(2 z + c - 2))^2`, `z_0 = 0`, id 10. A rational
  convergence map: colours by the smooth count of the first stopping event
  (converge to a fixed point OR escape). Kernel `solve_direct_magnet` + oracle
  `magnet_mu_hp`.

### Root-convergence colouring (what it required, and how it stays localized)

The shade pass maps a single scalar `mu` through the palette LUT via
`fract(mu*density + offset)`, and `shade.wgsl` has no `formula` field. To add
root-basin colouring **without touching shade or the mu semantics of any escape
formula**, everything is encoded into that one `mu` scalar inside the Tier 3
kernels + their oracle:

- **Nova**: `mu = root_index + sub`, where `root_index in {0,1,2}` is the nearest
  cube root of unity by angle (the integer part selects the basin's palette band)
  and `sub = smooth_n/(smooth_n + K)` in `[0,1)` is the squashed smooth convergence
  count (the fractional part is the watercolour gradient + the laced filaments).
  The snapshot renders Nova with `color_density = 1/3` so the three root bands tile
  the palette into three distinct petals. `smooth_n` uses a log-linear crossing
  interpolation (`conv_frac`) of the `|z_{n+1}-z_n|^2` convergence threshold.
- **Magnet**: `mu` = continuous count of whichever stopping event fires first
  (convergence via `conv_frac`, or escape via the existing `smooth_mu` base 2).
- Non-convergence / pole / max_iter -> `MU_INTERIOR` (black), matching the existing
  interior sentinel. Both maps are *rational*, so the denominator is pole-guarded
  (`|denom|^2 < POLE_EPS2` -> black) to avoid divide-by-~0 blowup.
- The oracle branches at the **top** of `smooth_mu_hp` (`Nova`/`Magnet` -> dedicated
  functions), so the escape path is byte-identical for every other formula.
- New shared helpers: `cdiv_f32` (WGSL), `hp_cdiv` + `conv_frac` + `nova_root_index`
  (Rust). Constants `CONV_EPS2 / POLE_EPS2 / NOVA_SQUASH_K` mirrored WGSL<->Rust.

### Direct-tier pinning (no tier-B kernel)

New `Formula::has_deep_zoom()` returns `false` for Nova/Magnet; the auto-tier sites
in `headless.rs` and `renderer.rs` pin them to `Tier::Direct` at every zoom, so a
deep zoom stays correct f32 rather than falling through to the abs-fold tier-B
kernel (which would iterate the wrong map).

### Verification

- CPU oracle (5 tests): Nova converges instantly at c=0 to root 0; a c-grid sweep
  populates all three root basins {0,1,2} (>200 converged); Magnet finds >50
  convergent-bulb pixels; too-few-iters -> None. (Finding: Magnet's z=1 fixed point
  is *parabolic* on the body boundary (c=0), converging only sub-linearly, so it
  reads as interior/black there -- correct.)
- GPU-vs-oracle (256-pt grid, f32 vs BigFloat): **Nova** class 256/256, root basin
  253/253 (100%), sub-count within 0.1 on 253/253, worst sub-diff 0.0087.
  **Magnet** class 256/256, smooth count within 2.0 iters on 234/238 (98.3%),
  worst 34.9 (a few chaotic slow-converging/escaping boundary pixels -- the
  expected f32 boundary-resolution limit).
- Structure tests: Nova + Magnet render >=4 distinct palette regions end-to-end.
- Snapshots eyeballed: `FORMULA=nova` -> three coloured root petals laced with
  fractal filaments + pole-dots; `FORMULA=magnet` -> metallic concentric
  convergence bulbs ringed by a fractal boundary of miniature bulbs.

### Tier-B deep zoom: DESCOPED (Tier 3 remaining)

Deep-zoom perturbation for the rational maps was **not** shipped, by design. The
existing tier-B machinery assumes escaping / bounded-chaotic reference orbits with
a finite escape radius; Nova/Magnet are convergence maps (no escape radius) whose
reference orbit converges to a near-constant fixed point, so the delta recurrence,
rebasing, and Pauldelbrot glitch criteria do not transfer -- and the Nova reference
passes through poles (`z -> 0`) needing guarding. A correct tier-B needs a
fundamentally different perturbation formulation (division-in-delta around a
convergent orbit), which is genuine research-grade work. Left as **Tier 3
remaining (tier-B deep zoom)**. The direct tier holds structure comfortably to the
usual `~1e5` f32 limit, which is where these maps' aesthetic lives.

### Files changed (Tier 3)

`src/formula.rs` (Nova/Magnet variants, ids 9/10, `has_deep_zoom`, `ALL`, labels,
`tier3_rational_maps_are_direct_only` test), `src/reference.rs` (`hp_cdiv`,
`conv_frac`, `nova_root_index`, `nova_mu_hp`, `magnet_mu_hp` + `smooth_mu_hp`
branch + Tier 3 constants + 5 tests), `shaders/solve.wgsl` (`cdiv_f32`,
`conv_frac`, `solve_direct_nova`, `solve_direct_magnet`, fs_main routing, mirrored
constants), `src/headless.rs` + `src/renderer.rs` (direct-tier pin),
`src/bin/snapshot.rs` (nova/magnet framings + Nova density 1/3), `tests/render.rs`
(`nova_direct_matches_hp_oracle`, `magnet_direct_matches_hp_oracle`,
`rational_maps_render_structure`).

---

## Status: Formulas Tier 2 DONE (Phoenix + lacunary cubic, deep-zoomable, oracle-validated)

FORMULAS.md Tier 2: two new deep-zoomable, oracle-validated families on the Tier 1
`Formula` seam. Mandelbrot power map (default) + the Tier 1 abs-family stay
byte-unchanged (all 98 prior unit + 26 GPU tests still green).

### What was added

- **Phoenix** `z_{n+1} = z_n^2 + c + p*z_{n-1}` (Ushiki), id 7. Second-order: the
  reference orbit carries the previous term `Z_{n-1}`, and the perturbation delta
  is the coupled `d' = 2*Z_m*d + d^2 + dc + p*d_prev` (the `p*Z_{n-1}` term cancels
  against the reference recurrence, so it needs only `Z_m` + the local `d`, `d_prev`
  -- cancellation-free). The Phoenix complex constant `p` **reuses the existing
  `p_re`/`p_im` uniform fields** (the `z^p` power, unused for a fixed-degree-2 map).
  Deep-zoom rebase is the two-term analogue: when `|Z_m + d| < |d|`, re-anchor BOTH
  deltas to `Z_0 = 0 / Z_{-1} = 0` (`d <- Z_m+d`, `d_prev <- Z_{m-1}+d_prev`), which
  needs `Z_{m-1}`.
- **Lacunary cubic** `z -> z^2 + k*z^3 + c`, `k = POLY_K = 1.0` (fixed; no DSL), id
  8. Holomorphic degree 3; delta is the binomial sum `d' = (2Z+3kZ^2)d +
  (1+3kZ)d^2 + k d^3 + dc`. `smooth_mu` base 3.

### Two-term storage (how)

No new buffer/crate. `ReferenceOrbit` gained `z_prev_re/z_prev_im` (populated only
for Phoenix; `z_prev[n] = Z_{n-1}`, `Z_{-1}=0`) + `as_zprev_df_quads()` +
`second_buffer_quads(formula)`. Phoenix uploads `Z_{n-1}` into the **existing second
GPU buffer** (`reference_p` binding, `Z_n^p` for the power map, unused otherwise);
the shader reads it via `ref_zpow_fec(m) = Z_{m-1}` only at rebase. `Formula::smooth_base(p_re)`
centralises the colouring degree (power->Re(p), cubic->3, else 2).

### Files changed

`src/formula.rs` (variants 7/8, `id`/`flags`/`label`/`ALL`, `smooth_base`, `POLY_K`),
`src/reference.rs` (`compute` + `smooth_mu_hp` Phoenix/cubic steps with `z_prev`
tracking, `hp_phoenix_step`/`hp_poly_step`, `z_prev_*` fields + upload methods),
`shaders/solve.wgsl` (tier-A `solve_direct_phoenix`/`solve_direct_poly`, tier-B
`solve_perturb_phoenix`/`solve_perturb_poly`, routing in `fs_main`, `POLY_K`),
`src/renderer.rs` + `src/headless.rs` (route the second buffer via
`second_buffer_quads`), `src/bin/snapshot.rs` (`FORMULA=phoenix|cubic` + Phoenix `p`),
`src/series.rs` (decline test extended), tests in `formula.rs`/`reference.rs`/`tests/render.rs`.

### Verification

- Deep-zoom GPU tier-B vs BigFloat CPU oracle at **1e5 zoom** (past the f32 tier-A
  limit), coarse 8x8 grid: **Phoenix** class_ok 64/64, escaped 64, close(<1.0) 64/64,
  worst mu diff **0.000**; **cubic** class_ok 64/64, escaped 64, close 64/64, worst
  **0.000**. Windows chosen just outside the body boundary (fully escaping ~37-175
  iters) so escapes resolve exactly -- isolating delta correctness.
- Phoenix tier-A-vs-tier-B moderate (30x boundary straddle): class_frac 0.0112 (<2%).
- CPU known-orbit tests (Phoenix Z3 where `p*Z_{n-1}` first bites; cubic z^3 term).
- RED evidence: dropping `p*d_prev` from the Phoenix delta -> oracle close 52/64
  (81%), worst 1.906 (fails); restored -> 0.000. The coupled term is guarded.
- Full suite: **101 unit + 29 GPU tests pass** (was 98 + 26; +3/+3). No regressions;
  Mandelbrot + Tier 1 unchanged. Phoenix snapshot viewed (feathery flame body).

### Descopes (KISS)

- Series approximation (tier C) **declines** for both (Phoenix needs a matrix
  recurrence; cubic has no coefficient path) -- plain tier B runs. Guarded by
  `series::tests::for_view_declines_abs_formula`.
- DE shading not tracked for either (write de = 0), as with the Tier 1 abs-family.
- Cubic `k` is a single fixed constant; no general-polynomial DSL.
- Tier-2 direct/perturb kernels use max-iter interior detection (no periodicity
  short-cut) to stay bit-consistent with the oracle (which also runs to max_iter).

---

## Status: Formulas Tier 1 DONE (Burning Ship, Tricorn, abs-family + the `Formula` seam, verified)

FORMULAS.md Tier 1: three new deep-zoomable, oracle-validated fractal families,
plus the `Formula` enum seam that Tiers 2-4 will extend. The Mandelbrot/multibrot
power map `z -> z^p + c` stays the default and is byte-unchanged.

### The `Formula` enum seam (for the next agent)

`src/formula.rs` -- `Formula` enum, the exact analogue of the M6a `p_re/p_im`
plumbing. Seven variants (`id()` = the GPU discriminant, `PowerMandelbrot` = 0 =
default): `PowerMandelbrot`, `BurningShip`, `Tricorn`, `Celtic`, `Buffalo`,
`Heart`, `Perpendicular`. It flows:

- `RenderParams.formula` (default `PowerMandelbrot`)
- -> `Uniforms.formula: u32` (+ `fpad: [u32;3]`; the uniform grew **144 -> 160
  bytes**, a new 16-byte block at offset 64 so the `sa_*` `vec4` blocks stay
  16-aligned; `shaders/solve.wgsl` mirrors it, `shade.wgsl` needs no change as it
  reads only up to `de_shading`).
- -> `SolveKey.formula` (a formula change forces an orbit recompute + re-solve).
- -> `ReferenceOrbit::compute(.., formula)` and `smooth_mu_hp(.., formula)` (the
  oracle) -- both iterate `hp_quad_step` (folded BigFloat quadratic) for the
  non-power variants, the existing `z^p` path otherwise.
- -> `SeriesApprox::for_view(.., formula)` -- declines for every non-power formula
  (abs-folds are non-holomorphic; no finite-order series).
- -> `shaders/solve.wgsl`: `fs_main` routes `u.formula != 0` to the folded
  kernels. Tier A: `solve_direct` gets a `quad_step_f32` branch. Tier B: the new
  `solve_perturb_absquad`.

**To add a formula:** add a variant + its `id()` + its `flags()` (`fold_x,
fold_y, abs_re, neg_im`) in `formula.rs`, mirror the id/flag decode in
`solve.wgsl` (`fold_x_of` etc.), and add the CPU step in `hp_quad_step`. Rational
maps (Nova/Magnet, Tier 3) will need a different kernel (division in the delta).

### The abs-family, defined (Munafo / Kalles Fraktaler naming)

Writing `z=(x,y)`, `z^2 = (x^2-y^2, 2xy)`. Folding the input with `abs` never
changes `x^2-y^2` (a square is sign-blind), so the **real** output is always
`x^2-y^2` (optionally `abs`'d) and the fold reshapes only the imaginary cross
term `2*u*v`, optionally negated:

```text
BurningShip    rx = x^2-y^2,    ry =  2|x||y|
Tricorn        rx = x^2-y^2,    ry = -2 x  y    (conj(z)^2)
Celtic         rx = |x^2-y^2|,  ry =  2 x  y
Buffalo        rx = |x^2-y^2|,  ry =  2|x||y|
Heart          rx = x^2-y^2,    ry =  2|x| y
Perpendicular  rx = x^2-y^2,    ry =  2 x |y|
```

### Perturbation delta (the subtlety FORMULAS.md flagged)

The folded maps are non-holomorphic (no complex-derivative delta), but still
piecewise the quadratic, so the delta is cancellation-free once each folded
component's delta carries the reference component's sign:

- Folded input delta `du = |Zx+dx| - |Zx|`, computed as `sign(Zx)*dx` while no
  sign flip (cancellation-free), and as the exact `|Zx+dx|-|Zx|` on a flip (the
  regime rebasing then handles). Same for `dv`, and for `abs_re` against
  `Zx^2-Zy^2`.
- Real delta `2 Zx dx + dx^2 - 2 Zy dy - dy^2`; imag delta `2(U dv + V du + du
  dv)` (`U/V` the folded reference components), negated for `neg_im`.
- Rebasing works unchanged because `g(0)=0` for every fold, so a post-rebase step
  (`Z_m=0`) degenerates to `g(d)+dc`. All arithmetic is the existing floatexp
  `fe_*`/`df_*` suite -- **no new numeric types**. New FE helpers: `fe_abs`,
  `fe_same_sign`, `fe_copysign_from`.

### Files changed

- `src/formula.rs` (new): the enum + `id`/`flags`/`is_power`/`label`/`ALL`.
- `src/reference.rs`: `bf_abs`, `hp_quad_step`; `compute`/`smooth_mu_hp` take
  `formula` (non-power -> folded step, base 2).
- `src/series.rs`: `for_view` takes `formula`, declines non-power.
- `src/renderer.rs`: `RenderParams.formula`; `Uniforms.formula`+`fpad`
  (144->160B); `SolveKey.formula`; `render()` threads it.
- `shaders/solve.wgsl`: `formula`+pad in `Uniforms`; `fold_*_of`/`quad_step_f32`;
  `solve_direct` folded branch; `solve_perturb_absquad`; `fs_main` routing.
- `src/headless.rs`: threads `params.formula` into `compute`/`for_view`.
- `src/app.rs`: formula `ComboBox` + debug-overlay line.
- `src/bin/snapshot.rs`: `FORMULA` env var (mandelbrot|burningship|tricorn|
  celtic|buffalo|heart|perpendicular) with per-formula framing.
- `tests/render.rs`: 4 GPU tests (see below).

### Verification (98 unit + 26 headless GPU, all green)

- Unit (+9): `formula::*` (ids unique, flags match named folds, default = power);
  `reference::{burning_ship,tricorn,celtic}_orbit_known_values` (hand-computed
  Z1..Z3 pin `hp_quad_step`); `abs_formulas_diverge_from_mandelbrot_orbit` (each
  fold's Z2 differs from Mandelbrot at a trigger centre = CPU reference for the
  abs-family); `series::for_view_declines_abs_formula`.
- **Tricorn** 1e6 oracle (off-axis, conj active): class 64/64, **61/64 close
  (<1.0), worst 191** vs the BigFloat oracle.
- **Burning Ship** 1e5 oracle (off-axis, fold active): class 64/64, **54/64 close
  (<1.0), worst 59**. The looser close threshold (>=80%) is honest: fold-active
  regions have a higher Lyapunov exponent, so the ~48-bit double-float delta
  burns out on the slowest boundary pixels -- the same limit as Mandelbrot's p2
  1e8 test (60/64), more prevalent here. Confirmed a precision limit not a bug:
  the CPU f64 mirror has fewer outliers at the identical point.
- Burning Ship tier-A-vs-tier-B moderate (~30x): class_frac **0.0001** (set
  membership agrees ~99.99%); colour mean_diff 25.9 (looser than Mandelbrot's,
  because f32 tier-A rounds the chaotic count coarsely -- tier B is exact per the
  oracle test).
- `abs_family_renders_structure`: all six abs formulas render a real
  interior/exterior mix end-to-end (not uniform/NaN).
- **TDD RED evidence:** disabling the abs kernel routing (folded delta -> plain
  z^2) drops the Burning Ship oracle to **5/64** and Tricorn to **6/64** -- the
  fold is essential and the folded kernel is doing the work. GREEN restores 54/64
  and 61/64.
- **No regression:** every prior oracle number unchanged at original tolerances
  (p2 1e8 60/64 worst 51.248, p2 1e50 64/64, p3 1e8 64/64, SA p2/p3, frac-p2.5,
  complex-p, DE, glitch, chunk). Mandelbrot default path byte-identical:
  `formula=0` skips every new branch; `solve_direct`'s `base`/`track_de` reduce
  to the old values when `is_abs=false`.
- **Snapshots looked at** (`tmp/`, throwaway): Burning Ship shows the broken-
  symmetry body with a smooth upper edge and jagged filament antennae below (vs
  Mandelbrot's symmetry); Tricorn shows the classic 3-fold three-cusped scalloped
  shape; Celtic shows the sharp `|x^2-y^2|` real-axis cusp with the mirrored
  filament side. All distinct, correct, not garbage.

### Descoped / residual (documented, not bugs)

- **Series approximation for the abs-family:** not applicable (non-holomorphic;
  no finite-order series in `dc`). `for_view` declines; only the power map gets
  tier C. This matches FORMULAS.md ("M7 applies to the pure-polynomial ones").
- **DE (distance estimate) for the abs kernels:** writes `de = 0` (shade guards
  `de_px > 0`, so images are unaffected). The abs Jacobian differs from the
  holomorphic `p z^{p-1}` derivative; deferred (same status as the complex-p
  kernel's DE).
- **Extreme-depth burning-ship boundary pixels** escape after thousands of
  iterations, below the double-float delta's ~48-bit resolution (triple-float,
  SPEC 7.4, would lift it). Test windows are chosen where escapes resolve.

## House rules (from user CLAUDE.md)

- KISS/YAGNI; stdlib first; type hints; no non-ASCII in source.
- TDD: red/green/refactor; `cargo test` must pass before "done".
- No package installs / new crates without confirmation.
- Change only what's asked; no unprompted refactors.
- Don't mark tasks complete unless tests pass and behaviour is demonstrated.
