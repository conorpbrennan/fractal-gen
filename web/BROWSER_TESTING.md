# Manual browser validation (M5 live WebGPU)

The wasm build, bindings, native test suite, and shared numerics are verified
headlessly (see TODO.md M5 entry). The remaining M5 work is **live in-browser
WebGPU validation**, which cannot be observed in a headless session -- it needs
a real WebGPU browser rendering to a canvas. This file is the exact procedure a
human runs in a browser and the checklist of what to look for.

Nothing below has been executed in a browser. Treat every item as UNVERIFIED
until a human confirms it.

## Prerequisites

- **Browser**: Chrome or Edge 113+ (WebGPU on by default). Firefox needs WebGPU
  explicitly enabled (`dom.webgpu.enabled` in `about:config`, Nightly/recent) --
  optional, WebGPU support there is still partial.
- WebGPU requires a **secure context**; `http://localhost` counts, so a plain
  local HTTP server is fine (no TLS needed).
- A GPU/driver with a working WebGPU backend. On Windows this is usually the
  D3D12 path; if the canvas stays black check `chrome://gpu` -> "WebGPU" reports
  hardware-accelerated, not "Disabled"/"Software".

## Build and serve

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /c/Users/cbrennan.AMERICAS/Workspace/fractal-gen
bash web/build.sh                    # -> web/pkg/fractal_gen.js + fractal_gen_bg.wasm (~3.8 MB)
python -m http.server -d web 8000    # serve web/ (py313 env)
```

Open <http://localhost:8000/> in the WebGPU browser. Keep the browser
**DevTools console open** (F12) for the whole session -- panics and logs are
forwarded there via `console_error_panic_hook` + `console_log`.

## What the page does

`web/index.html` imports the default `init` export from `pkg/fractal_gen.js`
and calls it. The wasm module's `#[wasm_bindgen(start)] start()` runs
automatically once init resolves: it installs the panic hook + console logger,
creates a winit event loop, appends a `<canvas>` to `<body>`, and drives the
same `App` used natively via `requestAnimationFrame`. The "Loading
fractal-gen (WebGPU)..." overlay is removed on success; on failure it is
replaced with an error string (also logged to the console).

## Controls (identical to native, except screenshot)

- Mouse wheel: zoom to cursor
- Left-drag: pan
- Right-drag: aspect-locked zoom rectangle (drag must exceed ~6 px on both axes;
  a white translucent box previews it, released box fills the view)
- `space`: pause/resume colour cycling
- `[` / `]`: cycle speed down / up
- `+`: double max_iter; `-`: halve max_iter; `Ctrl`+`-`: zoom out (centered)
- `r`: reset view
- `s` (screenshot / BMP export): **NATIVE ONLY** -- it is `#[cfg(not(wasm32))]`
  and does not exist in the browser build. Do NOT test it in the browser; there
  is intentionally no browser screenshot key.

The egui side panel ("fractal-gen", left) holds: a Debug section, Fractal power
controls, Colour controls, the palette-stop editor, and Save/Load. Pointer and
keyboard events over the panel are consumed by egui and must NOT move the
fractal.

## Checklist

For each item: what to do, what "pass" looks like, and known risk.

### 1. Boot / canvas surface
- **Do**: load the page.
- **Pass**: the "Loading..." text disappears; a canvas fills the viewport and
  renders the Mandelbrot set (`z^2+c`) with smooth OKLab colour bands; the egui
  panel is drawn on the left; colours cycle slowly by default.
- **Risk**: black canvas or an error overlay = WebGPU unavailable or adapter
  request failed. Check `chrome://gpu` and the console. `preferred_backends()`
  is `BROWSER_WEBGPU` only (WebGL2 is intentionally excluded), so a
  WebGPU-less browser fails loudly rather than silently degrading -- that is
  expected behaviour, not a bug.

### 2. mu texture format under WebGPU (SPEC 7.4 / M8)
- **Do**: just confirm item 1 renders correctly.
- **Pass**: the fractal image is correct (no all-black, no garbage, no validation
  errors in the console).
- **Risk (primary WebGPU-specific risk)**: the intermediate `mu` texture is
  `Rgba32Float` (widened in M8 for DE + glitch instrumentation). It is used as a
  RENDER_ATTACHMENT and read in the shade pass via `textureLoad` with
  `sample_type: Float { filterable: false }` -- i.e. it is never filtered, so
  the `float32-filterable` feature is NOT required. Rendering to a 32-bit float
  colour attachment is core WebGPU, so this should work, but WebGPU
  implementations are stricter than native wgpu about texture-format capability
  flags. If the console shows a validation error mentioning `rgba32float`,
  `RENDER_ATTACHMENT`, or `TEXTURE_BINDING`, that is the risk materialising and
  must be reported (it would not have surfaced on the native Vulkan/DX12 path).

### 3. Input: wheel zoom / pan / rect-zoom
- **Do**: wheel-zoom into a boundary filament; left-drag to pan; right-drag a
  box to zoom.
- **Pass**: wheel zooms toward the cursor; pan tracks the pointer 1:1; the
  right-drag preview box is aspect-locked and the released box fills the view;
  new detail resolves after each move (a re-solve fires on geometry change).
- **Risk**: high-DPI canvas scaling -- if zoom/pan feel offset from the cursor,
  the device-pixel-ratio (`pixels_per_point`) path differs from native. The
  zoom-rect overlay divides by `pixels_per_point`; verify the box sits under the
  pointer.

### 4. egui overlay + event consumption
- **Do**: interact with the panel (drag sliders, click buttons); move the
  pointer over the panel.
- **Pass**: the panel renders and is interactive; dragging a slider or clicking
  in the panel does NOT pan/zoom the fractal underneath.
- **Risk**: egui-winit on wasm has its own text/clipboard paths; the wasm build
  disables `arboard` (native clipboard) via `default-features = false`, so
  clipboard paste into the name field may be a no-op -- acceptable, not a
  failure.

### 5. Debug overlay values
- **Do**: expand "Debug".
- **Pass**: shows `adapter:` (a real WebGPU adapter name, e.g. an ANGLE/D3D12 or
  vendor string), `backend:` reports `BrowserWebGpu`, `shader_f64: false`
  (expected -- WebGPU has no f64), `profile: DoubleFloat / Compute`, plus tier,
  zoom, precision bits, max_iter, power, ref-orbit length, glitches, and fps.
- **Risk**: `glitches:` is read via `read_glitch_count`, which on the browser is
  behind `#[cfg(not(wasm32))]` and thus NOT read on web -- the overlay line only
  appears when a native readback ran. On web the `glitches:` value stays at its
  initial 0. That is expected; do not treat a static 0 as a pass/fail signal on
  web.

### 6. Palette editor + the 5 new cyclic builtins
- **Do**: open the "load" combo box.
- **Pass**: it lists all 9 builtins as `[builtin] <name>`: Aurora, Ember, Ice,
  Twilight, and the five new cyclic palettes **Spectrum, Inferno, Neon, Cosmic,
  Contour**. Selecting each recolours the fractal immediately (no re-solve --
  colour is decoupled). Each new palette is visibly distinct; with cycling on,
  none shows a hard seam (they are seamless in OKLab).
- **Do**: edit stops (move a position slider, change a colour, add/remove a
  stop), toggle "cyclic".
- **Pass**: the LUT re-bakes and the image recolours live; removing a stop is
  blocked below 2 stops.
- **Risk**: none WebGPU-specific; the LUT is `Rgba8UnormSrgb` (filterable
  everywhere).

### 7. Save / load via localStorage
- **Do**: type a name, click **Save**; reload the page; open the load combo.
- **Pass**: after save, a status line reads `saved <name>`; after reload the
  saved name appears in the load list (below the builtins) and loading it
  restores the palette + density. In DevTools -> Application -> Local Storage ->
  `http://localhost:8000`, a key `fractal-palette:<name>` holds the JSON doc.
- **Risk**: localStorage disabled (private mode / blocked cookies) -> save
  returns an error status ("localStorage ..."). The wasm `persist` backend is
  synchronous localStorage keyed by `fractal-palette:`; there is no filesystem
  fallback on web.

### 8. DE-shading checkbox (M8)
- **Do**: zoom to a boundary region; toggle "distance-estimate shading".
- **Pass**: OFF shows aliased salt-and-pepper speckle across the filament band;
  ON renders crisp anti-aliased dark filament lacework with a clean solid
  interior. Toggling forces a re-solve (it is part of `SolveKey`).
- **Risk**: none WebGPU-specific beyond item 2 (DE rides in the `mu.y` channel of
  the same Rgba32Float target).

### 9. Adaptive max_iter (M8)
- **Do**: zoom deep and watch the Debug `max_iter` line.
- **Pass**: `max_iter` floors upward as zoom increases (256 + 320*zoom_log10,
  capped at 2^20) and never shrinks on its own; `+` can still raise it further.

### 10. Deep-zoom banding -- SPEC 15 open question (KEY VALIDATION)
- **Do**: zoom progressively deeper (past ~1e5 to enter tier B, then toward
  ~1e10, ~1e15, ~1e20, ~1e30 and beyond). Watch the Debug tier flip to
  "B (perturbation)" and the precision-bits climb.
- **Pass**: structure stays crisp and continuous (seahorse spirals, branching
  filaments) with no coarse stair-step/quantisation banding, matching what the
  native double-float path produces at the same depth.
- **Risk (the open SPEC 15 question)**: browser f32/double-float mantissa may
  band at extreme depth *even though the same code is clean natively*, because a
  WebGPU implementation may compile f32 with different rounding / no FMA / more
  aggressive fast-math than the native Vulkan/DX12 backend. If banding appears,
  **record the zoom depth (Debug `zoom: 10^N`) at which it first shows** -- that
  number decides the SPEC 15 resolution: either cap web zoom below that depth or
  implement the triple-float mantissa (SPEC 7.4, no kernel exists yet). This is
  the single most important browser observation to capture.

### 11. TDR / watchdog stability (SPEC 7.5)
- **Do**: sit at a deep zoom with a high max_iter and let it re-solve a few
  times; pan around.
- **Pass**: no browser "page unresponsive" prompt, no lost-context / device-loss
  error in the console. The solve is banded across submits to stay under the
  watchdog.
- **Risk**: browser GPU-process watchdogs can be tighter than the Windows TDR.
  The current banding bounds per-submit cost but not the worst single pixel's
  iteration count; if a context-loss occurs at extreme depth/iter, note the
  depth + max_iter -- that is the "true per-iteration chunking" item still open
  in M8.

### 12. Power p controls
- **Do**: use the quick 2/3/4/5 buttons and the Re/Im drag values.
- **Pass**: integer p renders the corresponding multibrot and still deep-zooms
  (tier B); fractional/complex p renders correctly on the moderate-zoom tier.
  Branch-cut seams for complex p are real image discontinuities, not glitches.

## Reporting

For each item record pass/fail and, on any failure, the exact console
message + the Debug overlay state (tier, zoom, max_iter, adapter). The two
highest-value observations are item 2 (Rgba32Float acceptance under WebGPU) and
item 10 (SPEC 15 banding depth). Feed both back into TODO.md.
