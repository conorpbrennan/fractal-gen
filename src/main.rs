//! Native desktop entry point. The app itself lives in `fractal_gen::app` so the
//! browser build (wasm cdylib) can drive the same event loop.

fn main() {
    fractal_gen::app::run();
}
