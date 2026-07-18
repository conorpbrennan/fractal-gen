//! fractal-gen core library. Exposes the view math, colour system, GPU
//! renderer, and a headless render path used for golden-image tests.

pub mod app;
pub mod audio;
pub mod audio_engine;
pub mod caps;
pub mod color;
pub mod export;
pub mod formula;
// Offscreen render path: used by native tests and the `snapshot` bin; its
// blocking wgpu init (pollster) has no browser equivalent.
#[cfg(not(target_arch = "wasm32"))]
pub mod headless;
pub mod palette_io;
pub mod persist;
pub mod reference;
pub mod renderer;
pub mod series;
pub mod view;
