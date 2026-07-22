# Sekino Color Schemes

**Requirement**: Implement the coloring schemes from sekinoworld.com/fractal/coloring.htm (ColorUp/ColorDn/ColorWave/ColorWave6, black-white divergence, red-blue convergence) as builtin palettes.

**Started**: 2026-07-19
**Last updated**: 2026-07-22
**Branch**: sekino-color-schemes

## Files involved



- CLAUDE.md
- TODO.md
- shaders/solve.wgsl
- src/app.rs
- src/bin/snapshot.rs
- src/color.rs
- src/headless.rs
- src/reference.rs
- src/renderer.rs
- src/series.rs
- tests/render.rs

## History

- 2026-07-22 `9631922` — Rebase Nova/Magnet deltas, band solve pass, stub reference selection
  - CLAUDE.md
  - TODO.md
  - shaders/solve.wgsl
  - src/app.rs
  - src/headless.rs
  - src/reference.rs
  - src/renderer.rs
  - src/series.rs
  - tests/render.rs

- 2026-07-19 `30f3e91` — Add Sekino coloring schemes as builtin palettes
  - src/app.rs
  - src/bin/snapshot.rs
  - src/color.rs
