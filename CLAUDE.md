# fractal-gen — project instructions

## Generated images go in `tmp/`

All generated image artifacts — snapshot BMPs and any PNG conversions of them —
must be written to `tmp/`, never the repository root. This keeps the working
tree clean.

- When rendering a snapshot, target `tmp/`, e.g.
  `cargo run --release --bin snapshot tmp/out.bmp`.
- When converting a BMP to PNG for viewing, write the PNG into `tmp/` as well.
- Do not leave `*.bmp` or throwaway `*.png` previews at the repo root; move any
  strays into `tmp/`.
