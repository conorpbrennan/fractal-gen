#!/usr/bin/env bash
# Build the browser (wasm) target and generate JS bindings into web/pkg/.
#
# Requires (install once, versions must match the wasm-bindgen crate in
# Cargo.lock -- currently 0.2.126):
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version 0.2.126
#
# Serve afterwards over HTTP (WebGPU needs a secure context; localhost counts):
#   python -m http.server -d web 8000   ->  http://localhost:8000/
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

target=wasm32-unknown-unknown
artifact="target/$target/release/fractal_gen.wasm"

echo "[1/2] cargo build --release --target $target --lib"
cargo build --release --target "$target" --lib

echo "[2/2] wasm-bindgen -> web/pkg"
wasm-bindgen --target web --no-typescript \
  --out-dir web/pkg \
  "$artifact"

echo "done. serve with: python -m http.server -d web 8000"
