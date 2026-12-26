#!/usr/bin/env bash
# Build the lookahead search for the browser demo: rust/ecp_wasm -> web/src/wasm/.
# Needs rustup's toolchain with the wasm32 target (brew install rustup; rustup toolchain install
# 1.87.0 --target wasm32-unknown-unknown) and wasm-bindgen-cli 0.2.100 (cargo install).
set -eo pipefail
cd "$(dirname "$0")/../rust/ecp_wasm"
RUSTUP="$(brew --prefix rustup 2>/dev/null)/bin"
PATH="$RUSTUP:$HOME/.cargo/bin:$PATH" rustup run 1.87.0 cargo build --release --target wasm32-unknown-unknown
"$HOME/.cargo/bin/wasm-bindgen" --target web --no-typescript --out-dir ../../web/src/wasm \
  target/wasm32-unknown-unknown/release/ecp_wasm.wasm
ls -la ../../web/src/wasm
