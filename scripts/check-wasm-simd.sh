#!/bin/sh
# Regression guard for the wasm32 SIMD128 field backend: LLVM can silently
# turn its `i64x2.extmul_*_i32x4_s` multiplies into `i64x2.mul`, which wasm
# runtimes emulate slowly. Builds the release library with simd128, emits
# the wasm assembly and fails if any `i64x2.mul` instruction appears.
set -eu
cd "$(dirname "$0")/.."
target_dir=target/simdasm
# Clean this package (not just the .s file): otherwise cargo considers the
# build fresh, skips rustc and no assembly is emitted.
cargo clean --quiet --release --target wasm32-wasip1 --target-dir "$target_dir" -p ed448-rs
RUSTFLAGS="-C target-feature=+simd128" cargo rustc --quiet --release --lib \
    --target wasm32-wasip1 --target-dir "$target_dir" -- --emit asm
asm=$(ls "$target_dir"/wasm32-wasip1/release/deps/ed448_rs-*.s)
extmul=$(grep -c 'i64x2.extmul_' "$asm" || true)
mul=$(grep -c 'i64x2.mul$' "$asm" || true)
echo "$asm: $extmul i64x2.extmul_*, $mul i64x2.mul"
if [ "$extmul" -eq 0 ]; then
    echo "error: no extmul found; is the wasm32 SIMD backend still selected?" >&2
    exit 1
fi
if [ "$mul" -ne 0 ]; then
    echo "error: i64x2.mul (emulated, slow) found in:" >&2
    awk '/^[_a-zA-Z][_a-zA-Z0-9$.]*:$/ { fn = $0 } /i64x2\.mul$/ { n[fn]++ }
         END { for (f in n) printf "  %6d %s\n", n[f], f }' "$asm" >&2
    exit 1
fi
