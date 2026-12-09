# Benchmarks

All numbers are Criterion medians (the 95% confidence interval was within ±0.7% for every entry), measured with the `ed448` and `x448_kem` benches in `benches/`.

## Environment

| | |
|---|---|
| Commit | `48c48d3` |
| Date | 2026-12-08 |
| Machine | Apple M4 Pro (12 cores), 48 GiB RAM, macOS 26.7.3 |
| Toolchain | rustc 1.98.1, `bench` profile (`lto = "fat"`, `codegen-units = 1`) |
| wasm runtime | wasmtime 51.0.1 (Cranelift), `wasm32-wasip1` |
| x86_64 | `x86_64-apple-darwin` under Rosetta 2 (see caveats) |

The machine was not idle (load average ≈ 4 on 12 cores), so expect a few percent of noise between runs.

Columns:

* **asm / simd**: the default build, which selects the inline-asm field backend on aarch64 and x86_64 and the SIMD128 backend on wasm32 (when built with `+simd128`).
* **portable**: the portable 64-bit backend (8 × 56-bit limbs, `u128` products), selected with `--features force-portable` (native, x86_64) or by building wasm32 without `simd128`.

## Ed448

| Operation | aarch64 asm | aarch64 portable | x86_64 asm (Rosetta) | x86_64 portable (Rosetta) | wasm32 simd128 | wasm32 portable |
|---|---|---|---|---|---|---|
| `keygen` | 19.1 µs | 21.8 µs | 38.8 µs | 48.7 µs | 39.1 µs | 189.9 µs |
| `SigningKey::from_bytes` | 19.1 µs | 21.7 µs | 38.8 µs | 48.7 µs | 37.9 µs | 189.7 µs |
| `SigningKey::sign`, 32 B | 20.3 µs | 22.8 µs | 40.4 µs | 50.1 µs | 40.0 µs | 192.3 µs |
| `SigningKey::sign`, 1 KiB | 22.8 µs | 25.1 µs | 44.5 µs | 54.4 µs | 43.6 µs | 195.5 µs |
| `sign` (from raw secret key), 32 B | 39.5 µs | 44.4 µs | 79.2 µs | 98.8 µs | 78.7 µs | 382.4 µs |
| `sign_ph`, 32 B | 39.9 µs | 44.7 µs | 79.6 µs | 99.2 µs | 79.5 µs | 382.0 µs |
| `VerifyingKey::from_bytes` | 4.7 µs | 5.7 µs | 9.4 µs | 9.1 µs | 11.7 µs | 33.6 µs |
| `VerifyingKey::verify`, 32 B | 58.4 µs | 57.5 µs | 101.5 µs | 133.7 µs | 116.6 µs | 621.4 µs |
| `verify` (from raw public key), 32 B | 63.3 µs | 63.4 µs | 111.1 µs | 142.8 µs | 129.5 µs | 657.2 µs |

## DHKEM(X448, HKDF-SHA512) and raw X448

| Operation | aarch64 asm | aarch64 portable | x86_64 asm (Rosetta) | x86_64 portable (Rosetta) | wasm32 simd128 | wasm32 portable |
|---|---|---|---|---|---|---|
| KEM `keygen` | 20.2 µs | 22.5 µs | 40.4 µs | 50.7 µs | 41.0 µs | 191.3 µs |
| KEM `encap` | 80.6 µs | 81.0 µs | 146.5 µs | 179.0 µs | 165.7 µs | 653.8 µs |
| KEM `decap` | 75.7 µs | 79.8 µs | 144.1 µs | 176.7 µs | 163.7 µs | 650.6 µs |
| `hazmat::x448` (ladder) | 57.4 µs | 60.8 µs | 103.0 µs | 125.8 µs | 122.2 µs | 461.2 µs |
| `hazmat::x448_base` | 18.8 µs | 21.3 µs | 37.6 µs | 48.2 µs | 38.9 µs | 189.0 µs |

## Hashes (1 KiB input)

The hashes don't depend on the field backend, so both columns of each target use the same code.

| Operation | aarch64 | x86_64 (Rosetta) | wasm32 |
|---|---|---|---|
| SHAKE256, 1 KiB → 64 B | 1.3 µs | 2.3 µs | 1.7 µs |
| SHA-512, 1 KiB | 738 ns | 2.2 µs | 1.8 µs |

On aarch64, SHA-512 uses the ARMv8 SHA-512 instructions; elsewhere it is portable.

## Observations

* **aarch64**: the asm `mul`/`sqr` speed up everything built on fixed-base scalar multiplication (keygen, signing, `x448_base`) by about 10–12%, and the X448 ladder by about 6%. Verification is unchanged (within noise): its cost is dominated by variable-time double-scalar multiplication, where LLVM's code for the portable backend is already as good.
* **x86_64**: asm is 15–25% faster than portable under Rosetta, except `VerifyingKey::from_bytes` (+3%), which is dominated by squarings. The asm `sqr` is only at parity under Rosetta, though static analysis (`llvm-mca`) predicts it to be substantially faster on native Intel/AMD cores. These are the baseline asm; see the caveats for the BMI2 path.
* **wasm32**: SIMD128 is 3.8–5.3× faster than portable for every operation except `VerifyingKey::from_bytes` (2.9×, dominated by a single exponentiation). Without SIMD, the portable backend's `u128` multiplications are lowered to the `__multi3` helper, which is slow on wasm.
* `encap` is about 5 µs slower than `decap` on aarch64 because it also derives the ephemeral key pair (`DeriveKeyPair` plus a fixed-base multiplication), while `decap` recomputes `pkR`.

## Caveats

* **The x86_64 numbers are not native.** They were measured under Rosetta 2, which translates instructions, so they show only *relative* behaviour on this machine, not native x86 performance. They also use only the baseline asm (`mul`/`adc`): the x86_64 backend has a second `mul`/`sqr` using BMI2 (`mulx`, `bzhi`), selected at run time by `cpuid` (or at compile time with `-C target-feature=+bmi2`), but Rosetta on macOS doesn't report BMI2 in `cpuid`, so the dispatcher falls back to the baseline asm there. The BMI2 path was verified for correctness under QEMU user-mode emulation (`qemu-x86_64 -cpu max`), whose timings are meaningless, and is tested and benchmarked on real Intel/AMD hardware by CI (`.github/workflows/test.yml`, `.github/workflows/bench-x86_64.yml`). ADX (`adcx`/`adox`) is not used: with this representation's two-word accumulators it lengthens the carry chains (see `src/field/x86_64/bmi2.rs`).
* **The wasm32 numbers depend on the runtime.** They come from wasmtime/Cranelift; V8 or SpiderMonkey may differ.
* **The wasm32 SIMD backend depends on LLVM codegen.** `scripts/check-wasm-simd.sh` verifies that the 32×32→64-bit multiplies haven't been rewritten into slow, emulated `i64x2.mul` instructions.

## Reproducing

```sh
O="--warm-up-time 2 --measurement-time 5 --noplot"
B="--bench ed448 --bench x448_kem"   # name the benches: the lib's test harness rejects Criterion's options

# aarch64 (native)
cargo bench $B -- $O --save-baseline native-asm
cargo bench $B --features force-portable -- $O --save-baseline native-portable

# x86_64 under Rosetta 2
cargo bench $B --target x86_64-apple-darwin -- $O --save-baseline x86-asm
cargo bench $B --target x86_64-apple-darwin --features force-portable -- $O --save-baseline x86-portable

# wasm32 under wasmtime (--dir=. lets Criterion write its results)
export CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime --dir=."
RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_DIR=target/simd \
    cargo bench $B --target wasm32-wasip1 -- $O --save-baseline wasm-simd
env -u RUSTFLAGS CARGO_TARGET_DIR=target/nosimd \
    cargo bench $B --target wasm32-wasip1 -- $O --save-baseline wasm-portable
```

Results are saved under `target/criterion/<group>/<bench>/<baseline>/estimates.json`.
