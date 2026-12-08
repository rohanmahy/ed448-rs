# ed448-rs

This is a fast, concise Rust implementation of Ed448 (RFC 8032) and X448 (RFC 7748).
X448 is exposed as the RFC 9180 key encapsulation mechanism DHKEM(X448, HKDF-SHA512) (KEM ID `0x0021`).
On amd64 and aarch64 targets the field multiplication uses inline assembly; on wasm32 it uses the SIMD128 extensions.
Other targets use a portable 64-bit implementation.

It has a very simple API:

* **Ed448** (`ed448`): `keygen`, `sign`, `verify` (plus Ed448ctx via the `ctx` argument, and Ed448ph via `sign_ph` / `verify_ph`).
  `SigningKey` / `VerifyingKey` cache the expanded key for repeated use.
* **X448 KEM** (`x448_kem`): `keygen`, `encap`, `decap`.

It is `#![no_std]`, has no runtime dependencies (SHAKE256, SHA-512 and HKDF are built in), and does not depend on a memory allocator.
All outputs are written to caller-provided buffers (`&mut [u8; N]`), and randomness is supplied by the caller:
a 57-byte seed for Ed448 keygen, and at least 56 bytes of input keying material for KEM `keygen` / `encap`.
The `ikm_e` passed to `encap` MUST be fresh randomness for every call.

```rust
use ed448_rs::{ed448, x448_kem};

// Ed448
let seed = [7u8; 57]; // use a CSPRNG
let (mut sk, mut pk) = ([0u8; 57], [0u8; 57]);
ed448::keygen(&seed, &mut sk, &mut pk);
let mut sig = [0u8; 114];
ed448::sign(&sk, b"message", b"", &mut sig).unwrap();
ed448::verify(&pk, b"message", b"", &sig).unwrap();

// DHKEM(X448, HKDF-SHA512)
let (mut skr, mut pkr) = ([0u8; 56], [0u8; 56]);
x448_kem::keygen(&[1u8; 56], &mut skr, &mut pkr).unwrap(); // use a CSPRNG
let (mut ss1, mut ss2, mut enc) = ([0u8; 64], [0u8; 64], [0u8; 56]);
x448_kem::encap(&pkr, &[2u8; 56], &mut ss1, &mut enc).unwrap(); // fresh IKM per call
x448_kem::decap(&enc, &skr, &mut ss2).unwrap();
assert_eq!(ss1, ss2);
```

Secret-dependent operations are constant time on 64-bit targets and wasm32. See the crate docs for details.
Verification is cofactored, rejects `S >= L`, and rejects non-canonical encodings.

## Features

* `hazmat`: exposes raw X448, SHAKE256, SHA-512, HMAC and HKDF (used by the tests).
* `force-portable`: disables the assembly / SIMD backends.

## Building

`cargo build`
`cargo test`

The tests use the RFC 7748, RFC 8032 and RFC 9180 vectors and the Wycheproof Ed448/X448 vectors. Every non-portable backend is also differentially tested against the portable one.
Run the 1,000,000-iteration RFC 7748 test with `cargo test --release --test x448 -- --ignored`.

To test the other backends from an Apple Silicon Mac:

* x86_64 (under Rosetta 2): `cargo test --target x86_64-apple-darwin`. macOS Rosetta doesn't report BMI2 in `cpuid`, so this tests the baseline x86_64 asm; the BMI2 tests are skipped. (Rosetta does execute `mulx`/`bzhi`, so adding `RUSTFLAGS="-C target-feature=+bmi2"` runs everything except the two dispatch tests on the BMI2 asm.)
* x86_64 BMI2: run the tests in a `linux/amd64` container under QEMU user-mode emulation, with `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="qemu-x86_64 -cpu max"` and `ED448_REQUIRE_BMI2=1` (which makes the BMI2 tests fail rather than skip if the fast path is unavailable). Add `RUSTFLAGS="-C target-feature=+bmi2"` to test the compile-time selection. CI (`.github/workflows/test.yml`) runs both on real x86_64 hardware.
* wasm32 SIMD128: `CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime RUSTFLAGS="-C target-feature=+simd128" cargo test --target wasm32-wasip1`
* wasm32 SIMD128 codegen check: `scripts/check-wasm-simd.sh` fails if LLVM has turned the backend's 32x32->64-bit multiplies into slow, emulated `i64x2.mul` instructions.

## Performance

The tests include a performance characterization option which uses the criterion crate:

`cargo bench` (compare with `cargo bench --features force-portable`). To pass Criterion options after `--`, name the benches explicitly (`cargo bench --bench ed448 --bench x448_kem -- ...`), because the library's unit-test harness rejects those options.

See [BENCHMARKS.md](BENCHMARKS.md) for results on aarch64, x86_64 and wasm32.

CI (`.github/workflows/bench-x86_64.yml`) benchmarks x86_64 on every push to `main` and on every pull request, and comments on the PR with a comparison against its base commit. To run that comparison locally, use `scripts/ci-bench.sh main <base-checkout>`, then `scripts/ci-bench.sh pr`, then `scripts/bench-compare.py main pr`.
