//! Fast, allocation-free Ed448 signatures (RFC 8032) and
//! DHKEM(X448, HKDF-SHA512) key encapsulation (RFC 9180, built on RFC 7748 X448).
//!
//! * `#![no_std]`, no allocator, no runtime dependencies.
//! * All outputs are written into caller-provided buffers.
//! * All operations on secret data are constant time on the supported
//!   targets listed below.
//! * Randomness is supplied by the caller (seed / IKM bytes).
//!
//! # Constant-time targets
//!
//! The field and scalar arithmetic relies on 64x64 -> 128-bit
//! multiplication taking time independent of its operands.
//!
//! * **64-bit targets with a native 64x64 -> 128 multiply** (aarch64,
//!   x86_64): operations on secret data are constant time. On x86_64 the
//!   field multiplication uses BMI2 (`mulx`) when the CPU has it (detected
//!   once with `cpuid`, or fixed at compile time with
//!   `-C target-feature=+bmi2`) and baseline instructions otherwise; the
//!   choice depends only on the CPU, never on secret data.
//! * **wasm32**: constant time in mainstream engines, which compile
//!   `i64.mul` to a constant-time native multiply.
//! * **Other 32-bit targets** (e.g. Arm Cortex-M, 32-bit x86, RISC-V 32):
//!   128-bit multiplication is lowered to compiler-provided helper routines
//!   built on the CPU's 32-bit multiplier, which may NOT be constant time.
//!   For example, the Cortex-M3 `UMULL` instruction exits early depending on
//!   its operands. Do not rely on this crate for side-channel resistance on
//!   such targets.
//!
//! Constant-time masks are protected by an optimisation barrier: an empty
//! inline-assembly block on aarch64 and x86_64, and the weaker, best-effort
//! `core::hint::black_box` elsewhere.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod error;
pub use error::Error;

mod hash;

mod ct;
mod edwards;
mod field;
mod montgomery;
mod scalar;

#[cfg(test)]
extern crate std;
#[cfg(test)]
mod testutil;

pub mod ed448;
pub mod x448_kem;

#[cfg(feature = "hazmat")]
pub mod hazmat;

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
