//! Arithmetic in GF(p), p = 2^448 - 2^224 - 1.
//!
//! # Representation
//!
//! `Fe` wraps an opaque, backend-defined `backend::Repr`. The portable and
//! 64-bit asm backends use `[u64; 8]` with 56-bit radix (value =
//! sum(limb[i] * 2^(56 i)) mod p); other backends (e.g. wasm32 simd128) may
//! use a different radix. Code outside `field/` never touches the
//! representation: constants and the static precomputed tables are built
//! with the `const fn` [`Fe::from_limbs56`], which every backend implements.
//!
//! # Backend primitive contract
//!
//! The bounds below are those of the 56-bit-radix backends (portable,
//! aarch64/x86_64 asm), which must honour them exactly. "Reduced" means
//! every limb is `< 2^57`. Bounds are per limb. A backend with a different
//! radix defines its own bounds but must support the same *usage pattern*
//! (listed under "Consequences") since the generic and curve code rely on it.
//! Every backend also provides `type Repr` and
//! `const fn from_limbs56(&[u64; 8]) -> Repr` accepting 56-bit-radix limbs
//! `< 2^59` (any representative).
//!
//! | primitive                 | inputs                 | output                      |
//! |---------------------------|------------------------|-----------------------------|
//! | `add(a, b)`               | `< 2^58`               | `a_i + b_i` exactly (no carry), so `< 2^59` |
//! | `sub(a, b)`, `neg(a)`     | `< 2^58`               | reduced                     |
//! | `mul(a, b)`, `sqr(a)`     | `< 2^59`               | reduced                     |
//! | `mul_small(a, k)`, k < 2^32 | `< 2^59`             | reduced                     |
//! | `from_bytes(56 bytes LE)` | any 448-bit string     | `< 2^56` (non-canonical values, i.e. >= p, are kept as-is: they are valid representatives) |
//! | `to_bytes`, `strong_reduce` | `< 2^59`             | canonical: value in [0, p), limbs `< 2^56` |
//! | `cmov`, `cswap`           | any; mask is 0 or all ones | bitwise select/swap      |
//! | `is_zero_mask`            | `< 2^59`               | all ones iff value = 0 mod p |
//!
//! Consequences callers rely on (writing R for "reduced", `< 2^57`):
//! * the output of every primitive except `add` is R and may be fed to any
//!   primitive;
//! * `add(R, R)` is `< 2^58`: a valid input to everything, including one
//!   more `add` with an R value (`< 2^59`) whose result may then only go to
//!   `mul`/`sqr`/`mul_small`/`to_bytes`/`is_zero_mask`.
//!
//! All primitives are constant time (no secret-dependent branches, memory
//! indices or early exits). Debug builds of the portable backend assert the
//! input bounds.
//!
//! # Backends
//!
//! * aarch64: inline-asm `mul`/`sqr` (`aarch64.rs`).
//! * x86_64: inline-asm `mul`/`sqr` (`x86_64.rs`) in two versions: one using
//!   BMI2 (`mulx`, `bzhi`) and a baseline fallback for CPUs without it. The
//!   BMI2 version is selected at compile time when built with
//!   `-C target-feature=+bmi2` (or a `target-cpu` that has it), and
//!   otherwise at run time with `cpuid`, cached after the first call. The
//!   choice depends only on the CPU, and both versions produce identical
//!   outputs.
//! * wasm32 with `simd128`: SIMD field arithmetic (`wasm32.rs`).
//! * everything else, or with the `force-portable` feature: `portable.rs`.
//!
//! # Generic code
//!
//! Inversion (`x^(p-2)`) and inverse square root (`x^((p-3)/4)`) use fixed
//! addition chains built from `sqr`/`mul` and are therefore constant time.

// The portable backend is always compiled so that other backends can be
// differentially tested against it (see `backend_tests.rs`).
pub(crate) mod portable;

use crate::ct::Choice;

// Backend selection. `force-portable` disables all arch-specific backends.
#[cfg(all(target_arch = "aarch64", not(feature = "force-portable")))]
mod aarch64;
#[cfg(all(target_arch = "aarch64", not(feature = "force-portable")))]
use aarch64 as backend;

#[cfg(all(target_arch = "x86_64", not(feature = "force-portable")))]
mod x86_64;
#[cfg(all(target_arch = "x86_64", not(feature = "force-portable")))]
use x86_64 as backend;

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-portable")
))]
mod wasm32;
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "force-portable")
))]
use wasm32 as backend;

#[cfg(any(
    feature = "force-portable",
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use portable as backend;

pub(crate) type Limbs = [u64; 8];
pub(crate) const MASK56: u64 = (1u64 << 56) - 1;

/// An element of GF(2^448 - 2^224 - 1). See the module docs for bounds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fe(pub(crate) backend::Repr);

impl Fe {
    pub(crate) const ZERO: Fe = Fe::from_limbs56(&[0; 8]);
    pub(crate) const ONE: Fe = Fe::from_limbs56(&[1, 0, 0, 0, 0, 0, 0, 0]);

    /// Build from 56-bit-radix limbs, each `< 2^59` (any representative).
    /// `const` so that constants and static tables are backend-agnostic.
    #[inline(always)]
    pub(crate) const fn from_limbs56(l: &Limbs) -> Fe {
        Fe(backend::from_limbs56(l))
    }

    /// Canonical 56-bit-radix limbs (each `< 2^56`, value in [0, p)).
    #[cfg(test)]
    pub(crate) fn to_limbs56(self) -> Limbs {
        let b = self.to_bytes();
        let mut l = [0u64; 8];
        for (i, x) in l.iter_mut().enumerate() {
            let mut w = [0u8; 8];
            w[..7].copy_from_slice(&b[7 * i..7 * i + 7]);
            *x = u64::from_le_bytes(w);
        }
        l
    }

    #[inline(always)]
    pub(crate) fn add(&self, b: &Fe) -> Fe {
        Fe(backend::add(&self.0, &b.0))
    }
    #[inline(always)]
    pub(crate) fn sub(&self, b: &Fe) -> Fe {
        Fe(backend::sub(&self.0, &b.0))
    }
    #[inline(always)]
    pub(crate) fn neg(&self) -> Fe {
        Fe(backend::neg(&self.0))
    }
    #[inline(always)]
    pub(crate) fn mul(&self, b: &Fe) -> Fe {
        Fe(backend::mul(&self.0, &b.0))
    }
    #[inline(always)]
    pub(crate) fn sqr(&self) -> Fe {
        Fe(backend::sqr(&self.0))
    }
    #[inline(always)]
    pub(crate) fn mul_small(&self, k: u32) -> Fe {
        Fe(backend::mul_small(&self.0, k))
    }
    #[inline(always)]
    pub(crate) fn from_bytes(b: &[u8; 56]) -> Fe {
        Fe(backend::from_bytes(b))
    }
    #[inline(always)]
    pub(crate) fn to_bytes(self) -> [u8; 56] {
        backend::to_bytes(&self.0)
    }
    #[inline(always)]
    pub(crate) fn cmov(&mut self, b: &Fe, c: Choice) {
        backend::cmov(&mut self.0, &b.0, c.mask())
    }
    #[inline(always)]
    pub(crate) fn cswap(a: &mut Fe, b: &mut Fe, c: Choice) {
        backend::cswap(&mut a.0, &mut b.0, c.mask())
    }
    #[inline(always)]
    pub(crate) fn is_zero(&self) -> Choice {
        Choice::from_bit(backend::is_zero_mask(&self.0) & 1)
    }
    #[inline(always)]
    pub(crate) fn ct_eq(&self, b: &Fe) -> Choice {
        self.sub(b).is_zero()
    }

    /// Conditionally negate in constant time.
    #[inline(always)]
    pub(crate) fn cneg(&mut self, c: Choice) {
        let n = self.neg();
        self.cmov(&n, c);
    }

    /// The RFC 8032 "sign": least significant bit of the canonical value.
    #[inline]
    pub(crate) fn is_negative(&self) -> Choice {
        Choice::from_bit((self.to_bytes()[0] & 1) as u64)
    }

    /// Repeated squaring: self^(2^n).
    #[inline(always)]
    pub(crate) fn sqrn(&self, n: u32) -> Fe {
        let mut x = self.sqr();
        for _ in 1..n {
            x = x.sqr();
        }
        x
    }

    /// self^((p-3)/4) = self^(2^446 - 2^222 - 1).
    /// In binary the exponent is 1^223 0 1^222.
    pub(crate) fn pow_p34(&self) -> Fe {
        let x = *self;
        let e2 = x.sqr().mul(&x); //               2^2 - 1
        let e3 = e2.sqr().mul(&x); //              2^3 - 1
        let e6 = e3.sqrn(3).mul(&e3); //           2^6 - 1
        let e12 = e6.sqrn(6).mul(&e6); //          2^12 - 1
        let e24 = e12.sqrn(12).mul(&e12); //       2^24 - 1
        let e30 = e24.sqrn(6).mul(&e6); //         2^30 - 1
        let e48 = e24.sqrn(24).mul(&e24); //       2^48 - 1
        let e96 = e48.sqrn(48).mul(&e48); //       2^96 - 1
        let e192 = e96.sqrn(96).mul(&e96); //      2^192 - 1
        let e222 = e192.sqrn(30).mul(&e30); //     2^222 - 1
        let e223 = e222.sqr().mul(&x); //          2^223 - 1
        e223.sqrn(223).mul(&e222)
    }

    /// Multiplicative inverse, self^(p-2); maps 0 to 0. Constant time.
    pub(crate) fn invert(&self) -> Fe {
        // p - 2 = 4 * (p-3)/4 + 1
        self.pow_p34().sqrn(2).mul(self)
    }

    /// Returns (was_square, sqrt(u/v)) with the root such that v*r^2 = u when
    /// `was_square`. If v = 0 the result is (u == 0, 0). Constant time.
    pub(crate) fn sqrt_ratio(u: &Fe, v: &Fe) -> (Choice, Fe) {
        // r = u^3 v (u^5 v^3)^((p-3)/4)  (RFC 8032 §5.2.3)
        let u2 = u.sqr();
        let u3v = u2.mul(u).mul(v);
        let u5v3 = u3v.mul(&u2).mul(&v.sqr());
        let r = u3v.mul(&u5v3.pow_p34());
        let ok = v.mul(&r.sqr()).ct_eq(u);
        (ok, r)
    }
}

#[cfg(test)]
mod backend_tests;
#[cfg(test)]
mod tests;
