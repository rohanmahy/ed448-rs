//! Portable 64-bit backend: 8 x 56-bit limbs, u128 products, "golden ratio"
//! Karatsuba reduction (p = phi^2 - phi - 1 with phi = 2^224), after
//! M. Hamburg's Ed448-Goldilocks `arch_ref64`.
//!
//! Always compiled (even when another backend is selected) so that other
//! backends can be differentially tested against it. See `super` for the
//! limb-bound contract every function here honours.

#![allow(dead_code)]

use super::{Limbs, MASK56};

/// Field element representation of this backend.
pub(crate) type Repr = Limbs;

/// Identity: the portable representation *is* 56-bit-radix limbs.
#[inline(always)]
pub(crate) const fn from_limbs56(l: &Limbs) -> Repr {
    *l
}

/// 8 * p, limb by limb (used as a subtraction bias).
const P8: Limbs = {
    let mut l = [8 * MASK56; 8];
    l[4] = 8 * (MASK56 - 1);
    l
};

/// p, limb by limb.
const P: Limbs = {
    let mut l = [MASK56; 8];
    l[4] = MASK56 - 1;
    l
};

#[cfg(debug_assertions)]
#[inline(always)]
fn check(a: &Limbs, bits: u32) {
    for &x in a {
        debug_assert!(
            x < (1u64 << bits),
            "field limb bound 2^{bits} violated: {a:x?}"
        );
    }
}
#[cfg(not(debug_assertions))]
#[inline(always)]
fn check(_a: &Limbs, _bits: u32) {}

#[inline(always)]
fn wide(a: u64, b: u64) -> u128 {
    (a as u128) * (b as u128)
}

/// Parallel carry: limbs < 2^63 in, limbs < 2^56 + 2^7 out.
#[inline(always)]
pub(crate) fn weak_reduce(a: &mut Limbs) {
    let tmp = a[7] >> 56;
    a[4] += tmp;
    for i in (1..8).rev() {
        a[i] = (a[i] & MASK56) + (a[i - 1] >> 56);
    }
    a[0] = (a[0] & MASK56) + tmp;
}

/// Limb-wise addition, no carry. Inputs < 2^58, output < 2^59.
#[inline(always)]
pub(crate) fn add(a: &Limbs, b: &Limbs) -> Limbs {
    check(a, 58);
    check(b, 58);
    let mut c = [0u64; 8];
    for i in 0..8 {
        c[i] = a[i] + b[i];
    }
    c
}

/// a - b. Inputs < 2^58, output reduced (< 2^57).
#[inline(always)]
pub(crate) fn sub(a: &Limbs, b: &Limbs) -> Limbs {
    check(a, 58);
    check(b, 58);
    let mut c = [0u64; 8];
    for i in 0..8 {
        c[i] = a[i] + P8[i] - b[i];
    }
    weak_reduce(&mut c);
    c
}

/// -a. Input < 2^58, output reduced.
#[inline(always)]
pub(crate) fn neg(a: &Limbs) -> Limbs {
    sub(&[0; 8], a)
}

/// a * b. Inputs < 2^59, output reduced (limbs < 2^57).
#[inline(always)]
pub(crate) fn mul(a: &Limbs, b: &Limbs) -> Limbs {
    check(a, 59);
    check(b, 59);
    let mut c = [0u64; 8];
    let mut aa = [0u64; 4];
    let mut bb = [0u64; 4];
    let mut bbb = [0u64; 4];
    for i in 0..4 {
        aa[i] = a[i] + a[i + 4];
        bb[i] = b[i] + b[i + 4];
        bbb[i] = bb[i] + b[i + 4];
    }

    let mut accum0: u128 = 0;
    let mut accum1: u128 = 0;
    for i in 0..4 {
        let mut accum2: u128 = 0;
        let mut a1: u128 = 0;
        let mut a0: u128 = 0;
        for j in 0..=i {
            accum2 += wide(a[j], b[i - j]);
            a1 += wide(aa[j], bb[i - j]);
            a0 += wide(a[j + 4], b[i - j + 4]);
        }
        for j in (i + 1)..4 {
            accum2 += wide(a[j], b[i + 8 - j]);
            a1 += wide(aa[j], bbb[i + 4 - j]);
            a0 += wide(a[j + 4], bb[i + 4 - j]);
        }
        accum1 += a1 - accum2;
        accum0 += a0 + accum2;

        c[i] = (accum0 as u64) & MASK56;
        c[i + 4] = (accum1 as u64) & MASK56;
        accum0 >>= 56;
        accum1 >>= 56;
    }
    finish(&mut c, accum0, accum1);
    c
}

/// Fold the two final column carries (2^224 and 2^448 = 2^224 + 1).
#[inline(always)]
fn finish(c: &mut Limbs, mut accum0: u128, mut accum1: u128) {
    accum0 += accum1;
    accum0 += c[4] as u128;
    accum1 += c[0] as u128;
    c[4] = (accum0 as u64) & MASK56;
    c[0] = (accum1 as u64) & MASK56;
    c[5] += (accum0 >> 56) as u64;
    c[1] += (accum1 >> 56) as u64;
}

/// a^2. Input < 2^59, output reduced.
///
/// With lo = a[0..4], hi = a[4..8], s = lo + hi and the convolution columns
/// `low_i(x, y) = sum_{j<=i} x_j y_{i-j}`, `up_i(x, y) = sum_{j>i} x_j y_{i+4-j}`:
///   c[i]   = low_i(lo,lo) + low_i(hi,hi) + 2 up_i(lo,hi) + up_i(hi,hi)
///   c[i+4] = low_i(s,s) - low_i(lo,lo) + up_i(s,s) + up_i(hi,hi)
#[inline(always)]
pub(crate) fn sqr(a: &Limbs) -> Limbs {
    check(a, 59);
    let l = [a[0], a[1], a[2], a[3]];
    let h = [a[4], a[5], a[6], a[7]];
    let s = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    // Doubled copies (< 2^61) for the cross terms.
    let l2 = [2 * l[0], 2 * l[1], 2 * l[2], 2 * l[3]];
    let h2 = [2 * h[0], 2 * h[1], 2 * h[2], 2 * h[3]];
    let s2 = [2 * s[0], 2 * s[1], 2 * s[2], 2 * s[3]];

    // low_i(x, x) for i = 0..3, using doubled cross products.
    #[inline(always)]
    fn low(x: &[u64; 4], x2: &[u64; 4]) -> [u128; 4] {
        [
            wide(x[0], x[0]),
            wide(x2[0], x[1]),
            wide(x2[0], x[2]) + wide(x[1], x[1]),
            wide(x2[0], x[3]) + wide(x2[1], x[2]),
        ]
    }
    // up_i(x, x) for i = 0..2 (i = 3 is zero).
    #[inline(always)]
    fn up(x: &[u64; 4], x2: &[u64; 4]) -> [u128; 3] {
        [
            wide(x2[1], x[3]) + wide(x[2], x[2]),
            wide(x2[2], x[3]),
            wide(x[3], x[3]),
        ]
    }

    let ll = low(&l, &l2);
    let hl = low(&h, &h2);
    let sl = low(&s, &s2);
    let su = up(&s, &s2);
    let hu = up(&h, &h2);
    // 2 up_i(lo, hi)
    let lh = [
        wide(l2[1], h[3]) + wide(l2[2], h[2]) + wide(l2[3], h[1]),
        wide(l2[2], h[3]) + wide(l2[3], h[2]),
        wide(l2[3], h[3]),
    ];

    let mut c = [0u64; 8];
    let mut accum0: u128 = 0;
    let mut accum1: u128 = 0;
    for i in 0..4 {
        let (lhi, hui, sui) = if i < 3 {
            (lh[i], hu[i], su[i])
        } else {
            (0, 0, 0)
        };
        accum0 += ll[i] + hl[i] + lhi + hui;
        accum1 += sl[i] - ll[i] + sui + hui;
        c[i] = (accum0 as u64) & MASK56;
        c[i + 4] = (accum1 as u64) & MASK56;
        accum0 >>= 56;
        accum1 >>= 56;
    }
    finish(&mut c, accum0, accum1);
    c
}

/// a * k for a small constant k < 2^32. Input < 2^59, output reduced.
#[inline(always)]
pub(crate) fn mul_small(a: &Limbs, k: u32) -> Limbs {
    check(a, 59);
    let mut c = [0u64; 8];
    let mut acc: u128 = 0;
    for i in 0..8 {
        acc += wide(a[i], k as u64);
        c[i] = (acc as u64) & MASK56;
        acc >>= 56;
    }
    let carry = acc as u64; // < 2^36
    c[0] += carry;
    c[4] += carry;
    c[1] += c[0] >> 56;
    c[0] &= MASK56;
    c[5] += c[4] >> 56;
    c[4] &= MASK56;
    c
}

/// Decode 56 little-endian bytes. Any 448-bit value is accepted (it is a
/// valid, possibly non-canonical, representative). Output limbs < 2^56.
#[inline(always)]
pub(crate) fn from_bytes(b: &[u8; 56]) -> Limbs {
    let mut c = [0u64; 8];
    for i in 0..8 {
        let mut w = [0u8; 8];
        w[..7].copy_from_slice(&b[7 * i..7 * i + 7]);
        c[i] = u64::from_le_bytes(w);
    }
    c
}

/// Fully reduce to the canonical representative in [0, p), limbs < 2^56.
/// Input < 2^59.
#[inline(always)]
pub(crate) fn strong_reduce(a: &Limbs) -> Limbs {
    check(a, 59);
    let mut c = *a;
    weak_reduce(&mut c);
    // Now value < 2p. Subtract p, and add it back if that went negative.
    let mut scarry: i128 = 0;
    for i in 0..8 {
        scarry += c[i] as i128 - P[i] as i128;
        c[i] = (scarry as u64) & MASK56;
        scarry >>= 56;
    }
    // 0 or all ones. The barrier keeps the compiler from turning the
    // conditional add-back into a branch on this (secret-dependent) sign.
    let m = crate::ct::value_barrier(scarry as u64);
    let mut carry: u128 = 0;
    for i in 0..8 {
        carry += c[i] as u128 + (P[i] & m) as u128;
        c[i] = (carry as u64) & MASK56;
        carry >>= 56;
    }
    c
}

/// Canonical 56-byte little-endian encoding. Input < 2^59.
#[inline(always)]
pub(crate) fn to_bytes(a: &Limbs) -> [u8; 56] {
    let c = strong_reduce(a);
    let mut out = [0u8; 56];
    for i in 0..8 {
        out[7 * i..7 * i + 7].copy_from_slice(&c[i].to_le_bytes()[..7]);
    }
    out
}

/// If mask is all ones, a <- b. mask must be 0 or all ones.
#[inline(always)]
pub(crate) fn cmov(a: &mut Limbs, b: &Limbs, mask: u64) {
    for i in 0..8 {
        a[i] ^= (a[i] ^ b[i]) & mask;
    }
}

/// If mask is all ones, swap a and b. mask must be 0 or all ones.
#[inline(always)]
pub(crate) fn cswap(a: &mut Limbs, b: &mut Limbs, mask: u64) {
    for i in 0..8 {
        let t = (a[i] ^ b[i]) & mask;
        a[i] ^= t;
        b[i] ^= t;
    }
}

/// All ones if a == 0 mod p, else 0. Input < 2^59.
#[inline(always)]
pub(crate) fn is_zero_mask(a: &Limbs) -> u64 {
    let c = strong_reduce(a);
    let mut acc = 0u64;
    for x in c {
        acc |= x;
    }
    // acc < 2^56, so acc - 1 underflows (sets bit 63) iff acc == 0.
    0u64.wrapping_sub((acc.wrapping_sub(1)) >> 63)
}
