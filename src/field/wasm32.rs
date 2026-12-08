//! wasm32 SIMD128 backend: 16 signed 28-bit limbs in four `i32x4` vectors,
//! "golden ratio" Karatsuba (phi = 2^224 = 8 limbs) with 32x32->64-bit
//! products from `i64x2.extmul_{low,high}_i32x4_s`, accumulated lane-parallel
//! in `i64x2`.
//!
//! # Representation
//!
//! `Repr = [v128; 4]`; vector `m` holds limbs `4m..4m+4` as `i32` lanes, and
//! the value is `sum(l[i] * 2^(28 i)) mod p`. Limbs are *signed*: carries are
//! centered, so a reduced limb is about `±2^27` instead of `[0, 2^28)`. This
//! quarters the products and is what lets `mul` accept three-term sums with
//! 64-bit column accumulators (see the bound analysis at [`mul`]).
//!
//! # Bounds
//!
//! Per limb, in absolute value, with `B = 2^27 + 2^9`. "Reduced" (R) means
//! `|l| <= B`.
//!
//! | primitive                     | inputs                              | output               |
//! |-------------------------------|-------------------------------------|----------------------|
//! | `add(a, b)`                   | `<= 2B` each, `|a_i| + |b_i| <= 3B` | `a_i + b_i` exactly  |
//! | `sub(a, b)`, `neg(a)`         | `<= 3B`                             | R (`<= 2^27 + 6`)    |
//! | `mul(a, b)`, `sqr(a)`         | `<= 3B`                             | R                    |
//! | `mul_small(a, k)`, k < 2^32   | `<= 3B`                             | R                    |
//! | `from_bytes`, `from_limbs56`  | any 448 bits / limbs `< 2^59`       | R (`<= 2^27 + 2`)    |
//! | `to_bytes`, `is_zero_mask`    | `<= 3B`                             | canonical            |
//! | `cmov`, `cswap`               | any                                 | bitwise select/swap  |
//!
//! So `add(R, R)` (`<= 2B`) is valid input to everything, and
//! `add(add(R, R), R)` (`<= 3B`) to `mul`/`sqr`/`mul_small`/`to_bytes`/
//! `is_zero_mask` (and also `sub`/`neg`), as `super` requires. Debug builds
//! assert these bounds.
//!
//! # Which operations use SIMD
//!
//! `add`, `sub`, `neg`, `mul`, `sqr`, `mul_small`, `cmov`, `cswap` are
//! entirely SIMD. `from_bytes`, `to_bytes`, `is_zero_mask` and the `const`
//! `from_limbs56` are scalar (rarely called; serial carry chains).
//!
//! # LLVM and `i64x2.mul`
//!
//! LLVM lowers the extmul intrinsics to generic `mul(sext, sext)` and, when
//! it can see the structure of a shuffled operand (a splat, a rotation, ...),
//! often re-selects them as `extend` + `i64x2.mul`. That instruction has no
//! native equivalent on x86-64 or aarch64 and runtimes emulate it slowly.
//! Two measures keep that from happening:
//! * `mul`, `sqr` and `mul_small` are `#[inline(never)]`, so their bodies
//!   are compiled once, independent of the caller (otherwise inlining into
//!   loops, table lookups etc. exposes operand structure and the result
//!   depends on the call site);
//! * inside them every extmul operand is either an input passed through
//!   [`hide`] or a shuffle whose structure is hidden by XORing it with
//!   [`opaque_zero`], a zero loaded with a volatile read that LLVM cannot
//!   constant-fold (one load and a few `v128.xor`s per multiplication), and
//!   the convolutions are written out without loops.
//!
//! `scripts/check-wasm-simd.sh` fails if `i64x2.mul` appears in the release
//! build. Shuffle patterns are chosen so that wasm runtimes map them to
//! single native instructions (`dup`, `zip`, `trn`, `ext`, `uzp1` on
//! aarch64).

use super::Limbs;
use core::arch::wasm32::*;

/// Field element representation of this backend (see module docs).
pub(crate) type Repr = [v128; 4];

/// Centering offset for carries.
const HALF: i64 = 1 << 27;
const M28: i64 = (1 << 28) - 1;
/// Reduced limb bound.
#[cfg(any(test, debug_assertions))]
const B: i64 = (1 << 27) + (1 << 9);

// ---------------------------------------------------------------------------
// Scalar helpers: const construction and (de)serialisation
// ---------------------------------------------------------------------------

const fn pack(r: &[i32; 16]) -> Repr {
    [
        i32x4(r[0], r[1], r[2], r[3]),
        i32x4(r[4], r[5], r[6], r[7]),
        i32x4(r[8], r[9], r[10], r[11]),
        i32x4(r[12], r[13], r[14], r[15]),
    ]
}

#[inline(always)]
fn unpack(a: &Repr) -> [i32; 16] {
    let mut r = [0i32; 16];
    for m in 0..4 {
        r[4 * m] = i32x4_extract_lane::<0>(a[m]);
        r[4 * m + 1] = i32x4_extract_lane::<1>(a[m]);
        r[4 * m + 2] = i32x4_extract_lane::<2>(a[m]);
        r[4 * m + 3] = i32x4_extract_lane::<3>(a[m]);
    }
    r
}

#[cfg(debug_assertions)]
#[inline(always)]
fn check(a: &Repr, mult: i64) {
    for x in unpack(a) {
        debug_assert!(
            (x as i64).abs() <= mult * B,
            "field limb bound {mult}B violated: {x}"
        );
    }
}
#[cfg(not(debug_assertions))]
#[inline(always)]
fn check(_a: &Repr, _mult: i64) {}

/// One centered parallel carry round on limbs in `[-2^27, 2^28 + 2^27)`;
/// output limbs `<= 2^27 + 2`.
const fn center(t: &[i64; 16]) -> Repr {
    let mut c = [0i64; 16];
    let mut i = 0;
    while i < 16 {
        c[i] = (t[i] + HALF) >> 28;
        i += 1;
    }
    let mut r = [0i32; 16];
    i = 0;
    while i < 16 {
        let carry_in = if i == 0 { c[15] } else { c[i - 1] };
        // 2^448 = 2^224 + 1: the top carry also goes to limb 8.
        let wrap = if i == 8 { c[15] } else { 0 };
        r[i] = (t[i] - (c[i] << 28) + carry_in + wrap) as i32;
        i += 1;
    }
    pack(&r)
}

/// Build from 56-bit-radix limbs, each `< 2^59` (any representative).
/// Output reduced (`<= 2^27 + 2`). Plain integer arithmetic, usable in
/// `static` initialisers (`i32x4` is a `const fn` constructor).
pub(crate) const fn from_limbs56(l: &Limbs) -> Repr {
    let mut t = [0i64; 16];
    let mut i = 0;
    while i < 8 {
        t[2 * i] = (l[i] & (M28 as u64)) as i64;
        t[2 * i + 1] = (l[i] >> 28) as i64; // < 2^31
        i += 1;
    }
    // Serial floor carry: limbs [0, 2^28), top carry < 2^4.
    let mut c = 0i64;
    i = 0;
    while i < 16 {
        let x = t[i] + c;
        t[i] = x & M28;
        c = x >> 28;
        i += 1;
    }
    t[0] += c;
    t[8] += c;
    center(&t)
}

/// Decode 56 little-endian bytes. Any 448-bit value is accepted (it is a
/// valid, possibly non-canonical, representative). Output reduced.
#[inline(always)]
pub(crate) fn from_bytes(b: &[u8; 56]) -> Repr {
    let mut t = [0i64; 16];
    for k in 0..8 {
        let lo = u32::from_le_bytes([b[7 * k], b[7 * k + 1], b[7 * k + 2], b[7 * k + 3]]);
        let hi = u32::from_le_bytes([b[7 * k + 3], b[7 * k + 4], b[7 * k + 5], b[7 * k + 6]]);
        t[2 * k] = (lo & 0x0fff_ffff) as i64;
        t[2 * k + 1] = (hi >> 4) as i64;
    }
    center(&t)
}

/// p, limb by limb (28-bit radix).
const fn p_limb(i: usize) -> i64 {
    if i == 8 { M28 - 1 } else { M28 }
}

/// Canonical representative in [0, p) as 16 limbs in `[0, 2^28)`.
/// Input `<= 3B`.
#[inline(always)]
fn strong_reduce(a: &Repr) -> [i64; 16] {
    check(a, 3);
    let a = unpack(a);
    // Add 2p (limbs ~2^29 > 3B) so that every limb is non-negative.
    let mut t = [0i64; 16];
    for i in 0..16 {
        t[i] = a[i] as i64 + 2 * p_limb(i);
    }
    // Serial carry; top carry c in [0, 4). Folding it gives a value in
    // [0, 2^448 + 4(2^224 + 1)), which is < 2p.
    let mut c = 0i64;
    for x in t.iter_mut() {
        let y = *x + c;
        *x = y & M28;
        c = y >> 28;
    }
    t[0] += c;
    t[8] += c;
    // Subtract p; add it back if that went negative.
    let mut s = 0i64;
    for (i, x) in t.iter_mut().enumerate() {
        s += *x - p_limb(i);
        *x = s & M28;
        s >>= 28;
    }
    let m = s; // 0 or -1
    let mut s = 0i64;
    for (i, x) in t.iter_mut().enumerate() {
        s += *x + (p_limb(i) & m);
        *x = s & M28;
        s >>= 28;
    }
    t
}

/// Canonical 56-byte little-endian encoding. Input `<= 3B`.
#[inline(always)]
pub(crate) fn to_bytes(a: &Repr) -> [u8; 56] {
    let t = strong_reduce(a);
    let mut out = [0u8; 56];
    for k in 0..8 {
        let v = (t[2 * k] as u64) | ((t[2 * k + 1] as u64) << 28);
        out[7 * k..7 * k + 7].copy_from_slice(&v.to_le_bytes()[..7]);
    }
    out
}

/// All ones if a == 0 mod p, else 0. Input `<= 3B`.
#[inline(always)]
pub(crate) fn is_zero_mask(a: &Repr) -> u64 {
    let mut acc = 0i64;
    for x in strong_reduce(a) {
        acc |= x;
    }
    // acc < 2^28, so acc - 1 underflows (sets bit 63) iff acc == 0.
    0u64.wrapping_sub(((acc as u64).wrapping_sub(1)) >> 63)
}

// ---------------------------------------------------------------------------
// Linear operations
// ---------------------------------------------------------------------------

/// Limb-wise addition, no carry. Inputs `<= 2B` with `|a_i| + |b_i| <= 3B`;
/// output `a_i + b_i`.
#[inline(always)]
pub(crate) fn add(a: &Repr, b: &Repr) -> Repr {
    check(a, 2);
    check(b, 2);
    let c = [
        i32x4_add(a[0], b[0]),
        i32x4_add(a[1], b[1]),
        i32x4_add(a[2], b[2]),
        i32x4_add(a[3], b[3]),
    ];
    check(&c, 3);
    c
}

/// One centered parallel carry round on i32 lanes, `|v| <= 6B`: carries
/// are in [-3, 3], output `<= 2^27 + 6`.
#[inline(always)]
fn carry32(v: [v128; 4]) -> Repr {
    let half = i32x4_splat(1 << 27);
    let c: [v128; 4] = core::array::from_fn(|m| i32x4_shr(i32x4_add(v[m], half), 28));
    let r: [v128; 4] = core::array::from_fn(|m| i32x4_sub(v[m], i32x4_shl(c[m], 28)));
    let z = i32x4_splat(0);
    // Carry of limb i goes to limb i+1; c15 goes to limbs 0 and 8.
    [
        i32x4_add(r[0], i32x4_shuffle::<3, 4, 5, 6>(c[3], c[0])),
        i32x4_add(r[1], i32x4_shuffle::<3, 4, 5, 6>(c[0], c[1])),
        i32x4_add(
            i32x4_add(r[2], i32x4_shuffle::<3, 4, 5, 6>(c[1], c[2])),
            i32x4_shuffle::<3, 4, 5, 6>(c[3], z),
        ),
        i32x4_add(r[3], i32x4_shuffle::<3, 4, 5, 6>(c[2], c[3])),
    ]
}

/// a - b. Inputs `<= 3B`, output reduced.
#[inline(always)]
pub(crate) fn sub(a: &Repr, b: &Repr) -> Repr {
    check(a, 3);
    check(b, 3);
    carry32([
        i32x4_sub(a[0], b[0]),
        i32x4_sub(a[1], b[1]),
        i32x4_sub(a[2], b[2]),
        i32x4_sub(a[3], b[3]),
    ])
}

/// -a. Input `<= 3B`, output reduced.
#[inline(always)]
pub(crate) fn neg(a: &Repr) -> Repr {
    check(a, 3);
    let z = i32x4_splat(0);
    carry32([
        i32x4_sub(z, a[0]),
        i32x4_sub(z, a[1]),
        i32x4_sub(z, a[2]),
        i32x4_sub(z, a[3]),
    ])
}

/// If mask is all ones, a <- b. mask must be 0 or all ones.
#[inline(always)]
pub(crate) fn cmov(a: &mut Repr, b: &Repr, mask: u64) {
    let m = i64x2_splat(mask as i64);
    for i in 0..4 {
        a[i] = v128_bitselect(b[i], a[i], m);
    }
}

/// If mask is all ones, swap a and b. mask must be 0 or all ones.
#[inline(always)]
pub(crate) fn cswap(a: &mut Repr, b: &mut Repr, mask: u64) {
    let m = i64x2_splat(mask as i64);
    for i in 0..4 {
        let t = v128_and(v128_xor(a[i], b[i]), m);
        a[i] = v128_xor(a[i], t);
        b[i] = v128_xor(b[i], t);
    }
}

// ---------------------------------------------------------------------------
// Multiplication
// ---------------------------------------------------------------------------

#[repr(align(16))]
struct Aligned([u64; 2]);
static ZERO: Aligned = Aligned([0; 2]);

/// A zero vector that LLVM cannot constant-fold (see module docs).
#[inline(always)]
fn opaque_zero() -> v128 {
    // SAFETY: `ZERO.0` is 16 bytes at offset 0 of a 16-byte-aligned
    // static, and any bit pattern is a valid v128.
    unsafe { core::ptr::read_volatile(&ZERO.0 as *const [u64; 2] as *const v128) }
}

/// `a ^ k` limb-wise, with `k` from [`opaque_zero`]: hides the provenance
/// of inlined inputs (which may themselves be shuffles) from LLVM.
#[inline(always)]
fn hide(a: &Repr, k: v128) -> Repr {
    [
        v128_xor(a[0], k),
        v128_xor(a[1], k),
        v128_xor(a[2], k),
        v128_xor(a[3], k),
    ]
}

/// Merge "even" column pairs `e[p] = (2p, 2p+1)` and "odd" column pairs
/// `o[p] = (2p+1, 2p+2)` (p = 0..7) into column pairs `(2p, 2p+1)`.
#[inline(always)]
fn merge(e: &[v128; 7], o: &[v128; 7]) -> [v128; 8] {
    let z = i64x2_splat(0);
    let ad = i64x2_add;
    [
        ad(e[0], i64x2_shuffle::<1, 2>(z, o[0])),
        ad(e[1], i64x2_shuffle::<1, 2>(o[0], o[1])),
        ad(e[2], i64x2_shuffle::<1, 2>(o[1], o[2])),
        ad(e[3], i64x2_shuffle::<1, 2>(o[2], o[3])),
        ad(e[4], i64x2_shuffle::<1, 2>(o[3], o[4])),
        ad(e[5], i64x2_shuffle::<1, 2>(o[4], o[5])),
        ad(e[6], i64x2_shuffle::<1, 2>(o[5], o[6])),
        i64x2_shuffle::<1, 2>(o[6], z),
    ]
}

/// Accumulate `x` (limbs 4m..4m+3) times `y = [y_2t, y_2t, y_2t+1, y_2t+1]`
/// (`xr` = `x` with its halves swapped) into column pairs at `b = 2m + t`.
#[inline(always)]
fn quad(e: &mut [v128; 7], o: &mut [v128; 7], b: usize, x: v128, xr: v128, y: v128) {
    // (x_4m, x_4m+1) * y_2t       -> columns 2b + (0, 1)
    e[b] = i64x2_add(e[b], i64x2_extmul_low_i32x4(x, y));
    // (x_4m+2, x_4m+3) * y_2t     -> columns 2b + (2, 3)
    e[b + 1] = i64x2_add(e[b + 1], i64x2_extmul_low_i32x4(xr, y));
    // (x_4m, x_4m+1) * y_2t+1     -> columns 2b + (1, 2)
    o[b] = i64x2_add(o[b], i64x2_extmul_high_i32x4(xr, y));
    // (x_4m+2, x_4m+3) * y_2t+1   -> columns 2b + (3, 4)
    o[b + 1] = i64x2_add(o[b + 1], i64x2_extmul_high_i32x4(x, y));
}

/// 8x8 convolution of `x = (x0, x1)` and `y = (y0, y1)` (limbs 0..3, 4..7):
/// columns 0..14 (15 is zero) as i64 pairs `(2p, 2p+1)`, 32 extmuls.
/// `x` must be hidden (see [`hide`]).
///
/// With `zy[t] = [y_2t, y_2t, y_2t+1, y_2t+1]` and `xr` the half-rotated
/// `x`, each extmul yields two products in adjacent columns.
#[inline(always)]
fn conv8(x0: v128, x1: v128, y0: v128, y1: v128, k: v128) -> [v128; 8] {
    let zy0 = v128_xor(i32x4_shuffle::<0, 0, 1, 1>(y0, y0), k);
    let zy1 = v128_xor(i32x4_shuffle::<2, 2, 3, 3>(y0, y0), k);
    let zy2 = v128_xor(i32x4_shuffle::<0, 0, 1, 1>(y1, y1), k);
    let zy3 = v128_xor(i32x4_shuffle::<2, 2, 3, 3>(y1, y1), k);
    let xr0 = v128_xor(i32x4_shuffle::<2, 3, 0, 1>(x0, x0), k);
    let xr1 = v128_xor(i32x4_shuffle::<2, 3, 0, 1>(x1, x1), k);
    let z = i64x2_splat(0);
    let mut e = [z; 7];
    let mut o = [z; 7];
    // Written out (no loops) so that every extmul operand is a named,
    // hidden vector even if LLVM chooses not to unroll.
    quad(&mut e, &mut o, 0, x0, xr0, zy0);
    quad(&mut e, &mut o, 1, x0, xr0, zy1);
    quad(&mut e, &mut o, 2, x0, xr0, zy2);
    quad(&mut e, &mut o, 3, x0, xr0, zy3);
    quad(&mut e, &mut o, 2, x1, xr1, zy0);
    quad(&mut e, &mut o, 3, x1, xr1, zy1);
    quad(&mut e, &mut o, 4, x1, xr1, zy2);
    quad(&mut e, &mut o, 5, x1, xr1, zy3);
    merge(&e, &o)
}

/// Squaring convolution of `x = (x0, x1)`, same output layout as [`conv8`]:
/// 20 extmuls for the 36 distinct products. `x` must be hidden, and
/// `|x| < 2^30` (doubled terms must fit in i32).
#[inline(always)]
fn sqr8(x0: v128, x1: v128, k: v128) -> [v128; 8] {
    let z = i32x4_splat(0);
    let d0 = i32x4_shl(x0, 1);
    let d1 = i32x4_shl(x1, 1);
    let op = |v: v128| v128_xor(v, k);
    let ta = i32x4_shuffle::<0, 4, 2, 6>(x0, d0); // x0 2x0 x2 2x2
    let tb = i32x4_shuffle::<0, 4, 2, 6>(x1, d1); // x4 2x4 x6 2x6
    let ua = i32x4_shuffle::<1, 5, 3, 7>(z, x0); // 0  x1  0  x3
    let ub = i32x4_shuffle::<1, 5, 3, 7>(z, x1); // 0  x5  0  x7
    let s0 = op(i32x4_shuffle::<0, 0, 0, 0>(d0, d0)); // splat(2 x_i)
    let s1 = op(i32x4_shuffle::<1, 1, 1, 1>(d0, d0));
    let s2 = op(i32x4_shuffle::<2, 2, 2, 2>(d0, d0));
    let s3 = op(i32x4_shuffle::<3, 3, 3, 3>(d0, d0));
    let a45 = i64x2_shuffle::<0, 0>(x1, x1); // x4 x5 x4 x5
    let b67 = op(i32x4_shuffle::<2, 6, 3, 7>(d1, d1)); // 2x6 2x6 2x7 2x7
    let lo = i64x2_extmul_low_i32x4;
    let hi = i64x2_extmul_high_i32x4;
    let ad = i64x2_add;
    // e[p]: columns (2p, 2p+1); o[p]: columns (2p+1, 2p+2).
    let e = [
        lo(ta, x0),                 // x0 x0, 2 x0 x1
        hi(s0, x0),                 // 2 x0 (x2, x3)
        ad(hi(ta, x0), lo(s0, x1)), // x2 x2, 2 x2 x3; 2 x0 (x4, x5)
        ad(hi(s0, x1), lo(s2, x1)), // 2 x0 (x6, x7); 2 x2 (x4, x5)
        ad(lo(tb, x1), hi(s2, x1)), // x4 x4, 2 x4 x5; 2 x2 (x6, x7)
        lo(a45, b67),               // 2 x4 x6, 2 x5 x6
        hi(tb, x1),                 // x6 x6, 2 x6 x7
    ];
    let o = [
        lo(ua, x0),                 // 0, x1 x1
        hi(s1, x0),                 // 2 x1 (x2, x3)
        ad(hi(ua, x0), lo(s1, x1)), // 0, x3 x3; 2 x1 (x4, x5)
        ad(hi(s1, x1), lo(s3, x1)), // 2 x1 (x6, x7); 2 x3 (x4, x5)
        ad(lo(ub, x1), hi(s3, x1)), // 0, x5 x5; 2 x3 (x6, x7)
        hi(a45, b67),               // 2 x4 x7, 2 x5 x7
        hi(ub, x1),                 // 0, x7 x7
    ];
    merge(&e, &o)
}

/// Karatsuba recombination. With L = lo*lo, H = hi*hi, S = (lo+hi)*(lo+hi)
/// as 15-column convolutions and phi^2 = phi + 1, the 16 output columns are
///   low_j  = L_j + H_j + S_{j+8} - L_{j+8}
///   high_j = H_{j+8} + S_j - L_j + S_{j+8}         (j = 0..7)
#[inline(always)]
fn combine(l: &[v128; 8], h: &[v128; 8], s: &[v128; 8]) -> [v128; 8] {
    let mut f = [i64x2_splat(0); 8];
    for p in 0..4 {
        f[p] = i64x2_sub(i64x2_add(i64x2_add(l[p], h[p]), s[p + 4]), l[p + 4]);
        f[p + 4] = i64x2_add(i64x2_sub(i64x2_add(h[p + 4], s[p]), l[p]), s[p + 4]);
    }
    f
}

/// Carry 16 i64 columns `f[p] = (col 2p, col 2p+1)` with `|col| < 2^62.6`
/// and narrow to reduced i32 limbs.
///
/// Round 1 (floor): limbs `[0, 2^28)`, carries `|c| < 2^34.6`, so limbs
/// become `> -2^35.6` and `< 2^28 + 2^35.6`. Round 2 (centered): carries
/// `|c| < 2^7.6 + 2`, limbs `[-2^27, 2^27)` plus at most two carries,
/// i.e. `<= 2^27 + 2^9 = B`.
#[inline(always)]
fn carry64(f: [v128; 8]) -> Repr {
    let z = i64x2_splat(0);
    let mask = i64x2_splat(M28);
    let half = i64x2_splat(HALF);
    // Add the carry out of column i to column i+1; c15 to columns 0 and 8.
    #[inline(always)]
    fn spread(r: [v128; 8], c: [v128; 8], z: v128) -> [v128; 8] {
        let mut g = [z; 8];
        g[0] = i64x2_add(r[0], i64x2_shuffle::<1, 2>(c[7], c[0]));
        for p in 1..8 {
            g[p] = i64x2_add(r[p], i64x2_shuffle::<1, 2>(c[p - 1], c[p]));
        }
        g[4] = i64x2_add(g[4], i64x2_shuffle::<1, 2>(c[7], z));
        g
    }
    let c: [v128; 8] = core::array::from_fn(|p| i64x2_shr(f[p], 28));
    let r: [v128; 8] = core::array::from_fn(|p| v128_and(f[p], mask));
    let g = spread(r, c, z);
    let gh: [v128; 8] = core::array::from_fn(|p| i64x2_add(g[p], half));
    let c: [v128; 8] = core::array::from_fn(|p| i64x2_shr(gh[p], 28));
    let r: [v128; 8] = core::array::from_fn(|p| i64x2_sub(v128_and(gh[p], mask), half));
    let f = spread(r, c, z);
    let out = [
        i32x4_shuffle::<0, 2, 4, 6>(f[0], f[1]),
        i32x4_shuffle::<0, 2, 4, 6>(f[2], f[3]),
        i32x4_shuffle::<0, 2, 4, 6>(f[4], f[5]),
        i32x4_shuffle::<0, 2, 4, 6>(f[6], f[7]),
    ];
    check(&out, 1);
    out
}

/// a * b. Inputs `<= 3B`, output reduced.
///
/// Bound: let M = 3B. Half-sums are `<= 2M < 2^30` (fit in i32), so L and
/// H terms are `<= M^2` and S terms `<= 4M^2`. In [`combine`], `high_j`
/// collects `(7-j) + 4(j+1) + (j+1) + 4(7-j) = 40` units of `M^2` and
/// `low_j` at most 37, so every output column is `<= 360 B^2 < 2^62.5`.
/// (Intermediate sums may wrap; only the final column value matters.)
/// Signed, centered limbs are what make this fit: with limbs in
/// `[0, 2^28)` the bound would be 4x larger and overflow.
#[inline(never)]
pub(crate) fn mul(a: &Repr, b: &Repr) -> Repr {
    check(a, 3);
    check(b, 3);
    let k = opaque_zero();
    let a = hide(a, k);
    let b = hide(b, k);
    let l = conv8(a[0], a[1], b[0], b[1], k);
    let h = conv8(a[2], a[3], b[2], b[3], k);
    let s = conv8(
        i32x4_add(a[0], a[2]),
        i32x4_add(a[1], a[3]),
        i32x4_add(b[0], b[2]),
        i32x4_add(b[1], b[3]),
        k,
    );
    carry64(combine(&l, &h, &s))
}

/// a^2. Input `<= 3B`, output reduced. Same bound as [`mul`]; the doubled
/// half-sums in [`sqr8`] are `<= 12B < 2^31`.
#[inline(never)]
pub(crate) fn sqr(a: &Repr) -> Repr {
    check(a, 3);
    let k = opaque_zero();
    let a = hide(a, k);
    let l = sqr8(a[0], a[1], k);
    let h = sqr8(a[2], a[3], k);
    let s = sqr8(i32x4_add(a[0], a[2]), i32x4_add(a[1], a[3]), k);
    carry64(combine(&l, &h, &s))
}

/// a * k for k < 2^32. Input `<= 3B`, output reduced.
///
/// k is split into 16-bit halves so that both fit the signed i32 lanes of
/// `extmul`; each column is `|a| k < 2^28.6 * 2^32`.
#[inline(never)]
pub(crate) fn mul_small(a: &Repr, k: u32) -> Repr {
    check(a, 3);
    let z = opaque_zero();
    let a = hide(a, z);
    let k0 = v128_xor(i32x4_splat((k & 0xffff) as i32), z);
    let k1 = v128_xor(i32x4_splat((k >> 16) as i32), z);
    let mut f = [i64x2_splat(0); 8];
    for m in 0..4 {
        f[2 * m] = i64x2_add(
            i64x2_extmul_low_i32x4(a[m], k0),
            i64x2_shl(i64x2_extmul_low_i32x4(a[m], k1), 16),
        );
        f[2 * m + 1] = i64x2_add(
            i64x2_extmul_high_i32x4(a[m], k0),
            i64x2_shl(i64x2_extmul_high_i32x4(a[m], k1), 16),
        );
    }
    carry64(f)
}

#[cfg(test)]
mod tests {
    //! This backend against the portable one, at this backend's bounds.

    use super::super::{MASK56, portable};
    use super::*;
    use crate::testutil::Rng;

    const P56: Limbs = {
        let mut l = [MASK56; 8];
        l[4] = MASK56 - 1;
        l
    };

    fn raw(l: &[i64; 16]) -> Repr {
        let mut r = [0i32; 16];
        for i in 0..16 {
            r[i] = l[i] as i32;
            assert_eq!(r[i] as i64, l[i]);
        }
        pack(&r)
    }

    /// Value of signed 28-bit limbs, computed with the portable backend only,
    /// as a reduced portable element.
    fn to_pt(a: &Repr) -> Limbs {
        let mut acc = [0u64; 8];
        for (i, &x) in unpack(a).iter().enumerate() {
            let mut pow = [0u64; 8];
            pow[i / 2] = 1 << (28 * (i % 2));
            let t = portable::mul_small(&pow, x.unsigned_abs());
            acc = if x >= 0 {
                portable::sub(&acc, &portable::neg(&t))
            } else {
                portable::sub(&acc, &t)
            };
        }
        acc
    }

    fn pt_bytes(l: &Limbs) -> [u8; 56] {
        portable::to_bytes(l)
    }

    /// Limbs with `|l| <= m`, drawn from several extreme patterns.
    fn limbs_at(rng: &mut Rng, m: i64) -> [i64; 16] {
        let mut l = [0i64; 16];
        let pat = rng.next_u64() % 7;
        for (i, x) in l.iter_mut().enumerate() {
            let r = rng.next_u64();
            *x = match pat {
                0 => m,
                1 => -m,
                2 => {
                    if i % 2 == 0 {
                        m
                    } else {
                        -m
                    }
                }
                3 => [m, -m, 0][(r % 3) as usize],
                4 => m - (r >> 40) as i64,
                _ => (r % (2 * m as u64 + 1)) as i64 - m,
            };
        }
        l
    }

    fn assert_reduced(a: &Repr) {
        for x in unpack(a) {
            assert!((x as i64).abs() <= B, "limb {x} not reduced");
        }
    }

    #[test]
    fn from_limbs56_and_bytes() {
        let mut rng = Rng::new(7);
        let mut cases = std::vec![[(1u64 << 59) - 1; 8], [0; 8], P56, [MASK56; 8]];
        for _ in 0..2000 {
            cases.push(core::array::from_fn(|_| rng.next_u64() >> 5));
        }
        for l in cases {
            let a = from_limbs56(&l);
            for x in unpack(&a) {
                assert!((x as i64).abs() <= (1 << 27) + 2);
            }
            assert_eq!(to_bytes(&a), pt_bytes(&l));
            assert_eq!(pt_bytes(&to_pt(&a)), pt_bytes(&l));
        }
        for b in [[0xffu8; 56], [0u8; 56], [0x80; 56]] {
            let a = from_bytes(&b);
            for x in unpack(&a) {
                assert!((x as i64).abs() <= (1 << 27) + 2);
            }
            assert_eq!(to_bytes(&a), pt_bytes(&portable::from_bytes(&b)));
        }
    }

    #[test]
    fn ops_at_bounds_match_portable() {
        let mut rng = Rng::new(8);
        for _ in 0..3000 {
            // Everything except add at the 3B input bound.
            let (a, b) = (
                raw(&limbs_at(&mut rng, 3 * B)),
                raw(&limbs_at(&mut rng, 3 * B)),
            );
            let (pa, pb) = (to_pt(&a), to_pt(&b));
            assert_eq!(to_bytes(&a), pt_bytes(&pa));
            assert_eq!(is_zero_mask(&a), portable::is_zero_mask(&pa));

            let m = mul(&a, &b);
            assert_reduced(&m);
            assert_eq!(to_bytes(&m), pt_bytes(&portable::mul(&pa, &pb)));
            assert_eq!(pt_bytes(&to_pt(&m)), to_bytes(&m));

            let s = sqr(&a);
            assert_reduced(&s);
            assert_eq!(to_bytes(&s), pt_bytes(&portable::sqr(&pa)));

            for k in [
                0u32,
                1,
                39081,
                0xffff,
                0x1_0000,
                0x8000_0000,
                u32::MAX,
                rng.next_u64() as u32,
            ] {
                let r = mul_small(&a, k);
                assert_reduced(&r);
                assert_eq!(to_bytes(&r), pt_bytes(&portable::mul_small(&pa, k)));
            }

            let d = sub(&a, &b);
            assert_reduced(&d);
            assert_eq!(to_bytes(&d), pt_bytes(&portable::sub(&pa, &pb)));
            let n = neg(&a);
            assert_reduced(&n);
            assert_eq!(to_bytes(&n), pt_bytes(&portable::neg(&pa)));

            // add at 2B + B (the largest allowed sum) is exact limb-wise ...
            let (lc, ld) = (limbs_at(&mut rng, 2 * B), limbs_at(&mut rng, B));
            let (c, d) = (raw(&lc), raw(&ld));
            let sum = add(&c, &d);
            for (i, x) in unpack(&sum).iter().enumerate() {
                assert_eq!(*x as i64, lc[i] + ld[i]);
            }
            let (pc, pd) = (to_pt(&c), to_pt(&d));
            assert_eq!(
                to_bytes(&sum),
                pt_bytes(&portable::sub(&pc, &portable::neg(&pd)))
            );
            // ... and valid input to mul and sqr.
            assert_eq!(to_bytes(&mul(&sum, &sum)), to_bytes(&sqr(&sum)));
            assert_eq!(
                to_bytes(&mul(&sum, &b)),
                pt_bytes(&portable::mul(&to_pt(&sum), &pb))
            );
        }
    }

    #[test]
    fn zero_representatives() {
        let zero = from_limbs56(&[0; 8]);
        let p = from_limbs56(&P56);
        let two_p = from_limbs56(&portable::add(&P56, &P56));
        // p with its uncentered limbs (all 2^28 - 1 <= 3B).
        let p_raw = raw(&core::array::from_fn(p_limb));
        let minus_p_raw = raw(&core::array::from_fn(|i| -p_limb(i)));
        for z in [
            zero,
            p,
            two_p,
            neg(&p),
            p_raw,
            minus_p_raw,
            sub(&p_raw, &zero),
            sub(&p, &p),
        ] {
            assert_eq!(is_zero_mask(&z), u64::MAX);
            assert_eq!(to_bytes(&z), [0u8; 56]);
        }
        let one = from_limbs56(&[1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(is_zero_mask(&one), 0);
        assert_eq!(is_zero_mask(&neg(&one)), 0);
    }

    #[test]
    fn cmov_cswap() {
        let mut rng = Rng::new(9);
        let a = raw(&limbs_at(&mut rng, 3 * B));
        let b = raw(&limbs_at(&mut rng, 3 * B));
        let mut x = a;
        cmov(&mut x, &b, 0);
        assert_eq!(unpack(&x), unpack(&a));
        cmov(&mut x, &b, u64::MAX);
        assert_eq!(unpack(&x), unpack(&b));
        let (mut x, mut y) = (a, b);
        cswap(&mut x, &mut y, 0);
        assert_eq!((unpack(&x), unpack(&y)), (unpack(&a), unpack(&b)));
        cswap(&mut x, &mut y, u64::MAX);
        assert_eq!((unpack(&x), unpack(&y)), (unpack(&b), unpack(&a)));
    }
}
