//! x86_64 field backend: `mul` and `sqr` in inline assembly.
//!
//! Same representation, algorithm and limb bounds as [`super::portable`]
//! (8 x 56-bit limbs in `u64`, Hamburg "golden ratio" Karatsuba with
//! phi = 2^224); in fact the asm computes exactly the same integers as the
//! portable code, so outputs are limb-for-limb identical (the tests below
//! check this). Only baseline x86_64 instructions are used (`mul`, `add`,
//! `adc`, `sub`, `sbb`, `shrd`, `and`): no BMI2/ADX, so it runs on every
//! x86_64 CPU (and under Rosetta 2).
//!
//! # Why asm
//!
//! Each output column pair keeps two 128-bit accumulators (plus, in `mul`,
//! one for the Karatsuba middle term) in registers, and every partial
//! product is a `mul` with a memory operand followed by an `add`/`adc` (or
//! `sub`/`sbb`) pair. All operands are addressed from two or three base
//! pointers, so the whole routine fits in the 13 GPRs available to inline
//! asm (rsp, rbx and rbp are excluded) with no spills, and the only shifts
//! are one `shrd`/`shr` per accumulator per column. LLVM compiles the
//! portable `u128` code with ~50 spill stores (`sqr`) or as a rolled loop
//! (`mul`).
//!
//! The linear precomputation (Karatsuba sums, doubled limbs) is also done in
//! the asm, into an uninitialised stack scratch buffer, and the result limbs
//! are returned in registers. This way every store and the load that reads
//! it back have the same 8-byte width, so store-to-load forwarding always
//! applies; an earlier version that let Rust vectorise the precomputation
//! and copy the result out of memory with 16-byte loads hit forwarding
//! stalls and was about 25% slower (under Rosetta 2).
//!
//! Everything else (add/sub/neg, `mul_small`, encoding, `cmov`/`cswap`,
//! `is_zero_mask`) is re-exported from the portable backend: those are
//! linear-time, LLVM already compiles them well (the masked select/swap is
//! vectorised with SSE2, which beats a scalar `cmov` per limb), and they are
//! not where the time goes.
//!
//! # Constant time
//!
//! The asm has no branches and only fixed memory addresses relative to the
//! operand pointers; `mul`, `add`/`adc`, `shrd` have data-independent
//! timing on x86_64.

use core::arch::asm;
use core::mem::MaybeUninit;

use super::{Limbs, MASK56};

pub(crate) use super::portable::{
    Repr, add, cmov, cswap, from_bytes, from_limbs56, is_zero_mask, mul_small, neg, sub, to_bytes,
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

/// a * b. Inputs < 2^59, output reduced (limbs < 2^57).
///
/// Bounds: aa = a_lo + a_hi < 2^60, bb < 2^60, bbb = bb + b_hi < 2^61, so
/// every partial product is < 2^121 and every column sum of four of them
/// (plus the incoming carry) fits comfortably in a 128-bit accumulator.
/// The middle-term accumulator is updated as `acc1 += a1; acc1 -= accum2`
/// in wrapping 2^128 arithmetic; the true value is non-negative, so this
/// is exact and identical to the portable code.
#[inline]
pub(crate) fn mul(a: &Limbs, b: &Limbs) -> Limbs {
    check(a, 59);
    check(b, 59);
    // Scratch: e[0..4] = aa, e[4..8] = bb, e[8..12] = bbb, e[12..20] = the
    // result columns before the final carry fold. Written and read only by
    // the asm, with 8-byte accesses (so store-to-load forwarding always
    // applies), hence uninitialised.
    let mut e = MaybeUninit::<[u64; 20]>::uninit();
    let (c0, c1, c2, c3, c4, c5, c6, c7): (u64, u64, u64, u64, u64, u64, u64, u64);
    // SAFETY: reads a[0..8] and b[0..8]; writes then reads e[0..20]; all in
    // bounds, and nothing is read from e before the asm writes it. Clobbers
    // only the declared registers and flags; no stack use.
    unsafe {
        asm!(
            // e[0..4] = aa = a_lo + a_hi, e[4..8] = bb = b_lo + b_hi, e[8..12] = bbb = bb + b_hi
            "mov rax, qword ptr [{pa}]",
            "add rax, qword ptr [{pa} + 32]",
            "mov qword ptr [{pe}], rax",
            "mov rax, qword ptr [{pb}]",
            "mov rdx, qword ptr [{pb} + 32]",
            "add rax, rdx",
            "mov qword ptr [{pe} + 32], rax",
            "add rax, rdx",
            "mov qword ptr [{pe} + 64], rax",
            "mov rax, qword ptr [{pa} + 8]",
            "add rax, qword ptr [{pa} + 40]",
            "mov qword ptr [{pe} + 8], rax",
            "mov rax, qword ptr [{pb} + 8]",
            "mov rdx, qword ptr [{pb} + 40]",
            "add rax, rdx",
            "mov qword ptr [{pe} + 40], rax",
            "add rax, rdx",
            "mov qword ptr [{pe} + 72], rax",
            "mov rax, qword ptr [{pa} + 16]",
            "add rax, qword ptr [{pa} + 48]",
            "mov qword ptr [{pe} + 16], rax",
            "mov rax, qword ptr [{pb} + 16]",
            "mov rdx, qword ptr [{pb} + 48]",
            "add rax, rdx",
            "mov qword ptr [{pe} + 48], rax",
            "add rax, rdx",
            "mov qword ptr [{pe} + 80], rax",
            "mov rax, qword ptr [{pa} + 24]",
            "add rax, qword ptr [{pa} + 56]",
            "mov qword ptr [{pe} + 24], rax",
            "mov rax, qword ptr [{pb} + 24]",
            "mov rdx, qword ptr [{pb} + 56]",
            "add rax, rdx",
            "mov qword ptr [{pe} + 56], rax",
            "add rax, rdx",
            "mov qword ptr [{pe} + 88], rax",
            // Column 0: t = accum2; x1 += a1 - t; x0 += a0 + t
            "mov rax, qword ptr [{pa}]",
            "mul qword ptr [{pb}]",
            "mov {tl}, rax",
            "mov {th}, rdx",
            "mov rax, qword ptr [{pa} + 8]",
            "mul qword ptr [{pb} + 56]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 16]",
            "mul qword ptr [{pb} + 48]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 24]",
            "mul qword ptr [{pb} + 40]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pe}]",
            "mul qword ptr [{pe} + 32]",
            "mov {x1l}, rax",
            "mov {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 8]",
            "mul qword ptr [{pe} + 88]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 16]",
            "mul qword ptr [{pe} + 80]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 24]",
            "mul qword ptr [{pe} + 72]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 32]",
            "mul qword ptr [{pb} + 32]",
            "mov {x0l}, rax",
            "mov {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 40]",
            "mul qword ptr [{pe} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 48]",
            "mul qword ptr [{pe} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 56]",
            "mul qword ptr [{pe} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, {tl}",
            "sbb {x1h}, {th}",
            "add {x0l}, {tl}",
            "adc {x0h}, {th}",
            // c[0] = x0 mod 2^56, c[4] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 96], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 128], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Column 1: t = accum2; x1 += a1 - t; x0 += a0 + t
            "mov rax, qword ptr [{pa}]",
            "mul qword ptr [{pb} + 8]",
            "mov {tl}, rax",
            "mov {th}, rdx",
            "mov rax, qword ptr [{pa} + 8]",
            "mul qword ptr [{pb}]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 16]",
            "mul qword ptr [{pb} + 56]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 24]",
            "mul qword ptr [{pb} + 48]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pe}]",
            "mul qword ptr [{pe} + 40]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 8]",
            "mul qword ptr [{pe} + 32]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 16]",
            "mul qword ptr [{pe} + 88]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 24]",
            "mul qword ptr [{pe} + 80]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 32]",
            "mul qword ptr [{pb} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 40]",
            "mul qword ptr [{pb} + 32]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 48]",
            "mul qword ptr [{pe} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 56]",
            "mul qword ptr [{pe} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, {tl}",
            "sbb {x1h}, {th}",
            "add {x0l}, {tl}",
            "adc {x0h}, {th}",
            // c[1] = x0 mod 2^56, c[5] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 104], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 136], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Column 2: t = accum2; x1 += a1 - t; x0 += a0 + t
            "mov rax, qword ptr [{pa}]",
            "mul qword ptr [{pb} + 16]",
            "mov {tl}, rax",
            "mov {th}, rdx",
            "mov rax, qword ptr [{pa} + 8]",
            "mul qword ptr [{pb} + 8]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 16]",
            "mul qword ptr [{pb}]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 24]",
            "mul qword ptr [{pb} + 56]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pe}]",
            "mul qword ptr [{pe} + 48]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 8]",
            "mul qword ptr [{pe} + 40]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 16]",
            "mul qword ptr [{pe} + 32]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 24]",
            "mul qword ptr [{pe} + 88]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 32]",
            "mul qword ptr [{pb} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 40]",
            "mul qword ptr [{pb} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 48]",
            "mul qword ptr [{pb} + 32]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 56]",
            "mul qword ptr [{pe} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, {tl}",
            "sbb {x1h}, {th}",
            "add {x0l}, {tl}",
            "adc {x0h}, {th}",
            // c[2] = x0 mod 2^56, c[6] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 112], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 144], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Column 3: t = accum2; x1 += a1 - t; x0 += a0 + t
            "mov rax, qword ptr [{pa}]",
            "mul qword ptr [{pb} + 24]",
            "mov {tl}, rax",
            "mov {th}, rdx",
            "mov rax, qword ptr [{pa} + 8]",
            "mul qword ptr [{pb} + 16]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 16]",
            "mul qword ptr [{pb} + 8]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pa} + 24]",
            "mul qword ptr [{pb}]",
            "add {tl}, rax",
            "adc {th}, rdx",
            "mov rax, qword ptr [{pe}]",
            "mul qword ptr [{pe} + 56]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 8]",
            "mul qword ptr [{pe} + 48]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 16]",
            "mul qword ptr [{pe} + 40]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 24]",
            "mul qword ptr [{pe} + 32]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 32]",
            "mul qword ptr [{pb} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 40]",
            "mul qword ptr [{pb} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 48]",
            "mul qword ptr [{pb} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 56]",
            "mul qword ptr [{pb} + 32]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, {tl}",
            "sbb {x1h}, {th}",
            "add {x0l}, {tl}",
            "adc {x0h}, {th}",
            // c[3] = x0 mod 2^56, c[7] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 120], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 152], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Fold the final carries (2^448 = 2^224 + 1); c[0..8] -> registers
            "add {x0l}, {x1l}",
            "adc {x0h}, {x1h}",
            "add {x0l}, qword ptr [{pe} + 128]",
            "adc {x0h}, 0",
            "add {x1l}, qword ptr [{pe} + 96]",
            "adc {x1h}, 0",
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov rdx, {x1l}",
            "and rdx, {mask}",
            "shrd {x0l}, {x0h}, 56",
            "add {x0l}, qword ptr [{pe} + 136]",
            "shrd {x1l}, {x1h}, 56",
            "add {x1l}, qword ptr [{pe} + 104]",
            "mov {x0h}, qword ptr [{pe} + 112]",
            "mov {x1h}, qword ptr [{pe} + 120]",
            "mov {tl}, qword ptr [{pe} + 144]",
            "mov {th}, qword ptr [{pe} + 152]",
            pa = in(reg) a.as_ptr(),
            pb = in(reg) b.as_ptr(),
            pe = in(reg) e.as_mut_ptr(),
            mask = in(reg) MASK56,
            x0l = out(reg) c5,
            x0h = out(reg) c2,
            x1l = out(reg) c1,
            x1h = out(reg) c3,
            tl = out(reg) c6,
            th = out(reg) c7,
            out("rax") c4,
            out("rdx") c0,
            options(nostack),
        );
    }
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// a^2. Input < 2^59, output reduced.
///
/// Same column formulas as `portable::sqr` (with lo = a[0..4], hi = a[4..8],
/// s = lo + hi < 2^60 and doubled copies < 2^61, products < 2^121):
///   c[i]   = low_i(lo,lo) + low_i(hi,hi) + 2 up_i(lo,hi) + up_i(hi,hi)
///   c[i+4] = low_i(s,s) - low_i(lo,lo) + up_i(s,s) + up_i(hi,hi)
/// Each product of the shared terms low_i(lo,lo) and up_i(hi,hi) is added
/// to / subtracted from both accumulators directly. This is modular 2^128
/// arithmetic: intermediate values may wrap, but the true column values are
/// non-negative and < 2^128, so the result is exact.
#[inline]
pub(crate) fn sqr(a: &Limbs) -> Limbs {
    check(a, 59);
    // Scratch: e[0..4] = s, e[4..8] = 2 lo, e[8..12] = 2 hi, e[12..16] = 2 s,
    // e[16..24] = the result columns before the final carry fold. Written
    // and read only by the asm (8-byte accesses), hence uninitialised.
    let mut e = MaybeUninit::<[u64; 24]>::uninit();
    let (c0, c1, c2, c3, c4, c5, c6, c7): (u64, u64, u64, u64, u64, u64, u64, u64);
    // SAFETY: reads a[0..8]; writes then reads e[0..24]; all in bounds, and
    // nothing is read from e before the asm writes it. Clobbers only the
    // declared registers and flags; no stack use.
    unsafe {
        asm!(
            // e[0..4] = s = lo + hi, e[4..8] = 2 lo, e[8..12] = 2 hi, e[12..16] = 2 s
            "mov rax, qword ptr [{pa}]",
            "mov rdx, qword ptr [{pa} + 32]",
            "lea {tl}, [rax + rax]",
            "mov qword ptr [{pe} + 32], {tl}",
            "lea {tl}, [rdx + rdx]",
            "mov qword ptr [{pe} + 64], {tl}",
            "add rax, rdx",
            "mov qword ptr [{pe}], rax",
            "add rax, rax",
            "mov qword ptr [{pe} + 96], rax",
            "mov rax, qword ptr [{pa} + 8]",
            "mov rdx, qword ptr [{pa} + 40]",
            "lea {tl}, [rax + rax]",
            "mov qword ptr [{pe} + 40], {tl}",
            "lea {tl}, [rdx + rdx]",
            "mov qword ptr [{pe} + 72], {tl}",
            "add rax, rdx",
            "mov qword ptr [{pe} + 8], rax",
            "add rax, rax",
            "mov qword ptr [{pe} + 104], rax",
            "mov rax, qword ptr [{pa} + 16]",
            "mov rdx, qword ptr [{pa} + 48]",
            "lea {tl}, [rax + rax]",
            "mov qword ptr [{pe} + 48], {tl}",
            "lea {tl}, [rdx + rdx]",
            "mov qword ptr [{pe} + 80], {tl}",
            "add rax, rdx",
            "mov qword ptr [{pe} + 16], rax",
            "add rax, rax",
            "mov qword ptr [{pe} + 112], rax",
            "mov rax, qword ptr [{pa} + 24]",
            "mov rdx, qword ptr [{pa} + 56]",
            "lea {tl}, [rax + rax]",
            "mov qword ptr [{pe} + 56], {tl}",
            "lea {tl}, [rdx + rdx]",
            "mov qword ptr [{pe} + 88], {tl}",
            "add rax, rdx",
            "mov qword ptr [{pe} + 24], rax",
            "add rax, rax",
            "mov qword ptr [{pe} + 120], rax",
            // Column 0: x0 += low(hi) + 2 up(lo, hi) + low(lo) + up(hi)
            //           x1 += low(s) + up(s) - low(lo) + up(hi)
            "mov rax, qword ptr [{pa} + 32]",
            "mul qword ptr [{pa} + 32]",
            "mov {x0l}, rax",
            "mov {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 40]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 48]",
            "mul qword ptr [{pa} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 56]",
            "mul qword ptr [{pa} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe}]",
            "mul qword ptr [{pe}]",
            "mov {x1l}, rax",
            "mov {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 104]",
            "mul qword ptr [{pe} + 24]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 16]",
            "mul qword ptr [{pe} + 16]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pa}]",
            "mul qword ptr [{pa}]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, rax",
            "sbb {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 72]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 48]",
            "mul qword ptr [{pa} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            // c[0] = x0 mod 2^56, c[4] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 128], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 160], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Column 1: x0 += low(hi) + 2 up(lo, hi) + low(lo) + up(hi)
            //           x1 += low(s) + up(s) - low(lo) + up(hi)
            "mov rax, qword ptr [{pe} + 64]",
            "mul qword ptr [{pa} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 48]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 56]",
            "mul qword ptr [{pa} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 96]",
            "mul qword ptr [{pe} + 8]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 112]",
            "mul qword ptr [{pe} + 24]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 32]",
            "mul qword ptr [{pa} + 8]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, rax",
            "sbb {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 80]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            // c[1] = x0 mod 2^56, c[5] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 136], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 168], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Column 2: x0 += low(hi) + 2 up(lo, hi) + low(lo) + up(hi)
            //           x1 += low(s) + up(s) - low(lo) + up(hi)
            "mov rax, qword ptr [{pe} + 64]",
            "mul qword ptr [{pa} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pa} + 40]",
            "mul qword ptr [{pa} + 40]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 56]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 96]",
            "mul qword ptr [{pe} + 16]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 8]",
            "mul qword ptr [{pe} + 8]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 24]",
            "mul qword ptr [{pe} + 24]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 32]",
            "mul qword ptr [{pa} + 16]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, rax",
            "sbb {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 8]",
            "mul qword ptr [{pa} + 8]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, rax",
            "sbb {x1h}, rdx",
            "mov rax, qword ptr [{pa} + 56]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            // c[2] = x0 mod 2^56, c[6] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 144], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 176], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Column 3: x0 += low(hi) + 2 up(lo, hi) + low(lo) + up(hi)
            //           x1 += low(s) + up(s) - low(lo) + up(hi)
            "mov rax, qword ptr [{pe} + 64]",
            "mul qword ptr [{pa} + 56]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 72]",
            "mul qword ptr [{pa} + 48]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "mov rax, qword ptr [{pe} + 96]",
            "mul qword ptr [{pe} + 24]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 104]",
            "mul qword ptr [{pe} + 16]",
            "add {x1l}, rax",
            "adc {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 32]",
            "mul qword ptr [{pa} + 24]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, rax",
            "sbb {x1h}, rdx",
            "mov rax, qword ptr [{pe} + 40]",
            "mul qword ptr [{pa} + 16]",
            "add {x0l}, rax",
            "adc {x0h}, rdx",
            "sub {x1l}, rax",
            "sbb {x1h}, rdx",
            // c[3] = x0 mod 2^56, c[7] = x1 mod 2^56; x0 >>= 56, x1 >>= 56
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 152], rax",
            "shrd {x0l}, {x0h}, 56",
            "shr {x0h}, 56",
            "mov rax, {x1l}",
            "and rax, {mask}",
            "mov qword ptr [{pe} + 184], rax",
            "shrd {x1l}, {x1h}, 56",
            "shr {x1h}, 56",
            // Fold the final carries (2^448 = 2^224 + 1); c[0..8] -> registers
            "add {x0l}, {x1l}",
            "adc {x0h}, {x1h}",
            "add {x0l}, qword ptr [{pe} + 160]",
            "adc {x0h}, 0",
            "add {x1l}, qword ptr [{pe} + 128]",
            "adc {x1h}, 0",
            "mov rax, {x0l}",
            "and rax, {mask}",
            "mov rdx, {x1l}",
            "and rdx, {mask}",
            "shrd {x0l}, {x0h}, 56",
            "add {x0l}, qword ptr [{pe} + 168]",
            "shrd {x1l}, {x1h}, 56",
            "add {x1l}, qword ptr [{pe} + 136]",
            "mov {x0h}, qword ptr [{pe} + 144]",
            "mov {x1h}, qword ptr [{pe} + 152]",
            "mov {tl}, qword ptr [{pe} + 176]",
            "mov {th}, qword ptr [{pe} + 184]",
            pa = in(reg) a.as_ptr(),
            pe = in(reg) e.as_mut_ptr(),
            mask = in(reg) MASK56,
            x0l = out(reg) c5,
            x0h = out(reg) c2,
            x1l = out(reg) c1,
            x1h = out(reg) c3,
            tl = out(reg) c6,
            th = out(reg) c7,
            out("rax") c4,
            out("rdx") c0,
            options(nostack),
        );
    }
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

#[cfg(test)]
mod tests {
    use super::super::portable;
    use super::*;
    use crate::testutil::Rng;

    const B59: u64 = (1 << 59) - 1;

    fn rand_limbs(rng: &mut Rng, bits: u32) -> Limbs {
        core::array::from_fn(|_| rng.next_u64() >> (64 - bits))
    }

    /// Structured inputs at the bounds: all-max, all-zero, single max limb,
    /// alternating, p and 8p-style patterns, plus random values with limbs
    /// < 2^59 and random values biased to the top of the range.
    fn cases(rng: &mut Rng) -> std::vec::Vec<Limbs> {
        let mut v = std::vec::Vec::new();
        for &m in &[B59, MASK56, (1 << 57) - 1, (1 << 58) - 1, 1, 0] {
            v.push([m; 8]);
            for k in 0..8 {
                let mut l = [0u64; 8];
                l[k] = m;
                v.push(l);
                let mut l = [m; 8];
                l[k] = 0;
                v.push(l);
            }
            v.push([m, 0, m, 0, m, 0, m, 0]);
            v.push([0, m, 0, m, 0, m, 0, m]);
            v.push([m, m, m, m, 0, 0, 0, 0]);
            v.push([0, 0, 0, 0, m, m, m, m]);
        }
        let mut p = [MASK56; 8];
        p[4] = MASK56 - 1;
        v.push(p);
        for _ in 0..2000 {
            v.push(rand_limbs(rng, 59));
            // Top-heavy: each limb max or near max.
            v.push(core::array::from_fn(|_| B59 - (rng.next_u64() & 0xff)));
            // Mixed: each limb independently max, zero or random.
            v.push(core::array::from_fn(|_| match rng.next_u64() % 3 {
                0 => B59,
                1 => 0,
                _ => rng.next_u64() >> 5,
            }));
        }
        v
    }

    fn assert_reduced(c: &Limbs) {
        for &x in c {
            assert!(x < 1 << 57, "output limb not < 2^57: {c:x?}");
        }
    }

    #[test]
    fn mul_matches_portable_at_bounds() {
        let mut rng = Rng::new(8664);
        let cs = cases(&mut rng);
        // All structured pairs among the first cases, then random pairs.
        let nstruct = cs.len() - 6000;
        for x in &cs[..nstruct] {
            for y in &cs[..nstruct] {
                let c = mul(x, y);
                assert_reduced(&c);
                assert_eq!(c, portable::mul(x, y), "mul({x:x?}, {y:x?})");
            }
        }
        for w in cs.windows(2) {
            let c = mul(&w[0], &w[1]);
            assert_reduced(&c);
            assert_eq!(c, portable::mul(&w[0], &w[1]));
            let c = mul(&w[0], &w[0]);
            assert_eq!(c, portable::mul(&w[0], &w[0]));
        }
    }

    #[test]
    fn sqr_matches_portable_at_bounds() {
        let mut rng = Rng::new(58664);
        for x in cases(&mut rng) {
            let c = sqr(&x);
            assert_reduced(&c);
            assert_eq!(c, portable::sqr(&x), "sqr({x:x?})");
            assert_eq!(c, mul(&x, &x));
        }
    }

    #[test]
    fn all_max_inputs() {
        let m = [B59; 8];
        let c = mul(&m, &m);
        assert_reduced(&c);
        assert_eq!(c, portable::mul(&m, &m));
        let c = sqr(&m);
        assert_reduced(&c);
        assert_eq!(c, portable::sqr(&m));
    }

    #[test]
    fn chained_reduced_outputs() {
        // Outputs (< 2^57) and sums of them (< 2^59) fed back in.
        let mut rng = Rng::new(0xc4a1);
        let mut x = [(1 << 57) - 1; 8];
        let mut y = rand_limbs(&mut rng, 57);
        let (mut px, mut py) = (x, y);
        for _ in 0..5000 {
            let s = add(&add(&x, &y), &y);
            let ps = portable::add(&portable::add(&px, &py), &py);
            let s = mul(&s, &x);
            let ps = portable::mul(&ps, &px);
            let t = sqr(&add(&s, &y));
            let pt = portable::sqr(&portable::add(&ps, &py));
            assert_reduced(&s);
            assert_reduced(&t);
            assert_eq!(s, ps);
            assert_eq!(t, pt);
            (x, y, px, py) = (t, s, pt, ps);
        }
    }
}
