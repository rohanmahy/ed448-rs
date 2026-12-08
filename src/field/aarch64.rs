//! aarch64 field backend: `mul` and `sqr` in inline assembly.
//!
//! Same representation and limb bounds as [`super::portable`] (8 x 56-bit
//! limbs in `u64`, see `super` for the contract), and the same algorithm:
//! Hamburg's "golden ratio" Karatsuba (p = phi^2 - phi - 1, phi = 2^224), so
//! the outputs are bit-for-bit identical to the portable backend. Every
//! other primitive is re-exported from the portable backend: they are short,
//! linear-time and LLVM's code for them is already good (and is free to
//! interleave them with the surrounding curve formulas).
//!
//! What the assembly buys over the (already good) LLVM code for the u128
//! version:
//! * operands and results stay in registers (`a` and the result in
//!   x2..x9) and nothing is spilled, whereas LLVM spills part of the u128
//!   accumulator state of `portable::mul` to the stack;
//! * every 128-bit column sum is a `mul`/`umulh` + `adds`/`adc` chain held in
//!   a register pair, and each column is summed *before* the carry from the
//!   previous column is added, so the serial carry chain only costs
//!   `adds`/`adc`/`extr` per column (lower latency);
//! * `sqr` forms the doubled operands on the fly and keeps the whole
//!   computation (32 products) in registers.
//!
//! Measured on Apple M4 Pro (cycles at ~3.9 GHz, inlined, vs portable):
//! `mul` latency ~46 vs ~50, throughput ~43 vs ~44; `sqr` latency ~37 vs
//! ~39, throughput ~30 vs ~34.
//!
//! Constant time: straight-line code, no branches, and the only memory
//! accesses are loads of `b` at fixed offsets.
//!
//! The instruction sequences were produced by a small generator script and
//! then pasted here; the comments mark the structure (column `i` and
//! `i + 4` are computed together, as in `portable::mul`).

use core::arch::asm;

use super::Limbs;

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
/// Register use: a[k] in x(2+k) on entry, c[k] in x(2+k) on exit; x0 points
/// to b; bb = b_lo + b_hi stays in x10..x13; aa = a_lo + a_hi and
/// bbb = bb + b_hi are formed on the fly (x1, x30); x26/x27 hold loaded b
/// limbs and x24/x25 the product halves. The two 128-bit column
/// accumulators are x14:x15 (columns 0..3, first used for `acc2`) and
/// x16:x17 (columns 4..7), the two carries x20:x21 and x22:x23. Limbs
/// 0, 1, 2, 4, 5, 6 are parked in d16..d21 until the final carries are
/// folded in.
#[inline(always)]
pub(crate) fn mul(a: &Limbs, b: &Limbs) -> Limbs {
    check(a, 59);
    check(b, 59);
    let (c0, c1, c2, c3, c4, c5, c6, c7): (u64, u64, u64, u64, u64, u64, u64, u64);
    // SAFETY: the asm only reads the 64 bytes behind `b` (a valid
    // `&[u64; 8]`), does not touch the stack, and declares every register
    // it writes.
    unsafe {
        asm!(
            // bb = b[0..4] + b[4..8] (resident in x10..x13)
            "ldp x14, x15, [x0]",
            "ldp x16, x17, [x0, #16]",
            "ldp x20, x21, [x0, #32]",
            "ldp x22, x23, [x0, #48]",
            "add x10, x14, x20",
            "add x11, x15, x21",
            "add x12, x16, x22",
            "add x13, x17, x23",
            // ---- column 0 (and 4) ----
            // acc2 = sum_j a[j] * b[(0 - j) mod 8]   (x14:x15)
            "ldr x26, [x0, #0]",
            "ldr x27, [x0, #56]",
            "mul x14, x2, x26",
            "umulh x15, x2, x26",
            "mul x24, x3, x27",
            "umulh x25, x3, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "ldp x26, x27, [x0, #40]",
            "mul x24, x4, x27",
            "umulh x25, x4, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x5, x26",
            "umulh x25, x5, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // Y = sum_j aa[j] * (j <= 0 ? bb[0 - j] : bbb[4 - j]) - acc2   (x16:x17)
            "add x1, x2, x6",
            "mul x16, x1, x10",
            "umulh x17, x1, x10",
            "add x1, x3, x7",
            "ldr x30, [x0, #56]",
            "add x30, x30, x13",
            "mul x24, x1, x30",
            "umulh x25, x1, x30",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x4, x8",
            "ldr x30, [x0, #48]",
            "add x30, x30, x12",
            "mul x24, x1, x30",
            "umulh x25, x1, x30",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x5, x9",
            "ldr x30, [x0, #40]",
            "add x30, x30, x11",
            "mul x24, x1, x30",
            "umulh x25, x1, x30",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "subs x16, x16, x14",
            "sbc x17, x17, x15",
            // X = acc2 + sum_j a[j + 4] * (j <= 0 ? b[4 - j] : bb[4 - j])   (x14:x15)
            "ldr x26, [x0, #32]",
            "mul x24, x6, x26",
            "umulh x25, x6, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x7, x13",
            "umulh x25, x7, x13",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x8, x12",
            "umulh x25, x8, x12",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x9, x11",
            "umulh x25, x9, x11",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // limbs 0 and 4; carries (128-bit) >> 56 into x20:x21 and x22:x23
            "and x1, x14, #0xffffffffffffff",
            "fmov d16, x1",
            "extr x20, x15, x14, #56",
            "lsr x21, x15, #56",
            "and x1, x16, #0xffffffffffffff",
            "fmov d17, x1",
            "extr x22, x17, x16, #56",
            "lsr x23, x17, #56",
            // ---- column 1 (and 5) ----
            // acc2 = sum_j a[j] * b[(1 - j) mod 8]   (x14:x15)
            "ldp x26, x27, [x0, #0]",
            "mul x14, x2, x27",
            "umulh x15, x2, x27",
            "mul x24, x3, x26",
            "umulh x25, x3, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "ldp x26, x27, [x0, #48]",
            "mul x24, x4, x27",
            "umulh x25, x4, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x5, x26",
            "umulh x25, x5, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // Y = sum_j aa[j] * (j <= 1 ? bb[1 - j] : bbb[5 - j]) - acc2   (x16:x17)
            "add x1, x2, x6",
            "mul x16, x1, x11",
            "umulh x17, x1, x11",
            "add x1, x3, x7",
            "mul x24, x1, x10",
            "umulh x25, x1, x10",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x4, x8",
            "ldr x30, [x0, #56]",
            "add x30, x30, x13",
            "mul x24, x1, x30",
            "umulh x25, x1, x30",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x5, x9",
            "ldr x30, [x0, #48]",
            "add x30, x30, x12",
            "mul x24, x1, x30",
            "umulh x25, x1, x30",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "subs x16, x16, x14",
            "sbc x17, x17, x15",
            // X = acc2 + sum_j a[j + 4] * (j <= 1 ? b[5 - j] : bb[5 - j])   (x14:x15)
            "ldp x26, x27, [x0, #32]",
            "mul x24, x6, x27",
            "umulh x25, x6, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x7, x26",
            "umulh x25, x7, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x8, x13",
            "umulh x25, x8, x13",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x9, x12",
            "umulh x25, x9, x12",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // add the carries out of columns 0 and 4
            "adds x14, x14, x20",
            "adc x15, x15, x21",
            "adds x16, x16, x22",
            "adc x17, x17, x23",
            // limbs 1 and 5; carries (128-bit) >> 56 into x20:x21 and x22:x23
            "and x1, x14, #0xffffffffffffff",
            "fmov d18, x1",
            "extr x20, x15, x14, #56",
            "lsr x21, x15, #56",
            "and x1, x16, #0xffffffffffffff",
            "fmov d19, x1",
            "extr x22, x17, x16, #56",
            "lsr x23, x17, #56",
            // ---- column 2 (and 6) ----
            // acc2 = sum_j a[j] * b[(2 - j) mod 8]   (x14:x15)
            "ldp x26, x27, [x0, #8]",
            "mul x14, x2, x27",
            "umulh x15, x2, x27",
            "mul x24, x3, x26",
            "umulh x25, x3, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "ldr x26, [x0, #0]",
            "ldr x27, [x0, #56]",
            "mul x24, x4, x26",
            "umulh x25, x4, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x5, x27",
            "umulh x25, x5, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // Y = sum_j aa[j] * (j <= 2 ? bb[2 - j] : bbb[6 - j]) - acc2   (x16:x17)
            "add x1, x2, x6",
            "mul x16, x1, x12",
            "umulh x17, x1, x12",
            "add x1, x3, x7",
            "mul x24, x1, x11",
            "umulh x25, x1, x11",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x4, x8",
            "mul x24, x1, x10",
            "umulh x25, x1, x10",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x5, x9",
            "ldr x30, [x0, #56]",
            "add x30, x30, x13",
            "mul x24, x1, x30",
            "umulh x25, x1, x30",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "subs x16, x16, x14",
            "sbc x17, x17, x15",
            // X = acc2 + sum_j a[j + 4] * (j <= 2 ? b[6 - j] : bb[6 - j])   (x14:x15)
            "ldp x26, x27, [x0, #40]",
            "mul x24, x6, x27",
            "umulh x25, x6, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x7, x26",
            "umulh x25, x7, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "ldr x26, [x0, #32]",
            "mul x24, x8, x26",
            "umulh x25, x8, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x9, x13",
            "umulh x25, x9, x13",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // add the carries out of columns 1 and 5
            "adds x14, x14, x20",
            "adc x15, x15, x21",
            "adds x16, x16, x22",
            "adc x17, x17, x23",
            // limbs 2 and 6; carries (128-bit) >> 56 into x20:x21 and x22:x23
            "and x1, x14, #0xffffffffffffff",
            "fmov d20, x1",
            "extr x20, x15, x14, #56",
            "lsr x21, x15, #56",
            "and x1, x16, #0xffffffffffffff",
            "fmov d21, x1",
            "extr x22, x17, x16, #56",
            "lsr x23, x17, #56",
            // ---- column 3 (and 7) ----
            // acc2 = sum_j a[j] * b[(3 - j) mod 8]   (x14:x15)
            "ldp x26, x27, [x0, #16]",
            "mul x14, x2, x27",
            "umulh x15, x2, x27",
            "mul x24, x3, x26",
            "umulh x25, x3, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "ldp x26, x27, [x0, #0]",
            "mul x24, x4, x27",
            "umulh x25, x4, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x5, x26",
            "umulh x25, x5, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // Y = sum_j aa[j] * (j <= 3 ? bb[3 - j] : bbb[7 - j]) - acc2   (x16:x17)
            "add x1, x2, x6",
            "mul x16, x1, x13",
            "umulh x17, x1, x13",
            "add x1, x3, x7",
            "mul x24, x1, x12",
            "umulh x25, x1, x12",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x4, x8",
            "mul x24, x1, x11",
            "umulh x25, x1, x11",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "add x1, x5, x9",
            "mul x24, x1, x10",
            "umulh x25, x1, x10",
            "adds x16, x16, x24",
            "adc x17, x17, x25",
            "subs x16, x16, x14",
            "sbc x17, x17, x15",
            // X = acc2 + sum_j a[j + 4] * (j <= 3 ? b[7 - j] : bb[7 - j])   (x14:x15)
            "ldp x26, x27, [x0, #48]",
            "mul x24, x6, x27",
            "umulh x25, x6, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x7, x26",
            "umulh x25, x7, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "ldp x26, x27, [x0, #32]",
            "mul x24, x8, x27",
            "umulh x25, x8, x27",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            "mul x24, x9, x26",
            "umulh x25, x9, x26",
            "adds x14, x14, x24",
            "adc x15, x15, x25",
            // add the carries out of columns 2 and 6
            "adds x14, x14, x20",
            "adc x15, x15, x21",
            "adds x16, x16, x22",
            "adc x17, x17, x23",
            // limbs 3 and 7; carries (128-bit) >> 56 into x20:x21 and x22:x23
            "and x5, x14, #0xffffffffffffff",
            "extr x20, x15, x14, #56",
            "lsr x21, x15, #56",
            "and x9, x16, #0xffffffffffffff",
            "extr x22, x17, x16, #56",
            "lsr x23, x17, #56",
            // carry out of column 3 has weight 2^224; out of column 7, 2^448 = 2^224 + 1
            "fmov x2, d16",
            "fmov x6, d17",
            "fmov x3, d18",
            "fmov x7, d19",
            "fmov x4, d20",
            "fmov x8, d21",
            "adds x20, x20, x22",
            "adc x21, x21, x23",
            "adds x20, x20, x6",
            "adc x21, x21, xzr",
            "adds x22, x22, x2",
            "adc x23, x23, xzr",
            "and x6, x20, #0xffffffffffffff",
            "extr x20, x21, x20, #56",
            "add x7, x7, x20",
            "and x2, x22, #0xffffffffffffff",
            "extr x22, x23, x22, #56",
            "add x3, x3, x22",
            inout("x2") a[0] => c0, inout("x3") a[1] => c1, inout("x4") a[2] => c2,
            inout("x5") a[3] => c3, inout("x6") a[4] => c4, inout("x7") a[5] => c5,
            inout("x8") a[6] => c6, inout("x9") a[7] => c7,
            in("x0") b.as_ptr(),
            out("x1") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _,
            out("x14") _, out("x15") _, out("x16") _, out("x17") _, out("x20") _,
            out("x21") _, out("x22") _, out("x23") _, out("x24") _, out("x25") _,
            out("x26") _, out("x27") _, out("x30") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            options(pure, readonly, nostack),
        );
    }
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// a^2. Input < 2^59, output reduced (limbs < 2^57).
///
/// Same column formulas as `portable::sqr`. Register use: lo = a[0..4] in
/// x2..x5, hi = a[4..8] in x6..x9, s = lo + hi in x10..x13, 2 lo[0] and
/// 2 hi[0] in x14/x15, other doubled operands formed in x0. Column
/// accumulators x17:x20 (columns 0..3) and x21:x22 (4..7), up(hi, hi) in
/// x23:x24, carries x25:x26 and x27:x28, product halves x16/x30. Limbs 0, 4,
/// 1, 5 are parked in d16..d19. Outputs: c0..c7 in x4, x5, x2, x3, x8, x9,
/// x6, x7.
#[inline(always)]
pub(crate) fn sqr(a: &Limbs) -> Limbs {
    check(a, 59);
    let (c0, c1, c2, c3, c4, c5, c6, c7): (u64, u64, u64, u64, u64, u64, u64, u64);
    // SAFETY: register-only computation; every register written is declared.
    unsafe {
        asm!(
            // s = lo + hi; doubled operands are formed on the fly (lsl #1) except 2*l0, 2*h0
            "add x10, x2, x6",
            "add x11, x3, x7",
            "add x12, x4, x8",
            "add x13, x5, x9",
            "lsl x14, x2, #1",
            "lsl x15, x6, #1",
            // ---- column 0 (and 4) ----
            // X = low_0(lo, lo)   (x17:x20)
            "mul x17, x2, x2",
            "umulh x20, x2, x2",
            // Y = low_0(s, s) + up_0(s, s) - low_0(lo, lo)   (x21:x22)
            "mul x21, x10, x10",
            "umulh x22, x10, x10",
            "lsl x0, x11, #1",
            "mul x16, x0, x13",
            "umulh x30, x0, x13",
            "adds x21, x21, x16",
            "adc x22, x22, x30",
            "mul x16, x12, x12",
            "umulh x30, x12, x12",
            "adds x21, x21, x16",
            "adc x22, x22, x30",
            "subs x21, x21, x17",
            "sbc x22, x22, x20",
            // X += up_0(hi, hi); Y += up_0(hi, hi)
            "lsl x0, x7, #1",
            "mul x23, x0, x9",
            "umulh x24, x0, x9",
            "mul x16, x8, x8",
            "umulh x30, x8, x8",
            "adds x23, x23, x16",
            "adc x24, x24, x30",
            "adds x17, x17, x23",
            "adc x20, x20, x24",
            "adds x21, x21, x23",
            "adc x22, x22, x24",
            // X += low_0(hi, hi) + 2 up_0(lo, hi)
            "mul x16, x6, x6",
            "umulh x30, x6, x6",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x3, #1",
            "mul x16, x0, x9",
            "umulh x30, x0, x9",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x4, #1",
            "mul x16, x0, x8",
            "umulh x30, x0, x8",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x5, #1",
            "mul x16, x0, x7",
            "umulh x30, x0, x7",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            // limbs 0 and 4; carries (128-bit) >> 56 into x25:x26 and x27:x28
            "and x1, x17, #0xffffffffffffff",
            "fmov d16, x1",
            "extr x25, x20, x17, #56",
            "lsr x26, x20, #56",
            "and x1, x21, #0xffffffffffffff",
            "fmov d17, x1",
            "extr x27, x22, x21, #56",
            "lsr x28, x22, #56",
            // ---- column 1 (and 5) ----
            // X = low_1(lo, lo)   (x17:x20)
            "mul x17, x14, x3",
            "umulh x20, x14, x3",
            // Y = low_1(s, s) + up_1(s, s) - low_1(lo, lo)   (x21:x22)
            "lsl x0, x10, #1",
            "mul x21, x0, x11",
            "umulh x22, x0, x11",
            "lsl x0, x12, #1",
            "mul x16, x0, x13",
            "umulh x30, x0, x13",
            "adds x21, x21, x16",
            "adc x22, x22, x30",
            "subs x21, x21, x17",
            "sbc x22, x22, x20",
            // X += up_1(hi, hi); Y += up_1(hi, hi)
            "lsl x0, x8, #1",
            "mul x23, x0, x9",
            "umulh x24, x0, x9",
            "adds x17, x17, x23",
            "adc x20, x20, x24",
            "adds x21, x21, x23",
            "adc x22, x22, x24",
            // X += low_1(hi, hi) + 2 up_1(lo, hi)
            "mul x16, x15, x7",
            "umulh x30, x15, x7",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x4, #1",
            "mul x16, x0, x9",
            "umulh x30, x0, x9",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x5, #1",
            "mul x16, x0, x8",
            "umulh x30, x0, x8",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            // add the carries out of columns 0 and 4
            "adds x17, x17, x25",
            "adc x20, x20, x26",
            "adds x21, x21, x27",
            "adc x22, x22, x28",
            // limbs 1 and 5; carries (128-bit) >> 56 into x25:x26 and x27:x28
            "and x1, x17, #0xffffffffffffff",
            "fmov d18, x1",
            "extr x25, x20, x17, #56",
            "lsr x26, x20, #56",
            "and x1, x21, #0xffffffffffffff",
            "fmov d19, x1",
            "extr x27, x22, x21, #56",
            "lsr x28, x22, #56",
            // ---- column 2 (and 6) ----
            // X = low_2(lo, lo)   (x17:x20)
            "mul x17, x14, x4",
            "umulh x20, x14, x4",
            "mul x16, x3, x3",
            "umulh x30, x3, x3",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            // Y = low_2(s, s) + up_2(s, s) - low_2(lo, lo)   (x21:x22)
            "lsl x0, x10, #1",
            "mul x21, x0, x12",
            "umulh x22, x0, x12",
            "mul x16, x11, x11",
            "umulh x30, x11, x11",
            "adds x21, x21, x16",
            "adc x22, x22, x30",
            "mul x16, x13, x13",
            "umulh x30, x13, x13",
            "adds x21, x21, x16",
            "adc x22, x22, x30",
            "subs x21, x21, x17",
            "sbc x22, x22, x20",
            // X += up_2(hi, hi); Y += up_2(hi, hi)
            "mul x23, x9, x9",
            "umulh x24, x9, x9",
            "adds x17, x17, x23",
            "adc x20, x20, x24",
            "adds x21, x21, x23",
            "adc x22, x22, x24",
            // X += low_2(hi, hi) + 2 up_2(lo, hi)
            "mul x16, x15, x8",
            "umulh x30, x15, x8",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "mul x16, x7, x7",
            "umulh x30, x7, x7",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x5, #1",
            "mul x16, x0, x9",
            "umulh x30, x0, x9",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            // add the carries out of columns 1 and 5
            "adds x17, x17, x25",
            "adc x20, x20, x26",
            "adds x21, x21, x27",
            "adc x22, x22, x28",
            // limbs 2 and 6; carries (128-bit) >> 56 into x25:x26 and x27:x28
            "and x2, x17, #0xffffffffffffff",
            "extr x25, x20, x17, #56",
            "lsr x26, x20, #56",
            "and x6, x21, #0xffffffffffffff",
            "extr x27, x22, x21, #56",
            "lsr x28, x22, #56",
            // ---- column 3 (and 7) ----
            // X = low_3(lo, lo)   (x17:x20)
            "mul x17, x14, x5",
            "umulh x20, x14, x5",
            "lsl x0, x3, #1",
            "mul x16, x0, x4",
            "umulh x30, x0, x4",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            // Y = low_3(s, s) + up_3(s, s) - low_3(lo, lo)   (x21:x22)
            "lsl x0, x10, #1",
            "mul x21, x0, x13",
            "umulh x22, x0, x13",
            "lsl x0, x11, #1",
            "mul x16, x0, x12",
            "umulh x30, x0, x12",
            "adds x21, x21, x16",
            "adc x22, x22, x30",
            "subs x21, x21, x17",
            "sbc x22, x22, x20",
            // X += low_3(hi, hi) + 2 up_3(lo, hi)
            "mul x16, x15, x9",
            "umulh x30, x15, x9",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            "lsl x0, x7, #1",
            "mul x16, x0, x8",
            "umulh x30, x0, x8",
            "adds x17, x17, x16",
            "adc x20, x20, x30",
            // add the carries out of columns 2 and 6
            "adds x17, x17, x25",
            "adc x20, x20, x26",
            "adds x21, x21, x27",
            "adc x22, x22, x28",
            // limbs 3 and 7; carries (128-bit) >> 56 into x25:x26 and x27:x28
            "and x3, x17, #0xffffffffffffff",
            "extr x25, x20, x17, #56",
            "lsr x26, x20, #56",
            "and x7, x21, #0xffffffffffffff",
            "extr x27, x22, x21, #56",
            "lsr x28, x22, #56",
            // carry out of column 3 has weight 2^224; out of column 7, 2^448 = 2^224 + 1
            "fmov x4, d16",
            "fmov x8, d17",
            "fmov x5, d18",
            "fmov x9, d19",
            "adds x25, x25, x27",
            "adc x26, x26, x28",
            "adds x25, x25, x8",
            "adc x26, x26, xzr",
            "adds x27, x27, x4",
            "adc x28, x28, xzr",
            "and x8, x25, #0xffffffffffffff",
            "extr x25, x26, x25, #56",
            "add x9, x9, x25",
            "and x4, x27, #0xffffffffffffff",
            "extr x27, x28, x27, #56",
            "add x5, x5, x27",
            inout("x2") a[0] => c2, inout("x3") a[1] => c3, inout("x4") a[2] => c0,
            inout("x5") a[3] => c1, inout("x6") a[4] => c6, inout("x7") a[5] => c7,
            inout("x8") a[6] => c4, inout("x9") a[7] => c5,
            out("x0") _, out("x1") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _,
            out("x14") _, out("x15") _, out("x16") _, out("x17") _, out("x20") _,
            out("x21") _, out("x22") _, out("x23") _, out("x24") _, out("x25") _,
            out("x26") _, out("x27") _, out("x28") _, out("x30") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            options(pure, nomem, nostack),
        );
    }
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

#[cfg(test)]
mod tests {
    use super::super::{MASK56, portable};
    use crate::testutil::Rng;

    const MAX59: u64 = (1 << 59) - 1;

    fn reduced(c: &[u64; 8]) -> bool {
        c.iter().all(|&x| x < 1 << 57)
    }

    fn rand_limbs(rng: &mut Rng, bits: u32) -> [u64; 8] {
        core::array::from_fn(|_| rng.next_u64() >> (64 - bits))
    }

    /// Inputs at and near the `mul`/`sqr` bound (< 2^59 per limb).
    fn bound_inputs(rng: &mut Rng) -> [u64; 8] {
        match rng.next_u64() % 8 {
            0 => [MAX59; 8],
            1 => core::array::from_fn(|_| if rng.next_u64() & 1 == 0 { MAX59 } else { 0 }),
            2 => core::array::from_fn(|_| MAX59 - (rng.next_u64() & 0xff)),
            3 => [MASK56; 8],
            4 => [0; 8],
            5 => rand_limbs(rng, 57),
            _ => rand_limbs(rng, 59),
        }
    }

    fn check_mul(a: &[u64; 8], b: &[u64; 8]) {
        let c = super::mul(a, b);
        assert!(reduced(&c), "mul output not reduced: {c:x?}");
        assert_eq!(c, portable::mul(a, b), "mul({a:x?}, {b:x?})");
    }

    fn check_sqr(a: &[u64; 8]) {
        let c = super::sqr(a);
        assert!(reduced(&c), "sqr output not reduced: {c:x?}");
        assert_eq!(c, portable::sqr(a), "sqr({a:x?})");
    }

    #[test]
    fn all_limbs_max() {
        let m = [MAX59; 8];
        check_mul(&m, &m);
        check_sqr(&m);
        // One operand at the bound, the other small or zero.
        check_mul(&m, &[0; 8]);
        check_mul(&[1, 0, 0, 0, 0, 0, 0, 0], &m);
        // Each single limb at the bound.
        for i in 0..8 {
            let mut e = [0; 8];
            e[i] = MAX59;
            check_mul(&e, &m);
            check_mul(&m, &e);
            check_sqr(&e);
        }
    }

    #[test]
    fn mul_sqr_match_portable_at_bounds() {
        let mut rng = Rng::new(7);
        for _ in 0..20_000 {
            let a = bound_inputs(&mut rng);
            let b = bound_inputs(&mut rng);
            check_mul(&a, &b);
            check_mul(&b, &a);
            check_mul(&a, &a);
            check_sqr(&a);
        }
    }

    #[test]
    fn chains_match_portable() {
        // Outputs fed back in (reduced inputs), plus `add` outputs (< 2^59)
        // as the curve code does.
        let mut rng = Rng::new(8);
        let (mut x, mut y) = (rand_limbs(&mut rng, 56), rand_limbs(&mut rng, 56));
        let (mut px, mut py) = (x, y);
        for _ in 0..2_000 {
            let s = super::add(&super::add(&x, &y), &x);
            let ps = portable::add(&portable::add(&px, &py), &px);
            assert_eq!(s, ps);
            x = super::mul(&s, &y);
            px = portable::mul(&ps, &py);
            y = super::sqr(&s);
            py = portable::sqr(&ps);
            assert_eq!(x, px);
            assert_eq!(y, py);
            assert!(reduced(&x) && reduced(&y));
        }
    }
}
