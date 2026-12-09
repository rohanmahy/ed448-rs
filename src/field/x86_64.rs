//! x86_64 field backend: `mul` and `sqr` in inline assembly, in two
//! versions selected by CPU feature:
//!
//! * [`bmi2`]: `mulx` and `bzhi` (Intel Haswell and later, AMD Excavator
//!   and Zen and later);
//! * [`baseline`]: only baseline x86_64 instructions (`mul`, `add`, `adc`,
//!   `sub`, `sbb`, `shrd`, `and`), so it runs on every x86_64 CPU.
//!
//! Both have the same representation, algorithm and limb bounds as
//! [`super::portable`] (8 x 56-bit limbs in `u64`, Hamburg "golden ratio"
//! Karatsuba with phi = 2^224); in fact they compute exactly the same
//! integers as the portable code, so outputs are limb-for-limb identical
//! (the tests below check this for each version separately). ADX
//! (`adcx`/`adox`) is not used; see [`bmi2`] for why.
//!
//! # Dispatch
//!
//! If the crate is compiled with the `bmi2` target feature (e.g.
//! `-C target-cpu=native` on a recent CPU, or `-C target-feature=+bmi2`),
//! the BMI2 code is used unconditionally (the dispatch is `if true`, and
//! the baseline code is optimised away). Otherwise the CPU is queried once
//! with `cpuid` (leaf 7, sub-leaf 0, EBX bit 8) and the answer cached in a
//! static, so each `mul`/`sqr` costs one relaxed atomic load and a
//! perfectly predicted branch before the asm. (`is_x86_feature_detected!`
//! needs `std`.) BMI2 only uses general-purpose registers, so no OS support
//! (XSAVE) check is needed. Rosetta 2 on macOS does not report BMI2 in
//! `cpuid`, so it gets the baseline asm (Rosetta for Linux VMs does report
//! it, and runs the BMI2 asm correctly).
//!
//! Both versions are inlined at every call site, so the hot code contains
//! each multiplication twice, behind the branch. This costs code size
//! (about 230 KB more in the benchmark binaries) but not speed: only the
//! selected version's cache lines are executed. The alternatives were
//! slower on the fallback path under Rosetta 2: by 4-9% when the BMI2
//! version was called out of line (merging the inlined baseline's register
//! results with the call's memory result made LLVM spill around every
//! multiplication: 3x the stack accesses in `pow_p34`), and by up to 6%
//! with both versions out of line. With both inlined, the fallback is
//! within noise of the code before dispatch existed.
//!
//! # Why asm
//!
//! Each output column pair keeps two 128-bit accumulators (plus, in `mul`,
//! one for the Karatsuba middle term) in registers, and every partial
//! product is a multiply with a memory operand followed by an add-with-carry
//! pair. All operands are addressed from two or three base pointers, so the
//! whole routine fits in the 13 GPRs available to inline asm (rsp, rbx and
//! rbp are excluded) with no spills, and the only shifts are one
//! `shrd`/`shr` per accumulator per column. LLVM compiles the portable
//! `u128` code with ~50 spill stores (`sqr`) or as a rolled loop (`mul`).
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
//! operand pointers; `mul`, `mulx`, `add`/`adc`, `shrd` and `bzhi` have
//! data-independent timing on x86_64. The dispatch branch
//! depends only on the CPU's features (`cpuid`), never on the operands or
//! any other secret data, and both versions take data-independent time.

mod baseline;
mod bmi2;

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

/// Whether this CPU supports BMI2, from `cpuid`. Not cached.
#[cfg_attr(all(target_feature = "bmi2", not(test)), allow(dead_code))]
fn cpu_has_bmi2() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    // Leaf 7 only exists if the maximum basic leaf (leaf 0, EAX) is >= 7.
    if __cpuid(0).eax < 7 {
        return false;
    }
    const BMI2: u32 = 1 << 8; // leaf 7, sub-leaf 0, EBX
    let ebx = __cpuid_count(7, 0).ebx;
    ebx & BMI2 != 0
}

/// Whether `mul`/`sqr` use the BMI2 code: decided at compile time.
#[cfg(target_feature = "bmi2")]
#[inline(always)]
fn has_bmi2() -> bool {
    true
}

/// Whether `mul`/`sqr` use the BMI2 code: detected at run time, once.
///
/// The answer depends only on the CPU, never on secret data.
#[cfg(not(target_feature = "bmi2"))]
#[inline(always)]
fn has_bmi2() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

    const UNKNOWN: u8 = 0;
    const NO: u8 = 1;
    const YES: u8 = 2;
    // Relaxed is enough: the value is a pure function of the CPU, so every
    // thread that races to initialise it stores the same answer.
    static BMI2: AtomicU8 = AtomicU8::new(UNKNOWN);

    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let yes = cpu_has_bmi2();
        BMI2.store(if yes { YES } else { NO }, Relaxed);
        yes
    }

    match BMI2.load(Relaxed) {
        YES => true,
        NO => false,
        _ => init(),
    }
}

/// a * b. Inputs < 2^59, output reduced (limbs < 2^57).
#[inline]
pub(crate) fn mul(a: &Limbs, b: &Limbs) -> Limbs {
    // The branch depends only on the CPU (see `has_bmi2`), not on data;
    // with compile-time BMI2 it is `if true`.
    if has_bmi2() {
        // SAFETY: the CPU supports BMI2 (checked with cpuid, or guaranteed
        // by the compile-time target feature).
        unsafe { bmi2::mul(a, b) }
    } else {
        baseline::mul(a, b)
    }
}

/// a^2. Input < 2^59, output reduced.
#[inline]
pub(crate) fn sqr(a: &Limbs) -> Limbs {
    // See `mul`.
    if has_bmi2() {
        // SAFETY: as in `mul`.
        unsafe { bmi2::sqr(a) }
    } else {
        baseline::sqr(a)
    }
}

#[cfg(test)]
mod tests {
    //! Each implementation (the dispatched `mul`/`sqr`, the baseline asm and
    //! the BMI2 asm) is compared with `portable` at the contract bounds.
    //! The BMI2 tests are skipped (with a message) on CPUs without BMI2,
    //! unless `ED448_REQUIRE_BMI2=1`, which makes them fail instead, so that
    //! CI can prove that the fast path really ran.

    use super::super::{MASK56, portable};
    use super::*;
    use crate::testutil::Rng;

    const B59: u64 = (1 << 59) - 1;
    const REQUIRE_VAR: &str = "ED448_REQUIRE_BMI2";

    type MulFn = fn(&Limbs, &Limbs) -> Limbs;
    type SqrFn = fn(&Limbs) -> Limbs;

    fn require_bmi2() -> bool {
        std::env::var(REQUIRE_VAR).is_ok_and(|v| v == "1")
    }

    /// The BMI2 functions, or `None` (after printing a skip message) if the
    /// CPU lacks BMI2. Panics in that case if `REQUIRE_VAR` is set.
    fn bmi2_fns(test: &str) -> Option<(MulFn, SqrFn)> {
        if !cpu_has_bmi2() {
            assert!(!require_bmi2(), "{REQUIRE_VAR}=1 but this CPU lacks BMI2");
            std::println!("{test}: skipped, CPU lacks BMI2");
            return None;
        }
        // SAFETY (both closures): the CPU supports BMI2 (checked just
        // above).
        Some((
            |a, b| unsafe { bmi2::mul(a, b) },
            |a| unsafe { bmi2::sqr(a) },
        ))
    }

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

    fn check_mul_at_bounds(mul: MulFn) {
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

    fn check_sqr_at_bounds(mul: MulFn, sqr: SqrFn) {
        let mut rng = Rng::new(58664);
        for x in cases(&mut rng) {
            let c = sqr(&x);
            assert_reduced(&c);
            assert_eq!(c, portable::sqr(&x), "sqr({x:x?})");
            assert_eq!(c, mul(&x, &x));
        }
    }

    fn check_all_max_inputs(mul: MulFn, sqr: SqrFn) {
        let m = [B59; 8];
        let c = mul(&m, &m);
        assert_reduced(&c);
        assert_eq!(c, portable::mul(&m, &m));
        let c = sqr(&m);
        assert_reduced(&c);
        assert_eq!(c, portable::sqr(&m));
    }

    fn check_chained_reduced_outputs(mul: MulFn, sqr: SqrFn) {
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

    // The dispatched functions (what `Fe` uses).

    #[test]
    fn mul_matches_portable_at_bounds() {
        check_mul_at_bounds(mul);
    }

    #[test]
    fn sqr_matches_portable_at_bounds() {
        check_sqr_at_bounds(mul, sqr);
    }

    #[test]
    fn all_max_inputs() {
        check_all_max_inputs(mul, sqr);
    }

    #[test]
    fn chained_reduced_outputs() {
        check_chained_reduced_outputs(mul, sqr);
    }

    // The baseline asm, explicitly (runs on every x86_64 CPU).

    #[test]
    fn baseline_mul_matches_portable_at_bounds() {
        check_mul_at_bounds(baseline::mul);
    }

    #[test]
    fn baseline_sqr_matches_portable_at_bounds() {
        check_sqr_at_bounds(baseline::mul, baseline::sqr);
    }

    #[test]
    fn baseline_all_max_inputs() {
        check_all_max_inputs(baseline::mul, baseline::sqr);
    }

    #[test]
    fn baseline_chained_reduced_outputs() {
        check_chained_reduced_outputs(baseline::mul, baseline::sqr);
    }

    // The BMI2 asm, explicitly.

    #[test]
    fn bmi2_mul_matches_portable_at_bounds() {
        if let Some((mul, _)) = bmi2_fns("bmi2_mul_matches_portable_at_bounds") {
            check_mul_at_bounds(mul);
        }
    }

    #[test]
    fn bmi2_sqr_matches_portable_at_bounds() {
        if let Some((mul, sqr)) = bmi2_fns("bmi2_sqr_matches_portable_at_bounds") {
            check_sqr_at_bounds(mul, sqr);
        }
    }

    #[test]
    fn bmi2_all_max_inputs() {
        if let Some((mul, sqr)) = bmi2_fns("bmi2_all_max_inputs") {
            check_all_max_inputs(mul, sqr);
        }
    }

    #[test]
    fn bmi2_chained_reduced_outputs() {
        if let Some((mul, sqr)) = bmi2_fns("bmi2_chained_reduced_outputs") {
            check_chained_reduced_outputs(mul, sqr);
        }
    }

    #[test]
    fn bmi2_matches_baseline() {
        // Random pairs over the full input range, one implementation against
        // the other (both are also checked against portable above).
        let Some((mul, sqr)) = bmi2_fns("bmi2_matches_baseline") else {
            return;
        };
        let mut rng = Rng::new(0xb312);
        for _ in 0..20000 {
            let x = rand_limbs(&mut rng, 59);
            let y = rand_limbs(&mut rng, 59);
            assert_eq!(mul(&x, &y), baseline::mul(&x, &y));
            assert_eq!(sqr(&x), baseline::sqr(&x));
        }
    }

    // Dispatch.

    #[test]
    fn dispatch_follows_cpuid() {
        // Twice: the first call may initialise the cache, the second reads it.
        assert_eq!(has_bmi2(), cpu_has_bmi2());
        assert_eq!(has_bmi2(), cpu_has_bmi2());
    }

    #[test]
    fn dispatch_uses_bmi2_when_required() {
        if require_bmi2() {
            assert!(
                has_bmi2(),
                "{REQUIRE_VAR}=1 but the dispatcher selected the baseline asm"
            );
        } else {
            std::println!("dispatch_uses_bmi2_when_required: skipped, {REQUIRE_VAR} not set");
        }
    }

    /// Rosetta 2 on macOS does not report BMI2 in `cpuid` (leaf 7 EBX is 0
    /// as of macOS 26), so the dispatcher must pick the baseline asm there. This
    /// also exercises the fallback branch of the dispatcher locally. If a
    /// future Rosetta reports BMI2, this test needs updating (the BMI2 path
    /// itself does run correctly under Rosetta: it executes `mulx` and
    /// `bzhi`).
    #[cfg(target_os = "macos")]
    #[test]
    fn dispatch_falls_back_under_rosetta() {
        let translated = std::process::Command::new("sysctl")
            .args(["-n", "sysctl.proc_translated"])
            .output()
            .is_ok_and(|o| o.stdout.starts_with(b"1"));
        if !translated {
            std::println!("dispatch_falls_back_under_rosetta: skipped, not under Rosetta 2");
            return;
        }
        assert!(!cpu_has_bmi2());
        assert!(!has_bmi2());
    }
}
