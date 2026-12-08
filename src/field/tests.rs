//! Field tests against a tiny big-integer reference.

use super::*;
use crate::testutil::{Big, Rng};

fn p() -> Big {
    // 2^448 - 2^224 - 1
    Big::pow2(448).sub(&Big::pow2(224)).sub(&Big::from_u64(1))
}

fn fe_to_big(a: &Fe) -> Big {
    Big::from_le_bytes(&a.to_bytes())
}

/// Value of the field element as a canonical integer. (Backends may use a
/// different radix, so tests compare values, not limbs; the portable limb
/// bounds are checked in `portable_output_bounds`.)
fn limbs_value(a: &Fe) -> Big {
    fe_to_big(a)
}

/// Value of raw 56-bit-radix limbs as an integer (not reduced).
fn raw_value(l: &Limbs) -> Big {
    let mut r = Big::zero();
    for i in (0..8).rev() {
        r = r.shl(56).add(&Big::from_u64(l[i]));
    }
    r
}

fn big_to_fe(b: &Big) -> Fe {
    let mut bytes = [0u8; 56];
    bytes.copy_from_slice(&b.to_le_bytes::<56>());
    Fe::from_bytes(&bytes)
}

/// Random element with limbs up to `bits` bits (not necessarily reduced).
fn random_fe(rng: &mut Rng, bits: u32) -> Fe {
    let mut l = [0u64; 8];
    for x in l.iter_mut() {
        *x = rng.next_u64() >> (64 - bits);
    }
    Fe::from_limbs56(&l)
}

fn edge_values() -> [Fe; 7] {
    let p = p();
    let one = Big::from_u64(1);
    [
        Fe::ZERO,
        Fe::ONE,
        big_to_fe(&p.sub(&one)),
        big_to_fe(&p),
        big_to_fe(&p.add(&one)),
        Fe::from_bytes(&[0xff; 56]), // 2^448 - 1
        Fe::from_limbs56(&[MASK56; 8]),
    ]
}

fn inputs(rng: &mut Rng, bits: u32, n: usize) -> impl Iterator<Item = Fe> + use<> {
    let mut v: [Fe; 64] = [Fe::ZERO; 64];
    for (i, x) in v.iter_mut().enumerate() {
        *x = if i < 7 {
            edge_values()[i]
        } else {
            random_fe(rng, bits)
        };
    }
    v.into_iter().take(n)
}

#[test]
fn bytes_roundtrip_canonical() {
    let p = p();
    let mut rng = Rng::new(1);
    for a in inputs(&mut rng, 59, 64) {
        let b = a.to_bytes();
        let v = Big::from_le_bytes(&b);
        assert!(v.lt(&p));
        assert_eq!(v, limbs_value(&a).rem(&p));
        assert_eq!(Fe::from_bytes(&b).to_bytes(), b);
    }
    // Non-canonical byte input is reduced on output.
    let pb = p.to_le_bytes::<56>();
    assert_eq!(Fe::from_bytes(&pb).to_bytes(), [0u8; 56]);
    assert_eq!(
        Big::from_le_bytes(&Fe::from_bytes(&[0xff; 56]).to_bytes()),
        Big::pow2(224)
    );
}

#[test]
fn arithmetic_matches_reference() {
    let p = p();
    let mut rng = Rng::new(2);
    for _ in 0..40 {
        // Edge values combined with random ones at the maximum allowed bounds.
        let xs: [Fe; 2] = [random_fe(&mut rng, 57), random_fe(&mut rng, 58)];
        let edges = edge_values();
        for a in edges.iter().chain(xs.iter()) {
            for b in edges.iter().chain(xs.iter()) {
                let (ra, rb) = (limbs_value(a), limbs_value(b));
                assert_eq!(fe_to_big(&a.add(b)), ra.add(&rb).rem(&p));
                assert_eq!(
                    fe_to_big(&a.sub(b)),
                    ra.add(&p.mul(&Big::from_u64(8))).sub(&rb).rem(&p)
                );
                assert_eq!(fe_to_big(&a.mul(b)), ra.mul(&rb).rem(&p));
                assert_eq!(fe_to_big(&a.sqr()), ra.mul(&ra).rem(&p));
                assert_eq!(
                    fe_to_big(&a.neg()),
                    p.mul(&Big::from_u64(8)).sub(&ra).rem(&p)
                );
                assert_eq!(a.ct_eq(b).to_bool(), ra.rem(&p) == rb.rem(&p));
            }
        }
    }
    // mul/sqr at their full input bound (2^59).
    for _ in 0..500 {
        let a = random_fe(&mut rng, 59);
        let b = random_fe(&mut rng, 59);
        let (ra, rb) = (limbs_value(&a), limbs_value(&b));
        let m = a.mul(&b);
        let s = a.sqr();
        assert_eq!(limbs_value(&m).rem(&p), ra.mul(&rb).rem(&p));
        assert_eq!(limbs_value(&s).rem(&p), ra.mul(&ra).rem(&p));
        let k = rng.next_u64() as u32;
        let ms = a.mul_small(k);
        assert_eq!(fe_to_big(&ms), ra.mul(&Big::from_u64(k as u64)).rem(&p));
        let k = 39081;
        assert_eq!(
            fe_to_big(&a.mul_small(k)),
            ra.mul(&Big::from_u64(k as u64)).rem(&p)
        );
    }
}

#[test]
fn all_ones_limbs_at_bound() {
    // Every limb at the maximum allowed input value.
    let p = p();
    let a = Fe::from_limbs56(&[(1 << 59) - 1; 8]);
    let ra = raw_value(&[(1 << 59) - 1; 8]);
    assert_eq!(fe_to_big(&a.mul(&a)), ra.mul(&ra).rem(&p));
    assert_eq!(fe_to_big(&a.sqr()), ra.mul(&ra).rem(&p));
    let b = Fe::from_limbs56(&[(1 << 58) - 1; 8]);
    let rb = raw_value(&[(1 << 58) - 1; 8]);
    assert_eq!(fe_to_big(&b.sub(&b)), Big::zero());
    assert_eq!(fe_to_big(&b.add(&b)), rb.add(&rb).rem(&p));
    assert_eq!(
        fe_to_big(&Fe::ZERO.sub(&b)),
        p.mul(&Big::from_u64(8)).sub(&rb).rem(&p)
    );
}

#[test]
fn inversion_and_sqrt() {
    let p = p();
    let mut rng = Rng::new(3);
    assert!(Fe::ZERO.invert().is_zero().to_bool());
    for a in inputs(&mut rng, 57, 40) {
        let inv = a.invert();
        if a.is_zero().to_bool() {
            assert!(inv.is_zero().to_bool());
        } else {
            assert!(a.mul(&inv).ct_eq(&Fe::ONE).to_bool());
        }
        // Square roots of squares.
        let sq = a.sqr();
        let (ok, r) = Fe::sqrt_ratio(&sq, &Fe::ONE);
        assert!(ok.to_bool());
        assert!(r.sqr().ct_eq(&sq).to_bool());
        // -1 is a non-square (p = 3 mod 4), so -a^2 has no root unless a = 0.
        let (ok, _) = Fe::sqrt_ratio(&sq.neg(), &Fe::ONE);
        assert_eq!(ok.to_bool(), a.is_zero().to_bool());
        // u/v form.
        let b = random_fe(&mut rng, 56);
        let (ok, r) = Fe::sqrt_ratio(&sq, &b.sqr());
        if !b.is_zero().to_bool() {
            assert!(ok.to_bool());
            assert!(r.sqr().mul(&b.sqr()).ct_eq(&sq).to_bool());
        }
    }
    let _ = p;
}

#[test]
fn cmov_cswap_negative() {
    let mut rng = Rng::new(4);
    let a = random_fe(&mut rng, 56);
    let b = random_fe(&mut rng, 56);
    let mut x = a;
    x.cmov(&b, Choice::FALSE);
    assert_eq!(x.to_bytes(), a.to_bytes());
    x.cmov(&b, Choice::TRUE);
    assert_eq!(x.to_bytes(), b.to_bytes());
    let (mut x, mut y) = (a, b);
    Fe::cswap(&mut x, &mut y, Choice::FALSE);
    assert_eq!((x.to_bytes(), y.to_bytes()), (a.to_bytes(), b.to_bytes()));
    Fe::cswap(&mut x, &mut y, Choice::TRUE);
    assert_eq!((x.to_bytes(), y.to_bytes()), (b.to_bytes(), a.to_bytes()));
    assert!(!Fe::ZERO.is_negative().to_bool());
    assert!(Fe::ONE.is_negative().to_bool());
    assert!(!Fe::ONE.neg().is_negative().to_bool()); // p - 1 is even
}

/// Output limb bounds of the portable backend (the contract the 56-bit asm
/// backends must also honour; they check it in `backend_tests`).
#[test]
fn portable_output_bounds() {
    let mut rng = Rng::new(5);
    for _ in 0..2000 {
        let mut a = [0u64; 8];
        let mut b = [0u64; 8];
        for i in 0..8 {
            a[i] = rng.next_u64() >> 5;
            b[i] = rng.next_u64() >> 5;
        }
        let r57 = |l: &Limbs| l.iter().all(|x| *x < 1 << 57);
        assert!(r57(&portable::mul(&a, &b)));
        assert!(r57(&portable::sqr(&a)));
        assert!(r57(&portable::mul_small(&a, rng.next_u64() as u32)));
        let (a58, b58) = (a.map(|x| x >> 1), b.map(|x| x >> 1));
        assert!(r57(&portable::sub(&a58, &b58)));
        assert!(r57(&portable::neg(&a58)));
        assert_eq!(
            raw_value(&portable::mul(&a, &b)).rem(&p()),
            raw_value(&a).mul(&raw_value(&b)).rem(&p())
        );
    }
}
