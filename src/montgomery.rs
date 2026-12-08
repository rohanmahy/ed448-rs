//! X448 (RFC 7748 §5): constant-time Montgomery ladder on curve448
//! (v^2 = u^3 + 156326 u^2 + u), plus the fast fixed-base path through the
//! Edwards curve.

use crate::ct::{Choice, wipe};
use crate::edwards::EdwardsPoint;
use crate::field::Fe;
use crate::scalar::Scalar;

/// (A - 2) / 4 for curve448.
const A24: u32 = 39081;

/// RFC 7748 scalar clamping.
#[inline]
pub(crate) fn clamp(k: &[u8; 56]) -> [u8; 56] {
    let mut c = *k;
    c[0] &= 252;
    c[55] |= 128;
    c
}

/// X448(k, u) via the Montgomery ladder. `u` is taken as a full 448-bit
/// integer (not masked) and implicitly reduced mod p. Constant time.
pub(crate) fn x448(k: &[u8; 56], u: &[u8; 56]) -> [u8; 56] {
    let mut k = clamp(k);
    let x1 = Fe::from_bytes(u);
    let mut x2 = Fe::ONE;
    let mut z2 = Fe::ZERO;
    let mut x3 = x1;
    let mut z3 = Fe::ONE;
    let mut swap = 0u64;
    for t in (0..448).rev() {
        let kt = ((k[t / 8] >> (t % 8)) & 1) as u64;
        swap ^= kt;
        let c = Choice::from_bit(swap);
        Fe::cswap(&mut x2, &mut x3, c);
        Fe::cswap(&mut z2, &mut z3, c);
        swap = kt;

        let a = x2.add(&z2);
        let aa = a.sqr();
        let b = x2.sub(&z2);
        let bb = b.sqr();
        let e = aa.sub(&bb);
        let cc = x3.add(&z3);
        let d = x3.sub(&z3);
        let da = d.mul(&a);
        let cb = cc.mul(&b);
        x3 = da.add(&cb).sqr();
        z3 = x1.mul(&da.sub(&cb).sqr());
        x2 = aa.mul(&bb);
        z2 = e.mul(&aa.add(&e.mul_small(A24)));
    }
    let c = Choice::from_bit(swap);
    Fe::cswap(&mut x2, &mut x3, c);
    Fe::cswap(&mut z2, &mut z3, c);
    crate::ct::zeroize(&mut k);
    let out = x2.mul(&z2.invert()).to_bytes();
    wipe(&mut x2, Fe::ZERO);
    wipe(&mut z2, Fe::ZERO);
    wipe(&mut x3, Fe::ZERO);
    wipe(&mut z3, Fe::ZERO);
    wipe(&mut swap, 0);
    out
}

/// X448(k, 5). Computes [k mod L]B on edwards448 with the fixed-base table
/// and maps it through the RFC 7748 §4.2 4-isogeny u = y^2 / x^2, which
/// sends the Ed448 base point B to the curve448 base point u = 5. Since the
/// map is a group homomorphism, u([k]B') = u(psi([k]B)) = Y^2/X^2 of [k]B.
/// The identity (k = 0 mod L) has X = 0 and maps to u = 0 (inversion maps
/// 0 to 0), matching the ladder's output for the point at infinity.
pub(crate) fn x448_base(k: &[u8; 56]) -> [u8; 56] {
    // Clamp in place (no temporary copy of the clamped scalar).
    let mut kc = [0u8; 57];
    kc[..56].copy_from_slice(k);
    kc[0] &= 252;
    kc[55] |= 128;
    let mut s = Scalar::from_bytes_mod_order(&kc);
    crate::ct::zeroize(&mut kc);
    let p = EdwardsPoint::mul_base(&s);
    crate::ct::zeroize_u64(&mut s.0);
    // u = (Y/Z)^2 / (X/Z)^2 = Y^2 / X^2: Z cancels.
    p.Y.sqr().mul(&p.X.sqr().invert()).to_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Rng;

    #[test]
    fn base_matches_ladder() {
        let mut rng = Rng::new(20);
        let mut five = [0u8; 56];
        five[0] = 5;
        for _ in 0..200 {
            let k: [u8; 56] = rng.bytes();
            assert_eq!(x448_base(&k), x448(&k, &five));
        }
    }
}
