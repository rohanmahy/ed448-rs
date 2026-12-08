//! Scalars modulo the prime group order
//! L = 2^446 - 13818066809895115352007386748515426880336692474882178609894547503885.
//!
//! Reduction uses the special form of L: with c = 2^446 - L (< 2^224),
//! 2^446 = c (mod L), so a wide value x = lo + hi * 2^446 folds to lo + hi * c.
//! A fixed number of folds followed by one conditional subtraction brings any
//! input below 2^960 into [0, L). Everything except `from_canonical_bytes`
//! and `non_adjacent_form` (verification only) is constant time.

use crate::ct::Choice;

/// A scalar in [0, L), as seven little-endian u64 limbs.
///
/// Deliberately not `Copy`: scalars are often secret, and implicit copies
/// leave stray duplicates on the stack that nothing wipes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Scalar(pub(crate) [u64; 7]);

/// L, little-endian limbs.
pub(crate) const L: [u64; 7] = [
    0x2378c292ab5844f3,
    0x216cc2728dc58f55,
    0xc44edb49aed63690,
    0xffffffff7cca23e9,
    0xffffffffffffffff,
    0xffffffffffffffff,
    0x3fffffffffffffff,
];

/// c = 2^446 - L, little-endian limbs (224 bits).
const C: [u64; 4] = [
    0xdc873d6d54a7bb0d,
    0xde933d8d723a70aa,
    0x3bb124b65129c96f,
    0x8335dc16,
];

const W: usize = 15; // working width for reduction (960 bits)

#[inline(always)]
fn mac(acc: u128, a: u64, b: u64) -> u128 {
    acc + (a as u128) * (b as u128)
}

/// One fold: x = (x mod 2^446) + (x >> 446) * c. Constant time.
#[inline(always)]
fn fold(x: &[u64; W]) -> [u64; W] {
    // hi = x >> 446 (9 limbs suffice for 960 - 446 = 514 bits)
    let mut hi = [0u64; 9];
    for (i, h) in hi.iter_mut().enumerate() {
        let lo_part = x[6 + i] >> 62;
        let hi_part = if 7 + i < W { x[7 + i] << 2 } else { 0 };
        *h = lo_part | hi_part;
    }
    let mut r = [0u64; W];
    r[..7].copy_from_slice(&x[..7]);
    r[6] &= (1u64 << 62) - 1;
    // r += hi * C
    for (i, &h) in hi.iter().enumerate() {
        let mut carry: u128 = 0;
        for (j, &cj) in C.iter().enumerate() {
            carry = mac(carry + r[i + j] as u128, h, cj);
            r[i + j] = carry as u64;
            carry >>= 64;
        }
        let mut k = i + 4;
        while k < W {
            carry += r[k] as u128;
            r[k] = carry as u64;
            carry >>= 64;
            k += 1;
        }
    }
    r
}

/// Reduce any value < 2^960 modulo L. Constant time.
fn reduce(x: &[u64; W]) -> Scalar {
    let mut t = fold(x);
    t = fold(&t);
    t = fold(&t);
    t = fold(&t);
    debug_assert!(t[7..].iter().all(|&w| w == 0));
    let mut s = [0u64; 7];
    s.copy_from_slice(&t[..7]);
    let r = Scalar(sub_l_if_ge(&s));
    crate::ct::zeroize_u64(&mut t);
    crate::ct::zeroize_u64(&mut s);
    r
}

/// x - L if x >= L else x, for x < 2L. Constant time.
#[inline(always)]
fn sub_l_if_ge(x: &[u64; 7]) -> [u64; 7] {
    let mut d = [0u64; 7];
    let mut borrow = 0u64;
    for i in 0..7 {
        let (t1, b1) = x[i].overflowing_sub(L[i]);
        let (t2, b2) = t1.overflowing_sub(borrow);
        d[i] = t2;
        borrow = (b1 | b2) as u64;
    }
    // borrow = 1 means x < L: keep x.
    let keep = Choice::from_bit(borrow).mask();
    let mut r = [0u64; 7];
    for i in 0..7 {
        r[i] = (x[i] & keep) | (d[i] & !keep);
    }
    r
}

fn load_le(bytes: &[u8], out: &mut [u64]) {
    for (i, &b) in bytes.iter().enumerate() {
        out[i / 8] |= (b as u64) << (8 * (i % 8));
    }
}

impl Scalar {
    #[cfg(test)]
    pub(crate) const ZERO: Scalar = Scalar([0; 7]);
    #[cfg(test)]
    pub(crate) const ONE: Scalar = Scalar([1, 0, 0, 0, 0, 0, 0]);

    /// Reduce a 114-byte little-endian integer modulo L (RFC 8032 hash output).
    pub(crate) fn from_bytes_wide(b: &[u8; 114]) -> Scalar {
        let mut x = [0u64; W];
        load_le(b, &mut x);
        let s = reduce(&x);
        crate::ct::zeroize_u64(&mut x);
        s
    }

    /// Reduce a 57-byte little-endian integer modulo L.
    pub(crate) fn from_bytes_mod_order(b: &[u8; 57]) -> Scalar {
        let mut x = [0u64; W];
        load_le(b, &mut x);
        let s = reduce(&x);
        crate::ct::zeroize_u64(&mut x);
        s
    }

    /// Decode a canonical 57-byte scalar (rejects values >= L).
    /// Variable time: only used on public signature data.
    pub(crate) fn from_canonical_bytes(b: &[u8; 57]) -> Option<Scalar> {
        if b[56] != 0 {
            return None;
        }
        let mut x = [0u64; 7];
        load_le(&b[..56], &mut x);
        for i in (0..7).rev() {
            if x[i] != L[i] {
                return if x[i] < L[i] { Some(Scalar(x)) } else { None };
            }
        }
        None // x == L
    }

    pub(crate) fn to_bytes(&self) -> [u8; 57] {
        let mut out = [0u8; 57];
        for (i, o) in out.iter_mut().take(56).enumerate() {
            *o = (self.0[i / 8] >> (8 * (i % 8))) as u8;
        }
        out
    }

    /// (self * b + c) mod L. Constant time.
    pub(crate) fn mul_add(&self, b: &Scalar, c: &Scalar) -> Scalar {
        let mut x = [0u64; W];
        x[..7].copy_from_slice(&c.0);
        for i in 0..7 {
            let mut carry: u128 = 0;
            for j in 0..7 {
                carry = mac(carry + x[i + j] as u128, self.0[i], b.0[j]);
                x[i + j] = carry as u64;
                carry >>= 64;
            }
            let mut k = i + 7;
            while k < W {
                carry += x[k] as u128;
                x[k] = carry as u64;
                carry >>= 64;
                k += 1;
            }
        }
        let s = reduce(&x);
        crate::ct::zeroize_u64(&mut x);
        s
    }

    /// (self + b) mod L. Constant time.
    #[cfg(test)]
    pub(crate) fn add(&self, b: &Scalar) -> Scalar {
        let mut s = [0u64; 7];
        let mut carry = 0u128;
        for (si, (x, y)) in s.iter_mut().zip(self.0.iter().zip(b.0.iter())) {
            carry += *x as u128 + *y as u128;
            *si = carry as u64;
            carry >>= 64;
        }
        // self + b < 2L < 2^448: no carry out of the top limb.
        Scalar(sub_l_if_ge(&s))
    }

    #[cfg(test)]
    pub(crate) fn neg(&self) -> Scalar {
        // L - self, then reduce (maps 0 to 0).
        let mut d = [0u64; 7];
        let mut borrow = 0u64;
        for i in 0..7 {
            let (t1, b1) = L[i].overflowing_sub(self.0[i]);
            let (t2, b2) = t1.overflowing_sub(borrow);
            d[i] = t2;
            borrow = (b1 | b2) as u64;
        }
        Scalar(sub_l_if_ge(&d))
    }

    /// Signed radix-16 digits e_i in [-8, 8] with self = sum e_i 16^i.
    /// Constant time. Requires self < 2^447 (true for reduced scalars).
    pub(crate) fn to_radix16(&self) -> [i8; 112] {
        let mut e = [0i8; 112];
        for i in 0..56 {
            let byte = (self.0[i / 8] >> (8 * (i % 8))) as u8;
            e[2 * i] = (byte & 15) as i8;
            e[2 * i + 1] = (byte >> 4) as i8;
        }
        let mut carry = 0i8;
        for x in e.iter_mut().take(111) {
            *x += carry;
            carry = (*x + 8) >> 4;
            *x -= carry << 4;
        }
        e[111] += carry;
        e
    }

    /// Width-w non-adjacent form (odd digits |d| < 2^(w-1)), 448 digits.
    /// VARIABLE TIME: only for public scalars (signature verification).
    pub(crate) fn non_adjacent_form(&self, w: usize) -> [i8; 448] {
        debug_assert!((2..=8).contains(&w));
        let mut naf = [0i8; 448];
        // One extra limb so that the window read below never runs off the end.
        let mut x = [0u64; 8];
        x[..7].copy_from_slice(&self.0);
        let width = 1u64 << w;
        let window_mask = width - 1;
        let mut pos = 0usize;
        let mut carry = 0u64;
        while pos < 448 {
            let idx = pos / 64;
            let bit = pos % 64;
            let bits = if bit < 64 - w {
                x[idx] >> bit
            } else {
                (x[idx] >> bit) | (x[idx + 1] << (64 - bit))
            };
            let window = carry + (bits & window_mask);
            if window & 1 == 0 {
                pos += 1;
                continue;
            }
            if window < width / 2 {
                carry = 0;
                naf[pos] = window as i8;
            } else {
                carry = 1;
                naf[pos] = (window as i16 - width as i16) as i8;
            }
            pos += w;
        }
        debug_assert_eq!(carry, 0);
        naf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{Big, Rng};

    fn l_big() -> Big {
        Big::pow2(446).sub(&Big::from_le_bytes(&[
            0x0d, 0xbb, 0xa7, 0x54, 0x6d, 0x3d, 0x87, 0xdc, 0xaa, 0x70, 0x3a, 0x72, 0x8d, 0x3d,
            0x93, 0xde, 0x6f, 0xc9, 0x29, 0x51, 0xb6, 0x24, 0xb1, 0x3b, 0x16, 0xdc, 0x35, 0x83,
        ]))
    }

    fn to_big(s: &Scalar) -> Big {
        Big::from_le_bytes(&s.to_bytes())
    }

    #[test]
    fn constants() {
        let mut lb = [0u8; 56];
        for i in 0..56 {
            lb[i] = (L[i / 8] >> (8 * (i % 8))) as u8;
        }
        assert_eq!(Big::from_le_bytes(&lb), l_big());
        let mut cb = [0u8; 32];
        for i in 0..32 {
            cb[i] = (C[i / 8] >> (8 * (i % 8))) as u8;
        }
        assert_eq!(Big::from_le_bytes(&cb), Big::pow2(446).sub(&l_big()));
    }

    #[test]
    fn reduction_matches_reference() {
        let l = l_big();
        let mut rng = Rng::new(10);
        let mut cases: [[u8; 114]; 6] = [
            [0u8; 114],
            [0xff; 114],
            [0; 114],
            [0; 114],
            [0; 114],
            [0; 114],
        ];
        cases[2][..57].copy_from_slice(&{
            let mut t = [0u8; 57];
            t[..56].copy_from_slice(&l.to_le_bytes::<56>());
            t
        });
        cases[3][..56].copy_from_slice(&l.sub(&Big::from_u64(1)).to_le_bytes::<56>());
        cases[4][..56].copy_from_slice(&l.add(&Big::from_u64(1)).to_le_bytes::<56>());
        cases[5][..57].copy_from_slice(&[0xff; 57]);
        for c in cases.iter() {
            assert_eq!(
                to_big(&Scalar::from_bytes_wide(c)),
                Big::from_le_bytes(c).rem(&l)
            );
        }
        for _ in 0..300 {
            let b: [u8; 114] = rng.bytes();
            assert_eq!(
                to_big(&Scalar::from_bytes_wide(&b)),
                Big::from_le_bytes(&b).rem(&l)
            );
            let b: [u8; 57] = rng.bytes();
            assert_eq!(
                to_big(&Scalar::from_bytes_mod_order(&b)),
                Big::from_le_bytes(&b).rem(&l)
            );
        }
    }

    #[test]
    fn arithmetic_matches_reference() {
        let l = l_big();
        let mut rng = Rng::new(11);
        let lm1 = Scalar::from_bytes_mod_order(&{
            let mut t = [0u8; 57];
            t[..56].copy_from_slice(&l.sub(&Big::from_u64(1)).to_le_bytes::<56>());
            t
        });
        for i in 0..300 {
            let a = if i == 0 {
                lm1.clone()
            } else {
                Scalar::from_bytes_wide(&rng.bytes())
            };
            let b = if i < 2 {
                lm1.clone()
            } else {
                Scalar::from_bytes_wide(&rng.bytes())
            };
            let c = Scalar::from_bytes_wide(&rng.bytes());
            let (ra, rb, rc) = (to_big(&a), to_big(&b), to_big(&c));
            assert_eq!(to_big(&a.mul_add(&b, &c)), ra.mul(&rb).add(&rc).rem(&l));
            assert_eq!(to_big(&a.add(&b)), ra.add(&rb).rem(&l));
            assert_eq!(a.add(&a.neg()), Scalar::ZERO);
        }
    }

    #[test]
    fn canonical_decoding() {
        let l = l_big();
        let mut lb = [0u8; 57];
        lb[..56].copy_from_slice(&l.to_le_bytes::<56>());
        assert!(Scalar::from_canonical_bytes(&lb).is_none());
        let mut lm1 = lb;
        lm1[0] -= 1;
        assert!(Scalar::from_canonical_bytes(&lm1).is_some());
        let mut hi = [0u8; 57];
        hi[56] = 1;
        assert!(Scalar::from_canonical_bytes(&hi).is_none());
        assert_eq!(Scalar::from_canonical_bytes(&[0; 57]), Some(Scalar::ZERO));
    }

    fn eval_digits(d: &[i8], radix_bits: u32) -> Big {
        // sum d_i 2^(radix_bits * i), computed as positive minus negative part.
        let (mut pos, mut neg) = (Big::zero(), Big::zero());
        for (i, &x) in d.iter().enumerate() {
            let t = Big::from_u64(x.unsigned_abs() as u64).shl(radix_bits * i as u32);
            if x >= 0 {
                pos = pos.add(&t);
            } else {
                neg = neg.add(&t);
            }
        }
        pos.sub(&neg)
    }

    #[test]
    fn recodings() {
        let mut rng = Rng::new(12);
        let l = l_big();
        let mut lm1 = [0u8; 57];
        lm1[..56].copy_from_slice(&l.sub(&Big::from_u64(1)).to_le_bytes::<56>());
        for i in 0..100 {
            let s = match i {
                0 => Scalar::ZERO,
                1 => Scalar::ONE,
                2 => Scalar::from_canonical_bytes(&lm1).unwrap(),
                _ => Scalar::from_bytes_wide(&rng.bytes()),
            };
            let e = s.to_radix16();
            assert!(e.iter().all(|&x| (-8..=8).contains(&x)));
            assert_eq!(eval_digits(&e, 4), to_big(&s));
            for w in 2..=8 {
                let naf = s.non_adjacent_form(w);
                let mut last: Option<usize> = None;
                for (j, &d) in naf.iter().enumerate() {
                    if d != 0 {
                        assert!(d & 1 == 1 && (d as i32).abs() < (1 << (w - 1)));
                        if let Some(p) = last {
                            assert!(j - p >= w);
                        }
                        last = Some(j);
                    }
                }
                assert_eq!(eval_digits(&naf, 1), to_big(&s));
            }
        }
    }
}
