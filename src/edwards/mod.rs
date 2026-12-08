//! The Ed448 curve: untwisted Edwards x^2 + y^2 = 1 + d x^2 y^2 with
//! d = -39081 over GF(2^448 - 2^224 - 1).
//!
//! Arithmetic uses the complete unified formulas of Hisil-Wong-Carter-Dawson
//! ("add-2008-hwcd" / "dbl-2008-hwcd" with a = 1); they are complete because
//! d is not a square. Point representations follow the
//! extended / projective / completed split popularised by curve25519-dalek:
//!
//! * [`EdwardsPoint`]: extended (X:Y:Z:T), x = X/Z, y = Y/Z, T = XY/Z.
//! * [`ProjectivePoint`]: (X:Y:Z), enough for doubling.
//! * [`CompletedPoint`]: ((X:Z), (Y:T)), x = X/Z, y = Y/T; the raw output of
//!   an addition or doubling, converted to projective (3M) or extended (4M)
//!   depending on what comes next.
//! * [`AffineNiels`] / [`ProjectiveNiels`]: cached addends with d*T
//!   precomputed.
//!
//! The 4-isogeny to the twisted (a = -1) curve used by Ed448-Goldilocks
//! would save one multiplication per addition (about 10%), at the cost of
//! scalar division by 4 and extra encoding complexity; it is not used.

#![allow(non_snake_case)]

#[rustfmt::skip]
mod tables;

use crate::ct::{Choice, u64_eq};
use crate::field::Fe;
use crate::scalar::Scalar;

/// |d| for d = -39081.
const D_ABS: u32 = 39081;

#[inline(always)]
fn mul_d(x: &Fe) -> Fe {
    x.mul_small(D_ABS).neg()
}

/// The Ed448 base point B (RFC 8032 §5.2). Only needed to generate and
/// check the tables.
#[cfg(test)]
pub(crate) const BASE_X: Fe = Fe::from_limbs56(&[
    0x26a82bc70cc05e,
    0x80e18b00938e26,
    0xf72ab66511433b,
    0xa3d3a46412ae1a,
    0x0f1767ea6de324,
    0x36da9e14657047,
    0xed221d15a622bf,
    0x4f1970c66bed0d,
]);
#[cfg(test)]
pub(crate) const BASE_Y: Fe = Fe::from_limbs56(&[
    0x08795bf230fa14,
    0x132c4ed7c8ad98,
    0x1ce67c39c4fdbd,
    0x05a0c2d73ad3ff,
    0xa3984087789c1e,
    0xc7624bea73736c,
    0x248876203756c9,
    0x693f46716eb6bc,
]);

#[derive(Clone, Copy, Debug)]
pub(crate) struct EdwardsPoint {
    pub(crate) X: Fe,
    pub(crate) Y: Fe,
    pub(crate) Z: Fe,
    pub(crate) T: Fe,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectivePoint {
    pub(crate) X: Fe,
    pub(crate) Y: Fe,
    pub(crate) Z: Fe,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CompletedPoint {
    X: Fe,
    Y: Fe,
    Z: Fe,
    T: Fe,
}

/// Affine addend (x, y, d*x*y). Limbs are canonical in the static tables.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AffineNiels {
    pub(crate) x: Fe,
    pub(crate) y: Fe,
    pub(crate) td: Fe,
}

/// Projective addend (X, Y, Z, d*T).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectiveNiels {
    X: Fe,
    Y: Fe,
    Z: Fe,
    Td: Fe,
}

impl AffineNiels {
    pub(crate) const IDENTITY: AffineNiels = AffineNiels {
        x: Fe::ZERO,
        y: Fe::ONE,
        td: Fe::ZERO,
    };

    #[inline(always)]
    fn cmov(&mut self, o: &AffineNiels, c: Choice) {
        self.x.cmov(&o.x, c);
        self.y.cmov(&o.y, c);
        self.td.cmov(&o.td, c);
    }

    #[inline(always)]
    fn neg(&self) -> AffineNiels {
        AffineNiels {
            x: self.x.neg(),
            y: self.y,
            td: self.td.neg(),
        }
    }

    /// Constant-time selection of `e * P` from a table holding
    /// `[P, 2P, ..., 8P]`, for e in [-8, 8]. Scans the whole table.
    #[inline(always)]
    fn select(table: &[AffineNiels; 8], e: i8) -> AffineNiels {
        let e = e as i64 as u64;
        let neg = e >> 63; // 1 if e < 0
        let abs = (e ^ neg.wrapping_neg()).wrapping_add(neg);
        let mut t = AffineNiels::IDENTITY;
        for (j, entry) in table.iter().enumerate() {
            t.cmov(entry, u64_eq(abs, j as u64 + 1));
        }
        let c = Choice::from_bit(neg);
        t.x.cneg(c);
        t.td.cneg(c);
        t
    }
}

impl ProjectiveNiels {
    #[inline(always)]
    fn neg(&self) -> ProjectiveNiels {
        ProjectiveNiels {
            X: self.X.neg(),
            Y: self.Y,
            Z: self.Z,
            Td: self.Td.neg(),
        }
    }
}

impl CompletedPoint {
    #[inline(always)]
    pub(crate) fn to_projective(self) -> ProjectivePoint {
        ProjectivePoint {
            X: self.X.mul(&self.T),
            Y: self.Y.mul(&self.Z),
            Z: self.Z.mul(&self.T),
        }
    }

    #[inline(always)]
    pub(crate) fn to_extended(self) -> EdwardsPoint {
        EdwardsPoint {
            X: self.X.mul(&self.T),
            Y: self.Y.mul(&self.Z),
            Z: self.Z.mul(&self.T),
            T: self.X.mul(&self.Y),
        }
    }
}

impl ProjectivePoint {
    pub(crate) const IDENTITY: ProjectivePoint = ProjectivePoint {
        X: Fe::ZERO,
        Y: Fe::ONE,
        Z: Fe::ONE,
    };

    /// dbl-2008-hwcd with a = 1: 4S + 0M to completed form.
    #[inline(always)]
    pub(crate) fn double(&self) -> CompletedPoint {
        let a = self.X.sqr();
        let b = self.Y.sqr();
        let z2 = self.Z.sqr();
        let c = z2.add(&z2);
        let e = self.X.add(&self.Y).sqr().sub(&a).sub(&b);
        let g = a.add(&b);
        let f = g.sub(&c);
        let h = a.sub(&b);
        // x = E/G, y = H/F
        CompletedPoint {
            X: e,
            Z: g,
            Y: h,
            T: f,
        }
    }
}

impl EdwardsPoint {
    pub(crate) const IDENTITY: EdwardsPoint = EdwardsPoint {
        X: Fe::ZERO,
        Y: Fe::ONE,
        Z: Fe::ONE,
        T: Fe::ZERO,
    };

    #[cfg(test)]
    pub(crate) fn basepoint() -> EdwardsPoint {
        EdwardsPoint {
            X: BASE_X,
            Y: BASE_Y,
            Z: Fe::ONE,
            T: BASE_X.mul(&BASE_Y),
        }
    }

    #[inline(always)]
    pub(crate) fn to_projective(self) -> ProjectivePoint {
        ProjectivePoint {
            X: self.X,
            Y: self.Y,
            Z: self.Z,
        }
    }

    #[inline(always)]
    pub(crate) fn to_projective_niels(self) -> ProjectiveNiels {
        ProjectiveNiels {
            X: self.X,
            Y: self.Y,
            Z: self.Z,
            Td: mul_d(&self.T),
        }
    }

    /// Affine normalisation (one inversion).
    #[cfg(test)]
    pub(crate) fn to_affine_niels(self) -> AffineNiels {
        let zi = self.Z.invert();
        let x = canonical(&self.X.mul(&zi));
        let y = canonical(&self.Y.mul(&zi));
        let td = canonical(&mul_d(&x.mul(&y)));
        AffineNiels { x, y, td }
    }

    #[inline(always)]
    pub(crate) fn double(&self) -> EdwardsPoint {
        self.to_projective().double().to_extended()
    }

    #[inline(always)]
    pub(crate) fn neg(&self) -> EdwardsPoint {
        EdwardsPoint {
            X: self.X.neg(),
            Y: self.Y,
            Z: self.Z,
            T: self.T.neg(),
        }
    }

    /// add-2008-hwcd with a = 1 against a cached projective addend
    /// (5M to completed form).
    #[inline(always)]
    pub(crate) fn add_pn(&self, o: &ProjectiveNiels) -> CompletedPoint {
        let a = self.X.mul(&o.X);
        let b = self.Y.mul(&o.Y);
        let c = self.T.mul(&o.Td);
        let d = self.Z.mul(&o.Z);
        let e = self.X.add(&self.Y).mul(&o.X.add(&o.Y)).sub(&a).sub(&b);
        let f = d.sub(&c);
        let g = d.add(&c);
        let h = b.sub(&a);
        CompletedPoint {
            X: e,
            Z: g,
            Y: h,
            T: f,
        }
    }

    /// Mixed addition against an affine addend (4M to completed form).
    #[inline(always)]
    pub(crate) fn add_an(&self, o: &AffineNiels) -> CompletedPoint {
        let a = self.X.mul(&o.x);
        let b = self.Y.mul(&o.y);
        let c = self.T.mul(&o.td);
        let e = self.X.add(&self.Y).mul(&o.x.add(&o.y)).sub(&a).sub(&b);
        let f = self.Z.sub(&c);
        let g = self.Z.add(&c);
        let h = b.sub(&a);
        CompletedPoint {
            X: e,
            Z: g,
            Y: h,
            T: f,
        }
    }

    pub(crate) fn add(&self, o: &EdwardsPoint) -> EdwardsPoint {
        self.add_pn(&o.to_projective_niels()).to_extended()
    }

    /// RFC 8032 §5.2.2 encoding. Constant time.
    pub(crate) fn compress(&self) -> [u8; 57] {
        let zi = self.Z.invert();
        let x = self.X.mul(&zi);
        let y = self.Y.mul(&zi);
        let mut out = [0u8; 57];
        out[..56].copy_from_slice(&y.to_bytes());
        out[56] = ((x.is_negative().mask() & 1) as u8) << 7;
        out
    }

    /// RFC 8032 §5.2.3 decoding. Rejects y >= p, nonzero low 7 bits of the
    /// last byte, off-curve y, and x = 0 with the sign bit set. Accepts
    /// points outside the prime-order subgroup. Only used on public data
    /// (it returns early on failure).
    pub(crate) fn decompress(b: &[u8; 57]) -> Option<EdwardsPoint> {
        if b[56] & 0x7f != 0 {
            return None;
        }
        let x_sign = b[56] >> 7;
        let mut yb = [0u8; 56];
        yb.copy_from_slice(&b[..56]);
        let y = Fe::from_bytes(&yb);
        if y.to_bytes() != yb {
            return None; // y >= p
        }
        let y2 = y.sqr();
        let u = y2.sub(&Fe::ONE);
        let v = mul_d(&y2).sub(&Fe::ONE);
        let (ok, mut x) = Fe::sqrt_ratio(&u, &v);
        if !ok.to_bool() {
            return None;
        }
        let x_is_zero = x.is_zero().to_bool();
        if x_is_zero && x_sign == 1 {
            return None;
        }
        let flip = x.is_negative().mask() as u8 & 1 != x_sign;
        x.cneg(Choice::from_bit(flip as u64));
        Some(EdwardsPoint {
            X: x,
            Y: y,
            Z: Fe::ONE,
            T: x.mul(&y),
        })
    }

    /// Projective equality (constant time).
    #[cfg(test)]
    pub(crate) fn ct_eq(&self, o: &EdwardsPoint) -> Choice {
        let x = self.X.mul(&o.Z).ct_eq(&o.X.mul(&self.Z));
        let y = self.Y.mul(&o.Z).ct_eq(&o.Y.mul(&self.Z));
        x.and(y)
    }

    pub(crate) fn is_identity(&self) -> Choice {
        self.X.is_zero().and(self.Y.ct_eq(&self.Z))
    }

    /// Multiply by the cofactor 4.
    pub(crate) fn mul_by_4(&self) -> EdwardsPoint {
        self.to_projective()
            .double()
            .to_projective()
            .double()
            .to_extended()
    }

    /// [s]B with the fixed-base table. Constant time.
    ///
    /// With signed radix-16 digits e_i of s and the table
    /// T[i][j] = (j+1) 256^i B, [s]B = 16 * sum_i e_{2i+1} T[i] + sum_i e_{2i} T[i]:
    /// 112 mixed additions, 4 doublings and 112 full-table scans.
    pub(crate) fn mul_base(s: &Scalar) -> EdwardsPoint {
        let mut e = s.to_radix16();
        let table = &tables::BASE_COMB;
        let mut q = EdwardsPoint::IDENTITY;
        for i in 0..56 {
            q = q
                .add_an(&AffineNiels::select(&table[i], e[2 * i + 1]))
                .to_extended();
        }
        let mut p = q.to_projective().double().to_projective();
        p = p.double().to_projective();
        p = p.double().to_projective();
        q = p.double().to_extended();
        for i in 0..56 {
            q = q
                .add_an(&AffineNiels::select(&table[i], e[2 * i]))
                .to_extended();
        }
        // Wipe the secret digits and the intermediate accumulator.
        crate::ct::wipe(&mut e, [0i8; 112]);
        crate::ct::wipe(&mut p, ProjectivePoint::IDENTITY);
        q
    }

    /// [s]P for arbitrary P via a constant-time signed radix-16 window
    /// (used for tests and as the reference for the fixed-base path).
    #[cfg(test)]
    pub(crate) fn mul(&self, s: &Scalar) -> EdwardsPoint {
        let mut table = [AffineNiels::IDENTITY; 8];
        let mut m = *self;
        for t in table.iter_mut() {
            *t = m.to_affine_niels();
            m = m.add(self);
        }
        let e = s.to_radix16();
        let mut q = EdwardsPoint::IDENTITY;
        for i in (0..112).rev() {
            q = q.mul_by_4().mul_by_4();
            q = q.add_an(&AffineNiels::select(&table, e[i])).to_extended();
        }
        q
    }

    /// [a]A + [b]B. VARIABLE TIME (Straus with wNAF): only for public inputs
    /// (signature verification).
    pub(crate) fn vartime_double_scalar_mul_basepoint(
        a: &Scalar,
        A: &EdwardsPoint,
        b: &Scalar,
    ) -> EdwardsPoint {
        let a_naf = a.non_adjacent_form(5);
        let b_naf = b.non_adjacent_form(tables::BASE_ODD_WIDTH);

        // Odd multiples A, 3A, ..., 15A.
        let mut a_table = [A.to_projective_niels(); 8];
        let a2 = A.double();
        for i in 1..8 {
            a_table[i] = a2
                .add_pn(&a_table[i - 1])
                .to_extended()
                .to_projective_niels();
        }
        let b_table = &tables::BASE_ODD;

        let mut i = 447usize;
        while i > 0 && a_naf[i] == 0 && b_naf[i] == 0 {
            i -= 1;
        }
        let mut r = ProjectivePoint::IDENTITY;
        loop {
            let mut t = r.double();
            let ai = a_naf[i];
            if ai > 0 {
                t = t.to_extended().add_pn(&a_table[(ai / 2) as usize]);
            } else if ai < 0 {
                t = t.to_extended().add_pn(&a_table[(-ai / 2) as usize].neg());
            }
            let bi = b_naf[i];
            if bi > 0 {
                t = t.to_extended().add_an(&b_table[(bi / 2) as usize]);
            } else if bi < 0 {
                t = t.to_extended().add_an(&b_table[(-bi / 2) as usize].neg());
            }
            if i == 0 {
                return t.to_extended();
            }
            r = t.to_projective();
            i -= 1;
        }
    }
}

/// Canonical limbs (value in [0, p), limbs < 2^56).
#[cfg(test)]
fn canonical(x: &Fe) -> Fe {
    Fe::from_bytes(&x.to_bytes())
}

#[cfg(test)]
mod tests;
