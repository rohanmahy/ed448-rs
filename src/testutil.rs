//! Test-only helpers: a tiny fixed-width big integer and a deterministic RNG.

#![allow(dead_code)]

const N: usize = 16; // 1024 bits

/// Unsigned 1024-bit integer, little-endian u64 limbs. Slow and simple.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Big(pub(crate) [u64; N]);

impl Big {
    pub(crate) fn zero() -> Big {
        Big([0; N])
    }
    pub(crate) fn from_u64(x: u64) -> Big {
        let mut b = Big::zero();
        b.0[0] = x;
        b
    }
    pub(crate) fn pow2(k: u32) -> Big {
        let mut b = Big::zero();
        b.0[(k / 64) as usize] = 1 << (k % 64);
        b
    }
    pub(crate) fn from_le_bytes(bytes: &[u8]) -> Big {
        let mut b = Big::zero();
        for (i, &x) in bytes.iter().enumerate() {
            b.0[i / 8] |= (x as u64) << (8 * (i % 8));
        }
        b
    }
    pub(crate) fn to_le_bytes<const M: usize>(self) -> [u8; M] {
        let mut out = [0u8; M];
        for (i, o) in out.iter_mut().enumerate() {
            *o = (self.0[i / 8] >> (8 * (i % 8))) as u8;
        }
        for i in M..N * 8 {
            assert_eq!(
                (self.0[i / 8] >> (8 * (i % 8))) as u8,
                0,
                "value does not fit in {M} bytes"
            );
        }
        out
    }
    pub(crate) fn add(&self, o: &Big) -> Big {
        let mut r = Big::zero();
        let mut c = 0u128;
        for i in 0..N {
            c += self.0[i] as u128 + o.0[i] as u128;
            r.0[i] = c as u64;
            c >>= 64;
        }
        assert_eq!(c, 0, "overflow");
        r
    }
    pub(crate) fn sub(&self, o: &Big) -> Big {
        let mut r = Big::zero();
        let mut borrow = 0i128;
        for i in 0..N {
            let t = self.0[i] as i128 - o.0[i] as i128 + borrow;
            r.0[i] = t as u64;
            borrow = t >> 64;
        }
        assert_eq!(borrow, 0, "underflow");
        r
    }
    pub(crate) fn mul(&self, o: &Big) -> Big {
        let mut r = [0u64; 2 * N];
        for i in 0..N {
            let mut c = 0u128;
            for j in 0..N {
                c += self.0[i] as u128 * o.0[j] as u128 + r[i + j] as u128;
                r[i + j] = c as u64;
                c >>= 64;
            }
            r[i + N] = c as u64;
        }
        assert!(r[N..].iter().all(|x| *x == 0), "overflow");
        let mut b = Big::zero();
        b.0.copy_from_slice(&r[..N]);
        b
    }
    pub(crate) fn bits(&self) -> u32 {
        for i in (0..N).rev() {
            if self.0[i] != 0 {
                return 64 * i as u32 + 64 - self.0[i].leading_zeros();
            }
        }
        0
    }
    pub(crate) fn bit(&self, i: u32) -> bool {
        (self.0[(i / 64) as usize] >> (i % 64)) & 1 == 1
    }
    pub(crate) fn shl(&self, k: u32) -> Big {
        let mut r = Big::zero();
        let (w, b) = ((k / 64) as usize, k % 64);
        for i in (w..N).rev() {
            let mut v = self.0[i - w] << b;
            if b != 0 && i > w {
                v |= self.0[i - w - 1] >> (64 - b);
            }
            r.0[i] = v;
        }
        assert_eq!(r.shr(k), *self, "overflow");
        r
    }
    pub(crate) fn shr(&self, k: u32) -> Big {
        let mut r = Big::zero();
        let (w, b) = ((k / 64) as usize, k % 64);
        for i in 0..N - w {
            let mut v = self.0[i + w] >> b;
            if b != 0 && i + w + 1 < N {
                v |= self.0[i + w + 1] << (64 - b);
            }
            r.0[i] = v;
        }
        r
    }
    pub(crate) fn lt(&self, o: &Big) -> bool {
        for i in (0..N).rev() {
            if self.0[i] != o.0[i] {
                return self.0[i] < o.0[i];
            }
        }
        false
    }
    pub(crate) fn rem(&self, m: &Big) -> Big {
        let mb = m.bits();
        let mut r = *self;
        let sb = r.bits();
        if sb < mb {
            return r;
        }
        for s in (0..=(sb - mb)).rev() {
            let t = m.shl(s);
            if !r.lt(&t) {
                r = r.sub(&t);
            }
        }
        r
    }
    pub(crate) fn mul_mod(&self, o: &Big, m: &Big) -> Big {
        self.mul(o).rem(m)
    }
    pub(crate) fn pow_mod(&self, e: &Big, m: &Big) -> Big {
        let mut r = Big::from_u64(1);
        for i in (0..e.bits()).rev() {
            r = r.mul_mod(&r, m);
            if e.bit(i) {
                r = r.mul_mod(self, m);
            }
        }
        r
    }
}

/// SplitMix64.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678)
    }
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub(crate) fn fill(&mut self, out: &mut [u8]) {
        for b in out.iter_mut() {
            *b = self.next_u64() as u8;
        }
    }
    pub(crate) fn bytes<const M: usize>(&mut self) -> [u8; M] {
        let mut a = [0u8; M];
        self.fill(&mut a);
        a
    }
}
