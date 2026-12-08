//! SHA-512 (FIPS 180-4).

use super::{zeroize, zeroize_u64};

pub(crate) const BLOCK: usize = 128;

const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// Compress every whole 128-byte block of `blocks` (length must be a multiple
/// of 128) into `state`.
#[inline]
fn compress(state: &mut [u64; 8], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % BLOCK, 0);
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    {
        // SAFETY: this path is only compiled when the build target statically
        // guarantees the `neon` and `sha3` (incl. SHA-512) features.
        unsafe { aarch64::compress(state, blocks) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
    {
        compress_portable(state, blocks);
    }
}

#[inline(always)]
fn load_be(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Portable compression function: 16-word rolling message schedule, rounds
/// unrolled 16 at a time.
#[inline(never)]
pub(crate) fn compress_portable(state: &mut [u64; 8], blocks: &[u8]) {
    #[inline(always)]
    fn bsig0(x: u64) -> u64 {
        x.rotate_right(28) ^ x.rotate_right(34) ^ x.rotate_right(39)
    }
    #[inline(always)]
    fn bsig1(x: u64) -> u64 {
        x.rotate_right(14) ^ x.rotate_right(18) ^ x.rotate_right(41)
    }
    #[inline(always)]
    fn ssig0(x: u64) -> u64 {
        x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7)
    }
    #[inline(always)]
    fn ssig1(x: u64) -> u64 {
        x.rotate_right(19) ^ x.rotate_right(61) ^ (x >> 6)
    }

    // One round with the working variables passed in rotated order, so no
    // register shuffling is needed between rounds.
    macro_rules! round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $kw:expr) => {
            let t1 = $h
                .wrapping_add(bsig1($e))
                .wrapping_add(($e & $f) ^ (!$e & $g))
                .wrapping_add($kw);
            let t2 = bsig0($a).wrapping_add(($a & $b) ^ ($a & $c) ^ ($b & $c));
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        };
    }
    macro_rules! sixteen {
        ($w:ident, $k:expr, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident) => {
            round!($a, $b, $c, $d, $e, $f, $g, $h, $k[0].wrapping_add($w[0]));
            round!($h, $a, $b, $c, $d, $e, $f, $g, $k[1].wrapping_add($w[1]));
            round!($g, $h, $a, $b, $c, $d, $e, $f, $k[2].wrapping_add($w[2]));
            round!($f, $g, $h, $a, $b, $c, $d, $e, $k[3].wrapping_add($w[3]));
            round!($e, $f, $g, $h, $a, $b, $c, $d, $k[4].wrapping_add($w[4]));
            round!($d, $e, $f, $g, $h, $a, $b, $c, $k[5].wrapping_add($w[5]));
            round!($c, $d, $e, $f, $g, $h, $a, $b, $k[6].wrapping_add($w[6]));
            round!($b, $c, $d, $e, $f, $g, $h, $a, $k[7].wrapping_add($w[7]));
            round!($a, $b, $c, $d, $e, $f, $g, $h, $k[8].wrapping_add($w[8]));
            round!($h, $a, $b, $c, $d, $e, $f, $g, $k[9].wrapping_add($w[9]));
            round!($g, $h, $a, $b, $c, $d, $e, $f, $k[10].wrapping_add($w[10]));
            round!($f, $g, $h, $a, $b, $c, $d, $e, $k[11].wrapping_add($w[11]));
            round!($e, $f, $g, $h, $a, $b, $c, $d, $k[12].wrapping_add($w[12]));
            round!($d, $e, $f, $g, $h, $a, $b, $c, $k[13].wrapping_add($w[13]));
            round!($c, $d, $e, $f, $g, $h, $a, $b, $k[14].wrapping_add($w[14]));
            round!($b, $c, $d, $e, $f, $g, $h, $a, $k[15].wrapping_add($w[15]));
        };
    }

    for block in blocks.as_chunks::<BLOCK>().0 {
        let mut w = [0u64; 16];
        for (wi, b) in w.iter_mut().zip(block.as_chunks::<8>().0) {
            *wi = u64::from_be_bytes(*b);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        sixteen!(w, K[0..16], a, b, c, d, e, f, g, h);
        for k in K[16..].as_chunks::<16>().0 {
            // Expand the next 16 schedule words in place.
            for i in 0..16 {
                w[i] = w[i]
                    .wrapping_add(ssig1(w[(i + 14) & 15]))
                    .wrapping_add(w[(i + 9) & 15])
                    .wrapping_add(ssig0(w[(i + 1) & 15]));
            }
            sixteen!(w, k, a, b, c, d, e, f, g, h);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
        zeroize_u64(&mut w);
    }
}

/// ARMv8.2 SHA-512 crypto extension compression function.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
mod aarch64 {
    use super::{BLOCK, K};
    use core::arch::aarch64::*;

    macro_rules! pair {
        ($lo:expr, $hi:expr) => {
            vcombine_u64(vcreate_u64($lo), vcreate_u64($hi))
        };
    }
    macro_rules! load_msg {
        ($b:expr) => {
            pair!(super::load_be(&$b[0..8]), super::load_be(&$b[8..16]))
        };
    }

    /// # Safety
    /// Only sound if the CPU supports NEON and the SHA-512 extension
    /// (`FEAT_SHA512`, which Rust gates under `sha3`).
    #[inline(never)]
    #[target_feature(enable = "neon,sha3")]
    pub(super) fn compress(state: &mut [u64; 8], blocks: &[u8]) {
        let mut ab = pair!(state[0], state[1]);
        let mut cd = pair!(state[2], state[3]);
        let mut ef = pair!(state[4], state[5]);
        let mut gh = pair!(state[6], state[7]);

        // Two rounds. Roles of the four state vectors rotate every call.
        macro_rules! rounds2 {
            ($s:expr, $t:expr, $x:ident, $y:ident, $z:ident, $w:ident) => {
                let init = vaddq_u64($s, pair!(K[$t], K[$t + 1]));
                let sum = vaddq_u64(vextq_u64::<1>(init, init), $x);
                let im = vsha512hq_u64(sum, vextq_u64::<1>($y, $x), vextq_u64::<1>($z, $y));
                $x = vsha512h2q_u64(im, $z, $w);
                $z = vaddq_u64($z, im);
            };
        }
        // Eight round-pairs (16 rounds), cycling the state roles.
        macro_rules! sixteen {
            ($t:expr, $s0:ident, $s1:ident, $s2:ident, $s3:ident, $s4:ident, $s5:ident, $s6:ident, $s7:ident) => {
                rounds2!($s0, $t, gh, ef, cd, ab);
                rounds2!($s1, $t + 2, ef, cd, ab, gh);
                rounds2!($s2, $t + 4, cd, ab, gh, ef);
                rounds2!($s3, $t + 6, ab, gh, ef, cd);
                rounds2!($s4, $t + 8, gh, ef, cd, ab);
                rounds2!($s5, $t + 10, ef, cd, ab, gh);
                rounds2!($s6, $t + 12, cd, ab, gh, ef);
                rounds2!($s7, $t + 14, ab, gh, ef, cd);
            };
        }
        macro_rules! sched {
            ($a:ident, $b:ident, $h:ident, $e:ident, $f:ident) => {
                $a = vsha512su1q_u64(vsha512su0q_u64($a, $b), $h, vextq_u64::<1>($e, $f));
            };
        }

        for block in blocks.as_chunks::<BLOCK>().0 {
            let (ab0, cd0, ef0, gh0) = (ab, cd, ef, gh);
            let mut s0 = load_msg!(&block[0..16]);
            let mut s1 = load_msg!(&block[16..32]);
            let mut s2 = load_msg!(&block[32..48]);
            let mut s3 = load_msg!(&block[48..64]);
            let mut s4 = load_msg!(&block[64..80]);
            let mut s5 = load_msg!(&block[80..96]);
            let mut s6 = load_msg!(&block[96..112]);
            let mut s7 = load_msg!(&block[112..128]);

            sixteen!(0, s0, s1, s2, s3, s4, s5, s6, s7);
            let mut t = 16;
            while t < 80 {
                sched!(s0, s1, s7, s4, s5);
                sched!(s1, s2, s0, s5, s6);
                sched!(s2, s3, s1, s6, s7);
                sched!(s3, s4, s2, s7, s0);
                sched!(s4, s5, s3, s0, s1);
                sched!(s5, s6, s4, s1, s2);
                sched!(s6, s7, s5, s2, s3);
                sched!(s7, s0, s6, s3, s4);
                sixteen!(t, s0, s1, s2, s3, s4, s5, s6, s7);
                t += 16;
            }

            ab = vaddq_u64(ab, ab0);
            cd = vaddq_u64(cd, cd0);
            ef = vaddq_u64(ef, ef0);
            gh = vaddq_u64(gh, gh0);
        }

        state[0] = vgetq_lane_u64::<0>(ab);
        state[1] = vgetq_lane_u64::<1>(ab);
        state[2] = vgetq_lane_u64::<0>(cd);
        state[3] = vgetq_lane_u64::<1>(cd);
        state[4] = vgetq_lane_u64::<0>(ef);
        state[5] = vgetq_lane_u64::<1>(ef);
        state[6] = vgetq_lane_u64::<0>(gh);
        state[7] = vgetq_lane_u64::<1>(gh);
    }
}

/// Incremental SHA-512.
#[derive(Clone)]
pub(crate) struct Sha512 {
    state: [u64; 8],
    buf: [u8; BLOCK],
    buf_len: usize,
    /// Total bytes absorbed so far (the 128-bit length field is 8x this).
    total: u128,
}

impl Sha512 {
    pub(crate) fn new() -> Self {
        Self {
            state: IV,
            buf: [0; BLOCK],
            buf_len: 0,
            total: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u128);
        if self.buf_len != 0 {
            let take = core::cmp::min(BLOCK - self.buf_len, data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < BLOCK {
                return;
            }
            compress(&mut self.state, &self.buf);
            // The block has been absorbed; do not keep a plaintext copy
            // (possibly key material) around until finalisation.
            zeroize(&mut self.buf);
            self.buf_len = 0;
        }
        let whole = data.len() - data.len() % BLOCK;
        if whole != 0 {
            compress(&mut self.state, &data[..whole]);
        }
        let rem = &data[whole..];
        self.buf[..rem.len()].copy_from_slice(rem);
        self.buf_len = rem.len();
    }

    /// Pad and write the digest to `out`, then wipe the state and buffer in
    /// place. The hasher must not be used again afterwards (other than being
    /// dropped).
    ///
    /// Takes `&mut self` rather than `self` so that the wipe hits the
    /// caller's copy: a by-value receiver may be memcpy'd to a new stack
    /// slot, leaving the absorbed input behind in the original one.
    pub(crate) fn finalize_into(&mut self, out: &mut [u8; 64]) {
        let n = self.buf_len;
        let bit_len = self.total.wrapping_mul(8);
        self.buf[n] = 0x80;
        self.buf[n + 1..].fill(0);
        if n >= BLOCK - 16 {
            compress(&mut self.state, &self.buf);
            self.buf.fill(0);
        }
        self.buf[BLOCK - 16..].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut self.state, &self.buf);
        for (o, s) in out.as_chunks_mut::<8>().0.iter_mut().zip(self.state.iter()) {
            *o = s.to_be_bytes();
        }
        self.wipe();
    }

    fn wipe(&mut self) {
        zeroize_u64(&mut self.state);
        zeroize(&mut self.buf);
        self.buf_len = 0;
        self.total = 0;
    }
}

impl Drop for Sha512 {
    fn drop(&mut self) {
        // Already wiped after `finalize_into`; matters for abandoned
        // states (e.g. HMAC key pads).
        self.wipe();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abc() {
        let mut h = Sha512::new();
        h.update(b"abc");
        let mut out = [0u8; 64];
        h.finalize_into(&mut out);
        assert_eq!(out[..8], [0xdd, 0xaf, 0x35, 0xa1, 0x93, 0x61, 0x7a, 0xba]);
        assert_eq!(out[56..], [0x2a, 0x9a, 0xc9, 0x4f, 0xa5, 0x4c, 0xa4, 0x9f]);
    }

    /// The selected compression function must agree with the portable one
    /// (exercises the aarch64 SHA-512 extension path when it is enabled).
    #[test]
    fn compress_matches_portable() {
        let mut data = [0u8; BLOCK * 5];
        let mut x = 0x0123_4567_89ab_cdefu64;
        for b in data.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8;
        }
        for nblocks in 0..=5 {
            let mut s1 = IV;
            let mut s2 = IV;
            compress(&mut s1, &data[..nblocks * BLOCK]);
            compress_portable(&mut s2, &data[..nblocks * BLOCK]);
            assert_eq!(s1, s2, "{nblocks} blocks");
            // Chain from a non-IV state too.
            compress(&mut s1, &data[..BLOCK]);
            compress_portable(&mut s2, &data[..BLOCK]);
            assert_eq!(s1, s2);
        }
    }
}
