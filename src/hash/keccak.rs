//! Keccak-f[1600] and SHAKE256 (FIPS 202).

use super::{zeroize, zeroize_u64};

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// One Keccak round: theta, rho+pi, chi, iota. Fully unrolled over lanes.
#[inline(always)]
fn round(a: &mut [u64; 25], rc: u64) {
    let c = [
        a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20],
        a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21],
        a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22],
        a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23],
        a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24],
    ];
    let d = [
        c[4] ^ c[1].rotate_left(1),
        c[0] ^ c[2].rotate_left(1),
        c[1] ^ c[3].rotate_left(1),
        c[2] ^ c[4].rotate_left(1),
        c[3] ^ c[0].rotate_left(1),
    ];
    let b0 = a[0] ^ d[0];
    let b1 = (a[6] ^ d[1]).rotate_left(44);
    let b2 = (a[12] ^ d[2]).rotate_left(43);
    let b3 = (a[18] ^ d[3]).rotate_left(21);
    let b4 = (a[24] ^ d[4]).rotate_left(14);
    let b5 = (a[3] ^ d[3]).rotate_left(28);
    let b6 = (a[9] ^ d[4]).rotate_left(20);
    let b7 = (a[10] ^ d[0]).rotate_left(3);
    let b8 = (a[16] ^ d[1]).rotate_left(45);
    let b9 = (a[22] ^ d[2]).rotate_left(61);
    let b10 = (a[1] ^ d[1]).rotate_left(1);
    let b11 = (a[7] ^ d[2]).rotate_left(6);
    let b12 = (a[13] ^ d[3]).rotate_left(25);
    let b13 = (a[19] ^ d[4]).rotate_left(8);
    let b14 = (a[20] ^ d[0]).rotate_left(18);
    let b15 = (a[4] ^ d[4]).rotate_left(27);
    let b16 = (a[5] ^ d[0]).rotate_left(36);
    let b17 = (a[11] ^ d[1]).rotate_left(10);
    let b18 = (a[17] ^ d[2]).rotate_left(15);
    let b19 = (a[23] ^ d[3]).rotate_left(56);
    let b20 = (a[2] ^ d[2]).rotate_left(62);
    let b21 = (a[8] ^ d[3]).rotate_left(55);
    let b22 = (a[14] ^ d[4]).rotate_left(39);
    let b23 = (a[15] ^ d[0]).rotate_left(41);
    let b24 = (a[21] ^ d[1]).rotate_left(2);
    a[0] = b0 ^ (!b1 & b2);
    a[1] = b1 ^ (!b2 & b3);
    a[2] = b2 ^ (!b3 & b4);
    a[3] = b3 ^ (!b4 & b0);
    a[4] = b4 ^ (!b0 & b1);
    a[5] = b5 ^ (!b6 & b7);
    a[6] = b6 ^ (!b7 & b8);
    a[7] = b7 ^ (!b8 & b9);
    a[8] = b8 ^ (!b9 & b5);
    a[9] = b9 ^ (!b5 & b6);
    a[10] = b10 ^ (!b11 & b12);
    a[11] = b11 ^ (!b12 & b13);
    a[12] = b12 ^ (!b13 & b14);
    a[13] = b13 ^ (!b14 & b10);
    a[14] = b14 ^ (!b10 & b11);
    a[15] = b15 ^ (!b16 & b17);
    a[16] = b16 ^ (!b17 & b18);
    a[17] = b17 ^ (!b18 & b19);
    a[18] = b18 ^ (!b19 & b15);
    a[19] = b19 ^ (!b15 & b16);
    a[20] = b20 ^ (!b21 & b22);
    a[21] = b21 ^ (!b22 & b23);
    a[22] = b22 ^ (!b23 & b24);
    a[23] = b23 ^ (!b24 & b20);
    a[24] = b24 ^ (!b20 & b21);
    a[0] ^= rc;
}

/// Keccak-f[1600] permutation (24 rounds).
#[inline(never)]
pub(crate) fn keccak_f1600(state: &mut [u64; 25]) {
    let mut a = *state;
    // Fully unrolled: all 25 lanes stay in registers and the compiler can
    // schedule across round boundaries (measurably faster than a loop).
    round(&mut a, RC[0]);
    round(&mut a, RC[1]);
    round(&mut a, RC[2]);
    round(&mut a, RC[3]);
    round(&mut a, RC[4]);
    round(&mut a, RC[5]);
    round(&mut a, RC[6]);
    round(&mut a, RC[7]);
    round(&mut a, RC[8]);
    round(&mut a, RC[9]);
    round(&mut a, RC[10]);
    round(&mut a, RC[11]);
    round(&mut a, RC[12]);
    round(&mut a, RC[13]);
    round(&mut a, RC[14]);
    round(&mut a, RC[15]);
    round(&mut a, RC[16]);
    round(&mut a, RC[17]);
    round(&mut a, RC[18]);
    round(&mut a, RC[19]);
    round(&mut a, RC[20]);
    round(&mut a, RC[21]);
    round(&mut a, RC[22]);
    round(&mut a, RC[23]);
    *state = a;
}

const RATE: usize = 136;
const RATE_LANES: usize = RATE / 8;

#[inline(always)]
fn xor_block(state: &mut [u64; 25], block: &[u8; RATE]) {
    for (lane, chunk) in state[..RATE_LANES].iter_mut().zip(block.as_chunks::<8>().0) {
        *lane ^= u64::from_le_bytes(*chunk);
    }
}

/// Incremental SHAKE256 (rate 136 bytes).
#[derive(Clone)]
pub(crate) struct Shake256 {
    state: [u64; 25],
    buf: [u8; RATE],
    buf_len: usize,
}

impl Shake256 {
    pub(crate) fn new() -> Self {
        Self {
            state: [0; 25],
            buf: [0; RATE],
            buf_len: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        if self.buf_len != 0 {
            let take = core::cmp::min(RATE - self.buf_len, data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < RATE {
                return;
            }
            xor_block(&mut self.state, &self.buf);
            keccak_f1600(&mut self.state);
            // The block has been absorbed; do not keep a plaintext copy
            // (possibly key material) around until finalisation.
            zeroize(&mut self.buf);
            self.buf_len = 0;
        }
        // Whole blocks straight from the input.
        let (blocks, rem) = data.as_chunks::<RATE>();
        for block in blocks {
            xor_block(&mut self.state, block);
            keccak_f1600(&mut self.state);
        }
        self.buf[..rem.len()].copy_from_slice(rem);
        self.buf_len = rem.len();
    }

    /// Pad and squeeze `out.len()` bytes, then wipe the state and buffer in
    /// place. The hasher must not be used again afterwards (other than being
    /// dropped).
    ///
    /// Takes `&mut self` rather than `self` so that the wipe hits the
    /// caller's copy: a by-value receiver may be memcpy'd to a new stack
    /// slot, leaving the absorbed input (e.g. a secret seed) behind in the
    /// original one.
    pub(crate) fn finalize_into(&mut self, out: &mut [u8]) {
        let n = self.buf_len;
        self.buf[n..].fill(0);
        self.buf[n] ^= 0x1f;
        self.buf[RATE - 1] ^= 0x80;
        xor_block(&mut self.state, &self.buf);
        keccak_f1600(&mut self.state);

        let mut chunks = out.chunks_mut(RATE);
        let mut first = true;
        for chunk in &mut chunks {
            if !first {
                keccak_f1600(&mut self.state);
            }
            first = false;
            let (words, tail) = chunk.as_chunks_mut::<8>();
            for (w, lane) in words.iter_mut().zip(self.state.iter()) {
                *w = lane.to_le_bytes();
            }
            if !tail.is_empty() {
                let bytes = self.state[words.len()].to_le_bytes();
                tail.copy_from_slice(&bytes[..tail.len()]);
            }
        }
        self.wipe();
    }

    fn wipe(&mut self) {
        zeroize_u64(&mut self.state);
        zeroize(&mut self.buf);
        self.buf_len = 0;
    }
}

impl Drop for Shake256 {
    fn drop(&mut self) {
        // Already wiped after `finalize_into`; matters for abandoned states.
        self.wipe();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keccak-f[1600] on the all-zero state (Keccak team test vector).
    #[test]
    fn permutation_zero_state() {
        let mut s = [0u64; 25];
        keccak_f1600(&mut s);
        assert_eq!(s[0], 0xF1258F7940E1DDE7);
        assert_eq!(s[1], 0x84D5CCF933C0478A);
    }
}
