//! Shared helpers for the integration tests.
//!
//! Test vector files under `tests/data/` were extracted programmatically from
//! the authoritative sources named in each file's `source` field (RFC text,
//! the RFC 9180 test-vectors.json, and C2SP Wycheproof), and cross-checked
//! against an independent reference implementation before being committed.

#![allow(dead_code)]

use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};

/// Decode a hex string into a `Vec<u8>`, panicking with context on error.
pub fn unhex(s: &str) -> Vec<u8> {
    hex::decode(s).unwrap_or_else(|e| panic!("bad hex {s:?}: {e}"))
}

/// Decode a hex string into a fixed-size array, panicking on length mismatch.
pub fn unhex_arr<const N: usize>(s: &str) -> [u8; N] {
    let v = unhex(s);
    v.as_slice()
        .try_into()
        .unwrap_or_else(|_| panic!("expected {N} bytes, got {} for {s:?}", v.len()))
}

/// Deterministic RNG so failures are reproducible.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

pub fn random_bytes(rng: &mut StdRng, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    rng.fill_bytes(&mut v);
    v
}

pub fn random_arr<const N: usize>(rng: &mut StdRng) -> [u8; N] {
    let mut a = [0u8; N];
    rng.fill_bytes(&mut a);
    a
}

/// Split `data` into up to `max_parts` contiguous slices at random points.
/// Empty parts are allowed (and deliberately produced) to exercise edge cases.
pub fn random_split<'a>(rng: &mut StdRng, data: &'a [u8], max_parts: usize) -> Vec<&'a [u8]> {
    use rand::Rng;
    let parts = rng.gen_range(1..=max_parts.max(1));
    let mut cuts: Vec<usize> = (0..parts - 1)
        .map(|_| rng.gen_range(0..=data.len()))
        .collect();
    cuts.sort_unstable();
    let mut out = Vec::with_capacity(parts);
    let mut prev = 0;
    for c in cuts {
        out.push(&data[prev..c]);
        prev = c;
    }
    out.push(&data[prev..]);
    out
}

/// Little-endian addition of two equal-length byte strings (wrapping).
pub fn add_le(a: &[u8], b: &[u8]) -> Vec<u8> {
    assert_eq!(a.len(), b.len());
    let mut out = vec![0u8; a.len()];
    let mut carry = 0u16;
    for i in 0..a.len() {
        let s = a[i] as u16 + b[i] as u16 + carry;
        out[i] = s as u8;
        carry = s >> 8;
    }
    out
}
