//! Self-contained hash primitives: Keccak-f[1600]/SHAKE256, SHA-512,
//! HMAC-SHA-512 and HKDF-SHA-512. Internal interface (do not change the
//! signatures without updating all callers).
#![allow(dead_code)]

mod keccak;
mod sha512;

#[allow(unused_imports)] // Used by the curve code and `hazmat`.
pub(crate) use keccak::Shake256;
#[allow(unused_imports)]
pub(crate) use sha512::Sha512;

use core::sync::atomic::{Ordering, compiler_fence};

/// Overwrite `buf` with zeros in a way the optimizer may not elide.
#[inline(never)]
pub(crate) fn zeroize(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusive reference.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Overwrite `buf` with zeros in a way the optimizer may not elide.
#[inline(never)]
pub(crate) fn zeroize_u64(buf: &mut [u64]) {
    for w in buf.iter_mut() {
        // SAFETY: `w` is a valid, aligned, exclusive reference.
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// HMAC-SHA-512 keyed state: inner and outer hashes with the key pads
/// already absorbed. Wiped on drop.
#[derive(Clone)]
struct HmacKey {
    inner: Sha512,
    outer: Sha512,
}

impl HmacKey {
    fn new(key: &[u8]) -> Self {
        let mut k = [0u8; sha512::BLOCK];
        if key.len() > sha512::BLOCK {
            let mut h = Sha512::new();
            h.update(key);
            let mut d = [0u8; 64];
            h.finalize_into(&mut d);
            k[..64].copy_from_slice(&d);
            zeroize(&mut d);
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        for b in k.iter_mut() {
            *b ^= 0x36;
        }
        let mut inner = Sha512::new();
        inner.update(&k);
        for b in k.iter_mut() {
            *b ^= 0x36 ^ 0x5c;
        }
        let mut outer = Sha512::new();
        outer.update(&k);
        zeroize(&mut k);
        Self { inner, outer }
    }

    fn finish(&mut self, out: &mut [u8; 64]) {
        let mut ih = [0u8; 64];
        self.inner.finalize_into(&mut ih);
        self.outer.update(&ih);
        self.outer.finalize_into(out);
        zeroize(&mut ih);
    }
}

// `Sha512`'s own `Drop` wipes both halves; nothing else to do here.

/// HMAC-SHA-512 over the concatenation of `inputs`.
pub(crate) fn hmac_sha512(key: &[u8], inputs: &[&[u8]], out: &mut [u8; 64]) {
    let mut st = HmacKey::new(key);
    for p in inputs {
        st.inner.update(p);
    }
    st.finish(out);
}

/// HKDF-SHA-512 Extract over the concatenation of `ikm_parts` (RFC 5869).
pub(crate) fn hkdf_extract(salt: &[u8], ikm_parts: &[&[u8]], prk_out: &mut [u8; 64]) {
    // An empty salt is equivalent to HashLen zero bytes, since HMAC zero-pads
    // the key to the block size anyway.
    hmac_sha512(salt, ikm_parts, prk_out);
}

/// HKDF-SHA-512 Expand with `info` = concatenation of `info_parts`.
/// Panics if `okm_out.len() > 255 * 64`.
pub(crate) fn hkdf_expand(prk: &[u8; 64], info_parts: &[&[u8]], okm_out: &mut [u8]) {
    assert!(okm_out.len() <= 255 * 64, "HKDF-SHA-512 output too long");
    let key = HmacKey::new(prk);
    let mut t = [0u8; 64];
    let mut t_len = 0usize;
    for (i, chunk) in okm_out.chunks_mut(64).enumerate() {
        let counter = [(i + 1) as u8];
        let mut st = key.clone();
        st.inner.update(&t[..t_len]);
        for p in info_parts {
            st.inner.update(p);
        }
        st.inner.update(&counter);
        st.finish(&mut t);
        t_len = 64;
        chunk.copy_from_slice(&t[..chunk.len()]);
    }
    zeroize(&mut t);
}
