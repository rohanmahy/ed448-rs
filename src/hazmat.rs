//! Low-level primitives, exposed only with the `hazmat` feature for testing
//! and interop. Not part of the stable API; misuse is easy.

/// Raw RFC 7748 X448 function: `out = X448(scalar, u)`. The scalar is clamped
/// internally; the high bit of `u` is NOT masked (448-bit u), non-canonical
/// u values are reduced mod p. No all-zero output check.
pub fn x448(scalar: &[u8; 56], u: &[u8; 56], out: &mut [u8; 56]) {
    *out = crate::montgomery::x448(scalar, u);
}

/// Raw X448 with the base point u = 5.
pub fn x448_base(scalar: &[u8; 56], out: &mut [u8; 56]) {
    *out = crate::montgomery::x448_base(scalar);
}

/// SHAKE256 over the concatenation of `inputs`, squeezing `out.len()` bytes.
pub fn shake256(inputs: &[&[u8]], out: &mut [u8]) {
    let mut h = crate::hash::Shake256::new();
    for p in inputs {
        h.update(p);
    }
    h.finalize_into(out);
}

/// SHA-512 over the concatenation of `inputs`.
pub fn sha512(inputs: &[&[u8]], out: &mut [u8; 64]) {
    let mut h = crate::hash::Sha512::new();
    for p in inputs {
        h.update(p);
    }
    h.finalize_into(out);
}

/// HMAC-SHA-512 over the concatenation of `inputs`.
pub fn hmac_sha512(key: &[u8], inputs: &[&[u8]], out: &mut [u8; 64]) {
    crate::hash::hmac_sha512(key, inputs, out);
}

/// HKDF-SHA-512 Extract (RFC 5869).
pub fn hkdf_sha512_extract(salt: &[u8], ikm: &[u8], prk_out: &mut [u8; 64]) {
    crate::hash::hkdf_extract(salt, &[ikm], prk_out);
}

/// HKDF-SHA-512 Expand (RFC 5869). `okm_out.len()` must be <= 255 * 64;
/// panics otherwise.
pub fn hkdf_sha512_expand(prk: &[u8; 64], info: &[u8], okm_out: &mut [u8]) {
    crate::hash::hkdf_expand(prk, &[info], okm_out);
}
