//! DHKEM(X448, HKDF-SHA512) from RFC 9180 §4.1 (KEM ID 0x0021).
//!
//! X448 (RFC 7748) is only exposed through this KEM (raw X448 is available
//! under the `hazmat` feature for testing). Randomness is supplied by the
//! caller as input keying material (IKM) of at least 56 bytes, which is fed
//! through `DeriveKeyPair` exactly as in RFC 9180.
//!
//! The 56-byte minimum IKM length ([`MIN_IKM_LENGTH`] = Nsk) is a deliberate
//! policy of this crate and is stricter than RFC 9180, which states its
//! requirement in terms of the IKM's *entropy* (at least Nsk bytes) and does
//! not mandate rejecting shorter inputs. Rejecting them makes it harder to
//! pass under-sized randomness by mistake.
//!
//! # Randomness requirements
//!
//! The `ikm_e` passed to [`encap`] MUST be fresh, uniformly random bytes from
//! a cryptographically secure RNG for every call. `DeriveKeyPair` is
//! deterministic: reusing `ikm_e` reuses the ephemeral key pair, so the same
//! `enc` and, for the same recipient, the same shared secret are produced
//! again.

use crate::Error;
use crate::ct::{bytes_are_zero, zeroize};
use crate::hash::{hkdf_expand, hkdf_extract};
use crate::montgomery::{x448, x448_base};

/// RFC 9180 KEM identifier for DHKEM(X448, HKDF-SHA512).
pub const KEM_ID: u16 = 0x0021;
/// Nsk: length of a secret key in bytes.
pub const SECRET_KEY_LENGTH: usize = 56;
/// Npk: length of a public key in bytes.
pub const PUBLIC_KEY_LENGTH: usize = 56;
/// Nenc: length of an encapsulated key in bytes.
pub const ENCAPSULATED_KEY_LENGTH: usize = 56;
/// Nsecret: length of the shared secret in bytes.
pub const SHARED_SECRET_LENGTH: usize = 64;
/// Minimum accepted IKM length (= Nsk).
pub const MIN_IKM_LENGTH: usize = 56;

/// suite_id = "KEM" || I2OSP(kem_id, 2).
const SUITE_ID: [u8; 5] = [b'K', b'E', b'M', (KEM_ID >> 8) as u8, KEM_ID as u8];

/// LabeledExtract(salt = "", label, ikm).
fn labeled_extract(label: &[u8], ikm: &[u8], prk: &mut [u8; 64]) {
    hkdf_extract(&[], &[b"HPKE-v1", &SUITE_ID, label, ikm], prk);
}

/// LabeledExpand(prk, label, info, out.len()), with `info` given as the
/// concatenation of exactly two parts (either may be empty).
fn labeled_expand(prk: &[u8; 64], label: &[u8], info: [&[u8]; 2], out: &mut [u8]) {
    let len = (out.len() as u16).to_be_bytes();
    let parts: [&[u8]; 6] = [&len, b"HPKE-v1", &SUITE_ID, label, info[0], info[1]];
    hkdf_expand(prk, &parts, out);
}

/// DeriveKeyPair: sk = LabeledExpand(LabeledExtract("", "dkp_prk", ikm), "sk", "", 56).
fn derive_key_pair(ikm: &[u8], sk: &mut [u8; SECRET_KEY_LENGTH]) -> Result<(), Error> {
    if ikm.len() < MIN_IKM_LENGTH {
        return Err(Error::IkmTooShort);
    }
    let mut prk = [0u8; 64];
    labeled_extract(b"dkp_prk", ikm, &mut prk);
    labeled_expand(&prk, b"sk", [&[], &[]], sk);
    zeroize(&mut prk);
    Ok(())
}

/// DH + ExtractAndExpand. Fails (without writing `ss`) if the DH output is
/// all zero; the check is constant time.
fn dh_and_kdf(
    sk: &[u8; SECRET_KEY_LENGTH],
    pk: &[u8; PUBLIC_KEY_LENGTH],
    enc: &[u8; ENCAPSULATED_KEY_LENGTH],
    pk_r: &[u8; PUBLIC_KEY_LENGTH],
    ss: &mut [u8; SHARED_SECRET_LENGTH],
) -> Result<(), Error> {
    let mut dh = x448(sk, pk);
    if bytes_are_zero(&dh).to_bool() {
        zeroize(&mut dh);
        return Err(Error::ZeroSharedSecret);
    }
    let mut prk = [0u8; 64];
    labeled_extract(b"eae_prk", &dh, &mut prk);
    zeroize(&mut dh);
    labeled_expand(&prk, b"shared_secret", [enc, pk_r], ss);
    zeroize(&mut prk);
    Ok(())
}

/// `DeriveKeyPair(ikm)`: deterministically derive a key pair from `ikm`.
/// Returns [`Error::IkmTooShort`] if `ikm.len() < 56`.
pub fn keygen(
    ikm: &[u8],
    sk_out: &mut [u8; SECRET_KEY_LENGTH],
    pk_out: &mut [u8; PUBLIC_KEY_LENGTH],
) -> Result<(), Error> {
    derive_key_pair(ikm, sk_out)?;
    *pk_out = x448_base(sk_out);
    Ok(())
}

/// Compute the public key for a secret key (`pk(sk)`).
pub fn public_key(sk: &[u8; SECRET_KEY_LENGTH], pk_out: &mut [u8; PUBLIC_KEY_LENGTH]) {
    *pk_out = x448_base(sk);
}

/// `Encap(pkR)` with the ephemeral key pair derived from `ikm_e` via
/// `DeriveKeyPair`. Writes the shared secret and encapsulated key.
///
/// `ikm_e` MUST be fresh uniform randomness (at least 56 bytes from a CSPRNG)
/// for every call. Reusing it reuses the ephemeral key, which yields the
/// same `enc` and the same shared secret for the same recipient.
/// Returns [`Error::IkmTooShort`] if `ikm_e.len() < 56` (a policy stricter
/// than RFC 9180; see the module documentation).
pub fn encap(
    pk_r: &[u8; PUBLIC_KEY_LENGTH],
    ikm_e: &[u8],
    shared_secret_out: &mut [u8; SHARED_SECRET_LENGTH],
    enc_out: &mut [u8; ENCAPSULATED_KEY_LENGTH],
) -> Result<(), Error> {
    let mut sk_e = [0u8; SECRET_KEY_LENGTH];
    derive_key_pair(ikm_e, &mut sk_e)?;
    let enc = x448_base(&sk_e);
    let r = dh_and_kdf(&sk_e, pk_r, &enc, pk_r, shared_secret_out);
    zeroize(&mut sk_e);
    r?;
    *enc_out = enc;
    Ok(())
}

/// `Decap(enc, skR)`.
pub fn decap(
    enc: &[u8; ENCAPSULATED_KEY_LENGTH],
    sk_r: &[u8; SECRET_KEY_LENGTH],
    shared_secret_out: &mut [u8; SHARED_SECRET_LENGTH],
) -> Result<(), Error> {
    let pk_r = x448_base(sk_r);
    dh_and_kdf(sk_r, enc, enc, &pk_r, shared_secret_out)
}
