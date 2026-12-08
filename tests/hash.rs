//! Differential and known-answer tests for the hash primitives in `hazmat`:
//! SHAKE256 (vs `sha3`), SHA-512 (vs `sha2`), HMAC-SHA-512 (vs `hmac`) and
//! HKDF-SHA-512 (vs `hkdf`).

mod common;

use common::*;
use ed448_rs::hazmat;
use hmac::{Hmac, Mac};
use rand::Rng;
use serde::Deserialize;
use sha2::{Digest, Sha512};
use sha3::Shake256;
use sha3::digest::{ExtendableOutput, Update, XofReader};

// ---------------------------------------------------------------------------
// Reference implementations
// ---------------------------------------------------------------------------

fn ref_shake256(data: &[u8], out_len: usize) -> Vec<u8> {
    let mut h = Shake256::default();
    Update::update(&mut h, data);
    let mut out = vec![0u8; out_len];
    h.finalize_xof().read(&mut out);
    out
}

fn ref_sha512(data: &[u8]) -> [u8; 64] {
    Sha512::digest(data).into()
}

fn ref_hmac_sha512(key: &[u8], data: &[u8]) -> [u8; 64] {
    let mut m = Hmac::<Sha512>::new_from_slice(key).unwrap();
    Mac::update(&mut m, data);
    m.finalize().into_bytes().into()
}

fn ref_hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 64] {
    let (prk, _) = hkdf::Hkdf::<Sha512>::extract(Some(salt), ikm);
    prk.into()
}

fn ref_hkdf_expand(prk: &[u8; 64], info: &[u8], len: usize) -> Vec<u8> {
    let hk = hkdf::Hkdf::<Sha512>::from_prk(prk).unwrap();
    let mut okm = vec![0u8; len];
    hk.expand(info, &mut okm).unwrap();
    okm
}

fn shake(inputs: &[&[u8]], out_len: usize) -> Vec<u8> {
    // Pre-fill with a pattern so that unwritten bytes are detected.
    let mut out = vec![0xa5u8; out_len];
    hazmat::shake256(inputs, &mut out);
    out
}

fn sha512(inputs: &[&[u8]]) -> [u8; 64] {
    let mut out = [0xa5u8; 64];
    hazmat::sha512(inputs, &mut out);
    out
}

fn hmac512(key: &[u8], inputs: &[&[u8]]) -> [u8; 64] {
    let mut out = [0xa5u8; 64];
    hazmat::hmac_sha512(key, inputs, &mut out);
    out
}

// ---------------------------------------------------------------------------
// SHAKE256
// ---------------------------------------------------------------------------

/// Every input length 0..=600 (crosses the 136-byte rate several times), with
/// output length equal to the input length and also a fixed 114 bytes.
#[test]
fn shake256_all_input_lengths() {
    let mut rng = rng(1);
    for len in 0..=600 {
        let data = random_bytes(&mut rng, len);
        assert_eq!(shake(&[&data], len), ref_shake256(&data, len), "len {len}");
        assert_eq!(
            shake(&[&data], 114),
            ref_shake256(&data, 114),
            "len {len} / 114"
        );
        assert_eq!(
            shake(&[&data], 64),
            ref_shake256(&data, 64),
            "len {len} / 64"
        );
    }
}

/// Every output length 0..=600 (squeezing across several rate blocks), for
/// a few input lengths around the rate boundary.
#[test]
fn shake256_all_output_lengths() {
    let mut rng = rng(2);
    for in_len in [0usize, 1, 135, 136, 137, 271, 272, 273] {
        let data = random_bytes(&mut rng, in_len);
        let full = ref_shake256(&data, 600);
        for out_len in 0..=600 {
            assert_eq!(
                shake(&[&data], out_len),
                &full[..out_len],
                "in {in_len} out {out_len}"
            );
        }
    }
}

/// Multi-part inputs split at random points must hash identically to the
/// concatenation.
#[test]
fn shake256_multipart() {
    let mut rng = rng(3);
    for len in 0..=600 {
        let data = random_bytes(&mut rng, len);
        let expected = ref_shake256(&data, 114);
        for _ in 0..4 {
            let parts = random_split(&mut rng, &data, 6);
            assert_eq!(
                shake(&parts, 114),
                expected,
                "len {len}, parts {:?}",
                parts.iter().map(|p| p.len()).collect::<Vec<_>>()
            );
        }
    }
    // Degenerate: no inputs at all, and many empty inputs.
    assert_eq!(shake(&[], 64), ref_shake256(&[], 64));
    assert_eq!(shake(&[&[], &[], &[]], 64), ref_shake256(&[], 64));
    // One byte per part across a rate boundary.
    let data = random_bytes(&mut rng, 300);
    let parts: Vec<&[u8]> = data.chunks(1).collect();
    assert_eq!(shake(&parts, 200), ref_shake256(&data, 200));
    // Parts that exactly fill the rate.
    let parts: Vec<&[u8]> = data.chunks(136).collect();
    assert_eq!(shake(&parts, 200), ref_shake256(&data, 200));
}

/// Large single input and large output.
#[test]
fn shake256_large() {
    let mut rng = rng(4);
    let data = random_bytes(&mut rng, 100_000);
    assert_eq!(shake(&[&data], 10_000), ref_shake256(&data, 10_000));
}

// ---------------------------------------------------------------------------
// SHA-512
// ---------------------------------------------------------------------------

#[test]
fn sha512_all_input_lengths() {
    let mut rng = rng(10);
    for len in 0..=600 {
        let data = random_bytes(&mut rng, len);
        assert_eq!(sha512(&[&data]), ref_sha512(&data), "len {len}");
    }
}

#[test]
fn sha512_multipart() {
    let mut rng = rng(11);
    for len in 0..=600 {
        let data = random_bytes(&mut rng, len);
        let expected = ref_sha512(&data);
        for _ in 0..4 {
            let parts = random_split(&mut rng, &data, 6);
            assert_eq!(sha512(&parts), expected, "len {len}");
        }
    }
    assert_eq!(sha512(&[]), ref_sha512(&[]));
    assert_eq!(sha512(&[&[], &[]]), ref_sha512(&[]));
    let data = random_bytes(&mut rng, 300);
    let parts: Vec<&[u8]> = data.chunks(1).collect();
    assert_eq!(sha512(&parts), ref_sha512(&data));
    let parts: Vec<&[u8]> = data.chunks(128).collect();
    assert_eq!(sha512(&parts), ref_sha512(&data));
    // Padding edge cases: lengths where the length field does / does not fit.
    for len in [111usize, 112, 113, 127, 128, 129, 239, 240, 241, 255, 256] {
        let d = random_bytes(&mut rng, len);
        let (a, b) = d.split_at(len / 3);
        assert_eq!(sha512(&[a, b]), ref_sha512(&d), "len {len}");
    }
}

#[derive(Deserialize)]
struct KatFile {
    sha512: Vec<ShaKat>,
    hmac_sha512: Vec<HmacKat>,
}
#[derive(Deserialize)]
struct ShaKat {
    name: String,
    msg: String,
    repeat: usize,
    digest: String,
}
#[derive(Deserialize)]
struct HmacKat {
    case: u32,
    key: String,
    data: String,
    hmac_sha512: String,
    truncated: bool,
}

fn kats() -> KatFile {
    serde_json::from_str(include_str!("data/sha512_kat.json")).unwrap()
}

/// RFC 6234 §8.5 SHA-512 tests 1-4 (including one million 'a's, which is
/// fed both as a single input and as one million single-byte parts).
#[test]
fn sha512_rfc6234_kat() {
    let k = kats();
    assert_eq!(k.sha512.len(), 4);
    for t in &k.sha512 {
        let unit = unhex(&t.msg);
        let expected = unhex(&t.digest);
        let parts: Vec<&[u8]> = vec![&unit[..]; t.repeat];
        assert_eq!(
            sha512(&parts).as_slice(),
            expected.as_slice(),
            "{} (multipart)",
            t.name
        );
        let whole = unit.repeat(t.repeat);
        assert_eq!(
            sha512(&[&whole]).as_slice(),
            expected.as_slice(),
            "{} (single)",
            t.name
        );
    }
}

// ---------------------------------------------------------------------------
// HMAC-SHA-512
// ---------------------------------------------------------------------------

/// RFC 4231 §4 HMAC-SHA-512 test cases 1-7 (case 5 is truncated to 128 bits).
#[test]
fn hmac_sha512_rfc4231_kat() {
    let k = kats();
    assert_eq!(k.hmac_sha512.len(), 7);
    for t in &k.hmac_sha512 {
        let key = unhex(&t.key);
        let data = unhex(&t.data);
        let expected = unhex(&t.hmac_sha512);
        let out = hmac512(&key, &[&data]);
        if t.truncated {
            assert_eq!(
                &out[..expected.len()],
                expected.as_slice(),
                "case {}",
                t.case
            );
        } else {
            assert_eq!(out.as_slice(), expected.as_slice(), "case {}", t.case);
        }
    }
}

/// Key lengths 0..=300 (crossing the 128-byte block, so long keys get hashed)
/// with random message lengths and random splits.
#[test]
fn hmac_sha512_differential() {
    let mut rng = rng(20);
    for key_len in 0..=300 {
        let key = random_bytes(&mut rng, key_len);
        let msg_len = rng.gen_range(0..=600);
        let msg = random_bytes(&mut rng, msg_len);
        let expected = ref_hmac_sha512(&key, &msg);
        assert_eq!(
            hmac512(&key, &[&msg]),
            expected,
            "key {key_len} msg {msg_len}"
        );
        let parts = random_split(&mut rng, &msg, 5);
        assert_eq!(
            hmac512(&key, &parts),
            expected,
            "key {key_len} msg {msg_len} split"
        );
    }
    for msg_len in 0..=600 {
        let key = random_bytes(&mut rng, 64);
        let msg = random_bytes(&mut rng, msg_len);
        assert_eq!(
            hmac512(&key, &[&msg]),
            ref_hmac_sha512(&key, &msg),
            "msg {msg_len}"
        );
    }
    assert_eq!(hmac512(&[], &[]), ref_hmac_sha512(&[], &[]));
}

// ---------------------------------------------------------------------------
// HKDF-SHA-512
// ---------------------------------------------------------------------------

#[test]
fn hkdf_sha512_extract_differential() {
    let mut rng = rng(30);
    for salt_len in [0usize, 1, 32, 64, 127, 128, 129, 200] {
        for ikm_len in [0usize, 1, 32, 56, 64, 128, 129, 300] {
            let salt = random_bytes(&mut rng, salt_len);
            let ikm = random_bytes(&mut rng, ikm_len);
            let mut prk = [0xa5u8; 64];
            hazmat::hkdf_sha512_extract(&salt, &ikm, &mut prk);
            assert_eq!(
                prk,
                ref_hkdf_extract(&salt, &ikm),
                "salt {salt_len} ikm {ikm_len}"
            );
        }
    }
    // An empty salt is equivalent to 64 zero bytes (RFC 5869 §2.2).
    let ikm = random_bytes(&mut rng, 56);
    let mut a = [0u8; 64];
    let mut b = [0u8; 64];
    hazmat::hkdf_sha512_extract(&[], &ikm, &mut a);
    hazmat::hkdf_sha512_extract(&[0u8; 64], &ikm, &mut b);
    assert_eq!(a, b);
}

#[test]
fn hkdf_sha512_expand_differential() {
    let mut rng = rng(31);
    let prk: [u8; 64] = random_arr(&mut rng);
    for info_len in [0usize, 1, 17, 63, 64, 65, 127, 128, 200] {
        let info = random_bytes(&mut rng, info_len);
        let full = ref_hkdf_expand(&prk, &info, 255 * 64);
        // Every length up to a few blocks, then a stride up to the maximum.
        let lens = (0..=300)
            .chain((301..=255 * 64).step_by(97))
            .chain([255 * 64 - 1, 255 * 64]);
        for len in lens {
            let mut okm = vec![0xa5u8; len];
            hazmat::hkdf_sha512_expand(&prk, &info, &mut okm);
            assert_eq!(okm, &full[..len], "info {info_len} len {len}");
        }
    }
}

#[test]
#[should_panic]
fn hkdf_sha512_expand_too_long_panics() {
    let prk = [7u8; 64];
    let mut okm = vec![0u8; 255 * 64 + 1];
    hazmat::hkdf_sha512_expand(&prk, b"info", &mut okm);
}
