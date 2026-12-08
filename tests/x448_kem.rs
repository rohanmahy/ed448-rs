//! DHKEM(X448, HKDF-SHA512) tests (RFC 9180, kem_id 0x0021).

mod common;

use common::*;
use ed448_rs::Error;
use ed448_rs::hazmat;
use ed448_rs::x448_kem::{
    self, ENCAPSULATED_KEY_LENGTH, KEM_ID, MIN_IKM_LENGTH, PUBLIC_KEY_LENGTH, SECRET_KEY_LENGTH,
    SHARED_SECRET_LENGTH,
};
use rand::Rng;
use serde::Deserialize;

type Sk = [u8; SECRET_KEY_LENGTH];
type Pk = [u8; PUBLIC_KEY_LENGTH];
type Enc = [u8; ENCAPSULATED_KEY_LENGTH];
type Ss = [u8; SHARED_SECRET_LENGTH];

fn keygen(ikm: &[u8]) -> (Sk, Pk) {
    let mut sk = [0xa5u8; SECRET_KEY_LENGTH];
    let mut pk = [0xa5u8; PUBLIC_KEY_LENGTH];
    x448_kem::keygen(ikm, &mut sk, &mut pk).expect("keygen");
    (sk, pk)
}

fn encap(pk: &Pk, ikm_e: &[u8]) -> Result<(Ss, Enc), Error> {
    let mut ss = [0xa5u8; SHARED_SECRET_LENGTH];
    let mut enc = [0xa5u8; ENCAPSULATED_KEY_LENGTH];
    x448_kem::encap(pk, ikm_e, &mut ss, &mut enc).map(|()| (ss, enc))
}

fn decap(enc: &Enc, sk: &Sk) -> Result<Ss, Error> {
    let mut ss = [0xa5u8; SHARED_SECRET_LENGTH];
    x448_kem::decap(enc, sk, &mut ss).map(|()| ss)
}

fn public_key(sk: &Sk) -> Pk {
    let mut pk = [0xa5u8; PUBLIC_KEY_LENGTH];
    x448_kem::public_key(sk, &mut pk);
    pk
}

#[test]
fn constants() {
    assert_eq!(KEM_ID, 0x0021);
    assert_eq!(SECRET_KEY_LENGTH, 56);
    assert_eq!(PUBLIC_KEY_LENGTH, 56);
    assert_eq!(ENCAPSULATED_KEY_LENGTH, 56);
    assert_eq!(SHARED_SECRET_LENGTH, 64);
    assert_eq!(MIN_IKM_LENGTH, 56);
}

// ---------------------------------------------------------------------------
// RFC 9180 vectors
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct VecFile {
    vectors: Vec<KemVector>,
}
#[derive(Deserialize)]
#[allow(non_snake_case)]
struct KemVector {
    mode: u8,
    ikmR: String,
    skRm: String,
    pkRm: String,
    ikmE: String,
    skEm: String,
    pkEm: String,
    enc: String,
    shared_secret: String,
}

fn rfc9180() -> Vec<KemVector> {
    let f: VecFile = serde_json::from_str(include_str!("data/rfc9180_dhkem_x448.json")).unwrap();
    f.vectors
}

/// Modes 0 (base) and 1 (psk) use plain `Encap`/`Decap`; modes 2 and 3 use
/// `AuthEncap`, whose shared secret is not reproducible with this API, so for
/// those only key derivation is checked.
fn uses_plain_encap(mode: u8) -> bool {
    matches!(mode, 0 | 1)
}

#[test]
fn rfc9180_derive_key_pair() {
    let v = rfc9180();
    assert_eq!(v.len(), 32);
    for (i, t) in v.iter().enumerate() {
        let (sk_r, pk_r) = keygen(&unhex(&t.ikmR));
        assert_eq!(hex::encode(sk_r), t.skRm, "vector {i}: skRm");
        assert_eq!(hex::encode(pk_r), t.pkRm, "vector {i}: pkRm");
        let (sk_e, pk_e) = keygen(&unhex(&t.ikmE));
        assert_eq!(hex::encode(sk_e), t.skEm, "vector {i}: skEm");
        assert_eq!(hex::encode(pk_e), t.pkEm, "vector {i}: pkEm");
        assert_eq!(
            public_key(&unhex_arr(&t.skRm)),
            pk_r,
            "vector {i}: public_key(skRm)"
        );
        assert_eq!(
            public_key(&unhex_arr(&t.skEm)),
            pk_e,
            "vector {i}: public_key(skEm)"
        );
    }
}

#[test]
fn rfc9180_encap_decap() {
    let v = rfc9180();
    let mut n = 0;
    for (i, t) in v
        .iter()
        .enumerate()
        .filter(|(_, t)| uses_plain_encap(t.mode))
    {
        let pk_r: Pk = unhex_arr(&t.pkRm);
        let sk_r: Sk = unhex_arr(&t.skRm);
        let (ss, enc) = encap(&pk_r, &unhex(&t.ikmE)).expect("encap");
        assert_eq!(hex::encode(enc), t.enc, "vector {i}: enc");
        assert_eq!(
            hex::encode(ss),
            t.shared_secret,
            "vector {i}: encap shared_secret"
        );
        let ss2 = decap(&unhex_arr(&t.enc), &sk_r).expect("decap");
        assert_eq!(
            hex::encode(ss2),
            t.shared_secret,
            "vector {i}: decap shared_secret"
        );
        n += 1;
    }
    assert_eq!(n, 16);
}

// ---------------------------------------------------------------------------
// IKM length
// ---------------------------------------------------------------------------

#[test]
fn ikm_too_short() {
    let mut rng = rng(70);
    let (_, pk) = keygen(&random_bytes(&mut rng, 56));
    for len in [0usize, 1, 32, 55] {
        let ikm = random_bytes(&mut rng, len);
        let mut sk = [0u8; SECRET_KEY_LENGTH];
        let mut pk_out = [0u8; PUBLIC_KEY_LENGTH];
        assert_eq!(
            x448_kem::keygen(&ikm, &mut sk, &mut pk_out),
            Err(Error::IkmTooShort),
            "keygen len {len}"
        );
        assert_eq!(encap(&pk, &ikm), Err(Error::IkmTooShort), "encap len {len}");
    }
}

#[test]
fn ikm_long_is_accepted_and_deterministic() {
    let mut rng = rng(71);
    for len in [56usize, 57, 64, 100, 1000] {
        let ikm = random_bytes(&mut rng, len);
        let a = keygen(&ikm);
        let b = keygen(&ikm);
        assert_eq!(a, b, "len {len}");
        assert_eq!(public_key(&a.0), a.1);
        let (_, pk_r) = keygen(&random_bytes(&mut rng, 56));
        assert_eq!(encap(&pk_r, &ikm), encap(&pk_r, &ikm), "len {len}");
        // The ephemeral key is DeriveKeyPair(ikm_e): enc == pk of keygen(ikm_e).
        assert_eq!(encap(&pk_r, &ikm).unwrap().1, a.1, "len {len}");
    }
}

// ---------------------------------------------------------------------------
// Randomized
// ---------------------------------------------------------------------------

#[test]
fn random_roundtrip() {
    let mut rng = rng(72);
    for i in 0..100 {
        let (len_r, len_e) = (rng.gen_range(56..=128), rng.gen_range(56..=128));
        let ikm_r = random_bytes(&mut rng, len_r);
        let ikm_e = random_bytes(&mut rng, len_e);
        let (sk_r, pk_r) = keygen(&ikm_r);
        assert_eq!(public_key(&sk_r), pk_r, "iteration {i}");
        // pk(sk) is X448(sk, 5).
        let mut raw = [0u8; 56];
        hazmat::x448_base(&sk_r, &mut raw);
        assert_eq!(raw, pk_r, "iteration {i}");
        let (ss, enc) = encap(&pk_r, &ikm_e).unwrap();
        assert_eq!(decap(&enc, &sk_r), Ok(ss), "iteration {i}");
        assert_ne!(ss, [0u8; SHARED_SECRET_LENGTH]);
        // A different recipient key yields a different secret.
        let (sk_other, _) = keygen(&random_bytes(&mut rng, 56));
        assert_ne!(decap(&enc, &sk_other).unwrap(), ss, "iteration {i}");
    }
}

/// Tampering with `enc` gives a different secret, not an error (implicit
/// rejection is the caller's job; X448 has no invalid points besides the
/// zero-output ones).
#[test]
fn tampered_enc_gives_different_secret() {
    let mut rng = rng(73);
    let (sk_r, pk_r) = keygen(&random_bytes(&mut rng, 56));
    let (ss, enc) = encap(&pk_r, &random_bytes(&mut rng, 56)).unwrap();
    for (byte, bit) in [(0usize, 0u8), (0, 7), (27, 3), (28, 0), (55, 0), (55, 6)] {
        let mut bad = enc;
        bad[byte] ^= 1 << bit;
        let r = decap(&bad, &sk_r);
        assert!(r.is_ok(), "byte {byte} bit {bit}: {r:?}");
        assert_ne!(r.unwrap(), ss, "byte {byte} bit {bit}");
    }
    // Flipping the top bit (bit 447) also changes the secret: u is not masked.
    let mut bad = enc;
    bad[55] ^= 0x80;
    assert_ne!(decap(&bad, &sk_r).unwrap(), ss);
}

// ---------------------------------------------------------------------------
// Small-order / zero shared secret
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct WycheFile {
    tests: Vec<WycheTest>,
}
#[derive(Deserialize)]
struct WycheTest {
    #[serde(rename = "tcId")]
    tc_id: u32,
    flags: Vec<String>,
    public: String,
    private: String,
    shared: String,
}

fn u_from_int(v: u64) -> [u8; 56] {
    let mut u = [0u8; 56];
    u[..8].copy_from_slice(&v.to_le_bytes());
    u
}

/// Low-order u values: u = 0 and u = 1 (and their non-canonical encodings
/// u = p and u = p + 1) must give `Err(ZeroSharedSecret)` from both decap
/// (as `enc`) and encap (as `pkR`).
#[test]
fn low_order_u_values_rejected() {
    let mut p = [0xffu8; 56];
    p[28] = 0xfe;
    let p_plus_1: [u8; 56] = add_le(&p, &u_from_int(1)).try_into().unwrap();
    let mut rng = rng(74);
    for (what, u) in [
        ("u = 0", u_from_int(0)),
        ("u = 1", u_from_int(1)),
        ("u = p", p),
        ("u = p + 1", p_plus_1),
    ] {
        for _ in 0..4 {
            let (sk, _) = keygen(&random_bytes(&mut rng, 56));
            assert_eq!(decap(&u, &sk), Err(Error::ZeroSharedSecret), "decap {what}");
            assert_eq!(
                encap(&u, &random_bytes(&mut rng, 56)),
                Err(Error::ZeroSharedSecret),
                "encap {what}"
            );
        }
    }
}

/// Every Wycheproof x448 vector with an all-zero shared secret.
#[test]
fn wycheproof_zero_shared_secret_rejected() {
    let w: WycheFile = serde_json::from_str(include_str!("data/wycheproof_x448.json")).unwrap();
    let zero: Vec<_> = w
        .tests
        .iter()
        .filter(|t| t.public.len() == 112 && t.shared == "00".repeat(56))
        .collect();
    assert_eq!(zero.len(), 11);
    let mut rng = rng(75);
    for t in zero {
        assert!(
            t.flags.iter().any(|f| f == "ZeroSharedSecret"),
            "tcId {}",
            t.tc_id
        );
        let public: [u8; 56] = unhex_arr(&t.public);
        assert_eq!(
            decap(&public, &unhex_arr(&t.private)),
            Err(Error::ZeroSharedSecret),
            "tcId {} decap",
            t.tc_id
        );
        // Small-order points give zero for every (clamped) scalar.
        assert_eq!(
            encap(&public, &random_bytes(&mut rng, 56)),
            Err(Error::ZeroSharedSecret),
            "tcId {} encap",
            t.tc_id
        );
    }
}

/// Wycheproof vectors with a non-zero shared secret (including twist points
/// and non-canonical u) must decapsulate without error.
#[test]
fn wycheproof_nonzero_shared_secret_accepted() {
    let w: WycheFile = serde_json::from_str(include_str!("data/wycheproof_x448.json")).unwrap();
    let mut n = 0;
    for t in w
        .tests
        .iter()
        .filter(|t| t.public.len() == 112 && t.shared != "00".repeat(56))
    {
        let r = decap(&unhex_arr(&t.public), &unhex_arr(&t.private));
        assert!(r.is_ok(), "tcId {}: {r:?}", t.tc_id);
        n += 1;
    }
    assert_eq!(n, 487);
}
