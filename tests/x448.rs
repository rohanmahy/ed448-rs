//! Raw X448 (RFC 7748) tests through `hazmat::x448` / `hazmat::x448_base`.

mod common;

use common::*;
use ed448_rs::hazmat;
use serde::Deserialize;

fn x448(k: &[u8; 56], u: &[u8; 56]) -> [u8; 56] {
    let mut out = [0xa5u8; 56];
    hazmat::x448(k, u, &mut out);
    out
}

fn x448_base(k: &[u8; 56]) -> [u8; 56] {
    let mut out = [0xa5u8; 56];
    hazmat::x448_base(k, &mut out);
    out
}

fn u_from_int(v: u64) -> [u8; 56] {
    let mut u = [0u8; 56];
    u[..8].copy_from_slice(&v.to_le_bytes());
    u
}

// ---------------------------------------------------------------------------
// RFC 7748
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Rfc7748 {
    single: Vec<Single>,
    iterated: Iterated,
    dh: Dh,
}
#[derive(Deserialize)]
struct Single {
    scalar: String,
    u: String,
    out: String,
}
#[derive(Deserialize)]
struct Iterated {
    #[serde(rename = "1")]
    one: String,
    #[serde(rename = "1000")]
    thousand: String,
    #[serde(rename = "1000000")]
    million: String,
}
#[derive(Deserialize)]
struct Dh {
    alice_private: String,
    alice_public: String,
    bob_private: String,
    bob_public: String,
    shared: String,
}

fn rfc7748() -> Rfc7748 {
    serde_json::from_str(include_str!("data/rfc7748_x448.json")).unwrap()
}

/// RFC 7748 §5.2: the two single X448 test vectors.
#[test]
fn rfc7748_single_vectors() {
    let r = rfc7748();
    assert_eq!(r.single.len(), 2);
    for (i, v) in r.single.iter().enumerate() {
        let out = x448(&unhex_arr(&v.scalar), &unhex_arr(&v.u));
        assert_eq!(hex::encode(out), v.out, "vector {i}");
    }
}

/// RFC 7748 §5.2 iteration: k = u = 5; then repeatedly (k, u) = (X448(k, u), k).
fn iterate(n: u32) -> [u8; 56] {
    let mut k = u_from_int(5);
    let mut u = u_from_int(5);
    for _ in 0..n {
        let next = x448(&k, &u);
        u = k;
        k = next;
    }
    k
}

#[test]
fn rfc7748_iterated_1() {
    assert_eq!(hex::encode(iterate(1)), rfc7748().iterated.one);
}

#[test]
fn rfc7748_iterated_1000() {
    assert_eq!(hex::encode(iterate(1000)), rfc7748().iterated.thousand);
}

#[test]
#[ignore = "slow: 1,000,000 X448 evaluations; run with --ignored"]
fn rfc7748_iterated_1000000() {
    assert_eq!(hex::encode(iterate(1_000_000)), rfc7748().iterated.million);
}

/// RFC 7748 §6.2 Diffie-Hellman example.
#[test]
fn rfc7748_dh() {
    let r = rfc7748().dh;
    let a: [u8; 56] = unhex_arr(&r.alice_private);
    let b: [u8; 56] = unhex_arr(&r.bob_private);
    let a_pub = x448_base(&a);
    let b_pub = x448_base(&b);
    assert_eq!(hex::encode(a_pub), r.alice_public);
    assert_eq!(hex::encode(b_pub), r.bob_public);
    assert_eq!(hex::encode(x448(&a, &b_pub)), r.shared);
    assert_eq!(hex::encode(x448(&b, &a_pub)), r.shared);
}

// ---------------------------------------------------------------------------
// Wycheproof
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct WycheFile {
    #[serde(rename = "numberOfTests")]
    number_of_tests: usize,
    tests: Vec<WycheTest>,
}
#[derive(Deserialize)]
struct WycheTest {
    #[serde(rename = "tcId")]
    tc_id: u32,
    comment: String,
    flags: Vec<String>,
    public: String,
    private: String,
    shared: String,
    result: String,
}

fn wycheproof() -> WycheFile {
    serde_json::from_str(include_str!("data/wycheproof_x448.json")).unwrap()
}

/// Every Wycheproof x448 vector whose public key is 56 bytes must produce
/// exactly `shared` (valid and acceptable alike: raw X448 has no zero check,
/// reduces non-canonical u mod p and does not reject twist points).
///
/// The only vectors not run are the 57-byte "PublicKeyTooLong" ones, which
/// cannot be expressed with the `&[u8; 56]` API; they must all be `invalid`.
#[test]
fn wycheproof_x448() {
    let w = wycheproof();
    assert_eq!(w.tests.len(), w.number_of_tests);
    let (mut ran, mut skipped) = (0, 0);
    for t in &w.tests {
        let public = unhex(&t.public);
        if public.len() != 56 {
            assert_eq!(t.result, "invalid", "tcId {}", t.tc_id);
            assert!(
                t.flags.iter().any(|f| f == "PublicKeyTooLong"),
                "tcId {}",
                t.tc_id
            );
            skipped += 1;
            continue;
        }
        assert!(
            t.result == "valid" || t.result == "acceptable",
            "tcId {}",
            t.tc_id
        );
        let out = x448(&unhex_arr(&t.private), &public.try_into().unwrap());
        assert_eq!(
            hex::encode(out),
            t.shared,
            "tcId {} ({}) {:?}",
            t.tc_id,
            t.comment,
            t.flags
        );
        ran += 1;
    }
    assert_eq!(ran, 498);
    assert_eq!(skipped, 12);
}

/// The Wycheproof all-zero shared secret cases must give all-zero output
/// from raw X448 (no check at this layer; the KEM rejects them).
#[test]
fn wycheproof_zero_shared_secret_is_zero() {
    let w = wycheproof();
    let zero: Vec<_> = w
        .tests
        .iter()
        .filter(|t| t.flags.iter().any(|f| f == "ZeroSharedSecret"))
        .collect();
    assert_eq!(zero.len(), 11);
    for t in zero {
        let out = x448(&unhex_arr(&t.private), &unhex_arr(&t.public));
        assert_eq!(out, [0u8; 56], "tcId {}", t.tc_id);
    }
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

#[test]
fn base_matches_generic_with_u5() {
    let mut rng = rng(40);
    let five = u_from_int(5);
    for _ in 0..32 {
        let k: [u8; 56] = random_arr(&mut rng);
        assert_eq!(x448_base(&k), x448(&k, &five));
    }
}

/// x448(a, x448_base(b)) == x448(b, x448_base(a)).
#[test]
fn random_commutativity() {
    let mut rng = rng(41);
    for _ in 0..64 {
        let a: [u8; 56] = random_arr(&mut rng);
        let b: [u8; 56] = random_arr(&mut rng);
        let ab = x448(&a, &x448_base(&b));
        let ba = x448(&b, &x448_base(&a));
        assert_eq!(ab, ba);
        assert_ne!(ab, [0u8; 56]);
    }
}

/// Clamping is internal: the two low bits and the top bit of the scalar are
/// ignored, and bit 447 is forced to 1.
#[test]
fn scalar_is_clamped() {
    let mut rng = rng(42);
    let u = x448_base(&random_arr(&mut rng));
    for _ in 0..16 {
        let k: [u8; 56] = random_arr(&mut rng);
        let mut clamped = k;
        clamped[0] &= 0xfc;
        clamped[55] |= 0x80;
        let mut variant = k;
        variant[0] |= 0x03;
        variant[55] &= 0x7f;
        assert_eq!(x448(&k, &u), x448(&clamped, &u));
        assert_eq!(x448(&k, &u), x448(&variant, &u));
        assert_eq!(x448_base(&k), x448_base(&variant));
    }
}

/// Non-canonical u (u + p, for u < 2^224 + 1 so that u + p < 2^448) must be
/// reduced mod p, and the top bit of u is not masked.
#[test]
fn non_canonical_u_is_reduced() {
    // p = 2^448 - 2^224 - 1, little endian.
    let mut p = [0xffu8; 56];
    p[28] = 0xfe;
    let mut rng = rng(43);
    for small in [0u64, 1, 2, 5, 9, 1 << 40] {
        let u = u_from_int(small);
        let u_plus_p: [u8; 56] = add_le(&u, &p).try_into().unwrap();
        for _ in 0..4 {
            let k: [u8; 56] = random_arr(&mut rng);
            assert_eq!(x448(&k, &u), x448(&k, &u_plus_p), "u = {small}");
        }
    }
    // A u with the top bit set and an ordinary u differing only in bit 447
    // must (in general) give different results: bit 447 is not masked.
    let k: [u8; 56] = random_arr(&mut rng);
    let u = x448_base(&random_arr(&mut rng));
    let mut u_hi = u;
    u_hi[55] ^= 0x80;
    assert_ne!(x448(&k, &u), x448(&k, &u_hi));
}

/// Output must be fully written regardless of prior buffer contents.
#[test]
fn output_is_fully_written() {
    let mut rng = rng(44);
    let k: [u8; 56] = random_arr(&mut rng);
    let u = x448_base(&random_arr(&mut rng));
    let mut a = [0x00u8; 56];
    let mut b = [0xffu8; 56];
    hazmat::x448(&k, &u, &mut a);
    hazmat::x448(&k, &u, &mut b);
    assert_eq!(a, b);
    let mut a = [0x00u8; 56];
    let mut b = [0xffu8; 56];
    hazmat::x448_base(&k, &mut a);
    hazmat::x448_base(&k, &mut b);
    assert_eq!(a, b);
}
