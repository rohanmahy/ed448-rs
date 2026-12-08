//! Ed448 / Ed448ctx / Ed448ph tests (RFC 8032).
//!
//! Expected verification semantics: cofactored (`[4][S]B = [4]R + [4][k]A`),
//! `S >= L` rejected, non-canonical `R` and `A` rejected (y >= p, unused bits
//! of the last byte set, or x = 0 with the sign bit set).

mod common;

use common::*;
use ed448_rs::Error;
use ed448_rs::ed448::{
    self, MAX_CONTEXT_LENGTH, PREHASH_LENGTH, PUBLIC_KEY_LENGTH, SECRET_KEY_LENGTH,
    SIGNATURE_LENGTH, SigningKey, VerifyingKey,
};
use ed448_rs::hazmat;
use rand::Rng;
use serde::Deserialize;

type Sk = [u8; SECRET_KEY_LENGTH];
type Pk = [u8; PUBLIC_KEY_LENGTH];
type Sig = [u8; SIGNATURE_LENGTH];

/// L, the order of the prime-order subgroup, little endian (57 bytes).
/// Derived from RFC 8032 §5.2 (L = 2^446 - 13818066809895115352007386748515426880336692474882178609894547503885).
const L_LE: &str = "f34458ab92c27823558fc58d72c26c219036d6ae49db4ec4e923ca7cffffffffffffffffffffffffffffffffffffffffffffffffffffff3f00";
/// p = 2^448 - 2^224 - 1, little endian (56 bytes).
const P_LE: &str = "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffffffffffffffffffffffffffffffffffffffffffffffffff";

fn prehash(msg: &[u8]) -> [u8; PREHASH_LENGTH] {
    let mut ph = [0u8; PREHASH_LENGTH];
    hazmat::shake256(&[msg], &mut ph);
    ph
}

fn sign(sk: &Sk, msg: &[u8], ctx: &[u8]) -> Sig {
    let mut sig = [0u8; SIGNATURE_LENGTH];
    ed448::sign(sk, msg, ctx, &mut sig).expect("sign");
    sig
}

fn sign_ph(sk: &Sk, msg: &[u8], ctx: &[u8]) -> Sig {
    let mut sig = [0u8; SIGNATURE_LENGTH];
    ed448::sign_ph(sk, msg, ctx, &mut sig).expect("sign_ph");
    sig
}

fn public_key(sk: &Sk) -> Pk {
    let mut pk = [0u8; PUBLIC_KEY_LENGTH];
    ed448::public_key(sk, &mut pk);
    pk
}

/// Replace the S half of a signature.
fn with_s(sig: &Sig, s: &[u8]) -> Sig {
    let mut out = *sig;
    out[57..].copy_from_slice(s);
    out
}

// ---------------------------------------------------------------------------
// RFC 8032 vectors
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RfcFile {
    vectors: Vec<RfcVector>,
}
#[derive(Deserialize, Clone)]
struct RfcVector {
    name: String,
    alg: String,
    sk: String,
    pk: String,
    msg: String,
    ctx: String,
    sig: String,
}

struct Vector {
    name: String,
    ph: bool,
    sk: Sk,
    pk: Pk,
    msg: Vec<u8>,
    ctx: Vec<u8>,
    sig: Sig,
}

fn rfc8032() -> Vec<Vector> {
    let f: RfcFile = serde_json::from_str(include_str!("data/rfc8032_ed448.json")).unwrap();
    f.vectors
        .into_iter()
        .map(|v| Vector {
            ph: match v.alg.as_str() {
                "Ed448" => false,
                "Ed448ph" => true,
                a => panic!("unknown alg {a}"),
            },
            name: v.name,
            sk: unhex_arr(&v.sk),
            pk: unhex_arr(&v.pk),
            msg: unhex(&v.msg),
            ctx: unhex(&v.ctx),
            sig: unhex_arr(&v.sig),
        })
        .collect()
}

fn rfc_vector(name: &str) -> Vector {
    rfc8032()
        .into_iter()
        .find(|v| v.name == name)
        .unwrap_or_else(|| panic!("no vector {name}"))
}

#[test]
fn rfc8032_vector_counts() {
    let v = rfc8032();
    assert_eq!(v.iter().filter(|v| !v.ph).count(), 9, "RFC 8032 §7.4");
    assert_eq!(v.iter().filter(|v| v.ph).count(), 2, "RFC 8032 §7.5");
}

/// RFC 8032 §7.4 / §7.5 through the free functions.
#[test]
fn rfc8032_free_functions() {
    for v in rfc8032() {
        let n = &v.name;
        let mut sk_out = [0u8; SECRET_KEY_LENGTH];
        let mut pk_out = [0u8; PUBLIC_KEY_LENGTH];
        ed448::keygen(&v.sk, &mut sk_out, &mut pk_out);
        assert_eq!(sk_out, v.sk, "{n}: keygen sk");
        assert_eq!(pk_out, v.pk, "{n}: keygen pk");
        assert_eq!(public_key(&v.sk), v.pk, "{n}: public_key");

        let mut sig = [0u8; SIGNATURE_LENGTH];
        if v.ph {
            assert_eq!(
                ed448::sign_ph(&v.sk, &v.msg, &v.ctx, &mut sig),
                Ok(()),
                "{n}"
            );
            assert_eq!(sig, v.sig, "{n}: sign_ph");
            assert_eq!(
                ed448::verify_ph(&v.pk, &v.msg, &v.ctx, &v.sig),
                Ok(()),
                "{n}: verify_ph"
            );
            assert!(
                ed448::verify(&v.pk, &v.msg, &v.ctx, &v.sig).is_err(),
                "{n}: ph sig must not verify as Ed448"
            );
        } else {
            assert_eq!(ed448::sign(&v.sk, &v.msg, &v.ctx, &mut sig), Ok(()), "{n}");
            assert_eq!(sig, v.sig, "{n}: sign");
            assert_eq!(
                ed448::verify(&v.pk, &v.msg, &v.ctx, &v.sig),
                Ok(()),
                "{n}: verify"
            );
            assert!(
                ed448::verify_ph(&v.pk, &v.msg, &v.ctx, &v.sig).is_err(),
                "{n}: Ed448 sig must not verify as Ed448ph"
            );
        }
    }
}

/// RFC 8032 §7.4 / §7.5 through `SigningKey` / `VerifyingKey`, including the
/// explicit-prehash variants (prehash = SHAKE256(msg, 64)).
#[test]
fn rfc8032_key_objects() {
    for v in rfc8032() {
        let n = &v.name;
        let sk = SigningKey::from_bytes(&v.sk);
        assert_eq!(sk.public_key(), &v.pk, "{n}: SigningKey::public_key");
        let vk = VerifyingKey::from_bytes(&v.pk).expect("valid public key");
        assert_eq!(vk.as_bytes(), &v.pk, "{n}: VerifyingKey::as_bytes");

        let mut sig = [0u8; SIGNATURE_LENGTH];
        if v.ph {
            let ph = prehash(&v.msg);
            assert_eq!(sk.sign_ph(&v.msg, &v.ctx, &mut sig), Ok(()));
            assert_eq!(sig, v.sig, "{n}: SigningKey::sign_ph");
            let mut sig2 = [0u8; SIGNATURE_LENGTH];
            assert_eq!(sk.sign_prehashed(&ph, &v.ctx, &mut sig2), Ok(()));
            assert_eq!(sig2, v.sig, "{n}: SigningKey::sign_prehashed");
            assert_eq!(
                vk.verify_ph(&v.msg, &v.ctx, &v.sig),
                Ok(()),
                "{n}: verify_ph"
            );
            assert_eq!(
                vk.verify_prehashed(&ph, &v.ctx, &v.sig),
                Ok(()),
                "{n}: verify_prehashed"
            );
            assert!(vk.verify(&v.msg, &v.ctx, &v.sig).is_err(), "{n}");
            // Passing the raw message where a prehash is expected must fail.
            let mut wrong = [0u8; PREHASH_LENGTH];
            let k = v.msg.len().min(PREHASH_LENGTH);
            wrong[..k].copy_from_slice(&v.msg[..k]);
            assert!(vk.verify_prehashed(&wrong, &v.ctx, &v.sig).is_err(), "{n}");
        } else {
            assert_eq!(sk.sign(&v.msg, &v.ctx, &mut sig), Ok(()));
            assert_eq!(sig, v.sig, "{n}: SigningKey::sign");
            assert_eq!(vk.verify(&v.msg, &v.ctx, &v.sig), Ok(()), "{n}: verify");
            assert!(vk.verify_ph(&v.msg, &v.ctx, &v.sig).is_err(), "{n}");
            assert!(
                vk.verify_prehashed(&prehash(&v.msg), &v.ctx, &v.sig)
                    .is_err(),
                "{n}"
            );
        }
    }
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
    pk: String,
    msg: String,
    sig: String,
    result: String,
}

/// Wycheproof vectors whose expected result conflicts with this crate's
/// documented semantics (cofactored verification, S < L, canonical R and A).
/// Each entry is `(tcId, reason)`. Currently empty: every vector in
/// ed448_test.json was cross-checked against an independent cofactored
/// reference verifier and agreed with Wycheproof (and with a cofactorless
/// one), so no exceptions are needed.
const WYCHEPROOF_ED448_ALLOWLIST: &[(u32, &str)] = &[];

/// All Wycheproof ed448 vectors (no context). Signatures whose length is not
/// 114 bytes cannot be expressed with the `&[u8; 114]` API and must all be
/// marked invalid by Wycheproof.
#[test]
fn wycheproof_ed448() {
    let w: WycheFile = serde_json::from_str(include_str!("data/wycheproof_ed448.json")).unwrap();
    assert_eq!(w.tests.len(), w.number_of_tests);
    let (mut ran, mut wrong_len) = (0, 0);
    for t in &w.tests {
        let pk: Pk = unhex_arr(&t.pk);
        let msg = unhex(&t.msg);
        let sig = unhex(&t.sig);
        if sig.len() != SIGNATURE_LENGTH {
            assert_eq!(t.result, "invalid", "tcId {}", t.tc_id);
            wrong_len += 1;
            continue;
        }
        let sig: Sig = sig.try_into().unwrap();
        let mut expect_valid = match t.result.as_str() {
            "valid" => true,
            "invalid" => false,
            r => panic!("tcId {}: unexpected result {r}", t.tc_id),
        };
        if WYCHEPROOF_ED448_ALLOWLIST
            .iter()
            .any(|(id, _)| *id == t.tc_id)
        {
            expect_valid = !expect_valid;
        }
        let free = ed448::verify(&pk, &msg, &[], &sig);
        let obj = VerifyingKey::from_bytes(&pk).and_then(|vk| vk.verify(&msg, &[], &sig));
        assert_eq!(
            free.is_ok(),
            expect_valid,
            "tcId {} ({}): free verify {:?}",
            t.tc_id,
            t.comment,
            free
        );
        assert_eq!(
            obj.is_ok(),
            expect_valid,
            "tcId {} ({}): VerifyingKey::verify {:?}",
            t.tc_id,
            t.comment,
            obj
        );
        if !expect_valid {
            assert!(
                matches!(
                    free,
                    Err(Error::InvalidSignature) | Err(Error::InvalidPublicKey)
                ),
                "tcId {}: {:?}",
                t.tc_id,
                free
            );
        }
        ran += 1;
    }
    assert_eq!(ran, 75);
    assert_eq!(wrong_len, 12);
}

// ---------------------------------------------------------------------------
// Negative tests
// ---------------------------------------------------------------------------

/// Every single-bit flip of the signature, public key and message must be
/// rejected (RFC 8032 "11 octets" vector, and the Ed448ph "abc" vector).
#[test]
fn single_bit_flips_rejected() {
    for name in ["11 octets", "TEST abc (with context)"] {
        let v = rfc_vector(name);
        let verify = |pk: &Pk, msg: &[u8], sig: &Sig| {
            if v.ph {
                ed448::verify_ph(pk, msg, &v.ctx, sig)
            } else {
                ed448::verify(pk, msg, &v.ctx, sig)
            }
        };
        assert_eq!(verify(&v.pk, &v.msg, &v.sig), Ok(()));
        for bit in 0..SIGNATURE_LENGTH * 8 {
            let mut s = v.sig;
            s[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(
                verify(&v.pk, &v.msg, &s),
                Err(Error::InvalidSignature),
                "{name}: sig bit {bit}"
            );
        }
        for bit in 0..PUBLIC_KEY_LENGTH * 8 {
            let mut pk = v.pk;
            pk[bit / 8] ^= 1 << (bit % 8);
            let r = verify(&pk, &v.msg, &v.sig);
            assert!(
                matches!(
                    r,
                    Err(Error::InvalidSignature) | Err(Error::InvalidPublicKey)
                ),
                "{name}: pk bit {bit}: {r:?}"
            );
        }
        for bit in 0..v.msg.len() * 8 {
            let mut m = v.msg.clone();
            m[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(
                verify(&v.pk, &m, &v.sig),
                Err(Error::InvalidSignature),
                "{name}: msg bit {bit}"
            );
        }
        for bit in 0..v.ctx.len() * 8 {
            let mut c = v.ctx.clone();
            c[bit / 8] ^= 1 << (bit % 8);
            let r = if v.ph {
                ed448::verify_ph(&v.pk, &v.msg, &c, &v.sig)
            } else {
                ed448::verify(&v.pk, &v.msg, &c, &v.sig)
            };
            assert_eq!(r, Err(Error::InvalidSignature), "{name}: ctx bit {bit}");
        }
        // Appending / truncating the message.
        let mut longer = v.msg.clone();
        longer.push(0);
        assert_eq!(verify(&v.pk, &longer, &v.sig), Err(Error::InvalidSignature));
        if !v.msg.is_empty() {
            assert_eq!(
                verify(&v.pk, &v.msg[..v.msg.len() - 1], &v.sig),
                Err(Error::InvalidSignature)
            );
        }
    }
}

/// S = L, S = L + 1, S = S + L (same scalar mod L), S = 2^456 - 1 and
/// S with the unused 57th byte set must all be rejected.
#[test]
fn s_out_of_range_rejected() {
    let l = unhex(L_LE);
    let mut one = vec![0u8; 57];
    one[0] = 1;
    for v in rfc8032().into_iter().filter(|v| !v.ph) {
        let s = &v.sig[57..];
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("S = L", l.clone()),
            ("S = L + 1", add_le(&l, &one)),
            ("S + L", add_le(s, &l)),
            ("S + 2L", add_le(&add_le(s, &l), &l)),
            ("S = 2^456 - 1", vec![0xff; 57]),
            ("S with byte 56 set", {
                let mut t = s.to_vec();
                t[56] |= 0x01;
                t
            }),
        ];
        for (what, bad_s) in cases {
            let sig = with_s(&v.sig, &bad_s);
            assert_eq!(
                ed448::verify(&v.pk, &v.msg, &v.ctx, &sig),
                Err(Error::InvalidSignature),
                "{}: {what}",
                v.name
            );
        }
        // S = L - 1 is in range (it just won't verify).
        let mut l_minus_1 = l.clone();
        l_minus_1[0] -= 1;
        let sig = with_s(&v.sig, &l_minus_1);
        assert_eq!(
            ed448::verify(&v.pk, &v.msg, &v.ctx, &sig),
            Err(Error::InvalidSignature)
        );
    }
}

/// Non-canonical / invalid R encodings in the signature are rejected.
#[test]
fn non_canonical_r_rejected() {
    let v = rfc_vector("Blank");
    let p = unhex(P_LE);
    let mut one = vec![0u8; 56];
    one[0] = 1;
    let mut rs: Vec<(&str, [u8; 57])> = Vec::new();
    let enc = |y: &[u8], last: u8| -> [u8; 57] {
        let mut r = [0u8; 57];
        r[..56].copy_from_slice(y);
        r[56] = last;
        r
    };
    rs.push(("y = p", enc(&p, 0)));
    rs.push(("y = p + 1", enc(&add_le(&p, &one), 0)));
    rs.push(("y = 2^448 - 1", enc(&[0xff; 56], 0)));
    rs.push(("y = 1, x sign set", enc(&one, 0x80)));
    let mut r_unused = [0u8; 57];
    r_unused.copy_from_slice(&v.sig[..57]);
    r_unused[56] |= 0x40;
    rs.push(("unused bits of R set", r_unused));
    for (what, r) in rs {
        let mut sig = v.sig;
        sig[..57].copy_from_slice(&r);
        assert_eq!(
            ed448::verify(&v.pk, &v.msg, &v.ctx, &sig),
            Err(Error::InvalidSignature),
            "{what}"
        );
    }
}

#[test]
fn wrong_context_rejected() {
    let mut rng = rng(50);
    let seed: Sk = random_arr(&mut rng);
    let pk = public_key(&seed);
    let msg = b"context separation";
    let sig = sign(&seed, msg, b"foo");
    assert_eq!(ed448::verify(&pk, msg, b"foo", &sig), Ok(()));
    for ctx in [&b""[..], b"fo", b"foo\0", b"Foo", b"fop", b"foofoo"] {
        assert_eq!(
            ed448::verify(&pk, msg, ctx, &sig),
            Err(Error::InvalidSignature),
            "ctx {ctx:?}"
        );
    }
    let sig0 = sign(&seed, msg, b"");
    assert_eq!(
        ed448::verify(&pk, msg, b"foo", &sig0),
        Err(Error::InvalidSignature)
    );
    assert_ne!(sig, sig0);

    let sig_ph = sign_ph(&seed, msg, b"foo");
    assert_eq!(ed448::verify_ph(&pk, msg, b"foo", &sig_ph), Ok(()));
    assert_eq!(
        ed448::verify_ph(&pk, msg, b"bar", &sig_ph),
        Err(Error::InvalidSignature)
    );
    assert_eq!(
        ed448::verify_ph(&pk, msg, b"", &sig_ph),
        Err(Error::InvalidSignature)
    );
}

/// A signature from `sign()` never verifies with `verify_ph` and vice versa,
/// with or without a context.
#[test]
fn ed448_ed448ph_domain_separation() {
    let mut rng = rng(51);
    for ctx in [&b""[..], b"ctx"] {
        for _ in 0..8 {
            let seed: Sk = random_arr(&mut rng);
            let pk = public_key(&seed);
            let msg = random_bytes(&mut rng, 40);
            let s = sign(&seed, &msg, ctx);
            let s_ph = sign_ph(&seed, &msg, ctx);
            assert_ne!(s, s_ph);
            assert_eq!(
                ed448::verify_ph(&pk, &msg, ctx, &s),
                Err(Error::InvalidSignature)
            );
            assert_eq!(
                ed448::verify(&pk, &msg, ctx, &s_ph),
                Err(Error::InvalidSignature)
            );
            // Ed448 over the prehash bytes is still not Ed448ph.
            let ph = prehash(&msg);
            let s_raw = sign(&seed, &ph, ctx);
            assert_eq!(
                ed448::verify_ph(&pk, &msg, ctx, &s_raw),
                Err(Error::InvalidSignature)
            );
            let vk = VerifyingKey::from_bytes(&pk).unwrap();
            assert_eq!(
                vk.verify_prehashed(&ph, ctx, &s_raw),
                Err(Error::InvalidSignature)
            );
            assert_eq!(vk.verify_prehashed(&ph, ctx, &s_ph), Ok(()));
        }
    }
}

/// With this API the "absent" context and the empty context are the same
/// thing (`ctx = &[]`); both must equal RFC 8032 plain Ed448 regardless of
/// where the empty slice points.
#[test]
fn empty_context_is_plain_ed448() {
    let v = rfc_vector("1 octet");
    assert!(v.ctx.is_empty());
    let buf = [1u8, 2, 3];
    let empty_sub: &[u8] = &buf[1..1];
    assert_eq!(sign(&v.sk, &v.msg, &[]), v.sig);
    assert_eq!(sign(&v.sk, &v.msg, empty_sub), v.sig);
    assert_eq!(ed448::verify(&v.pk, &v.msg, empty_sub, &v.sig), Ok(()));
    // And the "with context" vector really differs from the no-context one.
    let vc = rfc_vector("1 octet (with context)");
    assert_eq!(vc.sk, v.sk);
    assert_eq!(vc.msg, v.msg);
    assert_ne!(vc.sig, v.sig);
    assert_eq!(
        ed448::verify(&v.pk, &v.msg, &[], &vc.sig),
        Err(Error::InvalidSignature)
    );
}

#[test]
fn context_length_limit() {
    let mut rng = rng(52);
    let seed: Sk = random_arr(&mut rng);
    let sk = SigningKey::from_bytes(&seed);
    let pk = public_key(&seed);
    let vk = VerifyingKey::from_bytes(&pk).unwrap();
    let msg = b"msg";
    let ph = prehash(msg);
    let ctx255 = vec![0x5au8; MAX_CONTEXT_LENGTH];
    let ctx256 = vec![0x5au8; MAX_CONTEXT_LENGTH + 1];
    let ctx_big = vec![0x5au8; 1000];

    // 255 bytes is fine for every variant.
    let s = sign(&seed, msg, &ctx255);
    assert_eq!(ed448::verify(&pk, msg, &ctx255, &s), Ok(()));
    assert_eq!(vk.verify(msg, &ctx255, &s), Ok(()));
    let s_ph = sign_ph(&seed, msg, &ctx255);
    assert_eq!(ed448::verify_ph(&pk, msg, &ctx255, &s_ph), Ok(()));
    assert_eq!(vk.verify_prehashed(&ph, &ctx255, &s_ph), Ok(()));

    for ctx in [&ctx256, &ctx_big] {
        let mut out = [0u8; SIGNATURE_LENGTH];
        assert_eq!(
            ed448::sign(&seed, msg, ctx, &mut out),
            Err(Error::ContextTooLong)
        );
        assert_eq!(
            ed448::sign_ph(&seed, msg, ctx, &mut out),
            Err(Error::ContextTooLong)
        );
        assert_eq!(sk.sign(msg, ctx, &mut out), Err(Error::ContextTooLong));
        assert_eq!(sk.sign_ph(msg, ctx, &mut out), Err(Error::ContextTooLong));
        assert_eq!(
            sk.sign_prehashed(&ph, ctx, &mut out),
            Err(Error::ContextTooLong)
        );
        assert_eq!(ed448::verify(&pk, msg, ctx, &s), Err(Error::ContextTooLong));
        assert_eq!(
            ed448::verify_ph(&pk, msg, ctx, &s_ph),
            Err(Error::ContextTooLong)
        );
        assert_eq!(vk.verify(msg, ctx, &s), Err(Error::ContextTooLong));
        assert_eq!(vk.verify_ph(msg, ctx, &s_ph), Err(Error::ContextTooLong));
        assert_eq!(
            vk.verify_prehashed(&ph, ctx, &s_ph),
            Err(Error::ContextTooLong)
        );
    }
}

// ---------------------------------------------------------------------------
// Public key decoding
// ---------------------------------------------------------------------------

fn pk_from_y(y_le: &[u8], last: u8) -> Pk {
    let mut pk = [0u8; PUBLIC_KEY_LENGTH];
    pk[..y_le.len()].copy_from_slice(y_le);
    pk[56] = last;
    pk
}

#[test]
fn verifying_key_rejects_non_canonical_and_off_curve() {
    let p = unhex(P_LE);
    let small = |v: u64| {
        let mut b = vec![0u8; 56];
        b[..8].copy_from_slice(&v.to_le_bytes());
        b
    };
    let valid = rfc_vector("Blank").pk;
    let mut bad: Vec<(String, Pk)> = Vec::new();
    // Non-canonical y: y = p + k for small k (p + k < 2^448 for k <= 2^224),
    // with and without the x sign bit.
    for k in [0u64, 1, 2, 3, 5, 1 << 32] {
        let y = add_le(&p, &small(k));
        bad.push((format!("y = p + {k}"), pk_from_y(&y, 0x00)));
        bad.push((format!("y = p + {k}, sign"), pk_from_y(&y, 0x80)));
    }
    bad.push(("y = 2^448 - 1".into(), pk_from_y(&[0xff; 56], 0)));
    // The unused low 7 bits of the 57th byte must be zero.
    for b in [0x01u8, 0x02, 0x40, 0x7f] {
        let mut pk = valid;
        pk[56] |= b;
        bad.push((format!("valid key, byte 56 |= {b:#04x}"), pk));
        bad.push((
            format!("y = 1, byte 56 = {b:#04x}"),
            pk_from_y(&small(1), b),
        ));
    }
    bad.push(("all ones".into(), [0xff; PUBLIC_KEY_LENGTH]));
    // x = 0 with the sign bit set: y = 1 and y = p - 1 are the only points
    // with x = 0.
    bad.push(("y = 1, x = 0 with sign".into(), pk_from_y(&small(1), 0x80)));
    let mut p_minus_1 = p.clone();
    p_minus_1[0] -= 1;
    bad.push((
        "y = p - 1, x = 0 with sign".into(),
        pk_from_y(&p_minus_1, 0x80),
    ));
    // Off-curve: (y^2 - 1) / (d y^2 - 1) is not a square mod p for y = 2, 6, 10
    // (computed with an independent reference implementation).
    for y in [2u64, 6, 10] {
        bad.push((format!("off-curve y = {y}"), pk_from_y(&small(y), 0)));
        bad.push((
            format!("off-curve y = {y}, sign"),
            pk_from_y(&small(y), 0x80),
        ));
    }

    let v = rfc_vector("Blank");
    for (what, pk) in &bad {
        assert_eq!(
            VerifyingKey::from_bytes(pk).err(),
            Some(Error::InvalidPublicKey),
            "{what}"
        );
        assert_eq!(
            ed448::verify(pk, &v.msg, &[], &v.sig),
            Err(Error::InvalidPublicKey),
            "{what}"
        );
        assert_eq!(
            ed448::verify_ph(pk, &v.msg, &[], &v.sig),
            Err(Error::InvalidPublicKey),
            "{what}"
        );
    }

    // On-curve small y values (3, 4, 5) decode fine with either sign.
    for y in [3u64, 4, 5] {
        assert!(
            VerifyingKey::from_bytes(&pk_from_y(&small(y), 0)).is_ok(),
            "y = {y}"
        );
        assert!(
            VerifyingKey::from_bytes(&pk_from_y(&small(y), 0x80)).is_ok(),
            "y = {y}, sign"
        );
    }
}

// ---------------------------------------------------------------------------
// Randomized
// ---------------------------------------------------------------------------

#[test]
fn keygen_consistency() {
    let mut rng = rng(60);
    for _ in 0..50 {
        let seed: Sk = random_arr(&mut rng);
        let mut sk_out = [0xa5u8; SECRET_KEY_LENGTH];
        let mut pk_out = [0xa5u8; PUBLIC_KEY_LENGTH];
        ed448::keygen(&seed, &mut sk_out, &mut pk_out);
        assert_eq!(sk_out, seed);
        assert_eq!(pk_out, public_key(&seed));
        assert_eq!(&pk_out, SigningKey::from_bytes(&seed).public_key());
        let vk = VerifyingKey::from_bytes(&pk_out).expect("derived public key decodes");
        assert_eq!(vk.as_bytes(), &pk_out);
    }
}

/// 200 random seeds / messages / contexts: sign then verify, deterministic.
#[test]
fn random_roundtrip() {
    let mut rng = rng(61);
    for i in 0..200 {
        let seed: Sk = random_arr(&mut rng);
        let msg_len = rng.gen_range(0..=300);
        let msg = random_bytes(&mut rng, msg_len);
        let ctx_len = if i % 3 == 0 {
            rng.gen_range(0..=MAX_CONTEXT_LENGTH)
        } else {
            0
        };
        let ctx = random_bytes(&mut rng, ctx_len);

        let pk = public_key(&seed);
        let sk = SigningKey::from_bytes(&seed);
        let vk = VerifyingKey::from_bytes(&pk).unwrap();

        let s1 = sign(&seed, &msg, &ctx);
        let s2 = sign(&seed, &msg, &ctx);
        assert_eq!(s1, s2, "iteration {i}: deterministic");
        let mut s3 = [0u8; SIGNATURE_LENGTH];
        sk.sign(&msg, &ctx, &mut s3).unwrap();
        assert_eq!(s1, s3, "iteration {i}: SigningKey::sign == sign");
        assert_eq!(ed448::verify(&pk, &msg, &ctx, &s1), Ok(()), "iteration {i}");
        assert_eq!(vk.verify(&msg, &ctx, &s1), Ok(()), "iteration {i}");

        let p1 = sign_ph(&seed, &msg, &ctx);
        let mut p2 = [0u8; SIGNATURE_LENGTH];
        sk.sign_ph(&msg, &ctx, &mut p2).unwrap();
        let mut p3 = [0u8; SIGNATURE_LENGTH];
        sk.sign_prehashed(&prehash(&msg), &ctx, &mut p3).unwrap();
        assert_eq!(p1, p2, "iteration {i}");
        assert_eq!(p1, p3, "iteration {i}");
        assert_eq!(
            ed448::verify_ph(&pk, &msg, &ctx, &p1),
            Ok(()),
            "iteration {i}"
        );
        assert_eq!(vk.verify_ph(&msg, &ctx, &p1), Ok(()), "iteration {i}");
        assert_eq!(
            vk.verify_prehashed(&prehash(&msg), &ctx, &p1),
            Ok(()),
            "iteration {i}"
        );

        // Signature by a different key must fail.
        let other: Sk = random_arr(&mut rng);
        let other_pk = public_key(&other);
        assert_eq!(
            ed448::verify(&other_pk, &msg, &ctx, &s1),
            Err(Error::InvalidSignature),
            "iteration {i}"
        );
    }
}

/// Large messages (crossing many SHAKE256 blocks) round-trip.
#[test]
fn large_message_roundtrip() {
    let mut rng = rng(62);
    let seed: Sk = random_arr(&mut rng);
    let pk = public_key(&seed);
    let msg = random_bytes(&mut rng, 70_000);
    let s = sign(&seed, &msg, b"");
    assert_eq!(ed448::verify(&pk, &msg, b"", &s), Ok(()));
    let s = sign_ph(&seed, &msg, b"x");
    assert_eq!(ed448::verify_ph(&pk, &msg, b"x", &s), Ok(()));
}

#[test]
fn error_display() {
    // Ensure every variant has a distinct, non-empty message.
    let all = [
        Error::InvalidSignature,
        Error::InvalidPublicKey,
        Error::ContextTooLong,
        Error::IkmTooShort,
        Error::ZeroSharedSecret,
    ];
    let msgs: Vec<String> = all.iter().map(|e| e.to_string()).collect();
    for (i, m) in msgs.iter().enumerate() {
        assert!(!m.is_empty());
        assert!(msgs.iter().skip(i + 1).all(|o| o != m));
    }
}
