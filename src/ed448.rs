//! Ed448, Ed448ctx and Ed448ph signatures (RFC 8032 §5.2).
//!
//! The secret key is the 57-byte random seed from RFC 8032. Verification is
//! cofactored (`[4][S]B = [4]R + [4][k]A`), rejects `S >= L`, and rejects
//! non-canonical encodings of `R` and `A`.

use crate::Error;
use crate::ct::zeroize;
use crate::edwards::EdwardsPoint;
use crate::hash::Shake256;
use crate::scalar::Scalar;

/// Length of an Ed448 secret key (seed) in bytes.
pub const SECRET_KEY_LENGTH: usize = 57;
/// Length of an Ed448 public key in bytes.
pub const PUBLIC_KEY_LENGTH: usize = 57;
/// Length of an Ed448 signature in bytes.
pub const SIGNATURE_LENGTH: usize = 114;
/// Maximum length of an Ed448 context string in bytes.
pub const MAX_CONTEXT_LENGTH: usize = 255;
/// Length of the Ed448ph prehash (SHAKE256 output) in bytes.
pub const PREHASH_LENGTH: usize = 64;

/// Generate a key pair from 57 bytes of caller-supplied randomness.
/// `sk_out` receives a copy of `seed` (the RFC 8032 secret key).
pub fn keygen(
    seed: &[u8; SECRET_KEY_LENGTH],
    sk_out: &mut [u8; SECRET_KEY_LENGTH],
    pk_out: &mut [u8; PUBLIC_KEY_LENGTH],
) {
    *pk_out = *SigningKey::from_bytes(seed).public_key();
    *sk_out = *seed;
}

/// Derive the public key for a secret key.
pub fn public_key(sk: &[u8; SECRET_KEY_LENGTH], pk_out: &mut [u8; PUBLIC_KEY_LENGTH]) {
    *pk_out = *SigningKey::from_bytes(sk).public_key();
}

/// Sign `msg` with Ed448 (`ctx` empty) or Ed448ctx (`ctx` non-empty).
pub fn sign(
    sk: &[u8; SECRET_KEY_LENGTH],
    msg: &[u8],
    ctx: &[u8],
    sig_out: &mut [u8; SIGNATURE_LENGTH],
) -> Result<(), Error> {
    check_ctx(ctx)?;
    SigningKey::from_bytes(sk).sign(msg, ctx, sig_out)
}

/// Verify an Ed448 / Ed448ctx signature.
pub fn verify(
    pk: &[u8; PUBLIC_KEY_LENGTH],
    msg: &[u8],
    ctx: &[u8],
    sig: &[u8; SIGNATURE_LENGTH],
) -> Result<(), Error> {
    VerifyingKey::from_bytes(pk)?.verify(msg, ctx, sig)
}

/// Sign with Ed448ph: the message is prehashed internally with SHAKE256 (64 bytes).
pub fn sign_ph(
    sk: &[u8; SECRET_KEY_LENGTH],
    msg: &[u8],
    ctx: &[u8],
    sig_out: &mut [u8; SIGNATURE_LENGTH],
) -> Result<(), Error> {
    check_ctx(ctx)?;
    SigningKey::from_bytes(sk).sign_ph(msg, ctx, sig_out)
}

/// Verify an Ed448ph signature over `msg` (prehashed internally).
pub fn verify_ph(
    pk: &[u8; PUBLIC_KEY_LENGTH],
    msg: &[u8],
    ctx: &[u8],
    sig: &[u8; SIGNATURE_LENGTH],
) -> Result<(), Error> {
    VerifyingKey::from_bytes(pk)?.verify_ph(msg, ctx, sig)
}

#[inline]
fn check_ctx(ctx: &[u8]) -> Result<(), Error> {
    if ctx.len() > MAX_CONTEXT_LENGTH {
        Err(Error::ContextTooLong)
    } else {
        Ok(())
    }
}

/// SHAKE256 state with dom4(phflag, ctx) = "SigEd448" || phflag || len(ctx) || ctx
/// already absorbed. `ctx` must have been length-checked.
fn dom4(ph: bool, ctx: &[u8]) -> Shake256 {
    let mut h = Shake256::new();
    h.update(b"SigEd448");
    h.update(&[ph as u8, ctx.len() as u8]);
    h.update(ctx);
    h
}

fn prehash(msg: &[u8]) -> [u8; PREHASH_LENGTH] {
    let mut h = Shake256::new();
    h.update(msg);
    let mut out = [0u8; PREHASH_LENGTH];
    h.finalize_into(&mut out);
    out
}

/// k = SHAKE256(dom4 || R || A || M, 114) mod L.
fn challenge(ph: bool, ctx: &[u8], r: &[u8], a: &[u8; PUBLIC_KEY_LENGTH], m: &[u8]) -> Scalar {
    let mut h = dom4(ph, ctx);
    h.update(r);
    h.update(a);
    h.update(m);
    let mut k = [0u8; 114];
    h.finalize_into(&mut k);
    Scalar::from_bytes_wide(&k)
}

/// An expanded signing key. Cache this to avoid re-deriving the public key
/// on every signature. Zeroized on drop. Lives entirely on the stack.
pub struct SigningKey {
    /// The clamped secret scalar s, reduced mod L.
    s: Scalar,
    /// The second half of SHAKE256(sk, 114), used to derive nonces.
    prefix: [u8; 57],
    /// Encoded A = [s]B.
    pk: [u8; PUBLIC_KEY_LENGTH],
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        crate::ct::zeroize_u64(&mut self.s.0);
        zeroize(&mut self.prefix);
    }
}

impl SigningKey {
    /// Expand a 57-byte RFC 8032 secret key.
    pub fn from_bytes(sk: &[u8; SECRET_KEY_LENGTH]) -> Self {
        // Build the key in place so the secret scalar and nonce prefix are
        // never held in separate locals that would outlive this call.
        let mut key = SigningKey {
            s: Scalar([0; 7]),
            prefix: [0u8; 57],
            pk: [0u8; PUBLIC_KEY_LENGTH],
        };
        let mut h = [0u8; 114];
        let mut sh = Shake256::new();
        sh.update(sk);
        sh.finalize_into(&mut h);
        let mut sb = [0u8; 57];
        sb.copy_from_slice(&h[..57]);
        sb[0] &= 0xfc;
        sb[55] |= 0x80;
        sb[56] = 0;
        key.s = Scalar::from_bytes_mod_order(&sb);
        key.prefix.copy_from_slice(&h[57..]);
        zeroize(&mut h);
        zeroize(&mut sb);
        key.pk = EdwardsPoint::mul_base(&key.s).compress();
        key
    }

    /// The encoded public key.
    pub fn public_key(&self) -> &[u8; PUBLIC_KEY_LENGTH] {
        &self.pk
    }

    /// Sign with Ed448 / Ed448ctx.
    pub fn sign(
        &self,
        msg: &[u8],
        ctx: &[u8],
        sig_out: &mut [u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        check_ctx(ctx)?;
        self.sign_inner(false, msg, ctx, sig_out);
        Ok(())
    }

    /// Sign with Ed448ph (message prehashed internally with SHAKE256).
    pub fn sign_ph(
        &self,
        msg: &[u8],
        ctx: &[u8],
        sig_out: &mut [u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        check_ctx(ctx)?;
        self.sign_inner(true, &prehash(msg), ctx, sig_out);
        Ok(())
    }

    /// Sign with Ed448ph given an already computed 64-byte SHAKE256 prehash.
    pub fn sign_prehashed(
        &self,
        prehash: &[u8; PREHASH_LENGTH],
        ctx: &[u8],
        sig_out: &mut [u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        check_ctx(ctx)?;
        self.sign_inner(true, prehash, ctx, sig_out);
        Ok(())
    }

    /// RFC 8032 §5.2.6. `m` is the message (Ed448) or its prehash (Ed448ph).
    fn sign_inner(&self, ph: bool, m: &[u8], ctx: &[u8], sig_out: &mut [u8; SIGNATURE_LENGTH]) {
        let mut h = dom4(ph, ctx);
        h.update(&self.prefix);
        h.update(m);
        let mut rh = [0u8; 114];
        h.finalize_into(&mut rh);
        let mut r = Scalar::from_bytes_wide(&rh);
        zeroize(&mut rh);
        let big_r = EdwardsPoint::mul_base(&r).compress();
        let k = challenge(ph, ctx, &big_r, &self.pk, m);
        let s = k.mul_add(&self.s, &r);
        crate::ct::zeroize_u64(&mut r.0);
        sig_out[..57].copy_from_slice(&big_r);
        sig_out[57..].copy_from_slice(&s.to_bytes());
    }
}

/// A decoded public key. Cache this to avoid re-decoding on every verification.
pub struct VerifyingKey {
    point: EdwardsPoint,
    bytes: [u8; PUBLIC_KEY_LENGTH],
}

impl VerifyingKey {
    /// Decode a public key; fails on non-canonical or off-curve encodings.
    /// Points outside the prime-order subgroup are accepted (verification
    /// is cofactored).
    pub fn from_bytes(pk: &[u8; PUBLIC_KEY_LENGTH]) -> Result<Self, Error> {
        let point = EdwardsPoint::decompress(pk).ok_or(Error::InvalidPublicKey)?;
        Ok(VerifyingKey { point, bytes: *pk })
    }

    /// The encoded public key.
    pub fn as_bytes(&self) -> &[u8; PUBLIC_KEY_LENGTH] {
        &self.bytes
    }

    /// Verify an Ed448 / Ed448ctx signature.
    pub fn verify(
        &self,
        msg: &[u8],
        ctx: &[u8],
        sig: &[u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        check_ctx(ctx)?;
        self.verify_inner(false, msg, ctx, sig)
    }

    /// Verify an Ed448ph signature over `msg` (prehashed internally).
    pub fn verify_ph(
        &self,
        msg: &[u8],
        ctx: &[u8],
        sig: &[u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        check_ctx(ctx)?;
        self.verify_inner(true, &prehash(msg), ctx, sig)
    }

    /// Verify an Ed448ph signature given an already computed 64-byte prehash.
    pub fn verify_prehashed(
        &self,
        prehash: &[u8; PREHASH_LENGTH],
        ctx: &[u8],
        sig: &[u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        check_ctx(ctx)?;
        self.verify_inner(true, prehash, ctx, sig)
    }

    /// RFC 8032 §5.2.7 with the cofactored check [4][S]B = [4]R + [4][k]A.
    /// VARIABLE TIME: all inputs are public.
    fn verify_inner(
        &self,
        ph: bool,
        m: &[u8],
        ctx: &[u8],
        sig: &[u8; SIGNATURE_LENGTH],
    ) -> Result<(), Error> {
        let mut rb = [0u8; 57];
        rb.copy_from_slice(&sig[..57]);
        let mut sb = [0u8; 57];
        sb.copy_from_slice(&sig[57..]);
        let s = Scalar::from_canonical_bytes(&sb).ok_or(Error::InvalidSignature)?;
        let r = EdwardsPoint::decompress(&rb).ok_or(Error::InvalidSignature)?;
        let k = challenge(ph, ctx, &rb, &self.bytes, m);
        // [S]B - [k]A - R, times the cofactor.
        let p = EdwardsPoint::vartime_double_scalar_mul_basepoint(&k, &self.point.neg(), &s);
        if p.add(&r.neg()).mul_by_4().is_identity().to_bool() {
            Ok(())
        } else {
            Err(Error::InvalidSignature)
        }
    }
}
