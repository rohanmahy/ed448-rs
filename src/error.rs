use core::fmt;

/// Errors returned by this crate. Deliberately coarse so that failures leak
/// as little information as possible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Signature verification failed (includes malformed signatures, S >= L,
    /// and non-canonical R encodings).
    InvalidSignature,
    /// A public key (Ed448 or X448) could not be decoded or is not acceptable.
    InvalidPublicKey,
    /// Ed448ctx / Ed448ph context string is longer than 255 bytes.
    ContextTooLong,
    /// Input keying material for the KEM is shorter than 56 bytes.
    IkmTooShort,
    /// The X448 shared secret was all zeroes (small-order peer key).
    ZeroSharedSecret,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidSignature => "invalid signature",
            Error::InvalidPublicKey => "invalid public key",
            Error::ContextTooLong => "context longer than 255 bytes",
            Error::IkmTooShort => "input keying material shorter than 56 bytes",
            Error::ZeroSharedSecret => "X448 shared secret is all zero",
        })
    }
}

impl core::error::Error for Error {}
