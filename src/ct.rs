//! Small constant-time helpers shared by the arithmetic modules.

/// Optimisation barrier: returns `x` unchanged, but the compiler can no
/// longer reason about its value (e.g. that it is 0 or 1, or that it was
/// derived from a comparison), so it cannot turn mask arithmetic on it back
/// into branches or `select`s.
///
/// On aarch64 and x86_64 this is an empty inline-assembly block that takes
/// the value in and out through a register (the technique used by `subtle`
/// and `cmov`); it emits no instructions. Elsewhere it falls back to
/// `core::hint::black_box`, which is best effort.
#[inline(always)]
pub(crate) fn value_barrier(x: u64) -> u64 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let mut x = x;
        // SAFETY: the assembly is empty; it only claims to read and write a
        // register holding `x`, touches no memory or stack, and preserves
        // the flags.
        unsafe {
            core::arch::asm!(
                "/* {0} */",
                inout(reg) x,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        x
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        core::hint::black_box(x)
    }
}

/// A constant-time boolean, stored as an all-zeros or all-ones `u64` mask.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Choice(u64);

impl Choice {
    #[cfg(test)]
    pub(crate) const TRUE: Choice = Choice(u64::MAX);
    #[cfg(test)]
    pub(crate) const FALSE: Choice = Choice(0);

    /// `bit` must be 0 or 1.
    #[inline(always)]
    pub(crate) fn from_bit(bit: u64) -> Choice {
        debug_assert!(bit <= 1);
        // The barrier hides that `bit` is 0 or 1 (and where it came from),
        // so the mask cannot be turned back into a branch.
        Choice(value_barrier(bit).wrapping_neg())
    }

    /// All-zeros or all-ones mask.
    #[inline(always)]
    pub(crate) fn mask(self) -> u64 {
        self.0
    }

    /// Declassify. Only call on values that are public (or at the very end
    /// of a computation whose result is returned to the caller anyway).
    #[inline(always)]
    pub(crate) fn to_bool(self) -> bool {
        self.0 != 0
    }

    #[inline(always)]
    pub(crate) fn and(self, o: Choice) -> Choice {
        Choice(self.0 & o.0)
    }
}

/// Constant-time `x == 0` for a `u64`.
#[inline(always)]
pub(crate) fn u64_is_zero(x: u64) -> Choice {
    let x = value_barrier(x);
    // (x | -x) has its top bit set iff x != 0.
    Choice::from_bit(1 ^ ((x | x.wrapping_neg()) >> 63))
}

/// Constant-time `a == b` for `u64`.
#[inline(always)]
pub(crate) fn u64_eq(a: u64, b: u64) -> Choice {
    u64_is_zero(value_barrier(a) ^ value_barrier(b))
}

/// Constant-time check that a byte string is all zero.
#[inline]
pub(crate) fn bytes_are_zero(b: &[u8]) -> Choice {
    let mut acc = 0u8;
    for &x in b {
        acc |= x;
    }
    u64_is_zero(acc as u64)
}

/// Overwrite `buf` with zeroes in a way the optimiser will not remove.
#[inline]
pub(crate) fn zeroize_u64(buf: &mut [u64]) {
    crate::hash::zeroize_u64(buf);
}

/// Overwrite `buf` with zeroes in a way the optimiser will not remove.
#[inline]
pub(crate) fn zeroize(buf: &mut [u8]) {
    crate::hash::zeroize(buf);
}

/// Overwrite `*x` with `zero` using a volatile store the optimiser will not
/// remove. For wiping secret locals of non-byte types (field elements,
/// points, digit arrays).
#[inline(never)]
pub(crate) fn wipe<T: Copy>(x: &mut T, zero: T) {
    // SAFETY: `x` is a valid, aligned, exclusive reference and `T: Copy`
    // has no destructor to skip.
    unsafe { core::ptr::write_volatile(x, zero) };
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}
