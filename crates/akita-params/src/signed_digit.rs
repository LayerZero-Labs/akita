//! Canonical signed-digit storage selection.

/// Smallest supported signed-digit decomposition basis exponent.
pub const MIN_SIGNED_DIGIT_LOG_BASIS: u32 = 1;

/// Largest basis exponent whose balanced digits fit in signed `i8` storage.
pub const MAX_I8_LOG_BASIS: u32 = i8::BITS;

/// Largest basis exponent whose balanced digits fit in signed `i16` storage.
pub const MAX_I16_LOG_BASIS: u32 = i16::BITS;

/// Integer storage used by a supported balanced signed-digit kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SignedDigitKernel {
    /// Balanced digits stored in `i8` coefficients.
    I8,
    /// Balanced digits stored in `i16` coefficients.
    I16,
}

/// `2^{log_basis − 1}`, the largest magnitude of a balanced digit of radix
/// `2^log_basis`, whatever its storage kernel; `None` below radix 2 or past
/// `u128`.
pub(crate) const fn balanced_digit_abs(log_basis: u32) -> Option<u128> {
    match log_basis.checked_sub(1) {
        Some(shift) => 1u128.checked_shl(shift),
        None => None,
    }
}

/// Whether balanced digits of radix `2^log_basis` take the `i8` kernel: the
/// bases a prover decomposes into 8-bit digit planes.
pub const fn is_i8_log_basis(log_basis: u32) -> bool {
    matches!(
        SignedDigitKernel::for_log_basis(log_basis),
        Some(SignedDigitKernel::I8)
    )
}

/// `2^{log_basis − 1}` for a radix whose balanced digits have a signed-digit
/// storage kernel ([`SignedDigitKernel::for_log_basis`]); `None` otherwise.
pub const fn balanced_signed_digit_abs_bound(log_basis: u32) -> Option<u64> {
    // A storage kernel's radix is at most `2^16`, so its digit bound fits `u64`.
    match (
        SignedDigitKernel::for_log_basis(log_basis),
        balanced_digit_abs(log_basis),
    ) {
        (Some(_), Some(digit)) => Some(digit as u64),
        _ => None,
    }
}

impl SignedDigitKernel {
    /// Select the canonical storage kernel for `log_basis`.
    pub const fn for_log_basis(log_basis: u32) -> Option<Self> {
        if log_basis < MIN_SIGNED_DIGIT_LOG_BASIS {
            None
        } else if log_basis <= MAX_I8_LOG_BASIS {
            Some(Self::I8)
        } else if log_basis <= MAX_I16_LOG_BASIS {
            Some(Self::I16)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_selection_covers_exact_storage_boundaries() {
        assert_eq!(SignedDigitKernel::for_log_basis(0), None);
        assert_eq!(
            SignedDigitKernel::for_log_basis(1),
            Some(SignedDigitKernel::I8)
        );
        assert_eq!(
            SignedDigitKernel::for_log_basis(8),
            Some(SignedDigitKernel::I8)
        );
        assert_eq!(
            SignedDigitKernel::for_log_basis(9),
            Some(SignedDigitKernel::I16)
        );
        assert_eq!(
            SignedDigitKernel::for_log_basis(16),
            Some(SignedDigitKernel::I16)
        );
        assert_eq!(SignedDigitKernel::for_log_basis(17), None);
        assert_eq!(balanced_signed_digit_abs_bound(0), None);
        assert_eq!(balanced_signed_digit_abs_bound(8), Some(128));
        assert_eq!(balanced_signed_digit_abs_bound(16), Some(32_768));
        assert_eq!(balanced_signed_digit_abs_bound(17), None);
    }
}
