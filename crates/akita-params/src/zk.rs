//! Statistical-hiding randomness sizing for commitment images.

use crate::SisModulusProfileId;
use akita_error::{checked, AkitaError};

/// Statistical security parameter λ for the leftover hash lemma.
pub const HIDING_SECURITY_BITS: usize = 128;

/// Slack bits added on top of `2λ` when sizing hiding randomness.
const HIDING_SLACK_BITS: usize = 8;

/// Further outputs hidden by the same randomness as the commitment image.
///
/// Every caller must select a variant explicitly. There is no default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenRows {
    /// Only the published commitment image is hidden.
    None,
    /// One additional row on the randomness columns, reduced to stride
    /// component zero, with 64 output coefficients.
    StrideZero,
}

impl HiddenRows {
    /// Additional matrix rows that must be available in the public prefix.
    #[must_use]
    pub const fn rows(self) -> usize {
        match self {
            Self::None => 0,
            Self::StrideZero => 1,
        }
    }

    /// Additional output coefficients the randomness must hide.
    #[must_use]
    pub const fn coefficients(self) -> usize {
        match self {
            Self::None => 0,
            Self::StrideZero => 64,
        }
    }
}

/// Published image and further outputs hidden by one randomness vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiddenImage {
    /// Published image rank (output ring elements).
    pub rows: usize,
    /// Ring dimension of the image and of each randomness column.
    pub ring_dim: usize,
    /// Field modulus profile of the image coefficients.
    pub modulus: SisModulusProfileId,
    /// Further outputs the same randomness must hide.
    pub hidden: HiddenRows,
}

/// Uniform balanced alphabet `[-2^(log_basis-1), 2^(log_basis-1) - 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DigitAlphabet {
    /// Base-two logarithm of the digit base.
    pub log_basis: u32,
}

/// Fewest whole blinding ring columns whose entropy is at least
/// `(image.rows * image.ring_dim + image.hidden.coefficients()) * ceil(log₂ q)
/// + 2λ + 8` bits.
///
/// Each column contains `image.ring_dim` independent uniform digits from
/// `alphabet`. Each commitment slice draws its own randomness of this size.
///
/// Two-universality requires every nonzero digit-ring difference to be a
/// unit. For the profile's prime `q ≡ 2k + 1 (mod 4k)`, Lyubashevsky–Seiler
/// Corollary 1.2 applies when the ring dimension and `k > 1` are powers of
/// two, the dimension is at least `k`, and the largest coefficient difference
/// `2^log_basis - 1` is strictly below `q^(1/k) / sqrt(k)`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when the profile lacks a hiding rule,
/// the dimension or digit alphabet fails the short-difference prerequisite,
/// [`HiddenRows::StrideZero`] is paired with `ring_dim < 64`, `log_basis` is
/// outside `1..=8`, or the size overflows.
pub fn blinding_cols_for(image: HiddenImage, alphabet: DigitAlphabet) -> Result<usize, AkitaError> {
    if !(1..=8).contains(&alphabet.log_basis) {
        return Err(AkitaError::InvalidSetup(
            "hiding randomness needs log_basis in 1..=8".into(),
        ));
    }
    let q = image.modulus.modulus();
    // Q32 and Q64 are 5 mod 8. Q128Offset6A23801F is 33 mod 64.
    let k = match image.modulus {
        SisModulusProfileId::Q32Offset99 | SisModulusProfileId::Q64Offset59 => 2,
        SisModulusProfileId::Q128Offset6A23801F => 16,
        SisModulusProfileId::Q128Offset275 => {
            return Err(AkitaError::InvalidSetup(
                "hiding randomness is not defined for Q128Offset275".into(),
            ));
        }
    };
    if !image.ring_dim.is_power_of_two() || (image.ring_dim as u128) < k {
        return Err(AkitaError::InvalidSetup(format!(
            "LS18 hiding requires a power-of-two ring dimension at least {k} for {}",
            image.modulus.name(),
        )));
    }
    match image.hidden {
        HiddenRows::None => {}
        HiddenRows::StrideZero => {
            let required = image.hidden.coefficients();
            if image.ring_dim < required {
                return Err(AkitaError::InvalidSetup(format!(
                    "StrideZero hiding requires ring dimension at least {required}, got {}",
                    image.ring_dim,
                )));
            }
        }
    }
    let max_difference = (1u128 << alphabet.log_basis) - 1;
    // Compare (sqrt(k) * max_difference)^k with q using integer arithmetic.
    // If the power overflows u128, it already exceeds q.
    let short_difference = (k * max_difference * max_difference)
        .checked_pow((k / 2) as u32)
        .is_some_and(|power| power < q);
    if !short_difference {
        return Err(AkitaError::InvalidSetup(format!(
            "digit difference {max_difference} fails the strict LS18 short-unit bound for {}",
            image.modulus.name(),
        )));
    }
    let overflow = || AkitaError::InvalidSetup("hiding randomness size overflows usize".into());
    let coefficients = checked::mul_add(image.rows, image.ring_dim, image.hidden.coefficients())
        .ok_or_else(overflow)?;
    let needed = checked::mul_add(
        coefficients,
        image.modulus.field_bits() as usize,
        2 * HIDING_SECURITY_BITS + HIDING_SLACK_BITS,
    )
    .ok_or_else(overflow)?;
    let per_column =
        checked::product([image.ring_dim, alphabet.log_basis as usize]).ok_or_else(overflow)?;
    checked::div_ceil(needed, per_column).ok_or_else(overflow)
}

#[cfg(test)]
mod tests;
