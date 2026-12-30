//! Statistical-hiding randomness sizing for commitment images.

use crate::{CommittedGroupParams, GroupOpenPhaseParams, SisModulusProfileId};
use akita_error::{checked, AkitaError};

/// Statistical security parameter λ for the leftover hash lemma.
const HIDING_SECURITY_BITS: usize = 128;

/// Slack bits added on top of `2λ` when sizing hiding randomness.
const HIDING_SLACK_BITS: usize = 8;

/// Further outputs hidden by the same randomness as the commitment image.
///
/// Every caller must select a variant explicitly. There is no default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenRows {
    /// Only the published commitment image is hidden.
    None,
    /// `count` additional rows on the randomness columns, each reduced to
    /// stride component zero with 64 base-field output coefficients (`1` for
    /// base-field claims, `2` for quadratic extensions).
    StrideZero(usize),
}

impl HiddenRows {
    /// Additional matrix rows that must be available in the public prefix.
    #[must_use]
    pub const fn rows(self) -> usize {
        match self {
            Self::None => 0,
            Self::StrideZero(count) => count,
        }
    }

    /// Additional output coefficients the randomness must hide, or `None`
    /// when the count overflows `usize`.
    #[must_use]
    pub const fn coefficients(self) -> Option<usize> {
        match self {
            Self::None => Some(0),
            Self::StrideZero(count) => count.checked_mul(64),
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
/// Returns [`AkitaError::InvalidSetup`] when the dimension or digit alphabet
/// fails the short-difference prerequisite, [`HiddenRows::StrideZero`] is
/// given zero rows or paired with `ring_dim < 64`, `log_basis` is outside `1..=8`, or the size
/// overflows.
pub fn blinding_cols_for(image: HiddenImage, alphabet: DigitAlphabet) -> Result<usize, AkitaError> {
    if !(1..=8).contains(&alphabet.log_basis) {
        return Err(AkitaError::InvalidSetup(
            "hiding randomness needs log_basis in 1..=8".into(),
        ));
    }
    let q = image.modulus.modulus();
    // Q32 and Q64 are 5 mod 8 (k = 2). Q128Offset6A23801F is 33 mod 64 (k = 16).
    let k: u128 = match image.modulus {
        SisModulusProfileId::Q32Offset99 | SisModulusProfileId::Q64Offset59 => 2,
        SisModulusProfileId::Q128Offset6A23801F => 16,
    };
    if !image.ring_dim.is_power_of_two() || (image.ring_dim as u128) < k {
        return Err(AkitaError::InvalidSetup(format!(
            "LS18 hiding requires a power-of-two ring dimension at least {k} for {}",
            image.modulus.name(),
        )));
    }
    let max_difference = (1u128 << alphabet.log_basis) - 1;
    // Compare (sqrt(k) * max_difference)^k = (k * max_difference^2)^(k/2) with q
    // using checked u128 arithmetic. If the power overflows u128, it exceeds q.
    let short_difference = k
        .checked_mul(max_difference)
        .and_then(|v| v.checked_mul(max_difference))
        .and_then(|v| v.checked_pow((k / 2) as u32))
        .is_some_and(|power| power < q);
    if !short_difference {
        return Err(AkitaError::InvalidSetup(format!(
            "digit difference {max_difference} fails the strict LS18 short-unit bound for {}",
            image.modulus.name(),
        )));
    }
    if let HiddenRows::StrideZero(count) = image.hidden {
        if count == 0 {
            return Err(AkitaError::InvalidSetup(
                "StrideZero hiding requires at least one row".into(),
            ));
        }
        if image.ring_dim < 64 {
            return Err(AkitaError::InvalidSetup(format!(
                "StrideZero hiding requires ring dimension at least 64, got {}",
                image.ring_dim,
            )));
        }
    }
    let overflow = || AkitaError::InvalidSetup("hiding randomness size overflows usize".into());
    let hidden_coefficients = image.hidden.coefficients().ok_or_else(overflow)?;
    let coefficients =
        checked::mul_add(image.rows, image.ring_dim, hidden_coefficients).ok_or_else(overflow)?;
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

/// Hiding-randomness columns for a commitment image of `rows` rings of
/// `ring_dim` coefficients that hides no further rows, drawn from the
/// balanced `2^log_basis` alphabet. Every B slice and D image of a
/// zero-knowledge schedule is sized this way.
///
/// # Errors
///
/// Returns the sizing errors of [`blinding_cols_for`].
pub fn image_blinding_cols(
    rows: usize,
    ring_dim: usize,
    modulus: SisModulusProfileId,
    log_basis: u32,
) -> Result<usize, AkitaError> {
    blinding_cols_for(
        HiddenImage {
            rows,
            ring_dim,
            modulus,
            hidden: HiddenRows::None,
        },
        DigitAlphabet { log_basis },
    )
}

/// Hiding-randomness columns of every B slice of `group`'s commitment.
///
/// The randomness hides one slice image and is drawn from the open alphabet
/// of the opening that consumes the commitment, the alphabet that level's
/// range check proves.
///
/// # Errors
///
/// Returns the sizing errors of [`blinding_cols_for`].
pub fn outer_blinding_cols(group: &GroupOpenPhaseParams) -> Result<usize, AkitaError> {
    let outer = &group.profile.outer.matrix;
    image_blinding_cols(
        outer.output_rank(),
        outer.ring_dimension(),
        outer.sis_modulus_profile(),
        group.opening.log_basis_open,
    )
}

/// Hiding-randomness columns of the D image `params`' level makes, drawn from
/// that level's open alphabet.
///
/// # Errors
///
/// Returns the sizing errors of [`blinding_cols_for`].
pub fn eval_blinding_cols(params: &CommittedGroupParams) -> Result<usize, AkitaError> {
    params.validate_group_topology()?;
    let open = params.open();
    image_blinding_cols(
        open.matrix.output_rank(),
        open.matrix.ring_dimension(),
        open.matrix.sis_modulus_profile(),
        open.digits.log_basis,
    )
}
