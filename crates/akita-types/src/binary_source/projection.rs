//! Profile-selected residual bounds: seven P128 projections or P64 quotients.
//! The legacy sign-magnitude wire encoding is available only for P128.

use akita_challenges::{BinaryChallengeProfile, BinaryScalarRing, FoldChallengeDistribution};
use akita_error::{checked, AkitaError};
use akita_params::binary_setup::{BinaryFieldProfile, BINARY_SETUP_P64};
use akita_params::sis::checked_balanced_digit_representable_bounds;
use akita_transcript::{ProofChannel, ProtocolSiteId, SITE_FAMILY_ROOT_STATEMENT};

use super::{
    BINARY_RESPONSE_INTERVAL, BINARY_SOURCE_Q, CANONICAL_IMAGE_WINDOW, ENFORCED_IMAGE_WINDOW,
};

pub const BINARY_PROJECTION_COUNT: usize = 7;
/// Signed bytes of one projection message whenever `U_J < 2^95`: the only
/// width admitted for sources whose columns fit one A block of at most
/// 65536 ring rows, as before block rows (`specs/binary-source-block-rows.md`).
pub const BINARY_PROJECTION_BYTES: usize = 12;
/// Widest admitted projection message, `U_J < 2^103`: block rows above
/// `2^28` carriers (96..99 bits at `2^29..2^32`, one polynomial).
pub const BINARY_PROJECTION_MAX_BYTES: usize = 13;
const MAGNITUDE_LIMIT: u128 = 1u128 << 95;

/// Widest admitted projection message of a source whose columns have
/// `column_ring_rows` ring rows: twelve bytes up to one A block of 65536
/// rows (the stage-one envelope, which also caps the polynomial count),
/// thirteen above it.
pub fn binary_projection_max_bytes(column_ring_rows: usize) -> usize {
    if column_ring_rows <= super::BINARY_A_BLOCK_RING_ROWS {
        BINARY_PROJECTION_BYTES
    } else {
        BINARY_PROJECTION_MAX_BYTES
    }
}

/// Enforced residual envelope and profile-selected exact-lift admission.
/// A quotient selection has no projection messages or encoding-based owner cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryResidualBounds {
    residual_bound: u128,
    projection_bound: u128,
    rank: usize,
    polynomials: usize,
    residual_rows: usize,
    quotient: Option<BinaryQuotientBounds>,
}

impl BinaryResidualBounds {
    /// Frozen q28 selected geometry. This only checks the exact integer
    /// projection envelope; transcript admission belongs to its owning path.
    pub fn selected_q28() -> Result<Self, AkitaError> {
        use akita_params::layout::selected_response::{ROOT_PROJECTION_BOUND, ROOT_RESIDUAL_BOUND};
        if ROOT_PROJECTION_BOUND >= 1u128 << 111
            || ROOT_PROJECTION_BOUND
                .checked_mul(2)
                .is_none_or(|n| n >= u128::MAX - 274)
        {
            return Err(AkitaError::InvalidSetup(
                "selected projection envelope".into(),
            ));
        }
        Ok(Self {
            residual_bound: ROOT_RESIDUAL_BOUND,
            projection_bound: ROOT_PROJECTION_BOUND,
            rank: 6,
            polynomials: 1,
            residual_rows: 6,
            quotient: None,
        })
    }
    /// Admit geometry only when `2 U_J < P` and `U_J < 2^95` (twelve-byte
    /// messages).
    ///
    /// `L_R = 972 m B_A B_Z + C Gamma B_T`, where the trinomial
    /// coefficient kernel has maximum absolute row sum 972 and `m` is the
    /// width of A (the ring rows of one A block). Each projection spans
    /// `a = rank * owners * 648` coefficients in A-owner-major order, and
    /// `U_J = (q-1) * a * L_R`. The other bounds are the canonical centered
    /// matrix interval, enforced response interval, challenge multiplication
    /// operator norm, and enforced image interval.
    pub fn new(
        source_rows: usize,
        columns: usize,
        rank: usize,
        polynomials: usize,
        proof_modulus: u128,
    ) -> Result<Self, AkitaError> {
        Self::with_max_projection_bytes(
            source_rows,
            columns,
            rank,
            polynomials,
            proof_modulus,
            BINARY_PROJECTION_BYTES,
        )
    }

    /// [`Self::new`] with messages of up to `max_bytes` signed bytes
    /// ([`binary_projection_max_bytes`]): `2 U_J < P` and
    /// `U_J < 2^(8 max_bytes - 1)`. The message width follows from `U_J`
    /// ([`Self::projection_bytes`]).
    pub fn with_max_projection_bytes(
        source_rows: usize,
        columns: usize,
        rank: usize,
        polynomials: usize,
        proof_modulus: u128,
        max_bytes: usize,
    ) -> Result<Self, AkitaError> {
        let overflow = || AkitaError::InvalidInput("binary projection bound overflow".into());
        if source_rows == 0 || columns == 0 || rank == 0 || polynomials == 0 {
            return Err(AkitaError::InvalidInput(
                "binary projection geometry must be nonempty".into(),
            ));
        }
        if !(BINARY_PROJECTION_BYTES..=BINARY_PROJECTION_MAX_BYTES).contains(&max_bytes) {
            return Err(AkitaError::InvalidInput(
                "binary projection width outside twelve or thirteen bytes".into(),
            ));
        }
        checked::product([source_rows, 648]).ok_or_else(overflow)?;
        checked::product([columns, 648]).ok_or_else(overflow)?;
        let residual_rows = checked::product([rank, polynomials]).ok_or_else(overflow)?;
        let coefficients = checked::product([residual_rows, 648]).ok_or_else(overflow)?;
        let residual_bound = residual_bound(source_rows, columns)?;
        let projection_bound = u128::from(BINARY_SOURCE_Q - 1)
            .checked_mul(coefficients as u128)
            .and_then(|x| x.checked_mul(residual_bound))
            .ok_or_else(overflow)?;
        if projection_bound >= 1u128 << (8 * max_bytes - 1)
            || projection_bound.checked_mul(2).ok_or_else(overflow)? >= proof_modulus
        {
            return Err(AkitaError::InvalidInput(format!(
                "binary projection requires 2 U_J < P and U_J < 2^{}",
                8 * max_bytes - 1
            )));
        }
        Ok(Self {
            residual_bound,
            projection_bound,
            rank,
            polynomials,
            residual_rows,
            quotient: None,
        })
    }

    /// Select coefficientwise quotient admission without the P128 wire cap;
    /// P128 projections are admitted up to `max_projection_bytes`
    /// ([`binary_projection_max_bytes`]).
    pub fn for_profile(
        source_rows: usize,
        columns: usize,
        rank: usize,
        polynomials: usize,
        profile: BinaryFieldProfile,
        max_projection_bytes: usize,
    ) -> Result<Self, AkitaError> {
        if profile == BinaryFieldProfile::P128 {
            return Self::with_max_projection_bytes(
                source_rows,
                columns,
                rank,
                polynomials,
                profile.modulus(),
                max_projection_bytes,
            );
        }
        if rank != 3 || polynomials == 0 {
            return Err(AkitaError::InvalidInput(
                "p64 residuals require rank three and owners".into(),
            ));
        }
        let residual_rows = checked::product([rank, polynomials])
            .filter(|&rows| checked::product([rows, 648]).is_some())
            .ok_or(AkitaError::InvalidProof)?;
        let quotient = BinaryQuotientBounds::new(source_rows, columns)?;
        Ok(Self {
            residual_bound: quotient.residual_bound,
            projection_bound: 0,
            rank,
            polynomials,
            residual_rows,
            quotient: Some(quotient),
        })
    }

    pub fn quotient(&self) -> Option<&BinaryQuotientBounds> {
        self.quotient.as_ref()
    }

    /// No J rows or y messages exist in the quotient profile.
    pub fn projection_count(&self) -> usize {
        if self.quotient.is_some() {
            0
        } else {
            BINARY_PROJECTION_COUNT
        }
    }

    pub fn residual_bound(&self) -> u128 {
        self.residual_bound
    }
    pub fn projection_bound(&self) -> u128 {
        self.projection_bound
    }

    /// Signed bytes of one projection message: twelve (95 magnitude bits)
    /// whenever `U_J < 2^95`, else thirteen (the admission caps `U_J` below
    /// `2^103`); thirteen for every default block row `2^29..2^32`.
    pub fn projection_bytes(&self) -> usize {
        if self.projection_bound < MAGNITUDE_LIMIT {
            BINARY_PROJECTION_BYTES
        } else {
            // Magnitude bits plus one sign bit.
            (u128::BITS - self.projection_bound.leading_zeros() + 1).div_ceil(8) as usize
        }
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn polynomials(&self) -> usize {
        self.polynomials
    }
    /// Number of rank rows across all polynomials, in polynomial-major order.
    pub fn residual_rows(&self) -> usize {
        self.residual_rows
    }
}

/// Full accepted residual envelope shared by both field profiles.
fn residual_bound(source_rows: usize, columns: usize) -> Result<u128, AkitaError> {
    let overflow = || AkitaError::InvalidInput("binary residual bound overflow".into());
    if source_rows == 0 || columns == 0 {
        return Err(AkitaError::InvalidInput(
            "empty binary residual geometry".into(),
        ));
    }
    checked::product([source_rows, 648]).ok_or_else(overflow)?;
    checked::product([columns, 648]).ok_or_else(overflow)?;
    let challenge = BinaryChallengeProfile::bounded_weight(
        BinaryScalarRing::Cyclotomic243,
        FoldChallengeDistribution::BinaryRoot.weight(),
    )?;
    let gamma = u128::from(challenge.multiplication_linf_operator_bound());
    let matrix_bound = u128::from(CANONICAL_IMAGE_WINDOW.0.unsigned_abs());
    let response_bound = u128::from(BINARY_RESPONSE_INTERVAL.0.unsigned_abs());
    let image_bound = u128::from(ENFORCED_IMAGE_WINDOW.0.unsigned_abs());
    let residual_bound = 972u128
        .checked_mul(source_rows as u128)
        .and_then(|x| x.checked_mul(matrix_bound))
        .and_then(|x| x.checked_mul(response_bound))
        .zip(
            (columns as u128)
                .checked_mul(gamma)
                .and_then(|x| x.checked_mul(image_bound)),
        )
        .and_then(|(a, b)| a.checked_add(b))
        .ok_or_else(overflow)?;
    Ok(residual_bound)
}

/// Coefficient lift and the minimal complete balanced base-eight quotient depth.
/// Soundness uses the full negative reach, including malicious accepted digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryQuotientBounds {
    pub residual_bound: u128,
    pub quotient_floor: u128,
    pub digits: usize,
    pub positive_reach: u128,
    pub quotient_bound: u128,
    pub no_wrap_bound: u128,
}

impl BinaryQuotientBounds {
    pub fn new(source_rows: usize, columns: usize) -> Result<Self, AkitaError> {
        let bad = || AkitaError::InvalidInput("binary quotient lift admission failed".into());
        let residual_bound = residual_bound(source_rows, columns)?;
        let quotient_floor = residual_bound / u128::from(BINARY_SOURCE_Q);
        let mut digits = 1usize;
        let (quotient_bound, positive_reach) = loop {
            let (negative, positive) = checked_balanced_digit_representable_bounds(3, digits);
            let positive = positive.ok_or_else(bad)?;
            if positive >= quotient_floor {
                break (negative.ok_or_else(bad)?, positive);
            }
            digits = digits.checked_add(1).ok_or_else(bad)?;
        };
        let no_wrap_bound = quotient_bound
            .checked_mul(u128::from(BINARY_SOURCE_Q))
            .and_then(|bound| bound.checked_add(residual_bound))
            .ok_or_else(bad)?;
        if no_wrap_bound >= u128::from(BINARY_SETUP_P64) {
            return Err(bad());
        }
        Ok(Self {
            residual_bound,
            quotient_floor,
            digits,
            positive_reach,
            quotient_bound,
            no_wrap_bound,
        })
    }
}

/// Encode one bounded multiple of q as little-endian sign-magnitude of
/// [`BinaryResidualBounds::projection_bytes`] bytes (95 magnitude bits for
/// twelve). The high bit is the sign; zero has its sign bit clear.
pub fn encode_binary_projection(
    value: i128,
    bounds: &BinaryResidualBounds,
) -> Result<Vec<u8>, AkitaError> {
    if bounds.quotient().is_some() {
        return Err(AkitaError::InvalidProof);
    }
    let bytes = encode_projection::<BINARY_PROJECTION_MAX_BYTES>(
        value,
        bounds.projection_bound(),
        BINARY_SOURCE_Q,
        bounds.projection_bytes(),
    )?;
    Ok(bytes
        .get(..bounds.projection_bytes())
        .ok_or(AkitaError::InvalidProof)?
        .to_vec())
}

/// Selected 111-bit magnitude and one sign bit, bounded and divisible by q28.
pub fn encode_selected_projection(value: i128) -> Result<[u8; 14], AkitaError> {
    encode_projection::<14>(
        value,
        akita_params::layout::selected_response::ROOT_PROJECTION_BOUND,
        268_433_353,
        14,
    )
}

/// Sign-magnitude in the low `width <= N` bytes of an `N`-byte buffer; the
/// rest stays zero.
fn encode_projection<const N: usize>(
    value: i128,
    bound: u128,
    modulus: u32,
    width: usize,
) -> Result<[u8; N], AkitaError> {
    if !(1..=16).contains(&N)
        || !(1..=N).contains(&width)
        || value.unsigned_abs() > bound
        || value.unsigned_abs() >= (1u128 << (8 * width - 1))
        || value % i128::from(modulus) != 0
    {
        return Err(AkitaError::InvalidProof);
    }
    let mut bytes = [0; N];
    bytes
        .get_mut(..width)
        .ok_or(AkitaError::InvalidProof)?
        .copy_from_slice(
            value
                .unsigned_abs()
                .to_le_bytes()
                .get(..width)
                .ok_or_else(|| AkitaError::Internal("binary projection encoding width".into()))?,
        );
    if value < 0 {
        *bytes.get_mut(width - 1).ok_or(AkitaError::InvalidProof)? |= 0x80;
    }
    Ok(bytes)
}

/// Decode one canonical, bounded multiple of q, rejecting negative zero.
pub fn decode_binary_projection(
    bytes: &[u8],
    bounds: &BinaryResidualBounds,
) -> Result<i128, AkitaError> {
    if bounds.quotient().is_some() {
        return Err(AkitaError::InvalidProof);
    }
    decode_projection(
        bytes,
        bounds.projection_bound(),
        BINARY_SOURCE_Q,
        bounds.projection_bytes(),
    )
}
/// Decode the same exact sign-magnitude layout used by the selected wire.
pub fn decode_selected_projection(bytes: &[u8]) -> Result<i128, AkitaError> {
    decode_projection(
        bytes,
        akita_params::layout::selected_response::ROOT_PROJECTION_BOUND,
        268_433_353,
        14,
    )
}
fn decode_projection(
    bytes: &[u8],
    bound: u128,
    modulus: u32,
    width: usize,
) -> Result<i128, AkitaError> {
    if !(1..=16).contains(&width) || bytes.len() != width {
        return Err(AkitaError::InvalidProof);
    }
    let mut magnitude_bytes = [0; 16];
    magnitude_bytes
        .get_mut(..width)
        .ok_or(AkitaError::InvalidProof)?
        .copy_from_slice(bytes);
    let last = magnitude_bytes
        .get_mut(width - 1)
        .ok_or(AkitaError::InvalidProof)?;
    let negative = *last & 0x80 != 0;
    *last &= 0x7f;
    let magnitude = u128::from_le_bytes(magnitude_bytes);
    if magnitude > bound
        || (negative && magnitude == 0)
        || !magnitude.is_multiple_of(u128::from(modulus))
    {
        return Err(AkitaError::InvalidProof);
    }
    let value = i128::try_from(magnitude).map_err(|_| AkitaError::InvalidProof)?;
    Ok(if negative { -value } else { value })
}

/// Exchange all seven signed values before sampling any output batching scalar.
/// Verifier callers supply seven zero placeholders, which the channel replaces.
pub fn binary_projection_values(
    channel: &mut impl ProofChannel,
    bounds: &BinaryResidualBounds,
    values: &[i128; BINARY_PROJECTION_COUNT],
) -> Result<[i128; BINARY_PROJECTION_COUNT], AkitaError> {
    if bounds.quotient().is_some() {
        return Err(AkitaError::InvalidInput(
            "quotient profile has no projection messages".into(),
        ));
    }
    akita_transcript::public_bytes(
        channel,
        ProtocolSiteId {
            family: SITE_FAMILY_ROOT_STATEMENT,
            stage: 6,
            ..ProtocolSiteId::default()
        },
        b"binary exact divisibility values",
    )?;
    let mut received = [0; BINARY_PROJECTION_COUNT];
    for (value, received) in values.iter().zip(&mut received) {
        let mut bytes = encode_binary_projection(*value, bounds)?;
        channel.exchange(bytes.as_mut_slice())?;
        *received = decode_binary_projection(&bytes, bounds)?;
    }
    Ok(received)
}

#[cfg(test)]
#[path = "projection_tests.rs"]
mod tests;
