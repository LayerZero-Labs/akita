//! Weak-binding collision norms (Hachi paper, Lemma 7) and the folded-witness
//! bound, per witness role.
//!
//! [`collision_bound`] maps the bound a fold proves on a `B` or `D` opening to
//! the collision its key must cover, and [`rounded_up_collision_bound`] rounds
//! it to the audited bucket ready to feed [`super::ajtai_key::min_secure_rank`].
//! The folded witness `z` is decomposed (not Ajtai-committed), so it has no
//! SIS bucket.

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;

use super::ajtai_key::{
    ceil_supported_linf_bound, SisMatrixRole, SisModulusProfileId, SisSecurityPolicyId,
    SisTableDigest,
};
use super::decomposition_digits::balanced_digit_interval_diameter;
#[cfg(test)]
use super::decomposition_digits::{balanced_digit_abs_max, num_digits_for_linf_cap};
use super::l2_table::{sis_l2_table_key_for_collision_sq, SisL2TableDigest};
use crate::layout::digit_math::isqrt_ceil;
use crate::layout::segment_bound::SegmentBound;
use crate::signed_digit::balanced_digit_abs;

pub use super::fold_linf_cap::{
    rademacher_proxy_variance, FoldWitnessLinfCapConfig, FOLD_LINF_GRIND_TARGET_ACCEPT_PROB_DEN,
    FOLD_LINF_GRIND_TARGET_ACCEPT_PROB_NUM,
};

/// Norm bound on a SIS collision: the price a matrix key is audited against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleSisBound {
    /// Coefficient-`L∞` collision bound.
    Linf(u128),
    /// Squared `L2` bound on the complete scalar collision vector.
    L2Squared(u128),
}

impl ScheduleSisBound {
    /// Whether a key priced at `self` binds every collision within `required`.
    ///
    /// Bounds in different norms are incomparable, so they never cover each
    /// other.
    #[must_use]
    pub fn covers(self, required: Self) -> bool {
        match (self, required) {
            (Self::Linf(priced), Self::Linf(required))
            | (Self::L2Squared(priced), Self::L2Squared(required)) => priced >= required,
            (Self::Linf(_), Self::L2Squared(_)) | (Self::L2Squared(_), Self::Linf(_)) => false,
        }
    }
}

/// Norm of the worst binding collision of a `B` or `D` commitment whose
/// openings each satisfy `bound`. **Every `B` and `D` key of a fold schedule
/// is priced by this map:** the planner builds keys from it, and the audit and
/// the precommitted-group admission check keys against it.
///
/// Two accepted openings of one commitment differ by a SIS solution, so the
/// collision is the largest difference of two vectors the bound admits. A
/// balanced digit in base `b` lies in `[-b/2, b/2 - 1]`, so two digits differ
/// by at most `b - 1`. Two vectors of squared norm at most `C` differ by
/// squared norm at most `(√C + √C)² = 4C`. No fold challenge enters a `B` or
/// `D` collision, so this map takes none.
///
/// The `A` matrix is not priced here. Its collision comes from the
/// weak-binding lemma and depends on the fold challenge and on how the
/// response is recomposed from digits and chunks, which
/// [`rounded_up_role_a_inf_norm`] and
/// [`role_a_collision_l2_sq_for_response_bound`] own.
///
/// Returns `None` on overflow.
#[must_use]
pub fn collision_bound(bound: SegmentBound) -> Option<ScheduleSisBound> {
    match bound {
        SegmentBound::DigitRange { log_basis } => 1u128
            .checked_shl(log_basis)?
            .checked_sub(1)
            .map(ScheduleSisBound::Linf),
        SegmentBound::L2Squared { cap } => cap.checked_mul(4).map(ScheduleSisBound::L2Squared),
    }
}

/// [`collision_bound`] of `bound`, rounded up to the audited table ladder
/// of a `role` matrix: the smallest price a key of that matrix may carry.
///
/// Returns `None` when no audited key can carry that price: the collision
/// overflows `u128`, or no `role` cell of the `table_digest` table in its
/// norm covers it at `(sis_modulus_profile, ring_dimension)`. The result does not say which,
/// because every caller handles both alike: the planner drops the candidate,
/// and the audit and the admission checks refuse the row.
///
/// `table_digest` names the coefficient-`L∞` table and `l2_table_digest` the
/// Euclidean one, whose cells serve every role
/// ([`sis_l2_table_key_for_collision_sq`]); a caller passes its policy's
/// digest for each, so a key and its price name one table.
///
/// Extension seam: projected L2 norm check (#538). Its ring-32 outer and
/// opening table is the only `table_digest` other than
/// `SisTableDigest::CURRENT`, and its `B` and `D` keys are the only ones
/// priced in the Euclidean norm.
#[must_use]
pub fn rounded_up_collision_bound(
    policy: SisSecurityPolicyId,
    table_digest: SisTableDigest,
    l2_table_digest: SisL2TableDigest,
    sis_modulus_profile: SisModulusProfileId,
    role: SisMatrixRole,
    ring_dimension: usize,
    bound: SegmentBound,
) -> Option<ScheduleSisBound> {
    match collision_bound(bound)? {
        ScheduleSisBound::Linf(linf) => ceil_supported_linf_bound(
            policy,
            table_digest,
            sis_modulus_profile,
            role,
            ring_dimension as u32,
            linf,
        )
        .map(ScheduleSisBound::Linf),
        ScheduleSisBound::L2Squared(collision_l2_sq) => sis_l2_table_key_for_collision_sq(
            policy,
            l2_table_digest,
            sis_modulus_profile,
            u32::try_from(ring_dimension).ok()?,
            collision_l2_sq,
        )
        .map(|key| ScheduleSisBound::L2Squared(key.collision_l2_sq)),
    }
}

/// Weak-binding lemma physical coefficient-`L∞` norm bound:
/// `2 * challenge_l1_norm * z_inf_norm`.
///
/// Both inputs are physical ring coefficient vectors at this boundary. A
/// logical extension-field to physical-ring embedding factor therefore does
/// not belong in this formula.
pub fn weak_binding_inf_norm(challenge_l1_norm: u128, z_inf_norm: u128) -> Option<u128> {
    2u128
        .checked_mul(challenge_l1_norm)?
        .checked_mul(z_inf_norm)
}

/// Complete A-role collision price for two accepted folded responses.
///
/// Both the fold challenge and the raw response may differ between two valid
/// openings. Their exact symmetric difference intervals contribute one factor
/// of two each; [`weak_binding_inf_norm`] contributes the lemma's outer factor
/// of two.
pub fn role_a_collision_inf_norm_for_response_bound(
    challenge_l1_norm: u128,
    response_linf_bound: u128,
) -> Option<u128> {
    weak_binding_inf_norm(
        challenge_l1_norm.checked_mul(2)?,
        response_linf_bound.checked_mul(2)?,
    )
}

/// Complete A-role collision price for the exact difference of two accepted
/// folded responses.
///
/// `response_difference_linf` is the diameter of the accepted coefficient
/// interval, so it already accounts for both responses and must not be doubled
/// again. The fold challenges may still differ, contributing the remaining
/// factor of two before applying [`weak_binding_inf_norm`].
pub fn role_a_collision_inf_norm_for_response_difference(
    challenge_l1_norm: u128,
    response_difference_linf: u128,
) -> Option<u128> {
    weak_binding_inf_norm(challenge_l1_norm.checked_mul(2)?, response_difference_linf)
}

/// Complete physical squared-`L2` A-role collision bound for two accepted
/// folded responses.
///
/// If each response has squared norm at most `response_l2_sq_bound`, the same
/// extraction factors as [`role_a_collision_inf_norm_for_response_bound`]
/// bound the collision length by `8 * challenge_operator_bound * ||z||_2`.
/// The challenge bound is either its deterministic L1 norm or a
/// verifier-enforced multiplication-operator threshold. Squaring that scale
/// gives `64 * challenge_operator_bound^2 * response_l2_sq_bound`.
///
/// The response bound covers the complete physical coefficient vector across
/// every A-matrix input row. No embedding or matrix-width factor is applied.
#[must_use]
pub fn role_a_collision_l2_sq_for_response_bound(
    challenge_operator_bound: u128,
    response_l2_sq_bound: u128,
) -> Option<u128> {
    64u128
        .checked_mul(challenge_operator_bound.checked_mul(challenge_operator_bound)?)?
        .checked_mul(response_l2_sq_bound)
}

/// Checked squared Euclidean norm of centered physical coefficients.
#[must_use]
pub fn checked_centered_l2_sq<T: Copy + Into<i64>>(values: &[T]) -> Option<u128> {
    values.iter().try_fold(0u128, |sum, &value| {
        let magnitude = u128::from(value.into().unsigned_abs());
        magnitude
            .checked_mul(magnitude)
            .and_then(|square| sum.checked_add(square))
    })
}

/// Largest raw folded-response `L∞` bound fitting an A-role collision bucket.
///
/// This is the exact integer inverse of
/// [`role_a_collision_inf_norm_for_response_bound`].
pub fn max_response_linf_for_role_a_collision(
    collision_linf_capacity: u128,
    challenge_l1_norm: u128,
) -> Option<u128> {
    let price_per_unit = role_a_collision_inf_norm_for_response_bound(challenge_l1_norm, 1)?;
    collision_linf_capacity.checked_div(price_per_unit)
}

/// Signed-`i16` coefficient limit of the terminal `z` wire encoding of an
/// `I16` group.
///
/// `I16` terminal `z` segments decode through `i16::try_from` and reject as
/// `InvalidProof` above this magnitude, so a certified Linf cap larger than
/// this is not a usable cap. This limit is independent of the SIS capacity.
/// An `I32` group decodes within its own bound (`TerminalCoeffWidth::I32`).
pub const TERMINAL_RESPONSE_WIRE_LINF_LIMIT: u128 = i16::MAX as u128;

/// The certified terminal-response `L∞` cap. **This is the only implementation.**
///
/// Two independent properties bound a terminal folded response, and every
/// caller must apply both:
///
/// 1. The A-role weak-binding bound for the matrix's *selected* SIS bucket. A
///    larger bucket that the same rank incidentally supports is unused schedule
///    slack, so the selected `coeff_linf_bound` is the input rather than the
///    rank.
/// 2. The terminal wire's [`TERMINAL_RESPONSE_WIRE_LINF_LIMIT`] representation
///    limit.
///
/// `fold_challenge_config` **must be the config of the group being bounded**,
/// not of the fold that receives it. A multi-group terminal fold can admit
/// groups whose challenge families differ, and pricing one group's response
/// against another's challenge mass is not a valid bound.
pub fn certified_terminal_response_linf_cap(
    inner_commit_matrix: &super::ajtai_key::InnerCommitMatrixParams,
    fold_challenge_config: &FoldChallengeDistribution,
) -> Result<u128, AkitaError> {
    // The cap below is priced for a matrix over the field. A matrix taken
    // modulo a small prime carries a table key as well, so it is refused
    // before the key is read.
    if inner_commit_matrix.commit_modulus().small_prime().is_some() {
        return Err(AkitaError::InvalidSetup(
            "terminal response requires an inner matrix over the field".to_string(),
        ));
    }
    let table_key = inner_commit_matrix.sis_table_key().ok_or_else(|| {
        AkitaError::InvalidSetup(
            "terminal response requires an L-infinity A-role matrix".to_string(),
        )
    })?;
    // Unreachable by construction: every `InnerCommitMatrixParams` constructor
    // pins `SisMatrixRole::Inner`. Retained as a cheap verifier-side invariant
    // assertion rather than removed, because it costs one comparison outside any
    // hot path and it states the requirement at the boundary that depends on it.
    if table_key.role != SisMatrixRole::Inner {
        return Err(AkitaError::InvalidSetup(
            "terminal response requires an A-role inner matrix".to_string(),
        ));
    }
    let challenge = FoldChallengeNorms::new(fold_challenge_config);
    let certified =
        max_response_linf_for_role_a_collision(table_key.coeff_linf_bound, challenge.l1_norm)
            .filter(|&limit| limit > 0)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "terminal inner matrix cannot certify a nonzero folded response".to_string(),
                )
            })?;
    Ok(certified.min(TERMINAL_RESPONSE_WIRE_LINF_LIMIT))
}

/// A-role committed-level coefficient-`L∞` collision bucket for one exact
/// verifier-accepted fold digit depth.
///
/// Prices the effective folded witness
/// `z_sum = Σ_j z^(j) = Σ_i c_i·s_i` in the L∞ MSIS table. Lemma 7 bounds the
/// extracted kernel by challenge mass; stage-1 digit membership accepts every
/// balanced `δ_fold`-digit string independently in each response chunk. Binding
/// compares two accepted responses, so one chunk's exact coefficient difference
/// envelope is [`balanced_digit_interval_diameter`], not twice the asymmetric
/// single-response envelope [`crate::sis::balanced_digit_abs_max`]. The shared A rows act on
/// the sum of all `num_response_chunks` responses, so their difference envelope
/// is the per-chunk diameter times `num_response_chunks`. MSIS accounting prices
/// the weak-binding collision `2 · c_bar · delta_z_sum`, where
/// `c_bar = 2 · challenge.l1_norm`, then selects the smallest audited A cell
/// that covers that exact target.
///
/// Returns `None` on overflow or when no audited collision cell covers the
/// target for `(sis_modulus_profile, ring_dimension)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn rounded_up_role_a_inf_norm(
    policy: SisSecurityPolicyId,
    table_digest: SisTableDigest,
    sis_modulus_profile: SisModulusProfileId,
    d: usize,
    log_basis_response: u32,
    fold_challenge_config: &FoldChallengeDistribution,
    fold_decomposed_digits: usize,
    num_response_chunks: usize,
) -> Option<u128> {
    let challenge = FoldChallengeNorms::new(fold_challenge_config);
    if log_basis_response == 0 || fold_decomposed_digits == 0 || num_response_chunks == 0 {
        return None;
    }
    let response_difference_bound =
        balanced_digit_interval_diameter(log_basis_response, fold_decomposed_digits)
            .checked_mul(num_response_chunks as u128)?;
    let collision_linf = role_a_collision_inf_norm_for_response_difference(
        challenge.l1_norm,
        response_difference_bound,
    )?;
    ceil_supported_linf_bound(
        policy,
        table_digest,
        sis_modulus_profile,
        SisMatrixRole::Inner,
        d as u32,
        collision_linf,
    )
}

/// Effective fold-round challenge `(||c||_inf, ||c||_1)` for `beta_inf` sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FoldChallengeNorms {
    /// Effective challenge L∞ norm `||c||_inf`.
    pub infinity_norm: u128,
    /// Effective challenge L1 norm `||c||_1` (the paper's `ω`).
    pub l1_norm: u128,
}

impl FoldChallengeNorms {
    /// Build the `beta_inf` envelope norms for one fold level from its config.
    #[inline]
    #[must_use]
    pub fn new(fold_challenge_config: &FoldChallengeDistribution) -> Self {
        Self {
            infinity_norm: fold_challenge_config.infinity_norm() as u128,
            l1_norm: fold_challenge_config.l1_norm() as u128,
        }
    }
}

/// Per-row committed-witness `(||s||_inf, ||s||_1)` for one fold level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FoldWitnessNorms {
    /// Witness L∞ norm `||s||_inf` (1 for one-hot, `b/2` for dense digits).
    infinity_norm: u128,
    /// Witness L1 norm `||s||_1 = nonzeros · ||s||_inf`.
    l1_norm: u128,
}

impl FoldWitnessNorms {
    /// Build an exact numeric honest-witness estimate for offline planning.
    #[inline]
    #[must_use]
    pub const fn new(infinity_norm: u128, l1_norm: u128) -> Self {
        Self {
            infinity_norm,
            l1_norm,
        }
    }

    /// Validate a nondegenerate numeric planning estimate.
    pub fn validate(self) -> Result<(), AkitaError> {
        if self.infinity_norm == 0 || self.l1_norm < self.infinity_norm {
            return Err(AkitaError::InvalidSetup(
                "fold witness norms require 0 < infinity_norm <= l1_norm".into(),
            ));
        }
        Ok(())
    }

    /// Witness L∞ norm `||s||_inf`.
    #[inline]
    #[must_use]
    pub fn infinity_norm(&self) -> u128 {
        self.infinity_norm
    }

    /// Witness L1 norm `||s||_1 = nonzeros · ||s||_inf`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub fn l1_norm(&self) -> u128 {
        self.l1_norm
    }

    /// Per-block committed witness `s` (`(||s||_inf, ||s||_1)`), used to derive
    /// the worst-case `‖z‖_inf` envelope `β_inf` on the fold sum `z = Σ c_i·s_i`.
    ///
    /// `||s||_inf = b/2 = 2^(log_basis-1)` and every ring coefficient may be
    /// nonzero. A zero `log_basis` takes `||s||_inf = 1`, the least norm
    /// [`Self::validate`] admits.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `2^(log_basis-1)` overflows
    /// `u128`.
    #[inline]
    pub fn bounded(log_basis: u32, ring_dimension: usize) -> Result<Self, AkitaError> {
        let infinity_norm = match log_basis {
            0 => 1,
            _ => balanced_digit_abs(log_basis).ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "balanced digit of log basis {log_basis} overflows u128"
                ))
            })?,
        };
        Ok(Self {
            infinity_norm,
            l1_norm: infinity_norm.saturating_mul(ring_dimension as u128),
        })
    }

    /// Per-block committed witness `s` whose every ring coefficient may be
    /// nonzero and is at most `coeff_abs` in absolute value:
    /// `||s||_inf = coeff_abs` and `||s||_1 = ring_dimension · coeff_abs`.
    #[inline]
    #[must_use]
    pub fn dense(coeff_abs: u64, ring_dimension: usize) -> Self {
        let infinity_norm = u128::from(coeff_abs);
        Self {
            infinity_norm,
            // Both factors are below `2^64`, so the product fits `u128`.
            l1_norm: infinity_norm * ring_dimension as u128,
        }
    }

    /// Sparse-binary witness with at most one nonzero per logical chunk.
    ///
    /// `||s||_inf = 1` and `||s||_1 = ceil(D / K)`.
    #[cfg(test)]
    #[inline]
    pub fn sparse_binary(ring_dimension: usize, chunk_size: usize) -> Result<Self, AkitaError> {
        if chunk_size == 0 || !chunk_size.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "sparse-binary fold witness chunk size must be a nonzero power of two".into(),
            ));
        }
        Ok(Self {
            infinity_norm: 1,
            l1_norm: (ring_dimension as u128).div_ceil(chunk_size as u128),
        })
    }
}

/// Test oracle for universal fold-l∞ digit sizing.
///
/// Returns `(decomposed_fold_digits, inf_norm_bound)`, where `inf_norm_bound` is
/// the honest-prover per-coefficient `‖z‖_inf` target.
///
/// # Errors
///
/// Propagates folded-witness bound / tail-bound setup errors.
#[cfg(test)]
pub(crate) fn fold_witness_digit_plan(
    num_live_blocks: usize,
    num_claims: usize,
    field_bits: u32,
    log_basis: u32,
    challenge: FoldChallengeNorms,
    witness: FoldWitnessNorms,
    cap_config: &FoldWitnessLinfCapConfig,
) -> Result<(usize, u128), AkitaError> {
    let (inf_norm_bound, _) =
        fold_witness_linf_cap(num_live_blocks, num_claims, challenge, witness, cap_config)?;
    let fold_decomposed_digits =
        super::num_digits_for_linf_cap(inf_norm_bound, field_bits, log_basis);
    Ok((fold_decomposed_digits, inf_norm_bound))
}

/// Worst-case negacyclic ring-product envelope for one folded response.
///
/// Each response coefficient is a signed sum of products `c_j * s_k` of
/// challenge and source coefficients, and the envelope bounds the sum of
/// their magnitudes. It therefore bounds every signed sum of distinct such
/// products, which is how a prover backend sizes its fold accumulators: the
/// CPU backend's `FoldAccumulatorRanges` (`akita-cpu-backend`,
/// `opaque/decompose_fold.rs`) holds only such sums under a kernel contract
/// stated there.
pub fn fold_witness_beta_inf(
    num_live_blocks: usize,
    num_claims: usize,
    challenge: FoldChallengeNorms,
    witness: FoldWitnessNorms,
) -> Result<u128, AkitaError> {
    if num_live_blocks == 0 || num_claims == 0 {
        return Err(AkitaError::InvalidSetup(
            "folded-witness geometry must be positive".to_string(),
        ));
    }
    let beta = challenge
        .infinity_norm
        .saturating_mul(witness.l1_norm)
        .min(challenge.l1_norm.saturating_mul(witness.infinity_norm))
        .checked_mul(num_claims as u128)
        .and_then(|value| value.checked_mul(num_live_blocks as u128))
        .ok_or_else(|| {
            AkitaError::InvalidSetup("folded-witness bound β overflows u128".to_string())
        })?;
    if beta == 0 {
        return Err(AkitaError::InvalidSetup(
            "folded-witness bound β = 0".to_string(),
        ));
    }
    Ok(beta)
}

/// Honest folded-response infinity-norm cap.
///
/// Terminal responses are encoded as raw centered integers, so their
/// completeness and codec sizing use this exact cap rather than a gadget
/// boundary selected for recursive witnesses.
pub fn fold_witness_linf_cap(
    num_live_blocks: usize,
    num_claims: usize,
    challenge: FoldChallengeNorms,
    witness: FoldWitnessNorms,
    cap_config: &FoldWitnessLinfCapConfig,
) -> Result<(u128, u128), AkitaError> {
    // Worst-case negacyclic ring-product L∞ of
    // `c · s` is `min(||c||_inf·||s||_1, ||c||_1·||s||_inf)`, so
    // `β_inf = num_claims · num_live_blocks · that min side`.
    let mut inf_norm_bound =
        fold_witness_beta_inf(num_live_blocks, num_claims, challenge, witness)?;
    let witness_linf_sq = witness
        .infinity_norm()
        .saturating_mul(witness.infinity_norm());
    let rademacher_inf_norm_bound = isqrt_ceil(rademacher_proxy_variance(
        num_live_blocks,
        num_claims,
        witness_linf_sq,
        cap_config,
    )?);
    inf_norm_bound = inf_norm_bound.min(rademacher_inf_norm_bound);
    Ok((inf_norm_bound, rademacher_inf_norm_bound))
}

#[cfg(test)]
mod tests {
    use super::super::ajtai_key::DEFAULT_SIS_SECURITY_POLICY;
    use super::*;

    #[test]
    fn digit_range_collision_is_the_alphabet_diameter() {
        // Balanced base-16 digits lie in [-8, 7], so two of them differ by at
        // most 15.
        assert_eq!(
            collision_bound(SegmentBound::DigitRange { log_basis: 4 }),
            Some(ScheduleSisBound::Linf(15))
        );
        assert_eq!(
            collision_bound(SegmentBound::DigitRange { log_basis: 128 }),
            None
        );
    }

    #[test]
    fn a_euclidean_collision_rounds_up_to_the_euclidean_table_bucket() {
        let round = |ring_dimension, cap| {
            rounded_up_collision_bound(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                SisL2TableDigest::CURRENT,
                SisModulusProfileId::Q128Offset6A23801F,
                SisMatrixRole::Outer,
                ring_dimension,
                SegmentBound::L2Squared { cap },
            )
        };
        // Two openings of squared norm at most 1000 differ by at most 4000,
        // which the table's power-of-two ladder rounds up to 4096.
        assert_eq!(round(64, 1000), Some(ScheduleSisBound::L2Squared(4096)));
        assert_eq!(
            round(32, 1 << 20),
            Some(ScheduleSisBound::L2Squared(1 << 22))
        );
        // The ladder ends at 2^84, and the table has no ring dimension 48.
        assert_eq!(round(64, 1 << 83), None);
        assert_eq!(round(48, 1000), None);
        assert_eq!(round(64, 0), None);
        // A key and its price name one table: no other Euclidean table prices.
        assert_eq!(
            rounded_up_collision_bound(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                SisL2TableDigest([0; 32]),
                SisModulusProfileId::Q128Offset6A23801F,
                SisMatrixRole::Outer,
                64,
                SegmentBound::L2Squared { cap: 1000 },
            ),
            None
        );
    }

    #[test]
    fn a_price_covers_only_bounds_of_its_own_norm_that_it_dominates() {
        assert!(ScheduleSisBound::Linf(7).covers(ScheduleSisBound::Linf(7)));
        assert!(!ScheduleSisBound::Linf(3).covers(ScheduleSisBound::Linf(7)));
        assert!(ScheduleSisBound::L2Squared(8).covers(ScheduleSisBound::L2Squared(4)));
        assert!(!ScheduleSisBound::L2Squared(8).covers(ScheduleSisBound::Linf(1)));
        assert!(!ScheduleSisBound::Linf(8).covers(ScheduleSisBound::L2Squared(1)));
    }

    #[test]
    fn physical_response_bound_uses_the_complete_difference_interval() {
        let challenge_l1 = 41;
        let response_bound = 7;
        let price = role_a_collision_inf_norm_for_response_bound(challenge_l1, response_bound)
            .expect("collision price");
        assert_eq!(price, 8 * challenge_l1 * response_bound);
        let unit_price = price / response_bound;
        assert_eq!(
            max_response_linf_for_role_a_collision(price + unit_price - 1, challenge_l1,),
            Some(response_bound)
        );
    }

    #[test]
    fn exact_response_difference_is_not_doubled_again() {
        let challenge_l1 = 51;
        let response_difference = (1u128 << 24) - 1;
        assert_eq!(
            role_a_collision_inf_norm_for_response_difference(challenge_l1, response_difference,),
            Some(4 * challenge_l1 * response_difference),
        );
    }

    #[test]
    fn l2_collision_scales_the_complete_physical_norm_once() {
        let challenge_l1 = 51u128;
        let response_l2_sq = 1u128 << 32;
        assert_eq!(
            role_a_collision_l2_sq_for_response_bound(challenge_l1, response_l2_sq),
            Some(64 * challenge_l1 * challenge_l1 * response_l2_sq),
        );
    }

    #[test]
    fn fold_witness_digit_plan_beta_picks_min_ring_product_side() {
        let beta = |c_inf, c_l1, s_inf, s_l1| {
            fold_witness_beta_inf(
                1,
                1,
                FoldChallengeNorms {
                    infinity_norm: c_inf,
                    l1_norm: c_l1,
                },
                FoldWitnessNorms {
                    infinity_norm: s_inf,
                    l1_norm: s_l1,
                },
            )
            .unwrap()
        };
        assert_eq!(beta(2, 8, 4, 10), 20);
        assert_eq!(beta(8, 2, 5, 1), 8);
    }

    #[test]
    fn fold_witness_digit_plan_prices_exact_live_blocks() {
        let challenge = FoldChallengeNorms {
            infinity_norm: 2,
            l1_norm: 8,
        };
        let witness = FoldWitnessNorms {
            infinity_norm: 4,
            l1_norm: 10,
        };
        let beta = |num_live_blocks| {
            fold_witness_beta_inf(num_live_blocks, 1, challenge, witness).unwrap()
        };

        assert_eq!(beta(5), 100);
        assert_eq!(beta(8), 160);
    }

    #[test]
    fn witness_block_l1_norm_chunks() {
        // Dense: ||s||_1 = D · b/2 = 64 · 4.
        assert_eq!(FoldWitnessNorms::bounded(3, 64).unwrap().l1_norm, 64 * 4);
        // one-hot single-chunk (K >= D): nonzeros = 1.
        assert_eq!(FoldWitnessNorms::sparse_binary(64, 64).unwrap().l1_norm, 1);
        // one-hot multi-chunk (K < D): nonzeros = ceil(D/K) = 8.
        assert_eq!(FoldWitnessNorms::sparse_binary(64, 8).unwrap().l1_norm, 8);
        assert!(FoldWitnessNorms::sparse_binary(64, 0).is_err());
        assert!(FoldWitnessNorms::sparse_binary(64, 3).is_err());
    }

    #[test]
    fn fold_witness_norm_levels() {
        // One-hot: ||s||_inf = 1. Dense: ||s||_inf = b/2 = 2^(lb-1), the same
        // at root and recursive (the committed witness is a balanced base-b
        // decomposition with digits in [-b/2, b/2-1] at every level).
        assert_eq!(
            FoldWitnessNorms::sparse_binary(64, 64)
                .unwrap()
                .infinity_norm,
            1
        );
        assert_eq!(FoldWitnessNorms::bounded(3, 64).unwrap().infinity_norm, 4); // 2^2
        assert_eq!(FoldWitnessNorms::bounded(5, 64).unwrap().infinity_norm, 16); // 2^4
        assert_eq!(FoldWitnessNorms::bounded(0, 64).unwrap().infinity_norm, 1);
        assert!(matches!(
            FoldWitnessNorms::bounded(129, 64),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn rounded_up_role_a_inf_norm_matches_certified_difference_envelope() {
        use crate::DecompositionParams;
        use akita_challenges::{
            FoldChallengeDistribution, D64_PRODUCTION_PM1_COUNT, D64_PRODUCTION_PM2_COUNT,
        };

        let fold_challenge_config =
            FoldChallengeDistribution::SignedSparse(akita_challenges::SparseChallengeConfig {
                count_pm1: D64_PRODUCTION_PM1_COUNT,
                count_pm2: D64_PRODUCTION_PM2_COUNT,
            });
        // One-hot committed root (`log_commit_bound == 1`); `log_open_bound`
        // sets `field_bits = 128` for a realistic digit plan.
        let decomposition = DecompositionParams {
            log_basis: 3,
            log_commit_bound: 1,
            log_open_bound: Some(128),
        };
        let (d, num_live_blocks, num_claims, inner_width) = (64usize, 2usize, 1usize, 2u64);

        // Recompute the Lemma-7 envelope from the same primitives the function wires.
        let challenge = FoldChallengeNorms::new(&fold_challenge_config);
        let witness = FoldWitnessNorms::sparse_binary(d, 64).unwrap();
        let cap_config = FoldWitnessLinfCapConfig::for_fold_coeffs(
            &fold_challenge_config,
            inner_width as usize * d,
        )
        .unwrap();
        let (delta_fold, _) = fold_witness_digit_plan(
            num_live_blocks,
            num_claims,
            decomposition.field_bits(),
            decomposition.log_basis,
            challenge,
            witness,
            &cap_config,
        )
        .unwrap();
        let response_difference =
            balanced_digit_interval_diameter(decomposition.log_basis, delta_fold);
        // Digit-certified weak-binding collision `4 · ω · delta_z`.
        let collision_linf = 4u128 * challenge.l1_norm * response_difference;
        let envelope = ceil_supported_linf_bound(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q32Offset99,
            SisMatrixRole::Inner,
            d as u32,
            collision_linf,
        )
        .unwrap();
        assert_eq!(
            rounded_up_role_a_inf_norm(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                SisModulusProfileId::Q32Offset99,
                d,
                decomposition.log_basis,
                &fold_challenge_config,
                delta_fold,
                1,
            )
            .unwrap(),
            envelope,
        );
        assert!(envelope >= collision_linf);
    }

    #[test]
    fn exact_response_diameter_uses_the_exact_collision_key() {
        let delta_fold = 6;
        for (d, profile, expected_collision) in [
            (128, SisModulusProfileId::Q128Offset6A23801F, 32_505_732),
            (1024, SisModulusProfileId::Q64Offset59, 16_777_152),
        ] {
            let challenge = FoldChallengeDistribution::production_for_ring_dim(d).unwrap();
            let exact_bucket = rounded_up_role_a_inf_norm(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                profile,
                d,
                3,
                &challenge,
                delta_fold,
                1,
            )
            .unwrap();
            assert_eq!(exact_bucket, expected_collision);

            let naive_symmetric_price = role_a_collision_inf_norm_for_response_bound(
                FoldChallengeNorms::new(&challenge).l1_norm,
                balanced_digit_abs_max(3, delta_fold),
            )
            .unwrap();
            assert!(naive_symmetric_price > exact_bucket);
        }
    }

    #[test]
    fn committed_fold_collision_prices_digit_envelope_not_honest_cap() {
        use crate::DecompositionParams;
        use akita_challenges::{
            FoldChallengeDistribution, D64_PRODUCTION_PM1_COUNT, D64_PRODUCTION_PM2_COUNT,
        };

        let fold_challenge_config =
            FoldChallengeDistribution::SignedSparse(akita_challenges::SparseChallengeConfig {
                count_pm1: D64_PRODUCTION_PM1_COUNT,
                count_pm2: D64_PRODUCTION_PM2_COUNT,
            });
        // One-hot committed root (`log_commit_bound == 1`).
        let decomposition = DecompositionParams {
            log_basis: 3,
            log_commit_bound: 1,
            log_open_bound: Some(128),
        };
        let (d, num_live_blocks, num_claims, inner_width) = (64usize, 4usize, 1usize, 2u64);

        let challenge = FoldChallengeNorms::new(&fold_challenge_config);
        let witness = FoldWitnessNorms::sparse_binary(d, 64).unwrap();
        let cap_config = FoldWitnessLinfCapConfig::for_fold_coeffs(
            &fold_challenge_config,
            inner_width as usize * d,
        )
        .unwrap();
        let (delta_fold, honest_cap) = fold_witness_digit_plan(
            num_live_blocks,
            num_claims,
            decomposition.field_bits(),
            decomposition.log_basis,
            challenge,
            witness,
            &cap_config,
        )
        .unwrap();
        let z_bound = balanced_digit_abs_max(decomposition.log_basis, delta_fold);
        assert!(
            z_bound >= honest_cap,
            "verifier envelope {z_bound} must cover honest cap {honest_cap}"
        );
        let digit_priced = rounded_up_role_a_inf_norm(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q64Offset59,
            d,
            decomposition.log_basis,
            &fold_challenge_config,
            delta_fold,
            1,
        )
        .unwrap();
        let cap_priced =
            role_a_collision_inf_norm_for_response_bound(challenge.l1_norm, honest_cap).unwrap();
        assert!(
            digit_priced > cap_priced,
            "digit-priced {digit_priced} must exceed honest-cap-priced {cap_priced}",
        );
    }

    #[test]
    fn fold_linf_digit_plan_uses_the_universal_tail_cap() {
        use crate::DecompositionParams;
        use akita_challenges::{
            FoldChallengeDistribution, D64_PRODUCTION_PM1_COUNT, D64_PRODUCTION_PM2_COUNT,
        };

        let fold_challenge_config =
            FoldChallengeDistribution::SignedSparse(akita_challenges::SparseChallengeConfig {
                count_pm1: D64_PRODUCTION_PM1_COUNT,
                count_pm2: D64_PRODUCTION_PM2_COUNT,
            });
        let challenge = FoldChallengeNorms::new(&fold_challenge_config);
        let witness = FoldWitnessNorms::bounded(3, 64).unwrap();
        let decomposition = DecompositionParams {
            log_basis: 3,
            log_commit_bound: 128,
            log_open_bound: None,
        };
        let cap_config =
            FoldWitnessLinfCapConfig::for_fold_coeffs(&fold_challenge_config, 128).unwrap();
        let (delta_fold, inf_norm_bound) = fold_witness_digit_plan(
            5,
            1,
            decomposition.field_bits(),
            decomposition.log_basis,
            challenge,
            witness,
            &cap_config,
        )
        .unwrap();
        // Recompute the cap independently: `t*` from the tail-bound config and
        // `β_inf` from the deterministic plan.
        let witness_linf_sq = witness
            .infinity_norm()
            .saturating_mul(witness.infinity_norm());
        let t_star =
            isqrt_ceil(rademacher_proxy_variance(5, 1, witness_linf_sq, &cap_config).unwrap());
        let beta = fold_witness_beta_inf(5, 1, challenge, witness).unwrap();
        let universal_cap = beta.min(t_star);
        let expected_digits = num_digits_for_linf_cap(
            universal_cap,
            decomposition.field_bits(),
            decomposition.log_basis,
        );
        assert_eq!(delta_fold, expected_digits);
        assert_eq!(inf_norm_bound, universal_cap);
    }

    #[test]
    fn committed_fold_collision_uses_num_digits_fold_verifier_bound() {
        use crate::DecompositionParams;
        use akita_challenges::{
            FoldChallengeDistribution, D64_PRODUCTION_PM1_COUNT, D64_PRODUCTION_PM2_COUNT,
        };

        let fold_challenge_config =
            FoldChallengeDistribution::SignedSparse(akita_challenges::SparseChallengeConfig {
                count_pm1: D64_PRODUCTION_PM1_COUNT,
                count_pm2: D64_PRODUCTION_PM2_COUNT,
            });
        // Dense recursive witness path (`is_root = false` ⇒ `is_onehot = false`).
        let decomposition = DecompositionParams {
            log_basis: 3,
            log_commit_bound: 128,
            log_open_bound: None,
        };
        let (d, num_live_blocks, num_claims, inner_width) = (64usize, 2usize, 1usize, 2u64);

        let challenge = FoldChallengeNorms::new(&fold_challenge_config);
        let witness = FoldWitnessNorms::bounded(decomposition.log_basis, d).unwrap();
        let cap_config = FoldWitnessLinfCapConfig::for_fold_coeffs(
            &fold_challenge_config,
            inner_width as usize * d,
        )
        .unwrap();
        let (delta_fold, _) = fold_witness_digit_plan(
            num_live_blocks,
            num_claims,
            decomposition.field_bits(),
            decomposition.log_basis,
            challenge,
            witness,
            &cap_config,
        )
        .unwrap();
        let response_difference =
            balanced_digit_interval_diameter(decomposition.log_basis, delta_fold);
        let priced = rounded_up_role_a_inf_norm(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q32Offset99,
            d,
            decomposition.log_basis,
            &fold_challenge_config,
            delta_fold,
            1,
        )
        .unwrap();
        assert_eq!(
            priced,
            ceil_supported_linf_bound(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                SisModulusProfileId::Q32Offset99,
                SisMatrixRole::Inner,
                d as u32,
                4 * challenge.l1_norm * response_difference
            )
            .unwrap(),
        );
    }

    #[test]
    fn role_a_collision_scales_with_the_number_of_response_chunks() {
        let d = 64;
        let log_basis = 3;
        let fold_digits = 2;
        let challenge = FoldChallengeDistribution::production_for_ring_dim(d).unwrap();
        let challenge_l1 = FoldChallengeNorms::new(&challenge).l1_norm;
        let per_chunk_difference = balanced_digit_interval_diameter(log_basis, fold_digits);

        for num_response_chunks in [1usize, 2, 4, 8] {
            let exact_collision = role_a_collision_inf_norm_for_response_difference(
                challenge_l1,
                per_chunk_difference * num_response_chunks as u128,
            )
            .unwrap();
            assert_eq!(
                rounded_up_role_a_inf_norm(
                    DEFAULT_SIS_SECURITY_POLICY,
                    SisTableDigest::CURRENT,
                    SisModulusProfileId::Q128Offset6A23801F,
                    d,
                    log_basis,
                    &challenge,
                    fold_digits,
                    num_response_chunks,
                ),
                ceil_supported_linf_bound(
                    DEFAULT_SIS_SECURITY_POLICY,
                    SisTableDigest::CURRENT,
                    SisModulusProfileId::Q128Offset6A23801F,
                    SisMatrixRole::Inner,
                    d as u32,
                    exact_collision,
                ),
            );
        }
        assert!(rounded_up_role_a_inf_norm(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            d,
            log_basis,
            &challenge,
            fold_digits,
            0,
        )
        .is_none());
        // A basis of `2^128` or more saturates the response difference, so no
        // audited cell covers it; the answer is `None`, not a shift panic.
        for log_basis in [128, u32::MAX] {
            assert!(rounded_up_role_a_inf_norm(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                SisModulusProfileId::Q128Offset6A23801F,
                d,
                log_basis,
                &challenge,
                fold_digits,
                1,
            )
            .is_none());
        }
    }
}
