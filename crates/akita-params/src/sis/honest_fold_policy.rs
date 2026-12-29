//! Offline honest-prover sizing policies for folded witnesses.
//!
//! These policies select an exact gadget depth for schedule generation. They
//! are not runtime protocol metadata and are never evaluated by the verifier.

use akita_challenges::SparseChallengeConfig;
use akita_error::{checked, AkitaError};

use super::fold_linf_cap::fold_witness_linf_one_shot_union_ln;
#[cfg(test)]
use super::onehot_source::{canonical_source_classes, SourceClass};
use super::onehot_source::{deterministic_convolution_cap, ln_upper, max_log_mgf_upper, round_up};
use super::{
    fold_witness_linf_cap, num_digits_for_linf_cap, FoldChallengeNorms, FoldWitnessLinfCapConfig,
    FoldWitnessNorms,
};
use crate::layout::digit_math::isqrt_ceil;

/// Failure probability a fold's digit range must meet for an honest prover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FoldFailureTarget {
    /// Sizing for a prover that retries: each policy's own per-attempt
    /// constant.
    PerAttempt,
    /// One shot: failure probability at most `2^-security_bits / masked_folds`
    /// for this fold, which the prover probes once.
    OneShot {
        security_bits: u32,
        masked_folds: u32,
    },
}

/// Exact candidate geometry supplied to an offline honest-fold policy.
#[derive(Clone, Copy, Debug)]
pub struct HonestFoldSizingQuery<'a> {
    pub ring_dimension: usize,
    /// Dimension in which the sparse fold challenge is sampled.
    pub challenge_dimension: usize,
    pub num_claims: usize,
    /// Exact live source rings per claim before block padding.
    pub num_live_ring_elements_per_claim: usize,
    pub num_live_blocks: usize,
    /// Source ring positions owned by one challenge block.
    pub num_positions_per_block: usize,
    /// Number of physical response windows emitted for this fold.
    pub num_chunks: usize,
    /// Digit planes per source ring after the selected inner decomposition.
    pub num_inner_digit_planes: usize,
    /// Total response coefficients across all windows and inner digit planes.
    pub num_fold_coeffs: usize,
    /// Exact source-plane norms after the selected inner decomposition.
    pub witness_norms: FoldWitnessNorms,
    /// Basis used to decompose the emitted folded response.
    pub log_basis_response: u32,
    pub challenge_config: &'a SparseChallengeConfig,
    pub failure_target: FoldFailureTarget,
}

impl<'a> HonestFoldSizingQuery<'a> {
    /// The query of a fold over `blocks` whose response has `width_s` rings
    /// per block in each of `num_chunks` windows of a `ring_dimension` ring.
    /// Each position has `num_inner_digit_planes` digit planes.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the response size overflows.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ring_dimension: usize,
        challenge_dimension: usize,
        num_claims: usize,
        blocks: crate::BlockGeometry,
        num_chunks: usize,
        num_inner_digit_planes: usize,
        width_s: usize,
        witness_norms: FoldWitnessNorms,
        log_basis_response: u32,
        challenge_config: &'a SparseChallengeConfig,
        failure_target: FoldFailureTarget,
    ) -> Result<Self, AkitaError> {
        let num_fold_coeffs = checked::product([width_s, ring_dimension, num_chunks])
            .ok_or_else(|| AkitaError::InvalidSetup("fold response width overflow".into()))?;
        Ok(Self {
            ring_dimension,
            challenge_dimension,
            num_claims,
            num_live_ring_elements_per_claim: blocks.live_ring_elements_per_claim,
            num_live_blocks: blocks.live_blocks,
            num_positions_per_block: blocks.positions_per_block,
            num_chunks,
            num_inner_digit_planes,
            num_fold_coeffs,
            witness_norms,
            log_basis_response,
            challenge_config,
            failure_target,
        })
    }
}

/// One group-owned offline rule for selecting its folded-witness digit depth.
pub trait HonestFoldPolicy {
    /// Return the final digit depth selected by the policy.
    fn num_digits_fold(&self, query: HonestFoldSizingQuery<'_>) -> Result<usize, AkitaError>;
}

/// Distribution-free sizing rule for balanced signed-digit witnesses.
///
/// The producer contract derives the query's worst digit-plane norms from its
/// declared bound and selected decomposition. This policy combines those norms
/// with the fold challenge; it does not reinterpret the source declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BalancedSignedDigitFoldPolicy {
    field_bits: u32,
}

impl BalancedSignedDigitFoldPolicy {
    /// Construct the distribution-free policy for one field width.
    #[must_use]
    pub const fn universal(field_bits: u32) -> Self {
        Self { field_bits }
    }

    fn universal_cap(&self, query: HonestFoldSizingQuery<'_>) -> Result<u128, AkitaError> {
        validate_query(query)?;
        let cap_config = match query.failure_target {
            // This policy is the frozen pre-chunking baseline. Preserve its
            // logical single-fold geometry even though the query reports every
            // physical response coefficient.
            FoldFailureTarget::PerAttempt => FoldWitnessLinfCapConfig::for_fold_coeffs(
                query.challenge_config,
                query.num_fold_coeffs / query.num_chunks,
            )?,
            // A one-shot union bound covers every physical coefficient.
            FoldFailureTarget::OneShot {
                security_bits,
                masked_folds,
            } => FoldWitnessLinfCapConfig::one_shot_for_fold_coeffs(
                query.challenge_config,
                query.num_fold_coeffs,
                security_bits,
                masked_folds,
            )?,
        };
        let (cap, _) = fold_witness_linf_cap(
            query.num_live_blocks,
            query.num_claims,
            FoldChallengeNorms::new(query.challenge_config),
            query.witness_norms,
            &cap_config,
        )?;
        Ok(cap)
    }

    fn digit_depth_for_cap(&self, cap: u128, log_basis: u32) -> usize {
        num_digits_for_linf_cap(cap, self.field_bits, log_basis)
    }
}

impl HonestFoldPolicy for BalancedSignedDigitFoldPolicy {
    fn num_digits_fold(&self, query: HonestFoldSizingQuery<'_>) -> Result<usize, AkitaError> {
        let cap = self.universal_cap(query)?;
        Ok(self.digit_depth_for_cap(cap, query.log_basis_response))
    }
}

/// Kernel-faithful canonical-source policy for unit one-hot root folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnitOneHotFoldPolicy {
    field_bits: u32,
    source_chunk_size: usize,
}

/// Canonical logical chunk size of the shipping unit one-hot representation.
pub const DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE: usize = 16;

impl UnitOneHotFoldPolicy {
    /// Construct a unit one-hot policy for one base/extension field profile.
    #[must_use]
    pub const fn canonical(field_bits: u32, source_chunk_size: usize) -> Self {
        Self {
            field_bits,
            source_chunk_size,
        }
    }

    /// Logical source chunk size covered by the unit one-hot contract.
    #[must_use]
    pub const fn source_chunk_size(self) -> usize {
        self.source_chunk_size
    }

    fn independent_challenge_groups(&self, query: HonestFoldSizingQuery<'_>) -> Option<usize> {
        let chunk_size = self.source_chunk_size;
        let max_groups_per_claim = if chunk_size <= query.ring_dimension
            || query.num_positions_per_block >= chunk_size / query.ring_dimension
        {
            query.num_live_blocks.div_ceil(query.num_chunks)
        } else {
            let rings_per_chunk = chunk_size / query.ring_dimension;
            let mut max_groups = 0usize;
            for window in 0..query.num_chunks {
                let start = window.checked_mul(query.num_live_blocks)? / query.num_chunks;
                let end = (window + 1).checked_mul(query.num_live_blocks)? / query.num_chunks;
                if start == end {
                    continue;
                }
                let final_block_is_partial = end == query.num_live_blocks
                    && !query
                        .num_live_ring_elements_per_claim
                        .is_multiple_of(query.num_positions_per_block);
                if final_block_is_partial {
                    let final_block_start =
                        (query.num_live_blocks - 1).checked_mul(query.num_positions_per_block)?;
                    let final_width = query
                        .num_live_ring_elements_per_claim
                        .checked_sub(final_block_start)?;
                    max_groups = max_groups.max(distinct_source_chunks_for_range(
                        start,
                        end,
                        0,
                        final_width,
                        query.num_positions_per_block,
                        rings_per_chunk,
                    )?);
                    if start + 1 < end && final_width < query.num_positions_per_block {
                        max_groups = max_groups.max(distinct_source_chunks_for_range(
                            start,
                            end - 1,
                            final_width,
                            query.num_positions_per_block,
                            query.num_positions_per_block,
                            rings_per_chunk,
                        )?);
                    }
                } else {
                    max_groups = max_groups.max(distinct_source_chunks_for_range(
                        start,
                        end,
                        0,
                        query.num_positions_per_block,
                        query.num_positions_per_block,
                        rings_per_chunk,
                    )?);
                }
            }
            max_groups
        };
        query.num_claims.checked_mul(max_groups_per_claim)
    }

    #[cfg(test)]
    fn source_classes(&self, query: HonestFoldSizingQuery<'_>) -> Option<Vec<SourceClass>> {
        canonical_source_classes(query.ring_dimension, self.source_chunk_size)
    }

    fn deterministic_cap(&self, query: HonestFoldSizingQuery<'_>) -> Option<u128> {
        let per_group = deterministic_convolution_cap(
            query.ring_dimension,
            self.source_chunk_size,
            query.challenge_config,
        )?;
        per_group.checked_mul(self.independent_challenge_groups(query)? as u128)
    }

    fn exact_threshold(&self, query: HonestFoldSizingQuery<'_>) -> Option<u128> {
        let FoldFailureTarget::PerAttempt = query.failure_target else {
            // `max_log_mgf_upper` assumes exchangeable challenge support
            // positions, which does not hold for the unfiltered colex-prefix
            // decoder. One-shot sizing instead uses the support-independent
            // sign tail bound, capped by the deterministic worst case.
            return None;
        };
        let cfg = query.challenge_config;
        if cfg.weight() > query.ring_dimension || query.ring_dimension == 0 {
            return None;
        }
        let groups = self.independent_challenge_groups(query)?;
        let worst_case = self.deterministic_cap(query)?;
        const MAX_EXACT_F64_INTEGER: usize = 1usize << 52;
        if groups > MAX_EXACT_F64_INTEGER || query.num_fold_coeffs > MAX_EXACT_F64_INTEGER {
            return None;
        }
        // For each exact power-of-two point, solve the Chernoff
        // inequality directly for the smallest admitted integer threshold:
        //
        //   2 N exp(m log M_X(lambda) - lambda t) <= 7/8.
        //
        // Every sampled lambda yields a valid upper bound under the
        // per-attempt model. Missing the true minimizer can therefore only
        // select a larger threshold, and the deterministic cap, which never
        // fails, bounds the result.
        let union_factor = round_up(round_up(16.0 * query.num_fold_coeffs as f64) / 7.0);
        let union_log = ln_upper(union_factor)?;
        let mut best = worst_case;
        for exponent in -12i32..=2 {
            let lambda = 2f64.powi(exponent);
            let log_mgf = max_log_mgf_upper(
                query.ring_dimension,
                self.source_chunk_size,
                query.challenge_dimension,
                cfg,
                exponent,
            )?;
            let numerator = round_up(round_up(groups as f64 * log_mgf) + union_log);
            let required = round_up(numerator / lambda).ceil();
            if required.is_finite() && required > 0.0 {
                best = best.min(required as u128);
            }
        }
        Some(best.max(1))
    }

    fn digit_depth_for_cap(&self, cap: u128, log_basis: u32) -> usize {
        num_digits_for_linf_cap(cap, self.field_bits, log_basis)
    }

    /// Support-independent Rademacher tail cap for one-shot unit one-hot folds.
    ///
    /// Conditioned on any fixed challenge support (no position-exchangeability
    /// assumption needed for the unfiltered colex-prefix decoder), the low `w`
    /// bits of each sampled challenge are independent uniform Rademacher `±1`
    /// signs. Each ring element of dimension `D` and chunk size `K` has at most
    /// `m = (D / K).max(1)` nonzeros (each `1`), so one independent challenge
    /// group contributes at most `4 * pm2_hits + pm1_hits` to the conditional
    /// variance proxy `sigma^2`, where `pm2_hits = min(m, count_pm2)` and
    /// `pm1_hits = min(m - pm2_hits, count_pm1)`. Summing across all
    /// `independent_challenge_groups` independent groups gives a Hoeffding/
    /// sub-Gaussian tail `t*` for failure target `2^-security_bits / masked_folds`
    /// over all `num_fold_coeffs` physical response coefficients, bounded above
    /// by the worst-case `deterministic_cap`.
    fn one_shot_rademacher_cap(
        &self,
        query: HonestFoldSizingQuery<'_>,
        security_bits: u32,
        masked_folds: u32,
    ) -> Result<u128, AkitaError> {
        let det_cap = self.deterministic_cap(query).ok_or_else(|| {
            AkitaError::InvalidSetup(
                "unit one-hot source geometry is unsupported or overflows".into(),
            )
        })?;
        let groups = self.independent_challenge_groups(query).ok_or_else(|| {
            AkitaError::InvalidSetup(
                "unit one-hot source geometry is unsupported or overflows".into(),
            )
        })? as u128;
        let max_nonzeros_per_ring = (query.ring_dimension / self.source_chunk_size).max(1);
        let pm2_hits = max_nonzeros_per_ring.min(query.challenge_config.count_pm2);
        let pm1_hits = max_nonzeros_per_ring
            .saturating_sub(pm2_hits)
            .min(query.challenge_config.count_pm1);
        let per_group_l2_sq = (pm2_hits as u128)
            .checked_mul(4)
            .and_then(|value| value.checked_add(pm1_hits as u128))
            .ok_or_else(|| {
                AkitaError::InvalidSetup("unit one-hot per-group l2 bound overflows u128".into())
            })?;
        if groups == 0 || per_group_l2_sq == 0 {
            return Ok(det_cap.max(1));
        }
        let ln_term = fold_witness_linf_one_shot_union_ln(
            query.num_fold_coeffs as u128,
            security_bits,
            masked_folds,
        )?;
        let Some(t_sq) = 2u128
            .checked_mul(groups)
            .and_then(|value| value.checked_mul(per_group_l2_sq))
            .and_then(|value| value.checked_mul(ln_term))
        else {
            return Ok(det_cap.max(1));
        };
        Ok(isqrt_ceil(t_sq).min(det_cap).max(1))
    }
}

/// Maximum number of distinct logical K-chunks reached by one response row.
///
/// This branch is used only for `P < K/D`, so as `q` varies over the supplied
/// interval the starting residue crosses at most one logical chunk boundary.
fn distinct_source_chunks_for_range(
    block_start: usize,
    block_end: usize,
    q_start: usize,
    q_end: usize,
    positions_per_block: usize,
    rings_per_chunk: usize,
) -> Option<usize> {
    if block_start >= block_end || q_start >= q_end {
        return Some(0);
    }
    let block_delta = (block_end - block_start - 1).checked_mul(positions_per_block)?;
    let quotient = block_delta / rings_per_chunk;
    let remainder = block_delta % rings_per_chunk;
    let crosses_extra_chunk = if remainder == 0 {
        false
    } else {
        let first_ring = block_start
            .checked_mul(positions_per_block)?
            .checked_add(q_start)?;
        let first_residue = first_ring % rings_per_chunk;
        let residue_interval_len = q_end - q_start;
        let residue_end = first_residue.checked_add(residue_interval_len)?;
        residue_end > rings_per_chunk - remainder
    };
    quotient
        .checked_add(1)?
        .checked_add(usize::from(crosses_extra_chunk))
}

impl HonestFoldPolicy for UnitOneHotFoldPolicy {
    fn num_digits_fold(&self, query: HonestFoldSizingQuery<'_>) -> Result<usize, AkitaError> {
        validate_query(query)?;
        if self.source_chunk_size == 0 || !self.source_chunk_size.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "unit one-hot source chunk size must be a nonzero power of two".into(),
            ));
        }
        if query.num_inner_digit_planes != 1 {
            return Err(AkitaError::InvalidSetup(
                "unit one-hot fold sizing requires exactly one inner digit plane".into(),
            ));
        }
        let cap = match query.failure_target {
            FoldFailureTarget::PerAttempt => self
                .exact_threshold(query)
                .or_else(|| self.deterministic_cap(query))
                .ok_or_else(|| {
                    AkitaError::InvalidSetup(
                        "unit one-hot source geometry is unsupported or overflows".into(),
                    )
                })?,
            FoldFailureTarget::OneShot {
                security_bits,
                masked_folds,
            } => self.one_shot_rademacher_cap(query, security_bits, masked_folds)?,
        }
        .max(1);
        Ok(self.digit_depth_for_cap(cap, query.log_basis_response))
    }
}

/// Cloneable offline policy value used by generated-family enumeration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HonestFoldPolicySpec {
    BalancedSignedDigit(BalancedSignedDigitFoldPolicy),
    UnitOneHot(UnitOneHotFoldPolicy),
}

impl HonestFoldPolicy for HonestFoldPolicySpec {
    fn num_digits_fold(&self, query: HonestFoldSizingQuery<'_>) -> Result<usize, AkitaError> {
        match self {
            Self::BalancedSignedDigit(policy) => policy.num_digits_fold(query),
            Self::UnitOneHot(policy) => policy.num_digits_fold(query),
        }
    }
}

fn validate_query(query: HonestFoldSizingQuery<'_>) -> Result<(), AkitaError> {
    if query.ring_dimension == 0
        || query.challenge_dimension == 0
        || query.num_claims == 0
        || query.num_live_ring_elements_per_claim == 0
        || query.num_live_blocks == 0
        || query.num_positions_per_block == 0
        || query.num_chunks == 0
        || query.num_inner_digit_planes == 0
        || query.num_fold_coeffs == 0
        || query.log_basis_response == 0
    {
        return Err(AkitaError::InvalidSetup(
            "honest fold sizing requires positive geometry and basis".to_string(),
        ));
    }
    if query.num_live_blocks
        != query
            .num_live_ring_elements_per_claim
            .div_ceil(query.num_positions_per_block)
    {
        return Err(AkitaError::InvalidSetup(
            "honest fold block geometry is inconsistent with the live source length".into(),
        ));
    }
    if !query
        .ring_dimension
        .is_multiple_of(query.challenge_dimension)
    {
        return Err(AkitaError::InvalidSetup(
            "honest fold challenge dimension must divide the ambient ring dimension".into(),
        ));
    }
    query.witness_norms.validate()?;
    let expected_fold_coeffs = checked::product([
        query.num_chunks,
        query.num_inner_digit_planes,
        query.num_positions_per_block,
        query.ring_dimension,
    ])
    .ok_or_else(|| AkitaError::InvalidSetup("honest fold response size overflow".into()))?;
    if query.num_fold_coeffs != expected_fold_coeffs {
        return Err(AkitaError::InvalidSetup(
            "honest fold coefficient count must equal chunks * inner digit planes * positions per block * ring dimension"
                .into(),
        ));
    }
    if let FoldFailureTarget::OneShot { masked_folds, .. } = query.failure_target {
        if masked_folds == 0 {
            return Err(AkitaError::InvalidSetup(
                "one-shot fold sizing requires at least one masked fold".to_string(),
            ));
        }
        if query.log_basis_response <= 1 {
            return Err(AkitaError::InvalidSetup(
                "one-shot fold sizing requires log_basis_response >= 2 to represent positive coefficients"
                    .to_string(),
            ));
        }
    }
    query
        .challenge_config
        .validate_for_ring_dim(query.challenge_dimension)
        .map_err(|message| AkitaError::InvalidSetup(message.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query<'a>(
        challenge: &'a SparseChallengeConfig,
        ring_dimension: usize,
        blocks: usize,
        positions_per_block: usize,
    ) -> HonestFoldSizingQuery<'a> {
        HonestFoldSizingQuery {
            ring_dimension,
            challenge_dimension: ring_dimension,
            num_claims: 1,

            num_live_ring_elements_per_claim: blocks * positions_per_block,
            num_positions_per_block: positions_per_block,
            num_live_blocks: blocks,

            num_chunks: 1,
            num_inner_digit_planes: 1,
            num_fold_coeffs: positions_per_block * ring_dimension,
            witness_norms: FoldWitnessNorms::new(1, 1),
            log_basis_response: 3,
            challenge_config: challenge,
            failure_target: FoldFailureTarget::PerAttempt,
        }
    }

    #[test]
    fn fp128_nv36_drops_the_spurious_positions_per_block_multiplier() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(256).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(128, 256);
        let query = query(&challenge, 256, 4_096, 65_536);
        assert!(policy.exact_threshold(query).unwrap() <= 219);
        assert_eq!(policy.num_digits_fold(query).unwrap(), 3);
    }

    #[test]
    fn fp64_canonical_source_uses_the_existing_degree_one_bound() {
        let d256_challenge = SparseChallengeConfig::production_for_ring_dim(256).unwrap();
        let d512_challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(64, 256);
        for query in [
            query(&d256_challenge, 256, 256, 4_096),
            query(&d512_challenge, 512, 256, 8_192),
        ] {
            assert!(policy.exact_threshold(query).is_some());
            assert!(policy.num_digits_fold(query).is_ok());
        }
    }

    #[test]
    fn reduced_challenge_subring_never_underprices_the_ambient_population() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(32, 256);
        let mut packing = query(&challenge, 1_024, 64, 16);
        packing.challenge_dimension = 64;
        let ambient = HonestFoldSizingQuery {
            challenge_dimension: 1_024,
            ..packing
        };
        assert!(
            policy.exact_threshold(packing).unwrap() >= policy.exact_threshold(ambient).unwrap()
        );
    }

    #[test]
    fn every_chunk_to_ring_branch_uses_the_canonical_group_source() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(256).unwrap();
        for chunk_size in [16, 256, 512] {
            let direct = UnitOneHotFoldPolicy::canonical(128, chunk_size);
            let query = query(&challenge, 256, 8, 4);
            assert!(direct.exact_threshold(query).is_some());
        }
    }

    #[test]
    fn every_field_tier_uses_the_same_canonical_root_energy() {
        for field_bits in [32, 64, 128] {
            let source = crate::sis::CommittedSourceContract::try_new(
                crate::sis::CommittedSourceClass::UnitOneHot {
                    source_chunk_size: 256,
                },
                crate::DecompositionParams {
                    log_basis: 3,
                    log_commit_bound: 1,
                    log_open_bound: Some(field_bits),
                },
            )
            .unwrap();
            let norms = source.source_norms(3, 1, 256, 4_096).unwrap();
            assert_eq!((norms.l2_sq, norms.coefficient_sq_max), (16, 1));
        }
    }

    #[test]
    fn root_energy_matches_exhaustive_canonical_onehot_tables() {
        const D: usize = 8;
        for chunk_size in [4, 8] {
            let source = crate::sis::CommittedSourceContract::try_new(
                crate::sis::CommittedSourceClass::UnitOneHot {
                    source_chunk_size: chunk_size,
                },
                crate::DecompositionParams {
                    log_basis: 3,
                    log_commit_bound: 1,
                    log_open_bound: Some(32),
                },
            )
            .unwrap();
            let modeled = source.source_norms(3, 1, D, D).unwrap().l2_sq;
            let chunk_count = D / chunk_size;
            let choices_per_chunk = chunk_size + 1;
            let mut observed_max = 0u128;
            for mut choice_code in 0..choices_per_chunk.pow(chunk_count as u32) {
                let mut source = [0i8; D];
                for chunk in 0..chunk_count {
                    let choice = choice_code % choices_per_chunk;
                    choice_code /= choices_per_chunk;
                    if choice != chunk_size {
                        source[chunk * chunk_size + choice] = 1;
                    }
                }
                let energy = source.iter().try_fold(0u128, |sum, value| {
                    sum.checked_add(u128::from(value.unsigned_abs()).pow(2))
                });
                observed_max = observed_max.max(energy.expect("small energy"));
            }
            assert_eq!(modeled, observed_max);
        }
    }

    #[test]
    fn fp32_small_block_row_uses_canonical_chunk_occupancy() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(32, 256);
        let query = query(&challenge, 512, 8, 4);
        let source_classes = policy.source_classes(query).unwrap();
        assert_eq!(source_classes[0].nonzero_count, 2);
        assert_eq!(policy.independent_challenge_groups(query), Some(8));
    }

    #[test]
    fn k16_multiple_ones_per_ring_are_charged_canonically() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(32, 16);
        let query = query(&challenge, 512, 8, 4);
        let classes = policy.source_classes(query).unwrap();
        assert_eq!(classes, vec![SourceClass { nonzero_count: 32 }]);
        assert!(policy.deterministic_cap(query).is_some());
    }

    #[test]
    fn k_greater_than_d_counts_distinct_chunks_inside_each_window() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(128, 256);
        let query = HonestFoldSizingQuery {
            ring_dimension: 64,
            challenge_dimension: 64,
            num_claims: 1,

            num_live_ring_elements_per_claim: 8,
            num_positions_per_block: 1,
            num_live_blocks: 8,

            num_chunks: 2,
            num_inner_digit_planes: 1,
            num_fold_coeffs: 2 * 64,
            witness_norms: FoldWitnessNorms::new(1, 1),
            log_basis_response: 3,
            challenge_config: &challenge,
            failure_target: FoldFailureTarget::PerAttempt,
        };
        assert_eq!(policy.independent_challenge_groups(query), Some(1));
        assert!(policy.num_digits_fold(query).is_ok());
    }

    #[test]
    fn k_greater_than_d_handles_nondyadic_blocks_and_a_partial_final_block() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(128, 256);
        let query = HonestFoldSizingQuery {
            ring_dimension: 64,
            challenge_dimension: 64,
            num_claims: 1,

            num_live_ring_elements_per_claim: 8,
            num_positions_per_block: 3,
            num_live_blocks: 3,

            num_chunks: 1,
            num_inner_digit_planes: 1,
            num_fold_coeffs: 3 * 64,
            witness_norms: FoldWitnessNorms::new(1, 1),
            log_basis_response: 3,
            challenge_config: &challenge,
            failure_target: FoldFailureTarget::PerAttempt,
        };
        assert_eq!(policy.independent_challenge_groups(query), Some(2));
        assert!(policy.num_digits_fold(query).is_ok());
    }

    /// The one-shot target of a single-group fold at cut level 1: 136 bits
    /// over two masked folds.
    const ONE_SHOT: FoldFailureTarget = FoldFailureTarget::OneShot {
        security_bits: 136,
        masked_folds: 2,
    };

    /// Level 0 of `fp128_onehot_recursive final=36:1`: the one-hot root,
    /// folded with packing challenges in the 64-dimensional subring.
    fn headline_root(challenge: &SparseChallengeConfig) -> HonestFoldSizingQuery<'_> {
        HonestFoldSizingQuery {
            ring_dimension: 512,
            challenge_dimension: 64,
            num_claims: 1,
            num_live_ring_elements_per_claim: 1 << 27,
            num_positions_per_block: 1 << 15,
            num_live_blocks: 1 << 12,
            num_chunks: 1,
            num_inner_digit_planes: 1,
            num_fold_coeffs: (1 << 15) * 512,
            witness_norms: FoldWitnessNorms::new(1, 2),
            log_basis_response: 3,
            challenge_config: challenge,
            failure_target: ONE_SHOT,
        }
    }

    /// Level 1 of `fp128_onehot_recursive final=36:1`: a recursive fold of
    /// balanced base-8 digits.
    fn headline_level1(challenge: &SparseChallengeConfig) -> HonestFoldSizingQuery<'_> {
        HonestFoldSizingQuery {
            ring_dimension: 512,
            challenge_dimension: 512,
            num_claims: 1,
            num_live_ring_elements_per_claim: 329_469,
            num_positions_per_block: 8_192,
            num_live_blocks: 41,
            num_chunks: 1,
            num_inner_digit_planes: 1,
            num_fold_coeffs: 8_192 * 512,
            witness_norms: FoldWitnessNorms::bounded(3, 512),
            log_basis_response: 3,
            challenge_config: challenge,
            failure_target: ONE_SHOT,
        }
    }

    /// `2 sigma^2`, the sub-Gaussian scale of one response coefficient.
    fn two_sigma_sq(query: HonestFoldSizingQuery<'_>) -> u128 {
        let linf = query.witness_norms.infinity_norm();
        2 * (query.num_claims * query.num_live_blocks) as u128
            * query.challenge_config.challenge_l2_sq_max()
            * linf
            * linf
    }

    fn ceil_log2(x: u128) -> u128 {
        u128::from(128 - (x - 1).leading_zeros())
    }

    /// The balanced one-shot cap is the least integer `t` with
    /// `t^2 >= 2 sigma^2 L`, where
    /// `L = ceil((ceil(log2 2N) + security_bits + ceil(log2 masked_folds)) * 71/100)`
    /// and `N` counts every physical response coefficient, unless the
    /// deterministic envelope is smaller.
    #[test]
    fn one_shot_balanced_cap_is_the_least_meeting_the_closed_form() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let FoldFailureTarget::OneShot {
            security_bits,
            masked_folds,
        } = ONE_SHOT
        else {
            panic!("ONE_SHOT is a one-shot target");
        };
        let policy = BalancedSignedDigitFoldPolicy::universal(128);
        let level1 = headline_level1(&challenge);
        let chunked = HonestFoldSizingQuery {
            num_chunks: 2,
            num_fold_coeffs: 2 * level1.num_fold_coeffs,
            ..level1
        };
        for query in [level1, chunked] {
            let ln_term = (ceil_log2(2 * query.num_fold_coeffs as u128)
                + u128::from(security_bits)
                + ceil_log2(u128::from(masked_folds)))
                * 71;
            let required = two_sigma_sq(query) * ln_term.div_ceil(100);
            let cap = policy.universal_cap(query).unwrap();
            let envelope = crate::sis::fold_witness_beta_inf(
                query.num_live_blocks,
                query.num_claims,
                FoldChallengeNorms::new(query.challenge_config),
                query.witness_norms,
            )
            .unwrap();
            assert!(
                cap < envelope,
                "the tail bound, not the envelope, sets the cap"
            );
            assert!(cap * cap >= required && (cap - 1) * (cap - 1) < required);
        }
    }

    /// At the level 1 shape of the headline row, the one-shot digit range
    /// fails with probability at most `2^-136 / 2`, checked in exact rational
    /// arithmetic with `ln 2 < 6932/10000`.
    #[test]
    fn one_shot_headline_balanced_fold_meets_the_per_fold_target() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        assert_eq!((challenge.count_pm1, challenge.count_pm2), (19, 0));
        let query = headline_level1(&challenge);
        let digits = BalancedSignedDigitFoldPolicy::universal(128)
            .num_digits_fold(query)
            .unwrap();
        let (negative, positive) =
            crate::sis::balanced_digit_representable_bounds(query.log_basis_response, digits);
        let reach = negative.min(positive);
        // 2N exp(-reach^2 / 2 sigma^2) <= 2^-137
        //   <=  reach^2 >= 2 sigma^2 (log2(2N) + 137) ln 2.
        let log2_two_n = ceil_log2(2 * query.num_fold_coeffs as u128);
        assert!(reach * reach * 10_000 >= two_sigma_sq(query) * (log2_two_n + 137) * 6_932);
    }

    /// Per-attempt sizing keeps its frozen Chernoff threshold, while one-shot
    /// one-hot sizing uses the support-independent Rademacher sign tail cap
    /// bounded above by the deterministic worst-case cap.
    #[test]
    fn one_shot_headline_onehot_meets_rademacher_target() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        assert_eq!((challenge.count_pm1, challenge.count_pm2), (31, 10));
        let policy = UnitOneHotFoldPolicy::canonical(128, DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE);
        let one_shot = headline_root(&challenge);
        let per_attempt = HonestFoldSizingQuery {
            failure_target: FoldFailureTarget::PerAttempt,
            ..one_shot
        };
        assert_eq!(policy.exact_threshold(per_attempt), Some(2_254));
        assert_eq!(policy.exact_threshold(one_shot), None);

        let check_one_shot = |q: HonestFoldSizingQuery<'_>| {
            let FoldFailureTarget::OneShot {
                security_bits,
                masked_folds,
            } = q.failure_target
            else {
                panic!("expected OneShot");
            };
            let digits = policy.num_digits_fold(q).unwrap();
            let det_cap = policy.deterministic_cap(q).unwrap();
            let (negative, positive) =
                crate::sis::balanced_digit_representable_bounds(q.log_basis_response, digits);
            let reach = negative.min(positive);
            assert!(digits <= policy.digit_depth_for_cap(det_cap.max(1), q.log_basis_response));
            if reach < det_cap {
                let m = (q.ring_dimension / DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE).max(1);
                let pm2_hits = m.min(q.challenge_config.count_pm2);
                let pm1_hits = m.saturating_sub(pm2_hits).min(q.challenge_config.count_pm1);
                let per_group_l2_sq = 4 * pm2_hits as u128 + pm1_hits as u128;
                let groups = policy.independent_challenge_groups(q).unwrap() as u128;
                let bits = ceil_log2(2 * q.num_fold_coeffs as u128)
                    + u128::from(security_bits)
                    + ceil_log2(u128::from(masked_folds));
                assert!(
                    reach * reach * 10_000 >= 2 * groups * per_group_l2_sq * bits * 6_932,
                    "reach^2 failed 2^-({security_bits})/{masked_folds} bound"
                );
            }
        };

        check_one_shot(one_shot);

        // Also check D = 512, K = 16 (the non-exchangeable colex-prefix case).
        let challenge_512 = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let d512_one_shot = HonestFoldSizingQuery {
            failure_target: ONE_SHOT,
            ..query(&challenge_512, 512, 64, 16)
        };
        assert_eq!(policy.exact_threshold(d512_one_shot), None);
        check_one_shot(d512_one_shot);
    }

    #[test]
    fn one_shot_headline_onehot_uses_deterministic_cap() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        assert_eq!((challenge.count_pm1, challenge.count_pm2), (31, 10));
        let policy = UnitOneHotFoldPolicy::canonical(128, DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE);
        // At this failure target the deterministic cap is tighter than the
        // sign-tail bound for both challenge geometries below.
        let failure_target = FoldFailureTarget::OneShot {
            security_bits: u32::MAX,
            masked_folds: 2,
        };
        let one_shot = HonestFoldSizingQuery {
            failure_target,
            ..headline_root(&challenge)
        };
        let per_attempt = HonestFoldSizingQuery {
            failure_target: FoldFailureTarget::PerAttempt,
            ..one_shot
        };
        assert_eq!(policy.exact_threshold(per_attempt), Some(2_254));
        assert_eq!(policy.exact_threshold(one_shot), None);
        let det_cap = policy.deterministic_cap(one_shot).unwrap();
        assert_eq!(
            policy.num_digits_fold(one_shot).unwrap(),
            policy.digit_depth_for_cap(det_cap.max(1), one_shot.log_basis_response)
        );

        // Also check D = 512, K = 16 (the non-exchangeable colex-prefix case).
        let challenge_512 = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let d512_one_shot = HonestFoldSizingQuery {
            failure_target,
            ..query(&challenge_512, 512, 64, 16)
        };
        assert_eq!(policy.exact_threshold(d512_one_shot), None);
        let d512_det_cap = policy.deterministic_cap(d512_one_shot).unwrap();
        assert_eq!(
            policy.num_digits_fold(d512_one_shot).unwrap(),
            policy.digit_depth_for_cap(d512_det_cap.max(1), d512_one_shot.log_basis_response)
        );
    }

    /// At T = 2^21 and 2^22 with K=16, D=512, Subring(128) (39 polynomials, 16 blocks),
    /// the support-independent Rademacher tail keeps base-8 fold depth at 5 so
    /// n_a = 1 remains admissible without falling back to D = 256, n_a = 2.
    #[test]
    fn one_shot_k16_d512_large_trace_keeps_five_digits() {
        let challenge_128 = SparseChallengeConfig::production_for_ring_dim(128).unwrap();
        let policy = UnitOneHotFoldPolicy::canonical(128, DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE);
        for positions in [4096usize, 8192usize] {
            let live_blocks = 16usize;
            let blocks = crate::BlockGeometry::new(live_blocks * positions, positions, live_blocks);
            let q = HonestFoldSizingQuery::new(
                512,
                128,
                39,
                blocks,
                1,
                1,
                positions,
                FoldWitnessNorms::new(1, 32),
                3,
                &challenge_128,
                FoldFailureTarget::OneShot {
                    security_bits: 128,
                    masked_folds: 3,
                },
            )
            .unwrap();
            let digits = policy.num_digits_fold(q).unwrap();
            assert_eq!(digits, 5);
            let norm_a = crate::sis::rounded_up_role_a_inf_norm(
                crate::sis::DEFAULT_SIS_SECURITY_POLICY,
                crate::sis::SisTableDigest::CURRENT,
                crate::sis::SisModulusProfileId::Q128Offset6A23801F,
                512,
                3,
                &challenge_128,
                digits,
                1,
            );
            assert_eq!(norm_a, Some(4_063_108));
        }
    }

    #[test]
    fn balanced_sizing_rejects_undercounted_or_unaligned_fold_coeffs() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let policy = BalancedSignedDigitFoldPolicy::universal(128);
        let valid = HonestFoldSizingQuery {
            ring_dimension: 512,
            challenge_dimension: 512,
            num_claims: 1,
            num_live_ring_elements_per_claim: 47 * 8_192,
            num_positions_per_block: 8_192,
            num_live_blocks: 47,
            num_chunks: 1,
            num_inner_digit_planes: 1,
            num_fold_coeffs: 8_192 * 512,
            witness_norms: FoldWitnessNorms::bounded(3, 512),
            log_basis_response: 3,
            challenge_config: &challenge,
            failure_target: FoldFailureTarget::OneShot {
                security_bits: 128,
                masked_folds: 2,
            },
        };
        assert_eq!(policy.num_digits_fold(valid).unwrap(), 5);

        let undercounted = HonestFoldSizingQuery {
            num_fold_coeffs: 1,
            ..valid
        };
        assert!(matches!(
            policy.num_digits_fold(undercounted),
            Err(AkitaError::InvalidSetup(_))
        ));

        let unaligned = HonestFoldSizingQuery {
            num_fold_coeffs: valid.num_fold_coeffs + 1,
            ..valid
        };
        assert!(matches!(
            policy.num_digits_fold(unaligned),
            Err(AkitaError::InvalidSetup(_))
        ));

        // Multiple inner digit planes (here 2) remain valid for balanced folds.
        let two_inner_planes = HonestFoldSizingQuery {
            num_inner_digit_planes: 2,
            num_fold_coeffs: 2 * valid.num_fold_coeffs,
            ..valid
        };
        assert!(policy.num_digits_fold(two_inner_planes).is_ok());
    }

    #[test]
    fn one_shot_balanced_sizing_rejects_an_omitted_inner_digit_plane() {
        let challenge = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let policy = BalancedSignedDigitFoldPolicy::universal(128);
        let two_planes = HonestFoldSizingQuery {
            num_inner_digit_planes: 2,
            num_fold_coeffs: 2 * 8_192 * 512,
            witness_norms: FoldWitnessNorms::bounded(3, 512),
            failure_target: FoldFailureTarget::OneShot {
                security_bits: 128,
                masked_folds: 2,
            },
            ..query(&challenge, 512, 2_976, 8_192)
        };
        assert_eq!(policy.num_digits_fold(two_planes).unwrap(), 6);

        let missing_plane = HonestFoldSizingQuery {
            num_fold_coeffs: 8_192 * 512,
            ..two_planes
        };
        assert!(matches!(
            policy.num_digits_fold(missing_plane),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn one_shot_sizing_rejects_zero_masked_folds_and_base_two() {
        let balanced = BalancedSignedDigitFoldPolicy::universal(128);
        let one_hot = UnitOneHotFoldPolicy::canonical(128, DEFAULT_UNIT_ONEHOT_SOURCE_CHUNK_SIZE);

        let challenge_512 = SparseChallengeConfig::production_for_ring_dim(512).unwrap();
        let base_balanced = headline_level1(&challenge_512);
        let challenge_64 = SparseChallengeConfig::production_for_ring_dim(64).unwrap();
        let base_one_hot = headline_root(&challenge_64);

        let zero_folds_balanced = HonestFoldSizingQuery {
            failure_target: FoldFailureTarget::OneShot {
                security_bits: 136,
                masked_folds: 0,
            },
            ..base_balanced
        };
        let zero_folds_one_hot = HonestFoldSizingQuery {
            failure_target: FoldFailureTarget::OneShot {
                security_bits: 136,
                masked_folds: 0,
            },
            ..base_one_hot
        };
        assert!(balanced.num_digits_fold(zero_folds_balanced).is_err());
        assert!(one_hot.num_digits_fold(zero_folds_one_hot).is_err());

        let base_two_balanced = HonestFoldSizingQuery {
            log_basis_response: 1,
            ..base_balanced
        };
        let base_two_one_hot = HonestFoldSizingQuery {
            log_basis_response: 1,
            ..base_one_hot
        };
        assert!(balanced.num_digits_fold(base_two_balanced).is_err());
        assert!(one_hot.num_digits_fold(base_two_one_hot).is_err());
    }
}
