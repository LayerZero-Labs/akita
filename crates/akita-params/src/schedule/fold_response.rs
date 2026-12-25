//! Honest accepted fold responses of a schedule, checked against the integer
//! range a prover backend carries them in.

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;

use super::{CommittedSourceEncoding, FoldSchedule};
use crate::sis::balanced_digit_representable_bounds;
use crate::sis::{fold_witness_beta_inf, FoldChallengeNorms, FoldWitnessNorms};
use crate::{balanced_signed_digit_abs_bound, CommittedGroupParams, GroupOpenPhaseParams};

fn overflow() -> AkitaError {
    AkitaError::InvalidSetup("honest fold response bound overflows u128".into())
}

/// Worst-case `||z||_inf` of a response `z = sum c_{p,b} * s_{p,b}` over
/// `num_polynomials` polynomials and `live_blocks` blocks, whose source rows
/// `s` on a ring of dimension `ring_dimension` have coefficients at most
/// `source_coeff_abs` in absolute value.
fn response_abs(
    live_blocks: usize,
    num_polynomials: usize,
    challenge: &FoldChallengeDistribution,
    ring_dimension: usize,
    source_coeff_abs: u64,
) -> Result<u128, AkitaError> {
    let source = u128::from(source_coeff_abs);
    let source_l1 = source
        .checked_mul(ring_dimension as u128)
        .ok_or_else(overflow)?;
    fold_witness_beta_inf(
        live_blocks,
        num_polynomials,
        FoldChallengeNorms::new(challenge),
        FoldWitnessNorms::new(source, source_l1),
    )
}

fn group_response_abs(
    group: &GroupOpenPhaseParams,
    source_coeff_abs: u64,
) -> Result<u128, AkitaError> {
    response_abs(
        group.profile.blocks.live_blocks,
        group.profile.group.num_polynomials(),
        &group.opening.fold_challenge_config,
        group.profile.inner.matrix.ring_dimension(),
        source_coeff_abs,
    )
}

/// Balanced digit bound of `group`'s inner basis.
fn inner_digit_abs(group: &GroupOpenPhaseParams) -> Result<u64, AkitaError> {
    balanced_signed_digit_abs_bound(group.profile.inner.digits.log_basis).ok_or_else(|| {
        AkitaError::InvalidSetup("inner log basis has no signed-digit kernel".into())
    })
}

/// Coefficient bound of the committed source a fold reads, given the bound of
/// the witness its predecessor emitted.
///
/// The tensor subfield projection writes each committed coefficient as the sum
/// or the difference of at most two witness coefficients (see
/// `akita_types::pack_tensor_base_lift_i8_digits`).
fn committed_source_abs(
    encoding: CommittedSourceEncoding,
    witness_coeff_abs: u64,
) -> Result<u64, AkitaError> {
    match encoding {
        CommittedSourceEncoding::CanonicalCoefficientTable => Ok(witness_coeff_abs),
        CommittedSourceEncoding::TensorSubfieldProjection { .. } => witness_coeff_abs
            .checked_mul(2)
            .ok_or_else(|| AkitaError::InvalidSetup("committed source bound overflows".into())),
    }
}

impl CommittedGroupParams {
    /// Worst-case absolute coefficient of an honest response of each group of
    /// this fold.
    ///
    /// `predecessor_coeff_abs` is the [`Self::witness_coeff_abs`] of the fold
    /// whose witness this fold's own group commits, and `None` at the root,
    /// whose own group commits balanced digits of its inner basis. Every
    /// other group, a root precommitment or a setup prefix, commits such
    /// digits too.
    fn worst_group_responses(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<Vec<(&GroupOpenPhaseParams, u128)>, AkitaError> {
        let own = self.own_group();
        let own_source_abs = match predecessor_coeff_abs {
            Some(witness_coeff_abs) => {
                committed_source_abs(self.source_encoding, witness_coeff_abs)?
            }
            None => inner_digit_abs(own)?,
        };
        let mut responses = vec![(own, group_response_abs(own, own_source_abs)?)];
        for group in self.preceding_group_iter() {
            responses.push((group, group_response_abs(group, inner_digit_abs(group)?)?));
        }
        Ok(responses)
    }

    /// Largest absolute coefficient of a response of this fold that its
    /// honest prover can have accepted, over its groups.
    ///
    /// A group's accepted response is within both its worst case and the
    /// balanced range of `num_digits_fold` digits of its opening basis, which
    /// the fold acceptance check enforces on each chunk response. A chunked
    /// fold also carries the sum of its chunk responses.
    fn accepted_fold_response_abs(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<u128, AkitaError> {
        let num_chunks = self.witness_chunk.num_chunks.max(1) as u128;
        Ok(self
            .worst_group_responses(predecessor_coeff_abs)?
            .into_iter()
            .map(|(group, response_abs)| {
                let (negative, positive) = balanced_digit_representable_bounds(
                    group.log_basis_open(),
                    group.num_digits_fold(),
                );
                response_abs.min(negative.max(positive).saturating_mul(num_chunks))
            })
            .max()
            .unwrap_or(0))
    }
}

impl FoldSchedule {
    /// Reject a schedule in which an honest accepted fold response can exceed
    /// `capacity` in absolute value.
    ///
    /// Completeness only: the bound constrains the honest prover, not a
    /// dishonest one. A group's response is bounded by the worst-case
    /// ring-product envelope `sis::fold_witness_beta_inf`, the one the
    /// planner sizes responses with, and by the range the fold acceptance
    /// check admits. The envelope's source bound is the balanced digit bound
    /// of the inner basis for the root's groups and for a setup prefix, and
    /// the predecessor's [`CommittedGroupParams::witness_coeff_abs`] for a
    /// recursive fold's own group, doubled under the tensor subfield
    /// projection. A terminal response is accepted only within `i16`, so the
    /// terminal fold needs no check.
    ///
    /// A native root does not run the root fold checked here, and its first
    /// successor reads the native root's digits; `audit_native_root` keeps
    /// those within the root's witness bound, so the check stays
    /// conservative.
    ///
    /// A prover backend calls this with the largest magnitude it carries an
    /// accepted response in. The worst case alone is no limit: the CPU
    /// backend accumulates a response in narrow cells only where the same
    /// envelope certifies them, and exactly elsewhere. This is not part of
    /// [`Self::validate_structure`]: the verifier carries no such integer, so
    /// one backend's capacity must not decide which schedules verify.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] naming the first fold over
    /// capacity, and [`AkitaError::InvalidSetup`] when a basis has no
    /// signed-digit kernel, a fold geometry is empty, or a bound overflows.
    pub fn validate_fold_response_capacity(&self, capacity: u128) -> Result<(), AkitaError> {
        let over_capacity = |fold: &str, accepted_abs: u128| {
            AkitaError::UnsupportedSchedule(format!(
                "{fold}: an honest accepted fold response can reach {accepted_abs} in absolute \
                 value, above the prover backend's capacity {capacity}"
            ))
        };
        let mut producer = &self.root.params;
        let root = producer.accepted_fold_response_abs(None)?;
        if root > capacity {
            return Err(over_capacity("root fold", root));
        }
        for (index, fold) in self.recursive_folds.iter().enumerate() {
            let recursive = fold
                .params
                .accepted_fold_response_abs(Some(producer.witness_coeff_abs()?))?;
            if recursive > capacity {
                return Err(over_capacity(&format!("recursive fold {index}"), recursive));
            }
            producer = &fold.params;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use akita_challenges::FoldChallengeDistribution;

    use super::*;
    use crate::test_fixtures::sample_level_params;
    use crate::PolynomialGroupLayout;

    const I32_CAPACITY: u128 = i32::MAX as u128;

    /// The widest shipped root: 16-bit inner digits, 2048 live blocks, one
    /// polynomial, challenge L1 norm 31.
    fn widest_shipped_root() -> CommittedGroupParams {
        let mut params = sample_level_params();
        let own = params.own_group_mut();
        own.profile.inner.digits.log_basis = 16;
        own.profile.blocks.live_blocks = 2048;
        own.profile.group = PolynomialGroupLayout::new(20, 1);
        own.opening.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
        params
    }

    fn own_worst_response(params: &CommittedGroupParams, predecessor: Option<u64>) -> u128 {
        params.worst_group_responses(predecessor).unwrap()[0].1
    }

    #[test]
    fn root_response_is_digit_bound_times_blocks_polynomials_and_challenge_l1() {
        let mut params = widest_shipped_root();
        assert_eq!(own_worst_response(&params, None), 32_768 * 2048 * 31);

        params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
        assert_eq!(own_worst_response(&params, None), 32_768 * 2048 * 31 * 3);
    }

    #[test]
    fn recursive_response_reads_the_predecessor_witness_bound() {
        let mut params = widest_shipped_root();
        assert_eq!(own_worst_response(&params, Some(32)), 32 * 2048 * 31);
        params.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        assert_eq!(own_worst_response(&params, Some(32)), 2 * 32 * 2048 * 31);
    }

    #[test]
    fn accepted_response_is_capped_by_the_acceptance_range() {
        let mut params = widest_shipped_root();
        params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
        assert!(own_worst_response(&params, None) > I32_CAPACITY);

        // Three balanced base-2^8 digits reach at most 128 * (1 + 2^8 + 2^16).
        let opening = &mut params.own_group_mut().opening;
        opening.log_basis_open = 8;
        opening.num_digits_fold = 3;
        let accepted = params.accepted_fold_response_abs(None).unwrap();
        assert_eq!(accepted, 128 * (1 + 256 + 65_536));

        params.witness_chunk.num_chunks = 8;
        assert_eq!(
            params.accepted_fold_response_abs(None).unwrap(),
            8 * accepted
        );

        params.own_group_mut().opening.num_digits_fold = 5;
        assert_eq!(
            params.accepted_fold_response_abs(None).unwrap(),
            own_worst_response(&params, None)
        );
    }
}
