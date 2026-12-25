//! Worst-case honest fold responses of a schedule, checked against the
//! integer range a prover backend accumulates them in.

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;

use super::{CommittedSourceEncoding, FoldSchedule};
use crate::sis::norm_bound::fold_witness_beta_inf;
use crate::sis::{FoldChallengeNorms, FoldWitnessNorms};
use crate::{
    balanced_signed_digit_abs_bound, CommittedGroupParams, GroupOpenPhaseParams, OpeningMethod,
};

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
    /// Worst-case absolute coefficient of an honest fold response of this
    /// fold, over its groups.
    ///
    /// `predecessor_coeff_abs` is the [`Self::witness_coeff_abs`] of the fold
    /// whose witness this fold's own group commits, and `None` at the root,
    /// whose own group commits balanced digits of its inner basis. Every
    /// other group, a root precommitment or a setup prefix, commits such
    /// digits too.
    fn fold_response_abs(&self, predecessor_coeff_abs: Option<u64>) -> Result<u128, AkitaError> {
        let own = self.own_group();
        let own_source_abs = match predecessor_coeff_abs {
            Some(witness_coeff_abs) => {
                committed_source_abs(self.source_encoding, witness_coeff_abs)?
            }
            None => inner_digit_abs(own)?,
        };
        let mut fold_response_abs = group_response_abs(own, own_source_abs)?;
        for group in self.preceding_group_iter() {
            fold_response_abs =
                fold_response_abs.max(group_response_abs(group, inner_digit_abs(group)?)?);
        }
        Ok(fold_response_abs)
    }
}

impl FoldSchedule {
    /// Reject a schedule in which an honest fold response can exceed
    /// `capacity` in absolute value.
    ///
    /// Completeness only: the bound constrains the honest prover, not a
    /// dishonest one. Each group's response is bounded by the worst-case
    /// ring-product envelope `sis::fold_witness_beta_inf`, the one the
    /// planner sizes responses with. Its source bound is the balanced digit
    /// bound of the inner basis for the root's groups and for a setup prefix,
    /// and the predecessor's [`CommittedGroupParams::witness_coeff_abs`] for a
    /// recursive fold's own group, doubled under the tensor subfield
    /// projection. The terminal fold follows the same rule.
    ///
    /// A native root does not run the root fold checked here, and its first
    /// successor reads the native root's digits; `audit_native_root` keeps
    /// those within the root's witness bound, so the check stays
    /// conservative.
    ///
    /// A prover backend calls this with the largest magnitude its fold
    /// accumulators hold. This is not part of [`Self::validate_structure`]:
    /// the verifier carries no such integer, so one backend's capacity must
    /// not decide which schedules verify.
    ///
    /// `extension_degree` selects the source encoding of the terminal fold,
    /// which the schedule does not store.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] naming the first fold over
    /// capacity, and [`AkitaError::InvalidSetup`] when a basis has no
    /// signed-digit kernel, a fold geometry is empty, or a bound overflows.
    pub fn validate_fold_response_capacity(
        &self,
        extension_degree: usize,
        capacity: u128,
    ) -> Result<(), AkitaError> {
        let over_capacity = |fold: &str, fold_response_abs: u128| {
            AkitaError::UnsupportedSchedule(format!(
                "{fold}: an honest fold response can reach {fold_response_abs} in absolute \
                 value, above the prover backend's capacity {capacity}"
            ))
        };
        let mut producer = &self.root.params;
        let root = producer.fold_response_abs(None)?;
        if root > capacity {
            return Err(over_capacity("root fold", root));
        }
        for (index, fold) in self.recursive_folds.iter().enumerate() {
            let recursive = fold
                .params
                .fold_response_abs(Some(producer.witness_coeff_abs()?))?;
            if recursive > capacity {
                return Err(over_capacity(&format!("recursive fold {index}"), recursive));
            }
            producer = &fold.params;
        }
        let terminal_source_abs = committed_source_abs(
            CommittedSourceEncoding::for_producer(
                OpeningMethod::EvaluationTrace,
                extension_degree,
                self.terminal.d_a(),
                0,
                false,
            ),
            producer.witness_coeff_abs()?,
        )?;
        let terminal = response_abs(
            self.terminal.blocks.live_blocks,
            1,
            &self.terminal.fold_challenge_config,
            self.terminal.d_a(),
            terminal_source_abs,
        )?;
        if terminal > capacity {
            return Err(over_capacity("terminal fold", terminal));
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

    #[test]
    fn root_response_is_digit_bound_times_blocks_polynomials_and_challenge_l1() {
        let mut params = widest_shipped_root();
        assert_eq!(params.fold_response_abs(None).unwrap(), 32_768 * 2048 * 31);

        params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
        assert_eq!(
            params.fold_response_abs(None).unwrap(),
            32_768 * 2048 * 31 * 3
        );
    }

    #[test]
    fn recursive_response_reads_the_predecessor_witness_bound() {
        let mut params = widest_shipped_root();
        assert_eq!(params.fold_response_abs(Some(32)).unwrap(), 32 * 2048 * 31);
        params.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        assert_eq!(
            params.fold_response_abs(Some(32)).unwrap(),
            2 * 32 * 2048 * 31
        );
    }
}
