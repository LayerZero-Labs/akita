//! Honest fold responses of a schedule, checked against the integer range a
//! prover backend accumulates and carries them in.

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;

use super::{CommittedSourceEncoding, FoldSchedule};
use crate::sis::{fold_witness_beta_inf, FoldChallengeNorms, FoldWitnessNorms};
use crate::{
    balanced_signed_digit_abs_bound, CommittedGroupParams, GroupOpenPhaseParams, OpeningMethod,
    TerminalCoeffWidth, TerminalResponsePolicyId,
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
    live_blocks: usize,
    source_coeff_abs: u64,
) -> Result<u128, AkitaError> {
    response_abs(
        live_blocks,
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
    /// Coefficient bound of the source this fold's own group commits.
    ///
    /// `predecessor_coeff_abs` is the [`Self::witness_coeff_abs`] of the fold
    /// whose witness the own group commits, and `None` at the root, whose own
    /// group commits balanced digits of its inner basis.
    fn own_source_abs(&self, predecessor_coeff_abs: Option<u64>) -> Result<u64, AkitaError> {
        match predecessor_coeff_abs {
            Some(witness_coeff_abs) => {
                committed_source_abs(self.source_encoding, witness_coeff_abs)
            }
            None => inner_digit_abs(self.own_group()),
        }
    }

    /// Largest `group_bound(group, source_coeff_abs)` over the groups of this
    /// fold, given the coefficient bound of the source each commits. Every
    /// group other than the own group, a root precommitment or a setup
    /// prefix, commits balanced digits of its inner basis.
    fn max_over_groups(
        &self,
        predecessor_coeff_abs: Option<u64>,
        group_bound: impl Fn(&GroupOpenPhaseParams, u64) -> Result<u128, AkitaError>,
    ) -> Result<u128, AkitaError> {
        let mut max = group_bound(
            self.own_group(),
            self.own_source_abs(predecessor_coeff_abs)?,
        )?;
        for group in self.preceding_group_iter() {
            max = max.max(group_bound(group, inner_digit_abs(group)?)?);
        }
        Ok(max)
    }

    /// Largest absolute coefficient of a response of this fold that its
    /// honest prover can have accepted, over its groups.
    ///
    /// A group's accepted response is within both its worst case and the
    /// range the fold acceptance check enforces on each chunk response. A
    /// chunked fold also carries the sum of its chunk responses.
    fn accepted_fold_response_abs(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<u128, AkitaError> {
        let num_chunks = self.witness_chunk.num_chunks.max(1) as u128;
        self.max_over_groups(predecessor_coeff_abs, |group, source_coeff_abs| {
            let (negative, positive) = group.fold_acceptance_digit_bounds();
            Ok(
                group_response_abs(group, group.num_live_blocks(), source_coeff_abs)?
                    .min(negative.max(positive).saturating_mul(num_chunks)),
            )
        })
    }

    /// Largest worst-case contribution of one block to a response of this
    /// fold, over its groups.
    fn block_contribution_abs(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<u128, AkitaError> {
        self.max_over_groups(predecessor_coeff_abs, |group, source_coeff_abs| {
            group_response_abs(group, 1, source_coeff_abs)
        })
    }
}

impl FoldSchedule {
    /// Coefficient bound of the source the terminal fold commits: its
    /// producer's [`CommittedGroupParams::witness_coeff_abs`], doubled under
    /// the tensor subfield projection that `extension_degree` selects.
    fn terminal_source_abs(&self, extension_degree: usize) -> Result<u64, AkitaError> {
        let producer = self
            .recursive_folds
            .last()
            .map_or(&self.root.params, |fold| &fold.params);
        committed_source_abs(
            CommittedSourceEncoding::for_producer(
                OpeningMethod::EvaluationTrace,
                extension_degree,
                self.terminal.d_a(),
                0,
                false,
            ),
            producer.witness_coeff_abs()?,
        )
    }

    /// `β_∞` of the terminal fold: the largest absolute coefficient of an
    /// honest terminal response, by the envelope `sis::fold_witness_beta_inf`
    /// over the terminal's live blocks at the coefficient bound of the source
    /// it commits.
    ///
    /// `extension_degree` selects the source encoding of the terminal fold,
    /// which the schedule does not store.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the producer's witness basis
    /// has no signed-digit kernel, the terminal has no live block, or the
    /// bound overflows.
    pub fn terminal_response_beta_inf(&self, extension_degree: usize) -> Result<u128, AkitaError> {
        response_abs(
            self.terminal.blocks.live_blocks,
            1,
            &self.terminal.fold_challenge_config,
            self.terminal.d_a(),
            self.terminal_source_abs(extension_degree)?,
        )
    }

    /// Extension seam: projected L2 norm check (#538). The terminal cell
    /// width `policy` fixes for this schedule: `I16` on a Linf route, and
    /// [`TerminalResponsePolicyId::l2_route_coeff_width`] at
    /// [`Self::terminal_response_beta_inf`] on an L2 route.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`TerminalResponsePolicyId::l2_route_coeff_width`]
    /// and [`Self::terminal_response_beta_inf`].
    pub fn terminal_coeff_width(
        &self,
        policy: TerminalResponsePolicyId,
        extension_degree: usize,
    ) -> Result<TerminalCoeffWidth, AkitaError> {
        match self.terminal.response_l2_sq_cap() {
            Some(cap) => policy
                .l2_route_coeff_width(cap, || self.terminal_response_beta_inf(extension_degree)),
            None => Ok(TerminalCoeffWidth::I16),
        }
    }

    /// Extension seam: projected L2 norm check (#538). Store
    /// [`Self::terminal_coeff_width`] as the terminal group's cell width. The
    /// planner applies it to every schedule it assembles, after
    /// `TerminalResponseShape::derive` fixed the rest of the shape. The
    /// width depends on the producer fold, which a terminal-only suffix does
    /// not know, so the planner ranks candidates by the descriptor of their
    /// `I16` form; an `I32` schedule's descriptor carries the width that this
    /// method stores after ranking.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::terminal_coeff_width`], and
    /// [`AkitaError::Internal`] when the terminal shape does not have exactly
    /// one group.
    pub fn fix_terminal_coeff_width(
        &mut self,
        policy: TerminalResponsePolicyId,
        extension_degree: usize,
    ) -> Result<(), AkitaError> {
        let coeff_width = self.terminal_coeff_width(policy, extension_degree)?;
        match self.terminal.response_shape.layout.groups.as_mut_slice() {
            [group] => {
                group.coeff_width = coeff_width;
                Ok(())
            }
            _ => Err(AkitaError::Internal(
                "terminal response shape does not have exactly one group".into(),
            )),
        }
    }

    /// Reject a schedule in which an honest fold can exceed `capacity` in
    /// absolute value, in a response its prover accepted or in one block's
    /// contribution to a response.
    ///
    /// Completeness only: the bounds constrain the honest prover, not a
    /// dishonest one. A group's response is bounded by the worst-case
    /// ring-product envelope `sis::fold_witness_beta_inf`, the one the
    /// planner sizes responses with, and by the range the fold acceptance
    /// check admits; one block's contribution is bounded by the same envelope
    /// at one block. The envelope's source bound is the balanced digit bound
    /// of the inner basis for the root's groups and for a setup prefix, and
    /// the predecessor's [`CommittedGroupParams::witness_coeff_abs`] for a
    /// recursive fold's own group and for the terminal fold, doubled under
    /// the tensor subfield projection. A terminal response is accepted only
    /// within its cell width, at most [`crate::TERMINAL_I32_CELL_LIMIT`]
    /// (below `i32::MAX`), so the terminal fold is checked for one block only.
    ///
    /// A native root does not run the root fold checked here, and its first
    /// successor reads the native root's digits; `audit_native_root` keeps
    /// those within the root's witness bound, so the check stays
    /// conservative.
    ///
    /// A prover backend calls this with the largest magnitude it accumulates
    /// a fold in and carries an accepted response in. The worst case over
    /// every block is no limit: the CPU backend accumulates in narrow cells
    /// only over block ranges, at least one block long, that the same
    /// envelope certifies, and sums the ranges exactly. This is not part of
    /// [`Self::validate_structure`]: the verifier carries no such integer, so
    /// one backend's capacity must not decide which schedules verify.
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
        const ACCEPTED: &str = "an honest accepted fold response";
        const BLOCK: &str = "one block's worst-case fold contribution";
        let over_capacity = |fold: &str, bound: &str, abs: u128| {
            AkitaError::UnsupportedSchedule(format!(
                "{fold}: {bound} can reach {abs} in absolute value, above the prover \
                 backend's capacity {capacity}"
            ))
        };
        let check =
            |fold: &str, params: &CommittedGroupParams, predecessor_coeff_abs: Option<u64>| {
                let accepted = params.accepted_fold_response_abs(predecessor_coeff_abs)?;
                if accepted > capacity {
                    return Err(over_capacity(fold, ACCEPTED, accepted));
                }
                let block = params.block_contribution_abs(predecessor_coeff_abs)?;
                if block > capacity {
                    return Err(over_capacity(fold, BLOCK, block));
                }
                Ok(())
            };
        let mut producer = &self.root.params;
        check("root fold", producer, None)?;
        for (index, fold) in self.recursive_folds.iter().enumerate() {
            check(
                &format!("recursive fold {index}"),
                &fold.params,
                Some(producer.witness_coeff_abs()?),
            )?;
            producer = &fold.params;
        }
        let terminal = response_abs(
            1,
            1,
            &self.terminal.fold_challenge_config,
            self.terminal.d_a(),
            self.terminal_source_abs(extension_degree)?,
        )?;
        if terminal > capacity {
            return Err(over_capacity("terminal fold", BLOCK, terminal));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use akita_challenges::FoldChallengeDistribution;

    use super::*;
    use crate::test_fixtures::sample_level_params;
    use crate::{FoldParams, PolynomialGroupLayout, TerminalFoldParams};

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
        let own = params.own_group();
        let source_abs = params.own_source_abs(predecessor).unwrap();
        group_response_abs(own, own.num_live_blocks(), source_abs).unwrap()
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

    #[test]
    fn terminal_beta_inf_folds_the_producer_witness_bound_over_the_live_blocks() {
        let producer = sample_level_params();
        let source = u128::from(producer.witness_coeff_abs().unwrap());
        let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
        terminal.blocks.live_blocks = 6;
        terminal.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
        assert!(31 < terminal.d_a());
        let schedule = FoldSchedule {
            root_accumulated_setup_prefix_len: 0,
            root: FoldParams {
                params: producer,
                input_witness_len: 0,
                output_witness_len: 0,
            },
            recursive_folds: Vec::new(),
            terminal,
        };
        assert_eq!(
            schedule.terminal_response_beta_inf(1).unwrap(),
            6 * 31 * source
        );
        assert_eq!(
            schedule.terminal_response_beta_inf(2).unwrap(),
            6 * 31 * 2 * source
        );
        assert_eq!(
            schedule
                .terminal_coeff_width(TerminalResponsePolicyId::I32CellsSearchedRiceV1, 1)
                .unwrap(),
            TerminalCoeffWidth::I16
        );
    }
}
