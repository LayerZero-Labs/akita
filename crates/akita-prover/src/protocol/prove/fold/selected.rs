//! Selected ordinary preparation transport. The canonical ring-relation core
//! owns all relation/witness construction; this adapter owns only P/Q framing
//! and exactly one direct call to the current backend's fold probes.
use crate::backend::{
    FoldProbeGeometry, FoldProbeOutcome, OpaqueOpeningKernel, OpaqueTerminalFoldKernel,
    OperationCtx, RecursiveWitnessHandle, ValidatedFoldAcceptancePlan, ValidatedFoldProbePlan,
    ValidatedTerminalFoldProbePlan, ValidatedTerminalZEncodingPlan,
};
use crate::protocol::fold_grind::{FoldGrindGroup, FoldProbeOutput};
use crate::protocol::ring_relation::RelationPreparationTransport;
use akita_error::AkitaError;
use akita_params::transcript_grinding::selected::{physical_roles, SelectedBackendSite};
use akita_params::{
    CommittedGroupParams, GrindingSite, OpeningClaimsLayout, OpeningMethod,
    SubringCoefficientPackingGeometry,
};
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::{
    binary_source::{SelectedBackendWire, SelectedSumcheck, SelectedSumcheckPhase},
    CoefficientPackingChallenges, OpeningFamily,
};
use jolt_field::{Prime128Offset275 as P, Ring};

/// Frozen role573 batches the ordered residuals as R0 + beta*R1.
fn evaluation_batch_coefficients(beta: P) -> [P; 2] {
    [P::from_u64(1), beta]
}

pub(in crate::protocol::prove) struct SelectedStage1Transport<'w, 'a, C> {
    pub(in crate::protocol::prove) wire: &'w mut SelectedBackendWire<'a, C>,
    pub(in crate::protocol::prove) level: u32,
}
impl<C: BorrowedPcsChannel> super::sumcheck::Stage1Transport<P>
    for SelectedStage1Transport<'_, '_, C>
{
    fn rounds<K: akita_sumcheck::EqFactoredSumcheckKernel<P> + ?Sized>(
        &mut self,
        stage: u32,
        kernel: &mut K,
        shape: akita_sumcheck::SumcheckShape,
    ) -> Result<(Vec<P>, P), AkitaError> {
        let phase = SelectedSumcheckPhase::Ordinary {
            protocol: akita_params::SumcheckProtocol::Stage1,
            level: self.level,
            stage,
        };
        let mut channel = SelectedSumcheck::new(self.wire, phase, shape, kernel.input_claim())?;
        let result =
            akita_sumcheck::prove_eq_factored_sumcheck_core(kernel, &mut channel, shape, 0)?;
        channel.finish()?;
        Ok(result)
    }
    fn children_and_batch(&mut self, stage: u32, children: &mut [P]) -> Result<P, AkitaError> {
        let site = SelectedBackendSite::Ordinary(GrindingSite::Stage1InterstageBatch {
            level: self.level,
            stage,
        });
        self.wire.require_site(site)?;
        self.wire.fields(children)?;
        let values = self.wire.field_challenge(site, 1)?;
        match values.as_slice() {
            [value] => Ok(*value),
            _ => self.wire.guard(Err(AkitaError::InvalidProof)),
        }
    }
    fn range_image(&mut self, _stage: u32, value: P) -> Result<(), AkitaError> {
        self.wire
            .require_site(SelectedBackendSite::Ordinary(GrindingSite::Stage2Batch {
                level: self.level,
            }))?;
        self.wire.fields(&mut [value])
    }
}

pub(in crate::protocol) struct SelectedRelationPreparation<'w, 'a, C> {
    wire: &'w mut SelectedBackendWire<'a, C>,
    wire_level: u32,
}
impl<'w, 'a, C: BorrowedPcsChannel> SelectedRelationPreparation<'w, 'a, C> {
    pub(in crate::protocol) fn new(
        wire: &'w mut SelectedBackendWire<'a, C>,
        wire_level: u32,
    ) -> Result<Self, AkitaError> {
        let first = physical_roles()
            .iter()
            .position(|row| row.site().level() == wire_level);
        if !(1..=6).contains(&wire_level) || first != Some(usize::from(wire.physical_index())) {
            return wire.guard(Err(AkitaError::InvalidProof));
        }
        let site = if wire_level == 1 {
            GrindingSite::EvaluationBatch { level: wire_level }
        } else {
            GrindingSite::FoldChallengeWork { level: wire_level }
        };
        wire.require_site(SelectedBackendSite::Ordinary(site))?;
        Ok(Self { wire, wire_level })
    }
    fn require_level(&mut self, level: u32) -> Result<(), AkitaError> {
        if level != self.wire_level {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        Ok(())
    }
}
impl<C: BorrowedPcsChannel, B: OpaqueOpeningKernel<P, P>> RelationPreparationTransport<P, P, B>
    for SelectedRelationPreparation<'_, '_, C>
{
    fn opening_payload(
        &mut self,
        level: u32,
        ring_dimension: usize,
        coefficients: &[P],
    ) -> Result<(), AkitaError> {
        self.require_level(level)?;
        let site = if level == 1 {
            GrindingSite::EvaluationBatch { level }
        } else {
            GrindingSite::FoldChallengeWork { level }
        };
        self.wire
            .require_site(SelectedBackendSite::Ordinary(site))?;
        if ring_dimension != 64 || coefficients.len() != 3 * 64 {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        self.wire.fields(&mut coefficients.to_vec())
    }
    fn row_coefficients(
        &mut self,
        layout: &OpeningClaimsLayout,
        level: u32,
    ) -> Result<Vec<P>, AkitaError> {
        self.require_level(level)?;
        let params = akita_params::layout::selected_response::ordinary_fold_parameters(
            (level - 1) as usize,
        )?;
        let expected = OpeningClaimsLayout::from_groups(
            params
                .params
                .groups()
                .iter()
                .map(|g| g.profile.group)
                .collect(),
        )?;
        if layout != &expected {
            return self.wire.guard(Err(AkitaError::InvalidProof));
        }
        if level == 1 {
            let beta = self.wire.field_challenge(
                SelectedBackendSite::Ordinary(GrindingSite::EvaluationBatch { level }),
                1,
            )?;
            // selected-catalog role573 has one scalar. Two ordered residuals are batched
            // as R0 + beta*R1; beta0 is valid and never resampled.
            match beta.as_slice() {
                [beta] => Ok(evaluation_batch_coefficients(*beta).to_vec()),
                _ => self.wire.guard(Err(AkitaError::InvalidProof)),
            }
        } else {
            // No physical answer exists for a singleton batch, but the cap,
            // complete context and current cursor still must match.
            self.wire.require_site(SelectedBackendSite::Ordinary(
                GrindingSite::FoldChallengeWork { level },
            ))?;
            Ok(vec![P::from_u64(1)])
        }
    }
    fn folds(
        &mut self,
        ctx: &OperationCtx<'_, P, B>,
        level: u32,
        params: &CommittedGroupParams,
        layout: &OpeningClaimsLayout,
        groups: &[FoldGrindGroup<'_, B::PreparedOpeningHandle>],
    ) -> Result<Vec<FoldProbeOutput<B::AcceptedFoldHandle>>, AkitaError> {
        let result = (|| {
            self.require_level(level)?;
            let resource = (level - 1) as usize;
            let frozen =
                akita_params::layout::selected_response::ordinary_fold_parameters(resource)?;
            if params != &frozen.params
                || ctx.proof_context().fold_level() != resource as u32
                || groups.len() != layout.num_groups()
                || groups.len() != params.groups().len()
            {
                return Err(AkitaError::InvalidProof);
            }
            for (index, group) in groups.iter().enumerate() {
                if group.group_index != index
                    || group.num_polynomials != 1
                    || group.params != params.group_params_geometry(layout, index)?
                {
                    return Err(AkitaError::InvalidProof);
                }
            }
            let drawn = self.wire.ordinary_fold(level)?;
            if drawn.len() != groups.len() {
                return Err(AkitaError::InvalidProof);
            }
            let mut output = Vec::with_capacity(groups.len());
            for (group, draw) in groups.iter().zip(drawn) {
                let challenges = match group.params.opening_method() {
                    OpeningMethod::SubringCoefficientPacking {
                        challenge_subring_dimension,
                    } => {
                        OpeningFamily::SubringCoefficientPacking(CoefficientPackingChallenges::new(
                            SubringCoefficientPackingGeometry::try_new(
                                1,
                                group.params.inner_commit_matrix_params().ring_dimension(),
                                challenge_subring_dimension,
                            )?,
                            draw,
                        )?)
                    }
                    OpeningMethod::EvaluationTrace => OpeningFamily::EvaluationTrace(draw),
                };
                let (negative, positive) = akita_params::sis::balanced_digit_representable_bounds(
                    group.params.log_basis_open(),
                    group.params.num_digits_fold(),
                );
                let acceptance = ValidatedFoldAcceptancePlan::new(negative, positive, None);
                let context = ctx.for_group(group.group_index);
                let outcome = akita_params::dispatch_for_field!(
                    ProtocolDispatchSlot::Role(RingRole::Inner),
                    P,
                    group.params.inner_commit_matrix_params().ring_dimension(),
                    |D| {
                        let plan = ValidatedFoldProbePlan::new::<D>(
                            challenges.ambient_a(),
                            1,
                            group.params.num_live_blocks(),
                            FoldProbeGeometry::Sparse,
                            group.params.num_positions_per_block(),
                            group.params.num_digits_inner(),
                            group.params.log_basis_inner(),
                            group.params.opening_method(),
                            acceptance,
                        )?;
                        ctx.backend().probe_opening_fold(
                            context.proof_context(),
                            group.opening,
                            &plan,
                        )
                    }
                )?;
                match outcome {
                    FoldProbeOutcome::Rejected => return Err(AkitaError::InvalidProof),
                    FoldProbeOutcome::Accepted {
                        fold_handle,
                        diagnostics,
                    } => output.push(FoldProbeOutput {
                        fold_handle,
                        challenges,
                        diagnostics,
                    }),
                }
            }
            Ok(output)
        })();
        self.wire.guard(result)
    }
}

/// Return only canonical final Z data. The driver must already have published
/// all six full E/T blocks, then it alone absorbs the returned final response.
pub(in crate::protocol) fn selected_terminal_response<
    C: BorrowedPcsChannel,
    B: OpaqueTerminalFoldKernel<P, P>,
>(
    backend: &B,
    witness: &B::WitnessHandle,
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<Vec<u8>, AkitaError> {
    let result = (|| {
        let params = akita_params::layout::selected_terminal::terminal_parameters()?;
        let group = params
            .response_shape
            .layout
            .groups
            .first()
            .ok_or(AkitaError::InvalidProof)?;
        if witness.manifest().logical_len() != params.input_witness_len
            || akita_error::checked::product([params.inner_width(), params.d_a()])
                != Some(group.z_coords)
            || params.d_a() != 64
        {
            return Err(AkitaError::InvalidProof);
        }
        params.validate_terminal_linf_cap(Some(32767))?;
        let mut drawn = wire.ordinary_fold(7)?;
        if drawn.len() != 1 {
            return Err(AkitaError::InvalidProof);
        }
        let challenges = drawn.pop().ok_or(AkitaError::InvalidProof)?;
        let plan = ValidatedTerminalFoldProbePlan::new::<64>(
            &challenges,
            params.blocks.positions_per_block,
            params.inner.digits.num_digits,
            params.inner.digits.log_basis,
            group.z_coords,
            Some(32767),
            None,
            15,
            group.z_payload_bytes,
        )?;
        match backend.probe_terminal_fold(witness, &plan)? {
            FoldProbeOutcome::Rejected => Err(AkitaError::InvalidProof),
            FoldProbeOutcome::Accepted { fold_handle, .. } => backend.encode_terminal_fold(
                fold_handle,
                &ValidatedTerminalZEncodingPlan::from_probe(&plan),
            ),
        }
    })();
    wire.guard(result)
}

#[cfg(test)]
mod evaluation_batch_tests {
    use super::*;

    #[test]
    fn selected_role573_production_coefficients_preserve_order_and_accounted_roots() {
        let zero = P::from_u64(0);
        let one = P::from_u64(1);
        for beta in [0, 1, 7] {
            let coefficients = evaluation_batch_coefficients(P::from_u64(beta));
            assert_eq!(coefficients, [one, P::from_u64(beta)]);
            assert_eq!(
                coefficients[0] * P::from_u64(5) + coefficients[1] * P::from_u64(9),
                P::from_u64(5 + 9 * beta)
            );
        }
        let beta_zero = evaluation_batch_coefficients(zero);
        // The bad residual vector (0,9) has its one accounted root at beta0.
        assert_eq!(beta_zero[0] * zero + beta_zero[1] * P::from_u64(9), zero);
        assert_ne!(
            beta_zero[0] * P::from_u64(5) + beta_zero[1] * P::from_u64(9),
            zero
        );
        let beta_three = evaluation_batch_coefficients(P::from_u64(3));
        assert_eq!(
            beta_three[0] * -P::from_u64(6) + beta_three[1] * P::from_u64(2),
            zero
        );
    }
}
