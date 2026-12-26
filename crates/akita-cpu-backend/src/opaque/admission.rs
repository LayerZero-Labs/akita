//! Bind reusable commitments to a validated public proof request.
use super::CpuCommitmentMaterialHandle;
use crate::opaque::lifecycle::CpuProofSessionHandle;
use crate::opaque::CpuBackend;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{FoldSchedule, GroupCommitPhaseParams, OpeningClaimsLayout, PROVER_CAPACITY};
use akita_prover::backend::{ProofAdmission, ProofContext};
use akita_serialization::{AkitaSerialize, Valid};
use akita_types::{AkitaSetupDescriptor, Commitment};
use jolt_field::{CanonicalEncoding, Field};

impl<F: Field, E> akita_prover::backend::ProofScopeConsumer for CpuBackend<F, E> {
    type ProofSessionHandle = CpuProofSessionHandle;

    fn finish_scope(&self, session: &Self::ProofSessionHandle) -> Result<(), AkitaError> {
        let proof = session.validate_owner(self.owner())?;
        self.owner().finish_scope(proof)
    }
    fn abort_scope_best_effort(&self, session: &Self::ProofSessionHandle) {
        if session.belongs_to(self.owner()) {
            self.owner().abort_scope(&session.scope_lease());
        }
    }
}

impl<F: Field, E> CpuBackend<F, E> {
    pub(crate) fn admitted_group(
        &self,
        binding: &crate::opaque::OperationBinding,
    ) -> Result<
        (
            akita_params::GroupOpenPhaseParams,
            usize,
            akita_params::FoldAcceptance,
        ),
        AkitaError,
    > {
        self.validate_binding(binding)?;
        let (schedule, _) = binding.scope_lease().proof_plan()?;
        let level = if binding.fold_level() == 0 {
            &schedule.root.params
        } else {
            &schedule
                .recursive_folds
                .get(binding.fold_level() as usize - 1)
                .ok_or_else(|| {
                    AkitaError::InvalidInput(
                        "group operation requires a nonterminal fold level".into(),
                    )
                })?
                .params
        };
        let index = binding.group_index().ok_or_else(|| {
            AkitaError::InvalidInput("group operation requires an ordered group context".into())
        })?;
        let group = *level.groups().get(index).ok_or_else(|| {
            AkitaError::Internal("admitted group index is missing from the validated fold".into())
        })?;
        Ok((
            group,
            level.witness_chunk.num_chunks,
            level.fold_acceptance(&group),
        ))
    }
}

impl<F, E> ProofAdmission<F, E> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Send + Sync + 'static,
    E: Field + jolt_field::ExtField<F> + Send + Sync + 'static,
{
    fn prepare_executor<Cfg>(
        &self,
        setup: &AkitaSetupDescriptor,
        schedules: &TrustedScheduleCatalog<Cfg>,
        plan: &FoldSchedule,
        layout: &OpeningClaimsLayout,
    ) -> Result<Self::ProofSessionHandle, AkitaError>
    where
        Cfg: CommitmentConfig<Field = F, ExtField = E>,
    {
        let prepared = self.prepared()?;
        setup
            .check()
            .map_err(|error| AkitaError::InvalidSetup(error.to_string()))?;
        if setup != &prepared.expanded.descriptor {
            return Err(AkitaError::InvalidSetup(
                "proof setup differs from backend setup".into(),
            ));
        }
        Self::validate_proof_configuration(schedules, plan, layout)?;
        plan.validate_structure()?;
        plan.validate_nonterminal_opening_execution(E::DEGREE)?;
        plan.validate_fold_response_capacity(E::DEGREE, &PROVER_CAPACITY)?;
        // The commitment stage decomposes `t̂` with no shift; the inner-image
        // shift has no CPU route.
        if plan.recursive_folds.iter().any(|fold| {
            fold.params
                .projected_l2
                .as_ref()
                .is_some_and(|form| form.shifts.inner_image)
        }) {
            return Err(AkitaError::UnsupportedSchedule(
                "the CPU prover does not shift a projected L2 inner image".into(),
            ));
        }
        plan.root.params.validate_opening_batch(layout)?;
        let proof = self.owner().begin_proof(plan, layout)?;
        Ok(CpuProofSessionHandle::new(
            std::sync::Arc::clone(self.owner()),
            proof,
        ))
    }

    fn begin_fold(
        &self,
        session: &Self::ProofSessionHandle,
        requirements: &akita_prover::backend::FoldExecutionRequirements<'_>,
    ) -> Result<(), AkitaError> {
        let scope = session.validate_owner(self.owner())?;
        let (schedule, layout) = scope.proof_plan()?;
        if schedule.as_ref() != requirements.schedule() || layout != *requirements.root_layout() {
            return Err(AkitaError::InvalidInput(
                "fold preparation differs from admitted proof".into(),
            ));
        }
        let level = requirements.level();
        let mut required = 0;
        if requirements.is_terminal() {
            akita_params::accumulate_terminal_matrix_field_elements(
                &schedule.terminal,
                &mut required,
            )?;
            akita_params::dispatch_for_field!(
                akita_params::ProtocolDispatchSlot::Role(akita_params::RingRole::Inner),
                F,
                schedule.terminal.d_a(),
                |D| {
                    let _ = D;
                    Ok::<(), AkitaError>(())
                }
            )?;
        } else {
            let params = if level == 0 {
                &schedule.root.params
            } else {
                &schedule
                    .recursive_folds
                    .get(level - 1)
                    .ok_or_else(|| AkitaError::InvalidInput("prepared fold is missing".into()))?
                    .params
            };
            akita_params::accumulate_matrix_field_elements_for_level(params, &mut required)?;
            params.witness_chunk.validate()?;
            for group in params.groups() {
                akita_params::validate_role_dims_for_field::<F>(
                    group.role_dims(params.open().matrix.ring_dimension()),
                )?;
            }
            let successor = match schedule.recursive_folds.get(level) {
                Some(next) => {
                    // Stage 3 uses the successor setup prefix, but never its opening matrix.
                    if let Some(id) = next
                        .params
                        .setup_prefix()
                        .and_then(|prefix| prefix.slot_id())
                    {
                        required =
                            required.max(akita_params::setup_prefix_slot_field_elements(&id)?);
                    }
                    crate::commitment::CommitmentExecutionPlan::for_recursive(
                        &next.params,
                        level,
                        1,
                    )?
                }
                None => crate::commitment::CommitmentExecutionPlan::for_terminal(
                    &schedule.terminal,
                    level,
                )?,
            };
            required = required.max(successor.max_setup_field_elements()?);
        }
        if required
            > self
                .prepared()?
                .expanded
                .shared_matrix
                .as_field_slice()
                .len()
        {
            return Err(AkitaError::InvalidSetup(
                "assigned fold exceeds backend setup capacity".into(),
            ));
        }
        scope.prepare_level(level)
    }

    fn proof_context(
        &self,
        session: &Self::ProofSessionHandle,
        level: u32,
    ) -> Result<ProofContext, AkitaError> {
        session.validate_owner(self.owner())?;
        let context = ProofContext::new(
            self.owner_id(),
            self.owner().setup_digest(),
            session.scope_id(),
            level,
        );
        self.validate_context(session, &context)?;
        Ok(context)
    }

    fn validate_commitment(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        handle: &Self::CommitmentHandle,
        parameters: &GroupCommitPhaseParams,
        commitment: &Commitment<F>,
    ) -> Result<Self::CommitmentMaterialHandle, AkitaError> {
        let binding = self.binding(session, context)?;
        if handle.owner != self.owner_id()
            || handle.committed.parameters != *parameters
            || handle.committed.public.0.coeffs() != commitment.0.coeffs()
            || (commitment.0.ring_dim() != 0
                && commitment.0.ring_dim() != handle.committed.public.0.ring_dim())
        {
            return Err(AkitaError::InvalidInput(
                "commitment does not match its retained source, owner, or statement".into(),
            ));
        }
        let group_index = context.group_index().ok_or_else(|| {
            AkitaError::InvalidInput("commitment admission requires an ordered group".into())
        })?;
        let (schedule, root_layout) = binding.scope_lease().proof_plan()?;
        let (level, layout) = if context.fold_level() == 0 {
            (&schedule.root.params, root_layout)
        } else {
            let step = schedule
                .recursive_folds
                .get(context.fold_level() as usize - 1)
                .ok_or_else(|| {
                    AkitaError::InvalidInput(
                        "terminal state does not admit reusable commitments".into(),
                    )
                })?;
            let layout = OpeningClaimsLayout::from_groups(
                step.params
                    .groups()
                    .iter()
                    .map(|group| group.profile.group)
                    .collect(),
            )?;
            (&step.params, layout)
        };
        let expected = level.group_params(&layout, group_index)?;
        if expected.profile != *parameters {
            return Err(AkitaError::InvalidInput(
                "commitment parameters do not match the admitted ordered group".into(),
            ));
        }
        let plan = crate::commitment::CommitmentExecutionPlan::for_relation_group(
            level,
            &layout,
            group_index,
            context.fold_level() as usize,
        )?;
        let mut material = CpuCommitmentMaterialHandle::from_state(
            handle.committed.ordinary_retained()?.clone(),
            &plan,
            parameters.group.num_polynomials(),
        )?;
        material.bind(binding.clone());
        material.bind_commitment(
            handle.committed.commitment_id,
            Some(handle.committed.public.0.clone()),
        );
        binding
            .scope_lease()
            .admit_commitment(context, handle.committed.commitment_id)?;
        Ok(material)
    }
}

#[cfg(test)]
mod tests {
    use akita_config::proof_optimized::{fp128, fp32, fp64};
    use akita_config::test_support::{
        workspace_schedule_artifact_path, workspace_schedule_catalog,
    };
    use akita_config::{CommitmentConfig, RecursiveCommitmentConfig};
    use akita_error::AkitaError;
    use akita_params::{
        ChunkedWitnessCfg, FoldSchedule, MultiChunkProfileId, PolynomialGroupLayout,
        PROVER_CAPACITY,
    };

    /// Check every row of the shipped catalog of `Cfg`; return its family.
    fn shipped_family_fits<Cfg: CommitmentConfig>(chunking: ChunkedWitnessCfg) -> String {
        let catalog = workspace_schedule_catalog::<Cfg>(chunking).expect("shipped catalog");
        for row in catalog.catalog().rows() {
            row.schedule()
                .validate_fold_response_capacity(Cfg::EXT_DEGREE, &PROVER_CAPACITY)
                .expect("shipped schedule fits the fold response capacity");
        }
        Cfg::schedule_family_name().to_owned()
    }

    #[test]
    fn every_shipped_schedule_fits_the_fold_response_capacity() {
        type Recursive<Cfg> = RecursiveCommitmentConfig<Cfg>;
        let unchunked = ChunkedWitnessCfg::default_non_chunked();
        let w8r2 = MultiChunkProfileId::W8R2.cfg();
        let w2r3 = MultiChunkProfileId::W2R3.cfg();
        let w4r3 = MultiChunkProfileId::W4R3.cfg();
        let w8r3 = MultiChunkProfileId::W8R3.cfg();
        let mut checked = vec![
            shipped_family_fits::<fp128::Dense>(unchunked),
            shipped_family_fits::<Recursive<fp128::Dense>>(unchunked),
            shipped_family_fits::<fp128::DenseBounded>(unchunked),
            shipped_family_fits::<fp128::DenseMultiChunk>(w8r2),
            shipped_family_fits::<fp128::DenseMultiChunkW8R3>(w8r3),
            shipped_family_fits::<fp128::OneHot>(unchunked),
            shipped_family_fits::<Recursive<fp128::OneHot>>(unchunked),
            shipped_family_fits::<fp128::OneHotMultiChunk>(w8r2),
            shipped_family_fits::<Recursive<fp128::OneHotMultiChunk>>(w8r2),
            shipped_family_fits::<fp128::OneHotMultiChunkW2R2>(MultiChunkProfileId::W2R2.cfg()),
            shipped_family_fits::<fp128::OneHotMultiChunkW4R2>(MultiChunkProfileId::W4R2.cfg()),
            shipped_family_fits::<fp128::OneHotMultiChunkW2R3>(w2r3),
            shipped_family_fits::<Recursive<fp128::OneHotMultiChunkW2R3>>(w2r3),
            shipped_family_fits::<fp128::OneHotMultiChunkW4R3>(w4r3),
            shipped_family_fits::<Recursive<fp128::OneHotMultiChunkW4R3>>(w4r3),
            shipped_family_fits::<fp128::OneHotMultiChunkW8R3>(w8r3),
            shipped_family_fits::<Recursive<fp128::OneHotMultiChunkW8R3>>(w8r3),
            shipped_family_fits::<fp64::Dense>(unchunked),
            shipped_family_fits::<Recursive<fp64::Dense>>(unchunked),
            shipped_family_fits::<fp64::OneHot>(unchunked),
            shipped_family_fits::<fp32::Dense>(unchunked),
            shipped_family_fits::<Recursive<fp32::Dense>>(unchunked),
            shipped_family_fits::<fp32::OneHot>(unchunked),
        ];
        checked.sort_unstable();

        let artifacts = workspace_schedule_artifact_path::<fp128::Dense>();
        let mut shipped = std::fs::read_dir(artifacts.parent().expect("artifact directory"))
            .expect("artifact directory")
            .map(|entry| entry.expect("artifact entry").path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "aks"))
            .map(|path| {
                path.file_stem()
                    .expect("family")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect::<Vec<_>>();
        shipped.sort_unstable();
        assert_eq!(checked, shipped, "a shipped schedule family is not checked");
    }

    #[test]
    fn only_an_accepted_response_or_one_block_above_the_capacity_is_rejected() {
        let catalog =
            workspace_schedule_catalog::<fp128::Dense>(ChunkedWitnessCfg::default_non_chunked())
                .expect("shipped catalog");
        let mut schedule = catalog
            .catalog()
            .rows()
            .next()
            .expect("shipped row")
            .schedule()
            .clone();
        let validate = |schedule: &FoldSchedule| {
            schedule.validate_fold_response_capacity(fp128::Dense::EXT_DEGREE, &PROVER_CAPACITY)
        };
        // Every other factor of the worst case is at least one, and one
        // balanced digit of an i8 opening basis is at most 128.
        let own = schedule.root.params.own_group_mut();
        own.profile.blocks.live_blocks = 1 << 31;
        own.opening.num_digits_fold = 1;
        validate(&schedule).expect("the acceptance range fits");

        // Five balanced digits of any basis of at least 2^7 reach past i32.
        let opening = &mut schedule.root.params.own_group_mut().opening;
        opening.log_basis_open = opening.log_basis_open.max(7);
        opening.num_digits_fold = 5;
        assert!(matches!(
            validate(&schedule),
            Err(AkitaError::UnsupportedSchedule(_))
        ));

        // One block of 2^31 polynomials reaches past i32 while the
        // acceptance range fits.
        let own = schedule.root.params.own_group_mut();
        own.opening.num_digits_fold = 1;
        own.profile.group = PolynomialGroupLayout::new(own.profile.group.num_vars(), 1 << 31);
        assert!(matches!(
            validate(&schedule),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
    }
}
