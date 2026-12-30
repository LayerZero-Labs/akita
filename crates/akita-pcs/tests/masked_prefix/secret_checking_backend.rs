//! Wrapper around `CpuBackend<F, E>` that verifies every
//! `PreparedGroupOpening` returned by `prepare_openings` on a ZK schedule
//! retains wiping secret storage (`is_secret()`), exercises mid-batch
//! failures on both commitment and recursive witness openings, and can reject
//! one fold probe to force a fold overflow.

use super::{E, F};
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::CpuBackend;
use akita_error::AkitaError;
use akita_params::{
    CommittedGroupParams, FoldSchedule, GroupCommitPhaseParams, OpeningClaimsLayout,
    RelationRhsLayout,
};
use akita_prover::backend::{
    BackendInstanceIdentity, EorGroupRequest, FoldExecutionRequirements, FoldProbeOutcome,
    GroupOpeningRequest, ImportedSuccessor, OpaqueEorKernel, OpaqueOpeningKernel,
    OpaqueProverConsumer, OpaqueRecursiveWitnessBuildKernel, OpaqueRelationWitnessKernel,
    OpaqueResourceReleaseKernel, OpaqueStage1Kernel, OpaqueStage2Kernel, OpaqueStage3Kernel,
    OpaqueTerminalFoldKernel, OpaqueWitnessCommitKernel, OpaqueWitnessOpeningKernel, OpeningSource,
    PreparedEor, PreparedGroupOpening, PreparedRelationHandle, ProofAdmission, ProofContext,
    ProofScopeConsumer, ProverHandleFamily, RecursiveWitnessBuildStart, RecursiveWitnessFoldInput,
    RelationWitnessFinalClaims, ResidualExportKernel, ResidualWitness, Stage1FinalClaims,
    Stage1PublicTransition, Stage1RoundPolynomial, Stage1Step, Stage1Transition, Stage3Request,
    SuccessorExportKernel, SuccessorImportKernel, TerminalCommitmentMaterialKernel,
    TerminalTFieldsMessage, ValidatedFoldProbePlan, ValidatedRecursiveGroupOpeningPlan,
    ValidatedRecursiveWitnessCommitPlan, ValidatedRecursiveWitnessPlan,
    ValidatedRelationSessionPlan, ValidatedRelationWitnessPlan, ValidatedStage1Plan,
    ValidatedSuccessorHandoffPlan, ValidatedTerminalFoldProbePlan, ValidatedTerminalZEncodingPlan,
    WitnessCommitmentOutput,
};
use akita_types::{AkitaSetupDescriptor, Commitment, RingRelationInstance, RingVec};
use jolt_poly::UnivariatePoly;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

type Cpu = CpuBackend<F, E>;

pub(super) struct SecretCheckingBackend {
    inner: Cpu,
    secret_openings_seen: AtomicUsize,
    commitment_mid_batch_checked: AtomicBool,
    witness_mid_batch_checked: AtomicBool,
    /// The fold level whose next probe is rejected, or `u32::MAX` for none.
    reject_fold_level: AtomicU32,
}

impl SecretCheckingBackend {
    pub(super) fn new(inner: Cpu) -> Self {
        Self {
            inner,
            secret_openings_seen: AtomicUsize::new(0),
            commitment_mid_batch_checked: AtomicBool::new(false),
            witness_mid_batch_checked: AtomicBool::new(false),
            reject_fold_level: AtomicU32::new(u32::MAX),
        }
    }

    /// Reject the next fold probe at `level`, as if its response overflowed.
    pub(super) fn reject_next_fold_at(&self, level: u32) {
        self.reject_fold_level.store(level, Ordering::SeqCst);
    }

    /// Whether a rejection set by [`Self::reject_next_fold_at`] is still
    /// waiting for its probe.
    pub(super) fn fold_rejection_pending(&self) -> bool {
        self.reject_fold_level.load(Ordering::SeqCst) != u32::MAX
    }

    /// The wrapped CPU backend.
    pub(super) fn inner(&self) -> &Cpu {
        &self.inner
    }

    pub(super) fn secret_openings_seen(&self) -> usize {
        self.secret_openings_seen.load(Ordering::SeqCst)
    }

    pub(super) fn commitment_mid_batch_checked(&self) -> bool {
        self.commitment_mid_batch_checked.load(Ordering::SeqCst)
    }

    pub(super) fn witness_mid_batch_checked(&self) -> bool {
        self.witness_mid_batch_checked.load(Ordering::SeqCst)
    }
}

impl ProofScopeConsumer for SecretCheckingBackend {
    type ProofSessionHandle = <Cpu as ProofScopeConsumer>::ProofSessionHandle;
    fn finish_scope(&self, session: &Self::ProofSessionHandle) -> Result<(), AkitaError> {
        self.inner.finish_scope(session)
    }
    fn abort_scope_best_effort(&self, session: &Self::ProofSessionHandle) {
        self.inner.abort_scope_best_effort(session);
    }
}

impl ProverHandleFamily<F, E> for SecretCheckingBackend {
    fn instance_identity(&self) -> BackendInstanceIdentity {
        self.inner.instance_identity()
    }
    type CommitmentHandle = <Cpu as ProverHandleFamily<F, E>>::CommitmentHandle;
    type EorPreparationHandle = <Cpu as ProverHandleFamily<F, E>>::EorPreparationHandle;
    type EorSessionHandle = <Cpu as ProverHandleFamily<F, E>>::EorSessionHandle;
    type PreparedOpeningHandle = <Cpu as ProverHandleFamily<F, E>>::PreparedOpeningHandle;
    type CommitmentMaterialHandle = <Cpu as ProverHandleFamily<F, E>>::CommitmentMaterialHandle;
    type AcceptedFoldHandle = <Cpu as ProverHandleFamily<F, E>>::AcceptedFoldHandle;
    type AcceptedTerminalFoldHandle = <Cpu as ProverHandleFamily<F, E>>::AcceptedTerminalFoldHandle;
    type WitnessBuildHandle = <Cpu as ProverHandleFamily<F, E>>::WitnessBuildHandle;
    type WitnessHandle = <Cpu as ProverHandleFamily<F, E>>::WitnessHandle;
    type RelationHandle = <Cpu as ProverHandleFamily<F, E>>::RelationHandle;
    type Stage1SessionHandle = <Cpu as ProverHandleFamily<F, E>>::Stage1SessionHandle;
    type Stage2SessionHandle = <Cpu as ProverHandleFamily<F, E>>::Stage2SessionHandle;
}

impl OpaqueProverConsumer<F, E> for SecretCheckingBackend {}

impl ProofAdmission<F, E> for SecretCheckingBackend {
    fn prepare_executor<C: CommitmentConfig<Field = F, ExtField = E>>(
        &self,
        setup: &AkitaSetupDescriptor,
        schedules: &TrustedScheduleCatalog<C>,
        plan: &FoldSchedule,
        layout: &OpeningClaimsLayout,
    ) -> Result<Self::ProofSessionHandle, AkitaError> {
        self.inner.prepare_executor(setup, schedules, plan, layout)
    }
    fn begin_fold(
        &self,
        session: &Self::ProofSessionHandle,
        requirements: &FoldExecutionRequirements<'_>,
    ) -> Result<(), AkitaError> {
        self.inner.begin_fold(session, requirements)
    }
    fn proof_context(
        &self,
        session: &Self::ProofSessionHandle,
        level: u32,
    ) -> Result<ProofContext, AkitaError> {
        self.inner.proof_context(session, level)
    }
    fn validate_commitment(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        handle: &Self::CommitmentHandle,
        parameters: &GroupCommitPhaseParams,
        commitment: &Commitment<F>,
    ) -> Result<Self::CommitmentMaterialHandle, AkitaError> {
        self.inner
            .validate_commitment(session, context, handle, parameters, commitment)
    }
}

impl OpaqueOpeningKernel<F, E> for SecretCheckingBackend {
    fn prepare_openings(
        &self,
        session: &Self::ProofSessionHandle,
        requests: &[GroupOpeningRequest<'_, E, Self::CommitmentHandle, Self::WitnessHandle>],
    ) -> Result<Vec<PreparedGroupOpening<E, Self::PreparedOpeningHandle>>, AkitaError> {
        let prepared = self.inner.prepare_openings(session, requests)?;
        assert!(
            !prepared.is_empty(),
            "prepare_openings must return at least one prepared group opening"
        );
        for opening in &prepared {
            assert!(
                opening.is_secret(),
                "prepare_openings must preserve secret wiping storage on ZK schedules"
            );
        }
        self.secret_openings_seen
            .fetch_add(prepared.len(), Ordering::SeqCst);

        let first = &requests[0];
        let flag = match first.source {
            OpeningSource::Commitment(_) => &self.commitment_mid_batch_checked,
            OpeningSource::Witness(_) => &self.witness_mid_batch_checked,
        };
        if !flag.swap(true, Ordering::SeqCst) {
            let ok_req = GroupOpeningRequest {
                context: first.context,
                source: first.source,
                plan: first.plan,
            };
            let bad_req = GroupOpeningRequest {
                context: first.context.for_group(usize::MAX),
                source: first.source,
                plan: first.plan,
            };
            let err = self
                .inner
                .prepare_openings(session, &[ok_req, bad_req])
                .err()
                .expect("invalid second group request in prepare_openings must fail");
            assert!(
                matches!(err, AkitaError::InvalidInput(_)),
                "unexpected mid-batch prepare_openings error: {err:?}"
            );
        }
        Ok(prepared)
    }

    fn probe_opening_fold(
        &self,
        context: &ProofContext,
        opening: &Self::PreparedOpeningHandle,
        plan: &ValidatedFoldProbePlan<'_>,
    ) -> Result<FoldProbeOutcome<Self::AcceptedFoldHandle>, AkitaError> {
        let level = context.fold_level();
        if self
            .reject_fold_level
            .compare_exchange(level, u32::MAX, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Ok(FoldProbeOutcome::Rejected);
        }
        self.inner.probe_opening_fold(context, opening, plan)
    }
}

impl OpaqueEorKernel<F, E> for SecretCheckingBackend {
    fn prepare_eor(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        layout: &OpeningClaimsLayout,
        groups: &[EorGroupRequest<'_, E, Self::CommitmentHandle, Self::WitnessHandle>],
    ) -> Result<PreparedEor<E, Self::EorPreparationHandle>, AkitaError> {
        self.inner.prepare_eor(session, context, layout, groups)
    }
    fn begin_eor(
        &self,
        preparation: Self::EorPreparationHandle,
        eta: &[E],
        coefficients: &[E],
    ) -> Result<(E, Self::EorSessionHandle), AkitaError> {
        self.inner.begin_eor(preparation, eta, coefficients)
    }
    fn eor_round(
        &self,
        session: &mut Self::EorSessionHandle,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.inner.eor_round(session, round, claim)
    }
    fn bind_eor_round(
        &self,
        session: &mut Self::EorSessionHandle,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.inner.bind_eor_round(session, round, challenge)
    }
    fn finish_eor(&self, session: Self::EorSessionHandle) -> Result<Vec<E>, AkitaError> {
        self.inner.finish_eor(session)
    }
}

impl OpaqueRecursiveWitnessBuildKernel<F, E> for SecretCheckingBackend {
    fn begin_recursive_witness(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        prepared_opening_handles: &[Self::PreparedOpeningHandle],
        commitment_material_handles: Vec<Self::CommitmentMaterialHandle>,
        level: &CommittedGroupParams,
        opening_batch: &OpeningClaimsLayout,
        relation_rhs_layout: &RelationRhsLayout,
        group_commitments: &[RingVec<F>],
    ) -> Result<RecursiveWitnessBuildStart<F, E, Self::WitnessBuildHandle>, AkitaError> {
        self.inner.begin_recursive_witness(
            session,
            context,
            prepared_opening_handles,
            commitment_material_handles,
            level,
            opening_batch,
            relation_rhs_layout,
            group_commitments,
        )
    }
    fn finish_recursive_witness(
        &self,
        build_handle: Self::WitnessBuildHandle,
        fold_inputs: Vec<RecursiveWitnessFoldInput<Self::AcceptedFoldHandle>>,
        relation: &RingRelationInstance<F>,
        plan: &ValidatedRecursiveWitnessPlan<'_, F>,
    ) -> Result<Self::WitnessHandle, AkitaError> {
        self.inner
            .finish_recursive_witness(build_handle, fold_inputs, relation, plan)
    }
}

impl OpaqueWitnessCommitKernel<F, E> for SecretCheckingBackend {
    fn commit_witness(
        &self,
        witness_handle: Self::WitnessHandle,
        plan: &ValidatedRecursiveWitnessCommitPlan,
    ) -> Result<
        WitnessCommitmentOutput<F, Self::WitnessHandle, Self::CommitmentMaterialHandle>,
        AkitaError,
    > {
        self.inner.commit_witness(witness_handle, plan)
    }
    fn advance_witness_level(
        &self,
        witness_handle: &mut Self::WitnessHandle,
    ) -> Result<(), AkitaError> {
        self.inner.advance_witness_level(witness_handle)
    }
}

impl OpaqueRelationWitnessKernel<F, E> for SecretCheckingBackend {
    fn prepare_relation_witness(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &ValidatedRelationWitnessPlan,
    ) -> Result<PreparedRelationHandle<Self::RelationHandle>, AkitaError> {
        self.inner.prepare_relation_witness(witness_handle, plan)
    }
}

impl OpaqueStage1Kernel<F, E> for SecretCheckingBackend {
    fn begin_stage1(
        &self,
        relation_handle: &Self::RelationHandle,
        plan: &ValidatedStage1Plan<E>,
    ) -> Result<Self::Stage1SessionHandle, AkitaError> {
        self.inner.begin_stage1(relation_handle, plan)
    }
    fn stage1_round_polynomial(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        step: Stage1Step,
        round: usize,
        previous_claim: E,
    ) -> Result<Stage1RoundPolynomial<E>, AkitaError> {
        self.inner
            .stage1_round_polynomial(session_handle, step, round, previous_claim)
    }
    fn bind_stage1_challenge(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        step: Stage1Step,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.inner
            .bind_stage1_challenge(session_handle, step, round, challenge)
    }
    fn stage1_public_transition(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        step: Stage1Step,
    ) -> Result<Stage1PublicTransition<E>, AkitaError> {
        self.inner.stage1_public_transition(session_handle, step)
    }
    fn bind_stage1_batch_challenge(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        transition: Stage1Transition,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.inner
            .bind_stage1_batch_challenge(session_handle, transition, challenge)
    }
    fn finish_stage1(
        &self,
        session_handle: Self::Stage1SessionHandle,
    ) -> Result<Stage1FinalClaims<E>, AkitaError> {
        self.inner.finish_stage1(session_handle)
    }
}

impl OpaqueStage2Kernel<F, E> for SecretCheckingBackend {
    fn begin_stage2(
        &self,
        relation_handle: Self::RelationHandle,
        plan: ValidatedRelationSessionPlan<'_, F, E>,
    ) -> Result<Self::Stage2SessionHandle, AkitaError> {
        self.inner.begin_stage2(relation_handle, plan)
    }
    fn stage2_input_claim(
        &self,
        session_handle: &Self::Stage2SessionHandle,
    ) -> Result<E, AkitaError> {
        self.inner.stage2_input_claim(session_handle)
    }
    fn stage2_num_rounds(
        &self,
        session_handle: &Self::Stage2SessionHandle,
    ) -> Result<usize, AkitaError> {
        self.inner.stage2_num_rounds(session_handle)
    }
    fn stage2_round_polynomial(
        &self,
        session_handle: &mut Self::Stage2SessionHandle,
        round: usize,
        previous_claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.inner
            .stage2_round_polynomial(session_handle, round, previous_claim)
    }
    fn bind_stage2_challenge(
        &self,
        session_handle: &mut Self::Stage2SessionHandle,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.inner
            .bind_stage2_challenge(session_handle, round, challenge)
    }
    fn finish_stage2(
        &self,
        session_handle: Self::Stage2SessionHandle,
    ) -> Result<RelationWitnessFinalClaims<E>, AkitaError> {
        self.inner.finish_stage2(session_handle)
    }
}

impl OpaqueStage3Kernel<F, E> for SecretCheckingBackend {
    type Stage3SessionHandle = <Cpu as OpaqueStage3Kernel<F, E>>::Stage3SessionHandle;
    fn begin_stage3(
        &self,
        request: Stage3Request<'_, F, E, Self::ProofSessionHandle>,
    ) -> Result<(E, Self::Stage3SessionHandle), AkitaError> {
        self.inner.begin_stage3(request)
    }
    fn stage3_round_polynomial(
        &self,
        session: &mut Self::Stage3SessionHandle,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.inner.stage3_round_polynomial(session, round, claim)
    }
    fn bind_stage3_challenge(
        &self,
        session: &mut Self::Stage3SessionHandle,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.inner.bind_stage3_challenge(session, round, challenge)
    }
    fn finish_stage3(&self, session: Self::Stage3SessionHandle) -> Result<E, AkitaError> {
        self.inner.finish_stage3(session)
    }
}

impl OpaqueTerminalFoldKernel<F, E> for SecretCheckingBackend {
    fn probe_terminal_fold(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &ValidatedTerminalFoldProbePlan<'_>,
    ) -> Result<FoldProbeOutcome<Self::AcceptedTerminalFoldHandle>, AkitaError> {
        self.inner.probe_terminal_fold(witness_handle, plan)
    }
    fn encode_terminal_fold(
        &self,
        terminal_fold_handle: Self::AcceptedTerminalFoldHandle,
        plan: &ValidatedTerminalZEncodingPlan,
    ) -> Result<Vec<u8>, AkitaError> {
        self.inner.encode_terminal_fold(terminal_fold_handle, plan)
    }
}

impl OpaqueWitnessOpeningKernel<F, E> for SecretCheckingBackend {
    fn prepare_native_witness_opening(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &ValidatedRecursiveGroupOpeningPlan<'_, E>,
    ) -> Result<PreparedGroupOpening<E, Self::PreparedOpeningHandle>, AkitaError> {
        let opening = self
            .inner
            .prepare_native_witness_opening(witness_handle, plan)?;
        assert!(
            opening.is_secret(),
            "prepare_native_witness_opening must preserve secret wiping storage on ZK schedules"
        );
        Ok(opening)
    }
    fn terminal_native_witness_opening(
        &self,
        opening_handle: Self::PreparedOpeningHandle,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        self.inner.terminal_native_witness_opening(opening_handle)
    }
}

impl OpaqueResourceReleaseKernel<F, E> for SecretCheckingBackend {
    fn release_witness_handle(
        &self,
        witness_handle: Self::WitnessHandle,
    ) -> Result<(), AkitaError> {
        self.inner.release_witness_handle(witness_handle)
    }
}

impl
    TerminalCommitmentMaterialKernel<F, <Cpu as ProverHandleFamily<F, E>>::CommitmentMaterialHandle>
    for SecretCheckingBackend
{
    fn terminal_message(
        &self,
        material: &<Cpu as ProverHandleFamily<F, E>>::CommitmentMaterialHandle,
    ) -> Result<TerminalTFieldsMessage<F>, AkitaError> {
        self.inner.terminal_message(material)
    }
    fn consume_terminal_row(
        &self,
        material: <Cpu as ProverHandleFamily<F, E>>::CommitmentMaterialHandle,
    ) -> Result<RingVec<F>, AkitaError> {
        self.inner.consume_terminal_row(material)
    }
}

impl SuccessorExportKernel<F, E> for SecretCheckingBackend {
    type ExportPacket = <Cpu as SuccessorExportKernel<F, E>>::ExportPacket;
    fn export_successor(
        &self,
        session: &Self::ProofSessionHandle,
        witness: &Self::WitnessHandle,
        material: &Self::CommitmentMaterialHandle,
        plan: &ValidatedSuccessorHandoffPlan<'_, F>,
    ) -> Result<Self::ExportPacket, AkitaError> {
        self.inner
            .export_successor(session, witness, material, plan)
    }
}

impl SuccessorImportKernel<F, E> for SecretCheckingBackend {
    type ImportPacket = <Cpu as SuccessorImportKernel<F, E>>::ImportPacket;
    fn import_successor(
        &self,
        session: &Self::ProofSessionHandle,
        plan: &ValidatedSuccessorHandoffPlan<'_, F>,
        packet: Self::ImportPacket,
    ) -> Result<ImportedSuccessor<Self::WitnessHandle, Self::CommitmentMaterialHandle>, AkitaError>
    {
        self.inner.import_successor(session, plan, packet)
    }
}

impl ResidualExportKernel<F, E> for SecretCheckingBackend {
    fn export_residual(
        &self,
        witness: &Self::WitnessHandle,
        material: &Self::CommitmentMaterialHandle,
        params: &CommittedGroupParams,
    ) -> Result<ResidualWitness, AkitaError> {
        self.inner.export_residual(witness, material, params)
    }
}
