//! Test-only prover backend that alters one step of an honest prover: it
//! forwards every backend capability to an inner backend, except the steps
//! its hooks serve.

use std::any::Any;
use std::sync::Arc;

use akita_challenges::Challenges;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
#[cfg(feature = "projected-l2")]
use akita_params::ProjectedL2Shape;
use akita_params::{
    CommittedGroupParams, DigitRangePlan, FlatBooleanDomain, FoldSchedule, GroupCommitPhaseParams,
    OpeningClaimsLayout, RelationRhsLayout,
};
#[cfg(feature = "projected-l2")]
use akita_projection::Projection;
#[cfg(feature = "binary")]
use akita_prover::backend::TypedStage3Request;
use akita_prover::backend::{
    BackendInstanceIdentity, CommitmentRelationMaterial, EorGroupRequest, FactoredStage3Request,
    FoldExecutionRequirements, FoldProbeOutcome, GroupOpeningRequest, ImportedSuccessor,
    OpaqueEorKernel, OpaqueOpeningKernel, OpaqueProverConsumer, OpaqueRecursiveWitnessBuildKernel,
    OpaqueRelationWitnessKernel, OpaqueResourceReleaseKernel, OpaqueStage1Kernel,
    OpaqueStage2Kernel, OpaqueStage3Kernel, OpaqueTerminalFoldKernel, OpaqueWitnessCommitKernel,
    OpaqueWitnessOpeningKernel, PreparedEor, PreparedGroupOpening, PreparedRelationHandle,
    ProofAdmission, ProofContext, ProofScopeConsumer, ProverHandleFamily,
    RecursiveWitnessBuildStart, RecursiveWitnessFoldInput, RelationSumcheckTerms,
    RelationWitnessFinalClaims, SetupBatchRequest, Stage1FinalClaims, Stage1PublicTransition,
    Stage1RoundPolynomial, Stage1Step, Stage1Transition, Stage3Request, SuccessorExportKernel,
    SuccessorImportKernel, TerminalCommitmentMaterialKernel, TerminalTFieldsMessage,
    ValidatedFoldProbePlan, ValidatedRecursiveGroupOpeningPlan,
    ValidatedRecursiveWitnessCommitPlan, ValidatedRecursiveWitnessPlan,
    ValidatedRelationWitnessPlan, ValidatedStage1Plan, ValidatedSuccessorHandoffPlan,
    ValidatedTerminalFoldProbePlan, ValidatedTerminalZEncodingPlan, WitnessCommitmentOutput,
};
use akita_types::setup_claims::SetupBatchStatement;
#[cfg(feature = "binary")]
use akita_types::{native_root_relation::NativeRootWeights, NormCheckTerms};
use akita_types::{AkitaSetupDescriptor, Commitment, RingRelationInstance, RingVec};
#[cfg(feature = "projected-l2")]
use akita_types::{ProjectedL2Message, ProjectedL2Shifts};
use jolt_field::{CanonicalEncoding, Field};
use jolt_poly::UnivariatePoly;

/// `inner`, with the steps `hooks` serves in place of its own.
pub(crate) struct Forwarding<B, H> {
    pub(crate) inner: Arc<B>,
    pub(crate) hooks: H,
}

/// The steps of an honest prover that a [`Forwarding`] backend lets a test
/// alter. Each defaults to `inner`'s step.
pub(crate) trait Hooks<B, F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueRecursiveWitnessBuildKernel<F, E> + OpaqueStage2Kernel<F, E>,
{
    fn prepare_root_group(
        &self,
        inner: &B,
        session: &B::ProofSessionHandle,
        context: &ProofContext,
        handle: &B::CommitmentHandle,
        request: &dyn Any,
    ) -> Result<(Vec<F>, Box<dyn Any + Send + Sync>), AkitaError> {
        inner.prepare_root_group(session, context, handle, request)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the backend step's arguments and the inner backend"
    )]
    fn build_root_group(
        &self,
        inner: &B,
        session: &B::ProofSessionHandle,
        context: &ProofContext,
        preparation: &dyn Any,
        challenges: &Challenges,
        logical_len: usize,
        destination_ring_dimension: usize,
    ) -> Result<Option<B::WitnessHandle>, AkitaError> {
        inner.build_root_group(
            session,
            context,
            preparation,
            challenges,
            logical_len,
            destination_ring_dimension,
        )
    }

    #[cfg(feature = "projected-l2")]
    fn fork_recursive_witness_build(
        &self,
        inner: &B,
        build_handle: &B::WitnessBuildHandle,
    ) -> Result<B::WitnessBuildHandle, AkitaError> {
        inner.fork_recursive_witness_build(build_handle)
    }

    #[cfg(feature = "projected-l2")]
    fn project_recursive_witness(
        &self,
        inner: &B,
        witness: &B::WitnessHandle,
        shape: &ProjectedL2Shape,
        projections: &[Projection],
    ) -> Result<Option<ProjectedL2Message>, AkitaError> {
        inner.project_recursive_witness(witness, shape, projections)
    }

    #[cfg(feature = "binary")]
    fn begin_root_relation(
        &self,
        inner: &B,
        witness: &B::WitnessHandle,
        weights: NativeRootWeights<E>,
        compression_binary_weights: Vec<(usize, E)>,
        claim: E,
        norm_check: NormCheckTerms<'_, E>,
    ) -> Result<B::Stage2SessionHandle, AkitaError> {
        inner.begin_root_relation(
            witness,
            weights,
            compression_binary_weights,
            claim,
            norm_check,
        )
    }
}

impl<B: ProofScopeConsumer, H> ProofScopeConsumer for Forwarding<B, H> {
    type ProofSessionHandle = B::ProofSessionHandle;

    fn finish_scope(&self, session: &Self::ProofSessionHandle) -> Result<(), AkitaError> {
        self.inner.finish_scope(session)
    }

    fn abort_scope_best_effort(&self, session: &Self::ProofSessionHandle) {
        self.inner.abort_scope_best_effort(session);
    }
}

impl<B, H, F, E> ProverHandleFamily<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: ProverHandleFamily<F, E>,
{
    type CommitmentHandle = B::CommitmentHandle;
    type EorPreparationHandle = B::EorPreparationHandle;
    type EorSessionHandle = B::EorSessionHandle;
    type PreparedOpeningHandle = B::PreparedOpeningHandle;
    type CommitmentMaterialHandle = B::CommitmentMaterialHandle;
    type AcceptedFoldHandle = B::AcceptedFoldHandle;
    type AcceptedTerminalFoldHandle = B::AcceptedTerminalFoldHandle;
    type WitnessBuildHandle = B::WitnessBuildHandle;
    type WitnessHandle = B::WitnessHandle;
    type RelationHandle = B::RelationHandle;
    type Stage1SessionHandle = B::Stage1SessionHandle;
    type Stage2SessionHandle = B::Stage2SessionHandle;

    fn instance_identity(&self) -> BackendInstanceIdentity
    where
        Self: 'static,
    {
        self.inner.instance_identity()
    }
}

impl<B, H, F, E> OpaqueProverConsumer<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueProverConsumer<F, E>,
{
}

impl<B, H, F, E> ProofAdmission<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: ProofAdmission<F, E>,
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
        self.inner
            .prepare_executor::<Cfg>(setup, schedules, plan, layout)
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

impl<B, H, F, E> OpaqueOpeningKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueOpeningKernel<F, E>,
{
    fn prepare_openings(
        &self,
        session: &Self::ProofSessionHandle,
        requests: &[GroupOpeningRequest<'_, E, Self::CommitmentHandle, Self::WitnessHandle>],
    ) -> Result<Vec<PreparedGroupOpening<E, Self::PreparedOpeningHandle>>, AkitaError> {
        self.inner.prepare_openings(session, requests)
    }

    fn probe_opening_fold(
        &self,
        context: &ProofContext,
        opening: &Self::PreparedOpeningHandle,
        plan: &ValidatedFoldProbePlan<'_>,
    ) -> Result<FoldProbeOutcome<Self::AcceptedFoldHandle>, AkitaError> {
        self.inner.probe_opening_fold(context, opening, plan)
    }
}

impl<B, H, F, E> OpaqueEorKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueEorKernel<F, E>,
{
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

impl<B, H, F, E> OpaqueRecursiveWitnessBuildKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueRecursiveWitnessBuildKernel<F, E> + OpaqueStage2Kernel<F, E>,
    H: Hooks<B, F, E>,
{
    fn prepare_root_group(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        handle: &Self::CommitmentHandle,
        request: &dyn Any,
    ) -> Result<(Vec<F>, Box<dyn Any + Send + Sync>), AkitaError> {
        self.hooks
            .prepare_root_group(&self.inner, session, context, handle, request)
    }

    fn build_root_group(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        preparation: &dyn Any,
        challenges: &Challenges,
        logical_len: usize,
        destination_ring_dimension: usize,
    ) -> Result<Option<Self::WitnessHandle>, AkitaError> {
        self.hooks.build_root_group(
            &self.inner,
            session,
            context,
            preparation,
            challenges,
            logical_len,
            destination_ring_dimension,
        )
    }

    fn import_root_witness(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        digits: Vec<i8>,
        destination_ring_dimension: usize,
    ) -> Result<Self::WitnessHandle, AkitaError> {
        self.inner
            .import_root_witness(session, context, digits, destination_ring_dimension)
    }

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

    #[cfg(feature = "projected-l2")]
    fn fork_recursive_witness_build(
        &self,
        build_handle: &Self::WitnessBuildHandle,
    ) -> Result<Self::WitnessBuildHandle, AkitaError> {
        self.hooks
            .fork_recursive_witness_build(&self.inner, build_handle)
    }

    #[cfg(feature = "projected-l2")]
    fn project_recursive_witness(
        &self,
        witness: &Self::WitnessHandle,
        shape: &ProjectedL2Shape,
        projections: &[Projection],
    ) -> Result<Option<ProjectedL2Message>, AkitaError> {
        self.hooks
            .project_recursive_witness(&self.inner, witness, shape, projections)
    }

    #[cfg(feature = "projected-l2")]
    fn recursive_witness_shifts(
        &self,
        witness: &Self::WitnessHandle,
        material: &Self::CommitmentMaterialHandle,
    ) -> Result<ProjectedL2Shifts<F>, AkitaError> {
        self.inner.recursive_witness_shifts(witness, material)
    }
}

impl<B, H, F, E> OpaqueWitnessCommitKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueWitnessCommitKernel<F, E>,
{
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

impl<B, H, F, E> OpaqueRelationWitnessKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueRelationWitnessKernel<F, E>,
{
    fn prepare_relation_witness(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &ValidatedRelationWitnessPlan,
    ) -> Result<PreparedRelationHandle<Self::RelationHandle>, AkitaError> {
        self.inner.prepare_relation_witness(witness_handle, plan)
    }
}

impl<B, H, F, E> OpaqueStage1Kernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueStage1Kernel<F, E>,
{
    fn begin_root_digit_range(
        &self,
        witness: &Self::WitnessHandle,
        domain: FlatBooleanDomain,
        equality_point: &[E],
        range: DigitRangePlan,
    ) -> Result<Self::Stage1SessionHandle, AkitaError> {
        self.inner
            .begin_root_digit_range(witness, domain, equality_point, range)
    }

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

impl<B, H, F, E> OpaqueStage2Kernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueRecursiveWitnessBuildKernel<F, E> + OpaqueStage2Kernel<F, E>,
    H: Hooks<B, F, E>,
{
    #[cfg(feature = "binary")]
    fn begin_root_relation(
        &self,
        witness: &Self::WitnessHandle,
        weights: NativeRootWeights<E>,
        compression_binary_weights: Vec<(usize, E)>,
        claim: E,
        norm_check: NormCheckTerms<'_, E>,
    ) -> Result<Self::Stage2SessionHandle, AkitaError> {
        self.hooks.begin_root_relation(
            &self.inner,
            witness,
            weights,
            compression_binary_weights,
            claim,
            norm_check,
        )
    }

    fn begin_stage2(
        &self,
        relation_handle: Self::RelationHandle,
        terms: RelationSumcheckTerms<'_, F, E>,
    ) -> Result<Self::Stage2SessionHandle, AkitaError> {
        self.inner.begin_stage2(relation_handle, terms)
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

impl<B, H, F, E> OpaqueStage3Kernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueStage3Kernel<F, E> + ProverHandleFamily<F, E>,
{
    type Stage3SessionHandle = B::Stage3SessionHandle;

    fn prepare_setup_batch(
        &self,
        request: SetupBatchRequest<'_, F, E, Self::ProofSessionHandle>,
    ) -> Result<(SetupBatchStatement<E>, Self::Stage3SessionHandle), AkitaError> {
        self.inner.prepare_setup_batch(request)
    }

    fn bind_setup_batch(
        &self,
        session: &mut Self::Stage3SessionHandle,
        statement: &SetupBatchStatement<E>,
        coefficients: &[E],
    ) -> Result<E, AkitaError> {
        self.inner
            .bind_setup_batch(session, statement, coefficients)
    }

    fn begin_stage3(
        &self,
        request: Stage3Request<'_, F, E, Self::ProofSessionHandle>,
    ) -> Result<(E, Self::Stage3SessionHandle), AkitaError> {
        self.inner.begin_stage3(request)
    }

    fn begin_factored_stage3(
        &self,
        request: FactoredStage3Request<'_, F, E, Self::ProofSessionHandle>,
    ) -> Result<(E, Self::Stage3SessionHandle), AkitaError> {
        self.inner.begin_factored_stage3(request)
    }

    #[cfg(feature = "binary")]
    fn begin_typed_stage3(
        &self,
        request: TypedStage3Request<
            '_,
            E,
            Self::ProofSessionHandle,
            <Self as ProverHandleFamily<F, E>>::CommitmentHandle,
        >,
    ) -> Result<(E, Self::Stage3SessionHandle), AkitaError> {
        self.inner.begin_typed_stage3(request)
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

impl<B, H, F, E> OpaqueTerminalFoldKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueTerminalFoldKernel<F, E>,
{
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

impl<B, H, F, E> OpaqueWitnessOpeningKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueWitnessOpeningKernel<F, E>,
{
    fn prepare_native_witness_opening(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &ValidatedRecursiveGroupOpeningPlan<'_, E>,
    ) -> Result<PreparedGroupOpening<E, Self::PreparedOpeningHandle>, AkitaError> {
        self.inner
            .prepare_native_witness_opening(witness_handle, plan)
    }

    fn terminal_native_witness_opening(
        &self,
        opening_handle: Self::PreparedOpeningHandle,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        self.inner.terminal_native_witness_opening(opening_handle)
    }
}

impl<B, H, F, E> OpaqueResourceReleaseKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: OpaqueResourceReleaseKernel<F, E>,
{
    fn release_witness_handle(
        &self,
        witness_handle: Self::WitnessHandle,
    ) -> Result<(), AkitaError> {
        self.inner.release_witness_handle(witness_handle)
    }
}

impl<B, H, F, E> SuccessorExportKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: SuccessorExportKernel<F, E>,
{
    type ExportPacket = B::ExportPacket;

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

impl<B, H, F, E> SuccessorImportKernel<F, E> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: SuccessorImportKernel<F, E>,
{
    type ImportPacket = B::ImportPacket;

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

impl<B, H, F, M> TerminalCommitmentMaterialKernel<F, M> for Forwarding<B, H>
where
    F: Field + CanonicalEncoding,
    M: CommitmentRelationMaterial<F>,
    B: TerminalCommitmentMaterialKernel<F, M>,
{
    fn terminal_message(&self, material: &M) -> Result<TerminalTFieldsMessage<F>, AkitaError> {
        self.inner.terminal_message(material)
    }

    fn consume_terminal_row(&self, material: M) -> Result<RingVec<F>, AkitaError> {
        self.inner.consume_terminal_row(material)
    }
}
