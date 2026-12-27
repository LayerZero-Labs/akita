use super::{
    AcceptedFoldHandle, FoldProbeOutcome, PreparedGroupOpening, PreparedRelationHandle,
    RecursiveWitnessBuildStart, RecursiveWitnessFoldInput, RecursiveWitnessHandle,
    WitnessCommitmentOutput,
};
use akita_error::AkitaError;
use jolt_field::{CanonicalEncoding, Field};
use jolt_poly::UnivariatePoly;

/// Coherent opaque handles for a backend implementation.
pub trait ProverHandleFamily<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    /// Identity of the instance that owns this handle family.
    fn instance_identity(&self) -> super::BackendInstanceIdentity
    where
        Self: 'static;

    type CommitmentHandle: super::CommitmentHandleMetadata + Clone + Send + Sync + 'static;
    type EorPreparationHandle: Send;
    type EorSessionHandle: Send;
    type PreparedOpeningHandle: Send + 'static;
    type CommitmentMaterialHandle: crate::backend::CommitmentRelationMaterial<F> + Send + 'static;
    type AcceptedFoldHandle: AcceptedFoldHandle;
    type AcceptedTerminalFoldHandle: Send + 'static;
    type WitnessBuildHandle: Send + 'static;
    type WitnessHandle: RecursiveWitnessHandle;
    type RelationHandle: Send + 'static;
    type Stage1SessionHandle: Send + 'static;
    type Stage2SessionHandle: Send + 'static;
}

/// An identity-bearing consumer that operates on handles within a proof scope.
pub trait OpaqueProverConsumer<F, E>: ProverHandleFamily<F, E> + super::ProofScopeConsumer
where
    F: Field + CanonicalEncoding,
    E: Field,
{
}

/// Admission and canonical encoding of the terminal public response.
pub trait OpaqueTerminalFoldKernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    fn probe_terminal_fold(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &crate::backend::ValidatedTerminalFoldProbePlan<'_>,
    ) -> Result<FoldProbeOutcome<Self::AcceptedTerminalFoldHandle>, AkitaError>;

    fn encode_terminal_fold(
        &self,
        terminal_fold_handle: Self::AcceptedTerminalFoldHandle,
        plan: &crate::backend::ValidatedTerminalZEncodingPlan,
    ) -> Result<Vec<u8>, AkitaError>;
}

/// Two-phase construction of a complete private recursive witness.
pub trait OpaqueRecursiveWitnessBuildKernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    /// Extension seam: prepare a native group's public payload and opaque private state.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    fn prepare_root_group(
        &self,
        _session: &Self::ProofSessionHandle,
        _context: &super::ProofContext,
        _handle: &Self::CommitmentHandle,
        _request: &dyn std::any::Any,
    ) -> Result<(Vec<F>, Box<dyn std::any::Any + Send + Sync>), AkitaError> {
        Err(AkitaError::InvalidInput(
            "backend does not prepare native root groups".into(),
        ))
    }

    /// Extension seam: construct one admitted native root after the response challenge.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    #[allow(clippy::too_many_arguments)]
    fn build_root_group(
        &self,
        _session: &Self::ProofSessionHandle,
        _context: &super::ProofContext,
        _preparation: &dyn std::any::Any,
        _challenges: &akita_challenges::Challenges,
        _logical_len: usize,
        _destination_ring_dimension: usize,
    ) -> Result<Option<Self::WitnessHandle>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "backend does not build native root groups".into(),
        ))
    }

    /// Extension seam: import a coefficient table into the admitted root scope.
    /// Native root producers attach through <https://github.com/LayerZero-Labs/akita/issues/285>.
    fn import_root_witness(
        &self,
        _session: &Self::ProofSessionHandle,
        _context: &super::ProofContext,
        _digits: Vec<i8>,
        _destination_ring_dimension: usize,
    ) -> Result<Self::WitnessHandle, AkitaError> {
        Err(AkitaError::InvalidInput(
            "backend does not import root witnesses".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_recursive_witness(
        &self,
        session: &Self::ProofSessionHandle,
        context: &super::ProofContext,
        prepared_opening_handles: &[Self::PreparedOpeningHandle],
        commitment_material_handles: Vec<Self::CommitmentMaterialHandle>,
        level: &akita_params::CommittedGroupParams,
        opening_batch: &akita_params::OpeningClaimsLayout,
        relation_rhs_layout: &akita_params::RelationRhsLayout,
        group_commitments: &[akita_types::RingVec<F>],
    ) -> Result<RecursiveWitnessBuildStart<F, E, Self::WitnessBuildHandle>, AkitaError>;

    fn finish_recursive_witness(
        &self,
        build_handle: Self::WitnessBuildHandle,
        fold_inputs: Vec<RecursiveWitnessFoldInput<Self::AcceptedFoldHandle>>,
        relation: &akita_types::RingRelationInstance<F>,
        plan: &crate::backend::ValidatedRecursiveWitnessPlan<'_, F>,
    ) -> Result<Self::WitnessHandle, AkitaError>;

    /// A second handle on the build state of `build_handle`, which a
    /// projected-L2 level's fold attempt finishes while the original stays
    /// for the next attempt.
    ///
    /// A fork shares only state that finishing a build reads and never
    /// writes, so finishing either handle leaves the other's build intact.
    #[cfg(feature = "projected-l2")]
    fn fork_recursive_witness_build(
        &self,
        _build_handle: &Self::WitnessBuildHandle,
    ) -> Result<Self::WitnessBuildHandle, AkitaError> {
        Err(AkitaError::UnsupportedSchedule(
            "backend does not fork a recursive witness build for projected L2 fold attempts".into(),
        ))
    }

    /// A projected-L2 level's message from its successor witness: every
    /// part's image under its projection and every square set's exact square
    /// sum, in shape order. `projections[j]` is part `j`'s projection,
    /// sampled from its seed with the plan
    /// [`ProjectedL2Shape::projection_plan`](akita_params::ProjectedL2Shape::projection_plan)
    /// selects.
    ///
    /// On a level that shifts its response the message carries every plane's
    /// linear sum ([`Self::recursive_witness_shifts`]).
    ///
    /// Returns `None` when an image fails its plan's acceptance check, which
    /// aborts the fold attempt. A returned message passes every check of the
    /// verifier's decode.
    #[cfg(feature = "projected-l2")]
    fn project_recursive_witness(
        &self,
        _witness: &Self::WitnessHandle,
        _shape: &akita_params::ProjectedL2Shape,
        _projections: &[akita_projection::Projection],
    ) -> Result<Option<akita_types::ProjectedL2Message>, AkitaError> {
        Err(AkitaError::UnsupportedSchedule(
            "backend does not project a recursive witness for the projected L2 norm check".into(),
        ))
    }

    /// A projected-L2 level's shift message from its committed successor
    /// witness and that commitment's material: the shift `T` whose `z + T·1`
    /// the response digits decompose, picked by
    /// [`akita_params::choose_response_shift`], the shift `T_T` whose
    /// `x̄ + T_T·1` the commitment's inner-image digits decompose, and the
    /// flip bit `f` whose committed compression digits `y'` stand for
    /// `y = (1 − 2f)·y' − f`. Each value is present exactly when the
    /// witness's level, or for `T_T` its successor, has it.
    #[cfg(feature = "projected-l2")]
    fn recursive_witness_shifts(
        &self,
        _witness: &Self::WitnessHandle,
        _material: &Self::CommitmentMaterialHandle,
    ) -> Result<akita_types::ProjectedL2Shifts<F>, AkitaError> {
        Err(AkitaError::UnsupportedSchedule(
            "backend does not shift a projected L2 witness".into(),
        ))
    }
}

/// Commitment transition that consumes and replaces a witness handle.
pub trait OpaqueWitnessCommitKernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    fn commit_witness(
        &self,
        witness_handle: Self::WitnessHandle,
        plan: &crate::backend::ValidatedRecursiveWitnessCommitPlan,
    ) -> Result<
        WitnessCommitmentOutput<F, Self::WitnessHandle, Self::CommitmentMaterialHandle>,
        AkitaError,
    >;

    /// Transfer a fully consumed current-level witness to the next fold level.
    fn advance_witness_level(
        &self,
        witness_handle: &mut Self::WitnessHandle,
    ) -> Result<(), AkitaError>;
}

/// Prepare private packed relation state from a recursive witness handle.
pub trait OpaqueRelationWitnessKernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    fn prepare_relation_witness(
        &self,
        witness_handle: &Self::WitnessHandle,
        plan: &crate::backend::ValidatedRelationWitnessPlan,
    ) -> Result<PreparedRelationHandle<Self::RelationHandle>, AkitaError>;
}

/// Stage 1 interactive kernel over a private mutable session.
pub trait OpaqueStage1Kernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    /// Extension seam: range-check an admitted coefficient table independently of its native ring.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    fn begin_root_digit_range(
        &self,
        _witness: &Self::WitnessHandle,
        _domain: akita_params::FlatBooleanDomain,
        _equality_point: &[E],
        _range: akita_params::DigitRangePlan,
    ) -> Result<Self::Stage1SessionHandle, AkitaError> {
        Err(AkitaError::InvalidInput(
            "backend does not range-check native root witnesses".into(),
        ))
    }

    fn begin_stage1(
        &self,
        relation_handle: &Self::RelationHandle,
        plan: &crate::backend::ValidatedStage1Plan<E>,
    ) -> Result<Self::Stage1SessionHandle, AkitaError>;

    fn stage1_round_polynomial(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        step: crate::backend::Stage1Step,
        round: usize,
        previous_claim: E,
    ) -> Result<crate::backend::Stage1RoundPolynomial<E>, AkitaError>;

    fn bind_stage1_challenge(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        step: crate::backend::Stage1Step,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError>;

    fn stage1_public_transition(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        step: crate::backend::Stage1Step,
    ) -> Result<crate::backend::Stage1PublicTransition<E>, AkitaError>;

    fn bind_stage1_batch_challenge(
        &self,
        session_handle: &mut Self::Stage1SessionHandle,
        transition: crate::backend::Stage1Transition,
        challenge: E,
    ) -> Result<(), AkitaError>;

    fn finish_stage1(
        &self,
        session_handle: Self::Stage1SessionHandle,
    ) -> Result<crate::backend::Stage1FinalClaims<E>, AkitaError>;
}

/// Stage 2 interactive kernel over a private mutable session.
pub trait OpaqueStage2Kernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    /// Extension seam: combine direct public linear weights with the ordinary range-image relation.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    /// The weights keep their structured families; the backend chooses how
    /// to serve them to its rounds.
    /// Sparse compression binary weights optionally add per-address `w(w+1)` predicates.
    #[cfg(feature = "binary")]
    fn begin_root_relation(
        &self,
        _witness: &Self::WitnessHandle,
        _weights: akita_types::native_root_relation::NativeRootWeights<E>,
        _compression_binary_weights: Vec<(usize, E)>,
        _claim: E,
        _norm_check: akita_types::NormCheckTerms<'_, E>,
    ) -> Result<Self::Stage2SessionHandle, AkitaError> {
        Err(AkitaError::InvalidInput(
            "backend does not compile native root relations".into(),
        ))
    }

    fn begin_stage2(
        &self,
        relation_handle: Self::RelationHandle,
        terms: crate::backend::RelationSumcheckTerms<'_, F, E>,
    ) -> Result<Self::Stage2SessionHandle, AkitaError>;

    fn stage2_input_claim(
        &self,
        session_handle: &Self::Stage2SessionHandle,
    ) -> Result<E, AkitaError>;

    fn stage2_num_rounds(
        &self,
        session_handle: &Self::Stage2SessionHandle,
    ) -> Result<usize, AkitaError>;

    fn stage2_round_polynomial(
        &self,
        session_handle: &mut Self::Stage2SessionHandle,
        round: usize,
        previous_claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError>;

    fn bind_stage2_challenge(
        &self,
        session_handle: &mut Self::Stage2SessionHandle,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError>;

    fn finish_stage2(
        &self,
        session_handle: Self::Stage2SessionHandle,
    ) -> Result<crate::backend::RelationWitnessFinalClaims<E>, AkitaError>;
}

/// Witness opening and extension-opening-reduction lifecycle.
pub trait OpaqueWitnessOpeningKernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    /// Prepare a native-ring opening without exposing the witness storage.
    fn prepare_native_witness_opening(
        &self,
        _witness_handle: &Self::WitnessHandle,
        _plan: &crate::backend::ValidatedRecursiveGroupOpeningPlan<'_, E>,
    ) -> Result<PreparedGroupOpening<E, Self::PreparedOpeningHandle>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "consumer does not support native recursive-witness opening".into(),
        ))
    }

    /// Consume a retained native opening as terminal evaluation-trace rows.
    fn terminal_native_witness_opening(
        &self,
        _opening_handle: Self::PreparedOpeningHandle,
    ) -> Result<Vec<akita_types::RingVec<F>>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "consumer does not support terminal native witness opening".into(),
        ))
    }
}

/// Explicit early release for a long-lived recursive witness handle.
pub trait OpaqueResourceReleaseKernel<F, E>: OpaqueProverConsumer<F, E>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    fn release_witness_handle(&self, witness_handle: Self::WitnessHandle)
        -> Result<(), AkitaError>;
}
