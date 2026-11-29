//! Actual admitted commitment ownership for selected root and prefix sessions.

use crate::native_root::{CpuSelectedProof, CpuSelectedRootWitness, SelectedLiveBinding};
use crate::opaque::owned::{CommitmentHandle, CommittedSource, OwnedPolynomials};
use akita_error::AkitaError;
use akita_prover::backend::{ProofAdmission, ProofContext};
use akita_transcript::full_prefix::BorrowedPcsChannel;
use jolt_field::Prime128Offset275 as P;
use std::sync::Arc;

impl SelectedLiveBinding {
    /// Validate the current lease and the exact eagerly admitted source ID.
    pub(crate) fn validate(&self) -> Result<(), AkitaError> {
        self.operation
            .validate_owner(self.owner.backend_id(), self.owner.setup_digest(), 0)?;
        let group = self
            .operation
            .group_index()
            .ok_or(AkitaError::InvalidProof)?;
        let context = ProofContext::new(
            self.owner.backend_id(),
            self.owner.setup_digest(),
            self.operation.scope_id(),
            0,
        )
        .for_group(group);
        let scope = self.operation.scope_lease();
        scope.validate_owner(&self.owner)?;
        scope.validate_commitment(&context, self.commitment.committed.commitment_id)?;
        if !self.material.same_material(self.context.material())
            || self.commitment.owner != self.owner.backend_id()
        {
            return Err(AkitaError::InvalidInput(
                "selected live material/source owner".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn require_context(
        &self,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<(), AkitaError> {
        self.validate()?;
        self.context.require_same(channel)
    }
}

impl CpuSelectedProof<'_> {
    /// Compile the fused root polynomial against the single actual admitted
    /// root handle. The caller supplies transcript-bound mathematical inputs;
    /// this kernel endpoint still requires the ordinary continuation opening.
    pub fn begin_root_sumcheck(
        &self,
        linear: akita_types::native_root_relation::NativeRootWeights<P>,
        negative_binary: Vec<(usize, P)>,
        equality_point: Vec<P>,
        range_batch: P,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<crate::binary_root::CpuSelectedRootSession, AkitaError> {
        use akita_prover::backend::RelationCompiler;
        self.validate_context(channel)?;
        if channel.next_role()? != 522 {
            return Err(AkitaError::InvalidProof);
        }
        self.setup.backend.compile_relation(
            akita_types::native_root_relation::SelectedRootRequest {
                material: &self.setup.material,
                witness: self.root.as_ref().ok_or(AkitaError::InvalidProof)?,
                linear,
                negative_binary,
                equality_point,
                range_batch,
            },
        )
    }

    pub(crate) fn bind_commitment(
        &self,
        handle: &CommitmentHandle<P, P>,
        group: usize,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<SelectedLiveBinding, AkitaError> {
        self.validate_context(channel)?;
        let context = self
            .setup
            .backend
            .proof_context(&self.session, 0)?
            .for_group(group);
        self.session
            .scope_lease()
            .validate_commitment(&context, handle.committed.commitment_id)?;
        let binding = SelectedLiveBinding {
            owner: Arc::clone(self.setup.backend.owner()),
            operation: self.setup.backend.binding(&self.session, &context)?,
            material: self.setup.material.clone(),
            context: self.context.clone(),
            commitment: handle.clone(),
        };
        binding.require_context(channel)?;
        Ok(binding)
    }

    /// Commit the actual root digits through the canonical Raw executor, then
    /// eagerly admit THAT immutable handle as first receiver group1. No second
    /// ReadyInput witness or manually advanced legacy phase is constructed.
    pub fn commit_root(
        &mut self,
        relation: &mut crate::native_root::CpuSelectedRootRelation,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<&CpuSelectedRootWitness, AkitaError> {
        use crate::commitment::{
            CommitmentExecutionPlan, CommitmentExecutor, IntoPortableCommitmentState,
            PortableStatePolicy,
        };
        use akita_params::{
            layout::selected_response::{continuation_resource_plan, ROOT_PHYSICAL_CELLS},
            sis::{CommittedSourceClass, CommittedSourceContract},
            DecompositionParams,
        };
        self.validate_context(channel)?;
        relation.binding.require_context(channel)?;
        if self.root.is_some()
            || channel.next_role()? != 517
            || !self
                .setup
                .material
                .same_material(relation.layout.material())
            || relation.binding.operation.scope_id() != self.session.scope_id()
            || !Arc::ptr_eq(
                &relation.binding.commitment.committed,
                &self.setup.prefix.commitment_handle.committed,
            )
            || relation.witness.len() != ROOT_PHYSICAL_CELLS
            || relation.witness.iter().any(|d| !(-8..=7).contains(d))
        {
            return Err(AkitaError::InvalidInput(
                "selected root commit context/digits".into(),
            ));
        }
        let (continuation, layout) = continuation_resource_plan()?;
        let params = continuation
            .root
            .params
            .groups()
            .get(1)
            .ok_or(AkitaError::InvalidProof)?
            .profile;
        let source = super::selected_root_source::selected_root_source(std::mem::take(
            &mut relation.witness,
        ))?;
        let prepared = self.setup.backend.prepared()?;
        let executor = CommitmentExecutor::cpu(
            &self.setup.backend,
            prepared,
            &prepared.expanded,
            Vec::new(),
            PortableStatePolicy,
        )?;
        let plan =
            CommitmentExecutionPlan::for_relation_group(&continuation.root.params, &layout, 1, 0)?;
        let sources: [&dyn crate::commitment::CommitmentSource<P>; 1] = [&source];
        executor.preflight_portable_export(&plan, &sources)?;
        let (payload, state) = executor.execute_uncompressed(&plan, &sources)?.into_parts();
        let inner = CommitmentHandle {
            owner: self.setup.backend.owner_id(),
            committed: Arc::new(CommittedSource {
                source: Arc::new(OwnedPolynomials {
                    polynomials: vec![source],
                }),
                metadata: akita_prover::SourceMetadata::try_new(1, 25)?,
                commitment_id: self.setup.backend.owner().next_operation_id()?,
                parameters: params,
                producer_contract: CommittedSourceContract::try_new(
                    CommittedSourceClass::BalancedSignedDigit,
                    DecompositionParams {
                        log_basis: 4,
                        log_commit_bound: 128,
                        log_open_bound: None,
                    },
                )?,
                public: akita_types::Commitment::new(payload),
                retained: Some(state.into_portable_hint()?),
            }),
        };
        let context = self
            .setup
            .backend
            .proof_context(&self.session, 0)?
            .for_group(1);
        let material_handle = self.setup.backend.validate_commitment(
            &self.session,
            &context,
            &inner,
            &params,
            &inner.committed.public,
        )?;
        let binding = self.bind_commitment(&inner, 1, channel)?;
        self.root = Some(CpuSelectedRootWitness {
            inner,
            binding,
            material_handle,
        });
        self.root.as_ref().ok_or(AkitaError::InvalidProof)
    }
}

impl CpuSelectedRootWitness {
    /// The actual Raw root-witness public artifact, not the initial binary
    /// source commitment. Requires its still-live eagerly admitted group1.
    pub fn commitment_fields(&self) -> Result<&[P], AkitaError> {
        self.binding.validate()?;
        Ok(self.inner.committed.public.0.coeffs())
    }

    pub(crate) fn digits(&self) -> Result<Vec<i8>, AkitaError> {
        use crate::commitment::{
            compile_commitment_request, BackendKindId, CommitmentRequestCapabilities,
            PolynomialRepresentation,
        };
        self.binding.validate()?;
        if !Arc::ptr_eq(&self.binding.commitment.committed, &self.inner.committed) {
            return Err(AkitaError::InvalidProof);
        }
        let sources = self.inner.committed.source.commitment_sources();
        let mut capabilities = CommitmentRequestCapabilities::split::<()>(
            BackendKindId::of::<crate::CpuBackend<P, P>>("selected-root-cpu-source")?,
            Vec::new(),
        );
        capabilities.accept_any_standard_type();
        let inner_plan =
            crate::opaque::CommitInnerPlan::from_profile(&self.inner.committed.parameters);
        let resolved =
            compile_commitment_request(&inner_plan, &sources, &capabilities)?.materialize(None)?;
        match resolved.as_slice() {
            [source] => match source.representation() {
                Some(PolynomialRepresentation::ShortNorm(packed))
                    if packed.live_coefficient_len()
                        == akita_params::layout::selected_response::ROOT_PHYSICAL_CELLS =>
                {
                    Ok(packed
                        .packed_view()
                        .iter()
                        .take(packed.live_coefficient_len())
                        .collect())
                }
                _ => Err(AkitaError::InvalidProof),
            },
            _ => Err(AkitaError::InvalidProof),
        }
    }
}
