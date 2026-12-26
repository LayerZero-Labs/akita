//! Test-only forwarding of the prover backend capabilities from a wrapper
//! with an `inner` CPU backend to that backend, for backends that alter one
//! step of an honest prover. A wrapper names the methods it serves itself;
//! each named method calls the wrapper's own method of the given name with
//! the same arguments.

/// Call `inner.$method`, or the wrapper's own `$custom` when one is named.
macro_rules! forward_call {
    ($self:ident.$method:ident() ($($arg:expr),*)) => {
        $self.inner.$method($($arg),*)
    };
    ($self:ident.$method:ident($custom:ident) ($($arg:expr),*)) => {
        $self.$custom($($arg),*)
    };
}

/// Implement every prover backend trait for `$wrapper` by forwarding to its
/// `inner` field, a `$native` backend over `$F` and `$E`. The optional
/// `prepare_root_group`, `build_root_group` and `begin_root_relation` entries
/// route those methods to the wrapper's own methods instead, and the items of
/// an optional `recursive_witness_build` block join that trait's impl.
/// `fork_recursive_witness_build` and `project_recursive_witness` are not
/// forwarded: without that block they keep the trait's refusing defaults.
macro_rules! forward_backend {
    (
        $wrapper:ty => $native:ty, F = $F:ty, E = $E:ty
        $(, prepare_root_group = $prepare_root_group:ident)?
        $(, build_root_group = $build_root_group:ident)?
        $(, begin_root_relation = $begin_root_relation:ident)?
        $(; recursive_witness_build { $($recursive_witness_build:tt)* })?
    ) => {
        const _: () = {
        #[allow(
            unused_imports,
            reason = "a CPU backend method of the same name serves some calls"
        )]
        use ::akita_prover::backend::{
            OpaqueEorKernel as _, OpaqueOpeningKernel as _,
            OpaqueRecursiveWitnessBuildKernel as _, OpaqueRelationWitnessKernel as _,
            OpaqueResourceReleaseKernel as _, OpaqueStage1Kernel as _, OpaqueStage2Kernel as _,
            OpaqueStage3Kernel as _, OpaqueTerminalFoldKernel as _,
            OpaqueWitnessCommitKernel as _, OpaqueWitnessOpeningKernel as _,
            ProofAdmission as _, ProofScopeConsumer as _, ProverHandleFamily as _,
            SuccessorExportKernel as _, SuccessorImportKernel as _,
            TerminalCommitmentMaterialKernel as _,
        };

        impl ::akita_prover::backend::ProofScopeConsumer for $wrapper {
            type ProofSessionHandle =
                <$native as ::akita_prover::backend::ProofScopeConsumer>::ProofSessionHandle;
            fn finish_scope(
                &self,
                session: &Self::ProofSessionHandle,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner.finish_scope(session)
            }
            fn abort_scope_best_effort(&self, session: &Self::ProofSessionHandle) {
                self.inner.abort_scope_best_effort(session)
            }
        }

        impl ::akita_prover::backend::ProverHandleFamily<$F, $E> for $wrapper {
            type CommitmentHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::CommitmentHandle;
            type EorPreparationHandle = <$native as ::akita_prover::backend::ProverHandleFamily<
                $F,
                $E,
            >>::EorPreparationHandle;
            type EorSessionHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::EorSessionHandle;
            type PreparedOpeningHandle = <$native as ::akita_prover::backend::ProverHandleFamily<
                $F,
                $E,
            >>::PreparedOpeningHandle;
            type CommitmentMaterialHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<
                    $F,
                    $E,
                >>::CommitmentMaterialHandle;
            type AcceptedFoldHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::AcceptedFoldHandle;
            type AcceptedTerminalFoldHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<
                    $F,
                    $E,
                >>::AcceptedTerminalFoldHandle;
            type WitnessBuildHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::WitnessBuildHandle;
            type WitnessHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::WitnessHandle;
            type RelationHandle =
                <$native as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::RelationHandle;
            type Stage1SessionHandle = <$native as ::akita_prover::backend::ProverHandleFamily<
                $F,
                $E,
            >>::Stage1SessionHandle;
            type Stage2SessionHandle = <$native as ::akita_prover::backend::ProverHandleFamily<
                $F,
                $E,
            >>::Stage2SessionHandle;
            fn instance_identity(&self) -> ::akita_prover::backend::BackendInstanceIdentity
            where
                Self: 'static,
            {
                self.inner.instance_identity()
            }
        }

        impl ::akita_prover::backend::OpaqueProverConsumer<$F, $E> for $wrapper {}

        impl ::akita_prover::backend::ProofAdmission<$F, $E> for $wrapper {
            fn prepare_executor<Cfg>(
                &self,
                setup: &::akita_types::AkitaSetupDescriptor,
                schedules: &::akita_config::TrustedScheduleCatalog<Cfg>,
                plan: &::akita_params::FoldSchedule,
                layout: &::akita_params::OpeningClaimsLayout,
            ) -> Result<Self::ProofSessionHandle, ::akita_error::AkitaError>
            where
                Cfg: ::akita_config::CommitmentConfig<Field = $F, ExtField = $E>,
            {
                self.inner
                    .prepare_executor::<Cfg>(setup, schedules, plan, layout)
            }
            fn begin_fold(
                &self,
                session: &Self::ProofSessionHandle,
                requirements: &::akita_prover::backend::FoldExecutionRequirements<'_>,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner.begin_fold(session, requirements)
            }
            fn proof_context(
                &self,
                session: &Self::ProofSessionHandle,
                level: u32,
            ) -> Result<::akita_prover::backend::ProofContext, ::akita_error::AkitaError> {
                self.inner.proof_context(session, level)
            }
            fn validate_commitment(
                &self,
                session: &Self::ProofSessionHandle,
                context: &::akita_prover::backend::ProofContext,
                handle: &Self::CommitmentHandle,
                parameters: &::akita_params::GroupCommitPhaseParams,
                commitment: &::akita_types::Commitment<$F>,
            ) -> Result<Self::CommitmentMaterialHandle, ::akita_error::AkitaError> {
                self.inner
                    .validate_commitment(session, context, handle, parameters, commitment)
            }
        }

        impl ::akita_prover::backend::OpaqueOpeningKernel<$F, $E> for $wrapper {
            fn prepare_openings(
                &self,
                session: &Self::ProofSessionHandle,
                requests: &[::akita_prover::backend::GroupOpeningRequest<
                    '_,
                    $E,
                    Self::CommitmentHandle,
                    Self::WitnessHandle,
                >],
            ) -> Result<
                Vec<
                    ::akita_prover::backend::PreparedGroupOpening<
                        $E,
                        Self::PreparedOpeningHandle,
                    >,
                >,
                ::akita_error::AkitaError,
            > {
                self.inner.prepare_openings(session, requests)
            }
            fn probe_opening_fold(
                &self,
                context: &::akita_prover::backend::ProofContext,
                opening: &Self::PreparedOpeningHandle,
                plan: &::akita_prover::backend::ValidatedFoldProbePlan<'_>,
            ) -> Result<
                ::akita_prover::backend::FoldProbeOutcome<Self::AcceptedFoldHandle>,
                ::akita_error::AkitaError,
            > {
                self.inner.probe_opening_fold(context, opening, plan)
            }
        }

        impl ::akita_prover::backend::OpaqueEorKernel<$F, $E> for $wrapper {
            fn prepare_eor(
                &self,
                session: &Self::ProofSessionHandle,
                context: &::akita_prover::backend::ProofContext,
                layout: &::akita_params::OpeningClaimsLayout,
                groups: &[::akita_prover::backend::EorGroupRequest<
                    '_,
                    $E,
                    Self::CommitmentHandle,
                    Self::WitnessHandle,
                >],
            ) -> Result<
                ::akita_prover::backend::PreparedEor<$E, Self::EorPreparationHandle>,
                ::akita_error::AkitaError,
            > {
                self.inner.prepare_eor(session, context, layout, groups)
            }
            fn begin_eor(
                &self,
                preparation: Self::EorPreparationHandle,
                eta: &[$E],
                coefficients: &[$E],
            ) -> Result<($E, Self::EorSessionHandle), ::akita_error::AkitaError> {
                self.inner.begin_eor(preparation, eta, coefficients)
            }
            fn eor_round(
                &self,
                session: &mut Self::EorSessionHandle,
                round: usize,
                claim: $E,
            ) -> Result<::jolt_poly::UnivariatePoly<$E>, ::akita_error::AkitaError> {
                self.inner.eor_round(session, round, claim)
            }
            fn bind_eor_round(
                &self,
                session: &mut Self::EorSessionHandle,
                round: usize,
                challenge: $E,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner.bind_eor_round(session, round, challenge)
            }
            fn finish_eor(
                &self,
                session: Self::EorSessionHandle,
            ) -> Result<Vec<$E>, ::akita_error::AkitaError> {
                self.inner.finish_eor(session)
            }
        }

        impl ::akita_prover::backend::OpaqueRecursiveWitnessBuildKernel<$F, $E> for $wrapper {
            fn prepare_root_group(
                &self,
                session: &Self::ProofSessionHandle,
                context: &::akita_prover::backend::ProofContext,
                handle: &Self::CommitmentHandle,
                request: &dyn ::std::any::Any,
            ) -> Result<
                (Vec<$F>, Box<dyn ::std::any::Any + Send + Sync>),
                ::akita_error::AkitaError,
            > {
                forward_call!(self.prepare_root_group($($prepare_root_group)?)
                    (session, context, handle, request))
            }
            fn build_root_group(
                &self,
                session: &Self::ProofSessionHandle,
                context: &::akita_prover::backend::ProofContext,
                preparation: &dyn ::std::any::Any,
                challenges: &::akita_challenges::Challenges,
                logical_len: usize,
                destination_ring_dimension: usize,
            ) -> Result<Option<Self::WitnessHandle>, ::akita_error::AkitaError> {
                forward_call!(self.build_root_group($($build_root_group)?)
                    (
                        session,
                        context,
                        preparation,
                        challenges,
                        logical_len,
                        destination_ring_dimension
                    ))
            }
            fn import_root_witness(
                &self,
                session: &Self::ProofSessionHandle,
                context: &::akita_prover::backend::ProofContext,
                digits: Vec<i8>,
                destination_ring_dimension: usize,
            ) -> Result<Self::WitnessHandle, ::akita_error::AkitaError> {
                self.inner
                    .import_root_witness(session, context, digits, destination_ring_dimension)
            }
            fn begin_recursive_witness(
                &self,
                session: &Self::ProofSessionHandle,
                context: &::akita_prover::backend::ProofContext,
                prepared_opening_handles: &[Self::PreparedOpeningHandle],
                commitment_material_handles: Vec<Self::CommitmentMaterialHandle>,
                level: &::akita_params::CommittedGroupParams,
                opening_batch: &::akita_params::OpeningClaimsLayout,
                relation_rhs_layout: &::akita_params::RelationRhsLayout,
                group_commitments: &[::akita_types::RingVec<$F>],
            ) -> Result<
                ::akita_prover::backend::RecursiveWitnessBuildStart<
                    $F,
                    $E,
                    Self::WitnessBuildHandle,
                >,
                ::akita_error::AkitaError,
            > {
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
                fold_inputs: Vec<
                    ::akita_prover::backend::RecursiveWitnessFoldInput<Self::AcceptedFoldHandle>,
                >,
                relation: &::akita_types::RingRelationInstance<$F>,
                plan: &::akita_prover::backend::ValidatedRecursiveWitnessPlan<'_, $F>,
            ) -> Result<Self::WitnessHandle, ::akita_error::AkitaError> {
                self.inner
                    .finish_recursive_witness(build_handle, fold_inputs, relation, plan)
            }
            $($($recursive_witness_build)*)?
        }

        impl ::akita_prover::backend::OpaqueWitnessCommitKernel<$F, $E> for $wrapper {
            fn commit_witness(
                &self,
                witness_handle: Self::WitnessHandle,
                plan: &::akita_prover::backend::ValidatedRecursiveWitnessCommitPlan,
            ) -> Result<
                ::akita_prover::backend::WitnessCommitmentOutput<
                    $F,
                    Self::WitnessHandle,
                    Self::CommitmentMaterialHandle,
                >,
                ::akita_error::AkitaError,
            > {
                self.inner.commit_witness(witness_handle, plan)
            }
            fn advance_witness_level(
                &self,
                witness_handle: &mut Self::WitnessHandle,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner.advance_witness_level(witness_handle)
            }
        }

        impl ::akita_prover::backend::OpaqueRelationWitnessKernel<$F, $E> for $wrapper {
            fn prepare_relation_witness(
                &self,
                witness_handle: &Self::WitnessHandle,
                plan: &::akita_prover::backend::ValidatedRelationWitnessPlan,
            ) -> Result<
                ::akita_prover::backend::PreparedRelationHandle<Self::RelationHandle>,
                ::akita_error::AkitaError,
            > {
                self.inner.prepare_relation_witness(witness_handle, plan)
            }
        }

        impl ::akita_prover::backend::OpaqueStage1Kernel<$F, $E> for $wrapper {
            fn begin_root_digit_range(
                &self,
                witness: &Self::WitnessHandle,
                domain: ::akita_params::FlatBooleanDomain,
                equality_point: &[$E],
                range: ::akita_params::DigitRangePlan,
            ) -> Result<Self::Stage1SessionHandle, ::akita_error::AkitaError> {
                self.inner
                    .begin_root_digit_range(witness, domain, equality_point, range)
            }
            fn begin_stage1(
                &self,
                relation_handle: &Self::RelationHandle,
                plan: &::akita_prover::backend::ValidatedStage1Plan<$E>,
            ) -> Result<Self::Stage1SessionHandle, ::akita_error::AkitaError> {
                self.inner.begin_stage1(relation_handle, plan)
            }
            fn stage1_round_polynomial(
                &self,
                session_handle: &mut Self::Stage1SessionHandle,
                step: ::akita_prover::backend::Stage1Step,
                round: usize,
                previous_claim: $E,
            ) -> Result<
                ::akita_prover::backend::Stage1RoundPolynomial<$E>,
                ::akita_error::AkitaError,
            > {
                self.inner
                    .stage1_round_polynomial(session_handle, step, round, previous_claim)
            }
            fn bind_stage1_challenge(
                &self,
                session_handle: &mut Self::Stage1SessionHandle,
                step: ::akita_prover::backend::Stage1Step,
                round: usize,
                challenge: $E,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner
                    .bind_stage1_challenge(session_handle, step, round, challenge)
            }
            fn stage1_public_transition(
                &self,
                session_handle: &mut Self::Stage1SessionHandle,
                step: ::akita_prover::backend::Stage1Step,
            ) -> Result<
                ::akita_prover::backend::Stage1PublicTransition<$E>,
                ::akita_error::AkitaError,
            > {
                self.inner.stage1_public_transition(session_handle, step)
            }
            fn bind_stage1_batch_challenge(
                &self,
                session_handle: &mut Self::Stage1SessionHandle,
                transition: ::akita_prover::backend::Stage1Transition,
                challenge: $E,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner
                    .bind_stage1_batch_challenge(session_handle, transition, challenge)
            }
            fn finish_stage1(
                &self,
                session_handle: Self::Stage1SessionHandle,
            ) -> Result<
                ::akita_prover::backend::Stage1FinalClaims<$E>,
                ::akita_error::AkitaError,
            > {
                self.inner.finish_stage1(session_handle)
            }
        }

        impl ::akita_prover::backend::OpaqueStage2Kernel<$F, $E> for $wrapper {
            #[cfg(feature = "binary")]
            fn begin_root_relation(
                &self,
                witness: &Self::WitnessHandle,
                weights: ::akita_types::native_root_relation::NativeRootWeights<$E>,
                negative_binary_weights: Vec<(usize, $E)>,
                claim: $E,
                norm_check: ::akita_types::NormCheckTerms<'_, $E>,
            ) -> Result<Self::Stage2SessionHandle, ::akita_error::AkitaError> {
                forward_call!(self.begin_root_relation($($begin_root_relation)?)
                    (witness, weights, negative_binary_weights, claim, norm_check))
            }
            fn begin_stage2(
                &self,
                relation_handle: Self::RelationHandle,
                terms: ::akita_prover::backend::RelationSumcheckTerms<'_, $F, $E>,
            ) -> Result<Self::Stage2SessionHandle, ::akita_error::AkitaError> {
                self.inner.begin_stage2(relation_handle, terms)
            }
            fn stage2_input_claim(
                &self,
                session_handle: &Self::Stage2SessionHandle,
            ) -> Result<$E, ::akita_error::AkitaError> {
                self.inner.stage2_input_claim(session_handle)
            }
            fn stage2_num_rounds(
                &self,
                session_handle: &Self::Stage2SessionHandle,
            ) -> Result<usize, ::akita_error::AkitaError> {
                self.inner.stage2_num_rounds(session_handle)
            }
            fn stage2_round_polynomial(
                &self,
                session_handle: &mut Self::Stage2SessionHandle,
                round: usize,
                previous_claim: $E,
            ) -> Result<::jolt_poly::UnivariatePoly<$E>, ::akita_error::AkitaError> {
                self.inner
                    .stage2_round_polynomial(session_handle, round, previous_claim)
            }
            fn bind_stage2_challenge(
                &self,
                session_handle: &mut Self::Stage2SessionHandle,
                round: usize,
                challenge: $E,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner
                    .bind_stage2_challenge(session_handle, round, challenge)
            }
            fn finish_stage2(
                &self,
                session_handle: Self::Stage2SessionHandle,
            ) -> Result<
                ::akita_prover::backend::RelationWitnessFinalClaims<$E>,
                ::akita_error::AkitaError,
            > {
                self.inner.finish_stage2(session_handle)
            }
        }

        impl ::akita_prover::backend::OpaqueStage3Kernel<$F, $E> for $wrapper {
            type Stage3SessionHandle =
                <$native as ::akita_prover::backend::OpaqueStage3Kernel<$F, $E>>::Stage3SessionHandle;
            fn begin_stage3(
                &self,
                request: ::akita_prover::backend::Stage3Request<
                    '_,
                    $F,
                    $E,
                    Self::ProofSessionHandle,
                >,
            ) -> Result<($E, Self::Stage3SessionHandle), ::akita_error::AkitaError> {
                self.inner.begin_stage3(request)
            }
            fn begin_factored_stage3(
                &self,
                request: ::akita_prover::backend::FactoredStage3Request<
                    '_,
                    $F,
                    $E,
                    Self::ProofSessionHandle,
                >,
            ) -> Result<($E, Self::Stage3SessionHandle), ::akita_error::AkitaError> {
                self.inner.begin_factored_stage3(request)
            }
            #[cfg(feature = "binary")]
            fn begin_typed_stage3(
                &self,
                request: ::akita_prover::backend::TypedStage3Request<
                    '_,
                    $E,
                    Self::ProofSessionHandle,
                    <Self as ::akita_prover::backend::ProverHandleFamily<$F, $E>>::CommitmentHandle,
                >,
            ) -> Result<($E, Self::Stage3SessionHandle), ::akita_error::AkitaError> {
                self.inner.begin_typed_stage3(request)
            }
            fn stage3_round_polynomial(
                &self,
                session: &mut Self::Stage3SessionHandle,
                round: usize,
                claim: $E,
            ) -> Result<::jolt_poly::UnivariatePoly<$E>, ::akita_error::AkitaError> {
                self.inner.stage3_round_polynomial(session, round, claim)
            }
            fn bind_stage3_challenge(
                &self,
                session: &mut Self::Stage3SessionHandle,
                round: usize,
                challenge: $E,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner.bind_stage3_challenge(session, round, challenge)
            }
            fn finish_stage3(
                &self,
                session: Self::Stage3SessionHandle,
            ) -> Result<$E, ::akita_error::AkitaError> {
                self.inner.finish_stage3(session)
            }
        }

        impl ::akita_prover::backend::OpaqueTerminalFoldKernel<$F, $E> for $wrapper {
            fn probe_terminal_fold(
                &self,
                witness_handle: &Self::WitnessHandle,
                plan: &::akita_prover::backend::ValidatedTerminalFoldProbePlan<'_>,
            ) -> Result<
                ::akita_prover::backend::FoldProbeOutcome<Self::AcceptedTerminalFoldHandle>,
                ::akita_error::AkitaError,
            > {
                self.inner.probe_terminal_fold(witness_handle, plan)
            }
            fn encode_terminal_fold(
                &self,
                terminal_fold_handle: Self::AcceptedTerminalFoldHandle,
                plan: &::akita_prover::backend::ValidatedTerminalZEncodingPlan,
            ) -> Result<Vec<u8>, ::akita_error::AkitaError> {
                self.inner.encode_terminal_fold(terminal_fold_handle, plan)
            }
        }

        impl ::akita_prover::backend::OpaqueWitnessOpeningKernel<$F, $E> for $wrapper {
            fn prepare_native_witness_opening(
                &self,
                witness_handle: &Self::WitnessHandle,
                plan: &::akita_prover::backend::ValidatedRecursiveGroupOpeningPlan<'_, $E>,
            ) -> Result<
                ::akita_prover::backend::PreparedGroupOpening<$E, Self::PreparedOpeningHandle>,
                ::akita_error::AkitaError,
            > {
                self.inner
                    .prepare_native_witness_opening(witness_handle, plan)
            }
            fn terminal_native_witness_opening(
                &self,
                opening_handle: Self::PreparedOpeningHandle,
            ) -> Result<Vec<::akita_types::RingVec<$F>>, ::akita_error::AkitaError> {
                self.inner.terminal_native_witness_opening(opening_handle)
            }
        }

        impl ::akita_prover::backend::OpaqueResourceReleaseKernel<$F, $E> for $wrapper {
            fn release_witness_handle(
                &self,
                witness_handle: Self::WitnessHandle,
            ) -> Result<(), ::akita_error::AkitaError> {
                self.inner.release_witness_handle(witness_handle)
            }
        }

        impl ::akita_prover::backend::SuccessorExportKernel<$F, $E> for $wrapper {
            type ExportPacket =
                <$native as ::akita_prover::backend::SuccessorExportKernel<$F, $E>>::ExportPacket;
            fn export_successor(
                &self,
                session: &Self::ProofSessionHandle,
                witness: &Self::WitnessHandle,
                material: &Self::CommitmentMaterialHandle,
                plan: &::akita_prover::backend::ValidatedSuccessorHandoffPlan<'_, $F>,
            ) -> Result<Self::ExportPacket, ::akita_error::AkitaError> {
                self.inner
                    .export_successor(session, witness, material, plan)
            }
        }

        impl ::akita_prover::backend::SuccessorImportKernel<$F, $E> for $wrapper {
            type ImportPacket =
                <$native as ::akita_prover::backend::SuccessorImportKernel<$F, $E>>::ImportPacket;
            fn import_successor(
                &self,
                session: &Self::ProofSessionHandle,
                plan: &::akita_prover::backend::ValidatedSuccessorHandoffPlan<'_, $F>,
                packet: Self::ImportPacket,
            ) -> Result<
                ::akita_prover::backend::ImportedSuccessor<
                    Self::WitnessHandle,
                    Self::CommitmentMaterialHandle,
                >,
                ::akita_error::AkitaError,
            > {
                self.inner.import_successor(session, plan, packet)
            }
        }

        impl
            ::akita_prover::backend::TerminalCommitmentMaterialKernel<
                $F,
                <$native as ::akita_prover::backend::ProverHandleFamily<
                    $F,
                    $E,
                >>::CommitmentMaterialHandle,
            > for $wrapper
        {
            fn terminal_message(
                &self,
                material: &<$native as ::akita_prover::backend::ProverHandleFamily<
                    $F,
                    $E,
                >>::CommitmentMaterialHandle,
            ) -> Result<
                ::akita_prover::backend::TerminalTFieldsMessage<$F>,
                ::akita_error::AkitaError,
            > {
                self.inner.terminal_message(material)
            }
            fn consume_terminal_row(
                &self,
                material: <$native as ::akita_prover::backend::ProverHandleFamily<
                    $F,
                    $E,
                >>::CommitmentMaterialHandle,
            ) -> Result<::akita_types::RingVec<$F>, ::akita_error::AkitaError> {
                self.inner.consume_terminal_row(material)
            }
        }
        };
    };
}
