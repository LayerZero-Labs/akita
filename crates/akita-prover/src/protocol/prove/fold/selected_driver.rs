//! Six frozen ordinary folds over the existing leased backend kernels.
use super::*;
use crate::backend::FoldExecutionRequirements;
use crate::protocol::ring_switch::ring_switch_finalize_core;
use akita_params::transcript_grinding::selected::SelectedBackendSite;
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{
    SelectedBackendWire, SelectedSetupMaterial, SelectedSumcheck, SelectedSumcheckPhase,
};
use jolt_field::Prime128Offset275 as P;

fn challenge<C: BorrowedPcsChannel>(
    wire: &mut SelectedBackendWire<'_, C>,
    site: akita_params::GrindingSite,
) -> Result<P, AkitaError> {
    let answer = wire.field_challenge(SelectedBackendSite::Ordinary(site), 1)?;
    match answer.as_slice() {
        [x] => Ok(*x),
        _ => wire.guard(Err(AkitaError::InvalidProof)),
    }
}

impl RingRelationProver {
    /// Continue an admitted selected native root through the six exact Raw
    /// receivers and terminal response. The caller retains the real owning
    /// proof scope throughout this call. No legacy schedule admission is used.
    ///
    /// Both initial claims are mandatory, including a zero-weight deferred
    /// prefix claim. They are checked against the actual admitted sources.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_selected_suffix<B, C>(
        backend: &B,
        session: &B::ProofSessionHandle,
        material: &SelectedSetupMaterial,
        handles: [&B::CommitmentHandle; 2],
        commitments: [Commitment<P>; 2],
        points: [Vec<P>; 2],
        evaluations: [P; 2],
        wire: &mut SelectedBackendWire<'_, C>,
    ) -> Result<Vec<u8>, AkitaError>
    where
        B: ProverBackend<P, P> + 'static,
        C: BorrowedPcsChannel,
    {
        let result = (|| {
            material.bind_context(wire.channel()?)?;
            if points[0].len() != 26 || points[1].len() != 25 {
                return Err(AkitaError::InvalidProof);
            }
            let (schedule, root_layout) =
                akita_params::layout::selected_response::continuation_resource_plan()?;
            let folds = std::iter::once(&schedule.root)
                .chain(schedule.recursive_folds.iter())
                .collect::<Vec<_>>();
            let mut state = None;
            for (resource, step) in folds.iter().copied().enumerate() {
                let level = resource as u32 + 1;
                // The private selected constructor admits only resource0's
                // independent typed source/key representation. Preserve every
                // unchanged generic guard for ordinary resources1..5.
                if resource != 0 {
                    backend.begin_fold(
                        session,
                        &FoldExecutionRequirements::new(&schedule, &root_layout, resource)?,
                    )?;
                }
                let next = folds
                    .get(resource + 1)
                    .map_or(FoldSuccessorParams::Terminal(&schedule.terminal), |p| {
                        FoldSuccessorParams::Recursive(p)
                    });
                let prepared = if resource == 0 {
                    let claims = akita_types::OpeningClaims::from_groups(
                        (0..2)
                            .map(|i| {
                                akita_types::PolynomialGroupClaims::new(
                                    points[i].clone(),
                                    vec![evaluations[i]],
                                    commitments[i].clone(),
                                )
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    )?;
                    let data = ProverOpeningData::from_parts(
                        claims,
                        root_layout.clone(),
                        handles
                            .iter()
                            .map(|h| OpeningSource::Commitment(*h))
                            .collect(),
                    )?;
                    let context = backend.proof_context(session, 0)?;
                    let admitted = (0..2)
                        .map(|i| {
                            backend.validate_commitment(
                                session,
                                &context.for_group(i),
                                handles[i],
                                &step.params.groups()[i].profile,
                                &commitments[i],
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    prepare_selected(
                        backend,
                        session,
                        resource,
                        &step.params,
                        data,
                        admitted,
                        next.inner_ring_dimension(),
                        step.output_witness_len,
                        wire,
                    )?
                } else {
                    let carried: SuffixProverState<
                        P,
                        P,
                        B::CommitmentMaterialHandle,
                        B::WitnessHandle,
                    > = state.take().ok_or(AkitaError::InvalidProof)?;
                    if carried.public.level != resource
                        || carried.public.setup_prefix_opening.is_some()
                        || carried.witness_handle.manifest().logical_len() != step.input_witness_len
                    {
                        return Err(AkitaError::InvalidProof);
                    }
                    let NextWitnessState::OuterPayload(payload) = carried.public.binding else {
                        return Err(AkitaError::InvalidProof);
                    };
                    let commitment = Commitment::new(payload);
                    let claims = akita_types::OpeningClaims::from_groups(vec![
                        akita_types::PolynomialGroupClaims::new(
                            carried.public.sumcheck_challenges,
                            vec![carried.public.opening],
                            commitment,
                        )?,
                    ])?;
                    let layout = OpeningClaimsLayout::from_groups(
                        step.params
                            .groups()
                            .iter()
                            .map(|g| g.profile.group)
                            .collect(),
                    )?;
                    let data = ProverOpeningData::from_parts(
                        claims,
                        layout,
                        vec![OpeningSource::Witness(&carried.witness_handle)],
                    )?;
                    let prepared = prepare_selected(
                        backend,
                        session,
                        resource,
                        &step.params,
                        data,
                        vec![carried.commitment_material],
                        next.inner_ring_dimension(),
                        step.output_witness_len,
                        wire,
                    )?;
                    backend.release_witness_handle(carried.witness_handle)?;
                    prepared
                };
                state = Some(prove_selected_fold(
                    backend, session, resource, step, next, prepared, wire,
                )?);
                // Each next state must own exactly the successor resource.
                if state.as_ref().map(|s| s.public.level) != Some(level as usize) {
                    return Err(AkitaError::InvalidProof);
                }
            }
            let terminal = state.ok_or(AkitaError::InvalidProof)?;
            backend.begin_fold(
                session,
                &FoldExecutionRequirements::new(&schedule, &root_layout, 6)?,
            )?;
            prove_terminal(backend, session, terminal, wire)
        })();
        wire.guard(result)
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prepare_selected<'claims, 'source, B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    resource: usize,
    parameters: &CommittedGroupParams,
    data: ProverOpeningData<
        'claims,
        P,
        OpeningSource<'source, B::CommitmentHandle, B::WitnessHandle>,
        P,
    >,
    materials: Vec<B::CommitmentMaterialHandle>,
    next_ring: usize,
    expected: usize,
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<PreparedFold<P, P, B::WitnessHandle>, AkitaError>
where
    B: ProverBackend<P, P>,
    C: BorrowedPcsChannel,
{
    let context = backend.proof_context(session, resource as u32)?;
    let operation = OperationCtx::new(backend, session, context);
    let points = data
        .opening_claims()
        .groups()
        .iter()
        .map(|g| g.point().to_vec())
        .collect::<Vec<_>>();
    let (openings, scalars) = opening_preparation::prepare_openings::<P, P, B>(
        &operation,
        &data,
        &points,
        parameters,
        BasisMode::Lagrange,
        true,
        true,
        |_, _| Ok(()),
    )?;
    let mut transport = selected::SelectedRelationPreparation::new(wire, resource as u32 + 1)?;
    let prepared = RingRelationProver::prepare_core::<P, P, B, _>(
        &operation,
        openings,
        materials,
        &data,
        parameters.clone(),
        &mut transport,
        resource as u32 + 1,
        &None,
        &scalars,
        data.opening_layout(),
        expected,
        next_ring,
    )?;
    Ok(PreparedFold {
        instance: prepared.relation.instance,
        witness_handle: prepared.relation.witness_handle,
        evaluation_trace_claim: prepared.trace_claim.claimed_evaluation,
        relation_groups: prepared.relation.groups,
        evaluation_trace_claim_coefficients: prepared.trace_claim.claim_coefficients,
        evaluation_trace_basis: BasisMode::Lagrange,
        row_coefficients: Some(prepared.row_coefficients),
    })
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prove_selected_fold<B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    resource: usize,
    step: &FoldParams,
    next: FoldSuccessorParams<'_>,
    prepared: PreparedFold<P, P, B::WitnessHandle>,
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<SuffixProverState<P, P, B::CommitmentMaterialHandle, B::WitnessHandle>, AkitaError>
where
    B: ProverBackend<P, P>,
    C: BorrowedPcsChannel,
{
    let level = resource as u32 + 1;
    let lp = &step.params;
    let PreparedFold {
        instance,
        witness_handle,
        evaluation_trace_claim,
        relation_groups,
        evaluation_trace_claim_coefficients,
        evaluation_trace_basis,
        row_coefficients,
    } = prepared;
    let opening_batch = instance.opening_batch().clone();
    let policy = if next.recursive().is_some() {
        akita_params::NextWitnessBindingPolicy::OuterPayload
    } else {
        akita_params::NextWitnessBindingPolicy::TerminalInnerState
    };
    let committed = commitment::commit_next_witness_core::<P, P, B>(
        backend,
        resource as u32,
        next,
        step.output_witness_len,
        policy,
        witness_handle,
    )?;
    let mut next_witness = committed.witness_handle;
    match &committed.binding {
        NextWitnessState::OuterPayload(rows) => wire.fields(&mut rows.coeffs().to_vec())?,
        NextWitnessState::TerminalInnerState(message) => {
            if message.fields().len() != 6528 {
                return Err(AkitaError::InvalidProof);
            }
            wire.fields(&mut message.fields().to_vec())?;
        }
    }
    let operation = OperationCtx::new(
        backend,
        session,
        backend.proof_context(session, resource as u32)?,
    );
    let next_source_len = committed.committed_witness_len / next.inner_ring_dimension();
    let switched = ring_switch_finalize_core::<P, P, B>(
        &operation,
        &instance,
        &next_witness,
        lp,
        next_source_len,
        next.inner_ring_dimension(),
        row_coefficients.as_deref(),
        &evaluation_trace_claim_coefficients,
        &relation_groups,
        |n0, n1| {
            let alpha = challenge(wire, akita_params::GrindingSite::RingSwitchAlpha { level })?;
            let tau0 = wire.field_challenge(
                SelectedBackendSite::Ordinary(akita_params::GrindingSite::Tau0Point { level }),
                n0,
            )?;
            let tau1 = wire.field_challenge(
                SelectedBackendSite::Ordinary(akita_params::GrindingSite::Tau1Point { level }),
                n1,
            )?;
            Ok((alpha, tau0, tau1))
        },
    )?;
    let rs = switched.output;
    if rs.compressed
        || !matches!(
            lp.inner().matrix.security_route(),
            InnerCommitSecurityRoute::Linf(_)
        )
    {
        return Err(AkitaError::InvalidProof);
    }
    let plan = switched.relation_plan;
    let relation_claim = relation_claim_from_compressed_rhs_extension::<P, P>(
        plan.relation_witness_geometry().rhs_layout(),
        &rs.tau1,
        rs.alpha,
        instance.rhs(),
    )?;
    let stage1 = sumcheck::prepare_stage1::<P, P, B>(&operation, &rs, lp, &plan)?;
    if stage1.physical_plan.is_some() {
        return Err(AkitaError::InvalidProof);
    }
    let first = sumcheck::prove_linf_session::<P, P, B, _>(
        backend,
        stage1.session,
        stage1.range,
        stage1.domain,
        stage1.equality,
        &mut selected::SelectedStage1Transport { wire, level },
    )?;
    if first.norm_proof.is_some() {
        return Err(AkitaError::InvalidProof);
    }
    let batching = challenge(wire, akita_params::GrindingSite::Stage2Batch { level })?;
    let (linear, scalar_claim) = prepare_relation_sumcheck::<P, P, _>(
        lp,
        &opening_batch,
        switched.opening_semantics,
        &relation_groups,
        &evaluation_trace_claim_coefficients,
        evaluation_trace_claim,
        evaluation_trace_basis,
        &plan,
        &rs,
    )?;
    let coefficients = match relation_groups
        .first()
        .ok_or(AkitaError::InvalidProof)?
        .kind()
    {
        OpeningFamily::SubringCoefficientPacking(_) => evaluation_trace_claim_coefficients.clone(),
        OpeningFamily::EvaluationTrace(_) => row_coefficients
            .clone()
            .unwrap_or_else(|| instance.gamma().to_vec()),
    };
    let alpha = rs.alpha;
    let tau1 = rs.tau1.clone();
    let (second, rounds, initial) = sumcheck::prepare_stage2_session::<P, P, B>(
        &operation,
        batching,
        rs,
        &first.point,
        first.range_image_evaluation,
        relation_claim,
        P::from_u64(0),
        None,
        linear,
        scalar_claim,
        &plan,
        crate::backend::RelationWeightRequest {
            relation: &instance,
            parameters: lp,
            alpha,
            tau1: &tau1,
            claim_coefficients: &coefficients,
            opening_source_len: next_source_len,
            opening_ring_dimension: next.inner_ring_dimension(),
            relation_plan: &plan,
            groups: &relation_groups,
        },
    )?;
    let output = sumcheck::prove_stage2_session_core::<P, P, B>(
        backend,
        second,
        rounds,
        initial,
        |kernel, shape| {
            let mut transport = SelectedSumcheck::new(
                wire,
                SelectedSumcheckPhase::Ordinary {
                    protocol: akita_params::SumcheckProtocol::Stage2,
                    level,
                    stage: 0,
                },
                shape,
                initial,
            )?;
            let output = akita_sumcheck::prove_sumcheck_core(kernel, &mut transport, shape, 0)?;
            transport.finish()?;
            Ok(output)
        },
    )?;
    wire.fields(&mut [output.witness_evaluation])?;
    backend.advance_witness_level(&mut next_witness)?;
    Ok(SuffixProverState {
        witness_handle: next_witness,
        commitment_material: committed.commitment_material_handle,
        public: super::super::FoldPublicState {
            level: resource + 1,
            binding: committed.binding,
            sumcheck_challenges: output.challenges,
            opening: output.witness_evaluation,
            setup_prefix_opening: None,
        },
    })
}

fn prove_terminal<B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    state: SuffixProverState<P, P, B::CommitmentMaterialHandle, B::WitnessHandle>,
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<Vec<u8>, AkitaError>
where
    B: ProverBackend<P, P>,
    C: BorrowedPcsChannel,
{
    let params = akita_params::layout::selected_terminal::terminal_parameters()?;
    if state.public.level != 6
        || state.public.setup_prefix_opening.is_some()
        || state.witness_handle.manifest().logical_len() != params.input_witness_len
    {
        return Err(AkitaError::InvalidProof);
    }
    let NextWitnessState::TerminalInnerState(message) = state.public.binding else {
        return Err(AkitaError::InvalidProof);
    };
    let actual_t = backend.consume_terminal_row(state.commitment_material)?;
    if actual_t.coeffs() != message.fields() || actual_t.coeff_len() != 6528 {
        return Err(AkitaError::InvalidProof);
    }
    // Access the real terminal resource even when an inherited scalar weight is0.
    backend.proof_context(session, 6)?;
    let opening = crate::backend::ValidatedRecursiveGroupOpeningPlan::new(
        &state.public.sumcheck_challenges,
        BasisMode::Lagrange,
        64,
        params.blocks.positions_per_block,
        params.blocks.live_blocks,
        6,
        akita_params::OpeningMethod::EvaluationTrace,
        params.input_witness_len,
    );
    let prepared = backend.prepare_native_witness_opening(&state.witness_handle, &opening)?;
    let (scalars, handle) = prepared.into_parts();
    if scalars.as_slice() != [state.public.opening] {
        return Err(AkitaError::InvalidProof);
    }
    let rows = backend.terminal_native_witness_opening(handle)?;
    if rows.len() != 1 || rows[0].coeff_len() != 384 {
        return Err(AkitaError::InvalidProof);
    }
    wire.fields(&mut rows[0].coeffs().to_vec())?;
    let response = selected::selected_terminal_response(backend, &state.witness_handle, wire)?;
    backend.release_witness_handle(state.witness_handle)?;
    Ok(response)
}

#[cfg(test)]
#[path = "selected_driver_tests.rs"]
mod tests;
