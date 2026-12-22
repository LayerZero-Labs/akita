use super::*;
use jolt_poly::UnivariatePoly;

#[allow(clippy::too_many_arguments)]
pub(super) fn prove_stage2<F, E, B, C>(
    ctx: &crate::backend::OperationCtx<'_, F, B>,
    level: usize,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    batching_coeff: E,
    rs: RingSwitchOutput<E, B::RelationHandle>,
    stage1_point: &[E],
    range_image_evaluation: E,
    relation_claim: E,
    binary_batching: E,
    physical_l2: Option<PhysicalL2ProverReplay<E>>,
    linear_terms: Stage2OpeningDescription<'_, E>,
    trace_opening_claim: E,
    plan: &RelationRangeImagePlan,
    relation: crate::backend::RelationWeightRequest<'_, F, E>,
    direct_setup_batch: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
) -> Result<Stage2ProveOutput<E>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: ExtField<F> + Unreduced + Fold + Ring + AkitaSerialize + ChallengeCodec,
    B: crate::backend::OpaqueStage2Kernel<F, E>,
{
    let _sumcheck_span = tracing::info_span!("stage2_sumcheck").entered();
    let domain = plan.digit_witness_domain();
    let geometry = rs.relation_address_geometry;
    let live_relation_lane_count = geometry.live_relation_lane_count();
    let relation_lane_variable_count = geometry.relation_lane_variable_count();
    let relation_coefficient_variable_count = geometry.relation_coefficient_variable_count();
    if plan.relation_address_geometry() != geometry
        || domain.live_len() != rs.witness_len
        || plan.digit_range_plan().basis() != rs.b
    {
        return Err(AkitaError::Internal(
            "ring-switch output disagrees with the relation/range-image plan".into(),
        ));
    }
    let domain_len = domain.domain_len();
    let physical_l2_claim = physical_l2.as_ref().map_or_else(E::zero, |norm| norm.claim);
    let relation_plan = crate::backend::ValidatedRelationSessionPlan::new(
        batching_coeff,
        stage1_point,
        range_image_evaluation,
        plan.digit_range_plan().basis(),
        relation,
        live_relation_lane_count,
        relation_lane_variable_count,
        relation_coefficient_variable_count,
        relation_claim,
        physical_l2_claim,
        linear_terms,
        trace_opening_claim,
        domain_len,
        domain.live_len(),
        physical_l2
            .as_ref()
            .map(|norm| crate::backend::PhysicalL2WeightRequest {
                plan: &norm.plan,
                point: &norm.point,
                batching: &norm.batching,
            }),
        binary_batching,
    );
    let mut session_handle = crate::backend::OpaqueStage2Kernel::begin_stage2(
        ctx.backend(),
        rs.relation_handle,
        relation_plan,
    )?;
    let level =
        u32::try_from(level).map_err(|_| AkitaError::Internal("fold level exceeds u32".into()))?;
    let claim =
        crate::backend::OpaqueStage2Kernel::stage2_input_claim(ctx.backend(), &session_handle)?;
    let num_rounds =
        crate::backend::OpaqueStage2Kernel::stage2_num_rounds(ctx.backend(), &session_handle)?;
    if num_rounds != domain.num_vars()
        || claim
            != batching_coeff * range_image_evaluation
                + relation_claim
                + trace_opening_claim
                + physical_l2_claim
    {
        return Err(AkitaError::Internal(
            "stage 2 backend round count or input claim differs from relation plan".into(),
        ));
    }
    let mut kernel = Stage2Sumcheck::<F, E, B> {
        backend: ctx.backend(),
        session: &mut session_handle,
        claim,
        rounds: num_rounds,
        field: std::marker::PhantomData,
    };
    let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
        grinding,
        akita_params::SumcheckProtocol::Stage2,
        level,
        0,
    );
    let (sumcheck_challenges, claim) = crate::sumcheck::prove_sumcheck::<F, E, _, _>(
        &mut kernel,
        &mut channel,
        crate::sumcheck::SumcheckShape::new(num_rounds, 3)?,
        0,
    )?;
    let final_output =
        crate::backend::OpaqueStage2Kernel::finish_stage2(ctx.backend(), session_handle)?;
    if claim != final_output.final_claim() {
        return Err(AkitaError::Internal(
            "stage 2 backend final claim differs from sumcheck output".into(),
        ));
    }
    let witness_evaluation = final_output.witness_evaluation();
    akita_types::stage2_w_eval::<F, E, _>(grinding, level, witness_evaluation)?;
    if let Some(inherited) = direct_setup_batch {
        // The inherited statement was bound before the opening transcript.
        // Direct verification checks it separately from this fold's setup value.
        akita_types::setup_claims::transcript::batch_coefficients::<F, E, _>(
            grinding,
            level,
            inherited.claims().len(),
        )?;
    }
    Ok(Stage2ProveOutput {
        oracle_weights: final_output.oracle_weights(),
        challenges: sumcheck_challenges,
        witness_evaluation,
    })
}

/// Bind the singleton or accumulated input to an offloaded Stage 3 sumcheck.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prepare_stage3_session<F, E, B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    level: u32,
    expanded: &akita_types::AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixProverRegistry<F, B::CommitmentHandle>,
    lp: &CommittedGroupParams,
    next_level_params: &CommittedGroupParams,
    instance: &RingRelationInstance<F>,
    tau1: &[E],
    alpha: E,
    sumcheck_challenges: &[E],
    relation_address_geometry: akita_params::RelationAddressGeometry,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    inherited: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
) -> Result<(E, B::Stage3SessionHandle, usize), AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: FpExtEncoding<F>
        + Ring
        + ExtField<F>
        + AkitaSerialize
        + jolt_field::Unreduced
        + jolt_field::MulBaseUnreduced<F>
        + ChallengeCodec,
    B: crate::backend::OpaqueStage3Kernel<F, E> + crate::backend::ProverHandleFamily<F, E>,
{
    let id = next_level_params
        .setup_prefix()
        .and_then(|group| group.slot_id())
        .ok_or_else(|| AkitaError::Internal("Stage 3 requires a setup prefix".into()))?;
    let slot = prefix_slots
        .get(&id)
        .ok_or_else(|| AkitaError::InvalidSetup("planned setup prefix is missing".into()))?;
    let prefix_len = slot.public.id.n_prefix()?;
    if slot.public.id != id || prefix_len > expanded.num_field_elements {
        return Err(AkitaError::InvalidSetup(
            "invalid Stage 3 setup prefix".into(),
        ));
    }
    let mut batch_statement = None;
    let (claim, mut stage3, rounds) = 'prepare: {
        if let Some(inherited) = inherited {
            let (statement, prepared) =
                backend.prepare_setup_batch(crate::backend::SetupBatchRequest {
                    session,
                    level,
                    inherited,
                    parameters: lp,
                    relation: instance,
                    tau1,
                    alpha,
                    stage2_challenges: sumcheck_challenges,
                    address_geometry: relation_address_geometry,
                })?;
            akita_types::setup_claims::transcript::bind_outer_prefix(
                &statement,
                &slot.public,
                next_level_params,
                grinding,
                level,
            )?;
            let outer = statement
                .claims()
                .last()
                .ok_or(AkitaError::InvalidProof)?
                .value();
            let rounds = statement.polynomial().num_variables();
            batch_statement = Some(statement);
            break 'prepare (outer, prepared, rounds);
        }
        let (claim, prepared) = backend.begin_stage3(crate::backend::Stage3Request {
            session,
            level,
            prefix: &slot.public.id,
            parameters: lp,
            next_parameters: next_level_params,
            relation: instance,
            tau1,
            alpha,
            stage2_challenges: sumcheck_challenges,
            address_geometry: relation_address_geometry,
        })?;
        let mut encoded_slot = Vec::new();
        slot.public
            .id
            .serialize_compressed(&mut encoded_slot)
            .map_err(|error| {
                AkitaError::Internal(format!("setup-prefix slot serialization failed: {error}"))
            })?;
        akita_types::stage3_public_slot(grinding, level, &encoded_slot)?;
        (claim, prepared, prefix_len.trailing_zeros() as usize)
    };
    akita_types::stage3_claim::<F, E, _>(grinding, level, claim)?;
    if let Some(statement) = batch_statement {
        use akita_types::setup_claims::transcript;
        transcript::bind_outer_statement::<F, E, _>(grinding.state_mut(), level, &statement)?;
        let coefficients =
            transcript::batch_coefficients::<F, E, _>(grinding, level, statement.claims().len())?;
        let claim = backend.bind_setup_batch(&mut stage3, &statement, &coefficients)?;
        return Ok((claim, stage3, rounds));
    }
    Ok((claim, stage3, rounds))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prove_stage3<F, E, B, C>(
    backend: &B,
    session: &B::ProofSessionHandle,
    level: usize,
    setup_contribution_mode: SetupContributionMode,
    expanded: &akita_types::AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixProverRegistry<F, B::CommitmentHandle>,
    lp: &CommittedGroupParams,
    next_level_params: Option<&CommittedGroupParams>,
    instance: &RingRelationInstance<F>,
    tau1: &[E],
    alpha: E,
    sumcheck_challenges: &[E],
    relation_address_geometry: akita_params::RelationAddressGeometry,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    inherited: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
) -> Result<Option<Stage3ProveOutput<E>>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: FpExtEncoding<F>
        + ChallengeCodec
        + Ring
        + ExtField<F>
        + AkitaSerialize
        + jolt_field::Unreduced
        + jolt_field::MulBaseUnreduced<F>,
    B: crate::backend::OpaqueStage3Kernel<F, E> + crate::backend::ProverHandleFamily<F, E>,
{
    if setup_contribution_mode == SetupContributionMode::Direct {
        return Ok(None);
    }
    let next_level_params = next_level_params
        .ok_or_else(|| AkitaError::InvalidSetup("offloaded Stage 3 requires a successor".into()))?;
    let level =
        u32::try_from(level).map_err(|_| AkitaError::Internal("fold level exceeds u32".into()))?;
    let _stage3_span = tracing::info_span!(
        "stage3_sumcheck",
        level,
        stage2_rounds = sumcheck_challenges.len(),
        d_a = lp.d_a(),
    )
    .entered();
    let (claim, mut stage3, rounds) = prepare_stage3_session(
        backend,
        session,
        level,
        expanded,
        prefix_slots,
        lp,
        next_level_params,
        instance,
        tau1,
        alpha,
        sumcheck_challenges,
        relation_address_geometry,
        grinding,
        inherited,
    )?;
    let mut kernel = Stage3Sumcheck {
        backend,
        session: &mut stage3,
        claim,
        rounds,
        next_round: 0,
        field: std::marker::PhantomData,
    };
    // Stage 3's rounds are public in both modes: the setup product depends
    // only on the public setup and public challenges.
    let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new_public(
        grinding,
        akita_params::SumcheckProtocol::Stage3,
        level,
        0,
    );
    let (setup_prefix_point, _) = crate::sumcheck::prove_sumcheck::<F, E, _, _>(
        &mut kernel,
        &mut channel,
        crate::sumcheck::SumcheckShape::new(rounds, akita_params::SETUP_SUMCHECK_DEGREE)?,
        0,
    )?;
    let setup_prefix_eval = backend.finish_stage3(stage3)?;
    akita_types::stage3_prefix_eval::<F, E, _>(grinding, level, setup_prefix_eval)?;
    Ok(Some(Stage3ProveOutput {
        setup_prefix_eval,
        setup_prefix_point,
    }))
}

pub(super) struct Stage3Sumcheck<
    'a,
    F: Field,
    E: Field,
    B: crate::backend::OpaqueStage3Kernel<F, E>,
> {
    pub(super) backend: &'a B,
    pub(super) session: &'a mut B::Stage3SessionHandle,
    pub(super) claim: E,
    pub(super) rounds: usize,
    pub(super) next_round: usize,
    pub(super) field: std::marker::PhantomData<F>,
}

impl<F: Field, E: Field, B: crate::backend::OpaqueStage3Kernel<F, E>>
    crate::sumcheck::SumcheckKernel<E> for Stage3Sumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        akita_params::SETUP_SUMCHECK_DEGREE
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.backend
            .stage3_round_polynomial(self.session, round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.backend
            .bind_stage3_challenge(self.session, round, challenge)?;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.rounds {
            return Err(AkitaError::Internal(
                "stage 3 sumcheck finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}

struct Stage2Sumcheck<
    'a,
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage2Kernel<F, E>,
> {
    backend: &'a B,
    session: &'a mut B::Stage2SessionHandle,
    claim: E,
    rounds: usize,
    field: std::marker::PhantomData<F>,
}
impl<F: Field + CanonicalEncoding, E: Field, B: crate::backend::OpaqueStage2Kernel<F, E>>
    crate::sumcheck::SumcheckKernel<E> for Stage2Sumcheck<'_, F, E, B>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        3
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.backend
            .stage2_round_polynomial(self.session, round, claim)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.backend
            .bind_stage2_challenge(self.session, round, challenge)
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        Ok(())
    }
}
