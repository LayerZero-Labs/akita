use super::*;
use crate::backend::DigitRangeSteps;
use akita_params::DigitRangePlan;
use akita_transcript::{ChallengeCodec, PrivateProofChannel};
use akita_types::{DigitRangeEqualityPoint, GrindingReplay, ProverGrinding, ProverGrindingChannel};
use jolt_poly::UnivariatePoly;

/// The fold's Stage 1 session, stepped through its backend.
struct BackendStage1<
    'a,
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
> {
    backend: &'a B,
    session: &'a mut B::Stage1SessionHandle,
    field: std::marker::PhantomData<(F, E)>,
}

impl<F: Field + CanonicalEncoding, E: Field, B: crate::backend::OpaqueStage1Kernel<F, E>>
    DigitRangeSteps<E> for BackendStage1<'_, F, E, B>
{
    fn round_polynomial(
        &mut self,
        step: crate::backend::Stage1Step,
        round: usize,
        previous_claim: E,
    ) -> Result<crate::backend::Stage1RoundPolynomial<E>, AkitaError> {
        self.backend
            .stage1_round_polynomial(self.session, step, round, previous_claim)
    }

    fn bind_challenge(
        &mut self,
        step: crate::backend::Stage1Step,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.backend
            .bind_stage1_challenge(self.session, step, round, challenge)
    }

    fn public_transition(
        &mut self,
        step: crate::backend::Stage1Step,
    ) -> Result<crate::backend::Stage1PublicTransition<E>, AkitaError> {
        self.backend.stage1_public_transition(self.session, step)
    }

    fn bind_batch_challenge(
        &mut self,
        transition: crate::backend::Stage1Transition,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.backend
            .bind_stage1_batch_challenge(self.session, transition, challenge)
    }
}

struct Stage1EqSumcheck<'a, S, E> {
    session: &'a mut S,
    step: crate::backend::Stage1Step,
    equality_point: &'a [E],
    claim: E,
    degree: usize,
    next_round: usize,
}

impl<E: Field, S: DigitRangeSteps<E>> crate::sumcheck::EqFactoredSumcheckKernel<E>
    for Stage1EqSumcheck<'_, S, E>
{
    fn num_rounds(&self) -> usize {
        self.equality_point.len()
    }
    fn degree_bound(&self) -> usize {
        self.degree
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn current_tau(&self) -> E {
        self.equality_point[self.next_round]
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<jolt_poly::OmittedConstantPoly<E>, AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored round index differs from adapter state".into(),
            ));
        }
        let polynomial = self.session.round_polynomial(self.step, round, claim)?;
        let crate::backend::Stage1RoundPolynomial::EqFactored(polynomial) = polynomial else {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored backend returned a standard polynomial".into(),
            ));
        };
        if polynomial.degree() != self.degree {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored polynomial degree differs from plan".into(),
            ));
        }
        Ok(polynomial)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored bind round differs from adapter state".into(),
            ));
        }
        self.session.bind_challenge(self.step, round, challenge)?;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.equality_point.len() {
            return Err(AkitaError::Internal(
                "stage 1 equality-factored sumcheck finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}

struct Stage1StandardSumcheck<'a, S, E> {
    session: &'a mut S,
    step: crate::backend::Stage1Step,
    claim: E,
    rounds: usize,
    degree: usize,
    next_round: usize,
}

impl<E: Field, S: DigitRangeSteps<E>> crate::sumcheck::SumcheckKernel<E>
    for Stage1StandardSumcheck<'_, S, E>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }
    fn degree_bound(&self) -> usize {
        self.degree
    }
    fn input_claim(&self) -> E {
        self.claim
    }
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 standard round index differs from adapter state".into(),
            ));
        }
        let polynomial = self.session.round_polynomial(self.step, round, claim)?;
        let crate::backend::Stage1RoundPolynomial::Standard(polynomial) = polynomial else {
            return Err(AkitaError::Internal(
                "stage 1 standard backend returned an equality-factored polynomial".into(),
            ));
        };
        if polynomial.coefficients().len() != self.degree + 1 {
            return Err(AkitaError::Internal(
                "stage 1 standard polynomial coefficient count differs from plan".into(),
            ));
        }
        Ok(polynomial)
    }
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        if round != self.next_round {
            return Err(AkitaError::Internal(
                "stage 1 standard bind round differs from adapter state".into(),
            ));
        }
        self.session.bind_challenge(self.step, round, challenge)?;
        self.next_round += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), AkitaError> {
        if self.next_round != self.rounds {
            return Err(AkitaError::Internal(
                "stage 1 standard sumcheck finished before all rounds were bound".into(),
            ));
        }
        Ok(())
    }
}

pub(super) fn prove_stage1<F, E, B, C>(
    ctx: &crate::backend::OperationCtx<'_, F, B>,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    rs: &mut RingSwitchOutput<E, B::RelationHandle>,
    lp: &CommittedGroupParams,
    plan: &RelationRangeImagePlan,
) -> Result<Stage1ProveOutput<E>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Send + Sync + 'static,
    E: ExtField<F>
        + Unreduced
        + Fold
        + Ring
        + AkitaSerialize
        + Send
        + Sync
        + 'static
        + ChallengeCodec,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
{
    let _sumcheck_span = tracing::info_span!("stage1_sumcheck").entered();
    let domain = plan.digit_witness_domain();
    if plan.relation_address_geometry() != rs.relation_address_geometry
        || domain.live_len() != rs.witness_len
        || plan.digit_range_plan().basis() != rs.b
    {
        return Err(AkitaError::Internal(
            "ring-switch output disagrees with the relation/range-image plan".into(),
        ));
    }
    let digit_range_equality_col_bits = rs
        .tau0
        .len()
        .checked_sub(rs.digit_range_equality_low_variable_count)
        .ok_or_else(|| AkitaError::Internal("digit-range equality width overflow".into()))?;
    let equality_point = DigitRangeEqualityPoint::from_column_then_ring_challenges(
        &rs.tau0,
        digit_range_equality_col_bits,
        rs.digit_range_equality_low_variable_count,
    )?;
    let physical_plan = PhysicalResponsePlan::new(lp, plan)?;
    if physical_plan.is_some()
        && akita_transcript::PrivateProofChannel::is_masked(grinding.state_mut())
    {
        return Err(AkitaError::InvalidInput(
            "physical L2 norm requires a clear channel".into(),
        ));
    }
    // The masked range leaf below batches one leaf polynomial, so it needs a
    // range check without product stages. Masked admission ensures this
    // (basis 8); reject other schedules before Stage 1 sends anything.
    if !plan.digit_range_plan().product_stage_arities().is_empty()
        && akita_transcript::PrivateProofChannel::is_masked(grinding.state_mut())
    {
        return Err(AkitaError::UnsupportedSchedule(
            "a masked Stage 1 range check has product stages".into(),
        ));
    }
    let equality_coordinates = equality_point.clone().into_coordinates();
    let stage1_plan = crate::backend::ValidatedStage1Plan::new(
        plan.digit_range_plan(),
        domain,
        equality_point,
        physical_plan.clone(),
        rs.witness_len,
    );
    let mut session_handle = crate::backend::OpaqueStage1Kernel::begin_stage1(
        ctx.backend(),
        &rs.relation_handle,
        &stage1_plan,
    )?;
    let digit_range = plan.digit_range_plan();
    let product_count = digit_range.product_stage_arities().len();
    let rounds = domain.num_vars();
    let mut steps = BackendStage1 {
        backend: ctx.backend(),
        session: &mut session_handle,
        field: std::marker::PhantomData,
    };
    let (mut claim, equality_coordinates) = prove_stage1_products::<F, E, _, _>(
        &mut steps,
        digit_range,
        rounds,
        equality_coordinates,
        grinding,
        level,
    )?;

    let final_point;
    let (range_image_evaluation, norm_proof) = if physical_plan.is_some() {
        let step = crate::backend::Stage1Step::FusedRangeNorm;
        let crate::backend::Stage1PublicTransition::PhysicalL2Claims {
            response_l2_sq,
            mut subclaims,
        } = steps.public_transition(step)?
        else {
            return Err(AkitaError::Internal(
                "stage 1 fused range-norm transition did not return physical L2 claims".into(),
            ));
        };
        let physical = physical_plan.as_ref().ok_or_else(|| {
            AkitaError::Internal("stage 1 fused range-norm execution has no physical plan".into())
        })?;
        if subclaims.len()
            != physical.shape().subclaim_count().ok_or_else(|| {
                AkitaError::Internal("stage 1 physical L2 subclaim count overflow".into())
            })?
        {
            return Err(AkitaError::Internal(
                "stage 1 physical L2 subclaim count differs from plan".into(),
            ));
        }
        akita_types::l2_prefix::<F, E, _>(grinding, level, response_l2_sq, &mut subclaims)?;
        let norm_claim = if subclaims.is_empty() {
            E::from_u128(response_l2_sq)
        } else {
            let gamma = grinding.grinded_ext_challenge::<E>(
                akita_params::GrindingSite::L2SubclaimBatch { level },
            )?;
            steps.bind_batch_challenge(crate::backend::Stage1Transition::L2SubclaimBatch, gamma)?;
            let mut power = E::one();
            subclaims.iter().fold(E::zero(), |sum, &subclaim| {
                let next = sum + power * subclaim;
                power *= gamma;
                next
            })
        };
        let merge = grinding
            .grinded_ext_challenge::<E>(akita_params::GrindingSite::L2NormMerge { level })?;
        steps.bind_batch_challenge(crate::backend::Stage1Transition::RangeNormMerge, merge)?;
        claim += merge * norm_claim;
        let mut kernel = Stage1StandardSumcheck {
            session: &mut steps,
            step,
            claim,
            rounds,
            degree: digit_range.leaf_degree() + 1,
            next_round: 0,
        };
        let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
            grinding,
            akita_params::SumcheckProtocol::PhysicalL2,
            level,
            0,
        );
        let (point, output_claim) = crate::sumcheck::prove_sumcheck::<F, E, _, _>(
            &mut kernel,
            &mut channel,
            akita_params::SumcheckShape::new(rounds, digit_range.leaf_degree() + 1)?,
            0,
        )?;
        claim = output_claim;
        final_point = point;
        let crate::backend::Stage1PublicTransition::Final {
            range_image_evaluation,
            mut virtual_evaluations,
        } = steps.public_transition(step)?
        else {
            return Err(AkitaError::Internal(
                "stage 1 fused range-norm transition did not return final evaluations".into(),
            ));
        };
        if virtual_evaluations.len() != physical.shape().virtual_evaluation_count() {
            return Err(AkitaError::Internal(
                "stage 1 physical L2 virtual evaluation count differs from plan".into(),
            ));
        }
        akita_types::l2_virtual_evaluations::<F, E, _>(grinding, level, &mut virtual_evaluations)?;
        (
            range_image_evaluation,
            Some((response_l2_sq, virtual_evaluations)),
        )
    } else {
        let leaf = prove_stage1_leaf::<F, E, _, _>(
            &mut steps,
            digit_range,
            rounds,
            claim,
            equality_coordinates,
            grinding,
            level,
        )?;
        claim = leaf.claim;
        final_point = leaf.point;
        (leaf.range_image, None)
    };
    let range_leaf = if norm_proof.is_none() && grinding.state_mut().is_masked() {
        let leaf = akita_types::RangeLeaf::new(
            digit_range,
            &digit_range.batch_leaf_polynomials(&[E::one()], &digit_range.leaf_coeffs::<E>())?,
        )?;
        akita_types::check_range_leaf(
            &mut jolt_transcript::ClearDomain,
            &leaf,
            range_image_evaluation,
            claim,
        )
        .map_err(|_| AkitaError::Internal("stage 1 range leaf fails its check".into()))?;
        Some(super::RangeLeafClaim {
            leaf,
            range_image: range_image_evaluation,
            claim,
        })
    } else {
        None
    };
    let final_claims =
        crate::backend::OpaqueStage1Kernel::finish_stage1(ctx.backend(), session_handle)?;
    if final_claims.final_claim() != claim || final_claims.point() != final_point {
        return Err(AkitaError::Internal(
            "stage 1 backend final claim or point differs from sumcheck output".into(),
        ));
    }
    let stage1_point = final_claims.point().to_vec();
    akita_types::stage1_range_image::<F, E, _>(
        grinding,
        level,
        u32::try_from(product_count).map_err(|_| {
            AkitaError::Internal("stage 1 range-image stage index exceeds u32".into())
        })?,
        range_image_evaluation,
    )?;
    let physical_l2 = match physical_plan {
        Some(physical_plan) => {
            let (response_l2_sq, virtual_evaluations) = norm_proof.as_ref().ok_or_else(|| {
                AkitaError::Internal("stage 1 physical L2 replay has no norm proof".into())
            })?;
            let InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } = lp.inner().matrix.security_route()
            else {
                return Err(AkitaError::Internal(
                    "physical L2 plan disagrees with the A security route".into(),
                ));
            };
            if *response_l2_sq > response_l2_sq_cap {
                return Err(AkitaError::InvalidInput(
                    "folded response exceeds the scheduled L2 cap".into(),
                ));
            }
            Some(PhysicalL2ProverReplay {
                plan: physical_plan,
                point: stage1_point.clone(),
                virtual_evaluations: virtual_evaluations.clone(),
                batching: Vec::new(),
                claim: E::zero(),
            })
        }
        None => {
            if norm_proof.is_some() {
                return Err(AkitaError::Internal(
                    "L-infinity route produced an L2 norm proof".into(),
                ));
            }
            None
        }
    };
    Ok(Stage1ProveOutput {
        point: stage1_point,
        range_image_evaluation,
        physical_l2,
        range_leaf,
    })
}

/// Stage 1's product stages: each an eq-factored sumcheck of `rounds`
/// rounds, its child claims, and their batch. Returns the leaf's input claim
/// and its equality point.
fn prove_stage1_products<F, E, S, C>(
    steps: &mut S,
    plan: DigitRangePlan,
    rounds: usize,
    mut equality_coordinates: Vec<E>,
    grinding: &mut ProverGrinding<'_, C>,
    level: u32,
) -> Result<(E, Vec<E>), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
    S: DigitRangeSteps<E>,
    C: ProverGrindingChannel + PrivateProofChannel<F>,
{
    let mut claim = E::zero();
    for stage_index in 0..plan.product_stage_arities().len() {
        let shape = plan
            .stage_shape(rounds, stage_index)
            .ok_or_else(|| AkitaError::Internal("stage 1 product stage shape is missing".into()))?;
        let step = crate::backend::Stage1Step::Product(stage_index);
        let stage = u32::try_from(stage_index)
            .map_err(|_| AkitaError::Internal("stage 1 product stage index exceeds u32".into()))?;
        let mut kernel = Stage1EqSumcheck {
            session: &mut *steps,
            step,
            equality_point: &equality_coordinates,
            claim,
            degree: shape.sumcheck_proof.1,
            next_round: 0,
        };
        let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
            grinding,
            akita_params::SumcheckProtocol::Stage1,
            level,
            stage,
        );
        let (challenges, _output_claim) = crate::sumcheck::prove_eq_factored_sumcheck::<F, E, _, _>(
            &mut kernel,
            &mut channel,
            akita_params::SumcheckShape::new(rounds, shape.sumcheck_proof.1)?,
            0,
        )?;
        let crate::backend::Stage1PublicTransition::ProductChildClaims(mut child_claims) =
            steps.public_transition(step)?
        else {
            return Err(AkitaError::Internal(
                "stage 1 product transition did not return child claims".into(),
            ));
        };
        if child_claims.len() != shape.child_claims {
            return Err(AkitaError::Internal(
                "stage 1 product child claim count differs from stage shape".into(),
            ));
        }
        akita_types::stage1_child_claims::<F, E, _>(grinding, level, stage, &mut child_claims)?;
        let gamma = grinding.grinded_ext_challenge::<E>(
            akita_params::GrindingSite::Stage1InterstageBatch { level, stage },
        )?;
        let weights = plan.interstage_batch_weights(gamma, child_claims.len());
        claim = plan.batch_claims(&weights, &child_claims)?;
        steps.bind_batch_challenge(
            crate::backend::Stage1Transition::ProductBatch(stage_index),
            gamma,
        )?;
        equality_coordinates = challenges;
    }
    Ok((claim, equality_coordinates))
}

/// The L∞ range leaf's output claim, point, and range image.
struct Stage1Leaf<E> {
    claim: E,
    point: Vec<E>,
    range_image: E,
}

/// Stage 1's L∞ range leaf: an eq-factored sumcheck of `rounds` rounds from
/// `claim` at `equality_coordinates`, then the final transition.
fn prove_stage1_leaf<F, E, S, C>(
    steps: &mut S,
    plan: DigitRangePlan,
    rounds: usize,
    claim: E,
    equality_coordinates: Vec<E>,
    grinding: &mut ProverGrinding<'_, C>,
    level: u32,
) -> Result<Stage1Leaf<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
    S: DigitRangeSteps<E>,
    C: ProverGrindingChannel + PrivateProofChannel<F>,
{
    let step = crate::backend::Stage1Step::RangeLeaf;
    let stage = u32::try_from(plan.product_stage_arities().len())
        .map_err(|_| AkitaError::Internal("stage 1 leaf stage index exceeds u32".into()))?;
    let degree = plan.leaf_degree();
    let mut kernel = Stage1EqSumcheck {
        session: &mut *steps,
        step,
        equality_point: &equality_coordinates,
        claim,
        degree,
        next_round: 0,
    };
    let mut channel = akita_types::GrindingSumcheckProver::<F, E, _>::new(
        grinding,
        akita_params::SumcheckProtocol::Stage1,
        level,
        stage,
    );
    let (point, output_claim) = crate::sumcheck::prove_eq_factored_sumcheck::<F, E, _, _>(
        &mut kernel,
        &mut channel,
        akita_params::SumcheckShape::new(rounds, degree)?,
        0,
    )?;
    let crate::backend::Stage1PublicTransition::Final {
        range_image_evaluation,
        virtual_evaluations,
    } = steps.public_transition(step)?
    else {
        return Err(AkitaError::Internal(
            "stage 1 range-leaf transition did not return final evaluations".into(),
        ));
    };
    if !virtual_evaluations.is_empty() {
        return Err(AkitaError::Internal(
            "stage 1 range-leaf transition returned physical L2 virtual evaluations".into(),
        ));
    }
    Ok(Stage1Leaf {
        claim: output_claim,
        point,
        range_image: range_image_evaluation,
    })
}
