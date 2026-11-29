//! Shared Linf stage choreography. Transports own only canonical P/Q exchange;
//! the existing backend sessions and sumcheck kernels own all arithmetic.
use super::*;

pub(in crate::protocol::prove) trait Stage1Transport<E: Field> {
    fn rounds<K: akita_sumcheck::EqFactoredSumcheckKernel<E> + ?Sized>(
        &mut self,
        stage: u32,
        kernel: &mut K,
        shape: akita_sumcheck::SumcheckShape,
    ) -> Result<(Vec<E>, E), AkitaError>;
    fn children_and_batch(&mut self, stage: u32, children: &mut [E]) -> Result<E, AkitaError>;
    fn range_image(&mut self, stage: u32, value: E) -> Result<(), AkitaError>;
}

pub(super) struct LegacyStage1Transport<'a, 'b, F, E> {
    pub(super) grinding: &'a mut akita_types::ProverGrinding<'b>,
    pub(super) level: u32,
    pub(super) field: std::marker::PhantomData<(F, E)>,
}
impl<F, E> Stage1Transport<E> for LegacyStage1Transport<'_, '_, F, E>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: ExtField<F> + AkitaSerialize + ChallengeCodec,
{
    fn rounds<K: akita_sumcheck::EqFactoredSumcheckKernel<E> + ?Sized>(
        &mut self,
        stage: u32,
        kernel: &mut K,
        shape: akita_sumcheck::SumcheckShape,
    ) -> Result<(Vec<E>, E), AkitaError> {
        let mut channel = akita_types::GrindingSumcheckProver::<F, E>::new(
            self.grinding,
            akita_params::SumcheckProtocol::Stage1,
            self.level,
            stage,
        );
        akita_sumcheck::prove_eq_factored_sumcheck::<F, E, _, _>(kernel, &mut channel, shape, 0)
    }
    fn children_and_batch(&mut self, stage: u32, children: &mut [E]) -> Result<E, AkitaError> {
        akita_types::stage1_child_claims::<F, E, _>(self.grinding, self.level, stage, children)?;
        self.grinding.grinded_ext_challenge::<E>(
            akita_params::GrindingSite::Stage1InterstageBatch {
                level: self.level,
                stage,
            },
        )
    }
    fn range_image(&mut self, stage: u32, value: E) -> Result<(), AkitaError> {
        akita_types::stage1_range_image::<F, E, _>(self.grinding, self.level, stage, value)
            .map(|_| ())
    }
}

pub(super) fn product_prefix<F, E, B, T>(
    backend: &B,
    session: &mut B::Stage1SessionHandle,
    range: akita_params::DigitRangePlan,
    rounds: usize,
    mut equality: Vec<E>,
    transport: &mut T,
) -> Result<(Vec<E>, E), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
    T: Stage1Transport<E>,
{
    let mut claim = E::zero();
    for stage in 0..range.product_stage_arities().len() {
        let shape = range
            .stage_shape(rounds, stage)
            .ok_or_else(|| AkitaError::Internal("stage 1 product stage shape is missing".into()))?;
        let step = crate::backend::Stage1Step::Product(stage);
        let stage_id = u32::try_from(stage)
            .map_err(|_| AkitaError::Internal("stage 1 product stage index exceeds u32".into()))?;
        let mut kernel = Stage1EqSumcheck {
            backend,
            session,
            step,
            equality_point: &equality,
            claim,
            degree: shape.sumcheck_proof.1,
            next_round: 0,
            field: std::marker::PhantomData,
        };
        let (point, _) = transport.rounds(
            stage_id,
            &mut kernel,
            akita_sumcheck::SumcheckShape::new(rounds, shape.sumcheck_proof.1)?,
        )?;
        if point.len() != rounds {
            return Err(AkitaError::InvalidProof);
        }
        let crate::backend::Stage1PublicTransition::ProductChildClaims(mut children) =
            backend.stage1_public_transition(session, step)?
        else {
            return Err(AkitaError::Internal(
                "stage 1 product transition did not return child claims".into(),
            ));
        };
        if children.len() != shape.child_claims {
            return Err(AkitaError::Internal(
                "stage 1 product child claim count differs from stage shape".into(),
            ));
        }
        let gamma = transport.children_and_batch(stage_id, &mut children)?;
        claim = range.batch_claims(
            &range.interstage_batch_weights(gamma, children.len()),
            &children,
        )?;
        backend.bind_stage1_batch_challenge(
            session,
            crate::backend::Stage1Transition::ProductBatch(stage),
            gamma,
        )?;
        equality = point;
    }
    Ok((equality, claim))
}

pub(super) fn leaf<F, E, B, T>(
    backend: &B,
    session: &mut B::Stage1SessionHandle,
    range: akita_params::DigitRangePlan,
    rounds: usize,
    equality: &[E],
    claim: E,
    transport: &mut T,
) -> Result<(Vec<E>, E, E), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
    T: Stage1Transport<E>,
{
    let step = crate::backend::Stage1Step::RangeLeaf;
    let stage = u32::try_from(range.product_stage_arities().len())
        .map_err(|_| AkitaError::Internal("stage 1 leaf stage index exceeds u32".into()))?;
    let mut kernel = Stage1EqSumcheck {
        backend,
        session,
        step,
        equality_point: equality,
        claim,
        degree: range.leaf_degree(),
        next_round: 0,
        field: std::marker::PhantomData,
    };
    let (point, claim) = transport.rounds(
        stage,
        &mut kernel,
        akita_sumcheck::SumcheckShape::new(rounds, range.leaf_degree())?,
    )?;
    if point.len() != rounds {
        return Err(AkitaError::InvalidProof);
    }
    let crate::backend::Stage1PublicTransition::Final {
        range_image_evaluation,
        virtual_evaluations,
    } = backend.stage1_public_transition(session, step)?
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
    Ok((point, claim, range_image_evaluation))
}

pub(super) fn finish<F, E, B>(
    backend: &B,
    session: B::Stage1SessionHandle,
    point: &[E],
    claim: E,
) -> Result<Vec<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
{
    let final_claims = backend.finish_stage1(session)?;
    if final_claims.final_claim() != claim || final_claims.point() != point {
        return Err(AkitaError::Internal(
            "stage 1 backend final claim or point differs from sumcheck output".into(),
        ));
    }
    Ok(final_claims.point().to_vec())
}

#[cfg(feature = "labinius-trinomial")]
pub(in crate::protocol::prove) fn prove_linf_session<F, E, B, T>(
    backend: &B,
    mut session: B::Stage1SessionHandle,
    range: akita_params::DigitRangePlan,
    domain: akita_params::FlatBooleanDomain,
    equality: Vec<E>,
    transport: &mut T,
) -> Result<Stage1SessionOutput<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::OpaqueStage1Kernel<F, E>,
    T: Stage1Transport<E>,
{
    let rounds = domain.num_vars();
    let (equality, claim) =
        product_prefix::<F, E, _, _>(backend, &mut session, range, rounds, equality, transport)?;
    let (point, claim, image) = leaf::<F, E, _, _>(
        backend,
        &mut session,
        range,
        rounds,
        &equality,
        claim,
        transport,
    )?;
    let point = finish::<F, E, _>(backend, session, &point, claim)?;
    let stage = u32::try_from(range.product_stage_arities().len())
        .map_err(|_| AkitaError::Internal("stage 1 range-image stage index exceeds u32".into()))?;
    transport.range_image(stage, image)?;
    Ok(Stage1SessionOutput {
        point,
        range_image_evaluation: image,
        norm_proof: None,
    })
}
