//! Prover-owned helpers for the Akita ring-switch handoff.
use akita_error::AkitaError;
use akita_params::CommittedGroupParams;
use akita_transcript::ChallengeCodec;
use akita_types::FpExtEncoding;
use akita_types::GrindingReplay;
use akita_types::{
    CoefficientPackingBatchSemantics, OpeningFamily, RelationRangeImagePlan, RingRelationInstance,
};
use jolt_field::{CanonicalEncoding, Field, MulBaseUnreduced, Ring};

pub(crate) enum NextWitnessState<F: Field> {
    OuterPayload(akita_types::RingVec<F>),
    // Only the dynamic handoff needs these already-published fields.
    TerminalInnerState(crate::backend::TerminalTFieldsMessage<F>),
}

/// D-agnostic output of the ring switch protocol, containing everything
/// needed for sumchecks and level chaining.
pub struct RingSwitchOutput<E: Field, RelationHandle> {
    /// Consumer-owned witness state for Stage 1 and Stage 2.
    pub(crate) relation_handle: RelationHandle,
    /// Whether the validated payload requires compression binary constraints.
    pub(crate) compressed: bool,
    /// Low-variable count used by the protocol's Stage-1 tau0 equality point.
    pub digit_range_equality_low_variable_count: usize,
    /// The point drawn at the `Tau0Point` site: Stage 1's equality point on a
    /// digit-range level, the compression check's `τ_C` on a compressed
    /// projected-L2 level, and `None` on an uncompressed projected-L2 level
    /// ([`akita_params::FoldProofShape::draws_tau0_point`]).
    pub tau0: Option<Vec<E>>,
    /// Challenge tau1 for F_alpha sumcheck.
    pub tau1: Vec<E>,
    /// Ring-switch challenge alpha.
    pub alpha: E,
}

/// Transcript-complete ring-switch state and the exact relation authority
/// compiled from its freshly sampled challenges.
pub(crate) struct RingSwitchFinalization<'a, E: Field, RelationHandle> {
    pub(crate) output: RingSwitchOutput<E, RelationHandle>,
    pub(crate) opening_semantics: OpeningFamily<(), CoefficientPackingBatchSemantics<'a, E>>,
}

/// Check the bound successor witness against the level and derive the fold's
/// public relation geometry.
///
/// Extension seam: projected L2 norm check (#538). This step draws no challenge and
/// reads no backend state, so the plan is available after the successor
/// witness is bound and before [`ring_switch_finalize`] samples the relation
/// challenges.
pub(crate) fn ring_switch_relation_plan<F, E>(
    instance: &RingRelationInstance<F>,
    witness_len: usize,
    lp: &CommittedGroupParams,
    opening_source_len: usize,
    opening_ring_dim: usize,
    gamma: Option<&[E]>,
    prepared_relation_groups: &[crate::backend::PreparedRelationGroupPublic<F, E>],
) -> Result<RelationRangeImagePlan, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: FpExtEncoding<F>,
{
    let opening_batch = instance.opening_batch();
    crate::protocol::ring_relation::validate_prepared_relation_groups(
        prepared_relation_groups,
        lp,
        opening_batch,
        instance,
    )?;
    let opening_capacity = akita_error::checked::product([opening_source_len, opening_ring_dim])
        .ok_or_else(|| AkitaError::Internal("opening capacity overflow".into()))?;
    if opening_ring_dim == 0
        || !opening_ring_dim.is_power_of_two()
        || witness_len > opening_capacity
    {
        return Err(AkitaError::Internal(
            "witness exceeds scheduled opening capacity".into(),
        ));
    }
    let relation_plan = RelationRangeImagePlan::for_relation(instance, lp, opening_ring_dim)?;
    if witness_len != relation_plan.witness_layout().live_coeff_len() {
        return Err(AkitaError::Internal(format!(
            "ring-switch witness manifest length mismatch: expected {}, actual {}",
            relation_plan.witness_layout().live_coeff_len(),
            witness_len,
        )));
    }
    if gamma.is_some_and(|values| values.len() != opening_batch.num_total_polynomials()) {
        return Err(AkitaError::Internal(
            "relation batching does not match claim count".into(),
        ));
    }
    Ok(relation_plan)
}

/// Sample the relation challenges and prepare its opaque witness state.
#[tracing::instrument(skip_all, name = "ring_switch_finalize")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ring_switch_finalize<'a, F, E, B, C>(
    ctx: &crate::backend::OperationCtx<'_, F, B>,
    instance: &RingRelationInstance<F>,
    relation_plan: &RelationRangeImagePlan,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    witness_handle: &B::WitnessHandle,
    lp: &CommittedGroupParams,
    opening_claim_coefficients: &'a [E],
    prepared_relation_groups: &'a [crate::backend::PreparedRelationGroupPublic<F, E>],
    draws_tau0: bool,
) -> Result<RingSwitchFinalization<'a, E, B::RelationHandle>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: FpExtEncoding<F> + Ring + MulBaseUnreduced<F> + ChallengeCodec,
    B: crate::backend::OpaqueRelationWitnessKernel<F, E>,
{
    use crate::backend::RecursiveWitnessHandle;

    let opening_batch = instance.opening_batch();
    let geometry = relation_plan.relation_address_geometry();
    let witness_len = relation_plan.witness_layout().live_coeff_len();
    if witness_handle.manifest().logical_len() != witness_len {
        return Err(AkitaError::Internal(
            "ring-switch witness handle disagrees with the relation plan".into(),
        ));
    }
    let column_bits = geometry.relation_lane_variable_count();
    let coefficient_bits = geometry.relation_coefficient_variable_count();
    let relation_witness_plan = crate::backend::ValidatedRelationWitnessPlan::new(
        witness_len,
        geometry.relation_coefficient_block_len(),
        1,
        geometry.live_relation_lane_count(),
    );
    let prepared = ctx
        .backend()
        .prepare_relation_witness(witness_handle, &relation_witness_plan)?;
    if prepared.metadata().column_bits() != column_bits
        || prepared.metadata().coefficient_bits() != coefficient_bits
    {
        return Err(AkitaError::Internal(
            "backend relation geometry differs from the public plan".into(),
        ));
    }
    let alpha = grinding
        .grinded_ext_challenge::<E>(akita_params::GrindingSite::RingSwitchAlpha { level })?;
    let tau0 = draws_tau0
        .then(|| {
            grinding.grinded_ext_challenges::<E>(
                akita_params::GrindingSite::Tau0Point { level },
                column_bits + coefficient_bits,
            )
        })
        .transpose()?;
    let tau1 = grinding.grinded_ext_challenges::<E>(
        akita_params::GrindingSite::Tau1Point { level },
        lp.relation_row_index_num_vars(opening_batch)?,
    )?;

    let opening_semantics = match prepared_relation_groups
        .first()
        .ok_or_else(|| {
            AkitaError::Internal("ring-switch prepared relation has no opening group".into())
        })?
        .kind()
    {
        OpeningFamily::EvaluationTrace(_) => OpeningFamily::EvaluationTrace(()),
        OpeningFamily::SubringCoefficientPacking(_) => {
            let points = prepared_relation_groups
                .iter()
                .enumerate()
                .map(|(index, group)| match group.kind() {
                    OpeningFamily::SubringCoefficientPacking(tables) => Ok((index, tables.point())),
                    OpeningFamily::EvaluationTrace(_) => Err(AkitaError::Internal(
                        "ring-switch coefficient-packing group has an evaluation-trace opening"
                            .into(),
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let semantics = akita_types::prepare_coefficient_packing_batch_semantics(
                akita_types::CoefficientPackingBatchSemanticInputs {
                    level_params: lp,
                    opening_batch,
                    relation_plan,
                    relation: instance,
                    prepared_points: &points,
                    alpha,
                    tau1: &tau1,
                    claim_coefficients: opening_claim_coefficients,
                },
            )?;
            OpeningFamily::SubringCoefficientPacking(semantics)
        }
    };
    Ok(RingSwitchFinalization {
        output: RingSwitchOutput {
            relation_handle: prepared.into_relation_handle(),
            compressed: lp.payload_mode.is_compressed(),
            digit_range_equality_low_variable_count: coefficient_bits,
            tau0,
            tau1,
            alpha,
        },
        opening_semantics,
    })
}
