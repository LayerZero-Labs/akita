use super::*;
use crate::backend::OperationCtx;
use crate::backend::{
    CompressionBinaryTerm, EvaluationTraceDescription, RelationSumcheckTerms,
    Stage2OpeningDescription,
};
use akita_transcript::ChallengeCodec;
use akita_types::GrindingReplay;
use jolt_field::AdditiveGroup;

mod commitment;
pub(super) use commitment::{commit_next_witness, CommittedNextWitness};
#[cfg(feature = "projected-l2")]
mod projected;

use crate::protocol::ring_relation::FoldedRingRelation;
#[cfg(feature = "projected-l2")]
use crate::protocol::ring_relation::PendingRingRelationFold;
use akita_params::{
    FoldPredecessor, FoldProofShape, InnerCommitSecurityRoute, OpeningClaimsLayout,
};
use akita_types::{
    CoefficientPackingBatchSemantics, DigitRangeEqualityPoint, OpeningFamily, PhysicalResponsePlan,
    RelationRangeImagePlan, ResponseNormTerm,
};

/// The virtual evaluations a fused physical L2 norm proof leaves at Stage 1's
/// final point.
struct PhysicalL2Evaluations<E: Field> {
    plan: PhysicalResponsePlan,
    virtual_evaluations: Vec<E>,
}

struct Stage1ProveOutput<E: Field> {
    point: Vec<E>,
    range_image_evaluation: E,
    physical_l2: Option<PhysicalL2Evaluations<E>>,
}

pub(in crate::protocol::prove) struct Stage2ProveOutput<E: Field> {
    pub(in crate::protocol::prove) challenges: Vec<E>,
    pub(in crate::protocol::prove) witness_evaluation: E,
}

/// A level's fold response: committed with its successor witness built, or,
/// on a projected-L2 level, pending, because its fold attempt also binds the
/// successor witness.
pub(in crate::protocol::prove) enum FoldResponse<F, E, B>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::ProverHandleFamily<F, E>,
{
    Folded(FoldedRingRelation<F, B::WitnessHandle>),
    #[cfg(feature = "projected-l2")]
    Pending(Box<PendingRingRelationFold<F, E, B>>),
}

pub(in crate::protocol::prove) struct PreparedFold<F, E, B>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: crate::backend::ProverHandleFamily<F, E>,
{
    pub(in crate::protocol::prove) response: FoldResponse<F, E, B>,
    pub(in crate::protocol::prove) opening_batch: OpeningClaimsLayout,
    pub(in crate::protocol::prove) evaluation_trace_claim: E,
    pub(in crate::protocol::prove) relation_groups:
        Vec<crate::backend::PreparedRelationGroupPublic<F, E>>,
    pub(in crate::protocol::prove) evaluation_trace_claim_coefficients: Vec<E>,
    pub(in crate::protocol::prove) evaluation_trace_basis: BasisMode,
    pub(in crate::protocol::prove) row_coefficients: Option<Vec<E>>,
    /// `T_E` from the level's opening payload and `T_T` from its
    /// predecessor's shift message, on a projected-L2 level that shifts them.
    pub(in crate::protocol::prove) opening_shift: Option<F>,
    pub(in crate::protocol::prove) inner_image_shift: Option<F>,
}

/// Bind scheduled opening messages and construct an opaque recursive witness.
#[allow(
    clippy::needless_lifetimes,
    clippy::too_many_arguments,
    clippy::type_complexity
)]
pub(super) fn prepare_fold<'claims, 'source, F, E, B, C>(
    backend: &B,
    block_claims: ProverOpeningData<
        'claims,
        E,
        OpeningSource<'source, B::CommitmentHandle, B::WitnessHandle>,
        F,
    >,
    commitment_material: Vec<B::CommitmentMaterialHandle>,
    pad_base_evals: bool,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    level_params: &CommittedGroupParams,
    basis: BasisMode,
    session: &B::ProofSessionHandle,
    expected_witness_len: usize,
    commitment_ring_dimension: usize,
    run_eor: bool,
    inner_image_shift: Option<F>,
) -> Result<PreparedFold<F, E, B>, crate::FoldResponseError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Unreduced + PseudoMersenne + 'static,
    <F as Unreduced>::Wide: From<F> + AdditiveGroup,
    E: FpExtEncoding<F>
        + ChallengeCodec
        + ExtField<F>
        + Unreduced
        + Fold
        + Ring
        + MulBaseUnreduced<F>
        + AkitaSerialize
        + 'static,
    B: ProverBackend<F, E>,
{
    let trace_opening_batch = block_claims.opening_layout().clone();
    let trace_opening_batch = &trace_opening_batch;
    let context = backend.proof_context(session, level)?;
    let (protocol_points, reduction) = if run_eor {
        if grinding.state_mut().is_masked() {
            return Err(AkitaError::InvalidInput(
                "extension opening reduction requires a clear channel".into(),
            )
            .into());
        }
        let groups = (0..trace_opening_batch.num_groups())
            .map(|index| {
                Ok(crate::backend::EorGroupRequest {
                    source: *block_claims.group(index)?,
                    point: block_claims.opening_claims().group_point(index)?,
                    ring_dimension: level_params
                        .group_role_dims(trace_opening_batch, index)?
                        .d_a(),
                })
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let expected = block_claims
            .opening_claims()
            .groups()
            .iter()
            .flat_map(|g| g.evaluations().iter().copied())
            .collect::<Vec<_>>();
        let reduced = prove_extension_opening_reduction::<F, E, B, C>(
            backend,
            session,
            &context,
            trace_opening_batch,
            &groups,
            grinding,
            level,
            &expected,
        )?;
        (reduced.protocol_points, Some(reduced.reduction))
    } else {
        (
            block_claims
                .opening_claims()
                .groups()
                .iter()
                .map(|g| g.point().to_vec())
                .collect(),
            None,
        )
    };

    let opening = &OperationCtx::new(backend, session, context);
    // A-role operation: prepare each group at its native A dimension,
    // fold-evaluate its claim polynomials, and derive scalar openings before
    // leaving the typed dispatch arm. Typed fold outputs cross the boundary
    // only through D-free `PreparedOpeningPoint` / `RingVec` carriers.
    let opening_batch = trace_opening_batch.clone();
    let opening_method = level_params.opening_method();
    if !matches!(opening_method, akita_params::OpeningMethod::EvaluationTrace)
        && reduction.is_some()
    {
        return Err(AkitaError::Internal(
            "coefficient packing cannot consume an extension-opening reduction".into(),
        )
        .into());
    }
    let final_group_index = level_params.validate_opening_batch(&opening_batch)?;
    let mut requests = Vec::with_capacity(opening_batch.num_groups());
    for (group_index, group_lp) in level_params.groups().iter().enumerate() {
        let ring_dimension = group_lp.inner_commit_matrix_params().ring_dimension();
        let group_alpha_bits = ring_dimension.trailing_zeros() as usize;
        let group_protocol_point = protocol_points.get(group_index).ok_or_else(|| {
            AkitaError::Internal("fold protocol point is missing for opening group".into())
        })?;
        if matches!(
            group_lp.opening_method(),
            akita_params::OpeningMethod::EvaluationTrace
        ) {
            let target_len = akita_error::checked::sum([
                group_alpha_bits,
                group_lp.position_index_bits(),
                group_lp.block_index_bits(),
            ])
            .ok_or_else(|| AkitaError::Internal("group opening point length overflow".into()))?;
            let allow_short_point = pad_base_evals && group_index == final_group_index;
            if group_protocol_point.len() > target_len
                || (!allow_short_point && group_protocol_point.len() != target_len)
            {
                return Err(AkitaError::Internal(format!(
                    "fold protocol point dimension mismatch: expected {target_len}, actual {}",
                    group_protocol_point.len(),
                ))
                .into());
            }
        }
        let source = *block_claims.group(group_index)?;
        let logical_len = match source {
            OpeningSource::Commitment(h) => 1usize
                .checked_shl(u32::try_from(h.metadata().num_vars()).map_err(|_| {
                    AkitaError::Internal("commitment handle variable count exceeds u32".into())
                })?)
                .ok_or_else(|| {
                    AkitaError::Internal("commitment handle logical length overflow".into())
                })?,
            OpeningSource::Witness(h) => h.manifest().logical_len(),
        };
        let plan = crate::backend::ValidatedRecursiveGroupOpeningPlan::new(
            group_protocol_point,
            basis,
            ring_dimension,
            group_lp.num_positions_per_block(),
            group_lp.num_live_blocks(),
            group_alpha_bits,
            group_lp.opening_method(),
            logical_len,
        );
        requests.push(crate::backend::GroupOpeningRequest {
            context: context.for_group(group_index),
            source,
            plan,
        });
    }
    let prepared_group_openings = backend.prepare_openings(session, &requests)?;
    if prepared_group_openings.len() != requests.len() {
        return Err(AkitaError::InvalidSize {
            expected: requests.len(),
            actual: prepared_group_openings.len(),
        }
        .into());
    }
    let mut scalar_openings = Vec::with_capacity(opening_batch.num_total_polynomials());
    for (group_index, prepared) in prepared_group_openings.iter().enumerate() {
        if prepared.scalar_openings().len()
            != opening_batch.group_layout(group_index)?.num_polynomials()
        {
            return Err(AkitaError::Internal(
                "fold backend scalar opening count differs from group layout".into(),
            )
            .into());
        }
        if reduction.is_none() {
            let claims = block_claims
                .opening_claims()
                .groups()
                .get(group_index)
                .ok_or_else(|| {
                    AkitaError::Internal("fold opening claim group is missing".into())
                })?;
            if prepared.scalar_openings() != claims.evaluations() {
                // Level 0 carries caller claims; later levels carry prover-generated claims.
                return Err(if level == 0 {
                    AkitaError::InvalidInput(
                        "claimed evaluation differs from the committed polynomial opening".into(),
                    )
                } else {
                    AkitaError::Internal(
                        "fold scalar opening differs from the generated recursive claim".into(),
                    )
                }
                .into());
            }
        }
        if pad_base_evals {
            akita_transcript::public_extensions::<F, E, _>(
                grinding.state_mut(),
                akita_types::FoldSite::GroupPoint {
                    level,
                    group: group_index,
                }
                .id()?,
                requests[group_index].plan.point(),
            )?;
        }
        scalar_openings.extend_from_slice(prepared.scalar_openings());
    }
    if reduction.is_none() {
        // A setup prefix is group 0, with one public evaluation; every other
        // opening is derived from earlier messages.
        let (prefix, derived) = match (level_params.setup_prefix(), scalar_openings.as_slice()) {
            (Some(_), [prefix, derived @ ..]) => (Some(prefix), derived),
            (Some(_), []) => {
                return Err(AkitaError::Internal(
                    "fold with a setup prefix has no opening groups".into(),
                )
                .into())
            }
            (None, derived) => (None, derived),
        };
        akita_types::bind_fold_openings::<F, E, _>(grinding, level, prefix, derived)?;
    }
    let crate::protocol::ring_relation::PreparedRingRelationOutput {
        fold,
        groups: relation_groups,
        trace_claim,
        row_coefficients,
        opening_shift,
    } = RingRelationProver::prepare::<F, E, B, C>(
        opening,
        prepared_group_openings,
        commitment_material,
        &block_claims,
        level_params.clone(),
        grinding,
        level,
        &reduction,
        &scalar_openings,
        trace_opening_batch,
        expected_witness_len,
        commitment_ring_dimension,
    )?;
    // A projected-L2 level commits its fold response in the attempt that
    // binds its successor witness ([`prove_fold`]).
    #[cfg(feature = "projected-l2")]
    let response = if level_params.projected_l2.is_some() {
        FoldResponse::Pending(Box::new(fold))
    } else {
        FoldResponse::Folded(fold.fold(opening, &relation_groups, grinding, level)?)
    };
    #[cfg(not(feature = "projected-l2"))]
    let response = FoldResponse::Folded(fold.fold(opening, &relation_groups, grinding, level)?);
    let evaluation_trace_claim_coefficients = trace_claim.claim_coefficients;
    // Recursive suffixes still omit the public row coefficients from ring-switch
    // finalization. Evaluation-trace coefficients are normalized independently and
    // therefore do not inherit that path distinction.
    let clear_recursive_trace = pad_base_evals && !level_params.has_preceding_groups();
    let row_coefficients = if clear_recursive_trace {
        None
    } else {
        Some(row_coefficients)
    };
    Ok(PreparedFold {
        response,
        opening_batch,
        evaluation_trace_claim: trace_claim.claimed_evaluation,
        relation_groups,
        evaluation_trace_claim_coefficients,
        evaluation_trace_basis: basis,
        row_coefficients,
        opening_shift,
        inner_image_shift,
    })
}

/// Typed commitment parameters for the witness produced by a non-terminal
/// fold. The terminal variant exposes only its inner commitment.
#[derive(Clone, Copy)]
pub(crate) enum FoldSuccessorParams<'a> {
    Recursive(&'a FoldParams),
    Terminal(&'a TerminalFoldParams),
}

impl<'a> FoldSuccessorParams<'a> {
    pub(crate) fn inner_ring_dimension(self) -> usize {
        match self {
            Self::Recursive(params) => params.params.d_a(),
            Self::Terminal(params) => params.d_a(),
        }
    }

    fn recursive(self) -> Option<&'a FoldParams> {
        match self {
            Self::Recursive(params) => Some(params),
            Self::Terminal(_) => None,
        }
    }

    fn setup_contribution_mode(self) -> SetupContributionMode {
        match self {
            Self::Recursive(params) => params.predecessor_setup_contribution_mode(),
            Self::Terminal(_) => SetupContributionMode::Direct,
        }
    }
}

fn prepare_response_norm<F, E, C>(
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    stage1_point: &[E],
    physical_l2: Option<PhysicalL2Evaluations<E>>,
) -> Result<Option<ResponseNormTerm<E>>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: ExtField<F> + Ring + AkitaSerialize + ChallengeCodec,
{
    let Some(PhysicalL2Evaluations {
        plan,
        virtual_evaluations,
    }) = physical_l2
    else {
        return Ok(None);
    };
    let eta = grinding
        .grinded_ext_challenge::<E>(akita_params::GrindingSite::L2VirtualBatch { level })?;
    ResponseNormTerm::new(plan, stage1_point.to_vec(), eta, &virtual_evaluations).map(Some)
}

/// What a projected-L2 level's accepted fold attempt bound after its
/// successor witness; a prover without the norm check has none.
#[cfg(feature = "projected-l2")]
type ProjectedFront<F> = projected::ProjectedL2Front<F>;
#[cfg(not(feature = "projected-l2"))]
type ProjectedFront<F> = (std::convert::Infallible, std::marker::PhantomData<F>);

#[cfg(feature = "projected-l2")]
fn projected_shape(
    fold_shape: &FoldProofShape,
) -> Result<&akita_params::ProjectedL2Shape, AkitaError> {
    fold_shape.projected_l2().ok_or_else(|| {
        AkitaError::Internal("a projected L2 fold attempt on a digit-range level".into())
    })
}

/// Draw the compression check's batching coefficient on a compressed payload.
fn prepare_compression_binary<F, E, H, C>(
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    rs: &RingSwitchOutput<E, H>,
) -> Result<Option<E>, AkitaError>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: ExtField<F> + AkitaSerialize + ChallengeCodec,
{
    rs.compressed
        .then(|| {
            grinding
                .grinded_ext_challenge::<E>(akita_params::GrindingSite::CompressionBinary { level })
        })
        .transpose()
}

/// A level's norm check between its ring switch and Stage 2.
enum NormCheckProof<E: Field> {
    /// Stage 1's final point `r₁`, the range image `s₁` at it and the
    /// range image's batching coefficient `γ`.
    DigitRange {
        point: Vec<E>,
        range_image_evaluation: E,
        batching: E,
    },
    #[cfg(feature = "projected-l2")]
    ProjectedL2(projected::ProjectedL2Proof<E>),
}

impl<E: Field> NormCheckProof<E> {
    /// The Stage 2 inputs of the norm check of a level of shape `fold_shape`.
    fn stage2<'a>(
        &'a self,
        #[cfg_attr(
            not(feature = "projected-l2"),
            expect(unused_variables, reason = "only projected-L2 terms read the shape")
        )]
        fold_shape: &'a FoldProofShape,
    ) -> Result<crate::backend::Stage2NormCheck<'a, E>, AkitaError> {
        match self {
            Self::DigitRange {
                point,
                range_image_evaluation,
                batching,
            } => Ok(crate::backend::Stage2NormCheck::RangeImage {
                point,
                range_image_evaluation: *range_image_evaluation,
                batching: *batching,
            }),
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2(proof) => proof.stage2(fold_shape),
        }
    }

    /// The compression check's equality point: Stage 1's final point on a
    /// digit-range level, `τ_C` from the `Tau0Point` site on a projected-L2
    /// level.
    fn compression_point<'a>(
        &'a self,
        #[cfg_attr(
            not(feature = "projected-l2"),
            expect(unused_variables, reason = "only a projected-L2 level checks at τ_C")
        )]
        rs_tau0: Option<&'a [E]>,
    ) -> Result<&'a [E], AkitaError> {
        match self {
            Self::DigitRange { point, .. } => Ok(point),
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2(_) => rs_tau0.ok_or_else(|| {
                AkitaError::Internal("a compressed projected L2 level drew no Tau0Point".into())
            }),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_relation_sumcheck<'a, F, E, H>(
    lp: &'a CommittedGroupParams,
    opening_batch: &'a OpeningClaimsLayout,
    opening_semantics: OpeningFamily<(), CoefficientPackingBatchSemantics<'a, E>>,
    relation_groups: &'a [crate::backend::PreparedRelationGroupPublic<F, E>],
    evaluation_trace_claim_coefficients: &'a [E],
    evaluation_trace_claim: E,
    evaluation_trace_basis: BasisMode,
    relation_range_image_plan: &'a RelationRangeImagePlan,
    rs: &RingSwitchOutput<E, H>,
) -> Result<(Stage2OpeningDescription<'a, E>, E), AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring,
    E: FpExtEncoding<F> + ExtField<F> + Ring,
{
    let _span = tracing::info_span!(
        "stage2_opening_preparation",
        claims = opening_batch.num_total_polynomials(),
        groups = opening_batch.num_groups(),
        chunks = relation_range_image_plan.witness_layout().units().len(),
        coeff_count = relation_range_image_plan
            .relation_address_geometry()
            .relation_coefficient_block_len(),
    )
    .entered();
    match opening_semantics {
        OpeningFamily::SubringCoefficientPacking(batch) => {
            let mut authenticated_opening = E::zero();
            let mut weighted_opening_claim = E::zero();
            let mut tables = Vec::with_capacity(batch.groups().len());
            for semantics in batch.groups() {
                let group_index = semantics.group_index();
                let claim_range = semantics.group_claim_range();
                let group = relation_groups.get(group_index).ok_or_else(|| {
                    AkitaError::Internal("coefficient-packing relation group is missing".into())
                })?;
                tables.push(group.coefficient_packing_tables().ok_or_else(|| {
                    AkitaError::Internal("coefficient-packing relation group has no tables".into())
                })?);
                let group_openings = group.scalar_openings();
                let claim_coefficients = evaluation_trace_claim_coefficients
                    .get(claim_range.clone())
                    .ok_or_else(|| {
                        AkitaError::Internal(
                            "coefficient-packing claim coefficient range is missing".into(),
                        )
                    })?;
                if group_openings.len() != claim_range.len() {
                    return Err(AkitaError::Internal(
                        "coefficient-packing scalar opening count differs from claim range".into(),
                    ));
                }
                let group_opening = group_openings
                    .iter()
                    .zip(claim_coefficients)
                    .fold(E::zero(), |sum, (&opening, &coefficient)| {
                        sum + opening * coefficient
                    });
                authenticated_opening += group_opening;
                weighted_opening_claim += semantics.scalar_claim_weight() * group_opening;
            }
            if authenticated_opening != evaluation_trace_claim {
                return Err(AkitaError::Internal(
                    "coefficient-packing authenticated opening differs from evaluation-trace claim"
                        .into(),
                ));
            }
            Ok((
                Stage2OpeningDescription::CoefficientPacking {
                    semantics: batch,
                    tables,
                },
                weighted_opening_claim,
            ))
        }
        OpeningFamily::EvaluationTrace(()) => {
            let evaluation_trace_row = lp.evaluation_trace_row_index(opening_batch)?;
            let evaluation_trace_weight = relation_row_weight(evaluation_trace_row, &rs.tau1)?;
            ensure_trace_stage2_supported(E::DEGREE)?;
            let evaluation_trace_points = relation_groups
                .iter()
                .map(|group| match group.kind() {
                    OpeningFamily::EvaluationTrace(point) => Ok(point.clone()),
                    OpeningFamily::SubringCoefficientPacking(_) => Err(AkitaError::Internal(
                        "evaluation-trace relation contains a coefficient-packing group".into(),
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let semantic_trace = EvaluationTraceDescription::try_new(
                relation_range_image_plan.digit_witness_domain(),
                relation_range_image_plan
                    .relation_address_geometry()
                    .relation_coefficient_block_len(),
                relation_range_image_plan.witness_layout(),
                lp,
                opening_batch,
                &evaluation_trace_points,
                evaluation_trace_claim_coefficients,
                evaluation_trace_basis,
            )?;
            Ok((
                Stage2OpeningDescription::EvaluationTrace {
                    trace: semantic_trace,
                    output_scale: evaluation_trace_weight,
                },
                evaluation_trace_weight * evaluation_trace_claim,
            ))
        }
    }
}

/// Prove one recursive fold level after the caller has built its ring-relation
/// equation and selected the commitment policy for the next `w`.
///
/// This function owns prover mechanics: build `w`, commit it, finish ring
/// switching, run stage-1/stage-2 sumchecks, and produce the next recursive
/// state.
///
/// # Errors
///
/// Returns an error if ring switching, recursive commitment, or either
/// sumcheck prover fails.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[inline(never)]
pub(in crate::protocol::prove) fn prove_fold<F, E, B, C>(
    expanded: &akita_types::AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixProverRegistry<F, B::CommitmentHandle>,
    backend: &B,
    session: &B::ProofSessionHandle,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: usize,
    lp: &CommittedGroupParams,
    predecessor: FoldPredecessor,
    next_params: FoldSuccessorParams<'_>,
    expected_output_witness_len: usize,
    next_witness_binding: akita_params::NextWitnessBindingPolicy,
    prepared_fold: PreparedFold<F, E, B>,
    setup_batch: Option<&akita_types::setup_claims::SetupBatchStatement<E>>,
    handoff: impl FnOnce(
        &RingRelationInstance<F>,
        &crate::backend::ValidatedRecursiveWitnessCommitPlan,
        &NextWitnessState<F>,
        &B::WitnessHandle,
        &B::CommitmentMaterialHandle,
    ) -> Result<(), AkitaError>,
) -> Result<
    ProveLevelOutput<F, E, B::CommitmentMaterialHandle, B::WitnessHandle>,
    crate::FoldResponseError,
>
where
    C: akita_types::ProverGrindingChannel + akita_transcript::PrivateProofChannel<F>,
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Unreduced + PseudoMersenne + 'static,
    <F as Unreduced>::Wide: From<F> + AdditiveGroup,
    E: FpExtEncoding<F>
        + ChallengeCodec
        + ExtField<F>
        + Unreduced
        + Fold
        + Ring
        + MulBaseUnreduced<F>
        + AkitaSerialize
        + 'static,
    B: ProverBackend<F, E> + 'static,
{
    let opening_batch = prepared_fold.opening_batch.clone();
    let fold_shape = FoldProofShape::derive(
        lp,
        &opening_batch,
        E::DEGREE,
        lp.relation_address_geometry(
            &opening_batch,
            E::DEGREE,
            next_params.inner_ring_dimension(),
            expected_output_witness_len,
        )?,
        predecessor,
        next_params.recursive().map(|params| &params.params),
    )?;
    fold_shape.validate_base_field_bits(F::MODULUS_BITS)?;
    let PreparedFold {
        response,
        opening_batch: _,
        evaluation_trace_claim,
        relation_groups,
        evaluation_trace_claim_coefficients,
        evaluation_trace_basis,
        row_coefficients,
        opening_shift,
        inner_image_shift,
    } = prepared_fold;
    let next_opening_ring_dim = next_params.inner_ring_dimension();
    let fold_level =
        u32::try_from(level).map_err(|_| AkitaError::Internal("fold level exceeds u32".into()))?;
    let consumer = backend;
    let consumer_ctx = OperationCtx::new(
        backend,
        session,
        backend.proof_context(session, fold_level)?,
    );
    let (instance, committed, projected) = match response {
        FoldResponse::Folded(FoldedRingRelation {
            instance,
            witness_handle,
        }) => {
            // A prover built without the projected L2 norm check refuses a
            // projected-L2 level here, before its successor witness.
            fold_shape.digit_range_plan()?;
            if opening_shift.is_some() || inner_image_shift.is_some() {
                return Err(AkitaError::Internal(
                    "a digit-range level carries projected L2 segment shifts".into(),
                )
                .into());
            }
            let committed = commit_next_witness::<F, E, B, C>(
                backend,
                grinding,
                fold_level,
                next_params,
                expected_output_witness_len,
                next_witness_binding,
                witness_handle,
            )?;
            (instance, committed, Option::<ProjectedFront<F>>::None)
        }
        #[cfg(feature = "projected-l2")]
        FoldResponse::Pending(pending) => {
            let shape = projected_shape(&fold_shape)?;
            let projected::ProjectedFold {
                instance,
                committed,
                front,
            } = projected::attempt_fold::<F, E, B, C>(
                &consumer_ctx,
                &pending,
                &relation_groups,
                grinding,
                fold_level,
                shape,
                next_params,
                expected_output_witness_len,
                next_witness_binding,
                projected::SegmentShifts {
                    opening: opening_shift,
                    inner_image: inner_image_shift,
                },
            )?;
            (instance, committed, Some(front))
        }
    };
    let CommittedNextWitness {
        plan: commit_plan,
        committed_witness_len,
        witness_handle: mut next_witness,
        binding: next_commitment_binding,
        commitment_material_handle,
    } = committed;
    handoff(
        &instance,
        &commit_plan,
        &next_commitment_binding,
        &next_witness,
        &commitment_material_handle,
    )?;
    #[cfg(feature = "projected-l2")]
    let successor_inner_image_shift = projected
        .as_ref()
        .and_then(projected::ProjectedL2Front::successor_inner_image_shift);
    #[cfg(not(feature = "projected-l2"))]
    let successor_inner_image_shift = None;
    #[cfg(feature = "projected-l2")]
    let projected = projected
        .map(|front| front.draw_lambda::<E, C>(grinding, fold_level, projected_shape(&fold_shape)?))
        .transpose()?;
    let next_opening_source_len = committed_witness_len / next_opening_ring_dim;
    let relation_range_image_plan = ring_switch_relation_plan::<F, E>(
        &instance,
        next_witness.manifest().logical_len(),
        lp,
        next_opening_source_len,
        next_opening_ring_dim,
        row_coefficients.as_deref(),
        &relation_groups,
    )?;
    let ring_switch = ring_switch_finalize::<F, E, B, C>(
        &consumer_ctx,
        &instance,
        &relation_range_image_plan,
        grinding,
        fold_level,
        &next_witness,
        lp,
        &evaluation_trace_claim_coefficients,
        &relation_groups,
        fold_shape.draws_tau0_point(lp.payload_mode),
    )?;
    let mut rs = ring_switch.output;
    let opening_semantics = ring_switch.opening_semantics;

    let relation_rhs_layout = relation_range_image_plan
        .relation_witness_geometry()
        .rhs_layout();
    let relation_claim = relation_claim_from_compressed_rhs_extension::<F, E>(
        relation_rhs_layout,
        &rs.tau1,
        rs.alpha,
        instance.rhs(),
    )?;
    let (norm_check, response_norm, compression_batching) = match projected {
        None => {
            let Stage1ProveOutput {
                point,
                range_image_evaluation,
                physical_l2,
            } = prove_stage1::<F, E, _, C>(
                &consumer_ctx,
                grinding,
                fold_level,
                &mut rs,
                lp,
                &relation_range_image_plan,
                &fold_shape,
            )?;
            let response_norm =
                prepare_response_norm::<F, E, C>(grinding, fold_level, &point, physical_l2)?;
            let compression_batching =
                prepare_compression_binary::<F, E, _, C>(grinding, fold_level, &rs)?;
            let batching =
                grinding.grinded_ext_challenge::<E>(akita_params::GrindingSite::Stage2Batch {
                    level: fold_level,
                })?;
            (
                NormCheckProof::DigitRange {
                    point,
                    range_image_evaluation,
                    batching,
                },
                response_norm,
                compression_batching,
            )
        }
        #[cfg(feature = "projected-l2")]
        Some(front) => {
            let compression_batching =
                prepare_compression_binary::<F, E, _, C>(grinding, fold_level, &rs)?;
            (
                NormCheckProof::ProjectedL2(front.terms::<C>(
                    grinding,
                    fold_level,
                    projected_shape(&fold_shape)?,
                )?),
                None,
                compression_batching,
            )
        }
    };
    let compression_binary = compression_batching
        .map(|batching| {
            Ok::<_, AkitaError>(CompressionBinaryTerm {
                point: norm_check.compression_point(rs.tau0.as_deref())?,
                batching,
            })
        })
        .transpose()?;
    let (opening, opening_claim) = prepare_relation_sumcheck::<F, E, _>(
        lp,
        &opening_batch,
        opening_semantics,
        &relation_groups,
        &evaluation_trace_claim_coefficients,
        evaluation_trace_claim,
        evaluation_trace_basis,
        &relation_range_image_plan,
        &rs,
    )?;
    let relation_address_geometry = relation_range_image_plan.relation_address_geometry();
    let tau1 = rs.tau1.clone();
    let alpha = rs.alpha;
    let relation_coefficients = match relation_groups
        .first()
        .ok_or_else(|| AkitaError::Internal("stage 2 relation has no opening group".into()))?
        .kind()
    {
        OpeningFamily::SubringCoefficientPacking(_) => evaluation_trace_claim_coefficients.clone(),
        OpeningFamily::EvaluationTrace(_) => row_coefficients
            .clone()
            .unwrap_or_else(|| instance.gamma().iter().copied().map(E::lift_base).collect()),
    };
    let Stage2ProveOutput {
        challenges: sumcheck_challenges,
        witness_evaluation: w_eval,
    } = prove_stage2::<F, E, _, C>(
        &consumer_ctx,
        fold_level,
        grinding,
        rs.relation_handle,
        RelationSumcheckTerms {
            norm_check: norm_check.stage2(&fold_shape)?,
            relation: crate::backend::RelationWeightRequest {
                relation: &instance,
                parameters: lp,
                alpha,
                tau1: &tau1,
                claim_coefficients: &relation_coefficients,
                opening_source_len: next_opening_source_len,
                opening_ring_dimension: next_opening_ring_dim,
                relation_plan: &relation_range_image_plan,
                groups: &relation_groups,
            },
            relation_claim,
            opening,
            opening_claim,
            response_norm,
            compression_binary,
        },
        setup_batch
            .filter(|_| next_params.setup_contribution_mode() == SetupContributionMode::Direct),
    )?;
    let stage3_sumcheck_proof = prove_stage3::<F, E, _, C>(
        consumer,
        session,
        level,
        next_params.setup_contribution_mode(),
        expanded,
        prefix_slots,
        lp,
        next_params.recursive().map(|next| &next.params),
        &instance,
        &tau1,
        alpha,
        &sumcheck_challenges,
        relation_address_geometry,
        grinding,
        setup_batch,
    )?;
    let setup_prefix_opening =
        stage3_sumcheck_proof.map(|stage3| (stage3.setup_prefix_point, stage3.setup_prefix_eval));

    crate::backend::OpaqueWitnessCommitKernel::advance_witness_level(consumer, &mut next_witness)?;

    Ok(ProveLevelOutput {
        next_state: SuffixProverState {
            witness_handle: next_witness,
            commitment_material: commitment_material_handle,
            public: super::FoldPublicState {
                level: level + 1,
                binding: next_commitment_binding,
                sumcheck_challenges,
                opening: w_eval,
                setup_prefix_opening,
                inner_image_shift: successor_inner_image_shift,
            },
        },
    })
}

pub(in crate::protocol::prove) mod sumcheck;
use sumcheck::{prove_stage1, prove_stage2, prove_stage3};
