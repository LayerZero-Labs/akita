//! Verifier for the Akita stage-2 fused sumcheck.

use crate::claims::{ClaimReplay, SumcheckFormat, SumcheckInstance};
use crate::coefficient_packing_relation::{
    CoefficientPackingVerifierBatchSemantics, CoefficientPackingVerifierGroupSemantics,
    CoefficientPackingWeights,
};
use crate::fold::FoldSetup;
use crate::relation::evaluation::SetupScanTerm;
use crate::relation::evaluation_trace::PreparedEvaluationTrace;
use crate::relation::{RelationMatrixEvaluator, Stage2RelationWeights};
use crate::setup_contribution::evaluate_scans;
use crate::stages::ring_switch::{PreparedStage2Compression, RingSwitchVerifyOutput};
use akita_error::AkitaError;
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::AkitaVerifierSetup;
#[cfg(feature = "projected-l2")]
use akita_types::ProjectedL2Terms;
use akita_types::{
    AkitaExpandedSetup, CompressionRelationWeights, FpExtEncoding, NegativeBinarySupport,
    NormCheckTerms, OpeningFamily, ReducedCompressionRelationWeights, RelationSumcheckWeights,
    ResponseNormTerm, SegmentShiftScales,
};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};

pub(crate) struct EvaluationTraceStage2<E: Field, V = E> {
    pub(crate) trace: PreparedEvaluationTrace<E>,
    pub(crate) row_weight: E,
    pub(crate) opening_claim: V,
}

pub(crate) struct PackingStage2<'a, E: Field, V = E> {
    groups: &'a [CoefficientPackingVerifierGroupSemantics<E>],
    opening_claim: V,
}

pub(crate) struct Stage2OpeningSemantics<'a, E: Field, V = E>(
    OpeningFamily<EvaluationTraceStage2<E, V>, PackingStage2<'a, E, V>>,
);

impl<'a, E: Field, V: Clone> PackingStage2<'a, E, V> {
    pub(crate) fn new<F, G>(
        batch: &'a CoefficientPackingVerifierBatchSemantics<E>,
        scalar_openings: &[(usize, V)],
    ) -> Result<Self, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + ChallengeCodec,
        G: ClaimReplay<F, E, Claim = V>,
    {
        let groups = batch.groups();
        if groups.is_empty() || scalar_openings.len() != groups.len() {
            return Err(AkitaError::InvalidProof);
        }
        let mut opening_claim = G::constant(E::zero());
        for semantics in groups {
            let authenticated_opening = scalar_openings
                .iter()
                .find_map(|(group, opening)| (*group == semantics.group_index()).then_some(opening))
                .ok_or(AkitaError::InvalidProof)?;
            opening_claim = G::add(
                &opening_claim,
                &G::scale(authenticated_opening, semantics.scalar_claim_weight()),
            );
        }
        Ok(Self {
            groups,
            opening_claim,
        })
    }
}

impl<E: Field, V> PackingStage2<'_, E, V> {
    fn weight_at_point(&self, point: &[E]) -> Result<CoefficientPackingWeights<E>, AkitaError> {
        let evaluate_group = |semantics: &CoefficientPackingVerifierGroupSemantics<E>| {
            let (relation, structured) = cfg_join!(
                || {
                    let _span =
                        tracing::info_span!("coefficient_packing_relation_weight").entered();
                    semantics
                        .compact_factors()
                        .evaluate_relation_at_point(point)
                },
                || {
                    let _span =
                        tracing::info_span!("coefficient_packing_structured_weight").entered();
                    semantics.compact_factors().evaluate_stage2_at_point(point)
                }
            );
            Ok::<_, AkitaError>(relation? + structured?)
        };
        if let [semantics] = self.groups {
            return evaluate_group(semantics);
        }
        #[cfg(feature = "parallel")]
        {
            self.groups
                .par_iter()
                .map(evaluate_group)
                .try_reduce(CoefficientPackingWeights::default, |left, right| {
                    Ok(left + right)
                })
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.groups
                .iter()
                .try_fold(CoefficientPackingWeights::default(), |sum, semantics| {
                    Ok(sum + evaluate_group(semantics)?)
                })
        }
    }
}

impl<'a, E: Field, V: Clone> Stage2OpeningSemantics<'a, E, V> {
    pub(crate) fn evaluation_trace(
        trace: PreparedEvaluationTrace<E>,
        row_weight: E,
        opening_claim: V,
    ) -> Self {
        Self(OpeningFamily::EvaluationTrace(EvaluationTraceStage2 {
            trace,
            row_weight,
            opening_claim,
        }))
    }

    pub(crate) fn packing<F, G>(
        batch: &'a CoefficientPackingVerifierBatchSemantics<E>,
        scalar_openings: &[(usize, V)],
    ) -> Result<Self, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + ChallengeCodec,
        G: ClaimReplay<F, E, Claim = V>,
    {
        Ok(Self(OpeningFamily::SubringCoefficientPacking(
            PackingStage2::new::<F, G>(batch, scalar_openings)?,
        )))
    }
}

impl<E: Field, V> Stage2OpeningSemantics<'_, E, V> {
    pub(crate) fn opening_claim(&self) -> &V {
        match &self.0 {
            OpeningFamily::EvaluationTrace(trace) => &trace.opening_claim,
            OpeningFamily::SubringCoefficientPacking(packing) => &packing.opening_claim,
        }
    }
}

/// What a fold's norm-check terms read: Stage 1's final point, range image
/// and batching coefficient `γ` on a digit-range level, the square-set and
/// part-image terms on a projected-L2 level.
pub(crate) enum NormCheckReplay<E: Field, V = E> {
    DigitRange {
        point: Vec<E>,
        range_image_evaluation: V,
        batching: E,
    },
    #[cfg(feature = "projected-l2")]
    ProjectedL2(ProjectedL2Terms<E>),
}

impl<E: Field, V> NormCheckReplay<E, V> {
    /// `−T_g·μ_g` of each segment a projected-L2 level shifts.
    pub(crate) fn shift_scales(&self) -> SegmentShiftScales<E> {
        match self {
            Self::DigitRange { .. } => SegmentShiftScales::default(),
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2(terms) => *terms.shift_scales(),
        }
    }
}

impl<E: Field, V: Clone> NormCheckReplay<E, V> {
    /// The level's norm-check terms of Stage 2.
    pub(crate) fn terms(&self) -> NormCheckTerms<'_, E, V> {
        match self {
            Self::DigitRange {
                point,
                range_image_evaluation,
                batching,
            } => NormCheckTerms::DigitRange {
                point,
                range_image_evaluation: range_image_evaluation.clone(),
                batching: *batching,
            },
            #[cfg(feature = "projected-l2")]
            Self::ProjectedL2(terms) => terms.norm_check(),
        }
    }
}

/// The verifier's Stage 2 terms: the terms of the prover's
/// `RelationSumcheckTerms`, each with the source the verifier evaluates its
/// weights from.
///
/// The output claim is evaluated in the accumulator form
/// `ω₀(r) + ω₁(r)·w + ω₂(r)·w(w+1)` ([`RelationSumcheckWeights`]):
/// [`Self::weights_at`] evaluates each term at the Stage 2 point `r`, and
/// [`RelationSumcheckTermWeights::accumulate`] sums the terms.
pub(crate) struct RelationSumcheckTerms<'a, F: Field, E: Field, V = E> {
    pub(crate) norm_check: NormCheckTerms<'a, E, V>,
    pub(crate) relation: RelationTerm<'a, F, E>,
    pub(crate) opening: Stage2OpeningSemantics<'a, E, V>,
    pub(crate) response_norm: Option<ResponseNormTerm<E>>,
    pub(crate) compression: Option<CompressionTerms<'a, E>>,
    /// `−T_g·μ_g` of each segment a projected-L2 level shifts
    /// ([`akita_types::ProjectedL2Terms::shift_scales`]).
    pub(crate) shift_scales: SegmentShiftScales<E>,
}

/// The ring relation's Stage 2 term, compressed RHS included: its claim and
/// the prepared relation rows the verifier evaluates its weight from.
pub(crate) struct RelationTerm<'a, F: Field, E: Field> {
    pub(crate) claim: E,
    pub(crate) weights: &'a RelationMatrixEvaluator<E>,
    pub(crate) alpha: E,
    /// The base field the rows' setup is over.
    pub(crate) field: std::marker::PhantomData<F>,
}

/// Where the relation term's weight at the Stage 2 point comes from.
pub(crate) enum RelationWeightSource<E> {
    /// Evaluate the relation rows here. A fold that runs Stage 3 passes the
    /// setup claim its Stage 3 reduced the setup contribution to.
    Matrix { setup_claim: Option<E> },
    /// The weight an offloaded or deferred setup contribution resolved.
    Resolved(E),
}

/// The compressed payload's Stage 2 terms: the relation rows of the
/// compression digits, a linear weight, and the check that every compression
/// digit lies in `{-1, 0}`, `Q(x) = ρ·1_I(x)·eq(r₁, x)` with input claim zero.
/// A prover backend compiles the compression rows with the relation term; the
/// verifier evaluates them here, from the weights the ring switch prepared.
pub(crate) struct CompressionTerms<'a, E: Field> {
    pub(crate) relation: CompressionRelation<'a, E>,
    pub(crate) support: &'a NegativeBinarySupport,
    /// Equality point `r₁` of the binary check: Stage 1's final point on a
    /// digit-range level, `τ_C` on a projected-L2 level.
    pub(crate) point: Vec<E>,
    /// Batching coefficient `ρ` of the binary check.
    pub(crate) binary_batching: E,
    /// Whether the committed digits `y'` stand for `y = −y' − 1`: a
    /// projected-L2 level's flip bit `f = 1`.
    pub(crate) flipped: bool,
}

impl<'a, E: Field> CompressionTerms<'a, E> {
    /// The terms of a compressed level, at the binary check's equality point
    /// `point`, with `ρ` drawn at the level's `CompressionBinary` site; `None`
    /// on a raw level, which draws nothing.
    pub(crate) fn draw<F, G>(
        rs: &'a RingSwitchVerifyOutput<E>,
        point: Option<&[E]>,
        grinding: &mut G,
        level: u32,
    ) -> Result<Option<Self>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + ChallengeCodec,
        G: ClaimReplay<F, E>,
    {
        let (relation, support) = match &rs.compression {
            PreparedStage2Compression::Raw => return Ok(None),
            PreparedStage2Compression::QuotientLift { weights, support } => {
                (CompressionRelation::QuotientLift(weights), support)
            }
            PreparedStage2Compression::ReducedEvaluation { weights, support } => {
                (CompressionRelation::ReducedEvaluation(weights), support)
            }
        };
        let point = point.ok_or_else(|| {
            AkitaError::Internal("a compressed level has no binary-check point".into())
        })?;
        Ok(Some(Self {
            relation,
            support,
            point: point.to_vec(),
            binary_batching: grinding.grinded_ext_challenge::<E>(
                akita_params::GrindingSite::CompressionBinary { level },
            )?,
            flipped: false,
        }))
    }
}

/// The prepared relation rows of the compression digits, by relation mode.
#[derive(Clone, Copy)]
pub(crate) enum CompressionRelation<'a, E: Field> {
    QuotientLift(&'a CompressionRelationWeights<E>),
    ReducedEvaluation(&'a ReducedCompressionRelationWeights<E>),
}

impl<E: Field> CompressionTerms<'_, E> {
    /// The terms' weights at the Stage 2 point `point`.
    pub(crate) fn weights_at<F>(
        &self,
        setup: &AkitaExpandedSetup<F>,
        point: &[E],
    ) -> Result<CompressionWeights<E>, AkitaError>
    where
        F: Field,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        let (relation, flipped_digits) = match (&self.relation, self.flipped) {
            (CompressionRelation::QuotientLift(weights), flipped) => {
                let relation = weights.evaluate_at_point(point)?;
                let digits = if flipped {
                    Some(relation - weights.evaluate_quotients_at_point(point)?)
                } else {
                    None
                };
                (relation, digits)
            }
            // The reduced compression rows have no quotient digits, so all
            // of their weight lies on the compression digits.
            (CompressionRelation::ReducedEvaluation(weights), flipped) => {
                let relation = weights.evaluate_at_point(setup, point)?;
                (relation, flipped.then_some(relation))
            }
        };
        let binary = self
            .support
            .evaluate_restricted_equality_at_point(&self.point, point)?;
        Ok(CompressionWeights {
            relation,
            binary: self.binary_batching * binary,
            flipped_digits,
        })
    }
}

/// Each Stage 2 term's weights at the Stage 2 point, before
/// [`Self::accumulate`] sums them into `ω₀`, `ω₁` and `ω₂`.
///
/// A projected-L2 level that shifts a segment `g` by `T_g` adds
/// `−T_g·μ_g·ω_g^rec(r)` to `ω₀`, where `ω_g^rec(r)` is the Stage 2 weights'
/// share on the cells of `g` that read them recomposed and `μ_g` inverts the
/// sum of the segment's plane weights: on `ẑ` the `A` and consistency rows,
/// on `ê` the consistency rows and the opening, on `t̂` the inner rows. Under
/// coefficient packing the consistency rows are the packing consistency term
/// on `ẑ` and the packed E events on `ê`. Its compression flip bit `f`
/// rescales the compression digits' weight `ω_C(r)` by `(1 − 2f)` in `ω₁` and
/// adds `−f·ω_C(r)` to `ω₀` ([`CompressionWeights`])
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
pub(crate) struct RelationSumcheckTermWeights<E> {
    pub(crate) norm_check: RelationSumcheckWeights<E>,
    /// The ring relation's linear weight.
    pub(crate) relation: E,
    /// The opening's linear weight, by coefficient packing or evaluation trace.
    pub(crate) opening: E,
    pub(crate) response_norm: Option<RelationSumcheckWeights<E>>,
    pub(crate) compression: Option<CompressionWeights<E>>,
    /// `Σ_g −T_g·μ_g·ω_g^rec(r)`, zero on a level that shifts no segment.
    pub(crate) shifts: E,
}

/// The compressed payload's weights at the Stage 2 point.
#[derive(Clone, Copy)]
pub(crate) struct CompressionWeights<E> {
    /// The compression rows' linear weight on their digits and their
    /// quotient digits.
    pub(crate) relation: E,
    /// `ρ·ẽq_I(r₁, r)`, the binary check's quadratic weight.
    pub(crate) binary: E,
    /// Under flip bit `f = 1`, `ω_C(r)`, the share of [`Self::relation`] on
    /// the compression digits, which stand for `−y' − 1`.
    pub(crate) flipped_digits: Option<E>,
}

impl<E: Field> CompressionWeights<E> {
    /// `ω₁ = relation − 2f·ω_C`, the digits' weight `(1 − 2f)·ω_C` beside the
    /// quotient digits', and `ω₀ = −f·ω_C`.
    pub(crate) fn accumulate(self) -> RelationSumcheckWeights<E> {
        let (public, linear) = match self.flipped_digits {
            None => (E::zero(), self.relation),
            Some(digits) => (-digits, self.relation - digits - digits),
        };
        RelationSumcheckWeights {
            public,
            linear,
            quadratic: self.binary,
        }
    }
}

impl<E: Field> RelationSumcheckTermWeights<E> {
    /// The terms' weights summed into the three accumulators.
    pub(crate) fn accumulate(&self) -> RelationSumcheckWeights<E> {
        let mut weights =
            self.norm_check + RelationSumcheckWeights::linear(self.relation + self.opening);
        if let Some(response_norm) = self.response_norm {
            weights += response_norm;
        }
        if let Some(compression) = self.compression {
            weights += compression.accumulate();
        }
        weights.public += self.shifts;
        weights
    }
}

impl<F, E, V> RelationSumcheckTerms<'_, F, E, V>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + Ring + MulBaseUnreduced<F>,
{
    /// The Stage 2 input claim in the claim algebra of `G`. The compression
    /// binary check claims zero.
    pub(crate) fn input_claim<G>(&self) -> V
    where
        E: ChallengeCodec,
        G: ClaimReplay<F, E, Claim = V>,
    {
        let claim = G::add(
            &G::add(
                &self.norm_check.claim_with(G::scale, G::constant),
                &G::constant(self.relation.claim),
            ),
            self.opening.opening_claim(),
        );
        match &self.response_norm {
            Some(term) => G::add(&claim, &G::constant(term.claim())),
            None => claim,
        }
    }
}

impl<F, E, V: Sync> RelationSumcheckTerms<'_, F, E, V>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + Ring + MulBaseUnreduced<F>,
{
    /// Each term's weights at the Stage 2 point `point`.
    #[tracing::instrument(skip_all, name = "stage2_expected_output_claim")]
    pub(crate) fn weights_at(
        &self,
        setup: &AkitaExpandedSetup<F>,
        relation_weight: RelationWeightSource<E>,
        point: &[E],
    ) -> Result<(RelationSumcheckTermWeights<E>, Option<SetupScanTerm<E>>), AkitaError> {
        let relation_is_reduced =
            Stage2RelationWeights::<F, E>::is_reduced_evaluation(self.relation.weights);
        let scales = &self.shift_scales;
        // The relation weight and, on a shifted level, its segments' public
        // weight.
        // A level without a Stage 3 setup claim leaves its setup scan to the
        // returned term, which the verifier evaluates with the other recorded
        // levels' scans in one pass over the setup.
        let evaluate_relation_weight = || match (relation_weight, scales.is_none()) {
            (RelationWeightSource::Resolved(weight), true) => Ok((weight, E::zero(), None)),
            (RelationWeightSource::Matrix { setup_claim: None }, _) => {
                // `cfg_join!` may execute this closure on a Rayon worker which
                // does not inherit the caller's `stage2_verifier` span. Carry
                // the authenticated relation mode on this worker-local owner
                // so phase diagnostics cannot silently lose coefficient-packing
                // folds.
                let _span =
                    tracing::info_span!("stage2_relation_weight", reduced = relation_is_reduced)
                        .entered();
                let parts = self
                    .relation
                    .weights
                    .eval_flat_at_point_with_setup_term::<F>(point, self.relation.alpha, scales)?;
                Ok((parts.weight, parts.shifts, Some(parts.setup)))
            }
            (
                RelationWeightSource::Matrix {
                    setup_claim: Some(setup_claim),
                },
                true,
            ) => {
                let _span =
                    tracing::info_span!("stage2_relation_weight", reduced = relation_is_reduced)
                        .entered();
                let weight = self
                    .relation
                    .weights
                    .eval_flat_at_point_with_deferred_setup::<F>(
                        point,
                        self.relation.alpha,
                        setup_claim,
                    )?;
                Ok((weight, E::zero(), None))
            }
            // A Stage 3 claim, an offloaded or a deferred setup contribution
            // speaks of the whole setup term, from which a shifted level's
            // segment shares are not separated.
            (
                RelationWeightSource::Matrix {
                    setup_claim: Some(_),
                },
                false,
            )
            | (RelationWeightSource::Resolved(_), false) => Err(AkitaError::UnsupportedSchedule(
                "a shifted projected L2 segment with a reduced setup contribution".into(),
            )),
        };
        // `cfg_join!` may run either closure below on a Rayon worker, which
        // does not inherit the caller's span.
        let parent = tracing::Span::current();
        let evaluate_relation_and_opening = || match &self.opening.0 {
            OpeningFamily::EvaluationTrace(trace) => {
                let (relation, shifts, setup_term) = evaluate_relation_weight()?;
                let _span = tracing::info_span!(parent: &parent, "stage2_trace_oracle").entered();
                let opening = trace.row_weight * trace.trace.evaluate_at_point(point)?;
                // The evaluation-trace opening reads `ê` recomposed.
                let opening_shift = scales.opening.map_or(E::zero(), |scale| scale * opening);
                Ok(((relation, shifts + opening_shift, setup_term), opening))
            }
            OpeningFamily::SubringCoefficientPacking(packing) => {
                let (relation, opening) =
                    cfg_join!(evaluate_relation_weight, || packing.weight_at_point(point));
                let ((relation, shifts, setup_term), opening) = (relation?, opening?);
                // The packed E events and the scalar opening read `ê`
                // recomposed, and the packing consistency term reads `ẑ`.
                let segment_shift =
                    |scale: Option<E>, share: E| scale.map_or(E::zero(), |scale| scale * share);
                let shifts = shifts
                    + segment_shift(scales.opening, opening.opening)
                    + segment_shift(scales.response, opening.response);
                Ok(((relation, shifts, setup_term), opening.total()))
            }
        };
        // A projected-L2 level's norm-check weights evaluate its parts'
        // transposes, which read only `point`, so a pool task evaluates them
        // beside the relation weight. Errors keep their order.
        let evaluate_norm_check = || {
            let _span = tracing::info_span!(parent: &parent, "stage2_virtual_oracle").entered();
            self.norm_check.weights_at(point)
        };
        let (relation_and_opening, norm_check) =
            cfg_join!(evaluate_relation_and_opening, evaluate_norm_check);
        let ((relation, shifts, setup_term), opening) = relation_and_opening?;
        let compression = self
            .compression
            .as_ref()
            .map(|compression| {
                let _span = tracing::info_span!(
                    "stage2_compression_oracle",
                    reduced = matches!(
                        compression.relation,
                        CompressionRelation::ReducedEvaluation(_)
                    )
                )
                .entered();
                compression.weights_at(setup, point)
            })
            .transpose()?;
        let response_norm = self
            .response_norm
            .as_ref()
            .map(|response_norm| response_norm.weights_at(point))
            .transpose()?;
        let norm_check = norm_check?;
        Ok((
            RelationSumcheckTermWeights {
                norm_check,
                relation,
                opening,
                response_norm,
                compression,
                shifts,
            },
            setup_term,
        ))
    }
}

/// A level's Stage 2 output check without its setup contribution, which
/// the verifier evaluates after the last level.
///
/// The relation weight enters `ω₁` and the shifts `ω₀`, so the setup scan's
/// sums `S` complete the expected claim to
/// `expected + w·c·S + s_Z·c·S_A` ([`SetupScanTerm::weight_and_shift`]):
/// the claim the level would have checked with the setup scanned in place.
struct PendingSetupCheck<E: Field> {
    output_claim: E,
    expected: E,
    witness_value: E,
    setup: SetupScanTerm<E>,
}

/// The Stage 2 output checks whose setup contributions the verifier
/// evaluates together, in one pass over the setup, once every level has
/// replayed.
///
/// Each check is the equation its level would have checked, so the verifier
/// accepts and rejects the same proofs; it rejects a proof with a failed
/// check after replaying the transcript to the end.
pub(crate) struct PendingSetupChecks<E: Field> {
    checks: Vec<PendingSetupCheck<E>>,
}

impl<E: Field> PendingSetupChecks<E> {
    pub(crate) const fn new() -> Self {
        Self { checks: Vec::new() }
    }

    /// Evaluate every pending check's setup scan in one pass over `setup`
    /// and check each level's output claim, in level order.
    ///
    /// # Errors
    ///
    /// The scans' errors, and [`AkitaError::InvalidProof`] for the first
    /// level whose output claim fails.
    pub(crate) fn check_all<F>(self, setup: &AkitaExpandedSetup<F>) -> Result<(), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        if self.checks.is_empty() {
            return Ok(());
        }
        let sums = {
            let _span =
                tracing::info_span!("setup_scan_batch", levels = self.checks.len()).entered();
            evaluate_scans(
                &self
                    .checks
                    .iter()
                    .map(|check| (&check.setup.scan, check.setup.split))
                    .collect::<Vec<_>>(),
                setup,
            )?
        };
        if sums.len() != self.checks.len() {
            return Err(AkitaError::Internal("a scan batch lost its scan".into()));
        }
        for (check, sums) in self.checks.iter().zip(sums) {
            let (weight, shift) = check.setup.weight_and_shift(sums);
            if check.output_claim != check.expected + check.witness_value * weight + shift {
                return Err(AkitaError::InvalidProof);
            }
        }
        Ok(())
    }
}

/// Stage 2 sumcheck rounds and the prover's witness evaluation, before the
/// output claim is checked.
pub(crate) struct Stage2RoundReplay<E: Field, V = E> {
    pub(crate) output_claim: V,
    pub(crate) challenges: Vec<E>,
    pub(crate) witness_eval: V,
}

/// Checked Stage 2 output: the fold's next opening point and claim.
pub(crate) struct Stage2Output<E: Field, V = E> {
    pub(crate) point: Vec<E>,
    pub(crate) witness_eval: V,
}

/// Replay the Stage 2 rounds from the terms' input claim.
#[tracing::instrument(skip_all, name = "stage2_rounds", fields(level = level))]
pub(crate) fn replay_stage2<F, E, G: ClaimReplay<F, E>>(
    grinding: &mut G,
    level: u32,
    terms: &RelationSumcheckTerms<'_, F, E, G::Claim>,
    shape: akita_sumcheck::SumcheckShape,
) -> Result<Stage2RoundReplay<E, G::Claim>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + Ring + MulBaseUnreduced<F> + ChallengeCodec,
{
    let (challenges, output_claim) = grinding.single_sumcheck(
        akita_params::SumcheckProtocol::Stage2,
        level,
        0,
        SumcheckInstance {
            invocation: 0,
            rounds: shape.num_rounds(),
            degree: shape.degree_bound(),
            format: SumcheckFormat::Compressed,
        },
        terms.input_claim::<G>(),
    )?;
    let witness_eval = grinding.witness_eval(level)?;
    Ok(Stage2RoundReplay {
        output_claim,
        challenges,
        witness_eval,
    })
}

/// Resolve this fold's setup contribution and check the Stage 2 output claim.
pub(crate) fn validate_stage2_replay<F, E, G: ClaimReplay<F, E>>(
    setup: &AkitaVerifierSetup<F>,
    rs: &RingSwitchVerifyOutput<E>,
    setup_claim: Option<E>,
    terms: &RelationSumcheckTerms<'_, F, E, G::Claim>,
    replay: Stage2RoundReplay<E, G::Claim>,
    fold_setup: FoldSetup<'_, '_, E>,
    setup_checks: &mut PendingSetupChecks<E>,
) -> Result<Stage2Output<E, G::Claim>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: FpExtEncoding<F>
        + ExtField<F>
        + Ring
        + AkitaSerialize
        + MulBaseUnreduced<F>
        + ChallengeCodec,
{
    let relation_weight = match fold_setup {
        FoldSetup::Ordinary => RelationWeightSource::Matrix { setup_claim },
        FoldSetup::Offloaded(outer) => RelationWeightSource::Resolved(outer.relation_weight),
        FoldSetup::Deferred(accumulator) => RelationWeightSource::Resolved(
            rs.relation_matrix_evaluator
                .eval_flat_at_point_with_external_setup::<F>(
                    &replay.challenges,
                    rs.alpha,
                    |query| accumulator.resolve(query),
                )?,
        ),
    };

    let [witness_value, output_claim] = <[E; 2]>::try_from(G::clear_values(&[
        replay.witness_eval.clone(),
        replay.output_claim,
    ])?)
    .map_err(|_| AkitaError::InvalidProof)?;
    let (weights, setup_term) =
        terms.weights_at(setup.expanded(), relation_weight, &replay.challenges)?;
    let expected = weights.accumulate().output_claim(witness_value);
    match setup_term {
        Some(setup) => setup_checks.checks.push(PendingSetupCheck {
            output_claim,
            expected,
            witness_value,
            setup,
        }),
        None if output_claim != expected => return Err(AkitaError::InvalidProof),
        None => {}
    }
    Ok(Stage2Output {
        point: replay.challenges,
        witness_eval: replay.witness_eval,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coefficient_packing_relation::prepare_coefficient_packing_verifier_batch_semantics;
    use crate::coefficient_packing_relation::tests::materialize_stage2;
    use akita_challenges::{Challenges, FoldChallengeDistribution, SparseChallenge};
    use akita_params::{
        BasisMode, CommitmentPayloadMode, OpenCommitMatrixParams, OpeningClaimsLayout,
        OpeningMethod, RelationAddressGeometry, RelationWitnessGeometry, SisModulusProfileId,
        SubringCoefficientPackingGeometry, WitnessLayout,
    };
    use akita_types::{
        prepare_coefficient_packing_batch_semantics, relation_rhs_coeff_len,
        CoefficientPackingBatchSemanticInputs, PreparedSubringCoefficientPackingPoint,
        RelationRangeImagePlan, RingRelationGroupOpening, RingRelationInstance, RingVec,
    };
    use jolt_field::Zero;
    use jolt_field::{Ext2, Prime64Offset59};

    type F = Prime64Offset59;
    type E = Ext2<F>;
    type Clear<'a> = akita_types::VerifierGrinding<'a, 'a>;

    #[test]
    fn packing_batch_drives_stage2_claim_and_compact_weight_once() {
        let s = 64;
        let d_a = 256;
        let d_d = 128;
        let challenge_config = FoldChallengeDistribution::production_for_ring_dim(s).unwrap();
        let mut params = akita_params::CommittedGroupParams::params_only(
            SisModulusProfileId::Q64Offset59,
            d_a,
            2,
            2,
            2,
            2,
            challenge_config,
        )
        .with_decomp(4, 6, 2, 2, 2)
        .unwrap();
        params.payload_mode = CommitmentPayloadMode::Raw;
        params.own_group_mut().opening.opening_method = OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: s,
        };
        let opening = params.open().matrix;
        params.open_matrix = OpenCommitMatrixParams::new_unchecked(
            opening.security_policy(),
            opening.sis_table_key().unwrap().table_digest,
            opening.sis_modulus_profile(),
            opening.output_rank(),
            opening.input_width(),
            opening.sis_table_key().unwrap().coeff_linf_bound,
            d_d,
        );
        let opening_batch = OpeningClaimsLayout::new(11, 2).unwrap();
        let relation_geometry =
            RelationWitnessGeometry::for_level(&params, &opening_batch, 2).unwrap();
        let witness_layout = WitnessLayout::new(
            &params,
            &opening_batch,
            &relation_geometry,
            1,
            akita_params::RelationQuotientPlan::for_field_bits(&params, F::MODULUS_BITS)
                .expect("relation quotient plan"),
        )
        .unwrap();
        let relation_address_geometry = RelationAddressGeometry::for_relation(
            &relation_geometry,
            d_d,
            witness_layout.live_coeff_len(),
        )
        .unwrap();
        let relation_plan = RelationRangeImagePlan::new(
            relation_geometry.clone(),
            relation_address_geometry,
            witness_layout,
            &opening_batch,
        )
        .unwrap();
        let geometry = SubringCoefficientPackingGeometry::try_new(2, d_a, s).unwrap();
        let prepared_point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            6,
            4,
            11,
            &(0..11)
                .map(|index| E::from_u64(2 + index as u64))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let challenges = Challenges::from_sparse(
            (0..2 * prepared_point.num_live_blocks())
                .map(|challenge| SparseChallenge {
                    positions: (0..challenge_config.weight())
                        .map(|term| ((term + challenge) % s) as u32)
                        .collect(),
                    coeffs: (0..challenge_config.signed_sparse().unwrap().count_pm1)
                        .map(|term| if term.is_multiple_of(2) { 1 } else { -1 })
                        .chain((0..challenge_config.signed_sparse().unwrap().count_pm2).map(|_| 2))
                        .collect(),
                })
                .collect(),
            prepared_point.num_live_blocks(),
            2,
        )
        .unwrap();
        let relation = RingRelationInstance::new(
            vec![RingRelationGroupOpening::coefficient_packing(
                akita_types::CoefficientPackingChallenges::new(geometry, challenges).unwrap(),
            )],
            2,
            opening_batch.clone(),
            vec![F::from_u64(3), F::from_u64(5)],
            RingVec::from_coeffs_with_ring_dim(
                [F::from_u64(3), F::from_u64(5)]
                    .into_iter()
                    .flat_map(|coefficient| {
                        let mut ring = vec![F::zero(); d_a];
                        ring[0] = coefficient;
                        ring
                    })
                    .collect(),
                d_a,
            )
            .unwrap(),
            RingVec::from_coeffs(vec![
                F::zero();
                relation_rhs_coeff_len(relation_geometry.rhs_layout())
                    .unwrap()
            ]),
            params.role_dims(),
        )
        .unwrap();
        let alpha = E::from_u64(17);
        let claim_coefficients = vec![E::from_u64(7), E::from_u64(11)];
        let tau1 = (0..relation_plan.relation_row_index_num_vars().unwrap())
            .map(|index| E::from_u64(13 + index as u64))
            .collect::<Vec<_>>();
        let batch = prepare_coefficient_packing_verifier_batch_semantics(
            CoefficientPackingBatchSemanticInputs {
                level_params: &params,
                opening_batch: &opening_batch,
                relation_plan: &relation_plan,
                relation: &relation,
                prepared_points: &[(0, &prepared_point)],
                alpha,
                tau1: &tau1,
                claim_coefficients: &claim_coefficients,
            },
        )
        .unwrap();
        let expanded_oracle =
            prepare_coefficient_packing_batch_semantics(CoefficientPackingBatchSemanticInputs {
                level_params: &params,
                opening_batch: &opening_batch,
                relation_plan: &relation_plan,
                relation: &relation,
                prepared_points: &[(0, &prepared_point)],
                alpha,
                tau1: &tau1,
                claim_coefficients: &claim_coefficients,
            })
            .unwrap();
        let domain = relation_address_geometry.digit_witness_domain();
        let scalar_opening = E::from_u64(19);
        let opening_semantics =
            Stage2OpeningSemantics::packing::<F, Clear<'_>>(&batch, &[(0, scalar_opening)])
                .unwrap();
        assert_eq!(
            *opening_semantics.opening_claim(),
            batch.groups()[0].scalar_claim_weight() * scalar_opening
        );
        let point = (0..domain.num_vars())
            .map(|index| E::from_u64(29 + index as u64))
            .collect::<Vec<_>>();
        let OpeningFamily::SubringCoefficientPacking(packing) = &opening_semantics.0 else {
            panic!("expected packing semantics");
        };
        assert_eq!(
            packing.weight_at_point(&point).unwrap().total(),
            batch.groups()[0]
                .compact_factors()
                .evaluate_relation_at_point(&point)
                .unwrap()
                .total()
                + akita_algebra::poly::multilinear_eval(
                    &materialize_stage2(
                        &expanded_oracle.groups()[0],
                        expanded_oracle.groups()[0]
                            .physical_field_len()
                            .next_power_of_two(),
                    ),
                    &point,
                )
                .unwrap()
        );

        assert!(Stage2OpeningSemantics::packing::<F, Clear<'_>>(
            &batch,
            &[(0, scalar_opening), (0, scalar_opening)]
        )
        .is_err());
    }
}

#[cfg(test)]
#[path = "stage2/compressed_reduced_tests.rs"]
mod compressed_reduced_tests;

#[cfg(test)]
mod setup_check_tests {
    use super::*;
    use crate::setup_contribution::tests::{finalize_test_plan, test_group_plan, test_scalar};
    use crate::setup_contribution::ScanSplit;
    use akita_params::{CommitmentRingDims, FlatMatrix};
    use akita_types::AkitaSetupDescriptor;
    use jolt_field::{One, Prime128Offset6A23801F as F, Zero};

    fn scan(seed: u128) -> crate::setup_contribution::DirectScan<F> {
        let (group, weights) = test_group_plan(
            0..17,
            8,
            6,
            2,
            2,
            (0..17).map(|i| test_scalar(seed + i as u128)).collect(),
            (0..8)
                .map(|i| test_scalar(seed + 100 + i as u128))
                .collect(),
            (0..6)
                .map(|i| test_scalar(seed + 200 + i as u128))
                .collect(),
            vec![test_scalar(seed + 301), test_scalar(seed + 303)],
            vec![test_scalar(seed + 307), test_scalar(seed + 311)],
        );
        finalize_test_plan(
            2,
            17,
            vec![(group, weights)],
            CommitmentRingDims {
                inner: 128,
                outer: 64,
                opening: 64,
            },
        )
    }

    /// Three checks of which only the middle fails, and only through its
    /// `A` share: the batch rejects, and accepts once that scale is right.
    #[test]
    fn check_all_rejects_a_middle_check_that_fails_only_in_its_a_share() {
        let seeds = [11, 5_011, 9_011];
        let fields = scan(11).plan().projection_geometry().natural_field_len();
        let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 0,
                max_num_batched_polys: 1,
                num_field_elements: fields,
                setup_seed: [0u8; 32].into(),
            },
            FlatMatrix::from_flat_data((0..fields).map(|i| test_scalar(77 + i as u128)).collect()),
        );
        let build = |a_scale_error: F| {
            let mut checks = PendingSetupChecks::new();
            for (index, &seed) in seeds.iter().enumerate() {
                let scan = scan(seed);
                let sums = scan.evaluate_split::<F>(&setup, ScanSplit::ARole).unwrap();
                assert!(!sums.a_role.is_zero());
                let (total_scale, a_role_scale, witness_value, expected) = (
                    test_scalar(3 + index as u128),
                    test_scalar(13 + index as u128),
                    test_scalar(29 + index as u128),
                    test_scalar(97 + index as u128),
                );
                let output_claim = expected
                    + witness_value * total_scale * sums.total()
                    + a_role_scale * sums.a_role;
                let a_role_scale = if index == 1 {
                    a_role_scale + a_scale_error
                } else {
                    a_role_scale
                };
                checks.checks.push(PendingSetupCheck {
                    output_claim,
                    expected,
                    witness_value,
                    setup: SetupScanTerm {
                        scan,
                        split: ScanSplit::ARole,
                        total_scale,
                        a_role_scale,
                    },
                });
            }
            checks
        };
        assert!(matches!(
            build(F::one()).check_all(&setup),
            Err(AkitaError::InvalidProof)
        ));
        assert!(build(F::zero()).check_all(&setup).is_ok());
    }
}
