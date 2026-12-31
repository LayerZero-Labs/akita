//! Mode-bound prepared relation evaluation for every role geometry.
//!
//! Quotient lifting factors the common low alpha coordinates and evaluates its
//! explicit quotient tail. Reduced evaluation prepares exact terminal
//! coefficient functionals, performs the same structured/direct setup work,
//! and returns that already-complete flat MLE without either lifted-only step.
//!
//! The direct path owns a materialized [`DirectScan`]. Stage 3 deferred setup
//! exists only for quotient lifting. External setup advice supports both
//! geometries without a direct scan and leaves claims for the caller to discharge.

use super::{
    prepared_point::{PreparedLiftedRelationPoint, PreparedReducedRelationPoint},
    PreparedRelationGroups, QuotientRelationMultipliers, ReducedRelationMultipliers,
    RelationMatrixEvaluator, RelationMatrixGroupEvaluator,
};
use crate::setup_contribution::{
    evaluate_scans, evaluate_structured_group, DirectScan, ScanSplit, ScanSums,
    StructuredSegmentWeights,
};
use akita_algebra::offset_eq::OffsetEqWindow;
use akita_error::AkitaError;
use akita_params::{
    gadget_row_scalars, r_decomp_levels, RelationAddressGeometry, RelationQuotientLayout,
    RelationRowFamily, RelationWitnessGeometry,
};
use akita_types::{
    AkitaExpandedSetup, FpExtEncoding, PreparedRelationAddress, SegmentShiftScales,
    SetupContributionPlan,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};

mod integer_quotient_tail;

impl<E: Field> RelationMatrixEvaluator<E> {
    /// Evaluate the canonical relation weights directly in the flattened
    /// opening domain, without materializing its padded Boolean suffix.
    pub fn eval_flat_at_point<F>(
        &self,
        point: &[E],
        setup: &AkitaExpandedSetup<F>,
        alpha: E,
    ) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F>,
    {
        self.eval_flat_at_point_with_shifts::<F>(
            point,
            setup,
            alpha,
            &SegmentShiftScales::default(),
        )
        .map(|(weight, _shifts)| weight)
    }

    /// [`Self::eval_flat_at_point`] with the public weight of a projected-L2
    /// level's shifted segments, `Σ_g s_g·ω_g^rec(point)` over the segments
    /// `g` that `scales` gives a scale `s_g = −T_g·μ_g`. `ω_g^rec` is the
    /// relation weight's share on the cells of `g` that read them
    /// recomposed: on `ẑ` the consistency rows' and the `A` rows' weights, on
    /// `ê` the consistency rows', on `t̂` the inner rows'
    /// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
    /// The `D` and `B` rows read the digits of `ê` and `t̂`, and the quotient
    /// tail reads `I_R`.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::eval_flat_at_point`].
    pub fn eval_flat_at_point_with_shifts<F>(
        &self,
        point: &[E],
        setup: &AkitaExpandedSetup<F>,
        alpha: E,
        scales: &SegmentShiftScales<E>,
    ) -> Result<(E, E), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F>,
    {
        let parts = self.eval_flat_at_point_with_setup_term::<F>(point, alpha, scales)?;
        let sums = {
            let _span = tracing::info_span!("relation_setup_scan").entered();
            evaluate_scans(&[(&parts.setup.scan, parts.setup.split)], setup)?
        };
        let sums = sums
            .first()
            .copied()
            .ok_or_else(|| AkitaError::Internal("a scan batch lost its scan".into()))?;
        Ok(parts.with_setup(sums))
    }

    /// [`Self::eval_flat_at_point_with_shifts`] with its setup contribution
    /// left unevaluated, in the returned [`SetupScanTerm`]: the caller
    /// evaluates the term's scan, with other levels' in one pass over the
    /// setup, and completes the weights with
    /// [`RelationWeightParts::with_setup`].
    ///
    /// # Errors
    ///
    /// The errors of [`Self::eval_flat_at_point`] but the setup scan's.
    pub(crate) fn eval_flat_at_point_with_setup_term<F>(
        &self,
        point: &[E],
        alpha: E,
        scales: &SegmentShiftScales<E>,
    ) -> Result<RelationWeightParts<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F>,
    {
        let prepared = {
            let _span =
                tracing::info_span!("relation_coefficient_functional_preparation").entered();
            PreparedDirectRelation::prepare::<F>(self, point, alpha)?
        };
        prepared.into_parts::<F>(scales)
    }

    /// Evaluate quotient-lift relation weights using an authenticated deferred
    /// setup-contribution claim.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a reduced-evaluation level.
    /// A deferred setup claim exists only when the next fold consumes this
    /// level's setup prefix, and schedule validation admits no such successor
    /// after reduced evaluation, so honest inputs never reach that branch.
    pub fn eval_flat_at_point_with_deferred_setup<F>(
        &self,
        point: &[E],
        alpha: E,
        setup_claim: E,
    ) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + ExtField<F> + MulBaseUnreduced<F>,
    {
        let PreparedRelationGroups::QuotientLift(groups) = &self.groups else {
            return Err(AkitaError::InvalidSetup(
                "reduced relation evaluation has no deferred setup contribution".into(),
            ));
        };
        // A deferred setup claim speaks of the shared matrix only.
        integer_quotient_tail::refuse_small_modulus_groups(self)?;
        let (relation, plan) = {
            let _span =
                tracing::info_span!("relation_coefficient_functional_preparation").entered();
            QuotientRelation::prepare::<F>(self, groups, point, alpha)?
        };
        let structured = relation.evaluate_structured(|group| {
            evaluate_structured_group::<F, _>(
                &plan,
                group.group_id,
                &group.multipliers.c_alphas,
                &group.multipliers.opening_a_evals,
                relation.point.alpha(),
            )
        })?;
        Ok(structured
            + relation.evaluate_quotient_tail::<F>()?
            + relation.point.common_alpha_evaluation() * setup_claim)
    }
    /// Extension seam: externally resolve direct setup functionals without a setup scan.
    pub(crate) fn eval_flat_at_point_with_external_setup<F>(
        &self,
        point: &[E],
        alpha: E,
        mut resolve: impl FnMut(akita_types::setup_claims::SetupQuery<E>) -> Result<E, AkitaError>,
    ) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F>,
    {
        use akita_types::setup_claims::SetupQuery;
        // An external resolver speaks of the shared matrix only.
        integer_quotient_tail::refuse_small_modulus_groups(self)?;
        match &self.groups {
            PreparedRelationGroups::QuotientLift(groups) => {
                let (relation, plan) = QuotientRelation::prepare::<F>(self, groups, point, alpha)?;
                let structured = relation.evaluate_structured(|group| {
                    evaluate_structured_group::<F, _>(
                        &plan,
                        group.group_id,
                        &group.multipliers.c_alphas,
                        &group.multipliers.opening_a_evals,
                        alpha,
                    )
                })?;
                let query =
                    SetupQuery::contribution(plan, relation.point.coefficient_functional())?;
                let setup = resolve(query)?;
                Ok(structured
                    + relation.evaluate_quotient_tail::<F>()?
                    + relation.point.common_alpha_evaluation() * setup)
            }
            PreparedRelationGroups::ReducedEvaluation(groups) => {
                let (relation, plan) = ReducedRelation::prepare::<F>(self, groups, point, alpha)?;
                let akita_types::PreparedCoefficientFunctional::ReducedEvaluation {
                    coefficient_point,
                    ..
                } = relation.point.coefficient_functional()
                else {
                    return Err(AkitaError::InvalidProof);
                };
                let mut cache = Vec::new();
                let mut structured = E::zero();
                for (group, planned) in groups.iter().zip(plan.groups()) {
                    if group.group_id != planned.group_id() {
                        return Err(AkitaError::InvalidProof);
                    }
                    let weights =
                        crate::setup_contribution::materialize_reduced_direct_scan_weights(
                            &plan,
                            planned,
                            alpha,
                            &coefficient_point,
                            &mut cache,
                        )?;
                    structured +=
                        crate::setup_contribution::evaluate_reduced_structured_group::<F, E>(
                            planned,
                            &weights,
                            alpha,
                            &group.multipliers.challenges,
                            &group.multipliers.opening,
                        )?
                        .total();
                }
                let query =
                    SetupQuery::contribution(plan, relation.point.coefficient_functional())?;
                Ok(structured + resolve(query)?)
            }
        }
    }
}

fn prepare_setup_plan<F, E>(
    evaluator: &RelationMatrixEvaluator<E>,
    address: &PreparedRelationAddress<E>,
) -> Result<SetupContributionPlan<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field + ExtField<F>,
{
    let fold_gadget = evaluator.setup_contribution_fold_gadget::<F>()?;
    let plan = {
        let _span = tracing::info_span!("relation_setup_plan").entered();
        let fold_gadget = fold_gadget.as_deref().unwrap_or(&[]);
        evaluator.setup_contribution_plan::<F>(
            address.clone(),
            (!fold_gadget.is_empty()).then_some(fold_gadget),
        )?
    };
    Ok(plan)
}

/// Quotient-lift relation state shared by the direct and deferred paths.
///
/// The setup-contribution plan is returned beside it by `prepare`: the
/// deferred path evaluates the plan in closed form, and the direct path hands
/// it to the [`DirectScan`] that owns it from then on.
pub(crate) struct QuotientRelation<'a, E: Field> {
    evaluator: &'a RelationMatrixEvaluator<E>,
    groups: &'a [RelationMatrixGroupEvaluator<QuotientRelationMultipliers<E>>],
    point: PreparedLiftedRelationPoint<E>,
    row_families: Vec<RelationRowFamily>,
}

/// Reduced-evaluation relation state; it has only a direct path.
pub(crate) struct ReducedRelation<'a, E: Field> {
    groups: &'a [RelationMatrixGroupEvaluator<ReducedRelationMultipliers<E>>],
    point: PreparedReducedRelationPoint<E>,
}

impl<'a, E: Field> QuotientRelation<'a, E> {
    fn prepare<F>(
        evaluator: &'a RelationMatrixEvaluator<E>,
        groups: &'a [RelationMatrixGroupEvaluator<QuotientRelationMultipliers<E>>],
        point: &[E],
        alpha: E,
    ) -> Result<(Self, SetupContributionPlan<E>), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + ExtField<F>,
    {
        let context = &evaluator.flat_context;
        if !matches!(
            context.witness_layout.relation_quotient_layout(),
            RelationQuotientLayout::QuotientLift { .. }
        ) || context
            .level_params
            .ring_relation_mode
            .is_reduced_evaluation()
        {
            return Err(AkitaError::InvalidSetup(
                "quotient evaluator disagrees with the authenticated layout".into(),
            ));
        }
        let row_families = RelationWitnessGeometry::for_level(
            &context.level_params,
            &context.opening_batch,
            context.extension_degree,
        )?
        .rhs_layout()
        .row_families()?;
        let quotient_row_dims = row_families
            .iter()
            .filter(|family| {
                !matches!(
                    family,
                    RelationRowFamily::CompressionF { .. } | RelationRowFamily::CompressionH { .. }
                )
            })
            .map(|family| family.geometry().polynomial_modulus_dimension())
            .collect::<Vec<_>>();
        let point = PreparedLiftedRelationPoint::new(
            point,
            alpha,
            evaluator.relation_address_geometry,
            &quotient_row_dims,
        )?;
        let plan = prepare_setup_plan::<F, E>(evaluator, point.relation_address())?;
        Ok((
            Self {
                evaluator,
                groups,
                point,
                row_families,
            },
            plan,
        ))
    }

    /// Sum `evaluate_group` over every group and apply the common alpha factor.
    fn evaluate_structured(
        &self,
        evaluate_group: impl Fn(
            &RelationMatrixGroupEvaluator<QuotientRelationMultipliers<E>>,
        ) -> Result<E, AkitaError>,
    ) -> Result<E, AkitaError> {
        let _span = tracing::info_span!("relation_structured_groups").entered();
        let structured = self.groups.iter().try_fold(E::zero(), |sum, group| {
            Ok::<_, AkitaError>(sum + evaluate_group(group)?)
        })?;
        Ok(self.point.common_alpha_evaluation() * structured)
    }

    fn evaluate_quotient_tail<F>(&self) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + ExtField<F>,
    {
        let _span = tracing::info_span!("relation_quotient_tail").entered();
        Ok(self.point.common_alpha_evaluation()
            * evaluate_quotient_tail::<F, E>(self.evaluator, &self.point, &self.row_families)?)
    }
}

impl<'a, E: Field> ReducedRelation<'a, E> {
    fn prepare<F>(
        evaluator: &'a RelationMatrixEvaluator<E>,
        groups: &'a [RelationMatrixGroupEvaluator<ReducedRelationMultipliers<E>>],
        point: &[E],
        alpha: E,
    ) -> Result<(Self, SetupContributionPlan<E>), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F>,
    {
        let context = &evaluator.flat_context;
        if !matches!(
            context.witness_layout.relation_quotient_layout(),
            RelationQuotientLayout::ReducedEvaluation
        ) || !context
            .level_params
            .ring_relation_mode
            .is_reduced_evaluation()
        {
            return Err(AkitaError::InvalidSetup(
                "reduced evaluator disagrees with the authenticated layout".into(),
            ));
        }
        let point =
            PreparedReducedRelationPoint::new(point, alpha, evaluator.relation_address_geometry)?;
        let plan = prepare_setup_plan::<F, E>(evaluator, point.relation_address())?;
        Ok((Self { groups, point }, plan))
    }
}

/// A relation prepared for direct evaluation, together with the scan that
/// owns its setup-contribution plan.
pub(crate) enum PreparedDirectRelation<'a, E: Field> {
    Quotient {
        relation: QuotientRelation<'a, E>,
        scan: DirectScan<E>,
    },
    Reduced {
        relation: ReducedRelation<'a, E>,
        scan: DirectScan<E>,
    },
}

impl<'a, E: Field> PreparedDirectRelation<'a, E> {
    pub(crate) fn prepare<F>(
        evaluator: &'a RelationMatrixEvaluator<E>,
        point: &[E],
        alpha: E,
    ) -> Result<Self, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F>,
    {
        match &evaluator.groups {
            PreparedRelationGroups::QuotientLift(groups) => {
                let (relation, plan) =
                    QuotientRelation::prepare::<F>(evaluator, groups, point, alpha)?;
                let scan = {
                    let _span = tracing::info_span!("relation_setup_weights").entered();
                    DirectScan::new(plan, relation.point.coefficient_functional())?
                };
                Ok(Self::Quotient { relation, scan })
            }
            PreparedRelationGroups::ReducedEvaluation(groups) => {
                // Reduced evaluation has no lifted inner rows to carry the
                // integer quotient of a small-modulus group.
                integer_quotient_tail::refuse_small_modulus_groups(evaluator)?;
                let (relation, plan) =
                    ReducedRelation::prepare::<F>(evaluator, groups, point, alpha)?;
                let scan = {
                    let _span = tracing::info_span!("relation_setup_weights").entered();
                    DirectScan::new(plan, relation.point.coefficient_functional())?
                };
                Ok(Self::Reduced { relation, scan })
            }
        }
    }

    #[cfg(any(test, feature = "benchmark-support"))]
    pub(crate) fn setup_field_len(&self) -> usize {
        match self {
            Self::Quotient { scan, .. } | Self::Reduced { scan, .. } => scan.plan(),
        }
        .projection_geometry()
        .natural_field_len()
    }

    #[cfg(feature = "benchmark-support")]
    pub(crate) fn evaluate_setup<F>(&self, setup: &AkitaExpandedSetup<F>) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + MulBaseUnreduced<F>,
    {
        let _span = tracing::info_span!("relation_setup_scan").entered();
        match self {
            Self::Quotient { relation, scan } => {
                Ok(relation.point.common_alpha_evaluation() * scan.evaluate_direct::<F>(setup)?)
            }
            Self::Reduced { scan, .. } => scan.evaluate_direct::<F>(setup),
        }
    }

    #[cfg(feature = "benchmark-support")]
    pub(crate) fn evaluate_structured<F>(&self) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F>,
    {
        match self {
            Self::Quotient { relation, scan } => {
                Self::quotient_structured_segments::<F>(relation, scan)
                    .map(StructuredSegmentWeights::total)
            }
            Self::Reduced { relation, scan } => {
                Self::reduced_structured_segments::<F>(relation, scan)
                    .map(StructuredSegmentWeights::total)
            }
        }
    }

    pub(crate) fn evaluate_quotient_tail<F>(&self) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F>,
    {
        match self {
            Self::Quotient { relation, .. } => relation.evaluate_quotient_tail::<F>(),
            Self::Reduced { .. } => Ok(E::zero()),
        }
    }

    /// Every group's structured terms by segment, with the common alpha
    /// factor applied.
    fn quotient_structured_segments<F>(
        relation: &QuotientRelation<'a, E>,
        scan: &DirectScan<E>,
    ) -> Result<StructuredSegmentWeights<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
    {
        let _span = tracing::info_span!("relation_structured_groups").entered();
        let segments = relation.groups.iter().try_fold(
            StructuredSegmentWeights::default(),
            |sum, group| {
                Ok::<_, AkitaError>(
                    sum + scan.evaluate_structured_segments_cached::<F>(
                        group.group_id,
                        &group.multipliers.c_alphas,
                        &group.multipliers.opening_a_evals,
                    )?,
                )
            },
        )?;
        Ok(segments.scale(relation.point.common_alpha_evaluation()))
    }

    /// Every reduced group's structured terms by segment.
    fn reduced_structured_segments<F>(
        relation: &ReducedRelation<'a, E>,
        scan: &DirectScan<E>,
    ) -> Result<StructuredSegmentWeights<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
    {
        let _span = tracing::info_span!("relation_structured_groups").entered();
        relation
            .groups
            .iter()
            .try_fold(StructuredSegmentWeights::default(), |sum, group| {
                Ok(sum
                    + scan.evaluate_reduced_structured_segments::<F>(
                        group.group_id,
                        &group.multipliers.challenges,
                        &group.multipliers.opening,
                    )?)
            })
    }

    /// The relation weight and the public weight of the shifted segments
    /// ([`RelationMatrixEvaluator::eval_flat_at_point_with_shifts`]), with
    /// the setup contribution left to the scan term.
    ///
    /// The weight is `segments + tail + c·S` and the response's shift
    /// `s_Z·(segments_Z + c·S_A)`, where `S` is the setup scan, `S_A` its `A`
    /// share and `c` the common alpha factor (one on a reduced level), so the
    /// term carries `c` and `s_Z·c`.
    fn into_parts<F>(
        self,
        scales: &SegmentShiftScales<E>,
    ) -> Result<RelationWeightParts<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F>,
    {
        let tail = self.evaluate_quotient_tail::<F>()?;
        // The reduced setup scan carries no common alpha factor.
        let (segments, scan, setup_factor) = match self {
            Self::Quotient { relation, scan } => (
                Self::quotient_structured_segments::<F>(&relation, &scan)?,
                scan,
                relation.point.common_alpha_evaluation(),
            ),
            Self::Reduced { relation, scan } => (
                Self::reduced_structured_segments::<F>(&relation, &scan)?,
                scan,
                E::one(),
            ),
        };
        // A shifted response also needs the setup's `A` share, which the
        // same pass over the setup yields.
        let (split, a_role_scale) = match scales.response {
            Some(scale) => (ScanSplit::ARole, scale * setup_factor),
            None => (ScanSplit::Total, E::zero()),
        };
        let shifts = [
            scales.response.map(|scale| scale * segments.response),
            scales.opening.map(|scale| scale * segments.opening),
            scales.inner_image.map(|scale| scale * segments.inner_image),
        ]
        .into_iter()
        .flatten()
        .fold(E::zero(), |sum, term| sum + term);
        Ok(RelationWeightParts {
            weight: segments.total() + tail,
            shifts,
            setup: SetupScanTerm {
                scan,
                split,
                total_scale: setup_factor,
                a_role_scale,
            },
        })
    }

    #[cfg(feature = "benchmark-support")]
    pub(crate) fn evaluate_relation_weight<F>(&self) -> Result<E, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: FpExtEncoding<F> + Ring + ExtField<F>,
    {
        Ok(self.evaluate_structured::<F>()? + self.evaluate_quotient_tail::<F>()?)
    }
}

/// A relation weight at a point with its setup contribution apart.
pub struct RelationWeightParts<E: Field> {
    /// The relation weight without its setup contribution.
    pub(crate) weight: E,
    /// The shifted segments' public weight without the setup's `A` share.
    pub(crate) shifts: E,
    /// The setup contribution.
    pub(crate) setup: SetupScanTerm<E>,
}

/// A level's setup contribution: its scan, and the scales its sums enter
/// the relation weight and the shifts with.
pub struct SetupScanTerm<E: Field> {
    pub(crate) scan: DirectScan<E>,
    pub(crate) split: ScanSplit,
    /// The scale of the scan's total in the relation weight.
    pub(crate) total_scale: E,
    /// The scale of the scan's `A` share in the shifts; zero on a
    /// [`ScanSplit::Total`] scan.
    pub(crate) a_role_scale: E,
}

impl<E: Field> RelationWeightParts<E> {
    /// The relation weight and the shifts with the scan's `sums` added.
    pub(crate) fn with_setup(&self, sums: ScanSums<E>) -> (E, E) {
        let (weight, shift) = self.setup.weight_and_shift(sums);
        (self.weight + weight, self.shifts + shift)
    }
}

impl<E: Field> SetupScanTerm<E> {
    /// The scan's `sums` as their shares of the relation weight and of the
    /// shifts.
    pub(crate) fn weight_and_shift(&self, sums: ScanSums<E>) -> (E, E) {
        (
            self.total_scale * sums.total(),
            self.a_role_scale * sums.a_role,
        )
    }
}

#[allow(clippy::too_many_arguments)]
/// Extension seam: evaluate each native row using its explicit polynomial identity.
/// <https://github.com/LayerZero-Labs/akita/issues/285>
fn evaluate_quotient_tail<F, E>(
    evaluator: &RelationMatrixEvaluator<E>,
    prepared_point: &PreparedLiftedRelationPoint<E>,
    row_families: &[RelationRowFamily],
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F> + Ring + ExtField<F>,
{
    let context = &evaluator.flat_context;
    let rows = row_families.len();
    if rows
        != context
            .level_params
            .relation_matrix_row_count(context.opening_batch.num_groups())?
    {
        return Err(AkitaError::InvalidSetup(
            "relation quotient row dimensions disagree with the matrix layout".into(),
        ));
    }
    let levels = r_decomp_levels::<F>(evaluator.log_basis);
    let quotient_gadget = gadget_row_scalars::<F>(levels, evaluator.log_basis);
    let mut evaluation = E::zero();
    for (row, family) in row_families.iter().enumerate() {
        if matches!(
            family,
            RelationRowFamily::CompressionF { .. }
                | RelationRowFamily::CompressionH { .. }
                | RelationRowFamily::Consistency {
                    opening_method: akita_params::OpeningMethod::SubringCoefficientPacking { .. },
                    ..
                }
        ) {
            continue;
        }
        let row_dimension = family.geometry().polynomial_modulus_dimension();
        let role_factors = prepared_point.for_dimension(row_dimension)?;
        let denominator = family
            .geometry()
            .polynomial()
            .evaluate_modulus_with_powers(prepared_point.alpha(), &role_factors.powers)?;
        let row_weight = evaluator
            .eq_tau1
            .get(row)
            .copied()
            .ok_or(AkitaError::InvalidProof)?;
        let mut row_evaluation = E::zero();
        for (digit, &gadget) in quotient_gadget.iter().enumerate() {
            let physical_coefficient = context
                .witness_layout
                .r_coefficient_index(row, digit, 0, 0)?;
            let lane_start = canonical_relation_lane_index(
                evaluator.relation_address_geometry,
                physical_coefficient,
            )?;
            let lane_evaluation = evaluate_lane_segment(
                prepared_point.relation_address().equality_window(),
                lane_start,
                &role_factors.lane_powers,
            )?;
            row_evaluation += lane_evaluation.mul_base(gadget);
        }
        evaluation -= row_evaluation * row_weight * denominator;
    }
    evaluation += integer_quotient_tail::evaluate_integer_quotient_rows::<F, E>(
        evaluator,
        prepared_point,
        row_families,
    )?;
    Ok(evaluation)
}

fn evaluate_lane_segment<E: Field>(
    equality_window: &OffsetEqWindow<E>,
    lane_start: usize,
    lane_alpha_powers: &[E],
) -> Result<E, AkitaError> {
    lane_alpha_powers
        .iter()
        .enumerate()
        .try_fold(E::zero(), |sum, (lane, &alpha_power)| {
            let index = lane_start
                .checked_add(lane)
                .ok_or_else(|| AkitaError::InvalidSetup("relation lane address overflow".into()))?;
            Ok(sum + equality_window.eval(index) * alpha_power)
        })
}

fn canonical_relation_lane_index(
    geometry: RelationAddressGeometry,
    physical_coefficient: usize,
) -> Result<usize, AkitaError> {
    let coeff_count = geometry.relation_coefficient_block_len();
    if physical_coefficient >= geometry.digit_witness_domain().live_len()
        || !physical_coefficient.is_multiple_of(coeff_count)
    {
        return Err(AkitaError::InvalidProof);
    }
    Ok(physical_coefficient / coeff_count)
}
