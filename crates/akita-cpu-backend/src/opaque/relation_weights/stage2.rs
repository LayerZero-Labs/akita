use super::lane_weights::ResponseNormFactors;
use super::*;
use akita_algebra::eq_poly::EqPolynomial;
use akita_algebra::offset_eq::{
    materialize_eq_tensor_left, EqPairTensorFamily, EqPairTensorWeights, OffsetEqWindow,
};
use akita_prover::backend::{RelationCompiler, RelationSumcheckTerms, Stage2OpeningDescription};

use crate::opaque::sumcheck::relation_range_image::{
    AdditionalRelationTerms, PreparedCompressionBinaryTerm,
};

/// CPU-owned relation weights consumed by the shared Stage 2 engine.
pub struct CompiledStage2Weights<E: Field> {
    pub(crate) response_norm: Option<ResponseNormFactors<E>>,
    pub(crate) ordinary: RelationWeightDescription<E>,
    pub(crate) linear: Vec<(usize, E)>,
    /// Sparse `ω₀` weights by increasing cell: `−ω_C` under a projected-L2
    /// flip bit `f = 1`, empty otherwise.
    pub(crate) public: Vec<(usize, E)>,
    /// The recomposed `ê` and `t̂` weights on their shifted cells, in lanes
    /// under the factored relation's common alpha factor
    /// ([`RelationLaneWeights::take_recomposed_et`]), or one per cell under
    /// reduced evaluation, on a projected-L2 level that shifts either.
    #[cfg_attr(
        not(feature = "projected-l2"),
        expect(dead_code, reason = "only the projected-L2 Stage 2 reads the lanes")
    )]
    pub(crate) recomposed_et: Option<RecomposedSegments<E>>,
    /// Present exactly on compressed folds.
    pub(crate) binary: Option<PreparedCompressionBinaryTerm<E>>,
}

impl<E: Field> CompiledStage2Weights<E> {
    /// Incorporate one dense response-norm table into the existing Stage 2 state.
    ///
    /// Reduced evaluations can absorb the addend in place. Quotient-factored
    /// weights retain the sparse additional-term representation used by their
    /// sumcheck path.
    fn add_response_norm_weights(&mut self, weights: Vec<E>) -> Result<(), AkitaError> {
        match &mut self.ordinary {
            RelationWeightDescription::ReducedEvaluations { evaluations, .. } => {
                let destination = evaluations.get_mut(..weights.len()).ok_or_else(|| {
                    AkitaError::Internal(
                        "response norm weights exceed the reduced relation destination".into(),
                    )
                })?;
                for (destination, weight) in destination.iter_mut().zip(weights) {
                    *destination += weight;
                }
            }
            RelationWeightDescription::QuotientFactored(_) => {
                self.linear.extend(
                    weights
                        .into_iter()
                        .enumerate()
                        .filter(|(_, weight)| !weight.is_zero()),
                );
                self.linear.sort_unstable_by_key(|(index, _)| *index);
            }
        }
        Ok(())
    }
}

impl<E: Field + Ring> CompiledStage2Weights<E> {
    /// The sparse Stage 2 addend over a compact witness of `witness_len`
    /// coefficients: the sparse linear weights and, on a compressed fold, the
    /// compression binary term. `None` when both are empty.
    pub(crate) fn take_additional_terms(
        &mut self,
        witness_len: usize,
        domain_len: usize,
    ) -> Result<Option<AdditionalRelationTerms<E>>, AkitaError> {
        if !self.public.is_empty() {
            return Err(AkitaError::Internal(
                "public Stage 2 weights outside a projected L2 level".into(),
            ));
        }
        if self.linear.is_empty()
            && self
                .binary
                .as_ref()
                .is_none_or(|binary| binary.intervals.is_empty())
        {
            return Ok(None);
        }
        AdditionalRelationTerms::new(
            witness_len,
            domain_len,
            std::mem::take(&mut self.linear),
            self.binary.as_ref(),
        )
        .map(Some)
    }
}

/// Factor the response-norm equality table when its Stage-2 coefficient blocks
/// align with the physical ring rows. The result represents each table entry
/// as `lane_weights[lane] * coefficient_weights[coefficient]`.
fn factor_response_norm_weights<E: Field + Ring>(
    point: &[E],
    families: &[EqPairTensorFamily<E>],
    output_len: usize,
    coefficient_count: usize,
) -> Result<Option<ResponseNormFactors<E>>, AkitaError> {
    if coefficient_count == 0
        || !coefficient_count.is_power_of_two()
        || output_len == 0
        || !output_len.is_multiple_of(coefficient_count)
    {
        return Ok(None);
    }
    let coefficient_bits = coefficient_count.trailing_zeros() as usize;
    if coefficient_bits > point.len() || families.is_empty() {
        return Ok(None);
    }
    let coefficient_weights = EqPolynomial::evals(&point[..coefficient_bits])?;
    let high_equality = OffsetEqWindow::new(&point[coefficient_bits..])?;
    let live_lane_count = output_len / coefficient_count;
    let mut lane_weights = vec![E::zero(); live_lane_count];

    for family in families {
        let [ring_axis, limb_axis, row_axis] = family.axes.as_slice() else {
            return Ok(None);
        };
        let EqPairTensorWeights::Dense(limb_weights) = &limb_axis.weights else {
            return Ok(None);
        };
        let expected_row_stride = limb_axis
            .len
            .checked_mul(ring_axis.len)
            .ok_or_else(|| AkitaError::Internal("response-norm row stride overflow".into()))?;
        if family.scalar != E::one()
            || ring_axis.len == 0
            || ring_axis.left_stride != 1
            || ring_axis.right_stride != 1
            || !matches!(ring_axis.weights, EqPairTensorWeights::Unit)
            || limb_axis.len != limb_weights.len()
            || limb_axis.left_stride != ring_axis.len
            || limb_axis.right_stride != 0
            || row_axis.len == 0
            || row_axis.left_stride != expected_row_stride
            || row_axis.right_stride != ring_axis.len
            || !matches!(row_axis.weights, EqPairTensorWeights::Unit)
            || !ring_axis.len.is_multiple_of(coefficient_count)
            || !family.left_offset.is_multiple_of(coefficient_count)
            || !family.right_offset.is_multiple_of(coefficient_count)
            || !row_axis.left_stride.is_multiple_of(coefficient_count)
        {
            return Ok(None);
        }
        let ring_chunks = ring_axis.len / coefficient_count;
        let row_lane_stride = row_axis.left_stride / coefficient_count;
        let limb_lane_stride = ring_axis.len / coefficient_count;
        let last_row_start = row_axis
            .len
            .checked_sub(1)
            .and_then(|row| row.checked_mul(row_axis.left_stride))
            .and_then(|offset| family.left_offset.checked_add(offset))
            .ok_or_else(|| AkitaError::Internal("response-norm row offset overflow".into()))?;
        let last_limb_start = limb_axis
            .len
            .checked_sub(1)
            .and_then(|limb| limb.checked_mul(limb_axis.left_stride))
            .and_then(|offset| last_row_start.checked_add(offset))
            .ok_or_else(|| AkitaError::Internal("response-norm limb offset overflow".into()))?;
        let left_end = last_limb_start
            .checked_add(ring_axis.len)
            .ok_or_else(|| AkitaError::Internal("response-norm span overflow".into()))?;
        if left_end > output_len {
            return Err(AkitaError::Internal(
                "response norm factor span exceeds its output length".into(),
            ));
        }

        for row in 0..row_axis.len {
            let target_row_lane = family
                .left_offset
                .checked_div(coefficient_count)
                .and_then(|base| {
                    row.checked_mul(row_lane_stride)
                        .and_then(|offset| base.checked_add(offset))
                })
                .ok_or_else(|| {
                    AkitaError::Internal("response-norm target row lane overflow".into())
                })?;
            let physical_row = row
                .checked_mul(row_axis.right_stride)
                .and_then(|offset| family.right_offset.checked_add(offset))
                .ok_or_else(|| {
                    AkitaError::Internal("response-norm physical row address overflow".into())
                })?;
            for limb in 0..limb_axis.len {
                let limb_start = limb
                    .checked_mul(limb_lane_stride)
                    .and_then(|offset| target_row_lane.checked_add(offset))
                    .ok_or_else(|| {
                        AkitaError::Internal("response-norm limb start lane overflow".into())
                    })?;
                let limb_weight = limb_weights.get(limb).copied().ok_or_else(|| {
                    AkitaError::Internal("response norm limb has no compiled weight".into())
                })?;
                for ring_chunk in 0..ring_chunks {
                    let lane = limb_start.checked_add(ring_chunk).ok_or_else(|| {
                        AkitaError::Internal("response-norm ring chunk lane overflow".into())
                    })?;
                    if lane >= live_lane_count {
                        return Err(AkitaError::Internal(
                            "response norm lane exceeds the live relation lane count".into(),
                        ));
                    }
                    let physical_coefficient = ring_chunk
                        .checked_mul(coefficient_count)
                        .and_then(|offset| physical_row.checked_add(offset))
                        .ok_or_else(|| {
                            AkitaError::Internal(
                                "response-norm physical coefficient address overflow".into(),
                            )
                        })?;
                    debug_assert!(physical_coefficient.is_multiple_of(coefficient_count));
                    lane_weights[lane] +=
                        limb_weight * high_equality.eval(physical_coefficient / coefficient_count);
                }
            }
        }
    }
    Ok(Some(ResponseNormFactors {
        coefficient_weights,
        lane_weights,
    }))
}

impl<F, E> RelationCompiler<&RelationSumcheckTerms<'_, F, E>> for crate::opaque::CpuPreparedSetup<F>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: FpExtEncoding<F> + ExtField<F> + MulBaseUnreduced<F> + Ring,
{
    type Output = CompiledStage2Weights<E>;

    fn compile_relation(
        &self,
        terms: &RelationSumcheckTerms<'_, F, E>,
    ) -> Result<Self::Output, AkitaError> {
        let setup = &self.expanded;
        let request = terms.relation();
        let parameters = request.parameters;
        let instance = request.relation;
        let domain = request.relation_plan.digit_witness_domain();
        let domain_len = domain.domain_len();
        let witness_len = domain.live_len();
        if parameters.payload_mode.is_compressed()
            && parameters.ring_relation_mode == akita_params::RingRelationMode::QuotientLift
            && akita_error::checked::product([
                request.opening_source_len,
                request.opening_ring_dimension,
            ])
            .ok_or_else(|| AkitaError::Internal("stage 2 opening domain product overflow".into()))?
                != domain_len
        {
            return Err(AkitaError::Internal(
                "Stage 2 opening domain differs from its relation".into(),
            ));
        }
        let layout = instance.segment_layout(parameters, Some(witness_len))?;
        if layout.live_coeff_len() != witness_len {
            return Err(AkitaError::Internal(
                "Stage 2 geometry differs from its relation".into(),
            ));
        }
        let flipped = terms.compression_flipped();
        #[cfg(feature = "projected-l2")]
        let shifted_segments: Vec<Range<usize>> = terms
            .projected_l2()
            .map(|projected| {
                let shape = projected.shape;
                shape
                    .opening_shift()
                    .into_iter()
                    .chain(shape.inner_image_shift())
                    .map(akita_params::FieldSegmentShift::span)
                    .collect()
            })
            .unwrap_or_default();
        #[cfg(not(feature = "projected-l2"))]
        let shifted_segments: Vec<Range<usize>> = Vec::new();
        let (ordinary, linear, public, recomposed_et) = match parameters.ring_relation_mode {
            akita_params::RingRelationMode::QuotientLift => {
                let mut weights = build_relation_lane_weights(RelationLaneWeightInputs {
                    setup: RelationSetupSource::Matrix(setup),
                    instance,
                    alpha: request.alpha,
                    level_params: parameters,
                    relation_row_point: request.tau1,
                    claim_coefficients: request.claim_coefficients,
                    opening_source_len: request.opening_source_len,
                    opening_ring_dim: request.opening_ring_dimension,
                    relation_plan: request.relation_plan,
                    packing_semantics: match terms.opening() {
                        Stage2OpeningDescription::CoefficientPacking { semantics, .. } => {
                            Some(semantics)
                        }
                        Stage2OpeningDescription::EvaluationTrace { .. } => None,
                    },
                    shifted_segments: &shifted_segments,
                })?;
                let recomposed_et = weights.take_recomposed_et();
                let ordinary =
                    RelationWeightDescription::QuotientFactored(weights.into_factorization()?);
                let (linear, public) = if parameters.payload_mode.is_compressed() {
                    let weights = akita_types::build_compression_relation_weights(
                        setup,
                        instance,
                        request.alpha,
                        parameters,
                        request.tau1,
                        &layout,
                        request.opening_ring_dimension,
                        domain_len,
                    )?;
                    if flipped {
                        weights.into_flipped_sparse_entries()?
                    } else {
                        (weights.into_sparse_entries()?, Vec::new())
                    }
                } else if flipped {
                    return Err(AkitaError::Internal(
                        "a flip bit on a level without compression digits".into(),
                    ));
                } else {
                    (Vec::new(), Vec::new())
                };
                (ordinary, linear, public, recomposed_et)
            }
            akita_params::RingRelationMode::ReducedEvaluation => {
                if request.groups.iter().any(|group| {
                    matches!(group.kind(), OpeningFamily::SubringCoefficientPacking(_))
                }) {
                    return Err(AkitaError::Internal(
                        "reduced relation mode contains packing opening points".into(),
                    ));
                }
                let weights = build_reduced_dense_relation_weights(
                    setup,
                    instance,
                    request.alpha,
                    parameters,
                    request.tau1,
                    request.opening_source_len,
                    request.opening_ring_dimension,
                    request.relation_plan,
                    &shifted_segments,
                    flipped,
                )?;
                (
                    weights.ordinary,
                    Vec::new(),
                    weights.public,
                    weights.recomposed_et,
                )
            }
        };
        let binary = match (
            terms.compression_binary(),
            parameters.payload_mode.is_compressed(),
        ) {
            (Some(term), true) => Some(PreparedCompressionBinaryTerm {
                intervals: akita_types::NegativeBinarySupport::new(&layout, domain_len)?
                    .intervals()
                    .to_vec(),
                point: term.point.to_vec(),
                batching: term.batching,
            }),
            (None, false) => None,
            (Some(_), false) | (None, true) => {
                return Err(AkitaError::Internal(
                    "stage 2 compression binary term differs from the payload mode".into(),
                ))
            }
        };
        let mut compiled = CompiledStage2Weights {
            response_norm: None,
            ordinary,
            linear,
            public,
            recomposed_et,
            binary,
        };
        if let Some(norm) = terms.response_norm() {
            if akita_types::PhysicalResponsePlan::new(parameters, request.relation_plan)?.as_ref()
                != Some(norm.plan())
            {
                return Err(AkitaError::Internal(
                    "physical L2 request differs from its schedule".into(),
                ));
            }
            let factorized = match &mut compiled.ordinary {
                RelationWeightDescription::QuotientFactored(weights) => {
                    factor_response_norm_weights(
                        norm.point(),
                        norm.families(),
                        witness_len,
                        weights.common_alpha_factor().len(),
                    )?
                }
                RelationWeightDescription::ReducedEvaluations { .. } => None,
            };
            if let Some(factors) = factorized {
                compiled.response_norm = Some(factors);
            } else {
                let equality = OffsetEqWindow::new(norm.point())?;
                let response_norm =
                    materialize_eq_tensor_left(&equality, norm.families(), witness_len)?;
                compiled.add_response_norm_weights(response_norm)?;
            }
        }
        Ok(compiled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::packed_digits::PackedSignedDigits;
    use akita_algebra::offset_eq::EqPairTensorAxis;
    use jolt_field::{FpExt4, One, Prime32Offset99, Ring, Zero};

    type F = Prime32Offset99;
    type E = FpExt4<F>;

    fn extension(seed: u64) -> E {
        E::from_base_fn(|coordinate| F::from_u64(seed + 13 * coordinate as u64))
    }

    fn response_norm_family(
        left_offset: usize,
        right_offset: usize,
        row_count: usize,
        row_stride_left: usize,
        row_stride_right: usize,
        limb_weights: Vec<E>,
        ring_dimension: usize,
    ) -> EqPairTensorFamily<E> {
        EqPairTensorFamily::new(
            left_offset,
            right_offset,
            E::one(),
            vec![
                EqPairTensorAxis::unit(ring_dimension, 1, 1),
                EqPairTensorAxis::dense(ring_dimension, 0, limb_weights),
                EqPairTensorAxis::unit(row_count, row_stride_left, row_stride_right),
            ],
        )
        .expect("valid response-norm family")
    }

    fn assert_response_norm_factor_matches_dense(
        point: &[E],
        families: &[EqPairTensorFamily<E>],
        output_len: usize,
        coefficient_count: usize,
    ) {
        let equality = OffsetEqWindow::new(point).expect("valid equality point");
        let dense = materialize_eq_tensor_left(&equality, families, output_len)
            .expect("dense response-norm table");
        let ResponseNormFactors {
            coefficient_weights: coefficients,
            lane_weights: lanes,
        } = factor_response_norm_weights(point, families, output_len, coefficient_count)
            .expect("factorization check")
            .expect("aligned geometry factors");
        let factored = (0..output_len)
            .map(|index| lanes[index / coefficient_count] * coefficients[index % coefficient_count])
            .collect::<Vec<_>>();
        assert_eq!(factored, dense);
    }

    #[test]
    fn response_norm_direct_and_gram_factors_match_dense_for_multiple_units() {
        let ring_dimension = 8;
        let coefficient_count = 4;
        let row_stride_left = ring_dimension * 3;
        let row_stride_right = ring_dimension;
        let fold_basis = E::from_u64(5);
        let direct_first = E::from_u64(17);
        let direct_limb_weights = vec![
            direct_first,
            direct_first * fold_basis,
            direct_first * fold_basis * fold_basis,
        ];
        let gram_limb_weights = vec![E::from_u64(19), E::from_u64(23), E::from_u64(29)];
        let point = (0..7)
            .map(|index| E::from_u64(31 + 7 * index as u64))
            .collect::<Vec<_>>();

        for limb_weights in [direct_limb_weights, gram_limb_weights] {
            let families = vec![
                response_norm_family(
                    0,
                    0,
                    2,
                    row_stride_left,
                    row_stride_right,
                    limb_weights.clone(),
                    ring_dimension,
                ),
                response_norm_family(
                    2 * row_stride_left,
                    2 * row_stride_right,
                    2,
                    row_stride_left,
                    row_stride_right,
                    limb_weights,
                    ring_dimension,
                ),
            ];
            assert_response_norm_factor_matches_dense(&point, &families, 96, coefficient_count);
        }
    }

    #[test]
    fn response_norm_factorization_falls_back_for_misaligned_ring_blocks() {
        let point = (0..7)
            .map(|index| E::from_u64(37 + 3 * index as u64))
            .collect::<Vec<_>>();
        let family =
            response_norm_family(0, 0, 2, 12, 6, vec![E::from_u64(41), E::from_u64(43)], 6);
        assert!(
            factor_response_norm_weights(&point, std::slice::from_ref(&family), 24, 4)
                .expect("well-formed fallback geometry")
                .is_none()
        );
        let equality = OffsetEqWindow::new(&point).unwrap();
        assert!(materialize_eq_tensor_left(&equality, &[family], 24).is_ok());
    }

    #[test]
    fn reduced_response_norm_merge_adds_the_sparse_coefficients_in_place() {
        let relation = (0..8).map(|index| extension(7 + index)).collect::<Vec<_>>();
        let response_norm = (0..6)
            .map(|index| {
                if index % 3 == 0 {
                    E::zero()
                } else {
                    extension(31 + index)
                }
            })
            .collect::<Vec<_>>();
        let mut expected = relation.clone();
        for (index, weight) in response_norm.iter().copied().enumerate() {
            if !weight.is_zero() {
                *expected
                    .get_mut(index)
                    .expect("bounded response-norm index") += weight;
            }
        }

        let mut compiled = CompiledStage2Weights {
            response_norm: None,
            ordinary: RelationWeightDescription::ReducedEvaluations {
                evaluations: relation,
                live_len: 6,
            },
            linear: Vec::new(),
            public: Vec::new(),
            recomposed_et: None,
            binary: None,
        };
        compiled
            .add_response_norm_weights(response_norm)
            .expect("response-norm table fits reduced relation table");

        let RelationWeightDescription::ReducedEvaluations { evaluations, .. } = compiled.ordinary
        else {
            panic!("reduced weights remain reduced");
        };
        assert_eq!(evaluations, expected);
        assert!(compiled.linear.is_empty());
    }

    #[test]
    fn quotient_response_norm_merges_into_the_sorted_sparse_linear_weights() {
        let factorization = RelationWeightFactorization::new(
            vec![extension(1), extension(2)],
            vec![extension(3), extension(4)],
        )
        .expect("valid factorization");
        let prior = vec![(5, extension(9)), (1, extension(10))];
        let response_norm = vec![E::zero(), extension(11), E::zero(), extension(12)];
        let mut expected = prior.clone();
        expected.extend(
            response_norm
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, weight)| !weight.is_zero()),
        );
        expected.sort_unstable_by_key(|(index, _)| *index);

        let mut compiled = CompiledStage2Weights {
            response_norm: None,
            ordinary: RelationWeightDescription::QuotientFactored(factorization),
            linear: prior,
            public: Vec::new(),
            recomposed_et: None,
            binary: None,
        };
        compiled
            .add_response_norm_weights(response_norm)
            .expect("sparse route remains valid");
        assert_eq!(compiled.linear, expected);
    }

    #[test]
    fn raw_quotient_response_norm_fallback_builds_its_addend_without_a_binary_term() {
        let mut compiled = CompiledStage2Weights {
            response_norm: None,
            ordinary: RelationWeightDescription::QuotientFactored(
                RelationWeightFactorization::new(
                    vec![extension(1), extension(2)],
                    vec![extension(3), extension(4)],
                )
                .expect("valid factorization"),
            ),
            linear: Vec::new(),
            public: Vec::new(),
            recomposed_et: None,
            binary: None,
        };
        let response_norm = vec![extension(5), E::zero(), extension(6), extension(7)];
        compiled
            .add_response_norm_weights(response_norm.clone())
            .expect("sparse route remains valid");
        let digits = vec![3, -2, 1, -4];
        let witness = PackedSignedDigits::from_i8_digits_auto(digits.clone());
        let additional = compiled
            .take_additional_terms(witness.len(), digits.len())
            .expect("a raw fold builds its addend")
            .expect("response-norm weights need the addend");
        let expected = response_norm
            .iter()
            .zip(&digits)
            .map(|(weight, &digit)| *weight * E::from_i64(i64::from(digit)))
            .sum::<E>();
        assert_eq!(additional.input_claim(witness.view()), expected);
    }

    #[test]
    fn reduced_response_norm_rejects_a_table_larger_than_its_relation_weights() {
        let mut compiled = CompiledStage2Weights {
            response_norm: None,
            ordinary: RelationWeightDescription::ReducedEvaluations {
                evaluations: vec![extension(1); 2],
                live_len: 2,
            },
            linear: Vec::new(),
            public: Vec::new(),
            recomposed_et: None,
            binary: None,
        };
        assert!(matches!(
            compiled.add_response_norm_weights(vec![extension(2); 3]),
            Err(AkitaError::Internal(_))
        ));
    }
}
