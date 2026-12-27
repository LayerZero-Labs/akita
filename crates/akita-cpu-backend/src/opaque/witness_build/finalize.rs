use super::assembly::GroupFoldedOpening;
use super::builder::CpuRecursiveWitnessBuilder;
use super::compression_emission::{
    emit_packed_negative_binary, negative_digit_count, quotient_digits,
};
use super::compression_witness::{CompressionSourceId, CompressionWitnessMaterialization};
use super::prepared_openings::OpeningDigits;
use super::relation_quotient::{compute_multi_group_relation_quotient, RelationQuotientOutput};
use crate::kernels::linear::decompose_commit_blocks_into;
use crate::opaque::RecursiveWitnessFlat;
use crate::opaque::{OperationCtx, RuntimeRingSwitchProveBackend};
use crate::protocol::validate_chunked_witness_cfg;
#[cfg(feature = "response-model-diagnostics")]
use crate::sources::witness_coeffs::{CoeffView, WitnessCoeffs};
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_error::AkitaError;
use akita_params::{
    dispatch_for_field, r_decomp_levels, CommitmentRingDims, CommittedGroupParams,
    CompressionWitnessSpan, GadgetDigits, PackedNegativeBinary, RingRole, WitnessCoeffBound,
    WitnessLayout, WitnessUnitLayout,
};
use akita_serialization::AkitaSerialize;
use akita_types::{
    emit_witness_e_planes, emit_witness_t_planes, DigitBlocks, RingRelationInstance, RingVec,
};
use jolt_field::{CanonicalEncoding, Field, Ring};
use std::sync::Arc;

/// Consumer-owned per-group inputs retained for recursive witness construction.
pub(crate) struct RingRelationGroupWitness<F: Field + CanonicalEncoding> {
    fold: crate::opaque::CpuAcceptedFold<F>,
    e_hat: Arc<OpeningDigits>,
    folded_opening: GroupFoldedOpening<F>,
    inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
    role_dims: CommitmentRingDims,
}

impl<F: Field + CanonicalEncoding> RingRelationGroupWitness<F> {
    pub(crate) fn from_parts(
        fold: crate::opaque::CpuAcceptedFold<F>,
        e_hat: Arc<OpeningDigits>,
        e_folded: Arc<RingVec<F>>,
        inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
        role_dims: CommitmentRingDims,
    ) -> Self {
        Self {
            fold,
            e_hat,
            folded_opening: akita_types::OpeningFamily::EvaluationTrace(e_folded),
            inner_relation,
            role_dims,
        }
    }

    pub(crate) fn from_coefficient_packing_parts(
        fold: crate::opaque::CpuAcceptedFold<F>,
        e_hat: Arc<OpeningDigits>,
        product: crate::arithmetic::coefficient_packing_fold::CoefficientPackingFoldProduct<F>,
        inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
        role_dims: CommitmentRingDims,
    ) -> Self {
        Self {
            fold,
            e_hat,
            folded_opening: akita_types::OpeningFamily::SubringCoefficientPacking(product),
            inner_relation,
            role_dims,
        }
    }

    fn role_dims(&self) -> CommitmentRingDims {
        self.role_dims
    }

    fn ensure_role_dim<const D: usize>(&self, role: RingRole) -> Result<(), AkitaError> {
        let expected = self.role_dims.dim_for(role);
        if D != expected {
            return Err(AkitaError::Internal(format!(
                "ring relation witness role {role:?} expects d={expected}, requested D={D}"
            )));
        }
        match role {
            RingRole::Inner => {
                self.fold.ensure_ring_dim::<D>()?;
                if let akita_types::OpeningFamily::EvaluationTrace(e_folded) = &self.folded_opening
                {
                    if !e_folded.can_decode_vec(D) {
                        return Err(AkitaError::Internal(format!(
                            "folded E row width mismatch: expected {D}, actual {}",
                            e_folded.coeff_len(),
                        )));
                    }
                }
            }
            RingRole::Opening if self.e_hat.digit_stride() != D => {
                return Err(AkitaError::Internal(format!(
                    "E digit stride mismatch: expected {D}, actual {}",
                    self.e_hat.digit_stride(),
                )));
            }
            RingRole::Opening | RingRole::Outer => {}
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) enum RelationDQuotientWitness<F: Field> {
    QuotientLift(Arc<RingVec<F>>),
    ReducedEvaluation,
}

/// Opaque consumer handle for all private ring-relation construction state.
pub(crate) struct RingRelationWitness<F: Field + CanonicalEncoding> {
    groups: Vec<RingRelationGroupWitness<F>>,
    d_quotients: RelationDQuotientWitness<F>,
    compression: Option<Arc<CompressionWitnessMaterialization<F>>>,
    /// D hiding randomness the opening payload was computed with.
    d_randomness: Vec<i8>,
    #[cfg(feature = "projected-l2")]
    inner_image_shift: Option<F>,
}

impl<F: Field + CanonicalEncoding> RingRelationWitness<F> {
    pub(crate) fn from_groups(
        groups: Vec<RingRelationGroupWitness<F>>,
        d_quotients: RelationDQuotientWitness<F>,
        compression: Option<Arc<CompressionWitnessMaterialization<F>>>,
    ) -> Self {
        Self {
            groups,
            d_quotients,
            compression,
            d_randomness: Vec::new(),
            #[cfg(feature = "projected-l2")]
            inner_image_shift: None,
        }
    }

    /// Attach the D hiding randomness the opening payload was computed with.
    pub(crate) fn with_d_randomness(mut self, d_randomness: Vec<i8>) -> Self {
        self.d_randomness = d_randomness;
        self
    }

    /// Attach the sent `T_T` of the consumed commitment's inner-image digits
    /// ([`crate::opaque::ValidatedRecursiveWitnessPlan::inner_image_shift`]).
    #[cfg(feature = "projected-l2")]
    pub(crate) fn with_inner_image_shift(mut self, inner_image_shift: Option<F>) -> Self {
        self.inner_image_shift = inner_image_shift;
        self
    }
}

pub(crate) struct CpuRecursiveWitnessUnitPlan<'a> {
    unit: &'a WitnessUnitLayout,
    num_positions_per_block: usize,
    num_digits_inner: usize,
    fold_digits: GadgetDigits,
    expected_chunks: usize,
    shifts_response: bool,
}

impl<'a> CpuRecursiveWitnessUnitPlan<'a> {
    fn new(
        unit: &'a WitnessUnitLayout,
        num_positions_per_block: usize,
        num_digits_inner: usize,
        fold_digits: GadgetDigits,
        expected_chunks: usize,
        shifts_response: bool,
    ) -> Result<Self, AkitaError> {
        if num_positions_per_block == 0
            || num_digits_inner == 0
            || fold_digits.num_digits == 0
            || expected_chunks == 0
            || unit.chunk_index() >= expected_chunks
        {
            return Err(AkitaError::Internal(
                "recursive witness unit has malformed Z geometry".into(),
            ));
        }
        Ok(Self {
            unit,
            num_positions_per_block,
            num_digits_inner,
            fold_digits,
            expected_chunks,
            shifts_response,
        })
    }

    pub(in crate::opaque) fn chunk_index(&self) -> usize {
        self.unit.chunk_index()
    }
    pub(in crate::opaque) fn range(&self) -> core::ops::Range<usize> {
        self.unit.z_range()
    }
    pub(in crate::opaque) fn num_positions_per_block(&self) -> usize {
        self.num_positions_per_block
    }
    pub(in crate::opaque) fn num_digits_inner(&self) -> usize {
        self.num_digits_inner
    }
    /// The fold digits `ẑ` the unit's `z` decomposes into
    /// ([`CommittedGroupParams::fold_digits`]).
    pub(in crate::opaque) fn fold_digits(&self) -> GadgetDigits {
        self.fold_digits
    }
    pub(in crate::opaque) fn expected_chunks(&self) -> usize {
        self.expected_chunks
    }
    /// Whether the unit's `ẑ` decomposes `z + T·1` for the shift `T` the
    /// response picks ([`akita_params::choose_response_shift`]).
    pub(in crate::opaque) fn shifts_response(&self) -> bool {
        self.shifts_response
    }
}

pub(crate) struct PreparedRingSwitchGroup<F: Field + CanonicalEncoding> {
    pub(crate) params: akita_params::GroupOpenPhaseParams,
    pub(crate) role_dims: CommitmentRingDims,
    pub(crate) e_hat: Arc<OpeningDigits>,
    pub(crate) t_hat: DigitBlocks,
    /// Slice-major B hiding randomness of the consumed commitment.
    pub(crate) outer_randomness: Vec<i8>,
    /// Block-major native-A rows: `[block][A row][coefficient]`.
    pub(crate) inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
    pub(crate) folded_opening: GroupFoldedOpening<F>,
    pub(crate) fold: crate::opaque::CpuAcceptedFold<F>,
}

#[derive(Clone, Copy)]
enum WitnessTailEvent {
    Quotient {
        row_index: usize,
    },
    Compression {
        source: CompressionSourceId,
        map_index: usize,
    },
    /// Digits of one integer quotient row: `row_index` among the prover's
    /// rows, `layout_index` among the layout's rows.
    IntegerQuotient {
        row_index: usize,
        layout_index: usize,
    },
}

enum PreparedWitnessTail<F: Field> {
    QuotientLift(RelationQuotientOutput<F>),
    ReducedEvaluation,
}

#[cfg(test)]
std::thread_local! {
    static QUOTIENT_DECOMPOSITION_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_quotient_decomposition_calls() {
    QUOTIENT_DECOMPOSITION_CALLS.set(0);
}

#[cfg(test)]
pub(crate) fn quotient_decomposition_calls() -> usize {
    QUOTIENT_DECOMPOSITION_CALLS.get()
}

#[cfg(feature = "response-model-diagnostics")]
fn integer_range_l2_sq(witness: &WitnessCoeffs, range: std::ops::Range<usize>) -> u128 {
    // A witness is indexed by `usize`, while each i16 square is at most 2^30.
    // Consequently this sum cannot overflow u128 on a supported host, even
    // for the largest addressable witness.
    let squares = |values: &mut dyn Iterator<Item = i16>| {
        values.fold(0u128, |sum, value| {
            let magnitude = u128::from(value.unsigned_abs());
            sum + magnitude * magnitude
        })
    };
    match witness {
        WitnessCoeffs::Packed(digits) => squares(
            &mut digits
                .view()
                .slice(range)
                .expect("diagnostic range comes from the witness layout")
                .iter()
                .map(i16::from),
        ),
        WitnessCoeffs::I16(cells) => {
            squares(&mut cells.view().iter().skip(range.start).take(range.len()))
        }
    }
}

#[cfg(feature = "response-model-diagnostics")]
fn trace_witness_source_moments(
    witness: &WitnessCoeffs,
    layout: &WitnessLayout,
    lp: &CommittedGroupParams,
) {
    if !tracing::enabled!(
        target: "akita_prover::protocol::fold_response_model",
        tracing::Level::INFO
    ) {
        return;
    }

    let mut z_coeffs = 0usize;
    let mut e_coeffs = 0usize;
    let mut t_coeffs = 0usize;
    let mut z_l2_sq = 0u128;
    let mut e_l2_sq = 0u128;
    let mut t_l2_sq = 0u128;
    for unit in layout.units() {
        for (range, coeffs, energy) in [
            (unit.z_range(), &mut z_coeffs, &mut z_l2_sq),
            (unit.e_range(), &mut e_coeffs, &mut e_l2_sq),
            (unit.t_range(), &mut t_coeffs, &mut t_l2_sq),
        ] {
            *coeffs += range.len();
            *energy += integer_range_l2_sq(witness, range);
        }
    }

    let mut r_coeffs = 0usize;
    let mut r_l2_sq = 0u128;
    for row in layout.r_rows() {
        let range = row.range();
        r_coeffs += range.len();
        r_l2_sq += integer_range_l2_sq(witness, range);
    }
    // The integer quotient rows are counted with the quotient tail.
    for row in layout.integer_quotient_rows() {
        let range = row.range().start..row.range().end;
        r_coeffs += range.len();
        r_l2_sq += integer_range_l2_sq(witness, range);
    }

    let mut compression_coeffs = 0usize;
    let mut compression_l2_sq = 0u128;
    for layer in layout.compression_layers() {
        for (_, span) in layer.f_spans() {
            let range = span.range();
            compression_coeffs += range.len();
            compression_l2_sq += integer_range_l2_sq(witness, range);
        }
        let range = layer.h_span().range();
        compression_coeffs += range.len();
        compression_l2_sq += integer_range_l2_sq(witness, range);
    }

    let alignment_coeffs = layout
        .compression_alignment_ranges()
        .iter()
        .map(std::ops::Range::len)
        .sum::<usize>();
    let classified_coeffs =
        z_coeffs + e_coeffs + t_coeffs + r_coeffs + compression_coeffs + alignment_coeffs;
    debug_assert_eq!(classified_coeffs, witness.len());
    let source_l2_sq = z_l2_sq + e_l2_sq + t_l2_sq + r_l2_sq + compression_l2_sq;

    tracing::info!(
        target: "akita_prover::protocol::fold_response_model",
        source_coeffs = witness.len(),
        source_l2_sq,
        z_coeffs,
        z_l2_sq,
        e_coeffs,
        e_l2_sq,
        t_coeffs,
        t_l2_sq,
        r_coeffs,
        r_l2_sq,
        compression_coeffs,
        compression_l2_sq,
        alignment_coeffs,
        log_basis_inner = lp.inner().digits.log_basis,
        log_basis_outer = lp.outer().digits.log_basis,
        log_basis_open = lp.open().digits.log_basis,
        num_digits_inner = lp.inner().digits.num_digits,
        num_digits_outer = lp.outer().digits.num_digits,
        num_digits_open = lp.open().digits.num_digits,
        num_digits_fold = lp.num_digits_fold(),
        d_a = lp.role_dims().d_a(),
        d_b = lp.role_dims().d_b(),
        d_d = lp.role_dims().d_d(),
        compressed = lp.payload_mode.is_compressed(),
        "recursive witness source moments"
    );
}

/// Emit one physical `[Z | E | T]` ownership unit directly into packed
/// storage; the response shift its `ẑ` decomposes with, when it shifts.
fn build_witness_unit<F: Field + CanonicalEncoding>(
    out: &mut CpuRecursiveWitnessBuilder,
    unit: &WitnessUnitLayout,
    group: &PreparedRingSwitchGroup<F>,
    fold_digits: GadgetDigits,
    num_claims: usize,
    expected_chunks: usize,
    shifts_response: bool,
) -> Result<Option<i128>, AkitaError> {
    let response_shift = {
        let _span = tracing::info_span!("ring_switch_emit_native_a_segments").entered();
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            group.role_dims.d_a(),
            |D_G| {
                let plan = CpuRecursiveWitnessUnitPlan::new(
                    unit,
                    group.params.num_positions_per_block(),
                    group.params.num_digits_inner(),
                    fold_digits,
                    expected_chunks,
                    shifts_response,
                )?;
                if plan.expected_chunks() != group.fold.manifest_num_chunks() {
                    return Err(AkitaError::Internal(
                        "recursive witness unit disagrees with the accepted manifest".into(),
                    ));
                }
                group.fold.emit_z_planes::<D_G>(&plan, out)
            }
        )?
    };
    {
        let _span = tracing::info_span!("ring_switch_emit_e_segments").entered();
        let opening_width = unit.e_geometry().physical_coefficient_width();
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Opening),
            F,
            group.role_dims.d_d(),
            |D_D| match group.e_hat.as_ref() {
                OpeningDigits::I8(digits) => emit_witness_e_planes::<D_D, i8>(
                    out,
                    unit,
                    opening_width,
                    num_claims,
                    group.params.num_digits_open(),
                    digits,
                    group.params.num_live_blocks(),
                ),
                OpeningDigits::I16(digits) => emit_witness_e_planes::<D_D, i16>(
                    out,
                    unit,
                    opening_width,
                    num_claims,
                    group.params.num_digits_open(),
                    digits,
                    group.params.num_live_blocks(),
                ),
            }
        )?;
    }
    {
        let _span = tracing::info_span!("ring_switch_emit_t_segments").entered();
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            group.role_dims.d_a(),
            |D_A| {
                dispatch_for_field!(
                    ProtocolDispatchSlot::Role(RingRole::Outer),
                    F,
                    group.role_dims.d_b(),
                    |D_B| {
                        emit_witness_t_planes::<D_A, D_B>(
                            out,
                            unit,
                            num_claims,
                            group.params.a_rows_len(),
                            group.params.num_digits_outer(),
                            &group.t_hat,
                            group.params.num_live_blocks(),
                        )
                    }
                )
            }
        )?;
    }
    Ok(response_shift)
}

/// Build the witness vector `w` from the ring-relation witness.
///
/// This is the first half of the ring switch: it computes `r` and assembles
/// `w` as a flat recursive witness. The resulting `w` is D-agnostic and can be
/// committed at any supported ring dimension by the recursive commitment path.
///
/// `coeff_bound` is `lp`'s witness bound at its predecessor's
/// ([`akita_params::FoldSchedule::witness_coeff_abs`]): it sizes the store
/// and certifies the finished witness.
///
/// # Errors
///
/// Returns an error if the ring-relation witness is missing prover-side data.
#[tracing::instrument(skip_all, name = "cpu_recursive_witness_build")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(crate) fn cpu_recursive_witness_build<F, O, B>(
    instance: &RingRelationInstance<F>,
    witness: RingRelationWitness<F>,
    opening_ctx: &OperationCtx<'_, F, O>,
    ring_switch_ctx: &OperationCtx<'_, F, B>,
    lp: &CommittedGroupParams,
    coeff_bound: WitnessCoeffBound,
    commitment_ring_dimension: usize,
    binding: crate::opaque::OperationBinding,
) -> Result<crate::opaque::OpaqueRecursiveWitness, AkitaError>
where
    F: Field + CanonicalEncoding + Ring + AkitaSerialize,
    O: RuntimeRingSwitchProveBackend<F>
        + crate::opaque::RuntimeFoldRelationBackend<F>
        + crate::opaque::FoldHandleBackend<F, AcceptedFold = crate::opaque::CpuAcceptedFold<F>>,
    B: RuntimeRingSwitchProveBackend<F>,
{
    let opening_batch = instance.opening_batch();
    let RingRelationWitness {
        groups,
        d_quotients,
        compression,
        d_randomness,
        #[cfg(feature = "projected-l2")]
        inner_image_shift,
    } = witness;
    if groups.len() != opening_batch.num_groups() {
        return Err(AkitaError::InvalidInput(
            "ring-switch witness count does not match opening batch".to_string(),
        ));
    }
    lp.validate_opening_batch(opening_batch)?;
    #[cfg(feature = "projected-l2")]
    if inner_image_shift.is_some()
        && (opening_batch.num_groups() != 1
            || opening_batch.group_layout(0)?.num_polynomials() != 1)
    {
        return Err(AkitaError::Internal(
            "a shifted inner-image segment spans more than one commitment source".into(),
        ));
    }
    let mut owned = Vec::with_capacity(groups.len());
    for (group_index, group) in groups.into_iter().enumerate() {
        let group_lp = lp.group_params(opening_batch, group_index)?;
        let group_dims = lp.group_role_dims(opening_batch, group_index)?;
        if group.role_dims() != group_dims {
            return Err(AkitaError::Internal(format!(
                "ring-switch witness group {group_index} role dimensions differ from the level"
            )));
        }
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            group_dims.d_a(),
            |D_G| group.ensure_role_dim::<D_G>(RingRole::Inner)
        )?;
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Opening),
            F,
            group_dims.d_d(),
            |D_G| group.ensure_role_dim::<D_G>(RingRole::Opening)
        )?;
        let RingRelationGroupWitness {
            fold,
            e_hat,
            folded_opening,
            inner_relation,
            ..
        } = group;
        let polynomial_count = opening_batch.group_layout(group_index)?.num_polynomials();
        if inner_relation.ring_dimension() != group_dims.d_a() {
            return Err(AkitaError::Internal(format!(
                "inner-relation ring dimension mismatch: expected {}, actual {}",
                group_dims.d_a(),
                inner_relation.ring_dimension(),
            )));
        }
        let inner_rows_by_polynomial = inner_relation.rows();
        if inner_rows_by_polynomial.len() != polynomial_count {
            return Err(AkitaError::InvalidSize {
                expected: polynomial_count,
                actual: inner_rows_by_polynomial.len(),
            });
        }
        let expected_rings_per_polynomial = group_lp
            .num_live_blocks()
            .checked_mul(group_lp.a_rows_len())
            .ok_or_else(|| AkitaError::Internal("commitment hint row count overflow".into()))?;
        if inner_rows_by_polynomial.is_empty() {
            return Err(AkitaError::Internal(
                "prepared ring-switch group has no inner coefficient row".into(),
            ));
        }
        let block_count =
            akita_error::checked::product([polynomial_count, group_lp.num_live_blocks()])
                .ok_or_else(|| {
                    AkitaError::Internal("commitment hint block count overflow".into())
                })?;
        akita_error::checked::product([
            polynomial_count,
            expected_rings_per_polynomial,
            group_dims.d_a(),
        ])
        .ok_or_else(|| AkitaError::Internal("commitment hint coefficient count overflow".into()))?;
        let t_hat = dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            group_dims.d_a(),
            |D_G| {
                dispatch_for_field!(
                    ProtocolDispatchSlot::Role(RingRole::Outer),
                    F,
                    group_dims.d_b(),
                    |D_B| {
                        let mut blocks = Vec::with_capacity(block_count);
                        for rows in inner_rows_by_polynomial {
                            let typed_rows = rows.as_ring_slice::<D_G>().map_err(|_| {
                                AkitaError::Internal(
                                    "commitment hint row ring storage is invalid".into(),
                                )
                            })?;
                            if typed_rows.len() != expected_rings_per_polynomial {
                                return Err(AkitaError::Internal(format!(
                                    "commitment hint row count mismatch: expected \
                                     {expected_rings_per_polynomial}, actual {}",
                                    typed_rows.len(),
                                )));
                            }
                            blocks.extend(typed_rows.chunks_exact(group_lp.a_rows_len()));
                        }
                        let (depth, log_basis) =
                            (group_lp.num_digits_outer(), group_lp.log_basis_outer());
                        #[cfg_attr(not(feature = "projected-l2"), expect(unused_mut))]
                        let mut t_hat =
                            decompose_commit_blocks_into::<F, D_G, D_B>(&blocks, depth, log_basis)?;
                        // The predecessor's B stage shifted these digits by
                        // the same rule. Decomposing `x̄ + T_T` instead can
                        // wrap modulo `q`, so they are rebuilt and checked.
                        #[cfg(feature = "projected-l2")]
                        if let Some(sent) = inner_image_shift {
                            let shift = crate::projected_l2::shift_field_planes::<F, D_B>(
                                t_hat.typed_planes_mut::<D_B>()?,
                                depth,
                                log_basis,
                            )?;
                            if shift != sent {
                                return Err(AkitaError::Internal(
                                    "rebuilt inner-image digits carry a shift other than the \
                                     sent one"
                                        .into(),
                                ));
                            }
                        }
                        Ok(t_hat)
                    }
                )
            }
        )?;
        let outer_randomness = inner_relation.outer_randomness().to_vec();
        let expected_randomness = group_lp
            .profile
            .derive_slice_geometry()?
            .total_blinding_cols()?
            .checked_mul(group_dims.d_b())
            .ok_or_else(|| AkitaError::Internal("B randomness length overflow".into()))?;
        if outer_randomness.len() != expected_randomness {
            return Err(AkitaError::Internal(
                "consumed commitment's B randomness disagrees with its profile".into(),
            ));
        }
        owned.push(PreparedRingSwitchGroup {
            params: group_lp,
            role_dims: group_dims,
            e_hat,
            t_hat,
            outer_randomness,
            inner_relation,
            folded_opening,
            fold,
        });
    }
    validate_chunked_witness_cfg(lp)?;
    for group_index in 0..opening_batch.num_groups() {
        let group_dims = lp.group_role_dims(opening_batch, group_index)?;
        let opening = instance.group_openings().get(group_index).ok_or_else(|| {
            AkitaError::Internal("validated ring-switch instance opening group is missing".into())
        })?;
        if let Ok(ring_multiplier_point) = opening.evaluation_trace_multiplier_point() {
            dispatch_for_field!(
                ProtocolDispatchSlot::Role(RingRole::Inner),
                F,
                group_dims.d_a(),
                |D_G| ring_multiplier_point.ensure_ring_dim::<D_G>()
            )?;
        }
    }
    let witness_layout = instance.segment_layout(lp, None)?;

    // Relation quotient `r`: each group owns a native consistency/A/B
    // block, while the level owns the shared D tail. One trailing witness
    // segment carries all quotient rows in canonical relation order.
    let tail = match (lp.ring_relation_mode, d_quotients) {
        (
            akita_params::RingRelationMode::QuotientLift,
            RelationDQuotientWitness::QuotientLift(d_quotients),
        ) => PreparedWitnessTail::QuotientLift(compute_multi_group_relation_quotient::<F, O, B>(
            opening_ctx,
            ring_switch_ctx,
            lp,
            opening_batch,
            &owned,
            instance.group_openings(),
            instance.extension_degree(),
            &d_quotients,
            instance.rhs(),
            compression.as_deref(),
        )?),
        (
            akita_params::RingRelationMode::ReducedEvaluation,
            RelationDQuotientWitness::ReducedEvaluation,
        ) => PreparedWitnessTail::ReducedEvaluation,
        _ => {
            return Err(AkitaError::Internal(
                "prepared witness tail family differs from the ring relation mode".into(),
            ))
        }
    };

    let mut out = {
        let _span = tracing::info_span!("ring_switch_allocate_output").entered();
        CpuRecursiveWitnessBuilder::new(witness_layout.live_coeff_len(), coeff_bound)?
    };
    let shifts_response = lp
        .projected_l2
        .as_ref()
        .is_some_and(|form| form.shifts.response);
    let mut response_shift = None;
    for unit in witness_layout.units() {
        let group_index = unit.group_index();
        let _span = tracing::info_span!(
            "ring_switch_emit_witness_unit",
            group_index,
            chunk_index = unit.chunk_index()
        )
        .entered();
        let group_layout = opening_batch.group_layout(group_index)?;
        let unit_shift = build_witness_unit::<F>(
            &mut out,
            unit,
            &owned[group_index],
            lp.fold_digits(&owned[group_index].params),
            group_layout.num_polynomials(),
            witness_layout.num_chunks_for_group(group_index),
            shifts_response,
        )?;
        // The level's checks admit a shift on one group of one chunk.
        if unit_shift.is_some() && response_shift.is_some() {
            return Err(AkitaError::Internal(
                "a shifted response spans several witness units".into(),
            ));
        }
        response_shift = response_shift.or(unit_shift);
    }
    let compression_flip = match (
        lp.projected_l2
            .as_ref()
            .is_some_and(|form| form.shifts.compression_flip),
        compression.as_deref(),
    ) {
        (false, _) => None,
        (true, Some(compression)) => Some(choose_compression_flip(&witness_layout, compression)?),
        (true, None) => {
            return Err(AkitaError::Internal(
                "a projected L2 flip bit on a level without compression material".into(),
            ))
        }
    };
    {
        let _span = tracing::info_span!("ring_switch_emit_tail").entered();
        match tail {
            PreparedWitnessTail::QuotientLift(r) => emit_witness_tail(
                &mut out,
                &witness_layout,
                &r,
                r_decomp_levels::<F>(lp.open().digits.log_basis),
                lp.open().digits.log_basis,
                compression.as_deref(),
                compression_flip == Some(true),
            )?,
            PreparedWitnessTail::ReducedEvaluation if compression_flip.is_some() => {
                return Err(AkitaError::UnsupportedSchedule(
                    "a projected L2 flip bit under reduced evaluation".into(),
                ))
            }
            PreparedWitnessTail::ReducedEvaluation => {
                emit_reduced_witness_tail(&mut out, &witness_layout, compression.as_deref())?
            }
        }
        emit_witness_randomness(&mut out, &witness_layout, &owned, &d_randomness)?;
    }
    let expected = witness_layout.live_coeff_len();
    if out.position() > expected {
        return Err(AkitaError::Internal(format!(
            "recursive witness writer exceeded its extent: expected {expected}, actual {}",
            out.position(),
        )));
    }
    let out = out.finish()?;
    #[cfg(test)]
    let out = super::alignment_gap_tests::fill_alignment_gaps(out, &witness_layout)?;
    #[cfg(feature = "response-model-diagnostics")]
    trace_witness_source_moments(&out, &witness_layout, lp);
    let mut handle = crate::opaque::CpuWitnessHandle::from_cpu(
        RecursiveWitnessFlat::from_witness_layout(out, &witness_layout, coeff_bound)?,
        commitment_ring_dimension,
        binding,
    )?;
    handle.response_shift = response_shift;
    handle.compression_flip = compression_flip;
    Ok(handle)
}

/// Decompose a centered response row, shifted by `shift`, into its fold
/// digits `ẑ`: every plane but the last holds a balanced digit of radix
/// `2^log_basis`, and the last holds the remaining carry, so
/// `z + shift = Σ_k 2^(k·log_basis)·ẑ_k` exactly. For a value in the balanced
/// range of `out.len()` digits the carry is the balanced top digit. Returns
/// whether every digit fits the digit type `T`; a digit that does not is
/// truncated, and the caller rejects the row.
///
/// `log_basis` lies in `1..=31` whenever there are two or more planes, and
/// `|shift| < 2^62`.
#[must_use]
pub(crate) fn decompose_response_planes<T, const D: usize>(
    centered: &[i32; D],
    out: &mut [[T; D]],
    log_basis: u32,
    shift: i64,
) -> bool
where
    T: Copy + From<i8> + TryFrom<i64>,
{
    let Some((top, low)) = out.split_last_mut() else {
        return true;
    };
    let mut carry = centered.map(|c| i64::from(c) + shift);
    let mut fits = true;
    let mut store = |digit: &mut T, value: i64| {
        let cell = T::try_from(value);
        fits &= cell.is_ok();
        *digit = cell.unwrap_or_else(|_| T::from(value as i8));
    };
    if !low.is_empty() {
        debug_assert!((1..=31).contains(&log_basis));
        // A shifted `i32` input stays within `i64` at every step: each carry
        // is at most the previous one in magnitude.
        let half_b = 1i64 << (log_basis - 1);
        let b = half_b << 1;
        let mask = b - 1;
        for plane in low {
            for (digit, c) in plane.iter_mut().zip(&mut carry) {
                let d = *c & mask;
                let balanced = if d >= half_b { d - b } else { d };
                *c = (*c - balanced) >> log_basis;
                store(digit, balanced);
            }
        }
    }
    for (digit, c) in top.iter_mut().zip(carry) {
        store(digit, c);
    }
    fits
}

/// Decompose centered Z fold responses into `(position, commit_digit, fold_digit)` planes.
fn emit_witness_tail<F: Field + CanonicalEncoding>(
    out: &mut CpuRecursiveWitnessBuilder,
    layout: &WitnessLayout,
    r: &RelationQuotientOutput<F>,
    levels: usize,
    log_basis: u32,
    compression: Option<&CompressionWitnessMaterialization<F>>,
    flipped: bool,
) -> Result<(), AkitaError> {
    if layout.r_rows().len() != r.rows().len() || layout.quotient_depth() != Some(levels) {
        return Err(AkitaError::Internal(
            "quotient witness row count or depth differs from its layout".into(),
        ));
    }
    let decompose_params = BalancedDecomposePow2Params::new(levels, log_basis);
    let mut events = layout
        .r_rows()
        .iter()
        .enumerate()
        .map(|(row_index, row)| (row.range().start, WitnessTailEvent::Quotient { row_index }))
        .collect::<Vec<_>>();
    for layer in layout.compression_layers() {
        for (group_index, span) in layer.f_spans() {
            events.push((
                span.range().start,
                WitnessTailEvent::Compression {
                    source: CompressionSourceId::Outer {
                        group_index: *group_index,
                    },
                    map_index: layer.map_index(),
                },
            ));
        }
        events.push((
            layer.h_span().range().start,
            WitnessTailEvent::Compression {
                source: CompressionSourceId::Opening,
                map_index: layer.map_index(),
            },
        ));
    }
    // Integer quotient rows lie between the ordinary quotient rows and the
    // compression spans, so they take their place in the one sorted sequence.
    events.extend(integer_quotient_row_events(layout, r)?);
    events.sort_unstable_by_key(|(start, _)| *start);

    for (_, event) in events {
        match event {
            WitnessTailEvent::Quotient { row_index } => {
                #[cfg(test)]
                QUOTIENT_DECOMPOSITION_CALLS.with(|calls| calls.set(calls.get() + 1));
                let row = r.rows().get(row_index).ok_or_else(|| {
                    AkitaError::Internal(
                        "quotient witness tail event refers to a missing row".into(),
                    )
                })?;
                let row_layout = layout.r_rows().get(row_index).ok_or_else(|| {
                    AkitaError::Internal(
                        "quotient witness tail event refers to a missing row layout".into(),
                    )
                })?;
                let geometry = row_layout.geometry();
                if geometry != row.geometry() {
                    return Err(AkitaError::Internal(format!(
                        "quotient tail row geometry mismatch: expected {}, actual {}",
                        geometry.physical_coefficient_width(),
                        row.coeffs().len(),
                    )));
                }
                let range = row_layout.range();
                let digits = quotient_digits(row.coeffs(), row_layout, &decompose_params)?;
                out.write_at(range.start, &digits)?;
            }
            WitnessTailEvent::Compression { source, map_index } => {
                emit_compression_witness_event(
                    out,
                    layout,
                    compression.ok_or_else(|| {
                        AkitaError::Internal(
                            "quotient witness tail compression material is missing".into(),
                        )
                    })?,
                    source,
                    map_index,
                    flipped,
                )?;
            }
            WitnessTailEvent::IntegerQuotient {
                row_index,
                layout_index,
            } => {
                emit_integer_quotient_row(out, layout, r, row_index, layout_index, log_basis)?;
            }
        }
    }
    Ok(())
}

/// One tail event for every integer quotient row, keyed by the first cell the
/// layout gives the row.
///
/// # Errors
///
/// Returns an error when the rows differ from the layout in number, owner or
/// extent.
fn integer_quotient_row_events<F: Field + CanonicalEncoding>(
    layout: &WitnessLayout,
    r: &RelationQuotientOutput<F>,
) -> Result<Vec<(usize, WitnessTailEvent)>, AkitaError> {
    let row_layouts = layout.integer_quotient_rows();
    if row_layouts.len() != r.integer_rows().len() {
        return Err(AkitaError::Internal(
            "integer quotient row count differs from its layout".into(),
        ));
    }
    let mut events = Vec::with_capacity(row_layouts.len());
    for (row_index, row) in r.integer_rows().iter().enumerate() {
        let start = layout.k_coefficient_index(row.group_index(), row.a_row(), 0, 0)?;
        // Rows are matched by owner, so the two orders need not agree. With
        // equal counts and distinct owners every layout row is written once.
        let (layout_index, row_layout) = row_layouts
            .iter()
            .enumerate()
            .find(|(_, candidate)| {
                candidate.group_index() == row.group_index() && candidate.a_row() == row.a_row()
            })
            .ok_or_else(|| {
                AkitaError::Internal(format!(
                    "integer quotient row {row_index} has no cells in the layout"
                ))
            })?;
        if row_layout.range().start != start || row_layout.range().len() != row.digits().len() {
            return Err(AkitaError::Internal(format!(
                "integer quotient row {row_index} differs from its layout"
            )));
        }
        events.push((
            start,
            WitnessTailEvent::IntegerQuotient {
                row_index,
                layout_index,
            },
        ));
    }
    Ok(events)
}

/// Write the digits of one integer quotient row at the cells the layout gives
/// it: one contiguous write, digit plane 0 first.
///
/// # Errors
///
/// Returns an error when the event names a missing row or a row whose extent
/// differs from its layout, and the errors of the writer.
fn emit_integer_quotient_row<F: Field + CanonicalEncoding>(
    out: &mut CpuRecursiveWitnessBuilder,
    layout: &WitnessLayout,
    r: &RelationQuotientOutput<F>,
    row_index: usize,
    layout_index: usize,
    log_basis: u32,
) -> Result<(), AkitaError> {
    let row = r.integer_rows().get(row_index).ok_or_else(|| {
        AkitaError::Internal("integer quotient tail event refers to a missing row".into())
    })?;
    let row_layout = layout
        .integer_quotient_rows()
        .get(layout_index)
        .ok_or_else(|| {
            AkitaError::Internal(
                "integer quotient tail event refers to a missing row layout".into(),
            )
        })?;
    let range = row_layout.range();
    if range.len() != row.digits().len() {
        return Err(AkitaError::Internal(format!(
            "integer quotient row {row_index} differs from its layout"
        )));
    }
    // With no fault set the copy holds the row's own digits.
    #[cfg(any(test, feature = "false-claim-test-seam"))]
    {
        let mut digits = row.digits().to_vec();
        crate::arithmetic::small_modulus_relation::quotient_digit_fault::apply_digit_fault(
            row_index,
            &mut digits,
            row_layout.ring_dimension(),
            log_basis,
        )?;
        out.write_at(range.start, &digits)?;
    }
    #[cfg(not(any(test, feature = "false-claim-test-seam")))]
    {
        let _ = log_basis;
        out.write_at(range.start, row.digits())?;
    }
    Ok(())
}

fn emit_compression_witness_event<F: Field + CanonicalEncoding>(
    out: &mut CpuRecursiveWitnessBuilder,
    layout: &WitnessLayout,
    compression: &CompressionWitnessMaterialization<F>,
    source: CompressionSourceId,
    map_index: usize,
    flipped: bool,
) -> Result<(), AkitaError> {
    let (span, packed) = compression_span_digits(layout, compression, source, map_index)?;
    emit_packed_negative_binary(
        |offset, digits| out.write_at(offset, digits),
        span,
        packed,
        flipped,
    )
}

/// The flip bit `f` of a projected-L2 level's compression digits `I_C`:
/// `1` exactly when more than half of the cells hold `−1`, so the committed
/// cells hold at most `⌊|I_C|/2⌋` of them (`specs/projected-l2-norm-check.md`,
/// Protocol: shifts and flip bits).
fn choose_compression_flip<F: Field + CanonicalEncoding>(
    layout: &WitnessLayout,
    compression: &CompressionWitnessMaterialization<F>,
) -> Result<bool, AkitaError> {
    let (mut negative, mut cells) = (0usize, 0usize);
    for layer in layout.compression_layers() {
        let sources = layer
            .f_spans()
            .iter()
            .map(|(group_index, _)| CompressionSourceId::Outer {
                group_index: *group_index,
            })
            .chain(std::iter::once(CompressionSourceId::Opening));
        for source in sources {
            let (span, packed) =
                compression_span_digits(layout, compression, source, layer.map_index())?;
            negative += negative_digit_count(packed);
            cells += span.range().len();
        }
    }
    Ok(negative > cells / 2)
}

/// The witness span and packed digits of one compression source at one map.
fn compression_span_digits<'a, F: Field + CanonicalEncoding>(
    layout: &'a WitnessLayout,
    compression: &'a CompressionWitnessMaterialization<F>,
    source: CompressionSourceId,
    map_index: usize,
) -> Result<(&'a CompressionWitnessSpan, &'a PackedNegativeBinary), AkitaError> {
    let layer = layout.compression_layers().get(map_index).ok_or_else(|| {
        AkitaError::Internal("compression witness event refers to a missing layout layer".into())
    })?;
    let span = match source {
        CompressionSourceId::Outer { group_index } => layer
            .f_spans()
            .iter()
            .find_map(|(candidate, span)| (*candidate == group_index).then_some(span))
            .ok_or_else(|| {
                AkitaError::Internal(
                    "outer compression witness event refers to a missing group span".into(),
                )
            })?,
        CompressionSourceId::Opening => layer.h_span(),
    };
    let packed = compression
        .source(source)?
        .witness()
        .stages()
        .get(map_index)
        .ok_or_else(|| {
            AkitaError::Internal(
                "compression witness event refers to a missing packed stage".into(),
            )
        })?;
    Ok((span, packed))
}

/// Write every group's B randomness and the D randomness into the randomness
/// section of the layout.
fn emit_witness_randomness<F: Field + CanonicalEncoding>(
    out: &mut CpuRecursiveWitnessBuilder,
    layout: &WitnessLayout,
    groups: &[PreparedRingSwitchGroup<F>],
    d_randomness: &[i8],
) -> Result<(), AkitaError> {
    let randomness = layout.randomness();
    for (group_index, group) in groups.iter().enumerate() {
        if randomness.outer(group_index).len() != group.outer_randomness.len() {
            return Err(AkitaError::Internal(
                "B randomness disagrees with its witness span".into(),
            ));
        }
    }
    // The writer takes spans in physical order, which is relation order (the
    // final group first), not group order.
    for (group_index, range) in randomness.outer_spans() {
        let group = groups.get(*group_index).ok_or_else(|| {
            AkitaError::Internal("B randomness span names a missing group".into())
        })?;
        out.write_at(range.start, &group.outer_randomness)?;
    }
    let range = randomness.opening();
    if range.len() != d_randomness.len() {
        return Err(AkitaError::Internal(
            "D randomness disagrees with its witness span".into(),
        ));
    }
    if !range.is_empty() {
        out.write_at(range.start, d_randomness)?;
    }
    Ok(())
}

fn emit_reduced_witness_tail<F: Field + CanonicalEncoding>(
    out: &mut CpuRecursiveWitnessBuilder,
    layout: &WitnessLayout,
    compression: Option<&CompressionWitnessMaterialization<F>>,
) -> Result<(), AkitaError> {
    if !layout.r_rows().is_empty() || layout.quotient_depth().is_some() {
        return Err(AkitaError::Internal(
            "reduced witness tail unexpectedly contains quotient rows or depth".into(),
        ));
    }
    if !layout.integer_quotient_rows().is_empty() {
        return Err(AkitaError::Internal(
            "reduced witness tail cannot carry integer quotient rows".into(),
        ));
    }
    for layer in layout.compression_layers() {
        let compression = compression.ok_or_else(|| {
            AkitaError::Internal("reduced witness tail compression material is missing".into())
        })?;
        for (group_index, _) in layer.f_spans() {
            emit_compression_witness_event(
                out,
                layout,
                compression,
                CompressionSourceId::Outer {
                    group_index: *group_index,
                },
                layer.map_index(),
                false,
            )?;
        }
        emit_compression_witness_event(
            out,
            layout,
            compression,
            CompressionSourceId::Opening,
            layer.map_index(),
            false,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod integer_quotient_tail_tests {
    use super::*;
    use crate::arithmetic::small_modulus_relation::quotient_digit_fault::{
        with_false_quotient_digit, QuotientDigitFault,
    };
    use crate::arithmetic::small_modulus_relation::IntegerQuotientRow;
    use crate::opaque::RelationQuotientRow;
    use akita_config::{proof_optimized::fp128::DenseMultiChunk as Cfg, CommitmentConfig};
    use akita_params::{
        RelationRowGeometry, SmallCommitPrime, WitnessIntegerQuotientRowLayout,
        WitnessQuotientRowLayout,
    };
    use jolt_field::Zero;

    type F = <Cfg as CommitmentConfig>::Field;

    /// Integer quotient rows whose cells lie between two quotient rows, handed
    /// over in the reverse of their address order, are written where the
    /// layout puts them and the writer sees increasing addresses only.
    #[test]
    fn integer_quotient_rows_are_written_in_address_order() {
        const D: usize = 4;
        const LOG_BASIS: u32 = 3;
        const K_DEPTH: usize = 2;
        let levels = r_decomp_levels::<F>(LOG_BASIS);
        let r_len = levels * D;
        let k_len = K_DEPTH * D;
        let geometry = RelationRowGeometry::native(D).expect("row geometry");
        let prime = SmallCommitPrime::try_new(12_289).expect("prime");
        let depth = std::num::NonZeroUsize::new(K_DEPTH).expect("nonzero depth");

        // Cells: quotient row 0, integer rows of A rows 0 and 1, quotient row 1.
        let k_start = r_len;
        let second_r_start = k_start + 2 * k_len;
        let layout = WitnessLayout::new_for_test(
            Vec::new(),
            vec![
                WitnessQuotientRowLayout::new_for_test(geometry, 0..r_len),
                WitnessQuotientRowLayout::new_for_test(
                    geometry,
                    second_r_start..second_r_start + r_len,
                ),
            ],
            levels,
        )
        .with_integer_quotient_rows_for_test(vec![
            WitnessIntegerQuotientRowLayout::new_for_test(
                0,
                0,
                1,
                prime,
                depth,
                D,
                k_start..k_start + k_len,
            ),
            WitnessIntegerQuotientRowLayout::new_for_test(
                0,
                1,
                2,
                prime,
                depth,
                D,
                k_start + k_len..k_start + 2 * k_len,
            ),
        ]);

        let first: Vec<i8> = vec![1, -2, 3, 0, 0, 1, -1, 2];
        let second: Vec<i8> = vec![-4, 3, 0, 1, 2, 0, -3, 1];
        let zero_row = RelationQuotientRow::new(geometry, vec![F::zero(); D]).expect("zero row");
        let r = RelationQuotientOutput::with_integer_rows_for_test(
            vec![zero_row.clone(), zero_row],
            vec![
                IntegerQuotientRow::new(0, 1, second.clone()),
                IntegerQuotientRow::new(0, 0, first.clone()),
            ],
        );

        let mut out = CpuRecursiveWitnessBuilder::new(
            layout.live_coeff_len(),
            WitnessCoeffBound::HalfOpen(4),
        )
        .expect("writer");
        emit_witness_tail::<F>(&mut out, &layout, &r, levels, LOG_BASIS, None, false)
            .expect("tail with integer quotient rows is written in address order");
        assert_eq!(out.position(), second_r_start + r_len);
        let digits = out
            .finish()
            .expect("packed tail")
            .into_packed()
            .unwrap()
            .decode();
        assert_eq!(&digits[k_start..k_start + k_len], first.as_slice());
        assert_eq!(
            &digits[k_start + k_len..k_start + 2 * k_len],
            second.as_slice()
        );

        // A row the layout does not hold is still refused.
        let stray = RelationQuotientOutput::with_integer_rows_for_test(
            vec![
                RelationQuotientRow::new(geometry, vec![F::zero(); D]).expect("zero row"),
                RelationQuotientRow::new(geometry, vec![F::zero(); D]).expect("zero row"),
            ],
            vec![
                IntegerQuotientRow::new(0, 0, first.clone()),
                IntegerQuotientRow::new(0, 2, second),
            ],
        );
        let mut out = CpuRecursiveWitnessBuilder::new(
            layout.live_coeff_len(),
            WitnessCoeffBound::HalfOpen(4),
        )
        .expect("writer");
        let refused =
            emit_witness_tail::<F>(&mut out, &layout, &stray, levels, LOG_BASIS, None, false);
        assert!(refused.is_err());
    }

    const FAULT_D: usize = 4;
    const FAULT_LOG_BASIS: u32 = 3;
    const FAULT_K_DEPTH: usize = 2;
    /// Honest digits of integer quotient rows 0 and 1, every digit in [-4, 4).
    const FAULT_ROWS: [[i8; FAULT_K_DEPTH * FAULT_D]; 2] =
        [[1, -2, 3, 0, 0, 1, -1, 2], [-4, 3, 0, 1, 2, 0, -3, 1]];

    /// A tail of two zero quotient rows with the two integer quotient rows of
    /// one group between them: the layout, the rows, the quotient depth and
    /// the first cell of the integer rows.
    fn tail_with_two_integer_rows() -> (WitnessLayout, RelationQuotientOutput<F>, usize, usize) {
        let levels = r_decomp_levels::<F>(FAULT_LOG_BASIS);
        let r_len = levels * FAULT_D;
        let k_len = FAULT_K_DEPTH * FAULT_D;
        let geometry = RelationRowGeometry::native(FAULT_D).expect("row geometry");
        let prime = SmallCommitPrime::try_new(12_289).expect("prime");
        let depth = std::num::NonZeroUsize::new(FAULT_K_DEPTH).expect("nonzero depth");
        let k_start = r_len;
        let second_r_start = k_start + 2 * k_len;
        let layout = WitnessLayout::new_for_test(
            Vec::new(),
            vec![
                WitnessQuotientRowLayout::new_for_test(geometry, 0..r_len),
                WitnessQuotientRowLayout::new_for_test(
                    geometry,
                    second_r_start..second_r_start + r_len,
                ),
            ],
            levels,
        )
        .with_integer_quotient_rows_for_test(vec![
            WitnessIntegerQuotientRowLayout::new_for_test(
                0,
                0,
                1,
                prime,
                depth,
                FAULT_D,
                k_start..k_start + k_len,
            ),
            WitnessIntegerQuotientRowLayout::new_for_test(
                0,
                1,
                2,
                prime,
                depth,
                FAULT_D,
                k_start + k_len..k_start + 2 * k_len,
            ),
        ]);
        let zero_row =
            RelationQuotientRow::new(geometry, vec![F::zero(); FAULT_D]).expect("zero row");
        let r = RelationQuotientOutput::with_integer_rows_for_test(
            vec![zero_row.clone(), zero_row],
            vec![
                IntegerQuotientRow::new(0, 0, FAULT_ROWS[0].to_vec()),
                IntegerQuotientRow::new(0, 1, FAULT_ROWS[1].to_vec()),
            ],
        );
        (layout, r, levels, k_start)
    }

    /// Witness level, not proof level: a false digit inside the balanced range
    /// is written into the packed witness at the cell of the named row, every
    /// other digit is the honest one, and the store of the opening width
    /// accepts it. What a verifier does with such a witness is not shown here.
    #[test]
    fn false_quotient_digit_within_range_is_written_into_the_witness() {
        let (layout, r, levels, k_start) = tail_with_two_integer_rows();
        let k_len = FAULT_K_DEPTH * FAULT_D;
        let fault = QuotientDigitFault::WithinRange {
            row: 1,
            digit: 1,
            coefficient: 2,
        };
        let (written, taken) = with_false_quotient_digit(fault, || {
            let mut out = CpuRecursiveWitnessBuilder::new(
                layout.live_coeff_len(),
                WitnessCoeffBound::HalfOpen(4),
            )?;
            emit_witness_tail::<F>(&mut out, &layout, &r, levels, FAULT_LOG_BASIS, None, false)?;
            out.finish()
        });
        let digits = written
            .expect("a false digit inside the range fits the store")
            .into_packed()
            .unwrap()
            .decode();
        // Row 1, plane 1, coefficient 2 is digit 6 of the row: -3 becomes -2.
        let mut expected = FAULT_ROWS[1];
        expected[6] = -2;
        assert_eq!(taken, Some([-3, -2]));
        assert_eq!(&digits[k_start..k_start + k_len], FAULT_ROWS[0].as_slice());
        assert_eq!(
            &digits[k_start + k_len..k_start + 2 * k_len],
            expected.as_slice()
        );

        // Nothing stays set: the same tail is written with its honest digits.
        let mut out = CpuRecursiveWitnessBuilder::new(
            layout.live_coeff_len(),
            WitnessCoeffBound::HalfOpen(4),
        )
        .expect("writer");
        emit_witness_tail::<F>(&mut out, &layout, &r, levels, FAULT_LOG_BASIS, None, false)
            .expect("honest tail");
        let digits = out
            .finish()
            .expect("packed tail")
            .into_packed()
            .unwrap()
            .decode();
        assert_eq!(&digits[k_start..k_start + k_len], FAULT_ROWS[0].as_slice());
        assert_eq!(
            &digits[k_start + k_len..k_start + 2 * k_len],
            FAULT_ROWS[1].as_slice()
        );
    }

    /// Witness level, not proof level: in a store whose width is the opening
    /// basis, a digit raised by the basis has no encoding, and the store
    /// refuses the witness when it is finished. A store wider than the opening
    /// basis by two bits or more holds such a digit; that case is not built
    /// here.
    #[test]
    fn quotient_digit_raised_by_the_basis_does_not_fit_a_store_of_the_opening_width() {
        let (layout, r, levels, _) = tail_with_two_integer_rows();
        let fault = QuotientDigitFault::OutOfRange {
            row: 0,
            digit: 0,
            coefficient: 1,
        };
        let (finished, taken) = with_false_quotient_digit(fault, || {
            let mut out = CpuRecursiveWitnessBuilder::new(
                layout.live_coeff_len(),
                WitnessCoeffBound::HalfOpen(4),
            )?;
            emit_witness_tail::<F>(&mut out, &layout, &r, levels, FAULT_LOG_BASIS, None, false)?;
            out.finish()
        });
        // Row 0, plane 0, coefficient 1: -2 becomes 6, outside [-4, 4).
        assert_eq!(taken, Some([-2, 6]));
        assert!(matches!(finished, Err(AkitaError::InvalidInput(_))));
    }
}
