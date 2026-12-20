use std::num::NonZeroUsize;

use akita_error::AkitaError;

use super::{
    align_witness_offset, collect_quotient_rows, witness_range, CompressionWitnessLayerLayout,
    CompressionWitnessSpan, RelationQuotientLayout, WitnessIntegerQuotientRowLayout,
    WitnessQuotientRowLayout, WitnessRandomnessLayout, WitnessTailShape,
};
use crate::layout::integer_quotient::IntegerQuotientRows;
use crate::{
    CommittedGroupParams, CompressionMapPlan, RelationRhsLayout, RelationRowFamily,
    RelationRowGeometry, RelationWitnessGeometry, RingRelationMode, COMPRESSION_MAP_COUNT,
};

/// Quotient witness state required to construct one canonical witness layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationQuotientPlan {
    /// Lifted relations carry quotient rows at a nonzero decomposition depth.
    QuotientLift { quotient_depth: NonZeroUsize },
    /// Reduced relations carry no quotient metadata or rows.
    ReducedEvaluation,
}

impl RelationQuotientPlan {
    /// Construct checked quotient-lift state.
    pub fn quotient_lift(quotient_depth: usize) -> Result<Self, AkitaError> {
        let quotient_depth = NonZeroUsize::new(quotient_depth).ok_or_else(|| {
            AkitaError::InvalidSetup("quotient-lift depth must be nonzero".into())
        })?;
        Ok(Self::QuotientLift { quotient_depth })
    }

    /// Construct the canonical plan for a committed parameter set and field width.
    pub fn for_field_bits(
        params: &CommittedGroupParams,
        field_bits: u32,
    ) -> Result<Self, AkitaError> {
        match params.ring_relation_mode {
            RingRelationMode::QuotientLift => {
                Self::quotient_lift(crate::sis::compute_num_digits_field_width(
                    field_bits,
                    params.open().digits.log_basis,
                ))
            }
            RingRelationMode::ReducedEvaluation => Ok(Self::ReducedEvaluation),
        }
    }

    fn validate_mode(self, mode: RingRelationMode) -> Result<(), AkitaError> {
        if matches!(
            (self, mode),
            (Self::QuotientLift { .. }, RingRelationMode::QuotientLift)
                | (Self::ReducedEvaluation, RingRelationMode::ReducedEvaluation)
        ) {
            Ok(())
        } else {
            Err(AkitaError::InvalidSetup(
                "witness quotient plan disagrees with the authenticated relation mode".into(),
            ))
        }
    }

    fn quotient_depth(self) -> Option<NonZeroUsize> {
        match self {
            Self::QuotientLift { quotient_depth } => Some(quotient_depth),
            Self::ReducedEvaluation => None,
        }
    }
}

pub(super) struct MaterializedWitnessTail {
    pub(super) compression_layers: Vec<CompressionWitnessLayerLayout>,
    pub(super) compression_alignment_ranges: Vec<std::ops::Range<usize>>,
    pub(super) relation_quotients: RelationQuotientLayout,
    pub(super) integer_quotients: Vec<WitnessIntegerQuotientRowLayout>,
    pub(super) randomness: WitnessRandomnessLayout,
    pub(super) tail_shape: WitnessTailShape,
    pub(super) end: usize,
}

/// One integer quotient row to place in the tail: the digits of the integer
/// quotient of one A row of a small-modulus group.
#[derive(Debug, Clone, Copy)]
struct IntegerQuotientPlacement {
    group_index: usize,
    a_row: usize,
    relation_row: usize,
    rows: IntegerQuotientRows,
    ring_dimension: usize,
}

impl IntegerQuotientPlacement {
    /// Cells of the row: one digit plane of `ring_dimension` coefficients for
    /// each digit.
    fn len(self) -> Result<usize, AkitaError> {
        self.rows
            .depth
            .get()
            .checked_mul(self.ring_dimension)
            .ok_or_else(|| AkitaError::InvalidSetup("witness K width overflow".into()))
    }
}

/// Owner of one hiding-randomness span in the witness tail.
#[derive(Clone, Copy)]
enum RandomnessOwner {
    /// Slice-major B randomness of one relation group.
    Outer { group_index: usize },
    /// Randomness of the level-shared D image.
    Opening,
}

trait TailSink: Sized {
    type Output;

    fn prepare_quotient_rows(&mut self, row_count: usize);
    fn place_integer_quotient_row(
        &mut self,
        row: IntegerQuotientPlacement,
    ) -> Result<(), AkitaError>;
    fn align(&mut self, alignment: usize, overflow: &'static str) -> Result<(), AkitaError>;
    fn place_f_span(
        &mut self,
        group_index: usize,
        map: CompressionMapPlan,
    ) -> Result<(), AkitaError>;
    fn place_h_span(&mut self, map: CompressionMapPlan) -> Result<(), AkitaError>;
    fn place_quotient_row(
        &mut self,
        row_index: usize,
        geometry: RelationRowGeometry,
        quotient_depth: NonZeroUsize,
        width_overflow: &'static str,
        range_overflow: &'static str,
    ) -> Result<(), AkitaError>;
    fn record_f_quotient_row(&mut self, group_index: usize, row_index: usize);
    fn place_randomness(&mut self, owner: RandomnessOwner, len: usize) -> Result<(), AkitaError>;
    fn finish_compression_layer(
        &mut self,
        map_index: usize,
        h_quotient_row: Option<usize>,
        plan: RelationQuotientPlan,
    ) -> Result<(), AkitaError>;
    fn finish(self, start: usize, plan: RelationQuotientPlan) -> Result<Self::Output, AkitaError>;
}

struct MaterializingTailSink {
    cursor: usize,
    tail_shape: WitnessTailShape,
    compression_layers: Vec<CompressionWitnessLayerLayout>,
    compression_alignment_ranges: Vec<std::ops::Range<usize>>,
    quotient_rows: Vec<Option<WitnessQuotientRowLayout>>,
    integer_quotient_rows: Vec<WitnessIntegerQuotientRowLayout>,
    current_f_spans: Vec<(usize, CompressionWitnessSpan)>,
    current_f_quotient_rows: Vec<(usize, usize)>,
    current_h_span: Option<CompressionWitnessSpan>,
    randomness: WitnessRandomnessLayout,
}

impl MaterializingTailSink {
    fn new(start: usize) -> Self {
        Self {
            cursor: start,
            tail_shape: WitnessTailShape::default(),
            compression_layers: Vec::new(),
            compression_alignment_ranges: Vec::new(),
            quotient_rows: Vec::new(),
            integer_quotient_rows: Vec::new(),
            current_f_spans: Vec::new(),
            current_f_quotient_rows: Vec::new(),
            current_h_span: None,
            randomness: WitnessRandomnessLayout::default(),
        }
    }
}

impl TailSink for MaterializingTailSink {
    type Output = MaterializedWitnessTail;

    fn prepare_quotient_rows(&mut self, row_count: usize) {
        self.quotient_rows = vec![None; row_count];
    }

    fn place_integer_quotient_row(
        &mut self,
        row: IntegerQuotientPlacement,
    ) -> Result<(), AkitaError> {
        let range = witness_range(self.cursor, row.len()?, "witness K range overflow")?;
        self.tail_shape.push_len(range.len())?;
        self.cursor = range.end;
        self.integer_quotient_rows
            .push(WitnessIntegerQuotientRowLayout {
                group_index: row.group_index,
                a_row: row.a_row,
                relation_row: row.relation_row,
                prime: row.rows.prime,
                depth: row.rows.depth,
                ring_dimension: row.ring_dimension,
                range,
            });
        Ok(())
    }

    fn align(&mut self, alignment: usize, overflow: &'static str) -> Result<(), AkitaError> {
        let aligned = align_witness_offset(self.cursor, alignment, overflow)?;
        self.tail_shape.push_align(alignment)?;
        if aligned != self.cursor {
            self.compression_alignment_ranges.push(self.cursor..aligned);
            self.cursor = aligned;
        }
        Ok(())
    }

    fn place_f_span(
        &mut self,
        group_index: usize,
        map: CompressionMapPlan,
    ) -> Result<(), AkitaError> {
        let len = map.padded_digit_count();
        let range = witness_range(self.cursor, len, "witness F range overflow")?;
        self.tail_shape.push_len(len)?;
        self.cursor = range.end;
        self.current_f_spans
            .push((group_index, CompressionWitnessSpan { map, range }));
        Ok(())
    }

    fn place_h_span(&mut self, map: CompressionMapPlan) -> Result<(), AkitaError> {
        let len = map.padded_digit_count();
        let range = witness_range(self.cursor, len, "witness H range overflow")?;
        self.tail_shape.push_len(len)?;
        self.cursor = range.end;
        self.current_h_span = Some(CompressionWitnessSpan { map, range });
        Ok(())
    }

    fn place_quotient_row(
        &mut self,
        row_index: usize,
        geometry: RelationRowGeometry,
        quotient_depth: NonZeroUsize,
        width_overflow: &'static str,
        range_overflow: &'static str,
    ) -> Result<(), AkitaError> {
        let len = quotient_depth
            .get()
            .checked_mul(geometry.physical_coefficient_width())
            .ok_or_else(|| AkitaError::InvalidSetup(width_overflow.into()))?;
        let range = witness_range(self.cursor, len, range_overflow)?;
        self.tail_shape.push_len(len)?;
        self.cursor = range.end;
        let slot = self.quotient_rows.get_mut(row_index).ok_or_else(|| {
            AkitaError::InvalidSetup("witness quotient row index is invalid".into())
        })?;
        *slot = Some(WitnessQuotientRowLayout { geometry, range });
        Ok(())
    }

    fn record_f_quotient_row(&mut self, group_index: usize, row_index: usize) {
        self.current_f_quotient_rows.push((group_index, row_index));
    }

    fn place_randomness(&mut self, owner: RandomnessOwner, len: usize) -> Result<(), AkitaError> {
        let range = witness_range(self.cursor, len, "witness randomness range overflow")?;
        self.tail_shape.push_len(len)?;
        self.cursor = range.end;
        match owner {
            RandomnessOwner::Outer { group_index } => {
                self.randomness.outer.push((group_index, range));
            }
            RandomnessOwner::Opening => self.randomness.opening = range,
        }
        Ok(())
    }

    fn finish_compression_layer(
        &mut self,
        map_index: usize,
        h_quotient_row: Option<usize>,
        plan: RelationQuotientPlan,
    ) -> Result<(), AkitaError> {
        let h_span = self.current_h_span.take().ok_or_else(|| {
            AkitaError::InvalidSetup("compression H witness span is missing".into())
        })?;
        let f_spans = std::mem::take(&mut self.current_f_spans);
        let canonical_f_quotient_rows = std::mem::take(&mut self.current_f_quotient_rows);
        if plan.quotient_depth().is_some() && canonical_f_quotient_rows.len() != f_spans.len() {
            return Err(AkitaError::InvalidSetup(
                "compression F quotient ownership disagrees with witness spans".into(),
            ));
        }
        let lifted = plan.quotient_depth().is_some();
        self.compression_layers.push(CompressionWitnessLayerLayout {
            map_index,
            f_spans,
            h_span,
            f_quotient_rows: lifted.then_some(canonical_f_quotient_rows),
            h_quotient_row,
        });
        Ok(())
    }

    fn finish(self, start: usize, plan: RelationQuotientPlan) -> Result<Self::Output, AkitaError> {
        if self.tail_shape.apply(start)? != self.cursor {
            return Err(AkitaError::Internal(
                "witness tail shape disagrees with materialized tail end".into(),
            ));
        }
        let relation_quotients = match plan {
            RelationQuotientPlan::QuotientLift { quotient_depth } => {
                RelationQuotientLayout::QuotientLift {
                    quotient_depth,
                    rows: collect_quotient_rows(self.quotient_rows, "witness")?,
                }
            }
            RelationQuotientPlan::ReducedEvaluation => RelationQuotientLayout::ReducedEvaluation,
        };
        Ok(MaterializedWitnessTail {
            compression_layers: self.compression_layers,
            compression_alignment_ranges: self.compression_alignment_ranges,
            relation_quotients,
            integer_quotients: self.integer_quotient_rows,
            randomness: self.randomness,
            tail_shape: self.tail_shape,
            end: self.cursor,
        })
    }
}

struct MeasuringTailSink {
    cursor: usize,
}

impl TailSink for MeasuringTailSink {
    type Output = usize;

    fn prepare_quotient_rows(&mut self, _row_count: usize) {}

    fn place_integer_quotient_row(
        &mut self,
        row: IntegerQuotientPlacement,
    ) -> Result<(), AkitaError> {
        self.cursor = witness_range(self.cursor, row.len()?, "witness K range overflow")?.end;
        Ok(())
    }

    fn align(&mut self, alignment: usize, overflow: &'static str) -> Result<(), AkitaError> {
        self.cursor = align_witness_offset(self.cursor, alignment, overflow)?;
        Ok(())
    }

    fn place_f_span(
        &mut self,
        _group_index: usize,
        map: CompressionMapPlan,
    ) -> Result<(), AkitaError> {
        self.cursor = witness_range(
            self.cursor,
            map.padded_digit_count(),
            "witness F range overflow",
        )?
        .end;
        Ok(())
    }

    fn place_h_span(&mut self, map: CompressionMapPlan) -> Result<(), AkitaError> {
        self.cursor = witness_range(
            self.cursor,
            map.padded_digit_count(),
            "witness H range overflow",
        )?
        .end;
        Ok(())
    }

    fn place_quotient_row(
        &mut self,
        _row_index: usize,
        geometry: RelationRowGeometry,
        quotient_depth: NonZeroUsize,
        width_overflow: &'static str,
        range_overflow: &'static str,
    ) -> Result<(), AkitaError> {
        let len = quotient_depth
            .get()
            .checked_mul(geometry.physical_coefficient_width())
            .ok_or_else(|| AkitaError::InvalidSetup(width_overflow.into()))?;
        self.cursor = witness_range(self.cursor, len, range_overflow)?.end;
        Ok(())
    }

    fn record_f_quotient_row(&mut self, _group_index: usize, _row_index: usize) {}

    fn place_randomness(&mut self, _owner: RandomnessOwner, len: usize) -> Result<(), AkitaError> {
        self.cursor = witness_range(self.cursor, len, "witness randomness range overflow")?.end;
        Ok(())
    }

    fn finish_compression_layer(
        &mut self,
        _map_index: usize,
        _h_quotient_row: Option<usize>,
        _plan: RelationQuotientPlan,
    ) -> Result<(), AkitaError> {
        Ok(())
    }

    fn finish(
        self,
        _start: usize,
        _plan: RelationQuotientPlan,
    ) -> Result<Self::Output, AkitaError> {
        Ok(self.cursor)
    }
}

pub(super) fn materialize(
    params: &CommittedGroupParams,
    relation_layout: &RelationRhsLayout,
    num_groups: usize,
    successor_a_alignment: usize,
    start: usize,
    plan: RelationQuotientPlan,
) -> Result<MaterializedWitnessTail, AkitaError> {
    resolve(
        params,
        relation_layout,
        num_groups,
        successor_a_alignment,
        start,
        plan,
        MaterializingTailSink::new(start),
    )
}

pub(super) fn measure(
    params: &CommittedGroupParams,
    relation_geometry: &RelationWitnessGeometry,
    num_groups: usize,
    successor_a_alignment: usize,
    start: usize,
    plan: RelationQuotientPlan,
) -> Result<usize, AkitaError> {
    resolve(
        params,
        relation_geometry.rhs_layout(),
        num_groups,
        successor_a_alignment,
        start,
        plan,
        MeasuringTailSink { cursor: start },
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve<S: TailSink>(
    params: &CommittedGroupParams,
    relation_layout: &RelationRhsLayout,
    num_groups: usize,
    successor_a_alignment: usize,
    start: usize,
    plan: RelationQuotientPlan,
    mut sink: S,
) -> Result<S::Output, AkitaError> {
    plan.validate_mode(params.ring_relation_mode)?;
    relation_layout.validate()?;
    let row_families = if plan.quotient_depth().is_some() {
        relation_layout.row_families()?
    } else {
        Vec::new()
    };
    let first_compression_row = row_families
        .iter()
        .position(|row| {
            matches!(
                row,
                RelationRowFamily::CompressionF { .. } | RelationRowFamily::CompressionH { .. }
            )
        })
        .unwrap_or(row_families.len());
    if let Some(quotient_depth) = plan.quotient_depth() {
        sink.prepare_quotient_rows(row_families.len());
        for (row_index, row) in row_families[..first_compression_row].iter().enumerate() {
            sink.place_quotient_row(
                row_index,
                row.geometry(),
                quotient_depth,
                "witness R width overflow",
                "witness R range overflow",
            )?;
        }
        // Integer quotient rows of small-modulus groups follow the ordinary
        // quotient rows, in relation-row order (group order, then A row).
        // They precede every compression span, so they lie under the ordinary
        // digit range and outside every negative-binary interval. A layout
        // without such a group places nothing here.
        for (relation_row, row) in row_families[..first_compression_row].iter().enumerate() {
            let RelationRowFamily::Inner {
                group_index,
                row: a_row,
                geometry,
            } = *row
            else {
                continue;
            };
            let Some(rows) = relation_layout
                .groups
                .iter()
                .find(|group| group.group_index == group_index)
                .and_then(|group| group.integer_quotient)
            else {
                continue;
            };
            sink.place_integer_quotient_row(IntegerQuotientPlacement {
                group_index,
                a_row,
                relation_row,
                rows,
                ring_dimension: geometry.polynomial_modulus_dimension(),
            })?;
        }
    } else if relation_layout
        .groups
        .iter()
        .any(|group| group.integer_quotient.is_some())
    {
        return Err(AkitaError::InvalidSetup(
            "a small-modulus group requires a quotient-lift relation".into(),
        ));
    }
    if !params.payload_mode.is_compressed() {
        place_randomness(relation_layout, &mut sink)?;
        return sink.finish(start, plan);
    }

    let relation_coefficient_block = relation_layout.relation_coefficient_block_len()?;
    sink.align(
        relation_coefficient_block,
        "compression witness alignment overflow",
    )?;
    for map_index in 0..COMPRESSION_MAP_COUNT {
        let mut layer_alignment =
            relation_layout.opening_compression_plan()?.maps()[map_index].ring_dimension();
        for relation_group_index in 0..num_groups {
            let (_, group_plan) = relation_layout.group_compression_plan(relation_group_index)?;
            layer_alignment = layer_alignment.max(group_plan.maps()[map_index].ring_dimension());
        }
        sink.align(layer_alignment, "compression layer alignment overflow")?;

        for relation_group_index in 0..num_groups {
            let (group_index, group_plan) =
                relation_layout.group_compression_plan(relation_group_index)?;
            sink.place_f_span(group_index, group_plan.maps()[map_index])?;
        }
        let h_map = relation_layout.opening_compression_plan()?.maps()[map_index];
        sink.place_h_span(h_map)?;

        let h_quotient_row = if let Some(quotient_depth) = plan.quotient_depth() {
            for relation_group_index in 0..num_groups {
                let row_index = first_compression_row
                    .checked_add(map_index * (num_groups + 1) + relation_group_index)
                    .ok_or_else(|| {
                        AkitaError::InvalidSetup("compression quotient index overflow".into())
                    })?;
                let row = *row_families.get(row_index).ok_or_else(|| {
                    AkitaError::InvalidSetup("compression F quotient row is missing".into())
                })?;
                let (group_index, geometry) = match row {
                    RelationRowFamily::CompressionF {
                        group_index,
                        map_index: row_map_index,
                        geometry,
                    } if row_map_index == map_index => (group_index, geometry),
                    _ => {
                        return Err(AkitaError::InvalidSetup(
                            "compression F quotient order disagrees with relation rows".into(),
                        ))
                    }
                };
                let (planned_group_index, _) =
                    relation_layout.group_compression_plan(relation_group_index)?;
                if group_index != planned_group_index {
                    return Err(AkitaError::InvalidSetup(
                        "compression F quotient group disagrees with its compression plan".into(),
                    ));
                }
                sink.place_quotient_row(
                    row_index,
                    geometry,
                    quotient_depth,
                    "compression quotient width overflow",
                    "compression quotient range overflow",
                )?;
                sink.record_f_quotient_row(group_index, row_index);
            }
            let h_quotient_row = first_compression_row
                .checked_add(map_index * (num_groups + 1) + num_groups)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("compression quotient index overflow".into())
                })?;
            let h_row = *row_families.get(h_quotient_row).ok_or_else(|| {
                AkitaError::InvalidSetup("compression H quotient row is missing".into())
            })?;
            let h_geometry = match h_row {
                RelationRowFamily::CompressionH {
                    map_index: row_map_index,
                    geometry,
                } if row_map_index == map_index => geometry,
                _ => {
                    return Err(AkitaError::InvalidSetup(
                        "compression H quotient order disagrees with relation rows".into(),
                    ))
                }
            };
            sink.place_quotient_row(
                h_quotient_row,
                h_geometry,
                quotient_depth,
                "compression quotient width overflow",
                "compression quotient range overflow",
            )?;
            Some(h_quotient_row)
        } else {
            None
        };
        sink.finish_compression_layer(map_index, h_quotient_row, plan)?;
    }
    place_randomness(relation_layout, &mut sink)?;
    sink.align(
        successor_a_alignment,
        "compression witness suffix alignment overflow",
    )?;
    sink.finish(start, plan)
}

/// Place the hiding-randomness section: every group's slice-major B
/// randomness in relation order, then the D randomness. Each nonempty span
/// starts at a multiple of its ring dimension, so its rings are whole relation
/// lanes. Clear layouts place nothing and keep every offset.
fn place_randomness<S: TailSink>(
    relation_layout: &RelationRhsLayout,
    sink: &mut S,
) -> Result<(), AkitaError> {
    for group in &relation_layout.groups {
        let len = group
            .blinding_cols
            .checked_mul(group.outer_slice_count.get())
            .and_then(|columns| columns.checked_mul(group.role_dims.d_b()))
            .ok_or_else(|| AkitaError::InvalidSetup("witness B randomness size overflow".into()))?;
        if len != 0 {
            sink.align(
                group.role_dims.d_b(),
                "witness randomness alignment overflow",
            )?;
            sink.place_randomness(
                RandomnessOwner::Outer {
                    group_index: group.group_index,
                },
                len,
            )?;
        }
    }
    let len = relation_layout
        .eval_blinding_cols
        .checked_mul(relation_layout.d_ring_dimension)
        .ok_or_else(|| AkitaError::InvalidSetup("witness D randomness size overflow".into()))?;
    if len != 0 {
        sink.align(
            relation_layout.d_ring_dimension,
            "witness randomness alignment overflow",
        )?;
        sink.place_randomness(RandomnessOwner::Opening, len)?;
    }
    Ok(())
}
