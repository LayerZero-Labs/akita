//! Admissibility checks of a projected-L2 level and the derivation of its
//! shape (`specs/projected-l2-norm-check.md`, Architecture).
//!
//! [`derive_shape`] runs every check the verifier can run on one level alone:
//! [`check_level`] runs those that do not read the level's Stage-2 round count
//! `ν`, and [`CheckedLevel::resolve`] those that do, which [`has_plan`] reads
//! as a verdict at one `ν`. Prover storage limits belong to prover admission,
//! and the filtered-draw pool-exhaustion limit needs the schedule's level
//! count.
//!
//! The lift budget and the cell-bound limit read each part's cell bound `X_j`
//! from [`CommittedGroupParams::projected_cell_bounds`], which needs the
//! predecessor's witness bound.

use super::shift::field_segment_weight_residue;
use super::{
    response_norm_bound, response_plane_sums, FieldSegmentShift, ProjectedCells, ProjectedL2Params,
    ProjectedL2Shape, ProjectedLayout, ProjectedPartShape, ProjectedPiece, ProjectedSquareSet,
    ResponsePlanes, ResponseShift,
};
use crate::layout::digit_math::isqrt_ceil;
use crate::signed_digit::balanced_digit_abs;
use crate::sis::decomposition_digits::checked_digit_series;
use crate::sis::SisKey;
use crate::{
    CommittedGroupParams, GadgetDigits, InnerCommitSecurityRoute, OpeningClaimsLayout,
    OpeningMethod, PhysicalL2NormProofShape, RelationQuotientPlan, RelationWitnessGeometry,
    SisModulusProfileId, WitnessLayout, MAX_PROJECTION_PARTS,
};
use akita_error::AkitaError;
use akita_projection::{
    ProjectionLayout, ProjectionPlan, FOUR_LAYER_MAX_NU_Z, MAX_NU_Z, MIN_NU_Z, Q128_MODULUS,
    Q64_MODULUS, TOPOLOGY_2L_4X_43_40, TOPOLOGY_3L_4X_43_43_40, TOPOLOGY_4L_4X_43_43_43_40,
};
use std::fmt::Display;
use std::ops::Range;

const MAX_CELL_ABS_BOUND: u32 = i32::MAX as u32;
/// Every integer of the verifier's square-sum and response-norm checks stays
/// below this.
const INTERMEDIATE_LIMIT: u128 = 1 << 127;

fn reject(detail: impl Display) -> AkitaError {
    AkitaError::InvalidSetup(format!("projected L2 level: {detail}"))
}

/// A refusal of [`CheckedLevel::resolve`]: the projection has no plan for the
/// level at its round count `ν`.
fn no_plan(detail: impl Display) -> AkitaError {
    AkitaError::UnsupportedSchedule(format!("projected L2 level: {detail}"))
}

/// The level's `I_Z`, `I_E` and `I_T`, each as its chunks' segments in
/// chunk order, which stored offsets address.
struct Segments {
    response: Vec<Range<usize>>,
    opening: Vec<Range<usize>>,
    inner_image: Vec<Range<usize>>,
}

/// Where a stored piece lies: its chunk, its offsets from that chunk's
/// segment start, and its cells' witness span.
struct Located {
    chunk: usize,
    offsets: Range<usize>,
    span: Range<usize>,
}

impl Segments {
    fn of(&self, cells: ProjectedCells) -> &[Range<usize>] {
        match cells {
            ProjectedCells::Response | ProjectedCells::ResponsePlane { .. } => &self.response,
            ProjectedCells::Opening => &self.opening,
            ProjectedCells::InnerImage => &self.inner_image,
        }
    }

    /// Cells of the segment of `cells`, over its chunks.
    fn len(&self, cells: ProjectedCells) -> usize {
        self.of(cells).iter().map(Range::len).sum()
    }

    /// The chunk whose segment holds offset `offset` of the segment of
    /// `cells`, and the offset of that chunk's segment.
    fn chunk_at(&self, cells: ProjectedCells, offset: usize) -> Option<(usize, usize)> {
        let mut base = 0usize;
        for (chunk, range) in self.of(cells).iter().enumerate() {
            let end = base.checked_add(range.len())?;
            if offset < end {
                return Some((chunk, base));
            }
            base = end;
        }
        None
    }

    /// Where `piece` lies, unless it leaves one chunk's segment.
    fn locate(&self, piece: &ProjectedPiece) -> Result<Located, AkitaError> {
        let (chunk, base) = self
            .chunk_at(piece.cells, piece.start)
            .ok_or_else(|| reject(format!("piece {piece:?} lies past its segment")))?;
        let range = self
            .of(piece.cells)
            .get(chunk)
            .ok_or_else(|| AkitaError::Internal("a located piece has no chunk".into()))?;
        let leaves = || {
            reject(format!(
                "piece {piece:?} does not lie in one chunk's segment"
            ))
        };
        let offsets = piece
            .start
            .checked_sub(base)
            .zip(piece.end.checked_sub(base))
            .map(|(start, end)| start..end)
            .filter(|offsets| offsets.start < offsets.end && offsets.end <= range.len())
            .ok_or_else(leaves)?;
        let span = range
            .start
            .checked_add(offsets.start)
            .zip(range.start.checked_add(offsets.end))
            .map(|(start, end)| start..end)
            .ok_or_else(leaves)?;
        Ok(Located {
            chunk,
            offsets,
            span,
        })
    }
}

/// The projection's layout of the stored `layout`.
const fn projection_layout(layout: ProjectedLayout) -> ProjectionLayout {
    match layout {
        ProjectedLayout::FourGroup => ProjectionLayout::FourGroup,
        ProjectedLayout::FourLayer => ProjectionLayout::FourLayer,
        ProjectedLayout::TwelveGroup => ProjectionLayout::TwelveGroup,
    }
}

/// Select the plan of one part in the level's `layout`. The one selection
/// both the lift-budget check and [`ProjectedL2Shape::projection_plan`] use;
/// [`ProjectedLayout::FourGroup`] selects as
/// [`ProjectionPlan::select_for_modulus`].
pub(super) fn select_plan(
    layout: ProjectedLayout,
    modulus: u128,
    domain_vars: usize,
    square_norm_cap: u128,
    cell_abs_bound: u32,
    honest_abort_bits: u32,
) -> Result<ProjectionPlan, AkitaError> {
    let domain_vars = u32::try_from(domain_vars)
        .map_err(|_| AkitaError::InvalidSetup("projection domain exceeds u32".into()))?;
    ProjectionPlan::select_with_layout(
        projection_layout(layout),
        modulus,
        domain_vars,
        square_norm_cap,
        u64::from(cell_abs_bound),
        honest_abort_bits,
    )
}

/// Run the level checks on `stored` and resolve the level's shape.
///
/// `domain_vars` is the level's Stage-2 round count `ν`,
/// `predecessor_coeff_abs` the predecessor's witness bound (`None` at the
/// root), and `successor_inner_image_shift` whether the successor shifts its
/// `t̂`, whose `T_T` this level's shift message carries.
pub(crate) fn derive_shape(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
    opening_batch: &OpeningClaimsLayout,
    extension_degree: usize,
    domain_vars: usize,
    predecessor_coeff_abs: Option<u64>,
    successor_inner_image_shift: bool,
) -> Result<ProjectedL2Shape, AkitaError> {
    let mut shape = check_level(
        lp,
        stored,
        opening_batch,
        extension_degree,
        predecessor_coeff_abs,
    )?
    .resolve(domain_vars)?;
    shape.successor_inner_image_shift = successor_inner_image_shift;
    Ok(shape)
}

/// A level that passes every check [`check_level`] runs, with what
/// [`Self::resolve`] reads and its witness energy.
pub(crate) struct CheckedLevel {
    layout: ProjectedLayout,
    modulus: u128,
    live_coeff_len: usize,
    witness_energy: u128,
    honest_witness_energy: u128,
    parts: Vec<PartPlanInputs>,
    square_sets: Vec<ProjectedSquareSet>,
    planes: ResponsePlanes,
    num_chunks: usize,
    cap_z2: u128,
    response_shift: Option<ResponseShift>,
    compression_flip: bool,
    opening_shift: Option<FieldSegmentShift>,
    inner_image_shift: Option<FieldSegmentShift>,
}

/// The live cells of a level outside its square sets, by what an honest
/// prover writes there.
#[derive(Clone, Copy)]
struct OtherCells {
    /// Relation-quotient digits, balanced digits of an opening radix.
    quotient_digits: u128,
    /// Compression digits, in `{−1, 0}`.
    compression_digits: u128,
    /// Every other live cell but the compression alignment, which the
    /// prover writes as zero.
    rest: u128,
}

impl OtherCells {
    /// `quotient_digit_abs²` for each quotient digit, one for each
    /// compression digit and `witness_abs²` for each of the rest. `None` on
    /// overflow.
    fn honest_energy(self, quotient_digit_abs: u128, witness_abs: u128) -> Option<u128> {
        quotient_digit_abs
            .checked_mul(quotient_digit_abs)?
            .checked_mul(self.quotient_digits)?
            .checked_add(self.compression_digits)?
            .checked_add(
                witness_abs
                    .checked_mul(witness_abs)?
                    .checked_mul(self.rest)?,
            )
    }
}

/// The number of cells in `ranges`. `None` on overflow.
fn cells_in(ranges: impl IntoIterator<Item = Range<usize>>) -> Option<u128> {
    ranges
        .into_iter()
        .try_fold(0u128, |sum, range| sum.checked_add(range.len() as u128))
}

/// The inputs of one part's projection plan other than the round count `ν`.
#[derive(Clone, Copy)]
struct PartPlanInputs {
    square_norm_cap: u128,
    cell_abs_bound: u32,
    honest_abort_bits: u32,
}

impl PartPlanInputs {
    /// The inputs are in the range [`ProjectionPlan::select_for_modulus`]
    /// accepts.
    fn check(self, modulus: u128) -> Result<(), AkitaError> {
        ProjectionPlan::check_inputs(
            modulus,
            self.square_norm_cap,
            u64::from(self.cell_abs_bound),
            self.honest_abort_bits,
        )
    }
}

/// Run the level checks on `stored` that do not read the level's Stage-2
/// round count `ν`, which its successor's ring raises when wider than the
/// padded next witness.
pub(crate) fn check_level(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
    opening_batch: &OpeningClaimsLayout,
    extension_degree: usize,
    predecessor_coeff_abs: Option<u64>,
) -> Result<CheckedLevel, AkitaError> {
    // The retry and the integer messages are clear-mode only, and B's and
    // D's radii cover only the message columns.
    if lp.eval_blinding_cols != 0 {
        return Err(reject("the level masks its opening"));
    }
    if lp.own_group().profile.blinding_cols != 0 {
        return Err(reject("the level blinds its inner image"));
    }
    // Precommitted and setup-prefix A keys are L∞ by construction.
    if !lp.precommitted_groups().is_empty() || lp.setup_prefix().is_some() {
        return Err(reject(
            "the level opens a precommitted or setup-prefix group",
        ));
    }
    // On several chunks the shifted caps and `T_max` would size one chunk's
    // response, and `ê` and `t̂` are one segment per chunk, where a field
    // segment's shift and its Stage 2 correction cover one span
    // (`FieldSegmentShift`).
    if lp.witness_chunk.num_chunks > 1 {
        for (shifted, segment) in [
            (stored.shifts.response, "response"),
            (stored.shifts.opening, "opening segment"),
            (stored.shifts.inner_image, "inner-image segment"),
        ] {
            if shifted {
                return Err(reject(format!(
                    "a shifted {segment} on several witness chunks"
                )));
            }
        }
    }
    check_compression_flip(lp, stored)?;
    // Integer quotient digits have no projected bound.
    if matches!(
        lp.inner().matrix.security_route(),
        InnerCommitSecurityRoute::LinfSmallModulus { .. }
    ) {
        return Err(reject("the level has a small-modulus group"));
    }
    let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
    let relation = RelationWitnessGeometry::for_level(lp, opening_batch, extension_degree)?;
    let num_chunks = lp.witness_chunk.num_chunks;
    let layout = WitnessLayout::new(
        lp,
        opening_batch,
        &relation,
        num_chunks,
        RelationQuotientPlan::for_field_bits(lp, field_bits)?,
    )?;
    // Only a small-modulus group, refused above, has integer quotient rows.
    if !layout.integer_quotient_rows().is_empty() {
        return Err(AkitaError::Internal(
            "a projected L2 level without a small-modulus group has integer quotient rows".into(),
        ));
    }
    // Under the precommit exclusion the level has one group, so its units
    // are its chunks.
    let units = layout.units();
    if units.len() != num_chunks {
        return Err(AkitaError::Internal(
            "a level of one group has one witness unit per chunk".into(),
        ));
    }
    let segments = Segments {
        response: units.iter().map(|unit| unit.z_range()).collect(),
        opening: units.iter().map(|unit| unit.e_range()).collect(),
        inner_image: units.iter().map(|unit| unit.t_range()).collect(),
    };
    let (a_cap, norm_proof_shape) = check_key_kinds(lp)?;
    check_a_norm_proof_shape(lp, norm_proof_shape)?;
    check_direct_route_radix(lp, stored)?;
    stored.challenge_filter.check_config(lp.own_group())?;
    check_part_count(stored)?;
    // `δ` fixes the response route: the direct route at `δ = 1`, the
    // digit-norm route above.
    let planes = lp
        .projected_response_digits()
        .and_then(|digits| ResponsePlanes::new(digits, lp.d_a()))
        .ok_or_else(|| reject("the response radix or the plane stride overflows"))?;
    let response_len =
        segments.response.iter().map(Range::len).max().unwrap_or(0) / planes.count().max(1);
    check_response_sets(stored, planes, &segments)?;
    check_partition(stored, planes, &segments)?;
    let located = stored
        .pieces
        .iter()
        .map(|piece| segments.locate(piece))
        .collect::<Result<Vec<_>, _>>()?;
    check_plane_layout(stored, planes, &located)?;
    let cell_bounds = lp
        .projected_cell_bounds(predecessor_coeff_abs)?
        .ok_or_else(|| AkitaError::Internal("projected L2 level without a stored form".into()))?;
    let cell_abs_bounds = cell_bounds
        .parts
        .iter()
        .map(|&bound| cell_abs_bound(bound))
        .collect::<Result<Vec<_>, _>>()?;
    let cap_z2 = lp
        .projected_response_cap()?
        .ok_or_else(|| AkitaError::Internal("projected L2 level without a stored form".into()))?;
    check_intermediates(stored, planes, num_chunks, &located, response_len, cap_z2)?;
    // A is priced at its stored cap, so it must be the cap the response-norm
    // check enforces.
    if a_cap != cap_z2 {
        return Err(reject(format!(
            "A's response cap {a_cap} is not the derived cap_Z2 {cap_z2}"
        )));
    }
    let modulus = match lp.inner().matrix.sis_modulus_profile() {
        SisModulusProfileId::Q64Offset59 => Q64_MODULUS,
        SisModulusProfileId::Q128Offset6A23801F => Q128_MODULUS,
        profile => {
            return Err(reject(format!(
                "no projection plan over the {profile:?} modulus"
            )))
        }
    };
    let parts = stored
        .parts
        .iter()
        .zip(&cell_abs_bounds)
        .enumerate()
        .map(|(index, (part, &cell_abs_bound))| {
            let square_norm_cap = pieces_cap(stored.pieces.iter().filter(|piece| {
                usize::try_from(piece.part).is_ok_and(|piece_part| piece_part == index)
            }))
            .ok_or_else(|| reject(format!("part {index}'s cap overflows")))?;
            let inputs = PartPlanInputs {
                square_norm_cap,
                cell_abs_bound,
                honest_abort_bits: part.honest_abort_bits,
            };
            // With these in range, a plan refused at `ν` is refused for want
            // of a lift budget.
            inputs
                .check(modulus)
                .map_err(|error| reject(format!("part {index}: {error}")))?;
            Ok(inputs)
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    check_outer_open_radii(stored)?;
    let response_shift = derive_response_shift(lp, stored, planes, modulus, response_len)?;
    let field_segment = |shifted: bool, cells: ProjectedCells, digits: GadgetDigits| {
        shifted
            .then(|| {
                let [span] = segments.of(cells) else {
                    return Err(AkitaError::Internal(
                        "a shifted field segment lies in one witness chunk".into(),
                    ));
                };
                derive_field_segment_shift(
                    lp,
                    stored,
                    FieldSegment {
                        cells,
                        span: span.clone(),
                        digits,
                    },
                    modulus,
                    predecessor_coeff_abs.is_none(),
                )
            })
            .transpose()
    };
    let opening_shift = field_segment(
        stored.shifts.opening,
        ProjectedCells::Opening,
        lp.open().digits,
    )?;
    let inner_image_shift = field_segment(
        stored.shifts.inner_image,
        ProjectedCells::InnerImage,
        lp.outer().digits,
    )?;
    let square_sets = stored
        .pieces
        .iter()
        .zip(located)
        .map(|(piece, located)| ProjectedSquareSet {
            cells: piece.cells,
            span: located.span,
            chunk: located.chunk,
            part: piece.part as usize,
            cap: piece.cap,
        })
        .collect();
    // The square sets partition `I_Z`, `I_E` and `I_T`; every other live cell
    // is bounded by the witness bound alone.
    let unprojected = [
        ProjectedCells::Response,
        ProjectedCells::Opening,
        ProjectedCells::InnerImage,
    ]
    .into_iter()
    .try_fold(layout.live_coeff_len(), |rest, cells| {
        rest.checked_sub(segments.len(cells))
    })
    .ok_or_else(|| AkitaError::Internal("the projected segments exceed the live witness".into()))?;
    let witness_abs = u128::from(lp.witness_coeff_abs(predecessor_coeff_abs)?.abs());
    let overflow = || reject("the witness energy overflows");
    let square_set_caps = pieces_cap(stored.pieces.iter()).ok_or_else(overflow)?;
    let quotient_digits = cells_in(layout.r_rows().iter().map(|row| row.range()));
    let compression_digits = cells_in(layout.negative_binary_support_intervals());
    let alignment = cells_in(layout.compression_alignment_ranges().iter().cloned());
    let unprojected = u128::try_from(unprojected).map_err(|_| overflow())?;
    let other_cells = quotient_digits
        .zip(compression_digits)
        .zip(alignment)
        .and_then(|((quotient_digits, compression_digits), alignment)| {
            let rest = unprojected
                .checked_sub(quotient_digits)?
                .checked_sub(compression_digits)?
                .checked_sub(alignment)?;
            Some(OtherCells {
                quotient_digits,
                compression_digits,
                rest,
            })
        })
        .ok_or_else(|| {
            AkitaError::Internal(
                "the quotient and compression cells exceed the live witness".into(),
            )
        })?;
    let witness_energy = witness_abs
        .checked_mul(witness_abs)
        .and_then(|square| square.checked_mul(unprojected))
        .and_then(|other| other.checked_add(square_set_caps))
        .ok_or_else(overflow)?;
    let honest_witness_energy = balanced_digit_abs(lp.witness_log_basis())
        .and_then(|quotient_digit_abs| other_cells.honest_energy(quotient_digit_abs, witness_abs))
        .and_then(|other| other.checked_add(square_set_caps))
        .ok_or_else(overflow)?;
    Ok(CheckedLevel {
        layout: stored.layout,
        modulus,
        live_coeff_len: layout.live_coeff_len(),
        witness_energy,
        honest_witness_energy,
        parts,
        square_sets,
        planes,
        num_chunks,
        cap_z2,
        response_shift,
        compression_flip: stored.shifts.compression_flip,
        opening_shift,
        inner_image_shift,
    })
}

/// A field segment of the level, `ê` or `t̂`: its cells and its digits.
struct FieldSegment {
    cells: ProjectedCells,
    span: Range<usize>,
    digits: GadgetDigits,
}

/// The top-carry shift of a field segment, after its shift rules: a segment after
/// the root (level 0's `ê` and the root's `t̂` are fixed before any message
/// could carry a shift), one square set that is the whole segment (its
/// digits interleave by ring element, so no proper interval is a union of
/// whole planes, and the envelope bounds the whole planes alone), and plane
/// weights whose sum `Σ_k b^k` is invertible modulo `q`.
///
/// The Stage 2 correction reads `ω_g^rec(r)`, the share of the relation and
/// the opening on the segment's recomposed values, apart from the digit
/// consumers' (D on `ê`, B on `t̂`). The verifier separates it on a
/// quotient-lift relation with evaluation-trace openings; the level refuses
/// a field segment shift under reduced evaluation or coefficient packing.
fn derive_field_segment_shift(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
    segment: FieldSegment,
    modulus: u128,
    at_root: bool,
) -> Result<FieldSegmentShift, AkitaError> {
    let name = match segment.cells {
        ProjectedCells::Opening => "opening",
        _ => "inner-image",
    };
    if at_root {
        return Err(reject(format!("the root fold shifts its {name} digits")));
    }
    if lp.ring_relation_mode.is_reduced_evaluation() {
        return Err(AkitaError::UnsupportedSchedule(format!(
            "shifted projected L2 {name} digits under reduced evaluation"
        )));
    }
    if !matches!(lp.opening_method(), OpeningMethod::EvaluationTrace) {
        return Err(AkitaError::UnsupportedSchedule(format!(
            "shifted projected L2 {name} digits without evaluation-trace openings"
        )));
    }
    let mut pieces = stored
        .pieces
        .iter()
        .filter(|piece| piece.cells == segment.cells);
    let whole = match (pieces.next(), pieces.next()) {
        (Some(piece), None) => piece.start == 0 && piece.end == segment.span.len(),
        _ => false,
    };
    if !whole {
        return Err(reject(format!(
            "the square set of the shifted {name} digits is not the whole segment"
        )));
    }
    let weight_residue = field_segment_weight_residue(segment.digits, modulus)
        .filter(|&residue| residue != 0)
        .ok_or_else(|| {
            reject(format!(
                "the {name} digits' plane weights sum to zero modulo q"
            ))
        })?;
    Ok(FieldSegmentShift {
        span: segment.span,
        weight_residue,
    })
}

/// A flip bit needs compression digits, and the Stage 2 correction reads
/// `ω_C(r)`, the compression rows' weight on those digits, apart from their
/// weight on the quotient digits, which the quotient-lift compression weights
/// keep apart and the reduced ones do not.
fn check_compression_flip(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
) -> Result<(), AkitaError> {
    if !stored.shifts.compression_flip {
        return Ok(());
    }
    if !lp.payload_mode.is_compressed() {
        return Err(reject("a flip bit on a level without compression digits"));
    }
    if lp.ring_relation_mode.is_reduced_evaluation() {
        return Err(AkitaError::UnsupportedSchedule(
            "a projected L2 flip bit under reduced evaluation".into(),
        ));
    }
    Ok(())
}

/// The response shift of a shifted level, after its shift rules: the
/// digit-norm route (the direct route's response-norm check would bound
/// `‖z + T·1‖²`), square sets that are whole planes (both checked by
/// [`CommittedGroupParams::projected_response_shift_bound`]), plane weights
/// whose sum `Σ_k B^k` is invertible modulo `q`, and the shifted
/// response-norm check's integers below 2^127: `U ≤ Σ_k B^k·⌈√(N·cap_k)⌉`
/// and `|Δ| ≤ Σ_k B^k·⌊√(N·cap_k)⌋ + T_max·N`, once the square sums are
/// within their caps and the linear sums pass the linear-sum check.
///
/// The Stage 2 correction reads `ω_Z^rec(r)`, the relation's weight on the
/// response cells, apart from the rest of `ω₁(r)`. The verifier separates it
/// on a quotient-lift relation with evaluation-trace openings, whose
/// response cells only the `A` rows and the consistency rows read; the level
/// refuses a shift under reduced evaluation or coefficient packing.
fn derive_response_shift(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
    planes: ResponsePlanes,
    modulus: u128,
    plane_cells: usize,
) -> Result<Option<ResponseShift>, AkitaError> {
    let Some(bound) = lp.projected_response_shift_bound()? else {
        return Ok(None);
    };
    if lp.ring_relation_mode.is_reduced_evaluation() {
        return Err(AkitaError::UnsupportedSchedule(
            "a shifted projected L2 response under reduced evaluation".into(),
        ));
    }
    if !matches!(lp.opening_method(), OpeningMethod::EvaluationTrace) {
        return Err(AkitaError::UnsupportedSchedule(
            "a shifted projected L2 response without evaluation-trace openings".into(),
        ));
    }
    let digits = lp
        .projected_response_digits()
        .ok_or_else(|| AkitaError::Internal("a shifted level without response digits".into()))?;
    let overflow = || reject("the shifted response-norm check reaches 2^127");
    let weight_sum =
        checked_digit_series(digits.log_basis, digits.num_digits).ok_or_else(overflow)?;
    if weight_sum % modulus == 0 {
        return Err(reject("the response planes' weights sum to zero modulo q"));
    }
    let cells = u128::try_from(plane_cells).map_err(|_| overflow())?;
    let mut linear_sum_bounds = Vec::with_capacity(planes.count());
    let (mut weight, mut root_sum, mut offset) = (1u128, 0u128, 0u128);
    for plane in 0..planes.count() {
        let cap = stored
            .pieces
            .iter()
            .find(|piece| {
                matches!(piece.cells, ProjectedCells::ResponsePlane { plane: named }
                    if named as usize == plane)
            })
            .map(|piece| piece.cap)
            .ok_or_else(|| reject(format!("plane {plane} of a shifted response has no set")))?;
        if plane > 0 {
            weight = weight.checked_mul(planes.radix()).ok_or_else(overflow)?;
        }
        let scaled = cells.checked_mul(cap).ok_or_else(overflow)?;
        let linear_sum_bound = scaled.isqrt();
        root_sum = weight
            .checked_mul(isqrt_ceil(scaled))
            .and_then(|term| root_sum.checked_add(term))
            .ok_or_else(overflow)?;
        offset = weight
            .checked_mul(linear_sum_bound)
            .and_then(|term| offset.checked_add(term))
            .ok_or_else(overflow)?;
        linear_sum_bounds.push(linear_sum_bound);
    }
    let offset = bound
        .checked_mul(cells)
        .and_then(|term| offset.checked_add(term))
        .ok_or_else(overflow)?;
    let largest = root_sum
        .checked_mul(root_sum)
        .zip(offset.checked_mul(offset))
        .and_then(|(root, offset)| root.checked_add(offset));
    if !largest.is_some_and(|largest| largest < INTERMEDIATE_LIMIT) {
        return Err(overflow());
    }
    Ok(Some(ResponseShift {
        bound,
        plane_cells: cells,
        weight_sum,
        linear_sum_bounds,
    }))
}

/// Whether the projection plans the level at the Stage-2 round count
/// `domain_vars`, once the level passes every check [`check_level`] runs.
///
/// # Errors
///
/// The refusals of [`check_level`], and [`AkitaError::InvalidSetup`] when the
/// witness exceeds the domain.
pub(crate) fn has_plan(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
    opening_batch: &OpeningClaimsLayout,
    extension_degree: usize,
    predecessor_coeff_abs: Option<u64>,
    domain_vars: usize,
) -> Result<bool, AkitaError> {
    match check_level(
        lp,
        stored,
        opening_batch,
        extension_degree,
        predecessor_coeff_abs,
    )?
    .resolve(domain_vars)
    {
        Ok(_) => Ok(true),
        Err(AkitaError::UnsupportedSchedule(_)) => Ok(false),
        Err(error) => Err(error),
    }
}

impl CheckedLevel {
    /// `E_w`: the caps of the level's square sets, which partition `I_Z`,
    /// `I_E` and `I_T`, plus the squared witness bound for each other live
    /// cell ([`CommittedGroupParams::projected_witness_energy`]).
    pub(crate) fn witness_energy(&self) -> u128 {
        self.witness_energy
    }

    /// `E_h`: the caps of the level's square sets, the squared balanced
    /// digit bound of the witness basis for each relation-quotient digit, one
    /// for each compression digit, nothing for alignment and the squared
    /// witness bound for each other live cell
    /// ([`CommittedGroupParams::projected_honest_witness_energy`]).
    pub(crate) fn honest_witness_energy(&self) -> u128 {
        self.honest_witness_energy
    }

    /// The level's shape at the Stage-2 round count `domain_vars`: the
    /// projection domain holds the witness, and each part has a plan on a
    /// topology of the level's layout ([`check_topology`]).
    ///
    /// # Errors
    ///
    /// [`AkitaError::UnsupportedSchedule`] when the projection has no plan for
    /// the level at `domain_vars`: the domain is outside the layout's range
    /// ([`check_domain`]), or a part has no lift budget or only a fallback
    /// topology there.
    /// [`AkitaError::InvalidSetup`] when the witness exceeds the domain.
    fn resolve(self, domain_vars: usize) -> Result<ProjectedL2Shape, AkitaError> {
        check_domain(self.layout, domain_vars, self.live_coeff_len)?;
        let mut parts = Vec::with_capacity(self.parts.len());
        for (index, inputs) in self.parts.iter().enumerate() {
            let plan = select_plan(
                self.layout,
                self.modulus,
                domain_vars,
                inputs.square_norm_cap,
                inputs.cell_abs_bound,
                inputs.honest_abort_bits,
            )
            .map_err(|error| no_plan(format!("part {index} has no lift budget: {error}")))?;
            check_topology(self.layout, &plan)?;
            parts.push(ProjectedPartShape {
                square_norm_cap: inputs.square_norm_cap,
                cell_abs_bound: inputs.cell_abs_bound,
                honest_abort_bits: inputs.honest_abort_bits,
                outputs: plan.num_outputs(),
                packed_image_bytes: plan.packed_image_bytes(),
            });
        }
        Ok(ProjectedL2Shape {
            layout: self.layout,
            modulus: self.modulus,
            domain_vars,
            parts,
            square_sets: self.square_sets,
            response_planes: self.planes,
            num_chunks: self.num_chunks,
            cap_z2: self.cap_z2,
            response_shift: self.response_shift,
            compression_flip: self.compression_flip,
            opening_shift: self.opening_shift,
            inner_image_shift: self.inner_image_shift,
            successor_inner_image_shift: false,
        })
    }
}

/// A, B and D are priced on the Euclidean table, as their projected-L2
/// segments are. Returns A's stored cap and norm-proof shape. The B and D
/// prices are trusted admission's (see [`check_outer_open_radii`]).
fn check_key_kinds(
    lp: &CommittedGroupParams,
) -> Result<(u128, PhysicalL2NormProofShape), AkitaError> {
    let InnerCommitSecurityRoute::L2 {
        response_l2_sq_cap,
        norm_proof_shape,
        ..
    } = lp.inner().matrix.security_route()
    else {
        return Err(reject("A is not on the Euclidean route"));
    };
    for (name, key) in [
        ("B", lp.outer().matrix.security_key()),
        ("D", lp.open().matrix.security_key()),
    ] {
        if !matches!(key, SisKey::L2(_)) {
            return Err(reject(format!("{name} is not priced in L2")));
        }
    }
    Ok((response_l2_sq_cap, norm_proof_shape))
}

/// A's stored norm-proof shape is `Direct` over A's whole physical response,
/// its one value. No consumer reads it on the level; pinning it keeps the
/// field from carrying a value no check reads.
fn check_a_norm_proof_shape(
    lp: &CommittedGroupParams,
    shape: PhysicalL2NormProofShape,
) -> Result<(), AkitaError> {
    let physical_response_len = lp
        .inner()
        .matrix
        .input_width()
        .checked_mul(lp.d_a())
        .ok_or_else(|| reject("A's physical response length overflows"))?;
    let direct = PhysicalL2NormProofShape::Direct {
        physical_response_len,
    };
    if shape != direct {
        return Err(reject(format!(
            "A's norm-proof shape is {shape:?}, not {direct:?}"
        )));
    }
    Ok(())
}

/// At one fold digit the stored response radix is the opening radix, its
/// canonical value: no bound, cap or price reads it there, and pinning it
/// gives the level one encoding.
fn check_direct_route_radix(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
) -> Result<(), AkitaError> {
    let log_basis_open = lp.open().digits.log_basis;
    if lp.num_digits_fold() == 1 && stored.response_log_basis != log_basis_open {
        return Err(reject(format!(
            "at one fold digit the response radix 2^{} is not the opening radix 2^{log_basis_open}",
            stored.response_log_basis
        )));
    }
    Ok(())
}

/// A part's cell bound `X_j`, at most `2^31 − 1`.
pub(super) fn cell_abs_bound(bound: u128) -> Result<u32, AkitaError> {
    u32::try_from(bound)
        .ok()
        .filter(|&bound| bound <= MAX_CELL_ABS_BOUND)
        .ok_or_else(|| reject(format!("cell bound {bound} exceeds 2^31 - 1")))
}

/// The part count is in range.
fn check_part_count(stored: &ProjectedL2Params) -> Result<(), AkitaError> {
    if stored.parts.is_empty() || stored.parts.len() as u64 > MAX_PROJECTION_PARTS {
        return Err(reject(format!(
            "{} parts, not 1..={MAX_PROJECTION_PARTS}",
            stored.parts.len()
        )));
    }
    Ok(())
}

/// The projection domain `2^ν` is one the level's `layout` plans, up to
/// [`MAX_NU_Z`], or [`FOUR_LAYER_MAX_NU_Z`] for
/// [`ProjectedLayout::FourLayer`], and holds the witness's `live_coeff_len`
/// coefficients.
pub(super) fn check_domain(
    layout: ProjectedLayout,
    domain_vars: usize,
    live_coeff_len: usize,
) -> Result<(), AkitaError> {
    let max_nu_z = match layout {
        ProjectedLayout::FourLayer => FOUR_LAYER_MAX_NU_Z,
        ProjectedLayout::FourGroup | ProjectedLayout::TwelveGroup => MAX_NU_Z,
    };
    let in_range =
        u32::try_from(domain_vars).is_ok_and(|vars| (MIN_NU_Z..=max_nu_z).contains(&vars));
    if !in_range {
        return Err(no_plan(format!(
            "ν = {domain_vars} is outside {MIN_NU_Z}..={max_nu_z}"
        )));
    }
    if live_coeff_len > 1usize << domain_vars {
        return Err(reject("the witness exceeds the projection domain"));
    }
    Ok(())
}

/// The response's square sets are those of the route `δ` fixes: under the
/// direct route, `I_Z` or pieces of it, at most one per chunk and part, a
/// piece counting in the chunk that holds its start; under the digit-norm
/// route, pieces of the planes `I_{Z,k}`, `k < δ`. The stored form names no
/// response-norm engine.
fn check_response_sets(
    stored: &ProjectedL2Params,
    planes: ResponsePlanes,
    segments: &Segments,
) -> Result<(), AkitaError> {
    let response_pieces = || {
        stored.pieces.iter().filter(|piece| {
            matches!(
                piece.cells,
                ProjectedCells::Response | ProjectedCells::ResponsePlane { .. }
            )
        })
    };
    if planes.is_single() {
        let mut held = Vec::new();
        for piece in response_pieces() {
            if piece.cells != ProjectedCells::Response {
                return Err(reject(
                    "the direct route's square sets are pieces of the whole response",
                ));
            }
            let chunk = segments
                .chunk_at(piece.cells, piece.start)
                .map(|(chunk, _)| chunk);
            if held.contains(&(chunk, piece.part)) {
                return Err(reject(format!(
                    "part {} holds two pieces of one chunk's response",
                    piece.part
                )));
            }
            held.push((chunk, piece.part));
        }
    } else if !response_pieces().all(|piece| {
        matches!(piece.cells, ProjectedCells::ResponsePlane { plane }
            if (plane as usize) < planes.count())
    }) {
        return Err(reject(
            "the digit-norm route's square sets are pieces of the response planes",
        ));
    }
    Ok(())
}

/// `δ` is a power of two and, on a level with plane pieces, so is `a`; every
/// plane piece starts and ends at a multiple of `δ·a` from its chunk's
/// response start. A plane piece's cells are read from their offset to the
/// piece's start ([`SquareSetCells`](super::SquareSetCells)), so they are
/// then the chunk's plane cells.
fn check_plane_layout(
    stored: &ProjectedL2Params,
    planes: ResponsePlanes,
    located: &[Located],
) -> Result<(), AkitaError> {
    if !planes.count().is_power_of_two() {
        return Err(reject(format!(
            "{} fold digits, not a power of two",
            planes.count()
        )));
    }
    for (piece, located) in stored.pieces.iter().zip(located) {
        if !matches!(piece.cells, ProjectedCells::ResponsePlane { .. }) {
            continue;
        }
        if !planes.width().is_power_of_two() {
            return Err(reject(format!(
                "plane pieces at ring dimension {}, not a power of two",
                planes.width()
            )));
        }
        let stride = planes.stride();
        if !(located.offsets.start.is_multiple_of(stride)
            && located.offsets.end.is_multiple_of(stride))
        {
            return Err(reject(format!(
                "plane piece {piece:?} is off the plane stride {stride} in its chunk's response"
            )));
        }
    }
    Ok(())
}

/// Every piece names a part; the square sets of every `L2Squared` segment
/// partition it (`I_Z` under the direct route, each plane of it under the
/// digit-norm route); every part holds a piece, so the parts are nonempty and
/// cover `I_Z ∪ I_E ∪ I_T`.
fn check_partition(
    stored: &ProjectedL2Params,
    planes: ResponsePlanes,
    segments: &Segments,
) -> Result<(), AkitaError> {
    if let Some(piece) = stored
        .pieces
        .iter()
        .find(|piece| piece.part as usize >= stored.parts.len())
    {
        return Err(reject(format!(
            "piece {piece:?} names no part of the level"
        )));
    }
    let partitions = |cells: ProjectedCells| {
        let mut spans = stored
            .pieces
            .iter()
            .filter(|piece| piece.cells == cells)
            .map(|piece| piece.start..piece.end)
            .collect::<Vec<_>>();
        spans.sort_by_key(|span| span.start);
        let len = segments.len(cells);
        let end = spans.iter().try_fold(0, |covered, span| {
            (span.start == covered && span.start < span.end).then_some(span.end)
        });
        end == Some(len)
    };
    let mut segment_cells = vec![
        (ProjectedCells::Opening, "I_E".to_owned()),
        (ProjectedCells::InnerImage, "I_T".to_owned()),
    ];
    if planes.is_single() {
        segment_cells.push((ProjectedCells::Response, "I_Z".to_owned()));
    } else {
        for plane in 0..planes.count() {
            let plane =
                u32::try_from(plane).map_err(|_| reject("the fold-digit count exceeds u32"))?;
            segment_cells.push((
                ProjectedCells::ResponsePlane { plane },
                format!("plane {plane} of I_Z"),
            ));
        }
    }
    if let Some((_, name)) = segment_cells.iter().find(|(cells, _)| !partitions(*cells)) {
        return Err(reject(format!(
            "the square sets of {name} do not partition it"
        )));
    }
    if let Some(empty) = (0..stored.parts.len()).find(|&part| {
        !stored
            .pieces
            .iter()
            .any(|piece| piece.part as usize == part)
    }) {
        return Err(reject(format!("part {empty} covers no cells")));
    }
    Ok(())
}

fn pieces_cap<'a>(mut pieces: impl Iterator<Item = &'a ProjectedPiece>) -> Option<u128> {
    pieces.try_fold(0u128, |sum, piece| sum.checked_add(piece.cap))
}

/// `N·cap_σ` and `N·cap_Z2` stay below 2^127, with `N` a chunk's response
/// cells per plane, and so does the response-norm check's bound at the caps
/// ([`response_norm_bound`]).
fn check_intermediates(
    stored: &ProjectedL2Params,
    planes: ResponsePlanes,
    num_chunks: usize,
    located: &[Located],
    response_len: usize,
    cap_z2: u128,
) -> Result<(), AkitaError> {
    let below_limit = |cap: u128| {
        u128::try_from(response_len)
            .ok()
            .and_then(|len| len.checked_mul(cap))
            .is_some_and(|product| product < INTERMEDIATE_LIMIT)
    };
    if !below_limit(cap_z2) || stored.pieces.iter().any(|piece| !below_limit(piece.cap)) {
        return Err(reject("N times a cap reaches 2^127"));
    }
    let bound = response_plane_sums(
        planes,
        num_chunks,
        stored
            .pieces
            .iter()
            .zip(located)
            .map(|(piece, located)| (piece.cells, located.chunk, piece.cap)),
    )?
    .and_then(|chunk_sums| response_norm_bound(planes, &chunk_sums));
    if !bound.is_some_and(|bound| bound < INTERMEDIATE_LIMIT) {
        return Err(reject("the response-norm check's bound reaches 2^127"));
    }
    Ok(())
}

/// Only the primary topologies of the level's `layout` are admitted: the two
/// four-group primaries, the four-layer primary, or any twelve-group
/// topology. A four-group level whose plan falls back to another topology is
/// refused, though the protocol would admit it.
pub(super) fn check_topology(
    layout: ProjectedLayout,
    plan: &ProjectionPlan,
) -> Result<(), AkitaError> {
    let topology = plan.topology();
    let admitted = match layout {
        ProjectedLayout::FourGroup => {
            *topology == TOPOLOGY_3L_4X_43_43_40 || *topology == TOPOLOGY_2L_4X_43_40
        }
        ProjectedLayout::FourLayer => *topology == TOPOLOGY_4L_4X_43_43_43_40,
        ProjectedLayout::TwelveGroup => plan.layout() == ProjectionLayout::TwelveGroup,
    };
    if !admitted {
        return Err(no_plan("the plan selected a fallback topology"));
    }
    Ok(())
}

/// The radii of B and D, the bounds the verifier enforces on `I_T` and `I_E`
/// ([`ProjectedL2Params::segment_bound`]), are defined. The level check leaves
/// the price test to trusted admission's covers rule (`audit_price`), not an
/// exact key: B's key carries its class price, which can exceed this level's
/// radius.
fn check_outer_open_radii(stored: &ProjectedL2Params) -> Result<(), AkitaError> {
    for (name, cells) in [
        ("B", ProjectedCells::InnerImage),
        ("D", ProjectedCells::Opening),
    ] {
        if stored.segment_bound(cells).is_none() {
            return Err(reject(format!("{name}'s radius overflows")));
        }
    }
    Ok(())
}
