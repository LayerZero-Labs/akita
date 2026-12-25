//! Admissibility checks of a projected-L2 level and the derivation of its
//! shape (`specs/projected-l2-norm-check.md`, Architecture).
//!
//! [`derive_shape`] runs D1–D3, D5, D7–D18 and the challenge-filter check on
//! one level, the checks the verifier can run on a level alone; D4 is retired.
//! D6 (prover storage) is prover admission and D26 (draw run-out) needs the
//! schedule's level count; neither belongs here. D8 and the shift terms of D18
//! have nothing to check until the stored form carries a `ẑ` shift (E9).
//!
//! D2 and D5 read each part's cell bound `X_j` from
//! [`CommittedGroupParams::projected_cell_bounds`], which needs the
//! predecessor's witness bound.

use super::{
    ChallengeFilter, ProjectedCells, ProjectedL2Params, ProjectedL2Shape, ProjectedPartShape,
    ProjectedPiece, ProjectedSquareSet,
};
use crate::layout::digit_math::isqrt_ceil;
use crate::sis::{
    ceil_supported_l2_collision_sq, collision_bound, CommitMatrix, MatrixRole, ScheduleSisBound,
    SisKey,
};
use crate::{
    CommittedGroupParams, InnerCommitSecurityRoute, OpeningClaimsLayout, PhysicalL2NormProofShape,
    RelationQuotientPlan, RelationWitnessGeometry, SegmentBound, SisModulusProfileId,
    WitnessLayout, MAX_PROJECTION_PARTS,
};
use akita_error::AkitaError;
use akita_projection::{
    ProjectionPlan, MAX_NU_Z, MIN_NU_Z, Q128_MODULUS, Q64_MODULUS, TOPOLOGY_2L_4X_43_40,
    TOPOLOGY_3L_4X_43_43_40,
};
use std::fmt::Display;
use std::ops::Range;

const MAX_CELL_ABS_BOUND: u32 = i32::MAX as u32;
/// Every integer of the verifier's checks V3–V6 stays below this (D18).
const INTERMEDIATE_LIMIT: u128 = 1 << 127;

fn reject(check: &str, detail: impl Display) -> AkitaError {
    AkitaError::InvalidSetup(format!("projected L2 level fails {check}: {detail}"))
}

/// Response digit-plane geometry: `δ` planes of radix `B`, interleaved per
/// ring element of `a` cells (`WitnessUnitLayout::z_coefficient_index`). `δ`
/// fixes the response route: (a) at `δ = 1`, (b) above.
#[derive(Clone, Copy)]
struct Planes {
    count: usize,
    radix: u128,
    stride: usize,
}

impl Planes {
    const fn route_a(self) -> bool {
        self.count == 1
    }
}

/// The level's `I_Z`, `I_E` and `I_T`.
struct Segments {
    response: Range<usize>,
    opening: Range<usize>,
    inner_image: Range<usize>,
}

impl Segments {
    fn of(&self, cells: ProjectedCells) -> &Range<usize> {
        match cells {
            ProjectedCells::Response | ProjectedCells::ResponsePlane { .. } => &self.response,
            ProjectedCells::Opening => &self.opening,
            ProjectedCells::InnerImage => &self.inner_image,
        }
    }
}

/// Select the plan of one part. The one selection both the lift-budget check
/// and [`ProjectedL2Shape::projection_plan`] use.
pub(super) fn select_plan(
    modulus: u128,
    domain_vars: usize,
    square_norm_cap: u128,
    cell_abs_bound: u32,
    honest_abort_bits: u32,
) -> Result<ProjectionPlan, AkitaError> {
    let domain_vars = u32::try_from(domain_vars)
        .map_err(|_| AkitaError::InvalidSetup("projection domain exceeds u32".into()))?;
    ProjectionPlan::select_for_modulus(
        modulus,
        domain_vars,
        square_norm_cap,
        u64::from(cell_abs_bound),
        honest_abort_bits,
    )
}

/// Run the level checks on `stored` and resolve the level's shape.
///
/// `domain_vars` is the level's Stage-2 round count `ν`, and
/// `predecessor_coeff_abs` the predecessor's witness bound (`None` at the
/// root).
pub(crate) fn derive_shape(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
    opening_batch: &OpeningClaimsLayout,
    extension_degree: usize,
    domain_vars: usize,
    predecessor_coeff_abs: Option<u64>,
) -> Result<ProjectedL2Shape, AkitaError> {
    // D11: the retry and the integer messages are clear-mode only.
    if lp.eval_blinding_cols != 0 {
        return Err(reject("D11", "the level masks its opening"));
    }
    // D13: precommitted and setup-prefix A keys are L∞ by construction.
    if !lp.precommitted_groups().is_empty() || lp.setup_prefix().is_some() {
        return Err(reject(
            "D13",
            "the level opens a precommitted or setup-prefix group",
        ));
    }
    if lp.witness_chunk.num_chunks != 1 {
        return Err(AkitaError::UnsupportedSchedule(
            "projected L2 level with several witness chunks (D19, E7)".into(),
        ));
    }
    // D12: integer quotient digits have no projected bound.
    if matches!(
        lp.inner().matrix.security_route(),
        InnerCommitSecurityRoute::LinfSmallModulus { .. }
    ) {
        return Err(reject("D12", "the level has a small-modulus group"));
    }
    let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
    let relation = RelationWitnessGeometry::for_level(lp, opening_batch, extension_degree)?;
    let layout = WitnessLayout::new(
        lp,
        opening_batch,
        &relation,
        1,
        RelationQuotientPlan::for_field_bits(lp, field_bits)?,
    )?;
    if !layout.integer_quotient_rows().is_empty() {
        return Err(reject("D12", "the level has integer quotient digits"));
    }
    let [unit] = layout.units() else {
        return Err(AkitaError::Internal(
            "a level of one group and one chunk has one witness unit".into(),
        ));
    };
    let segments = Segments {
        response: unit.z_range(),
        opening: unit.e_range(),
        inner_image: unit.t_range(),
    };
    let (cap_z2, norm_proof_shape) = check_key_kinds(lp)?;
    check_a_norm_proof_shape(lp, norm_proof_shape)?;
    check_challenge_filter(lp, stored.challenge_filter)?;
    check_sizes(stored, domain_vars, layout.live_coeff_len())?;
    let planes = Planes {
        count: lp.num_digits_fold(),
        radix: 1u128
            .checked_shl(lp.open().digits.log_basis)
            .ok_or_else(|| reject("D7", "the fold-digit radix exceeds u128"))?,
        stride: lp
            .num_digits_fold()
            .checked_mul(lp.d_a())
            .ok_or_else(|| reject("D7", "the plane stride overflows"))?,
    };
    let response_len = segments.response.len() / planes.count.max(1);
    check_response_sets(stored, planes, &segments)?;
    check_plane_layout(stored, planes)?;
    check_partition(stored, planes, &segments)?;
    let cell_bounds = lp
        .projected_cell_bounds(predecessor_coeff_abs)?
        .ok_or_else(|| AkitaError::Internal("projected L2 level without a stored form".into()))?;
    let cell_abs_bounds = cell_bounds
        .parts
        .iter()
        .map(|&bound| {
            u32::try_from(bound)
                .ok()
                .filter(|&bound| bound <= MAX_CELL_ABS_BOUND)
                .ok_or_else(|| reject("D5", format!("cell bound {bound} exceeds 2^31 - 1")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // D14: `cap_Z2` has one stored copy, A's cap.
    if let Some(route_cap_z2) = route_b_cap_z2(stored, planes)? {
        if route_cap_z2 != cap_z2 {
            return Err(reject(
                "D14",
                format!("A's response cap {cap_z2} is not route (b)'s cap {route_cap_z2}"),
            ));
        }
    }
    check_intermediates(stored, response_len, cap_z2)?;
    let modulus = match lp.inner().matrix.sis_modulus_profile() {
        SisModulusProfileId::Q64Offset59 => Q64_MODULUS,
        SisModulusProfileId::Q128Offset6A23801F => Q128_MODULUS,
        profile => {
            return Err(reject(
                "D2",
                format!("no projection plan over the {profile:?} modulus"),
            ))
        }
    };
    let mut parts = Vec::with_capacity(stored.parts.len());
    for (index, (part, &cell_abs_bound)) in stored.parts.iter().zip(&cell_abs_bounds).enumerate() {
        let square_norm_cap = pieces_cap(stored.pieces.iter().filter(|piece| {
            usize::try_from(piece.part).is_ok_and(|piece_part| piece_part == index)
        }))
        .ok_or_else(|| reject("D2", format!("part {index}'s cap overflows")))?;
        let plan = select_plan(
            modulus,
            domain_vars,
            square_norm_cap,
            cell_abs_bound,
            part.honest_abort_bits,
        )
        .map_err(|error| reject("D2", format!("part {index} has no lift budget: {error}")))?;
        check_topology(&plan)?;
        parts.push(ProjectedPartShape {
            square_norm_cap,
            cell_abs_bound,
            honest_abort_bits: part.honest_abort_bits,
            outputs: plan.num_outputs(),
            packed_image_bytes: plan.packed_image_bytes(),
        });
    }
    check_outer_open_prices(lp, stored)?;
    let square_sets = stored
        .pieces
        .iter()
        .map(|piece| {
            let start = segments.of(piece.cells).start;
            Ok(ProjectedSquareSet {
                cells: piece.cells,
                span: start
                    .checked_add(piece.start)
                    .zip(start.checked_add(piece.end))
                    .map(|(start, end)| start..end)
                    .ok_or_else(|| reject("D15", "a piece span overflows"))?,
                part: piece.part as usize,
                cap: piece.cap,
            })
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    Ok(ProjectedL2Shape {
        modulus,
        domain_vars,
        parts,
        square_sets,
        cap_z2,
    })
}

/// D1: A, B and D are priced on the Euclidean table. Returns A's stored cap
/// and norm-proof shape.
fn check_key_kinds(
    lp: &CommittedGroupParams,
) -> Result<(u128, PhysicalL2NormProofShape), AkitaError> {
    let InnerCommitSecurityRoute::L2 {
        response_l2_sq_cap,
        norm_proof_shape,
        ..
    } = lp.inner().matrix.security_route()
    else {
        return Err(reject("D1", "A is not on the Euclidean route"));
    };
    for (name, key) in [
        ("B", lp.outer().matrix.security_key()),
        ("D", lp.open().matrix.security_key()),
    ] {
        if !matches!(key, SisKey::L2(_)) {
            return Err(reject("D1", format!("{name} is not priced in L2")));
        }
    }
    Ok((response_l2_sq_cap, norm_proof_shape))
}

/// D14: A's stored norm-proof shape is `Direct` over A's whole physical
/// response, its one value. No consumer reads it on the level; it is pinned
/// so that the level has one stored encoding.
fn check_a_norm_proof_shape(
    lp: &CommittedGroupParams,
    shape: PhysicalL2NormProofShape,
) -> Result<(), AkitaError> {
    let physical_response_len = lp
        .inner()
        .matrix
        .input_width()
        .checked_mul(lp.d_a())
        .ok_or_else(|| reject("D14", "A's physical response length overflows"))?;
    let direct = PhysicalL2NormProofShape::Direct {
        physical_response_len,
    };
    if shape != direct {
        return Err(reject(
            "D14",
            format!("A's norm-proof shape is {shape:?}, not {direct:?}"),
        ));
    }
    Ok(())
}

/// The stored challenge filter is the one the level draws under: a certified
/// draw needs a certificate row for the family, and an evaluation-trace level
/// filters exactly when its L2 route has one (the selective-L2 rule).
fn check_challenge_filter(
    lp: &CommittedGroupParams,
    filter: ChallengeFilter,
) -> Result<(), AkitaError> {
    let own = lp.own_group();
    let family = own
        .fold_challenge_family(filter)
        .map_err(|error| reject("the challenge filter", error))?;
    let certified = family.rejection().is_some();
    if certified != (filter == ChallengeFilter::Certified) {
        return Err(reject(
            "the challenge filter",
            format!(
                "the level draws {} but stores {filter:?}",
                if certified { "filtered" } else { "unfiltered" }
            ),
        ));
    }
    Ok(())
}

/// D5: the domain and the part count. The cell bounds are checked once computed.
fn check_sizes(
    stored: &ProjectedL2Params,
    domain_vars: usize,
    live_coeff_len: usize,
) -> Result<(), AkitaError> {
    let in_range =
        u32::try_from(domain_vars).is_ok_and(|vars| (MIN_NU_Z..=MAX_NU_Z).contains(&vars));
    if !in_range {
        return Err(reject(
            "D5",
            format!("ν = {domain_vars} is outside {MIN_NU_Z}..={MAX_NU_Z}"),
        ));
    }
    if live_coeff_len > 1usize << domain_vars {
        return Err(reject("D5", "the witness exceeds the projection domain"));
    }
    if stored.parts.is_empty() || stored.parts.len() as u64 > MAX_PROJECTION_PARTS {
        return Err(reject(
            "D5",
            format!(
                "{} parts, not 1..={MAX_PROJECTION_PARTS}",
                stored.parts.len()
            ),
        ));
    }
    Ok(())
}

/// D9: the response's square sets are those of the route `δ` fixes: one
/// piece on all of `I_Z` at `δ = 1` (route (a)), pieces of the planes
/// `I_{Z,k}`, `k < δ`, above (route (b)).
fn check_response_sets(
    stored: &ProjectedL2Params,
    planes: Planes,
    segments: &Segments,
) -> Result<(), AkitaError> {
    let mut response_pieces = stored.pieces.iter().filter(|piece| {
        matches!(
            piece.cells,
            ProjectedCells::Response | ProjectedCells::ResponsePlane { .. }
        )
    });
    let holds = if planes.route_a() {
        response_pieces.next().is_some_and(|piece| {
            piece.cells == ProjectedCells::Response
                && piece.start == 0
                && piece.end == segments.response.len()
        }) && response_pieces.next().is_none()
    } else {
        response_pieces.all(|piece| {
            matches!(piece.cells, ProjectedCells::ResponsePlane { plane }
                if (plane as usize) < planes.count)
        })
    };
    if !holds {
        return Err(reject(
            "D9",
            if planes.route_a() {
                "route (a) needs one square set on all of I_Z"
            } else {
                "route (b) needs pieces of the response planes"
            },
        ));
    }
    Ok(())
}

/// D7: `δ` is a power of two, and every plane piece starts and ends at a
/// multiple of `δ·a` from the response start.
fn check_plane_layout(stored: &ProjectedL2Params, planes: Planes) -> Result<(), AkitaError> {
    if !planes.count.is_power_of_two() {
        return Err(reject("D7", format!("{} fold digits", planes.count)));
    }
    let aligned = |offset: usize| planes.stride != 0 && offset.is_multiple_of(planes.stride);
    for piece in &stored.pieces {
        if matches!(piece.cells, ProjectedCells::ResponsePlane { .. })
            && !(aligned(piece.start) && aligned(piece.end))
        {
            return Err(reject("D7", format!("plane piece {piece:?} is misaligned")));
        }
    }
    Ok(())
}

/// D3, D15 and D16: every piece names a part; the square sets of every
/// `L2Squared` segment partition it; the parts are nonempty and cover
/// `I_Z ∪ I_E ∪ I_T`. Route (a)'s one response piece is all of `I_Z` (D9).
fn check_partition(
    stored: &ProjectedL2Params,
    planes: Planes,
    segments: &Segments,
) -> Result<(), AkitaError> {
    if let Some(piece) = stored
        .pieces
        .iter()
        .find(|piece| piece.part as usize >= stored.parts.len())
    {
        return Err(reject(
            "D3",
            format!("piece {piece:?} names no part of the level"),
        ));
    }
    let partitions = |cells: ProjectedCells| {
        let mut spans = stored
            .pieces
            .iter()
            .filter(|piece| piece.cells == cells)
            .map(|piece| piece.start..piece.end)
            .collect::<Vec<_>>();
        spans.sort_by_key(|span| span.start);
        let len = segments.of(cells).len();
        let end = spans.iter().try_fold(0, |covered, span| {
            (span.start == covered && span.start < span.end).then_some(span.end)
        });
        end == Some(len)
    };
    for (cells, name) in [
        (ProjectedCells::Opening, "I_E"),
        (ProjectedCells::InnerImage, "I_T"),
    ] {
        if !partitions(cells) {
            return Err(reject(
                "D15",
                format!("the square sets of {name} do not partition it"),
            ));
        }
    }
    let partitions_plane = |plane: usize| {
        u32::try_from(plane).is_ok_and(|plane| partitions(ProjectedCells::ResponsePlane { plane }))
    };
    if !planes.route_a() && !(0..planes.count).all(partitions_plane) {
        return Err(reject(
            "D15",
            "route (b)'s plane square sets do not partition every plane of I_Z",
        ));
    }
    if let Some(empty) = (0..stored.parts.len()).find(|&part| {
        !stored
            .pieces
            .iter()
            .any(|piece| piece.part as usize == part)
    }) {
        return Err(reject("D16", format!("part {empty} covers no cells")));
    }
    Ok(())
}

fn pieces_cap<'a>(mut pieces: impl Iterator<Item = &'a ProjectedPiece>) -> Option<u128> {
    pieces.try_fold(0u128, |sum, piece| sum.checked_add(piece.cap))
}

fn cells_cap(stored: &ProjectedL2Params, cells: ProjectedCells) -> Option<u128> {
    pieces_cap(stored.pieces.iter().filter(|piece| piece.cells == cells))
}

/// Route (b)'s `cap_Z2`, `(Σ_k B^k·⌈√cap_k⌉)²` with `cap_k` the sum of plane
/// `k`'s square-set caps. Under route (a) `cap_Z2` is the planner's
/// acceptance cap `Z_acc`, stored only as A's cap, so there is nothing to
/// compare.
fn route_b_cap_z2(stored: &ProjectedL2Params, planes: Planes) -> Result<Option<u128>, AkitaError> {
    if planes.route_a() {
        return Ok(None);
    }
    let overflow = || reject("D18", "route (b)'s cap_Z2 overflows u128");
    let mut weight = 1u128;
    let mut root_sum = 0u128;
    for plane in 0..planes.count {
        let plane = u32::try_from(plane).map_err(|_| overflow())?;
        let cap =
            cells_cap(stored, ProjectedCells::ResponsePlane { plane }).ok_or_else(overflow)?;
        root_sum = weight
            .checked_mul(isqrt_ceil(cap))
            .and_then(|term| root_sum.checked_add(term))
            .ok_or_else(overflow)?;
        weight = weight.saturating_mul(planes.radix);
    }
    root_sum
        .checked_mul(root_sum)
        .map(Some)
        .ok_or_else(overflow)
}

/// D18: `N·cap_σ` and `N·cap_Z2` stay below 2^127. Route (b)'s `U²` is
/// `cap_Z2` itself at the caps.
fn check_intermediates(
    stored: &ProjectedL2Params,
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
        return Err(reject("D18", "N times a cap reaches 2^127"));
    }
    Ok(())
}

/// D10: only the two primary topologies are admitted (until O-1 closes).
pub(super) fn check_topology(plan: &ProjectionPlan) -> Result<(), AkitaError> {
    let topology = plan.topology();
    if *topology != TOPOLOGY_3L_4X_43_43_40 && *topology != TOPOLOGY_2L_4X_43_40 {
        return Err(reject("D10", "the plan selected a fallback topology"));
    }
    Ok(())
}

/// D17: B and D are priced at their enforced caps `Σ_{σ ⊆ I_T} cap_σ` and
/// `Σ_{σ ⊆ I_E} cap_σ`: each key's collision is the Euclidean table's bucket
/// for the collision of that radius.
fn check_outer_open_prices(
    lp: &CommittedGroupParams,
    stored: &ProjectedL2Params,
) -> Result<(), AkitaError> {
    fn check<R: MatrixRole>(
        name: &str,
        matrix: &CommitMatrix<R>,
        cap: Option<u128>,
    ) -> Result<(), AkitaError> {
        let required = cap
            .and_then(|cap| collision_bound(SegmentBound::L2Squared { cap }))
            .and_then(|collision| match collision {
                ScheduleSisBound::L2Squared(collision) => ceil_supported_l2_collision_sq(collision),
                ScheduleSisBound::Linf(_) => None,
            })
            .map(ScheduleSisBound::L2Squared)
            .ok_or_else(|| reject("D17", format!("{name}'s radius has no table bucket")))?;
        let priced = matrix.security_key().priced_bound();
        if priced != required {
            return Err(reject(
                "D17",
                format!("{name} is priced at {priced:?}, not {required:?}"),
            ));
        }
        Ok(())
    }
    check(
        "B",
        &lp.outer().matrix,
        cells_cap(stored, ProjectedCells::InnerImage),
    )?;
    check(
        "D",
        &lp.open().matrix,
        cells_cap(stored, ProjectedCells::Opening),
    )
}
