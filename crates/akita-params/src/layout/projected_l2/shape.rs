//! The derived shape of a projected-L2 level: its parts, square sets,
//! response planes and response shift, and the response-norm check.

#[cfg(feature = "projected-l2")]
use super::{checks, SquareSetCells};
use super::{
    response_norm_bound, response_plane_sums, signed_value_bytes, ProjectedCells, ProjectedLayout,
    ResponsePlanes,
};
use crate::layout::digit_math::isqrt_ceil;
use akita_error::AkitaError;
use std::ops::Range;

/// The deterministic bounds on the honest cells of a projected-L2 level
/// (`specs/projected-l2-norm-check.md`), from
/// [`CommittedGroupParams::projected_cell_bounds`].
///
/// [`CommittedGroupParams::projected_cell_bounds`]: crate::CommittedGroupParams::projected_cell_bounds
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedCellBounds {
    /// `min(β_∞, ⌊√Z_acc⌋)`, the bound on a response coefficient.
    pub response: u128,
    /// The largest bound of a response digit: the top fold digit's, and at
    /// two or more fold digits at least `B/2`.
    pub response_digit: u128,
    /// The cell bound of each stored piece, in piece order.
    pub pieces: Vec<u128>,
    /// `X_j`, the largest piece bound of each part, in part order.
    pub parts: Vec<u128>,
}

/// One projected part of a derived shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedPartShape {
    pub(super) square_norm_cap: u128,
    pub(super) cell_abs_bound: u32,
    pub(super) honest_abort_bits: u32,
    pub(super) outputs: usize,
    pub(super) packed_image_bytes: usize,
}

impl ProjectedPartShape {
    /// `H_j`, the honest cap on the part's squared norm.
    #[must_use]
    pub const fn square_norm_cap(&self) -> u128 {
        self.square_norm_cap
    }

    /// `X_j`, the deterministic bound on an honest cell of the part.
    #[must_use]
    pub const fn cell_abs_bound(&self) -> u32 {
        self.cell_abs_bound
    }

    /// `a_j`, the honest abort bits of the part's plan.
    #[must_use]
    pub const fn honest_abort_bits(&self) -> u32 {
        self.honest_abort_bits
    }

    /// `m`, the image coordinates of the part's plan.
    #[must_use]
    pub const fn outputs(&self) -> usize {
        self.outputs
    }

    /// Byte length of the part's packed image.
    #[must_use]
    pub const fn packed_image_bytes(&self) -> usize {
        self.packed_image_bytes
    }
}

/// One square set of a derived shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedSquareSet {
    pub(super) cells: ProjectedCells,
    pub(super) span: Range<usize>,
    pub(super) chunk: usize,
    pub(super) part: usize,
    pub(super) cap: u128,
}

impl ProjectedSquareSet {
    /// Which segment, or response plane, the set covers.
    #[must_use]
    pub const fn cells(&self) -> ProjectedCells {
        self.cells
    }

    /// Absolute witness span of the set; a plane set covers its plane's
    /// cells inside it.
    #[must_use]
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// Index of the part the set lies in.
    #[must_use]
    pub const fn part(&self) -> usize {
        self.part
    }

    /// `cap_σ`, the largest square sum the verifier accepts.
    #[must_use]
    pub const fn cap(&self) -> u128 {
        self.cap
    }

    /// Fixed little-endian byte width of the set's square sum: the least
    /// that holds `cap_σ`. It is zero at `cap_σ = 0`, whose square sum can
    /// only be zero.
    #[must_use]
    pub const fn square_sum_bytes(&self) -> usize {
        ((u128::BITS - self.cap.leading_zeros()) as usize).div_ceil(8)
    }
}

/// Public shape of a projected-L2 level's norm check, resolved from its stored
/// form by [`crate::FoldProofShape::derive`] after the level's checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Shape {
    pub(super) layout: ProjectedLayout,
    pub(super) modulus: u128,
    pub(super) domain_vars: usize,
    pub(super) parts: Vec<ProjectedPartShape>,
    pub(super) square_sets: Vec<ProjectedSquareSet>,
    pub(super) response_planes: ResponsePlanes,
    pub(super) num_chunks: usize,
    pub(super) cap_z2: u128,
    pub(super) response_shift: Option<ResponseShift>,
    pub(super) compression_flip: bool,
    pub(super) opening_shift: Option<FieldSegmentShift>,
    pub(super) inner_image_shift: Option<FieldSegmentShift>,
    pub(super) successor_inner_image_shift: bool,
}

/// The top-carry shift of a field segment of a derived shape, `ê` or `t̂`: its
/// committed digits `d` satisfy `G·d = x̄ + T·1` for a public `T ∈ F_q`, and
/// the relation's consumers of the recomposed values read `G·d − T·1`
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSegmentShift {
    pub(super) span: Range<usize>,
    pub(super) weight_residue: u128,
}

impl FieldSegmentShift {
    /// The segment's cells.
    #[must_use]
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// `Σ_k b^k mod q`, the residue of the sum of the segment's plane
    /// weights, which the level checks hold nonzero.
    #[must_use]
    pub const fn weight_residue(&self) -> u128 {
        self.weight_residue
    }
}

/// The response shift of a derived shape: the shift check's `T_max` and the
/// linear sums' bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseShift {
    pub(super) bound: u128,
    pub(super) plane_cells: u128,
    pub(super) weight_sum: u128,
    pub(super) linear_sum_bounds: Vec<u128>,
}

impl ResponseShift {
    /// `T_max` ([`CommittedGroupParams::projected_response_shift_bound`]).
    ///
    /// [`CommittedGroupParams::projected_response_shift_bound`]: crate::CommittedGroupParams::projected_response_shift_bound
    #[must_use]
    pub const fn bound(&self) -> u128 {
        self.bound
    }

    /// `N`, the cells of one response plane.
    #[must_use]
    pub const fn plane_cells(&self) -> u128 {
        self.plane_cells
    }

    /// `Σ_k B^k`, the sum of the planes' weights, which the level checks hold
    /// nonzero modulo `q`.
    #[must_use]
    pub const fn weight_sum(&self) -> u128 {
        self.weight_sum
    }

    /// `⌊√(N·cap_k)⌋` for each plane `k`: the linear-sum check bounds `|L_k|`
    /// by it once the square sum `S_k ≤ cap_k` is checked.
    #[must_use]
    pub fn linear_sum_bounds(&self) -> &[u128] {
        &self.linear_sum_bounds
    }

    /// Fixed width of `T` in the level's shift message
    /// ([`signed_value_bytes`]).
    #[must_use]
    pub const fn shift_bytes(&self) -> usize {
        signed_value_bytes(self.bound)
    }

    /// The shift check: `|T| ≤ T_max`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidProof`] above `T_max`.
    pub fn check_shift(&self, shift: i128) -> Result<(), AkitaError> {
        if shift.unsigned_abs() > self.bound {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}

/// The response shift `T` and the plane linear sums `L_k` a shifted level's
/// messages carry.
#[derive(Clone, Copy, Debug)]
pub struct ShiftedResponseSums<'a> {
    pub shift: i128,
    pub linear_sums: &'a [i128],
}

impl ProjectedL2Shape {
    /// The projection layout every plan of the level is selected in.
    #[must_use]
    pub const fn layout(&self) -> ProjectedLayout {
        self.layout
    }

    /// The field modulus `q` every plan of the level is selected for.
    #[must_use]
    pub const fn modulus(&self) -> u128 {
        self.modulus
    }

    /// `ν`: the projection domain is `2^ν` cells, the Stage-2 point has `ν`
    /// coordinates.
    #[must_use]
    pub const fn domain_vars(&self) -> usize {
        self.domain_vars
    }

    /// The parts `P_1, …, P_{n_P}`.
    #[must_use]
    pub fn parts(&self) -> &[ProjectedPartShape] {
        &self.parts
    }

    /// The square sets `Σ`, in stored order.
    #[must_use]
    pub fn square_sets(&self) -> &[ProjectedSquareSet] {
        &self.square_sets
    }

    /// `cap_Z2`, the cap on the response's squared norm that
    /// [`Self::check_response_norm`] enforces.
    #[must_use]
    pub const fn cap_z2(&self) -> u128 {
        self.cap_z2
    }

    /// The response's fold-digit planes.
    #[must_use]
    pub const fn response_planes(&self) -> ResponsePlanes {
        self.response_planes
    }

    /// The response shift, on a level that shifts its response.
    #[must_use]
    pub const fn response_shift(&self) -> Option<&ResponseShift> {
        self.response_shift.as_ref()
    }

    /// Whether the level's committed compression digits stand for their
    /// flips under the prover's flip bit `f`.
    #[must_use]
    pub const fn compression_flip(&self) -> bool {
        self.compression_flip
    }

    /// The top-carry shift of the opening digits `ê`, on a level that shifts them.
    #[must_use]
    pub const fn opening_shift(&self) -> Option<&FieldSegmentShift> {
        self.opening_shift.as_ref()
    }

    /// The top-carry shift of the inner-image digits `t̂`, on a level that shifts
    /// them; the predecessor's shift message carries its `T_T`.
    #[must_use]
    pub const fn inner_image_shift(&self) -> Option<&FieldSegmentShift> {
        self.inner_image_shift.as_ref()
    }

    /// Whether the successor shifts its `t̂`, whose `T_T` this level's shift
    /// message carries.
    #[must_use]
    pub const fn successor_inner_image_shift(&self) -> bool {
        self.successor_inner_image_shift
    }

    /// Whether the level shifts a segment that its relation reads
    /// recomposed, `ẑ`, `ê` or `t̂`, whose share of the relation weight its
    /// verifier evaluates apart (`specs/projected-l2-norm-check.md`, shift
    /// rules).
    #[must_use]
    pub const fn shifts_a_segment(&self) -> bool {
        self.response_shift.is_some()
            || self.opening_shift.is_some()
            || self.inner_image_shift.is_some()
    }

    /// Whether the level sends a shift message.
    #[must_use]
    pub const fn has_shift_message(&self) -> bool {
        self.response_shift.is_some() || self.successor_inner_image_shift || self.compression_flip
    }

    /// Byte length of the level's shift message over a field of
    /// `field_bytes`-byte canonical elements: `T` at its fixed width, then
    /// the successor's `T_T` as one canonical element, then one byte for the
    /// flip bit, each only on a level that has it.
    #[must_use]
    pub fn shift_message_bytes(&self, field_bytes: usize) -> usize {
        self.response_shift
            .as_ref()
            .map_or(0, ResponseShift::shift_bytes)
            + if self.successor_inner_image_shift {
                field_bytes
            } else {
                0
            }
            + usize::from(self.compression_flip)
    }

    /// Byte length of `T_E`, one canonical element of `field_bytes` bytes
    /// after the opening payload on a level that shifts its `ê`.
    #[must_use]
    pub const fn opening_shift_bytes(&self, field_bytes: usize) -> usize {
        if self.opening_shift.is_some() {
            field_bytes
        } else {
            0
        }
    }

    /// The cells of every square set, in stored order.
    #[cfg(feature = "projected-l2")]
    pub fn square_set_cells(&self) -> impl ExactSizeIterator<Item = SquareSetCells> + '_ {
        self.square_sets.iter().map(|set| match set.cells {
            ProjectedCells::ResponsePlane { plane } => SquareSetCells::Plane {
                span: set.span.clone(),
                plane: plane as usize,
                planes: self.response_planes,
            },
            ProjectedCells::Response | ProjectedCells::Opening | ProjectedCells::InnerImage => {
                SquareSetCells::Interval(set.span.clone())
            }
        })
    }

    /// Check that the response norm the square sums bound is at most
    /// `cap_Z2`. On one chunk, with one plane the bound is the sum of the
    /// square sums of `I_Z`'s sets; with `δ ≥ 2` planes of radix `B` it is
    /// `(Σ_k B^k·⌈√S_k⌉)²`, where `S_k` sums the square sums of plane `k`'s
    /// sets. On `C ≥ 2` chunks it is `(Σ_i ⌈√V_i⌉)²` over each chunk's bound
    /// `V_i` of that form (`response_norm_bound`). Arithmetic is exact. The
    /// per-set caps alone do not imply it: the direct route caps every
    /// response piece at `Z_acc`, and every piece of the top plane caps at
    /// the whole plane's cap.
    ///
    /// A shifted response passes its shift `T` and linear sums `L_k` in
    /// `shifted`. Its linear-sum check requires `L_k² ≤ N·S_k` for every
    /// plane, which makes `L_k` the plane's exact integer sum; its bound is
    /// `U² + Δ² ≤ N·cap_Z2` with `U = Σ_k B^k·⌈√(N·S_k − L_k²)⌉` and
    /// `Δ = Σ_k B^k·L_k − T·N`, since `z = Σ_k B^k·ẑ_k − T·1`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when `square_sums` does not hold
    /// one sum per square set, or `shifted` does not match the level's shift
    /// and planes, [`AkitaError::Internal`] when a response set does not match
    /// the plane count or the level's chunks, or a shifted level has several
    /// chunks, which the level's checks rule out, and
    /// [`AkitaError::InvalidProof`] when a check fails or its arithmetic
    /// overflows.
    pub fn check_response_norm(
        &self,
        square_sums: &[u128],
        shifted: Option<ShiftedResponseSums<'_>>,
    ) -> Result<(), AkitaError> {
        if square_sums.len() != self.square_sets.len() {
            return Err(AkitaError::InvalidInput(
                "projected L2 square sums do not match the square sets".into(),
            ));
        }
        let chunk_sums = response_plane_sums(
            self.response_planes,
            self.num_chunks,
            self.square_sets
                .iter()
                .zip(square_sums)
                .map(|(set, &sum)| (set.cells, set.chunk, sum)),
        )?
        .ok_or(AkitaError::InvalidProof)?;
        match (&self.response_shift, shifted) {
            (None, None) => {}
            (Some(shift), Some(sums)) => {
                let [plane_sums] = chunk_sums.as_slice() else {
                    return Err(AkitaError::Internal(
                        "a shifted projected L2 response on several chunks".into(),
                    ));
                };
                return self.check_shifted_norm(shift, plane_sums, sums);
            }
            (None, Some(_)) | (Some(_), None) => {
                return Err(AkitaError::InvalidInput(
                    "projected L2 shift sums do not match the level's shift".into(),
                ))
            }
        }
        let bound = response_norm_bound(self.response_planes, &chunk_sums)
            .ok_or(AkitaError::InvalidProof)?;
        if bound > self.cap_z2 {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    fn check_shifted_norm(
        &self,
        shift: &ResponseShift,
        plane_sums: &[u128],
        sums: ShiftedResponseSums<'_>,
    ) -> Result<(), AkitaError> {
        if sums.linear_sums.len() != plane_sums.len() {
            return Err(AkitaError::InvalidInput(
                "projected L2 linear sums do not match the planes".into(),
            ));
        }
        shift.check_shift(sums.shift)?;
        let cells = shift.plane_cells;
        let radix = self.response_planes.radix();
        let mut weight = 1u128;
        let mut root_sum = 0u128;
        let mut mean = 0i128;
        for (plane, (&square_sum, &linear_sum)) in
            plane_sums.iter().zip(sums.linear_sums).enumerate()
        {
            if plane > 0 {
                weight = weight.checked_mul(radix).ok_or(AkitaError::InvalidProof)?;
            }
            let scaled = cells
                .checked_mul(square_sum)
                .ok_or(AkitaError::InvalidProof)?;
            let deviation = scaled
                .checked_sub(
                    linear_sum
                        .unsigned_abs()
                        .checked_mul(linear_sum.unsigned_abs())
                        .ok_or(AkitaError::InvalidProof)?,
                )
                .ok_or(AkitaError::InvalidProof)?;
            root_sum = weight
                .checked_mul(isqrt_ceil(deviation))
                .and_then(|term| root_sum.checked_add(term))
                .ok_or(AkitaError::InvalidProof)?;
            mean = i128::try_from(weight)
                .ok()
                .and_then(|weight| weight.checked_mul(linear_sum))
                .and_then(|term| mean.checked_add(term))
                .ok_or(AkitaError::InvalidProof)?;
        }
        let offset = i128::try_from(cells)
            .ok()
            .and_then(|cells| sums.shift.checked_mul(cells))
            .and_then(|offset| mean.checked_sub(offset))
            .ok_or(AkitaError::InvalidProof)?;
        let bound = root_sum
            .checked_mul(root_sum)
            .zip(offset.unsigned_abs().checked_mul(offset.unsigned_abs()))
            .and_then(|(root, offset)| root.checked_add(offset))
            .ok_or(AkitaError::InvalidProof)?;
        let cap = cells
            .checked_mul(self.cap_z2)
            .ok_or(AkitaError::InvalidProof)?;
        if bound > cap {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    /// Field challenges `λ` drawn at the level: `m` per part.
    #[must_use]
    pub fn image_challenges(&self) -> usize {
        self.parts.iter().map(ProjectedPartShape::outputs).sum()
    }

    /// Coefficients drawn at the level's `Stage2Batch` site: `ρ_σ` for every
    /// square set, then `ρ_{Π,j}` for every part, then on a shifted level
    /// `ρ_{L,k}` for every plane.
    #[must_use]
    pub fn stage2_batching_coefficients(&self) -> usize {
        self.square_sets.len()
            + self.parts.len()
            + self
                .response_shift
                .as_ref()
                .map_or(0, |shift| shift.linear_sum_bounds.len())
    }

    /// Byte length of the level's one absorbed message: every part's packed
    /// image, every square sum at its fixed width, then on a shifted level
    /// every plane's linear sum at its fixed width ([`signed_value_bytes`]).
    #[must_use]
    pub fn message_bytes(&self) -> usize {
        self.parts
            .iter()
            .map(ProjectedPartShape::packed_image_bytes)
            .chain(
                self.square_sets
                    .iter()
                    .map(ProjectedSquareSet::square_sum_bytes),
            )
            .chain(
                self.response_shift
                    .iter()
                    .flat_map(|shift| shift.linear_sum_bounds.iter())
                    .map(|&bound| signed_value_bytes(bound)),
            )
            .sum()
    }

    /// The projection plan of part `part`, selected exactly as the level's
    /// lift-budget check selected it.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when `part` is out of range.
    #[cfg(feature = "projected-l2")]
    pub fn projection_plan(
        &self,
        part: usize,
    ) -> Result<akita_projection::ProjectionPlan, AkitaError> {
        let part = self
            .parts
            .get(part)
            .ok_or_else(|| AkitaError::InvalidInput("projected part index out of range".into()))?;
        checks::select_plan(
            self.layout,
            self.modulus,
            self.domain_vars,
            part.square_norm_cap,
            part.cell_abs_bound,
            part.honest_abort_bits,
        )
    }
}
