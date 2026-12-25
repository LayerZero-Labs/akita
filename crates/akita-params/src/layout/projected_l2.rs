//! Stored form and derived shape of a projected-L2 level (#538).
//!
//! A level whose [`crate::CommittedGroupParams::projected_l2`] is set bounds
//! its response, opening and inner-image digits by an integer projection and
//! exact square sums instead of the Stage 1 digit-range proof
//! (`specs/projected-l2-norm-check.md`). [`ProjectedL2Params`] is the stored
//! form a schedule carries; [`ProjectedL2Shape`] is what
//! [`crate::FoldProofShape::derive`] resolves it to once the level passes its
//! admissibility checks, which need the `projected-l2` feature.

use crate::descriptor_bytes::{push_u128, push_u32, push_usize};
use std::ops::Range;

#[cfg(feature = "projected-l2")]
mod checks;
#[cfg(feature = "projected-l2")]
pub(crate) use checks::derive_shape;

/// Without the `projected-l2` feature no level may select the check.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn derive_shape(
    _lp: &crate::CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _domain_vars: usize,
    _predecessor_coeff_abs: Option<u64>,
) -> Result<ProjectedL2Shape, akita_error::AkitaError> {
    Err(akita_error::AkitaError::InvalidSetup(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

/// Domain tag of the stored form in a level descriptor. It follows the
/// setup-prefix flag byte, after which no other descriptor byte starts with
/// `a`, so a level with the form never encodes like one without it.
const DESCRIPTOR_TAG: &[u8] = b"akita-projected-l2-v1";

/// Committed cells a stored piece covers.
///
/// The level's fold-digit count `δ` fixes how its response is covered: at
/// `δ = 1` by one [`Self::Response`] piece, route (a); above by pieces of the
/// planes, [`Self::ResponsePlane`], route (b).
///
/// Variants are append-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ProjectedCells {
    /// Response digits `I_Z`.
    Response,
    /// The response digits of one fold-digit plane, `I_{Z,plane}`.
    ResponsePlane {
        /// Fold-digit index, below the level's fold-digit count.
        plane: u32,
    },
    /// Opening digits `I_E`.
    Opening,
    /// Inner-image digits `I_T`.
    InnerImage,
}

impl ProjectedCells {
    fn append_descriptor_bytes(self, bytes: &mut Vec<u8>) {
        match self {
            Self::Response => bytes.push(0),
            Self::ResponsePlane { plane } => {
                bytes.push(1);
                push_u32(bytes, plane);
            }
            Self::Opening => bytes.push(2),
            Self::InnerImage => bytes.push(3),
        }
    }
}

/// One stored piece: the cells of `cells` whose offset from the start of their
/// segment lies in `[start, end)`, in projected part `part`, with squared-norm
/// cap `cap`. A [`ProjectedCells::ResponsePlane`] piece covers only its
/// plane's cells inside that span.
///
/// Every piece is a square set, whose exact squared norm the level proves and
/// the verifier holds to `cap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedPiece {
    pub cells: ProjectedCells,
    pub start: usize,
    pub end: usize,
    pub part: u32,
    pub cap: u128,
}

/// Stored constants of one projected part `P_j`. Its honest squared-norm cap
/// `H_j` is the sum of its pieces' caps, and its cell bound `X_j` comes from
/// [`crate::CommittedGroupParams::projected_cell_bounds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedPart {
    /// `a_j`, the honest abort bits of the part's projection plan.
    pub honest_abort_bits: u32,
}

/// The deterministic bounds on the honest cells of a projected-L2 level
/// (`specs/projected-l2-norm-check.md`, D-W), from
/// [`crate::CommittedGroupParams::projected_cell_bounds`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedCellBounds {
    /// `min(β_∞, ⌊√cap_Z2⌋)`, the bound on a response coefficient.
    pub response: u128,
    /// The cell bound of each stored piece, in piece order.
    pub pieces: Vec<u128>,
    /// `X_j`, the largest piece bound of each part, in part order.
    pub parts: Vec<u128>,
}

/// Whether a projected-L2 level draws its fold challenges under the operator
/// norm certificate of their family.
///
/// A filtered draw costs prover and verifier more, so a schedule chooses it per
/// level, only where it lowers the proof size. A packed level's draw reads this
/// choice ([`crate::GroupOpenPhaseParams::fold_challenge_family`]); an
/// evaluation-trace level filters exactly when its L2 route has a certificate,
/// and its stored choice must say so.
///
/// Variants are append-only.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ChallengeFilter {
    /// Every challenge of the family.
    #[default]
    Unfiltered,
    /// The challenges the family's certificate row accepts.
    Certified,
}

impl ChallengeFilter {
    fn is_unfiltered(&self) -> bool {
        *self == Self::Unfiltered
    }
}

/// Stored form of a projected-L2 level.
///
/// It names no response-norm route: the fold-digit count fixes it
/// ([`ProjectedCells`]). Nor does it carry `cap_Z2`, the enforced cap on the
/// response's squared norm, whose one stored copy is A's `response_l2_sq_cap`;
/// under route (b) the level's checks recompute it from the plane caps and
/// reject a disagreement.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedL2Params {
    pub parts: Vec<ProjectedPart>,
    pub pieces: Vec<ProjectedPiece>,
    /// Omitted when unfiltered, and read as unfiltered when absent.
    #[serde(default, skip_serializing_if = "ChallengeFilter::is_unfiltered")]
    pub challenge_filter: ChallengeFilter,
}

impl ProjectedL2Params {
    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        bytes.extend_from_slice(DESCRIPTOR_TAG);
        push_usize(bytes, self.parts.len());
        for part in &self.parts {
            push_u32(bytes, part.honest_abort_bits);
        }
        push_usize(bytes, self.pieces.len());
        for piece in &self.pieces {
            piece.cells.append_descriptor_bytes(bytes);
            push_usize(bytes, piece.start);
            push_usize(bytes, piece.end);
            push_u32(bytes, piece.part);
            push_u128(bytes, piece.cap);
        }
        bytes.push(match self.challenge_filter {
            ChallengeFilter::Unfiltered => 0,
            ChallengeFilter::Certified => 1,
        });
    }
}

/// One projected part of a derived shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedPartShape {
    square_norm_cap: u128,
    cell_abs_bound: u32,
    honest_abort_bits: u32,
    outputs: usize,
    packed_image_bytes: usize,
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
    cells: ProjectedCells,
    span: Range<usize>,
    part: usize,
    cap: u128,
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
    /// that holds `cap_σ`.
    #[must_use]
    pub const fn square_sum_bytes(&self) -> usize {
        ((u128::BITS - self.cap.leading_zeros()) as usize).div_ceil(8)
    }
}

/// Public shape of a projected-L2 level's norm check, resolved from its stored
/// form by [`crate::FoldProofShape::derive`] after the level's checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Shape {
    modulus: u128,
    domain_vars: usize,
    parts: Vec<ProjectedPartShape>,
    square_sets: Vec<ProjectedSquareSet>,
    cap_z2: u128,
}

impl ProjectedL2Shape {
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

    /// `cap_Z2`, the enforced cap on the response's squared norm.
    #[must_use]
    pub const fn cap_z2(&self) -> u128 {
        self.cap_z2
    }

    /// Field challenges `λ` drawn at the level: `m` per part.
    #[must_use]
    pub fn image_challenges(&self) -> usize {
        self.parts.iter().map(ProjectedPartShape::outputs).sum()
    }

    /// Byte length of the level's one absorbed message: every part's packed
    /// image, then every square sum at its fixed width.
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
            .sum()
    }

    /// The projection plan of part `part`, selected exactly as the level's
    /// lift-budget check selected it.
    ///
    /// # Errors
    ///
    /// Returns [`akita_error::AkitaError::InvalidInput`] when `part` is out of
    /// range.
    #[cfg(feature = "projected-l2")]
    pub fn projection_plan(
        &self,
        part: usize,
    ) -> Result<akita_projection::ProjectionPlan, akita_error::AkitaError> {
        let part = self.parts.get(part).ok_or_else(|| {
            akita_error::AkitaError::InvalidInput("projected part index out of range".into())
        })?;
        checks::select_plan(
            self.modulus,
            self.domain_vars,
            part.square_norm_cap,
            part.cell_abs_bound,
            part.honest_abort_bits,
        )
    }
}

#[cfg(all(test, feature = "projected-l2"))]
mod tests;

#[cfg(test)]
mod wire_tests {
    use super::DESCRIPTOR_TAG;
    use crate::test_fixtures::ProjectedL2Fixture;

    #[test]
    fn a_stored_form_appends_to_the_level_descriptor() {
        let fixture = ProjectedL2Fixture::new(1);
        let plain = fixture.lp.canonical_descriptor_bytes();
        let mut lp = fixture.lp.clone();
        lp.projected_l2 = Some(fixture.stored());
        let bytes = lp.canonical_descriptor_bytes();
        let suffix = bytes.strip_prefix(plain.as_slice()).unwrap();
        assert!(suffix.starts_with(DESCRIPTOR_TAG));
    }

    #[cfg(not(feature = "projected-l2"))]
    #[test]
    fn without_the_feature_a_projected_level_has_no_shape() {
        use crate::test_fixtures::projected_l2_relation_geometry;
        use crate::FoldProofShape;
        use akita_error::AkitaError;

        let fixture = ProjectedL2Fixture::new(1);
        let mut lp = fixture.lp.clone();
        lp.projected_l2 = Some(fixture.stored());
        let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
        let Err(AkitaError::InvalidSetup(message)) =
            FoldProofShape::derive(&lp, &fixture.opening, 1, geometry, None, None)
        else {
            panic!("a projected level derived a shape without the feature");
        };
        assert!(
            message.contains("requires the projected-l2 feature"),
            "{message}"
        );
    }
}
