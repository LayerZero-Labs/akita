//! Stored form and derived shape of a projected-L2 level (#538).
//!
//! A level whose [`CommittedGroupParams::projected_l2`] is set bounds
//! its response, opening and inner-image digits by an integer projection and
//! exact square sums instead of the Stage 1 digit-range proof
//! (`specs/projected-l2-norm-check.md`). [`ProjectedL2Params`] is the stored
//! form a schedule carries; [`ProjectedL2Shape`] is what
//! [`crate::FoldProofShape::derive`] resolves it to once the level passes its
//! admissibility checks, which need the `projected-l2` feature.

use crate::descriptor_bytes::{push_u128, push_u32, push_usize};
use crate::dispatch::{opening_ring_dim_supported_for_tier, outer_ring_dim_supported_for_tier};
use crate::layout::digit_math::isqrt_ceil;
use crate::signed_digit::balanced_digit_abs;
use crate::sis::is_narrow_outer_opening_dimension;
use crate::{
    protocol_dispatch_tier_for_sis_profile, CommittedGroupParams, GadgetDigits,
    GroupOpenPhaseParams, InnerCommitSecurityRoute, OpeningMethod, SegmentBound,
    SisModulusProfileId, SisTableDigest,
};
use akita_challenges::{FoldChallengeDistribution, OperatorNormRejection};
use akita_error::AkitaError;
use std::ops::Range;

#[cfg(feature = "projected-l2")]
mod cells;
#[cfg(feature = "projected-l2")]
mod checks;
mod planes;
#[cfg(feature = "projected-l2")]
pub use cells::SquareSetCells;
#[cfg(feature = "projected-l2")]
pub(crate) use checks::{check_level, derive_shape, has_plan};
pub use planes::ResponsePlanes;
use planes::{digit_norm_bound, response_norm_bound};

/// Without the `projected-l2` feature a build cannot run the check: a level
/// that selects it is a capability gap of the build, not a malformed row.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn derive_shape(
    _lp: &CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _domain_vars: usize,
    _predecessor_coeff_abs: Option<u64>,
) -> Result<ProjectedL2Shape, AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

/// Without the `projected-l2` feature a build cannot run the check.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn has_plan(
    _lp: &CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _predecessor_coeff_abs: Option<u64>,
    _domain_vars: usize,
) -> Result<bool, AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

/// Without the `projected-l2` feature a build cannot run the check.
#[cfg(not(feature = "projected-l2"))]
pub(crate) fn check_level(
    _lp: &CommittedGroupParams,
    _stored: &ProjectedL2Params,
    _opening_batch: &crate::OpeningClaimsLayout,
    _extension_degree: usize,
    _predecessor_coeff_abs: Option<u64>,
) -> Result<(), AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "projected L2 norm check requires the projected-l2 feature".into(),
    ))
}

/// `δ − 1`, the top plane of the response digits `digits`.
pub(crate) fn response_top_plane(digits: GadgetDigits) -> Result<usize, AkitaError> {
    digits
        .num_digits
        .checked_sub(1)
        .ok_or_else(|| AkitaError::InvalidSetup("projected L2 level has no fold digit".into()))
}

/// `(M, H_low)` for the response digits `digits`, `δ` digits of radix `B`:
/// `M = B^{δ−1}` is the weight of the top plane, and
/// `H_low = (B/2)·(1 + B + … + B^{δ−2})` bounds the part of a response
/// coefficient below it, every lower digit being balanced. `None` on
/// overflow.
pub(crate) fn top_plane_scale(digits: GadgetDigits) -> Option<(u128, u128)> {
    let radix = 1u128.checked_shl(digits.log_basis)?;
    let (scale, low_weights) = (1..digits.num_digits)
        .try_fold((1u128, 0u128), |(scale, sum), _| {
            Some((scale.checked_mul(radix)?, sum.checked_add(scale)?))
        })?;
    Some((
        scale,
        low_weights.checked_mul(balanced_digit_abs(digits.log_basis)?)?,
    ))
}

impl CommittedGroupParams {
    /// The response digits `ẑ` of a projected-L2 level: `δ`, the fold-digit
    /// count, digits of the stored radix [`ProjectedL2Params::response_log_basis`];
    /// `None` on a fold without the projected L2 norm check. The level's
    /// shape carries them as [`ResponsePlanes`], which the steps that
    /// decompose and recompose `ẑ` read.
    #[must_use]
    pub fn projected_response_digits(&self) -> Option<GadgetDigits> {
        self.projected_l2
            .as_ref()
            .map(|stored| GadgetDigits::new(stored.response_log_basis, self.num_digits_fold()))
    }

    /// The fold digits `ẑ` of `group`, a group this level opens: the response
    /// digits on a projected-L2 level ([`Self::projected_response_digits`]),
    /// and otherwise the group's fold-digit count in its opening radix. The
    /// fold gadget, which recomposes `z` from `ẑ`, reads its radix here.
    ///
    /// A projected-L2 level's one group is its own: the level checks
    /// ([`FoldProofShape::derive`](crate::FoldProofShape::derive)) refuse a
    /// projected-L2 level that opens a precommitted or setup-prefix group, so
    /// every group a checked level hands here takes the response digits.
    #[must_use]
    pub fn fold_digits(&self, group: &GroupOpenPhaseParams) -> GadgetDigits {
        self.projected_response_digits()
            .unwrap_or_else(|| GadgetDigits::new(group.log_basis_open(), group.num_digits_fold()))
    }

    /// `cap_Z2`, the cap on `‖z‖²` the verifier's response-norm check
    /// enforces ([`ProjectedL2Shape::check_response_norm`]), or `None` on a
    /// fold without the projected L2 norm check. Every response cap derives
    /// from the stored acceptance cap `Z_acc`, and a piece whose cap is not
    /// its envelope is rejected. It reads only the stored form, the response
    /// digits ([`Self::projected_response_digits`]) and the chunk count `C`;
    /// whether the level is admissible, the plane partition included, is the
    /// level checks'. The level's checks and trusted catalog admission both
    /// read it.
    ///
    /// Under the direct route every response piece's cap is `Z_acc`. Under
    /// the digit-norm route, with `B` the response radix, `N` the cells of
    /// one chunk's plane, `M = B^{δ−1}` and `H_low = (B/2)(M − 1)/(B − 1)`, a
    /// plane below the top caps at `N·(B/2)²`, a bound on every cell that
    /// splits by cell count, so a piece of `n` of its cells caps at
    /// `n·(B/2)²`. Each chunk's top plane caps at
    /// `⌈((√Z_acc + √N·H_low)/M)²⌉`, sized from the whole `Z_acc` and a
    /// bound on the whole plane only, so every piece of it caps at the whole
    /// top-plane cap. Every chunk's response has the same cells
    /// (`witness_unit_lengths`), so `N` is the cells of the top plane's
    /// pieces, which partition the chunks' top planes, over `C`.
    ///
    /// On one chunk, `cap_Z2` is `Z_acc` under the direct route and
    /// `(Σ_k B^k·⌈√cap_k⌉)²` over the plane caps `cap_k` under the
    /// digit-norm route. On `C ≥ 2` chunks it is the response-norm check's
    /// honest cap `⌈(√(C·Z_acc) + C·ε)²⌉`, with `ε = 1` under the direct
    /// route and `ε = √N·B(M − 1)/(B − 1) + Σ_{k<δ} B^k` under the
    /// digit-norm route; the digit-norm value rounds its three cross terms up
    /// apart, at most 2 above the ceiling (`chunked_response_cap`).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the level has no fold digit
    /// or no witness chunk, its response radix is below 2 under the
    /// digit-norm route, a response piece's cap is not its envelope, a piece
    /// names a plane outside the fold, the top plane's cells do not split
    /// evenly over the chunks, or an envelope overflows `u128`, the top-plane
    /// cap's exact cross term `4·H_low²·Z_acc·N` first. Such a level fails
    /// closed: it has no shape and no admitted schedule carries it.
    pub fn projected_response_cap(&self) -> Result<Option<u128>, AkitaError> {
        let (Some(stored), Some(digits)) = (&self.projected_l2, self.projected_response_digits())
        else {
            return Ok(None);
        };
        let acceptance_cap = stored.response_acceptance_cap;
        let overflow =
            || AkitaError::InvalidSetup("projected L2 level: a response envelope overflows".into());
        let chunks = u128::try_from(self.witness_chunk.num_chunks)
            .ok()
            .filter(|&chunks| chunks > 0)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("projected L2 level: no witness chunk".into())
            })?;
        let check = |piece: &ProjectedPiece, expected: u128| {
            if piece.cap == expected {
                Ok(())
            } else {
                Err(AkitaError::InvalidSetup(format!(
                    "projected L2 level: response piece {piece:?} has cap {}, not its \
                     envelope {expected}",
                    piece.cap
                )))
            }
        };
        let planes = digits.num_digits;
        let top_plane = response_top_plane(digits)?;
        if top_plane == 0 {
            for piece in stored
                .pieces
                .iter()
                .filter(|piece| piece.cells == ProjectedCells::Response)
            {
                check(piece, acceptance_cap)?;
            }
            if chunks == 1 {
                return Ok(Some(acceptance_cap));
            }
            return chunked_response_cap(acceptance_cap, chunks, 0, 0, 1)
                .map(Some)
                .ok_or_else(overflow);
        }
        projected_digit_abs(digits.log_basis)?;
        let radix = 1u128.checked_shl(digits.log_basis).ok_or_else(overflow)?;
        let plane_pieces = || {
            stored.pieces.iter().filter_map(|piece| match piece.cells {
                ProjectedCells::ResponsePlane { plane } => Some((piece, plane as usize)),
                ProjectedCells::Response | ProjectedCells::Opening | ProjectedCells::InnerImage => {
                    None
                }
            })
        };
        let cells = |piece: &ProjectedPiece| {
            piece
                .end
                .checked_sub(piece.start)
                .and_then(|span| u128::try_from(span / planes).ok())
                .ok_or_else(overflow)
        };
        let top_cells = plane_pieces()
            .filter(|&(_, plane)| plane == top_plane)
            .try_fold(0u128, |sum, (piece, _)| {
                sum.checked_add(cells(piece)?).ok_or_else(overflow)
            })?;
        if !top_cells.is_multiple_of(chunks) {
            return Err(AkitaError::InvalidSetup(format!(
                "projected L2 level: {top_cells} top-plane cells do not split evenly over \
                 {chunks} witness chunks"
            )));
        }
        let chunk_cells = top_cells / chunks;
        let top_cap = response_plane_envelope(acceptance_cap, digits, top_plane, chunk_cells)
            .ok_or_else(overflow)?;
        let mut plane_caps = vec![0u128; planes];
        if let Some(cap) = plane_caps.get_mut(top_plane) {
            *cap = top_cap;
        }
        for (piece, plane) in plane_pieces() {
            let expected = match plane.cmp(&top_plane) {
                std::cmp::Ordering::Less => {
                    let expected =
                        response_plane_envelope(acceptance_cap, digits, plane, cells(piece)?)
                            .ok_or_else(overflow)?;
                    let plane_cap = plane_caps.get_mut(plane).ok_or_else(overflow)?;
                    *plane_cap = plane_cap.checked_add(expected).ok_or_else(overflow)?;
                    expected
                }
                std::cmp::Ordering::Equal => top_cap,
                std::cmp::Ordering::Greater => {
                    return Err(AkitaError::InvalidSetup(
                        "projected L2 level: a piece names a plane outside the fold".into(),
                    ))
                }
            };
            check(piece, expected)?;
        }
        if chunks == 1 {
            return digit_norm_bound(radix, &plane_caps)
                .map(Some)
                .ok_or_else(overflow);
        }
        // `w = B(M − 1)/(B − 1) = 2·H_low` and `p = Σ_{k<δ} B^k = w/B + M`.
        let (top_scale, low_reach) = top_plane_scale(digits).ok_or_else(overflow)?;
        let w = low_reach.checked_mul(2).ok_or_else(overflow)?;
        let p = (w / radix).checked_add(top_scale).ok_or_else(overflow)?;
        chunked_response_cap(acceptance_cap, chunks, w, chunk_cells, p)
            .map(Some)
            .ok_or_else(overflow)
    }
}

/// `cap_Z2` of a level of `c ≥ 2` chunks, the response-norm check's honest
/// cap `⌈(√(c·z) + c·ε)²⌉` with `ε = w·√n + p`: `w = 0`, `p = 1` under the
/// direct route, and `w = B(M − 1)/(B − 1)`, `p = Σ_{k<δ} B^k` under the
/// digit-norm route. Expanded, the square is
/// `c·z + c²w²n + c²p² + √(4c³w²zn) + √(4c³p²z) + √(4c⁴w²p²n)`, and each
/// cross term rounds up apart: the value is at least the ceiling and at most
/// 2 above it, and is the ceiling when at most one cross term is nonzero.
/// `None` when a term overflows `u128`.
fn chunked_response_cap(z: u128, c: u128, w: u128, n: u128, p: u128) -> Option<u128> {
    let c_sq = c.checked_mul(c)?;
    let four_c_cubed = c_sq.checked_mul(c)?.checked_mul(4)?;
    let w_sq_n = w.checked_mul(w)?.checked_mul(n)?;
    let p_sq = p.checked_mul(p)?;
    [
        c.checked_mul(z)?,
        c_sq.checked_mul(w_sq_n)?,
        c_sq.checked_mul(p_sq)?,
        isqrt_ceil(four_c_cubed.checked_mul(w_sq_n)?.checked_mul(z)?),
        isqrt_ceil(four_c_cubed.checked_mul(p_sq)?.checked_mul(z)?),
        isqrt_ceil(
            four_c_cubed
                .checked_mul(c)?
                .checked_mul(w_sq_n)?
                .checked_mul(p_sq)?,
        ),
    ]
    .into_iter()
    .try_fold(0u128, u128::checked_add)
}

/// The honest prover's fold acceptance check on one group's response, which
/// [`CommittedGroupParams::fold_acceptance`] derives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldAcceptance {
    /// `(R⁻, R⁺)` with `−R⁻ ≤ c ≤ R⁺` required of every response coefficient,
    /// the balanced range of the fold digits, or `None` when no digit range
    /// applies.
    pub digit_range: Option<(u128, u128)>,
    /// The cap on `‖z‖²`, summed over a chunked fold's chunk responses, or
    /// `None` when no norm is checked.
    pub response_l2_sq_cap: Option<u128>,
}

impl CommittedGroupParams {
    /// The fold acceptance check on the response of `group`, a group this
    /// level opens.
    ///
    /// On a projected-L2 level the level's one group accepts iff
    /// `Σ_i ‖z^{(i)}‖² ≤ Z_acc` over its chunk responses `z^{(i)}`, with
    /// `Z_acc` the stored [`ProjectedL2Params::response_acceptance_cap`] and
    /// no digit range: every response cap of the level derives from `Z_acc`
    /// ([`Self::projected_response_cap`]), so an accepted response passes the
    /// verifier's response-norm check and every square-set cap of its
    /// response. Any other group keeps its fold digits in their balanced
    /// range and, under an L2 A route, `‖z‖²` within that route's cap.
    #[must_use]
    pub fn fold_acceptance(&self, group: &GroupOpenPhaseParams) -> FoldAcceptance {
        if let Some(stored) = &self.projected_l2 {
            return FoldAcceptance {
                digit_range: None,
                response_l2_sq_cap: Some(stored.response_acceptance_cap),
            };
        }
        let response_l2_sq_cap = match group.inner_commit_matrix_params().security_route() {
            InnerCommitSecurityRoute::Linf(_)
            | InnerCommitSecurityRoute::LinfSmallModulus { .. } => None,
            InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } => Some(response_l2_sq_cap),
        };
        FoldAcceptance {
            digit_range: Some(group.fold_acceptance_digit_bounds()),
            response_l2_sq_cap,
        }
    }
}

/// The digit-norm envelope of `cells` cells of response plane `plane`, from
/// the acceptance cap `Z_acc` and the response digits: `cells·(B/2)²` below
/// the top plane, and on it `⌈((√Z_acc + √N·H_low)/M)²⌉` with `N = cells`
/// the top plane's cells ([`CommittedGroupParams::projected_response_cap`]).
/// `None` below radix 2, for a plane outside the digits, or when a term
/// overflows `u128`.
pub(crate) fn response_plane_envelope(
    acceptance_cap: u128,
    digits: GadgetDigits,
    plane: usize,
    cells: u128,
) -> Option<u128> {
    let top_plane = response_top_plane(digits).ok()?;
    let half = balanced_digit_abs(digits.log_basis)?;
    match plane.cmp(&top_plane) {
        std::cmp::Ordering::Less => half.checked_mul(half)?.checked_mul(cells),
        std::cmp::Ordering::Equal => {
            let (top_scale, low_reach) = top_plane_scale(digits)?;
            top_plane_cap(acceptance_cap, cells, low_reach, top_scale)
        }
        std::cmp::Ordering::Greater => None,
    }
}

/// Bound on a balanced digit of radix `2^log_basis` in a projected-L2 cell.
pub(crate) fn projected_digit_abs(log_basis: u32) -> Result<u128, AkitaError> {
    balanced_digit_abs(log_basis).ok_or_else(|| {
        AkitaError::InvalidSetup("projected L2 radix is below 2 or past 2^128".into())
    })
}

/// `⌈((√z + √n·h)/m)²⌉`, the least `c` with `c·m² − z − n·h² ≥ √(4h²·z·n)`;
/// the left side is an integer, so the root may be rounded up. `None` when a
/// term, `4h²·z·n` first, overflows `u128`.
fn top_plane_cap(z: u128, n: u128, h: u128, m: u128) -> Option<u128> {
    let cross_sq = h
        .checked_mul(h)?
        .checked_mul(4)?
        .checked_mul(z)?
        .checked_mul(n)?;
    let numerator = h
        .checked_mul(h)?
        .checked_mul(n)?
        .checked_add(z)?
        .checked_add(isqrt_ceil(cross_sq))?;
    Some(numerator.div_ceil(m.checked_mul(m)?))
}

/// Domain tag of the stored form in a level descriptor, after the
/// setup-prefix flag byte. Without the form, a level's descriptor is followed
/// by a little-endian `u64` group count at the root, which these eight bytes
/// would make larger than any group limit, or by the D key's modulus-profile
/// tag at a recursive level, which is never `a`. So a level with the form
/// never encodes like one without it.
const DESCRIPTOR_TAG: &[u8] = b"akita-projected-l2-v1";

/// Committed cells a stored piece covers.
///
/// The level's fold-digit count `δ` fixes how its response is covered: at
/// `δ = 1` by [`Self::Response`] pieces, at most one per part (the direct
/// route); above by pieces of the planes, [`Self::ResponsePlane`] (the
/// digit-norm route).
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
/// plane's cells inside that span. On a level of several witness chunks a
/// segment is its chunks' segments in chunk order, and the level checks
/// require every piece to lie in one chunk's.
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
/// [`CommittedGroupParams::projected_cell_bounds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedPart {
    /// `a_j`, the honest abort bits of the part's projection plan.
    pub honest_abort_bits: u32,
}

/// The deterministic bounds on the honest cells of a projected-L2 level
/// (`specs/projected-l2-norm-check.md`), from
/// [`CommittedGroupParams::projected_cell_bounds`].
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

/// The fold-challenge family a projected-L2 level draws at its draw dimension
/// (`d_A`, or the packing subring's `s`).
///
/// A filtered draw costs prover and verifier more, so a schedule chooses it per
/// level, only where it lowers the proof size. Both branches of
/// [`crate::GroupOpenPhaseParams::fold_challenge_family`] read the choice on a
/// projected-L2 level; any other level keeps the selective-L2 rule. The
/// choice also fixes the shell, which the group's stored challenge config
/// must match ([`Self::check_config`]).
///
/// Variants are append-only.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ChallengeFilter {
    /// Every challenge of the production family of the draw dimension.
    #[default]
    Unfiltered,
    /// The challenges that the certificate row of the stored family at the
    /// draw dimension accepts. At 128, 256 and 512 that family is the
    /// production one; an evaluation-trace draw at 64 swaps to the certified
    /// (31, 11) shell.
    Certified,
}

impl ChallengeFilter {
    fn is_unfiltered(&self) -> bool {
        *self == Self::Unfiltered
    }

    /// The operator-norm rejection a draw of `config` at `ring_d` applies
    /// under this choice.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a certified choice without a
    /// certificate row for `config` at `ring_d`, and
    /// [`AkitaError::UnsupportedSchedule`] for one without the `projected-l2`
    /// feature.
    #[cfg_attr(
        not(feature = "projected-l2"),
        expect(unused_variables, reason = "only the certificate lookup reads them")
    )]
    pub(crate) fn rejection(
        self,
        config: &FoldChallengeDistribution,
        ring_d: usize,
    ) -> Result<Option<OperatorNormRejection>, AkitaError> {
        match self {
            Self::Unfiltered => Ok(None),
            #[cfg(feature = "projected-l2")]
            Self::Certified => config
                .projected_l2_operator_norm_rejection(ring_d)
                .map(Some)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup(format!(
                        "certified challenge filter without a certificate row for {config:?} at \
                         ring dimension {ring_d}"
                    ))
                }),
            #[cfg(not(feature = "projected-l2"))]
            Self::Certified => Err(AkitaError::UnsupportedSchedule(
                "certified challenge filter requires the projected-l2 feature".into(),
            )),
        }
    }

    /// Check that `group`'s stored challenge config is the shell this choice
    /// draws at the group's draw dimension (`d_A`, or the packing subring's
    /// `s`): the production family when unfiltered, a family with a
    /// certificate row there when certified. The level's checks and trusted
    /// catalog admission both run it.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for any other config.
    pub fn check_config(self, group: &GroupOpenPhaseParams) -> Result<(), AkitaError> {
        let config = group.fold_challenge_config();
        let draw_dimension = match group.opening_method() {
            OpeningMethod::EvaluationTrace => group.inner_commit_matrix_params().ring_dimension(),
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
        };
        if self == Self::Unfiltered
            && FoldChallengeDistribution::production_for_ring_dim(draw_dimension).as_ref()
                != Some(&config)
        {
            return Err(AkitaError::InvalidSetup(format!(
                "an unfiltered draw of {config:?}, not the production family at ring \
                 dimension {draw_dimension}"
            )));
        }
        self.rejection(&config, draw_dimension).map(|_| ())
    }
}

/// The rule a level's fold challenges are drawn under. Callers pass the rule
/// of the level whose group they draw, [`CommittedGroupParams::fold_challenge_rule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldChallengeRule {
    /// A digit-range level. An evaluation-trace group filters exactly when
    /// its A route is L2 and its family has a selective-L2 certificate row; a
    /// packed group on an L2 route draws its subring's certified filter
    /// whenever the table has one.
    SelectiveL2,
    /// A projected-L2 level: its stored filter choice.
    ProjectedL2(ChallengeFilter),
}

/// Stored form of a projected-L2 level.
///
/// It names no response-norm route: the fold-digit count fixes it
/// ([`ProjectedCells`]). Every response cap derives from
/// [`Self::response_acceptance_cap`]: the level's checks reject a response
/// piece whose cap is not its derived envelope, and the level unless A's
/// stored `response_l2_sq_cap` equals the derived `cap_Z2`, the enforced cap
/// on the response's squared norm.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedL2Params {
    /// `Z_acc`, the cap on `‖z‖²` of the honest prover's acceptance event.
    pub response_acceptance_cap: u128,
    /// `log₂ B`, the radix of the response digits `ẑ`, which the level's
    /// fold-digit count `δ` counts. The opening digits `ê` keep
    /// `log_basis_open`; read through
    /// [`CommittedGroupParams::projected_response_digits`]. At `δ = 1` the
    /// response is its one digit and no bound, cap or price reads the radix,
    /// so the level checks hold it to its canonical value there,
    /// `log_basis_open`: the radix a digit-range level's single fold digit
    /// takes.
    pub response_log_basis: u32,
    /// The parts, in the order of the level's projections. The order of parts
    /// and pieces is not canonical; the level descriptor binds the stored one.
    pub parts: Vec<ProjectedPart>,
    /// The pieces, in the order of the level's square sets.
    pub pieces: Vec<ProjectedPiece>,
    /// Omitted in text formats when unfiltered, and read as unfiltered when
    /// absent.
    #[serde(default)]
    pub challenge_filter: ChallengeFilter,
}

/// Extension seam: projected L2 norm check (#538). Where the planner places
/// a projected-L2 level, the response digits it gives that level and the
/// rings B and D may take in its schedule. A policy without one places none.
///
/// The planner offers projected-L2 folds beside the digit-range ones at
/// `fold_level`, after a digit-range fold, and ends no schedule at the level
/// that reads a projected-L2 witness; a planned schedule has at most one
/// projected-L2 level. The placement only adds candidates, so the planned
/// schedule is never worse under the policy's selection objective (setup,
/// then exact work score, then proof bytes) than the one planned without it;
/// its proof bytes do not grow while its setup and score tie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedL2Placement {
    /// The fold level of the projected-L2 level; the root has none.
    pub fold_level: usize,
    /// The response digits `ẑ` of the projected-L2 level.
    pub response_digits: ProjectedResponseDigits,
    /// The ring dimensions B and D may take at every level of a schedule
    /// with a placement, ascending, beside the B and D domains of the
    /// policy's ring-dimension schedule; the planner offers each one that
    /// divides the level's `d_A`, fits the role's ceiling and, when narrow,
    /// has a key in the policy's L∞ table.
    pub outer_opening_ring_dims: &'static [usize],
}

impl ProjectedL2Placement {
    /// Reject a placement this build cannot plan under `sis_modulus_profile`
    /// and the L∞ table `sis_table_digest`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] without the `projected-l2`
    /// feature, at the root, for split response digits whose count is not a
    /// power of two above one or whose radix has no balanced digit bound
    /// below `2^31`, or for a ring list that is empty, not ascending, names a
    /// ring the profile's B or D dispatch does not admit, or names a narrow
    /// ring the L∞ table has no key for.
    pub fn validate(
        self,
        sis_modulus_profile: SisModulusProfileId,
        sis_table_digest: SisTableDigest,
    ) -> Result<(), AkitaError> {
        if !cfg!(feature = "projected-l2") {
            return Err(AkitaError::InvalidSetup(
                "a projected-L2 placement requires the projected-l2 feature".into(),
            ));
        }
        if self.fold_level == 0 {
            return Err(AkitaError::InvalidSetup(
                "a projected-L2 placement at the root".into(),
            ));
        }
        if let ProjectedResponseDigits::DigitNorm {
            fold_digits,
            log_basis,
        } = self.response_digits
        {
            if fold_digits < 2 || !fold_digits.is_power_of_two() {
                return Err(AkitaError::InvalidSetup(format!(
                    "a projected-L2 placement of {fold_digits} split response digits"
                )));
            }
            if !(1..=31).contains(&log_basis) {
                return Err(AkitaError::InvalidSetup(format!(
                    "a projected-L2 placement of response radix 2^{log_basis}"
                )));
            }
        }
        let tier = protocol_dispatch_tier_for_sis_profile(sis_modulus_profile);
        let rings = self.outer_opening_ring_dims;
        if rings.is_empty()
            || rings.windows(2).any(|pair| pair[0] >= pair[1])
            || rings.iter().any(|&d| {
                !outer_ring_dim_supported_for_tier(tier, d)
                    || !opening_ring_dim_supported_for_tier(tier, d)
                    || (is_narrow_outer_opening_dimension(d)
                        && SisTableDigest::for_outer_opening_dimensions([d]) != sis_table_digest)
            })
        {
            return Err(AkitaError::InvalidSetup(format!(
                "a projected-L2 placement of B and D rings {rings:?} under {sis_modulus_profile:?} \
                 and {sis_table_digest:?}"
            )));
        }
        Ok(())
    }
}

/// Extension seam: projected L2 norm check (#538). The response digits `ẑ` a
/// placement gives its projected-L2 level. Their count `δ` fixes the level's
/// response-norm route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectedResponseDigits {
    /// `δ = 1`, checked on the direct route. The one digit takes the level's
    /// opening radix, the value the level checks hold it to
    /// ([`ProjectedL2Params::response_log_basis`]).
    Direct,
    /// `δ = fold_digits`, at least two, digits of radix `2^log_basis`,
    /// checked on the digit-norm route.
    DigitNorm { fold_digits: usize, log_basis: u32 },
}

impl ProjectedResponseDigits {
    /// `δ`, the fold-digit count of the response.
    #[must_use]
    pub const fn fold_digits(self) -> usize {
        match self {
            Self::Direct => 1,
            Self::DigitNorm { fold_digits, .. } => fold_digits,
        }
    }

    /// The stored response radix ([`ProjectedL2Params::response_log_basis`])
    /// of a level whose opening radix is `2^log_basis_open`.
    #[must_use]
    pub const fn log_basis(self, log_basis_open: u32) -> u32 {
        match self {
            Self::Direct => log_basis_open,
            Self::DigitNorm { log_basis, .. } => log_basis,
        }
    }
}

/// Text formats omit an unfiltered challenge filter. Binary formats are
/// positional, so they always carry it.
impl serde::Serialize for ProjectedL2Params {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let omit_filter = serializer.is_human_readable() && self.challenge_filter.is_unfiltered();
        let mut state = serializer.serialize_struct("ProjectedL2Params", 5)?;
        state.serialize_field("response_acceptance_cap", &self.response_acceptance_cap)?;
        state.serialize_field("response_log_basis", &self.response_log_basis)?;
        state.serialize_field("parts", &self.parts)?;
        state.serialize_field("pieces", &self.pieces)?;
        if omit_filter {
            state.skip_field("challenge_filter")?;
        } else {
            state.serialize_field("challenge_filter", &self.challenge_filter)?;
        }
        state.end()
    }
}

impl ProjectedL2Params {
    /// The stored form of `lp` as a projected-L2 level of one part, whose
    /// pieces each cover one chunk's whole response plane, opening digits
    /// `ê` or inner-image digits `t̂`, chunk by chunk, each at its envelope: a
    /// response plane's from `response_acceptance_cap`
    /// ([`CommittedGroupParams::projected_response_cap`]), and `n·(b/2)²`
    /// for the `n` balanced digits of radix `b` of `ê` and of `t̂`.
    ///
    /// `lp` is a level of one group whose fold-digit count is the
    /// response's `δ`. The level checks run on the level this form
    /// completes, not here.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`crate::WitnessLayout::new`], and
    /// [`AkitaError::InvalidSetup`] when `lp` has a witness unit other than
    /// one per chunk, a chunk's response cells do not split into its planes,
    /// a radix has no balanced digit bound, or an envelope overflows `u128`.
    pub fn whole_segments(
        lp: &CommittedGroupParams,
        opening_batch: &crate::OpeningClaimsLayout,
        extension_degree: usize,
        response_acceptance_cap: u128,
        response_log_basis: u32,
        challenge_filter: ChallengeFilter,
        honest_abort_bits: u32,
    ) -> Result<Self, AkitaError> {
        let field_bits = lp.inner().matrix.sis_modulus_profile().field_bits();
        let relation =
            crate::RelationWitnessGeometry::for_level(lp, opening_batch, extension_degree)?;
        let num_chunks = lp.witness_chunk.num_chunks;
        let layout = crate::WitnessLayout::new(
            lp,
            opening_batch,
            &relation,
            num_chunks,
            crate::RelationQuotientPlan::for_field_bits(lp, field_bits)?,
        )?;
        if layout.units().len() != num_chunks {
            return Err(AkitaError::InvalidSetup(
                "a projected-L2 level has one witness unit per chunk".into(),
            ));
        }
        let overflow = || AkitaError::InvalidSetup("projected L2 envelope overflows u128".into());
        let digits = GadgetDigits::new(response_log_basis, lp.num_digits_fold());
        let own = lp.own_group();
        let mut pieces = Vec::new();
        let mut offsets = [0usize; 3];
        for unit in layout.units() {
            let [response_offset, inner_image_offset, opening_offset] = &mut offsets;
            let response = unit.z_range().len();
            let plane_cells = response
                .checked_div(digits.num_digits)
                .filter(|cells| cells * digits.num_digits == response)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("response cells do not split into its planes".into())
                })?;
            let response_end = response_offset.checked_add(response).ok_or_else(overflow)?;
            for plane in 0..digits.num_digits {
                let cells = if digits.num_digits == 1 {
                    ProjectedCells::Response
                } else {
                    ProjectedCells::ResponsePlane {
                        plane: u32::try_from(plane).map_err(|_| overflow())?,
                    }
                };
                pieces.push(ProjectedPiece {
                    cells,
                    start: *response_offset,
                    end: response_end,
                    part: 0,
                    cap: response_plane_envelope(
                        response_acceptance_cap,
                        digits,
                        plane,
                        plane_cells as u128,
                    )
                    .ok_or_else(overflow)?,
                });
            }
            *response_offset = response_end;
            for (cells, offset, len, log_basis) in [
                (
                    ProjectedCells::InnerImage,
                    inner_image_offset,
                    unit.t_range().len(),
                    own.log_basis_outer(),
                ),
                (
                    ProjectedCells::Opening,
                    opening_offset,
                    unit.e_range().len(),
                    own.log_basis_open(),
                ),
            ] {
                let half = balanced_digit_abs(log_basis).ok_or_else(overflow)?;
                let cap = half
                    .checked_mul(half)
                    .and_then(|square| square.checked_mul(len as u128))
                    .ok_or_else(overflow)?;
                let end = offset.checked_add(len).ok_or_else(overflow)?;
                pieces.push(ProjectedPiece {
                    cells,
                    start: *offset,
                    end,
                    part: 0,
                    cap,
                });
                *offset = end;
            }
        }
        Ok(Self {
            response_acceptance_cap,
            response_log_basis,
            parts: vec![ProjectedPart { honest_abort_bits }],
            pieces,
            challenge_filter,
        })
    }

    /// `⌊√Z_acc⌋`: no coefficient of a response whose `‖z‖²` the acceptance
    /// cap `Z_acc` admits exceeds it in magnitude.
    #[must_use]
    pub const fn accepted_response_coeff_abs(&self) -> u128 {
        self.response_acceptance_cap.isqrt()
    }

    /// The bound the verifier enforces on the square sets of `cells`: the sum
    /// of their caps. B is priced at the bound on `InnerImage`, D at the
    /// bound on `Opening`; the level's checks and trusted catalog admission
    /// both read it. `None` when the sum overflows.
    #[must_use]
    pub fn segment_bound(&self, cells: ProjectedCells) -> Option<SegmentBound> {
        self.pieces
            .iter()
            .filter(|piece| piece.cells == cells)
            .try_fold(0u128, |sum, piece| sum.checked_add(piece.cap))
            .map(|cap| SegmentBound::L2Squared { cap })
    }

    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        bytes.extend_from_slice(DESCRIPTOR_TAG);
        push_u128(bytes, self.response_acceptance_cap);
        push_u32(bytes, self.response_log_basis);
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
    chunk: usize,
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

    /// Index of the witness chunk the set lies in.
    #[must_use]
    pub const fn chunk(&self) -> usize {
        self.chunk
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
    modulus: u128,
    domain_vars: usize,
    parts: Vec<ProjectedPartShape>,
    square_sets: Vec<ProjectedSquareSet>,
    response_planes: ResponsePlanes,
    num_chunks: usize,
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

    /// `cap_Z2`, the cap on the response's squared norm that
    /// [`Self::check_response_norm`] enforces.
    #[must_use]
    pub const fn cap_z2(&self) -> u128 {
        self.cap_z2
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

    /// Check that the response norm the square sums bound,
    /// `response_norm_bound` over the level's chunks, is at most `cap_Z2`.
    /// Arithmetic is exact. The per-set caps alone do not imply it: the
    /// direct route caps every response piece at `Z_acc`, and every piece of
    /// a top plane caps at the whole plane's cap.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when `square_sums` does not hold
    /// one sum per square set, [`AkitaError::Internal`] when a response set
    /// does not match the plane or chunk count, which the level's checks rule
    /// out, and [`AkitaError::InvalidProof`] when the bound exceeds `cap_Z2`
    /// or overflows `u128`.
    pub fn check_response_norm(&self, square_sums: &[u128]) -> Result<(), AkitaError> {
        if square_sums.len() != self.square_sets.len() {
            return Err(AkitaError::InvalidInput(
                "projected L2 square sums do not match the square sets".into(),
            ));
        }
        let bound = response_norm_bound(
            self.response_planes,
            self.num_chunks,
            self.square_sets
                .iter()
                .zip(square_sums)
                .map(|(set, &sum)| (set.cells, set.chunk, sum)),
        )?
        .ok_or(AkitaError::InvalidProof)?;
        if bound > self.cap_z2 {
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
    /// square set, then `ρ_{Π,j}` for every part.
    #[must_use]
    pub fn stage2_batching_coefficients(&self) -> usize {
        self.square_sets.len() + self.parts.len()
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
    use super::{
        ChallengeFilter, ProjectedCells, ProjectedL2Params, ProjectedPart, ProjectedPiece,
    };
    use crate::test_fixtures::ProjectedL2Fixture;

    #[test]
    fn a_stored_form_appends_its_frozen_descriptor_to_the_level_descriptor() {
        let piece = |cells, start, end, cap| ProjectedPiece {
            cells,
            start,
            end,
            part: 0,
            cap,
        };
        let mut form = ProjectedL2Params {
            response_acceptance_cap: 1 << 30,
            response_log_basis: 6,
            parts: vec![ProjectedPart {
                honest_abort_bits: 40,
            }],
            pieces: vec![
                piece(ProjectedCells::Response, 0, 64, 1 << 30),
                piece(ProjectedCells::ResponsePlane { plane: 1 }, 0, 128, 1 << 20),
                piece(ProjectedCells::Opening, 0, 32, 5),
                piece(ProjectedCells::InnerImage, 8, 16, 7),
            ],
            challenge_filter: ChallengeFilter::Unfiltered,
        };
        let fixture = ProjectedL2Fixture::new(1);
        let plain = fixture.lp.canonical_descriptor_bytes();
        for (filter, tail) in [
            (ChallengeFilter::Unfiltered, "00"),
            (ChallengeFilter::Certified, "01"),
        ] {
            form.challenge_filter = filter;
            let mut lp = fixture.lp.clone();
            lp.projected_l2 = Some(form.clone());
            let bytes = lp.canonical_descriptor_bytes();
            let suffix = bytes.strip_prefix(plain.as_slice()).unwrap();
            let hex = suffix
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            assert_eq!(hex, format!("{FROZEN_FORM_DESCRIPTOR}{tail}"));
        }
    }

    /// `b"akita-projected-l2-v1"`, then `Z_acc`, the response radix, the parts
    /// and the pieces in little-endian fixed width, each piece its cell tag
    /// (and plane), span, part and cap, before the filter byte.
    const FROZEN_FORM_DESCRIPTOR: &str = "616b6974612d70726f6a65637465642d6c322d7631\
        00000040000000000000000000000000\
        06000000\
        0100000000000000\
        28000000\
        0400000000000000\
        00\
        0000000000000000\
        4000000000000000\
        00000000\
        00000040000000000000000000000000\
        0101000000\
        0000000000000000\
        8000000000000000\
        00000000\
        00001000000000000000000000000000\
        02\
        0000000000000000\
        2000000000000000\
        00000000\
        05000000000000000000000000000000\
        03\
        0800000000000000\
        1000000000000000\
        00000000\
        07000000000000000000000000000000";

    #[cfg(not(feature = "projected-l2"))]
    #[test]
    fn without_the_feature_a_projected_level_has_no_shape() {
        use crate::test_fixtures::projected_l2_relation_geometry;
        use crate::{FoldPredecessor, FoldProofShape};
        use akita_error::AkitaError;

        let fixture = ProjectedL2Fixture::new(1);
        let mut lp = fixture.lp.clone();
        lp.projected_l2 = Some(fixture.stored());
        let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
        let Err(AkitaError::UnsupportedSchedule(message)) = FoldProofShape::derive(
            &lp,
            &fixture.opening,
            1,
            geometry,
            FoldPredecessor::Root,
            None,
        ) else {
            panic!("a projected level derived a shape without the feature");
        };
        assert!(
            message.contains("requires the projected-l2 feature"),
            "{message}"
        );
    }
}
