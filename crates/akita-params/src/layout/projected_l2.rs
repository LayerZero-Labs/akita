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
mod shift;
#[cfg(feature = "projected-l2")]
pub use cells::SquareSetCells;
#[cfg(feature = "projected-l2")]
pub(crate) use checks::{check_level, derive_shape, has_plan};
use planes::digit_norm_bound;
pub use planes::ResponsePlanes;
#[cfg(any(test, feature = "test-support"))]
use shift::shifted_field_segment_cap;
pub use shift::{choose_response_shift, signed_value_bytes};
use shift::{
    response_shift_bound, shifted_lower_plane_cap, shifted_response_norm_cap, shifted_top_plane_cap,
};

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
    _successor_inner_image_shift: bool,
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
    /// its envelope is rejected. It reads only the stored form and the
    /// response digits ([`Self::projected_response_digits`]); whether the
    /// level is admissible, one chunk and the plane partition included, is
    /// the level checks'. The level's checks and trusted catalog admission
    /// both read it.
    ///
    /// Under the direct route every response piece's cap is `Z_acc`, and
    /// `cap_Z2 = Z_acc`. Under the digit-norm route, with `B` the response
    /// radix, `N` the cells of one plane, `M = B^{δ−1}` and
    /// `H_low = (B/2)(M − 1)/(B − 1)`, a plane below the top caps at
    /// `N·(B/2)²`, a bound on every cell that splits by cell count, so a
    /// piece of `n` of its cells caps at `n·(B/2)²`. The top
    /// plane caps at `⌈((√Z_acc + √N·H_low)/M)²⌉`, a bound on the whole
    /// plane only, so every piece of it caps at the whole top-plane cap. Then
    /// `cap_Z2 = (Σ_k B^k·⌈√cap_k⌉)²` over the plane caps `cap_k`. The top
    /// plane's `N` is the cells of its pieces, which partition it.
    ///
    /// A shifted response (digit-norm route only) bounds whole planes: each
    /// plane is one piece, a lower plane caps at `⌈N·u_B⌉`, the top plane at
    /// `⌈((√Z_acc + Λ)/M)² + N/4⌉`, and `cap_Z2 = ⌈(√Z_acc + 2Λ + Σ_k
    /// B^k/√N)²⌉`, with `u_B = (B² + 2)/12` and `Λ = √(N·u_B)·(M − 1)/(B −
    /// 1)`, each root rounded up.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the level has no fold digit,
    /// its response radix is below 2 under the digit-norm route, a shifted
    /// response is on the direct route or has a plane of several pieces, a
    /// response piece's cap is not its envelope, a piece names a plane
    /// outside the fold, or an envelope overflows `u128`, the top-plane cap's
    /// exact cross term `4·H_low²·Z_acc·N` first. Such a level fails closed:
    /// it has no shape and no admitted schedule carries it.
    pub fn projected_response_cap(&self) -> Result<Option<u128>, AkitaError> {
        let (Some(stored), Some(digits)) = (&self.projected_l2, self.projected_response_digits())
        else {
            return Ok(None);
        };
        let acceptance_cap = stored.response_acceptance_cap;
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
        if stored.shifts.response {
            let cells = shifted_plane_cells(stored, digits)?;
            for piece in &stored.pieces {
                let ProjectedCells::ResponsePlane { plane } = piece.cells else {
                    continue;
                };
                check(
                    piece,
                    shifted_plane_cap(acceptance_cap, digits, cells, plane)?,
                )?;
            }
            return shifted_response_norm_cap(acceptance_cap, digits, cells)
                .map(Some)
                .ok_or_else(shifted_envelope_overflow);
        }
        if top_plane == 0 {
            for piece in stored
                .pieces
                .iter()
                .filter(|piece| piece.cells == ProjectedCells::Response)
            {
                check(piece, acceptance_cap)?;
            }
            return Ok(Some(acceptance_cap));
        }
        projected_digit_abs(digits.log_basis)?;
        let overflow =
            || AkitaError::InvalidSetup("projected L2 level: a response envelope overflows".into());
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
        let top_cap = response_plane_envelope(acceptance_cap, digits, top_plane, top_cells)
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
        digit_norm_bound(radix, &plane_caps)
            .map(Some)
            .ok_or_else(overflow)
    }
}

impl CommittedGroupParams {
    /// `T_max`, the largest `|T|` the verifier's shift check admits for the
    /// response shift of a projected-L2 level, from the stored acceptance cap
    /// `Z_acc` and the response digits; `None` on a fold without a response
    /// shift. The level's shape, its cell bounds and trusted catalog
    /// admission read it.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the shifted response is on
    /// the direct route, a plane has several pieces, or the bound overflows
    /// `u128`.
    pub fn projected_response_shift_bound(&self) -> Result<Option<u128>, AkitaError> {
        let (Some(stored), Some(digits)) = (&self.projected_l2, self.projected_response_digits())
        else {
            return Ok(None);
        };
        if !stored.shifts.response {
            return Ok(None);
        }
        let cells = shifted_plane_cells(stored, digits)?;
        response_shift_bound(stored.response_acceptance_cap, digits, cells)
            .map(Some)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("projected L2 level: the shift bound overflows".into())
            })
    }
}

fn shifted_envelope_overflow() -> AkitaError {
    AkitaError::InvalidSetup("projected L2 level: a shifted envelope overflows".into())
}

/// The shifted envelope of response plane `plane` of `cells` cells under the
/// acceptance cap `acceptance_cap`: the top plane's carries the shift, every
/// lower plane's is a balanced digit's.
fn shifted_plane_cap(
    acceptance_cap: u128,
    digits: GadgetDigits,
    cells: u128,
    plane: u32,
) -> Result<u128, AkitaError> {
    if plane as usize == response_top_plane(digits)? {
        shifted_top_plane_cap(acceptance_cap, digits, cells)
    } else {
        shifted_lower_plane_cap(digits, cells)
    }
    .ok_or_else(shifted_envelope_overflow)
}

/// `N`, the cells of one plane of a shifted response, whose square sets are
/// whole planes: one piece per plane, all of one span, which the partition
/// check holds to the whole response. The direct route has no shift.
fn shifted_plane_cells(
    stored: &ProjectedL2Params,
    digits: GadgetDigits,
) -> Result<u128, AkitaError> {
    let reject = |detail: &str| AkitaError::InvalidSetup(format!("projected L2 level: {detail}"));
    if response_top_plane(digits)? == 0 {
        return Err(reject("the direct route admits no response shift"));
    }
    let mut span = None;
    let mut seen = vec![false; digits.num_digits];
    for piece in &stored.pieces {
        match piece.cells {
            ProjectedCells::ResponsePlane { plane } => {
                let slot = seen
                    .get_mut(plane as usize)
                    .ok_or_else(|| reject("a piece names a plane outside the fold"))?;
                if *slot || span.is_some_and(|span| span != (piece.start, piece.end)) {
                    return Err(reject(
                        "a shifted response's square sets are not whole planes",
                    ));
                }
                *slot = true;
                span = Some((piece.start, piece.end));
            }
            ProjectedCells::Response => {
                return Err(reject(
                    "a shifted response's square sets are not whole planes",
                ))
            }
            ProjectedCells::Opening | ProjectedCells::InnerImage => {}
        }
    }
    span.and_then(|(start, end)| end.checked_sub(start))
        .map(|len| len / digits.num_digits)
        .and_then(|cells| u128::try_from(cells).ok())
        .filter(|&cells| cells > 0)
        .ok_or_else(|| reject("a shifted response has no plane cells"))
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
    /// `‖z‖² ≤ Z_acc`, the stored [`ProjectedL2Params::response_acceptance_cap`],
    /// with no digit range: every response cap of the level derives from
    /// `Z_acc` ([`Self::projected_response_cap`]), so an accepted response
    /// passes the verifier's response-norm check and every square-set cap of
    /// its response. Any other group keeps its fold digits in their balanced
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

/// Bound on a cell of a field segment, `ê` or `t̂`, of radix `2^log_basis`:
/// a balanced digit, one more when `shifted`, since an F-A shift moves the
/// top digit by at most one.
pub(crate) fn field_segment_cell_abs(log_basis: u32, shifted: bool) -> Result<u128, AkitaError> {
    Ok(projected_digit_abs(log_basis)? + u128::from(shifted))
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

/// Added to a shifted form's filter byte, the form's last unshifted byte,
/// which a byte of the shift flags then follows: an unshifted form's filter
/// byte is 0 or 1, so the two never encode alike.
const SHIFTED_FILTER_TAG: u8 = 2;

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

/// The shifts and flip bit the prover of a projected-L2 level sends
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
/// Without one the level's messages, transcript and stored encodings are
/// those of an unshifted level.
///
/// Text formats store the fields that are set; binary formats and the level
/// descriptor store one byte of flags ([`Self::flags`]). A form that shifts
/// only its response is `{"response":true}` in text and the byte `1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProjectedShifts {
    /// Whether the response digits `ẑ` decompose `z + T·1` for a public shift
    /// `T` the prover sends; the digit-norm route alone admits it.
    pub response: bool,
    /// Whether the committed compression digits `y'` stand for
    /// `y = (1 − 2f)·y' − f` for a public flip bit `f` the prover sends.
    pub compression_flip: bool,
    /// Whether the opening digits `ê` decompose `x̄ + T_E·1` for a public
    /// shift `T_E ∈ F_q` the prover sends with the level's opening payload
    /// (F-A); a level after the root alone admits it.
    pub opening: bool,
    /// Whether the inner-image digits `t̂` decompose `x̄ + T_T·1` for a public
    /// shift `T_T ∈ F_q` the predecessor's prover sends in its shift message,
    /// after the binding that fixes `t̂` (F-A); a projected-L2 predecessor
    /// alone admits it.
    pub inner_image: bool,
}

/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::response`].
const RESPONSE_SHIFT_FLAG: u8 = 1;
/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::compression_flip`].
const COMPRESSION_FLIP_FLAG: u8 = 1 << 1;
/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::opening`].
const OPENING_SHIFT_FLAG: u8 = 1 << 2;
/// [`ProjectedShifts::flags`] bit of [`ProjectedShifts::inner_image`].
const INNER_IMAGE_SHIFT_FLAG: u8 = 1 << 3;

impl ProjectedShifts {
    /// Whether the level shifts nothing.
    #[must_use]
    pub const fn is_none(&self) -> bool {
        self.flags() == 0
    }

    /// Whether the level shifts `ẑ`, `ê` or `t̂`
    /// ([`ProjectedL2Shape::shifts_a_segment`]).
    #[must_use]
    pub const fn shifts_a_segment(&self) -> bool {
        self.response || self.opening || self.inner_image
    }

    /// One bit per field: bit 0 the response shift, bit 1 the compression
    /// flip bit, bit 2 the opening shift, bit 3 the inner-image shift.
    #[must_use]
    pub const fn flags(&self) -> u8 {
        let mut flags = 0;
        if self.response {
            flags |= RESPONSE_SHIFT_FLAG;
        }
        if self.compression_flip {
            flags |= COMPRESSION_FLIP_FLAG;
        }
        if self.opening {
            flags |= OPENING_SHIFT_FLAG;
        }
        if self.inner_image {
            flags |= INNER_IMAGE_SHIFT_FLAG;
        }
        flags
    }

    /// The shifts of `flags`; `None` when a bit names no field.
    #[must_use]
    pub const fn from_flags(flags: u8) -> Option<Self> {
        if flags
            & !(RESPONSE_SHIFT_FLAG
                | COMPRESSION_FLIP_FLAG
                | OPENING_SHIFT_FLAG
                | INNER_IMAGE_SHIFT_FLAG)
            != 0
        {
            return None;
        }
        Some(Self {
            response: flags & RESPONSE_SHIFT_FLAG != 0,
            compression_flip: flags & COMPRESSION_FLIP_FLAG != 0,
            opening: flags & OPENING_SHIFT_FLAG != 0,
            inner_image: flags & INNER_IMAGE_SHIFT_FLAG != 0,
        })
    }
}

/// [`ProjectedShifts`]' text form: the fields that are set.
#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(rename = "ProjectedShifts", deny_unknown_fields)]
struct TextShifts {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    response: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    compression_flip: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    opening: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    inner_image: bool,
}

impl serde::Serialize for ProjectedShifts {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            TextShifts {
                response: self.response,
                compression_flip: self.compression_flip,
                opening: self.opening,
                inner_image: self.inner_image,
            }
            .serialize(serializer)
        } else {
            serializer.serialize_u8(self.flags())
        }
    }
}

impl<'de> serde::Deserialize<'de> for ProjectedShifts {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let text = TextShifts::deserialize(deserializer)?;
            return Ok(Self {
                response: text.response,
                compression_flip: text.compression_flip,
                opening: text.opening,
                inner_image: text.inner_image,
            });
        }
        let flags = u8::deserialize(deserializer)?;
        Self::from_flags(flags)
            .ok_or_else(|| serde::de::Error::custom("projected L2 shift flags name no shift"))
    }
}

/// Stored form of a projected-L2 level.
///
/// It names no response-norm route: the fold-digit count fixes it
/// ([`ProjectedCells`]). Every response cap derives from
/// [`Self::response_acceptance_cap`]: the level's checks reject a response
/// piece whose cap is not its derived envelope, and the level unless A's
/// stored `response_l2_sq_cap` equals the derived `cap_Z2`, the enforced cap
/// on the response's squared norm.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
    pub challenge_filter: ChallengeFilter,
    /// Omitted in text formats when the level shifts nothing, and read as no
    /// shift when absent.
    pub shifts: ProjectedShifts,
}

/// The binary form's challenge-filter position. [`Self::Unfiltered`] and
/// [`Self::Certified`] encode as the [`ChallengeFilter`] they name; the third
/// state adds the level's shifts, so an unshifted form encodes as it would
/// without them.
///
/// Variants are append-only.
#[derive(Default, serde::Serialize, serde::Deserialize)]
enum BinaryFilterSlot {
    #[default]
    Unfiltered,
    Certified,
    Shifted {
        challenge_filter: ChallengeFilter,
        shifts: ProjectedShifts,
    },
}

impl BinaryFilterSlot {
    fn new(challenge_filter: ChallengeFilter, shifts: ProjectedShifts) -> Self {
        match (challenge_filter, shifts.is_none()) {
            (ChallengeFilter::Unfiltered, true) => Self::Unfiltered,
            (ChallengeFilter::Certified, true) => Self::Certified,
            (challenge_filter, false) => Self::Shifted {
                challenge_filter,
                shifts,
            },
        }
    }

    /// `None` for a shifted slot that shifts nothing, which no form encodes.
    fn split(self) -> Option<(ChallengeFilter, ProjectedShifts)> {
        match self {
            Self::Unfiltered => Some((ChallengeFilter::Unfiltered, ProjectedShifts::default())),
            Self::Certified => Some((ChallengeFilter::Certified, ProjectedShifts::default())),
            Self::Shifted {
                challenge_filter,
                shifts,
            } => (!shifts.is_none()).then_some((challenge_filter, shifts)),
        }
    }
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

/// Text formats omit an unfiltered challenge filter and absent shifts.
/// Binary formats are positional, so they always carry the filter, in a slot
/// that carries the shifts too ([`BinaryFilterSlot`]).
impl serde::Serialize for ProjectedL2Params {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let text = serializer.is_human_readable();
        let mut state = serializer.serialize_struct("ProjectedL2Params", 6)?;
        state.serialize_field("response_acceptance_cap", &self.response_acceptance_cap)?;
        state.serialize_field("response_log_basis", &self.response_log_basis)?;
        state.serialize_field("parts", &self.parts)?;
        state.serialize_field("pieces", &self.pieces)?;
        if !text {
            state.serialize_field(
                "challenge_filter",
                &BinaryFilterSlot::new(self.challenge_filter, self.shifts),
            )?;
            state.skip_field("shifts")?;
            return state.end();
        }
        if self.challenge_filter.is_unfiltered() {
            state.skip_field("challenge_filter")?;
        } else {
            state.serialize_field("challenge_filter", &self.challenge_filter)?;
        }
        if self.shifts.is_none() {
            state.skip_field("shifts")?;
        } else {
            state.serialize_field("shifts", &self.shifts)?;
        }
        state.end()
    }
}

/// The stored fields, with `Filter` read in the `challenge_filter` position
/// and `Shifts` in the `shifts` position.
#[derive(serde::Deserialize)]
#[serde(rename = "ProjectedL2Params", deny_unknown_fields)]
struct StoredForm<Filter, Shifts> {
    response_acceptance_cap: u128,
    response_log_basis: u32,
    parts: Vec<ProjectedPart>,
    pieces: Vec<ProjectedPiece>,
    #[serde(default)]
    challenge_filter: Filter,
    #[serde(default)]
    shifts: Shifts,
}

/// The binary form's empty `shifts` position, which reads no bytes.
#[derive(Default, serde::Deserialize)]
struct NoBinaryShifts;

impl<Filter, Shifts> StoredForm<Filter, Shifts> {
    fn into_params(
        self,
        challenge_filter: ChallengeFilter,
        shifts: ProjectedShifts,
    ) -> ProjectedL2Params {
        ProjectedL2Params {
            response_acceptance_cap: self.response_acceptance_cap,
            response_log_basis: self.response_log_basis,
            parts: self.parts,
            pieces: self.pieces,
            challenge_filter,
            shifts,
        }
    }
}

impl<'de> serde::Deserialize<'de> for ProjectedL2Params {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let stored = StoredForm::<ChallengeFilter, ProjectedShifts>::deserialize(deserializer)?;
            let (filter, shifts) = (stored.challenge_filter, stored.shifts);
            return Ok(stored.into_params(filter, shifts));
        }
        let mut stored = StoredForm::<BinaryFilterSlot, NoBinaryShifts>::deserialize(deserializer)?;
        let (filter, shifts) = std::mem::take(&mut stored.challenge_filter)
            .split()
            .ok_or_else(|| serde::de::Error::custom("a shifted filter slot that shifts nothing"))?;
        Ok(stored.into_params(filter, shifts))
    }
}

impl ProjectedL2Params {
    /// The stored form of `lp` as a projected-L2 level of one part, whose
    /// pieces each cover a whole response plane, the opening digits `ê` or
    /// the inner-image digits `t̂`, each at its envelope: a response plane's
    /// from `response_acceptance_cap`
    /// ([`CommittedGroupParams::projected_response_cap`]), and `n·(b/2)²`
    /// for the `n` balanced digits of radix `b` of `ê` and of `t̂`.
    ///
    /// `lp` is a level of one group and one chunk whose fold-digit count is
    /// the response's `δ`. The level checks run on the level this form
    /// completes, not here.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`crate::WitnessLayout::new`], and
    /// [`AkitaError::InvalidSetup`] when `lp` has several witness units, its
    /// response cells do not split into its planes, a radix has no balanced
    /// digit bound, or an envelope overflows `u128`.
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
        let layout = crate::WitnessLayout::new(
            lp,
            opening_batch,
            &relation,
            1,
            crate::RelationQuotientPlan::for_field_bits(lp, field_bits)?,
        )?;
        let [unit] = layout.units() else {
            return Err(AkitaError::InvalidSetup(
                "a projected-L2 level has one witness unit".into(),
            ));
        };
        let overflow = || AkitaError::InvalidSetup("projected L2 envelope overflows u128".into());
        let digits = GadgetDigits::new(response_log_basis, lp.num_digits_fold());
        let response = unit.z_range().len();
        let plane_cells = response
            .checked_div(digits.num_digits)
            .filter(|cells| cells * digits.num_digits == response)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("response cells do not split into its planes".into())
            })?;
        let mut pieces = Vec::with_capacity(digits.num_digits + 2);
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
                start: 0,
                end: response,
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
        let own = lp.own_group();
        for (cells, len, log_basis) in [
            (
                ProjectedCells::InnerImage,
                unit.t_range().len(),
                own.log_basis_outer(),
            ),
            (
                ProjectedCells::Opening,
                unit.e_range().len(),
                own.log_basis_open(),
            ),
        ] {
            let half = balanced_digit_abs(log_basis).ok_or_else(overflow)?;
            let cap = half
                .checked_mul(half)
                .and_then(|square| square.checked_mul(len as u128))
                .ok_or_else(overflow)?;
            pieces.push(ProjectedPiece {
                cells,
                start: 0,
                end: len,
                part: 0,
                cap,
            });
        }
        Ok(Self {
            response_acceptance_cap,
            response_log_basis,
            parts: vec![ProjectedPart { honest_abort_bits }],
            pieces,
            challenge_filter,
            shifts: ProjectedShifts::default(),
        })
    }

    /// Shift the field segment `cells`, the opening or inner-image digits
    /// over `digits`, whose one square set is the whole segment: set its
    /// flag and hold the set at the F-A envelope of the segment's scalars.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for any other cells, a segment
    /// of several square sets, or an envelope that overflows.
    #[cfg(any(test, feature = "test-support"))]
    pub fn shift_field_segment(
        &mut self,
        cells: ProjectedCells,
        digits: GadgetDigits,
    ) -> Result<(), AkitaError> {
        let shifted = match cells {
            ProjectedCells::Opening => &mut self.shifts.opening,
            ProjectedCells::InnerImage => &mut self.shifts.inner_image,
            _ => {
                return Err(AkitaError::InvalidSetup(
                    "only the opening and inner-image digits take an F-A shift".into(),
                ))
            }
        };
        *shifted = true;
        let mut pieces = self.pieces.iter_mut().filter(|piece| piece.cells == cells);
        let (Some(piece), None) = (pieces.next(), pieces.next()) else {
            return Err(AkitaError::InvalidSetup(
                "a shifted field segment has one square set".into(),
            ));
        };
        let scalars = (piece.end - piece.start)
            .checked_div(digits.num_digits)
            .and_then(|scalars| u128::try_from(scalars).ok());
        piece.cap = scalars
            .and_then(|scalars| shifted_field_segment_cap(digits, scalars))
            .ok_or_else(shifted_envelope_overflow)?;
        Ok(())
    }

    /// Shift the response of a level whose response digits are `digits` and
    /// whose square sets split the response into whole planes: select the
    /// shift and hold each plane at its shifted envelope.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the square sets are not
    /// whole planes, the response has one digit, or an envelope overflows.
    #[cfg(any(test, feature = "test-support"))]
    pub fn shift_response(&mut self, digits: GadgetDigits) -> Result<(), AkitaError> {
        let cells = shifted_plane_cells(self, digits)?;
        let acceptance_cap = self.response_acceptance_cap;
        for piece in &mut self.pieces {
            if let ProjectedCells::ResponsePlane { plane } = piece.cells {
                piece.cap = shifted_plane_cap(acceptance_cap, digits, cells, plane)?;
            }
        }
        self.shifts.response = true;
        Ok(())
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
        let filter = match self.challenge_filter {
            ChallengeFilter::Unfiltered => 0,
            ChallengeFilter::Certified => 1,
        };
        if self.shifts.is_none() {
            bytes.push(filter);
        } else {
            bytes.push(SHIFTED_FILTER_TAG + filter);
            bytes.push(self.shifts.flags());
        }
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
    cap_z2: u128,
    response_shift: Option<ResponseShift>,
    compression_flip: bool,
    opening_shift: Option<FieldSegmentShift>,
    inner_image_shift: Option<FieldSegmentShift>,
    successor_inner_image_shift: bool,
}

/// The F-A shift of a field segment of a derived shape, `ê` or `t̂`: its
/// committed digits `d` satisfy `G·d = x̄ + T·1` for a public `T ∈ F_q`, and
/// the relation's consumers of the recomposed values read `G·d − T·1`
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSegmentShift {
    span: Range<usize>,
    weight_residue: u128,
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
    bound: u128,
    plane_cells: u128,
    weight_sum: u128,
    linear_sum_bounds: Vec<u128>,
}

impl ResponseShift {
    /// `T_max` ([`CommittedGroupParams::projected_response_shift_bound`]).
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

    /// The F-A shift of the opening digits `ê`, on a level that shifts them.
    #[must_use]
    pub const fn opening_shift(&self) -> Option<&FieldSegmentShift> {
        self.opening_shift.as_ref()
    }

    /// The F-A shift of the inner-image digits `t̂`, on a level that shifts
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
    /// `cap_Z2`. With one plane the bound is the sum of the square sums of
    /// `I_Z`'s sets; with `δ ≥ 2` planes of radix `B` it is
    /// `(Σ_k B^k·⌈√S_k⌉)²`, where `S_k` sums the square sums of plane `k`'s
    /// sets. Arithmetic is exact. The per-set caps alone do not imply it: the
    /// direct route caps every response piece at `cap_Z2`, and every piece of
    /// the top plane caps at the whole plane's cap.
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
    /// the plane count, which the level's checks rule out, and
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
        let single = self.response_planes.is_single();
        let mut plane_sums = vec![0u128; self.response_planes.count()];
        for (set, &sum) in self.square_sets.iter().zip(square_sums) {
            let plane = match set.cells {
                ProjectedCells::Response if single => 0,
                ProjectedCells::ResponsePlane { plane } if !single => plane as usize,
                ProjectedCells::Opening | ProjectedCells::InnerImage => continue,
                ProjectedCells::Response | ProjectedCells::ResponsePlane { .. } => {
                    return Err(AkitaError::Internal(
                        "a projected L2 response set does not match the plane count".into(),
                    ))
                }
            };
            let plane_sum = plane_sums.get_mut(plane).ok_or_else(|| {
                AkitaError::Internal("a projected L2 response set names no plane".into())
            })?;
            *plane_sum = plane_sum.checked_add(sum).ok_or(AkitaError::InvalidProof)?;
        }
        match (&self.response_shift, shifted) {
            (None, None) => {}
            (Some(shift), Some(sums)) => return self.check_shifted_norm(shift, &plane_sums, sums),
            (None, Some(_)) | (Some(_), None) => {
                return Err(AkitaError::InvalidInput(
                    "projected L2 shift sums do not match the level's shift".into(),
                ))
            }
        }
        let bound = match plane_sums.as_slice() {
            [response] if single => Some(*response),
            _ => digit_norm_bound(self.response_planes.radix(), &plane_sums),
        }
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
        ProjectedShifts,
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
            shifts: ProjectedShifts::default(),
        };
        let fixture = ProjectedL2Fixture::new(1);
        let plain = fixture.lp.canonical_descriptor_bytes();
        let shifted = ProjectedShifts {
            response: true,
            ..ProjectedShifts::default()
        };
        let flipped = ProjectedShifts {
            compression_flip: true,
            ..ProjectedShifts::default()
        };
        for (filter, shifts, tail) in [
            (
                ChallengeFilter::Unfiltered,
                ProjectedShifts::default(),
                "00",
            ),
            (ChallengeFilter::Certified, ProjectedShifts::default(), "01"),
            (ChallengeFilter::Unfiltered, shifted, "0201"),
            (ChallengeFilter::Certified, shifted, "0301"),
            (ChallengeFilter::Unfiltered, flipped, "0202"),
            (
                ChallengeFilter::Certified,
                ProjectedShifts {
                    response: true,
                    compression_flip: true,
                    ..ProjectedShifts::default()
                },
                "0303",
            ),
        ] {
            form.challenge_filter = filter;
            form.shifts = shifts;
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
    /// (and plane), span, part and cap, before the filter byte, which a
    /// shifted form raises by two and follows with its shift flags.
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
