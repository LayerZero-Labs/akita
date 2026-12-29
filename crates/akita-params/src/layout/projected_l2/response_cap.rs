//! The acceptance cap `Z_acc` of a projected-L2 level and the response caps
//! derived from it: [`projected_acceptance_cap`], which defines `Z_acc` from
//! the draw and the source energy; the plane envelopes, `cap_Z2`, the
//! shifted envelopes and `T_max`; the honest prover's fold acceptance; and
//! the energy `E_w` of the witness the level emits
//! ([`CommittedGroupParams::projected_witness_energy`]), which the level's
//! checks derive and from which the fold reading that witness derives its
//! source energy `E_s` (`E_w` doubled under the tensor subfield projection).

use super::{
    check_level, digit_norm_bound, response_shift_bound, shifted_lower_plane_cap,
    shifted_response_norm_cap, shifted_top_plane_cap, ProjectedCells, ProjectedL2Params,
    ProjectedPiece,
};
use crate::layout::digit_math::isqrt_ceil;
use crate::signed_digit::balanced_digit_abs;
use crate::sis::decomposition_digits::checked_digit_series;
use crate::{CommittedGroupParams, GadgetDigits, GroupOpenPhaseParams, InnerCommitSecurityRoute};
use akita_error::AkitaError;

/// `δ − 1`, the top plane of the response digits `digits`.
pub(crate) fn response_top_plane(digits: GadgetDigits) -> Result<usize, AkitaError> {
    digits
        .num_digits
        .checked_sub(1)
        .ok_or_else(|| AkitaError::InvalidSetup("projected L2 level has no fold digit".into()))
}

/// The radix and plane weights of `δ` response digits of radix `B`, which the
/// response caps, the shifted envelopes and the response shift read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResponsePlaneWeights {
    /// `B`.
    pub(crate) radix: u128,
    /// `M = B^{δ−1} = (B − 1)·L + 1`, the weight of the top plane.
    pub(crate) top_weight: u128,
    /// `L = 1 + B + … + B^{δ−2}`, the sum of the lower planes' weights.
    pub(crate) low_weight_sum: u128,
    /// `H_low = (B/2)·L`, which bounds the part of a response coefficient
    /// below the top plane, every lower digit being balanced.
    pub(crate) low_reach: u128,
}

impl ResponsePlaneWeights {
    /// The weights of the response digits `digits`; `None` below radix 2 or
    /// on overflow.
    pub(crate) fn of(digits: GadgetDigits) -> Option<Self> {
        let radix = 1u128.checked_shl(digits.log_basis)?;
        let low_weight_sum =
            checked_digit_series(digits.log_basis, digits.num_digits.saturating_sub(1))?;
        Some(Self {
            radix,
            top_weight: (radix - 1).checked_mul(low_weight_sum)?.checked_add(1)?,
            low_weight_sum,
            low_reach: low_weight_sum.checked_mul(balanced_digit_abs(digits.log_basis)?)?,
        })
    }

    /// `B² + 2`, twelve times `u_B`.
    pub(crate) fn twelve_u(self) -> Option<u128> {
        self.radix.checked_mul(self.radix)?.checked_add(2)
    }
}

impl CommittedGroupParams {
    /// The response digits `ẑ` of a projected-L2 level: `δ`, the fold-digit
    /// count, digits of the stored radix [`ProjectedL2Params::response_log_basis`];
    /// `None` on a fold without the projected L2 norm check. The level's
    /// shape carries them as [`ResponsePlanes`](super::ResponsePlanes), which the steps that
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
    /// A shifted response (digit-norm route; the level checks admit it on
    /// one chunk only) bounds whole planes: each plane is one piece, a lower
    /// plane caps at `N·u_B`, the top plane at `((√Z_acc + Λ)/M)² + N/4`, and
    /// `cap_Z2` at `(√Z_acc + 2Λ + Σ_k B^k/√N)²`, with `u_B = (B² + 2)/12`
    /// and `Λ = √(N·u_B)·(M − 1)/(B − 1)`. Each is evaluated in integers in
    /// the order the spec's "Protocol: shifts and flip bits" gives, which is
    /// at least its real value.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the level has no fold digit
    /// or no witness chunk, its response radix is below 2 under the
    /// digit-norm route, a shifted response is on the direct route or its
    /// square sets are not whole planes (one piece per plane, all of one span
    /// the planes divide), a response piece's cap is not its envelope, a
    /// piece names a plane outside the fold, the top plane's cells do not
    /// split evenly over the chunks, or an envelope overflows `u128`, the
    /// top-plane cap's exact cross term `4·H_low²·Z_acc·N` first. Such a
    /// level fails closed: it has no shape and no admitted schedule carries
    /// it.
    ///
    /// [`ProjectedL2Shape::check_response_norm`]: super::ProjectedL2Shape::check_response_norm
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
        // `B(M − 1)/(B − 1) = B·L` and `Σ_{k<δ} B^k = L + M`.
        let weights = ResponsePlaneWeights::of(digits).ok_or_else(overflow)?;
        let w = radix
            .checked_mul(weights.low_weight_sum)
            .ok_or_else(overflow)?;
        let p = weights
            .low_weight_sum
            .checked_add(weights.top_weight)
            .ok_or_else(overflow)?;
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
    /// the direct route, its square sets are not whole planes (one piece per
    /// plane, all of one span the planes divide), or the bound overflows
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

pub(super) fn shifted_envelope_overflow() -> AkitaError {
    AkitaError::InvalidSetup("projected L2 level: a shifted envelope overflows".into())
}

/// The shifted envelope of response plane `plane` of `cells` cells under the
/// acceptance cap `acceptance_cap`: the top plane's carries the shift, every
/// lower plane's is a balanced digit's.
pub(super) fn shifted_plane_cap(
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
/// whole planes: exactly one piece per plane, all of one span that the
/// planes divide evenly, which the partition check holds to the whole
/// response. The plane count is checked against the stored pieces before
/// anything is sized by it.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on the direct route, which has no
/// shift, when a plane has no piece or several, a piece names a plane
/// outside the fold, the planes' spans differ or the planes do not divide
/// it, or a plane has no cell.
pub(super) fn shifted_plane_cells(
    stored: &ProjectedL2Params,
    digits: GadgetDigits,
) -> Result<u128, AkitaError> {
    let reject = |detail: &str| AkitaError::InvalidSetup(format!("projected L2 level: {detail}"));
    if response_top_plane(digits)? == 0 {
        return Err(reject("the direct route admits no response shift"));
    }
    let plane_pieces = stored
        .pieces
        .iter()
        .filter(|piece| matches!(piece.cells, ProjectedCells::ResponsePlane { .. }))
        .count();
    if plane_pieces != digits.num_digits {
        return Err(reject(
            "a shifted response's square sets are not whole planes",
        ));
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
    let len = span
        .and_then(|(start, end)| end.checked_sub(start))
        .ok_or_else(|| reject("a shifted response has no plane cells"))?;
    if len % digits.num_digits != 0 {
        return Err(reject("a shifted response's planes do not divide its span"));
    }
    u128::try_from(len / digits.num_digits)
        .ok()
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

/// `Z_acc = ⌈t·κ₂²·E_s⌉`, the acceptance cap of a fold attempt with
/// challenges of squared norm `κ₂²` over sources of energy `E_s`, at the
/// Markov factor `t` ([`crate::RESPONSE_MEAN_MULTIPLIER_NUMERATOR`]) on the
/// response mean `κ₂²·E_s` (`specs/projected-l2-norm-check.md`, Completeness:
/// fold attempt). `None` on overflow.
#[must_use]
pub fn projected_acceptance_cap(challenge_l2_sq: u128, source_energy: u128) -> Option<u128> {
    challenge_l2_sq
        .checked_mul(source_energy)?
        .checked_mul(crate::RESPONSE_MEAN_MULTIPLIER_NUMERATOR)
        .map(|numerator| numerator.div_ceil(crate::RESPONSE_MEAN_MULTIPLIER_DENOMINATOR))
}

/// `⌈κ₂²·E_s/n⌉`, the mean squared coefficient of a response of `n`
/// coefficients folded by challenges of squared norm `κ₂²` over sources of
/// energy `E_s`: the response mean of [`projected_acceptance_cap`] spread
/// over the response's coefficients. `None` on overflow or when `n` is zero.
#[must_use]
pub(crate) fn response_mean_coeff_sq(
    challenge_l2_sq: u128,
    source_energy: u128,
    coefficients: u128,
) -> Option<u128> {
    if coefficients == 0 {
        return None;
    }
    challenge_l2_sq
        .checked_mul(source_energy)
        .map(|mean| mean.div_ceil(coefficients))
}

/// The witness energies of a projected-L2 level
/// ([`CommittedGroupParams::projected_witness_energies`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectedWitnessEnergies {
    /// `E_w` ([`CommittedGroupParams::projected_witness_energy`]).
    pub witness: u128,
    /// `E_h` ([`CommittedGroupParams::projected_honest_witness_energy`]).
    pub honest: u128,
}

impl CommittedGroupParams {
    /// `E_w`, a bound on the squared norm of the witness this projected-L2
    /// level emits, for every honest accepted attempt: the caps of its square
    /// sets, which the verifier enforces and which partition `I_Z`, `I_E` and
    /// `I_T`, plus `X²` for each other live cell at the level's witness bound
    /// `X` ([`Self::witness_coeff_abs`]). `None` for a level without the
    /// check. The level must pass the checks
    /// [`crate::FoldProofShape::check_projected_l2_level`] runs at
    /// `opening_batch`, `extension_degree` and `predecessor`.
    ///
    /// # Errors
    ///
    /// The refusals of those checks, and [`AkitaError::InvalidSetup`] when the
    /// bound overflows `u128`.
    pub fn projected_witness_energy(
        &self,
        opening_batch: &crate::OpeningClaimsLayout,
        extension_degree: usize,
        predecessor: crate::FoldPredecessor,
    ) -> Result<Option<u128>, AkitaError> {
        self.projected_witness_energies(opening_batch, extension_degree, predecessor)
            .map(|energies| energies.map(|energies| energies.witness))
    }

    /// `E_h`, a bound on the squared norm of the witness this projected-L2
    /// level emits on an accepted attempt of its honest prover, for
    /// completeness only: the caps of its square sets; for each
    /// relation-quotient digit, the square of the balanced digit bound of
    /// [`Self::witness_log_basis`], which holds the balanced digits of the
    /// opening radix the prover writes there; one for each compression digit,
    /// in `{−1, 0}`; nothing for alignment, which the prover writes as zero;
    /// and `X²` for each other live cell, `X` the witness bound
    /// ([`Self::witness_coeff_abs`]). The verifier enforces none of the bounds
    /// outside the square sets except the compression digits' `{−1, 0}`, so
    /// `E_h` binds no cheating prover. It bounds the energy of the source a
    /// fold reading this witness commits ([`Self::honest_source_energy`] of
    /// [`crate::HonestSource::ProjectedL2`]); the terminal's acceptance cap
    /// reads [`Self::projected_witness_energy`].
    /// `None` for a level without the check.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::projected_witness_energy`].
    pub fn projected_honest_witness_energy(
        &self,
        opening_batch: &crate::OpeningClaimsLayout,
        extension_degree: usize,
        predecessor: crate::FoldPredecessor,
    ) -> Result<Option<u128>, AkitaError> {
        self.projected_witness_energies(opening_batch, extension_degree, predecessor)
            .map(|energies| energies.map(|energies| energies.honest))
    }

    /// `E_w` ([`Self::projected_witness_energy`]) and `E_h`
    /// ([`Self::projected_honest_witness_energy`]) from one run of the level
    /// checks; `None` for a level without the check.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::projected_witness_energy`].
    pub fn projected_witness_energies(
        &self,
        opening_batch: &crate::OpeningClaimsLayout,
        extension_degree: usize,
        predecessor: crate::FoldPredecessor,
    ) -> Result<Option<ProjectedWitnessEnergies>, AkitaError> {
        let Some(stored) = &self.projected_l2 else {
            return Ok(None);
        };
        let predecessor_coeff_abs = predecessor.witness_coeff_abs()?;
        #[cfg(feature = "projected-l2")]
        return check_level(
            self,
            stored,
            opening_batch,
            extension_degree,
            predecessor_coeff_abs,
        )
        .map(|checked| {
            Some(ProjectedWitnessEnergies {
                witness: checked.witness_energy(),
                honest: checked.honest_witness_energy(),
            })
        });
        #[cfg(not(feature = "projected-l2"))]
        check_level(
            self,
            stored,
            opening_batch,
            extension_degree,
            predecessor_coeff_abs,
        )
        .map(|()| None)
    }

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
/// the top plane ([`digit_range_cap`]), and on it `⌈((√Z_acc + √N·H_low)/M)²⌉` with `N = cells`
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
    match plane.cmp(&top_plane) {
        std::cmp::Ordering::Less => digit_range_cap(digits.log_basis, cells),
        std::cmp::Ordering::Equal => {
            let weights = ResponsePlaneWeights::of(digits)?;
            top_plane_cap(acceptance_cap, cells, weights.low_reach, weights.top_weight)
        }
        std::cmp::Ordering::Greater => None,
    }
}

/// `n·(b/2)²`, the cap on the squared norm of `count` digits in the
/// balanced range of radix `b = 2^log_basis`. `None` below radix 2 or on
/// overflow.
pub(crate) fn digit_range_cap(log_basis: u32, count: u128) -> Option<u128> {
    let half = balanced_digit_abs(log_basis)?;
    half.checked_mul(half)?.checked_mul(count)
}

/// Bound on a balanced digit of radix `2^log_basis` in a projected-L2 cell.
pub(crate) fn projected_digit_abs(log_basis: u32) -> Result<u128, AkitaError> {
    balanced_digit_abs(log_basis).ok_or_else(|| {
        AkitaError::InvalidSetup("projected L2 radix is below 2 or past 2^128".into())
    })
}

/// Bound on a cell of a field segment, `ê` or `t̂`, of radix `2^log_basis`:
/// a balanced digit, one more when `shifted`, since a top-carry shift moves the
/// top digit by at most one.
pub(crate) fn field_segment_digit_abs(log_basis: u32, shifted: bool) -> Result<u128, AkitaError> {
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
