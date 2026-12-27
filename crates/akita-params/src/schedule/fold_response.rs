//! Honest fold responses of a schedule, checked against the integer range a
//! prover backend accumulates and carries them in.

use akita_algebra::ntt::exact_product_fits_portably;
use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;

use super::{CommittedSourceEncoding, FoldPredecessor, FoldSchedule, FoldSuccessor};
use crate::layout::projected_l2::{
    projected_digit_abs, response_top_plane, top_plane_scale, TopPlaneScale,
};
use crate::signed_digit::balanced_digit_abs;
use crate::sis::{
    balanced_digit_representable_bounds, fold_witness_beta_inf, FoldChallengeNorms,
    FoldWitnessNorms,
};
use crate::{
    balanced_signed_digit_abs_bound, is_i8_log_basis, CommittedGroupParams, GadgetDigits,
    GroupOpenPhaseParams, InnerCommitMatrixParams, InnerRoleParams, OpeningMethod,
    ProjectedCellBounds, ProjectedCells, SignedDigitKernel, TerminalCoeffWidth,
    TerminalResponsePolicyId, MAX_I16_LOG_BASIS,
};

fn overflow() -> AkitaError {
    AkitaError::InvalidSetup("honest fold response bound overflows u128".into())
}

/// Bound on every coefficient of a recursive witness, under the convention its
/// producer's checks use ([`CommittedGroupParams::witness_coeff_abs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessCoeffBound {
    /// `-B ≤ c < B`: the balanced digits of a digit-range producer.
    HalfOpen(u64),
    /// `|c| ≤ X`: a projected-L2 producer, whose norm check bounds its
    /// response instead of a digit range.
    Closed(u64),
}

impl WitnessCoeffBound {
    /// Largest magnitude a coefficient can have, `B` or `X`: the source bound
    /// of the fold that reads the witness.
    #[must_use]
    pub const fn abs(self) -> u64 {
        match self {
            Self::HalfOpen(abs) | Self::Closed(abs) => abs,
        }
    }

    /// Whether every coefficient of extrema `-negative_abs_max` and
    /// `positive_max` satisfies the bound.
    #[must_use]
    pub const fn admits(self, negative_abs_max: u64, positive_max: u64) -> bool {
        match self {
            Self::HalfOpen(abs) => negative_abs_max <= abs && positive_max < abs,
            Self::Closed(abs) => negative_abs_max <= abs && positive_max <= abs,
        }
    }

    /// Whether every coefficient the bound admits is a cell of a store that
    /// holds every `c` with `-cell_abs ≤ c < cell_abs`, as a two's-complement
    /// cell holds `-2^(bits−1) ≤ c < 2^(bits−1)`.
    #[must_use]
    pub const fn fits_cells(self, cell_abs: u64) -> bool {
        match self {
            Self::HalfOpen(abs) => abs <= cell_abs,
            Self::Closed(abs) => abs < cell_abs,
        }
    }

    /// Whether every coefficient the bound admits is a signed byte, the range
    /// of the packed cell store.
    #[must_use]
    pub const fn fits_packed(self) -> bool {
        self.fits_cells(i8::MIN.unsigned_abs() as u64)
    }

    /// Bound on every coefficient of the committed source formed from a witness
    /// within `self` under `encoding`.
    ///
    /// Tensor subfield projection writes each committed cell as one witness
    /// cell or the sum or difference of two, doubling the bound while keeping
    /// its half-open or closed convention.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when doubling the bound overflows
    /// `u64`.
    pub fn committed_source(self, encoding: CommittedSourceEncoding) -> Result<Self, AkitaError> {
        let scale = match encoding {
            CommittedSourceEncoding::CanonicalCoefficientTable => return Ok(self),
            CommittedSourceEncoding::TensorSubfieldProjection { .. } => 2,
        };
        let overflow = || AkitaError::InvalidSetup("committed source bound overflows".into());
        match self {
            Self::HalfOpen(abs) => abs.checked_mul(scale).map(Self::HalfOpen),
            Self::Closed(abs) => abs.checked_mul(scale).map(Self::Closed),
        }
        .ok_or_else(overflow)
    }

    /// Bound on the values an inner commitment under `digits` multiplies by
    /// the exact 16-bit product when it takes cells within this bound as they
    /// are: one inner digit, and cells past both the packed range and the
    /// balanced digits of the inner basis, which the CPU backend commits as
    /// digits of radix `2^16` ([`MAX_I16_LOG_BASIS`]). `None` when no cell
    /// within the bound takes that path.
    #[must_use]
    pub const fn raw_commit_abs(self, digits: GadgetDigits) -> Option<u64> {
        let Some(basis_abs) = balanced_signed_digit_abs_bound(digits.log_basis) else {
            return None;
        };
        if digits.num_digits == 1 && !self.fits_packed() && !self.fits_cells(basis_abs) {
            balanced_signed_digit_abs_bound(MAX_I16_LOG_BASIS)
        } else {
            None
        }
    }
}

impl FoldSuccessor<'_> {
    /// Physical encoding of the source this successor commits.
    ///
    /// `extension_degree` selects the terminal encoding, which the schedule
    /// does not store.
    #[must_use]
    pub fn committed_source_encoding(self, extension_degree: usize) -> CommittedSourceEncoding {
        match self {
            Self::Recursive(params) => params.source_encoding,
            Self::Terminal(terminal) => CommittedSourceEncoding::for_producer(
                OpeningMethod::EvaluationTrace,
                extension_degree,
                terminal.d_a(),
                0,
                false,
            ),
        }
    }
}

/// A reader of a recursive witness that a prover backend runs only on packed
/// cells, for the prover admission ([`ProverCapacity`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessConsumer {
    /// The digit-range provers, Stage 1's and the native root's, over the
    /// witness of a fold without the projected L2 norm check.
    DigitRange,
    /// The tensor subfield projection of the successor's committed source:
    /// a recursive successor whose source encoding is
    /// [`CommittedSourceEncoding::TensorSubfieldProjection`], or the terminal
    /// over an extension field.
    TensorPacking,
    /// The coefficient packing of a successor fold that opens its source with
    /// [`crate::OpeningMethod::SubringCoefficientPacking`].
    CoefficientPacking,
}

impl WitnessConsumer {
    /// Whether this consumer reads the witness `producer` emits in the
    /// producer's own proof.
    fn reads_in_producer(self, producer: &CommittedGroupParams) -> bool {
        match self {
            Self::DigitRange => producer.projected_l2.is_none(),
            Self::TensorPacking | Self::CoefficientPacking => false,
        }
    }

    /// Whether this consumer reads a witness its reader `successor` commits.
    fn reads_in_successor(self, successor: FoldSuccessor<'_>, extension_degree: usize) -> bool {
        match self {
            Self::DigitRange => false,
            Self::TensorPacking => matches!(
                successor.committed_source_encoding(extension_degree),
                CommittedSourceEncoding::TensorSubfieldProjection { .. }
            ),
            Self::CoefficientPacking => matches!(
                successor,
                FoldSuccessor::Recursive(params)
                    if matches!(
                        params.opening_method(),
                        OpeningMethod::SubringCoefficientPacking { .. }
                    )
            ),
        }
    }
}

/// The widths a prover backend stores a witness and carries a fold response
/// in, and the exact products it builds, against which
/// [`FoldSchedule::validate_fold_response_capacity`] admits a schedule. The
/// verifier never reads them.
#[derive(Clone, Copy, Debug)]
pub struct ProverCapacity {
    /// The widest witness cell store holds every `c` with
    /// `-cell_abs ≤ c < cell_abs` ([`WitnessCoeffBound::fits_cells`]).
    pub cell_abs: u64,
    /// The readers with a kernel for packed cells only.
    pub packed_only_consumers: &'static [WitnessConsumer],
    /// Largest magnitude of the integer a fold response is accumulated and
    /// carried in.
    pub response_abs: u128,
    /// Whether the backend multiplies an inner matrix exactly by signed
    /// values of magnitude at most the given bound.
    pub exact_product_fits: fn(&InnerCommitMatrixParams, u64) -> bool,
}

/// The CPU backend's capacity: `I16` cells beside the packed store (with only
/// the digit-range prover restricted to packed cells), `i32` fold responses,
/// and the exact products every CPU plans.
pub const PROVER_CAPACITY: ProverCapacity = ProverCapacity {
    cell_abs: i16::MIN.unsigned_abs() as u64,
    packed_only_consumers: &[WitnessConsumer::DigitRange],
    response_abs: i32::MAX as u128,
    exact_product_fits: portable_exact_product_fits,
};

const ACCEPTED: &str = "an honest accepted fold response";
const BLOCK: &str = "one block's worst-case fold contribution";

/// `root fold` or `recursive fold {index}` for nonterminal fold `level`, the
/// root at level 0.
pub(super) fn nonterminal_fold_label(level: usize) -> String {
    match level.checked_sub(1) {
        None => "root fold".to_string(),
        Some(index) => format!("recursive fold {index}"),
    }
}

impl ProverCapacity {
    /// The part of [`FoldSchedule::validate_fold_response_capacity`] that
    /// reads one nonterminal fold, at `level` (the root at 0) and reading the
    /// witness `predecessor` names: its accepted response and one block's
    /// contribution within the response carrier, the witness it emits within
    /// the widest cell store and, past the packed range, read by no
    /// digit-range prover of its own, its witness digits on the `i8` kernel,
    /// and the exact products of a recursive fold's preceding groups. Returns
    /// the bound of the witness the fold emits.
    ///
    /// # Errors
    ///
    /// As for [`FoldSchedule::validate_fold_response_capacity`].
    pub fn admit_fold(
        &self,
        level: usize,
        params: &CommittedGroupParams,
        predecessor: FoldPredecessor,
    ) -> Result<WitnessCoeffBound, AkitaError> {
        let fold = nonterminal_fold_label(level);
        let predecessor_coeff_abs = predecessor.witness_coeff_abs()?;
        let accepted = params.accepted_fold_response_abs(predecessor_coeff_abs)?;
        if accepted > self.response_abs {
            return Err(self.over_carrier(&fold, ACCEPTED, accepted));
        }
        let block = params.block_contribution_abs(predecessor_coeff_abs)?;
        if block > self.response_abs {
            return Err(self.over_carrier(&fold, BLOCK, block));
        }
        let witness = params.witness_coeff_abs(predecessor_coeff_abs)?;
        if !witness.fits_cells(self.cell_abs) {
            let (abs, cell_abs) = (witness.abs(), self.cell_abs);
            return Err(AkitaError::UnsupportedSchedule(format!(
                "{fold}: a witness cell can reach {abs} in absolute value, outside the prover \
                 backend's widest cell store [-{cell_abs}, {cell_abs})"
            )));
        }
        if !witness.fits_packed() {
            self.refuse_packed_only_consumer(&fold, |consumer| consumer.reads_in_producer(params))?;
        }
        let digit_log_basis = params.witness_log_basis();
        if !is_i8_log_basis(digit_log_basis) {
            return Err(AkitaError::UnsupportedSchedule(format!(
                "{fold}: its opening and outer digits of radix 2^{digit_log_basis} leave the \
                 prover backend's 8-bit digit planes"
            )));
        }
        if level > 0 {
            for group in params.preceding_group_iter() {
                self.exact_commit(&fold, &group.profile.inner, None)?;
            }
        }
        Ok(witness)
    }

    /// The part of [`FoldSchedule::validate_fold_response_capacity`] that
    /// reads the commitment of the witness nonterminal fold `level` emits, of
    /// bound `witness`, by its `successor`: past the packed range, no reader
    /// with a kernel for packed cells only; and, at the successor's committed
    /// source bound ([`WitnessCoeffBound::committed_source`]), every committed
    /// cell within the widest cell store, an inner commitment of several
    /// digits that represents every cell, and the successor's exact product.
    /// `extension_degree` selects the source encoding of a terminal successor.
    ///
    /// # Errors
    ///
    /// As for [`FoldSchedule::validate_fold_response_capacity`].
    pub fn admit_witness_reader(
        &self,
        level: usize,
        witness: WitnessCoeffBound,
        successor: FoldSuccessor<'_>,
        extension_degree: usize,
    ) -> Result<(), AkitaError> {
        if !witness.fits_packed() {
            self.refuse_packed_only_consumer(&nonterminal_fold_label(level), |consumer| {
                consumer.reads_in_successor(successor, extension_degree)
            })?;
        }
        let (committer, inner) = match successor {
            FoldSuccessor::Recursive(next) => (format!("recursive fold {level}"), next.inner()),
            FoldSuccessor::Terminal(terminal) => ("terminal fold".to_string(), &terminal.inner),
        };
        let committed =
            witness.committed_source(successor.committed_source_encoding(extension_degree))?;
        if !committed.fits_cells(self.cell_abs) {
            let (abs, cell_abs) = (committed.abs(), self.cell_abs);
            return Err(AkitaError::UnsupportedSchedule(format!(
                "{committer}: a committed source cell can reach {abs} in absolute value, outside \
                 the prover backend's widest cell store [-{cell_abs}, {cell_abs})"
            )));
        }
        let GadgetDigits {
            log_basis,
            num_digits,
        } = inner.digits;
        if num_digits > 1 {
            // Balanced digits reach further below zero than above it, so
            // the cells `-(positive + 1) ≤ c ≤ positive` lie within reach.
            let (_, positive) = balanced_digit_representable_bounds(log_basis, num_digits);
            let represented = u64::try_from(positive).map_or(true, |positive| {
                committed.fits_cells(positive.saturating_add(1))
            });
            if !represented {
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "{committer}: its {num_digits} inner digits of radix 2^{log_basis} leave \
                     witness cells up to {} unrepresented",
                    committed.abs()
                )));
            }
        }
        self.exact_commit(&committer, inner, Some(committed))
    }

    fn over_carrier(&self, fold: &str, bound: &str, abs: u128) -> AkitaError {
        AkitaError::UnsupportedSchedule(format!(
            "{fold}: {bound} can reach {abs} in absolute value, above the prover backend's \
             response carrier {}",
            self.response_abs
        ))
    }

    fn refuse_packed_only_consumer(
        &self,
        fold: &str,
        reads: impl Fn(WitnessConsumer) -> bool,
    ) -> Result<(), AkitaError> {
        match self
            .packed_only_consumers
            .iter()
            .find(|&&consumer| reads(consumer))
        {
            Some(consumer) => Err(AkitaError::UnsupportedSchedule(format!(
                "{fold}: its witness cells leave the packed range, and {consumer:?} reads them \
                 with no kernel for wider cells"
            ))),
            None => Ok(()),
        }
    }

    fn exact_commit(
        &self,
        fold: &str,
        inner: &InnerRoleParams,
        cells: Option<WitnessCoeffBound>,
    ) -> Result<(), AkitaError> {
        match exact_commit_abs(inner, cells) {
            Some(abs) if !(self.exact_product_fits)(&inner.matrix, abs) => {
                Err(AkitaError::UnsupportedSchedule(format!(
                    "{fold}: its inner commitment multiplies values up to {abs} exactly at width \
                     {} and ring dimension {}, past the prover backend's exact-product capacity",
                    inner.matrix.input_width(),
                    inner.matrix.ring_dimension()
                )))
            }
            _ => Ok(()),
        }
    }
}

/// Whether every CPU plans the exact product of `matrix` by values of
/// magnitude at most `rhs_abs_bound` ([`exact_product_fits_portably`]): a
/// commitment's product spans whole matrix rows.
fn portable_exact_product_fits(matrix: &InnerCommitMatrixParams, rhs_abs_bound: u64) -> bool {
    let profile = matrix.sis_modulus_profile();
    exact_product_fits_portably(
        &profile.protocol_crt_capacity(),
        matrix.input_width(),
        matrix.ring_dimension(),
        profile.modulus(),
        rhs_abs_bound,
    )
}

/// Largest value the exact 16-bit product multiplies in an inner commitment
/// under `inner`, `None` when it runs none: the balanced digits of an inner
/// basis with an `I16` kernel, and, for a commitment of a recursive witness
/// within `cells`, the cells of [`WitnessCoeffBound::raw_commit_abs`].
fn exact_commit_abs(inner: &InnerRoleParams, cells: Option<WitnessCoeffBound>) -> Option<u64> {
    let log_basis = inner.digits.log_basis;
    let planned = match SignedDigitKernel::for_log_basis(log_basis) {
        Some(SignedDigitKernel::I16) => balanced_signed_digit_abs_bound(log_basis),
        Some(SignedDigitKernel::I8) | None => None,
    };
    planned.max(cells.and_then(|cells| cells.raw_commit_abs(inner.digits)))
}

/// Bound on the top fold digit of a response coefficient of magnitude at most
/// `response`, under the response digits `digits`: `⌊(response + H_low)/M⌋`
/// ([`top_plane_scale`]), which is `response` itself at `δ = 1`.
fn top_fold_digit_abs(digits: GadgetDigits, response: u128) -> Result<u128, AkitaError> {
    let TopPlaneScale {
        top_scale,
        low_reach,
        ..
    } = top_plane_scale(digits).ok_or_else(overflow)?;
    Ok(response.checked_add(low_reach).ok_or_else(overflow)? / top_scale)
}

/// Worst-case `||z||_inf` of a response `z = sum c_{p,b} * s_{p,b}` over
/// `num_polynomials` polynomials and `live_blocks` blocks, whose source rows
/// `s` on a ring of dimension `ring_dimension` have coefficients at most
/// `source_coeff_abs` in absolute value.
fn response_abs(
    live_blocks: usize,
    num_polynomials: usize,
    challenge: &FoldChallengeDistribution,
    ring_dimension: usize,
    source_coeff_abs: u64,
) -> Result<u128, AkitaError> {
    fold_witness_beta_inf(
        live_blocks,
        num_polynomials,
        FoldChallengeNorms::new(challenge),
        FoldWitnessNorms::dense(source_coeff_abs, ring_dimension),
    )
}

fn group_response_abs(
    group: &GroupOpenPhaseParams,
    live_blocks: usize,
    source_coeff_abs: u64,
) -> Result<u128, AkitaError> {
    response_abs(
        live_blocks,
        group.profile.group.num_polynomials(),
        &group.opening.fold_challenge_config,
        group.profile.inner.matrix.ring_dimension(),
        source_coeff_abs,
    )
}

/// Balanced digit bound of `group`'s inner basis.
fn inner_digit_abs(group: &GroupOpenPhaseParams) -> Result<u64, AkitaError> {
    balanced_signed_digit_abs_bound(group.profile.inner.digits.log_basis).ok_or_else(|| {
        AkitaError::InvalidSetup("inner log basis has no signed-digit kernel".into())
    })
}

impl CommittedGroupParams {
    /// Coefficient bound of the source this fold's own group commits.
    ///
    /// `predecessor_coeff_abs` is the [`Self::witness_coeff_abs`] of the fold
    /// whose witness the own group commits, and `None` at the root, whose own
    /// group commits balanced digits of its inner basis.
    fn own_source_abs(&self, predecessor_coeff_abs: Option<u64>) -> Result<u64, AkitaError> {
        match predecessor_coeff_abs {
            Some(witness_coeff_abs) => WitnessCoeffBound::Closed(witness_coeff_abs)
                .committed_source(self.source_encoding)
                .map(WitnessCoeffBound::abs),
            None => inner_digit_abs(self.own_group()),
        }
    }

    /// Largest `group_bound(group, source_coeff_abs)` over the groups of this
    /// fold, given the coefficient bound of the source each commits. Every
    /// group other than the own group, a root precommitment or a setup
    /// prefix, commits balanced digits of its inner basis.
    fn max_over_groups(
        &self,
        predecessor_coeff_abs: Option<u64>,
        group_bound: impl Fn(&GroupOpenPhaseParams, u64) -> Result<u128, AkitaError>,
    ) -> Result<u128, AkitaError> {
        let mut max = group_bound(
            self.own_group(),
            self.own_source_abs(predecessor_coeff_abs)?,
        )?;
        for group in self.preceding_group_iter() {
            max = max.max(group_bound(group, inner_digit_abs(group)?)?);
        }
        Ok(max)
    }

    /// Largest absolute coefficient of a response of this fold that its
    /// honest prover can have accepted, over its groups.
    ///
    /// A group's accepted response is within both its worst case and the
    /// range the fold acceptance check enforces on each chunk response. A
    /// chunked fold also carries the sum of its chunk responses. The own
    /// group of a projected-L2 fold accepts on `Σ_i ‖z^{(i)}‖² ≤ Z_acc`
    /// instead, with no digit range: the sum of its `C` chunk responses is
    /// within `min(β_∞, ⌊√(C·Z_acc)⌋)`
    /// ([`ProjectedL2Params::accepted_response_coeff_abs`]).
    ///
    /// [`ProjectedL2Params::accepted_response_coeff_abs`]: crate::ProjectedL2Params::accepted_response_coeff_abs
    fn accepted_fold_response_abs(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<u128, AkitaError> {
        let num_chunks = self.witness_chunk.num_chunks.max(1) as u128;
        let digit_range_abs = |group: &GroupOpenPhaseParams, source_coeff_abs| {
            let (negative, positive) = group.fold_acceptance_digit_bounds();
            Ok(
                group_response_abs(group, group.num_live_blocks(), source_coeff_abs)?
                    .min(negative.max(positive).saturating_mul(num_chunks)),
            )
        };
        let Some(stored) = &self.projected_l2 else {
            return self.max_over_groups(predecessor_coeff_abs, digit_range_abs);
        };
        let own = self.own_group();
        let accepted_sum = stored
            .accepted_response_coeff_abs(self.witness_chunk.num_chunks)
            .ok_or_else(overflow)?;
        let own_abs = group_response_abs(
            own,
            own.num_live_blocks(),
            self.own_source_abs(predecessor_coeff_abs)?,
        )?
        .min(accepted_sum);
        self.preceding_group_iter().try_fold(own_abs, |max, group| {
            Ok(max.max(digit_range_abs(group, inner_digit_abs(group)?)?))
        })
    }

    /// The deterministic bounds on the honest cells of this fold, or `None`
    /// on a fold without the projected L2 norm check
    /// (`specs/projected-l2-norm-check.md`). `predecessor_coeff_abs` is
    /// the predecessor's [`Self::witness_coeff_abs`], `None` at the root.
    ///
    /// A response coefficient is at most `r = min(β_∞, ⌊√Z_acc⌋)`: `β_∞`
    /// is the own group's worst-case envelope [`fold_witness_beta_inf`],
    /// `blocks·κ₁·|s|∞` for one polynomial, and the honest prover accepts
    /// only a response with `‖z‖² ≤ Z_acc`, the stored acceptance cap. Below
    /// the top fold digit a cell is a balanced digit of the response radix
    /// `B` ([`Self::projected_response_digits`]), and in the opening and
    /// inner-image digits a balanced digit of their bases. The top fold digit
    /// of `z = M·top + low`, with `M = B^{δ−1}` and
    /// `|low| ≤ H_low = (B/2)·(M − 1)/(B − 1)`, is at most `⌊(r + H_low)/M⌋`;
    /// a shifted response decomposes `z + T·1`, whose top digit is at most
    /// `⌊(r + T_max + H_low)/M⌋` ([`Self::projected_response_shift_bound`]).
    /// A part's `X_j` is the largest bound of its pieces.
    ///
    /// Bounds only, with no storage rule: the level's lift-budget and
    /// cell-bound checks read `X_j`, and the prover's storage admission
    /// compares the bounds with its widths.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when a radix is below 2 or past
    /// `2^128`, the fold has no fold digit, a piece names a plane or part outside the fold or
    /// the whole response of a fold of several digits, or a bound overflows.
    pub fn projected_cell_bounds(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<Option<ProjectedCellBounds>, AkitaError> {
        let (Some(stored), Some(digits)) = (&self.projected_l2, self.projected_response_digits())
        else {
            return Ok(None);
        };
        let own = self.own_group();
        // A cell holds one chunk's response.
        let response = group_response_abs(
            own,
            own.num_live_blocks(),
            self.own_source_abs(predecessor_coeff_abs)?,
        )?
        .min(stored.accepted_response_coeff_abs(1).ok_or_else(overflow)?);
        let planes = digits.num_digits;
        let top_plane = response_top_plane(digits)?;
        let low = projected_digit_abs(digits.log_basis)?;
        let shift = self.projected_response_shift_bound()?.unwrap_or(0);
        let top = top_fold_digit_abs(digits, response.checked_add(shift).ok_or_else(overflow)?)?;
        let response_digit = if top_plane == 0 { top } else { top.max(low) };
        let plane_abs = |plane: u32| match (plane as usize).cmp(&top_plane) {
            std::cmp::Ordering::Less => Ok(low),
            std::cmp::Ordering::Equal => Ok(top),
            std::cmp::Ordering::Greater => Err(AkitaError::InvalidSetup(
                "projected L2 piece names a plane outside the fold".into(),
            )),
        };
        let mut parts = vec![0u128; stored.parts.len()];
        let mut pieces = Vec::with_capacity(stored.pieces.len());
        for piece in &stored.pieces {
            let cell_abs = match piece.cells {
                ProjectedCells::Response if planes == 1 => response,
                ProjectedCells::Response => {
                    return Err(AkitaError::InvalidSetup(
                        "projected L2 piece covers the whole response of a level of several \
                         fold digits"
                            .into(),
                    ))
                }
                ProjectedCells::ResponsePlane { plane } => plane_abs(plane)?,
                ProjectedCells::Opening => projected_digit_abs(own.log_basis_open())?,
                ProjectedCells::InnerImage => projected_digit_abs(own.log_basis_outer())?,
            };
            let part = parts.get_mut(piece.part as usize).ok_or_else(|| {
                AkitaError::InvalidSetup("projected L2 piece names no part of the fold".into())
            })?;
            *part = (*part).max(cell_abs);
            pieces.push(cell_abs);
        }
        Ok(Some(ProjectedCellBounds {
            response,
            response_digit,
            pieces,
            parts,
        }))
    }

    /// `E_s`, a bound on `Σ_b‖s_b‖²` over the blocks `s_b` this fold's own
    /// group commits, for every honest source: each live block of each
    /// polynomial holds `A`'s input width of ring elements, every
    /// coefficient within the source bound. `predecessor_coeff_abs` is as
    /// for [`Self::witness_coeff_abs`]. A projected-L2 level's acceptance cap
    /// is `⌈t·κ₂²·E_s⌉` (`specs/projected-l2-norm-check.md`, Completeness);
    /// no check reads it, because the cap bounds only completeness.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the source bound is not
    /// representable or the sum overflows `u128`.
    pub fn honest_source_energy(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<u128, AkitaError> {
        let own = self.own_group();
        let abs = u128::from(self.own_source_abs(predecessor_coeff_abs)?);
        [
            own.num_live_blocks() as u128,
            own.profile.group.num_polynomials() as u128,
            own.profile.inner.matrix.input_width() as u128,
            own.profile.inner.matrix.ring_dimension() as u128,
            abs,
            abs,
        ]
        .into_iter()
        .try_fold(1u128, u128::checked_mul)
        .ok_or_else(|| AkitaError::InvalidSetup("honest source energy overflows u128".into()))
    }

    /// Bound on every coefficient of this producer's recursive witness.
    /// `predecessor_coeff_abs` is the largest magnitude of the witness this
    /// fold reads, `None` at the root; [`FoldSchedule::witness_coeff_abs`]
    /// walks a schedule's chain.
    ///
    /// A fold without the projected L2 norm check emits balanced digits of
    /// [`Self::witness_log_basis`], [`WitnessCoeffBound::HalfOpen`] at that
    /// basis's balanced bound. A projected-L2 fold bounds its response by
    /// its norm check instead of a digit range: its bound `X` is
    /// [`WitnessCoeffBound::Closed`], the largest of its response digits'
    /// bound ([`ProjectedCellBounds::response_digit`]) and of its other
    /// cells, balanced digits of [`Self::witness_log_basis`].
    ///
    /// The CPU backend sizes the storage of the witness a fold builds from
    /// this bound, and checks that witness and every imported successor
    /// witness against it; the successor reads [`WitnessCoeffBound::abs`]
    /// as its source bound.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the basis of a digit-range
    /// fold has no signed-digit kernel, and the errors of
    /// [`Self::projected_cell_bounds`].
    pub fn witness_coeff_abs(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<WitnessCoeffBound, AkitaError> {
        let log_basis = self.witness_log_basis();
        let Some(cells) = self.projected_cell_bounds(predecessor_coeff_abs)? else {
            return balanced_signed_digit_abs_bound(log_basis)
                .map(WitnessCoeffBound::HalfOpen)
                .ok_or_else(|| {
                    AkitaError::InvalidSetup("witness log basis has no signed-digit kernel".into())
                });
        };
        balanced_digit_abs(log_basis)
            .and_then(|digit| u64::try_from(digit.max(cells.response_digit)).ok())
            .map(WitnessCoeffBound::Closed)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("projected L2 witness bound overflows u64".into())
            })
    }

    /// Largest worst-case contribution of one block to a response of this
    /// fold, over its groups.
    fn block_contribution_abs(
        &self,
        predecessor_coeff_abs: Option<u64>,
    ) -> Result<u128, AkitaError> {
        self.max_over_groups(predecessor_coeff_abs, |group, source_coeff_abs| {
            group_response_abs(group, 1, source_coeff_abs)
        })
    }
}

impl FoldSchedule {
    /// [`CommittedGroupParams::witness_coeff_abs`] of nonterminal fold
    /// `level`, the root at level 0, each fold read at the bound of its
    /// predecessor's witness.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `level` is past the last
    /// nonterminal fold, and the errors of
    /// [`CommittedGroupParams::witness_coeff_abs`].
    pub fn witness_coeff_abs(&self, level: usize) -> Result<WitnessCoeffBound, AkitaError> {
        if level > self.recursive_folds.len() {
            return Err(AkitaError::InvalidSetup(
                "fold level is past the last nonterminal fold".into(),
            ));
        }
        let mut bound = self.root.params.witness_coeff_abs(None)?;
        for fold in &self.recursive_folds[..level] {
            bound = fold.params.witness_coeff_abs(Some(bound.abs()))?;
        }
        Ok(bound)
    }

    /// Coefficient bound of the source the terminal fold commits: its
    /// producer's [`Self::witness_coeff_abs`], doubled under the tensor
    /// subfield projection that `extension_degree` selects.
    fn terminal_source_abs(&self, extension_degree: usize) -> Result<u64, AkitaError> {
        self.witness_coeff_abs(self.recursive_folds.len())?
            .committed_source(
                FoldSuccessor::Terminal(&self.terminal).committed_source_encoding(extension_degree),
            )
            .map(WitnessCoeffBound::abs)
    }

    /// `β_∞` of the terminal fold: the largest absolute coefficient of an
    /// honest terminal response, by the envelope `sis::fold_witness_beta_inf`
    /// over the terminal's live blocks at the coefficient bound of the source
    /// it commits.
    ///
    /// `extension_degree` selects the source encoding of the terminal fold,
    /// which the schedule does not store.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the producer's witness basis
    /// has no signed-digit kernel, the terminal has no live block, or the
    /// bound overflows.
    pub fn terminal_response_beta_inf(&self, extension_degree: usize) -> Result<u128, AkitaError> {
        response_abs(
            self.terminal.blocks.live_blocks,
            1,
            &self.terminal.fold_challenge_config,
            self.terminal.d_a(),
            self.terminal_source_abs(extension_degree)?,
        )
    }

    /// Extension seam: projected L2 norm check (#538). The terminal cell
    /// width `policy` fixes for this schedule: `I16` on a Linf route, and
    /// [`TerminalResponsePolicyId::l2_route_coeff_width`] at
    /// [`Self::terminal_response_beta_inf`] on an L2 route.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`TerminalResponsePolicyId::l2_route_coeff_width`]
    /// and [`Self::terminal_response_beta_inf`].
    pub fn terminal_coeff_width(
        &self,
        policy: TerminalResponsePolicyId,
        extension_degree: usize,
    ) -> Result<TerminalCoeffWidth, AkitaError> {
        match self.terminal.response_l2_sq_cap() {
            Some(cap) => policy
                .l2_route_coeff_width(cap, || self.terminal_response_beta_inf(extension_degree)),
            None => Ok(TerminalCoeffWidth::I16),
        }
    }

    /// Extension seam: projected L2 norm check (#538). Store
    /// [`Self::terminal_coeff_width`] as the terminal group's cell width. The
    /// planner applies it to every schedule it assembles, after
    /// `TerminalResponseShape::derive` fixed the rest of the shape. The
    /// width depends on the producer fold, which a terminal-only suffix does
    /// not know, so the planner ranks candidates by the descriptor of their
    /// `I16` form; an `I32` schedule's descriptor carries the width that this
    /// method stores after ranking.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::terminal_coeff_width`], and
    /// [`AkitaError::Internal`] when the terminal shape does not have exactly
    /// one group.
    pub fn fix_terminal_coeff_width(
        &mut self,
        policy: TerminalResponsePolicyId,
        extension_degree: usize,
    ) -> Result<(), AkitaError> {
        let coeff_width = self.terminal_coeff_width(policy, extension_degree)?;
        match self.terminal.response_shape.layout.groups.as_mut_slice() {
            [group] => {
                group.coeff_width = coeff_width;
                Ok(())
            }
            _ => Err(AkitaError::Internal(
                "terminal response shape does not have exactly one group".into(),
            )),
        }
    }

    /// The prover admission: reject a schedule whose honest values a prover
    /// backend of `capacity` cannot store or carry. A witness's cells and each
    /// successor's committed source cells ([`WitnessCoeffBound::committed_source`])
    /// must fit the widest cell store, a witness whose cells leave the packed
    /// range must reach no reader with a kernel for packed cells only, and an
    /// honest fold must stay within the response carrier, in a response its
    /// prover accepted and in one block's contribution to a response. Neither
    /// the inner basis that commits a witness nor the radix of a fold's
    /// response digits is a further limit: the CPU backend commits a cell past
    /// the basis as it is, and stores a response digit of any radix in a
    /// witness cell.
    ///
    /// Completeness only: the bounds constrain the honest prover, not a
    /// dishonest one. A witness is bounded by
    /// [`CommittedGroupParams::witness_coeff_abs`]. A group's response is
    /// bounded by the worst-case ring-product envelope
    /// `sis::fold_witness_beta_inf`, the one the planner sizes responses
    /// with, and by the range the fold acceptance check admits, or on a
    /// projected-L2 fold by `min(β_∞, ⌊√Z_acc⌋)`; one block's contribution is
    /// bounded by the same envelope at one block. The envelope's source bound
    /// is the balanced digit bound of the inner basis for the root's groups
    /// and for a setup prefix, and the predecessor's witness bound for a
    /// recursive fold's own group and for the terminal fold, doubled under
    /// the tensor subfield projection. A terminal response is accepted only
    /// within its cell width, at most [`crate::TERMINAL_I32_CELL_LIMIT`]
    /// (below `i32::MAX`), so the terminal fold is checked for one block only.
    ///
    /// A native root does not run the root fold checked here, and its first
    /// successor reads the native root's digits; `audit_native_root` keeps
    /// those within the root's witness bound, so the check stays
    /// conservative.
    ///
    /// Every fold's witness digits, at its opening and outer bases
    /// ([`CommittedGroupParams::witness_log_basis`]), take the `i8` kernel
    /// ([`is_i8_log_basis`]): the CPU backend decomposes them into 8-bit
    /// planes. An inner commitment of more than one digit represents every
    /// witness cell in its balanced digits
    /// ([`balanced_digit_representable_bounds`]), the range the backend
    /// decomposes without wrapping.
    ///
    /// Each inner commitment the proof runs with the exact 16-bit product is
    /// checked against [`ProverCapacity::exact_product_fits`]: a recursive or
    /// terminal fold's commitment of its predecessor's witness, at the
    /// balanced digits of an `I16` inner basis and at the cells of
    /// [`WitnessCoeffBound::raw_commit_abs`], and a recursive fold's setup
    /// prefix at its inner basis. The root's groups are committed before the
    /// proof starts.
    ///
    /// A prover backend calls this at admission with its [`ProverCapacity`];
    /// the CPU backend's is [`PROVER_CAPACITY`]. The worst case over every
    /// block is no limit: the CPU backend accumulates in narrow cells only
    /// over block ranges, at least one block long, that the same envelope
    /// certifies, and sums the ranges exactly. This is not part of
    /// [`Self::validate_structure`]: the verifier carries no such integer, so
    /// one backend's capacity must not decide which schedules verify.
    ///
    /// `extension_degree` selects the source encoding of the terminal fold,
    /// which the schedule does not store.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] naming the first fold over
    /// capacity, and [`AkitaError::InvalidSetup`] when a basis has no
    /// signed-digit kernel, a fold geometry is empty, or a bound overflows.
    pub fn validate_fold_response_capacity(
        &self,
        extension_degree: usize,
        capacity: &ProverCapacity,
    ) -> Result<(), AkitaError> {
        let folds = std::iter::once(&self.root.params)
            .chain(self.recursive_folds.iter().map(|fold| &fold.params));
        for (level, params) in folds.enumerate() {
            let witness = capacity.admit_fold(level, params, self.fold_predecessor(level)?)?;
            let successor = match self.recursive_folds.get(level) {
                Some(next) => FoldSuccessor::Recursive(&next.params),
                None => FoldSuccessor::Terminal(&self.terminal),
            };
            capacity.admit_witness_reader(level, witness, successor, extension_degree)?;
        }
        let terminal = response_abs(
            1,
            1,
            &self.terminal.fold_challenge_config,
            self.terminal.d_a(),
            self.terminal_source_abs(extension_degree)?,
        )?;
        if terminal > capacity.response_abs {
            return Err(capacity.over_carrier("terminal fold", BLOCK, terminal));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use akita_challenges::FoldChallengeDistribution;

    use super::*;
    use crate::test_fixtures::{sample_level_params, ProjectedL2Fixture};
    use crate::{
        FoldParams, PolynomialGroupLayout, ProjectedCellBounds, ProjectedPiece,
        SisModulusProfileId, TerminalFoldParams,
    };

    const I32_CAPACITY: u128 = i32::MAX as u128;

    /// The widest shipped root: 16-bit inner digits, 2048 live blocks, one
    /// polynomial, challenge L1 norm 31.
    fn widest_shipped_root() -> CommittedGroupParams {
        let mut params = sample_level_params();
        let own = params.own_group_mut();
        own.profile.inner.digits.log_basis = 16;
        own.profile.blocks.live_blocks = 2048;
        own.profile.group = PolynomialGroupLayout::new(20, 1);
        own.opening.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
        params
    }

    fn own_worst_response(params: &CommittedGroupParams, predecessor: Option<u64>) -> u128 {
        let own = params.own_group();
        let source_abs = params.own_source_abs(predecessor).unwrap();
        group_response_abs(own, own.num_live_blocks(), source_abs).unwrap()
    }

    #[test]
    fn root_response_is_digit_bound_times_blocks_polynomials_and_challenge_l1() {
        let mut params = widest_shipped_root();
        assert_eq!(own_worst_response(&params, None), 32_768 * 2048 * 31);

        params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
        assert_eq!(own_worst_response(&params, None), 32_768 * 2048 * 31 * 3);
    }

    #[test]
    fn honest_source_energy_needs_a_signed_digit_kernel_for_the_inner_basis() {
        let mut params = sample_level_params();
        params.own_group_mut().profile.inner.digits.log_basis = 16;
        assert!(params.honest_source_energy(None).is_ok());
        params.own_group_mut().profile.inner.digits.log_basis = 17;
        assert!(matches!(
            params.honest_source_energy(None),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn recursive_response_reads_the_predecessor_witness_bound() {
        let mut params = widest_shipped_root();
        assert_eq!(own_worst_response(&params, Some(32)), 32 * 2048 * 31);
        params.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        assert_eq!(own_worst_response(&params, Some(32)), 2 * 32 * 2048 * 31);
    }

    fn projected(fold_digits: usize) -> (ProjectedL2Fixture, CommittedGroupParams) {
        let fixture = ProjectedL2Fixture::new(fold_digits);
        let mut lp = fixture.lp.clone();
        lp.projected_l2 = Some(fixture.stored());
        (fixture, lp)
    }

    #[test]
    fn projected_response_cells_are_capped_by_the_acceptance_cap() {
        let (_, mut lp) = projected(1);
        // One live block and one polynomial, challenge L1 norm 31 + 2·10, and
        // at the root inner digits of radix 8, at most 4; opening and
        // inner-image digits of radix 8 are at most 4 too.
        assert_eq!(
            lp.projected_cell_bounds(None).unwrap(),
            Some(ProjectedCellBounds {
                response: 51 * 4,
                response_digit: 51 * 4,
                pieces: vec![51 * 4, 4, 4],
                parts: vec![51 * 4],
            })
        );
        let recursive = lp.projected_cell_bounds(Some(3)).unwrap().unwrap();
        assert_eq!(recursive.response, 51 * 3);
        // The acceptance cap 2^30 bounds every response cell by 2^15.
        let capped = lp.projected_cell_bounds(Some(1 << 14)).unwrap().unwrap();
        assert_eq!(capped.parts, vec![1 << 15]);
        lp.projected_l2 = None;
        assert_eq!(lp.projected_cell_bounds(None).unwrap(), None);
    }

    /// A two-digit projected fold whose pieces cover its planes 0 and 1.
    fn projected_planes() -> CommittedGroupParams {
        let (fixture, mut lp) = projected(2);
        let stored = lp.projected_l2.as_mut().unwrap();
        stored.parts.push(ProjectedL2Fixture::PART);
        stored.pieces[0].cells = ProjectedCells::ResponsePlane { plane: 1 };
        stored.pieces[0].part = 1;
        stored.pieces.push(ProjectedPiece {
            cells: ProjectedCells::ResponsePlane { plane: 0 },
            start: 0,
            end: fixture.response_len,
            part: 0,
            cap: 1,
        });
        lp
    }

    #[test]
    fn projected_digit_planes_bound_the_top_plane_by_the_response() {
        let lp = projected_planes();
        // Radix 8: a low digit is at most 4, `H_low = 4`, and the top digit
        // of a response of size at most 51·4 is at most ⌊(51·4 + 4)/8⌋.
        let bounds = lp.projected_cell_bounds(None).unwrap().unwrap();
        assert_eq!(bounds.parts, vec![4, (51 * 4 + 4) / 8]);
        // Under the acceptance cap 2^30 the response is at most 2^15.
        let capped = lp.projected_cell_bounds(Some(1 << 14)).unwrap().unwrap();
        assert_eq!(capped.parts, vec![4, (32_768 + 4) / 8]);
    }

    #[test]
    fn a_projected_level_accepts_within_its_acceptance_cap_not_a_digit_range() {
        let (_, lp) = projected(1);
        // One balanced radix-8 digit reaches at most 4; the projected level's
        // response reaches `min(β_∞, 2^15)`: 51·4 at the root, 2^15 under a
        // predecessor bound of 2^14.
        assert_eq!(lp.accepted_fold_response_abs(None).unwrap(), 51 * 4);
        assert_eq!(
            lp.accepted_fold_response_abs(Some(1 << 14)).unwrap(),
            1 << 15
        );
    }

    #[test]
    fn a_chunked_projected_level_bounds_the_sum_of_its_chunk_responses() {
        let (_, mut lp) = projected(1);
        lp.projected_l2.as_mut().unwrap().response_acceptance_cap = 1 << 61;
        // `β_∞ = 51·2^26` is above `2^31`, so the acceptance cap binds.
        let predecessor = Some(1 << 26);
        // One chunk's response is at most `⌊√2^61⌋`, within `i32`.
        let one_chunk = lp.accepted_fold_response_abs(predecessor).unwrap();
        assert_eq!(one_chunk, 1_518_500_249);
        assert!(one_chunk <= PROVER_CAPACITY.response_abs);
        // The sum of two chunk responses reaches `⌊√2^62⌋ = 2^31`, past it.
        lp.witness_chunk.num_chunks = 2;
        let two_chunks = lp.accepted_fold_response_abs(predecessor).unwrap();
        assert_eq!(two_chunks, 1 << 31);
        assert!(two_chunks > PROVER_CAPACITY.response_abs);
    }

    #[test]
    fn a_projected_producer_bounds_its_witness_by_its_response_digits() {
        let mut lp = projected_planes();
        // Radix 8 at two digits: at the root the response is at most 51·4,
        // whose top digit is at most ⌊(51·4 + 4)/8⌋ = 26.
        assert_eq!(
            lp.witness_coeff_abs(None).unwrap(),
            WitnessCoeffBound::Closed(26)
        );
        // Under a predecessor bound of 2^14 the acceptance cap 2^30 bounds
        // the response by 2^15, whose top digit is at most
        // ⌊(2^15 + 4)/8⌋ = 4,096.
        assert_eq!(
            lp.witness_coeff_abs(Some(1 << 14)).unwrap(),
            WitnessCoeffBound::Closed(4_096)
        );
        // Radix 2^16: the top digit is at most ⌊(2^15 + 2^15)/2^16⌋ = 1 and
        // a lower digit reaches 2^15.
        lp.projected_l2.as_mut().unwrap().response_log_basis = 16;
        assert_eq!(
            lp.witness_coeff_abs(Some(1 << 14)).unwrap(),
            WitnessCoeffBound::Closed(1 << 15)
        );
        lp.projected_l2 = None;
        assert_eq!(
            lp.witness_coeff_abs(Some(1 << 14)).unwrap(),
            WitnessCoeffBound::HalfOpen(4)
        );
    }

    #[test]
    fn a_witness_bound_keeps_its_producer_convention() {
        let half_open = WitnessCoeffBound::HalfOpen(128);
        assert!(half_open.admits(128, 127) && !half_open.admits(0, 128));
        assert!(half_open.fits_packed() && !WitnessCoeffBound::HalfOpen(129).fits_packed());
        let closed = WitnessCoeffBound::Closed(127);
        assert!(closed.admits(127, 127) && !closed.admits(128, 0));
        assert!(closed.fits_packed() && !WitnessCoeffBound::Closed(128).fits_packed());
        // `i16` holds `[-2^15, 2^15)`: the CPU backend's builder takes the
        // same bounds (`a_bound_beyond_16_bit_cells_has_no_store`).
        let cell_abs = PROVER_CAPACITY.cell_abs;
        assert!(WitnessCoeffBound::HalfOpen(32_768).fits_cells(cell_abs));
        assert!(!WitnessCoeffBound::HalfOpen(32_769).fits_cells(cell_abs));
        assert!(WitnessCoeffBound::Closed(32_767).fits_cells(cell_abs));
        assert!(!WitnessCoeffBound::Closed(32_768).fits_cells(cell_abs));
    }

    /// A recursive witness's commitment at one inner digit, as the audit
    /// plans it.
    fn one_inner_digit(inner: &mut InnerRoleParams, positions_per_block: usize) {
        inner.digits.num_digits = 1;
        inner.matrix.input_width = positions_per_block;
    }

    fn schedule(root: CommittedGroupParams, recursive: Vec<CommittedGroupParams>) -> FoldSchedule {
        let fold = |params| FoldParams {
            params,
            input_witness_len: 0,
            output_witness_len: 0,
        };
        let recursive_fold = |mut params: CommittedGroupParams| {
            let positions = params.blocks().positions_per_block;
            one_inner_digit(&mut params.own_group_mut().profile.inner, positions);
            fold(params)
        };
        let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
        one_inner_digit(&mut terminal.inner, terminal.blocks.positions_per_block);
        FoldSchedule {
            root_accumulated_setup_prefix_len: 0,
            root: fold(root),
            recursive_folds: recursive.into_iter().map(recursive_fold).collect(),
            terminal,
        }
    }

    #[test]
    fn a_schedule_reads_each_witness_bound_at_its_predecessor_bound() {
        let (_, projected) = projected(1);
        let root = sample_level_params();
        let schedule = schedule(root.clone(), vec![projected.clone(), projected]);
        // The root's balanced radix-8 digits reach 4, a projected fold's
        // single digit the response bound 51·|s|∞: 51·4, then 51·51·4.
        assert_eq!(
            schedule.witness_coeff_abs(0).unwrap(),
            WitnessCoeffBound::HalfOpen(4)
        );
        assert_eq!(
            schedule.witness_coeff_abs(1).unwrap(),
            WitnessCoeffBound::Closed(51 * 4)
        );
        assert_eq!(
            schedule.witness_coeff_abs(2).unwrap(),
            WitnessCoeffBound::Closed(51 * 51 * 4)
        );
        assert!(matches!(
            schedule.fold_predecessor(2).unwrap(),
            FoldPredecessor::Level(WitnessCoeffBound::Closed(204))
        ));
        assert!(matches!(
            schedule.fold_predecessor(3).unwrap(),
            FoldPredecessor::Level(WitnessCoeffBound::Closed(10_404))
        ));
        assert!(schedule.witness_coeff_abs(3).is_err());
        assert!(matches!(
            schedule.fold_predecessor(4),
            Err(AkitaError::InvalidSetup(message)) if message.contains("past the terminal fold")
        ));
    }

    fn admit(schedule: &FoldSchedule, extension_degree: usize) -> Result<(), AkitaError> {
        schedule.validate_fold_response_capacity(extension_degree, &PROVER_CAPACITY)
    }

    #[test]
    fn the_prover_admission_bounds_witness_cells_by_the_widest_store() {
        let (_, projected) = projected(1);
        // Witness bounds 51·4, then 51·51·4 = 10,404, within `i16`. Fold 1
        // commits fold 0's cells, and the terminal fold 1's, past an inner
        // basis of radix 8, which the CPU backend does exactly
        // (`a_16_bit_witness_commits_and_opens_as_its_field_values`). A third
        // projected fold reaches the acceptance cap's 2^15, which `i16`'s
        // `[-2^15, 2^15)` cannot hold under a closed bound.
        admit(
            &schedule(sample_level_params(), vec![projected.clone(); 2]),
            1,
        )
        .unwrap();
        let refused = admit(&schedule(sample_level_params(), vec![projected; 3]), 1);
        assert!(matches!(
            refused,
            Err(AkitaError::UnsupportedSchedule(message))
                if message.starts_with("recursive fold 2: a witness cell can reach 32768 ")
        ));
        // Two response digits of radix 2^12: a low digit reaches 2^11, an
        // `i16` cell (`response_planes_balance_below_the_top_and_recompose`).
        // At radix 2^16 it reaches 2^15.
        let mut planes = projected_planes();
        planes.projected_l2.as_mut().unwrap().response_log_basis = 12;
        admit(&schedule(sample_level_params(), vec![planes.clone()]), 1).unwrap();
        planes.projected_l2.as_mut().unwrap().response_log_basis = 16;
        assert!(matches!(
            admit(&schedule(sample_level_params(), vec![planes]), 1),
            Err(AkitaError::UnsupportedSchedule(message))
                if message.starts_with("recursive fold 0: a witness cell can reach 32768 ")
        ));
    }

    #[test]
    fn the_prover_admission_refuses_an_exact_commit_product_just_past_its_capacity() {
        // Eight 9-bit limbs under the two Q32 primes multiply a Q64 matrix of
        // ring dimension 32 exactly by values up to 2^15 while
        // `2·w·32·2^8·2^15 < p1·p2`, up to this width.
        const LIMIT: usize = 2_147_237_898;
        let (_, projected) = projected(1);
        // The terminal commits the 204-bound witness either as it is, at one
        // inner digit of radix 8, or at a radix-2^16 basis.
        for digits in [
            GadgetDigits {
                log_basis: 3,
                num_digits: 1,
            },
            GadgetDigits {
                log_basis: 16,
                num_digits: 2,
            },
        ] {
            let at_width = |width| {
                let mut wide = schedule(sample_level_params(), vec![projected.clone()]);
                let matrix = wide.terminal.inner.matrix;
                let key = matrix.sis_table_key().unwrap();
                wide.terminal.inner.digits = digits;
                wide.terminal.inner.matrix = InnerCommitMatrixParams::new_unchecked(
                    key.policy,
                    key.table_digest,
                    SisModulusProfileId::Q64Offset59,
                    matrix.output_rank(),
                    width,
                    key.coeff_linf_bound,
                    32,
                );
                admit(&wide, 1)
            };
            at_width(LIMIT).unwrap();
            assert!(matches!(
                at_width(LIMIT + 1),
                Err(AkitaError::UnsupportedSchedule(message))
                    if message.starts_with("terminal fold: its inner commitment multiplies values \
                        up to 32768 exactly at width 2147237899 and ring dimension 32")
            ));
        }
    }

    #[test]
    fn a_projected_producers_digits_stay_within_the_8_bit_digit_planes() {
        let (_, mut projected) = projected(1);
        projected.own_group_mut().opening.log_basis_open = 8;
        admit(&schedule(sample_level_params(), vec![projected.clone()]), 1).unwrap();
        projected.own_group_mut().opening.log_basis_open = 9;
        assert!(matches!(
            admit(&schedule(sample_level_params(), vec![projected]), 1),
            Err(AkitaError::UnsupportedSchedule(message))
                if message.starts_with("recursive fold 0: its opening and outer digits of radix 2^9 ")
        ));
    }

    #[test]
    fn several_inner_digits_represent_every_witness_cell() {
        let (_, projected) = projected(1);
        let mut wide = schedule(sample_level_params(), vec![projected]);
        assert_eq!(wide.terminal.inner.digits.log_basis, 3);
        // Two balanced digits of radix 8 reach -36..=27; the witness reaches 204.
        wide.terminal.inner.digits.num_digits = 2;
        assert!(matches!(
            admit(&wide, 1),
            Err(AkitaError::UnsupportedSchedule(message))
                if message == "terminal fold: its 2 inner digits of radix 2^3 leave witness \
                    cells up to 204 unrepresented"
        ));
        wide.terminal.inner.digits.num_digits = 3;
        admit(&wide, 1).unwrap();
    }

    #[test]
    fn tensor_projection_checks_expanded_balanced_digit_reach() {
        let (_, projected) = projected(1);
        let mut wide = schedule(sample_level_params(), vec![projected]);
        assert_eq!(wide.terminal.inner.digits.log_basis, 3);
        // Three balanced radix-8 digits reach -292..=219; Closed(204) expands to 408.
        wide.terminal.inner.digits.num_digits = 3;
        admit(&wide, 1).unwrap();
        assert!(matches!(
            admit(&wide, 2),
            Err(AkitaError::UnsupportedSchedule(m))
                if m == "terminal fold: its 3 inner digits of radix 2^3 leave witness cells up to \
                    408 unrepresented"
        ));
        let mut recursive = sample_level_params();
        recursive.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        recursive.own_group_mut().profile.inner.digits = GadgetDigits::new(3, 3);
        assert!(matches!(
            PROVER_CAPACITY.admit_witness_reader(
                0,
                WitnessCoeffBound::Closed(204),
                FoldSuccessor::Recursive(&recursive),
                2,
            ),
            Err(AkitaError::UnsupportedSchedule(m))
                if m == "recursive fold 0: its 3 inner digits of radix 2^3 leave witness cells up \
                    to 408 unrepresented"
        ));
        wide.terminal.inner.digits.num_digits = 4;
        admit(&wide, 2).unwrap();
    }

    #[test]
    fn tensor_projection_checks_expanded_store_and_exact_product_bounds() {
        use WitnessCoeffBound::{Closed, HalfOpen};
        let mut recursive = sample_level_params();
        assert_eq!(recursive.d_a(), 64);
        let positions = recursive.blocks().positions_per_block;
        one_inner_digit(&mut recursive.own_group_mut().profile.inner, positions);
        recursive.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
        one_inner_digit(&mut terminal.inner, terminal.blocks.positions_per_block);

        let check = |b, s, k| PROVER_CAPACITY.admit_witness_reader(0, b, s, k);
        let (rec, term) = (
            FoldSuccessor::Recursive(&recursive),
            FoldSuccessor::Terminal(&terminal),
        );
        // Closed(20_000) fits i16 before projection, but expands to Closed(40_000).
        check(Closed(20_000), term, 1).unwrap();
        assert!(matches!(
            check(Closed(20_000), rec, 2),
            Err(AkitaError::UnsupportedSchedule(m))
                if m.starts_with("recursive fold 0: a committed source cell can reach 40000 ")
        ));
        assert!(matches!(
            check(Closed(20_000), term, 2),
            Err(AkitaError::UnsupportedSchedule(m))
                if m.starts_with("terminal fold: a committed source cell can reach 40000 ")
        ));
        // Closed vs HalfOpen store boundaries under doubling into [-32_768, 32_768).
        for (bound, ok) in [
            (Closed(16_383), true),
            (Closed(16_384), false),
            (HalfOpen(16_384), true),
            (HalfOpen(16_385), false),
        ] {
            assert_eq!(check(bound, rec, 2).is_ok(), ok, "{bound:?}");
        }

        // Closed(100) fits packed before projection, then expands to Closed(200)
        // and enters the raw 16-bit exact product at one inner digit.
        const LIMIT: usize = 2_147_237_898;
        let matrix = terminal.inner.matrix;
        let key = matrix.sis_table_key().unwrap();
        let at_width = |width| {
            let mut t = terminal.clone();
            t.inner.digits = GadgetDigits::new(3, 1);
            t.inner.matrix = InnerCommitMatrixParams::new_unchecked(
                key.policy,
                key.table_digest,
                SisModulusProfileId::Q64Offset59,
                matrix.output_rank(),
                width,
                key.coeff_linf_bound,
                32,
            );
            t
        };
        let (at_limit, over) = (at_width(LIMIT), at_width(LIMIT + 1));
        check(Closed(100), FoldSuccessor::Terminal(&over), 1).unwrap();
        check(Closed(100), FoldSuccessor::Terminal(&at_limit), 2).unwrap();
        assert!(matches!(
            check(Closed(100), FoldSuccessor::Terminal(&over), 2),
            Err(AkitaError::UnsupportedSchedule(m))
                if m.starts_with(
                    "terminal fold: its inner commitment multiplies values up to 32768 exactly"
                )
        ));
    }

    #[test]
    fn a_wide_witness_reaches_no_reader_without_a_wide_kernel() {
        assert_eq!(
            PROVER_CAPACITY.packed_only_consumers,
            &[WitnessConsumer::DigitRange]
        );
        let (_, projected) = projected(1);
        let all_packed_only = ProverCapacity {
            packed_only_consumers: &[
                WitnessConsumer::DigitRange,
                WitnessConsumer::TensorPacking,
                WitnessConsumer::CoefficientPacking,
            ],
            ..PROVER_CAPACITY
        };
        let refused_by =
            |capacity: &ProverCapacity, schedule: &FoldSchedule, extension_degree| match schedule
                .validate_fold_response_capacity(extension_degree, capacity)
            {
                Err(AkitaError::UnsupportedSchedule(message)) => capacity
                    .packed_only_consumers
                    .iter()
                    .copied()
                    .find(|consumer| message.contains(&format!("{consumer:?} reads")))
                    .unwrap_or_else(|| panic!("{message}")),
                other => panic!("{other:?}"),
            };
        // The first projected fold's 204-bound witness is wide; its
        // successor's own group reads it.
        let mut packing = projected.clone();
        packing.own_group_mut().opening.opening_method =
            crate::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: 8,
            };
        let packing_schedule = schedule(sample_level_params(), vec![projected.clone(), packing]);
        admit(&packing_schedule, 1).unwrap();
        assert_eq!(
            refused_by(&all_packed_only, &packing_schedule, 1),
            WitnessConsumer::CoefficientPacking
        );
        let mut tensor = projected.clone();
        tensor.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
            extension_degree: 2,
        };
        let tensor_schedule = schedule(sample_level_params(), vec![projected.clone(), tensor]);
        admit(&tensor_schedule, 1).unwrap();
        assert_eq!(
            refused_by(&all_packed_only, &tensor_schedule, 1),
            WitnessConsumer::TensorPacking
        );
        // The terminal reads its producer through the projection over an
        // extension field.
        let last = schedule(sample_level_params(), vec![projected.clone()]);
        admit(&last, 1).unwrap();
        admit(&last, 2).unwrap();
        assert_eq!(
            refused_by(&all_packed_only, &last, 2),
            WitnessConsumer::TensorPacking
        );
        // A digit-range witness past the packed range reaches its Stage 1.
        let mut wide_digits = sample_level_params();
        wide_digits.own_group_mut().opening.log_basis_open = 9;
        assert_eq!(
            refused_by(
                &PROVER_CAPACITY,
                &schedule(sample_level_params(), vec![wide_digits]),
                1
            ),
            WitnessConsumer::DigitRange
        );
    }

    #[test]
    fn accepted_response_is_capped_by_the_acceptance_range() {
        let mut params = widest_shipped_root();
        params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
        assert!(own_worst_response(&params, None) > I32_CAPACITY);

        // Three balanced base-2^8 digits reach at most 128 * (1 + 2^8 + 2^16).
        let opening = &mut params.own_group_mut().opening;
        opening.log_basis_open = 8;
        opening.num_digits_fold = 3;
        let accepted = params.accepted_fold_response_abs(None).unwrap();
        assert_eq!(accepted, 128 * (1 + 256 + 65_536));

        params.witness_chunk.num_chunks = 8;
        assert_eq!(
            params.accepted_fold_response_abs(None).unwrap(),
            8 * accepted
        );

        params.own_group_mut().opening.num_digits_fold = 5;
        assert_eq!(
            params.accepted_fold_response_abs(None).unwrap(),
            own_worst_response(&params, None)
        );
    }

    #[test]
    fn terminal_beta_inf_folds_the_producer_witness_bound_over_the_live_blocks() {
        let producer = sample_level_params();
        let source = u128::from(producer.witness_coeff_abs(None).unwrap().abs());
        let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
        terminal.blocks.live_blocks = 6;
        terminal.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
        assert!(31 < terminal.d_a());
        let schedule = FoldSchedule {
            root_accumulated_setup_prefix_len: 0,
            root: FoldParams {
                params: producer,
                input_witness_len: 0,
                output_witness_len: 0,
            },
            recursive_folds: Vec::new(),
            terminal,
        };
        assert_eq!(
            schedule.terminal_response_beta_inf(1).unwrap(),
            6 * 31 * source
        );
        assert_eq!(
            schedule.terminal_response_beta_inf(2).unwrap(),
            6 * 31 * 2 * source
        );
        assert_eq!(
            schedule
                .terminal_coeff_width(TerminalResponsePolicyId::I32CellsSearchedRiceV1, 1)
                .unwrap(),
            TerminalCoeffWidth::I16
        );
    }
}
