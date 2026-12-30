//! Honest fold responses of a schedule, checked against the integer range a
//! prover backend accumulates and carries them in.

use akita_algebra::ntt::exact_product_fits_portably;
use akita_challenges::FoldChallengeDistribution;
use akita_error::{checked, AkitaError};

use super::{CommittedSourceEncoding, FoldPredecessor, FoldSchedule, FoldSuccessor};
use crate::layout::projected_l2::{
    projected_digit_abs, response_mean_coeff_sq, response_top_plane, FieldSegmentShiftForm,
    ResponsePlaneWeights,
};
use crate::signed_digit::balanced_digit_abs;
use crate::sis::{
    balanced_digit_representable_bounds, fold_witness_beta_inf, CommittedSourceClass,
    CommittedSourceContract, FoldChallengeNorms, FoldWitnessNorms,
    TERMINAL_RESPONSE_WIRE_LINF_LIMIT,
};
use crate::{
    balanced_signed_digit_abs_bound, is_i8_log_basis, CommittedGroupParams, GadgetDigits,
    GroupOpenPhaseParams, InnerCommitMatrixParams, InnerRoleParams, OpeningMethod,
    ProjectedCellBounds, ProjectedCells, RingRelationMode, SignedDigitKernel, SisModulusProfileId,
    TerminalCoeffWidth, TerminalFoldParams, TerminalResponsePolicyId, MAX_I16_LOG_BASIS,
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
    /// Whether the backend multiplies a matrix exactly by signed values of
    /// magnitude at most the product's bound.
    pub exact_product_fits: fn(ExactProduct) -> bool,
}

/// An exact product of a commitment matrix by a vector of signed values: the
/// matrix's modulus, ring dimension and input width, and the largest
/// magnitude of a value it multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactProduct {
    pub modulus: SisModulusProfileId,
    pub ring_dimension: usize,
    pub width: usize,
    pub rhs_abs_bound: u64,
}

impl ExactProduct {
    fn of_inner(matrix: &InnerCommitMatrixParams, rhs_abs_bound: u64) -> Self {
        Self {
            modulus: matrix.sis_modulus_profile(),
            ring_dimension: matrix.ring_dimension(),
            width: matrix.input_width(),
            rhs_abs_bound,
        }
    }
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

/// The bound `β` of the digits `[−β, β)` an 8-bit digit plane holds.
const I8_DIGIT_BOUND: u64 = 1 << 7;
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
    /// digit-range prover of its own, its inner-image digits on the `i8`
    /// kernel, its opening digits on the `i8` kernel or, on an unshifted
    /// projected-L2 level under a reduced-evaluation relation, on the `i16`
    /// kernel with D's exact product within capacity, its shifted opening and
    /// inner-image digits within the balanced range the backend's D and B
    /// kernels read, and the exact products of a recursive fold's preceding
    /// groups. Returns the bound of the witness the fold emits.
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
        for group in params.groups() {
            let outer_log_basis = group.log_basis_outer();
            if !is_i8_log_basis(outer_log_basis) {
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "{fold}: its inner-image digits of radix 2^{outer_log_basis} leave the \
                     prover backend's 8-bit digit planes"
                )));
            }
        }
        let open_log_basis = params
            .groups()
            .iter()
            .map(GroupOpenPhaseParams::log_basis_open)
            .fold(params.open().digits.log_basis, u32::max);
        match SignedDigitKernel::for_log_basis(open_log_basis) {
            Some(SignedDigitKernel::I8) => {}
            Some(SignedDigitKernel::I16) => self.admit_i16_opening_digits(&fold, params)?,
            None => {
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "{fold}: its opening digits of radix 2^{open_log_basis} leave the prover \
                     backend's 16-bit digit planes"
                )))
            }
        }
        // The backend's digit kernels read a shifted segment in 8-bit planes
        // at the bound its shift keeps every digit within.
        for (cells, segment, digits) in [
            (ProjectedCells::Opening, "opening", params.open().digits),
            (
                ProjectedCells::InnerImage,
                "inner-image",
                params.outer().digits,
            ),
        ] {
            let fits_i8_planes = match params.shifted_digit_bound(cells) {
                Ok(bound) => bound.is_none_or(|bound| bound <= I8_DIGIT_BOUND),
                Err(AkitaError::InvalidSetup(_)) => false,
                Err(error) => return Err(error),
            };
            if !fits_i8_planes {
                let GadgetDigits {
                    log_basis,
                    num_digits,
                } = digits;
                return Err(AkitaError::UnsupportedSchedule(format!(
                    "{fold}: its shifted {segment} digits, {num_digits} of radix \
                     2^{log_basis}, can leave the 8-bit digit planes of the prover \
                     backend's digit kernels"
                )));
            }
        }
        if level > 0 {
            for group in params.preceding_group_iter() {
                self.exact_commit(&fold, &group.profile.inner, None)?;
            }
        }
        Ok(witness)
    }

    /// The opening digits `ê` of a fold whose radix selects the `i16` kernel,
    /// which the backend decomposes and multiplies by D exactly
    /// ([`ExactProduct`]) only on a projected-L2 level, whose norm check
    /// bounds them in place of the digit-range prover's 8-bit planes; under a
    /// reduced-evaluation relation, as the quotient lift reads D's cyclic
    /// product and decomposes its quotient at the same radix on 8-bit
    /// kernels; unshifted, as the field-segment shift scans 8-bit digits; and
    /// without preceding groups, whose D inputs the backend concatenates in
    /// 8-bit planes.
    fn admit_i16_opening_digits(
        &self,
        fold: &str,
        params: &CommittedGroupParams,
    ) -> Result<(), AkitaError> {
        let GadgetDigits {
            log_basis,
            num_digits,
        } = params.open().digits;
        let refuse = |reason: &str| {
            Err(AkitaError::UnsupportedSchedule(format!(
                "{fold}: its {num_digits} opening digits of radix 2^{log_basis} leave the prover \
                 backend's 8-bit digit planes {reason}"
            )))
        };
        let Some(stored) = &params.projected_l2 else {
            return refuse("on a digit-range level");
        };
        if params.ring_relation_mode != RingRelationMode::ReducedEvaluation {
            return refuse("under a quotient-lift relation");
        }
        if stored.shifts.opening {
            return refuse("shifted");
        }
        if params.has_preceding_groups() {
            return refuse("beside preceding groups");
        }
        let open = params.open().matrix;
        let product = ExactProduct {
            modulus: open.sis_modulus_profile(),
            ring_dimension: open.ring_dimension(),
            width: open.input_width(),
            rhs_abs_bound: balanced_signed_digit_abs_bound(log_basis).ok_or_else(overflow)?,
        };
        if !(self.exact_product_fits)(product) {
            return refuse(&format!(
                "past the exact-product capacity of D at width {} and ring dimension {}",
                product.width, product.ring_dimension
            ));
        }
        Ok(())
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

    /// The admission of the terminal fold's response, one block of which
    /// must stay within the response carrier at the producer's witness
    /// bound `witness_abs` ([`FoldSchedule::validate_fold_response_capacity`]).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] over the carrier, and
    /// [`AkitaError::InvalidSetup`] when the bound overflows.
    pub fn admit_terminal_response(
        &self,
        terminal: &TerminalFoldParams,
        extension_degree: usize,
        witness_abs: u64,
    ) -> Result<(), AkitaError> {
        let block = response_abs(
            1,
            1,
            &terminal.fold_challenge_config,
            terminal.d_a(),
            terminal.committed_source_abs(extension_degree, witness_abs)?,
        )?;
        if block > self.response_abs {
            return Err(self.over_carrier("terminal fold", BLOCK, block));
        }
        Ok(())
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
            Some(abs) if !(self.exact_product_fits)(ExactProduct::of_inner(&inner.matrix, abs)) => {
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
fn portable_exact_product_fits(product: ExactProduct) -> bool {
    exact_product_fits_portably(
        &product.modulus.protocol_crt_capacity(),
        product.width,
        product.ring_dimension,
        product.modulus.modulus(),
        product.rhs_abs_bound,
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
/// ([`ResponsePlaneWeights::top_digit_reach`]), which is `response` itself at
/// `δ = 1`.
fn top_fold_digit_abs(digits: GadgetDigits, response: u128) -> Result<u128, AkitaError> {
    let (below, above) = ResponsePlaneWeights::of(digits)
        .and_then(|weights| weights.top_digit_reach(response, response))
        .ok_or_else(overflow)?;
    Ok(below.max(above))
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

/// The witness a fold's own group commits, at the bound its honest
/// predecessor leaves on it ([`CommittedGroupParams::honest_source_energy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HonestSource {
    /// The root's own group, which commits a source of this contract in
    /// balanced digits of its inner basis.
    Root(CommittedSourceContract),
    /// A witness every coefficient of which lies within this bound, the
    /// [`FoldSchedule::witness_coeff_abs`] of a predecessor without the
    /// projected L2 norm check.
    Coefficients(u64),
    /// The witness of a projected-L2 predecessor of honest energy `E_h`
    /// ([`ProjectedWitnessEnergies::honest`](crate::ProjectedWitnessEnergies::honest)).
    ProjectedL2 {
        /// The predecessor's `E_h`.
        honest_witness_energy: u128,
    },
}

/// Balanced digit bound of `group`'s inner basis.
fn inner_digit_abs(group: &GroupOpenPhaseParams) -> Result<u64, AkitaError> {
    balanced_signed_digit_abs_bound(group.profile.inner.digits.log_basis).ok_or_else(|| {
        AkitaError::InvalidSetup("inner log basis has no signed-digit kernel".into())
    })
}

/// Energy bound of the committed source a fold reads, given the energy
/// bound of the witness its predecessor emitted.
///
/// The tensor subfield projection writes a pair of witness coefficients
/// `(a, b)` as `a + b` and `b − a`, whose squares sum to `2a² + 2b²` (see
/// `akita_types::pack_tensor_base_lift_i8_digits`).
fn committed_source_energy(
    encoding: CommittedSourceEncoding,
    witness_energy: u128,
) -> Option<u128> {
    match encoding {
        CommittedSourceEncoding::CanonicalCoefficientTable => Some(witness_energy),
        CommittedSourceEncoding::TensorSubfieldProjection { .. } => witness_energy.checked_mul(2),
    }
}

impl TerminalFoldParams {
    /// Coefficient bound of the source the terminal fold commits from a
    /// witness of bound `witness_abs`, under the encoding `extension_degree`
    /// selects ([`WitnessCoeffBound::committed_source`]).
    fn committed_source_abs(
        &self,
        extension_degree: usize,
        witness_abs: u64,
    ) -> Result<u64, AkitaError> {
        WitnessCoeffBound::Closed(witness_abs)
            .committed_source(
                FoldSuccessor::Terminal(self).committed_source_encoding(extension_degree),
            )
            .map(WitnessCoeffBound::abs)
    }

    /// `β_∞` of the terminal fold: the largest absolute coefficient of an
    /// honest terminal response, by the envelope `sis::fold_witness_beta_inf`
    /// over the terminal's live blocks at the coefficient bound of the source
    /// it commits, the producer's witness bound `witness_abs` doubled under
    /// the tensor subfield projection that `extension_degree` selects.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the terminal has no live
    /// block or the bound overflows.
    pub fn response_beta_inf(
        &self,
        extension_degree: usize,
        witness_abs: u64,
    ) -> Result<u128, AkitaError> {
        response_abs(
            self.blocks.live_blocks,
            1,
            &self.fold_challenge_config,
            self.d_a(),
            self.committed_source_abs(extension_degree, witness_abs)?,
        )
    }

    /// Extension seam: projected L2 norm check (#538). The cell width
    /// `policy` fixes for this terminal reading `source`, a witness of bound
    /// `witness_abs`: `I16` on a Linf route, and
    /// [`TerminalResponsePolicyId::l2_route_coeff_width`] at
    /// [`Self::response_beta_inf`] on an L2 route.
    ///
    /// A terminal reading a projected-L2 witness accepts every response
    /// within its cap, whose coefficients reach `X_term = min(⌊√cap⌋, β_∞)`,
    /// and its attempt loss ([`Self::attempt_loss`]) counts no decoding
    /// failure, so its width must hold `X_term`: under a policy that fixes
    /// `I16`, a larger `X_term` is refused.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] when the policy's cells
    /// cannot hold `X_term`: past [`crate::TERMINAL_I32_CELL_LIMIT`] under
    /// `I32CellsSearchedRiceV1`, and, for a terminal reading a projected-L2
    /// witness, past [`TERMINAL_RESPONSE_WIRE_LINF_LIMIT`] under a policy that
    /// fixes `I16`. Returns the other errors of
    /// [`TerminalResponsePolicyId::l2_route_coeff_width`] and
    /// [`Self::response_beta_inf`].
    pub fn coeff_width(
        &self,
        policy: TerminalResponsePolicyId,
        source: crate::TerminalSource,
        extension_degree: usize,
        witness_abs: u64,
    ) -> Result<TerminalCoeffWidth, AkitaError> {
        let Some(cap) = self.response_l2_sq_cap() else {
            return Ok(TerminalCoeffWidth::I16);
        };
        let beta_inf = || self.response_beta_inf(extension_degree, witness_abs);
        let width = policy.l2_route_coeff_width(cap, beta_inf)?;
        if source == crate::TerminalSource::ProjectedL2
            && width == TerminalCoeffWidth::I16
            && cap.isqrt().min(beta_inf()?) > TERMINAL_RESPONSE_WIRE_LINF_LIMIT
        {
            return Err(AkitaError::UnsupportedSchedule(
                "a terminal reading a projected-L2 witness whose responses leave its i16 cells"
                    .into(),
            ));
        }
        Ok(width)
    }

    /// Extension seam: projected L2 norm check (#538). `cap_term`, the
    /// response cap of a terminal reading the witness of a projected-L2 fold
    /// whose witness energy is `witness_energy`
    /// ([`ProjectedWitnessEnergies::witness`](crate::ProjectedWitnessEnergies::witness)): the fold
    /// attempt's [`crate::projected_acceptance_cap`] at the squared norm of
    /// the terminal's challenges and the energy `E_s` of the source it
    /// commits, `E_w` doubled under the tensor subfield projection that
    /// `extension_degree` selects.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the cap overflows `u128`.
    pub fn projected_acceptance_cap(
        &self,
        extension_degree: usize,
        witness_energy: u128,
    ) -> Result<u128, AkitaError> {
        committed_source_energy(
            FoldSuccessor::Terminal(self).committed_source_encoding(extension_degree),
            witness_energy,
        )
        .and_then(|source_energy| {
            crate::projected_acceptance_cap(
                self.fold_challenge_config.challenge_l2_sq_max(),
                source_energy,
            )
        })
        .ok_or_else(|| AkitaError::InvalidSetup("terminal acceptance cap overflows".into()))
    }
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
    /// inner-image digits a balanced digit of their bases, one more under a
    /// top-carry shift, which moves their top digit by at most one. The top
    /// fold digit of `z = M·top + low`, with `M = B^{δ−1}` and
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
        let modulus = self.inner().matrix.sis_modulus_profile().modulus();
        let segment_abs = |digits: GadgetDigits, shifted: bool| {
            if shifted {
                FieldSegmentShiftForm::of(digits, modulus).digit_abs(digits.log_basis)
            } else {
                projected_digit_abs(digits.log_basis)
            }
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
                ProjectedCells::Opening => segment_abs(self.open().digits, stored.shifts.opening)?,
                ProjectedCells::InnerImage => {
                    segment_abs(self.outer().digits, stored.shifts.inner_image)?
                }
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
    /// group commits, for every honest source. From `source`:
    ///
    /// - [`HonestSource::Root`] of a unit one-hot contract: the source's
    ///   nonzero cells ([`CommittedSourceContract::source_norms`]). The
    ///   commit path refuses a source that is not one-hot under that
    ///   contract, so the honest source is one-hot.
    /// - [`HonestSource::Root`] of a balanced signed-digit contract and
    ///   [`HonestSource::Coefficients`]: each live block of each polynomial
    ///   holds `A`'s input width of ring elements, every coefficient within
    ///   the source bound.
    /// - [`HonestSource::ProjectedL2`]: the predecessor's honest witness
    ///   energy `E_h`, doubled under the tensor subfield projection.
    ///
    /// A projected-L2 level's acceptance cap is at least `⌈t·κ₂²·E_s⌉`, and a
    /// digit-range fold reading a projected-L2 witness sizes its response
    /// floor from it (`specs/projected-l2-norm-check.md`, Completeness). The
    /// audit refuses a projected-L2 level whose cap is below it; no
    /// soundness check reads it, because the cap bounds only completeness.
    /// `None` when the energy overflows `u128`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the source bound is not
    /// representable, and the errors of
    /// [`CommittedSourceContract::source_norms`].
    pub fn honest_source_energy(&self, source: HonestSource) -> Result<Option<u128>, AkitaError> {
        let own = self.own_group();
        let predecessor_coeff_abs = match source {
            HonestSource::Root(contract) => match contract.class() {
                CommittedSourceClass::UnitOneHot { .. } => {
                    let digits = own.profile.inner.digits;
                    let logical_len = checked::pow2(own.profile.group.num_vars())
                        .and_then(|len| len.checked_mul(own.profile.group.num_polynomials()))
                        .ok_or_else(|| AkitaError::InvalidSetup("source length overflow".into()))?;
                    return contract
                        .source_norms(
                            digits.log_basis,
                            digits.num_digits,
                            own.profile.inner.matrix.ring_dimension(),
                            logical_len,
                        )
                        .map(|norms| Some(norms.l2_sq));
                }
                CommittedSourceClass::BalancedSignedDigit => None,
            },
            HonestSource::Coefficients(abs) => Some(abs),
            HonestSource::ProjectedL2 {
                honest_witness_energy,
            } => {
                return Ok(committed_source_energy(
                    self.source_encoding,
                    honest_witness_energy,
                ))
            }
        };
        let abs = u128::from(self.own_source_abs(predecessor_coeff_abs)?);
        Ok([
            own.num_live_blocks() as u128,
            own.profile.group.num_polynomials() as u128,
            own.profile.inner.matrix.input_width() as u128,
            own.profile.inner.matrix.ring_dimension() as u128,
            abs,
            abs,
        ]
        .into_iter()
        .try_fold(1u128, u128::checked_mul))
    }

    /// Extension seam: projected L2 norm check (#538). Whether this fold's
    /// fold digits can carry its response to the witness of a projected-L2
    /// fold of honest energy `honest_witness_energy`
    /// ([`ProjectedWitnessEnergies::honest`](crate::ProjectedWitnessEnergies::honest)):
    /// the positive reach `R` of its own group's fold digits must satisfy
    /// `R² ≥ ⌈κ₂²·E_s/n⌉`, with
    /// `κ₂²` the squared norm of its challenges, `E_s` the energy of the
    /// source it commits ([`Self::honest_source_energy`] of
    /// [`HonestSource::ProjectedL2`]) and `n` its response coefficients over
    /// every chunk.
    ///
    /// This is a floor, not a completeness bound: a range below it misses
    /// the root-mean-square response coefficient of an honest witness at
    /// `E_h`. Above it, completeness rests on the planner's response model,
    /// as for every digit-range fold. The trusted-catalog audit refuses a
    /// schedule below the floor, and the planner's suffix search drops such a
    /// candidate. A projected-L2 fold has no digit range: its acceptance cap
    /// prices its own sources, so it carries any response it reads.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the source energy or the
    /// floor overflows `u128`.
    pub fn carries_projected_source_response(
        &self,
        honest_witness_energy: u128,
    ) -> Result<bool, AkitaError> {
        let Some((_, reach)) = self.fold_acceptance(self.own_group()).digit_range else {
            return Ok(true);
        };
        let source_energy = self
            .honest_source_energy(HonestSource::ProjectedL2 {
                honest_witness_energy,
            })?
            .ok_or_else(|| AkitaError::InvalidSetup("fold source energy overflows u128".into()))?;
        let coefficients = self
            .num_fold_coeffs()
            .checked_mul(self.witness_chunk.num_chunks as u128)
            .ok_or_else(|| AkitaError::InvalidSetup("fold response width overflows".into()))?;
        let floor = response_mean_coeff_sq(
            self.fold_challenge_config().challenge_l2_sq_max(),
            source_energy,
            coefficients,
        )
        .ok_or_else(|| AkitaError::InvalidSetup("fold response floor overflows u128".into()))?;
        Ok(reach
            .checked_mul(reach)
            .is_none_or(|reach_sq| reach_sq >= floor))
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
    /// bound ([`ProjectedCellBounds::response_digit`]), of its parts' `X_j`
    /// and of its other cells, balanced digits of
    /// [`Self::witness_log_basis`].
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
        let cell = cells
            .parts
            .iter()
            .copied()
            .fold(cells.response_digit, u128::max);
        balanced_digit_abs(log_basis)
            .and_then(|digit| u64::try_from(digit.max(cell)).ok())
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

    /// `β_∞` of the terminal fold ([`TerminalFoldParams::response_beta_inf`])
    /// at its producer's [`Self::witness_coeff_abs`].
    ///
    /// `extension_degree` selects the source encoding of the terminal fold,
    /// which the schedule does not store.
    ///
    /// # Errors
    ///
    /// The errors of [`TerminalFoldParams::response_beta_inf`] and
    /// [`Self::witness_coeff_abs`].
    pub fn terminal_response_beta_inf(&self, extension_degree: usize) -> Result<u128, AkitaError> {
        self.terminal.response_beta_inf(
            extension_degree,
            self.witness_coeff_abs(self.recursive_folds.len())?.abs(),
        )
    }

    /// Extension seam: projected L2 norm check (#538). The terminal cell
    /// width `policy` fixes for this schedule
    /// ([`TerminalFoldParams::coeff_width`]).
    ///
    /// # Errors
    ///
    /// The errors of [`TerminalFoldParams::coeff_width`] and
    /// [`Self::witness_coeff_abs`].
    pub fn terminal_coeff_width(
        &self,
        policy: TerminalResponsePolicyId,
        extension_degree: usize,
    ) -> Result<TerminalCoeffWidth, AkitaError> {
        self.terminal.coeff_width(
            policy,
            self.terminal_source(),
            extension_degree,
            self.witness_coeff_abs(self.recursive_folds.len())?.abs(),
        )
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
    /// Every fold's inner-image digits take the `i8` kernel
    /// ([`is_i8_log_basis`]): the CPU backend decomposes them into 8-bit
    /// planes. Its opening digits take the `i8` kernel too, except on the
    /// projected-L2 levels [`ProverCapacity::admit_fold`] admits on the `i16`
    /// kernel, whose D product at their balanced digit bound is checked
    /// against [`ProverCapacity::exact_product_fits`]. An inner commitment of
    /// more than one digit represents every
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
        capacity.admit_terminal_response(
            &self.terminal,
            extension_degree,
            self.witness_coeff_abs(self.recursive_folds.len())?.abs(),
        )
    }
}

#[cfg(test)]
mod tests;
