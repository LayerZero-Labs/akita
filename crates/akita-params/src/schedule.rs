//! Runtime schedule shapes shared by configs, prover, verifier, and planner.

use crate::{
    CommittedGroupParams, InnerCommitSecurityRoute, OpeningMethod, RelationAddressGeometry,
    SetupContributionMode, TerminalResponseShape,
};
use akita_error::AkitaError;

mod descriptor;
mod fold_response;
pub use fold_response::{
    ExactProduct, HonestSource, ProverCapacity, WitnessCoeffBound, WitnessConsumer, PROVER_CAPACITY,
};
mod native_root;
mod pool_exhaustion;
mod profiles;
pub use pool_exhaustion::AttemptMargin;
mod sis_occurrences;
mod sizing;

pub use profiles::{
    CommittedGroupBatchProfile, CommittedSourceEncoding, GroupCommitPhaseParams,
    PrecommittedGroupProfiles, ScheduleLookupKey, ScheduleLookupOrderKey,
};
pub use sis_occurrences::{ScheduleSisOccurrence, ScheduleSisRole, ScheduleSmallModulusOccurrence};
pub use sizing::{detect_field_modulus, r_decomp_levels};

/// Refuse recursive fold `index` when any group it consumes or commits has a
/// small-modulus inner matrix.
///
/// Only a group of the root fold, final or precommitted, may commit modulo a
/// small prime. Below the root every inner matrix is over the field, and the
/// terminal fold is refused separately.
fn refuse_small_modulus_below_root(
    index: usize,
    step: &CommittedGroupParams,
) -> Result<(), AkitaError> {
    if step.groups().iter().any(|group| {
        group
            .profile
            .inner
            .matrix
            .commit_modulus()
            .small_prime()
            .is_some()
    }) {
        return Err(AkitaError::InvalidSetup(format!(
            "recursive fold {index} cannot use a small-modulus inner matrix"
        )));
    }
    Ok(())
}

/// Refuse a first recursive fold that consumes a setup prefix when a group of
/// the root fold has a small-modulus inner matrix.
///
/// A fold that consumes a setup prefix defers the setup contribution of its
/// predecessor to that prefix. The rows of a small-modulus group are
/// evaluated only by a direct scan of the setup, so the verifier refuses
/// every proof of such a schedule; the schedule is refused here as well.
fn refuse_setup_prefix_below_small_modulus_root(
    root: &CommittedGroupParams,
    first_fold: &CommittedGroupParams,
) -> Result<(), AkitaError> {
    if first_fold.setup_prefix().is_none() {
        return Ok(());
    }
    if root.groups().iter().any(|group| {
        group
            .profile
            .inner
            .matrix
            .commit_modulus()
            .small_prime()
            .is_some()
    }) {
        return Err(AkitaError::InvalidSetup(
            "recursive fold 0 cannot consume a setup prefix below a small-modulus root".into(),
        ));
    }
    Ok(())
}

/// Whether the mandatory two-fold prefix or chunking requires packing.
pub const fn fold_requires_coefficient_packing(num_chunks: usize, absolute_level: usize) -> bool {
    absolute_level < 2 || num_chunks > 1
}

/// Transcript binding used for one fold's outgoing witness state.
///
/// This is schedule-owned because the same intermediate proof body may either
/// recurse through an outer commitment or hand its witness to the final
/// suffix fold as a public inner `t` state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NextWitnessBindingPolicy {
    /// Bind the terminal compressed commitment payload and recurse.
    OuterPayload,
    /// Bind canonical inner-state `t` bytes for the following suffix-terminal
    /// fold. No outer `u` is present on this edge.
    TerminalInnerState,
}

/// Parameters for one fold level: the root fold or one recursive fold.
///
/// Replaces `RootFoldParams` and `RecursiveFoldParams`. Their nested
/// `RootFinalGroupParams`, `RootPrecommittedGroupParams`, `WitnessPartition`,
/// and `ScheduledSetupPrefix` types split one level across several owners.
/// The overlap was kept honest by equality audits. Each audit compared a
/// field with a copy of itself:
///
/// - both fold types stored `open_commit_matrix` beside the same matrix in
///   `params`;
/// - `sparse_challenge_config` on both duplicated `params.fold_challenge_config`;
/// - root precommitted entries duplicated the groups already held by `params`;
/// - `RecursiveFoldParams::incoming_setup_prefix` duplicated the setup-prefix
///   group already held by `params`;
/// - `RootFinalGroupParams` was a one-field wrapper.
///
/// Root and recursive folds share this type because after the merge they hold
/// identical fields. What separates them stays a validated constraint, as it
/// already was: `FoldSchedule` names the three positions, so no role is inferred
/// from an array index.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoldParams {
    /// This fold's own parameters, including its final/new group, its
    /// precommitted groups, the shared D matrix, and any incoming setup prefix.
    pub params: CommittedGroupParams,
    /// Witness field length entering this fold.
    pub input_witness_len: usize,
    /// Witness field length leaving this fold.
    pub output_witness_len: usize,
}

impl FoldParams {
    /// The incoming setup prefix, when this fold consumes one.
    #[inline]
    #[must_use]
    pub fn incoming_setup_prefix(&self) -> Option<&crate::GroupOpenPhaseParams> {
        self.params.setup_prefix()
    }

    /// Setup-contribution mode of the fold that produces this witness.
    ///
    /// Presence of the consumer-owned prefix is the sole authority; there is no
    /// separately stored mode that could disagree with adjacency.
    #[must_use]
    pub fn predecessor_setup_contribution_mode(&self) -> SetupContributionMode {
        if self.params.setup_prefix().is_some() {
            SetupContributionMode::Recursive
        } else {
            SetupContributionMode::Direct
        }
    }
}

/// Exact terminal committed-witness parameters.
///
/// The terminal relation binds the source decomposition through the inner
/// commitment matrix. It also retains the terminal fold basis and digit count
/// needed to audit a calibrated L2 route. It has no outer/open commitment
/// matrix and no outer/open response decomposition.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TerminalFoldParams {
    /// Exact `(N, M, B)` block split of the terminal source.
    pub blocks: crate::BlockGeometry,
    /// A/source role: gadget decomposition and audited matrix identity.
    pub inner: crate::InnerRoleParams,
    /// Response basis and depth this terminal fold was planned against.
    pub fold: crate::GadgetDigits,
    /// Fold-challenge family for the terminal response.
    /// Extension seam: challenge selection for binary source groups
    /// tracked by <https://github.com/LayerZero-Labs/akita/issues/285>.
    pub fold_challenge_config: akita_challenges::FoldChallengeDistribution,
    /// Shape of the clear terminal response payload.
    pub response_shape: TerminalResponseShape,
    /// Witness field length entering the terminal fold.
    pub input_witness_len: usize,
}

/// Minimum fraction of the unconstrained terminal-response target that a
/// fixed inner matrix must admit. This is a planner completeness heuristic,
/// not a security assumption: security always uses the matrix's exact
/// SIS-certified capacity.
pub const TERMINAL_RESPONSE_MIN_TARGET_RETAIN_NUM: u128 = 1;
pub const TERMINAL_RESPONSE_MIN_TARGET_RETAIN_DEN: u128 = 2;

/// Split `segment` into `sent` field elements and an omitted last block of
/// exactly `block` field elements.
fn split_last_block<'a, T>(
    name: &str,
    segment: &'a [T],
    sent: usize,
    block: usize,
) -> Result<(&'a [T], &'a [T]), AkitaError> {
    segment
        .split_at_checked(sent)
        .filter(|(_, last)| last.len() == block)
        .ok_or_else(|| {
            AkitaError::Internal(format!(
                "terminal {name} segment has {} field elements, expected a {sent}-element \
                 prefix and a {block}-element last block",
                segment.len()
            ))
        })
}

impl TerminalFoldParams {
    /// Project a fold's params into terminal parameters.
    ///
    /// `response_shape` and `input_witness_len` are placeholders: the response
    /// shape is derived from the admission cap this projection computes, so it
    /// cannot be known here. Callers assemble it and assign both, mirroring the
    /// existing `params_only` then `with_decomp` idiom on `CommittedGroupParams`.
    pub fn from_expanded_group(params: CommittedGroupParams) -> Self {
        Self {
            fold_challenge_config: params.fold_challenge_config(),
            response_shape: TerminalResponseShape {
                layout: crate::TailSegmentLayout {
                    ring_dimension: params.d_a(),
                    groups: Vec::new(),
                    logical_num_elems: 0,
                },
            },
            input_witness_len: 0,
            blocks: params.blocks(),
            inner: crate::RoleParams::new(
                crate::GadgetDigits::new(
                    params.inner().digits.log_basis,
                    params.inner().digits.num_digits,
                ),
                params.inner().matrix,
            ),
            fold: crate::GadgetDigits::new(
                params.open().digits.log_basis,
                params.num_digits_fold(),
            ),
        }
    }

    /// Project an ordinary scalar group into terminal parameters and the
    /// response cap its fixed inner matrix certifies, or `None` when that
    /// matrix cannot admit the directly checked response: a route other
    /// than coefficient L-infinity over the field, or a certified cap below
    /// the [`TERMINAL_RESPONSE_MIN_TARGET_RETAIN_NUM`] fraction of the
    /// unconstrained target.
    pub fn try_from_expanded_group(
        params: CommittedGroupParams,
    ) -> Result<Option<(Self, u128)>, AkitaError> {
        if !matches!(
            params.inner().matrix.security_route(),
            crate::sis::InnerCommitSecurityRoute::Linf(_)
        ) {
            return Ok(None);
        }
        let sparse = params.fold_challenge_config();
        let num_fold_coeffs = usize::try_from(params.num_fold_coeffs()).map_err(|_| {
            AkitaError::InvalidSetup("terminal fold coefficient count exceeds usize".into())
        })?;
        let cap_config =
            crate::sis::FoldWitnessLinfCapConfig::for_fold_coeffs(&sparse, num_fold_coeffs)?;
        let challenge = crate::sis::FoldChallengeNorms::new(&sparse);
        let witness =
            crate::sis::FoldWitnessNorms::bounded(params.inner().digits.log_basis, params.d_a())?;
        let (unconstrained_target, _) = crate::sis::fold_witness_linf_cap(
            params.blocks().live_blocks,
            1,
            challenge,
            witness,
            &cap_config,
        )?;
        let terminal = Self::from_expanded_group(params);
        let admission_cap = terminal.certified_response_linf_cap()?;
        let minimum_usable_cap = unconstrained_target
            .checked_mul(TERMINAL_RESPONSE_MIN_TARGET_RETAIN_NUM)
            .ok_or_else(|| AkitaError::InvalidSetup("terminal target ratio overflow".into()))?
            .div_ceil(TERMINAL_RESPONSE_MIN_TARGET_RETAIN_DEN);
        if admission_cap < minimum_usable_cap {
            return Ok(None);
        }
        Ok(Some((terminal, admission_cap)))
    }

    #[inline]
    pub fn d_a(&self) -> usize {
        self.inner.matrix.ring_dimension()
    }

    /// The rule this terminal draws its fold challenges under when it reads
    /// `source`. A terminal reading digits keeps the selective-L2 rule. A
    /// terminal reading a projected-L2 witness draws under its stored filter
    /// choice ([`crate::TailSegmentLayout::challenge_filter`]): its A route is
    /// L2 at the fold attempt's acceptance cap
    /// ([`Self::projected_acceptance_cap`]), and the mean identity holds for
    /// an unfiltered draw and for a certified draw, which is symmetrized
    /// ([`Self::fold_challenge_family`]).
    #[must_use]
    pub fn fold_challenge_rule(&self, source: crate::TerminalSource) -> crate::FoldChallengeRule {
        match source {
            crate::TerminalSource::DigitRange => crate::FoldChallengeRule::SelectiveL2,
            crate::TerminalSource::ProjectedL2 => {
                crate::FoldChallengeRule::ProjectedL2(self.response_shape.layout.challenge_filter())
            }
        }
    }

    /// Fold-challenge family of the terminal response under `rule`, the
    /// schedule's [`FoldSchedule::terminal_fold_challenge_rule`].
    ///
    /// Under the selective-L2 rule a calibrated L2 route draws under its
    /// operator-norm rejection and an L-infinity route draws the unfiltered
    /// family. A terminal reading a projected-L2 witness draws the
    /// production family of its ring dimension unfiltered, or, under a
    /// certified choice, the family whose certificate row at that dimension
    /// filters it, symmetrized by signed automorphisms
    /// (`FoldChallengeSymmetry::SignedAutomorphism`) for the response mean.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for an L2 route without a
    /// selective-L2 certificate under the selective-L2 rule, or for a draw
    /// that is not the shell its filter choice selects
    /// ([`crate::ChallengeFilter::check_draw`]), and
    /// [`AkitaError::UnsupportedSchedule`] for a certified draw without the
    /// `projected-l2` feature.
    pub fn fold_challenge_family(
        &self,
        rule: crate::FoldChallengeRule,
    ) -> Result<akita_challenges::FoldChallengeFamily, AkitaError> {
        match rule {
            crate::FoldChallengeRule::SelectiveL2 => akita_challenges::FoldChallengeFamily::new(
                akita_challenges::FoldChallengeDrawDomain::EvaluationTrace,
                self.d_a(),
                self.fold_challenge_config,
                match self.response_l2_sq_cap() {
                    Some(_) => Some(
                        self.fold_challenge_config
                            .operator_norm_rejection(self.d_a())
                            .ok_or_else(|| {
                                AkitaError::InvalidSetup(
                                    "unsupported terminal L2 challenge policy".into(),
                                )
                            })?,
                    ),
                    None => None,
                },
            ),
            crate::FoldChallengeRule::ProjectedL2(filter) => {
                filter.check_draw(&self.fold_challenge_config, self.d_a())?;
                filter.evaluation_trace_family(self.fold_challenge_config, self.d_a())
            }
        }
    }

    #[inline]
    pub fn inner_width(&self) -> usize {
        self.inner.matrix.input_width()
    }

    /// Split a complete terminal `e` segment into its scheduled wire prefix and
    /// the omitted last block, which must be exactly one ring.
    pub fn split_last_e_block<'a, T>(&self, e: &'a [T]) -> Result<(&'a [T], &'a [T]), AkitaError> {
        let sent = self.terminal_group()?.e_field_elems;
        split_last_block("e", e, sent, self.d_a())
    }

    /// Split a complete terminal `t` state into its scheduled wire prefix and
    /// the omitted last block, which must be exactly `n_A` rings.
    pub fn split_last_t_block<'a, T>(&self, t: &'a [T]) -> Result<(&'a [T], &'a [T]), AkitaError> {
        let sent = self.terminal_group()?.t_field_elems;
        let block = self
            .d_a()
            .checked_mul(self.inner.matrix.output_rank())
            .ok_or_else(|| AkitaError::Internal("terminal t block length overflows".into()))?;
        split_last_block("t", t, sent, block)
    }

    fn terminal_group(&self) -> Result<&crate::TailSegmentGroupLayout, AkitaError> {
        match self.response_shape.layout.groups.as_slice() {
            [group] => Ok(group),
            _ => Err(AkitaError::Internal(
                "terminal response shape does not have exactly one group".into(),
            )),
        }
    }

    /// Logical opening-point width for the witness entering the terminal fold.
    pub fn recursive_opening_num_vars(&self) -> Result<usize, AkitaError> {
        crate::layout::params::recursive_opening_num_vars_for_geometry(
            self.d_a(),
            self.blocks.positions_per_block,
            self.blocks.live_blocks,
        )
    }

    /// Largest raw response admitted by a terminal Linf route's selected
    /// inner-matrix SIS bucket and signed coefficient representation.
    ///
    /// The matrix rank can incidentally support a larger collision bucket. The
    /// terminal wire does not consume that slack because doing so would change
    /// its admission and encoding bounds when an unrelated rank frontier moves.
    /// Takes no challenge family. Every production caller passed this terminal's
    /// own `fold_challenge_config` -- the prover and verifier suffixes both bind
    /// `params = &scheduled` and then passed `&scheduled.fold_challenge_config`,
    /// and `try_from_expanded_group` derives both the cap and the stored config
    /// from one `CommittedGroupParams`. Nothing forced the argument to agree with
    /// the receiver, so a caller could only ever pass the same value or silently
    /// move the admission cap that gates acceptance. Reading the field removes
    /// that gap by construction.
    pub fn certified_response_linf_cap(&self) -> Result<u128, AkitaError> {
        if matches!(
            self.inner.matrix.security_route(),
            crate::sis::InnerCommitSecurityRoute::L2 { .. }
        ) {
            return Err(AkitaError::InvalidSetup(
                "terminal L2 route has no independent Linf cap".into(),
            ));
        }
        crate::sis::certified_terminal_response_linf_cap(
            &self.inner.matrix,
            &self.fold_challenge_config,
        )
    }

    /// Validate that the wire carries exactly the norm cap required by the
    /// selected terminal security route.
    pub fn validate_terminal_linf_cap(
        &self,
        scheduled_cap: Option<u128>,
    ) -> Result<(), AkitaError> {
        match self.inner.matrix.security_route() {
            crate::sis::InnerCommitSecurityRoute::Linf(_) => {
                let cap = scheduled_cap.ok_or_else(|| {
                    AkitaError::InvalidSetup("terminal Linf route is missing its cap".into())
                })?;
                if cap == 0 || cap > self.certified_response_linf_cap()? {
                    return Err(AkitaError::InvalidSetup(
                        "terminal Linf cap exceeds its matrix-certified capacity".into(),
                    ));
                }
            }
            crate::sis::InnerCommitSecurityRoute::L2 { .. } => {
                if scheduled_cap.is_some() {
                    return Err(AkitaError::InvalidSetup(
                        "terminal L2 route must not carry an independent Linf cap".into(),
                    ));
                }
            }
            crate::sis::InnerCommitSecurityRoute::LinfSmallModulus { .. } => {
                return Err(AkitaError::InvalidSetup(
                    "terminal fold cannot use a small-modulus inner matrix".into(),
                ));
            }
        }
        Ok(())
    }

    /// Extension seam: projected L2 norm check (#538). Validate the terminal
    /// group's cell width and return it: `I32` cells need the `projected-l2`
    /// feature, an L2 route with no Linf cap, and `x_term` at most
    /// `⌊√response_l2_sq_cap⌋`, so the cells are never wider than the
    /// coefficient bound the L2 cap implies. Decoding at `x_term` refuses
    /// responses with a coefficient above it that the L2 check would admit:
    /// soundness rests on the L2 check, and completeness on honest
    /// coefficients staying within the width schedule validation requires
    /// ([`FoldSchedule::terminal_coeff_width`]).
    ///
    /// Reads the terminal alone.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`crate::TerminalCoeffWidth::validate`],
    /// [`AkitaError::InvalidSetup`] for a width the terminal does not admit,
    /// and [`AkitaError::Internal`] when the shape does not have exactly one
    /// group.
    pub fn validate_terminal_coeff_width(&self) -> Result<crate::TerminalCoeffWidth, AkitaError> {
        let group = self.terminal_group()?;
        let crate::TerminalCoeffWidth::I32 { x_term } = group.coeff_width else {
            return Ok(group.coeff_width);
        };
        group.coeff_width.validate()?;
        let cap = self.response_l2_sq_cap().ok_or_else(|| {
            AkitaError::InvalidSetup("terminal i32 cells require an L2 route".into())
        })?;
        if group.z_linf_cap.is_some() || x_term > cap.isqrt() {
            return Err(AkitaError::InvalidSetup(
                "terminal i32 cells exceed the L2 route's coefficient bound".into(),
            ));
        }
        Ok(group.coeff_width)
    }

    /// Verifier-enforced complete physical L2 cap for a clear terminal route.
    #[must_use]
    pub fn response_l2_sq_cap(&self) -> Option<u128> {
        match self.inner.matrix.security_route() {
            crate::sis::InnerCommitSecurityRoute::Linf(_)
            | crate::sis::InnerCommitSecurityRoute::LinfSmallModulus { .. } => None,
            crate::sis::InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } => Some(response_l2_sq_cap),
        }
    }

    /// Role-atomic order, per the plan's encoding rule: declared field order,
    /// each field written by its own encoder.
    ///
    /// This is the one encoder in the plan whose byte order changes. It used to
    /// interleave the A basis, the fold decomposition, the A matrix, the block
    /// triple, and the A depth; it now writes geometry, then the A role as
    /// `basis, depth, matrix`, then the fold decomposition.
    pub(crate) fn append_group_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        self.blocks.append_descriptor_bytes(bytes);
        self.inner.append_descriptor_bytes(bytes);
        self.fold.append_descriptor_bytes(bytes);
    }
}

/// The witness a nonterminal fold folds, as [`crate::FoldProofShape::derive`]
/// reads it.
///
/// A projected-L2 level bounds its cells by its predecessor's witness bound,
/// so a caller states which predecessor it means; no other level reads it.
#[derive(Clone, Copy, Debug)]
pub enum FoldPredecessor {
    /// The fold is the root, whose own group commits balanced digits of its
    /// inner basis.
    Root,
    /// The fold reads a witness of this bound, which the fold before it
    /// emitted ([`FoldSchedule::witness_coeff_abs`]).
    Level(WitnessCoeffBound),
    /// A planner candidate whose predecessor is not fixed yet. A projected-L2
    /// level refuses it.
    Unplanned,
}

impl FoldPredecessor {
    /// Largest magnitude of a coefficient of the witness the fold reads:
    /// `None` at the root.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for [`Self::Unplanned`].
    pub(crate) fn witness_coeff_abs(self) -> Result<Option<u64>, AkitaError> {
        match self {
            Self::Root => Ok(None),
            Self::Level(bound) => Ok(Some(bound.abs())),
            Self::Unplanned => Err(AkitaError::UnsupportedSchedule(
                "a fold without a planned predecessor has no source bound".into(),
            )),
        }
    }
}

/// Successor consumed by one nonterminal fold.
///
/// Recursive and terminal successors expose different wire payloads, but both
/// determine the outgoing relation domain. Proof shape, proof sizing, and
/// transcript planning therefore share this one schedule-owned distinction.
#[derive(Clone, Copy)]
pub enum FoldSuccessor<'a> {
    Recursive(&'a CommittedGroupParams),
    Terminal(&'a TerminalFoldParams),
}

impl FoldSuccessor<'_> {
    #[inline]
    #[must_use]
    pub fn ring_dimension(self) -> usize {
        match self {
            Self::Recursive(params) => params.d_a(),
            Self::Terminal(params) => params.d_a(),
        }
    }

    /// Coefficient width of one source block consumed by this fold.
    pub fn source_block_len(self) -> Result<usize, AkitaError> {
        let positions = match self {
            Self::Recursive(params) => params.blocks().positions_per_block,
            Self::Terminal(params) => params.blocks.positions_per_block,
        };
        akita_error::checked::product([self.ring_dimension(), positions])
            .ok_or_else(|| AkitaError::InvalidSetup("source block width overflow".into()))
    }

    pub fn recursive_opening_num_vars(self) -> Result<usize, AkitaError> {
        match self {
            Self::Recursive(params) => params.recursive_opening_num_vars(),
            Self::Terminal(params) => params.recursive_opening_num_vars(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoldSchedule {
    /// Largest inherited setup-prefix domain aggregated by the offloaded root; zero is empty.
    #[serde(default)]
    pub root_accumulated_setup_prefix_len: usize,
    pub root: FoldParams,
    pub recursive_folds: Vec<FoldParams>,
    pub terminal: TerminalFoldParams,
}

/// Borrowed nonterminal step used to encode a checked planner candidate
/// without constructing a temporary [`FoldSchedule`].
#[derive(Clone, Copy)]
pub struct FoldScheduleDescriptorStep<'a> {
    pub params: &'a CommittedGroupParams,
    pub payload_mode: crate::CommitmentPayloadMode,
    pub input_witness_len: usize,
    pub output_witness_len: usize,
}

impl FoldSchedule {
    pub fn num_fold_levels(&self) -> usize {
        self.recursive_folds.len() + 2
    }

    /// Whether a nonterminal fold of the schedule runs the projected L2 norm
    /// check.
    #[must_use]
    pub fn has_projected_l2_level(&self) -> bool {
        self.root.params.projected_l2.is_some()
            || self
                .recursive_folds
                .iter()
                .any(|fold| fold.params.projected_l2.is_some())
    }

    /// Whether a nonterminal fold of the schedule shifts a projected-L2
    /// segment, `ẑ`, `ê` or `t̂`, whose verifier evaluates its relation weight
    /// from its own setup scan (`specs/projected-l2-norm-check.md`, shift
    /// rules).
    #[must_use]
    pub fn shifts_a_projected_segment(&self) -> bool {
        std::iter::once(&self.root)
            .chain(&self.recursive_folds)
            .filter_map(|fold| fold.params.projected_l2.as_ref())
            .any(|stored| stored.shifts.shifts_a_segment())
    }

    /// The predecessor of fold `level`, counting the root as level 0 and the
    /// terminal fold as level `recursive_folds.len() + 1`:
    /// [`FoldPredecessor::Root`] at level 0, otherwise the bound of the
    /// witness fold `level − 1` emits.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `level` is past the terminal
    /// fold, and the errors of [`Self::witness_coeff_abs`].
    pub fn fold_predecessor(&self, level: usize) -> Result<FoldPredecessor, AkitaError> {
        if level > self.recursive_folds.len() + 1 {
            return Err(AkitaError::InvalidSetup(
                "fold level is past the terminal fold".into(),
            ));
        }
        match level.checked_sub(1) {
            None => Ok(FoldPredecessor::Root),
            Some(producer) => self.witness_coeff_abs(producer).map(FoldPredecessor::Level),
        }
    }

    pub fn root_fold(&self) -> &FoldParams {
        &self.root
    }

    /// The witness the terminal fold reads: a projected-L2 witness exactly
    /// when the last nonterminal fold runs the projected L2 norm check.
    #[must_use]
    pub fn terminal_source(&self) -> crate::TerminalSource {
        crate::TerminalSource::reading(
            self.recursive_folds
                .last()
                .map_or(&self.root.params, |fold| &fold.params),
        )
    }

    /// The rule the terminal fold draws its challenges under, the one owner
    /// every reader of the terminal's challenge family calls:
    /// [`TerminalFoldParams::fold_challenge_rule`] of
    /// [`Self::terminal_source`].
    #[must_use]
    pub fn terminal_fold_challenge_rule(&self) -> crate::FoldChallengeRule {
        self.terminal.fold_challenge_rule(self.terminal_source())
    }

    pub fn validate_structure(&self) -> Result<(), AkitaError> {
        let terminal_layout = &self.terminal.response_shape.layout;
        terminal_layout.check_challenge_filter()?;
        // A terminal reading a projected-L2 witness bounds its response by an
        // L2 route at the fold attempt's acceptance cap, which the audit
        // derives from the predecessor's envelopes
        // (`TerminalFoldParams::projected_acceptance_cap`); the route and the
        // draw are checked here. A terminal reading digits draws under the
        // selective-L2 rule, which reads no filter choice.
        if self.terminal_source() == crate::TerminalSource::DigitRange
            && !terminal_layout.challenge_filter().is_unfiltered()
        {
            return Err(AkitaError::InvalidSetup(
                "a terminal reading digits with a certified challenge filter".into(),
            ));
        }
        if self.terminal_source() == crate::TerminalSource::ProjectedL2 {
            if self.terminal.response_l2_sq_cap().is_none()
                || self
                    .terminal
                    .response_shape
                    .layout
                    .groups
                    .iter()
                    .any(|group| group.z_linf_cap.is_some())
            {
                return Err(AkitaError::InvalidSetup(
                    "a terminal reading a projected-L2 witness without an L2 route, or with an \
                     L-infinity response cap"
                        .into(),
                ));
            }
            self.terminal
                .fold_challenge_family(self.terminal_fold_challenge_rule())?;
        }
        if self.root_accumulated_setup_prefix_len != 0 {
            crate::validate_setup_prefix_domain(
                self.root_accumulated_setup_prefix_len,
                self.root_accumulated_setup_prefix_len,
            )?;
        }
        let root_commitment = &self.root.params;
        root_commitment.validate_group_topology()?;
        if root_commitment.setup_prefix().is_some() {
            return Err(AkitaError::InvalidSetup(
                "root fold cannot consume a setup prefix".into(),
            ));
        }
        root_commitment
            .validate_commitment_request(0, root_commitment.commitment_polynomial_count()?)?;
        for group in self.root.params.precommitted_groups() {
            group.validate()?;
        }
        // A root group with a small-modulus inner matrix must admit its
        // integer quotient rows: the no-wrap condition holds at the computed
        // depth. A field group yields `None` and is not constrained here.
        for group in self.root.params.groups() {
            crate::IntegerQuotientRows::for_group(
                group,
                group.profile.group.num_polynomials(),
                self.root.params.witness_chunk.num_chunks,
            )?;
        }
        if !self.root.params.payload_mode.is_compressed() {
            return Err(AkitaError::InvalidSetup(
                "root fold payload must be compressed".into(),
            ));
        }
        if !crate::RingRelationPhase::QuotientPrefix
            .candidate_modes(
                0,
                root_commitment.witness_chunk,
                crate::RelationCandidateTopology::new(false, root_commitment.opening_method()),
            )
            .contains(&root_commitment.ring_relation_mode)
        {
            return Err(AkitaError::InvalidSetup(
                "nonterminal level 0 ring relation mode disagrees with the reduced-evaluation suffix policy".into(),
            ));
        }
        let mut payload_phase = crate::CommitmentPayloadPhase::CompressedPrefix;
        let mut relation_phase =
            crate::RingRelationPhase::QuotientPrefix.after(root_commitment.ring_relation_mode);
        if self
            .terminal
            .inner
            .matrix
            .commit_modulus()
            .small_prime()
            .is_some()
        {
            return Err(AkitaError::InvalidSetup(
                "terminal fold cannot use a small-modulus inner matrix".into(),
            ));
        }
        for (index, step) in self.recursive_folds.iter().enumerate() {
            step.params.validate_group_topology()?;
            refuse_small_modulus_below_root(index, &step.params)?;
            if index == 0 {
                refuse_setup_prefix_below_small_modulus_root(root_commitment, &step.params)?;
            }
            if !step.params.precommitted_groups().is_empty() {
                return Err(AkitaError::InvalidSetup(format!(
                    "recursive fold {index} cannot consume precommitted groups"
                )));
            }
            step.params.validate_commitment_request(index + 1, 1)?;
            let consumes_setup_prefix = step.params.setup_prefix().is_some();
            let absolute_level = index + 1;
            if !relation_phase
                .candidate_modes(
                    absolute_level,
                    step.params.witness_chunk,
                    crate::RelationCandidateTopology::new(
                        consumes_setup_prefix,
                        step.params.opening_method(),
                    ),
                )
                .contains(&step.params.ring_relation_mode)
            {
                return Err(AkitaError::InvalidSetup(format!(
                    "nonterminal level {absolute_level} ring relation mode disagrees with the reduced-evaluation suffix policy"
                )));
            }
            relation_phase = relation_phase.after(step.params.ring_relation_mode);
            if payload_phase == crate::CommitmentPayloadPhase::RawSuffix && consumes_setup_prefix {
                return Err(AkitaError::InvalidSetup(format!(
                    "recursive fold {index} cannot resume compression by consuming a setup prefix after the raw suffix"
                )));
            }
            if !payload_phase
                .candidate_modes(index + 1, consumes_setup_prefix)
                .contains(&step.params.payload_mode)
            {
                return Err(AkitaError::InvalidSetup(format!(
                    "recursive fold {index} payload mode disagrees with the compression cutover policy"
                )));
            }
            payload_phase = payload_phase.after(step.params.payload_mode);
        }
        if self.root.input_witness_len == 0 || self.root.output_witness_len == 0 {
            return Err(AkitaError::InvalidSetup(
                "root fold witness lengths must be nonzero".to_string(),
            ));
        }
        let first_successor_len = self
            .recursive_folds
            .first()
            .map_or(self.terminal.input_witness_len, |step| {
                step.input_witness_len
            });
        if self.root.output_witness_len != first_successor_len {
            return Err(AkitaError::InvalidSetup(
                "root output witness length does not match its successor".to_string(),
            ));
        }
        let (first_successor_d, first_successor_opening_num_vars) =
            self.recursive_folds.first().map_or_else(
                || {
                    Ok((
                        self.terminal.d_a(),
                        self.terminal.recursive_opening_num_vars()?,
                    ))
                },
                |step| Ok((step.params.d_a(), step.params.recursive_opening_num_vars()?)),
            )?;
        validate_stage2_successor_capacity(
            "root fold",
            &self.root.params,
            self.root.output_witness_len,
            first_successor_d,
            first_successor_opening_num_vars,
        )?;
        for (index, step) in self.recursive_folds.iter().enumerate() {
            if step.input_witness_len == 0 || step.output_witness_len == 0 {
                return Err(AkitaError::InvalidSetup(
                    "recursive fold witness lengths must be nonzero".to_string(),
                ));
            }
            if let Some(prefix) = &step.params.setup_prefix() {
                prefix.validate().map_err(|error| {
                    AkitaError::InvalidSetup(format!(
                        "recursive fold {index} setup-prefix geometry is invalid: {error}"
                    ))
                })?;
            }
            let successor_len = self
                .recursive_folds
                .get(index + 1)
                .map_or(self.terminal.input_witness_len, |next| {
                    next.input_witness_len
                });
            if step.output_witness_len != successor_len {
                return Err(AkitaError::InvalidSetup(format!(
                    "recursive fold {index} output witness length does not match its successor"
                )));
            }
            let (successor_d, successor_opening_num_vars) =
                self.recursive_folds.get(index + 1).map_or_else(
                    || {
                        Ok((
                            self.terminal.d_a(),
                            self.terminal.recursive_opening_num_vars()?,
                        ))
                    },
                    |next| Ok((next.params.d_a(), next.params.recursive_opening_num_vars()?)),
                )?;
            validate_stage2_successor_capacity(
                &format!("recursive fold {index}"),
                &step.params,
                step.output_witness_len,
                successor_d,
                successor_opening_num_vars,
            )?;
        }
        if self.terminal.input_witness_len == 0
            || self.terminal.response_shape.logical_num_elems() == 0
        {
            return Err(AkitaError::InvalidSetup(
                "terminal fold and response lengths must be nonzero".to_string(),
            ));
        }
        #[cfg(feature = "projected-l2")]
        if self.has_projected_l2_level() {
            self.validate_pool_exhaustion_limit()?;
        }
        Ok(())
    }

    /// Validate the opening methods currently admitted by nonterminal proving
    /// and verification.
    ///
    /// Subring coefficient packing is required at folds 0 and 1 and every
    /// multi-chunk fold. Extension-field setup prefixes also require packing.
    /// Other later single-chunk folds admit either method. Every group
    /// consumed by one fold uses the same method family. Packing requires the
    /// audited production challenge family, and the L-infinity A route except
    /// on the own group of a projected-L2 level, which may take the L2 route
    /// in a `projected-l2` build and is unsupported without one.
    pub fn validate_nonterminal_opening_execution(
        &self,
        extension_degree: usize,
    ) -> Result<(), AkitaError> {
        self.validate_structure()?;
        if !extension_degree.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "opening extension degree must be a nonzero power of two".into(),
            ));
        }
        if !self.root.input_witness_len.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "root input witness length must be a power of two".into(),
            ));
        }
        // Canonical transcript order: earlier groups first, the fold's own
        // final/new group last. This is the ordering `preceding_group_iter`
        // already uses, and the one `FoldParams::groups` makes structural.
        let root_final = &self.root.params;
        let mut root_groups: Vec<OpeningExecutionGroup> = self
            .root
            .params
            .precommitted_groups()
            .iter()
            .map(|group| {
                let commitment = group;
                OpeningExecutionGroup {
                    opening_method: commitment.opening.opening_method,
                    inner_commit_matrix: &commitment.profile.inner.matrix,
                    fold_challenge_config: commitment.opening.fold_challenge_config,
                    // Precommitted groups are canonical by admission.
                    source_encoding: crate::CommittedSourceEncoding::CanonicalCoefficientTable,
                    expected_source_encoding: Some(crate::CommittedSourceEncoding::for_producer(
                        commitment.opening.opening_method,
                        extension_degree,
                        commitment.profile.inner.matrix.ring_dimension(),
                        group.profile.group.num_vars(),
                        true,
                    )),
                    projected_l2: false,
                }
            })
            .collect();
        root_groups.push(OpeningExecutionGroup {
            opening_method: root_final.opening_method(),
            inner_commit_matrix: &root_final.inner().matrix,
            fold_challenge_config: root_final.fold_challenge_config(),
            source_encoding: root_final.source_encoding,
            expected_source_encoding: Some(crate::CommittedSourceEncoding::for_producer(
                root_final.opening_method(),
                extension_degree,
                root_final.d_a(),
                self.root.input_witness_len.trailing_zeros() as usize,
                true,
            )),
            projected_l2: root_final.projected_l2.is_some(),
        });
        validate_level_opening_execution(
            0,
            root_final.witness_chunk.num_chunks,
            extension_degree,
            &root_groups,
        )?;
        for (index, step) in self.recursive_folds.iter().enumerate() {
            let witness = &step.params;
            let mut groups: Vec<OpeningExecutionGroup> = Vec::new();
            // An incoming setup prefix is group 0 in canonical order.
            if let Some(prefix) = &step.params.setup_prefix() {
                groups.push(OpeningExecutionGroup {
                    opening_method: prefix.opening.opening_method,
                    inner_commit_matrix: &prefix.profile.inner.matrix,
                    fold_challenge_config: prefix.opening.fold_challenge_config,
                    source_encoding: crate::CommittedSourceEncoding::CanonicalCoefficientTable,
                    expected_source_encoding: None,
                    projected_l2: false,
                });
            }
            groups.push(OpeningExecutionGroup {
                opening_method: witness.opening_method(),
                inner_commit_matrix: &witness.inner().matrix,
                fold_challenge_config: witness.fold_challenge_config(),
                source_encoding: witness.source_encoding,
                expected_source_encoding: Some(crate::CommittedSourceEncoding::for_producer(
                    witness.opening_method(),
                    extension_degree,
                    witness.d_a(),
                    0,
                    false,
                )),
                projected_l2: witness.projected_l2.is_some(),
            });
            validate_level_opening_execution(
                index + 1,
                witness.witness_chunk.num_chunks,
                extension_degree,
                &groups,
            )?;
            // Prefix commitments contain canonical coefficients, not psi coordinates.
            if witness.setup_prefix().is_some_and(|prefix| {
                prefix
                    .opening
                    .opening_method
                    .requires_extension_opening_reduction(extension_degree)
            }) {
                return Err(AkitaError::InvalidSetup(
                    "extension-field setup prefixes require subring coefficient packing".into(),
                ));
            }
        }
        Ok(())
    }
}

/// One group admitted by a fold, paired with the source encoding its producer
/// must have used.
///
/// Formerly a borrowed view over `&dyn LevelParamsLike`, needed because a fold's
/// final group and a precommitted group had different types. Rather than replace
/// the trait object with a group, this names the three things admission actually
/// reads, so a fold and a standalone group can each supply them from what they
/// already hold.
#[derive(Clone, Copy)]
struct OpeningExecutionGroup<'a> {
    /// What admission reads off the group itself.
    ///
    /// Carried directly rather than as a whole group, for the same reason
    /// `source_encoding` is: a fold's own new witness has no
    /// `PolynomialGroupLayout` of its own, so handing this check a group would
    /// mean inventing one. `final_group_scalar` is the natural way to invent it
    /// and it rejects any fold whose live-ring-element count times `d_a` is not
    /// a power of two — true of every multi-chunk fold, and never a condition
    /// this admission check meant to impose.
    opening_method: OpeningMethod,
    inner_commit_matrix: &'a crate::InnerCommitMatrixParams,
    fold_challenge_config: akita_challenges::FoldChallengeDistribution,
    /// Encoding the committing fold actually used for this group.
    ///
    /// Carried explicitly rather than read from `params`: a group's own
    /// `source_encoding` accessor returns a hard-coded canonical value, because a
    /// precommitted group has nowhere to store one. Reading it from the group
    /// would make both tensor-projection rejections below unreachable.
    source_encoding: crate::CommittedSourceEncoding,
    expected_source_encoding: Option<crate::CommittedSourceEncoding>,
    /// Whether the group is the own group of a projected-L2 level, the only
    /// packed group admitted on an L2 A route, in a `projected-l2` build: its
    /// caps follow from the level's enforced checks, not from a modelled
    /// response cap.
    projected_l2: bool,
}

fn validate_level_opening_execution(
    absolute_level: usize,
    num_chunks: usize,
    extension_degree: usize,
    groups: &[OpeningExecutionGroup<'_>],
) -> Result<(), AkitaError> {
    // Which group is `first` does not affect the accept/reject outcome. The
    // family taken from it is checked against *every* group below, so for a
    // fold that passes, all groups share that family and any element would give
    // the same answer; for a fold that fails, both orderings reject. That is why
    // moving the prefix to index 0 is behaviour-preserving here, and it settles
    // the ordering disagreement between this check and
    // `preceding_group_iter`, which already put the prefix first.
    let first = groups
        .first()
        .ok_or_else(|| AkitaError::InvalidSetup("nonterminal fold has no opening groups".into()))?;
    let packing_family = matches!(
        first.opening_method,
        OpeningMethod::SubringCoefficientPacking { .. }
    );
    let packing_required = fold_requires_coefficient_packing(num_chunks, absolute_level);
    if packing_required && !packing_family {
        return Err(AkitaError::InvalidSetup(format!(
            "nonterminal level {absolute_level} requires subring coefficient packing"
        )));
    }
    if groups.iter().any(|group| {
        matches!(
            group.opening_method,
            OpeningMethod::SubringCoefficientPacking { .. }
        ) != packing_family
    }) {
        return Err(AkitaError::InvalidSetup(
            "all groups consumed by one fold must use the same opening-method family".into(),
        ));
    }
    for group in groups {
        let opening_method = group.opening_method;
        match (opening_method, group.source_encoding) {
            (
                OpeningMethod::EvaluationTrace,
                crate::CommittedSourceEncoding::TensorSubfieldProjection {
                    extension_degree: encoded_degree,
                },
            ) if encoded_degree != extension_degree => {
                return Err(AkitaError::InvalidSetup(
                    "tensor source encoding does not match the protocol extension degree".into(),
                ));
            }
            (
                OpeningMethod::SubringCoefficientPacking { .. },
                crate::CommittedSourceEncoding::TensorSubfieldProjection { .. },
            ) => {
                return Err(AkitaError::InvalidSetup(
                    "coefficient packing requires the canonical coefficient source encoding".into(),
                ));
            }
            _ => {}
        }
        if group
            .expected_source_encoding
            .is_some_and(|expected| expected != group.source_encoding)
        {
            return Err(AkitaError::InvalidSetup(
                "committed source encoding does not match its producer geometry and opening method"
                    .into(),
            ));
        }
        let OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } = opening_method
        else {
            continue;
        };
        let expected = akita_challenges::FoldChallengeDistribution::production_for_ring_dim(
            challenge_subring_dimension,
        )
        .ok_or_else(|| {
            AkitaError::InvalidSetup(
                "coefficient-packing challenge subring is not in the production ladder".into(),
            )
        })?;
        let matrix = group.inner_commit_matrix;
        // The small-modulus route is an L-infinity route as well; it is
        // admitted at the root only.
        let admitted_route = match matrix.security_route() {
            InnerCommitSecurityRoute::Linf(_) => true,
            InnerCommitSecurityRoute::LinfSmallModulus { .. } => absolute_level == 0,
            InnerCommitSecurityRoute::L2 { .. } => {
                if group.projected_l2 && !cfg!(feature = "projected-l2") {
                    return Err(AkitaError::UnsupportedSchedule(
                        "projected L2 norm check requires the projected-l2 feature".into(),
                    ));
                }
                group.projected_l2
            }
        };
        if !admitted_route {
            return Err(AkitaError::InvalidSetup(
                "coefficient packing requires the L-infinity A security route".into(),
            ));
        }
        if group.fold_challenge_config != expected {
            return Err(AkitaError::InvalidSetup(
                "coefficient packing requires its audited production challenge family".into(),
            ));
        }
        crate::SubringCoefficientPackingGeometry::try_new(
            extension_degree,
            matrix.ring_dimension(),
            challenge_subring_dimension,
        )?;
    }
    Ok(())
}

fn validate_stage2_successor_capacity(
    predecessor_name: &str,
    predecessor: &CommittedGroupParams,
    output_witness_len: usize,
    successor_ring_dimension: usize,
    successor_opening_num_vars: usize,
) -> Result<(), AkitaError> {
    // Stage 2 owns the predecessor-derived point. A successor may expose a
    // wider scheduled cube; preparation derives that wider representation by
    // zero-extension. The schedule must reject only points that do not fit.
    if successor_ring_dimension == 0 || !successor_ring_dimension.is_power_of_two() {
        return Err(AkitaError::InvalidSetup(format!(
            "{predecessor_name} successor ring dimension {successor_ring_dimension} is invalid"
        )));
    }
    let role_dims = predecessor.role_dims();
    let shared_d = role_dims.d_d();
    let mut relation_coefficient_block_len = role_dims.common_relation_coeff_count();
    if let OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension,
    } = predecessor.opening_method()
    {
        relation_coefficient_block_len =
            relation_coefficient_block_len.min(challenge_subring_dimension);
    }
    for group in predecessor.preceding_group_iter() {
        let group_dims = group.role_dims(shared_d);
        relation_coefficient_block_len =
            relation_coefficient_block_len.min(group_dims.common_relation_coeff_count());
        if let OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } = group.opening.opening_method
        {
            relation_coefficient_block_len =
                relation_coefficient_block_len.min(challenge_subring_dimension);
        }
    }
    let geometry = RelationAddressGeometry::new_with_coefficient_block(
        role_dims,
        relation_coefficient_block_len,
        successor_ring_dimension,
        output_witness_len,
    )?;
    let stage2_num_vars = geometry.relation_point_variable_count();
    if stage2_num_vars > successor_opening_num_vars {
        return Err(AkitaError::InvalidSetup(format!(
            "{predecessor_name} Stage 2 point has {stage2_num_vars} variables, exceeding \
             successor opening capacity {successor_opening_num_vars}"
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldScheduleEstimate {
    /// Maximum bytes used by independently encoded canonical native nonces.
    pub nonce_max_bytes: usize,
    pub estimated_root_direct_payload_bytes: usize,
    pub estimated_root_stage3_payload_bytes: usize,
    pub estimated_recursive_direct_payload_bytes: Vec<usize>,
    pub estimated_recursive_stage3_payload_bytes: Vec<usize>,
    pub estimated_terminal_direct_payload_bytes: usize,
    pub estimated_terminal_response_payload_bytes: usize,
    /// Maximum flat setup-matrix capacity required by the schedule.
    pub estimated_num_setup_field_elements: usize,
    /// Natural (unpadded) setup length at the first direct edge for setup-first
    /// schedule selection.
    pub first_direct_setup_field_len: Option<usize>,
    /// Number of recursive successors that consume an offloaded setup prefix.
    pub selected_offload_edges: usize,
}

impl FoldScheduleEstimate {
    pub fn estimated_direct_proof_payload_bytes(&self) -> Result<usize, AkitaError> {
        self.estimated_recursive_direct_payload_bytes
            .iter()
            .try_fold(self.estimated_root_direct_payload_bytes, |sum, value| {
                sum.checked_add(*value).ok_or_else(|| {
                    AkitaError::InvalidSetup("fold schedule estimate overflow".to_string())
                })
            })?
            .checked_add(self.estimated_terminal_direct_payload_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("fold schedule estimate overflow".to_string()))
    }

    pub fn estimated_stage3_payload_bytes(&self) -> Result<usize, AkitaError> {
        self.estimated_recursive_stage3_payload_bytes
            .iter()
            .try_fold(self.estimated_root_stage3_payload_bytes, |sum, value| {
                sum.checked_add(*value).ok_or_else(|| {
                    AkitaError::InvalidSetup("fold schedule estimate overflow".to_string())
                })
            })
    }

    pub fn estimated_proof_payload_bytes(&self) -> Result<usize, AkitaError> {
        self.estimated_direct_proof_payload_bytes()?
            .checked_add(self.estimated_stage3_payload_bytes()?)
            .and_then(|value| value.checked_add(self.nonce_max_bytes))
            .ok_or_else(|| AkitaError::InvalidSetup("fold schedule estimate overflow".to_string()))
    }
}

#[derive(Clone, Debug)]
pub struct PlannedFoldSchedule {
    pub schedule: FoldSchedule,
    pub estimate: FoldScheduleEstimate,
}

/// Witness length entering the root fold, in field elements.
pub fn root_input_witness_len(lp: &CommittedGroupParams) -> usize {
    lp.blocks()
        .live_blocks
        .checked_mul(lp.blocks().positions_per_block)
        .and_then(|len| len.checked_mul(lp.d_a()))
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "schedule/internal_tests.rs"]
mod internal_tests;
