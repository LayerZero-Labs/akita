//! Zero-knowledge opening schedules, admission, and one-shot fold sizing.
//!
//! A zero-knowledge schedule carries a [`ZkOpeningSchedule`] binding a
//! validated [`AkitaZkConfig`] whose cut masks levels `0..=cut_level`. At
//! each masked level:
//!
//! - the fold response of every group is one-shot: the grinding plan schedules
//!   it with `nonce_bits = 0`, so no nonce precedes the fold challenges, and an
//!   out-of-range response aborts the proof instead of being retried;
//! - each group's fold digit count meets
//!   [`ZkOpeningSchedule::fold_failure_target`] for the level's witness groups;
//! - the B slices of every group that carries witness data, and the level's D
//!   image, carry fresh hiding randomness columns sized by
//!   [`blinding_cols_for`](super::blinding_cols_for); a setup
//!   prefix is public and carries none.
//!
//! [`ZkOpeningSchedule::admit`] checks all of this in release builds. Catalog
//! admission and the prover both run it.

use super::{eval_blinding_cols, outer_blinding_cols, AkitaZkConfig};
use crate::sis::{
    BalancedSignedDigitFoldPolicy, CommittedSourceContract, FoldFailureTarget, FoldWitnessNorms,
    HonestFoldPolicy, HonestFoldPolicySpec, HonestFoldSizingQuery,
};
use crate::{
    CommitmentPayloadMode, CommitmentSliceCount, CommittedGroupParams, FoldSchedule, GadgetDigits,
    GroupOpenPhaseParams, InnerCommitSecurityRoute, OpeningMethod,
};
use akita_challenges::SparseChallengeConfig;
use akita_error::{checked, AkitaError};

/// Base-two logarithm of the open basis the masked stage checks assume
/// (b = 8: no Stage-1 product stages).
pub const MASKED_LOG_BASIS: u32 = 3;

/// Base-two logarithm of the alphabet of `r_res`, the residual commitment's
/// hiding randomness (radix 16). The level after the cut opens at this basis,
/// so [`outer_blinding_cols`] sizes `r_res` at the alphabet the Σ-protocol's
/// residual randomness segment declares.
pub const BLINDING_LOG_BASIS: u32 = 4;

/// The zero-knowledge part of a fold schedule: the validated [`AkitaZkConfig`]
/// whose cut masks levels `0..=cut_level`.
///
/// A [`FoldSchedule`] stores it, its descriptor bytes bind every parameter in
/// the configuration, and its grinding plan makes the masked fold responses
/// one-shot. Deserializing one validates the configuration via
/// [`AkitaZkConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct ZkOpeningSchedule {
    config: AkitaZkConfig,
}

impl Default for ZkOpeningSchedule {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl ZkOpeningSchedule {
    /// Default locked Phase 1 zero-knowledge schedule configuration
    /// (`cut_level = 3, D = 7, α = 80, d = 128`).
    pub const DEFAULT: Self = Self {
        config: AkitaZkConfig::DEFAULT,
    };

    /// Construct a [`ZkOpeningSchedule`] from a validated [`AkitaZkConfig`].
    #[must_use]
    pub const fn from_config(config: AkitaZkConfig) -> Self {
        Self { config }
    }

    /// Validated [`AkitaZkConfig`] bound by this schedule.
    #[must_use]
    pub const fn config(self) -> AkitaZkConfig {
        self.config
    }

    /// The last masked level (`0..=cut_level`).
    #[must_use]
    pub const fn cut_level(self) -> u32 {
        self.config.cut_level()
    }

    /// Balanced radix-16 Σ-response digit count `D` (`7` or `8`).
    #[must_use]
    pub const fn response_digits(self) -> u32 {
        self.config.response_digits()
    }

    /// Rejection-sampling scaling parameter `α` (`1..=4096`).
    #[must_use]
    pub const fn rej1_alpha(self) -> u32 {
        self.config.rej1_alpha()
    }

    /// Configured residual commitment ring dimension `d` (`128`, `256`, or `512`).
    #[must_use]
    pub const fn residual_ring_dimension(self) -> usize {
        self.config.residual_ring_dimension()
    }

    /// Whether fold `level` is masked.
    #[must_use]
    pub const fn masks(self, level: usize) -> bool {
        level <= self.config.cut_level() as usize
    }

    /// Extension opening reduction uses clear claims. Masked extension-field
    /// folds instead carry their affine claims through coefficient packing.
    #[must_use]
    pub const fn requires_coefficient_packing(self, level: usize, claim_degree: usize) -> bool {
        claim_degree > 1 && self.masks(level)
    }

    /// Failure target of each one-shot group response at a masked level that
    /// folds `witness_groups` groups carrying witness data (every group but
    /// a setup prefix).
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for zero witness groups or an
    /// overflowing response count.
    pub fn fold_failure_target(
        self,
        witness_groups: usize,
    ) -> Result<FoldFailureTarget, AkitaError> {
        self.config.one_shot_fold_target(witness_groups)
    }

    /// The single admission check of a zero-knowledge schedule, run in release
    /// builds by catalog admission and planning.
    ///
    /// `root_source` is the contract the root's own group is produced under,
    /// and `claim_extension_degree` the degree of the claim field over the
    /// base field. The check requires:
    ///
    /// - `schedule.zk` carries a validated [`AkitaZkConfig`] whose cut
    ///   precedes the last nonterminal fold, so the terminal witness is sent
    ///   in the clear;
    /// - Q128 base-field claims or Q64 quadratic-extension claims;
    /// - every fold level has nonempty, canonically ordered groups;
    /// - no setup prefix at any level forbidden by
    ///   [`AkitaZkConfig::allows_setup_prefix_at`] (root, `cut_level`, and
    ///   `cut_level + 1`);
    /// - the residual commitment (the level after the cut) has
    ///   `d_A == d_B == config.residual_ring_dimension()`;
    /// - every masked level uses the ℓ∞ route, the quotient relation, open
    ///   basis `b = 8` for every group, one witness chunk, and exactly
    ///   [`eval_blinding_cols`] for its D image;
    /// - every group a masked level folds has at least the fold digits its
    ///   [`MaskedFoldSizing`] derives for [`Self::fold_failure_target`], and
    ///   its B slices carry [`outer_blinding_cols`] when carrying witness data
    ///   (zero for a setup prefix);
    /// - the level after the cut opens at [`BLINDING_LOG_BASIS`] in
    ///   one outer slice with a raw payload, carries [`outer_blinding_cols`] B
    ///   columns (`r_res`) and no D randomness, takes `w_k` in one inner digit
    ///   plane whose alphabet covers the cut level's outgoing witness alphabet
    ///   (`witness_log_basis`) on the ℓ∞ route, and both `A_res` and `[B_a | B′_a]`
    ///   meet `config.residual_sigma_binding_min_rank(...)` (at least rank 2), a
    ///   planning floor: the Σ response is bound by the ℓ₂ check of
    ///   `AkitaZkSetup::new`, not by this rank;
    /// - every group of every later level carries no randomness.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for a missing cut and
    /// [`AkitaError::InvalidSetup`] naming the first violating condition
    /// otherwise.
    pub fn admit(
        schedule: &FoldSchedule,
        root_source: CommittedSourceContract,
        claim_extension_degree: usize,
    ) -> Result<Self, AkitaError> {
        let zk = schedule.zk.ok_or_else(|| {
            AkitaError::UnsupportedSchedule("schedule has no zero-knowledge cut".into())
        })?;
        let field_bits = root_source.decomposition().field_bits();
        let config = zk.config();
        let cut = zk.cut_level() as usize;
        let after_cut = schedule.recursive_folds.get(cut).ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "zero-knowledge cut level {cut} reaches the terminal witness"
            ))
        })?;
        for (level, params) in std::iter::once(&schedule.root.params)
            .chain(schedule.recursive_folds.iter().map(|fold| &fold.params))
            .enumerate()
        {
            params.validate_group_topology().map_err(|error| {
                AkitaError::InvalidSetup(format!("level {level} has invalid groups: {error}"))
            })?;
        }
        let modulus = schedule.root.params.inner().matrix.sis_modulus_profile();
        if !super::l2_plan::supported_claim_field(modulus, claim_extension_degree) {
            return Err(AkitaError::InvalidSetup(
                "unsupported zero-knowledge claim field for the root matrix".into(),
            ));
        }
        let cut_witness_log_basis = level_params(schedule, cut)?.witness_log_basis();
        let residual = after_cut.params.role_dims();
        if residual.d_a() != residual.d_b() {
            return Err(AkitaError::InvalidSetup(
                "the residual commitment needs d_A = d_B".into(),
            ));
        }
        if residual.d_a() != config.residual_ring_dimension() {
            return Err(AkitaError::InvalidSetup(format!(
                "the residual commitment ring dimension {} disagrees with configured residual_ring_dimension {}",
                residual.d_a(),
                config.residual_ring_dimension()
            )));
        }
        let levels = std::iter::once(&schedule.root.params)
            .chain(schedule.recursive_folds.iter().map(|fold| &fold.params));
        for (level, params) in levels.enumerate() {
            let invalid = |what: &str| AkitaError::InvalidSetup(format!("level {level} {what}"));
            if zk.requires_coefficient_packing(level, claim_extension_degree)
                && params
                    .groups()
                    .iter()
                    .any(|g| matches!(g.opening.opening_method, OpeningMethod::EvaluationTrace))
            {
                return Err(invalid(
                    "requires coefficient packing for masked extension claims",
                ));
            }
            if params.setup_prefix().is_some() && !config.allows_setup_prefix_at(level) {
                return Err(invalid(
                    "cannot consume a setup prefix at a forbidden zero-knowledge cut boundary",
                ));
            }
            let own_index = params.groups().len() - 1;
            let expected_d = if zk.masks(level) {
                if !matches!(
                    params.inner().matrix.security_route(),
                    InnerCommitSecurityRoute::Linf(_)
                ) {
                    return Err(invalid("is masked on an L2 route"));
                }
                if params.ring_relation_mode.is_reduced_evaluation() {
                    return Err(invalid("is masked under reduced evaluation"));
                }
                if params.open().digits.log_basis != MASKED_LOG_BASIS
                    || params
                        .groups()
                        .iter()
                        .any(|group| group.opening.log_basis_open != MASKED_LOG_BASIS)
                {
                    return Err(invalid("is masked with an open basis other than 8"));
                }
                if params.witness_chunk.num_chunks != 1 {
                    return Err(invalid("is masked across several witness chunks"));
                }
                if level > 0 {
                    let predecessor_witness_log_basis =
                        level_params(schedule, level - 1)?.witness_log_basis();
                    validate_single_plane_predecessor_alphabet(
                        params.own_group().profile.inner.digits,
                        predecessor_witness_log_basis,
                        field_bits,
                        "masked witness",
                    )
                    .map_err(|what| invalid(&what))?;
                }
                let target = zk.fold_failure_target(witness_group_count(params))?;
                for (index, group) in params.groups().iter().enumerate() {
                    let sizing = MaskedFoldSizing::for_group(schedule, level, index, root_source)?;
                    let required = sizing.num_digits_fold(target)?;
                    GadgetDigits::new(group.opening.log_basis_open, group.opening.num_digits_fold)
                        .validate(field_bits)
                        .map_err(|error| {
                            invalid(&format!(
                                "has invalid fold digits in group {index}: {error}"
                            ))
                        })?;
                    if group.opening.num_digits_fold < required {
                        return Err(invalid(&format!(
                            "has {} fold digits in group {index}; its one-shot target needs \
                             {required}",
                            group.opening.num_digits_fold
                        )));
                    }
                    let expected_b = if group.setup_natural_len.is_some() {
                        0
                    } else {
                        outer_blinding_cols(group)?
                    };
                    if group.profile.blinding_cols != expected_b {
                        return Err(invalid(if index == own_index {
                            "has the wrong B hiding randomness"
                        } else {
                            "gives a preceding group the wrong B hiding randomness"
                        }));
                    }
                }
                eval_blinding_cols(params)?
            } else if level == cut + 1 {
                if params.source_encoding
                    != crate::CommittedSourceEncoding::CanonicalCoefficientTable
                {
                    return Err(invalid(
                        "must commit to canonical residual witness coefficients",
                    ));
                }
                let own = params.own_group();
                // The cut successor: its own group is the residual commitment
                // to w_k, hidden by r_res, which the Σ-protocol consumes at the
                // residual alphabet; the level itself is never folded.
                own.profile
                    .inner
                    .digits
                    .validate(field_bits)
                    .map_err(|error| {
                        invalid(&format!("has invalid residual inner digits: {error}"))
                    })?;
                own.profile
                    .outer
                    .digits
                    .validate(field_bits)
                    .map_err(|error| {
                        invalid(&format!("has invalid residual outer digits: {error}"))
                    })?;
                GadgetDigits::new(own.opening.log_basis_open, own.opening.num_digits_open)
                    .validate(field_bits)
                    .map_err(|error| {
                        invalid(&format!("has invalid residual opening digits: {error}"))
                    })?;
                if own.opening.log_basis_open != BLINDING_LOG_BASIS {
                    return Err(invalid(
                        "opens the residual commitment at a basis other than 16",
                    ));
                }
                if own.profile.outer_slice_count != CommitmentSliceCount::ONE {
                    return Err(invalid("commits the residual in more than one outer slice"));
                }
                if params.eval_blinding_cols != 0 {
                    return Err(invalid("carries D hiding randomness after the cut"));
                }
                if params.payload_mode != CommitmentPayloadMode::Raw {
                    return Err(invalid("sends the residual commitment compressed"));
                }
                if own.profile.blinding_cols != outer_blinding_cols(own)? {
                    return Err(invalid("has the wrong residual randomness r_res"));
                }
                validate_single_plane_predecessor_alphabet(
                    own.profile.inner.digits,
                    cut_witness_log_basis,
                    field_bits,
                    "w_k",
                )
                .map_err(|what| invalid(&what))?;
                residual_binding(own, config).map_err(|what| invalid(&what))?;
                continue;
            } else {
                if params.own_group().profile.blinding_cols != 0 {
                    return Err(invalid("has the wrong B hiding randomness"));
                }
                if params
                    .preceding_group_iter()
                    .any(|group| group.profile.blinding_cols != 0)
                {
                    return Err(invalid(
                        "gives a preceding group the wrong B hiding randomness",
                    ));
                }
                0
            };
            if params.eval_blinding_cols != expected_d {
                return Err(invalid("has the wrong D hiding randomness"));
            }
        }
        Ok(zk)
    }
}

/// Check that a recursive or residual level's inner commitment uses a single
/// valid digit plane whose signed balanced alphabet covers its predecessor's
/// outgoing witness basis.
fn validate_single_plane_predecessor_alphabet(
    inner: GadgetDigits,
    predecessor_log_basis: u32,
    field_bits: u32,
    subject: &str,
) -> Result<(), String> {
    inner
        .validate(field_bits)
        .map_err(|error| format!("has invalid {subject} inner digits: {error}"))?;
    if inner.num_digits != 1 {
        return Err(format!(
            "commits {subject} in more than one inner digit plane"
        ));
    }
    if inner.log_basis < predecessor_log_basis {
        return Err(format!(
            "commits {subject} in one inner digit plane of log_basis {}, below predecessor witness log_basis {predecessor_log_basis}",
            inner.log_basis
        ));
    }
    Ok(())
}

/// Check that `A_res` and `[B_a | B′_a]` of the residual commitment `own` use
/// the ℓ∞ route and meet the schedule's rank floor for `config`
/// ([`AkitaZkConfig::residual_sigma_binding_min_rank`]).
///
/// This is a planning floor, not the binding certificate of the Σ response.
/// Outside `Q64Offset59` the floor is read from the digit table, whose
/// collision radius `4 * Γ_Δ * B(D)` presumes a response of `D` balanced
/// digits. The verifier does not check that digit range; it checks the exact
/// Euclidean bound `‖z‖₂² <= H_z`. Binding against that bound is certified in
/// `AkitaZkSetup::new`, which checks the pad, `A_res` and `[B_a | B′_a]` ranks
/// on the ℓ₂ table at `DEFAULT_WEAK_OPENING_FACTOR² * H_z`. The floor is kept
/// because the planner sizes the residual ranks with it, so the packaged
/// schedules depend on its value.
fn residual_binding(own: &GroupOpenPhaseParams, config: AkitaZkConfig) -> Result<(), String> {
    let inner = &own.profile.inner.matrix;
    if !matches!(inner.security_route(), InnerCommitSecurityRoute::Linf(_)) {
        return Err("commits the residual on an L2 route".into());
    }
    let outer = &own.profile.outer.matrix;
    for (name, rank, width, ring_dim, modulus) in [
        (
            "A_a",
            inner.output_rank(),
            inner.input_width(),
            inner.ring_dimension(),
            inner.sis_modulus_profile(),
        ),
        (
            "[B_a | B′_a]",
            outer.output_rank(),
            outer.input_width(),
            outer.ring_dimension(),
            outer.sis_modulus_profile(),
        ),
    ] {
        let binding = config
            .residual_sigma_binding_min_rank(modulus, ring_dim, width)
            .ok_or_else(|| {
                format!(
                    "has no Σ-binding rank for residual {name} (D {}, d {ring_dim}, width {width})",
                    config.response_digits()
                )
            })?;
        if rank < binding {
            return Err(format!(
                "commits the residual with {name} of rank {rank}, below its Σ-binding rank \
                 {binding} (D {}, d {ring_dim}, width {width})",
                config.response_digits()
            ));
        }
    }
    Ok(())
}

/// Groups of a fold that carry witness data: every group but a setup prefix,
/// whose source is public setup data.
#[must_use]
pub fn witness_group_count(params: &CommittedGroupParams) -> usize {
    params
        .groups()
        .iter()
        .filter(|group| group.setup_natural_len.is_none())
        .count()
}

/// The honest-fold sizing inputs of one group a masked level folds, read from
/// its scheduled parameters.
///
/// - The root's own group is sized by the root's source contract.
/// - A recursive level's own group holds the balanced digits of the previous
///   witness.
/// - A preceding group (a setup prefix or a precommitted group) is sized by
///   the universal balanced policy on its own inner digit alphabet.
pub struct MaskedFoldSizing<'a> {
    params: &'a CommittedGroupParams,
    group: &'a GroupOpenPhaseParams,
    policy: HonestFoldPolicySpec,
    challenge: SparseChallengeConfig,
    num_claims: usize,
    witness_norms: FoldWitnessNorms,
}

impl<'a> MaskedFoldSizing<'a> {
    /// The sizing inputs of the own group of fold `level` of `schedule`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for a level that is not a
    /// nonterminal fold.
    pub fn new(
        schedule: &'a FoldSchedule,
        level: usize,
        root_source: CommittedSourceContract,
    ) -> Result<Self, AkitaError> {
        let params = level_params(schedule, level)?;
        params.validate_group_topology()?;
        let own_index = params.groups().len() - 1;
        Self::for_group(schedule, level, own_index, root_source)
    }

    /// The sizing inputs of group `group_index`, in canonical group order,
    /// of fold `level` of `schedule`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for a level that is not a
    /// nonterminal fold or a missing group, and [`AkitaError::InvalidSetup`]
    /// when the fold's group topology or digit parameters are malformed.
    pub fn for_group(
        schedule: &'a FoldSchedule,
        level: usize,
        group_index: usize,
        root_source: CommittedSourceContract,
    ) -> Result<Self, AkitaError> {
        let field_bits = root_source.decomposition().field_bits();
        let params = level_params(schedule, level)?;
        params.validate_group_topology()?;
        let group = params.groups().get(group_index).ok_or_else(|| {
            AkitaError::UnsupportedSchedule(format!("level {level} has no group {group_index}"))
        })?;
        let inner = group.profile.inner.digits;
        inner.validate(field_bits)?;
        group.profile.outer.digits.validate(field_bits)?;
        GadgetDigits::new(group.opening.log_basis_open, group.opening.num_digits_open)
            .validate(field_bits)?;
        let d_a = group.profile.inner.matrix.ring_dimension();
        let universal = HonestFoldPolicySpec::BalancedSignedDigit(
            BalancedSignedDigitFoldPolicy::universal(field_bits),
        );
        let (policy, num_claims, witness_norms) = if group_index + 1 != params.groups().len() {
            (
                universal,
                group.profile.group.num_polynomials(),
                FoldWitnessNorms::bounded(inner.log_basis, d_a),
            )
        } else if level == 0 {
            let source = group.profile.group;
            let source_len = checked::pow2(source.num_vars())
                .and_then(|len| len.checked_mul(source.num_polynomials()))
                .ok_or_else(|| AkitaError::InvalidSetup("source length overflow".into()))?;
            (
                root_source.class().honest_fold_policy(field_bits),
                source.num_polynomials(),
                root_source
                    .source_norms(inner.log_basis, inner.num_digits, d_a, source_len)?
                    .fold_witness,
            )
        } else {
            (
                universal,
                1,
                FoldWitnessNorms::bounded(inner.log_basis, d_a),
            )
        };
        Ok(Self {
            params,
            group,
            policy,
            challenge: group.opening.fold_challenge_config,
            num_claims,
            witness_norms,
        })
    }

    /// The level's scheduled parameters.
    #[must_use]
    pub const fn params(&self) -> &'a CommittedGroupParams {
        self.params
    }

    /// The group's honest-fold policy.
    #[must_use]
    pub const fn policy(&self) -> &HonestFoldPolicySpec {
        &self.policy
    }

    /// The group's scheduled parameters.
    #[must_use]
    pub const fn group(&self) -> &'a GroupOpenPhaseParams {
        self.group
    }

    /// The sizing query for `failure_target`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the response size overflows.
    pub fn query(
        &self,
        failure_target: FoldFailureTarget,
    ) -> Result<HonestFoldSizingQuery<'_>, AkitaError> {
        let group = self.group;
        let d_a = group.profile.inner.matrix.ring_dimension();
        HonestFoldSizingQuery::new(
            d_a,
            match group.opening.opening_method {
                OpeningMethod::EvaluationTrace => d_a,
                OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                } => challenge_subring_dimension,
            },
            self.num_claims,
            group.profile.blocks,
            self.params.witness_chunk.num_chunks,
            group.profile.inner.digits.num_digits,
            group.profile.inner.matrix.input_width(),
            self.witness_norms,
            group.opening.log_basis_open,
            &self.challenge,
            failure_target,
        )
    }

    /// The fold digit count the group's policy derives for `failure_target`.
    pub fn num_digits_fold(&self, failure_target: FoldFailureTarget) -> Result<usize, AkitaError> {
        self.policy.num_digits_fold(self.query(failure_target)?)
    }
}

/// The parameters of nonterminal fold `level` of `schedule`.
fn level_params(
    schedule: &FoldSchedule,
    level: usize,
) -> Result<&CommittedGroupParams, AkitaError> {
    match level.checked_sub(1) {
        None => Ok(&schedule.root.params),
        Some(index) => schedule
            .recursive_folds
            .get(index)
            .map(|fold| &fold.params)
            .ok_or_else(|| {
                AkitaError::UnsupportedSchedule("a masked level must be a nonterminal fold".into())
            }),
    }
}

/// A schedule that passed [`ZkOpeningSchedule::admit`], with its bound
/// [`ZkOpeningSchedule`]: the only input [`ResidualGeometry`](super::ResidualGeometry)
/// is built from.
#[derive(Clone, Copy, Debug)]
pub struct AdmittedZkSchedule<'a> {
    schedule: &'a FoldSchedule,
    zk: ZkOpeningSchedule,
}

impl<'a> AdmittedZkSchedule<'a> {
    /// Admit `schedule` via [`ZkOpeningSchedule::admit`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ZkOpeningSchedule::admit`].
    pub fn new(
        schedule: &'a FoldSchedule,
        root_source: CommittedSourceContract,
        claim_extension_degree: usize,
    ) -> Result<Self, AkitaError> {
        let zk = ZkOpeningSchedule::admit(schedule, root_source, claim_extension_degree)?;
        Ok(Self { schedule, zk })
    }

    /// Borrow the admitted [`FoldSchedule`].
    #[must_use]
    pub const fn schedule(self) -> &'a FoldSchedule {
        self.schedule
    }

    /// The admitted [`ZkOpeningSchedule`].
    #[must_use]
    pub const fn zk(self) -> ZkOpeningSchedule {
        self.zk
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sis::CommittedSourceClass;
    use crate::test_fixtures::sample_level_params;
    use crate::zk::ResidualGeometry;
    use crate::{
        BlockGeometry, DecompositionParams, FoldParams, GadgetDigits, InnerRoleParams,
        TailSegmentLayout, TerminalFoldParams, TerminalResponseShape,
    };

    fn synthetic_zk_schedule_for_topology_test() -> FoldSchedule {
        let lp = sample_level_params();
        let fold = FoldParams {
            params: lp.clone(),
            input_witness_len: 1024,
            output_witness_len: 1024,
        };
        let terminal = TerminalFoldParams {
            blocks: BlockGeometry::new(16, 16, 1),
            inner: InnerRoleParams::new(GadgetDigits::new(4, 1), lp.inner().matrix),
            fold: GadgetDigits::new(4, 3),
            fold_challenge_config: lp.fold_challenge_config(),
            response_shape: TerminalResponseShape {
                layout: TailSegmentLayout {
                    ring_dimension: lp.d_a(),
                    groups: Vec::new(),
                    logical_num_elems: 0,
                },
            },
            input_witness_len: 1024,
        };
        FoldSchedule {
            root_accumulated_setup_prefix_len: 0,
            root: fold.clone(),
            recursive_folds: vec![fold; 4],
            terminal,
            zk: Some(ZkOpeningSchedule::DEFAULT),
        }
    }

    #[test]
    fn empty_deserialized_fold_groups_return_invalid_setup_without_panicking() {
        let base = synthetic_zk_schedule_for_topology_test();
        let source = CommittedSourceContract::try_new(
            CommittedSourceClass::BalancedSignedDigit,
            DecompositionParams {
                log_basis: 4,
                log_commit_bound: 64,
                log_open_bound: Some(64),
            },
        )
        .expect("source contract");
        let cut = ZkOpeningSchedule::DEFAULT.cut_level() as usize;

        // Mutate serialized JSON to empty `groups.entries` at the root fold and
        // at the residual fold (`recursive_folds[cut]`).
        let mut root_empty_json = serde_json::to_value(&base).expect("serialize schedule");
        root_empty_json["root"]["params"]["groups"]["entries"] = serde_json::json!([]);
        let root_empty: FoldSchedule =
            serde_json::from_value(root_empty_json).expect("deserialize empty root groups");

        let mut residual_empty_json = serde_json::to_value(&base).expect("serialize schedule");
        residual_empty_json["recursive_folds"][cut]["params"]["groups"]["entries"] =
            serde_json::json!([]);
        let residual_empty: FoldSchedule =
            serde_json::from_value(residual_empty_json).expect("deserialize empty residual groups");

        for (label, malformed, sizing_level) in [
            ("root", &root_empty, 0usize),
            ("residual", &residual_empty, cut + 1),
        ] {
            let admit = std::panic::catch_unwind(|| ZkOpeningSchedule::admit(malformed, source, 1));
            assert!(
                matches!(admit, Ok(Err(AkitaError::InvalidSetup(_)))),
                "{label}: ZkOpeningSchedule::admit must return Err(InvalidSetup), got {admit:?}"
            );

            let admitted =
                std::panic::catch_unwind(|| AdmittedZkSchedule::new(malformed, source, 1));
            assert!(
                matches!(admitted, Ok(Err(AkitaError::InvalidSetup(_)))),
                "{label}: AdmittedZkSchedule::new must return Err(InvalidSetup), got {admitted:?}"
            );

            let residual = std::panic::catch_unwind(|| {
                AdmittedZkSchedule::new(malformed, source, 1)
                    .and_then(|adm| ResidualGeometry::new(adm, 64))
            });
            assert!(
                matches!(residual, Ok(Err(AkitaError::InvalidSetup(_)))),
                "{label}: ResidualGeometry path must return Err(InvalidSetup), got {residual:?}"
            );

            let sizing = std::panic::catch_unwind(|| {
                MaskedFoldSizing::new(malformed, sizing_level, source).map(|_| ())
            });
            assert!(
                matches!(sizing, Ok(Err(AkitaError::InvalidSetup(_)))),
                "{label}: MaskedFoldSizing::new must return Err(InvalidSetup), got {sizing:?}"
            );

            let sizing_group = std::panic::catch_unwind(|| {
                MaskedFoldSizing::for_group(malformed, sizing_level, 0, source).map(|_| ())
            });
            assert!(
                matches!(sizing_group, Ok(Err(AkitaError::InvalidSetup(_)))),
                "{label}: MaskedFoldSizing::for_group must return Err(InvalidSetup), got {sizing_group:?}"
            );

            let eval_blinding_result = std::panic::catch_unwind(|| {
                let params = if sizing_level == 0 {
                    &malformed.root.params
                } else {
                    &malformed.recursive_folds[sizing_level - 1].params
                };
                eval_blinding_cols(params)
            });
            assert!(
                matches!(eval_blinding_result, Ok(Err(AkitaError::InvalidSetup(_)))),
                "{label}: eval_blinding_cols must return Err(InvalidSetup), got {eval_blinding_result:?}"
            );
        }
    }

    fn admissible_synthetic_zk_schedule_for_config(
        config: AkitaZkConfig,
        residual_rank: usize,
        residual_inner_width: usize,
    ) -> (FoldSchedule, CommittedSourceContract) {
        let modulus = crate::SisModulusProfileId::Q128Offset6A23801F;
        let ring_dim = config.residual_ring_dimension();
        let challenge = SparseChallengeConfig::production_for_ring_dim(ring_dim)
            .expect("production challenge for configured ring_dim");
        let source = CommittedSourceContract::try_new(
            CommittedSourceClass::BalancedSignedDigit,
            DecompositionParams {
                log_basis: MASKED_LOG_BASIS,
                log_commit_bound: 64,
                log_open_bound: Some(128),
            },
        )
        .expect("valid source contract");

        let mut masked_lp = CommittedGroupParams::params_only(
            modulus,
            ring_dim,
            MASKED_LOG_BASIS,
            16,
            16,
            16,
            challenge,
        )
        .with_decomp(16, 32, 1, 2, 2)
        .expect("masked level params");
        masked_lp.own_group_mut().profile.group = crate::PolynomialGroupLayout::singleton(12);
        masked_lp.own_group_mut().profile.blinding_cols =
            outer_blinding_cols(masked_lp.own_group()).expect("masked B randomness");
        masked_lp.eval_blinding_cols = eval_blinding_cols(&masked_lp).expect("masked D randomness");
        let masked_fold = FoldParams {
            params: masked_lp,
            input_witness_len: 4096,
            output_witness_len: 4096,
        };

        let mut residual_lp = CommittedGroupParams::params_only(
            modulus,
            ring_dim,
            BLINDING_LOG_BASIS,
            residual_rank,
            residual_rank,
            residual_rank,
            challenge,
        )
        .with_decomp(residual_inner_width, 32, 1, 2, 2)
        .expect("residual level params");
        residual_lp.payload_mode = CommitmentPayloadMode::Raw;
        residual_lp.own_group_mut().profile.outer_slice_count = CommitmentSliceCount::ONE;
        residual_lp.own_group_mut().profile.inner.digits.log_basis = MASKED_LOG_BASIS;
        residual_lp.own_group_mut().profile.blinding_cols =
            outer_blinding_cols(residual_lp.own_group()).expect("residual B randomness");
        residual_lp.eval_blinding_cols = 0;
        let residual_fold = FoldParams {
            params: residual_lp.clone(),
            input_witness_len: 4096,
            output_witness_len: 4096,
        };

        let terminal = TerminalFoldParams {
            blocks: BlockGeometry::new(16, 16, 1),
            inner: InnerRoleParams::new(GadgetDigits::new(4, 1), residual_lp.inner().matrix),
            fold: GadgetDigits::new(4, 3),
            fold_challenge_config: challenge,
            response_shape: TerminalResponseShape {
                layout: TailSegmentLayout {
                    ring_dimension: ring_dim,
                    groups: Vec::new(),
                    logical_num_elems: 0,
                },
            },
            input_witness_len: 4096,
        };

        let zk = ZkOpeningSchedule::from_config(config);
        let mut recursive_folds = vec![masked_fold.clone(); config.cut_level() as usize];
        recursive_folds.push(residual_fold);
        let mut schedule = FoldSchedule {
            root_accumulated_setup_prefix_len: 0,
            root: masked_fold,
            recursive_folds,
            terminal,
            zk: Some(zk),
        };
        let target = zk.fold_failure_target(1).expect("one-shot fold target");
        let root_digits = MaskedFoldSizing::new(&schedule, 0, source)
            .expect("root sizing")
            .num_digits_fold(target)
            .expect("root fold digits");
        schedule.root.params.own_group_mut().opening.num_digits_fold = root_digits;
        for level in 1..=(config.cut_level() as usize) {
            let digits = MaskedFoldSizing::new(&schedule, level, source)
                .expect("recursive sizing")
                .num_digits_fold(target)
                .expect("recursive fold digits");
            schedule.recursive_folds[level - 1]
                .params
                .own_group_mut()
                .opening
                .num_digits_fold = digits;
        }
        (schedule, source)
    }

    fn admissible_synthetic_zk_schedule() -> (FoldSchedule, CommittedSourceContract) {
        let (schedule, source) =
            admissible_synthetic_zk_schedule_for_config(AkitaZkConfig::DEFAULT, 32, 16);
        let admitted = AdmittedZkSchedule::new(&schedule, source, 1)
            .expect("synthetic ZK schedule must pass admission before mutation");
        ResidualGeometry::new(admitted, source.decomposition().field_bits())
            .expect("synthetic ZK schedule must build residual geometry");
        (schedule, source)
    }

    #[test]
    fn admits_d512_residual_schedule_and_enforces_rank_at_least_two() {
        let cfg = AkitaZkConfig::new(3, 7, 80, 512).unwrap();
        // Width 4 at d = 512 has raw sigma-binding rank 1, but admission
        // requires residual Module-SIS rank >= 2.
        let (rank2_schedule, source) = admissible_synthetic_zk_schedule_for_config(cfg, 2, 4);
        let admitted =
            AdmittedZkSchedule::new(&rank2_schedule, source, 1).expect("d=512 rank-2 must admit");
        let geometry = ResidualGeometry::new(admitted, source.decomposition().field_bits())
            .expect("d=512 residual geometry");
        assert_eq!(geometry.config, cfg);
        assert_eq!(geometry.profile.inner.matrix.ring_dimension(), 512);
        assert_eq!(geometry.profile.outer.matrix.ring_dimension(), 512);
        assert_eq!(geometry.profile.inner.matrix.output_rank(), 2);
        assert_eq!(geometry.profile.outer.matrix.output_rank(), 2);
        assert_eq!(geometry.commitment_len().unwrap(), 1024);

        let (rank1_schedule, _) = admissible_synthetic_zk_schedule_for_config(cfg, 1, 4);
        let err = ZkOpeningSchedule::admit(&rank1_schedule, source, 1)
            .expect_err("rank-1 residual at d=512 must be rejected");
        assert!(
            matches!(err, AkitaError::InvalidSetup(ref msg) if msg.contains("Σ-binding rank 2")),
            "expected Σ-binding rank 2 rejection, got {err:?}"
        );
    }

    #[test]
    fn malformed_deserialized_gadget_digits_return_invalid_setup_without_panicking() {
        let (base, source) = admissible_synthetic_zk_schedule();
        let cut = ZkOpeningSchedule::DEFAULT.cut_level() as usize;
        let target = ZkOpeningSchedule::DEFAULT
            .fold_failure_target(1)
            .expect("one-shot fold target");

        // 1. Masked recursive fold with canonical groups and inner `log_basis = 129`.
        let mut bad_inner_json = serde_json::to_value(&base).expect("serialize schedule");
        bad_inner_json["recursive_folds"][0]["params"]["groups"]["entries"][0]["profile"]
            ["inner"]["digits"]["log_basis"] = serde_json::json!(129);
        let bad_inner: FoldSchedule =
            serde_json::from_value(bad_inner_json).expect("deserialize bad masked inner basis");

        let admit = std::panic::catch_unwind(|| ZkOpeningSchedule::admit(&bad_inner, source, 1));
        assert!(
            matches!(admit, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked inner log_basis=129: ZkOpeningSchedule::admit must return Err(InvalidSetup), got {admit:?}"
        );
        let admitted = std::panic::catch_unwind(|| AdmittedZkSchedule::new(&bad_inner, source, 1));
        assert!(
            matches!(admitted, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked inner log_basis=129: AdmittedZkSchedule::new must return Err(InvalidSetup), got {admitted:?}"
        );
        let sizing =
            std::panic::catch_unwind(|| MaskedFoldSizing::new(&bad_inner, 1, source).map(|_| ()));
        assert!(
            matches!(sizing, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked inner log_basis=129: MaskedFoldSizing::new must return Err(InvalidSetup), got {sizing:?}"
        );
        let sizing_group = std::panic::catch_unwind(|| {
            MaskedFoldSizing::for_group(&bad_inner, 1, 0, source).map(|_| ())
        });
        assert!(
            matches!(sizing_group, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked inner log_basis=129: MaskedFoldSizing::for_group must return Err(InvalidSetup), got {sizing_group:?}"
        );

        // 2. Masked fold with opening `log_basis_open = 128`.
        let mut bad_open_json = serde_json::to_value(&base).expect("serialize schedule");
        bad_open_json["recursive_folds"][0]["params"]["groups"]["entries"][0]["opening"]
            ["log_basis_open"] = serde_json::json!(128);
        let bad_open: FoldSchedule =
            serde_json::from_value(bad_open_json).expect("deserialize bad masked open basis");

        let open_sizing = std::panic::catch_unwind(|| {
            MaskedFoldSizing::new(&bad_open, 1, source).and_then(|s| s.num_digits_fold(target))
        });
        assert!(
            matches!(open_sizing, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked open log_basis=128: MaskedFoldSizing::new must return Err(InvalidSetup), got {open_sizing:?}"
        );
        let open_sizing_group = std::panic::catch_unwind(|| {
            MaskedFoldSizing::for_group(&bad_open, 1, 0, source)
                .and_then(|s| s.num_digits_fold(target))
        });
        assert!(
            matches!(open_sizing_group, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked open log_basis=128: MaskedFoldSizing::for_group must return Err(InvalidSetup), got {open_sizing_group:?}"
        );

        // 3. Residual fold (`recursive_folds[cut]`) with inner `log_basis = 129`,
        // which exceeds `cut_witness_log_basis` yet has no valid signed-digit kernel.
        let mut bad_residual_json = serde_json::to_value(&base).expect("serialize schedule");
        bad_residual_json["recursive_folds"][cut]["params"]["groups"]["entries"][0]["profile"]
            ["inner"]["digits"]["log_basis"] = serde_json::json!(129);
        let bad_residual: FoldSchedule = serde_json::from_value(bad_residual_json)
            .expect("deserialize bad residual inner basis");

        let residual_admit =
            std::panic::catch_unwind(|| ZkOpeningSchedule::admit(&bad_residual, source, 1));
        assert!(
            matches!(residual_admit, Ok(Err(AkitaError::InvalidSetup(_)))),
            "residual inner log_basis=129: ZkOpeningSchedule::admit must return Err(InvalidSetup), got {residual_admit:?}"
        );
        let residual_admitted =
            std::panic::catch_unwind(|| AdmittedZkSchedule::new(&bad_residual, source, 1));
        assert!(
            matches!(residual_admitted, Ok(Err(AkitaError::InvalidSetup(_)))),
            "residual inner log_basis=129: AdmittedZkSchedule::new must return Err(InvalidSetup), got {residual_admitted:?}"
        );
    }
}
