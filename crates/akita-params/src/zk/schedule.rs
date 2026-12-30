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
//! admission runs it on every zero-knowledge row, and the planner runs it on
//! every schedule it returns.

use super::{
    eval_blinding_cols, masked_digit_fold_sizing, outer_blinding_cols, AkitaZkConfig, ZkLevel,
};
use crate::sis::{
    CommittedSourceContract, FoldFailureTarget, HonestFoldPolicy, HonestFoldSizingQuery,
};
use crate::{
    CommitmentPayloadMode, CommitmentSliceCount, CommittedGroupParams, FoldSchedule, GadgetDigits,
    GroupOpenPhaseParams, InnerCommitSecurityRoute, OpeningMethod,
};
use akita_error::{checked, AkitaError};

/// Base-two logarithm of the open basis the masked stage checks assume
/// (b = 8: no Stage-1 product stages).
pub const MASKED_LOG_BASIS: u32 = 3;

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
    /// (`cut_level = 3, D = 7, d = 128`).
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
    /// - every group of a masked level, frozen groups included, uses the ℓ∞
    ///   route and open basis `b = 8`, and the level uses the quotient
    ///   relation, one witness chunk, and exactly [`eval_blinding_cols`] for
    ///   its D image;
    /// - every group a masked level folds has at least the fold digits its
    ///   sizing inputs derive for [`Self::fold_failure_target`], and
    ///   its B slices carry [`outer_blinding_cols`] when carrying witness data
    ///   (zero for a setup prefix);
    /// - the level after the cut opens at [`super::BLINDING_LOG_BASIS`] in
    ///   one outer slice with a raw payload, carries [`outer_blinding_cols`] B
    ///   columns (`r_res`) and no D randomness, takes `w_k` in one inner digit
    ///   plane whose alphabet covers the cut level's outgoing witness alphabet
    ///   (`witness_log_basis`) on the ℓ∞ route, and both `A_res` and `[B_a | B′_a]`
    ///   meet `config.residual_sigma_binding_min_rank(...)` (at least rank 2);
    /// - every group of every later level carries no randomness.
    ///
    /// [`ZkLevel`] holds the per-level rules (open basis, setup prefix, one
    /// inner plane, failure target), which the planner also reads.
    ///
    /// # Preconditions
    ///
    /// `admit` adds the zero-knowledge rules to a schedule that already
    /// passed the catalog audit, and it does not repeat that audit:
    ///
    /// - [`FoldSchedule::validate_nonterminal_opening_execution`], which
    ///   allows precommitted groups only at the root and audits every matrix;
    /// - the B and D matrix widths, which must include the randomness columns
    ///   `admit` counts. They also depend on the row's claim count, which the
    ///   schedule does not record.
    ///
    /// Catalog admission runs the audit before `admit`, and the planner
    /// builds its schedules from audited parameters. Admit a deserialized
    /// schedule for proving or verification only through a validated catalog
    /// row.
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
        if !super::supported_claim_field(modulus, claim_extension_degree) {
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
            let rule = ZkLevel::at(Some(zk), level, witness_group_count(params))?;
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
            if params.setup_prefix().is_some() && !rule.allows_setup_prefix() {
                return Err(invalid(
                    "cannot consume a setup prefix at a forbidden zero-knowledge cut boundary",
                ));
            }
            if let Some(log_basis) = rule.open_log_basis() {
                if params
                    .groups()
                    .iter()
                    .any(|group| group.opening.log_basis_open != log_basis)
                {
                    return Err(invalid(&format!(
                        "opens a group at a basis other than {}",
                        1u32 << log_basis
                    )));
                }
            }
            if level > 0 && rule.commits_predecessor_in_one_plane() {
                validate_single_plane_predecessor_alphabet(
                    params.own_group().profile.inner.digits,
                    level_params(schedule, level - 1)?.witness_log_basis(),
                    field_bits,
                    if rule.opens_residual() {
                        "w_k"
                    } else {
                        "masked witness"
                    },
                )
                .map_err(|what| invalid(&what))?;
            }
            let own_index = params.groups().len() - 1;
            let expected_d = match rule {
                ZkLevel::Masked { target, .. } => {
                    if params.groups().iter().any(|group| {
                        !matches!(
                            group.profile.inner.matrix.security_route(),
                            InnerCommitSecurityRoute::Linf(_)
                        )
                    }) {
                        return Err(invalid("is masked on an L2 route"));
                    }
                    if params.ring_relation_mode.is_reduced_evaluation() {
                        return Err(invalid("is masked under reduced evaluation"));
                    }
                    if params.witness_chunk.num_chunks != 1 {
                        return Err(invalid("is masked across several witness chunks"));
                    }
                    for (index, group) in params.groups().iter().enumerate() {
                        let required =
                            required_fold_digits(params, level, index, root_source, target)?;
                        GadgetDigits::new(
                            group.opening.log_basis_open,
                            group.opening.num_digits_fold,
                        )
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
                }
                ZkLevel::AfterCut(config) => {
                    if params.source_encoding
                        != crate::CommittedSourceEncoding::CanonicalCoefficientTable
                    {
                        return Err(invalid(
                            "must commit to canonical residual witness coefficients",
                        ));
                    }
                    let own = params.own_group();
                    // The cut successor: its own group is the residual
                    // commitment to w_k, hidden by r_res, which the
                    // Σ-protocol consumes at the residual alphabet; the level
                    // itself is never folded.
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
                    // The transport windows store both s and −s in i8.
                    if [cut_witness_log_basis, own.profile.outer.digits.log_basis]
                        .into_iter()
                        .any(|log| {
                            crate::balanced_signed_digit_abs_bound(log).is_none_or(|bound| {
                                bound > u64::from(super::transport::MAX_WITNESS_COEFF)
                            })
                        })
                    {
                        return Err(invalid("residual digits exceed the transport alphabet"));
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
                    residual_binding(own, config).map_err(|what| invalid(&what))?;
                    continue;
                }
                ZkLevel::Clear => {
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
                }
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
/// the ℓ∞ route and meet the schedule's Σ-binding rank floor.
///
/// The planner must choose both ranks before setup knows the pad layout.
/// The floor covers the usual response sizes so planning can select a usable
/// row. Setup must still check both fixed ranks against the actual response
/// bound once the pad layout is known.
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
fn witness_group_count(params: &CommittedGroupParams) -> usize {
    params
        .groups()
        .iter()
        .filter(|group| group.setup_natural_len.is_none())
        .count()
}

/// The fold digits group `group_index` of masked fold `level` needs to meet
/// `failure_target`, read from its scheduled parameters.
///
/// - The root's own group is sized by the root's source contract.
/// - A recursive level's own group holds the balanced digits of the previous
///   witness.
/// - A preceding group (a setup prefix or a precommitted group) is sized by
///   the universal balanced policy on its own inner digit alphabet.
///
/// The caller validates the level's group topology first.
fn required_fold_digits(
    params: &CommittedGroupParams,
    level: usize,
    group_index: usize,
    root_source: CommittedSourceContract,
    failure_target: FoldFailureTarget,
) -> Result<usize, AkitaError> {
    let field_bits = root_source.decomposition().field_bits();
    let group = params.groups().get(group_index).ok_or_else(|| {
        AkitaError::UnsupportedSchedule(format!("level {level} has no group {group_index}"))
    })?;
    let inner = group.profile.inner.digits;
    inner.validate(field_bits)?;
    group.profile.outer.digits.validate(field_bits)?;
    GadgetDigits::new(group.opening.log_basis_open, group.opening.num_digits_open)
        .validate(field_bits)?;
    let d_a = group.profile.inner.matrix.ring_dimension();
    let ((policy, witness_norms), num_claims) = if group_index + 1 != params.groups().len() {
        (
            masked_digit_fold_sizing(field_bits, inner.log_basis, d_a),
            group.profile.group.num_polynomials(),
        )
    } else if level == 0 {
        let source = group.profile.group;
        let source_len = checked::pow2(source.num_vars())
            .and_then(|len| len.checked_mul(source.num_polynomials()))
            .ok_or_else(|| AkitaError::InvalidSetup("source length overflow".into()))?;
        (
            (
                root_source.class().honest_fold_policy(field_bits),
                root_source
                    .source_norms(inner.log_basis, inner.num_digits, d_a, source_len)?
                    .fold_witness,
            ),
            source.num_polynomials(),
        )
    } else {
        (
            masked_digit_fold_sizing(field_bits, inner.log_basis, d_a),
            1,
        )
    };
    let query = HonestFoldSizingQuery::new(
        d_a,
        match group.opening.opening_method {
            OpeningMethod::EvaluationTrace => d_a,
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
        },
        num_claims,
        group.profile.blocks,
        params.witness_chunk.num_chunks,
        group.profile.inner.digits.num_digits,
        group.profile.inner.matrix.input_width(),
        witness_norms,
        group.opening.log_basis_open,
        &group.opening.fold_challenge_config,
        failure_target,
    )?;
    policy.num_digits_fold(query)
}

/// The parameters of nonterminal fold `level` of `schedule`.
pub(super) fn level_params(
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
    use crate::zk::BLINDING_LOG_BASIS;
    use crate::{
        BlockGeometry, DecompositionParams, FoldParams, GadgetDigits, InnerRoleParams,
        TailSegmentLayout, TerminalFoldParams, TerminalResponseShape,
    };
    use akita_challenges::SparseChallengeConfig;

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
            let admitted = AdmittedZkSchedule::new(malformed, source, 1);
            assert!(
                matches!(admitted, Err(AkitaError::InvalidSetup(_))),
                "{label}: AdmittedZkSchedule::new must return Err(InvalidSetup), got {admitted:?}"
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
        let root_digits = required_fold_digits(&schedule.root.params, 0, 0, source, target)
            .expect("root fold digits");
        schedule.root.params.own_group_mut().opening.num_digits_fold = root_digits;
        for level in 1..=(config.cut_level() as usize) {
            let digits = required_fold_digits(
                &schedule.recursive_folds[level - 1].params,
                level,
                0,
                source,
                target,
            )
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
        ResidualGeometry::new(admitted)
            .expect("synthetic ZK schedule must build residual geometry");
        (schedule, source)
    }

    #[test]
    fn admit_rejects_a_masked_frozen_group_on_an_l2_route() {
        use crate::sis::{
            sis_l2_table_key_for_collision_sq, InnerCommitMatrixParams, PhysicalL2NormProofShape,
            SisL2TableDigest, DEFAULT_SIS_SECURITY_POLICY,
        };

        let (mut schedule, source) = admissible_synthetic_zk_schedule();
        let mut frozen = *schedule.root.params.own_group();
        let inner = frozen.profile.inner.matrix;
        let table_key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            inner.sis_modulus_profile(),
            u32::try_from(inner.ring_dimension()).expect("ring dimension fits u32"),
            1u128 << 50,
        )
        .expect("generated L2 key");
        frozen.profile.inner.matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
            table_key,
            inner.input_width(),
            1u128 << 30,
            PhysicalL2NormProofShape::Direct {
                physical_response_len: inner.input_width() * inner.ring_dimension(),
            },
        )
        .expect("L2 matrix");
        schedule
            .root
            .params
            .insert_precommitted_group(frozen)
            .expect("insert precommitted group");
        let err = ZkOpeningSchedule::admit(&schedule, source, 1)
            .expect_err("a masked frozen group must use the ℓ∞ route");
        assert!(
            matches!(err, AkitaError::InvalidSetup(ref msg) if msg.contains("level 0 is masked on an L2 route")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn admits_d512_residual_schedule_and_enforces_rank_at_least_two() {
        let cfg = AkitaZkConfig::new(3, 7, 512).unwrap();
        // Width 4 at d = 512 has raw sigma-binding rank 1, but admission
        // requires residual Module-SIS rank >= 2.
        let (rank2_schedule, source) = admissible_synthetic_zk_schedule_for_config(cfg, 2, 4);
        let admitted =
            AdmittedZkSchedule::new(&rank2_schedule, source, 1).expect("d=512 rank-2 must admit");
        let geometry = ResidualGeometry::new(admitted).expect("d=512 residual geometry");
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
        let admitted = AdmittedZkSchedule::new(&bad_inner, source, 1);
        assert!(
            matches!(admitted, Err(AkitaError::InvalidSetup(_))),
            "masked inner log_basis=129: AdmittedZkSchedule::new must return Err(InvalidSetup), got {admitted:?}"
        );
        let sizing = std::panic::catch_unwind(|| {
            required_fold_digits(&bad_inner.recursive_folds[0].params, 1, 0, source, target)
        });
        assert!(
            matches!(sizing, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked inner log_basis=129: required_fold_digits must return Err(InvalidSetup), got {sizing:?}"
        );

        // 2. Masked fold with opening `log_basis_open = 128`.
        let mut bad_open_json = serde_json::to_value(&base).expect("serialize schedule");
        bad_open_json["recursive_folds"][0]["params"]["groups"]["entries"][0]["opening"]
            ["log_basis_open"] = serde_json::json!(128);
        let bad_open: FoldSchedule =
            serde_json::from_value(bad_open_json).expect("deserialize bad masked open basis");

        let open_admit =
            std::panic::catch_unwind(|| ZkOpeningSchedule::admit(&bad_open, source, 1));
        assert!(
            matches!(open_admit, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked open log_basis=128: ZkOpeningSchedule::admit must return Err(InvalidSetup), got {open_admit:?}"
        );
        let open_sizing = std::panic::catch_unwind(|| {
            required_fold_digits(&bad_open.recursive_folds[0].params, 1, 0, source, target)
        });
        assert!(
            matches!(open_sizing, Ok(Err(AkitaError::InvalidSetup(_)))),
            "masked open log_basis=128: required_fold_digits must return Err(InvalidSetup), got {open_sizing:?}"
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
        let residual_admitted = AdmittedZkSchedule::new(&bad_residual, source, 1);
        assert!(
            matches!(residual_admitted, Err(AkitaError::InvalidSetup(_))),
            "residual inner log_basis=129: AdmittedZkSchedule::new must return Err(InvalidSetup), got {residual_admitted:?}"
        );
    }
}
