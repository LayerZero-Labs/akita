use super::*;

pub(crate) use akita_schedules::planner_support::planned_next_witness_len;
use akita_schedules::planner_support::{
    projected_collision_role_price, selective_l2_inner_matrix, sis_key_at_dimension,
    SelectiveL2CandidateGeometry,
};

pub(crate) struct AbCommitmentCandidateRequest<'a> {
    pub(crate) policy: &'a PlannerPolicy,
    pub(crate) fold_policy: &'a dyn HonestFoldPolicy,
    pub(crate) ring_challenge_cfg: &'a SparseChallengeConfig,
    pub(crate) challenge_dimension: usize,
    pub(crate) dimensions: CommitmentRingDims,
    pub(crate) payload_mode: akita_params::CommitmentPayloadMode,
    pub(crate) num_claims: usize,
    pub(crate) num_live_ring_elements_per_claim: usize,
    pub(crate) num_live_blocks: usize,
    pub(crate) num_positions_per_block: usize,
    pub(crate) num_chunks: usize,
    pub(crate) num_inner_digit_planes: usize,
    pub(crate) outer_slice_count: akita_params::CommitmentSliceCount,
    pub(crate) witness_norms: FoldWitnessNorms,
    pub(crate) log_basis_open: u32,
    pub(crate) width_s: usize,
    pub(crate) num_digits_outer: usize,
    /// Optional typed-model cap for the Linf response. The universal policy
    /// remains the dominance guard.
    pub(crate) modeled_linf_cap: Option<u128>,
    pub(crate) masking: LevelMasking,
}

/// How a planned fold level sits relative to a zero-knowledge cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LevelMasking {
    Clear,
    /// The level's witness-carrying B slices and its D image carry hiding
    /// randomness, every group's fold response is one-shot and sized for the
    /// carried target, and it uses the ℓ∞ route, the quotient relation, and
    /// base 8. A setup prefix it consumes (when allowed by
    /// [`akita_params::AkitaZkConfig::allows_setup_prefix_at`]) is public and
    /// carries no randomness.
    Masked {
        target: FoldFailureTarget,
        allows_setup_prefix: bool,
    },
    /// The clear level after the cut: it opens the residual commitment
    /// (`d_A = d_B = config.residual_ring_dimension()`, one outer slice, base
    /// 16, hidden by `r_res`, Σ-binding for `config.response_digits()`) and
    /// consumes no setup prefix, so the cut runs no Stage 3.
    AfterCut(akita_params::AkitaZkConfig),
}

impl LevelMasking {
    /// The masking of fold `level` under `zk`, folding `witness_groups`
    /// groups that carry witness data.
    pub(crate) fn at(
        zk: Option<akita_params::zk::ZkOpeningSchedule>,
        level: usize,
        witness_groups: usize,
    ) -> Result<Self, AkitaError> {
        Ok(match zk {
            Some(zk) if zk.masks(level) => Self::Masked {
                target: zk.fold_failure_target(witness_groups)?,
                allows_setup_prefix: zk.config().allows_setup_prefix_at(level),
            },
            Some(zk) if level == zk.cut_level() as usize + 1 => Self::AfterCut(zk.config()),
            _ => Self::Clear,
        })
    }

    pub(crate) const fn hiding(self) -> bool {
        matches!(self, Self::Masked { .. })
    }

    pub(crate) const fn allows_setup_prefix(self) -> bool {
        match self {
            Self::Clear => true,
            Self::Masked {
                allows_setup_prefix,
                ..
            } => allows_setup_prefix,
            Self::AfterCut(_) => false,
        }
    }

    pub(crate) const fn residual_config(self) -> Option<akita_params::AkitaZkConfig> {
        match self {
            Self::AfterCut(config) => Some(config),
            Self::Clear | Self::Masked { .. } => None,
        }
    }

    pub(crate) const fn opens_residual(self) -> bool {
        self.residual_config().is_some()
    }

    /// Whether the level may end the schedule: a masked level's witness and
    /// the residual commitment's opening must be folded, never sent.
    pub(crate) const fn allows_terminal(self) -> bool {
        matches!(self, Self::Clear)
    }

    /// Whether the commitment this level consumes carries B hiding
    /// randomness: every masked level's, and at the level after the cut the
    /// residual commitment's `r_res`, at the residual alphabet.
    pub(crate) const fn hides_outer(self) -> bool {
        matches!(self, Self::Masked { .. } | Self::AfterCut(_))
    }

    pub(crate) const fn failure_target(self) -> FoldFailureTarget {
        match self {
            Self::Clear | Self::AfterCut(_) => FoldFailureTarget::PerAttempt,
            Self::Masked { target, .. } => target,
        }
    }
}

pub(crate) struct AbCommitmentCandidate {
    pub(crate) num_digits_fold: usize,
    pub(crate) inner_commit_matrix: InnerCommitMatrixParams,
    pub(crate) outer_commit_matrix: OuterCommitMatrixParams,
    /// Hiding-randomness columns appended to every B slice.
    pub(crate) outer_blinding_cols: usize,
}

pub(super) struct InnerCommitmentCandidateRequest<'a> {
    pub(super) policy: &'a PlannerPolicy,
    pub(super) fold_policy: &'a dyn HonestFoldPolicy,
    pub(super) ring_challenge_cfg: &'a SparseChallengeConfig,
    pub(super) challenge_dimension: usize,
    pub(super) dimensions: CommitmentRingDims,
    pub(super) num_claims: usize,
    pub(super) num_live_ring_elements_per_claim: usize,
    pub(super) num_live_blocks: usize,
    pub(super) num_positions_per_block: usize,
    pub(super) num_chunks: usize,
    pub(super) num_inner_digit_planes: usize,
    pub(super) witness_norms: FoldWitnessNorms,
    pub(super) log_basis_open: u32,
    pub(super) width_s: usize,
    /// Optional per-attempt typed-model cap for the Linf response.
    pub(super) modeled_linf_cap: Option<u128>,
    pub(super) masking: LevelMasking,
}

pub(super) struct InnerCommitmentCandidate {
    pub(super) num_digits_fold: usize,
    pub(super) inner_commit_matrix: InnerCommitMatrixParams,
}

pub(super) struct OuterCommitmentCandidateRequest<'a> {
    policy: &'a PlannerPolicy,
    dimensions: CommitmentRingDims,
    payload_mode: akita_params::CommitmentPayloadMode,
    num_claims: usize,
    num_live_blocks: usize,
    outer_slice_count: akita_params::CommitmentSliceCount,
    log_basis_open: u32,
    num_digits_outer: usize,
    inner_output_rank: usize,
    hiding: bool,
    /// The residual commitment after a zero-knowledge cut: B is priced at its
    /// Σ-binding rank for this [`akita_params::AkitaZkConfig`] too.
    sigma_binding: Option<akita_params::AkitaZkConfig>,
}

/// Hiding-randomness columns for an image of `rows` rings of `ring_dim`
/// coefficients, drawn from the balanced `2^log_basis` alphabet.
fn hiding_columns(
    rows: usize,
    ring_dim: usize,
    modulus: akita_params::SisModulusProfileId,
    log_basis: u32,
) -> Result<usize, AkitaError> {
    akita_params::zk::blinding_cols_for(
        akita_params::zk::HiddenImage {
            rows,
            ring_dim,
            modulus,
            hidden: akita_params::zk::HiddenRows::None,
        },
        akita_params::zk::DigitAlphabet { log_basis },
    )
}

/// `key`'s matrix of `width` columns at the larger of its SIS floor and its
/// Σ-binding rank for `config`, or `None` if no rank binds.
fn sigma_bound_linf_matrix<M>(
    key: akita_params::SisTableKey,
    width: usize,
    floor_rank: usize,
    config: akita_params::AkitaZkConfig,
    build: impl Fn(akita_params::SisTableKey, usize, usize) -> Result<M, AkitaError>,
) -> Result<Option<M>, AkitaError> {
    let Some(binding) = config.residual_sigma_binding_min_rank(
        key.modulus_profile,
        key.ring_dimension as usize,
        width,
    ) else {
        return Ok(None);
    };
    Ok(build(key, floor_rank.max(binding), width).ok())
}

/// The residual commitment's A matrix (the level after the cut) at its
/// Σ-binding rank for `config`. Only the ℓ∞ route prices it: a residual on
/// the ℓ2 route is not a candidate.
pub(crate) fn sigma_bound_inner_matrix(
    matrix: InnerCommitMatrixParams,
    config: akita_params::AkitaZkConfig,
) -> Result<Option<InnerCommitMatrixParams>, AkitaError> {
    let akita_params::InnerCommitSecurityRoute::Linf(key) = matrix.security_route() else {
        return Ok(None);
    };
    sigma_bound_linf_matrix(
        key,
        matrix.input_width(),
        matrix.output_rank(),
        config,
        |key, rank, width| {
            InnerCommitMatrixParams::try_new(
                key.policy,
                key.table_digest,
                key.modulus_profile,
                rank,
                width,
                key.coeff_linf_bound,
                key.ring_dimension as usize,
            )
        },
    )
}

/// Price one commitment matrix together with its hiding randomness.
///
/// The randomness width depends on the image rank, and the rank on the
/// widened input width, so the two are iterated to their joint fixed point
/// from zero randomness. Both maps are nondecreasing, so the sequence only
/// grows; a few rounds suffice for every supported table. Returns `None` when
/// pricing fails or no fixed point is reached.
pub(crate) fn price_with_hiding_randomness<M>(
    hiding: bool,
    message_width: usize,
    ring_dim: usize,
    modulus: akita_params::SisModulusProfileId,
    log_basis: u32,
    price: impl Fn(usize) -> Option<M>,
    output_rank: impl Fn(&M) -> usize,
) -> Result<Option<(M, usize)>, AkitaError> {
    const MAX_ROUNDS: usize = 8;
    let mut randomness = 0usize;
    for _ in 0..MAX_ROUNDS {
        let Some(width) = message_width.checked_add(randomness) else {
            return Ok(None);
        };
        let Some(matrix) = price(width) else {
            return Ok(None);
        };
        if !hiding {
            return Ok(Some((matrix, 0)));
        }
        let needed = hiding_columns(output_rank(&matrix), ring_dim, modulus, log_basis)?;
        if needed == randomness {
            return Ok(Some((matrix, randomness)));
        }
        randomness = needed;
    }
    Ok(None)
}

/// Derive the one physical B matrix and complete logical B source after the
/// route-specific A rank is known.
pub(super) fn derive_outer_commitment_candidate(
    request: OuterCommitmentCandidateRequest<'_>,
) -> Result<Option<(OuterCommitMatrixParams, usize)>, AkitaError> {
    let OuterCommitmentCandidateRequest {
        policy,
        dimensions,
        payload_mode,
        num_claims,
        num_live_blocks,
        outer_slice_count,
        log_basis_open,
        num_digits_outer,
        inner_output_rank,
        hiding,
        sigma_binding,
    } = request;
    let Ok(slice_geometry) = akita_params::CommitmentSliceGeometry::try_new(
        outer_slice_count,
        num_live_blocks,
        num_claims,
        inner_output_rank,
        num_digits_outer,
        dimensions.d_a(),
        dimensions.d_b(),
    ) else {
        return Ok(None);
    };
    let Some(norm_t) = rounded_up_collision_inf_norm(
        policy.sis_security_policy,
        policy.sis_modulus_profile,
        akita_params::SisMatrixRole::Outer,
        dimensions.d_b(),
        log_basis_open,
    ) else {
        return Ok(None);
    };
    let key = sis_key_at_dimension(
        policy,
        akita_params::SisMatrixRole::Outer,
        dimensions.d_b(),
        norm_t,
    );
    let Some((outer_commit_matrix, blinding_cols)) = price_with_hiding_randomness(
        hiding,
        slice_geometry.physical_input_width(),
        dimensions.d_b(),
        policy.sis_modulus_profile,
        log_basis_open,
        |width| {
            let floor = OuterCommitMatrixParams::try_new_with_min_rank(key, width).ok()?;
            let Some(config) = sigma_binding else {
                return Some(floor);
            };
            sigma_bound_linf_matrix(
                key,
                width,
                floor.output_rank(),
                config,
                |key, rank, width| {
                    OuterCommitMatrixParams::try_new(
                        key.policy,
                        key.table_digest,
                        key.modulus_profile,
                        rank,
                        width,
                        key.coeff_linf_bound,
                        key.ring_dimension as usize,
                    )
                },
            )
            .ok()
            .flatten()
        },
        OuterCommitMatrixParams::output_rank,
    )?
    else {
        return Ok(None);
    };
    if payload_mode.is_compressed()
        && akita_params::CompressionChainPlan::try_for_image(
            outer_commit_matrix.sis_modulus_profile(),
            outer_slice_count.logical_output_rows(outer_commit_matrix.output_rank())?,
            dimensions.d_b(),
        )?
        .is_none()
    {
        return Ok(None);
    }
    Ok(Some((outer_commit_matrix, blinding_cols)))
}

/// Derive the slice-independent response digit count and A matrix.
pub(super) fn derive_inner_commitment_candidate(
    request: InnerCommitmentCandidateRequest<'_>,
) -> Result<Option<InnerCommitmentCandidate>, AkitaError> {
    let InnerCommitmentCandidateRequest {
        policy,
        fold_policy,
        ring_challenge_cfg,
        challenge_dimension,
        dimensions,
        num_claims,
        num_live_ring_elements_per_claim,
        num_live_blocks,
        num_positions_per_block,
        num_chunks,
        num_inner_digit_planes,
        witness_norms,
        log_basis_open,
        width_s,
        modeled_linf_cap,
        masking,
    } = request;
    let failure_target = masking.failure_target();
    let d_a = dimensions.d_a();
    let query = HonestFoldSizingQuery::new(
        d_a,
        challenge_dimension,
        num_claims,
        akita_params::BlockGeometry::new(
            num_live_ring_elements_per_claim,
            num_positions_per_block,
            num_live_blocks,
        ),
        num_chunks,
        num_inner_digit_planes,
        width_s,
        witness_norms,
        log_basis_open,
        ring_challenge_cfg,
        failure_target,
    )?;
    let Ok(universal_digits) = fold_policy.num_digits_fold(query) else {
        return Ok(None);
    };
    // The modeled cap is a per-attempt bound, never a one-shot one.
    let modeled_linf_cap = match failure_target {
        FoldFailureTarget::PerAttempt => modeled_linf_cap,
        FoldFailureTarget::OneShot { .. } => None,
    };
    let num_digits_fold = modeled_linf_cap
        .map(|cap| {
            num_digits_for_linf_cap(cap, policy.decomposition.field_bits(), log_basis_open)
                .min(universal_digits)
        })
        .unwrap_or(universal_digits);
    let Some(norm_s) = rounded_up_role_a_inf_norm(
        policy.sis_security_policy,
        policy.sis_table_digest,
        policy.sis_modulus_profile,
        d_a,
        log_basis_open,
        ring_challenge_cfg,
        num_digits_fold,
        num_chunks,
    ) else {
        return Ok(None);
    };
    let Ok(inner_commit_matrix) = InnerCommitMatrixParams::try_new_with_min_rank(
        sis_key_at_dimension(policy, akita_params::SisMatrixRole::Inner, d_a, norm_s),
        width_s,
    ) else {
        return Ok(None);
    };
    Ok(Some(InnerCommitmentCandidate {
        num_digits_fold,
        inner_commit_matrix,
    }))
}

/// Derive the shared A/B commitment geometry for one planner candidate.
///
/// Root, recursive, and setup-prefix search own different enumeration and
/// scoring rules, but security sizing and complete-source admission are one
/// policy boundary. Returning `None` rejects a candidate that has no certified
/// rank or exceeds the canonical compression envelope.
pub(crate) fn derive_ab_commitment_candidate(
    request: AbCommitmentCandidateRequest<'_>,
) -> Result<Option<AbCommitmentCandidate>, AkitaError> {
    let AbCommitmentCandidateRequest {
        policy,
        fold_policy,
        ring_challenge_cfg,
        challenge_dimension,
        dimensions,
        payload_mode,
        num_claims,
        num_live_ring_elements_per_claim,
        num_live_blocks,
        num_positions_per_block,
        num_chunks,
        num_inner_digit_planes,
        outer_slice_count,
        witness_norms,
        log_basis_open,
        width_s,
        num_digits_outer,
        modeled_linf_cap,
        masking,
    } = request;
    let Some(inner_candidate) =
        derive_inner_commitment_candidate(InnerCommitmentCandidateRequest {
            policy,
            fold_policy,
            ring_challenge_cfg,
            challenge_dimension,
            dimensions,
            num_claims,
            num_live_ring_elements_per_claim,
            num_live_blocks,
            num_positions_per_block,
            num_chunks,
            num_inner_digit_planes,
            witness_norms,
            log_basis_open,
            width_s,
            modeled_linf_cap,
            masking,
        })?
    else {
        return Ok(None);
    };
    let num_digits_fold = inner_candidate.num_digits_fold;
    let inner_commit_matrix = inner_candidate.inner_commit_matrix;
    let Some((outer_commit_matrix, outer_blinding_cols)) =
        derive_outer_commitment_candidate(OuterCommitmentCandidateRequest {
            policy,
            dimensions,
            payload_mode,
            num_claims,
            num_live_blocks,
            outer_slice_count,
            log_basis_open,
            num_digits_outer,
            inner_output_rank: inner_commit_matrix.output_rank(),
            hiding: masking.hiding(),
            sigma_binding: None,
        })?
    else {
        return Ok(None);
    };
    Ok(Some(AbCommitmentCandidate {
        num_digits_fold,
        inner_commit_matrix,
        outer_commit_matrix,
        outer_blinding_cols,
    }))
}

mod opening;
mod recursive;
mod setup_prefix;

pub(crate) use opening::PlannerOpeningCandidate;
pub(crate) use recursive::{
    derive_fold_candidates, derive_recursive_candidate_views, derive_terminal_candidates,
    recursive_split_search_domain, CandidateInnerRoute, CandidateLayoutGuide, FoldCandidatePolicy,
    RecursiveCandidateRequest, RecursiveFoldWork, SetupPrefixLayoutGuide, SplitBoundPolicy,
};
#[cfg(all(test, feature = "catalog-gen"))]
pub(crate) use recursive::{
    derive_unpruned_fold_candidates_for_oracle, derive_unpruned_terminal_candidates_for_oracle,
};
pub(crate) use setup_prefix::SetupPrefixSearchCache;
pub(super) use setup_prefix::{derive_setup_prefix_groups, SetupPrefixSearchRequest};

#[cfg(test)]
#[path = "../test/schedule_params_candidate.rs"]
mod tests;
