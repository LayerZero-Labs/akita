//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the level a policy's placement names ([`akita_params::ProjectedL2Placement`]):
//! a recursive level, or the root.

use super::*;
use akita_challenges::FoldChallengeDistribution;
use akita_params::sis::{
    collision_bound, sis_l2_table_key_for_collision_sq, CommittedSourceContract, SisL2TableKey,
};
use akita_params::{
    projected_acceptance_cap, AttemptMargin, ChallengeFilter, FoldPredecessor, FoldProofShape,
    HonestSource, OuterCommitMatrixParams, PhysicalL2NormProofShape, ProjectedCells,
    ProjectedL2Params, ProjectedL2Placement, ScheduleLookupKey, ScheduleSisBound,
    WitnessCoeffBound,
};
use akita_schedules::planner_support::l2_inner_matrix;

/// `a_j` of the one part: the lowest pinned projection tier. Its `2^-40`
/// abort per attempt is part of the level's pool-exhaustion limit.
const HONEST_ABORT_BITS: u32 = 40;

/// The draws a projected-L2 level opening by `opening` at `d_a` may make at
/// its draw dimension (`d_a`, or the packing subring's `s`): the production
/// family unfiltered and certified, and on an evaluation-trace level also the
/// certified selective-L2 shell. A packing opening fixes the production
/// family at `s` (`SubringCoefficientPackingGeometry::fold_challenge_config`).
/// A certified draw needs a certificate row for its family at the draw
/// dimension (`ChallengeFilter::check_config`), which the production family
/// has at 128, 256 and 512 and the `(31, 11)` shell at 64. The planner keeps
/// the cheapest, here and at a terminal reading a projected-L2 witness,
/// which draws as an evaluation-trace level does.
pub(crate) fn projected_draws(
    opening: PlannerOpeningCandidate,
    d_a: usize,
) -> Vec<(FoldChallengeDistribution, ChallengeFilter)> {
    let production =
        FoldChallengeDistribution::production_for_ring_dim(opening.challenge_dimension(d_a));
    let shell = akita_challenges::selective_l2_challenge_config(d_a)
        .map(FoldChallengeDistribution::SignedSparse)
        .filter(|shell| !opening.is_coefficient_packing() && Some(shell) != production.as_ref());
    production
        .map(|config| (config, ChallengeFilter::Unfiltered))
        .into_iter()
        .chain(
            [production, shell]
                .into_iter()
                .flatten()
                .map(|config| (config, ChallengeFilter::Certified)),
        )
        .collect()
}

/// The Euclidean key that prices a B or D matrix at `ring_dimension` whose
/// inputs the square-sum check holds to `cap`: the collision `4·cap`
/// rounded up to the policy's Euclidean table.
fn radius_key(policy: &PlannerPolicy, ring_dimension: usize, cap: u128) -> Option<SisL2TableKey> {
    let ScheduleSisBound::L2Squared(collision) =
        collision_bound(akita_params::SegmentBound::L2Squared { cap })?
    else {
        return None;
    };
    sis_l2_table_key_for_collision_sq(
        policy.sis_security_policy,
        policy.sis_l2_table_digest,
        policy.sis_modulus_profile,
        u32::try_from(ring_dimension).ok()?,
        collision,
    )
}

/// One projected-L2 level under construction: the placement, the witness it
/// reads and that witness's honest source, the root's committed source at the
/// root. Its opening batch is
/// `opening_layout_for_final_group` of its own group, as the suffix search
/// prices its edges (`suffix_dp::search`), so the level checks read one
/// layout at generation and at each edge.
struct ProjectedLevel<'a> {
    policy: &'a PlannerPolicy,
    placement: ProjectedL2Placement,
    predecessor: FoldPredecessor,
    source: HonestSource,
}

impl ProjectedLevel<'_> {
    /// Give `params` the stored form of a projected-L2 level of `config`
    /// drawn under `filter`, at the acceptance cap of its honest sources.
    /// `None` when `filter` cannot draw `config`, or the cap or an envelope
    /// overflows.
    fn attach_stored_form(
        &self,
        params: &mut CommittedGroupParams,
        config: FoldChallengeDistribution,
        filter: ChallengeFilter,
    ) -> Result<Option<()>, AkitaError> {
        params.own_group_mut().opening.fold_challenge_config = config;
        if filter.check_config(params.own_group()).is_err() {
            return Ok(None);
        }
        let energy = params.honest_source_energy(self.source)?;
        let Some(acceptance_cap) = projected_acceptance_cap(config.challenge_l2_sq_max(), energy)
        else {
            return Ok(None);
        };
        let opening_layout = params.opening_layout_for_final_group(params.group())?;
        let stored = match ProjectedL2Params::whole_segments(
            params,
            &opening_layout,
            self.policy.claim_ext_degree,
            acceptance_cap,
            self.placement
                .response_digits
                .log_basis(params.open().digits.log_basis),
            filter,
            HONEST_ABORT_BITS,
        ) {
            Ok(stored) => stored,
            // Envelopes past `u128`, which a root's wide inner digits reach,
            // or a response that does not split into the placement's planes.
            Err(AkitaError::InvalidSetup(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        params.projected_l2 = Some(stored);
        Ok(Some(()))
    }

    /// The draws and A matrices of the projected-L2 forms of `probe`, which
    /// opens by `opening` and carries the placement's response digits: under
    /// every draw [`projected_draws`] offers, A on the Euclidean key of
    /// `cap_Z2` at the drawn family's `Γ`.
    fn inner_routes(
        &self,
        probe: &CommittedGroupParams,
        opening: PlannerOpeningCandidate,
    ) -> Result<
        Vec<(
            FoldChallengeDistribution,
            ChallengeFilter,
            InnerCommitMatrixParams,
        )>,
        AkitaError,
    > {
        let d_a = probe.d_a();
        let inner_width = probe.inner().matrix.input_width();
        let response_cells = checked::product([inner_width, d_a])
            .ok_or_else(|| AkitaError::InvalidSetup("response width overflow".into()))?;
        let response_shape = PhysicalL2NormProofShape::Direct {
            physical_response_len: response_cells,
        };
        let mut routes = Vec::new();
        for (config, filter) in projected_draws(opening, d_a) {
            // `cap_Z2` and `Γ` read only the response and the draw, which no
            // slice count or relation transition changes.
            let mut probe = probe.clone();
            if self
                .attach_stored_form(&mut probe, config, filter)?
                .is_none()
            {
                continue;
            }
            let Some(cap_z2) = probe.projected_response_cap()? else {
                continue;
            };
            // A packed group draws a certified filter only on an L2 A route
            // (`GroupOpenPhaseParams::fold_challenge_family`). The probe's A
            // takes the key of `cap_Z2` at `Γ = 1`, which A at the drawn
            // `Γ ≥ 1` only raises.
            if opening.is_coefficient_packing() && filter == ChallengeFilter::Certified {
                let Some(inner) =
                    l2_inner_matrix(self.policy, d_a, inner_width, 1, cap_z2, response_shape)?
                else {
                    continue;
                };
                probe.own_group_mut().profile.inner.matrix = inner;
            }
            let gamma = probe
                .own_group()
                .fold_challenge_family(probe.fold_challenge_rule())?
                .collision_operator_bound();
            if let Some(inner) =
                l2_inner_matrix(self.policy, d_a, inner_width, gamma, cap_z2, response_shape)?
            {
                routes.push((config, filter, inner));
            }
        }
        Ok(routes)
    }

    /// Re-key B and D on the Euclidean keys their square-sum caps price, at
    /// their least secure ranks over the inputs A's rank gives them, and
    /// admit the level against its compression ladder, the level checks that
    /// do not read its successor, the prover's capacity and the
    /// pool-exhaustion limit. `None` when no key or rank serves, or the level
    /// fails one.
    fn finish(
        &self,
        mut params: CommittedGroupParams,
    ) -> Result<Option<CommittedGroupParams>, AkitaError> {
        let Some(stored) = params.projected_l2.as_ref() else {
            return Err(AkitaError::Internal(
                "a projected-L2 candidate without its stored form".into(),
            ));
        };
        let bound = |cells| match stored.segment_bound(cells) {
            Some(akita_params::SegmentBound::L2Squared { cap }) => Some(cap),
            _ => None,
        };
        let (Some(outer_cap), Some(open_cap)) = (
            bound(ProjectedCells::InnerImage),
            bound(ProjectedCells::Opening),
        ) else {
            return Ok(None);
        };
        let outer_width = params
            .own_group()
            .profile
            .derive_slice_geometry()?
            .physical_input_width();
        let Some(outer_key) = radius_key(
            self.policy,
            params.outer().matrix.ring_dimension(),
            outer_cap,
        ) else {
            return Ok(None);
        };
        let Ok(outer) = OuterCommitMatrixParams::try_new_l2_with_min_rank(outer_key, outer_width)
        else {
            return Ok(None);
        };
        let Some(open_key) = radius_key(self.policy, params.open_matrix.ring_dimension(), open_cap)
        else {
            return Ok(None);
        };
        let Ok(open) = OpenCommitMatrixParams::try_new_l2_with_min_rank(
            open_key,
            params.open_matrix.input_width(),
        ) else {
            return Ok(None);
        };
        params.own_group_mut().profile.outer.matrix = outer;
        params.open_matrix = open;
        // The re-keyed ranks size the B and D images a compressed payload
        // compresses.
        if !params.compression_sources_supported()? {
            return Ok(None);
        }
        // The checks on the round count `ν` run at each successor
        // (`suffix_dp::edge_payload_bytes`).
        match FoldProofShape::check_projected_l2_level(
            &params,
            &params.opening_layout_for_final_group(params.group())?,
            self.policy.claim_ext_degree,
            self.predecessor,
        ) {
            Ok(()) => {}
            Err(AkitaError::InvalidSetup(_) | AkitaError::UnsupportedSchedule(_)) => {
                return Ok(None);
            }
            Err(error) => return Err(error),
        }
        // The fold reading this level's witness is admitted with the
        // successor's candidates (`suffix_dp::search`).
        let level = self.placement.fold_level;
        if !prover_admits_fold_reading(
            level,
            &params,
            self.predecessor,
            self.policy.claim_ext_degree,
        )? {
            return Ok(None);
        }
        let loss = match params.projected_attempt_loss() {
            Ok(loss) => loss,
            Err(AkitaError::UnsupportedSchedule(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        // The terminal reads the level's witness at the earliest, so its
        // schedule has at least `level + 2` fold levels.
        if AttemptMargin::horizon(loss) < level + 2 {
            return Ok(None);
        }
        Ok(Some(params))
    }
}

impl RecursiveCandidateContext<'_, '_> {
    /// The projected-L2 forms of `core`'s candidates, with the response in
    /// the placement's digits, under every draw and A matrix
    /// [`ProjectedLevel::inner_routes`] offers.
    fn projected_l2_candidates(
        &self,
        level: &ProjectedLevel<'_>,
        mut core: RecursiveCandidateCore,
        relation_domain: RelationSearchDomain,
    ) -> Result<Vec<CommittedGroupParams>, AkitaError> {
        core.num_digits_fold = level.placement.response_digits.fold_digits();
        let Some(probe) = self
            .candidates_from_core(&core, relation_domain)?
            .into_iter()
            .next()
        else {
            return Ok(Vec::new());
        };
        let mut projected = Vec::new();
        for (config, filter, inner) in level.inner_routes(&probe, self.request.opening)? {
            let l2_core = RecursiveCandidateCore {
                inner_commit_matrix: inner,
                ..core.clone()
            };
            for mut params in self.candidates_from_core(&l2_core, relation_domain)? {
                if level
                    .attach_stored_form(&mut params, config, filter)?
                    .is_none()
                {
                    continue;
                }
                if let Some(params) = level.finish(params)? {
                    projected.push(params);
                }
            }
        }
        Ok(projected)
    }
}

/// Why the level a request plans offers no projected-L2 forms
/// ([`eligibility`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectedLevelRefusal {
    /// The policy places no projected-L2 level here.
    NotPlaced,
    /// The level's witness is not balanced digits, so its predecessor bound
    /// has no signed-digit form.
    UnbalancedSource,
    /// The level follows a layout guide.
    Guided,
    /// The level carries a setup prefix. [`projected_level_candidates`]
    /// builds its forms without one, so admitting this level means attaching
    /// the prefix to each form (`attach_recursive_setup_prefix`, as
    /// `walk_splits` does).
    SetupPrefix,
}

/// A level that may carry projected-L2 forms ([`eligibility`]).
struct EligibleLevel {
    placement: ProjectedL2Placement,
    /// The log basis of the balanced digits the level reads.
    source_log_basis: u32,
}

/// The level `request` plans, when it may carry projected-L2 forms: the
/// level the policy's placement names, reading balanced digits, with no
/// setup prefix or layout guide. It may open by evaluation trace or by
/// coefficient packing, on one witness chunk or several, with a raw or a
/// compressed payload.
///
/// # Errors
///
/// The [`ProjectedLevelRefusal`] of the first condition the level fails.
fn eligibility(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
) -> Result<EligibleLevel, ProjectedLevelRefusal> {
    let Some(placement) = request
        .policy
        .projected_l2
        .filter(|placement| placement.fold_level == request.fold_level)
    else {
        return Err(ProjectedLevelRefusal::NotPlaced);
    };
    let crate::InnerBasisSource::BalancedDigits { log_basis } = request.source else {
        return Err(ProjectedLevelRefusal::UnbalancedSource);
    };
    if request.guide.is_some() {
        return Err(ProjectedLevelRefusal::Guided);
    }
    if search.setup_prefixes.iter().any(Option::is_some) {
        return Err(ProjectedLevelRefusal::SetupPrefix);
    }
    Ok(EligibleLevel {
        placement,
        source_log_basis: log_basis,
    })
}

/// The best L∞ forms without a source moment that seed a level's
/// projected-L2 forms ([`projected_level_candidates`]).
pub(super) enum UniversalSeeds<'a> {
    /// The forms, as the caller walked them.
    Walked(&'a [BestLinfCandidate]),
    /// The domain to walk them in, once the level is eligible.
    Walk(RelationSearchDomain),
}

/// The projected-L2 fold candidates of the level `request` plans when it is
/// eligible ([`eligibility`]), offered beside its digit-range candidates at
/// the request's ring dimensions, the same in every fold path. Each of the
/// level's `seeds`, its best L∞ forms without a source moment, which a
/// level's projected-L2 forms do not read, contributes its split and relation
/// mode, as for the selective-L2 candidates.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when the balanced digits the level
/// reads have no signed-digit bound, and the errors of the walk and the level
/// checks.
pub(super) fn projected_level_candidates(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    seeds: UniversalSeeds<'_>,
) -> Result<Vec<(CommittedGroupParams, usize)>, AkitaError> {
    let Ok(eligible) = eligibility(request, search) else {
        return Ok(Vec::new());
    };
    let predecessor_coeff_abs =
        akita_params::balanced_signed_digit_abs_bound(eligible.source_log_basis).ok_or_else(
            || AkitaError::InvalidSetup("witness log basis has no signed-digit kernel".into()),
        )?;
    let context = RecursiveCandidateContext {
        request,
        search,
        source_moment: None,
        successor_policy: SuccessorPolicy::RequireContraction,
    };
    let walked;
    let seeds = match seeds {
        UniversalSeeds::Walked(best) => best,
        UniversalSeeds::Walk(relation_domain) => {
            walked = best_linf_candidates_for(&context, relation_domain)?;
            &walked
        }
    };
    let policy = request.policy;
    let mut candidates = Vec::new();
    let level = ProjectedLevel {
        policy,
        placement: eligible.placement,
        predecessor: FoldPredecessor::Level(WitnessCoeffBound::HalfOpen(predecessor_coeff_abs)),
        source: HonestSource::Coefficients(predecessor_coeff_abs),
    };
    let delta_commit = request
        .source
        .num_digits_inner(policy.decomposition, request.log_basis_inner)?;
    let delta_open = num_digits_open(DecompositionParams {
        log_basis: request.log_basis_open,
        ..policy.decomposition
    });
    let mut seen = Vec::new();
    for (block_index_bits, seed, _) in seeds {
        let relation_transition = seed.ring_relation_mode;
        if seen.contains(&(*block_index_bits, relation_transition)) {
            continue;
        }
        seen.push((*block_index_bits, relation_transition));
        let Some(core) = context.candidate_core(
            *block_index_bits,
            search.num_chunks,
            delta_commit,
            delta_open,
        )?
        else {
            continue;
        };
        let seed_domain = RelationSearchDomain::for_mode(relation_transition);
        for params in context.projected_l2_candidates(&level, core, seed_domain)? {
            let Some((_, params, next_witness_len)) =
                finalize_recursive_level_candidate(policy, search, params)?
            else {
                continue;
            };
            if context
                .successor_policy
                .admits(search.current_witness_len, next_witness_len)
            {
                candidates.push((params, next_witness_len));
            }
        }
    }
    Ok(candidates)
}

/// The projected-L2 forms of the root's digit-range candidates `linf`, which
/// open `key` by `opening` over a source of `source_contract`, when the
/// policy's placement names the root: each with the placement's response
/// digits, under every draw and A matrix [`ProjectedLevel::inner_routes`]
/// offers, with the length of the witness it emits. The root offers none when it opens precommitted groups, which the
/// level checks refuse, or when it is `guided`, as a recursive level that
/// follows a layout guide offers none.
///
/// # Errors
///
/// The errors of the level checks and of the witness length.
pub(crate) fn projected_root_candidates(
    policy: &PlannerPolicy,
    key: &ScheduleLookupKey,
    opening: PlannerOpeningCandidate,
    source_contract: CommittedSourceContract,
    guided: bool,
    linf: &[(CommittedGroupParams, usize)],
) -> Result<Vec<(CommittedGroupParams, usize)>, AkitaError> {
    let Some(placement) = policy
        .projected_l2
        .filter(|placement| placement.fold_level == 0)
    else {
        return Ok(Vec::new());
    };
    if guided || !key.precommitteds.is_empty() {
        return Ok(Vec::new());
    }
    let level = ProjectedLevel {
        policy,
        placement,
        predecessor: FoldPredecessor::Root,
        source: HonestSource::Root(source_contract),
    };
    let opening_layout = key.opening_layout()?;
    let mut candidates = Vec::new();
    for (linf, _) in linf {
        let mut probe = linf.clone();
        probe.own_group_mut().opening.num_digits_fold = placement.response_digits.fold_digits();
        for (config, filter, inner) in level.inner_routes(&probe, opening)? {
            let mut params = probe.clone();
            params.own_group_mut().profile.inner.matrix = inner;
            if level
                .attach_stored_form(&mut params, config, filter)?
                .is_none()
            {
                continue;
            }
            let Some(params) = level.finish(params)? else {
                continue;
            };
            if let Some(next_witness_len) = crate::planner::root_batch_next_w_len(
                policy.decomposition.field_bits(),
                policy.claim_ext_degree,
                &params,
                &opening_layout,
            )? {
                candidates.push((params, next_witness_len));
            }
        }
    }
    Ok(candidates)
}

#[cfg(test)]
#[path = "../../../test/projected_candidates.rs"]
mod tests;
