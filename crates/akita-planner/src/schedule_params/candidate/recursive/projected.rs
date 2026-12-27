//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the levels a policy's placement offers ([`akita_params::ProjectedL2Placement`]).

use super::*;
use akita_challenges::FoldChallengeDistribution;
use akita_params::sis::{collision_bound, sis_l2_table_key_for_collision_sq, SisL2TableKey};
use akita_params::{
    projected_acceptance_cap, AttemptMargin, ChallengeFilter, CheckedFoldLevel, FoldPredecessor,
    OuterCommitMatrixParams, PhysicalL2NormProofShape, ProjectedCells, ProjectedL2Params,
    ProjectedResponseDigits, ScheduleSisBound, WitnessCoeffBound,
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

/// One projected-L2 level under construction: its fold level, its response
/// digits and the witness bound it reads. Its opening batch is `opening_layout_for_final_group` of
/// its own group, as the suffix search prices its edges
/// (`suffix_dp::search`), so the level checks read one layout at generation
/// and at each edge.
struct ProjectedLevel<'a> {
    policy: &'a PlannerPolicy,
    fold_level: usize,
    response_digits: ProjectedResponseDigits,
    /// The witness the level reads: the root's source, balanced digits of
    /// its source basis, or a projected-L2 witness at its closed bound.
    predecessor: FoldPredecessor,
}

impl ProjectedLevel<'_> {
    /// Give `params` the stored form of a projected-L2 level of `config`
    /// drawn under `filter`, at the acceptance cap of its honest sources.
    /// `None` when `filter` cannot draw `config` or the cap overflows.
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
        let predecessor_abs = match self.predecessor {
            FoldPredecessor::Level(bound) => Some(bound.abs()),
            FoldPredecessor::Root => None,
            FoldPredecessor::Unplanned => {
                return Err(AkitaError::Internal(
                    "a projected-L2 level without a planned predecessor".into(),
                ))
            }
        };
        let energy = match params.honest_source_energy(predecessor_abs) {
            Ok(energy) => energy,
            Err(AkitaError::InvalidSetup(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let Some(acceptance_cap) = projected_acceptance_cap(config.challenge_l2_sq_max(), energy)
        else {
            return Ok(None);
        };
        let opening_layout = params.opening_layout_for_final_group(params.group())?;
        // A source energy, an envelope or a projection domain beyond what
        // the projection plans fits no level.
        params.projected_l2 = match ProjectedL2Params::whole_segments(
            params,
            &opening_layout,
            self.policy.claim_ext_degree,
            acceptance_cap,
            self.response_digits
                .log_basis(params.open().digits.log_basis),
            filter,
            HONEST_ABORT_BITS,
        ) {
            Ok(stored) => Some(stored),
            Err(AkitaError::InvalidSetup(_) | AkitaError::UnsupportedSchedule(_)) => {
                return Ok(None)
            }
            Err(error) => return Err(error),
        };
        Ok(Some(()))
    }

    /// Re-key B and D on the Euclidean keys their square-sum caps price, at
    /// their least secure ranks, and admit the level against its compression
    /// ladder, the level checks that do not read its successor, the prover's
    /// capacity and the pool-exhaustion limit. Returns the level with its
    /// check. `None` when no key or rank serves, or the level fails one.
    fn finish(
        &self,
        mut params: CommittedGroupParams,
    ) -> Result<Option<(CommittedGroupParams, CheckedFoldLevel)>, AkitaError> {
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
        let outer = params.outer().matrix;
        let Some(outer_key) = radius_key(self.policy, outer.ring_dimension(), outer_cap) else {
            return Ok(None);
        };
        let Ok(outer) =
            OuterCommitMatrixParams::try_new_l2_with_min_rank(outer_key, outer.input_width())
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
        let predecessor = self.predecessor;
        // The checks on the round count `ν` run at each successor
        // (`suffix_dp::edge_payload_bytes`).
        let checked_level = match CheckedFoldLevel::new(
            &params,
            &params.opening_layout_for_final_group(params.group())?,
            self.policy.claim_ext_degree,
            predecessor,
        ) {
            Ok(checked_level) => checked_level,
            Err(AkitaError::InvalidSetup(_) | AkitaError::UnsupportedSchedule(_)) => {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        // The fold reading this level's witness is admitted with the
        // successor's candidates (`suffix_dp::search`).
        let level = self.fold_level;
        if !prover_admits_fold_reading(level, &params, predecessor, self.policy.claim_ext_degree)? {
            return Ok(None);
        }
        // A draw whose message exceeds the sampler's limit fits no level.
        let loss = match params.projected_attempt_loss() {
            Ok(loss) => loss,
            Err(AkitaError::UnsupportedSchedule(_) | AkitaError::InvalidSetup(_)) => {
                return Ok(None)
            }
            Err(error) => return Err(error),
        };
        // The terminal reads the level's witness at the earliest, so its
        // schedule has at least `level + 2` fold levels.
        if AttemptMargin::horizon(loss) < level + 2 {
            return Ok(None);
        }
        Ok(Some((params, checked_level)))
    }
}

impl RecursiveCandidateContext<'_, '_> {
    /// The projected-L2 forms of `core`'s candidates, under every draw
    /// [`projected_draws`] offers: A on the Euclidean key of `cap_Z2` at the
    /// drawn family's `Γ`, the response in `level`'s digits.
    fn projected_l2_candidates(
        &self,
        level: &ProjectedLevel<'_>,
        mut core: RecursiveCandidateCore,
        relation_domain: RelationSearchDomain,
    ) -> Result<Vec<(CommittedGroupParams, CheckedFoldLevel)>, AkitaError> {
        let policy = self.request.policy;
        let d_a = self.request.dimensions.d_a();
        core.num_digits_fold = level.response_digits.fold_digits();
        let response_cells = checked::product([core.inner_commit_matrix.input_width(), d_a])
            .ok_or_else(|| AkitaError::InvalidSetup("response width overflow".into()))?;
        let mut projected = Vec::new();
        let response_shape = PhysicalL2NormProofShape::Direct {
            physical_response_len: response_cells,
        };
        for (config, filter) in projected_draws(self.request.opening, d_a) {
            // `cap_Z2` and `Γ` read only the response and the draw, which no
            // slice count or relation transition changes.
            let Some(mut probe) = self
                .candidates_from_core(&core, relation_domain)?
                .into_iter()
                .next()
            else {
                return Ok(projected);
            };
            if level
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
            if self.request.opening.is_coefficient_packing() && filter == ChallengeFilter::Certified
            {
                let Some(inner) = l2_inner_matrix(
                    policy,
                    d_a,
                    core.inner_commit_matrix.input_width(),
                    1,
                    cap_z2,
                    response_shape,
                )?
                else {
                    continue;
                };
                probe.own_group_mut().profile.inner.matrix = inner;
            }
            let gamma = probe
                .own_group()
                .fold_challenge_family(probe.fold_challenge_rule())?
                .collision_operator_bound();
            let Some(inner) = l2_inner_matrix(
                policy,
                d_a,
                core.inner_commit_matrix.input_width(),
                gamma,
                cap_z2,
                response_shape,
            )?
            else {
                continue;
            };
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
                if let Some(checked) = level.finish(params)? {
                    projected.push(checked);
                }
            }
        }
        Ok(projected)
    }
}

/// Extension seam: projected L2 norm check (#538). The projected-L2 forms of
/// the root `seed`, an L∞ root of one group opened by `opening`, in each
/// response digits `offer` names at the root, under every draw
/// [`projected_draws`] offers: A on the Euclidean key of `cap_Z2` at the
/// drawn family's `Γ`, and B over A's rank.
pub(crate) fn projected_root_forms(
    policy: &PlannerPolicy,
    offer: ProjectedL2Offer<'_>,
    opening: PlannerOpeningCandidate,
    seed: &CommittedGroupParams,
) -> Result<Vec<(CommittedGroupParams, CheckedFoldLevel)>, AkitaError> {
    let log_basis_open = seed.open().digits.log_basis;
    let in_opening_range = policy.projected_l2.is_some_and(|placement| {
        let (min, max) = placement.opening_basis_range;
        (min..=max).contains(&log_basis_open)
    });
    if !in_opening_range || !seed.precommitted_groups().is_empty() || seed.setup_prefix().is_some()
    {
        return Ok(Vec::new());
    }
    let d_a = seed.d_a();
    let inner_width = seed.inner().matrix.input_width();
    let response_shape = PhysicalL2NormProofShape::Direct {
        physical_response_len: checked::product([inner_width, d_a])
            .ok_or_else(|| AkitaError::InvalidSetup("response width overflow".into()))?,
    };
    let mut forms = Vec::new();
    for (response_digits, splits) in offer.forms_at(0) {
        if let ProjectedSplits::Only(split) = splits {
            if split.log_basis_open != log_basis_open
                || split.dimensions != seed.role_dims()
                || split.positions_per_block != seed.blocks().positions_per_block
            {
                continue;
            }
        }
        let level = ProjectedLevel {
            policy,
            fold_level: 0,
            response_digits,
            predecessor: FoldPredecessor::Root,
        };
        for (config, filter) in projected_draws(opening, d_a) {
            let mut params = seed.clone();
            params.own_group_mut().opening.num_digits_fold = response_digits.fold_digits();
            if level
                .attach_stored_form(&mut params, config, filter)?
                .is_none()
            {
                continue;
            }
            let Some(cap_z2) = params.projected_response_cap()? else {
                continue;
            };
            // As for a recursive level (`projected_l2_candidates`).
            if opening.is_coefficient_packing() && filter == ChallengeFilter::Certified {
                let Some(inner) =
                    l2_inner_matrix(policy, d_a, inner_width, 1, cap_z2, response_shape)?
                else {
                    continue;
                };
                params.own_group_mut().profile.inner.matrix = inner;
            }
            let gamma = params
                .own_group()
                .fold_challenge_family(params.fold_challenge_rule())?
                .collision_operator_bound();
            let Some(inner) =
                l2_inner_matrix(policy, d_a, inner_width, gamma, cap_z2, response_shape)?
            else {
                continue;
            };
            let own = params.own_group().profile;
            let Some(outer) = derive_outer_commitment_candidate(OuterCommitmentCandidateRequest {
                policy,
                dimensions: params.role_dims(),
                payload_mode: params.payload_mode,
                num_claims: own.group.num_polynomials(),
                num_live_blocks: own.blocks.live_blocks,
                outer_slice_count: own.outer_slice_count,
                log_basis_open: own.outer.digits.log_basis,
                num_digits_outer: own.outer.digits.num_digits,
                inner_output_rank: inner.output_rank(),
            })?
            else {
                continue;
            };
            params.own_group_mut().profile.inner.matrix = inner;
            params.own_group_mut().profile.outer.matrix = outer;
            if level
                .attach_stored_form(&mut params, config, filter)?
                .is_none()
            {
                continue;
            }
            if let Some(checked) = level.finish(params)? {
                forms.push(checked);
            }
        }
    }
    Ok(forms)
}

/// Why the level a request plans offers no projected-L2 forms
/// ([`eligibility`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectedLevelRefusal {
    /// The policy places no projected-L2 level here.
    NotPlaced,
    /// The level's opening radix is outside the placement's range.
    OpeningRadix,
    /// A projected-L2 level precedes the level, under an offer that does
    /// not chain projected-L2 levels.
    FollowsProjectedLevel,
    /// The level's witness is neither balanced digits nor a projected-L2
    /// witness, so it has no predecessor bound.
    UnbalancedSource,
    /// The level follows a layout guide.
    LayoutGuide,
    /// The level carries a setup prefix. [`projected_level_candidates`]
    /// builds its forms without one, so admitting this level means attaching
    /// the prefix to each form (`attach_recursive_setup_prefix`, as
    /// `walk_splits` does).
    SetupPrefix,
}

/// A level that may carry projected-L2 forms ([`eligibility`]).
struct EligibleLevel {
    /// The response digits and splits the search offers at the level.
    forms: Vec<(ProjectedResponseDigits, ProjectedSplits)>,
    /// The bound of the witness the level reads.
    predecessor: WitnessCoeffBound,
}

/// The level `request` plans, when it may carry projected-L2 forms: a level
/// the search offers forms at, at an opening radix of the placement's range
/// and at the opening radix and ring dimensions of a form that names one
/// split, reading balanced digits or a projected-L2 witness, with no setup
/// prefix or layout guide, and with no projected-L2 level before it unless
/// the offer chains them. It may open by evaluation trace or by coefficient
/// packing, on one witness chunk or several, with a raw or a compressed
/// payload.
///
/// # Errors
///
/// The [`ProjectedLevelRefusal`] of the first condition the level fails.
fn eligibility(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
) -> Result<EligibleLevel, ProjectedLevelRefusal> {
    let forms: Vec<_> = request
        .projected_l2_offer
        .map(|offer| offer.forms_at(request.fold_level))
        .unwrap_or_default()
        .into_iter()
        .filter(|(_, splits)| match splits {
            ProjectedSplits::Only(split) => {
                split.log_basis_open == request.log_basis_open
                    && split.dimensions == request.dimensions
            }
            ProjectedSplits::BestLinf | ProjectedSplits::Every => true,
        })
        .collect();
    if forms.is_empty() {
        return Err(ProjectedLevelRefusal::NotPlaced);
    }
    let in_opening_range = request.policy.projected_l2.is_some_and(|placement| {
        let (min, max) = placement.opening_basis_range;
        (min..=max).contains(&request.log_basis_open)
    });
    if !in_opening_range {
        return Err(ProjectedLevelRefusal::OpeningRadix);
    }
    if request.projected_ancestor.is_some()
        && !request
            .projected_l2_offer
            .is_some_and(ProjectedL2Offer::chains)
    {
        return Err(ProjectedLevelRefusal::FollowsProjectedLevel);
    }
    let predecessor = match request.source {
        crate::InnerBasisSource::BalancedDigits { log_basis } => WitnessCoeffBound::HalfOpen(
            akita_params::balanced_signed_digit_abs_bound(log_basis)
                .ok_or(ProjectedLevelRefusal::UnbalancedSource)?,
        ),
        crate::InnerBasisSource::ProjectedCells { coeff_abs, .. } => {
            WitnessCoeffBound::Closed(coeff_abs)
        }
        crate::InnerBasisSource::RawCoefficients { .. } | crate::InnerBasisSource::UnitOneHot => {
            return Err(ProjectedLevelRefusal::UnbalancedSource)
        }
    };
    if request.guide.is_some() {
        return Err(ProjectedLevelRefusal::LayoutGuide);
    }
    if search.setup_prefixes.iter().any(Option::is_some) {
        return Err(ProjectedLevelRefusal::SetupPrefix);
    }
    Ok(EligibleLevel { forms, predecessor })
}

/// The projected-L2 fold candidates of the level `request` plans when it is
/// eligible ([`eligibility`]), offered beside its digit-range candidates at
/// the request's ring dimensions, in each response digits the search offers
/// there, the same in every fold path. Each L∞ form of a form's splits in
/// `relation_domain` contributes its split and relation mode, as for the
/// selective-L2 candidates: the level's best L∞ forms without a source
/// moment, which a level's projected-L2 forms do not read, or every L∞ form
/// of the level, or those at one split. `walked_best` passes the best forms
/// when the caller has walked them.
///
/// # Errors
///
/// Returns the errors of the walks and the level checks.
pub(super) fn projected_level_candidates(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    relation_domain: RelationSearchDomain,
    walked_best: Option<&[BestLinfCandidate]>,
) -> Result<Vec<FoldCandidate>, AkitaError> {
    let Ok(level) = eligibility(request, search) else {
        return Ok(Vec::new());
    };
    let context = RecursiveCandidateContext {
        request,
        search,
        source_moment: None,
        successor_policy: SuccessorPolicy::RequireContraction,
    };
    let (best_forms, every_forms): (Vec<_>, Vec<_>) = level
        .forms
        .iter()
        .partition(|(_, splits)| *splits == ProjectedSplits::BestLinf);
    let mut candidates = Vec::new();
    if !best_forms.is_empty() {
        let walked;
        let seeds = match walked_best {
            Some(best) => best,
            None => {
                walked = best_linf_candidates_for(&context, relation_domain)?;
                &walked
            }
        };
        context.append_projected_forms(&mut candidates, seeds, &best_forms, level.predecessor)?;
    }
    if !every_forms.is_empty() {
        let seeds = all_linf_candidates_for(&context, relation_domain)?;
        context.append_projected_forms(&mut candidates, &seeds, &every_forms, level.predecessor)?;
    }
    Ok(candidates)
}

impl RecursiveCandidateContext<'_, '_> {
    /// Append to `candidates` the projected-L2 forms of `forms` that each
    /// distinct split and relation mode of `seeds` takes.
    fn append_projected_forms(
        &self,
        candidates: &mut Vec<FoldCandidate>,
        seeds: &[BestLinfCandidate],
        forms: &[&(ProjectedResponseDigits, ProjectedSplits)],
        predecessor: WitnessCoeffBound,
    ) -> Result<(), AkitaError> {
        let request = self.request;
        let policy = request.policy;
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
            let takes = |splits: ProjectedSplits| match splits {
                ProjectedSplits::Only(split) => {
                    split.positions_per_block == seed.blocks().positions_per_block
                        && split.relation_mode == relation_transition
                }
                ProjectedSplits::BestLinf | ProjectedSplits::Every => true,
            };
            if !forms.iter().any(|(_, splits)| takes(*splits)) {
                continue;
            }
            let Some(core) = self.candidate_core(
                *block_index_bits,
                self.search.num_chunks,
                delta_commit,
                delta_open,
            )?
            else {
                continue;
            };
            let seed_domain = RelationSearchDomain::for_mode(relation_transition);
            for &&(response_digits, splits) in forms {
                if !takes(splits) {
                    continue;
                }
                let projected = ProjectedLevel {
                    policy,
                    fold_level: request.fold_level,
                    response_digits,
                    predecessor: FoldPredecessor::Level(predecessor),
                };
                for (params, checked_level) in
                    self.projected_l2_candidates(&projected, core.clone(), seed_domain)?
                {
                    let Some((_, params, next_witness_len)) =
                        finalize_recursive_level_candidate(policy, self.search, params)?
                    else {
                        continue;
                    };
                    if self
                        .successor_policy
                        .admits(self.search.current_witness_len, next_witness_len)
                    {
                        candidates.push(FoldCandidate {
                            params,
                            next_witness_len,
                            checked_level: Some(checked_level),
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../test/projected_candidates.rs"]
mod tests;
