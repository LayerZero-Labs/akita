//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the level a policy's placement names ([`akita_params::ProjectedL2Placement`]).

use super::*;
use akita_challenges::FoldChallengeDistribution;
use akita_params::sis::{collision_bound, sis_l2_table_key_for_collision_sq, SisL2TableKey};
use akita_params::{
    ChallengeFilter, OuterCommitMatrixParams, PhysicalL2NormProofShape, ProjectedCells,
    ProjectedL2Params, ProjectedL2Placement, ScheduleSisBound, PROVER_CAPACITY,
};
use akita_schedules::planner_support::l2_inner_matrix;

/// `a_j` of the one part: the lowest pinned projection tier. Its `2^-40`
/// abort per attempt is part of the level's run-out limit.
const HONEST_ABORT_BITS: u32 = 40;

/// The draws a projected-L2 level at `d_a` may make: the production family
/// unfiltered, and certified both the production family and the selective-L2
/// shell. A certified draw needs a certificate row for its family at `d_a`
/// (`ChallengeFilter::check_config`), which the production family has at 128,
/// 256 and 512 and the `(31, 11)` shell at 64. The planner keeps the cheapest.
fn projected_draws(d_a: usize) -> Vec<(FoldChallengeDistribution, ChallengeFilter)> {
    let production = FoldChallengeDistribution::production_for_ring_dim(d_a);
    let shell = akita_challenges::selective_l2_challenge_config(d_a)
        .map(FoldChallengeDistribution::SignedSparse)
        .filter(|shell| Some(shell) != production.as_ref());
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

/// One projected-L2 level under construction: the placement, the witness
/// bound it reads and the opening of its recursive witness.
struct ProjectedLevel<'a> {
    policy: &'a PlannerPolicy,
    placement: ProjectedL2Placement,
    predecessor_coeff_abs: u64,
    opening_layout: &'a akita_params::OpeningClaimsLayout,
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
        let energy = params.honest_source_energy(Some(self.predecessor_coeff_abs))?;
        let Some(acceptance_cap) =
            crate::response_model::projected_acceptance_cap(config.challenge_l2_sq_max(), energy)
        else {
            return Ok(None);
        };
        params.projected_l2 = Some(ProjectedL2Params::whole_segments(
            params,
            self.opening_layout,
            self.policy.claim_ext_degree,
            acceptance_cap,
            self.placement.response_log_basis,
            filter,
            HONEST_ABORT_BITS,
        )?);
        Ok(Some(()))
    }

    /// Re-key B and D on the Euclidean keys their square-sum caps price, at
    /// their least secure ranks, and admit the level's cells and response
    /// against the prover's capacity. `None` when no key or rank serves, or
    /// the prover cannot hold the level.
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
        let Some(cells) = params.projected_cell_bounds(Some(self.predecessor_coeff_abs))? else {
            return Err(AkitaError::Internal(
                "a projected-L2 candidate without cell bounds".into(),
            ));
        };
        let witness = params.witness_coeff_abs(Some(self.predecessor_coeff_abs))?;
        // A wider witness than the packed store is read only by an
        // evaluation-trace successor of a base-field schedule
        // (`akita_params::WitnessConsumer`).
        if cells.response > PROVER_CAPACITY.response_abs
            || witness.abs() > PROVER_CAPACITY.cell_abs
            || (!witness.fits_packed() && self.policy.claim_ext_degree > 1)
        {
            return Ok(None);
        }
        Ok(Some(params))
    }
}

impl RecursiveCandidateContext<'_, '_> {
    /// The projected-L2 forms of `core`'s candidates, under every draw
    /// [`projected_draws`] offers: A on the Euclidean key of `cap_Z2`, the
    /// response in the placement's digits.
    fn projected_l2_candidates(
        &self,
        level: &ProjectedLevel<'_>,
        mut core: RecursiveCandidateCore,
        relation_domain: RelationSearchDomain,
    ) -> Result<Vec<CommittedGroupParams>, AkitaError> {
        let policy = self.request.policy;
        let d_a = self.request.dimensions.d_a();
        core.num_digits_fold = level.placement.response_fold_digits;
        let response_cells = checked::product([core.inner_commit_matrix.input_width(), d_a])
            .ok_or_else(|| AkitaError::InvalidSetup("response width overflow".into()))?;
        let mut projected = Vec::new();
        for (config, filter) in projected_draws(d_a) {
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
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: response_cells,
                },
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
                if let Some(params) = level.finish(params)? {
                    projected.push(params);
                }
            }
        }
        Ok(projected)
    }
}

/// The fold candidates of the level `request` plans when the policy's
/// placement names it, `None` otherwise: only projected-L2 forms, of an
/// evaluation-trace level of one chunk with a raw payload and no setup prefix
/// or layout guide, read after a digit-range fold. Each seed contributes its
/// split and relation mode, as for the selective-L2 candidates.
///
/// B and D take every ring of the placement up to `request`'s B and D
/// dimensions, the largest the level admits. Of the rings that give B and D
/// the same images, and so the same bytes, next witness and compression,
/// only one is offered: the largest, whose setup footprint is the least, when
/// the planner's passes run under a setup budget, and the smallest otherwise.
pub(super) fn placed_level_candidates(
    seeds: &[BestLinfCandidate],
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
) -> Result<Option<Vec<(CommittedGroupParams, usize)>>, AkitaError> {
    let policy = request.policy;
    let Some(placement) = policy
        .projected_l2
        .filter(|placement| placement.fold_level == request.fold_level)
    else {
        return Ok(None);
    };
    let mut candidates = Vec::new();
    let crate::InnerBasisSource::BalancedDigits { log_basis } = request.source else {
        return Ok(Some(candidates));
    };
    if search.num_chunks != 1
        || request.opening.is_coefficient_packing()
        || request.payload_mode.is_compressed()
        || request.guide.is_some()
        || search.setup_prefixes.iter().any(Option::is_some)
    {
        return Ok(Some(candidates));
    }
    let predecessor_coeff_abs = akita_params::balanced_signed_digit_abs_bound(log_basis)
        .ok_or_else(|| {
            AkitaError::InvalidSetup("witness log basis has no signed-digit kernel".into())
        })?;
    let opening_layout = akita_params::suffix_opening_layout(search.current_witness_len, None)?;
    let level = ProjectedLevel {
        policy,
        placement,
        predecessor_coeff_abs,
        opening_layout: &opening_layout,
    };
    let delta_commit = request
        .source
        .num_digits_inner(policy.decomposition, request.log_basis_inner)?;
    let delta_open = num_digits_open(DecompositionParams {
        log_basis: request.log_basis_open,
        ..policy.decomposition
    });
    // The passes of `find_schedule` run under a setup budget exactly when
    // the policy names one or selects the padded setup envelope.
    let setup_capped = policy.setup_field_budget.is_some()
        || policy.selection_policy
            == crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6;
    let rings = |ceiling: usize| {
        placement
            .outer_opening_ring_dims
            .iter()
            .copied()
            .filter(move |&ring| ring <= ceiling)
    };
    let mut ring_pairs: Vec<_> = rings(request.dimensions.d_b())
        .flat_map(|outer| rings(request.dimensions.d_d()).map(move |opening| (outer, opening)))
        .collect();
    if setup_capped {
        ring_pairs.reverse();
    }
    // B and D take their shapes from the L∞ table that covers every ring of
    // the placement; `ProjectedLevel::finish` keys both on the Euclidean table.
    let shape_policy = PlannerPolicy {
        sis_table_digest: akita_params::SisTableDigest::for_outer_opening_dimensions(
            placement.outer_opening_ring_dims.iter().copied(),
        ),
        ..*policy
    };
    let mut offered_images = Vec::new();
    for (outer, opening) in ring_pairs {
        let ring_request = RecursiveCandidateRequest {
            policy: &shape_policy,
            dimensions: CommitmentRingDims {
                outer,
                opening,
                ..request.dimensions
            },
            ..*request
        };
        let context = RecursiveCandidateContext {
            request: &ring_request,
            search,
            source_moment: None,
            successor_policy: SuccessorPolicy::RequireContraction,
        };
        let mut seen = Vec::new();
        for (block_index_bits, seed, _) in seeds {
            let relation_transition = seed.ring_relation_mode;
            if seen.contains(&(*block_index_bits, relation_transition)) {
                continue;
            }
            seen.push((*block_index_bits, relation_transition));
            let Some(core) =
                context.candidate_core(*block_index_bits, 1, delta_commit, delta_open)?
            else {
                continue;
            };
            let relation_domain = RelationSearchDomain::for_mode(relation_transition);
            for params in context.projected_l2_candidates(&level, core, relation_domain)? {
                let Some((_, params, next_witness_len)) =
                    finalize_recursive_level_candidate(policy, search, params)?
                else {
                    continue;
                };
                if !context
                    .successor_policy
                    .admits(search.current_witness_len, next_witness_len)
                {
                    continue;
                }
                let image = (
                    *block_index_bits,
                    relation_transition,
                    params.own_group().opening.fold_challenge_config,
                    params
                        .projected_l2
                        .as_ref()
                        .map(|stored| stored.challenge_filter),
                    params.inner().matrix,
                    params.outer_payload_geometry()?.transmitted_coefficients(),
                    params.outer().matrix.output_rank() * outer,
                    params.open_matrix.output_rank() * opening,
                    next_witness_len,
                );
                if !offered_images.contains(&image) {
                    offered_images.push(image);
                    candidates.push((params, next_witness_len));
                }
            }
        }
    }
    Ok(Some(candidates))
}
