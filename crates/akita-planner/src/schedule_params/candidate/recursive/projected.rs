//! Extension seam: projected L2 norm check (#538). The projected-L2 forms of
//! the level a policy's placement names ([`akita_params::ProjectedL2Placement`]).

use super::*;
use akita_challenges::FoldChallengeDistribution;
use akita_params::sis::{collision_bound, sis_l2_table_key_for_collision_sq, SisL2TableKey};
use akita_params::{
    AttemptMargin, ChallengeFilter, OuterCommitMatrixParams, PhysicalL2NormProofShape,
    ProjectedCells, ProjectedL2Params, ProjectedL2Placement, ScheduleSisBound, WitnessCoeffBound,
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
            self.placement
                .response_digits
                .log_basis(params.open().digits.log_basis),
            filter,
            HONEST_ABORT_BITS,
        )?);
        Ok(Some(()))
    }

    /// Re-key B and D on the Euclidean keys their square-sum caps price, at
    /// their least secure ranks, and admit the level against the prover's
    /// capacity and the run-out limit. `None` when no key or rank serves, or
    /// the level fails either.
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
        // The fold reading this level's witness is admitted with the
        // successor's candidates (`suffix_dp::search`).
        let level = self.placement.fold_level;
        if !prover_admits_fold_reading(
            level,
            &params,
            WitnessCoeffBound::HalfOpen(self.predecessor_coeff_abs),
            self.policy.claim_ext_degree,
        )? {
            return Ok(None);
        }
        let loss = match params.projected_attempt_loss() {
            Ok(loss) => loss,
            Err(AkitaError::UnsupportedSchedule(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        // A recursive fold reads the level's witness before the terminal, so
        // its schedule has at least `level + 3` fold levels; the margin only
        // falls as that count grows.
        if !AttemptMargin::at(level + 3).is_some_and(|margin| margin.admits(loss)) {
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
        core.num_digits_fold = level.placement.response_digits.fold_digits();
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

/// The projected-L2 fold candidates of the level `request` plans when the
/// policy's placement names it, offered beside its digit-range candidates:
/// forms of an evaluation-trace level of one chunk with a raw payload and no
/// setup prefix or layout guide, read after a digit-range fold, at `request`'s
/// ring dimensions. Each best L∞ form of the level in `relation_domain`
/// contributes its split and relation mode, as for the selective-L2
/// candidates.
pub(super) fn projected_level_candidates(
    request: &RecursiveCandidateRequest<'_>,
    search: &RecursiveLevelSearch,
    relation_domain: RelationSearchDomain,
) -> Result<Vec<(CommittedGroupParams, usize)>, AkitaError> {
    let policy = request.policy;
    let mut candidates = Vec::new();
    let Some(placement) = policy
        .projected_l2
        .filter(|placement| placement.fold_level == request.fold_level)
    else {
        return Ok(candidates);
    };
    let crate::InnerBasisSource::BalancedDigits { log_basis } = request.source else {
        return Ok(candidates);
    };
    if search.num_chunks != 1
        || request.opening.is_coefficient_packing()
        || request.payload_mode.is_compressed()
        || request.guide.is_some()
        || search.setup_prefixes.iter().any(Option::is_some)
    {
        return Ok(candidates);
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
    // The seeds, B and D take their shapes from the L∞ table that covers the
    // rings; `ProjectedLevel::finish` keys B and D on the Euclidean table.
    let shape_policy = PlannerPolicy {
        sis_table_digest: akita_params::SisTableDigest::for_outer_opening_dimensions([
            request.dimensions.d_b(),
            request.dimensions.d_d(),
        ]),
        ..*policy
    };
    let shape_request = RecursiveCandidateRequest {
        policy: &shape_policy,
        ..*request
    };
    let context = RecursiveCandidateContext {
        request: &shape_request,
        search,
        source_moment: None,
        successor_policy: SuccessorPolicy::RequireContraction,
    };
    let mut seen = Vec::new();
    for (block_index_bits, seed, _) in &best_linf_candidates_for(&context, relation_domain)? {
        let relation_transition = seed.ring_relation_mode;
        if seen.contains(&(*block_index_bits, relation_transition)) {
            continue;
        }
        seen.push((*block_index_bits, relation_transition));
        let Some(core) = context.candidate_core(*block_index_bits, 1, delta_commit, delta_open)?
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A response digit of radix `2^15` fits the prover's `i16` cells and one of
    /// radix `2^16` does not (`ProverCapacity::admit_fold`), so only the first
    /// placement has projected-L2 forms; a one-digit response takes the opening
    /// radix. Every form passes the level checks at its predecessor's bound.
    /// The request is fold 2 of the dense fp128 plan at `2^16`.
    #[test]
    fn projected_forms_fit_the_prover_and_pass_the_level_checks() {
        use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
        use akita_params::{
            FoldPredecessor, FoldProofShape, ProjectedL2Placement, ProjectedResponseDigits,
            WitnessCoeffBound,
        };

        let predecessor_log_basis = 3;
        let forms = |response_digits| {
            let placement = ProjectedL2Placement {
                fold_level: 2,
                response_digits,
                outer_opening_ring_dims: &[64],
            };
            let mut policy =
                policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
            placement
                .validate(policy.sis_modulus_profile, policy.sis_table_digest)
                .ok()?;
            policy.projected_l2 = Some(placement);
            let request = RecursiveCandidateRequest {
                input_chunks: None,
                policy: &policy,
                payload_mode: akita_params::CommitmentPayloadMode::Raw,
                opening: PlannerOpeningCandidate::evaluation_trace(
                    Dense::ring_challenge_config(64).unwrap(),
                ),
                dimensions: CommitmentRingDims::uniform(64),
                current_witness_len: 494_848,
                source: crate::InnerBasisSource::BalancedDigits {
                    log_basis: predecessor_log_basis,
                },
                log_basis_inner: 3,
                log_basis_open: 3,
                fold_level: 2,
                source_moment: None,
                relation_traversal_order: RelationTraversalOrder::Canonical,
                guide: None,
            };
            let search = prepare_recursive_level_search(&request, RecursiveSetupPrefix::None)
                .unwrap()
                .unwrap();
            let forms = projected_level_candidates(
                &request,
                &search,
                RelationSearchDomain::QuotientAndReduced,
            )
            .unwrap();
            let predecessor = FoldPredecessor::Level(WitnessCoeffBound::HalfOpen(
                akita_params::balanced_signed_digit_abs_bound(predecessor_log_basis).unwrap(),
            ));
            for (params, next_witness_len) in &forms {
                let opening_layout = params
                    .opening_layout_for_final_group(params.group())
                    .unwrap();
                let relation_geometry = params
                    .relation_address_geometry(
                        &opening_layout,
                        policy.claim_ext_degree,
                        1,
                        *next_witness_len,
                    )
                    .unwrap();
                FoldProofShape::derive(
                    params,
                    &opening_layout,
                    policy.claim_ext_degree,
                    relation_geometry,
                    predecessor,
                    None,
                )
                .unwrap();
            }
            Some(forms.len())
        };
        let digit_norm = |log_basis| ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis,
        };
        let Some(radix_8) = forms(digit_norm(8)) else {
            return;
        };
        assert!(radix_8 > 0);
        assert!(forms(digit_norm(15)).unwrap() > 0);
        assert_eq!(forms(digit_norm(16)), Some(0));
        assert!(forms(ProjectedResponseDigits::Direct).unwrap() > 0);
    }
}
