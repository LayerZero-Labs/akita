use super::*;

/// What an adaptation guide's terminal fixes of a priced terminal: the kind
/// of its A route and, on a terminal reading a projected-L2 witness, its
/// draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TerminalGuide {
    pub(crate) route: CandidateInnerRoute,
    pub(crate) draw: (
        akita_challenges::FoldChallengeDistribution,
        akita_params::ChallengeFilter,
    ),
}

impl TerminalGuide {
    pub(crate) fn of(terminal: &akita_params::TerminalFoldParams) -> Self {
        Self {
            route: CandidateInnerRoute::of(terminal.inner.matrix.security_route()),
            draw: (
                terminal.fold_challenge_config,
                terminal.response_shape.layout.challenge_filter(),
            ),
        }
    }
}

/// The terminal-direct response of `terminal_lp` and its estimated bytes, or
/// `None` when the geometry cannot carry one: a multi-chunk last fold level,
/// an input length that is not a multiple of the A-ring dimension, a fold
/// that is not a scalar flat fold, or a fixed inner matrix that cannot admit
/// the directly checked response; or, for a terminal reading a projected-L2
/// witness, the refusals [`projected_terminal_cost`] names: an L-infinity
/// guide, a non-production family, a guide's draw that is infeasible, no
/// secure Euclidean row at the cap, or a prover-backend or cell-width
/// refusal (`AkitaError::UnsupportedSchedule`).
/// Every other refusal is an error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_terminal_direct_suffix_cost(
    policy: &PlannerPolicy,
    input_witness_len: usize,
    terminal_lp: &CommittedGroupParams,
    field_bits: u32,
    key: PolynomialGroupLayout,
    terminal_fold_level: usize,
    source_moment: Option<crate::response_model::SourceMomentEstimate>,
    projected_source: Option<ProjectedSource>,
    guide: Option<TerminalGuide>,
) -> Result<Option<(CandidateTerminalResponse, usize)>, AkitaError> {
    // Scalar same-point root fold: polynomial count at the root, 1 recursively.
    let num_polynomials = if terminal_fold_level == 0 {
        key.num_polynomials()
    } else {
        1
    };
    // The terminal-direct (cleartext) witness is single-chunk by construction:
    // the prover emits the global folded response and one shared `r̂` tail, so
    // chunking the cleartext tail is unsupported. Only the leading activated
    // levels are chunked, as `resolve.rs` requires.
    if terminal_lp.witness_chunk.num_chunks > 1
        || !input_witness_len.is_multiple_of(terminal_lp.d_a())
        || num_polynomials != 1
        || terminal_lp.has_preceding_groups()
    {
        return Ok(None);
    }
    if let Some(source) = projected_source {
        return projected_terminal_cost(
            policy,
            input_witness_len,
            terminal_lp,
            field_bits,
            terminal_fold_level,
            source,
            guide,
        );
    }
    let route_guide = guide.map(|guide| guide.route);
    let rule = akita_params::FoldChallengeRule::SelectiveL2;
    let Some((mut terminal_params, certified_linf_cap)) =
        akita_params::TerminalFoldParams::try_from_expanded_group(terminal_lp.clone())?
    else {
        return Ok(None);
    };
    if route_guide != Some(CandidateInnerRoute::Linf) {
        if let Some(l2_challenge) =
            akita_challenges::selective_l2_challenge_config(terminal_params.d_a())
                .map(akita_challenges::FoldChallengeDistribution::SignedSparse)
        {
            let fold_basis = 1usize
                .checked_shl(terminal_lp.open().digits.log_basis)
                .ok_or_else(|| AkitaError::InvalidSetup("terminal L2 basis overflow".into()))?;
            let response_l2_sq_cap = source_moment
                .and_then(|moment| moment.response_l2_sq_cap(l2_challenge.challenge_l2_sq_max()));
            if let Some(l2_matrix) = akita_schedules::planner_support::selective_l2_inner_matrix(
                policy,
                akita_schedules::planner_support::SelectiveL2CandidateGeometry {
                    fold_level: terminal_fold_level,
                    num_claims: 1,
                    num_chunks: 1,
                    inner_width: terminal_params.inner_width(),
                    ring_dimension: terminal_params.d_a(),
                    fold_basis,
                    fold_digit_count: terminal_lp.num_digits_fold(),
                    fold_challenge_config: &l2_challenge,
                    response_l2_sq_cap,
                    norm_proof_shape: Some(akita_params::PhysicalL2NormProofShape::Direct {
                        physical_response_len: terminal_params
                            .inner_width()
                            .checked_mul(terminal_params.d_a())
                            .ok_or_else(|| {
                                AkitaError::InvalidSetup(
                                    "terminal L2 response length overflow".into(),
                                )
                            })?,
                    }),
                },
            )? {
                if route_guide == Some(CandidateInnerRoute::L2)
                    || l2_matrix.output_rank() < terminal_params.inner.matrix.output_rank()
                {
                    terminal_params.inner.matrix = l2_matrix;
                    terminal_params.fold_challenge_config = l2_challenge;
                }
            }
        }
    }
    let num_fold_coeffs = terminal_params
        .inner_width()
        .checked_mul(terminal_params.d_a())
        .ok_or_else(|| AkitaError::InvalidSetup("terminal response length overflow".into()))?;
    let modeled_encoding_scale = source_moment.and_then(|moment| {
        moment.response_linf_cap(
            terminal_params.fold_challenge_config.challenge_l2_sq_max(),
            terminal_params.blocks.live_blocks,
            1,
            num_fold_coeffs,
            terminal_params.d_a(),
        )
    });
    // For an L2 terminal this scale chooses only the Golomb parameters and
    // byte budget. It is not emitted or enforced as a coefficient cap.
    let encoding_scale = modeled_encoding_scale
        .map(|cap| {
            if terminal_params.response_l2_sq_cap().is_some() {
                cap
            } else {
                cap.min(certified_linf_cap)
            }
        })
        .unwrap_or(certified_linf_cap);
    let witness_shape = TerminalResponseShape::derive(
        &terminal_params,
        encoding_scale,
        policy.terminal_response_policy,
    )?;
    let estimated_terminal_bytes = terminal_response_planner_bytes(
        field_bits,
        &witness_shape,
        terminal_params.response_l2_sq_cap(),
    )?;
    let direct = CandidateTerminalResponse {
        fold_cost: akita_params::FoldChallengeCost::terminal(&terminal_params, rule)?,
        params: terminal_params,
        input_witness_len,
        estimated_direct_payload_bytes: 0,
        response_shape: witness_shape,
        estimated_payload_bytes: estimated_terminal_bytes,
    };
    Ok(Some((direct, estimated_terminal_bytes)))
}

/// Extension seam: projected L2 norm check (#538). A terminal reading the
/// witness `source` of a projected-L2 fold, under the cheaper of the draws
/// [`projected_draws`] offers at its ring dimension
/// ([`projected_terminal_draw_cost`]), or under the guide's draw alone. It
/// is infeasible (`None`) under a guide that fixes an L-infinity route, on a
/// terminal group whose family is not the production one, or when no draw
/// it may take is feasible.
fn projected_terminal_cost(
    policy: &PlannerPolicy,
    input_witness_len: usize,
    terminal_lp: &CommittedGroupParams,
    field_bits: u32,
    terminal_fold_level: usize,
    source: ProjectedSource,
    guide: Option<TerminalGuide>,
) -> Result<Option<(CandidateTerminalResponse, usize)>, AkitaError> {
    if guide.is_some_and(|guide| guide.route == CandidateInnerRoute::Linf) {
        return Ok(None);
    }
    let terminal_params =
        akita_params::TerminalFoldParams::from_expanded_group(terminal_lp.clone());
    let production = terminal_params.fold_challenge_config;
    if !production.is_production_for_ring_dim(terminal_params.d_a()) {
        return Ok(None);
    }
    let mut cheapest: Option<(CandidateTerminalResponse, usize)> = None;
    for draw in projected_draws(
        PlannerOpeningCandidate::evaluation_trace(production),
        terminal_params.d_a(),
    )
    .into_iter()
    .filter(|draw| guide.is_none_or(|guide| guide.draw == *draw))
    {
        let Some((candidate, bytes)) = projected_terminal_draw_cost(
            policy,
            input_witness_len,
            terminal_params.clone(),
            field_bits,
            terminal_fold_level,
            source,
            draw,
        )?
        else {
            continue;
        };
        if cheapest
            .as_ref()
            .is_none_or(|(_, cheapest_bytes)| bytes < *cheapest_bytes)
        {
            cheapest = Some((candidate, bytes));
        }
    }
    Ok(cheapest)
}

/// Extension seam: projected L2 norm check (#538). The terminal
/// `terminal_params` reading the witness `source` of a projected-L2 fold,
/// drawing `config` under `filter`: its A route is L2 at the fold attempt's
/// acceptance cap
/// ([`akita_params::TerminalFoldParams::projected_acceptance_cap`]), priced
/// at the drawn family's collision operator bound over one `Direct` shape,
/// and its response shape stores the filter choice. It is infeasible
/// (`None`) when `filter` cannot draw `config` there
/// ([`akita_params::ChallengeFilter::check_draw`]), without a secure
/// Euclidean row at that cap, when the draw's pool-exhaustion loss exceeds
/// the margin at the schedule's fold levels, or
/// when the build, the prover backend or the policy's cells refuse it
/// (`AkitaError::UnsupportedSchedule`): the build without the `projected-l2`
/// feature, the backend its reading of the witness or its response, the
/// cells its `X_term`.
fn projected_terminal_draw_cost(
    policy: &PlannerPolicy,
    input_witness_len: usize,
    mut terminal_params: akita_params::TerminalFoldParams,
    field_bits: u32,
    terminal_fold_level: usize,
    source: ProjectedSource,
    (config, filter): (
        akita_challenges::FoldChallengeDistribution,
        akita_params::ChallengeFilter,
    ),
) -> Result<Option<(CandidateTerminalResponse, usize)>, AkitaError> {
    terminal_params.fold_challenge_config = config;
    if filter.check_draw(&config, terminal_params.d_a()).is_err() {
        return Ok(None);
    }
    let rule = akita_params::FoldChallengeRule::ProjectedL2(filter);
    let (family, loss) = match terminal_params
        .fold_challenge_family(rule)
        .and_then(|family| Ok((family, terminal_params.attempt_loss(rule)?)))
    {
        Ok(drawn) => drawn,
        Err(AkitaError::UnsupportedSchedule(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let num_fold_levels = terminal_fold_level
        .checked_add(1)
        .ok_or_else(|| AkitaError::InvalidSetup("terminal fold level overflow".into()))?;
    if !akita_params::AttemptMargin::at(num_fold_levels).is_some_and(|margin| margin.admits(loss)) {
        return Ok(None);
    }
    let cap = terminal_params.projected_acceptance_cap(policy.claim_ext_degree, source.energy)?;
    let physical_response_len = terminal_params
        .inner_width()
        .checked_mul(terminal_params.d_a())
        .ok_or_else(|| AkitaError::InvalidSetup("terminal response length overflow".into()))?;
    let Some(matrix) = akita_schedules::planner_support::l2_inner_matrix(
        policy,
        terminal_params.d_a(),
        terminal_params.inner_width(),
        family.collision_operator_bound(),
        cap,
        akita_params::PhysicalL2NormProofShape::Direct {
            physical_response_len,
        },
    )?
    else {
        return Ok(None);
    };
    terminal_params.inner.matrix = matrix;
    let producer = terminal_fold_level.checked_sub(1).ok_or_else(|| {
        AkitaError::Internal("a terminal reading a projected-L2 witness at the root".into())
    })?;
    let capacity = &akita_params::PROVER_CAPACITY;
    let admitted = capacity
        .admit_witness_reader(
            producer,
            akita_params::WitnessCoeffBound::Closed(source.abs),
            akita_params::FoldSuccessor::Terminal(&terminal_params),
            policy.claim_ext_degree,
        )
        .and_then(|()| {
            capacity.admit_terminal_response(&terminal_params, policy.claim_ext_degree, source.abs)
        })
        .and_then(|()| {
            terminal_params.coeff_width(
                policy.terminal_response_policy,
                akita_params::TerminalSource::ProjectedL2,
                policy.claim_ext_degree,
                source.abs,
            )
        });
    match admitted {
        Ok(_) => {}
        Err(AkitaError::UnsupportedSchedule(_)) => return Ok(None),
        Err(error) => return Err(error),
    }
    // Every honest accepted response has coefficients within
    // `X_term = min(⌊√cap⌋, β_∞)`, which sizes the payload when the policy
    // leaves the encoding to the scale.
    let encoding_scale = cap
        .isqrt()
        .min(terminal_params.response_beta_inf(policy.claim_ext_degree, source.abs)?);
    let witness_shape = TerminalResponseShape::derive(
        &terminal_params,
        encoding_scale,
        policy.terminal_response_policy,
    )?
    .with_challenge_filter(filter)?;
    let estimated_terminal_bytes = terminal_response_planner_bytes(
        field_bits,
        &witness_shape,
        terminal_params.response_l2_sq_cap(),
    )?;
    // The suffix search reads the terminal's rule from its parameters
    // (`TerminalFoldParams::fold_challenge_rule`), so they carry the filter.
    terminal_params.response_shape = witness_shape.clone();
    let direct = CandidateTerminalResponse {
        fold_cost: akita_params::FoldChallengeCost::terminal(&terminal_params, rule)?,
        params: terminal_params,
        input_witness_len,
        estimated_direct_payload_bytes: 0,
        response_shape: witness_shape,
        estimated_payload_bytes: estimated_terminal_bytes,
    };
    Ok(Some((direct, estimated_terminal_bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_rejects_an_input_not_divisible_by_its_a_ring() {
        let policy = akita_config::policy_of::<akita_config::proof_optimized::fp128::Dense>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        let challenge = akita_challenges::FoldChallengeDistribution::production_for_ring_dim(256)
            .expect("D256 challenge");
        let params = CommittedGroupParams::params_only(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            256,
            2,
            2,
            2,
            2,
            challenge,
        );
        let terminal = try_terminal_direct_suffix_cost(
            &policy,
            257,
            &params,
            128,
            PolynomialGroupLayout::new(8, 1),
            1,
            None,
            None,
            None,
        )
        .expect("terminal pricing");
        assert!(terminal.is_none());
    }

    #[test]
    fn terminal_route_guide_preserves_either_feasible_route() {
        use crate::schedule_params::PlannerOpeningCandidate;
        use akita_config::{
            policy_of, proof_optimized::fp128::OneHot, CommitmentConfig, RecursiveCommitmentConfig,
        };
        use akita_params::{ChallengeFilter, InnerCommitSecurityRoute};

        type Recursive = RecursiveCommitmentConfig<OneHot>;
        let policy = policy_of::<Recursive>(akita_params::ChunkedWitnessCfg::default_non_chunked());
        let source_moment = crate::response_model::SourceMomentEstimate::new(1_000_000);
        let request = RecursiveCandidateRequest {
            input_chunks: None,
            policy: &policy,
            payload_mode: akita_params::CommitmentPayloadMode::Compressed,
            opening: PlannerOpeningCandidate::evaluation_trace(
                Recursive::ring_challenge_config(64).expect("challenge config"),
            ),
            dimensions: CommitmentRingDims::uniform(64),
            current_witness_len: 948_672,
            source: crate::InnerBasisSource::BalancedDigits { log_basis: 4 },
            log_basis_inner: 4,
            log_basis_open: 4,
            fold_level: 3,
            source_moment,
            relation_traversal_order: RelationTraversalOrder::Canonical,
            projected_ancestor: None,
            projected_l2_offer: policy.projected_l2.map(|placement| {
                crate::schedule_params::ProjectedL2Offer::placed(placement.levels)
            }),
            guide: None,
        };
        let candidate = derive_terminal_candidates(request)
            .expect("terminal candidates")
            .into_iter()
            .find(|candidate| {
                try_terminal_direct_suffix_cost(
                    &policy,
                    request.current_witness_len,
                    candidate,
                    policy.decomposition.field_bits(),
                    PolynomialGroupLayout::singleton(1),
                    request.fold_level,
                    source_moment,
                    None,
                    None,
                )
                .ok()
                .flatten()
                .is_some_and(|(terminal, _)| {
                    matches!(
                        terminal.params.inner.matrix.security_route(),
                        InnerCommitSecurityRoute::L2 { .. }
                    )
                })
            })
            .expect("fixture where unguided terminal pricing prefers L2");

        let (guided, _) = try_terminal_direct_suffix_cost(
            &policy,
            request.current_witness_len,
            &candidate,
            policy.decomposition.field_bits(),
            PolynomialGroupLayout::singleton(1),
            request.fold_level,
            source_moment,
            None,
            Some(TerminalGuide {
                route: CandidateInnerRoute::Linf,
                draw: (
                    candidate.fold_challenge_config(),
                    ChallengeFilter::Unfiltered,
                ),
            }),
        )
        .expect("terminal pricing")
        .expect("the frozen Linf terminal remains feasible");
        assert!(matches!(
            guided.params.inner.matrix.security_route(),
            InnerCommitSecurityRoute::Linf(_)
        ));
        assert_eq!(
            guided.params.fold_challenge_config,
            candidate.fold_challenge_config()
        );

        let non_improving_l2 = derive_terminal_candidates(request)
            .expect("terminal candidates")
            .into_iter()
            .find_map(|candidate| {
                let (unguided, _) = try_terminal_direct_suffix_cost(
                    &policy,
                    request.current_witness_len,
                    &candidate,
                    policy.decomposition.field_bits(),
                    PolynomialGroupLayout::singleton(1),
                    request.fold_level,
                    source_moment,
                    None,
                    None,
                )
                .ok()??;
                let (guided, _) = try_terminal_direct_suffix_cost(
                    &policy,
                    request.current_witness_len,
                    &candidate,
                    policy.decomposition.field_bits(),
                    PolynomialGroupLayout::singleton(1),
                    request.fold_level,
                    source_moment,
                    None,
                    Some(TerminalGuide {
                        route: CandidateInnerRoute::L2,
                        draw: (
                            candidate.fold_challenge_config(),
                            ChallengeFilter::Unfiltered,
                        ),
                    }),
                )
                .ok()??;
                (matches!(
                    unguided.params.inner.matrix.security_route(),
                    InnerCommitSecurityRoute::Linf(_)
                ) && matches!(
                    guided.params.inner.matrix.security_route(),
                    InnerCommitSecurityRoute::L2 { .. }
                ))
                .then_some(guided)
            })
            .expect("fixture where a feasible L2 route is not the greedy winner");
        assert!(matches!(
            non_improving_l2.params.inner.matrix.security_route(),
            InnerCommitSecurityRoute::L2 { .. }
        ));
    }

    /// A terminal reading a projected-L2 witness at ring dimension 64 is
    /// offered the certified `(31, 11)` shell beside the unfiltered
    /// production family, and takes it exactly where it is cheaper: its
    /// `Γ = 18` against `κ₁ = 51` lowers A's rank on some candidates and
    /// leaves the unfiltered draw no dearer on others.
    #[test]
    fn a_terminal_reading_a_projected_witness_takes_the_cheaper_draw() {
        use akita_challenges::{FoldChallengeDistribution, D64_SELECTIVE_L2_CHALLENGE_CONFIG};
        use akita_config::{
            policy_of, proof_optimized::fp128::OneHot, CommitmentConfig, RecursiveCommitmentConfig,
        };
        use akita_params::{ChallengeFilter, TerminalResponsePolicyId};

        type Recursive = RecursiveCommitmentConfig<OneHot>;
        if !crate::projected_l2_build() {
            return;
        }
        let policy = PlannerPolicy {
            terminal_response_policy: TerminalResponsePolicyId::I32CellsSearchedRiceV1,
            ..policy_of::<Recursive>(akita_params::ChunkedWitnessCfg::default_non_chunked())
        };
        let current_witness_len = 8_192;
        let abs = 8;
        let energy = current_witness_len as u128 * u128::from(abs).pow(2);
        let source = ProjectedSource {
            abs,
            energy,
            honest_energy: energy,
        };
        let request = RecursiveCandidateRequest {
            input_chunks: None,
            policy: &policy,
            payload_mode: akita_params::CommitmentPayloadMode::Compressed,
            opening: PlannerOpeningCandidate::evaluation_trace(
                Recursive::ring_challenge_config(64).expect("challenge config"),
            ),
            dimensions: CommitmentRingDims::uniform(64),
            current_witness_len,
            source: crate::InnerBasisSource::BalancedDigits { log_basis: 4 },
            log_basis_inner: 4,
            log_basis_open: 4,
            fold_level: 3,
            source_moment: None,
            relation_traversal_order: RelationTraversalOrder::Canonical,
            projected_ancestor: None,
            projected_l2_offer: None,
            guide: None,
        };
        let field_bits = policy.decomposition.field_bits();
        let unfiltered_draw = (
            FoldChallengeDistribution::production_for_ring_dim(64).expect("D64 production"),
            ChallengeFilter::Unfiltered,
        );
        let certified_draw = (
            FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG),
            ChallengeFilter::Certified,
        );
        let mut certified_taken = None;
        let mut unfiltered_kept = false;
        for candidate in derive_terminal_candidates(request).expect("terminal candidates") {
            let Some((chosen, _)) = try_terminal_direct_suffix_cost(
                &policy,
                current_witness_len,
                &candidate,
                field_bits,
                PolynomialGroupLayout::singleton(1),
                request.fold_level,
                None,
                Some(source),
                None,
            )
            .expect("terminal pricing") else {
                continue;
            };
            let draw_cost = |draw| {
                projected_terminal_draw_cost(
                    &policy,
                    current_witness_len,
                    akita_params::TerminalFoldParams::from_expanded_group(candidate.clone()),
                    field_bits,
                    request.fold_level,
                    source,
                    draw,
                )
                .expect("draw pricing")
            };
            let (Some((_, certified_bytes)), Some((unfiltered, unfiltered_bytes))) =
                (draw_cost(certified_draw), draw_cost(unfiltered_draw))
            else {
                continue;
            };
            let filter = chosen.response_shape.layout.challenge_filter();
            if certified_bytes < unfiltered_bytes {
                assert_eq!(filter, ChallengeFilter::Certified);
                certified_taken.get_or_insert((chosen, unfiltered));
            } else {
                assert_eq!(filter, ChallengeFilter::Unfiltered);
                unfiltered_kept = true;
            }
        }
        assert!(
            unfiltered_kept,
            "a terminal whose unfiltered draw is no dearer"
        );
        let (chosen, unfiltered) =
            certified_taken.expect("a terminal whose certified draw is cheaper");
        assert_eq!(
            (
                chosen.params.fold_challenge_config,
                chosen.response_shape.layout.challenge_filter()
            ),
            (
                FoldChallengeDistribution::SignedSparse(D64_SELECTIVE_L2_CHALLENGE_CONFIG),
                ChallengeFilter::Certified
            )
        );
        assert_eq!(
            chosen
                .params
                .fold_challenge_family(
                    chosen
                        .params
                        .fold_challenge_rule(akita_params::TerminalSource::ProjectedL2)
                )
                .expect("certified family")
                .collision_operator_bound(),
            18
        );
        assert!(
            chosen.params.inner.matrix.output_rank() < unfiltered.params.inner.matrix.output_rank()
        );
    }
}
