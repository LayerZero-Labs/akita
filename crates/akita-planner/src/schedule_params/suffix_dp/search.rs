use super::*;
use crate::schedule_params::{ProjectedL2Offer, ReducedTransitionRejection};

struct OpeningSearch<'a> {
    state: SuffixState<'a>,
    depth: usize,
    open_log_basis: u32,
    opening_layout: &'a OpeningClaimsLayout,
    require_child_fold: bool,
    guide_scope: Option<GuideScope>,
    query_search: QuerySearch,
}

struct ChildPlan<'a> {
    chunk_shape: Option<akita_params::WitnessChunkShape>,
    params: &'a CommittedGroupParams,
    checked_level: &'a Arc<CheckedFoldLevel>,
    fold_cost: akita_params::FoldChallengeCost,
    next_witness_len: usize,
    next_source_moment: Option<crate::response_model::SourceMomentEstimate>,
    next_projected: Option<ProjectedAncestor>,
    terminal_successor: bool,

    natural_setup_field_len: usize,
    direct_edge_is_admissible: bool,
    prune_direct_edge: bool,
}

struct PlannedChildren {
    direct: Option<Arc<SuffixResult>>,
    offloaded: Option<Arc<SuffixResult>>,
}

fn adaptation_guide_allows_state(ctx: &SuffixCtx<'_>, state: SuffixState<'_>) -> bool {
    let Some(guide) = ctx.adaptation_guide else {
        return true;
    };
    if state.level == 0 {
        return state.topology.incoming_setup_prefix().is_none();
    }
    if let Some(step) = guide.recursive_folds.get(state.level - 1) {
        return state.topology.incoming_setup_prefix().is_some()
            == step.params.setup_prefix().is_some();
    }
    state.level == guide.recursive_folds.len() + 1
        && state.topology.incoming_setup_prefix().is_none()
}

fn plan_candidate_children(
    ctx: &SuffixCtx<'_>,
    memo: &mut ScheduleMemo,
    search: &OpeningSearch<'_>,
    plan: ChildPlan<'_>,
) -> Result<PlannedChildren, AkitaError> {
    let state = search.state;
    let Some(child_query_search) = search.query_search.child(
        ctx,
        state,
        search.opening_layout,
        plan.params,
        plan.checked_level,
        plan.fold_cost,
    )?
    else {
        return Ok(PlannedChildren {
            direct: None,
            offloaded: None,
        });
    };
    let guided_successor_is_offloaded = (state.level == 0)
        .then_some(ctx.root_setup_mode)
        .flatten()
        .map(|mode| mode == akita_params::SetupContributionMode::Recursive)
        .or_else(|| {
            ctx.adaptation_guide.map(|guide| {
                guide
                    .recursive_folds
                    .get(state.level)
                    .is_some_and(|successor| successor.params.setup_prefix().is_some())
            })
        });
    let input_chunks = plan.chunk_shape.map(Arc::new);
    let projected = plan.next_projected;
    let direct_child = if guided_successor_is_offloaded == Some(true)
        || !plan.direct_edge_is_admissible
        || plan.prune_direct_edge
    {
        None
    } else if search.depth == MAX_RECURSION_DEPTH {
        Some(empty_suffix_result())
    } else {
        Some(derive_selected_suffix_schedule(
            ctx,
            memo,
            SuffixState {
                input_chunks: input_chunks.as_ref(),
                level: state.level + 1,
                current_witness_len: plan.next_witness_len,
                current_lb: search.open_log_basis,
                terminal_only: plan.terminal_successor,
                projected,
                source_moment: plan.next_source_moment,
                dimension_ceiling: plan.params.role_dims(),
                topology: state
                    .topology
                    .direct_successor(plan.params.payload_mode, plan.params.ring_relation_mode),
            },
            search.depth + 1,
            child_query_search.clone(),
        )?)
    };
    let offload_search_enabled = ctx.policy.recursive_setup_planning
        && ctx
            .policy
            .recursive_setup_search_policy
            .admits_offloaded_edge_at(state.level)
        // An offloaded edge accepts only a child suffix with at least two
        // folds. That topology cannot fit at the last two depths.
        && search.depth + 2 < MAX_RECURSION_DEPTH;
    if offload_search_enabled
        && plan.params.payload_mode.is_compressed()
        && plan.params.ring_relation_mode.is_reduced_evaluation()
    {
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_reduced_rejection(ReducedTransitionRejection::OutgoingSetupOffload);
        }
    }
    let offloaded_child = SuffixTopology::offloaded_successor(
        plan.params.ring_relation_mode,
        plan.params.payload_mode,
        plan.natural_setup_field_len,
    )
    .filter(|_| guided_successor_is_offloaded != Some(false) && offload_search_enabled)
    .map(|topology| {
        derive_selected_suffix_schedule(
            ctx,
            memo,
            SuffixState {
                input_chunks: input_chunks.as_ref(),
                level: state.level + 1,
                current_witness_len: plan.next_witness_len,
                current_lb: search.open_log_basis,
                terminal_only: plan.terminal_successor,
                projected,
                source_moment: plan.next_source_moment,
                dimension_ceiling: plan.params.role_dims(),
                topology,
            },
            search.depth + 1,
            child_query_search.clone(),
        )
    })
    .transpose()?;
    Ok(PlannedChildren {
        direct: direct_child,
        offloaded: offloaded_child,
    })
}

fn price_planned_fold_candidate(
    ctx: &SuffixCtx<'_>,
    memo: &mut ScheduleMemo,
    search: &OpeningSearch<'_>,
    guide: Option<(CompleteObjectiveBound, usize)>,
    candidate: PlannedFoldCandidate,
    frontiers: &mut StateFrontiers,
) -> Result<bool, AkitaError> {
    let state = search.state;
    let PlannedFoldCandidate {
        chunk_shape,
        params,
        checked_level,
        fold_cost,
        next_witness_len,
        opening_reduction_bytes: _,
        next_source_moment,
        next_projected,
        terminal_successor,
    } = candidate;
    if let Some(natural_prefix_len) = state.topology.incoming_setup_prefix() {
        let padded_prefix_len = akita_params::padded_setup_prefix_len(natural_prefix_len);
        if !offloaded_witness_contracts(
            state.current_witness_len,
            state.current_lb,
            padded_prefix_len,
            ctx.policy.decomposition.field_bits(),
            next_witness_len,
            search.open_log_basis,
            ctx.policy.min_offloaded_witness_contraction,
        )? {
            return Ok(false);
        }
    }
    let natural_len = guide.map(|(_, natural_len)| natural_len).map_or_else(
        || active_setup_field_len(&params, search.opening_layout),
        Ok,
    )?;
    let offloaded_setup_field_len = natural_len.max(
        ctx.root_lookup_key
            .filter(|_| ctx.level_zero_is_root && state.level == 0)
            .map_or(0, |key| key.root_accumulated_setup_prefix_len),
    );
    let direct_edge_is_admissible =
        state
            .topology
            .incoming_setup_prefix()
            .is_none_or(|incoming_len| {
                akita_params::padded_setup_prefix_len(natural_len)
                    < akita_params::padded_setup_prefix_len(incoming_len)
            });
    if matches!(search.guide_scope, Some(GuideScope::CompleteRoot))
        && guide.is_some_and(|(lower_bound, _)| {
            frontiers
                .projected
                .by_parent_cost
                .values()
                .flat_map(frontier::ProjectedObjectiveChoices::setup_candidates)
                .any(|candidate| {
                    complete_root_is_skipped(ctx.policy, lower_bound, candidate.metrics())
                })
        })
    {
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_guided_direct_edge_prune();
        }
        return Ok(false);
    }
    let prune_direct_edge = if direct_edge_is_admissible {
        guide
            .zip(search.guide_scope)
            .map(|((lower_bound, _), guide_scope)| {
                direct_edge_bound_is_strictly_worse(
                    ctx.policy,
                    guide_scope,
                    &params,
                    natural_len,
                    lower_bound,
                    &frontiers.projected,
                )
            })
            .transpose()?
            .unwrap_or(false)
    } else {
        false
    };
    if prune_direct_edge {
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_guided_direct_edge_prune();
        }
        if !ctx.policy.recursive_setup_planning {
            return Ok(false);
        }
    }
    let children = plan_candidate_children(
        ctx,
        memo,
        search,
        ChildPlan {
            chunk_shape,
            params: &params,
            checked_level: &checked_level,
            fold_cost,
            next_witness_len,
            next_source_moment,
            next_projected,
            terminal_successor,

            natural_setup_field_len: offloaded_setup_field_len,
            direct_edge_is_admissible,
            prune_direct_edge,
        },
    )?;
    let completes = [&children.direct, &children.offloaded]
        .into_iter()
        .flatten()
        .any(|suffix| {
            suffix.setup_candidates().next().is_some()
                || suffix.payload_candidates().next().is_some()
        });
    price_level_candidate_with_children(
        ctx,
        state,
        search.opening_layout,
        LevelCandidateEdge {
            params: &params,
            checked_level: &checked_level,
            fold_cost,
            natural_setup_field_len: natural_len,
            offloaded_setup_field_len,
            require_child_fold: search.require_child_fold,
        },
        CandidateChildren {
            direct: children.direct.as_deref(),
            offloaded: children.offloaded.as_deref(),
        },
        frontiers,
    )?;
    Ok(completes)
}

fn finish_state(retains_setup_projection: bool, frontiers: StateFrontiers) -> SuffixResult {
    let mut payload_only = BTreeMap::new();
    let mut setup_and_payload = BTreeMap::new();
    for (key, choices) in frontiers.projected.by_parent_cost {
        if retains_setup_projection {
            setup_and_payload.insert(key, choices.into_objective_choices());
        } else {
            let candidates = choices.into_payload_candidates();
            if !candidates.is_empty() {
                payload_only.insert(key, candidates);
            }
        }
    }
    SuffixResult {
        payload_only,
        setup_and_payload,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_candidate_batch(
    ctx: &SuffixCtx<'_>,
    memo: &mut ScheduleMemo,
    state: SuffixState<'_>,
    depth: usize,
    open_log_basis: u32,
    opening_layout: &OpeningClaimsLayout,
    is_root_level: bool,
    require_child_fold: bool,
    generated: candidates::GeneratedCandidates,
    frontiers: &mut StateFrontiers,
    query_search: &QuerySearch,
    rollout: Option<&mut Rollout>,
) -> Result<(), AkitaError> {
    let generated_candidate_count = generated
        .terminal
        .len()
        .saturating_add(generated.folds.len());
    let required_level = ctx.projected_l2_route.required_level(ctx.policy);
    let terminal_follows_placement = required_level.is_some_and(|level| state.level > level)
        && ctx.projected_l2_route.requires_terminal_after_placement();
    let projected_source = state.projected_source();
    let mut terminal = if required_level.is_some_and(|level| state.level <= level) {
        Vec::new()
    } else {
        generated.terminal
    };
    if let Some(replay) = ctx.projected_l2_replay {
        terminal.retain(|candidate| replay.admits_terminal(state.level, candidate));
    }
    if ctx
        .level_path
        .is_some_and(|path| !path.completes_at(state.level))
    {
        terminal.clear();
    }
    let mut generated_folds = Vec::new();
    for candidate in generated.folds {
        if ctx
            .projected_l2_replay
            .is_some_and(|replay| !replay.admits_fold(state.level, &candidate.params))
        {
            continue;
        }
        if terminal_follows_placement
            || (required_level == Some(state.level) && candidate.params.projected_l2.is_none())
        {
            continue;
        }
        if let Some(source) = projected_source {
            // Under an offer that chains projected-L2 levels, a level reading
            // a projected-L2 witness takes a projected-L2 form or the
            // terminal: the response model sizes a digit-range level's fold
            // digits from balanced response planes
            // (`response_model::next_source_moment`), which a projected-L2
            // level's unreduced top plane is not.
            if candidate.params.projected_l2.is_none()
                && ctx.projected_l2_offer.is_some_and(ProjectedL2Offer::chains)
            {
                continue;
            }
            if !crate::schedule_params::prover_admits_fold_reading(
                state.level,
                &candidate.params,
                akita_params::FoldPredecessor::Level(akita_params::WitnessCoeffBound::Closed(
                    source.abs,
                )),
                ctx.policy.claim_ext_degree,
            )? || !candidate
                .params
                .carries_projected_source_response(source.honest_energy)?
            {
                continue;
            }
        }
        generated_folds.push(candidate);
    }
    let terminal_candidate_count = terminal.len();
    for candidate in terminal {
        let natural_len = active_setup_field_len(&candidate, opening_layout)?;
        price_terminal_candidate(ctx, state, query_search, &candidate, natural_len, frontiers)?;
    }
    let folds = match ctx.setup_field_budget {
        // A fold whose own level setup exceeds the budget fits no schedule.
        Some(budget) => {
            let mut admitted = Vec::new();
            for candidate in generated_folds {
                if budget.admits(level_setup_field_elements(&candidate.params)?) {
                    admitted.push(candidate);
                }
            }
            admitted
        }
        None => generated_folds,
    };
    let candidates_with_source = attach_source_moments(ctx, state, is_root_level, folds)?;
    // Complete-root candidates are traversed in exact lower-bound order.
    // Recursive states do not have that global admission rule and retain
    // local Pareto pruning.
    let candidates = if is_root_level || matches!(query_search, QuerySearch::Restricted(_)) {
        candidates_with_source
    } else {
        prune::level_candidates(
            opening_layout,
            state.input_chunks.is_some(),
            candidates_with_source,
        )?
    };
    if let Some(rollout) = rollout {
        for candidate in candidates {
            let lower_bound = direct_edge_lower_bound(
                ctx.policy,
                &candidate.params,
                &candidate.checked_level,
                opening_layout,
                candidate.next_witness_len,
                active_setup_field_len(&candidate.params, opening_layout)?,
            )?;
            rollout.offer(
                score_per_contracted_bit(
                    lower_bound.exact_score(),
                    state.current_witness_len,
                    candidate.next_witness_len,
                ),
                open_log_basis,
                candidate,
            );
        }
        return Ok(());
    }
    if let Some(path) = ctx.level_path.filter(|path| path.lists_at(state.level)) {
        let state_key = state.memo_key(ctx.policy);
        for candidate in candidates {
            path.record(ListedFold {
                state: state_key.clone(),
                open_log_basis,
                edge_lower_bound: direct_edge_lower_bound(
                    ctx.policy,
                    &candidate.params,
                    &candidate.checked_level,
                    opening_layout,
                    candidate.next_witness_len,
                    active_setup_field_len(&candidate.params, opening_layout)?,
                )?,
                candidate: FoldCandidate {
                    params: candidate.params,
                    next_witness_len: candidate.next_witness_len,
                    checked_level: Some(Arc::unwrap_or_clone(candidate.checked_level)),
                    terminal_successor: candidate.terminal_successor,
                },
            });
        }
        return Ok(());
    }
    if let Some(diagnostics) = ctx.diagnostics {
        diagnostics.record_candidates(
            generated_candidate_count,
            terminal_candidate_count.saturating_add(candidates.len()),
        );
    }
    if candidates.is_empty() {
        return Ok(());
    }
    let incoming_setup_prefix = state.topology.incoming_setup_prefix();
    let guide_scope = GuideScope::for_state(is_root_level, incoming_setup_prefix);
    let traversal = candidate_traversal(ctx.policy, guide_scope, opening_layout, candidates)?;
    for (guide, candidate) in traversal {
        let opening_layout = candidate
            .params
            .opening_layout_for_final_group(candidate.params.group())?;
        let search = OpeningSearch {
            state,
            depth,
            open_log_basis,
            opening_layout: &opening_layout,
            require_child_fold,
            guide_scope,
            query_search: query_search.clone(),
        };
        price_planned_fold_candidate(ctx, memo, &search, guide, candidate, frontiers)?;
    }
    Ok(())
}

/// The forms of a [`Rollout`], first in exact score per contracted bit,
/// whose terminal completions it prices before taking the least. Each one
/// more prices a fold and the terminal after it at every rolled-out level,
/// so it trades completion time for a completion that misjudges a path's
/// prefix less often. On `an_every_level_placement_never_worsens_the_objective`
/// at `2^12`, 32 plans 65,946 bytes, 16 plans 65,951 and 8 plans 67,961. For
/// `2^26` fp128 dense coefficients under an every-level placement of ring-32
/// B and D and opening radices `2^3` to `2^8`, pricing every form's terminal
/// completion plans 62,243 model bytes in 2,092 s single-threaded and 32
/// plans 62,259 in 831 s.
const TERMINAL_COMPLETION_FORMS: usize = 32;

/// A level past a beam path that reads a projected-L2 witness: it takes the
/// terminal or the first of its forms, over every opening radix, whose suffix
/// completes. The forms that contract go first, in order of exact score per
/// contracted bit (`score_per_contracted_bit`), ties in the order the level
/// derives them, except that the first [`TERMINAL_COMPLETION_FORMS`] of them
/// go in order of their terminal completions: the least exact score of the
/// form followed by the terminal alone (`SuffixState::terminal_only`), those
/// the terminal cannot follow after the others. A form the terminal can
/// follow completes, so the level prices the suffix of the form whose
/// terminal completion is least. Ordering by the form's edge alone, a form
/// cheap per contracted bit whose witness no cheap suffix reads can complete
/// first.
///
/// The forms keyed `u128::MAX` come last, so they are derived only when none
/// of the others completes, and the others without the projected-L2 forms
/// that do not contract ([`ProjectedFormScope::Contracting`]), every one of
/// which is keyed `u128::MAX`. A form's key reads only the form, and the
/// level's pruning compares only forms of one next witness length, so each
/// pass collects the forms, in the order, that one pass over the full set
/// would.
pub(super) struct Rollout {
    pass: RolloutPass,
    forms: Vec<RolloutForm>,
}

/// The forms a [`Rollout`] collects in one pass over its level's opening
/// radices.
#[derive(Clone, Copy, Eq, PartialEq)]
enum RolloutPass {
    /// The forms keyed below `u128::MAX`, each of which contracts.
    Contracting,
    /// The forms keyed `u128::MAX`.
    Remaining,
}

/// A form a [`Rollout`] collects at one opening radix, with its key.
struct RolloutForm {
    key: u128,
    open_log_basis: u32,
    candidate: PlannedFoldCandidate,
}

impl Rollout {
    const fn new() -> Self {
        Self {
            pass: RolloutPass::Contracting,
            forms: Vec::new(),
        }
    }

    /// The projected-L2 forms the level derives in this pass.
    const fn projected_scope(&self) -> ProjectedFormScope {
        match self.pass {
            RolloutPass::Contracting => ProjectedFormScope::Contracting,
            RolloutPass::Remaining => ProjectedFormScope::Planned,
        }
    }

    fn offer(&mut self, key: u128, open_log_basis: u32, candidate: PlannedFoldCandidate) {
        if (key == u128::MAX) == (self.pass == RolloutPass::Remaining) {
            self.forms.push(RolloutForm {
                key,
                open_log_basis,
                candidate,
            });
        }
    }

    /// This pass's forms in key order, ties in collection order.
    fn take_ordered(&mut self) -> Vec<RolloutForm> {
        let mut forms = std::mem::take(&mut self.forms);
        forms.sort_by_key(|form| form.key);
        forms
    }
}

/// `exact_score` per bit a fold contracting a witness of `current_witness_len`
/// coefficients to `next_witness_len` contracts it by, in units of `2^-16`
/// of a score per bit, rounded down; the largest key when it does not
/// contract.
pub(super) fn score_per_contracted_bit(
    exact_score: u128,
    current_witness_len: usize,
    next_witness_len: usize,
) -> u128 {
    let contracted = fixed_point_log2(current_witness_len)
        .saturating_sub(fixed_point_log2(next_witness_len.max(1)));
    if contracted == 0 {
        return u128::MAX;
    }
    exact_score.saturating_mul(1 << LOG2_FRACTION_BITS) / u128::from(contracted)
}

/// The fractional bits of [`fixed_point_log2`].
const LOG2_FRACTION_BITS: u32 = 16;

/// `log2(x)` for `x > 0`, rounded down to `2^-16`: the integer part from the
/// leading bit, then one fractional bit per squaring of the mantissa.
fn fixed_point_log2(x: usize) -> u64 {
    let integer = x.ilog2();
    // The mantissa `x / 2^integer`, in `[1, 2)`, with 62 fractional bits.
    let mut mantissa = if integer <= 62 {
        (x as u128) << (62 - integer)
    } else {
        (x as u128) >> (integer - 62)
    };
    let mut log = u64::from(integer) << LOG2_FRACTION_BITS;
    for bit in (0..LOG2_FRACTION_BITS).rev() {
        mantissa = (mantissa * mantissa) >> 62;
        if mantissa >= 1 << 63 {
            mantissa >>= 1;
            log |= 1 << bit;
        }
    }
    log
}

/// Derive the suffix frontier for the selected recursive schedule at
/// `(level, current_witness_len, current_lb)`.
pub(crate) fn derive_selected_suffix_schedule(
    ctx: &SuffixCtx<'_>,
    memo: &mut ScheduleMemo,
    state: SuffixState<'_>,
    depth: usize,
    query_search: QuerySearch,
) -> Result<Arc<SuffixResult>, AkitaError> {
    if !adaptation_guide_allows_state(ctx, state) {
        return Ok(empty_suffix_result());
    }
    let policy = ctx.policy;
    let relation_phase = state.topology.relation_phase();
    if let Some(diagnostics) = ctx.diagnostics {
        diagnostics.record_suffix_call(relation_phase);
    }
    let memo_key = state.memo_key(policy);
    let memoized = ctx
        .level_path
        .is_none_or(|path| path.completes_at(state.level));
    // Memo entries are objective optima under the context's setup budget,
    // independent of any root query-prefix restriction. The setup budget is
    // not part of the memo key, so a memo must not outlive its budget; the V6
    // planner builds a fresh memo for every budget pass. A restricted caller
    // reuses the cached result when it fits its exact root prefix; otherwise
    // it recomputes this state locally and never replaces the primary entry.
    if let (true, QuerySearch::Restricted(prefix)) = (memoized, &query_search) {
        let cached = memo.get(&memo_key).cloned().map_or_else(
            || derive_selected_suffix_schedule(ctx, memo, state, depth, QuerySearch::Unconstrained),
            Ok,
        )?;
        if prefix.admits_result(policy, ctx.challenge_order, &cached)? {
            if let Some(diagnostics) = ctx.diagnostics {
                diagnostics.record_memo_result(relation_phase, true);
            }
            return Ok(cached);
        }
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_memo_result(relation_phase, false);
        }
    } else if memoized
        && matches!(query_search, QuerySearch::Unconstrained)
        && depth <= MAX_RECURSION_DEPTH
    {
        let cached = memo.get(&memo_key);
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_memo_result(relation_phase, cached.is_some());
        }
        if let Some(cached) = cached {
            return Ok(Arc::clone(cached));
        }
    }
    if depth > MAX_RECURSION_DEPTH {
        return Ok(empty_suffix_result());
    }
    if policy.selective_l2_response_model_enabled()
        && !(ctx.level_zero_is_root && state.level == 0)
        && state.source_moment.is_none()
        && !(state.projected_source().is_some()
            && ctx.projected_l2_offer.is_some_and(ProjectedL2Offer::chains))
    {
        return Err(AkitaError::InvalidSetup(
            "recursive suffix is missing its response source moment".into(),
        ));
    }
    let incoming_setup_prefix = state.topology.incoming_setup_prefix();
    let retains_setup_projection =
        incoming_setup_prefix.is_some() || (ctx.level_zero_is_root && state.level == 0);
    let candidate_domain = candidates::CandidateDomain::prepare(ctx, state)?;
    let root_level_key = candidate_domain.root_level_key;
    let opening_layout = &candidate_domain.opening_layout;
    let mut frontiers = StateFrontiers::new();
    // A level with an incoming setup prefix offers no projected-L2 forms
    // (`eligibility`).
    let mut rollout = (root_level_key.is_none()
        && state.projected_source().is_some()
        && state.topology.incoming_setup_prefix().is_none()
        && ctx
            .level_path
            .is_some_and(|path| path.completes_at(state.level)))
    .then(Rollout::new);
    if let Some(pinned) = ctx
        .level_path
        .and_then(|path| path.pinned_fold(state.level))
    {
        // A pinned level prices its path's fold, at the state that listed it.
        if pinned.state == memo_key {
            process_candidate_batch(
                ctx,
                memo,
                state,
                depth,
                pinned.open_log_basis,
                opening_layout,
                root_level_key.is_some(),
                candidate_domain.require_child_fold,
                candidates::GeneratedCandidates {
                    terminal: Vec::new(),
                    folds: vec![pinned.candidate.clone()],
                },
                &mut frontiers,
                &query_search,
                None,
            )?;
        }
    }
    for (open_log_basis, linf_opening) in
        candidate_domain.opening_bases().into_iter().filter(|_| {
            ctx.level_path
                .is_none_or(|path| path.pinned_fold(state.level).is_none())
        })
    {
        if root_level_key.is_some() {
            candidate_domain.visit_root_batches(
                ctx,
                open_log_basis,
                linf_opening,
                |generated| {
                    process_candidate_batch(
                        ctx,
                        memo,
                        state,
                        depth,
                        open_log_basis,
                        opening_layout,
                        true,
                        candidate_domain.require_child_fold,
                        generated,
                        &mut frontiers,
                        &query_search,
                        None,
                    )
                },
            )?;
        } else {
            let generated = candidate_domain.generate_recursive_for_opening_basis(
                ctx,
                state,
                open_log_basis,
                linf_opening,
                rollout
                    .as_ref()
                    .map_or(ProjectedFormScope::Planned, Rollout::projected_scope),
                &mut memo.setup_prefixes,
                &mut memo.projected_forms,
            )?;
            process_candidate_batch(
                ctx,
                memo,
                state,
                depth,
                open_log_basis,
                opening_layout,
                false,
                candidate_domain.require_child_fold,
                generated,
                &mut frontiers,
                &query_search,
                rollout.as_mut(),
            )?;
        }
    }
    if let Some(mut rollout) = rollout {
        let price_form = |memo: &mut ScheduleMemo,
                          frontiers: &mut StateFrontiers,
                          open_log_basis: u32,
                          candidate: PlannedFoldCandidate| {
            let opening_layout = candidate
                .params
                .opening_layout_for_final_group(candidate.params.group())?;
            let search = OpeningSearch {
                state,
                depth,
                open_log_basis,
                opening_layout: &opening_layout,
                require_child_fold: candidate_domain.require_child_fold,
                guide_scope: None,
                query_search: query_search.clone(),
            };
            price_planned_fold_candidate(ctx, memo, &search, None, candidate, frontiers)
        };
        let price_until_complete =
            |memo: &mut ScheduleMemo, frontiers: &mut StateFrontiers, forms: Vec<RolloutForm>| {
                for RolloutForm {
                    open_log_basis,
                    candidate,
                    ..
                } in forms
                {
                    if price_form(memo, frontiers, open_log_basis, candidate)? {
                        return Ok::<_, AkitaError>(true);
                    }
                }
                Ok(false)
            };
        let mut forms = rollout.take_ordered();
        let unpriced = forms.split_off(forms.len().min(TERMINAL_COMPLETION_FORMS));
        let mut by_terminal_completion = Vec::with_capacity(forms.len());
        for form in forms {
            let mut terminal_completions = StateFrontiers::new();
            price_form(
                memo,
                &mut terminal_completions,
                form.open_log_basis,
                PlannedFoldCandidate {
                    terminal_successor: true,
                    ..form.candidate.clone()
                },
            )?;
            let completion = terminal_completions.projected.least_exact_score();
            by_terminal_completion.push(((completion.is_none(), completion), form));
        }
        by_terminal_completion.sort_by_key(|(completion, _)| *completion);
        let forms = by_terminal_completion
            .into_iter()
            .map(|(_, form)| form)
            .chain(unpriced)
            .collect();
        if !price_until_complete(memo, &mut frontiers, forms)? {
            rollout.pass = RolloutPass::Remaining;
            for (open_log_basis, linf_opening) in candidate_domain.opening_bases() {
                let generated = candidate_domain.generate_recursive_for_opening_basis(
                    ctx,
                    state,
                    open_log_basis,
                    linf_opening,
                    rollout.projected_scope(),
                    &mut memo.setup_prefixes,
                    &mut memo.projected_forms,
                )?;
                // The terminal was priced at each radix in the first pass.
                process_candidate_batch(
                    ctx,
                    memo,
                    state,
                    depth,
                    open_log_basis,
                    opening_layout,
                    false,
                    candidate_domain.require_child_fold,
                    candidates::GeneratedCandidates {
                        terminal: Vec::new(),
                        folds: generated.folds,
                    },
                    &mut frontiers,
                    &query_search,
                    Some(&mut rollout),
                )?;
            }
            price_until_complete(memo, &mut frontiers, rollout.take_ordered())?;
        }
    }
    if let Some(diagnostics) = ctx.diagnostics {
        diagnostics.record_completed_state(frontiers.candidate_count());
    }
    let result = Arc::new(finish_state(retains_setup_projection, frontiers));
    if memoized && matches!(query_search, QuerySearch::Unconstrained) {
        memo.insert(memo_key, Arc::clone(&result), ctx.diagnostics);
    }
    Ok(result)
}
