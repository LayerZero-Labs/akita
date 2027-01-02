use super::*;
use crate::schedule_params::ReducedTransitionRejection;

#[derive(Clone, Copy)]
pub(super) struct OpeningSearch<'a> {
    pub(super) state: SuffixState<'a>,
    pub(super) depth: usize,
    pub(super) open_log_basis: u32,
    pub(super) opening_layout: &'a OpeningClaimsLayout,
    pub(super) guide_scope: Option<GuideScope>,
    pub(super) query_search: &'a QuerySearch,
}

struct ChildPlan<'a> {
    chunk_shape: Option<akita_params::WitnessChunkShape>,
    params: &'a CommittedGroupParams,
    fold_cost: akita_params::FoldChallengeCost,
    next_witness_len: usize,
    next_source_moment: Option<crate::response_model::SourceMomentEstimate>,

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
        plan.fold_cost,
    )?
    else {
        return Ok(PlannedChildren {
            direct: None,
            offloaded: None,
        });
    };
    let guided_successor_is_offloaded = ctx.adaptation_guide.map(|guide| {
        guide
            .recursive_folds
            .get(state.level)
            .is_some_and(|successor| successor.params.setup_prefix().is_some())
    });
    let input_chunks = plan.chunk_shape.map(Arc::new);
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
    frontier: &mut ProjectedFrontier,
) -> Result<(), AkitaError> {
    let opening_layout = candidate
        .params
        .opening_layout_for_final_group(candidate.params.group())?;
    let search = &OpeningSearch {
        opening_layout: &opening_layout,
        ..*search
    };
    let state = search.state;
    let PlannedFoldCandidate {
        chunk_shape,
        params,
        fold_cost,
        next_witness_len,
        opening_reduction_bytes: _,
        next_source_moment,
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
            return Ok(());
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
    if matches!(
        ctx.policy.selection_policy,
        crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
    ) && matches!(search.guide_scope, Some(GuideScope::CompleteRoot))
        && guide.is_some_and(|(lower_bound, _)| {
            complete_root_setup_bound_is_strictly_worse(lower_bound, frontier)
        })
    {
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_guided_direct_edge_prunes(1);
        }
        return Ok(());
    }
    let prune_direct_edge = if direct_edge_is_admissible {
        guide
            .zip(search.guide_scope)
            .map(|((lower_bound, _), guide_scope)| {
                direct_edge_bound_is_strictly_worse(
                    ctx.policy,
                    state.level,
                    guide_scope,
                    &params,
                    natural_len,
                    lower_bound,
                    frontier,
                )
            })
            .transpose()?
            .unwrap_or(false)
    } else {
        false
    };
    if prune_direct_edge {
        if let Some(diagnostics) = ctx.diagnostics {
            diagnostics.record_guided_direct_edge_prunes(1);
        }
        if !ctx.policy.recursive_setup_planning {
            return Ok(());
        }
    }
    let children = plan_candidate_children(
        ctx,
        memo,
        search,
        ChildPlan {
            chunk_shape,
            params: &params,
            fold_cost,
            next_witness_len,
            next_source_moment,

            natural_setup_field_len: offloaded_setup_field_len,
            direct_edge_is_admissible,
            prune_direct_edge,
        },
    )?;
    price_level_candidate_with_children(
        ctx,
        state,
        search.opening_layout,
        LevelCandidateEdge {
            params,
            fold_cost,
            natural_setup_field_len: natural_len,
            offloaded_setup_field_len,
        },
        CandidateChildren {
            direct: children.direct.as_deref(),
            offloaded: children.offloaded.as_deref(),
        },
        frontier,
    )
}

fn finish_state(retains_setup_projection: bool, frontier: ProjectedFrontier) -> SuffixResult {
    let mut payload_only = BTreeMap::new();
    let mut setup_and_payload = BTreeMap::new();
    for (key, choices) in frontier.by_parent_cost {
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

// Stream the lowest bounds across all root batches. If a window fills,
// replay the deterministic generator starting at the first deferred key.
// The ordinal splits equal bounds without ever dropping a descriptor tie.
type RootKey = (CompleteObjectiveBound, usize);

// Limit temporary storage only. Later windows revisit deferred candidates
// unless the incumbent excludes them.
const WINDOW_SIZE: usize = 8192;

pub(super) struct RootWindow<T> {
    start: Option<RootKey>,
    deferred: Option<RootKey>,
    ordinal: usize,
    remaining: usize,
    pending: BTreeMap<RootKey, T>,
}

impl<T> RootWindow<T> {
    fn new(start: Option<RootKey>) -> Self {
        Self {
            start,
            deferred: None,
            ordinal: 0,
            remaining: 0,
            pending: BTreeMap::new(),
        }
    }

    fn offer(&mut self, bound: CompleteObjectiveBound, candidate: T, capacity: usize) {
        let key = (bound, self.ordinal);
        self.ordinal += 1;
        if self.start.is_some_and(|start| key < start) {
            return;
        }
        self.remaining += 1;
        if self.deferred.is_some_and(|first| key >= first) {
            return;
        }
        self.pending.insert(key, candidate);
        if self.pending.len() > capacity {
            self.deferred = self.pending.pop_last().map(|(key, _)| key);
        }
    }
}

pub(super) fn process_candidate_batch(
    ctx: &SuffixCtx<'_>,
    memo: &mut ScheduleMemo,
    search @ OpeningSearch {
        state,
        opening_layout,
        guide_scope,
        query_search,
        ..
    }: OpeningSearch<'_>,
    window: Option<&mut RootWindow<(u32, usize, PlannedFoldCandidate)>>,
    generated: candidates::GeneratedCandidates,
    frontier: &mut ProjectedFrontier,
) -> Result<(), AkitaError> {
    #[cfg(feature = "test-support")]
    let generated = {
        let mut generated = generated;
        if let RelationModeFilter::ForceFold {
            level,
            ring_relation_mode,
            route,
            ..
        } = ctx.relation_mode_filter
        {
            if state.level == level {
                generated.folds.retain(|candidate| {
                    candidate.params.ring_relation_mode == ring_relation_mode
                        && PackingChallengeRoute::from(
                            candidate.params.inner().matrix.security_route(),
                        ) == route
                });
            }
        }
        generated
    };
    let generated_candidate_count = generated
        .terminal
        .len()
        .saturating_add(generated.folds.len());
    let terminal_candidate_count = generated.terminal.len();
    for candidate in generated.terminal {
        let natural_len = active_setup_field_len(&candidate, opening_layout)?;
        price_terminal_candidate(ctx, state, query_search, &candidate, natural_len, frontier)?;
    }
    let folds = match ctx.setup_field_budget {
        // A fold whose own level setup exceeds the budget fits no schedule.
        Some(budget) => {
            let mut admitted = Vec::with_capacity(generated.folds.len());
            for candidate in generated.folds {
                if budget.admits(level_setup_field_elements(&candidate.params)?) {
                    admitted.push(candidate);
                }
            }
            admitted
        }
        None => generated.folds,
    };
    let is_root_level = matches!(guide_scope, Some(GuideScope::CompleteRoot));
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
    // Later windows replay the same root batches.
    if let Some(diagnostics) = ctx
        .diagnostics
        .filter(|_| window.as_ref().is_none_or(|w| w.start.is_none()))
    {
        diagnostics.record_candidates(
            generated_candidate_count,
            terminal_candidate_count.saturating_add(candidates.len()),
        );
    }
    if candidates.is_empty() {
        return Ok(());
    }
    if let Some(window) = window {
        for candidate in candidates {
            let (bound, natural_len) =
                direct_edge_lower_bound(ctx.policy, &candidate, opening_layout, true)?;
            window.offer(
                bound,
                (search.open_log_basis, natural_len, candidate),
                WINDOW_SIZE,
            );
        }
    } else {
        let traversal = candidate_traversal(ctx.policy, guide_scope, opening_layout, candidates)?;
        for (guide, candidate) in traversal {
            price_planned_fold_candidate(ctx, memo, &search, guide, candidate, frontier)?;
        }
    }
    Ok(())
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
    // Memo entries are objective optima under the context's setup budget,
    // independent of any root query-prefix restriction. The setup budget is
    // not part of the memo key, so a memo must not outlive its budget; the V6
    // planner builds a fresh memo for every budget pass. A restricted caller
    // reuses the cached result when it fits its exact root prefix; otherwise
    // it recomputes this state locally and never replaces the primary entry.
    if let QuerySearch::Restricted(prefix) = &query_search {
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
    } else if matches!(query_search, QuerySearch::Unconstrained) && depth <= MAX_RECURSION_DEPTH {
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
    let mut frontier = ProjectedFrontier::new(state.topology);
    let guide_scope = GuideScope::for_state(root_level_key.is_some(), incoming_setup_prefix);
    let search = |open_log_basis| OpeningSearch {
        state,
        depth,
        open_log_basis,
        opening_layout,
        guide_scope,
        query_search: &query_search,
    };
    // Offloaded edges can win even when the direct bound loses. Keep the
    // original per-batch traversal for recursive setup and envelope searches.
    let ordered_root = root_level_key.is_some()
        && !policy.recursive_setup_planning
        && policy.selection_policy
            == crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5
        && matches!(query_search, QuerySearch::Root(_));
    let mut start = None;
    'windows: loop {
        let mut window = ordered_root.then(|| RootWindow::new(start));
        for open_log_basis in candidate_domain.opening_basis_range.clone() {
            let search = search(open_log_basis);
            if root_level_key.is_some() {
                candidate_domain.visit_root_batches(ctx, open_log_basis, |generated| {
                    process_candidate_batch(
                        ctx,
                        memo,
                        search,
                        window.as_mut(),
                        generated,
                        &mut frontier,
                    )
                })?;
            } else {
                let generated = candidate_domain.generate_recursive_for_opening_basis(
                    ctx,
                    state,
                    open_log_basis,
                    &mut memo.setup_prefixes,
                )?;
                process_candidate_batch(ctx, memo, search, None, generated, &mut frontier)?;
            }
        }
        let Some(mut window) = window else { break };
        for ((bound, _), (basis, natural_len, candidate)) in window.pending {
            // Every remaining direct root has at least this bound. Strict loss
            // to a feasible completion leaves no numeric or descriptor tie.
            if complete_root_bound_is_strictly_worse(bound, &frontier) {
                if let Some(diagnostics) = ctx.diagnostics {
                    diagnostics.record_guided_direct_edge_prunes(window.remaining);
                }
                break 'windows;
            }
            window.remaining -= 1;
            // The ordered traversal already checked the complete root bound.
            let admitted = OpeningSearch {
                guide_scope: None,
                ..search(basis)
            };
            price_planned_fold_candidate(
                ctx,
                memo,
                &admitted,
                Some((bound, natural_len)),
                candidate,
                &mut frontier,
            )?;
        }
        let Some(next) = window.deferred else {
            break;
        };
        if complete_root_bound_is_strictly_worse(next.0, &frontier) {
            if let Some(diagnostics) = ctx.diagnostics {
                diagnostics.record_guided_direct_edge_prunes(window.remaining);
            }
            break;
        }
        start = Some(next);
    }
    if let Some(diagnostics) = ctx.diagnostics {
        diagnostics.record_completed_state(frontier.candidate_count());
    }
    let result = Arc::new(finish_state(retains_setup_projection, frontier));
    if matches!(query_search, QuerySearch::Unconstrained) {
        memo.insert(memo_key, Arc::clone(&result), ctx.diagnostics);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_windows_replay_all_ties_across_batch_boundaries() {
        let mut start = None;
        let mut order = Vec::new();
        loop {
            let mut window = RootWindow::new(start);
            for (ordinal, exact_score) in [5, 2, 3, 2, 1, 2, 4].into_iter().enumerate() {
                let bound = CompleteObjectiveBound::SetupFirst {
                    first_direct_setup_capacity: 1,
                    exact_score,
                    proof_bytes: 1,
                    setup_field_elements: 1,
                };
                window.offer(bound, ordinal, 2);
            }
            assert!(window.pending.len() <= 2);
            order.extend(window.pending.into_values());
            let Some(next) = window.deferred else { break };
            assert!(start.is_none_or(|previous| next > previous));
            start = Some(next);
        }
        assert_eq!(order, [4, 1, 3, 5, 2, 6, 0]);
    }
}
