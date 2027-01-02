use super::*;

pub(crate) struct RecursiveCandidateViews {
    pub(crate) terminal: Vec<CommittedGroupParams>,
    pub(crate) folds: Vec<(CommittedGroupParams, usize)>,
}

/// Derive the terminal and fold views of one opening search together.
///
/// Both views use the same split candidates and materialized matrices, but
/// retain their distinct admission rules: terminal construction may use a
/// non-contracting successor, while an emitted fold must contract.
pub(crate) fn derive_recursive_candidate_views(
    request: RecursiveCandidateRequest<'_>,
    fold_policy: FoldCandidatePolicy,
    relation_domain: RelationSearchDomain,
) -> Result<RecursiveCandidateViews, AkitaError> {
    let retain_setup_frontier = matches!(
        request.policy.selection_policy,
        crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
    );
    let (retain_split_frontier, split_bounds) = match fold_policy {
        FoldCandidatePolicy::Best => (false, SplitBoundPolicy::Enabled),
        FoldCandidatePolicy::Frontier(bounds) => (true, bounds),
    };
    let Some(search) = prepare_recursive_level_search(&request, RecursiveSetupPrefix::None)? else {
        return Ok(RecursiveCandidateViews {
            terminal: Vec::new(),
            folds: Vec::new(),
        });
    };
    let base_context = RecursiveCandidateContext {
        request: &request,
        search: &search,
        source_moment: search.source_moment,
        successor_policy: SuccessorPolicy::AllowNonContracting,
    };
    let mut terminal_pairs = Vec::new();
    let mut folds = Vec::new();
    let mut fold_best_modeled = Vec::new();
    let search_domain = relation_domain.including_terminal_quotient();

    for (source_index, candidate_source_moment) in
        [search.source_moment, None].into_iter().enumerate()
    {
        if source_index != 0 && search.source_moment.is_none() {
            break;
        }
        let context = RecursiveCandidateContext {
            source_moment: candidate_source_moment,
            ..base_context
        };
        let terminal_best = std::cell::RefCell::new(SplitFrontier::default());
        let fold_best = std::cell::RefCell::new(std::collections::BTreeMap::<
            akita_params::RingRelationMode,
            SplitFrontier,
        >::new());
        context.walk_splits(
            search_domain,
            |_, bounds| {
                if retain_setup_frontier || !split_bounds.is_enabled() {
                    return true;
                }
                let terminal_admits = terminal_best.borrow().admits(bounds);
                let fold_best_admits = || {
                    fold_best
                        .borrow()
                        .values()
                        .all(|frontier| frontier.admits(bounds))
                };
                let fold_admits = if relation_domain.has_multiple_modes() {
                    true
                } else if retain_split_frontier {
                    let frontier_admits = bounds
                        .witness_body
                        .is_none_or(|bound| bound < request.current_witness_len);
                    frontier_admits || (source_index == 0 && fold_best_admits())
                } else {
                    fold_best_admits()
                };
                terminal_admits || fold_admits
            },
            |score, split, candidate, next_witness_len| {
                let mode = candidate.ring_relation_mode;
                let is_terminal = mode == akita_params::RingRelationMode::QuotientLift;
                let is_fold = relation_domain.admits(candidate.ring_relation_mode)
                    && next_witness_len < request.current_witness_len;
                // Setup-first search keeps every terminal split. At levels
                // with a fold frontier it also seeds L2 from every modeled
                // contracting split. Other views use the nonce frontier.
                if is_terminal
                    && retain_setup_frontier
                    && !terminal_pairs
                        .iter()
                        .any(|(seed, next)| seed == &candidate && *next == next_witness_len)
                {
                    terminal_pairs.push((candidate.clone(), next_witness_len));
                }
                if is_fold
                    && retain_split_frontier
                    && !folds
                        .iter()
                        .any(|(fold, next)| fold == &candidate && *next == next_witness_len)
                {
                    if retain_setup_frontier && source_index == 0 {
                        fold_best_modeled.push((split, candidate.clone(), next_witness_len));
                    }
                    folds.push((candidate.clone(), next_witness_len));
                }
                let rank_terminal = is_terminal && !retain_setup_frontier;
                let rank_fold = is_fold && !(retain_setup_frontier && retain_split_frontier);
                if !rank_terminal && !rank_fold {
                    return Ok(());
                }
                let Some(nonce_bytes) = fold_nonce_bytes(request.fold_level, &candidate)? else {
                    return Ok(());
                };
                if rank_terminal {
                    terminal_best.borrow_mut().offer(
                        score,
                        split,
                        candidate.clone(),
                        next_witness_len,
                        nonce_bytes,
                    )?;
                }
                if !rank_fold {
                    return Ok(());
                }
                fold_best.borrow_mut().entry(mode).or_default().offer(
                    score,
                    split,
                    candidate,
                    next_witness_len,
                    nonce_bytes,
                )
            },
        )?;

        for (_, relation_candidate, next) in terminal_best.into_inner().into_candidates() {
            let candidate = (relation_candidate, next);
            if !terminal_pairs.contains(&candidate) {
                terminal_pairs.push(candidate);
            }
        }
        for (split, candidate, next) in fold_best
            .into_inner()
            .into_values()
            .flat_map(SplitFrontier::into_candidates)
        {
            if source_index == 0 {
                fold_best_modeled.push((split, candidate.clone(), next));
            }
            if !retain_split_frontier
                && !folds.iter().any(|(existing, existing_next)| {
                    existing == &candidate && *existing_next == next
                })
            {
                folds.push((candidate, next));
            }
        }
    }

    append_selective_l2_candidates(
        &mut folds,
        &fold_best_modeled,
        &request,
        &search,
        SuccessorPolicy::RequireContraction,
    )?;
    Ok(RecursiveCandidateViews {
        terminal: terminal_pairs
            .into_iter()
            .map(|(candidate, _)| candidate)
            .collect(),
        folds,
    })
}
