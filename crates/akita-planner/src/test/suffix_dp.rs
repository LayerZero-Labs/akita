use super::{offloaded_witness_contracts, FoldCandidate, ProjectedFormScope};
use akita_params::{CheckedFoldLevel, FoldPredecessor};
use std::collections::VecDeque;
use std::sync::Arc;

fn memo_key(level: usize, incoming_setup_prefix: Option<usize>) -> super::ScheduleMemoKey {
    let topology = incoming_setup_prefix.map_or(
        super::SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase: super::RingRelationPhase::QuotientPrefix,
        },
        |natural_len| super::SuffixTopology::SetupPrefixed { natural_len },
    );
    super::ScheduleMemoKey {
        terminal_only: false,
        input_chunks: None,
        level,
        current_witness_len: 1024,
        current_lb: 3,
        projected: None,
        source_moment: None,
        d_a: 64,
        d_b: 64,
        d_d: 64,
        topology,
    }
}

#[test]
fn suffix_memo_retains_every_completed_state_and_replaces_in_place() {
    let direct = memo_key(1, None);
    let prefixed = memo_key(2, Some(1));
    let mut memo = super::ScheduleMemo::new();
    for key in [direct.clone(), prefixed.clone()] {
        memo.insert(key, super::empty_suffix_result(), None);
    }
    assert!(memo.contains(&direct));
    assert_eq!(memo.len(), 2);
    assert!(memo.contains(&prefixed));

    memo.insert(direct.clone(), super::empty_suffix_result(), None);
    assert_eq!(memo.len(), 2);
    assert!(memo.contains(&direct));
    assert!(memo.contains(&prefixed));
}

#[test]
fn relation_transition_authority_is_monotone_and_part_of_the_memo_identity() {
    use akita_params::RingRelationMode::{QuotientLift, ReducedEvaluation};

    let prefix = super::RingRelationPhase::QuotientPrefix;
    let reduced = super::RingRelationPhase::ReducedEvaluationSuffix;
    let direct_trace = super::RelationCandidateTopology::DirectEvaluationTrace;
    let single_chunk = akita_params::ChunkedWitnessCfg::default_non_chunked();
    assert_eq!(
        prefix.candidate_modes(2, single_chunk, direct_trace),
        &[QuotientLift, ReducedEvaluation]
    );
    assert_eq!(
        prefix.candidate_modes(
            2,
            akita_params::MultiChunkProfileId::W8R3.cfg(),
            direct_trace,
        ),
        &[QuotientLift]
    );
    assert_eq!(
        prefix.candidate_modes(
            2,
            single_chunk,
            super::RelationCandidateTopology::DirectCoefficientPacking,
        ),
        &[QuotientLift]
    );
    assert_eq!(
        reduced.candidate_modes(2, single_chunk, direct_trace),
        &[ReducedEvaluation]
    );
    assert_eq!(prefix.after(ReducedEvaluation), reduced);
    assert!(reduced
        .candidate_modes(
            2,
            single_chunk,
            super::RelationCandidateTopology::SetupPrefixedEvaluationTrace
        )
        .is_empty());

    let quotient_key = memo_key(2, None);
    let mut reduced_key = quotient_key.clone();
    reduced_key.topology = super::SuffixTopology::Direct {
        payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
        relation_phase: reduced,
    };
    assert_ne!(quotient_key, reduced_key);
}

#[test]
fn suffix_cache_gives_referenced_entry_a_second_chance() {
    let hot = memo_key(1, None);
    let cold = memo_key(2, None);
    let mut entries = std::collections::HashMap::from([
        (
            hot.clone(),
            super::MemoEntry {
                result: super::empty_suffix_result(),
                referenced: true,
            },
        ),
        (
            cold.clone(),
            super::MemoEntry {
                result: super::empty_suffix_result(),
                referenced: false,
            },
        ),
    ]);
    let mut insertion_order = VecDeque::from([hot.clone(), cold.clone()]);

    super::evict_suffix_entry(&mut entries, &mut insertion_order);

    assert!(entries.contains_key(&hot));
    assert!(!entries.contains_key(&cold));
    assert_eq!(insertion_order, VecDeque::from([hot]));
}

#[test]
fn parent_observable_key_tracks_grinding_successor_geometry() {
    let policy = akita_config::policy_of::<akita_config::proof_optimized::fp128::Dense>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    );
    let challenge = akita_challenges::FoldChallengeDistribution::production_for_ring_dim(256)
        .expect("D256 challenge");
    let mut shell = akita_params::CommittedGroupParams::params_only(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        256,
        2,
        2,
        2,
        2,
        challenge,
    );
    shell.payload_mode = akita_params::CommitmentPayloadMode::Raw;
    let evaluation_trace = shell.with_decomp(8, 64, 2, 2, 2).unwrap();
    let mut wider_opening = shell.with_decomp(8, 128, 2, 2, 2).unwrap();
    assert_ne!(
        evaluation_trace.canonical_descriptor_bytes(),
        wider_opening.canonical_descriptor_bytes()
    );
    assert_ne!(
        evaluation_trace.recursive_opening_num_vars().unwrap(),
        wider_opening.recursive_opening_num_vars().unwrap()
    );
    assert_ne!(
        super::ParentObservableKey::new(&policy, Some(&evaluation_trace), None).unwrap(),
        super::ParentObservableKey::new(&policy, Some(&wider_opening), None).unwrap(),
        "a parent grinding edge prices the successor opening width"
    );
    let opening_layout = super::suffix_opening_layout(1024, None).unwrap();
    let checked_level = CheckedFoldLevel::new(
        &evaluation_trace,
        &opening_layout,
        policy.claim_ext_degree,
        FoldPredecessor::Unplanned,
    )
    .unwrap();
    assert_eq!(
        akita_schedules::planner_support::nonterminal_level_payload_bytes(
            &policy,
            &evaluation_trace,
            &checked_level,
            &opening_layout,
            akita_params::FoldSuccessor::Recursive(&evaluation_trace),
            512,
        )
        .unwrap(),
        akita_schedules::planner_support::nonterminal_level_payload_bytes(
            &policy,
            &evaluation_trace,
            &checked_level,
            &opening_layout,
            akita_params::FoldSuccessor::Recursive(&wider_opening),
            512,
        )
        .unwrap(),
        "successors in one parent-observable bucket must price identically"
    );

    let mut reduced_successor = evaluation_trace.clone();
    reduced_successor.ring_relation_mode = akita_params::RingRelationMode::ReducedEvaluation;
    assert_ne!(
        evaluation_trace.canonical_descriptor_bytes(),
        reduced_successor.canonical_descriptor_bytes()
    );
    assert_eq!(
        evaluation_trace.recursive_opening_num_vars().unwrap(),
        reduced_successor.recursive_opening_num_vars().unwrap()
    );
    assert_eq!(
        super::ParentObservableKey::new(&policy, Some(&evaluation_trace), None).unwrap(),
        super::ParentObservableKey::new(&policy, Some(&reduced_successor), None).unwrap(),
        "relation details invisible to the parent must share one successor class"
    );

    let mut descriptor_distinct = evaluation_trace.clone();
    let inner = descriptor_distinct.inner().matrix;
    descriptor_distinct.own_group_mut().profile.inner.matrix =
        akita_params::InnerCommitMatrixParams::new_unchecked(
            inner.security_policy(),
            inner
                .sis_table_key()
                .expect("test inner matrix has a SIS table key")
                .table_digest,
            inner.sis_modulus_profile(),
            inner.output_rank() * 2,
            inner.input_width(),
            inner
                .coeff_linf_bound()
                .expect("test inner matrix has a coefficient bound"),
            inner.ring_dimension(),
        );
    assert_ne!(
        evaluation_trace.canonical_descriptor_bytes(),
        descriptor_distinct.canonical_descriptor_bytes(),
        "the test requires descriptor-distinct successors"
    );
    assert_eq!(
        super::ParentObservableKey::new(&policy, Some(&evaluation_trace), None).unwrap(),
        super::ParentObservableKey::new(&policy, Some(&descriptor_distinct), None).unwrap(),
        "successor details invisible to the parent must share one class"
    );
    let layout = akita_params::OpeningClaimsLayout::new(10, 1).unwrap();
    let grinding_cost = |successor| {
        let successor = akita_params::FoldSuccessor::Recursive(successor);
        let relation_geometry = evaluation_trace
            .relation_address_geometry(
                &layout,
                policy.claim_ext_degree,
                successor.ring_dimension(),
                512,
            )
            .unwrap();
        akita_params::transcript_grinding_cost_for_planner_edge(
            &evaluation_trace,
            &CheckedFoldLevel::new(
                &evaluation_trace,
                &layout,
                policy.claim_ext_degree,
                FoldPredecessor::Unplanned,
            )
            .unwrap(),
            akita_params::FoldChallengeCost::new(&evaluation_trace, &layout).unwrap(),
            relation_geometry,
            &layout,
            successor,
            None,
            policy.transcript_grinding_order().unwrap(),
            policy.claim_ext_degree,
            1,
        )
        .unwrap()
    };
    assert_eq!(
        grinding_cost(&evaluation_trace),
        grinding_cost(&descriptor_distinct),
        "one parent-observable successor class must have one grinding price"
    );
    assert_eq!(
        grinding_cost(&evaluation_trace),
        grinding_cost(&reduced_successor),
        "relation details invisible to the parent must not change grinding price"
    );

    let outer = wider_opening.outer().matrix;
    wider_opening.own_group_mut().profile.outer.matrix =
        akita_params::OuterCommitMatrixParams::new_unchecked(
            outer.security_policy(),
            outer.sis_table_key().unwrap().table_digest,
            outer.sis_modulus_profile(),
            outer.output_rank() * 2,
            outer.input_width(),
            outer.sis_table_key().unwrap().coeff_linf_bound,
            outer.ring_dimension(),
        );
    assert_ne!(
        super::ParentObservableKey::new(&policy, Some(&evaluation_trace), None).unwrap(),
        super::ParentObservableKey::new(&policy, Some(&wider_opening), None).unwrap(),
        "changing the transmitted successor payload must change the parent key"
    );
}

#[test]
fn terminal_seed_requires_a_scalar_state_without_setup_prefix() {
    assert!(super::state_allows_terminal_seed(false, false));
    assert!(!super::state_allows_terminal_seed(true, false));
    assert!(!super::state_allows_terminal_seed(false, true));
    assert!(!super::state_allows_terminal_seed(true, true));
}

#[test]
fn guided_early_pruning_includes_recursive_prefixes() {
    assert!(matches!(
        super::GuideScope::for_state(true, None),
        Some(super::GuideScope::CompleteRoot)
    ));
    assert!(matches!(
        super::GuideScope::for_state(false, Some(1)),
        Some(super::GuideScope::RecursivePrefix)
    ));
    assert!(super::GuideScope::for_state(false, None).is_none());
}

#[test]
fn query_prefix_checks_cached_suffix_against_the_complete_root_path() {
    let policy = akita_config::policy_of::<akita_config::proof_optimized::fp128::Dense>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    );
    let challenge = akita_challenges::FoldChallengeDistribution::production_for_ring_dim(64)
        .expect("D64 challenge");
    let mut params = akita_params::CommittedGroupParams::params_only(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        64,
        3,
        4,
        3,
        2,
        challenge,
    )
    .with_decomp(4, 32, 2, 2, 2)
    .expect("candidate parameters");
    let inner = params.inner().matrix;
    params.own_group_mut().profile.inner.matrix =
        akita_params::InnerCommitMatrixParams::new_unchecked(
            inner.security_policy(),
            inner
                .sis_table_key()
                .expect("L infinity matrix")
                .table_digest,
            inner.sis_modulus_profile(),
            inner.output_rank(),
            inner.input_width(),
            (1 << 22) - 1,
            inner.ring_dimension(),
        );
    let successor_params = params.clone().with_decomp(4, 4096, 2, 2, 2).unwrap();
    let (terminal_params, linf_cap) =
        akita_params::TerminalFoldParams::try_from_expanded_group(params.clone())
            .expect("terminal parameters")
            .expect("an admissible terminal");
    let response_shape = akita_params::TerminalResponseShape::derive(
        &terminal_params,
        linf_cap,
        akita_params::TerminalResponsePolicyId::I16CellsScaleRiceV1,
    )
    .expect("terminal response shape");
    let candidate = |queries| super::ScheduleCandidate {
        first_direct_setup_field_len: std::num::NonZeroUsize::new(1),
        first_direct_output_witness_len: 512,
        cost: super::ProofCost::new(1, 0, queries, 512).expect("candidate cost"),
        setup_field_elements: 1,
        folds: super::super::CandidateFoldChain::default().prepend(super::CandidateFoldStep {
            params: std::sync::Arc::new(successor_params.clone()),
            input_witness_len: 1_024,
            output_witness_len: 512,
            estimated_direct_payload_bytes: 1,
            estimated_stage3_payload_bytes: 0,
        }),
        terminal: std::sync::Arc::new(super::CandidateTerminalResponse {
            params: terminal_params.clone(),
            fold_cost: akita_params::FoldChallengeCost::terminal(
                &terminal_params,
                akita_params::FoldChallengeRule::SelectiveL2,
            )
            .unwrap(),
            input_witness_len: 512,
            estimated_direct_payload_bytes: 0,
            response_shape: response_shape.clone(),
            estimated_payload_bytes: 0,
        }),
    };
    let state = super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level: 0,
        current_witness_len: 1_024,
        current_lb: 0,
        projected: None,
        source_moment: None,
        dimension_ceiling: params.role_dims(),
        topology: super::SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase: super::RingRelationPhase::QuotientPrefix,
        },
    };
    let opening_layout = super::suffix_opening_layout(1_024, None).expect("opening layout");
    let incoming = super::PendingQueryEdge::new(
        state,
        &opening_layout,
        &params,
        &Arc::new(
            CheckedFoldLevel::new(
                &params,
                &opening_layout,
                policy.claim_ext_degree,
                state.predecessor(true),
            )
            .expect("checked level"),
        ),
        akita_params::FoldChallengeCost::new(&params, &opening_layout).expect("fold cost"),
    )
    .expect("incoming edge");
    let challenge_order = policy.transcript_grinding_order().unwrap();
    let edge_queries = incoming
        .candidate_grinding_cost(&policy, challenge_order, &candidate(0))
        .expect("edge grinding cost")
        .expect("a digit-range edge is priced")
        .expanded_query_count;
    let suffix_queries = 10;
    let prefix = super::QueryPrefix {
        finalized_query_count: akita_params::TRANSCRIPT_GRINDING_QUERY_LIMIT
            - edge_queries
            - suffix_queries
            - 1,
        incoming,
    };

    assert!(prefix
        .admits(&policy, challenge_order, &candidate(suffix_queries))
        .expect("query admission"));
    assert!(!prefix
        .admits(&policy, challenge_order, &candidate(suffix_queries + 1))
        .expect("query rejection"));
}

#[cfg(feature = "catalog-gen")]
#[test]
fn restricted_search_recovers_pruned_query_tradeoff() {
    use akita_config::{policy_of, proof_optimized::fp32::OneHot, CommitmentConfig};

    let mut policy = policy_of::<OneHot>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    // A singleton adaptive domain keeps the split frontier needed to expose
    // this query tradeoff while using the production setup-first objective.
    policy.ring_dimension_schedule = crate::RingDimensionSchedule {
        num_search_levels: 2,
        suffix_dimensions: &[256],
        potential_a_dimensions: &[256],
        potential_b_dimensions: &[256],
        potential_d_dimensions: &[256],
    };
    policy.selection_policy = crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5;
    policy.selective_l2_response_model = crate::SelectiveL2ResponseModelId::Disabled;
    // nv18 with K=16 is a small root whose level-1 frontier holds two equal-successor
    // folds with different query counts.
    let key =
        akita_params::ScheduleLookupKey::single(akita_params::PolynomialGroupLayout::singleton(18));
    let root = crate::planner::find_schedule(
        &key,
        OneHot::committed_source_contract().unwrap(),
        &[],
        &policy,
        OneHot::ring_challenge_config,
    )
    .unwrap()
    .schedule
    .root;
    policy.inner_basis_range = (3, 3);
    policy.opening_basis_range = (6, 6);
    let ctx = super::SuffixCtx {
        policy: &policy,
        challenge_order: policy.transcript_grinding_order().unwrap(),
        diagnostics: None,
        ring_challenge_config: &OneHot::ring_challenge_config,
        key: key.final_group,
        setup_field_budget: None,
        root_lookup_key: Some(&key),
        root_main_constraint: None,
        adaptation_guide: None,
        root_setup_mode: None,
        root_source_contract: Some(OneHot::committed_source_contract().unwrap()),
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: super::RelationTraversalOrder::Canonical,
        relation_mode_filter: super::RelationModeFilter::All,
        projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        projected_l2_replay: None,
        level_path: None,
    };
    let state = super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level: 1,
        current_witness_len: root.output_witness_len,
        current_lb: 3,
        projected: None,
        source_moment: None,
        dimension_ceiling: akita_params::CommitmentRingDims::uniform(256),
        topology: super::SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase: super::RingRelationPhase::QuotientPrefix,
        },
    };
    let mut memo = super::ScheduleMemo::new();
    let domain = super::candidates::CandidateDomain::prepare(&ctx, state).unwrap();
    let generated = domain
        .generate_recursive_for_opening_basis(
            &ctx,
            state,
            6,
            true,
            ProjectedFormScope::Planned,
            &mut memo.setup_prefixes,
            &mut memo.projected_forms,
        )
        .unwrap();
    let candidates = super::attach_source_moments(&ctx, state, false, generated.folds).unwrap();
    let coords = |candidate: &super::PlannedFoldCandidate| {
        let params = &candidate.params;
        [
            akita_params::padded_setup_prefix_len(
                akita_params::active_setup_field_len(params, &domain.opening_layout).unwrap(),
            ),
            super::level_setup_field_elements(params).unwrap(),
            params
                .outer_payload_geometry()
                .unwrap()
                .transmitted_coefficients(),
            params.outer().matrix.output_rank() * params.role_dims().d_b(),
            params.open().matrix.output_rank() * params.role_dims().d_d(),
            candidate.opening_reduction_bytes,
        ]
    };
    // Both folds emit the same successor and B/D images; only their setup
    // coordinates differ. Each tuple identifies exactly one candidate.
    let find = |target| {
        let mut matches = candidates.iter().filter(|candidate| {
            candidate.next_witness_len == 235_264 && coords(candidate) == target
        });
        let candidate = matches.next().unwrap();
        assert!(matches.next().is_none(), "fixture tuple must be unique");
        candidate
    };
    let high_query = find([262_144, 163_840, 64, 512, 256, 0]);
    let low_query = find([524_288, 327_680, 64, 512, 256, 0]);
    let child_state = super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level: 2,
        current_witness_len: high_query.next_witness_len,
        current_lb: 6,
        projected: None,
        source_moment: high_query.next_source_moment,
        dimension_ceiling: high_query.params.role_dims(),
        topology: state.topology.direct_successor(
            high_query.params.payload_mode,
            high_query.params.ring_relation_mode,
        ),
    };
    let low_child_state = super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level: 2,
        current_witness_len: low_query.next_witness_len,
        current_lb: 6,
        projected: None,
        source_moment: low_query.next_source_moment,
        dimension_ceiling: low_query.params.role_dims(),
        topology: state.topology.direct_successor(
            low_query.params.payload_mode,
            low_query.params.ring_relation_mode,
        ),
    };
    assert_eq!(
        child_state.memo_key(&policy),
        low_child_state.memo_key(&policy)
    );
    let child = super::derive_selected_suffix_schedule(
        &ctx,
        &mut memo,
        child_state,
        2,
        super::QuerySearch::Unconstrained,
    )
    .unwrap();
    let child_candidate = child.payload_candidates().next().unwrap();
    let edge_queries = |candidate: &super::PlannedFoldCandidate| {
        super::PendingQueryEdge::new(
            state,
            &domain.opening_layout,
            &candidate.params,
            &candidate.checked_level,
            akita_params::FoldChallengeCost::new(&candidate.params, &domain.opening_layout)
                .unwrap(),
        )
        .unwrap()
        .candidate_grinding_cost(&policy, ctx.challenge_order, child_candidate)
        .unwrap()
        .expect("a digit-range edge is priced")
        .expanded_query_count
    };
    assert!(edge_queries(high_query) > edge_queries(low_query));
    let root_layout = key.opening_layout().unwrap();
    let incoming = super::PendingQueryEdge::new(
        super::SuffixState { level: 0, ..state },
        &root_layout,
        &root.params,
        &Arc::new(
            CheckedFoldLevel::new(
                &root.params,
                &root_layout,
                policy.claim_ext_degree,
                FoldPredecessor::Root,
            )
            .unwrap(),
        ),
        akita_params::FoldChallengeCost::new(&root.params, &root_layout).unwrap(),
    )
    .unwrap();
    let parent_queries = incoming
        .grinding_cost(
            &policy,
            ctx.challenge_order,
            akita_params::FoldSuccessor::Recursive(&low_query.params),
            None,
        )
        .unwrap()
        .expect("a digit-range edge is priced")
        .expanded_query_count;
    let prefix = super::QueryPrefix {
        finalized_query_count: akita_params::TRANSCRIPT_GRINDING_QUERY_LIMIT
            - parent_queries
            - edge_queries(low_query)
            - child_candidate.cost.expanded_query_count()
            - 1,
        incoming,
    };
    let generated = super::candidates::GeneratedCandidates {
        terminal: Vec::new(),
        folds: [high_query, low_query]
            .map(|candidate| {
                FoldCandidate::unchecked(candidate.params.clone(), candidate.next_witness_len)
            })
            .into(),
    };
    let mut frontiers = super::StateFrontiers::new();
    super::search::process_candidate_batch(
        &ctx,
        &mut memo,
        state,
        1,
        6,
        &domain.opening_layout,
        false,
        false,
        generated,
        &mut frontiers,
        &super::QuerySearch::Restricted(prefix.clone()),
        None,
    )
    .unwrap();
    assert!(frontiers
        .projected
        .by_parent_cost
        .values()
        .flat_map(super::frontier::ProjectedObjectiveChoices::payload_candidates)
        .any(|candidate| candidate.folds.first().is_some_and(|fold| {
            fold.params.canonical_descriptor_bytes()
                == low_query.params.canonical_descriptor_bytes()
        })));
    assert!(std::sync::Arc::ptr_eq(
        memo.get(&child_state.memo_key(&policy)).unwrap(),
        &child,
    ));
}

#[test]
fn memo_key_discards_dimension_history_after_adaptive_cutoff() {
    let policy = akita_config::policy_of::<akita_config::proof_optimized::fp128::OneHot>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    );
    let crate::RingDimensionSchedule {
        num_search_levels, ..
    } = policy.ring_dimension_schedule;
    let state = |level, dimension_ceiling| super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level,
        current_witness_len: 1024,
        current_lb: 3,
        projected: None,
        source_moment: None,
        dimension_ceiling,
        topology: super::SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase: super::RingRelationPhase::QuotientPrefix,
        },
    };
    let d64 = akita_params::CommitmentRingDims::uniform(64);
    let d256 = akita_params::CommitmentRingDims::uniform(256);

    assert_ne!(
        state(num_search_levels - 1, d64).memo_key(&policy),
        state(num_search_levels - 1, d256).memo_key(&policy),
        "dimension ceilings remain semantically active during adaptive search"
    );
    assert_eq!(
        state(num_search_levels, d64).memo_key(&policy),
        state(num_search_levels, d256).memo_key(&policy),
        "suffix states must not retain dead dimension history"
    );
}

#[test]
fn fp32_suffix_memo_key_retains_only_the_effective_transition_ceiling() {
    let policy = akita_config::policy_of::<akita_config::proof_optimized::fp32::OneHot>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    );
    let crate::RingDimensionSchedule {
        num_search_levels, ..
    } = policy.ring_dimension_schedule;
    let state = |dimension_ceiling| super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level: num_search_levels,
        current_witness_len: 1024,
        current_lb: 3,
        projected: None,
        source_moment: None,
        dimension_ceiling,
        topology: super::SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase: super::RingRelationPhase::QuotientPrefix,
        },
    };

    assert_eq!(
        state(akita_params::CommitmentRingDims::uniform(128)).memo_key(&policy),
        state(akita_params::CommitmentRingDims::uniform(256)).memo_key(&policy),
        "D128 and larger ceilings admit the same fp32 suffix domain"
    );
    assert_ne!(
        state(akita_params::CommitmentRingDims::uniform(64)).memo_key(&policy),
        state(akita_params::CommitmentRingDims::uniform(128)).memo_key(&policy),
        "a D64 transition must prevent suffix states from rising back to D128"
    );
}

#[test]
fn offloaded_contraction_accepts_exact_threefold_boundary() {
    assert!(offloaded_witness_contracts(300, 2, 0, 128, 100, 2, 3).unwrap());
    assert!(!offloaded_witness_contracts(299, 2, 0, 128, 100, 2, 3).unwrap());
    assert!(!offloaded_witness_contracts(300, 2, 0, 128, 100, 2, 4).unwrap());
}

#[test]
fn offloaded_contraction_prices_changed_digit_basis() {
    assert!(offloaded_witness_contracts(900, 2, 0, 128, 100, 6, 3).unwrap());
    assert!(!offloaded_witness_contracts(899, 2, 0, 128, 100, 6, 3).unwrap());
}

#[test]
fn offloaded_contraction_includes_full_field_setup_prefix() {
    assert!(offloaded_witness_contracts(100, 2, 100, 128, 1000, 4, 3).unwrap());
    assert!(!offloaded_witness_contracts(100, 2, 90, 128, 1000, 4, 3).unwrap());
}

/// The witness a projected-L2 level emits reaches its closed bound `X`, past
/// the balanced digits of the basis its successor commits it in; the
/// successor's fold accepts responses of an `X`-bounded source, and the
/// modeled witness carries the response planes' radix-256 low digits. The
/// level opens at radix `2^3` and is planned on a raw payload, where `X`
/// crosses a fold-digit step of the successor; on the cheaper compressed
/// payload, or opened at radix `2^5`, it does not.
#[test]
fn a_projected_successor_is_priced_at_the_producer_bound() {
    use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
    let mut policy = policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    let fold_level = 2;
    let response_digits = akita_params::ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis: 8,
    };
    let placement = akita_params::ProjectedL2Placement {
        levels: akita_params::ProjectedL2Levels::At {
            fold_level,
            response_digits,
        },
        outer_opening_ring_dims: &[64, 128, 256],
        opening_basis_range: (3, 3),
    };
    if !crate::projected_l2_build() {
        return;
    }
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    let key =
        akita_params::ScheduleLookupKey::single(akita_params::PolynomialGroupLayout::singleton(16));
    let schedule = crate::planner::find_schedule_in_relation_order(
        &key,
        Dense::committed_source_contract().unwrap(),
        &[],
        &policy,
        Dense::ring_challenge_config,
        crate::planner::ScheduleSearchOptions {
            projected_l2_route: crate::schedule_params::ProjectedL2Route::Required(
                crate::schedule_params::ProjectedL2Suffix::Raw,
            ),
            ..crate::planner::ScheduleSearchOptions::canonical()
        },
    )
    .unwrap()
    .schedule;
    let projected = &schedule.recursive_folds[fold_level - 1];
    let successor = &schedule.recursive_folds[fold_level];
    let bound = schedule.witness_coeff_abs(fold_level).unwrap();
    let successor_lb = successor.params.inner().digits.log_basis;
    assert!(matches!(bound, akita_params::WitnessCoeffBound::Closed(_)));
    assert!(bound.abs() > akita_params::balanced_signed_digit_abs_bound(successor_lb).unwrap());

    let ctx = super::SuffixCtx {
        policy: &policy,
        challenge_order: policy.transcript_grinding_order().unwrap(),
        diagnostics: None,
        ring_challenge_config: &Dense::ring_challenge_config,
        key: key.final_group,
        setup_field_budget: None,
        root_lookup_key: Some(&key),
        root_main_constraint: None,
        adaptation_guide: None,
        root_setup_mode: None,
        root_source_contract: Some(Dense::committed_source_contract().unwrap()),
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: super::RelationTraversalOrder::Canonical,
        relation_mode_filter: super::RelationModeFilter::All,
        projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        projected_l2_replay: None,
        level_path: None,
    };
    let acceptance = |source_abs: Option<u64>| {
        let state = super::SuffixState {
            terminal_only: false,
            input_chunks: None,
            level: fold_level + 1,
            current_witness_len: projected.output_witness_len,
            current_lb: successor_lb,
            projected: source_abs.map(|abs| super::ProjectedAncestor {
                source: Some(super::ProjectedSource {
                    abs,
                    energy: projected.output_witness_len as u128 * u128::from(abs).pow(2),
                    honest_energy: projected.output_witness_len as u128 * u128::from(abs).pow(2),
                }),
                horizon: akita_params::AttemptMargin::horizon(0),
            }),
            source_moment: None,
            dimension_ceiling: projected.params.role_dims(),
            topology: super::SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: super::RingRelationPhase::QuotientPrefix,
            }
            .direct_successor(
                projected.params.payload_mode,
                projected.params.ring_relation_mode,
            ),
        };
        let mut memo = super::ScheduleMemo::new();
        let domain = super::candidates::CandidateDomain::prepare(&ctx, state).unwrap();
        let generated = domain
            .generate_recursive_for_opening_basis(
                &ctx,
                state,
                successor.params.open().digits.log_basis,
                true,
                ProjectedFormScope::Planned,
                &mut memo.setup_prefixes,
                &mut memo.projected_forms,
            )
            .unwrap();
        let ranges: Vec<_> = generated
            .folds
            .iter()
            .map(|candidate| {
                candidate
                    .params
                    .own_group()
                    .fold_acceptance_digit_bounds()
                    .1
            })
            .collect();
        ranges.into_iter().min().unwrap()
    };
    assert!(acceptance(Some(bound.abs())) > acceptance(None));

    let opening_layout =
        akita_params::suffix_opening_layout(projected.input_witness_len, None).unwrap();
    let field_bits = policy.decomposition.field_bits();
    let layout = akita_params::WitnessLayout::new(
        &projected.params,
        &opening_layout,
        &akita_params::RelationWitnessGeometry::for_level(
            &projected.params,
            &opening_layout,
            policy.claim_ext_degree,
        )
        .unwrap(),
        1,
        akita_params::RelationQuotientPlan::for_field_bits(&projected.params, field_bits).unwrap(),
    )
    .unwrap();
    let coefficients = (layout.units()[0].z_range().len() / response_digits.fold_digits()) as u128;
    // Balanced radix-8 digits have second moment 5.5.
    let source_energy = projected.input_witness_len as u128 * 11 / 2;
    let source = crate::response_model::SourceMomentEstimate::new(source_energy).unwrap();
    let moment = crate::response_model::next_source_moment(
        &projected.params,
        &opening_layout,
        &[source],
        field_bits,
        policy.claim_ext_degree,
    )
    .unwrap();
    // Folding by challenges of squared norm `κ₂²` gives the response energy
    // `κ₂²·‖w‖²`. With a coefficient deviation below `2^8/4`, most
    // coefficients lie inside `±2^8/2`, where a coefficient is its own low
    // radix-256 digit and its top digit is zero, so the response planes carry
    // most of that energy; radix-32 planes would carry a few percent.
    let response_energy = source_energy
        * projected
            .params
            .fold_challenge_config()
            .challenge_l2_sq_max();
    assert!(response_energy / coefficients < (1 << 8) * (1 << 8) / 16);
    assert!(moment.mean_l2_sq() >= response_energy * 3 / 4);
}

/// A projected-L2 ancestor's attempt loss counts against the pool-exhaustion
/// margin of every terminal after it: an ancestor that loses every attempt
/// leaves no suffix, and a lossless one leaves the terminals.
#[test]
fn a_terminal_after_a_projected_level_fits_the_pool_exhaustion_margin() {
    use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
    let policy = policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    let probe = akita_params::ProjectedL2Placement {
        levels: akita_params::ProjectedL2Levels::At {
            fold_level: 1,
            response_digits: akita_params::ProjectedResponseDigits::Direct,
        },
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    };
    if !crate::projected_l2_build() {
        return;
    }
    probe
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    let key =
        akita_params::ScheduleLookupKey::single(akita_params::PolynomialGroupLayout::singleton(16));
    let ctx = super::SuffixCtx {
        policy: &policy,
        challenge_order: policy.transcript_grinding_order().unwrap(),
        diagnostics: None,
        ring_challenge_config: &Dense::ring_challenge_config,
        key: key.final_group,
        setup_field_budget: None,
        root_lookup_key: Some(&key),
        root_main_constraint: None,
        adaptation_guide: None,
        root_setup_mode: None,
        root_source_contract: Some(Dense::committed_source_contract().unwrap()),
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: super::RelationTraversalOrder::Canonical,
        relation_mode_filter: super::RelationModeFilter::All,
        projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        projected_l2_replay: None,
        level_path: None,
    };
    let suffixes = |attempt_loss| {
        let state = super::SuffixState {
            terminal_only: false,
            input_chunks: None,
            level: 3,
            current_witness_len: 2_048,
            current_lb: 4,
            projected: Some(super::ProjectedAncestor {
                source: None,
                horizon: akita_params::AttemptMargin::horizon(attempt_loss),
            }),
            source_moment: crate::response_model::SourceMomentEstimate::new(2_048 * 6),
            dimension_ceiling: akita_params::CommitmentRingDims::uniform(64),
            topology: super::SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: super::RingRelationPhase::QuotientPrefix,
            },
        };
        super::derive_selected_suffix_schedule(
            &ctx,
            &mut super::ScheduleMemo::new(),
            state,
            3,
            super::QuerySearch::Unconstrained,
        )
        .unwrap()
        .payload_candidates()
        .count()
    };
    assert_eq!(suffixes(1 << 64), 0);
    assert!(suffixes(0) > 0);
}

/// The fold reading a projected-L2 witness is admitted at the witness's
/// bound: from a `2^28`-bounded source its responses exceed the prover's
/// `i32` response carrier (`ProverCapacity::admit_fold`), so no fold reads it,
/// while a source at the balanced bound of its basis is read.
#[test]
fn a_fold_reading_a_projected_witness_is_admitted_at_its_bound() {
    use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
    let mut policy = policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    let placement = akita_params::ProjectedL2Placement {
        levels: akita_params::ProjectedL2Levels::At {
            fold_level: 2,
            response_digits: akita_params::ProjectedResponseDigits::Direct,
        },
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    };
    if !crate::projected_l2_build() {
        return;
    }
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    let key =
        akita_params::ScheduleLookupKey::single(akita_params::PolynomialGroupLayout::singleton(16));
    let ctx = super::SuffixCtx {
        policy: &policy,
        challenge_order: policy.transcript_grinding_order().unwrap(),
        diagnostics: None,
        ring_challenge_config: &Dense::ring_challenge_config,
        key: key.final_group,
        setup_field_budget: None,
        root_lookup_key: Some(&key),
        root_main_constraint: None,
        adaptation_guide: None,
        root_setup_mode: None,
        root_source_contract: Some(Dense::committed_source_contract().unwrap()),
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: super::RelationTraversalOrder::Canonical,
        relation_mode_filter: super::RelationModeFilter::All,
        projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        projected_l2_replay: None,
        level_path: None,
    };
    let current_lb = 4;
    let current_witness_len = 1 << 18;
    let schedules = |source_abs| {
        let state = super::SuffixState {
            terminal_only: false,
            input_chunks: None,
            level: 3,
            current_witness_len,
            current_lb,
            projected: Some(super::ProjectedAncestor {
                source: Some(super::ProjectedSource {
                    abs: source_abs,
                    energy: current_witness_len as u128 * u128::from(source_abs).pow(2),
                    honest_energy: current_witness_len as u128 * u128::from(source_abs).pow(2),
                }),
                horizon: akita_params::AttemptMargin::horizon(0),
            }),
            source_moment: crate::response_model::SourceMomentEstimate::new(
                current_witness_len as u128 * 6,
            ),
            dimension_ceiling: akita_params::CommitmentRingDims::uniform(64),
            topology: super::SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: super::RingRelationPhase::QuotientPrefix,
            },
        };
        super::derive_selected_suffix_schedule(
            &ctx,
            &mut super::ScheduleMemo::new(),
            state,
            3,
            super::QuerySearch::Unconstrained,
        )
        .unwrap()
        .payload_candidates()
        .count()
    };
    assert_eq!(schedules(1 << 28), 0);
    assert!(schedules(akita_params::balanced_signed_digit_abs_bound(current_lb).unwrap()) > 0);
}

/// A projected-L2 edge is dropped before a successor only when the
/// projection has no plan at the round count `ν` that successor gives it:
/// before a successor reading `2^31` coefficients, `ν = 31` is past
/// `MAX_NU_Z`. Every other refusal of the level propagates. A one-digit and a
/// two-digit response are each priced, with their grinding cost, before a
/// successor of their own length.
#[test]
fn a_projected_edge_is_dropped_only_for_want_of_a_plan() {
    use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
    use akita_error::AkitaError;
    use akita_params::{
        FoldChallengeCost, FoldSuccessor, ProjectedResponseDigits, WitnessCoeffBound,
    };
    let current_witness_len = 494_848;
    let current_lb = 3;
    let planned = FoldPredecessor::Level(WitnessCoeffBound::HalfOpen(
        akita_params::balanced_signed_digit_abs_bound(current_lb).unwrap(),
    ));
    let fold_level = 2;
    let placement = |response_digits| akita_params::ProjectedL2Placement {
        levels: akita_params::ProjectedL2Levels::At {
            fold_level,
            response_digits,
        },
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    };
    let production = policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    if !crate::projected_l2_build() {
        return;
    }
    for response_digits in [
        ProjectedResponseDigits::Direct,
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
    ] {
        let mut policy = production;
        let placement = placement(response_digits);
        placement
            .validate(policy.sis_modulus_profile, policy.sis_table_digest)
            .unwrap();
        policy.projected_l2 = Some(placement);
        let request = super::RecursiveCandidateRequest {
            input_chunks: None,
            policy: &policy,
            payload_mode: akita_params::CommitmentPayloadMode::Raw,
            opening: crate::schedule_params::PlannerOpeningCandidate::evaluation_trace(
                Dense::ring_challenge_config(64).unwrap(),
            ),
            dimensions: akita_params::CommitmentRingDims::uniform(64),
            current_witness_len,
            source: crate::InnerBasisSource::BalancedDigits {
                log_basis: current_lb,
            },
            log_basis_inner: 3,
            log_basis_open: 3,
            fold_level,
            source_moment: None,
            relation_traversal_order: super::RelationTraversalOrder::Canonical,
            projected_ancestor: None,
            projected_l2_offer: policy.projected_l2.map(|placement| {
                crate::schedule_params::ProjectedL2Offer::placed(placement.levels)
            }),
            guide: None,
        };
        let FoldCandidate {
            params: form,
            next_witness_len,
            ..
        } = super::ProjectedFormsCache::default()
            .forms(
                &request,
                &super::RecursiveFoldWork::direct(super::RelationSearchDomain::QuotientAndReduced),
                ProjectedFormScope::Planned,
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let opening_layout = form.opening_layout_for_final_group(form.group()).unwrap();
        let checked = |params: &akita_params::CommittedGroupParams, predecessor| {
            CheckedFoldLevel::new(
                params,
                &opening_layout,
                policy.claim_ext_degree,
                predecessor,
            )
        };
        let price =
            |params: &akita_params::CommittedGroupParams, predecessor, successor_input_len| {
                super::edge_payload_bytes(
                    &policy,
                    params,
                    &checked(params, predecessor)?,
                    &opening_layout,
                    FoldSuccessor::Recursive(params),
                    successor_input_len,
                )
            };
        assert!(price(&form, planned, next_witness_len).unwrap().is_some());
        let state = super::SuffixState {
            terminal_only: false,
            input_chunks: None,
            level: fold_level,
            current_witness_len,
            current_lb,
            projected: None,
            source_moment: None,
            dimension_ceiling: akita_params::CommitmentRingDims::uniform(64),
            topology: super::SuffixTopology::Direct {
                payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
                relation_phase: super::RingRelationPhase::QuotientPrefix,
            },
        };
        let grinding_cost = super::PendingQueryEdge::new(
            state,
            &opening_layout,
            &form,
            &Arc::new(checked(&form, planned).unwrap()),
            FoldChallengeCost::new(&form, &opening_layout).unwrap(),
        )
        .unwrap()
        .grinding_cost(
            &policy,
            policy.transcript_grinding_order().unwrap(),
            FoldSuccessor::Recursive(&form),
            None,
        )
        .unwrap();
        assert!(grinding_cost.is_some());
        assert!(price(&form, planned, 1 << 31).unwrap().is_none());
        assert!(matches!(
            price(&form, FoldPredecessor::Unplanned, 1 << 31),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
        let mut without_parts = form;
        without_parts.projected_l2.as_mut().unwrap().parts.clear();
        assert!(matches!(
            price(&without_parts, planned, 1 << 31),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}

/// The level prune drops a form only for a retained form with the same next
/// state whose edge costs no more: its direct payload, which carries a
/// projected-L2 level's messages, and its fold nonce, before one fixed
/// successor. The production draw and the certified shell at ring dimension
/// 64 give priced projected-L2 forms whose next states agree but for the
/// witness energy their response caps bound, which the source grid may round
/// to one value, the shell's at one more byte; the prune keeps both.
#[test]
fn the_level_prune_drops_a_form_only_for_a_cheaper_edge() {
    use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
    use akita_params::{
        ChallengeFilter, FoldSuccessor, ProjectedResponseDigits, WitnessCoeffBound,
    };
    let current_witness_len = 868_352;
    let current_lb = 3;
    let mut policy = policy_of::<Dense>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    policy.selective_l2_response_model = crate::SelectiveL2ResponseModelId::Disabled;
    let fold_level = 2;
    let placement = akita_params::ProjectedL2Placement {
        levels: akita_params::ProjectedL2Levels::At {
            fold_level,
            response_digits: ProjectedResponseDigits::DigitNorm {
                fold_digits: 2,
                log_basis: 8,
            },
        },
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    };
    if !crate::projected_l2_build() {
        return;
    }
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    let key =
        akita_params::ScheduleLookupKey::single(akita_params::PolynomialGroupLayout::singleton(20));
    let ctx = super::SuffixCtx {
        policy: &policy,
        challenge_order: policy.transcript_grinding_order().unwrap(),
        diagnostics: None,
        ring_challenge_config: &Dense::ring_challenge_config,
        key: key.final_group,
        setup_field_budget: None,
        root_lookup_key: Some(&key),
        root_main_constraint: None,
        adaptation_guide: None,
        root_setup_mode: None,
        root_source_contract: Some(Dense::committed_source_contract().unwrap()),
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: super::RelationTraversalOrder::Canonical,
        relation_mode_filter: super::RelationModeFilter::All,
        projected_l2_route: crate::schedule_params::ProjectedL2Route::Offered,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        projected_l2_replay: None,
        level_path: None,
    };
    let state = super::SuffixState {
        terminal_only: false,
        input_chunks: None,
        level: fold_level,
        current_witness_len,
        current_lb,
        projected: None,
        source_moment: None,
        dimension_ceiling: akita_params::CommitmentRingDims::uniform(64),
        topology: super::SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase: super::RingRelationPhase::QuotientPrefix,
        },
    };
    let request = super::RecursiveCandidateRequest {
        input_chunks: None,
        policy: &policy,
        payload_mode: akita_params::CommitmentPayloadMode::Raw,
        opening: crate::schedule_params::PlannerOpeningCandidate::evaluation_trace(
            Dense::ring_challenge_config(64).unwrap(),
        ),
        dimensions: akita_params::CommitmentRingDims::uniform(64),
        current_witness_len,
        source: crate::InnerBasisSource::BalancedDigits {
            log_basis: current_lb,
        },
        log_basis_inner: current_lb,
        log_basis_open: 4,
        fold_level,
        source_moment: None,
        relation_traversal_order: super::RelationTraversalOrder::Canonical,
        projected_ancestor: None,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        guide: None,
    };
    // The split frontier the search keeps at this level, then its
    // projected-L2 forms.
    let mut folds = super::derive_recursive_candidate_views(
        request,
        crate::schedule_params::FoldCandidatePolicy::Frontier(
            crate::schedule_params::SplitBoundPolicy::Enabled,
        ),
        super::RelationSearchDomain::QuotientAndReduced,
    )
    .unwrap()
    .folds;
    folds.extend(
        super::ProjectedFormsCache::default()
            .forms(
                &request,
                &super::RecursiveFoldWork::direct(super::RelationSearchDomain::QuotientAndReduced),
                ProjectedFormScope::Planned,
            )
            .unwrap(),
    );
    let successor = folds.first().unwrap().params.clone();
    let predecessor = FoldPredecessor::Level(WitnessCoeffBound::HalfOpen(
        akita_params::balanced_signed_digit_abs_bound(current_lb).unwrap(),
    ));
    let planned = super::attach_source_moments(&ctx, state, false, folds).unwrap();
    // Each form's descriptor, filter, next state and edge cost; `None` when
    // the projection has no plan before the successor.
    let edges: Vec<_> = planned
        .iter()
        .map(|candidate| {
            let layout = candidate
                .params
                .opening_layout_for_final_group(candidate.params.group())
                .unwrap();
            let cost = super::edge_payload_bytes(
                &policy,
                &candidate.params,
                &CheckedFoldLevel::new(
                    &candidate.params,
                    &layout,
                    policy.claim_ext_degree,
                    predecessor,
                )
                .unwrap(),
                &layout,
                FoldSuccessor::Recursive(&successor),
                candidate.next_witness_len,
            )
            .unwrap()
            .map(|payload| payload.direct + candidate.fold_cost.nonce_max_bytes());
            (
                candidate.params.canonical_descriptor_bytes(),
                candidate
                    .params
                    .projected_l2
                    .as_ref()
                    .map(|stored| stored.challenge_filter),
                (
                    candidate.next_witness_len,
                    candidate.next_source_moment,
                    candidate.next_projected,
                    state.topology.direct_successor(
                        candidate.params.payload_mode,
                        candidate.params.ring_relation_mode,
                    ),
                ),
                cost,
            )
        })
        .collect();
    let retained: Vec<_> = super::prune::level_candidates(
        &super::suffix_opening_layout(current_witness_len, None).unwrap(),
        false,
        planned,
    )
    .unwrap()
    .iter()
    .map(|candidate| candidate.params.canonical_descriptor_bytes())
    .collect();
    // The next state with the projected-L2 witness energy left out.
    let without_energy = |(len, moment, projected, topology): &(
        usize,
        Option<crate::response_model::SourceMomentEstimate>,
        Option<super::ProjectedAncestor>,
        super::SuffixTopology,
    )| {
        (
            *len,
            *moment,
            projected.map(|ancestor| (ancestor.source.map(|source| source.abs), ancestor.horizon)),
            *topology,
        )
    };
    assert!(edges.iter().any(|unfiltered| {
        unfiltered.1 == Some(ChallengeFilter::Unfiltered)
            && retained.contains(&unfiltered.0)
            && edges.iter().any(|certified| {
                certified.1 == Some(ChallengeFilter::Certified)
                    && retained.contains(&certified.0)
                    && without_energy(&certified.2) == without_energy(&unfiltered.2)
                    && unfiltered.3.zip(certified.3).is_some_and(
                        |(unfiltered_cost, certified_cost)| unfiltered_cost < certified_cost,
                    )
            })
    }));
    for (descriptor, _, next_state, cost) in &edges {
        if retained.contains(descriptor) {
            continue;
        }
        let Some(cost) = cost else { continue };
        assert!(
            edges.iter().any(|(kept, _, kept_next_state, kept_cost)| {
                retained.contains(kept)
                    && kept_next_state == next_state
                    && kept_cost.is_some_and(|kept_cost| kept_cost <= *cost)
            }),
            "a dropped form costs {cost} B"
        );
    }
}
