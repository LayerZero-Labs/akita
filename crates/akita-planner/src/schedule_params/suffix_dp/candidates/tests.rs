use super::*;

#[test]
fn trace_purpose_separates_required_packing_and_terminal_admission() {
    assert_eq!(
        trace_opening_purpose(true, true),
        Some(OpeningPurpose::TerminalOnly)
    );
    assert_eq!(trace_opening_purpose(true, false), None);
    assert_eq!(
        trace_opening_purpose(false, true),
        Some(OpeningPurpose::TerminalAndFold)
    );
    assert_eq!(
        trace_opening_purpose(false, false),
        Some(OpeningPurpose::FoldOnly)
    );
}

#[test]
fn guided_reduced_packing_uses_a_production_seed_and_checks_the_l2_occurrence() {
    use crate::schedule_params::{
        PlannerOpeningCandidate, RelationSearchDomain, RelationTraversalOrder,
    };
    use akita_config::{policy_of, proof_optimized::fp128::OneHot, RecursiveCommitmentConfig};
    use akita_params::{InnerCommitSecurityRoute, RingRelationMode};

    let policy = policy_of::<RecursiveCommitmentConfig<OneHot>>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    );
    let dimensions = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let opening =
        PlannerOpeningCandidate::coefficient_packing(policy.claim_ext_degree, dimensions, 64)
            .unwrap()
            .unwrap();
    let moment = crate::response_model::SourceMomentEstimate::new(1_000_000).unwrap();
    let request = RecursiveCandidateRequest {
        input_chunks: None,
        policy: &policy,
        payload_mode: akita_params::CommitmentPayloadMode::Compressed,
        opening,
        dimensions,
        current_witness_len: 948_672,
        source: crate::InnerBasisSource::BalancedDigits { log_basis: 4 },
        log_basis_inner: 4,
        log_basis_open: 4,
        fold_level: 3,
        source_moment: Some(moment),
        relation_traversal_order: RelationTraversalOrder::Canonical,
        guide: Some(CandidateLayoutGuide {
            split: None,
            inner_route: PackingChallengeRoute::L2,
            setup_prefix: None,
        }),
    };
    for retention in [
        FoldCandidatePolicy::Best,
        FoldCandidatePolicy::Frontier(SplitBoundPolicy::Enabled),
    ] {
        let candidates = derive_fold_candidates(
            request,
            RecursiveFoldWork::direct(RelationSearchDomain::ReducedOnly),
            retention,
        )
        .unwrap();
        let (params, table_key, response_l2_sq_cap) = candidates
            .into_iter()
            .find_map(|(params, _)| match params.inner().matrix.security_route() {
                InnerCommitSecurityRoute::L2 {
                    table_key,
                    response_l2_sq_cap,
                    ..
                } => Some((params, table_key, response_l2_sq_cap)),
                InnerCommitSecurityRoute::Linf(_) => None,
            })
            .expect("guided L2 packing fold");
        assert_eq!(
            params.ring_relation_mode,
            RingRelationMode::ReducedEvaluation
        );
        assert_eq!(guided_opening(&policy, 3, &params).unwrap(), opening);
        assert_eq!(table_key.ring_dimension, 128);
        assert_eq!(Some(response_l2_sq_cap), moment.response_l2_sq_cap(75));
        assert!(guided_opening(&policy, 2, &params).is_err());
        for edit in [
            "family",
            "groups",
            "polynomials",
            "chunks",
            "prefix",
            "basis",
        ] {
            let mut invalid = params.clone();
            match edit {
                "family" => {
                    invalid.own_group_mut().opening.fold_challenge_config =
                        opening.challenge_config()
                }
                "groups" => invalid
                    .insert_precommitted_group(*params.own_group())
                    .unwrap(),
                "polynomials" => {
                    invalid.own_group_mut().profile.group =
                        PolynomialGroupLayout::new(params.group().num_vars(), 2)
                }
                "chunks" => invalid.witness_chunk.num_chunks = 2,
                "prefix" => invalid
                    .set_setup_prefix(Some(akita_params::scheduled_setup_prefix(
                        64,
                        *params.own_group(),
                    )))
                    .unwrap(),
                "basis" => invalid.own_group_mut().opening.log_basis_open = 2,
                _ => unreachable!(),
            }
            assert!(guided_opening(&policy, 3, &invalid).is_err(), "{edit}");
        }
    }
}

#[test]
fn opening_domain_requires_packing_prefix_then_keeps_both_methods_after_cutover() {
    use super::super::{
        attach_source_moments, derive_selected_suffix_schedule,
        price_level_candidate_with_children, CandidateChildren, LevelCandidateEdge,
        PlannedFoldCandidate, ProjectedFrontier, QuerySearch, RingRelationPhase, ScheduleMemo,
        SuffixTopology,
    };
    use akita_config::{policy_of, proof_optimized::fp128::OneHot, CommitmentConfig};

    let policy = policy_of::<OneHot>(akita_params::ChunkedWitnessCfg::default_non_chunked());
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(14));
    let ctx = SuffixCtx {
        policy: &policy,
        challenge_order: policy.transcript_grinding_order().unwrap(),
        diagnostics: None,
        ring_challenge_config: &OneHot::ring_challenge_config,
        key: key.final_group,
        setup_field_budget: None,
        root_lookup_key: Some(&key),
        root_main_constraint: None,
        adaptation_guide: None,
        root_source_contract: Some(OneHot::committed_source_contract().unwrap()),
        precommitted_source_contracts: &[],
        level_zero_is_root: true,
        relation_traversal_order: super::super::RelationTraversalOrder::Canonical,
        relation_mode_filter: super::super::RelationModeFilter::All,
    };
    let state_at = |level, relation_phase| SuffixState {
        input_chunks: None,
        level,
        current_witness_len: 16_384,
        current_lb: 3,
        source_moment: None,
        dimension_ceiling: CommitmentRingDims::uniform(64),
        topology: SuffixTopology::Direct {
            payload_phase: akita_params::CommitmentPayloadPhase::CompressedPrefix,
            relation_phase,
        },
    };
    for level in [0, 1, 2, 3] {
        for relation_phase in [
            RingRelationPhase::QuotientPrefix,
            RingRelationPhase::ReducedEvaluationSuffix,
        ] {
            let state = state_at(level, relation_phase);
            let domain = |relation_mode_filter| {
                opening_work_domain(
                    &SuffixCtx {
                        relation_mode_filter,
                        ..ctx
                    },
                    state,
                    (level == 0).then_some(&key),
                    None,
                    None,
                    None,
                    key.final_group,
                )
                .unwrap()
            };
            let work = domain(super::super::RelationModeFilter::All);
            let packing = domain(super::super::RelationModeFilter::PackingOnly);
            let shape = |work: &OpeningWork| (work.dimensions, work.opening, work.purpose);
            assert!(packing.iter().map(shape).eq(work
                .iter()
                .filter(|work| work.opening.is_coefficient_packing())
                .map(shape)));
            assert_eq!(
                work.iter()
                    .any(|work| !work.opening.is_coefficient_packing()
                        && work.purpose != OpeningPurpose::TerminalOnly),
                level >= 2
            );
            assert!(
                work.iter().any(|work| work.opening.is_coefficient_packing()
                    && work.purpose
                        == if level == 0 {
                            OpeningPurpose::FoldOnly
                        } else {
                            OpeningPurpose::TerminalAndFold
                        }),
                "single-chunk fold {level} in {relation_phase:?}",
            );
        }
    }

    let state = SuffixState {
        current_witness_len: 948_672,
        current_lb: 4,
        source_moment: crate::response_model::SourceMomentEstimate::new(1_000_000),
        ..state_at(3, RingRelationPhase::QuotientPrefix)
    };
    let trace = CandidateDomain::prepare(&ctx, state).unwrap();
    assert!(trace
        .opening_work
        .iter()
        .filter(|w| w.opening.is_coefficient_packing())
        .map(|w| w.purpose)
        .eq([OpeningPurpose::TerminalOnly]));

    // A different trace challenge cannot replace the packing fold.
    let different_trace = SuffixCtx {
        ring_challenge_config: &|_| Ok(akita_challenges::D64_SELECTIVE_L2_CHALLENGE_CONFIG),
        ..ctx
    };
    assert!(
        CandidateDomain::prepare(&different_trace, state)
            .unwrap()
            .opening_work
            .iter()
            .any(|w| w.opening.is_coefficient_packing() && w.purpose.allows_fold()),
        "different challenges must keep packing"
    );

    let packing_only = SuffixCtx {
        relation_mode_filter: super::super::RelationModeFilter::PackingOnly,
        ..ctx
    };
    let packing = CandidateDomain::prepare(&packing_only, state).unwrap();
    let generate = |ctx: &SuffixCtx<'_>, domain: &CandidateDomain<'_>| {
        let generated = domain
            .generate_recursive_for_opening_basis(
                ctx,
                state,
                state.current_lb,
                &mut SetupPrefixSearchCache::default(),
            )
            .unwrap();
        let count = generated.folds.len();
        let folds = attach_source_moments(ctx, state, false, generated.folds).unwrap();
        assert_eq!(folds.len(), count);
        (generated.terminal, folds)
    };
    let (terminals, mut trace_folds) = generate(&ctx, &trace);
    let (packing_terminals, packing_folds) = generate(&packing_only, &packing);
    assert!(!packing_terminals.is_empty());
    assert!(terminals
        .iter()
        .filter(|seed| matches!(
            seed.opening_method(),
            akita_params::OpeningMethod::SubringCoefficientPacking { .. }
        ))
        .eq(&packing_terminals));
    assert!(!trace_folds.is_empty());
    assert_eq!(trace_folds.len(), packing_folds.len());

    let mut memo = ScheduleMemo::new();
    let mut price = |fold: PlannedFoldCandidate| {
        assert!(fold.chunk_shape.is_none());
        let params = fold.params;
        let child = SuffixState {
            input_chunks: None,
            level: state.level + 1,
            current_witness_len: fold.next_witness_len,
            current_lb: state.current_lb,
            source_moment: fold.next_source_moment,
            dimension_ceiling: params.role_dims(),
            topology: state
                .topology
                .direct_successor(params.payload_mode, params.ring_relation_mode),
        };
        let suffix = derive_selected_suffix_schedule(
            &ctx,
            &mut memo,
            child,
            child.level,
            QuerySearch::Unconstrained,
        )
        .unwrap();
        let layout = params
            .opening_layout_for_final_group(params.group())
            .unwrap();
        let natural_len = akita_params::active_setup_field_len(&params, &layout).unwrap();
        let mut frontier = ProjectedFrontier::new(state.topology);
        price_level_candidate_with_children(
            &ctx,
            state,
            &layout,
            LevelCandidateEdge {
                params,
                fold_cost: fold.fold_cost,
                natural_setup_field_len: natural_len,
                offloaded_setup_field_len: natural_len,
            },
            CandidateChildren {
                direct: Some(&suffix),
                offloaded: None,
            },
            &mut frontier,
        )
        .unwrap();
        assert_eq!(frontier.candidate_count(), 1);
        let (parent, choices) = frontier.by_parent_cost.pop_first().unwrap();
        let winner = choices.into_payload_candidates().pop().unwrap();
        (
            (child.memo_key(&policy), parent, winner.metrics()),
            winner.descriptor_bytes(None).unwrap(),
        )
    };
    for packing in packing_folds {
        assert_eq!(
            packing.params.opening_method(),
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: packing.params.role_dims().d_a(),
            }
        );
        // Match by all other parameters, independently of generation order.
        let mut twin = packing.params.clone();
        twin.own_group_mut().opening.opening_method = akita_params::OpeningMethod::EvaluationTrace;
        let index = trace_folds
            .iter()
            .position(|fold| fold.params == twin)
            .expect("matching trace fold");
        let trace = trace_folds.swap_remove(index);
        assert_eq!(trace.fold_cost, packing.fold_cost);
        assert_eq!(
            trace.opening_reduction_bytes,
            packing.opening_reduction_bytes
        );
        let (trace_price, trace_descriptor) = price(trace);
        let (packing_price, packing_descriptor) = price(packing);
        assert_eq!(trace_price, packing_price);
        assert!(trace_descriptor < packing_descriptor);
    }
}
