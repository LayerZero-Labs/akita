use super::*;
use crate::response_model::SourceMomentEstimate;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::sis::InnerCommitSecurityRoute;
use akita_params::{
    ChunkedWitnessCfg, CommitmentPayloadMode, FoldPredecessor, FoldProofShape, ProjectedL2Levels,
    ProjectedL2Placement, ProjectedResponseDigits, WitnessCoeffBound,
};

const PREDECESSOR_LOG_BASIS: u32 = 3;

/// The dense fp128 policy at `2^16` with a placement of `response_digits` at
/// fold `fold_level`; `None` in a build without the `projected-l2` feature.
fn placed_policy(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<PlannerPolicy> {
    let placement = ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level,
            response_digits,
        },
        outer_opening_ring_dims: &[64],
    };
    if !crate::projected_l2_build() {
        return None;
    }
    let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    Some(policy)
}

/// The request planning fold `fold_level` at ring dimension 64 from a
/// balanced-digit witness of `current_witness_len` coefficients.
fn level_request(
    policy: &PlannerPolicy,
    fold_level: usize,
    current_witness_len: usize,
    source_moment: Option<SourceMomentEstimate>,
) -> RecursiveCandidateRequest<'_> {
    RecursiveCandidateRequest {
        input_chunks: None,
        policy,
        payload_mode: CommitmentPayloadMode::Raw,
        opening: PlannerOpeningCandidate::evaluation_trace(
            Dense::ring_challenge_config(64).unwrap(),
        ),
        dimensions: CommitmentRingDims::uniform(64),
        current_witness_len,
        source: crate::InnerBasisSource::BalancedDigits {
            log_basis: PREDECESSOR_LOG_BASIS,
        },
        log_basis_inner: PREDECESSOR_LOG_BASIS,
        log_basis_open: PREDECESSOR_LOG_BASIS,
        fold_level,
        source_moment,
        relation_traversal_order: RelationTraversalOrder::Canonical,
        follows_projected_l2_level: false,
        projected_l2_offer: policy.projected_l2.and_then(|placement| {
            crate::schedule_params::ProjectedL2Offer::placed(placement.levels)
        }),
        guide: None,
    }
}

/// The fold candidates the suffix search plans for `request`.
fn planned_folds(request: RecursiveCandidateRequest<'_>) -> Vec<FoldCandidate> {
    derive_recursive_candidate_views(
        request,
        FoldCandidatePolicy::Best,
        RelationSearchDomain::QuotientAndReduced,
    )
    .unwrap()
    .folds
}

/// The projected-L2 forms among `folds`.
fn projected(folds: Vec<FoldCandidate>) -> Vec<FoldCandidate> {
    folds
        .into_iter()
        .filter(|fold| fold.params.projected_l2.is_some())
        .collect()
}

/// The projected-L2 forms the search plans at fold `fold_level` of the dense
/// fp128 plan at `2^16` under a placement of `response_digits` there; `None`
/// when the build refuses the placement.
fn projected_forms(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<Vec<FoldCandidate>> {
    let policy = placed_policy(response_digits, fold_level)?;
    Some(projected(planned_folds(level_request(
        &policy, fold_level, 494_848, None,
    ))))
}

/// A response digit of radix `2^15` fits the prover's `i16` cells and one of
/// radix `2^16` does not (`ProverCapacity::admit_fold`), so radix 8 and radix
/// 15 have projected-L2 forms and radix 16 none; a one-digit response takes
/// the opening radix. Every form derives its shape at its predecessor's bound
/// and carries the level check that bound gives, which the suffix search
/// reuses for the form's witness energy and at every edge.
#[test]
fn projected_forms_fit_the_prover_and_pass_the_level_checks() {
    let digit_norm = |log_basis| ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis,
    };
    let Some(radix_8) = projected_forms(digit_norm(8), 2) else {
        return;
    };
    let predecessor = FoldPredecessor::Level(WitnessCoeffBound::HalfOpen(
        akita_params::balanced_signed_digit_abs_bound(PREDECESSOR_LOG_BASIS).unwrap(),
    ));
    let extension_degree =
        policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked()).claim_ext_degree;
    let derive_all = |forms: Vec<FoldCandidate>| {
        for fold in &forms {
            let params = &fold.params;
            let opening_layout = params
                .opening_layout_for_final_group(params.group())
                .unwrap();
            let relation_geometry = params
                .relation_address_geometry(
                    &opening_layout,
                    extension_degree,
                    1,
                    fold.next_witness_len,
                )
                .unwrap();
            let checked_level =
                CheckedFoldLevel::new(params, &opening_layout, extension_degree, predecessor)
                    .unwrap();
            assert_eq!(fold.checked_level.as_ref(), Some(&checked_level));
            assert_eq!(
                checked_level.proof_shape(relation_geometry, None).unwrap(),
                FoldProofShape::derive(
                    params,
                    &opening_layout,
                    extension_degree,
                    relation_geometry,
                    predecessor,
                    None,
                )
                .unwrap()
            );
        }
        forms.len()
    };
    assert!(derive_all(radix_8) > 0);
    assert!(derive_all(projected_forms(digit_norm(15), 2).unwrap()) > 0);
    assert_eq!(
        projected_forms(digit_norm(16), 2).map(|forms| forms.len()),
        Some(0)
    );
    assert!(derive_all(projected_forms(ProjectedResponseDigits::Direct, 2).unwrap()) > 0);
}

/// The terminal follows a projected-L2 level at fold `L` at the earliest, so
/// its schedule has at least `L + 2` fold levels; where the pool-exhaustion
/// limit has no margin at that count, the level has no forms.
#[test]
fn a_projected_level_needs_a_pool_exhaustion_margin_at_two_more_levels() {
    let direct = ProjectedResponseDigits::Direct;
    let Some(at_fold_2) = projected_forms(direct, 2) else {
        return;
    };
    assert!(!at_fold_2.is_empty());
    let past_the_table = (1..)
        .find(|&level| AttemptMargin::at(level + 2).is_none())
        .unwrap();
    assert_eq!(
        projected_forms(direct, past_the_table).map(|forms| forms.len()),
        Some(0)
    );
}

/// A projected-L2 level reads no source moment, so both fold searches plan the
/// same projected-L2 forms whether or not the request carries one, though the
/// moment changes the level's best L∞ forms, which seed the projected-L2
/// forms when no moment is read. Each search walks the level's splits once
/// without a moment ([`super::super::UNIVERSAL_SPLIT_WALKS`]), so its seeds
/// are the frontier of that walk.
#[test]
fn projected_forms_do_not_read_the_source_moment() {
    let Some(policy) = placed_policy(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
        2,
    ) else {
        return;
    };
    let moment = SourceMomentEstimate::new(256);
    let request = |source_moment| level_request(&policy, 2, 300_000, source_moment);
    let universal_walks = |plan: &dyn Fn() -> Vec<FoldCandidate>| {
        super::super::UNIVERSAL_SPLIT_WALKS.with(|walks| walks.set(0));
        let folds = plan();
        let walks = super::super::UNIVERSAL_SPLIT_WALKS.with(std::cell::Cell::get);
        (folds, walks)
    };
    let views = |source_moment| universal_walks(&|| planned_folds(request(source_moment)));
    let best = |source_moment| {
        universal_walks(&|| {
            derive_fold_candidates(
                request(source_moment),
                RecursiveFoldWork::direct(RelationSearchDomain::QuotientAndReduced),
                FoldCandidatePolicy::Best,
            )
            .unwrap()
        })
    };
    let (forms, walks) = views(None);
    let forms = projected(forms);
    assert!(!forms.is_empty());
    assert_eq!(walks, 1);
    for (folds, walks) in [views(moment), best(None), best(moment)] {
        assert_eq!(projected(folds), forms);
        assert_eq!(walks, 1);
    }
    let linf = |folds: Vec<FoldCandidate>| {
        folds
            .into_iter()
            .filter(|fold| {
                fold.params.projected_l2.is_none()
                    && !matches!(
                        fold.params.inner().matrix.security_route(),
                        InnerCommitSecurityRoute::L2 { .. }
                    )
            })
            .collect::<Vec<_>>()
    };
    let modeled = linf(best(moment).0);
    assert!(!modeled.is_empty());
    assert_ne!(modeled, linf(best(None).0));
}

/// Both fold paths and the combined view plan the same projected-L2 forms at
/// a placed level, whichever split retention the search asks for.
#[test]
fn every_fold_path_plans_the_same_projected_forms() {
    let Some(policy) = placed_policy(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
        2,
    ) else {
        return;
    };
    let request = level_request(&policy, 2, 494_848, None);
    let frontier = FoldCandidatePolicy::Frontier(SplitBoundPolicy::Enabled);
    let fold_path = |fold_policy| {
        projected(
            derive_fold_candidates(
                request,
                RecursiveFoldWork::direct(RelationSearchDomain::QuotientAndReduced),
                fold_policy,
            )
            .unwrap(),
        )
    };
    let best = fold_path(FoldCandidatePolicy::Best);
    assert!(!best.is_empty());
    assert_eq!(fold_path(frontier), best);
    let views = derive_recursive_candidate_views(
        request,
        frontier,
        RelationSearchDomain::QuotientAndReduced,
    )
    .unwrap();
    assert_eq!(projected(views.folds), best);
}

/// A placed level offers no projected-L2 forms when it carries a setup
/// prefix, which the forms are built without, or opens by coefficient
/// packing: the refusals that keep the setup-prefixed states and the packed
/// levels of the frontier fold path without them.
#[test]
fn a_placed_level_refuses_a_setup_prefix_and_coefficient_packing() {
    let Some(policy) = placed_policy(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
        2,
    ) else {
        return;
    };
    let request = level_request(&policy, 2, 494_848, None);
    let mut cache = SetupPrefixSearchCache::default();
    let search = prepare_recursive_level_search(
        &request,
        RecursiveSetupPrefix::Search {
            cache: &mut cache,
            natural_len: 1 << 12,
        },
    )
    .unwrap()
    .unwrap();
    assert!(search.setup_prefixes.iter().any(Option::is_some));
    assert_eq!(
        eligibility(&request, &search).err(),
        Some(ProjectedLevelRefusal::SetupPrefix)
    );

    let dimensions = CommitmentRingDims {
        inner: 256,
        outer: 128,
        opening: 64,
    };
    let packed = RecursiveCandidateRequest {
        opening: PlannerOpeningCandidate::coefficient_packing(
            policy.claim_ext_degree,
            dimensions,
            64,
        )
        .unwrap()
        .unwrap(),
        dimensions,
        ..request
    };
    let search = prepare_recursive_level_search(&packed, RecursiveSetupPrefix::None)
        .unwrap()
        .unwrap();
    assert_eq!(
        eligibility(&packed, &search).err(),
        Some(ProjectedLevelRefusal::CoefficientPacking)
    );
}
