use super::*;
use crate::response_model::SourceMomentEstimate;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommitmentPayloadMode, FoldPredecessor, FoldProofShape,
    ProjectedResponseDigits, WitnessCoeffBound,
};

const PREDECESSOR_LOG_BASIS: u32 = 3;

/// The dense fp128 policy at `2^16` with a placement of `response_digits` at
/// fold `fold_level`; `None` when the build refuses the placement.
fn placed_policy(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<PlannerPolicy> {
    let placement = ProjectedL2Placement {
        fold_level,
        response_digits,
        outer_opening_ring_dims: &[64],
    };
    let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .ok()?;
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
        guide: None,
    }
}

/// The fold candidates the suffix search plans for `request`.
fn planned_folds(request: RecursiveCandidateRequest<'_>) -> Vec<(CommittedGroupParams, usize)> {
    derive_recursive_candidate_views(
        request,
        FoldCandidatePolicy::Best,
        RelationSearchDomain::QuotientAndReduced,
    )
    .unwrap()
    .folds
}

/// The projected-L2 forms among `folds`.
fn projected(folds: Vec<(CommittedGroupParams, usize)>) -> Vec<(CommittedGroupParams, usize)> {
    folds
        .into_iter()
        .filter(|(params, _)| params.projected_l2.is_some())
        .collect()
}

/// The projected-L2 forms the search plans at fold `fold_level` of the dense
/// fp128 plan at `2^16` under a placement of `response_digits` there, each
/// with its next witness length; `None` when the build refuses the placement.
fn projected_forms(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<Vec<(CommittedGroupParams, usize)>> {
    let policy = placed_policy(response_digits, fold_level)?;
    Some(projected(planned_folds(level_request(
        &policy, fold_level, 494_848, None,
    ))))
}

/// A response digit of radix `2^15` fits the prover's `i16` cells and one of
/// radix `2^16` does not (`ProverCapacity::admit_fold`), so radix 8 and radix
/// 15 have projected-L2 forms and radix 16 none; a one-digit response takes
/// the opening radix. Every form derives its shape at its predecessor's bound.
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
    let derive_all = |forms: Vec<(CommittedGroupParams, usize)>| {
        for (params, next_witness_len) in &forms {
            let opening_layout = params
                .opening_layout_for_final_group(params.group())
                .unwrap();
            let relation_geometry = params
                .relation_address_geometry(&opening_layout, extension_degree, 1, *next_witness_len)
                .unwrap();
            FoldProofShape::derive(
                params,
                &opening_layout,
                extension_degree,
                relation_geometry,
                predecessor,
                None,
            )
            .unwrap();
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

/// A recursive fold and the terminal follow a projected-L2 level at fold `L`,
/// so its schedule has at least `L + 3` fold levels; where the pool-exhaustion
/// limit has no margin at that count, the level has no forms.
#[test]
fn a_projected_level_needs_a_pool_exhaustion_margin_at_three_more_levels() {
    let direct = ProjectedResponseDigits::Direct;
    let Some(at_fold_2) = projected_forms(direct, 2) else {
        return;
    };
    assert!(!at_fold_2.is_empty());
    let past_the_table = (1..)
        .find(|&level| AttemptMargin::at(level + 3).is_none())
        .unwrap();
    assert_eq!(
        projected_forms(direct, past_the_table).map(|forms| forms.len()),
        Some(0)
    );
}

/// A projected-L2 level reads no source moment, so both fold searches plan the
/// same projected-L2 forms whether or not the request carries one, though the
/// moment changes the level's best digit-range forms.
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
    let best_folds = |source_moment| {
        derive_fold_candidates(
            request(source_moment),
            RecursiveFoldWork::direct(RelationSearchDomain::QuotientAndReduced),
            FoldCandidatePolicy::Best,
        )
        .unwrap()
    };
    let forms = projected(planned_folds(request(None)));
    assert!(!forms.is_empty());
    assert_eq!(projected(planned_folds(request(moment))), forms);
    assert_eq!(projected(best_folds(None)), forms);
    assert_eq!(projected(best_folds(moment)), forms);
    let digit_range = |folds: Vec<(CommittedGroupParams, usize)>| {
        folds
            .into_iter()
            .filter(|(params, _)| params.projected_l2.is_none())
            .collect::<Vec<_>>()
    };
    assert_ne!(
        digit_range(best_folds(moment)),
        digit_range(best_folds(None))
    );
}
