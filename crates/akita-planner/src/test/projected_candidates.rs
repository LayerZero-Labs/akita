use super::*;
use akita_config::{policy_of, proof_optimized::fp128::Dense, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommitmentPayloadMode, FoldPredecessor, FoldProofShape,
    ProjectedResponseDigits, WitnessCoeffBound,
};

const PREDECESSOR_LOG_BASIS: u32 = 3;

/// The projected-L2 forms of fold `fold_level` of the dense fp128 plan at
/// `2^16` under a placement of `response_digits` there, each with its next
/// witness length; `None` when the build refuses the placement.
fn projected_forms(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<Vec<(CommittedGroupParams, usize)>> {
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
    let request = RecursiveCandidateRequest {
        input_chunks: None,
        policy: &policy,
        payload_mode: CommitmentPayloadMode::Raw,
        opening: PlannerOpeningCandidate::evaluation_trace(
            Dense::ring_challenge_config(64).unwrap(),
        ),
        dimensions: CommitmentRingDims::uniform(64),
        current_witness_len: 494_848,
        source: crate::InnerBasisSource::BalancedDigits {
            log_basis: PREDECESSOR_LOG_BASIS,
        },
        log_basis_inner: 3,
        log_basis_open: 3,
        fold_level,
        source_moment: None,
        relation_traversal_order: RelationTraversalOrder::Canonical,
        guide: None,
    };
    let search = prepare_recursive_level_search(&request, RecursiveSetupPrefix::None)
        .unwrap()
        .unwrap();
    let context = RecursiveCandidateContext {
        request: &request,
        search: &search,
        source_moment: None,
        successor_policy: SuccessorPolicy::RequireContraction,
    };
    let seeds =
        best_linf_candidates_for(&context, RelationSearchDomain::QuotientAndReduced).unwrap();
    let placed = placed_level(&request, &search).unwrap().unwrap();
    Some(projected_level_candidates(&context, placed, &seeds).unwrap())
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
            let opening_layout = akita_params::suffix_opening_layout(494_848, None).unwrap();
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
/// so its schedule has at least `L + 3` fold levels; where the run-out limit
/// has no margin at that count, the level has no forms.
#[test]
fn a_projected_level_needs_a_run_out_margin_at_three_more_levels() {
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
