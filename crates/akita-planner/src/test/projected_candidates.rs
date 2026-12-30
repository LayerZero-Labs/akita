use super::*;
use crate::response_model::SourceMomentEstimate;
use akita_config::proof_optimized::fp128::{Dense, OneHot, OneHotMultiChunkW2R3};
use akita_config::{policy_of, CommitmentConfig};
use akita_params::sis::InnerCommitSecurityRoute;
use akita_params::{
    ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentSliceCount, CompressionChainPlan,
    FoldPredecessor, FoldProofShape, MultiChunkProfileId, ProjectedL2Levels, ProjectedL2Placement,
    ProjectedResponseDigits, ProjectedShifts, WitnessChunkShape, WitnessCoeffBound,
    WitnessTailShape, MAX_WITNESS_CHUNKS,
};

const PREDECESSOR_LOG_BASIS: u32 = 3;

/// The dense fp128 policy at `2^16` with a placement of `response_digits` at
/// fold `fold_level`; `None` in a build without the `projected-l2` feature.
fn placed_policy(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<PlannerPolicy> {
    policy_placing(ProjectedL2Levels::At {
        fold_level,
        response_digits,
    })
}

/// The dense fp128 policy at `2^16` placing projected-L2 levels at `levels`;
/// `None` in a build without the `projected-l2` feature.
fn policy_placing(levels: ProjectedL2Levels) -> Option<PlannerPolicy> {
    let placement = ProjectedL2Placement {
        levels,
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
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

/// The dense fp128 policy placing projected-L2 levels at every level, opened
/// at ring dimension 64 in radices `2^3` to `2^8`; `None` in a build without
/// the `projected-l2` feature.
fn every_level_policy_to_radix_8() -> Option<PlannerPolicy> {
    if !crate::projected_l2_build() {
        return None;
    }
    let placement = ProjectedL2Placement {
        levels: ProjectedL2Levels::Every,
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 8),
    };
    let mut policy = policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked());
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    Some(policy)
}

/// The cells of a direct level of the dense fp128 plan at `2^26` opened at
/// radix `2^8`, which fold 5 reads.
const DIRECT_LEVEL_CELLS: usize = 63_488;

/// The witness [`DIRECT_LEVEL_CELLS`] hold.
const DIRECT_LEVEL_SOURCE: crate::InnerBasisSource = crate::InnerBasisSource::ProjectedCells {
    log_basis: 8,
    coeff_abs: 32_303,
    honest_energy: 1_211_313_970,
};

/// The request planning fold 5 under [`every_level_policy_to_radix_8`] at
/// opening radix `2^log_basis_open` from `source`, a witness of
/// [`DIRECT_LEVEL_CELLS`] coefficients in radix `2^8`.
fn fold_5_request(
    policy: &PlannerPolicy,
    source: crate::InnerBasisSource,
    log_basis_open: u32,
) -> RecursiveCandidateRequest<'_> {
    RecursiveCandidateRequest {
        source,
        log_basis_inner: 8,
        log_basis_open,
        projected_l2_offer: Some(crate::schedule_params::ProjectedL2Offer::Every),
        ..level_request(policy, 5, DIRECT_LEVEL_CELLS, None)
    }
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
        projected_ancestor: None,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        guide: None,
    }
}

/// The fp128 one-hot policy of `Cfg` under `chunking` with a `Direct`
/// projected-L2 level at fold 1; `None` in a build without the
/// `projected-l2` feature.
fn packed_policy<Cfg: CommitmentConfig>(chunking: ChunkedWitnessCfg) -> Option<PlannerPolicy> {
    let placement = ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: 1,
            response_digits: ProjectedResponseDigits::Direct,
        },
        outer_opening_ring_dims: &[64],
        opening_basis_range: (3, 6),
    };
    if !crate::projected_l2_build() {
        return None;
    }
    let mut policy = policy_of::<Cfg>(chunking);
    placement
        .validate(policy.sis_modulus_profile, policy.sis_table_digest)
        .unwrap();
    policy.projected_l2 = Some(placement);
    Some(policy)
}

/// The compressed request planning fold 1 at `d_A = 256`, `d_B = d_D = 64`,
/// packing at `s`, from a balanced-digit witness of `current_witness_len`
/// coefficients laid out as `input_chunks`, opening in radix
/// `2^log_basis_open`. Every fold-1 payload is compressed
/// (`CommitmentPayloadPhase::candidate_modes`).
fn packed_request<'a>(
    policy: &'a PlannerPolicy,
    s: usize,
    current_witness_len: usize,
    input_chunks: Option<&'a Arc<WitnessChunkShape>>,
    log_basis_open: u32,
) -> RecursiveCandidateRequest<'a> {
    let dimensions = CommitmentRingDims {
        inner: 256,
        outer: 64,
        opening: 64,
    };
    RecursiveCandidateRequest {
        input_chunks,
        policy,
        payload_mode: CommitmentPayloadMode::Compressed,
        opening: PlannerOpeningCandidate::coefficient_packing(
            policy.claim_ext_degree,
            dimensions,
            s,
        )
        .unwrap()
        .unwrap(),
        dimensions,
        current_witness_len,
        source: crate::InnerBasisSource::BalancedDigits {
            log_basis: PREDECESSOR_LOG_BASIS,
        },
        log_basis_inner: PREDECESSOR_LOG_BASIS,
        log_basis_open,
        fold_level: 1,
        source_moment: None,
        relation_traversal_order: RelationTraversalOrder::Canonical,
        projected_ancestor: None,
        projected_l2_offer: policy
            .projected_l2
            .map(|placement| crate::schedule_params::ProjectedL2Offer::placed(placement.levels)),
        guide: None,
    }
}

/// A two-chunk W2R3 witness of 400,000 coefficients: two equal bodies, then
/// an unaligned tail and a 64-aligned one.
fn two_chunk_shape() -> Arc<WitnessChunkShape> {
    let mut tail = WitnessTailShape::default();
    tail.push_step(1, 41_280).unwrap();
    tail.push_step(64, 53_312).unwrap();
    let mut body_lengths = [0; MAX_WITNESS_CHUNKS];
    body_lengths[..2].fill(152_704);
    Arc::new(WitnessChunkShape {
        body_lengths,
        num_chunks: 2,
        tail,
    })
}

/// The fold-1 request packing at `s = 128` that reads `chunks`, a
/// [`two_chunk_shape`].
fn two_chunk_request<'a>(
    policy: &'a PlannerPolicy,
    chunks: &'a Arc<WitnessChunkShape>,
) -> RecursiveCandidateRequest<'a> {
    packed_request(policy, 128, 400_000, Some(chunks), 6)
}

/// The fold candidates the packed `request` plans under `fold_policy`; the
/// combined view refuses a packing opening.
fn packed_folds(
    request: RecursiveCandidateRequest<'_>,
    fold_policy: FoldCandidatePolicy,
) -> Vec<FoldCandidate> {
    derive_fold_candidates(
        request,
        RecursiveFoldWork::direct(RelationSearchDomain::QuotientOnly),
        fold_policy,
    )
    .unwrap()
}

/// The projected-L2 forms in `scope` for `request` at a level without a
/// setup prefix that searches the relation modes of `domain`.
fn forms_in(
    request: &RecursiveCandidateRequest<'_>,
    domain: RelationSearchDomain,
    scope: ProjectedFormScope,
) -> Vec<FoldCandidate> {
    ProjectedFormsCache::default()
        .forms(request, &RecursiveFoldWork::direct(domain), scope)
        .unwrap()
}

/// The projected-L2 forms the suffix search plans for `request`.
fn planned_forms(request: RecursiveCandidateRequest<'_>) -> Vec<FoldCandidate> {
    forms_in(
        &request,
        RelationSearchDomain::QuotientAndReduced,
        ProjectedFormScope::Planned,
    )
}

/// The projected-L2 forms the suffix search plans for the packed `request`.
fn packed_forms(request: RecursiveCandidateRequest<'_>) -> Vec<FoldCandidate> {
    forms_in(
        &request,
        RelationSearchDomain::QuotientOnly,
        ProjectedFormScope::Planned,
    )
}

/// The projected-L2 forms the search plans at fold `fold_level` of the dense
/// fp128 plan at `2^16` under a placement of `response_digits` there; `None`
/// when the build refuses the placement.
fn projected_forms(
    response_digits: ProjectedResponseDigits,
    fold_level: usize,
) -> Option<Vec<FoldCandidate>> {
    let policy = placed_policy(response_digits, fold_level)?;
    Some(planned_forms(level_request(
        &policy, fold_level, 494_848, None,
    )))
}

/// Each form's shape at its predecessor's balanced-digit bound, which the
/// level check the form carries gives, as the suffix search reuses it for the
/// form's witness energy and at every edge.
fn derive_shapes(forms: &[FoldCandidate], extension_degree: usize) -> Vec<FoldProofShape> {
    derive_shapes_after(
        forms,
        extension_degree,
        FoldPredecessor::Level(WitnessCoeffBound::HalfOpen(
            akita_params::balanced_signed_digit_abs_bound(PREDECESSOR_LOG_BASIS).unwrap(),
        )),
    )
}

/// [`derive_shapes`] after `predecessor`.
fn derive_shapes_after(
    forms: &[FoldCandidate],
    extension_degree: usize,
    predecessor: FoldPredecessor,
) -> Vec<FoldProofShape> {
    forms
        .iter()
        .map(|fold| {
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
            let shape = FoldProofShape::derive(
                params,
                &opening_layout,
                extension_degree,
                relation_geometry,
                predecessor,
                None,
            )
            .unwrap();
            assert_eq!(
                checked_level.proof_shape(relation_geometry, None).unwrap(),
                shape
            );
            shape
        })
        .collect()
}

/// A response digit of radix `2^15` fits the prover's `i16` cells and one of
/// radix `2^16` does not (`ProverCapacity::admit_fold`), so radix 8 and radix
/// 15 have projected-L2 forms and radix 16 none; a one-digit response takes
/// the opening radix. Every form derives its shape at its predecessor's bound
/// from the level check it carries.
#[test]
fn projected_forms_fit_the_prover_and_pass_the_level_checks() {
    let digit_norm = |log_basis| ProjectedResponseDigits::DigitNorm {
        fold_digits: 2,
        log_basis,
    };
    let Some(radix_8) = projected_forms(digit_norm(8), 2) else {
        return;
    };
    let extension_degree =
        policy_of::<Dense>(ChunkedWitnessCfg::default_non_chunked()).claim_ext_degree;
    let derive_all = |forms: Vec<FoldCandidate>| {
        derive_shapes(&forms, extension_degree);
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

/// A projected-L2 level reads no source moment, so the search plans the same
/// projected-L2 forms whether or not the request carries one, and the forms
/// cache serves both requests from one entry, though the moment changes the
/// level's L∞ forms.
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
    let best = |source_moment| {
        derive_fold_candidates(
            request(source_moment),
            RecursiveFoldWork::direct(RelationSearchDomain::QuotientAndReduced),
            FoldCandidatePolicy::Best,
        )
        .unwrap()
    };
    let forms = planned_forms(request(None));
    assert!(!forms.is_empty());
    assert_eq!(planned_forms(request(moment)), forms);
    let mut cache = ProjectedFormsCache::default();
    let work = RecursiveFoldWork::direct(RelationSearchDomain::QuotientAndReduced);
    let planned = ProjectedFormScope::Planned;
    assert_eq!(
        cache.forms(&request(moment), &work, planned).unwrap(),
        forms
    );
    assert_eq!(cache.forms(&request(None), &work, planned).unwrap(), forms);
    assert_eq!(cache.len(), 1);
    let linf = |folds: Vec<FoldCandidate>| {
        folds
            .into_iter()
            .filter(|fold| {
                !matches!(
                    fold.params.inner().matrix.security_route(),
                    InnerCommitSecurityRoute::L2 { .. }
                )
            })
            .collect::<Vec<_>>()
    };
    let modeled = linf(best(moment));
    assert!(!modeled.is_empty());
    assert_ne!(modeled, linf(best(None)));
}

/// A placed level offers each projected-L2 form unshifted and with the
/// shifts its level admits. At an evaluation-trace fold after the root that
/// reads balanced digits on a raw payload, a shifted form shifts the
/// response, on the digit-norm route, and the opening digits, whose 43
/// digits of radix `2^3` keep a top-carry shift balanced at the fp128
/// modulus; not the inner-image digits, which only a projected-L2
/// predecessor shifts, and no flip bit, which needs a compressed payload.
#[test]
fn a_placed_level_offers_its_forms_unshifted_and_shifted() {
    let Some(forms) = projected_forms(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
        2,
    ) else {
        return;
    };
    let shifts = |fold: &FoldCandidate| fold.params.projected_l2.as_ref().unwrap().shifts;
    let (unshifted, shifted): (Vec<_>, Vec<_>) =
        forms.iter().partition(|fold| shifts(fold).is_none());
    assert!(!unshifted.is_empty() && !shifted.is_empty());
    for fold in shifted {
        assert_eq!(fold.params.open().digits.num_digits, 43);
        assert_eq!(
            shifts(fold),
            ProjectedShifts {
                response: true,
                compression_flip: false,
                opening: true,
                inner_image: false,
            }
        );
    }
}

/// Where a top-carry shift would leave the balanced range, a shifted form
/// stores a carry plane: at opening radix `2^4`, whose 32 digits span the
/// 128-bit fp128 field, a form that shifts its opening digits stores 33 of
/// them, and every other form 32.
#[test]
fn a_shifted_form_stores_a_carry_plane_where_a_top_carry_shift_is_unbalanced() {
    let Some(policy) = placed_policy(
        ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
        2,
    ) else {
        return;
    };
    let forms = planned_forms(RecursiveCandidateRequest {
        log_basis_open: 4,
        ..level_request(&policy, 2, 494_848, None)
    });
    let shifts_opening =
        |fold: &FoldCandidate| fold.params.projected_l2.as_ref().unwrap().shifts.opening;
    assert!(forms.iter().any(shifts_opening));
    for fold in &forms {
        let expected = if shifts_opening(fold) { 33 } else { 32 };
        assert_eq!(fold.params.open().digits.num_digits, expected);
        assert_eq!(fold.params.outer().digits.num_digits, 32);
    }
}

/// Under a placement at every level, a level reading a projected-L2 witness
/// offers projected-L2 forms of its own: each reads the witness at its closed
/// bound, and some shift its inner-image digits, which only a projected-L2
/// predecessor's forms shift. A placement at one level offers none there.
#[test]
fn an_every_level_placement_chains_projected_levels() {
    let (Some(every), Some(at_fold_2)) = (
        policy_placing(ProjectedL2Levels::Every),
        placed_policy(
            ProjectedResponseDigits::DigitNorm {
                fold_digits: 2,
                log_basis: 8,
            },
            2,
        ),
    ) else {
        return;
    };
    let producer = planned_forms(level_request(&every, 1, 494_848, None))
        .into_iter()
        .next()
        .unwrap();
    let energies = producer
        .checked_level
        .as_ref()
        .unwrap()
        .projected_witness_energies()
        .unwrap();
    let source = ProjectedSource {
        abs: producer
            .params
            .witness_coeff_abs(akita_params::balanced_signed_digit_abs_bound(
                PREDECESSOR_LOG_BASIS,
            ))
            .unwrap()
            .abs(),
        energy: energies.witness,
        honest_energy: energies.honest,
    };
    let horizon =
        AttemptMargin::horizon(producer.params.projected_attempt_loss().unwrap().unwrap());
    let log_basis = producer.params.open().digits.log_basis;
    let reading = |policy| RecursiveCandidateRequest {
        source: crate::InnerBasisSource::ProjectedCells {
            log_basis,
            coeff_abs: source.abs,
            honest_energy: source.honest_energy,
        },
        log_basis_inner: log_basis,
        log_basis_open: log_basis,
        projected_ancestor: Some(ProjectedAncestor {
            source: Some(source),
            horizon,
        }),
        ..level_request(policy, 2, producer.next_witness_len, None)
    };
    let chained = planned_forms(reading(&every));
    assert!(chained.iter().any(|fold| fold
        .params
        .projected_l2
        .as_ref()
        .unwrap()
        .shifts
        .inner_image));
    derive_shapes_after(
        &chained,
        every.claim_ext_degree,
        FoldPredecessor::Level(WitnessCoeffBound::Closed(source.abs)),
    );
    assert!(planned_forms(reading(&at_fold_2)).is_empty());
}

/// The contraction refusals before a form is priced, the split's witness
/// body bound and each form's `[Z | E | T]` body, drop only forms whose next
/// witness does not contract: at fold 1 at witness lengths on both sides of
/// where its forms begin to contract, and at packed compressed folds on one
/// chunk and on two, the planned forms are the forms admitted without the
/// contraction requirement whose next witness contracts. At fold 5 of the
/// dense fp128 plan at `2^26` opened at radix `2^8`, reading the 63,488
/// cells of a direct level, where some planned forms contract the witness
/// and the rest lengthen it, the forms a beam rollout prices first
/// are the planned forms that contract, in their order: the forms it keys
/// below the largest key are those it would collect from the planned forms.
#[test]
fn the_contraction_refusals_drop_only_forms_that_do_not_contract() {
    let (Some(every), Some(every_to_8), Some(packed), Some(w2r3)) = (
        policy_placing(ProjectedL2Levels::Every),
        every_level_policy_to_radix_8(),
        packed_policy::<OneHot>(ChunkedWitnessCfg::default_non_chunked()),
        packed_policy::<OneHotMultiChunkW2R3>(MultiChunkProfileId::W2R3.cfg()),
    ) else {
        return;
    };
    let (mut dropped, mut kept) = (0, 0);
    let mut check = |request: RecursiveCandidateRequest<'_>, domain| {
        let level = eligibility(&request, &RecursiveFoldWork::direct(domain)).unwrap();
        let search = prepare_recursive_level_search(&request, RecursiveSetupPrefix::None)
            .unwrap()
            .unwrap();
        let admitted = non_contracting_level_candidates(&request, &search, &level).unwrap();
        let contracting: Vec<_> = admitted
            .iter()
            .filter(|fold| fold.next_witness_len < request.current_witness_len)
            .cloned()
            .collect();
        dropped += admitted.len() - contracting.len();
        kept += contracting.len();
        assert_eq!(
            forms_in(&request, domain, ProjectedFormScope::Planned),
            contracting
        );
    };
    let trace = RelationSearchDomain::QuotientAndReduced;
    for current_witness_len in [100_032, 200_000, 300_000, 494_848] {
        check(level_request(&every, 1, current_witness_len, None), trace);
    }
    let packing = RelationSearchDomain::QuotientOnly;
    check(packed_request(&packed, 128, 300_000, None, 5), packing);
    let chunks = two_chunk_shape();
    check(two_chunk_request(&w2r3, &chunks), packing);
    assert!(dropped > 0 && kept > 0, "{dropped} dropped, {kept} kept");

    let reading = fold_5_request(&every_to_8, DIRECT_LEVEL_SOURCE, 8);
    let planned = planned_forms(reading);
    let contracting: Vec<_> = planned
        .iter()
        .filter(|fold| fold.next_witness_len < DIRECT_LEVEL_CELLS)
        .cloned()
        .collect();
    assert!(
        !contracting.is_empty() && contracting.len() < planned.len(),
        "{} of {} contract",
        contracting.len(),
        planned.len()
    );
    assert_eq!(
        forms_in(&reading, trace, ProjectedFormScope::Contracting),
        contracting
    );
}

/// A placed level offers no projected-L2 forms when it carries a setup
/// prefix, which the forms are built without, though the level has forms
/// without one.
#[test]
fn a_placed_level_refuses_a_setup_prefix() {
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
    let mut setup_prefixes = SetupPrefixSearchCache::default();
    let prefixed = RecursiveFoldWork::setup_prefixed(&mut setup_prefixes, 1 << 12);
    assert_eq!(
        eligibility(&request, &prefixed).err(),
        Some(ProjectedLevelRefusal::SetupPrefix)
    );
    assert!(ProjectedFormsCache::default()
        .forms(&request, &prefixed, ProjectedFormScope::Planned)
        .unwrap()
        .is_empty());
    assert!(!planned_forms(request).is_empty());
}

/// A level that packs at `s` draws its challenges at `s`, not at `d_A`
/// (`ChallengeFilter::check_config`). At `s = 128` on `d_A = 256` its forms
/// draw the production family at 128, unfiltered and certified, and key A at
/// the drawn family's `Γ`; at `s = 64`, where the production family has no
/// certificate row, they draw it unfiltered only. Each form derives its shape
/// at its predecessor's bound.
#[test]
fn packed_forms_draw_at_the_challenge_subring() {
    let Some(policy) = packed_policy::<OneHot>(ChunkedWitnessCfg::default_non_chunked()) else {
        return;
    };
    let forms_at = |s| packed_forms(packed_request(&policy, s, 300_000, None, 5));
    let filters = |forms: &[FoldCandidate], s| {
        let mut filters = Vec::new();
        for FoldCandidate { params, .. } in forms {
            let config = params.own_group().opening.fold_challenge_config;
            assert!(config.is_production_for_ring_dim(s), "{config:?}");
            let stored = params.projected_l2.as_ref().unwrap();
            if !filters.contains(&stored.challenge_filter) {
                filters.push(stored.challenge_filter);
            }
        }
        filters
    };
    let at_128 = forms_at(128);
    assert_eq!(
        filters(&at_128, 128),
        [ChallengeFilter::Unfiltered, ChallengeFilter::Certified]
    );
    for FoldCandidate { params, .. } in &at_128 {
        let a = params.inner().matrix;
        let gamma = params
            .own_group()
            .fold_challenge_family(params.fold_challenge_rule())
            .unwrap()
            .collision_operator_bound();
        let keyed = l2_inner_matrix(
            &policy,
            a.ring_dimension(),
            a.input_width(),
            gamma,
            params.projected_response_cap().unwrap().unwrap(),
            PhysicalL2NormProofShape::Direct {
                physical_response_len: a.input_width() * a.ring_dimension(),
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(a, keyed);
    }
    derive_shapes(&at_128, policy.claim_ext_degree);
    assert_eq!(filters(&forms_at(64), 64), [ChallengeFilter::Unfiltered]);
}

/// A two-chunk packed level's forms open both chunks: each bounds one
/// response square set per chunk, and keys A at its `cap_Z2`, which bounds
/// the chunks' responses together.
#[test]
fn a_two_chunk_packed_level_bounds_each_chunks_response() {
    let Some(policy) = packed_policy::<OneHotMultiChunkW2R3>(MultiChunkProfileId::W2R3.cfg())
    else {
        return;
    };
    let chunks = two_chunk_shape();
    let forms = packed_forms(two_chunk_request(&policy, &chunks));
    assert!(!forms.is_empty());
    let shapes = derive_shapes(&forms, policy.claim_ext_degree);
    for (FoldCandidate { params, .. }, shape) in forms.iter().zip(&shapes) {
        assert_eq!(params.witness_chunk.num_chunks, 2);
        let responses: Vec<_> = shape
            .projected_l2()
            .unwrap()
            .square_sets()
            .iter()
            .filter(|set| set.cells() == ProjectedCells::Response)
            .map(|set| set.span())
            .collect();
        let [first, second] = responses.as_slice() else {
            panic!("{responses:?}");
        };
        assert!(first.end <= second.start);
        // `⌈(√(2·Z_acc) + 2)²⌉ = 2·Z_acc + 4 + ⌈√(32·Z_acc)⌉` on two chunks of
        // direct responses.
        let z_acc = params
            .projected_l2
            .as_ref()
            .unwrap()
            .response_acceptance_cap;
        let cross = (32 * z_acc).isqrt();
        let cross = if cross * cross == 32 * z_acc {
            cross
        } else {
            cross + 1
        };
        let cap_z2 = params.projected_response_cap().unwrap().unwrap();
        assert_eq!(cap_z2, 2 * z_acc + 4 + cross);
        let a = params.inner().matrix;
        assert_eq!(
            Some(a),
            l2_inner_matrix(
                &policy,
                a.ring_dimension(),
                a.input_width(),
                params
                    .own_group()
                    .fold_challenge_family(params.fold_challenge_rule())
                    .unwrap()
                    .collision_operator_bound(),
                cap_z2,
                PhysicalL2NormProofShape::Direct {
                    physical_response_len: a.input_width() * a.ring_dimension(),
                },
            )
            .unwrap()
        );
    }
}

/// A compressed level compresses B's image at the rank B's Euclidean key
/// takes. Here the L∞ candidates slice B up to eight ways at rank one, and the
/// projected-L2 forms re-key B at rank two; eight slices of two rows at
/// `d_B = 64` exceed the compression ladder's input, so the form at eight
/// slices is refused and the rest are planned.
#[test]
fn a_compressed_level_refuses_a_form_whose_b_image_outgrows_the_ladder() {
    let Some(policy) = packed_policy::<OneHot>(ChunkedWitnessCfg::default_non_chunked()) else {
        return;
    };
    let request = packed_request(&policy, 128, 300_000, None, 5);
    let slicing = |folds: Vec<FoldCandidate>| {
        let mut slicing: Vec<_> = folds
            .iter()
            .map(|FoldCandidate { params, .. }| {
                (
                    params.outer_slice_count(),
                    params.outer().matrix.output_rank(),
                )
            })
            .collect();
        slicing.sort_by_key(|&(slices, rank)| (slices.get(), rank));
        slicing.dedup();
        slicing
    };
    let (one, two, four, eight) = (
        CommitmentSliceCount::ONE,
        CommitmentSliceCount::TWO,
        CommitmentSliceCount::FOUR,
        CommitmentSliceCount::EIGHT,
    );
    let linf = packed_folds(
        request,
        FoldCandidatePolicy::Frontier(SplitBoundPolicy::Enabled),
    );
    assert_eq!(slicing(linf), [(one, 1), (two, 1), (four, 1), (eight, 1)]);
    assert_eq!(
        slicing(packed_forms(request)),
        [(one, 2), (two, 2), (four, 2)]
    );
    let ladder = |slices: CommitmentSliceCount, rank| {
        CompressionChainPlan::try_for_image(
            policy.sis_modulus_profile,
            slices.logical_output_rows(rank).unwrap(),
            64,
        )
        .unwrap()
    };
    assert!(ladder(eight, 1).is_some());
    assert!(ladder(four, 2).is_some());
    assert!(ladder(eight, 2).is_none());
}

/// A level reading a projected-L2 witness keeps the forms that lengthen it:
/// before the terminal, a longer witness of a smaller bound can cost less,
/// so each such form hands its witness to the terminal alone. At fold 5 of the dense fp128 plan at `2^26`, which reads the 63,488 cells
/// of a direct level opened at radix `2^8`, the forms at `d_B = d_D = 64`
/// emit a witness at least as long; reading balanced digits of the same
/// radix, every form shortens it.
#[test]
fn a_level_reading_a_projected_witness_keeps_the_forms_that_lengthen_it() {
    let Some(policy) = every_level_policy_to_radix_8() else {
        return;
    };
    let lengths = |source| {
        planned_forms(fold_5_request(&policy, source, 4))
            .into_iter()
            .map(|fold| (fold.next_witness_len, fold.terminal_successor))
            .collect::<Vec<_>>()
    };
    let projected_source = lengths(DIRECT_LEVEL_SOURCE);
    assert!(
        projected_source
            .iter()
            .any(|&(next, _)| next >= DIRECT_LEVEL_CELLS),
        "{projected_source:?}"
    );
    assert!(
        projected_source
            .iter()
            .all(|&(next, terminal)| terminal == (next >= DIRECT_LEVEL_CELLS)),
        "{projected_source:?}"
    );
    let balanced = lengths(crate::InnerBasisSource::BalancedDigits { log_basis: 8 });
    assert!(!balanced.is_empty());
    assert!(
        balanced
            .iter()
            .all(|&(next, terminal)| next < DIRECT_LEVEL_CELLS && !terminal),
        "{balanced:?}"
    );
}
