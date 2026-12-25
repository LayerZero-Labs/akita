//! End-to-end tests for two-group openings where the first group carries a
//! live-prefix signed-block source (absent zero suffix omitted from commitment
//! and opening blocks) and the two groups have different block counts and
//! widths, opened at a shared point and its prefix.
#![cfg(not(feature = "dev-protocol"))]

use akita_challenges::FoldChallengeDistribution;
use akita_config::proof_optimized::fp64;
use akita_config::{
    policy_of, CommitmentConfig, RingDimensionSchedule, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_cpu_backend::custom_source::{SignedBlockDecoder, SignedBlockPoly};
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_error::AkitaError;
use akita_params::sis::{
    rounded_up_role_a_inf_norm, sis_table_key_for_linf_bound, small_modulus_outer_depth,
    CommittedSourceClass, CommittedSourceContract, FoldFailureTarget, HonestFoldPolicy,
    HonestFoldSizingQuery, SmallCommitPrime,
};
use akita_params::{
    lagrange_weights, BasisMode, BlockGeometry, ChunkedWitnessCfg, CommitmentSliceGeometry,
    CommittedGroupBatchProfile, CommittedGroupParams, DecompositionParams, GadgetDigits,
    GroupCommitPhaseParams, InnerCommitMatrixParams, OpeningMethod, OuterCommitMatrixParams,
    PolynomialGroupLayout, PrecommittedGroupProfiles, ScheduleLookupKey, SetupContributionMode,
    SetupMode, SisMatrixRole, SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::{PlannerPolicy, SelectiveL2ResponseModelId};
use akita_serialization::AkitaSerialize;
use akita_types::{AkitaVerifierSetup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{ExtField, One, Ring, Zero};
use std::sync::Arc;

type F = fp64::Field;
type E = fp64::ExtensionField;

const RING_DIM: usize = 512;
const SMALL_PRIME: u32 = 8_404_993;
const SMALL_PRIME_RANK: usize = 4;
const SESSION: &[u8] = b"akita/test/live-prefix-two-group";

#[derive(Clone, Copy, Debug, Default)]
struct LivePrefixBitsCfg;

impl CommitmentConfig for LivePrefixBitsCfg {
    type Field = F;
    type ExtField = E;

    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
        num_search_levels: akita_schedules::ADAPTIVE_SEARCH_LEVELS,
        suffix_dimensions: &[64],
        potential_a_dimensions: &[64, RING_DIM],
        potential_b_dimensions: &[64],
        potential_d_dimensions: &[64, 128, 256],
    };

    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: 3,
            log_commit_bound: 2,
            log_open_bound: Some(64),
        }
    }

    fn ring_challenge_config(dimension: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        fp64::Dense::ring_challenge_config(dimension)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q64Offset59
    }

    fn opening_basis_range() -> (u32, u32) {
        fp64::Dense::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        (3, 3)
    }

    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }

    fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
        SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1
    }

    fn schedule_family_name() -> &'static str {
        "test_live_prefix_two_group_bits"
    }
}

fn evaluate_bits(bits: &[i8], num_vars: usize, point: &[E]) -> E {
    let low_vars = num_vars.min(12);
    let low = lagrange_weights(&point[..low_vars]).expect("low weights");
    let high = if num_vars == low_vars {
        vec![E::one()]
    } else {
        lagrange_weights(&point[low_vars..]).expect("high weights")
    };
    let mut total = E::zero();
    for (block_idx, chunk) in bits.chunks(1usize << low_vars).enumerate() {
        let mut inner = E::zero();
        for (&cell, &w) in chunk.iter().zip(&low) {
            if cell != 0 {
                inner += w;
            }
        }
        total += high[block_idx] * inner;
    }
    total
}

fn reblock_profile(
    mut params: CommittedGroupParams,
    policy: &PlannerPolicy,
    contract: CommittedSourceContract,
    live_rings: usize,
    width: usize,
    small_modulus: Option<(SmallCommitPrime, usize)>,
) -> CommittedGroupParams {
    let chunks = params.witness_chunk.num_chunks;
    let own = params.own_group_mut();
    let degree = own.profile.inner.matrix.ring_dimension();
    let polynomials = own.profile.group.num_polynomials();
    let cube_rings = (1usize << own.profile.group.num_vars()) / degree;
    let live_blocks = live_rings.div_ceil(width);
    own.profile.blocks = BlockGeometry::new(live_rings, width, live_blocks);
    let input_width = width * own.profile.inner.digits.num_digits;
    let logical_len = cube_rings * degree * polynomials;
    let challenge_dimension = match own.opening.opening_method {
        OpeningMethod::EvaluationTrace => degree,
        OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } => challenge_subring_dimension,
    };
    let depth = contract
        .class()
        .honest_fold_policy(policy.decomposition.field_bits())
        .num_digits_fold(HonestFoldSizingQuery {
            ring_dimension: degree,
            challenge_dimension,
            num_claims: polynomials,
            num_live_ring_elements_per_claim: live_rings,
            num_live_blocks: live_blocks,
            num_positions_per_block: width,
            num_chunks: chunks,
            num_inner_digit_planes: own.profile.inner.digits.num_digits,
            num_fold_coeffs: input_width * degree * chunks,
            witness_norms: contract
                .source_norms(
                    own.profile.inner.digits.log_basis,
                    own.profile.inner.digits.num_digits,
                    degree,
                    logical_len,
                )
                .expect("source norms")
                .fold_witness,
            log_basis_response: own.opening.log_basis_open,
            challenge_config: &own.opening.fold_challenge_config,
            failure_target: FoldFailureTarget::PerAttempt,
        })
        .expect("fold depth");
    own.opening.num_digits_fold = depth;
    let bound = rounded_up_role_a_inf_norm(
        policy.sis_security_policy,
        policy.sis_table_digest,
        policy.sis_modulus_profile,
        degree,
        own.opening.log_basis_open,
        &own.opening.fold_challenge_config,
        depth,
        chunks,
    )
    .expect("audited A bound");
    let key = sis_table_key_for_linf_bound(
        policy.sis_security_policy,
        policy.sis_table_digest,
        policy.sis_modulus_profile,
        SisMatrixRole::Inner,
        degree as u32,
        bound,
    )
    .expect("SIS table key");
    match small_modulus {
        None => {
            own.profile.inner.matrix =
                InnerCommitMatrixParams::try_new_with_min_rank(key, input_width)
                    .expect("field inner matrix");
        }
        Some((prime, rank)) => {
            own.profile.inner.matrix =
                InnerCommitMatrixParams::try_new_small_modulus(key, input_width, prime, rank)
                    .expect("small-modulus inner matrix");
            let log_basis_outer = own.profile.outer.digits.log_basis;
            own.profile.outer.digits = GadgetDigits::new(
                log_basis_outer,
                small_modulus_outer_depth(prime, log_basis_outer),
            );
        }
    }
    let slices = CommitmentSliceGeometry::try_new(
        own.profile.outer_slice_count,
        live_blocks,
        polynomials,
        own.profile.inner.matrix.output_rank(),
        own.profile.outer.digits.num_digits,
        degree,
        own.profile.outer.matrix.ring_dimension(),
    )
    .expect("slice geometry");
    own.profile.outer.matrix = OuterCommitMatrixParams::try_new_with_min_rank(
        own.profile.outer.matrix.sis_table_key().unwrap(),
        slices.physical_input_width(),
    )
    .expect("outer matrix");
    params
}

fn synthetic_bits(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            i8::from(((state >> 33) & 1) == 1)
        })
        .collect()
}

fn synthetic_point(num_vars: usize, seed: u64) -> Vec<E> {
    let mut state = seed;
    (0..num_vars)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let c0 = F::from_u64(state | 1);
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let c1 = F::from_u64(state | 1);
            E::from_base_slice(&[c0, c1])
        })
        .collect()
}

fn run_two_group_live_prefix_suite(
    g_vars: usize,
    g_width: usize,
    g_live_blocks: usize,
    v_vars: usize,
    v_width: usize,
    g_small_modulus: Option<(SmallCommitPrime, usize)>,
) {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<LivePrefixBitsCfg>(chunking);
    let contract = LivePrefixBitsCfg::committed_source_contract().expect("contract");
    let hook = LivePrefixBitsCfg::ring_challenge_config;

    let g_seed = akita_planner::find_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::new(g_vars, 1)),
        contract,
        &[],
        &policy,
        hook,
    )
    .expect("G seed schedule");
    let g_live_rings = g_live_blocks * g_width;
    let g_live_len = g_live_rings * RING_DIM;
    assert_eq!(g_seed.schedule.root.params.d_a(), RING_DIM);
    let g_forced = reblock_profile(
        g_seed.schedule.root.params.clone(),
        &policy,
        contract,
        g_live_rings,
        g_width,
        g_small_modulus,
    );
    let g_profile = g_forced.own_group().profile;
    assert_eq!(g_profile.blocks.live_blocks, g_live_blocks);
    assert_eq!(g_profile.blocks.positions_per_block, g_width);
    assert_eq!(g_profile.blocks.live_ring_elements_per_claim, g_live_rings);

    let v_seed = akita_planner::find_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::new(v_vars, 1)),
        contract,
        &[],
        &policy,
        hook,
    )
    .expect("V seed schedule");
    let v_live_rings = (1usize << v_vars) / RING_DIM;
    let v_forced = reblock_profile(
        v_seed.schedule.root.params.clone(),
        &policy,
        contract,
        v_live_rings,
        v_width,
        None,
    );

    let key = ScheduleLookupKey {
        root_accumulated_setup_prefix_len: 0,
        final_group: PolynomialGroupLayout::new(v_vars, 1),
        precommitteds: vec![g_profile],
    };
    let planned = akita_planner::find_schedule_with_root_setup_mode(
        &key,
        contract,
        &[contract],
        &policy,
        hook,
        SetupContributionMode::Direct,
        Some(&v_forced),
    )
    .expect("two-group live-prefix schedule");
    let schedule = planned.schedule;
    let final_profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)
            .expect("final profile");
    assert_ne!(
        g_profile.blocks.live_blocks, final_profile.blocks.live_blocks,
        "test requires distinct block counts in the two groups"
    );

    let batch = CommittedGroupBatchProfile {
        precommitteds: vec![g_profile],
        final_group: final_profile,
    };
    let layout = batch.opening_layout().expect("opening layout");
    let validated = ValidatedScheduleCatalog::try_new(
        LivePrefixBitsCfg::schedule_family_name(),
        [(batch, schedule.clone())],
        &policy,
        hook,
    )
    .expect("validated catalog");
    let catalog = TrustedScheduleCatalog::<LivePrefixBitsCfg>::new(validated, chunking)
        .expect("trusted catalog");
    let scheme = AkitaCommitmentScheme::new(catalog);

    let matrix_keys = AkitaCommitmentScheme::<LivePrefixBitsCfg>::root_small_modulus_matrix_keys(
        &schedule, &layout,
    )
    .expect("small modulus keys");
    let mut setup = scheme
        .setup_prover(g_vars.max(v_vars), 2)
        .expect("prover setup");
    scheme
        .attach_small_modulus_matrices(&mut setup, &matrix_keys)
        .expect("attach small-modulus matrices");
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).expect("backend");

    // 1. Honest live-prefix table and zero-extended equivalent.
    let g_live_bits = synthetic_bits(g_live_len, 0x1111_2222);
    let mut g_zero_padded = vec![0i8; 1usize << g_vars];
    g_zero_padded[..g_live_len].copy_from_slice(&g_live_bits);
    let v_bits = synthetic_bits(1usize << v_vars, 0x3333_4444);

    // Opening at ONE point r* (G at r*, V at the prefix r*[..v_vars]).
    let point = synthetic_point(g_vars, 0x5555_6666);
    let v_point = point[..v_vars].to_vec();
    let g_claim = evaluate_bits(&g_live_bits, g_vars, &point);
    let v_claim = evaluate_bits(&v_bits, v_vars, &v_point);

    struct VecDecoder(Vec<i8>);
    impl SignedBlockDecoder for VecDecoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            out.copy_from_slice(&self.0[start..start + out.len()]);
        }
    }

    let g_poly = SignedBlockPoly::i8_live_prefix(g_live_bits.clone(), g_live_len, g_vars)
        .expect("live-prefix G");
    let g_poly_decoded = SignedBlockPoly::decoded_i8_live_prefix(
        Arc::new(VecDecoder(g_live_bits.clone())),
        g_live_len,
        g_live_len,
        g_vars,
    )
    .expect("decoded live-prefix G");
    let v_poly = SignedBlockPoly::i8(v_bits, v_vars).expect("full-cube V");

    let g_src = backend.import_source(vec![g_poly]).expect("import G");
    let g_src_decoded = backend
        .import_source(vec![g_poly_decoded])
        .expect("import decoded G");
    let v_src = backend.import_source(vec![v_poly]).expect("import V");

    let g_out = backend
        .commit(
            scheme.schedules(),
            &g_src,
            GroupContext::explicit(&g_profile),
        )
        .expect("commit live-prefix G");
    let g_out_decoded = backend
        .commit(
            scheme.schedules(),
            &g_src_decoded,
            GroupContext::explicit(&g_profile),
        )
        .expect("commit decoded live-prefix G");
    assert_eq!(
        g_out.committed_group, g_out_decoded.committed_group,
        "decoded_i8_live_prefix must produce the exact same commitment as i8_live_prefix"
    );
    if g_small_modulus.is_none() {
        let g_i16_bits: Vec<i16> = g_live_bits.iter().map(|&b| i16::from(b)).collect();
        let g_poly_i16 = SignedBlockPoly::i16_live_prefix(g_i16_bits, g_live_len, g_vars)
            .expect("i16 live-prefix G");
        let g_src_i16 = backend
            .import_source(vec![g_poly_i16])
            .expect("import i16 G");
        let g_out_i16 = backend
            .commit(
                scheme.schedules(),
                &g_src_i16,
                GroupContext::explicit(&g_profile),
            )
            .expect("commit i16 live-prefix G");
        assert_eq!(
            g_out.committed_group, g_out_i16.committed_group,
            "i16_live_prefix must produce the exact same commitment as i8_live_prefix"
        );
    }

    let precommitted =
        PrecommittedGroupProfiles::from_profiles(vec![*g_out.committed_group.profile()])
            .expect("precommitted");
    let v_out = backend
        .commit(
            scheme.schedules(),
            &v_src,
            GroupContext::scheduler_with_precommitted_groups(&precommitted),
        )
        .expect("commit V");

    let claims = OpeningClaims::from_groups(vec![
        PolynomialGroupClaims::new(point.clone(), vec![g_claim], g_out.committed_group.clone())
            .expect("G claim"),
        PolynomialGroupClaims::new(
            v_point.clone(),
            vec![v_claim],
            v_out.committed_group.clone(),
        )
        .expect("V claim"),
    ])
    .expect("opening claims");
    let opening = SelectedProverOpeningData::from_committed_claims::<LivePrefixBitsCfg>(
        claims,
        vec![g_out.private_handle, v_out.private_handle],
        scheme.schedules(),
    )
    .expect("selected opening");
    let selection = opening.selection();
    let proof = scheme
        .batched_prove(&setup, opening, &backend, SESSION, BasisMode::Lagrange)
        .expect("batched prove");

    let row = scheme
        .schedules()
        .resolve_selection(selection)
        .expect("resolve row");
    let narrowed = scheme
        .setup_verifier_for_schedule(&setup, row.schedule(), &layout)
        .expect("verifier setup");
    // Admission looks at the separately keyed matrices too: a setup that
    // holds none admits the row only when the row has no small-modulus group.
    let admits = |setup: &AkitaVerifierSetup<F>| {
        TrustedScheduleCatalog::<LivePrefixBitsCfg>::verifier_admits(
            setup.expanded(),
            row,
            SetupMode::Check,
        )
        .expect("admission")
    };
    let without_matrices = scheme
        .setup_verifier_small_modulus_matrices(narrowed.clone(), &[])
        .expect("verifier setup without small-modulus matrices");
    assert_eq!(admits(&without_matrices), matrix_keys.is_empty());
    let verifier_setup = scheme
        .setup_verifier_small_modulus_matrices(narrowed, &matrix_keys)
        .expect("verifier small-modulus matrices");
    assert!(admits(&verifier_setup));
    let verifier = scheme.verifier(verifier_setup).expect("verifier");

    let verify_claims = |claimed_g: E, claimed_v: E, bytes: &[u8]| {
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(point.clone(), vec![claimed_g], &g_out.committed_group)
                .expect("G verify claim"),
            PolynomialGroupClaims::new(v_point.clone(), vec![claimed_v], &v_out.committed_group)
                .expect("V verify claim"),
        ])
        .expect("verify claims");
        let stmt = GroupBatchStatement::new(selection, claims).expect("statement");
        verifier.batched_verify(
            bytes,
            SESSION,
            stmt,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )
    };

    // (a) Honest opening verifies.
    verify_claims(g_claim, v_claim, &proof).expect("honest live-prefix proof must verify");

    // (b) Wrong evaluations are refused with AkitaError::InvalidProof (both groups).
    assert_eq!(
        verify_claims(g_claim + E::one(), v_claim, &proof),
        Err(AkitaError::InvalidProof),
        "wrong G evaluation must be refused with InvalidProof"
    );
    assert_eq!(
        verify_claims(g_claim, v_claim + E::one(), &proof),
        Err(AkitaError::InvalidProof),
        "wrong V evaluation must be refused with InvalidProof"
    );

    // (b2) Proof tamper (1-bit flip and truncation) is refused with AkitaError::InvalidProof.
    let mut tampered = proof.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    assert_eq!(
        verify_claims(g_claim, v_claim, &tampered),
        Err(AkitaError::InvalidProof),
        "1-bit flipped proof must be refused with InvalidProof"
    );
    let truncated = &proof[..proof.len() - 1];
    assert_eq!(
        verify_claims(g_claim, v_claim, truncated),
        Err(AkitaError::InvalidProof),
        "truncated proof must be refused with InvalidProof"
    );

    // (c) Nonzero cell in a slice declared absent is refused:
    //     1) at live-prefix source construction (matching exact error kind/message),
    //     2) at commit time if packaged as a full-domain source against g_profile,
    //     3) by the verifier if a prover omits the suffix at commit time and claims
    //        the full polynomial's evaluation.
    let mut g_with_absent_nonzero = g_zero_padded;
    g_with_absent_nonzero[g_live_len] = 1;
    let err = SignedBlockPoly::i8_live_prefix(g_with_absent_nonzero.clone(), g_live_len, g_vars)
        .err()
        .expect("nonzero cell in absent slice must be refused by SignedBlockPoly::i8_live_prefix");
    assert!(
        matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("nonzero coefficient")),
        "unexpected error for nonzero absent tail: {err:?}"
    );
    let absent_nonzero_full = backend
        .import_source(vec![SignedBlockPoly::i8(
            g_with_absent_nonzero.clone(),
            g_vars,
        )
        .expect("full source")])
        .expect("import full source with nonzero tail");
    let err = backend
        .commit(
            scheme.schedules(),
            &absent_nonzero_full,
            GroupContext::explicit(&g_profile),
        )
        .expect_err("full source carrying nonzero absent suffix must be refused under g_profile");
    assert!(
        matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("live_ring_elements_per_claim")),
        "unexpected commit error for full source with nonzero absent tail: {err:?}"
    );
    let absent_nonzero_claim = evaluate_bits(&g_with_absent_nonzero, g_vars, &point);
    assert_ne!(absent_nonzero_claim, g_claim);
    assert_eq!(
        verify_claims(absent_nonzero_claim, v_claim, &proof),
        Err(AkitaError::InvalidProof),
        "evaluation reflecting a nonzero cell in an absent slice must be refused with InvalidProof"
    );

    // (d) Wrong block maps are refused at commit time with matched error kinds:
    //     (i) full-cube source against live-prefix profile;
    let full_cube_source = backend
        .import_source(vec![
            SignedBlockPoly::i8(g_live_bits.clone(), g_vars).expect("full-cube G")
        ])
        .expect("import full-cube G");
    let err = backend
        .commit(
            scheme.schedules(),
            &full_cube_source,
            GroupContext::explicit(&g_profile),
        )
        .expect_err("full-cube source under live-prefix profile must be refused");
    assert!(
        matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("live_ring_elements_per_claim")),
        "unexpected error for full-cube source under live-prefix profile: {err:?}"
    );

    //     (ii) live-prefix source against full-cube profile;
    let full_cube_rings = (1usize << g_vars) / RING_DIM;
    let full_cube_profile = reblock_profile(
        g_seed.schedule.root.params.clone(),
        &policy,
        contract,
        full_cube_rings,
        g_width,
        g_small_modulus,
    )
    .own_group()
    .profile;
    let err = backend
        .commit(
            scheme.schedules(),
            &g_src,
            GroupContext::explicit(&full_cube_profile),
        )
        .expect_err("live-prefix source under full-cube profile must be refused");
    assert!(
        matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("live_ring_elements_per_claim")),
        "unexpected error for live-prefix source under full-cube profile: {err:?}"
    );

    //     (iii) Control that FAILS without the new live_ring_elements_per_claim check:
    //     same live_blocks as g_profile (so the old block-count check would pass),
    //     but live_ring_elements_per_claim differs by 1 ring.
    let wrong_live_rings_profile = reblock_profile(
        g_seed.schedule.root.params,
        &policy,
        contract,
        g_live_rings - 1,
        g_width,
        g_small_modulus,
    )
    .own_group()
    .profile;
    assert_eq!(wrong_live_rings_profile.blocks.live_blocks, g_live_blocks);
    let err = backend
        .commit(
            scheme.schedules(),
            &g_src,
            GroupContext::explicit(&wrong_live_rings_profile),
        )
        .expect_err("source whose live ring count differs from profile must be refused");
    assert!(
        matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("live_ring_elements_per_claim")),
        "unexpected error for equal-live-blocks ring-count mismatch: {err:?}"
    );

    //     (iv) Control that FAILS without the new whole-block check for partial dense sources:
    //     ragged last block whose live_rings AND live_blocks both match wrong_live_rings_profile.
    let ragged_live_len = (g_live_rings - 1) * RING_DIM;
    let ragged_src = backend
        .import_source(vec![SignedBlockPoly::i8_live_prefix(
            g_live_bits[..ragged_live_len].to_vec(),
            ragged_live_len,
            g_vars,
        )
        .expect("construct ragged source")])
        .expect("import ragged source");
    let err = backend
        .commit(
            scheme.schedules(),
            &ragged_src,
            GroupContext::explicit(&wrong_live_rings_profile),
        )
        .expect_err(
            "ragged last block must be refused because verifier does not mask partial blocks",
        );
    assert!(
        matches!(err, AkitaError::InvalidInput(ref msg) if msg.contains("whole block boundary")),
        "unexpected error for ragged last block: {err:?}"
    );

    // Verify commitment serialization round-trips without error.
    let mut commitment_bytes = Vec::new();
    g_out
        .committed_group
        .serialize_compressed(&mut commitment_bytes)
        .expect("serialize G commitment");
    assert!(!commitment_bytes.is_empty());
}

#[test]
fn live_prefix_two_group_field_opening_verifies_and_refuses_false_inputs() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            // Precommitted group: 18 variables at ring dimension 512, a live
            // prefix of 14 blocks in a table of 16 blocks of width 32.
            // Final group: 16 variables at ring dimension 512, 8 blocks of
            // width 16.
            run_two_group_live_prefix_suite(18, 32, 14, 16, 16, None);
        })
        .expect("spawn test thread")
        .join()
        .expect("test thread panicked");
}

#[test]
fn live_prefix_two_group_small_modulus_opening_verifies_and_refuses_false_inputs() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let prime = SmallCommitPrime::try_new(SMALL_PRIME).expect("small prime");
            // Precommitted group: 25 variables at ring dimension 512 in an
            // admitted small-modulus cell (width 4,096, rank 4), a live prefix
            // of 14 blocks in a table of 16.
            // Final group: 19 variables at ring dimension 512 over the field,
            // 16 blocks of width 64.
            run_two_group_live_prefix_suite(25, 4_096, 14, 19, 64, Some((prime, SMALL_PRIME_RANK)));
        })
        .expect("spawn test thread")
        .join()
        .expect("test thread panicked");
}
