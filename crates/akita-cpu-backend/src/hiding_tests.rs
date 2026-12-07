//! Integration tests for hiding randomness: constant-time digit matvec
//! parity, B hiding commitments and `recommit_hiding`, and clear commitment
//! determinism without drawing coins.

use super::{seeded_coins_for_test, HidingCoins, HidingRandomness};
use crate::commitment::{
    CommitmentExecutionPlan, CommitmentExecutor, CommitmentSource, GroupContext,
    PortableStatePolicy,
};
use crate::opaque::{ComputeBackendSetup, CpuBackend, DigitRowsComputeBackend};
use crate::{AkitaProverSetup, DensePoly};
use akita_config::proof_optimized::fp64;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::{
    GroupCommitPhaseParams, OpeningClaimsLayout, OuterCommitMatrixParams, ScheduleLookupKey,
    SetupMatrixCapacity,
};
use akita_types::RingVec;
use jolt_field::{
    CanonicalEncoding, Field, Prime128Offset275, Prime32Offset99, Prime64Offset59, Ring, Zero,
};

type Cfg = fp64::Dense;
type F = <Cfg as CommitmentConfig>::Field;
type E = <Cfg as CommitmentConfig>::ExtField;

fn check_ct_digit_rows_parity<
    TF: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    const D: usize,
>(
    log_basis: u32,
) {
    let num_rows = 3;
    let num_cols = 5;
    let setup = AkitaProverSetup::<TF>::generate_with_capacity(
        8,
        1,
        SetupMatrixCapacity {
            num_field_elements: num_rows * num_cols * D,
        },
    )
    .unwrap();
    let backend = CpuBackend::<TF, TF>::for_arithmetic_tests();
    let prepared = backend.prepare_setup(&setup).unwrap();

    let coins = HidingCoins::from_owned(seeded_coins_for_test([0x5A; 32]));
    let sampled = coins.sample(num_cols * D, log_basis).unwrap();
    let mut mixed_block = vec![[0i8; D]; num_cols];
    for (col, chunk) in sampled.chunks_exact(D).enumerate() {
        mixed_block[col].copy_from_slice(chunk);
    }
    // Include an explicit all-zero plane and an extreme-digit plane to test
    // zero-plane skip vs constant-time and boundary centering.
    let zero_block = vec![[0i8; D]; num_cols];
    let min_neg = (-(1i16 << (log_basis - 1))) as i8;
    let max_pos = ((1i16 << (log_basis - 1)) - 1) as i8;
    let mut extreme_block = vec![[0i8; D]; num_cols];
    for (col, ring) in extreme_block.iter_mut().enumerate() {
        for (coeff_idx, dst) in ring.iter_mut().enumerate() {
            *dst = match (col + coeff_idx) % 3 {
                0 => min_neg,
                1 => max_pos,
                _ => 0,
            };
        }
    }

    let blocks: [&[[i8; D]]; 3] = [&zero_block, &extreme_block, &mixed_block];
    let clear = backend
        .digit_rows::<D>(&prepared, num_rows, &blocks, log_basis)
        .unwrap();
    let secret = backend
        .digit_rows_secret::<D>(&prepared, num_rows, &blocks, log_basis)
        .unwrap();
    assert_eq!(clear, secret);
}

#[test]
fn constant_time_digit_rows_matches_clear_across_crt_profiles() {
    check_ct_digit_rows_parity::<Prime32Offset99, 64>(3);
    check_ct_digit_rows_parity::<Prime64Offset59, 64>(3);
    check_ct_digit_rows_parity::<Prime64Offset59, 64>(8);
    check_ct_digit_rows_parity::<Prime128Offset275, 64>(3);
    check_ct_digit_rows_parity::<Prime128Offset275, 64>(8);
}

fn hiding_profile_from(
    clear: GroupCommitPhaseParams,
    randomness_columns: usize,
) -> GroupCommitPhaseParams {
    let mut profile = clear;
    profile.randomness_columns = randomness_columns;
    let outer = clear.outer.matrix;
    profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width() + randomness_columns,
        outer.coeff_linf_bound(),
        outer.ring_dimension(),
    );
    profile
}

#[test]
fn hiding_b_commitment_randomizes_recommits_and_rejects_misuse() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            const NUM_VARS: usize = 14;
            const B_RANDOMNESS: usize = 2;

            let schedules = akita_config::test_support::workspace_schedule_catalog::<Cfg>(
                akita_params::ChunkedWitnessCfg::default_non_chunked(),
            )
            .unwrap();
            let layout = OpeningClaimsLayout::new(NUM_VARS, 1).unwrap();
            let key = ScheduleLookupKey::single(layout.root_final_group_layout().unwrap());
            let clear_profile = schedules.resolve_key(&key).unwrap().profiles().final_group;
            let hiding_profile = hiding_profile_from(clear_profile, B_RANDOMNESS);

            let base_capacity =
                akita_config::SetupRequirements::from_catalog::<Cfg>(&schedules, NUM_VARS, 1)
                    .unwrap()
                    .matrix_capacity();
            let hiding_plan = CommitmentExecutionPlan::for_root(&hiding_profile).unwrap();
            let capacity = SetupMatrixCapacity {
                num_field_elements: base_capacity
                    .num_field_elements
                    .max(hiding_plan.max_setup_field_elements().unwrap()),
            };
            let setup =
                AkitaProverSetup::<F>::generate_with_capacity(NUM_VARS, 1, capacity).unwrap();

            let evals_a: Vec<F> = (0..1usize << NUM_VARS)
                .map(|index| F::from_u64((index as u64 % 7) + 1))
                .collect();
            let evals_b: Vec<F> = (0..1usize << NUM_VARS)
                .map(|index| F::from_u64((index as u64 % 7) + 2))
                .collect();

            // Two OS-seeded hiding commitments of the same witness differ.
            let os_backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
            let source_os = os_backend
                .import_source(vec![
                    DensePoly::from_field_evals(NUM_VARS, &evals_a).unwrap()
                ])
                .unwrap();
            let os_first = os_backend
                .commit(
                    &schedules,
                    &source_os,
                    GroupContext::explicit(&hiding_profile),
                )
                .unwrap();
            let os_second = os_backend
                .commit(
                    &schedules,
                    &source_os,
                    GroupContext::explicit(&hiding_profile),
                )
                .unwrap();
            assert_ne!(
                os_first.committed_group.commitment().rows().coeffs(),
                os_second.committed_group.commitment().rows().coeffs(),
            );

            // Same seeded SHAKE128 coins reproduce the exact hiding commitment;
            // different seeds produce different commitments.
            let seeded_a1 = CpuBackend::<F, E>::new(setup.expanded.clone())
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test([1; 32]));
            let seeded_a2 = CpuBackend::<F, E>::new(setup.expanded.clone())
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test([1; 32]));
            let seeded_b = CpuBackend::<F, E>::new(setup.expanded.clone())
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test([2; 32]));
            let src_a1 = seeded_a1
                .import_source(vec![
                    DensePoly::from_field_evals(NUM_VARS, &evals_a).unwrap()
                ])
                .unwrap();
            let src_a2 = seeded_a2
                .import_source(vec![
                    DensePoly::from_field_evals(NUM_VARS, &evals_a).unwrap()
                ])
                .unwrap();
            let src_b = seeded_b
                .import_source(vec![
                    DensePoly::from_field_evals(NUM_VARS, &evals_a).unwrap()
                ])
                .unwrap();
            let out_a1 = seeded_a1
                .commit(&schedules, &src_a1, GroupContext::explicit(&hiding_profile))
                .unwrap();
            let out_a2 = seeded_a2
                .commit(&schedules, &src_a2, GroupContext::explicit(&hiding_profile))
                .unwrap();
            let out_b = seeded_b
                .commit(&schedules, &src_b, GroupContext::explicit(&hiding_profile))
                .unwrap();
            assert_eq!(out_a1.committed_group, out_a2.committed_group);
            assert_ne!(
                out_a1.committed_group.commitment().rows().coeffs(),
                out_b.committed_group.commitment().rows().coeffs(),
            );

            // Export, wire-roundtrip, and replay via `recommit_hiding` on a fresh backend.
            let exported = out_a1.private_handle.hiding_randomness().unwrap();
            let wire = exported.to_bytes();
            let decoded = HidingRandomness::from_bytes(&wire).unwrap();

            let verifier_backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
            let src_same = verifier_backend
                .import_source(vec![
                    DensePoly::from_field_evals(NUM_VARS, &evals_a).unwrap()
                ])
                .unwrap();
            let src_other = verifier_backend
                .import_source(vec![
                    DensePoly::from_field_evals(NUM_VARS, &evals_b).unwrap()
                ])
                .unwrap();
            let replayed = verifier_backend
                .recommit_hiding(
                    &schedules,
                    &src_same,
                    GroupContext::explicit(&hiding_profile),
                    &decoded,
                    out_a1.committed_group.commitment(),
                )
                .unwrap();
            assert_eq!(replayed.committed_group, out_a1.committed_group);
            assert_eq!(
                replayed
                    .private_handle
                    .hiding_randomness()
                    .unwrap()
                    .to_bytes(),
                wire,
            );

            // Reusing randomness on a DIFFERENT witness must be rejected!
            let wrong_witness = verifier_backend.recommit_hiding(
                &schedules,
                &src_other,
                GroupContext::explicit(&hiding_profile),
                &decoded,
                out_a1.committed_group.commitment(),
            );
            assert!(matches!(wrong_witness, Err(AkitaError::InvalidInput(_))));

            // Replaying against a mismatched expected commitment must be rejected!
            let wrong_expected = verifier_backend.recommit_hiding(
                &schedules,
                &src_same,
                GroupContext::explicit(&hiding_profile),
                &decoded,
                out_b.committed_group.commitment(),
            );
            assert!(matches!(wrong_expected, Err(AkitaError::InvalidInput(_))));

            // Replaying randomness against a clear profile must fail ensure_replayed.
            let clear_replay = verifier_backend.recommit_hiding(
                &schedules,
                &src_same,
                GroupContext::explicit(&clear_profile),
                &decoded,
                out_a1.committed_group.commitment(),
            );
            assert!(matches!(clear_replay, Err(AkitaError::InvalidInput(_))));

            // Foreign import and external outer-image compression reject hiding commitments.
            assert!(matches!(
                verifier_backend.import_commitment(&out_a1.private_handle),
                Err(AkitaError::UnsupportedSchedule(_))
            ));
            let dummy_outer = RingVec::from_coeffs_with_ring_dim(
                vec![F::zero(); hiding_plan.compression().unwrap().source_coefficients()],
                hiding_profile.outer.matrix.ring_dimension(),
            )
            .unwrap();
            assert!(matches!(
                verifier_backend.compress_root_outer_image(hiding_profile, dummy_outer),
                Err(AkitaError::UnsupportedSchedule(_))
            ));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn clear_commitment_stays_deterministic_and_draws_no_coins() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            const NUM_VARS: usize = 14;
            let schedules = akita_config::test_support::workspace_schedule_catalog::<Cfg>(
                akita_params::ChunkedWitnessCfg::default_non_chunked(),
            )
            .unwrap();
            let layout = OpeningClaimsLayout::new(NUM_VARS, 1).unwrap();
            let key = ScheduleLookupKey::single(layout.root_final_group_layout().unwrap());
            let clear_profile = schedules.resolve_key(&key).unwrap().profiles().final_group;
            let capacity =
                akita_config::SetupRequirements::from_catalog::<Cfg>(&schedules, NUM_VARS, 1)
                    .unwrap()
                    .matrix_capacity();
            let setup =
                AkitaProverSetup::<F>::generate_with_capacity(NUM_VARS, 1, capacity).unwrap();
            let evals: Vec<F> = (0..1usize << NUM_VARS)
                .map(|index| F::from_u64((index as u64 % 11) + 1))
                .collect();

            let seed = [0x33; 32];
            let seeded_backend = CpuBackend::<F, E>::new(setup.expanded.clone())
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test(seed));
            let os_backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();

            let src_seeded = seeded_backend
                .import_source(vec![DensePoly::from_field_evals(NUM_VARS, &evals).unwrap()])
                .unwrap();
            let src_os = os_backend
                .import_source(vec![DensePoly::from_field_evals(NUM_VARS, &evals).unwrap()])
                .unwrap();
            let out_seeded = seeded_backend
                .commit(
                    &schedules,
                    &src_seeded,
                    GroupContext::explicit(&clear_profile),
                )
                .unwrap();
            let out_os = os_backend
                .commit(&schedules, &src_os, GroupContext::explicit(&clear_profile))
                .unwrap();

            // Exact deterministic commitment, no hiding randomness exported.
            assert_eq!(out_seeded.committed_group, out_os.committed_group);
            assert!(matches!(
                out_seeded.private_handle.hiding_randomness(),
                Err(AkitaError::InvalidInput(_))
            ));

            // Clear commitment did NOT draw any coins from the backend's coin stream.
            let untouched = HidingCoins::from_owned(seeded_coins_for_test(seed));
            assert_eq!(
                seeded_backend.hiding_coins.sample(64, 3).unwrap(),
                untouched.sample(64, 3).unwrap(),
            );

            // A sourceless executor succeeds on a clear plan and rejects a hiding plan.
            let prepared = os_backend.prepared().unwrap();
            let sourceless_executor = CommitmentExecutor::cpu(
                &os_backend,
                prepared,
                setup.expanded.as_ref(),
                Vec::new(),
                PortableStatePolicy,
            )
            .unwrap()
            .with_hiding_coins(std::sync::Arc::new(HidingCoins::sourceless()));
            let poly = DensePoly::from_field_evals(NUM_VARS, &evals).unwrap();
            let sources: [&dyn CommitmentSource<F>; 1] = [&poly];
            let (clear_group, _) = sourceless_executor
                .execute_full_via_outer_image(&os_backend, clear_profile, None, &sources, None)
                .unwrap();
            assert_eq!(clear_group, out_os.committed_group);

            let hiding_profile = hiding_profile_from(clear_profile, 2);
            let err = sourceless_executor.execute_full_via_outer_image(
                &os_backend,
                hiding_profile,
                Some(akita_params::whiteout::MASKED_LOG_BASIS),
                &sources,
                None,
            );
            assert!(matches!(err, Err(AkitaError::UnsupportedSchedule(_))));
        })
        .unwrap()
        .join()
        .unwrap();
}
