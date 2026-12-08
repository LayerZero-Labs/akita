//! Integration tests for hiding randomness: constant-time digit matvec
//! parity, B hiding commitments and `recommit_hiding`, and clear commitment
//! determinism without drawing coins.

use super::{seeded_coins_for_test, HidingCoins, HidingRandomness};
use crate::commitment::{
    CommitmentExecutionPlan, CommitmentExecutor, CommitmentSource, GroupContext,
    PortableStatePolicy,
};
use crate::kernels::linear::SecretDigitSpanSpec;
use crate::opaque::{
    ComputeBackendSetup, CpuBackend, DigitRowsComputeBackend, RingSwitchRelationKernel,
    RingSwitchRelationPlan, RingSwitchRelationView,
};
use crate::{AkitaProverSetup, DensePoly};
use akita_algebra::CyclotomicRing;
use akita_config::proof_optimized::fp64;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::{
    whiteout::{
        hiding_randomness_columns, DigitAlphabet, HiddenImage, HiddenRows, MASKED_LOG_BASIS,
    },
    GadgetDigits, GroupCommitPhaseParams, OpeningClaimsLayout, OuterCommitMatrixParams,
    ScheduleLookupKey, SetupMatrixCapacity, SisMatrixRole,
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
        .digit_rows_secret::<D>(
            &prepared,
            num_rows,
            &blocks,
            SecretDigitSpanSpec::uniform(log_basis),
        )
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

/// Build a Whiteout-admissible explicit hiding profile from `clear`, sized for
/// `MASKED_LOG_BASIS` with a certified B bound covering that opening alphabet.
fn sized_hiding_profile_from(clear: GroupCommitPhaseParams) -> GroupCommitPhaseParams {
    let outer = clear.outer.matrix;
    let required_columns = hiding_randomness_columns(
        HiddenImage {
            rows: outer.output_rank(),
            ring_dim: outer.ring_dimension(),
            modulus: outer.sis_modulus_profile(),
            hidden: HiddenRows::None,
        },
        DigitAlphabet {
            log_basis: MASKED_LOG_BASIS,
        },
    )
    .unwrap();
    let required_bound = akita_params::sis::rounded_up_collision_inf_norm(
        outer.security_policy(),
        outer.sis_modulus_profile(),
        SisMatrixRole::Outer,
        outer.ring_dimension(),
        MASKED_LOG_BASIS,
    )
    .unwrap()
    .max(outer.coeff_linf_bound());
    let mut profile = clear;
    profile.randomness_columns = required_columns;
    profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        outer.input_width() + required_columns,
        required_bound,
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

            let schedules = akita_config::test_support::workspace_schedule_catalog::<Cfg>(
                akita_params::ChunkedWitnessCfg::default_non_chunked(),
            )
            .unwrap();
            let layout = OpeningClaimsLayout::new(NUM_VARS, 1).unwrap();
            let key = ScheduleLookupKey::single(layout.root_final_group_layout().unwrap());
            let clear_profile = schedules.resolve_key(&key).unwrap().profiles().final_group;
            let hiding_profile = sized_hiding_profile_from(clear_profile);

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

#[test]
fn explicit_hiding_profile_rejects_undersized_columns_and_under_certified_bound() {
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
            let sized = sized_hiding_profile_from(clear_profile);
            let required_columns = sized.randomness_columns;
            assert!(required_columns > 2);

            let undersized_two = hiding_profile_from(clear_profile, 2);
            let undersized_minus_one = hiding_profile_from(clear_profile, required_columns - 1);
            let oversized_plus_one = hiding_profile_from(clear_profile, required_columns + 1);

            let max_needed = [
                CommitmentExecutionPlan::for_root(&sized)
                    .unwrap()
                    .max_setup_field_elements()
                    .unwrap(),
                CommitmentExecutionPlan::for_root(&oversized_plus_one)
                    .unwrap()
                    .max_setup_field_elements()
                    .unwrap(),
            ]
            .into_iter()
            .max()
            .unwrap();
            let base_capacity =
                akita_config::SetupRequirements::from_catalog::<Cfg>(&schedules, NUM_VARS, 1)
                    .unwrap()
                    .matrix_capacity();
            let setup = AkitaProverSetup::<F>::generate_with_capacity(
                NUM_VARS,
                1,
                SetupMatrixCapacity {
                    num_field_elements: base_capacity.num_field_elements.max(max_needed),
                },
            )
            .unwrap();
            let backend = CpuBackend::<F, E>::new(setup.expanded.clone())
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test([0x77; 32]));
            let evals: Vec<F> = (0..1usize << NUM_VARS)
                .map(|index| F::from_u64((index as u64 % 5) + 1))
                .collect();
            let source = backend
                .import_source(vec![DensePoly::from_field_evals(NUM_VARS, &evals).unwrap()])
                .unwrap();

            // First confirm the sized hiding profile succeeds.
            let valid_out = backend
                .commit(&schedules, &source, GroupContext::explicit(&sized))
                .unwrap();
            let valid_rand = valid_out.private_handle.hiding_randomness().unwrap();

            // Every under-sized or wrong-width explicit profile is rejected on
            // both `commit` and `recommit_hiding` before publishing anything.
            for bad_profile in [&undersized_two, &undersized_minus_one, &oversized_plus_one] {
                assert!(matches!(
                    backend.commit(&schedules, &source, GroupContext::explicit(bad_profile)),
                    Err(AkitaError::InvalidSetup(_))
                ));
                assert!(matches!(
                    backend.recommit_hiding(
                        &schedules,
                        &source,
                        GroupContext::explicit(bad_profile),
                        &valid_rand,
                        valid_out.committed_group.commitment(),
                    ),
                    Err(AkitaError::InvalidSetup(_))
                ));
            }

            // A mixed-basis profile whose certified B bound covers only outer
            // log_basis=2 (strictly below MASKED_LOG_BASIS=3) is also rejected.
            let outer = clear_profile.outer.matrix;
            let bound_log2 = akita_params::sis::rounded_up_collision_inf_norm(
                outer.security_policy(),
                outer.sis_modulus_profile(),
                SisMatrixRole::Outer,
                outer.ring_dimension(),
                2,
            )
            .unwrap();
            let bound_log3 = akita_params::sis::rounded_up_collision_inf_norm(
                outer.security_policy(),
                outer.sis_modulus_profile(),
                SisMatrixRole::Outer,
                outer.ring_dimension(),
                MASKED_LOG_BASIS,
            )
            .unwrap();
            assert!(bound_log2 < bound_log3);
            let mut under_certified = sized;
            under_certified.outer.digits =
                GadgetDigits::new(2, akita_params::r_decomp_levels::<F>(2));
            let msg_width = under_certified
                .derive_slice_geometry()
                .unwrap()
                .message_input_width();
            under_certified.outer.matrix = OuterCommitMatrixParams::new_unchecked(
                outer.security_policy(),
                outer.sis_table_key().table_digest,
                outer.sis_modulus_profile(),
                outer.output_rank(),
                msg_width + required_columns,
                bound_log2,
                outer.ring_dimension(),
            );
            assert!(matches!(
                backend.commit(
                    &schedules,
                    &source,
                    GroupContext::explicit(&under_certified)
                ),
                Err(AkitaError::InvalidSetup(_))
            ));
        })
        .unwrap()
        .join()
        .unwrap();
}

fn direct_negacyclic_matvec<TF: Field, const D: usize>(
    matrix: &[CyclotomicRing<TF, D>],
    rows: usize,
    cols: usize,
    digits: &[[i8; D]],
) -> Vec<CyclotomicRing<TF, D>> {
    let mut out = vec![CyclotomicRing::<TF, D>::zero(); rows];
    for row in 0..rows {
        for col in 0..cols {
            let rhs = CyclotomicRing::<TF, D>::from_coefficients(std::array::from_fn(|k| {
                TF::from_i64(i64::from(digits[col][k]))
            }));
            out[row] += matrix[row * cols + col] * rhs;
        }
    }
    out
}

fn direct_cyclic_matvec<TF: Field, const D: usize>(
    matrix: &[CyclotomicRing<TF, D>],
    rows: usize,
    cols: usize,
    digits: &[[i8; D]],
) -> Vec<CyclotomicRing<TF, D>> {
    let mut out = vec![CyclotomicRing::<TF, D>::zero(); rows];
    for row in 0..rows {
        for col in 0..cols {
            let lhs = matrix[row * cols + col].coefficients();
            for (i, &a) in lhs.iter().enumerate() {
                for (j, &b) in digits[col].iter().enumerate() {
                    out[row].coefficients_mut()[(i + j) % D] += a * TF::from_i64(i64::from(b));
                }
            }
        }
    }
    out
}

#[test]
fn mixed_basis_hiding_b_commit_replay_and_cyclic_quotient_match_oracle() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            const NUM_VARS: usize = 14;
            const OUTER_LOG_BASIS: u32 = 2;
            const OPEN_LOG_BASIS: u32 = MASKED_LOG_BASIS; // 3 -> [-4, 3]

            let schedules = akita_config::test_support::workspace_schedule_catalog::<Cfg>(
                akita_params::ChunkedWitnessCfg::default_non_chunked(),
            )
            .unwrap();
            let layout = OpeningClaimsLayout::new(NUM_VARS, 1).unwrap();
            let key = ScheduleLookupKey::single(layout.root_final_group_layout().unwrap());
            let clear_profile = schedules.resolve_key(&key).unwrap().profiles().final_group;
            let outer = clear_profile.outer.matrix;
            let d_a = clear_profile.inner.matrix.ring_dimension();
            let d_b = outer.ring_dimension();

            // Build a valid mixed-basis hiding profile: outer message digits at
            // log_basis=2 ([-2, 1]), hiding mask digits at MASKED_LOG_BASIS=3
            // ([-4, 3]), with certified B bound covering MASKED_LOG_BASIS.
            let required_columns = hiding_randomness_columns(
                HiddenImage {
                    rows: outer.output_rank(),
                    ring_dim: d_b,
                    modulus: outer.sis_modulus_profile(),
                    hidden: HiddenRows::None,
                },
                DigitAlphabet {
                    log_basis: OPEN_LOG_BASIS,
                },
            )
            .unwrap();
            let required_bound = akita_params::sis::rounded_up_collision_inf_norm(
                outer.security_policy(),
                outer.sis_modulus_profile(),
                SisMatrixRole::Outer,
                d_b,
                OPEN_LOG_BASIS,
            )
            .unwrap()
            .max(outer.coeff_linf_bound());
            let outer_num_digits = akita_params::r_decomp_levels::<F>(OUTER_LOG_BASIS);
            let mut mixed_profile = clear_profile;
            mixed_profile.outer.digits = GadgetDigits::new(OUTER_LOG_BASIS, outer_num_digits);
            mixed_profile.randomness_columns = required_columns;
            let geom = mixed_profile.derive_slice_geometry().unwrap();
            mixed_profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
                outer.security_policy(),
                outer.sis_table_key().table_digest,
                outer.sis_modulus_profile(),
                outer.output_rank(),
                geom.physical_input_width(),
                required_bound,
                d_b,
            );
            mixed_profile
                .validate_frozen_precommit(outer.sis_modulus_profile().field_bits())
                .unwrap();

            let mixed_plan = CommitmentExecutionPlan::for_root(&mixed_profile)
                .unwrap()
                .with_randomness_log_basis(OPEN_LOG_BASIS);
            let base_capacity =
                akita_config::SetupRequirements::from_catalog::<Cfg>(&schedules, NUM_VARS, 1)
                    .unwrap()
                    .matrix_capacity();
            let setup = AkitaProverSetup::<F>::generate_with_capacity(
                NUM_VARS,
                1,
                SetupMatrixCapacity {
                    num_field_elements: base_capacity
                        .num_field_elements
                        .max(mixed_plan.max_setup_field_elements().unwrap()),
                },
            )
            .unwrap();

            let evals: Vec<F> = (0..1usize << NUM_VARS)
                .map(|index| F::from_u64((index as u64 % 13) + 1))
                .collect();
            let poly = DensePoly::from_field_evals(NUM_VARS, &evals).unwrap();

            // 1. Public commit with seeded SHAKE128 coins succeeds on mixed basis.
            let backend = CpuBackend::<F, E>::new(setup.expanded.clone())
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test([0x99; 32]));
            let source = backend.import_source(vec![poly.clone()]).unwrap();
            let committed = backend
                .commit(&schedules, &source, GroupContext::explicit(&mixed_profile))
                .unwrap();
            let sampled_mask = committed.private_handle.hiding_randomness().unwrap();
            // Confirm the sampled mask actually hits digits outside outer log_basis=2 ([-2, 1]).
            assert!(
                sampled_mask
                    .digits
                    .iter()
                    .any(|&d| d == -4 || d == -3 || d == 2 || d == 3),
                "uniform log_basis=3 mask must contain digits outside [-2, 1]"
            );

            // 2. Public `recommit_hiding` replay reproduces the exact mixed-basis commitment.
            let replay_backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
            let replay_source = replay_backend.import_source(vec![poly.clone()]).unwrap();
            let replayed = replay_backend
                .recommit_hiding(
                    &schedules,
                    &replay_source,
                    GroupContext::explicit(&mixed_profile),
                    &sampled_mask,
                    committed.committed_group.commitment(),
                )
                .unwrap();
            assert_eq!(replayed.committed_group, committed.committed_group);

            // 3. Exercise explicit endpoint mask digits (-4 and 3) on both
            //    negacyclic B commitment and cached/streamed cyclic B quotient
            //    against an independent direct ring-product oracle.
            let total_mask_coeffs = geom.total_randomness_columns().unwrap() * d_b;
            let endpoint_digits: Vec<i8> = (0..total_mask_coeffs)
                .map(|i| match i % 4 {
                    0 => -4,
                    1 => 3,
                    2 => 0,
                    _ => -3,
                })
                .collect();
            let endpoint_randomness = HidingRandomness::from_digits(&endpoint_digits).unwrap();
            let prepared = replay_backend.prepared().unwrap();
            let executor = CommitmentExecutor::cpu(
                &replay_backend,
                prepared,
                setup.expanded.as_ref(),
                Vec::new(),
                PortableStatePolicy,
            )
            .unwrap()
            .with_hiding_coins(std::sync::Arc::new(HidingCoins::replay(
                &endpoint_randomness,
            )));
            let sources: [&dyn CommitmentSource<F>; 1] = [&poly];
            let (endpoint_group, state) = executor
                .execute_full_via_outer_image(
                    &replay_backend,
                    mixed_profile,
                    Some(OPEN_LOG_BASIS),
                    &sources,
                    None,
                )
                .unwrap();

            // Reconstruct the exact message + endpoint mask slice input.
            let inner_mat = crate::commitment::InnerRelationState::inner_relation_material(
                &state,
                mixed_plan.inner(),
                1,
            )
            .unwrap();
            let streamed_backend =
                CpuBackend::<F, E>::with_ring_switch_cache_limit(setup.expanded.clone(), 0)
                    .unwrap();
            let streamed_prepared = streamed_backend.prepared().unwrap();
            akita_params::dispatch_for_field!(
                ProtocolDispatchSlot::Role(RingRole::Inner),
                F,
                d_a,
                |D_A| akita_params::dispatch_for_field!(
                    ProtocolDispatchSlot::Role(RingRole::Outer),
                    F,
                    d_b,
                    |D_B| {
                        let inner_typed = inner_mat.rows()[0].as_ring_slice::<D_A>().unwrap();
                        let inner_blocks: Vec<&_> =
                            inner_typed.chunks_exact(mixed_plan.inner().n_a).collect();
                        let msg_digits =
                            crate::kernels::linear::decompose_commit_blocks_into::<F, D_A, D_B>(
                                &inner_blocks,
                                outer_num_digits,
                                OUTER_LOG_BASIS,
                            )
                            .unwrap();
                        let mask_planes =
                            crate::arithmetic::randomness_planes::<D_B>(&endpoint_digits).unwrap();
                        let mut slices = Vec::new();
                        crate::commitment::for_each_outer_slice_input::<D_B>(
                            [msg_digits.typed_planes::<D_B>().unwrap()],
                            &mask_planes,
                            &geom,
                            true,
                            |slice| {
                                slices.push(slice.to_vec());
                                Ok(())
                            },
                        )
                        .unwrap();

                        let n_b = outer.output_rank();
                        let phys_w = geom.physical_input_width();
                        let b_mat_view = setup
                            .expanded
                            .shared_matrix()
                            .ring_view::<D_B>(n_b, phys_w)
                            .unwrap();
                        let b_spec = SecretDigitSpanSpec::split(
                            geom.message_input_width(),
                            OUTER_LOG_BASIS,
                            OPEN_LOG_BASIS,
                        );
                        for slice in &slices {
                            let expected_neg =
                                direct_negacyclic_matvec(b_mat_view.as_slice(), n_b, phys_w, slice);
                            let expected_cyc =
                                direct_cyclic_matvec(b_mat_view.as_slice(), n_b, phys_w, slice);

                            let actual_neg = replay_backend
                                .digit_rows_secret::<D_B>(
                                    prepared,
                                    n_b,
                                    &[slice.as_slice()],
                                    b_spec,
                                )
                                .unwrap();
                            assert_eq!(actual_neg[0], expected_neg);

                            let plan = RingSwitchRelationPlan {
                                n_d: 0,
                                n_b,
                                n_a: 0,
                                log_basis_open: OPEN_LOG_BASIS,
                                log_basis_outer: OUTER_LOG_BASIS,
                                d_secret: false,
                                b_secret: Some(b_spec),
                            };
                            let view = RingSwitchRelationView {
                                e_hat: &[],
                                t_hat: slice.as_slice(),
                            };
                            let cached_cyc = replay_backend
                                .relation_rows(prepared, view, plan)
                                .unwrap()
                                .b_cyclic;
                            let streamed_cyc = streamed_backend
                                .relation_rows(streamed_prepared, view, plan)
                                .unwrap()
                                .b_cyclic;
                            assert_eq!(cached_cyc, expected_cyc);
                            assert_eq!(streamed_cyc, expected_cyc);
                        }

                        // 4. Out-of-range digit in message span OR mask span is rejected
                        //    without disclosing secret digit values or offsets.
                        let mut bad_msg = slices[0].clone();
                        bad_msg[0][7] = 2; // invalid for outer log_basis=2 ([-2, 1])
                        let msg_err = replay_backend
                            .digit_rows_secret::<D_B>(prepared, n_b, &[bad_msg.as_slice()], b_spec)
                            .unwrap_err();
                        let msg_err_text = msg_err.to_string();
                        assert!(!msg_err_text.contains("offending"));
                        assert!(!msg_err_text.contains("(0, 7"));

                        let mut bad_mask = slices[0].clone();
                        bad_mask[geom.message_input_width()][11] = 4; // invalid for open log_basis=3 ([-4, 3])
                        let mask_err = replay_backend
                            .digit_rows_secret::<D_B>(prepared, n_b, &[bad_mask.as_slice()], b_spec)
                            .unwrap_err();
                        let mask_err_text = mask_err.to_string();
                        assert!(!mask_err_text.contains("offending"));
                        assert!(!mask_err_text.contains("11"));
                        Ok::<(), AkitaError>(())
                    }
                )
            )
            .unwrap();

            // Recommit with the endpoint mask digits passes equality check too.
            let endpoint_replayed = replay_backend
                .recommit_hiding(
                    &schedules,
                    &replay_source,
                    GroupContext::explicit(&mixed_profile),
                    &endpoint_randomness,
                    endpoint_group.commitment(),
                )
                .unwrap();
            assert_eq!(endpoint_replayed.committed_group, endpoint_group);
        })
        .unwrap()
        .join()
        .unwrap();
}
