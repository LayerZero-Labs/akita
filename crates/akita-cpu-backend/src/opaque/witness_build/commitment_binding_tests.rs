use super::CpuCommitmentMaterialHandle;
use akita_types::RingVec;
use jolt_field::{One, Prime128Offset6A23801F as F, Zero};

#[test]
fn retained_material_rejects_substituted_public_rows() {
    let plan = crate::opaque::CommitInnerPlan {
        ring_dimension: 4,
        num_live_blocks: 1,
        n_a: 1,
        num_positions_per_block: 1,
        num_digits_inner: 1,
        log_basis_inner: 1,
    };
    let rows = RingVec::from_coeffs_with_ring_dim(vec![F::one(); 4], 4).unwrap();
    let inner =
        crate::commitment::InnerRelationStateMaterial::new(&plan, 1, vec![rows.clone()]).unwrap();
    let mut material = CpuCommitmentMaterialHandle {
        metadata: crate::opaque::CommitmentMaterialMetadata::try_new(4, 1, false).unwrap(),
        binding: crate::opaque::OperationBinding::unbound(),
        inner,
        compression: None,
        source_count: 1,
        commitment_id: None,
        public_commitment: None,
    };
    assert!(material.validate_public_commitment(&rows).is_err());
    material.bind_commitment(1, Some(rows.clone()));
    material.validate_public_commitment(&rows).unwrap();
    material
        .validate_public_commitment(&RingVec::from_coeffs(rows.coeffs().to_vec()))
        .unwrap();
    assert!(material
        .validate_public_commitment(&RingVec::from_coeffs(vec![F::zero(); 4]))
        .is_err());
    assert!(material
        .validate_public_commitment(
            &RingVec::from_coeffs_with_ring_dim(rows.coeffs().to_vec(), 2).unwrap(),
        )
        .is_err());
}

#[test]
fn d_hiding_randomness_randomizes_witness_assembly_and_leaves_clear_untouched() {
    use super::super::begin_cpu_recursive_witness;
    use crate::commitment::{
        CommitmentExecutionPlan, CommitmentExecutor, CommitmentSource, ResidentStatePolicy,
    };
    use crate::hiding::{seeded_coins_for_test, HidingCoins};
    use crate::opaque::openings::PreparedOpeningSource;
    use crate::opaque::{CpuBackend, CpuPreparedOpeningHandle, OperationBinding};
    use crate::{AkitaProverSetup, DensePoly};
    use akita_algebra::CyclotomicRing;
    use akita_challenges::SparseChallengeConfig;
    use akita_params::{
        CommitmentPayloadMode, CommittedGroupParams, OpenCommitMatrixParams, OpeningClaimsLayout,
        RingOpeningPoint, RingRelationMode, SetupMatrixCapacity, SisModulusProfileId,
    };
    use akita_types::{PreparedOpeningPoint, RingMultiplierOpeningPoint};
    use jolt_field::{Prime64Offset59 as DF, Ring};

    const D: usize = 64;

    let make_level = |open_randomness_columns: usize| -> CommittedGroupParams {
        let mut params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q64Offset59,
            D,
            2,
            1,
            1,
            1,
            SparseChallengeConfig::pm1_only(1),
        )
        .with_decomp(4, 8, 1, 2, 2)
        .unwrap();
        params.own_group_mut().opening.num_digits_fold = 3;
        params.payload_mode = CommitmentPayloadMode::Raw;
        params.ring_relation_mode = RingRelationMode::ReducedEvaluation;
        params.open_randomness_columns = open_randomness_columns;
        if open_randomness_columns != 0 {
            let open = params.open().matrix;
            params.open_matrix = OpenCommitMatrixParams::new_unchecked(
                open.security_policy(),
                open.sis_table_key().table_digest,
                open.sis_modulus_profile(),
                open.output_rank(),
                open.input_width() + open_randomness_columns,
                open.coeff_linf_bound(),
                D,
            );
        }
        params
    };

    let clear_level = make_level(0);
    let hiding_level = make_level(2);
    let blocks = hiding_level.own_group().profile.blocks;
    let total_coeffs = blocks.live_blocks * blocks.positions_per_block * D;
    let num_vars = total_coeffs.trailing_zeros() as usize;
    let opening_batch = OpeningClaimsLayout::new(num_vars, 1).unwrap();
    let hiding_geom =
        akita_params::RelationWitnessGeometry::for_level(&hiding_level, &opening_batch, 1).unwrap();
    let clear_geom =
        akita_params::RelationWitnessGeometry::for_level(&clear_level, &opening_batch, 1).unwrap();

    let d_width = hiding_level.open().matrix.input_width();
    let setup = AkitaProverSetup::<DF>::generate_with_capacity(
        num_vars,
        1,
        SetupMatrixCapacity {
            num_field_elements: (d_width * D * 4).max(16 * D),
        },
    )
    .unwrap();

    let run_begin = |level: &CommittedGroupParams,
                     rhs_layout: &akita_params::RelationRhsLayout,
                     seed: [u8; 32]| {
        let backend = CpuBackend::<DF, DF>::new(setup.expanded.clone())
            .unwrap()
            .with_hiding_coins(seeded_coins_for_test(seed));
        let prepared = backend.prepared().unwrap();
        let poly = DensePoly::from_field_evals(num_vars, vec![DF::from_u64(3); 1usize << num_vars])
            .unwrap();
        let sources: [&dyn CommitmentSource<DF>; 1] = [&poly];
        let executor = CommitmentExecutor::cpu(
            &backend,
            prepared,
            setup.expanded.as_ref(),
            Vec::new(),
            ResidentStatePolicy,
        )
        .unwrap();
        let plan =
            CommitmentExecutionPlan::for_relation_group(level, &opening_batch, 0, 0).unwrap();
        let (public_u, resident) = executor
            .execute_uncompressed(&plan, &sources)
            .unwrap()
            .into_parts();
        let material = CpuCommitmentMaterialHandle::from_state(resident, &plan, 1).unwrap();

        let blocks = level.own_group().profile.blocks;
        let folded_ring =
            RingVec::from_coeffs_with_ring_dim(vec![DF::from_u64(5); blocks.live_blocks * D], D)
                .unwrap();
        let multiplier = RingMultiplierOpeningPoint::from_base(&RingOpeningPoint {
            position_weights: (0..blocks.positions_per_block)
                .map(|position| DF::from_u64(position as u64 + 2))
                .collect(),
            live_block_weights: vec![DF::zero(); blocks.live_blocks],
        });
        let point = PreparedOpeningPoint::<DF, DF>::from_parts(
            vec![DF::from_u64(2); num_vars],
            multiplier,
            CyclotomicRing::<DF, D>::zero(),
        );
        let opening = CpuPreparedOpeningHandle::evaluation_trace(
            OperationBinding::unbound(),
            PreparedOpeningSource::TerminalNative,
            point,
            vec![folded_ring],
            vec![DF::from_u64(1)],
        );

        let start = begin_cpu_recursive_witness(
            &backend,
            prepared,
            OperationBinding::unbound(),
            vec![OperationBinding::unbound()],
            &[opening],
            vec![material],
            level,
            &opening_batch,
            rhs_layout,
            &[public_u],
        )
        .unwrap();
        (
            start.opening_payload().clone(),
            backend.hiding_coins.clone(),
        )
    };

    let (hiding_v_a1, _) = run_begin(&hiding_level, hiding_geom.rhs_layout(), [0x11; 32]);
    let (hiding_v_a2, _) = run_begin(&hiding_level, hiding_geom.rhs_layout(), [0x11; 32]);
    let (hiding_v_b, _) = run_begin(&hiding_level, hiding_geom.rhs_layout(), [0x22; 32]);

    // Same seed yields identical opening payload `v`; different seeds yield different `v`.
    assert_eq!(hiding_v_a1, hiding_v_a2);
    assert_ne!(hiding_v_a1, hiding_v_b);

    // Clear level (`open_randomness_columns == 0`) stays deterministic and never draws coins.
    let clear_seed = [0x44; 32];
    let (clear_v_1, clear_coins) = run_begin(&clear_level, clear_geom.rhs_layout(), clear_seed);
    let (clear_v_2, _) = run_begin(&clear_level, clear_geom.rhs_layout(), [0x99; 32]);
    assert_eq!(clear_v_1, clear_v_2);
    let untouched = HidingCoins::from_owned(seeded_coins_for_test(clear_seed));
    assert_eq!(
        clear_coins.sample(64, 3).unwrap(),
        untouched.sample(64, 3).unwrap(),
    );
}

#[test]
fn quotient_lift_hiding_b_and_d_finalize_and_match_direct_ring_oracle() {
    use super::super::assembly::finish_cpu_recursive_witness_with_geometry;
    use super::super::begin_cpu_recursive_witness;
    use crate::commitment::{
        CommitmentExecutionPlan, CommitmentExecutor, CommitmentSource, ResidentStatePolicy,
    };
    use crate::hiding::seeded_coins_for_test;
    use crate::opaque::openings::PreparedOpeningSource;
    use crate::opaque::{
        CpuAcceptedFold, CpuBackend, CpuPreparedOpeningHandle, DecomposeFoldWitness,
        OperationBinding, OperationCtx, RecursiveWitnessFoldInput,
    };
    use crate::{AkitaProverSetup, DensePoly};
    use akita_algebra::CyclotomicRing;
    use akita_challenges::{Challenges, SparseChallenge, SparseChallengeConfig};
    use akita_params::{
        CommitmentPayloadMode, CommittedGroupParams, OpenCommitMatrixParams, OpeningClaimsLayout,
        OuterCommitMatrixParams, RingOpeningPoint, RingRelationMode, SetupMatrixCapacity,
        SisModulusProfileId,
    };
    use akita_types::{
        GroupFoldChallenges, PreparedOpeningPoint, RingMultiplierOpeningPoint,
        RingRelationGroupOpening, RingRelationInstance,
    };
    use jolt_field::{Field, Prime64Offset59 as DF, Ring};

    const D: usize = 64;
    const OUTER_LOG_BASIS: u32 = 2; // message digits in [-2, 1]
    const OPEN_LOG_BASIS: u32 = 3; // mask & D digits in [-4, 3]

    let make_quotient_level = |b_rand_cols: usize, d_rand_cols: usize| -> CommittedGroupParams {
        let mut params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q64Offset59,
            D,
            2,
            1,
            1,
            1,
            SparseChallengeConfig::pm1_only(1),
        )
        .with_decomp(4, 8, 1, 2, 2)
        .unwrap();
        params.own_group_mut().profile.outer.digits.log_basis = OUTER_LOG_BASIS;
        params.own_group_mut().opening.log_basis_open = OPEN_LOG_BASIS;
        params.own_group_mut().opening.num_digits_fold = 3;
        params.payload_mode = CommitmentPayloadMode::Raw;
        params.ring_relation_mode = RingRelationMode::QuotientLift;
        params.own_group_mut().profile.randomness_columns = b_rand_cols;
        if b_rand_cols != 0 {
            let outer = params.own_group().profile.outer.matrix;
            params.own_group_mut().profile.outer.matrix = OuterCommitMatrixParams::new_unchecked(
                outer.security_policy(),
                outer.sis_table_key().table_digest,
                outer.sis_modulus_profile(),
                outer.output_rank(),
                outer.input_width() + b_rand_cols,
                outer.coeff_linf_bound(),
                D,
            );
        }
        params.open_randomness_columns = d_rand_cols;
        if d_rand_cols != 0 {
            let open = params.open().matrix;
            params.open_matrix = OpenCommitMatrixParams::new_unchecked(
                open.security_policy(),
                open.sis_table_key().table_digest,
                open.sis_modulus_profile(),
                open.output_rank(),
                open.input_width() + d_rand_cols,
                open.coeff_linf_bound(),
                D,
            );
        }
        params
    };

    let direct_neg_and_quotient = |matrix: &[CyclotomicRing<DF, D>],
                                   rows: usize,
                                   cols: usize,
                                   digits: &[[i8; D]]|
     -> (Vec<CyclotomicRing<DF, D>>, Vec<CyclotomicRing<DF, D>>) {
        let mut neg = vec![CyclotomicRing::<DF, D>::zero(); rows];
        let mut cyc = vec![CyclotomicRing::<DF, D>::zero(); rows];
        for row in 0..rows {
            for col in 0..cols {
                let lhs = matrix[row * cols + col];
                let rhs = CyclotomicRing::<DF, D>::from_coefficients(std::array::from_fn(|k| {
                    DF::from_i64(i64::from(digits[col][k]))
                }));
                neg[row] += lhs * rhs;
                for (i, &a) in lhs.coefficients().iter().enumerate() {
                    for (j, &b) in digits[col].iter().enumerate() {
                        cyc[row].coefficients_mut()[(i + j) % D] += a * DF::from_i64(i64::from(b));
                    }
                }
            }
        }
        let quotients = cyc
            .iter()
            .zip(&neg)
            .map(|(c, n)| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
                    (c.coefficients()[k] - n.coefficients()[k]).half()
                }))
            })
            .collect();
        (neg, quotients)
    };

    let hiding_level = make_quotient_level(2, 2);
    let clear_level = make_quotient_level(0, 0);
    let blocks = hiding_level.own_group().profile.blocks;
    let total_coeffs = blocks.live_blocks * blocks.positions_per_block * D;
    let num_vars = total_coeffs.trailing_zeros() as usize;
    let opening_batch = OpeningClaimsLayout::new(num_vars, 1).unwrap();
    let hiding_geom =
        akita_params::RelationWitnessGeometry::for_level(&hiding_level, &opening_batch, 1).unwrap();
    let clear_geom =
        akita_params::RelationWitnessGeometry::for_level(&clear_level, &opening_batch, 1).unwrap();

    let required_setup = akita_params::active_setup_field_len(&hiding_level, &opening_batch)
        .unwrap()
        .max(hiding_level.open().matrix.input_width() * D * 4)
        .max(hiding_level.own_group().profile.outer.matrix.input_width() * D * 4);
    let setup = AkitaProverSetup::<DF>::generate_with_capacity(
        num_vars,
        1,
        SetupMatrixCapacity {
            num_field_elements: required_setup,
        },
    )
    .unwrap();

    let run_full = |level: &CommittedGroupParams,
                    rhs_layout: &akita_params::RelationRhsLayout,
                    cache_limit: usize,
                    seed: [u8; 32]| {
        let backend =
            CpuBackend::<DF, DF>::with_ring_switch_cache_limit(setup.expanded.clone(), cache_limit)
                .unwrap()
                .with_hiding_coins(seeded_coins_for_test(seed));
        let prepared = backend.prepared().unwrap();
        let poly = DensePoly::from_field_evals(num_vars, vec![DF::from_u64(3); 1usize << num_vars])
            .unwrap();
        let sources: [&dyn CommitmentSource<DF>; 1] = [&poly];
        let executor = CommitmentExecutor::cpu(
            &backend,
            prepared,
            setup.expanded.as_ref(),
            Vec::new(),
            ResidentStatePolicy,
        )
        .unwrap();
        let commit_plan =
            CommitmentExecutionPlan::for_relation_group(level, &opening_batch, 0, 0).unwrap();
        let (public_u, resident) = executor
            .execute_uncompressed(&commit_plan, &sources)
            .unwrap()
            .into_parts();
        let material = CpuCommitmentMaterialHandle::from_state(resident, &commit_plan, 1).unwrap();
        let retained_b_masks = material.inner.outer_randomness().to_vec();

        let group_params = level.group_params(&opening_batch, 0).unwrap();
        let blocks = group_params.profile.blocks;
        let folded_ring =
            RingVec::from_coeffs_with_ring_dim(vec![DF::from_u64(5); blocks.live_blocks * D], D)
                .unwrap();
        let multiplier = RingMultiplierOpeningPoint::from_base(&RingOpeningPoint {
            position_weights: (0..blocks.positions_per_block)
                .map(|position| DF::from_u64(position as u64 + 2))
                .collect(),
            live_block_weights: vec![DF::zero(); blocks.live_blocks],
        });
        let point = PreparedOpeningPoint::<DF, DF>::from_parts(
            vec![DF::from_u64(2); num_vars],
            multiplier.clone(),
            CyclotomicRing::<DF, D>::zero(),
        );
        let opening = CpuPreparedOpeningHandle::evaluation_trace(
            OperationBinding::unbound(),
            PreparedOpeningSource::TerminalNative,
            point,
            vec![folded_ring],
            vec![DF::from_u64(1)],
        );

        let start = begin_cpu_recursive_witness(
            &backend,
            prepared,
            OperationBinding::unbound(),
            vec![OperationBinding::unbound()],
            &[opening],
            vec![material],
            level,
            &opening_batch,
            rhs_layout,
            std::slice::from_ref(&public_u),
        )
        .unwrap();
        let (public_groups, opening_payload, _, build_handle) = start.into_parts();
        let _ = public_groups;

        let relation_rhs = build_handle.relation_rhs.clone();
        let challenges = Challenges::from_sparse(
            vec![
                SparseChallenge {
                    positions: vec![0].into(),
                    coeffs: vec![1].into(),
                };
                blocks.live_blocks
            ],
            blocks.live_blocks,
            1,
        )
        .unwrap();
        let gamma = DF::from_u64(7);
        let mut gamma_ring = vec![DF::zero(); D];
        gamma_ring[0] = gamma;
        let relation = RingRelationInstance::new(
            vec![RingRelationGroupOpening::evaluation_trace(
                challenges.clone(),
                multiplier,
            )],
            1,
            opening_batch.clone(),
            vec![gamma],
            RingVec::from_coeffs_with_ring_dim(gamma_ring, D).unwrap(),
            relation_rhs,
            level.role_dims(),
        )
        .unwrap();

        let ctx = OperationCtx::new(&backend, prepared, setup.expanded.as_ref()).unwrap();
        let z_rows = blocks.positions_per_block * group_params.num_digits_inner();
        let fold = CpuAcceptedFold::from_cpu_for_test::<D>(
            &ctx,
            DecomposeFoldWitness::from_centered_rows::<D>(vec![[0; D]; z_rows]),
            &group_params,
            1,
            level.witness_chunk.num_chunks,
        );
        let fold_input =
            RecursiveWitnessFoldInput::new(fold, GroupFoldChallenges::EvaluationTrace(challenges));
        let layout = relation.segment_layout(level, None).unwrap();
        let witness = finish_cpu_recursive_witness_with_geometry(
            &backend,
            prepared,
            build_handle,
            vec![fold_input],
            &relation,
            layout.live_coeff_len(),
            D,
        )
        .unwrap();
        (public_u, opening_payload, retained_b_masks, witness, layout)
    };

    // Cached and streamed hiding QuotientLift runs produce identical outputs
    // and finalize into a secret wiping packed witness.
    let (u_cached, v_cached, b_masks_cached, w_cached, layout_hiding) = run_full(
        &hiding_level,
        hiding_geom.rhs_layout(),
        usize::MAX,
        [0x55; 32],
    );
    let (u_streamed, v_streamed, b_masks_streamed, w_streamed, _) =
        run_full(&hiding_level, hiding_geom.rhs_layout(), 0, [0x55; 32]);
    assert_eq!(u_cached, u_streamed);
    assert_eq!(v_cached, v_streamed);
    assert_eq!(b_masks_cached, b_masks_streamed);
    assert_eq!(
        w_cached.logical.to_i8_digits(),
        w_streamed.logical.to_i8_digits()
    );
    assert!(w_cached.logical.packed_digits().is_secret());
    assert!(w_streamed.logical.packed_digits().is_secret());

    // Clear QuotientLift witness stays on non-secret storage (no wipe overhead).
    let (_, _, clear_masks, w_clear, _) = run_full(
        &clear_level,
        clear_geom.rhs_layout(),
        usize::MAX,
        [0x55; 32],
    );
    assert!(clear_masks.is_empty());
    assert!(!w_clear.logical.packed_digits().is_secret());

    // Independently check BOTH B and D (negacyclic outputs and quotient rows
    // emitted into the finalized witness!) against direct ring multiplication.
    let digits = w_cached.logical.to_i8_digits();
    let unit = &layout_hiding.units()[0];
    let b_rand_range = layout_hiding.randomness().outer(0);
    let d_rand_range = layout_hiding.randomness().opening();
    assert_eq!(&digits[b_rand_range.clone()], b_masks_cached.as_slice());

    // Reconstruct physical B input = [T digits | B mask digits] and check B commitment + B quotient.
    let mut b_input_coeffs = digits[unit.t_range()].to_vec();
    b_input_coeffs.extend_from_slice(&digits[b_rand_range]);
    let b_input_planes: Vec<[i8; D]> = b_input_coeffs
        .chunks_exact(D)
        .map(|chunk| <[i8; D]>::try_from(chunk).unwrap())
        .collect();
    let n_b = hiding_level.own_group().profile.outer.matrix.output_rank();
    let b_mat = setup
        .expanded
        .shared_matrix()
        .ring_view::<D>(n_b, b_input_planes.len())
        .unwrap();
    let (expected_u, expected_b_q) =
        direct_neg_and_quotient(b_mat.as_slice(), n_b, b_input_planes.len(), &b_input_planes);
    assert_eq!(
        u_cached.as_ring_slice::<D>().unwrap(),
        expected_u.as_slice()
    );

    // Reconstruct physical D input = [E digits | D mask digits] and check D opening + D quotient.
    let mut d_input_coeffs = digits[unit.e_range()].to_vec();
    d_input_coeffs.extend_from_slice(&digits[d_rand_range]);
    let d_input_planes: Vec<[i8; D]> = d_input_coeffs
        .chunks_exact(D)
        .map(|chunk| <[i8; D]>::try_from(chunk).unwrap())
        .collect();
    let n_d = hiding_level.open().matrix.output_rank();
    let d_mat = setup
        .expanded
        .shared_matrix()
        .ring_view::<D>(n_d, d_input_planes.len())
        .unwrap();
    let (expected_v, expected_d_q) =
        direct_neg_and_quotient(d_mat.as_slice(), n_d, d_input_planes.len(), &d_input_planes);
    assert_eq!(
        v_cached.as_ring_slice::<D>().unwrap(),
        expected_v.as_slice()
    );

    // Recompose the B and D quotient rows from the finalized witness's r tail.
    let recompose_r_row = |row_idx: usize| -> CyclotomicRing<DF, D> {
        let row_layout = &layout_hiding.r_rows()[row_idx];
        let depth = layout_hiding.quotient_depth().unwrap();
        let row_digits = &digits[row_layout.range()];
        let basis = DF::from_u64(1u64 << OPEN_LOG_BASIS);
        let mut coeffs = [DF::zero(); D];
        for level_idx in (0..depth).rev() {
            let plane = &row_digits[level_idx * D..(level_idx + 1) * D];
            for (dst, &d) in coeffs.iter_mut().zip(plane) {
                *dst = *dst * basis + DF::from_i64(i64::from(d));
            }
        }
        CyclotomicRing::from_coefficients(coeffs)
    };
    let b_row_range = hiding_level
        .commitment_row_range(&opening_batch, 0)
        .unwrap();
    for (idx, row_idx) in b_row_range.enumerate() {
        assert_eq!(recompose_r_row(row_idx), expected_b_q[idx]);
    }
    let d_start = hiding_geom
        .rhs_layout()
        .row_families()
        .unwrap()
        .iter()
        .position(|row| matches!(row, akita_params::RelationRowFamily::Opening { .. }))
        .unwrap();
    for (idx, expected) in expected_d_q.iter().enumerate().take(n_d) {
        assert_eq!(recompose_r_row(d_start + idx), *expected);
    }
}
