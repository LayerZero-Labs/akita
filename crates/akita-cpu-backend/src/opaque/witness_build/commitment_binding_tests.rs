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

    let make_level = |eval_blinding_cols: usize| -> CommittedGroupParams {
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
        params.eval_blinding_cols = eval_blinding_cols;
        if eval_blinding_cols != 0 {
            let open = params.open().matrix;
            params.open_matrix = OpenCommitMatrixParams::new_unchecked(
                open.security_policy(),
                open.sis_table_key().table_digest,
                open.sis_modulus_profile(),
                open.output_rank(),
                open.input_width() + eval_blinding_cols,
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

    // Clear level (`eval_blinding_cols == 0`) stays deterministic and never draws coins.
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
    use crate::sources::packed_digits::PackedSignedDigitWriter;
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
        params.own_group_mut().profile.blinding_cols = b_rand_cols;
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
        params.eval_blinding_cols = d_rand_cols;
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
        .max(hiding_level.own_group().profile.outer.matrix.input_width() * D * 4)
        .max(8192);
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
                    seed: [u8; 32],
                    inherited_secret: bool| {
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
        let mut material =
            CpuCommitmentMaterialHandle::from_state(resident, &commit_plan, 1).unwrap();
        if inherited_secret {
            // Model the retained rows of a private predecessor with no fresh B coins.
            assert!(material.inner.outer_randomness().is_empty());
            let rows = crate::commitment::shared_inner::ZeroizingRingRows::new(
                material.inner.rows().to_vec(),
            );
            material.inner = crate::commitment::InnerRelationStateMaterial::from_secret(
                commit_plan.inner(),
                1,
                std::sync::Arc::new(rows),
                None,
            )
            .unwrap();
        }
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
            DecomposeFoldWitness::from_centered_rows::<D>(vec![[1; D]; z_rows]),
            &group_params,
            1,
            level.witness_chunk.num_chunks,
        );
        let layout = relation.segment_layout(level, None).unwrap();
        if inherited_secret {
            PackedSignedDigitWriter::record_scratch_wipes();
            let unit = &layout.units()[0];
            let plan = super::super::CpuRecursiveWitnessUnitPlan::new(
                unit,
                blocks.positions_per_block,
                group_params.num_digits_inner(),
                group_params.num_digits_fold(),
                group_params.log_basis_open(),
                layout.num_chunks_for_group(0),
            )
            .unwrap();
            let range = unit.z_range();
            let mut short = super::super::CpuRecursiveWitnessBuilder::new_with_secrecy(
                range.end - 1,
                OPEN_LOG_BASIS as u8,
                true,
            )
            .unwrap();
            assert!(matches!(fold.emit_z_planes::<D>(&plan, &mut short),
                Err(akita_error::AkitaError::InvalidSize { expected, actual })
                if expected == range.end - 1 && actual == range.end));
            assert_eq!(
                PackedSignedDigitWriter::take_scratch_wipes(),
                [(range.len(), true)]
            );
        }
        let fold_input =
            RecursiveWitnessFoldInput::new(fold, GroupFoldChallenges::EvaluationTrace(challenges));
        PackedSignedDigitWriter::record_scratch_wipes();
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
        let wipes = PackedSignedDigitWriter::take_scratch_wipes();
        if inherited_secret || !retained_b_masks.is_empty() {
            let digits = witness.logical.to_i8_digits();
            let ranges = layout
                .units()
                .iter()
                .map(|unit| unit.z_range())
                .chain(layout.r_rows().iter().map(|row| row.range()));
            let expected = ranges
                .map(|range| (range.len(), digits[range].iter().any(|&digit| digit != 0)))
                .collect::<Vec<_>>();
            assert_eq!(wipes, expected);
            assert_eq!(digits[layout.units()[0].z_range().start], 1);
        } else {
            assert!(wipes.is_empty());
        }
        (public_u, opening_payload, retained_b_masks, witness, layout)
    };

    // Cached and streamed hiding QuotientLift runs produce identical outputs
    // and finalize into a secret wiping packed witness.
    let (u_cached, v_cached, b_masks_cached, w_cached, layout_hiding) = run_full(
        &hiding_level,
        hiding_geom.rhs_layout(),
        usize::MAX,
        [0x55; 32],
        false,
    );
    let (u_streamed, v_streamed, b_masks_streamed, w_streamed, _) = run_full(
        &hiding_level,
        hiding_geom.rhs_layout(),
        0,
        [0x55; 32],
        false,
    );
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
        false,
    );
    assert!(clear_masks.is_empty());
    assert!(!w_clear.logical.packed_digits().is_secret());

    let (_, _, masks, inherited, _) = run_full(
        &clear_level,
        clear_geom.rhs_layout(),
        usize::MAX,
        [0x55; 32],
        true,
    );
    assert!(masks.is_empty());
    assert!(inherited.logical.packed_digits().is_secret());
    assert_eq!(
        inherited.logical.to_i8_digits(),
        w_clear.logical.to_i8_digits()
    );

    // Check B and D outputs and the quotient rows in the finalized witness
    // against direct ring multiplication.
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
    // Reject the first B write after decomposing a nonzero private row.
    let row = &layout_hiding.r_rows()[b_row_range.start];
    let mut short =
        PackedSignedDigitWriter::new_with_secrecy(row.range().end - 1, OPEN_LOG_BASIS as u8, true)
            .unwrap();
    let params = akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params::new(
        layout_hiding.quotient_depth().unwrap(),
        OPEN_LOG_BASIS,
    );
    PackedSignedDigitWriter::record_scratch_wipes();
    let error = super::super::compression_emission::write_quotient(
        &mut short,
        expected_b_q[0].coefficients(),
        row,
        &params,
    )
    .unwrap_err();
    assert!(
        matches!(error, akita_error::AkitaError::InvalidSize { expected, actual }
        if expected == row.range().end - 1 && actual == row.range().end)
    );
    assert_eq!(
        PackedSignedDigitWriter::take_scratch_wipes(),
        [(row.range().len(), true)]
    );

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

    // Commit the finalized witness with B and D masks again, including
    // successors that add no B masks. Exercise single-plane, multi-plane,
    // tiled (< 16 blocks), block-parallel (>= 16 blocks), and uncompressed paths.
    // Every committed inner A row (and outer B row for uncompressed) must
    // match direct negacyclic ring multiplication over the decoded witness.
    let direct_inner_a = |witness_digits: &[i8],
                          n_a: usize,
                          positions_per_block: usize,
                          num_live_blocks: usize,
                          num_digits_inner: usize,
                          log_basis_inner: u32|
     -> Vec<CyclotomicRing<DF, D>> {
        let padded_rings = witness_digits.len().div_ceil(D);
        let row_width = positions_per_block * num_digits_inner;
        let a_mat = setup
            .expanded
            .shared_matrix()
            .ring_view::<D>(n_a, row_width)
            .unwrap();
        let decomp_params = akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params::<DF>::new(
            num_digits_inner,
            log_basis_inner,
        );
        let mut expected = Vec::with_capacity(num_live_blocks * n_a);
        for block in 0..num_live_blocks {
            let ring_start = block * positions_per_block;
            let ring_end = (ring_start + positions_per_block).min(padded_rings);
            let mut planes = Vec::with_capacity((ring_end - ring_start) * num_digits_inner);
            for ring_idx in ring_start..ring_end {
                let mut ring = [0i8; D];
                let coeff_start = ring_idx * D;
                let live = witness_digits.len().saturating_sub(coeff_start).min(D);
                ring[..live].copy_from_slice(&witness_digits[coeff_start..coeff_start + live]);
                if num_digits_inner == 1 {
                    planes.push(ring);
                } else {
                    let mut split = vec![[0i8; D]; num_digits_inner];
                    decomp_params.decompose_small_signed_into(&ring, &mut split);
                    planes.extend(split);
                }
            }
            let (block_rows, _) =
                direct_neg_and_quotient(a_mat.as_slice(), n_a, row_width, &planes);
            expected.extend(block_rows);
        }
        expected
    };

    // Build a successor backend with NO hiding coins at all: committing a
    // hidden witness into a successor without B masks must still succeed and
    // run the secret CT A-commitment path.
    let successor_backend = CpuBackend::<DF, DF>::new(setup.expanded.clone()).unwrap();
    let successor_prepared = successor_backend.prepared().unwrap();
    let successor_executor = CommitmentExecutor::cpu(
        &successor_backend,
        successor_prepared,
        setup.expanded.as_ref(),
        Vec::new(),
        crate::commitment::PortableStatePolicy,
    )
    .unwrap();

    let hidden_live_rings = w_cached.live_coeff_len().div_ceil(D);
    assert!(
        hidden_live_rings >= 16,
        "test fixture must have >= 16 live rings ({hidden_live_rings}) to cover both tiled and block-parallel CT paths"
    );

    let check_terminal_successor = |witness: &crate::opaque::CpuWitnessHandle,
                                    expected_secret: bool,
                                    positions_per_block: usize,
                                    num_digits_inner: usize,
                                    log_basis_inner: u32| {
        let witness = witness.snapshot().align_for_commitment_ring_dim(D).unwrap();
        let live_rings = witness.live_coeff_len().div_ceil(D);
        let live_blocks = live_rings.div_ceil(positions_per_block);
        let mut succ_params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q64Offset59,
            D,
            2,
            1,
            1,
            1,
            SparseChallengeConfig::pm1_only(1),
        )
        .with_decomp(positions_per_block, live_rings, num_digits_inner, 2, 2)
        .unwrap();
        succ_params.own_group_mut().profile.inner.digits.log_basis = log_basis_inner;
        let terminal = akita_params::TerminalFoldParams::from_expanded_group(succ_params);
        let exec_plan = CommitmentExecutionPlan::for_terminal(&terminal, 1).unwrap();
        let source = witness.commitment_source();

        // Confirm the ShortNorm representation carries the exact secrecy bit
        // and plans the matching NTT transform domain (secret single-plane uses
        // Negacyclic even at wide protocol bases like log_basis = 11, while
        // clear wide bases use ExactNegacyclicI16).
        let available =
            CommitmentSource::<DF>::available_polynomial_types(&source, exec_plan.inner()).unwrap();
        let selected = available.select(0).unwrap();
        let planned_domain = exec_plan
            .inner_ntt_requirement(selected.polynomial_type())
            .unwrap()
            .unwrap()
            .key()
            .domain;
        if expected_secret && num_digits_inner == 1 {
            assert_eq!(planned_domain, akita_types::NttTransformDomain::Negacyclic);
        } else if !expected_secret && num_digits_inner == 1 && log_basis_inner > 8 {
            assert!(matches!(
                planned_domain,
                akita_types::NttTransformDomain::ExactNegacyclicI16 { .. }
            ));
        }
        let rep =
            CommitmentSource::<DF>::represent_as(&source, selected, exec_plan.inner()).unwrap();
        let crate::commitment::PolynomialRepresentation::ShortNorm(short) = rep else {
            panic!("recursive witness must offer ShortNorm representation");
        };
        assert_eq!(short.packed_view().is_secret(), expected_secret);

        let sources: [&dyn CommitmentSource<DF>; 1] = [&source];
        let state = successor_executor
            .execute_inner(&exec_plan, &sources)
            .unwrap();
        assert!(state.outer_randomness().is_empty());
        assert_eq!(state.secret_inner_rows().is_some(), expected_secret);
        let rows = state.inner_rows().unwrap();
        assert_eq!(rows.len(), 1);
        let expected = direct_inner_a(
            &witness.to_i8_digits(),
            exec_plan.inner().n_a,
            positions_per_block,
            live_blocks,
            num_digits_inner,
            log_basis_inner,
        );
        assert_eq!(rows[0].as_ring_slice::<D>().unwrap(), expected.as_slice());
    };

    // 1. Tiled CT path (< 16 blocks): single-plane (narrow and wide basis 11)
    //    and multi-plane on the finalized hidden witness.
    check_terminal_successor(&w_cached, true, 4, 1, OPEN_LOG_BASIS);
    check_terminal_successor(&w_cached, true, 4, 1, 11);
    check_terminal_successor(&w_cached, true, 4, 2, 2);
    // 2. Block-parallel CT path (>= 16 blocks): single-plane (narrow and wide
    //    basis 11) and multi-plane on the finalized hidden witness.
    check_terminal_successor(&w_cached, true, 1, 1, OPEN_LOG_BASIS);
    check_terminal_successor(&w_cached, true, 1, 1, 11);
    check_terminal_successor(&w_cached, true, 1, 2, 2);
    // 3. Clear witness continues on the non-secret path (including exact-i16
    //    at wide basis 11) and agrees with direct oracle.
    check_terminal_successor(&w_clear, false, 4, 1, OPEN_LOG_BASIS);
    check_terminal_successor(&w_clear, false, 4, 1, 11);
    check_terminal_successor(&w_clear, false, 1, 2, 2);

    // 4. Uncompressed recursive successor without B masks (randomness_width == 0)
    //    committing the finalized hidden witness through A and B.
    {
        let witness = w_cached
            .snapshot()
            .align_for_commitment_ring_dim(D)
            .unwrap();
        let positions_per_block = 4;
        let live_rings = witness.live_coeff_len().div_ceil(D);
        let live_blocks = live_rings.div_ceil(positions_per_block);
        let mut succ_params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q64Offset59,
            D,
            2,
            1,
            1,
            1,
            SparseChallengeConfig::pm1_only(1),
        )
        .with_decomp(positions_per_block, live_rings, 1, 2, 2)
        .unwrap();
        succ_params.payload_mode = CommitmentPayloadMode::Raw;
        succ_params.ring_relation_mode = RingRelationMode::QuotientLift;
        succ_params.own_group_mut().profile.inner.digits.log_basis = OPEN_LOG_BASIS;
        succ_params.own_group_mut().profile.outer.digits.log_basis = 4;
        succ_params.own_group_mut().opening.log_basis_open = 4;

        let succ_opening_batch =
            OpeningClaimsLayout::new(succ_params.own_group().profile.group.num_vars(), 1).unwrap();
        let exec_plan =
            CommitmentExecutionPlan::for_relation_group(&succ_params, &succ_opening_batch, 0, 1)
                .unwrap();
        assert_eq!(
            exec_plan
                .uncompressed()
                .unwrap()
                .outer()
                .randomness_coefficient_len()
                .unwrap(),
            0
        );
        let source = witness.commitment_source();
        let sources: [&dyn CommitmentSource<DF>; 1] = [&source];
        use crate::arithmetic::DIGIT_ROW_POLICIES;
        use crate::kernels::linear::SecretDigitSpanSpec;

        DIGIT_ROW_POLICIES.set(Some(Vec::new()));
        let (public_u_succ, state_succ) = successor_executor
            .execute_uncompressed(&exec_plan, &sources)
            .unwrap()
            .into_parts();
        assert_eq!(
            DIGIT_ROW_POLICIES.take().unwrap(),
            [Some(SecretDigitSpanSpec::uniform(
                exec_plan.uncompressed().unwrap().outer().log_basis_outer(),
            ))],
        );
        assert!(state_succ.outer_randomness().is_empty());
        assert!(state_succ.secret_inner_rows().is_some());
        let retained = crate::commitment::InnerRelationState::inner_relation_material(
            &state_succ,
            exec_plan.inner(),
            1,
        )
        .unwrap();
        assert!(retained.rows_are_secret());
        let inner_rows = state_succ.inner_rows().unwrap();
        let expected_t = direct_inner_a(
            &witness.to_i8_digits(),
            exec_plan.inner().n_a,
            positions_per_block,
            live_blocks,
            1,
            OPEN_LOG_BASIS,
        );
        assert_eq!(
            inner_rows[0].as_ring_slice::<D>().unwrap(),
            expected_t.as_slice()
        );
        // Verify the uncompressed successor's public outer commitment u = B * decomp(t)
        // matches direct ring multiplication with zero B masks.
        let n_b_succ = succ_params.own_group().profile.outer.matrix.output_rank();
        let outer_digits = succ_params.own_group().profile.outer.digits;
        let decomp_outer = akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params::<DF>::new(
            outer_digits.num_digits,
            outer_digits.log_basis,
        );
        let mut t_planes = Vec::with_capacity(expected_t.len() * outer_digits.num_digits);
        for ring in &expected_t {
            let mut split = vec![[0i8; D]; outer_digits.num_digits];
            ring.balanced_decompose_pow2_i8_into_with_params(&mut split, &decomp_outer);
            t_planes.extend(split);
        }
        let b_succ_mat = setup
            .expanded
            .shared_matrix()
            .ring_view::<D>(n_b_succ, t_planes.len())
            .unwrap();
        let (expected_u_succ, _) =
            direct_neg_and_quotient(b_succ_mat.as_slice(), n_b_succ, t_planes.len(), &t_planes);
        assert_eq!(
            public_u_succ.as_ring_slice::<D>().unwrap(),
            expected_u_succ.as_slice()
        );
    }

    // 5. Tensor-packing a secret recursive witness preserves secrecy and public
    //    worst-case bit width (base_width + 1 for degree >= 2), and committing
    //    the tensor-packed handle through the CPU successor executor matches
    //    direct ring multiplication at both narrow and wide single-plane bases.
    {
        type E = jolt_field::Ext2<DF>;
        let mut tensor_witness = w_cached
            .snapshot()
            .align_for_commitment_ring_dim(D)
            .unwrap();
        tensor_witness.tensor_pack::<DF, E, D>().unwrap();
        let committed_flat = tensor_witness.committed.as_ref().unwrap();
        assert!(committed_flat.packed_digits().is_secret());
        assert_eq!(
            committed_flat.packed_digits().bit_width(),
            w_cached
                .logical
                .packed_digits()
                .bit_width()
                .saturating_add(1)
                .min(8)
        );
        let tensor_digits = committed_flat.to_i8_digits();
        let live_rings = tensor_witness.live_coeff_len().div_ceil(D);
        for (positions_per_block, log_basis_inner) in [(4, 4), (4, 11), (1, 11)] {
            let live_blocks = live_rings.div_ceil(positions_per_block);
            let mut succ_params = CommittedGroupParams::params_only(
                SisModulusProfileId::Q64Offset59,
                D,
                2,
                1,
                1,
                1,
                SparseChallengeConfig::pm1_only(1),
            )
            .with_decomp(positions_per_block, live_rings, 1, 2, 2)
            .unwrap();
            succ_params.own_group_mut().profile.inner.digits.log_basis = log_basis_inner;
            let terminal = akita_params::TerminalFoldParams::from_expanded_group(succ_params);
            let exec_plan = CommitmentExecutionPlan::for_terminal(&terminal, 1).unwrap();
            let source = tensor_witness.commitment_source();
            let available =
                CommitmentSource::<DF>::available_polynomial_types(&source, exec_plan.inner())
                    .unwrap();
            let selected = available.select(0).unwrap();
            assert_eq!(
                exec_plan
                    .inner_ntt_requirement(selected.polynomial_type())
                    .unwrap()
                    .unwrap()
                    .key()
                    .domain,
                akita_types::NttTransformDomain::Negacyclic
            );
            let sources: [&dyn CommitmentSource<DF>; 1] = [&source];
            let state = successor_executor
                .execute_inner(&exec_plan, &sources)
                .unwrap();
            assert!(state.secret_inner_rows().is_some());
            let rows = state.inner_rows().unwrap();
            let expected = direct_inner_a(
                &tensor_digits,
                exec_plan.inner().n_a,
                positions_per_block,
                live_blocks,
                1,
                log_basis_inner,
            );
            assert_eq!(rows[0].as_ring_slice::<D>().unwrap(), expected.as_slice());
        }
    }
}
