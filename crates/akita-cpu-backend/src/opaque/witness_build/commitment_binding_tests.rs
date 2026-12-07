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
