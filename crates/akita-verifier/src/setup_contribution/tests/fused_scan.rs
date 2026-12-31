use super::super::test_oracle::OracleSums;
use super::super::test_oracle_weights::{
    setup_e_col_weights, setup_t_col_weights, setup_z_col_weights, RoleLaneSpec, RoleLaneWeighting,
};
use super::*;
use akita_algebra::offset_eq::OffsetEqWindow;
use jolt_field::{ExtField, MulBaseUnreduced, Ring};

/// The `A`-split scan returns an independent oracle's total and `A`-row
/// share, and its total is [`DirectScan::evaluate_direct`].
fn assert_a_role_split<E>(
    scan: &DirectScan<E>,
    setup: &AkitaExpandedSetup<F>,
    expected: OracleSums<E>,
) where
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let (total, a_role) = scan.evaluate_direct_with_a_role::<F>(setup).unwrap();
    assert_eq!(OracleSums { total, a_role }, expected);
    assert_eq!(total, scan.evaluate_direct::<F>(setup).unwrap());
    assert!(!a_role.is_zero() && a_role != total);
}

fn literal_terminal_functional<E: Field>(point: &[E], dimension: usize, alpha: E) -> Vec<E> {
    assert_eq!(point.len(), dimension.trailing_zeros() as usize);
    let equality = (0..dimension)
        .map(|index| eq_eval_at_index(point, index))
        .collect::<Vec<_>>();
    let powers = scalar_powers(alpha, dimension);
    (0..dimension)
        .map(|multiplier_coefficient| {
            (0..dimension).fold(E::zero(), |sum, witness_coefficient| {
                let exponent = multiplier_coefficient + witness_coefficient;
                let term = equality[witness_coefficient] * powers[exponent % dimension];
                if exponent < dimension {
                    sum + term
                } else {
                    sum - term
                }
            })
        })
        .collect()
}

fn literal_native_functional<E: Field>(
    plan: &SetupContributionPlan<E>,
    coefficient_point: &[E],
    dimension: usize,
    alpha: E,
) -> Vec<E> {
    let coefficient_dimension = plan
        .relation_address_geometry()
        .relation_coefficient_block_len();
    let ratio = dimension / coefficient_dimension;
    let mut native_point = coefficient_point.to_vec();
    native_point
        .extend_from_slice(&plan.relation_address().point()[..ratio.trailing_zeros() as usize]);
    literal_terminal_functional(&native_point, dimension, alpha)
}

fn literal_ring_dot<E>(ring: &[F], functional: &[E]) -> E
where
    E: ExtField<F>,
{
    assert_eq!(ring.len(), functional.len());
    ring.iter()
        .zip(functional)
        .fold(E::zero(), |sum, (&coefficient, &weight)| {
            sum + weight.mul_base(coefficient)
        })
}

fn naive_physical_b_weights<E: Field>(
    group: &SetupContributionGroupPlan<E>,
    logical: &[E],
    row_weights: &[E],
    b_row_start: usize,
) -> Vec<E> {
    let slice_count = group.physical_b().geometry().slice_count().get();
    let rows = group.physical_b().physical_rows();
    let columns = group.physical_b().physical_input_width();
    let maximum_blocks = group.num_live_blocks().div_ceil(slice_count);
    let per_block = columns / (group.num_claims() * maximum_blocks);
    let mut physical = vec![E::zero(); rows * columns];
    for slice in 0..slice_count {
        let block_start = slice * group.num_live_blocks() / slice_count;
        let block_end = (slice + 1) * group.num_live_blocks() / slice_count;
        for row in 0..rows {
            let row_weight = row_weights[b_row_start + slice * rows + row];
            for claim in 0..group.num_claims() {
                for block in block_start..block_end {
                    for offset in 0..per_block {
                        let physical_column =
                            (claim * maximum_blocks + block - block_start) * per_block + offset;
                        let logical_column =
                            (claim * group.num_live_blocks() + block) * per_block + offset;
                        physical[row * columns + physical_column] +=
                            row_weight * logical[logical_column];
                    }
                }
            }
        }
    }
    physical
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reduced_direct_literal_oracle<E>(
    plan: &SetupContributionPlan<E>,
    setup: &AkitaExpandedSetup<F>,
    inputs: &TestSetupInputs,
    group_inputs: &[SetupContributionGroupInputs],
    layout: &WitnessLayout,
    fold_gadget: &[F],
    row_weights: &[E],
    coefficient_point: &[E],
    alpha: E,
) -> OracleSums<E>
where
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    let mut evaluation = E::zero();
    let mut a_role = E::zero();
    let row_families = akita_params::RelationWitnessGeometry::for_level(
        &inputs.level_params,
        &inputs.opening_batch,
        1,
    )
    .unwrap()
    .rhs_layout()
    .row_families()
    .unwrap();
    let d_row_start = row_families
        .iter()
        .position(|family| matches!(family, akita_params::RelationRowFamily::Opening { .. }))
        .unwrap();
    let coefficient_dimension = plan
        .relation_address_geometry()
        .relation_coefficient_block_len();
    let mut d_column_start = 0usize;
    for group in plan.groups() {
        let group_input = group_inputs
            .iter()
            .find(|candidate| candidate.group_id == group.group_id())
            .unwrap();
        let role_spec = |dimension: usize| {
            let role_lanes = dimension / coefficient_dimension;
            RoleLaneSpec {
                a_ratio: group.role_dims().d_a() / coefficient_dimension,
                role_subcolumns: group.role_dims().d_a() / dimension,
                role_lanes,
                weighting: RoleLaneWeighting::ReducedHigh,
            }
        };
        let high_equality = |dimension: usize| {
            let role_lanes = dimension / coefficient_dimension;
            OffsetEqWindow::new(
                &plan.relation_address().point()[role_lanes.trailing_zeros() as usize..],
            )
            .unwrap()
        };
        let e_weights = setup_e_col_weights(
            layout,
            layout.live_coeff_len(),
            group.group_id(),
            group.num_live_blocks(),
            group.num_claims(),
            group.depth_open(),
            &high_equality(group.role_dims().d_d()),
            &role_spec(group.role_dims().d_d()),
        )
        .unwrap();
        let t_weights = setup_t_col_weights(
            layout,
            layout.live_coeff_len(),
            group.group_id(),
            group.num_live_blocks(),
            group.depth_commit(),
            group.n_a(),
            group.num_claims(),
            &high_equality(group.role_dims().d_b()),
            &role_spec(group.role_dims().d_b()),
        )
        .unwrap();
        let mut z_weights = vec![E::zero(); group.z_cols()];
        setup_z_col_weights(
            layout,
            layout.live_coeff_len(),
            group.group_id(),
            group.num_positions_per_block(),
            group.depth_witness(),
            fold_gadget.len(),
            &high_equality(group.role_dims().d_a()),
            fold_gadget,
            &role_spec(group.role_dims().d_a()),
            &mut z_weights,
        )
        .unwrap();
        let a_functional =
            literal_native_functional(plan, coefficient_point, group.role_dims().d_a(), alpha);
        let b_functional =
            literal_native_functional(plan, coefficient_point, group.role_dims().d_b(), alpha);
        let d_functional =
            literal_native_functional(plan, coefficient_point, group.role_dims().d_d(), alpha);

        let d_view = setup
            .shared_matrix()
            .ring_view_dyn(
                plan.d_rows(),
                plan.d_physical_cols(),
                group.role_dims().d_d(),
            )
            .unwrap();
        for row in 0..plan.d_rows() {
            for (local_column, &column_weight) in e_weights.iter().enumerate() {
                let column = d_column_start + local_column;
                let ring = d_view.row_flat(row).unwrap()
                    [column * group.role_dims().d_d()..(column + 1) * group.role_dims().d_d()]
                    .as_ref();
                evaluation += row_weights[d_row_start + row]
                    * column_weight
                    * literal_ring_dot(ring, &d_functional);
            }
        }

        let a_view = setup
            .shared_matrix()
            .ring_view_dyn(group.n_a(), group.z_cols(), group.role_dims().d_a())
            .unwrap();
        for row in 0..group.n_a() {
            for (column, &column_weight) in z_weights.iter().enumerate() {
                let ring = &a_view.row_flat(row).unwrap()
                    [column * group.role_dims().d_a()..(column + 1) * group.role_dims().d_a()];
                a_role += row_weights[group_input.a_row_start + row]
                    * column_weight
                    * literal_ring_dot(ring, &a_functional);
            }
        }

        let b_weights =
            naive_physical_b_weights(group, &t_weights, row_weights, group_input.b_row_start);
        let b_view = setup
            .shared_matrix()
            .ring_view_dyn(
                group.physical_b().physical_rows(),
                group.physical_b().physical_input_width(),
                group.role_dims().d_b(),
            )
            .unwrap();
        for row in 0..group.physical_b().physical_rows() {
            for column in 0..group.physical_b().physical_input_width() {
                let ring = &b_view.row_flat(row).unwrap()
                    [column * group.role_dims().d_b()..(column + 1) * group.role_dims().d_b()];
                evaluation += b_weights[row * group.physical_b().physical_input_width() + column]
                    * literal_ring_dot(ring, &b_functional);
            }
        }
        d_column_start += e_weights.len();
    }
    assert_eq!(d_column_start, plan.d_physical_cols());
    OracleSums {
        total: evaluation + a_role,
        a_role,
    }
}

#[test]
fn multi_group_packed_direct_matches_row_fallback_with_nested_role_dims() {
    const D_A: usize = 128;
    const D_B: usize = 64;
    const D_D: usize = 64;
    let scan = finalize_test_plan(
        2,
        5,
        vec![
            test_group_plan(
                2..4,
                4,
                3,
                2,
                2,
                vec![test_scalar(2), test_scalar(3)],
                vec![
                    test_scalar(5),
                    test_scalar(7),
                    test_scalar(11),
                    test_scalar(13),
                ],
                vec![test_scalar(17), test_scalar(19), test_scalar(23)],
                vec![test_scalar(29), test_scalar(31)],
                vec![test_scalar(37), test_scalar(41)],
            ),
            test_group_plan(
                0..2,
                4,
                3,
                2,
                2,
                vec![test_scalar(43), test_scalar(47)],
                vec![
                    test_scalar(53),
                    test_scalar(59),
                    test_scalar(61),
                    test_scalar(67),
                ],
                vec![test_scalar(71), test_scalar(73), test_scalar(79)],
                vec![test_scalar(83), test_scalar(89)],
                vec![test_scalar(97), test_scalar(101)],
            ),
        ],
        CommitmentRingDims {
            inner: D_A,
            outer: D_B,
            opening: D_D,
        },
    );
    let plan = scan.plan();
    let setup_ring_elements = plan.required().div_ceil(D_A / D_D);
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: setup_ring_elements * D_A,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data(
            (0..setup_ring_elements * D_A)
                .map(|idx| test_scalar(211 + idx as u128))
                .collect(),
        ),
    );
    let alpha = test_scalar(3);
    let alpha_pows_a = scalar_powers(alpha, D_A);
    let alpha_pows_b = scalar_powers(alpha, D_B);
    let alpha_pows_d = scalar_powers(alpha, D_D);
    let oracle = scan
        .evaluate_direct_by_rows::<F>(&setup, &alpha_pows_a, &alpha_pows_b, &alpha_pows_d, D_A)
        .unwrap();
    let got = scan.evaluate_direct::<F>(&setup).unwrap();
    assert_eq!(got, oracle.total);
    assert_a_role_split(&scan, &setup, oracle);

    let a_functional: std::sync::Arc<[F]> = akita_algebra::ring::terminal_residue_kernel(
        &(0..D_A)
            .map(|index| test_scalar(601 + index as u128))
            .collect::<Vec<_>>(),
        test_scalar(5),
    )
    .unwrap()
    .into();
    let projected_functional: std::sync::Arc<[F]> = akita_algebra::ring::terminal_residue_kernel(
        &(0..D_B)
            .map(|index| test_scalar(809 + index as u128))
            .collect::<Vec<_>>(),
        test_scalar(5),
    )
    .unwrap()
    .into();
    let DirectScan {
        plan,
        mode: DirectScanMode::Lifted {
            groups: lifted_groups,
            ..
        },
        ..
    } = scan
    else {
        panic!("fixture must start with a lifted direct scan");
    };
    let reduced_groups = lifted_groups
        .into_iter()
        .map(|weights| ReducedDirectScanWeights {
            weights,
            roles: [
                ReducedRoleCoefficientState {
                    functional: a_functional.clone(),
                    equality: vec![F::one(); D_A].into(),
                },
                ReducedRoleCoefficientState {
                    functional: projected_functional.clone(),
                    equality: vec![F::one(); D_B].into(),
                },
                ReducedRoleCoefficientState {
                    functional: projected_functional.clone(),
                    equality: vec![F::one(); D_D].into(),
                },
            ],
        })
        .collect();
    let scan = DirectScan::with_mode(
        plan,
        DirectScanMode::Reduced {
            alpha: test_scalar(5),
            groups: reduced_groups,
        },
    )
    .unwrap();
    let reduced_expected = scan
        .evaluate_direct_by_rows::<F>(
            &setup,
            &a_functional,
            &projected_functional,
            &projected_functional,
            D_A,
        )
        .unwrap()
        .total;
    assert_eq!(scan.evaluate_direct::<F>(&setup).unwrap(), reduced_expected);
}

#[test]
fn reduced_fused_scan_matches_dense_rows_for_mixed_dimensions_and_chunks() {
    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let (inputs, groups, layout, lifted_plan, _, relation_point, fold_gadget) =
        structured_weight_fixture_with_outgoing(5, &[2, 2, 1], role_dims, 32);
    let plan = SetupContributionPlan::prepare::<F>(
        &inputs.level_params,
        &inputs.opening_batch,
        1,
        inputs.eq_tau1.clone(),
        &layout,
        &groups,
        PreparedRelationAddress::new(&relation_point).unwrap(),
        Some(&fold_gadget),
        lifted_plan.relation_address_geometry(),
    )
    .unwrap();
    let coefficient_variables = plan
        .relation_address_geometry()
        .relation_coefficient_variable_count();
    let coefficient_point = (0..coefficient_variables)
        .map(|index| test_scalar(401 + index as u128))
        .collect::<Vec<_>>();
    let relation_address_geometry = plan.relation_address_geometry();
    let scan = DirectScan::new(
        plan,
        PreparedCoefficientFunctional::reduced_evaluation(
            test_scalar(7),
            &coefficient_point,
            relation_address_geometry,
        )
        .unwrap(),
    )
    .unwrap();
    let plan = scan.plan();

    let base_dimension = plan.projection_geometry().base_ring_dim();
    let setup_coefficients = plan.required() * base_dimension;
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: setup_coefficients,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data(
            (0..setup_coefficients)
                .map(|index| test_scalar(503 + index as u128))
                .collect(),
        ),
    );
    let DirectScanMode::Reduced { groups: direct, .. } = &scan.mode else {
        panic!("reduced fixture must prepare reduced direct-scan state");
    };
    let [_a_role, b_role, d_role] = &direct[0].roles;
    assert!(std::sync::Arc::ptr_eq(
        &b_role.functional,
        &d_role.functional
    ));
    assert!(std::sync::Arc::ptr_eq(&b_role.equality, &d_role.equality));
    let oracle = reduced_direct_literal_oracle(
        plan,
        &setup,
        &inputs,
        &groups,
        &layout,
        &fold_gadget,
        &inputs.eq_tau1,
        &coefficient_point,
        test_scalar(7),
    );
    assert_eq!(scan.evaluate_direct::<F>(&setup).unwrap(), oracle.total);
    assert_a_role_split(&scan, &setup, oracle);
}

#[test]
fn reduced_fused_scan_matches_independent_heterogeneous_two_group_oracle() {
    let HeterogeneousSetupFixture {
        inputs,
        groups,
        witness_layout,
        relation_address_geometry,
        relation_point,
        fold_gadget,
    } = heterogeneous_setup_fixture();
    let alpha = test_scalar(23);
    let coefficient_point = (0..relation_address_geometry.relation_coefficient_variable_count())
        .map(|index| test_scalar(1701 + index as u128))
        .collect::<Vec<_>>();
    let plan = SetupContributionPlan::prepare::<F>(
        &inputs.level_params,
        &inputs.opening_batch,
        1,
        inputs.eq_tau1.clone(),
        &witness_layout,
        &groups,
        PreparedRelationAddress::new(&relation_point).unwrap(),
        Some(&fold_gadget),
        relation_address_geometry,
    )
    .unwrap();
    let scan = DirectScan::new(
        plan,
        PreparedCoefficientFunctional::reduced_evaluation(
            alpha,
            &coefficient_point,
            relation_address_geometry,
        )
        .unwrap(),
    )
    .unwrap();
    let plan = scan.plan();
    let setup_coefficients = plan.required() * plan.projection_geometry().base_ring_dim();
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: setup_coefficients,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data(
            (0..setup_coefficients)
                .map(|index| test_scalar(1801 + index as u128))
                .collect(),
        ),
    );
    let oracle = reduced_direct_literal_oracle(
        plan,
        &setup,
        &inputs,
        &groups,
        &witness_layout,
        &fold_gadget,
        &inputs.eq_tau1,
        &coefficient_point,
        alpha,
    );
    assert_eq!(scan.evaluate_direct::<F>(&setup).unwrap(), oracle.total);
    assert_a_role_split(&scan, &setup, oracle);
}

#[test]
fn reduced_fused_scan_matches_independent_oracle_over_extension_field() {
    type X = jolt_field::Ext2<F>;
    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let (inputs, groups, layout, base_plan, _, base_relation_point, fold_gadget) =
        structured_weight_fixture_with_outgoing(5, &[2, 2, 1], role_dims, 32);
    let extension =
        |value: u64| X::from_base_slice(&[F::from_u64(value), F::from_u64(value + 10_000)]);
    let relation_point = base_relation_point
        .iter()
        .enumerate()
        .map(|(index, _)| extension(601 + index as u64))
        .collect::<Vec<_>>();
    let geometry = base_plan.relation_address_geometry();
    let coefficient_point = (0..geometry.relation_coefficient_variable_count())
        .map(|index| extension(701 + index as u64))
        .collect::<Vec<_>>();
    let row_weights = inputs
        .eq_tau1
        .iter()
        .copied()
        .map(X::lift_base)
        .collect::<Vec<_>>();
    let alpha = extension(809);
    let plan = SetupContributionPlan::<X>::prepare::<F>(
        &inputs.level_params,
        &inputs.opening_batch,
        1,
        row_weights.clone().into(),
        &layout,
        &groups,
        PreparedRelationAddress::new(&relation_point).unwrap(),
        Some(&fold_gadget),
        geometry,
    )
    .unwrap();
    let scan = DirectScan::new(
        plan,
        PreparedCoefficientFunctional::reduced_evaluation(alpha, &coefficient_point, geometry)
            .unwrap(),
    )
    .unwrap();
    let plan = scan.plan();
    let setup_coefficients = plan.required() * plan.projection_geometry().base_ring_dim();
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: setup_coefficients,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data(
            (0..setup_coefficients)
                .map(|index| test_scalar(901 + index as u128))
                .collect(),
        ),
    );
    let oracle = reduced_direct_literal_oracle(
        plan,
        &setup,
        &inputs,
        &groups,
        &layout,
        &fold_gadget,
        &row_weights,
        &coefficient_point,
        alpha,
    );
    assert_eq!(scan.evaluate_direct::<F>(&setup).unwrap(), oracle.total);
    assert_a_role_split(&scan, &setup, oracle);
}

#[test]
fn direct_scan_with_small_modulus_matches_full_setup_on_trimmed_shared_matrix() {
    use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};

    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let sm_key = SmallModulusMatrixKey {
        prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
        ring_dimension: role_dims.d_a(),
        rows: 4,
        cols: 16,
    };
    // Group 0 has a small-modulus A matrix of 4 * 16 * 128 = 8,192 field elements,
    // strictly larger than B (2 * 3 * 64 = 384) and D (2 * 4 * 64 = 512).
    let (mut g0, w0) = test_group_plan(
        0..2,
        3,
        16,
        4,
        2,
        vec![test_scalar(2), test_scalar(3)],
        vec![test_scalar(5), test_scalar(7), test_scalar(11)],
        (0..16).map(|i| test_scalar(13 + i as u128)).collect(),
        vec![
            test_scalar(31),
            test_scalar(37),
            test_scalar(41),
            test_scalar(43),
        ],
        vec![test_scalar(47), test_scalar(53)],
    );
    g0.set_small_modulus_for_test(Some(sm_key));
    let (g1, w1) = test_group_plan(
        2..4,
        2,
        2,
        1,
        1,
        vec![test_scalar(59), test_scalar(61)],
        vec![test_scalar(67), test_scalar(71)],
        vec![test_scalar(73), test_scalar(79)],
        vec![test_scalar(83)],
        vec![test_scalar(89)],
    );

    let scan = finalize_test_plan(2, 4, vec![(g0, w0), (g1, w1)], role_dims);
    let sm_fields = sm_key.rows * sm_key.cols * sm_key.ring_dimension;
    // Shared plan projection geometry stays unchanged for Stage 3 callers.
    assert_eq!(
        scan.plan().projection_geometry().natural_field_len(),
        sm_fields
    );
    let trimmed_fields = scan
        .shared_required_field_len()
        .expect("verifier shared direct required len");
    assert_eq!(trimmed_fields, 2 * 4 * role_dims.d_d());
    assert!(trimmed_fields < sm_fields);

    let seed = akita_types::AkitaSetupSeed::shake256_paged_v1([0x42; 32]);
    let full_shared = akita_types::derive_public_matrix_prefix::<F>(sm_fields, &seed);
    let trimmed_shared = akita_types::derive_public_matrix_prefix::<F>(trimmed_fields, &seed);
    assert_eq!(
        trimmed_shared.as_field_slice(),
        &full_shared.as_field_slice()[..trimmed_fields]
    );

    let full_setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: sm_fields,
            setup_seed: seed.clone(),
        },
        full_shared,
    )
    .with_small_modulus_matrices(&[sm_key])
    .expect("full small-modulus setup");
    let trimmed_setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: trimmed_fields,
            setup_seed: seed.clone(),
        },
        trimmed_shared,
    )
    .with_centered_small_modulus_matrices(&[sm_key])
    .expect("trimmed small-modulus setup");

    let expected = scan
        .evaluate_direct_stored_reference::<F>(&full_setup)
        .expect("stored reference scan");
    let got = scan
        .evaluate_direct::<F>(&trimmed_setup)
        .expect("trimmed scan");
    assert_eq!(got, expected);

    // One ring shorter than the trimmed live prefix must still be refused.
    let short_fields = trimmed_fields - role_dims.d_d();
    let short_setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: short_fields,
            setup_seed: seed.clone(),
        },
        akita_types::derive_public_matrix_prefix::<F>(short_fields, &seed),
    )
    .with_centered_small_modulus_matrices(&[sm_key])
    .expect("short setup");
    assert!(matches!(
        scan.evaluate_direct::<F>(&short_setup),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn streaming_shared_tail_and_small_modulus_scan_matches_materialized() {
    use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};

    // Use a multi-page D footprint (> 3 * 4096 = 12,288 field elements) so
    // streaming exercises non-page-aligned head, SIMD multi-page batches, and
    // partial tail pages alongside a streaming small-modulus matrix.
    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    // 2 * 220 * 64 = 28,160 field elements (~6.875 SHAKE256 pages).
    let d_rows = 2;
    let d_cols = 220;
    let sm_key = SmallModulusMatrixKey {
        prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
        ring_dimension: role_dims.d_a(),
        rows: 2,
        cols: 70, // 2 * 70 * 128 = 17,920 field elements (> 4 pages)
    };
    let (mut g0, w0) = test_group_plan(
        0..150,
        40,
        70,
        2,
        2,
        (0..150).map(|i| test_scalar(3 + i as u128)).collect(),
        (0..40).map(|i| test_scalar(201 + i as u128)).collect(),
        (0..70).map(|i| test_scalar(301 + i as u128)).collect(),
        vec![test_scalar(401), test_scalar(403)],
        vec![test_scalar(409), test_scalar(419)],
    );
    g0.set_small_modulus_for_test(Some(sm_key));
    let (g1, w1) = test_group_plan(
        150..d_cols,
        20,
        10,
        1,
        1,
        (0..(d_cols - 150))
            .map(|i| test_scalar(501 + i as u128))
            .collect(),
        (0..20).map(|i| test_scalar(601 + i as u128)).collect(),
        (0..10).map(|i| test_scalar(701 + i as u128)).collect(),
        vec![test_scalar(809)],
        vec![test_scalar(811)],
    );

    let multi_scan = finalize_test_plan(d_rows, d_cols, vec![(g0, w0), (g1, w1)], role_dims);
    let total_fields = multi_scan.plan().projection_geometry().natural_field_len();
    assert_eq!(total_fields, d_rows * d_cols * role_dims.d_d());

    let seed = akita_types::AkitaSetupSeed::shake256_paged_v1([0x77; 32]);
    let full_shared = akita_types::derive_public_matrix_prefix::<F>(total_fields, &seed);
    let materialized = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: total_fields,
            setup_seed: seed.clone(),
        },
        full_shared.clone(),
    )
    .with_small_modulus_matrices(&[sm_key])
    .expect("materialized full setup");
    let expected = multi_scan
        .evaluate_direct_stored_reference::<F>(&materialized)
        .expect("stored reference scan");

    // Test both page-aligned (4096) and non-page-aligned (64, 4160, 8256)
    // materialized prefix splits.
    for prefix_fields in [64usize, 4096, 4160, 8256] {
        let prefix_shared =
            FlatMatrix::from_flat_data(full_shared.as_field_slice()[..prefix_fields].to_vec());
        let streaming = AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 0,
                max_num_batched_polys: 2,
                num_field_elements: total_fields,
                setup_seed: seed.clone(),
            },
            prefix_shared,
        )
        .expect("streaming setup")
        .with_streaming_small_modulus_matrices(&[sm_key])
        .expect("streaming small-modulus");
        assert!(streaming.is_streaming_shared());
        assert_eq!(streaming.shared_matrix_capacity(), total_fields);
        let got = multi_scan
            .evaluate_direct::<F>(&streaming)
            .expect("streaming scan");
        assert_eq!(got, expected, "prefix_fields={prefix_fields}");
    }

    // Streaming setup whose logical capacity is shorter than `total_fields` must be refused.
    let short_streaming = AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: total_fields - role_dims.d_d(),
            setup_seed: seed.clone(),
        },
        FlatMatrix::from_flat_data(full_shared.as_field_slice()[..4096].to_vec()),
    )
    .expect("short streaming setup")
    .with_streaming_small_modulus_matrices(&[sm_key])
    .expect("short streaming small-modulus");
    assert!(matches!(
        multi_scan.evaluate_direct::<F>(&short_streaming),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn fused_scan_refuses_segment_or_partition_exceeding_required_footprint() {
    let role_dims = CommitmentRingDims {
        inner: 64,
        outer: 64,
        opening: 64,
    };
    let (g0, w0) = test_group_plan(
        0..2,
        2,
        2,
        1,
        1,
        vec![test_scalar(2), test_scalar(3)],
        vec![test_scalar(5), test_scalar(7)],
        vec![test_scalar(11), test_scalar(13)],
        vec![test_scalar(17)],
        vec![test_scalar(19)],
    );
    let (g1, w1) = test_group_plan(
        2..4,
        2,
        2,
        1,
        1,
        vec![test_scalar(23), test_scalar(29)],
        vec![test_scalar(31), test_scalar(37)],
        vec![test_scalar(41), test_scalar(43)],
        vec![test_scalar(47)],
        vec![test_scalar(53)],
    );

    let mut scan = finalize_test_plan(2, 4, vec![(g0, w0), (g1, w1)], role_dims);
    let required_fields = scan.shared_required_field_len().expect("shared len");
    let required_rings = required_fields / role_dims.d_d();
    let seed = akita_types::AkitaSetupSeed::shake256_paged_v1([0x55; 32]);
    let shared = akita_types::derive_public_matrix_prefix::<F>(required_fields, &seed);
    let materialized = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: required_fields,
            setup_seed: seed.clone(),
        },
        shared.clone(),
    );
    let streaming = AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 2,
            num_field_elements: required_fields,
            setup_seed: seed,
        },
        FlatMatrix::from_flat_data(shared.as_field_slice()[..role_dims.d_d()].to_vec()),
    )
    .expect("streaming setup");

    // Control: valid segments evaluate identically on materialized and streaming setups.
    let ok_mat = scan.evaluate_direct::<F>(&materialized).expect("valid mat");
    let ok_str = scan.evaluate_direct::<F>(&streaming).expect("valid str");
    assert_eq!(ok_mat, ok_str);

    // Extending a segment past `required_rings` must return `InvalidSetup`, never clip.
    let saved_hi = scan.partitions[0]
        .segments
        .last()
        .expect("at least one segment")
        .hi;
    scan.partitions[0].segments.last_mut().expect("segment").hi = required_rings + 1;
    assert!(matches!(
        scan.evaluate_direct::<F>(&materialized),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(
        scan.evaluate_direct::<F>(&streaming),
        Err(AkitaError::InvalidSetup(_))
    ));
    scan.partitions[0].segments.last_mut().expect("segment").hi = saved_hi;

    // A partition declaring `required > shared_direct_required_rings` must also be refused.
    scan.partitions[0].required = required_rings + 1;
    assert!(matches!(
        scan.evaluate_direct::<F>(&materialized),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(
        scan.evaluate_direct::<F>(&streaming),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn synthetic_256_and_1024_shapes_match_stored_reference() {
    use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};

    // Synthetic two-group shape (not a stored catalog artifact): two field
    // groups exercising the streaming tail against the independent serial
    // reference.
    let dims_256 = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let d_rows_256 = 2usize;
    let d_cols_256 = 4096usize; // 2 * 4096 * 64 = 524,288 field elements (128 pages)
    let (g0_256, w0_256) = test_group_plan(
        0..3072,
        128,
        256,
        4,
        2,
        (0..3072).map(|i| test_scalar(3 + i as u128)).collect(),
        (0..128).map(|i| test_scalar(5001 + i as u128)).collect(),
        (0..256).map(|i| test_scalar(6001 + i as u128)).collect(),
        (0..4).map(|i| test_scalar(7001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(7101 + i as u128)).collect(),
    );
    let (g1_256, w1_256) = test_group_plan(
        3072..d_cols_256,
        32,
        32,
        2,
        1,
        (0..(d_cols_256 - 3072))
            .map(|i| test_scalar(8001 + i as u128))
            .collect(),
        (0..32).map(|i| test_scalar(9501 + i as u128)).collect(),
        (0..32).map(|i| test_scalar(9601 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(9701 + i as u128)).collect(),
        vec![test_scalar(9801)],
    );
    let scan_256 = finalize_test_plan(
        d_rows_256,
        d_cols_256,
        vec![(g0_256, w0_256), (g1_256, w1_256)],
        dims_256,
    );
    let fields_256 = scan_256.shared_required_field_len().expect("256 len");
    assert_eq!(
        fields_256,
        scan_256.plan().projection_geometry().natural_field_len()
    );
    let seed_256 = akita_types::AkitaSetupSeed::shake256_paged_v1([0x25; 32]);
    let full_shared_256 = akita_types::derive_public_matrix_prefix::<F>(fields_256, &seed_256);
    let old_setup_256 = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 25,
            max_num_batched_polys: 2,
            num_field_elements: fields_256,
            setup_seed: seed_256.clone(),
        },
        full_shared_256.clone(),
    );
    let ref_256 = scan_256
        .evaluate_direct_stored_reference::<F>(&old_setup_256)
        .expect("256 stored reference");
    let prefix_256 = 65_536usize; // 16 pages materialized, 112 pages streamed
    let stream_setup_256 =
        AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 25,
                max_num_batched_polys: 2,
                num_field_elements: fields_256,
                setup_seed: seed_256,
            },
            FlatMatrix::from_flat_data(full_shared_256.as_field_slice()[..prefix_256].to_vec()),
        )
        .expect("256 streaming setup");
    assert_eq!(
        scan_256
            .evaluate_direct::<F>(&stream_setup_256)
            .expect("256 streaming scan"),
        ref_256
    );

    // Mixed shape: a small-modulus group (q=8,404,993, d=512, 4x1024 = 2,097,152
    // elements) plus a field group; the verifier's shared-matrix trim cuts
    // 2,097,152 -> 1,179,648 (-224 pages).
    let dims_1024 = CommitmentRingDims {
        inner: 512,
        outer: 64,
        opening: 64,
    };
    let sm_key_1024 = SmallModulusMatrixKey {
        prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
        ring_dimension: 512,
        rows: 4,
        cols: 1024,
    };
    let d_rows_1024 = 2usize;
    let d_cols_1024 = 9216usize; // 2 * 9216 * 64 = 1,179,648 field elements (288 pages)
    let (mut g0_1024, w0_1024) = test_group_plan(
        0..8192,
        128,
        1024,
        4,
        2,
        (0..8192).map(|i| test_scalar(11 + i as u128)).collect(),
        (0..128).map(|i| test_scalar(20_001 + i as u128)).collect(),
        (0..1024).map(|i| test_scalar(21_001 + i as u128)).collect(),
        (0..4).map(|i| test_scalar(23_001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(23_101 + i as u128)).collect(),
    );
    g0_1024.set_small_modulus_for_test(Some(sm_key_1024));
    let (g1_1024, w1_1024) = test_group_plan(
        8192..d_cols_1024,
        64,
        128,
        2,
        1,
        (0..(d_cols_1024 - 8192))
            .map(|i| test_scalar(30_001 + i as u128))
            .collect(),
        (0..64).map(|i| test_scalar(35_001 + i as u128)).collect(),
        (0..128).map(|i| test_scalar(36_001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(37_001 + i as u128)).collect(),
        vec![test_scalar(38_001)],
    );
    let scan_1024 = finalize_test_plan(
        d_rows_1024,
        d_cols_1024,
        vec![(g0_1024, w0_1024), (g1_1024, w1_1024)],
        dims_1024,
    );
    let untrimmed_1024 = scan_1024.plan().projection_geometry().natural_field_len();
    let trimmed_1024 = scan_1024.shared_required_field_len().expect("1024 len");
    assert_eq!(untrimmed_1024, 2_097_152);
    assert_eq!(trimmed_1024, 1_179_648);

    let seed_1024 = akita_types::AkitaSetupSeed::shake256_paged_v1([0x10; 32]);
    let full_shared_1024 =
        akita_types::derive_public_matrix_prefix::<F>(untrimmed_1024, &seed_1024);
    let old_setup_1024 = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 27,
            max_num_batched_polys: 2,
            num_field_elements: untrimmed_1024,
            setup_seed: seed_1024.clone(),
        },
        full_shared_1024.clone(),
    )
    .with_small_modulus_matrices(&[sm_key_1024])
    .expect("1024 full stored setup");
    let ref_1024 = scan_1024
        .evaluate_direct_stored_reference::<F>(&old_setup_1024)
        .expect("1024 stored reference");

    let trimmed_setup_1024 = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 27,
            max_num_batched_polys: 2,
            num_field_elements: trimmed_1024,
            setup_seed: seed_1024.clone(),
        },
        FlatMatrix::from_flat_data(full_shared_1024.as_field_slice()[..trimmed_1024].to_vec()),
    )
    .with_centered_small_modulus_matrices(&[sm_key_1024])
    .expect("1024 trimmed centered setup");
    assert_eq!(
        scan_1024
            .evaluate_direct::<F>(&trimmed_setup_1024)
            .expect("1024 trimmed centered scan"),
        ref_1024
    );

    let prefix_1024 = 262_144usize; // 64 pages materialized, 224 pages streamed
    let stream_setup_1024 =
        AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 27,
                max_num_batched_polys: 2,
                num_field_elements: trimmed_1024,
                setup_seed: seed_1024,
            },
            FlatMatrix::from_flat_data(full_shared_1024.as_field_slice()[..prefix_1024].to_vec()),
        )
        .expect("1024 streaming setup")
        .with_streaming_small_modulus_matrices(&[sm_key_1024])
        .expect("1024 streaming small-modulus");
    assert_eq!(
        scan_1024
            .evaluate_direct::<F>(&stream_setup_1024)
            .expect("1024 streaming scan"),
        ref_1024
    );
}

#[test]
fn single_group_streaming_matches_stored_reference_and_refuses_oob_segment() {
    use akita_params::sis::{SmallCommitPrime, SmallModulusMatrixKey};

    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let d_rows = 2usize;
    let d_cols = 200usize; // 2 * 200 * 64 = 25,600 field elements (> 6 pages)
    let (g0, w0) = test_group_plan(
        0..d_cols,
        32,
        40,
        2,
        2,
        (0..d_cols).map(|i| test_scalar(3 + i as u128)).collect(),
        (0..32).map(|i| test_scalar(1_001 + i as u128)).collect(),
        (0..40).map(|i| test_scalar(2_001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(3_001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(3_101 + i as u128)).collect(),
    );
    let mut scan = finalize_test_plan(d_rows, d_cols, vec![(g0, w0)], role_dims);
    let required_fields = scan.shared_required_field_len().expect("shared len");
    let required_rings = required_fields / role_dims.d_d();
    assert_eq!(
        required_fields,
        scan.plan().projection_geometry().natural_field_len()
    );
    let seed = akita_types::AkitaSetupSeed::shake256_paged_v1([0x71; 32]);
    let full_shared = akita_types::derive_public_matrix_prefix::<F>(required_fields, &seed);
    let full_setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 12,
            max_num_batched_polys: 1,
            num_field_elements: required_fields,
            setup_seed: seed.clone(),
        },
        full_shared.clone(),
    );
    let ref_eval = scan
        .evaluate_direct_stored_reference::<F>(&full_setup)
        .expect("single-group stored reference");

    let prefix_fields = 4_096usize; // 1 page materialized, rest streamed
    let stream_setup = AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 12,
            max_num_batched_polys: 1,
            num_field_elements: required_fields,
            setup_seed: seed.clone(),
        },
        FlatMatrix::from_flat_data(full_shared.as_field_slice()[..prefix_fields].to_vec()),
    )
    .expect("single-group streaming setup");
    assert_eq!(
        scan.evaluate_direct::<F>(&stream_setup)
            .expect("single-group streaming scan"),
        ref_eval
    );
    let alpha = test_scalar(3);
    let oracle = scan
        .evaluate_direct_by_rows::<F>(
            &full_setup,
            &scalar_powers(alpha, role_dims.d_a()),
            &scalar_powers(alpha, role_dims.d_b()),
            &scalar_powers(alpha, role_dims.d_d()),
            role_dims.d_a(),
        )
        .unwrap();
    assert_eq!(oracle.total, ref_eval);
    assert_a_role_split(&scan, &stream_setup, oracle);
    assert_a_role_split(&scan, &full_setup, oracle);

    // Out-of-range segment must be refused on single-group materialized and streaming paths.
    let saved_hi = scan.partitions[0].segments.last().expect("segment").hi;
    scan.partitions[0].segments.last_mut().expect("segment").hi = required_rings + 1;
    assert!(matches!(
        scan.evaluate_direct::<F>(&full_setup),
        Err(AkitaError::InvalidSetup(_))
    ));
    assert!(matches!(
        scan.evaluate_direct::<F>(&stream_setup),
        Err(AkitaError::InvalidSetup(_))
    ));
    scan.partitions[0].segments.last_mut().expect("segment").hi = saved_hi;

    // Single-group small-modulus streaming setup must also match the stored reference.
    let sm_key = SmallModulusMatrixKey {
        prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
        ring_dimension: role_dims.d_a(),
        rows: 2,
        cols: 64,
    };
    let (mut g0_sm, w0_sm) = test_group_plan(
        0..100,
        16,
        64,
        2,
        2,
        (0..100).map(|i| test_scalar(5 + i as u128)).collect(),
        (0..16).map(|i| test_scalar(4_001 + i as u128)).collect(),
        (0..64).map(|i| test_scalar(5_001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(6_001 + i as u128)).collect(),
        (0..2).map(|i| test_scalar(6_101 + i as u128)).collect(),
    );
    g0_sm.set_small_modulus_for_test(Some(sm_key));
    let sm_scan = finalize_test_plan(2, 100, vec![(g0_sm, w0_sm)], role_dims);
    let untrimmed_sm = sm_scan.plan().projection_geometry().natural_field_len();
    let trimmed_sm = sm_scan.shared_required_field_len().expect("trimmed sm len");
    assert!(trimmed_sm < untrimmed_sm);
    let full_shared_sm = akita_types::derive_public_matrix_prefix::<F>(untrimmed_sm, &seed);
    let full_sm_setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 12,
            max_num_batched_polys: 1,
            num_field_elements: untrimmed_sm,
            setup_seed: seed.clone(),
        },
        full_shared_sm.clone(),
    )
    .with_small_modulus_matrices(&[sm_key])
    .expect("full small-modulus setup");
    let sm_ref = sm_scan
        .evaluate_direct_stored_reference::<F>(&full_sm_setup)
        .expect("single-group sm stored reference");
    let sm_stream = AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 12,
            max_num_batched_polys: 1,
            num_field_elements: trimmed_sm,
            setup_seed: seed,
        },
        FlatMatrix::from_flat_data(full_shared_sm.as_field_slice()[..4_096].to_vec()),
    )
    .expect("sm streaming setup")
    .with_streaming_small_modulus_matrices(&[sm_key])
    .expect("sm streaming matrix");
    assert_eq!(
        sm_scan
            .evaluate_direct::<F>(&sm_stream)
            .expect("single-group sm streaming scan"),
        sm_ref
    );
}

/// Scans of different footprints, functionals and splits evaluated in one
/// batch return what each returns alone.
#[test]
fn batched_scans_match_each_scan_alone() {
    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let (inputs, groups, layout, lifted_plan, _, relation_point, fold_gadget) =
        structured_weight_fixture_with_outgoing(5, &[2, 2, 1], role_dims, 32);
    let mixed_plan = || {
        SetupContributionPlan::prepare::<F>(
            &inputs.level_params,
            &inputs.opening_batch,
            1,
            inputs.eq_tau1.clone(),
            &layout,
            &groups,
            PreparedRelationAddress::new(&relation_point).unwrap(),
            Some(&fold_gadget),
            lifted_plan.relation_address_geometry(),
        )
        .unwrap()
    };
    let reduced = |plan: SetupContributionPlan<F>, seed: u128| {
        let geometry = plan.relation_address_geometry();
        let point = (0..geometry.relation_coefficient_variable_count())
            .map(|index| test_scalar(seed + index as u128))
            .collect::<Vec<_>>();
        DirectScan::new(
            plan,
            PreparedCoefficientFunctional::reduced_evaluation(test_scalar(seed), &point, geometry)
                .unwrap(),
        )
        .unwrap()
    };
    let HeterogeneousSetupFixture {
        inputs: heterogeneous_inputs,
        groups: heterogeneous_groups,
        witness_layout,
        relation_address_geometry,
        relation_point: heterogeneous_point,
        fold_gadget: heterogeneous_gadget,
    } = heterogeneous_setup_fixture();
    let heterogeneous_plan = || {
        SetupContributionPlan::prepare::<F>(
            &heterogeneous_inputs.level_params,
            &heterogeneous_inputs.opening_batch,
            1,
            heterogeneous_inputs.eq_tau1.clone(),
            &witness_layout,
            &heterogeneous_groups,
            PreparedRelationAddress::new(&heterogeneous_point).unwrap(),
            Some(&heterogeneous_gadget),
            relation_address_geometry,
        )
        .unwrap()
    };
    let scans = [
        reduced(mixed_plan(), 401),
        DirectScan::new(
            mixed_plan(),
            PreparedCoefficientFunctional::lifted_power(test_scalar(11)),
        )
        .unwrap(),
        reduced(heterogeneous_plan(), 1701),
        DirectScan::new(
            heterogeneous_plan(),
            PreparedCoefficientFunctional::lifted_power(test_scalar(29)),
        )
        .unwrap(),
    ];
    let setup_coefficients = scans
        .iter()
        .map(|scan| scan.plan().required() * scan.plan().projection_geometry().base_ring_dim())
        .max()
        .unwrap();
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: setup_coefficients,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data(
            (0..setup_coefficients)
                .map(|index| test_scalar(907 + index as u128))
                .collect(),
        ),
    );
    let requests = scans
        .iter()
        .flat_map(|scan| [(scan, ScanSplit::ARole), (scan, ScanSplit::Total)])
        .collect::<Vec<_>>();
    let batch = evaluate_scans::<F, F>(&requests, &setup).unwrap();
    assert_eq!(batch.len(), requests.len());
    for (&(scan, split), sums) in requests.iter().zip(&batch) {
        match split {
            ScanSplit::ARole => {
                let (total, a_role) = scan.evaluate_direct_with_a_role::<F>(&setup).unwrap();
                assert_eq!((sums.total(), sums.a_role), (total, a_role));
                assert!(!a_role.is_zero());
            }
            ScanSplit::Total => {
                assert_eq!(sums.total(), scan.evaluate_direct::<F>(&setup).unwrap());
                assert!(sums.a_role.is_zero());
            }
        }
    }
    // Footprints that end inside different windows.
    let footprints = scans
        .iter()
        .map(|scan| scan.plan().required() * scan.plan().projection_geometry().base_ring_dim())
        .collect::<std::collections::BTreeSet<_>>();
    assert!(footprints.len() > 1, "{footprints:?}");
}

/// A lifted scan of `d_cols` physical D columns at `role_dims`, with A and B
/// terms on its first group, for the batch tests below.
fn synthetic_scan(d_cols: usize, role_dims: CommitmentRingDims, seed: u128) -> DirectScan<F> {
    let (group, weights) = test_group_plan(
        0..d_cols,
        12,
        10,
        2,
        2,
        (0..d_cols).map(|i| test_scalar(seed + i as u128)).collect(),
        (0..12)
            .map(|i| test_scalar(seed + 1_000 + i as u128))
            .collect(),
        (0..10)
            .map(|i| test_scalar(seed + 2_000 + i as u128))
            .collect(),
        vec![test_scalar(seed + 3_001), test_scalar(seed + 3_003)],
        vec![test_scalar(seed + 3_007), test_scalar(seed + 3_011)],
    );
    finalize_test_plan(2, d_cols, vec![(group, weights)], role_dims)
}

fn seed_derived_setup(fields: usize, materialized: usize) -> AkitaExpandedSetup<F> {
    let seed = akita_types::AkitaSetupSeed::shake256_paged_v1([0x5a; 32]);
    let full = akita_types::derive_public_matrix_prefix::<F>(fields, &seed);
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: 0,
        max_num_batched_polys: 1,
        num_field_elements: fields,
        setup_seed: seed,
    };
    if materialized == fields {
        AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, full)
    } else {
        AkitaExpandedSetup::from_trusted_seed_derived_prefix_streaming_unchecked(
            descriptor,
            FlatMatrix::from_flat_data(full.as_field_slice()[..materialized].to_vec()),
        )
        .expect("streaming setup")
    }
}

fn scan_fields(scan: &DirectScan<F>) -> usize {
    scan.plan().projection_geometry().natural_field_len()
}

/// Scans in windows of a few rings, with a partial last window and
/// footprints that end inside a window, sum what the independent stored
/// reference sums.
#[test]
fn small_windows_match_the_stored_reference() {
    let role_dims = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let scans = [
        synthetic_scan(37, role_dims, 101),
        synthetic_scan(23, role_dims, 701),
    ];
    let fields = scans.iter().map(scan_fields).max().unwrap();
    let setup = seed_derived_setup(fields, fields);
    let expected = scans
        .iter()
        .map(|scan| scan.evaluate_direct_stored_reference::<F>(&setup).unwrap())
        .collect::<Vec<_>>();
    for split in [ScanSplit::Total, ScanSplit::ARole] {
        let prepared = scans
            .iter()
            .map(|scan| scan.prepare(&setup, split).unwrap())
            .collect::<Vec<_>>();
        let ranged = prepared
            .iter()
            .map(|scan| match scan {
                super::super::scan::PreparedScan::Rings(scan) => scan.as_ref(),
                super::super::scan::PreparedScan::Evaluated(_) => {
                    panic!("a materialized scan is ranged")
                }
            })
            .collect::<Vec<_>>();
        // Three-ring windows end the pass in a partial window.
        assert!(!fields.is_multiple_of(3 * 64));
        for window_fields in [2 * 64, 3 * 64] {
            let sums = super::super::scan::evaluate_windows(&ranged, window_fields).unwrap();
            for (sums, expected) in sums.iter().zip(&expected) {
                assert_eq!(sums.total(), *expected, "{split:?} window {window_fields}");
                assert_eq!(sums.a_role.is_zero(), split == ScanSplit::Total);
            }
        }
    }
}

/// One batch holding a footprint past the materialized prefix between two
/// materialized scans, and a ring-32 plan beside ring-64 plans, returns each
/// scan's stored-reference value.
#[cfg(feature = "projected-l2")]
#[test]
fn batch_mixes_streamed_and_ring32_scans() {
    let ring64 = CommitmentRingDims {
        inner: 128,
        outer: 64,
        opening: 64,
    };
    let ring32 = CommitmentRingDims {
        inner: 64,
        outer: 32,
        opening: 32,
    };
    let scans = [
        synthetic_scan(20, ring64, 101),
        synthetic_scan(220, ring64, 1_301),
        synthetic_scan(30, ring32, 2_501),
    ];
    assert_eq!(scans[2].plan().projection_geometry().base_ring_dim(), 32);
    let fields = scans.iter().map(scan_fields).max().unwrap();
    let materialized = scan_fields(&scans[0]).max(scan_fields(&scans[2]));
    assert!(materialized < scan_fields(&scans[1]));
    let full = seed_derived_setup(fields, fields);
    let streaming = seed_derived_setup(fields, materialized);
    assert!(streaming.is_streaming_shared());
    let expected = scans
        .iter()
        .map(|scan| scan.evaluate_direct_stored_reference::<F>(&full).unwrap())
        .collect::<Vec<_>>();
    let requests = scans
        .iter()
        .map(|scan| (scan, ScanSplit::Total))
        .chain(scans.iter().map(|scan| (scan, ScanSplit::ARole)))
        .collect::<Vec<_>>();
    for setup in [&full, &streaming] {
        let sums = evaluate_scans::<F, F>(&requests, setup).unwrap();
        for ((scan_index, sums), (_, split)) in (0..scans.len()).cycle().zip(&sums).zip(&requests) {
            assert_eq!(
                sums.total(),
                expected[scan_index],
                "scan {scan_index} {split:?}"
            );
        }
    }
}
