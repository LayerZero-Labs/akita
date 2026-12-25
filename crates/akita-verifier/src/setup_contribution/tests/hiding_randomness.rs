use super::*;

const OUTER_BLINDING: usize = 3;
const EVAL_BLINDING: usize = 2;

/// Builds a relation point from its bit count and the witness layout.
type RelationPointFn<'a> = &'a dyn Fn(usize, &WitnessLayout) -> Vec<F>;

/// A multi-claim unsliced group with B and D hiding randomness, its witness
/// layout, and its setup plan at `relation_point` (or a generic point).
fn multi_claim_hiding_plan(
    relation_point: Option<RelationPointFn<'_>>,
) -> (SetupContributionPlan<F>, WitnessLayout) {
    let num_claims = 2;
    let num_live_blocks = 2;
    let depth_open = 2;
    let depth_commit = 2;
    let depth_fold = 2;
    let num_positions_per_block = 8;
    let n_a = 2;
    let n_b = 2;
    let n_d = 2;
    let log_basis = 4;
    let z_len = num_positions_per_block * depth_commit * depth_fold * TEST_D;
    let e_len = num_claims * depth_open * num_live_blocks * TEST_D;
    let t_len = n_a * num_claims * depth_commit * num_live_blocks * TEST_D;
    let unit = WitnessUnitLayout::new_for_test(
        0,
        0,
        0,
        num_live_blocks,
        0..z_len,
        z_len..z_len + e_len,
        akita_params::RelationRowGeometry::native(TEST_D).unwrap(),
        z_len + e_len..z_len + e_len + t_len,
    );
    let mut cursor = z_len + e_len + t_len;
    let r_rows = (0..n_d)
        .map(|_| {
            let range = cursor..cursor + depth_fold * TEST_D;
            cursor = range.end;
            WitnessQuotientRowLayout::new_for_test(
                akita_params::RelationRowGeometry::native(TEST_D).unwrap(),
                range,
            )
        })
        .collect();
    let outer_span = cursor..cursor + OUTER_BLINDING * TEST_D;
    let opening_span = outer_span.end..outer_span.end + EVAL_BLINDING * TEST_D;
    let layout = WitnessLayout::new_for_test(vec![unit], r_rows, depth_fold)
        .with_blinding_for_test(vec![(0, outer_span)], opening_span);

    let tau1 = (0..4)
        .map(|idx| test_scalar(31 + idx as u128))
        .collect::<Vec<_>>();
    let mut inputs = test_inputs(
        n_a,
        n_b,
        n_d,
        num_claims,
        num_live_blocks,
        num_positions_per_block,
        depth_open,
        depth_commit,
        depth_fold,
        log_basis,
        EqPolynomial::evals(&tau1).unwrap(),
    );
    let lp = &mut inputs.level_params;
    let geometry = akita_params::CommitmentSliceGeometry::try_new(
        akita_params::CommitmentSliceCount::ONE,
        num_live_blocks,
        num_claims,
        n_a,
        depth_commit,
        TEST_D,
        TEST_D,
    )
    .unwrap()
    .with_blinding_cols(OUTER_BLINDING)
    .unwrap();
    let outer = lp.outer().matrix;
    lp.own_group_mut().profile.blinding_cols = OUTER_BLINDING;
    lp.own_group_mut().profile.outer.matrix = akita_params::OuterCommitMatrixParams::new_unchecked(
        outer.security_policy(),
        outer.sis_table_key().unwrap().table_digest,
        outer.sis_modulus_profile(),
        outer.output_rank(),
        geometry.physical_input_width(),
        outer.sis_table_key().unwrap().coeff_linf_bound,
        TEST_D,
    );
    let open = lp.open().matrix;
    lp.eval_blinding_cols = EVAL_BLINDING;
    lp.open_matrix = akita_params::OpenCommitMatrixParams::new_unchecked(
        open.security_policy(),
        open.sis_table_key().unwrap().table_digest,
        open.sis_modulus_profile(),
        open.output_rank(),
        num_claims * num_live_blocks * depth_open + EVAL_BLINDING,
        open.sis_table_key().unwrap().coeff_linf_bound,
        TEST_D,
    );
    let fold_gadget = gadget_row_scalars::<F>(depth_fold, log_basis);
    let relation_address_geometry = akita_params::RelationAddressGeometry::new(
        CommitmentRingDims::uniform(TEST_D),
        TEST_D,
        layout.live_coeff_len(),
    )
    .unwrap();
    let bits = relation_address_geometry.relation_lane_variable_count();
    let point = relation_point.map_or_else(
        || {
            (0..bits)
                .map(|idx| test_scalar(101 + idx as u128))
                .collect::<Vec<_>>()
        },
        |point| point(bits, &layout),
    );
    let groups = vec![SetupContributionGroupInputs {
        group_id: 0,
        num_claims,
        depth_fold,
        a_row_start: 1,
        b_row_start: 1 + n_a,
    }];
    let plan = SetupContributionPlan::prepare::<F>(
        &inputs.level_params,
        &inputs.opening_batch,
        1,
        inputs.eq_tau1.clone(),
        &layout,
        &groups,
        PreparedRelationAddress::new(&point).unwrap(),
        Some(&fold_gadget),
        relation_address_geometry,
    )
    .unwrap();
    (plan, layout)
}

/// A multi-claim unsliced group with B and D hiding randomness: the Stage-3
/// setup-index MLE, built from compacted message tensors plus the randomness
/// tensors, matches the dense setup-index weights.
#[test]
fn multi_claim_hiding_randomness_setup_index_mle_matches_dense_weights() {
    let (plan, _) = multi_claim_hiding_plan(None);
    let group = &plan.groups()[0];
    assert_eq!(group.physical_b().randomness_tensors().len(), 1);
    assert_eq!(
        group.d_column_len(),
        group.d_col_range().len() + EVAL_BLINDING
    );

    let alpha = test_scalar(3);
    let setup_idx_bits = plan.required().next_power_of_two().trailing_zeros() as usize;
    let rho_setup_idx = (0..setup_idx_bits)
        .map(|index| test_scalar(1301 + index as u128))
        .collect::<Vec<_>>();
    let dense_mle = plan
        .materialize_setup_index_weights(alpha)
        .unwrap()
        .into_iter()
        .enumerate()
        .fold(F::zero(), |acc, (index, weight)| {
            acc + eq_eval_at_index(&rho_setup_idx, index) * weight
        });
    assert_eq!(
        SetupIndexWeightMle::new(&plan)
            .unwrap()
            .evaluate(&rho_setup_idx, alpha)
            .unwrap(),
        dense_mle
    );
}

/// Shifting one witness digit by `delta` moves the relation residual by
/// `W(p) * delta`, where `W(p)` is that address's relation weight. At the
/// Boolean relation point of a randomness ring's lane, the setup contribution
/// is exactly that lane's setup weight, so a nonzero contribution means one
/// shifted randomness digit (B, and separately D) changes the residual.
#[test]
fn shifting_one_randomness_digit_changes_the_relation_residual() {
    let lane_point = |span_start: fn(&WitnessLayout) -> usize| {
        move |bits: usize, layout: &WitnessLayout| -> Vec<F> {
            let lane = span_start(layout) / TEST_D;
            let point = (0..bits)
                .map(|bit| {
                    if (lane >> bit) & 1 == 1 {
                        F::one()
                    } else {
                        F::zero()
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(eq_eval_at_index(&point, lane), F::one());
            point
        }
    };
    let b_point = lane_point(|layout| layout.randomness().outer(0).start);
    let d_point = lane_point(|layout| layout.randomness().opening().start);
    for (section, point) in [("B", &b_point as RelationPointFn<'_>), ("D", &d_point)] {
        let (plan, _) = multi_claim_hiding_plan(Some(point));
        let setup_len = plan.required();
        let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 0,
                max_num_batched_polys: 0,
                num_field_elements: setup_len * TEST_D,
                setup_seed: [0u8; 32].into(),
            },
            FlatMatrix::from_flat_data(
                (0..setup_len * TEST_D)
                    .map(|idx| test_scalar(211 + idx as u128))
                    .collect(),
            ),
        );
        let scan = lifted_test_scan(plan);
        let weight = scan.evaluate_direct::<F>(&setup).unwrap();
        let alpha_pows = scalar_powers(test_scalar(3), TEST_D);
        assert_eq!(
            weight,
            scan.evaluate_direct_by_rows::<F>(
                &setup,
                &alpha_pows,
                &alpha_pows,
                &alpha_pows,
                TEST_D
            )
            .unwrap()
        );
        assert_ne!(
            weight,
            F::zero(),
            "{section} randomness carries no relation weight"
        );
    }
}

/// D randomness follows the opening columns of every group, preceding groups
/// (setup prefixes, precommitted groups) included, and fixes the D width.
#[test]
fn eval_blinding_follows_every_group_and_fixes_the_d_width() {
    let plan_with_width = |extra: usize| {
        let HeterogeneousSetupFixture {
            mut inputs,
            groups,
            relation_point,
            fold_gadget,
            ..
        } = heterogeneous_setup_fixture();
        // The fixture's two groups take D columns 0..2 and 2..3.
        let lp = &mut inputs.level_params;
        let open = lp.open().matrix;
        lp.eval_blinding_cols = EVAL_BLINDING;
        lp.open_matrix = akita_params::OpenCommitMatrixParams::new_unchecked(
            open.security_policy(),
            open.sis_table_key().unwrap().table_digest,
            open.sis_modulus_profile(),
            open.output_rank(),
            3 + EVAL_BLINDING + extra,
            open.sis_table_key().unwrap().coeff_linf_bound,
            open.ring_dimension(),
        );
        let joint_geometry = akita_params::RelationWitnessGeometry::for_evaluation_trace_execution(
            &inputs.level_params,
            &inputs.opening_batch,
        )
        .unwrap();
        let witness_layout = WitnessLayout::new(
            &inputs.level_params,
            &inputs.opening_batch,
            &joint_geometry,
            1,
            akita_params::RelationQuotientPlan::quotient_lift(2).unwrap(),
        )
        .unwrap();
        // The last H quotient row ends at 39456; aligned up to d_D = 64 that
        // is 39488 = 617 * 64, followed by 2 * 64 = 128 randomness digits.
        assert_eq!(witness_layout.randomness().opening(), 39488..39616);
        let relation_address_geometry = inputs
            .level_params
            .relation_address_geometry(
                &inputs.opening_batch,
                1,
                128,
                witness_layout.live_coeff_len(),
            )
            .unwrap();
        let point = (0..relation_address_geometry.relation_lane_variable_count())
            .map(|index| relation_point.get(index).copied().unwrap_or(test_scalar(7)))
            .collect::<Vec<_>>();
        SetupContributionPlan::prepare::<F>(
            &inputs.level_params,
            &inputs.opening_batch,
            1,
            inputs.eq_tau1.clone(),
            &witness_layout,
            &groups,
            PreparedRelationAddress::new(&point).unwrap(),
            Some(&fold_gadget),
            relation_address_geometry,
        )
    };
    let plan = plan_with_width(0).unwrap();
    assert_eq!(plan.d_physical_cols(), 3 + EVAL_BLINDING);
    let owner = plan
        .groups()
        .iter()
        .find(|group| group.d_col_range() == (2..3))
        .unwrap();
    assert_eq!(owner.d_column_len(), 1 + EVAL_BLINDING);
    assert!(plan
        .groups()
        .iter()
        .filter(|group| group.d_col_range() != (2..3))
        .all(|group| group.d_column_len() == group.d_col_range().len()));
    let alpha = test_scalar(3);
    let setup_idx_bits = plan.required().next_power_of_two().trailing_zeros() as usize;
    let rho_setup_idx = (0..setup_idx_bits)
        .map(|index| test_scalar(1301 + index as u128))
        .collect::<Vec<_>>();
    let dense_mle = plan
        .materialize_setup_index_weights(alpha)
        .unwrap()
        .into_iter()
        .enumerate()
        .fold(F::zero(), |acc, (index, weight)| {
            acc + eq_eval_at_index(&rho_setup_idx, index) * weight
        });
    assert_eq!(
        SetupIndexWeightMle::new(&plan)
            .unwrap()
            .evaluate(&rho_setup_idx, alpha)
            .unwrap(),
        dense_mle
    );
    assert!(plan_with_width(1).is_err());
}

/// Pins the randomness column offsets to hand-computed values: at the Boolean
/// relation point of one randomness lane, the B or D column weight table is
/// one-hot at that randomness column, and the dense setup weights are the D
/// row weights at that column only.
#[test]
fn blinding_cols_sit_at_hand_computed_offsets() {
    // Witness lanes of 64 coefficients: Z 8*2*2 = 32, E 2*2*2 = 8,
    // T 2*2*2*2 = 16, R 2*2 = 4, so B randomness starts at lane 60 and D
    // randomness at lane 63. B table: 2*2*2*2 = 16 message columns + 3, so
    // lane 60 is column 16 of 19. D table: 2*2*2 = 8 opening columns + 2, so
    // lane 63 is column 8 of 10.
    let one_hot = |len: usize, hot: usize| {
        (0..len)
            .map(|index| if index == hot { F::one() } else { F::zero() })
            .collect::<Vec<_>>()
    };
    let lane_point = |lane: usize| {
        move |bits: usize, _: &WitnessLayout| -> Vec<F> {
            (0..bits)
                .map(|bit| {
                    if (lane >> bit) & 1 == 1 {
                        F::one()
                    } else {
                        F::zero()
                    }
                })
                .collect()
        }
    };
    let alpha = test_scalar(3);

    let (plan, _) = multi_claim_hiding_plan(Some(&lane_point(60)));
    let group = &plan.groups()[0];
    assert_eq!(
        plan.materialize_role_tensor_weights(
            group.b_relation_ratio(),
            &group.physical_b().column_tensors(),
            group.physical_b().column_len().unwrap(),
            alpha,
        )
        .unwrap(),
        one_hot(19, 16)
    );

    let (plan, _) = multi_claim_hiding_plan(Some(&lane_point(63)));
    let group = &plan.groups()[0];
    assert_eq!(
        plan.materialize_role_tensor_weights(
            group.d_relation_ratio(),
            &group.d_column_tensors(),
            group.d_column_len(),
            alpha,
        )
        .unwrap(),
        one_hot(10, 8)
    );
    // D setup index = row * 10 + column; every other role weighs zero here.
    let mut expected = vec![F::zero(); plan.required()];
    for (row, weight) in plan.d_weights().iter().enumerate() {
        expected[row * 10 + 8] = *weight;
    }
    assert!(expected.iter().any(|weight| !weight.is_zero()));
    assert_eq!(
        plan.materialize_setup_index_weights(alpha).unwrap(),
        expected
    );
}

fn hiding_test_setup(required_rings: usize) -> (AkitaExpandedSetup<F>, usize) {
    let len = (required_rings * TEST_D).next_power_of_two();
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: len,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data((0..len).map(|idx| test_scalar(211 + idx as u128)).collect()),
    );
    (setup, len)
}

fn boolean_point(bits: usize, index: usize) -> Vec<F> {
    (0..bits)
        .map(|bit| {
            if (index >> bit) & 1 == 1 {
                F::one()
            } else {
                F::zero()
            }
        })
        .collect()
}

/// Reduced `SetupQuery::native_terms` matches reduced direct scans for both B
/// and D hiding randomness, including one-hot randomness lanes and descriptor
/// round-trips.
#[test]
fn reduced_native_setup_query_matches_direct_scan_with_hiding_randomness() {
    use akita_types::setup_claims::{
        SetupBatchStatement, SetupClaim, SetupPolynomialId, SetupQuery,
    };

    let alpha = test_scalar(3);
    let coeff_bits = TEST_D.trailing_zeros() as usize;
    let coeff_point = (0..coeff_bits)
        .map(|bit| test_scalar(401 + bit as u128))
        .collect::<Vec<_>>();
    let b_lane = |bits: usize, _: &WitnessLayout| boolean_point(bits, 60);
    let d_lane = |bits: usize, _: &WitnessLayout| boolean_point(bits, 63);

    for (label, relation_point) in [
        ("generic", None),
        ("B-lane-60", Some(&b_lane as RelationPointFn<'_>)),
        ("D-lane-63", Some(&d_lane as RelationPointFn<'_>)),
    ] {
        let make_plan = || multi_claim_hiding_plan(relation_point).0;
        let plan = make_plan();
        let (setup, len) = hiding_test_setup(plan.required());
        let domain = SetupPolynomialId::new::<F, F>(&setup, len).unwrap();
        let functional = PreparedCoefficientFunctional::ReducedEvaluation {
            alpha,
            coefficient_point: coeff_point.clone().into(),
        };
        let direct = DirectScan::new(make_plan(), functional.clone())
            .unwrap()
            .evaluate_direct(&setup)
            .unwrap();
        assert_ne!(direct, F::zero(), "{label} direct scan must be nonzero");

        let query = SetupQuery::contribution(make_plan(), functional).unwrap();
        let required = query.compilation_bytes(&domain, TEST_D).unwrap();
        let mut budget = required;
        let compiled = query.compile(&domain, TEST_D, Some(&mut budget)).unwrap();
        assert_eq!(budget, 0);
        let compiled_eval = (0..len).fold(F::zero(), |sum, flat| {
            let weight = compiled.iter().fold(F::zero(), |acc, term| {
                acc + term.coefficient()[flat % TEST_D] * term.index_weight(flat / TEST_D)
            });
            sum + weight * setup.shared_matrix().as_field_slice()[flat]
        });
        assert_eq!(compiled_eval, direct, "{label} compiled native terms");

        let batch = SetupBatchStatement::new(
            domain.clone(),
            TEST_D,
            vec![SetupClaim::new(domain.clone(), query.clone(), direct).unwrap()],
        )
        .unwrap();
        crate::setup_batch::decide_setup_batch(&setup, &batch, &[F::one()]).unwrap();
        let bytes = batch.descriptor_bytes::<F>().unwrap();
        let decoded =
            SetupBatchStatement::<F>::from_descriptor_bytes::<F>(&bytes, &domain).unwrap();
        crate::setup_batch::decide_setup_batch(&setup, &decoded, &[F::one()]).unwrap();

        let eval_point = (0..domain.num_variables())
            .map(|bit| test_scalar(701 + bit as u128))
            .collect::<Vec<_>>();
        let expected_weight = query.evaluate_weight(&domain, &eval_point).unwrap();
        assert_eq!(
            decoded.claims()[0]
                .query()
                .evaluate_weight(&domain, &eval_point)
                .unwrap(),
            expected_weight,
            "{label} reduced descriptor round-trip"
        );
        if label == "D-lane-63" {
            let (d_row, &row_weight) = plan
                .d_weights()
                .iter()
                .enumerate()
                .find(|(_, weight)| !weight.is_zero())
                .unwrap();
            let flat = (d_row * 10 + 8) * TEST_D;
            let point = boolean_point(domain.num_variables(), flat);
            let reduced_coeff0 = akita_types::prepare_reduced_role_coefficient_state(
                &plan,
                TEST_D,
                alpha,
                &coeff_point,
            )
            .unwrap()
            .functional[0];
            let expected = row_weight * reduced_coeff0;
            assert_ne!(expected, F::zero());
            assert_eq!(query.evaluate_weight(&domain, &point).unwrap(), expected);
            assert_eq!(
                decoded.claims()[0]
                    .query()
                    .evaluate_weight(&domain, &point)
                    .unwrap(),
                expected
            );
        }
    }
}

/// Lifted `SetupQuery` round-trips through a canonical `SetupBatchStatement`
/// descriptor without losing either B or D hiding randomness terms.
#[test]
fn lifted_setup_query_descriptor_round_trip_preserves_hiding_randomness() {
    use akita_types::setup_claims::{
        SetupBatchStatement, SetupClaim, SetupPolynomialId, SetupQuery,
    };

    let alpha = test_scalar(3);
    let b_lane = |bits: usize, _: &WitnessLayout| boolean_point(bits, 60);
    let d_lane = |bits: usize, _: &WitnessLayout| boolean_point(bits, 63);

    for (label, relation_point) in [
        ("generic", None),
        ("B-lane-60", Some(&b_lane as RelationPointFn<'_>)),
        ("D-lane-63", Some(&d_lane as RelationPointFn<'_>)),
    ] {
        let make_plan = || multi_claim_hiding_plan(relation_point).0;
        let plan = make_plan();
        let (setup, len) = hiding_test_setup(plan.required());
        let domain = SetupPolynomialId::new::<F, F>(&setup, len).unwrap();
        let functional = PreparedCoefficientFunctional::LiftedPower { alpha };
        let direct = DirectScan::new(make_plan(), functional.clone())
            .unwrap()
            .evaluate_direct(&setup)
            .unwrap();
        assert_ne!(
            direct,
            F::zero(),
            "{label} lifted direct scan must be nonzero"
        );

        let lifted_query = SetupQuery::contribution(make_plan(), functional).unwrap();
        let batch = SetupBatchStatement::new(
            domain.clone(),
            TEST_D,
            vec![SetupClaim::new(domain.clone(), lifted_query.clone(), direct).unwrap()],
        )
        .unwrap();
        let bytes = batch.descriptor_bytes::<F>().unwrap();
        let decoded =
            SetupBatchStatement::<F>::from_descriptor_bytes::<F>(&bytes, &domain).unwrap();
        crate::setup_batch::decide_setup_batch(&setup, &decoded, &[F::one()]).unwrap();
        let decoded_query = decoded.claims()[0].query();

        let eval_point = (0..domain.num_variables())
            .map(|bit| test_scalar(901 + bit as u128))
            .collect::<Vec<_>>();
        assert_eq!(
            decoded_query.evaluate_weight(&domain, &eval_point).unwrap(),
            lifted_query.evaluate_weight(&domain, &eval_point).unwrap(),
            "{label} lifted descriptor round-trip weight"
        );

        if label == "D-lane-63" {
            let (d_row, &row_weight) = plan
                .d_weights()
                .iter()
                .enumerate()
                .find(|(_, weight)| !weight.is_zero())
                .unwrap();
            let point = boolean_point(domain.num_variables(), (d_row * 10 + 8) * TEST_D);
            assert_eq!(
                lifted_query.evaluate_weight(&domain, &point).unwrap(),
                row_weight
            );
            assert_eq!(
                decoded_query.evaluate_weight(&domain, &point).unwrap(),
                row_weight
            );
        }
        if label == "B-lane-60" {
            let physical_b = plan.groups()[0].physical_b();
            let (b_row, &row_weight) = physical_b
                .logical_row_weights()
                .iter()
                .enumerate()
                .find(|(_, weight)| !weight.is_zero())
                .unwrap();
            let width = physical_b.physical_input_width();
            let col = physical_b.geometry().message_input_width();
            assert_eq!((width, col), (19, 16));
            let point = boolean_point(domain.num_variables(), (b_row * width + col) * TEST_D);
            assert_eq!(
                lifted_query.evaluate_weight(&domain, &point).unwrap(),
                row_weight
            );
            assert_eq!(
                decoded_query.evaluate_weight(&domain, &point).unwrap(),
                row_weight
            );
        }
    }
}
