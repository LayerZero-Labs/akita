//! Scans evaluated together in one windowed pass over the setup.

use super::*;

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
/// terms on its first group, for the batch tests here and in Stage 2.
pub(crate) fn synthetic_scan(
    d_cols: usize,
    role_dims: CommitmentRingDims,
    seed: u128,
) -> DirectScan<F> {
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
