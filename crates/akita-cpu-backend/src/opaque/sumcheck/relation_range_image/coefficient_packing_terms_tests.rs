use super::*;

use akita_algebra::poly::multilinear_eval;
use akita_challenges::{Challenges, SparseChallenge, SparseChallengeConfig};
use akita_params::{
    r_decomp_levels, BasisMode, CommitmentPayloadMode, DigitRangePlan, FlatMatrix,
    OpenCommitMatrixParams, OpeningClaimsLayout, OpeningMethod, RelationAddressGeometry,
    RelationWitnessGeometry, SisModulusProfileId, SubringCoefficientPackingGeometry, WitnessLayout,
};
use akita_types::{
    coefficient_packing_relation_events, prepare_coefficient_packing_batch_semantics,
    relation_rhs_coeff_len, AkitaExpandedSetup, AkitaSetupDescriptor,
    CoefficientPackingBatchSemanticInputs, CoefficientPackingBatchSemantics,
    CoefficientPackingChallenges, CoefficientPackingGroupSemantics,
    PreparedSubringCoefficientPackingPoint, RelationRangeImagePlan, RelationWeightEvent,
    RingRelationGroupOpening, RingRelationInstance, RingVec, SubringCoefficientPackingTables,
};
use jolt_field::{Ext2, One, Prime64Offset59, Ring, Zero};

type F = Prime64Offset59;
type E = Ext2<F>;

struct Fixture {
    params: akita_params::CommittedGroupParams,
    opening_batch: OpeningClaimsLayout,
    relation_plan: RelationRangeImagePlan,
    relation: RingRelationInstance<F>,
    tables: SubringCoefficientPackingTables<E>,
    claim_coefficients: Vec<E>,
    tau1: Vec<E>,
    kappa: Vec<E>,
    relation_events: Vec<RelationWeightEvent<E>>,
}

fn fixture() -> Fixture {
    fixture_for_basis(BasisMode::Lagrange)
}

fn fixture_for_basis(basis: BasisMode) -> Fixture {
    let s = 64;
    let d_a = 256;
    let d_d = 128;
    let config = SparseChallengeConfig::production_for_ring_dim(s).unwrap();
    let mut params = akita_params::CommittedGroupParams::params_only(
        SisModulusProfileId::Q64Offset59,
        d_a,
        2,
        2,
        2,
        2,
        config,
    )
    .with_decomp(4, 6, 2, 2, 2)
    .unwrap();
    params.payload_mode = CommitmentPayloadMode::Raw;
    params.own_group_mut().opening.opening_method = OpeningMethod::SubringCoefficientPacking {
        challenge_subring_dimension: s,
    };
    let opening = params.open().matrix;
    params.open_matrix = OpenCommitMatrixParams::new_unchecked(
        opening.security_policy(),
        opening.sis_table_key().table_digest,
        opening.sis_modulus_profile(),
        opening.output_rank(),
        opening.input_width(),
        opening.coeff_linf_bound(),
        d_d,
    );
    let opening_batch = OpeningClaimsLayout::new(11, 2).unwrap();
    let relation_geometry = RelationWitnessGeometry::for_level(&params, &opening_batch, 2).unwrap();
    let witness_layout = WitnessLayout::new(
        &params,
        &opening_batch,
        &relation_geometry,
        1,
        akita_params::RelationQuotientPlan::quotient_lift(r_decomp_levels::<F>(
            params.open().digits.log_basis,
        ))
        .unwrap(),
    )
    .unwrap();
    let relation_address_geometry = RelationAddressGeometry::for_relation(
        &relation_geometry,
        d_d,
        witness_layout.live_coeff_len(),
    )
    .unwrap();
    let relation_plan = RelationRangeImagePlan::new(
        relation_geometry.clone(),
        relation_address_geometry,
        DigitRangePlan::new(4).unwrap(),
        witness_layout,
        &opening_batch,
    )
    .unwrap();
    let geometry = SubringCoefficientPackingGeometry::try_new(2, d_a, s).unwrap();
    let prepared_point = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        basis,
        6,
        4,
        11,
        &(0..11)
            .map(|index| E::from_u64(2 + index as u64))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let challenge_count = 2 * prepared_point.num_live_blocks();
    let challenges = Challenges::from_sparse(
        (0..challenge_count)
            .map(|challenge| SparseChallenge {
                positions: (0..config.weight())
                    .map(|term| ((term + challenge) % s) as u32)
                    .collect(),
                coeffs: (0..config.count_pm1)
                    .map(|term| if term.is_multiple_of(2) { 1 } else { -1 })
                    .chain((0..config.count_pm2).map(|_| 2))
                    .collect(),
            })
            .collect(),
        prepared_point.num_live_blocks(),
        2,
    )
    .unwrap();
    let relation = RingRelationInstance::new(
        vec![RingRelationGroupOpening::coefficient_packing(
            CoefficientPackingChallenges::new(
                akita_challenges::PackingChallengeRoute::Linf,
                geometry,
                challenges,
            )
            .unwrap(),
        )],
        2,
        opening_batch.clone(),
        vec![F::from_u64(3), F::from_u64(5)],
        RingVec::from_coeffs_with_ring_dim(
            [F::from_u64(3), F::from_u64(5)]
                .into_iter()
                .flat_map(|coefficient| {
                    let mut ring = vec![F::zero(); d_a];
                    ring[0] = coefficient;
                    ring
                })
                .collect(),
            d_a,
        )
        .unwrap(),
        RingVec::from_coeffs(vec![
            F::zero();
            relation_rhs_coeff_len(relation_geometry.rhs_layout())
                .unwrap()
        ]),
        params.role_dims(),
    )
    .unwrap();
    let claim_coefficients = vec![E::from_u64(7), E::from_u64(11)];
    let tau1 = (0..relation_plan.relation_row_index_num_vars().unwrap())
        .map(|index| E::from_u64(13 + index as u64))
        .collect::<Vec<_>>();
    let prepared_points = [(0, &prepared_point)];
    let kappa = akita_types::CoefficientPackingFixture::<F, E>::kappa(s);
    let inputs = || CoefficientPackingBatchSemanticInputs {
        level_params: &params,
        opening_batch: &opening_batch,
        relation_plan: &relation_plan,
        relation: &relation,
        prepared_points: &prepared_points,
        kappa: &kappa,
        alpha: E::from_u64(17),
        tau1: &tau1,
        claim_coefficients: &claim_coefficients,
    };
    let batch = prepare_coefficient_packing_batch_semantics(inputs()).unwrap();
    let relation_events = batch
        .groups()
        .iter()
        .map(coefficient_packing_relation_events::<F, E>)
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .concat();
    Fixture {
        params,
        opening_batch,
        relation_plan,
        relation,
        tables: SubringCoefficientPackingTables::new(prepared_point).unwrap(),
        claim_coefficients,
        tau1,
        kappa,
        relation_events,
    }
}

fn prepare_batch(fixture: &Fixture) -> CoefficientPackingBatchSemantics<'_, E> {
    let prepared_points = [(0, fixture.tables.point())];
    prepare_coefficient_packing_batch_semantics(CoefficientPackingBatchSemanticInputs {
        level_params: &fixture.params,
        opening_batch: &fixture.opening_batch,
        relation_plan: &fixture.relation_plan,
        relation: &fixture.relation,
        prepared_points: &prepared_points,
        kappa: &fixture.kappa,
        alpha: E::from_u64(17),
        tau1: &fixture.tau1,
        claim_coefficients: &fixture.claim_coefficients,
    })
    .unwrap()
}

fn materialize_shared(semantics: &CoefficientPackingGroupSemantics<'_, E>) -> Vec<E> {
    let tables = SubringCoefficientPackingTables::new(semantics.prepared_point().clone()).unwrap();
    let terms = CpuCoefficientPackingTerms::new(semantics, &tables).unwrap();
    let mut dense = vec![E::zero(); terms.physical_field_len()];
    let (sources, segments, terms) = terms.into_linear_parts();
    for term in &terms {
        let source = match term.source() {
            CpuCoefficientPackingSource::DirectOpening => &sources[0],
            CpuCoefficientPackingSource::PackingZ => &sources[1],
        };
        for segment in &segments[term.segments()] {
            for (physical, source_index) in segment
                .physical_coefficients()
                .zip(segment.source_coefficients())
            {
                dense[physical] += term.factor() * source[source_index];
            }
        }
    }
    dense
}

fn materialize_cpu_sources(
    semantics: &CoefficientPackingGroupSemantics<'_, E>,
) -> (Vec<E>, Vec<E>) {
    let tables = SubringCoefficientPackingTables::new(semantics.prepared_point().clone()).unwrap();
    let terms = CpuCoefficientPackingTerms::new(semantics, &tables).unwrap();
    let mut direct = vec![E::zero(); terms.physical_field_len()];
    let mut packing_z = vec![E::zero(); terms.physical_field_len()];
    let (sources, segments, terms) = terms.into_linear_parts();
    for term in terms {
        let (destination, source) = match term.source() {
            CpuCoefficientPackingSource::DirectOpening => (&mut direct, &sources[0]),
            CpuCoefficientPackingSource::PackingZ => (&mut packing_z, &sources[1]),
        };
        for segment in &segments[term.segments()] {
            for (physical, source_index) in segment
                .physical_coefficients()
                .zip(segment.source_coefficients())
            {
                destination[physical] += term.factor() * source[source_index];
            }
        }
    }
    (direct, packing_z)
}

#[test]
fn begin_stage3_without_a_next_fold_rejects_the_level() {
    use crate::opaque::{CpuBackend, OpaqueStage3Kernel, ProofScope, Stage3Request};
    use akita_config::proof_optimized::fp64;
    use akita_params::{PolynomialGroupLayout, ScheduleLookupKey, SetupPrefixSlotId};

    let fixture = fixture();
    let catalog = akita_config::test_support::workspace_schedule_catalog::<fp64::OneHot>(
        akita_params::ChunkedWitnessCfg::default_non_chunked(),
    )
    .unwrap();
    let schedule = catalog
        .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
            35, 1,
        )))
        .unwrap()
        .schedule();
    let backend = CpuBackend::<F, E>::for_arithmetic_tests();
    let lease = backend
        .owner()
        .begin_proof(schedule, &fixture.opening_batch)
        .unwrap();
    let scope = ProofScope::admitted(
        &backend,
        crate::opaque::CpuProofSessionHandle::new(std::sync::Arc::clone(backend.owner()), lease),
    );
    let level = u32::try_from(schedule.recursive_folds.len()).unwrap();
    let parameters = &schedule.recursive_folds.last().unwrap().params;
    let prefix = SetupPrefixSlotId {
        natural_len: 1,
        commitment_profile: parameters.own_group().profile,
    };
    assert!(matches!(
        backend.begin_stage3(Stage3Request {
            session: scope.session(),
            level,
            prefix: &prefix,
            parameters,
            next_parameters: parameters,
            relation: &fixture.relation,
            tau1: &fixture.tau1,
            alpha: E::one(),
            stage2_challenges: &[],
            address_geometry: fixture.relation_plan.relation_address_geometry(),
        }),
        Err(AkitaError::InvalidInput(_))
    ));
    scope.finish().unwrap();
}

#[test]
fn prover_adapter_preserves_shared_stage2_semantics() {
    let fixture = fixture();
    let packing_semantics = prepare_batch(&fixture);
    let semantics = &packing_semantics.groups()[0];
    let prepared =
        prepare_coefficient_packing_linear_terms(semantics.clone(), &fixture.tables).unwrap();
    assert_eq!(semantics.group_index(), 0);
    assert_eq!(semantics.geometry(), fixture.tables.point().geometry());
    assert_eq!(prepared.source_count(), 2);
    assert_eq!(prepared.materialize_dense(), materialize_shared(semantics));
}

#[test]
fn response_norm_sparse_terms_merge_with_coefficient_packing_support() {
    let fixture = fixture();
    let batch = prepare_batch(&fixture);
    let semantics = &batch.groups()[0];
    let mut prepared =
        prepare_coefficient_packing_linear_terms(semantics.clone(), &fixture.tables).unwrap();
    let live_lane_count = prepared.live_lane_count;
    let coeff_count = prepared.coeff_count;
    let witness_digits = (0..live_lane_count * coeff_count)
        .map(|index| match index {
            0 => i8::MIN,
            _ => (index % 17) as i8 - 8,
        })
        .collect::<Vec<_>>();
    let coefficient_weights = (0..coeff_count)
        .map(|index| E::from_u64(401 + 7 * index as u64))
        .collect::<Vec<_>>();
    let lane_weights = (0..live_lane_count)
        .map(|index| E::from_u64(503 + 13 * index as u64))
        .collect::<Vec<_>>();
    let original = prepared.materialize_dense();
    let response_norm = PreparedProverLinearTerms::from_response_norm_factors(
        coefficient_weights.clone(),
        lane_weights.clone(),
        live_lane_count,
        coeff_count,
    )
    .unwrap();
    prepared.merge(response_norm).unwrap();

    let expected = original
        .chunks_exact(coeff_count)
        .enumerate()
        .flat_map(|(lane, existing)| {
            let factor = lane_weights[lane];
            existing
                .iter()
                .zip(&coefficient_weights)
                .map(move |(&existing, &coefficient)| existing + factor * coefficient)
        })
        .collect::<Vec<_>>();
    let rank_one_claim = witness_digits
        .iter()
        .enumerate()
        .map(|(index, &digit)| {
            lane_weights[index / coeff_count]
                * coefficient_weights[index % coeff_count]
                * E::from_i64(i64::from(digit))
        })
        .sum::<E>();
    let dense_delta_claim = witness_digits
        .iter()
        .zip(original.iter().zip(&expected))
        .map(|(&digit, (&before, &after))| (after - before) * E::from_i64(i64::from(digit)))
        .sum::<E>();
    assert_eq!(rank_one_claim, dense_delta_claim);
    assert_eq!(prepared.materialize_dense(), expected);
}

#[test]
fn prover_adapter_folds_to_shared_stage2_point_evaluation() {
    for basis in [BasisMode::Lagrange, BasisMode::Monomial] {
        let fixture = fixture_for_basis(basis);
        let batch = prepare_batch(&fixture);
        let semantics = &batch.groups()[0];
        let mut prepared =
            prepare_coefficient_packing_linear_terms(semantics.clone(), &fixture.tables).unwrap();
        let padded_len = semantics.physical_field_len().next_power_of_two();
        let point = (0..padded_len.trailing_zeros())
            .map(|index| E::from_u64(101 + u64::from(index)))
            .collect::<Vec<_>>();
        let coefficient_bits = semantics.relation_coefficient_block_len().trailing_zeros() as usize;
        for &challenge in &point[..coefficient_bits] {
            prepared.fold_coefficients(challenge);
        }
        let lane_point = &point[coefficient_bits..];
        let mut lanes = vec![E::zero(); 1 << lane_point.len()];
        let live_lanes = prepared.materialize_dense().len();
        prepared.drain_into_lane_weights(&mut lanes[..live_lanes], E::one());
        let mut shared_dense = materialize_shared(semantics);
        shared_dense.resize(padded_len, E::zero());
        assert_eq!(
            multilinear_eval(&lanes, lane_point).unwrap(),
            multilinear_eval(&shared_dense, &point).unwrap()
        );
    }
}

#[test]
fn cpu_materialization_matches_independent_dense_source_oracles() {
    let fixture = fixture();
    let batch = prepare_batch(&fixture);
    let semantics = &batch.groups()[0];

    let expected = semantics.dense_stage2_weights::<F>(E::from_u64(17));
    let actual = materialize_cpu_sources(semantics);

    assert_eq!(actual.0, expected.0, "direct-opening source");
    assert_eq!(actual.1, expected.1, "packing-Z source");

    use jolt_field::{FpExt4, Prime32Offset99};
    for mode in [BasisMode::Lagrange, BasisMode::Monomial] {
        compare_group_lanes::<F, E>(SisModulusProfileId::Q64Offset59, mode);
        compare_group_lanes::<Prime32Offset99, FpExt4<Prime32Offset99>>(
            SisModulusProfileId::Q32Offset99,
            mode,
        );
    }
}

fn compare_group_lanes<
    F: Field + jolt_field::CanonicalEncoding,
    E: akita_types::FpExtEncoding<F>,
>(
    profile: SisModulusProfileId,
    mode: BasisMode,
) {
    let fixture = akita_types::coefficient_packing_multigroup_fixture::<F, E>(profile, mode);
    let points = fixture
        .points
        .iter()
        .map(|(id, point)| (*id, point))
        .collect::<Vec<_>>();
    let alpha = E::from_base_fn(|i| F::from_u64(17 + 3 * i as u64));
    let batch =
        prepare_coefficient_packing_batch_semantics(CoefficientPackingBatchSemanticInputs {
            level_params: &fixture.params,
            opening_batch: &fixture.opening_batch,
            relation_plan: &fixture.relation_plan,
            relation: &fixture.relation,
            prepared_points: &points,
            alpha,
            tau1: &fixture.tau1,
            claim_coefficients: &fixture.claim_coefficients,
            kappa: &fixture.kappa,
        })
        .unwrap();
    let mut expected = vec![E::zero(); batch.groups()[0].physical_field_len()];
    let mut prepared: Option<PreparedProverLinearTerms<E>> = None;
    for semantics in batch.into_groups() {
        let (scalar, z) = semantics.dense_stage2_weights::<F>(alpha);
        for ((value, scalar), z) in expected.iter_mut().zip(scalar).zip(z) {
            *value += scalar + z;
        }
        let tables =
            SubringCoefficientPackingTables::new(semantics.prepared_point().clone()).unwrap();
        let terms = prepare_coefficient_packing_linear_terms(semantics, &tables).unwrap();
        if let Some(merged) = &mut prepared {
            merged.merge(terms).unwrap();
        } else {
            prepared = Some(terms);
        }
    }
    let merged = prepared.unwrap();
    for (lane, weights) in expected.chunks_exact(merged.coeff_count).enumerate() {
        for (j, &value) in weights.iter().enumerate() {
            assert_eq!(
                merged.get(lane, j, merged.coeff_count),
                value,
                "lane {lane}, coefficient {j}"
            );
        }
    }
}

#[test]
fn duplicate_packing_group_support_is_rejected() {
    let first = fixture_for_basis(BasisMode::Lagrange);
    let second = fixture_for_basis(BasisMode::Monomial);
    let first_batch = prepare_batch(&first);
    let second_batch = prepare_batch(&second);
    let mut combined = prepare_coefficient_packing_linear_terms(
        first_batch.into_groups().into_iter().next().unwrap(),
        &first.tables,
    )
    .unwrap();
    let duplicate = prepare_coefficient_packing_linear_terms(
        second_batch.into_groups().into_iter().next().unwrap(),
        &second.tables,
    )
    .unwrap();
    let source_count = combined.source_count();
    let materialized = combined.materialize_dense();
    assert!(matches!(
        combined.merge(duplicate),
        Err(AkitaError::Internal(_))
    ));
    assert_eq!(combined.source_count(), source_count);
    assert_eq!(combined.materialize_dense(), materialized);
}

#[test]
fn stage2_terms_reject_tables_built_for_another_point() {
    let first = fixture_for_basis(BasisMode::Lagrange);
    let second = fixture_for_basis(BasisMode::Monomial);
    let group = prepare_batch(&first)
        .into_groups()
        .into_iter()
        .next()
        .unwrap();
    assert!(matches!(
        prepare_coefficient_packing_linear_terms(group, &second.tables),
        Err(AkitaError::Internal(_))
    ));
}

#[test]
fn method_aware_relation_builder_uses_batch_packing_events_once() {
    use crate::opaque::relation_weights::{
        build_relation_lane_weights, RelationLaneWeightInputs, RelationSetupSource,
    };
    use akita_algebra::ring::scalar_powers;

    let fixture = fixture();
    let batch = prepare_batch(&fixture);
    let domain = fixture.relation_plan.digit_witness_domain();
    let opening_ring_dim = fixture.params.role_dims().d_d();
    let alpha = E::from_u64(17);
    // Packing weights must use the batch that also supplies the Stage 2 terms.
    // Unlike claim coefficients, tau1 changes the event scalars, so rebuilding
    // events from the separately supplied point would break this comparison.
    let mut unrelated_tau1 = fixture.tau1.clone();
    unrelated_tau1[0] += E::one();
    let consistency_row = fixture.relation_plan.consistency_row_index(0).unwrap();
    assert_ne!(
        batch.groups()[0].consistency_weight(),
        akita_types::proof::relation_row_weight(consistency_row, &unrelated_tau1).unwrap(),
    );
    let deferred = build_relation_lane_weights(RelationLaneWeightInputs {
        setup: RelationSetupSource::DeferredClaim,
        instance: &fixture.relation,
        alpha,
        level_params: &fixture.params,
        relation_row_point: &unrelated_tau1,
        claim_coefficients: &fixture.claim_coefficients,
        opening_source_len: domain.domain_len() / opening_ring_dim,
        opening_ring_dim,
        relation_plan: &fixture.relation_plan,
        packing_semantics: Some(&batch),
    })
    .unwrap();

    // Without setup terms, the shared packing events are the only
    // contributions to their lanes, added once.
    let block_len = fixture
        .relation_plan
        .relation_address_geometry()
        .relation_coefficient_block_len();
    let alpha_powers = scalar_powers(
        alpha,
        fixture
            .relation_events
            .iter()
            .map(|event| event.alpha_exponent_start() + event.physical_coefficients().len())
            .max()
            .unwrap(),
    );
    let mut shared_lanes = vec![None; deferred.lanes().len()];
    for event in &fixture.relation_events {
        let coefficients = event.physical_coefficients();
        for (offset, lane) in
            (coefficients.start / block_len..coefficients.end / block_len).enumerate()
        {
            *shared_lanes[lane].get_or_insert(E::zero()) +=
                event.scalar() * alpha_powers[event.alpha_exponent_start() + offset * block_len];
        }
    }
    assert!(shared_lanes.iter().any(Option::is_some));
    for (lane, expected) in shared_lanes.iter().enumerate() {
        if let Some(expected) = expected {
            assert_eq!(deferred.lanes()[lane], *expected);
        }
    }

    let units = fixture
        .relation_plan
        .witness_layout()
        .units_for_group(0)
        .unwrap()
        .collect::<Vec<_>>();
    for unit in &units {
        let z_range = unit.z_range();
        assert!(z_range.start.is_multiple_of(block_len) && z_range.end.is_multiple_of(block_len));
        assert!(
            deferred.lanes()[z_range.start / block_len..z_range.end / block_len]
                .iter()
                .all(Zero::is_zero)
        );
    }

    let setup_field_len = 1usize << 18;
    let setup = AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
        AkitaSetupDescriptor {
            max_num_vars: 0,
            max_num_batched_polys: 0,
            num_field_elements: setup_field_len,
            setup_seed: [0u8; 32].into(),
        },
        FlatMatrix::from_flat_data(
            (0..setup_field_len)
                .map(|index| F::from_u64(1 + index as u64))
                .collect(),
        ),
    );
    let direct = build_relation_lane_weights(RelationLaneWeightInputs {
        setup: RelationSetupSource::Matrix(&setup),
        instance: &fixture.relation,
        alpha,
        level_params: &fixture.params,
        relation_row_point: &fixture.tau1,
        claim_coefficients: &fixture.claim_coefficients,
        opening_source_len: domain.domain_len() / opening_ring_dim,
        opening_ring_dim,
        relation_plan: &fixture.relation_plan,
        packing_semantics: Some(&batch),
    })
    .unwrap();
    // Every packed D column adds one setup term across its opening-ring lanes.
    let setup_e_lanes = units
        .iter()
        .flat_map(|unit| unit.e_range().start / block_len..unit.e_range().end / block_len)
        .filter(|&lane| direct.lanes()[lane] != deferred.lanes()[lane])
        .count();
    let expected_d_columns = fixture.opening_batch.num_total_polynomials()
        * fixture.tables.point().num_live_blocks().div_ceil(2)
        * fixture.params.open().digits.num_digits;
    assert_eq!(
        setup_e_lanes,
        expected_d_columns * (opening_ring_dim / block_len)
    );

    assert!(build_relation_lane_weights(RelationLaneWeightInputs {
        setup: RelationSetupSource::DeferredClaim,
        instance: &fixture.relation,
        alpha: E::from_u64(17),
        level_params: &fixture.params,
        relation_row_point: &fixture.tau1,
        claim_coefficients: &fixture.claim_coefficients,
        opening_source_len: domain.domain_len() / opening_ring_dim,
        opening_ring_dim,
        relation_plan: &fixture.relation_plan,
        packing_semantics: None,
    })
    .is_err());
    assert!(
        prepare_coefficient_packing_batch_semantics(CoefficientPackingBatchSemanticInputs {
            level_params: &fixture.params,
            opening_batch: &fixture.opening_batch,
            relation_plan: &fixture.relation_plan,
            relation: &fixture.relation,
            prepared_points: &[(0, fixture.tables.point()), (0, fixture.tables.point())],
            kappa: &fixture.kappa,
            alpha: E::from_u64(17),
            tau1: &fixture.tau1,
            claim_coefficients: &fixture.claim_coefficients,
        })
        .is_err()
    );
}

#[test]
fn recursive_packing_phases_share_one_relation_authority() {
    use crate::opaque::RecursiveWitnessFlat;

    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_scalar_opening;
    use crate::opaque::PreparedRelationGroupPublic;
    use crate::opaque::{fold_coefficient_packing_group, materialize_coefficient_packing_d_input};
    use crate::opaque::{
        CpuBackend, RootOpeningSource, SubringCoefficientPackingBatchKernel,
        SubringCoefficientPackingPlan,
    };
    use crate::protocol::validate_prepared_relation_groups;
    use akita_types::RingRelationGroupOpeningView;

    let fixture = fixture();
    let packing_semantics = prepare_batch(&fixture);
    let tables = &fixture.tables;
    let point = tables.point();
    let sources = (0..2)
        .map(|claim| {
            RecursiveWitnessFlat::from_i8_digits(
                (0..point.num_live_positions() * point.geometry().a_ring_dimension())
                    .map(|index| ((claim * 7 + index) % 5) as i8 - 2)
                    .collect(),
            )
            .align_for_commitment_ring_dim(point.geometry().a_ring_dimension())
            .unwrap()
        })
        .collect::<Vec<_>>();
    let source_refs = sources.iter().collect::<Vec<_>>();
    let batch =
        <RecursiveWitnessFlat as RootOpeningSource<F, 256>>::opening_batch(&source_refs).unwrap();
    let mut partials = CpuBackend::<F, E>::for_arithmetic_tests()
        .coefficient_packing_partials_batch(None, batch, SubringCoefficientPackingPlan { tables })
        .unwrap();
    let scalar_openings = partials
        .iter()
        .map(|partial| {
            coefficient_packing_scalar_opening::<F, E>(
                point.geometry(),
                point.num_live_blocks(),
                std::slice::from_ref(partial),
                &[E::one()],
                tables.live_block_weights(),
                tables.tail_weights(),
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    crate::arithmetic::galois_collapse::collapse_partials::<F, E>(&mut partials, &fixture.kappa)
        .unwrap();
    let d_input = materialize_coefficient_packing_d_input::<F, 128>(
        &fixture.params,
        &fixture.opening_batch,
        fixture.relation_plan.relation_witness_geometry(),
        0,
        &partials,
    )
    .unwrap();
    assert_eq!(
        d_input.block_count(),
        2 * point.num_live_blocks().div_ceil(2),
    );
    assert!(d_input
        .block_sizes()
        .iter()
        .all(|&planes| planes == fixture.params.open().digits.num_digits));

    let RingRelationGroupOpeningView::SubringCoefficientPacking {
        geometry,
        canonical_subring_challenges,
        ..
    } = fixture.relation.group_opening_view(0).unwrap()
    else {
        panic!("packing fixture changed method");
    };
    let product =
        fold_coefficient_packing_group::<F, E>(geometry, &partials, canonical_subring_challenges)
            .unwrap();
    assert_eq!(product.geometry(), geometry);
    assert_eq!(
        product.reduced_base_field_coordinates().len(),
        geometry.partial_base_field_width(),
    );
    assert_eq!(
        product.quotient_high_half_base_field_coordinates().len(),
        product.reduced_base_field_coordinates().len(),
    );

    let relation_groups = vec![PreparedRelationGroupPublic::new(
        akita_types::OpeningFamily::SubringCoefficientPacking(tables.clone()),
        scalar_openings.clone(),
    )];
    validate_prepared_relation_groups(
        &relation_groups,
        &fixture.params,
        &fixture.opening_batch,
        &fixture.relation,
    )
    .unwrap();

    let semantics = &packing_semantics.groups()[0];
    let prepared =
        prepare_coefficient_packing_linear_terms(semantics.clone(), &fixture.tables).unwrap();
    assert_eq!(prepared.materialize_dense(), materialize_shared(semantics),);
}

#[test]
fn relation_builder_rejects_alpha_that_differs_from_packing_batch() {
    use crate::opaque::relation_weights::{
        build_relation_lane_weights, RelationLaneWeightInputs, RelationSetupSource,
    };

    let fixture = fixture();
    let batch = prepare_batch(&fixture);
    let opening_ring_dim = fixture.params.role_dims().d_d();
    assert!(matches!(
        build_relation_lane_weights(RelationLaneWeightInputs {
            setup: RelationSetupSource::DeferredClaim,
            instance: &fixture.relation,
            alpha: E::from_u64(19),
            level_params: &fixture.params,
            relation_row_point: &fixture.tau1,
            claim_coefficients: &fixture.claim_coefficients,
            opening_source_len: fixture.relation_plan.digit_witness_domain().domain_len()
                / opening_ring_dim,
            opening_ring_dim,
            relation_plan: &fixture.relation_plan,
            packing_semantics: Some(&batch),
        }),
        Err(AkitaError::Internal(_))
    ));
}

#[test]
fn reduced_packing_compiler_matches_dense_consistency_row() {
    use crate::opaque::relation_weights::build_reduced_dense_relation_weights;
    use akita_types::{CoefficientPackingFixture, FpExtEncoding};
    use jolt_field::{CanonicalEncoding, FpExt4, MulBaseUnreduced, Prime32Offset99};

    fn check<B: Field + CanonicalEncoding, X: FpExtEncoding<B> + MulBaseUnreduced<B>>(
        profile: SisModulusProfileId,
    ) {
        for (case, setup, alpha) in CoefficientPackingFixture::<B, X>::reduced_cases(profile) {
            let tables = SubringCoefficientPackingTables::new(case.prepared_point.clone()).unwrap();
            let batch = prepare_coefficient_packing_batch_semantics(
                CoefficientPackingBatchSemanticInputs {
                    level_params: &case.params,
                    opening_batch: &case.opening_batch,
                    relation_plan: &case.relation_plan,
                    relation: &case.relation,
                    prepared_points: &[(0, tables.point())],
                    alpha,
                    tau1: &case.tau1,
                    claim_coefficients: &case.claim_coefficients,
                    kappa: &case.kappa,
                },
            )
            .unwrap();
            let group = &batch.groups()[0];
            assert_eq!(group.consistency_weight(), X::one());
            let domain = case.relation_plan.digit_witness_domain();
            let d_d = group.d_d();
            let crate::opaque::RelationWeightDescription::ReducedEvaluations {
                evaluations,
                live_len,
            } = build_reduced_dense_relation_weights(
                &setup,
                &case.relation,
                alpha,
                &case.params,
                &case.tau1,
                domain.domain_len() / d_d,
                d_d,
                &case.relation_plan,
            )
            .unwrap()
            else {
                panic!("expected a reduced relation")
            };
            assert_eq!(evaluations[..live_len], group.dense_reduced_e::<B>(alpha));
            let (_, expected_z) = group.dense_stage2_weights::<B>(alpha);
            let terms = prepare_coefficient_packing_linear_terms(group.clone(), &tables).unwrap();
            assert_eq!(terms.materialize_dense(), expected_z);
        }
    }
    check::<Prime32Offset99, FpExt4<Prime32Offset99>>(SisModulusProfileId::Q32Offset99);
    check::<F, E>(SisModulusProfileId::Q64Offset59);
}
