use super::*;

#[test]
fn scalar_preplans_deduplicate_by_exact_producer_and_layout() {
    let key = PolynomialGroupLayout::new(14, 1);
    let preplans = GenerationPreplans::default();

    let schedules = std::thread::scope(|scope| {
        let handles = (0..3)
            .map(|_| {
                scope.spawn(|| {
                    preplans
                        .scalar::<fp128::OneHot>(key, ChunkedWitnessCfg::default_non_chunked())
                        .expect("one-hot plan")
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("preplan worker"))
            .collect::<Vec<_>>()
    });
    let first = schedules[0].clone();
    assert!(schedules.iter().all(|schedule| schedule == &first));
    assert_eq!(preplans.scalar.lock().expect("preplan cache").len(), 1);

    preplans
        .scalar::<fp32::OneHot>(key, ChunkedWitnessCfg::default_non_chunked())
        .expect("same layout under a distinct producer");
    assert_eq!(preplans.scalar.lock().expect("preplan cache").len(), 2);

    let family = ALL_GENERATED_FAMILIES
        .iter()
        .find(|family| family.family_name() == "fp128_onehot")
        .expect("known family");
    let mut spec = empty_emit_spec(
        family,
        (family.policy)().witness_chunk,
        std::path::PathBuf::new(),
    )
    .expect("shipped families declare a valid producer contract");
    spec.keys = vec![key];
    preplans.attach_to_spec(family, &mut spec);
    assert_eq!(spec.preplanned.len(), 1);
    assert_eq!(spec.preplanned[0].key, ScheduleLookupKey::single(key));
    assert_eq!(spec.preplanned[0].schedule, first);
    assert_ne!(spec.preplanned[0].planner_cost, PlannerCost::default());
}

#[test]
fn packaged_family_labels_match_their_geometry() {
    for family in ALL_GENERATED_FAMILIES {
        let name = family.family_name();
        let expected = if let Some((_, suffix)) = name.rsplit_once("_w") {
            let (chunks, levels) = suffix.split_once('r').expect("geometry suffix");
            ChunkedWitnessCfg {
                num_chunks: chunks.parse().unwrap(),
                num_activated_levels: levels.parse().unwrap(),
            }
        } else if name.ends_with("_multi_chunk") {
            MultiChunkProfileId::W8R2.cfg()
        } else {
            ChunkedWitnessCfg::default_non_chunked()
        };
        assert_eq!((family.policy)().witness_chunk, expected, "{name}");
    }
}

#[test]
fn generation_uses_requested_geometry_for_preplans_and_grouped_producers() {
    let family = ALL_GENERATED_FAMILIES
        .iter()
        .find(|family| family.family_name() == "fp128_onehot")
        .unwrap();
    let preplans = GenerationPreplans::default();
    let key = PolynomialGroupLayout::singleton(14);
    preplans
        .scalar::<fp128::OneHot>(key, ChunkedWitnessCfg::default_non_chunked())
        .unwrap();
    let chunking = MultiChunkProfileId::W2R2.cfg();
    let mut spec = empty_emit_spec(family, chunking, std::path::PathBuf::new()).unwrap();
    spec.keys = vec![key];
    preplans.attach_to_spec(family, &mut spec);
    assert!(
        spec.preplanned.is_empty(),
        "a preset preplan must not attach to another geometry"
    );

    let mut spec =
        emit_spec_for_family(family, &preplans, chunking, std::path::PathBuf::new()).unwrap();
    preplans.attach_to_spec(family, &mut spec);
    assert!(!spec.preplanned.is_empty());
    for preplanned in &spec.preplanned {
        assert_eq!(preplanned.schedule.root.params.witness_chunk, chunking);
    }
    let producer_group = PolynomialGroupLayout::singleton(16);
    let planned = preplans
        .scalar_for_family(family, producer_group, chunking)
        .unwrap()
        .schedule;
    let producer =
        GroupCommitPhaseParams::try_from_params(producer_group, &planned.root.params).unwrap();
    let request = spec
        .grouped_requests
        .iter()
        .find(|request| request.key().final_group == PolynomialGroupLayout::new(34, 2))
        .unwrap();
    assert_eq!(
        request.key().precommitteds.as_slice(),
        &[producer, producer]
    );
}

#[cfg(feature = "projected-l2")]
#[test]
fn each_projected_l2_family_mirrors_a_shipped_family_and_adds_its_placement() {
    let find = |families: &'static [GeneratedFamily], name: &str| {
        families
            .iter()
            .find(|family| family.family_name() == name)
            .unwrap_or_else(|| panic!("family {name}"))
    };
    assert_eq!(
        ScheduleArtifactSet::ProjectedL2.families().len(),
        PROJECTED_L2_GENERATED_FAMILIES.len()
    );
    for (projected, shipped, placed_rings, opening_range, rings_32) in [
        (
            "fp128_dense_projected_l2",
            "fp128_dense",
            &[32, 64, 128][..],
            (3, 8),
            &[32, 64, 128][..],
        ),
        (
            "fp128_onehot_projected_l2",
            "fp128_onehot",
            &[32, 128],
            (3, 8),
            &[32, 64, 128],
        ),
        (
            "fp64_dense_projected_l2",
            "fp64_dense",
            &[32, 64, 128, 256],
            (3, 6),
            &[32, 64, 128, 256],
        ),
    ] {
        assert!(ALL_GENERATED_FAMILIES
            .iter()
            .all(|family| family.family_name() != projected));
        let projected_family = find(PROJECTED_L2_GENERATED_FAMILIES, projected);
        let shipped_family = find(ALL_GENERATED_FAMILIES, shipped);
        let mut policy = (projected_family.policy)();
        let shipped_policy = (shipped_family.policy)();
        let placement = policy.projected_l2.expect("a projected-L2 placement");
        assert_eq!(placement.levels, akita_params::ProjectedL2Levels::Every);
        assert_eq!(
            placement.outer_opening_ring_dims, placed_rings,
            "{projected}"
        );
        assert_eq!(placement.opening_basis_range, opening_range, "{projected}");
        placement
            .validate(policy.sis_modulus_profile, policy.sis_table_digest)
            .expect("the placement plans in this build");
        assert_eq!(
            policy.terminal_response_policy,
            akita_params::TerminalResponsePolicyId::I32CellsSearchedRiceV1
        );
        let rings = &mut policy.ring_dimension_schedule;
        assert_eq!(rings.potential_b_dimensions, rings_32, "{projected}");
        assert_eq!(rings.potential_d_dimensions, rings_32, "{projected}");
        assert_eq!(
            policy.sis_table_digest,
            akita_params::SisTableDigest::RING32_OUTER_OPENING
        );
        rings.potential_b_dimensions = shipped_policy
            .ring_dimension_schedule
            .potential_b_dimensions;
        rings.potential_d_dimensions = shipped_policy
            .ring_dimension_schedule
            .potential_d_dimensions;
        policy.sis_table_digest = shipped_policy.sis_table_digest;
        policy.projected_l2 = None;
        policy.terminal_response_policy = shipped_policy.terminal_response_policy;
        assert_eq!(policy, shipped_policy, "{projected} mirrors {shipped}");
        assert_eq!(
            (projected_family.source_contract)().unwrap(),
            (shipped_family.source_contract)().unwrap()
        );
        assert!(!projected_family.replayed_rows.is_empty());
        for row in projected_family.replayed_rows {
            assert!(projected_family.scalar_keys.contains(&row.key));
            assert!(shipped_family.scalar_keys.contains(&row.key), "{projected}");
        }
    }
}
