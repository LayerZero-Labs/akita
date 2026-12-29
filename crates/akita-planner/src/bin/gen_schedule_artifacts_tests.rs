use super::*;
use akita_planner::generated_families::ALL_GENERATED_FAMILIES;

#[test]
fn same_revision_drift_is_reported_before_baseline_comparison() {
    assert!(should_emit_catalog_drift_report(false, 0));
    assert!(should_emit_catalog_drift_report(false, 3));
    assert!(!should_emit_catalog_drift_report(true, 0));
    assert!(should_emit_catalog_drift_report(true, 3));
}

#[test]
fn positional_family_filters_are_checked_and_ordered() {
    let one = parse_args_from(vec!["generated".into(), "fp32_dense".into()]).expect("known family");
    assert_eq!(
        selected_families(ScheduleArtifactSet::Protocol, one.family_filter.as_deref())
            .iter()
            .map(|family| family.family_name())
            .collect::<Vec<_>>(),
        vec!["fp32_dense"],
    );

    let multiple = parse_args_from(vec![
        "generated".into(),
        "fp64_dense".into(),
        "fp32_dense".into(),
    ])
    .expect("known families");
    assert_eq!(
        selected_families(
            ScheduleArtifactSet::Protocol,
            multiple.family_filter.as_deref()
        )
        .iter()
        .map(|family| family.family_name())
        .collect::<Vec<_>>(),
        vec!["fp64_dense", "fp32_dense"],
    );

    let all = parse_args_from(vec!["generated".into()]).expect("all families");
    assert!(all.family_filter.is_none());
    assert_eq!(all.artifact_set, ScheduleArtifactSet::Protocol);
    assert_eq!(
        selected_families(ScheduleArtifactSet::Protocol, None).len(),
        ALL_GENERATED_FAMILIES.len()
    );

    let report = parse_args_from(vec![
        "generated".into(),
        "--check-catalog".into(),
        "--catalog-report".into(),
        "report.tsv".into(),
    ]);
    if cfg!(feature = "catalog-check") {
        assert_eq!(
            report.expect("catalog report").catalog_report,
            Some(PathBuf::from("report.tsv"))
        );
    } else {
        assert!(report
            .err()
            .expect("catalog check feature")
            .contains("catalog-check"));
    }

    let unknown = parse_args_from(vec!["generated".into(), "not_a_family".into()])
        .err()
        .expect("unknown family must reject");
    assert!(unknown.contains("unknown schedule family"));
}

#[test]
fn the_artifact_set_selects_its_family_table() {
    let unknown = parse_args_from(vec![
        "generated".into(),
        "--artifact-set".into(),
        "not_a_set".into(),
    ])
    .err()
    .expect("an unknown set must reject");
    assert!(unknown.contains("unknown artifact set"));

    let twice = parse_args_from(vec![
        "generated".into(),
        "--artifact-set".into(),
        "protocol".into(),
        "--artifact-set".into(),
        "protocol".into(),
    ])
    .err()
    .expect("a second set must reject");
    assert!(twice.contains("only once"));

    let projected = parse_args_from(vec![
        "generated".into(),
        "fp128_dense_projected_l2".into(),
        "--artifact-set".into(),
        "projected-l2".into(),
    ]);
    #[cfg(feature = "projected-l2")]
    {
        let projected = projected.expect("a projected-L2 family of the projected-L2 set");
        assert_eq!(projected.artifact_set, ScheduleArtifactSet::ProjectedL2);
        assert_eq!(
            selected_families(projected.artifact_set, None).len(),
            akita_planner::generated_families::PROJECTED_L2_GENERATED_FAMILIES.len()
        );
        let protocol_family = parse_args_from(vec![
            "generated".into(),
            "--artifact-set".into(),
            "projected-l2".into(),
            "fp128_dense".into(),
        ])
        .err()
        .expect("a protocol family is not in the projected-L2 set");
        assert!(protocol_family.contains("unknown schedule family"));
    }
    #[cfg(not(feature = "projected-l2"))]
    assert!(projected
        .err()
        .expect("the projected-L2 set needs its feature")
        .contains("projected-l2 feature"));
}

#[test]
fn explicit_scalar_sweep_replaces_default_catalog_work() {
    let family =
        family_by_name(ScheduleArtifactSet::Protocol, "fp128_onehot").expect("known family");
    let explicit_rows = ExplicitRows {
        final_group: Some(
            parse_explicit_group(ScheduleArtifactSet::Protocol, "fp128_onehot:14:1")
                .expect("explicit group"),
        ),
        precommitted_groups: Vec::new(),
    };

    let spec = emit_spec_with_overrides(
        ScheduleArtifactSet::Protocol,
        family,
        &GenerationPreplans::default(),
        PathBuf::from("generated"),
        &explicit_rows,
    )
    .expect("explicit emit spec");

    assert_eq!(spec.keys, vec![PolynomialGroupLayout::new(14, 1)]);
    assert!(spec.grouped_requests.is_empty());
}

#[test]
fn explicit_rows_accept_adaptive_families() {
    let args = parse_args_from(vec![
        "/tmp/akita-adaptive-explicit-test".into(),
        "--final-group".into(),
        "fp64_dense:8:1".into(),
    ])
    .expect("adaptive explicit family");

    assert_eq!(
        args.family_filter.as_deref(),
        Some(&["fp64_dense".into()][..])
    );
}

#[test]
fn explicit_group_rejects_source_metadata() {
    assert!(parse_explicit_group(ScheduleArtifactSet::Protocol, "fp128_onehot:14:1:256").is_err());
}

#[test]
fn strict_catalog_baseline_requires_a_baseline_path() {
    let error = parse_args_from(vec![
        "out".into(),
        "--require-catalog-baseline-match".into(),
    ])
    .err()
    .expect("strict baseline matching without a baseline must reject");
    assert!(error.contains("requires --catalog-baseline"));
}

#[test]
fn every_grouped_artifact_precommit_has_a_shipped_scalar_producer() {
    let artifact_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("artifacts")
        .join(akita_params::SCHEDULE_ARTIFACT_SET);
    let catalogs = ALL_GENERATED_FAMILIES
        .iter()
        .map(|family| {
            let path = artifact_dir.join(format!("{}.aks", family.family_name()));
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
            let catalog = akita_schedules::ValidatedScheduleCatalog::from_artifact_bytes(
                &bytes,
                family.family_name(),
                &(family.policy)(),
                family.ring_challenge_config,
            )
            .unwrap_or_else(|error| panic!("failed to load {}: {error}", family.family_name()));
            (family.family_name(), catalog)
        })
        .collect::<std::collections::BTreeMap<_, _>>();

    let scalar_producers = catalogs
        .iter()
        .flat_map(|(family, catalog)| {
            catalog
                .rows()
                .filter(|row| row.profiles().precommitteds.is_empty())
                .map(move |row| (*family, row.profiles().final_group))
        })
        .collect::<Vec<_>>();

    for (family, catalog) in &catalogs {
        for row in catalog.rows() {
            for precommitted in &row.profiles().precommitteds {
                assert!(
                    scalar_producers
                        .iter()
                        .any(|(_, producer)| producer == precommitted),
                    "family {family} contains a grouped precommit without an exact shipped scalar producer: {:?}",
                    precommitted.group,
                );
            }
        }
    }

    for (recursive_family, base_family) in [
        ("fp128_onehot_recursive", "fp128_onehot"),
        (
            "fp128_onehot_recursive_multi_chunk_w8r2",
            "fp128_onehot_multi_chunk",
        ),
        (
            "fp128_onehot_recursive_multi_chunk_w2r3",
            "fp128_onehot_multi_chunk_w2r3",
        ),
        (
            "fp128_onehot_recursive_multi_chunk_w4r3",
            "fp128_onehot_multi_chunk_w4r3",
        ),
        (
            "fp128_onehot_recursive_multi_chunk_w8r3",
            "fp128_onehot_multi_chunk_w8r3",
        ),
    ] {
        let recursive = catalogs
            .get(recursive_family)
            .unwrap_or_else(|| panic!("missing recursive artifact {recursive_family}"));
        let base_producers = scalar_producers
            .iter()
            .filter(|(family, _)| *family == base_family)
            .map(|(_, producer)| producer)
            .collect::<Vec<_>>();
        for row in recursive.rows() {
            for precommitted in &row.profiles().precommitteds {
                assert!(
                    base_producers.contains(&precommitted),
                    "recursive artifact {recursive_family} precommit is not produced by base family {base_family}: {:?}",
                    precommitted.group,
                );
            }
        }
    }
}

/// The projected-L2 set's dense row through the generator's path: the
/// family's spec plans its replayed row, the row is materialized with its
/// snapshot row and published, and the published bytes and the snapshot row
/// equal the checked-in artifact and snapshot.
#[cfg(feature = "projected-l2")]
#[test]
fn the_projected_l2_sets_replayed_row_regenerates_its_checked_in_bytes() {
    let set = ScheduleArtifactSet::ProjectedL2;
    let family = family_by_name(set, "fp128_dense_projected_l2").expect("a family of the set");
    let output_dir = std::env::temp_dir().join(format!(
        "akita-projected-l2-set-test-{}",
        std::process::id()
    ));
    let spec = emit_spec_with_overrides(
        set,
        family,
        &GenerationPreplans::default(),
        output_dir.clone(),
        &ExplicitRows::default(),
    )
    .expect("the family's emit spec");
    assert_eq!(spec.preplanned.len(), family.replayed_rows.len());

    let mut snapshot_rows = Vec::new();
    let outputs = render_schedule_artifact_outputs_with_validation(
        std::slice::from_ref(&spec),
        MaterializationDiagnostics::default(),
        |spec, entries| {
            snapshot_rows.extend(materialized_snapshot_rows(spec, entries)?);
            Ok(())
        },
    )
    .expect("the replayed row passes the emitter's audit");
    fs::create_dir_all(&output_dir).expect("create the test output");
    publish_artifact_outputs(outputs).expect("publish the replayed row");
    let file_name = "fp128_dense_projected_l2.aks";
    let bytes = fs::read(output_dir.join(file_name)).expect("read the published row");
    fs::remove_dir_all(&output_dir).expect("remove the test output");

    let artifacts = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts");
    let checked_in =
        fs::read(artifacts.join(set.directory()).join(file_name)).expect("the checked-in row");
    assert_eq!(
        bytes, checked_in,
        "the replay regenerates the checked-in bytes"
    );
    let snapshot = catalog_snapshot::parse_snapshot(
        &fs::read_to_string(artifacts.join(set.catalog_snapshot())).expect("the snapshot"),
    )
    .expect("parse the snapshot");
    let comparison = catalog_snapshot::compare_snapshots(
        snapshot
            .into_iter()
            .filter(|row| row.family == family.family_name())
            .collect(),
        snapshot_rows,
    )
    .expect("compare snapshots");
    assert_eq!(
        (
            comparison.added_rows,
            comparison.removed_rows,
            comparison.changed_rows
        ),
        (0, 0, 0)
    );
    assert_eq!(comparison.equal_rows, 1);
}
