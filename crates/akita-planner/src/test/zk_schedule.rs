use super::*;

use akita_config::{
    policy_of, proof_optimized::fp128::OneHot, CommitmentConfig, RecursiveCommitmentConfig,
};
use akita_params::whiteout::{
    b_randomness_columns, d_randomness_columns, AdmittedZkSchedule, ResidualGeometry,
    WhiteoutConfig, ZkOpeningSchedule, MASKED_LOG_BASIS, RESIDUAL_RANDOMNESS_LOG_BASIS,
};
use akita_params::{
    derive_transcript_grinding_plan_from_public_shape, CommitmentPayloadMode, CommitmentSliceCount,
    CommittedGroupBatchProfile, FoldResponseSearch, GrindingQueryKind, FOLD_RESPONSE_NONCE_BITS,
};
use akita_schedules::{ScheduleAdmission, ValidatedScheduleCatalog};

fn zk_policy_for<Cfg: CommitmentConfig>() -> PlannerPolicy {
    policy_of::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
}

#[test]
fn plans_and_admits_default_and_alternate_whiteout_configs() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let configs = [
        WhiteoutConfig::DEFAULT,
        WhiteoutConfig::new(2, 7, 80, 128).unwrap(),
        WhiteoutConfig::new(2, 8, 512, 256).unwrap(),
        WhiteoutConfig::new(3, 8, 80, 256).unwrap(),
    ];

    let mut descriptors = Vec::new();
    for cfg in configs {
        let zk = ZkOpeningSchedule::from_config(cfg);
        let planned = find_zk_schedule(
            &key,
            source,
            &[],
            &policy,
            OneHot::ring_challenge_config,
            zk,
        )
        .unwrap_or_else(|err| panic!("failed to plan ZK schedule for {cfg:?}: {err}"));

        let schedule = &planned.schedule;
        assert_eq!(schedule.zk, Some(zk));
        let admitted =
            AdmittedZkSchedule::new(schedule, source, policy.claim_ext_degree).expect("admit ZK");
        assert_eq!(admitted.zk(), zk);

        let residual =
            ResidualGeometry::new(admitted, policy.decomposition.field_bits()).expect("residual");
        assert_eq!(residual.config, cfg);
        assert_eq!(residual.cut_level, cfg.cut_level());
        assert_eq!(residual.witness_log_basis, MASKED_LOG_BASIS);
        assert_eq!(residual.randomness_log_basis, RESIDUAL_RANDOMNESS_LOG_BASIS);
        assert_eq!(
            residual.profile.inner.matrix.ring_dimension(),
            cfg.residual_ring_dimension()
        );
        assert_eq!(
            residual.profile.outer.matrix.ring_dimension(),
            cfg.residual_ring_dimension()
        );
        assert!(residual.commitment_len().unwrap() > 0);
        assert!(residual.public_spans.is_empty());

        let cut = cfg.cut_level() as usize;
        let levels = std::iter::once(&schedule.root.params)
            .chain(schedule.recursive_folds.iter().map(|fold| &fold.params));
        for (level, params) in levels.enumerate() {
            let own = params.own_group();
            if level <= cut {
                assert_eq!(
                    own.profile.randomness_columns,
                    b_randomness_columns(own).unwrap()
                );
                assert_eq!(
                    params.open_randomness_columns,
                    d_randomness_columns(params).unwrap()
                );
                assert_eq!(params.open().digits.log_basis, MASKED_LOG_BASIS);
            } else if level == cut + 1 {
                assert_eq!(params.payload_mode, CommitmentPayloadMode::Raw);
                assert_eq!(own.profile.outer_slice_count, CommitmentSliceCount::ONE);
                assert_eq!(params.open_randomness_columns, 0);
                assert_eq!(
                    own.profile.randomness_columns,
                    b_randomness_columns(own).unwrap()
                );
                assert_eq!(own.profile.inner.digits.num_digits, 1);
                assert_eq!(params.role_dims().d_a(), cfg.residual_ring_dimension());
                assert_eq!(params.role_dims().d_b(), cfg.residual_ring_dimension());
                let a = &own.profile.inner.matrix;
                let b = &own.profile.outer.matrix;
                assert!(
                    a.output_rank()
                        >= cfg
                            .sigma_binding_min_rank(
                                a.sis_modulus_profile(),
                                a.ring_dimension(),
                                a.input_width(),
                            )
                            .unwrap()
                );
                assert!(
                    b.output_rank()
                        >= cfg
                            .sigma_binding_min_rank(
                                b.sis_modulus_profile(),
                                b.ring_dimension(),
                                b.input_width(),
                            )
                            .unwrap()
                );
            } else {
                assert_eq!(own.profile.randomness_columns, 0);
                assert_eq!(params.open_randomness_columns, 0);
            }
        }

        // Grinding plan makes masked levels one-shot and later levels ground.
        let plan = derive_transcript_grinding_plan_from_public_shape(
            schedule,
            &key.opening_layout().unwrap(),
            policy.transcript_grinding_order().unwrap(),
            policy.claim_ext_degree,
            None,
        )
        .expect("ZK grinding plan");
        let fold_runs: Vec<_> = plan
            .runs()
            .iter()
            .filter(|run| run.kind() == GrindingQueryKind::FoldResponse)
            .collect();
        assert_eq!(fold_runs.len(), schedule.num_fold_levels());
        for run in fold_runs {
            let level = run.site().level() as usize;
            if level <= cut {
                assert_eq!(run.nonce_bits(), 0);
                assert_eq!(
                    run.fold_response_search(),
                    Some(FoldResponseSearch::OneShot)
                );
            } else {
                assert_eq!(run.nonce_bits(), FOLD_RESPONSE_NONCE_BITS);
                assert_eq!(run.fold_response_search(), Some(FoldResponseSearch::Grind));
            }
        }

        descriptors.push(schedule.canonical_descriptor_bytes());
    }

    // Distinct WhiteoutConfig parameters yield distinct descriptors.
    let unique: std::collections::BTreeSet<_> = descriptors.iter().collect();
    assert_eq!(unique.len(), configs.len());
}

#[test]
fn catalog_admission_separates_clear_and_zk_and_roundtrips_artifacts() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let clear_key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(16));
    let zk_key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));

    let clear = find_schedule(
        &clear_key,
        source,
        &[],
        &policy,
        OneHot::ring_challenge_config,
    )
    .expect("clear schedule")
    .schedule;
    assert_eq!(clear.zk, None);
    let clear_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![clear.root.params.own_group().profile])
            .unwrap();

    // Clear catalog JSON encoding must omit `zk` to keep clear catalog artifacts byte-identical.
    let clear_catalog = ValidatedScheduleCatalog::try_new(
        "fp128_onehot_clear_test",
        [(clear_profiles.clone(), clear.clone())],
        &policy,
        OneHot::ring_challenge_config,
    )
    .expect("clear catalog");
    let clear_json_bytes = clear_catalog.to_artifact_bytes().expect("clear JSON bytes");
    let clear_json = std::str::from_utf8(&clear_json_bytes).expect("UTF-8 JSON");
    assert!(
        !clear_json.contains("\"zk\""),
        "clear schedule JSON must omit zk field"
    );

    let zk_cfg = WhiteoutConfig::DEFAULT;
    let zk = find_zk_schedule(
        &zk_key,
        source,
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::from_config(zk_cfg),
    )
    .expect("ZK schedule")
    .schedule;
    let zk_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![zk.root.params.own_group().profile])
            .unwrap();

    // Changing only `rej1_alpha` changes canonical descriptor bytes.
    let mut alt_alpha = zk.clone();
    alt_alpha.zk = Some(ZkOpeningSchedule::from_config(
        WhiteoutConfig::new(3, 7, 160, 128).unwrap(),
    ));
    assert_ne!(
        zk.canonical_descriptor_bytes(),
        alt_alpha.canonical_descriptor_bytes()
    );

    // Clear catalog rejects ZK row; ZK catalog rejects clear row.
    assert!(ValidatedScheduleCatalog::try_new(
        "fp128_onehot_zk_test",
        [(zk_profiles.clone(), zk.clone())],
        &policy,
        OneHot::ring_challenge_config,
    )
    .is_err());
    assert!(ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_test",
        [(clear_profiles.clone(), clear.clone())],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .is_err());

    // ZK catalog accepts ZK row and roundtrips through JSON artifact and binary verifier view.
    let admission = ScheduleAdmission::ZeroKnowledge(source);
    let catalog = ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_test",
        [(zk_profiles, zk.clone())],
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .expect("admit ZK catalog");
    assert_eq!(catalog.admission(), admission);

    let json_bytes = catalog.to_artifact_bytes().expect("encode ZK JSON catalog");
    assert!(ValidatedScheduleCatalog::from_artifact_bytes(
        &json_bytes,
        "fp128_onehot_zk_test",
        &policy,
        OneHot::ring_challenge_config,
    )
    .is_err());
    let decoded_json = ValidatedScheduleCatalog::from_artifact_bytes_admitting(
        &json_bytes,
        "fp128_onehot_zk_test",
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .expect("decode ZK JSON catalog");
    assert_eq!(decoded_json.catalog_digest(), catalog.catalog_digest());

    let selection = catalog.rows().next().unwrap().selection();
    let view_bytes = catalog
        .to_verifier_view(&[selection])
        .expect("encode ZK verifier view");
    assert!(ValidatedScheduleCatalog::from_verifier_view(
        &view_bytes,
        "fp128_onehot_zk_test",
        &policy,
        OneHot::ring_challenge_config,
    )
    .is_err());
    let decoded_view = ValidatedScheduleCatalog::from_verifier_view_admitting(
        &view_bytes,
        "fp128_onehot_zk_test",
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .expect("decode ZK verifier view");
    assert_eq!(decoded_view.catalog_digest(), catalog.catalog_digest());
    assert_eq!(
        decoded_view
            .resolve_selection(selection)
            .unwrap()
            .schedule(),
        &zk
    );
}

#[test]
fn admit_rejects_tampered_zk_schedules() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let zk = find_zk_schedule(
        &key,
        source,
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
    )
    .expect("ZK schedule")
    .schedule;

    // Extension claims rejected.
    assert!(ZkOpeningSchedule::admit(&zk, source, 2).is_err());

    // Missing cut rejected.
    let mut no_zk = zk.clone();
    no_zk.zk = None;
    assert!(matches!(
        ZkOpeningSchedule::admit(&no_zk, source, 1),
        Err(AkitaError::UnsupportedSchedule(_))
    ));

    // Wrong D randomness rejected.
    let mut wrong_d = zk.clone();
    wrong_d.root.params.open_randomness_columns = 0;
    assert!(ZkOpeningSchedule::admit(&wrong_d, source, 1).is_err());

    // Wrong B randomness rejected.
    let mut wrong_b = zk.clone();
    wrong_b
        .root
        .params
        .own_group_mut()
        .profile
        .randomness_columns = 0;
    assert!(ZkOpeningSchedule::admit(&wrong_b, source, 1).is_err());

    // Residual ring dimension mismatch rejected.
    let mut wrong_dim = zk.clone();
    wrong_dim.zk = Some(ZkOpeningSchedule::from_config(
        WhiteoutConfig::new(3, 7, 80, 256).unwrap(),
    ));
    assert!(ZkOpeningSchedule::admit(&wrong_dim, source, 1).is_err());

    // Fold digits below one-shot requirement rejected.
    let mut weak_fold = zk.clone();
    weak_fold
        .root
        .params
        .own_group_mut()
        .opening
        .num_digits_fold -= 1;
    assert!(ZkOpeningSchedule::admit(&weak_fold, source, 1).is_err());
}

#[test]
fn zk_schedule_with_forced_root_offload_keeps_setup_prefix_unmasked() {
    type Recursive = RecursiveCommitmentConfig<OneHot>;
    let policy = zk_policy_for::<Recursive>();
    let source = Recursive::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));

    let planned = find_zk_schedule_offloading_the_root_for_test(
        &key,
        source,
        &[],
        &policy,
        Recursive::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
    )
    .expect("offloaded ZK schedule");

    let level1 = &planned.schedule.recursive_folds[0].params;
    let prefix = level1
        .setup_prefix()
        .expect("level 1 must consume root setup prefix");
    assert_eq!(prefix.profile.randomness_columns, 0);
    assert_eq!(
        level1.own_group().profile.randomness_columns,
        b_randomness_columns(level1.own_group()).unwrap()
    );
    assert_eq!(
        level1.open_randomness_columns,
        d_randomness_columns(level1).unwrap()
    );
    ZkOpeningSchedule::admit(&planned.schedule, source, policy.claim_ext_degree)
        .expect("offloaded ZK schedule passes admission");
}
