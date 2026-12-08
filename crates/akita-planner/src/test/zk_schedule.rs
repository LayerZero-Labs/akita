use super::*;

use akita_config::{
    policy_of, proof_optimized::fp128::OneHot, CommitmentConfig, RecursiveCommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
use akita_params::whiteout::{
    b_randomness_columns, d_randomness_columns, AdmittedZkSchedule, ResidualGeometry,
    WhiteoutConfig, ZkOpeningSchedule, MASKED_LOG_BASIS, RESIDUAL_RANDOMNESS_LOG_BASIS,
};
use akita_params::{
    derive_transcript_grinding_plan_from_public_shape, ChunkedWitnessCfg, CommitmentPayloadMode,
    CommitmentSliceCount, CommittedGroupBatchProfile, FoldResponseSearch, GrindingQueryKind,
    FOLD_RESPONSE_NONCE_BITS,
};
use akita_schedules::{
    expanded_schedule_proof_estimate_bytes, ScheduleAdmission, ValidatedScheduleCatalog,
};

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
                            .residual_sigma_binding_min_rank(
                                a.sis_modulus_profile(),
                                a.ring_dimension(),
                                a.input_width(),
                            )
                            .unwrap()
                );
                assert!(a.output_rank() >= akita_params::whiteout::MIN_RESIDUAL_SIGMA_BINDING_RANK);
                assert!(
                    b.output_rank()
                        >= cfg
                            .residual_sigma_binding_min_rank(
                                b.sis_modulus_profile(),
                                b.ring_dimension(),
                                b.input_width(),
                            )
                            .unwrap()
                );
                assert!(b.output_rank() >= akita_params::whiteout::MIN_RESIDUAL_SIGMA_BINDING_RANK);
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
    assert_eq!(&view_bytes[..8], b"AKSCVFY3");
    assert!(ValidatedScheduleCatalog::from_verifier_view(
        &view_bytes,
        "fp128_onehot_zk_test",
        &policy,
        OneHot::ring_challenge_config,
    )
    .is_err());

    let clear_selection = clear_catalog.rows().next().unwrap().selection();
    let clear_view_bytes = clear_catalog
        .to_verifier_view(&[clear_selection])
        .expect("encode clear verifier view");
    assert_eq!(&clear_view_bytes[..8], b"AKSCVFY2");
    assert!(ValidatedScheduleCatalog::from_verifier_view_admitting(
        &clear_view_bytes,
        "fp128_onehot_clear_test",
        &policy,
        OneHot::ring_challenge_config,
        admission,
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

    // (a) A setup prefix strictly below `cut_level` passes catalog admission too.
    let profiles = CommittedGroupBatchProfile::from_profiles(vec![
        planned.schedule.root.params.own_group().profile,
    ])
    .unwrap();
    ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_offload_test",
        [(profiles.clone(), planned.schedule.clone())],
        &policy,
        Recursive::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .expect("offloaded ZK schedule below cut passes catalog admission");

    // (b) A setup prefix consumed at `cut_level` and (c) at `cut_level + 1`
    // are both rejected by standalone admission and catalog admission.
    let cut = WhiteoutConfig::DEFAULT.cut_level() as usize;
    let zero_rand_prefix = *prefix;
    assert_eq!(zero_rand_prefix.profile.randomness_columns, 0);

    for (label, recursive_index, expect_whiteout_in_catalog) in
        [("cut_level", cut - 1, true), ("cut_level + 1", cut, false)]
    {
        let mut mutated = planned.schedule.clone();
        let mut prefix_for_target = zero_rand_prefix;
        // Align the prefix's opening method with the target fold so execution
        // admission passes at `cut_level` and the Whiteout cut-boundary rule is
        // what rejects it during catalog admission.
        prefix_for_target.opening.opening_method = mutated.recursive_folds[recursive_index]
            .params
            .own_group()
            .opening
            .opening_method;
        mutated.recursive_folds[recursive_index]
            .params
            .set_setup_prefix(Some(prefix_for_target))
            .expect("insert setup prefix");

        let standalone = ZkOpeningSchedule::admit(&mutated, source, policy.claim_ext_degree)
            .expect_err("forbidden cut-boundary setup prefix must fail standalone admission");
        assert!(
            matches!(standalone, AkitaError::InvalidSetup(ref msg) if msg.contains("forbidden zero-knowledge cut boundary")),
            "{label}: unexpected standalone error {standalone:?}"
        );

        let catalog_err = ValidatedScheduleCatalog::try_new_admitting(
            "fp128_onehot_zk_offload_test",
            [(profiles.clone(), mutated)],
            &policy,
            Recursive::ring_challenge_config,
            ScheduleAdmission::ZeroKnowledge(source),
        )
        .expect_err("forbidden cut-boundary setup prefix must fail catalog admission");
        if expect_whiteout_in_catalog {
            assert!(
                matches!(catalog_err, AkitaError::InvalidSetup(ref msg) if msg.contains("forbidden zero-knowledge cut boundary")),
                "{label}: unexpected catalog error {catalog_err:?}"
            );
        } else {
            assert!(
                matches!(catalog_err, AkitaError::InvalidSetup(_)),
                "{label}: unexpected catalog error {catalog_err:?}"
            );
        }
    }
}

#[test]
fn admission_and_catalog_reject_narrowed_residual_inner_log_basis() {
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
    let profiles =
        CommittedGroupBatchProfile::from_profiles(vec![zk.root.params.own_group().profile])
            .unwrap();

    // Narrow ONLY the residual inner `log_basis` from 3 to 2, leaving
    // `num_digits = 1`, matrix widths, and Σ-binding ranks valid.
    let cut = WhiteoutConfig::DEFAULT.cut_level() as usize;
    let mut narrowed = zk.clone();
    let residual_own = narrowed.recursive_folds[cut].params.own_group_mut();
    assert_eq!(residual_own.profile.inner.digits.num_digits, 1);
    assert!(residual_own.profile.inner.digits.log_basis >= MASKED_LOG_BASIS);
    residual_own.profile.inner.digits.log_basis = MASKED_LOG_BASIS - 1;

    let standalone = ZkOpeningSchedule::admit(&narrowed, source, policy.claim_ext_degree)
        .expect_err("narrowed residual inner log_basis must fail standalone admission");
    assert!(
        matches!(standalone, AkitaError::InvalidSetup(ref msg) if msg.contains("below predecessor witness log_basis")),
        "unexpected standalone error: {standalone:?}"
    );

    let catalog_err = ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_residual_basis",
        [(profiles.clone(), narrowed)],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .expect_err("narrowed residual inner log_basis must fail catalog admission");
    assert!(
        matches!(catalog_err, AkitaError::InvalidSetup(ref msg) if msg.contains("below predecessor witness log_basis")),
        "unexpected catalog error: {catalog_err:?}"
    );

    // Narrow ONLY masked recursive level 1's own inner `log_basis` from 3 to 2,
    // leaving `num_digits = 1`, widths, and one-shot fold depth valid.
    let mut narrowed_masked = zk;
    let level1_own = narrowed_masked.recursive_folds[0].params.own_group_mut();
    assert_eq!(level1_own.profile.inner.digits.num_digits, 1);
    assert!(level1_own.profile.inner.digits.log_basis >= MASKED_LOG_BASIS);
    level1_own.profile.inner.digits.log_basis = MASKED_LOG_BASIS - 1;

    let masked_standalone =
        ZkOpeningSchedule::admit(&narrowed_masked, source, policy.claim_ext_degree)
            .expect_err("narrowed masked recursive inner log_basis must fail standalone admission");
    assert!(
        matches!(masked_standalone, AkitaError::InvalidSetup(ref msg) if msg.contains("below predecessor witness log_basis")),
        "unexpected masked standalone error: {masked_standalone:?}"
    );

    let masked_catalog_err = ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_masked_basis",
        [(profiles, narrowed_masked)],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .expect_err("narrowed masked recursive inner log_basis must fail catalog admission");
    assert!(
        matches!(masked_catalog_err, AkitaError::InvalidSetup(ref msg) if msg.contains("below predecessor witness log_basis")),
        "unexpected masked catalog error: {masked_catalog_err:?}"
    );
}

#[derive(Clone, Copy, Debug)]
struct TestZkOneHot;

impl CommitmentConfig for TestZkOneHot {
    type Field = <OneHot as CommitmentConfig>::Field;
    type ExtField = <OneHot as CommitmentConfig>::ExtField;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        OneHot::RING_DIMENSION_SCHEDULE;
    const EXT_DEGREE: usize = OneHot::EXT_DEGREE;
    const IS_ZK: bool = true;

    fn schedule_family_name() -> &'static str {
        OneHot::schedule_family_name()
    }

    fn decomposition() -> akita_params::DecompositionParams {
        OneHot::decomposition()
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        OneHot::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        OneHot::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        OneHot::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        OneHot::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        OneHot::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        OneHot::recursive_setup_planning()
    }
}

#[derive(Clone, Copy, Debug)]
struct TestZkOneHotAltDefaultBasis;

impl CommitmentConfig for TestZkOneHotAltDefaultBasis {
    type Field = <OneHot as CommitmentConfig>::Field;
    type ExtField = <OneHot as CommitmentConfig>::ExtField;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        OneHot::RING_DIMENSION_SCHEDULE;
    const EXT_DEGREE: usize = OneHot::EXT_DEGREE;
    const IS_ZK: bool = true;

    fn schedule_family_name() -> &'static str {
        OneHot::schedule_family_name()
    }

    fn decomposition() -> akita_params::DecompositionParams {
        akita_params::DecompositionParams {
            log_basis: OneHot::decomposition().log_basis + 1,
            ..OneHot::decomposition()
        }
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        OneHot::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        OneHot::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        OneHot::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        OneHot::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        OneHot::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        OneHot::recursive_setup_planning()
    }
}

#[test]
fn trusted_schedule_catalog_enforces_zk_admission_mode_and_root_source_contract() {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<OneHot>(chunking);
    let source = OneHot::committed_source_contract().unwrap();

    let clear_key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(16));
    let clear = find_schedule(
        &clear_key,
        source,
        &[],
        &policy,
        OneHot::ring_challenge_config,
    )
    .expect("clear schedule")
    .schedule;
    let clear_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![clear.root.params.own_group().profile])
            .unwrap();
    let clear_catalog = ValidatedScheduleCatalog::try_new(
        OneHot::schedule_family_name(),
        [(clear_profiles, clear)],
        &policy,
        OneHot::ring_challenge_config,
    )
    .expect("clear catalog");
    let clear_json = clear_catalog.to_artifact_bytes().expect("clear JSON");
    assert!(
        !std::str::from_utf8(&clear_json)
            .expect("UTF-8 clear JSON")
            .contains("\"zk_root_source\""),
        "clear JSON artifact must omit zk_root_source"
    );
    let clear_sel = clear_catalog.rows().next().unwrap().selection();
    let clear_view = clear_catalog
        .to_verifier_view(&[clear_sel])
        .expect("clear view");

    let zk_key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let zk = find_zk_schedule(
        &zk_key,
        source,
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
    )
    .expect("ZK schedule")
    .schedule;
    let zk_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![zk.root.params.own_group().profile])
            .unwrap();
    let zk_catalog = ValidatedScheduleCatalog::try_new_admitting(
        OneHot::schedule_family_name(),
        [(zk_profiles.clone(), zk.clone())],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .expect("ZK catalog with OneHot clear family and policy");
    let zk_json = zk_catalog.to_artifact_bytes().expect("ZK JSON");
    let zk_sel = zk_catalog.rows().next().unwrap().selection();
    let zk_view = zk_catalog.to_verifier_view(&[zk_sel]).expect("ZK view");

    // Clear config (`IS_ZK == false`) must reject a ZK catalog even when family
    // and policy match exactly.
    let clear_err = TrustedScheduleCatalog::<OneHot>::new(zk_catalog.clone(), chunking)
        .expect_err("clear config must reject ZK catalog");
    assert!(
        matches!(clear_err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
        "unexpected error: {clear_err:?}"
    );
    let clear_json_err = TrustedScheduleCatalog::<OneHot>::from_artifact_bytes(&zk_json, chunking)
        .expect_err("clear config must reject ZK JSON");
    assert!(
        matches!(clear_json_err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
        "unexpected error: {clear_json_err:?}"
    );
    assert!(TrustedScheduleCatalog::<OneHot>::from_verifier_view(&zk_view, chunking).is_err());

    // ZK config (`IS_ZK == true`) must accept the matching ZK catalog, JSON,
    // and verifier view, and reject the clear equivalents.
    let bound_zk = TrustedScheduleCatalog::<TestZkOneHot>::new(zk_catalog.clone(), chunking)
        .expect("ZK config binds matching ZK catalog");
    assert_eq!(
        bound_zk.admission(),
        ScheduleAdmission::ZeroKnowledge(source)
    );
    let bound_zk_json =
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&zk_json, chunking)
            .expect("ZK config loads matching ZK JSON artifact");
    assert_eq!(bound_zk_json.catalog_digest(), zk_catalog.catalog_digest());
    let bound_zk_view =
        TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&zk_view, chunking)
            .expect("ZK config loads matching ZK verifier view");
    assert_eq!(bound_zk_view.catalog_digest(), zk_catalog.catalog_digest());

    let zk_err = TrustedScheduleCatalog::<TestZkOneHot>::new(clear_catalog, chunking)
        .expect_err("ZK config must reject clear catalog");
    assert!(
        matches!(zk_err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
        "unexpected error: {zk_err:?}"
    );
    let zk_clear_json_err =
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&clear_json, chunking)
            .expect_err("ZK config must reject clear JSON");
    assert!(
        matches!(zk_clear_json_err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
        "unexpected error: {zk_clear_json_err:?}"
    );
    assert!(
        TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&clear_view, chunking).is_err()
    );

    // Stripping `zk_root_source` from a ZK JSON artifact must be rejected
    // before row admission.
    let zk_json_str = std::str::from_utf8(&zk_json).expect("UTF-8 ZK JSON");
    let zk_field_start = zk_json_str
        .find("  \"zk_root_source\":")
        .expect("ZK JSON contains zk_root_source");
    let rows_field_start = zk_json_str[zk_field_start..]
        .find("  \"rows\":")
        .expect("ZK JSON contains rows after zk_root_source")
        + zk_field_start;
    let stripped_zk_json = format!(
        "{}{}",
        &zk_json_str[..zk_field_start],
        &zk_json_str[rows_field_start..]
    );
    let stripped_err = TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(
        stripped_zk_json.as_bytes(),
        chunking,
    )
    .expect_err("ZK config must reject ZK JSON missing zk_root_source");
    assert!(
        matches!(stripped_err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
        "unexpected error: {stripped_err:?}"
    );

    // Construct a second valid producer contract differing ONLY in default
    // `decomposition.log_basis` so the exact same family, policy, and ZK row
    // pass numerical sizing under both contracts.
    let contract_b = TestZkOneHotAltDefaultBasis::committed_source_contract()
        .expect("alternate-basis producer contract");
    assert_ne!(contract_b, source);
    let contract_b_same_policy_catalog = ValidatedScheduleCatalog::try_new_admitting(
        OneHot::schedule_family_name(),
        [(zk_profiles.clone(), zk.clone())],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(contract_b),
    )
    .expect("same ZK row passes numerical sizing under contract B");
    assert_ne!(
        contract_b_same_policy_catalog.catalog_digest(),
        zk_catalog.catalog_digest(),
        "ZK catalog digest must bind the root producer contract"
    );
    let contract_b_same_policy_json = contract_b_same_policy_catalog
        .to_artifact_bytes()
        .expect("export ZK JSON under contract B");
    let contract_b_same_policy_sel = contract_b_same_policy_catalog
        .rows()
        .next()
        .unwrap()
        .selection();
    let contract_b_same_policy_view = contract_b_same_policy_catalog
        .to_verifier_view(&[contract_b_same_policy_sel])
        .expect("export ZK verifier view under contract B");
    assert_ne!(contract_b_same_policy_json, zk_json);
    assert_ne!(contract_b_same_policy_view, zk_view);

    // All three `TrustedScheduleCatalog` entry points under contract A
    // (`TestZkOneHot`) must reject contract B's catalog, JSON, and `AKSCVFY3`
    // view even though family, policy digest, and row sizing all match.
    for (label, err) in [
        (
            "new",
            TrustedScheduleCatalog::<TestZkOneHot>::new(
                contract_b_same_policy_catalog.clone(),
                chunking,
            )
            .expect_err("new must reject mismatched ZK root producer contract"),
        ),
        (
            "from_artifact_bytes",
            TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(
                &contract_b_same_policy_json,
                chunking,
            )
            .expect_err("from_artifact_bytes must reject mismatched ZK root producer contract"),
        ),
        (
            "from_verifier_view",
            TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(
                &contract_b_same_policy_view,
                chunking,
            )
            .expect_err("from_verifier_view must reject mismatched ZK root producer contract"),
        ),
    ] {
        assert!(
            matches!(err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
            "{label}: unexpected error {err:?}"
        );
    }

    // All three entry points accept the exact same catalog and encodings under
    // contract B.
    contract_b_same_policy_catalog
        .validate_binding_admitting(
            OneHot::schedule_family_name(),
            &policy,
            OneHot::ring_challenge_config,
            ScheduleAdmission::ZeroKnowledge(contract_b),
        )
        .expect("validate_binding_admitting accepts matching contract B");
    let decoded_b_json = ValidatedScheduleCatalog::from_artifact_bytes_admitting(
        &contract_b_same_policy_json,
        OneHot::schedule_family_name(),
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(contract_b),
    )
    .expect("JSON loader accepts matching contract B");
    assert_eq!(
        decoded_b_json.catalog_digest(),
        contract_b_same_policy_catalog.catalog_digest()
    );
    assert_eq!(
        decoded_b_json.admission(),
        ScheduleAdmission::ZeroKnowledge(contract_b)
    );
    let decoded_b_view = ValidatedScheduleCatalog::from_verifier_view_admitting(
        &contract_b_same_policy_view,
        OneHot::schedule_family_name(),
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(contract_b),
    )
    .expect("AKSCVFY3 loader accepts matching contract B");
    assert_eq!(
        decoded_b_view.catalog_digest(),
        contract_b_same_policy_catalog.catalog_digest()
    );
    assert_eq!(
        decoded_b_view.admission(),
        ScheduleAdmission::ZeroKnowledge(contract_b)
    );

    // And a `TrustedScheduleCatalog` for `TestZkOneHotAltDefaultBasis` accepts
    // its own contract-B catalog across all three entry points while
    // `TestZkOneHot` rejects all three.
    let policy_b = policy_of::<TestZkOneHotAltDefaultBasis>(chunking);
    let catalog_b = ValidatedScheduleCatalog::try_new_admitting(
        TestZkOneHotAltDefaultBasis::schedule_family_name(),
        [(zk_profiles, zk)],
        &policy_b,
        TestZkOneHotAltDefaultBasis::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(contract_b),
    )
    .expect("ZK catalog for TestZkOneHotAltDefaultBasis");
    let json_b = catalog_b.to_artifact_bytes().expect("JSON for contract B");
    let sel_b = catalog_b.rows().next().unwrap().selection();
    let view_b = catalog_b
        .to_verifier_view(&[sel_b])
        .expect("AKSCVFY3 view for contract B");
    assert_eq!(
        TrustedScheduleCatalog::<TestZkOneHotAltDefaultBasis>::new(catalog_b.clone(), chunking)
            .expect("contract B config accepts via new")
            .catalog_digest(),
        catalog_b.catalog_digest()
    );
    assert_eq!(
        TrustedScheduleCatalog::<TestZkOneHotAltDefaultBasis>::from_artifact_bytes(
            &json_b, chunking
        )
        .expect("contract B config accepts via from_artifact_bytes")
        .catalog_digest(),
        catalog_b.catalog_digest()
    );
    assert_eq!(
        TrustedScheduleCatalog::<TestZkOneHotAltDefaultBasis>::from_verifier_view(
            &view_b, chunking
        )
        .expect("contract B config accepts via from_verifier_view")
        .catalog_digest(),
        catalog_b.catalog_digest()
    );
    assert!(TrustedScheduleCatalog::<TestZkOneHot>::new(catalog_b, chunking).is_err());
    assert!(
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&json_b, chunking).is_err()
    );
    assert!(TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&view_b, chunking).is_err());

    // A ZK catalog admitted under a different source class must also be
    // rejected across all three entry points by `TestZkOneHot`.
    let other_source = CommittedSourceContract::try_new(
        CommittedSourceClass::BalancedSignedDigit,
        OneHot::decomposition(),
    )
    .expect("alternate source contract");
    assert_ne!(other_source, source);
    let other_zk = find_zk_schedule(
        &zk_key,
        other_source,
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
    )
    .expect("ZK schedule under alternate source")
    .schedule;
    let other_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![other_zk.root.params.own_group().profile])
            .unwrap();
    let other_zk_catalog = ValidatedScheduleCatalog::try_new_admitting(
        OneHot::schedule_family_name(),
        [(other_profiles, other_zk)],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(other_source),
    )
    .expect("ZK catalog under alternate root source");
    let other_zk_json = other_zk_catalog
        .to_artifact_bytes()
        .expect("alternate source ZK JSON");
    let other_zk_sel = other_zk_catalog.rows().next().unwrap().selection();
    let other_zk_view = other_zk_catalog
        .to_verifier_view(&[other_zk_sel])
        .expect("alternate source ZK view");
    for (label, err) in [
        (
            "new",
            TrustedScheduleCatalog::<TestZkOneHot>::new(other_zk_catalog, chunking)
                .expect_err("ZK config must reject ZK catalog with mismatched source class"),
        ),
        (
            "from_artifact_bytes",
            TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&other_zk_json, chunking)
                .expect_err("ZK config must reject ZK JSON with mismatched source class"),
        ),
        (
            "from_verifier_view",
            TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&other_zk_view, chunking)
                .expect_err("ZK config must reject ZK view with mismatched source class"),
        ),
    ] {
        assert!(
            matches!(err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
            "{label}: unexpected error {err:?}"
        );
    }
}

#[test]
fn zk_schedule_estimate_matches_bound_grinding_plan_and_expanded_estimator() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));

    for cut_level in [2, 3] {
        let cfg = WhiteoutConfig::new(cut_level, 7, 80, 128).unwrap();
        let planned = find_zk_schedule(
            &key,
            source,
            &[],
            &policy,
            OneHot::ring_challenge_config,
            ZkOpeningSchedule::from_config(cfg),
        )
        .unwrap_or_else(|err| panic!("plan ZK schedule for cut_level={cut_level}: {err}"));

        let grinding_plan = derive_transcript_grinding_plan_from_public_shape(
            &planned.schedule,
            &key.opening_layout().unwrap(),
            policy.transcript_grinding_order().unwrap(),
            policy.claim_ext_degree,
            None,
        )
        .expect("bound ZK grinding plan");

        assert_eq!(
            planned.estimate.nonce_max_bytes,
            grinding_plan.nonce_max_bytes(),
            "cut_level={cut_level}: cached nonce_max_bytes must match bound ZK grinding plan"
        );
        assert_eq!(
            planned.estimate.estimated_proof_payload_bytes().unwrap(),
            expanded_schedule_proof_estimate_bytes(&key, &planned.schedule, &policy).unwrap(),
            "cut_level={cut_level}: cached proof bytes must match expanded estimator"
        );
    }
}
