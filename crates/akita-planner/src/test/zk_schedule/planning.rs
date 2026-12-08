use akita_config::{proof_optimized::fp128::OneHot, CommitmentConfig, RecursiveCommitmentConfig};
use akita_error::AkitaError;
use akita_params::whiteout::{
    b_randomness_columns, d_randomness_columns, AdmittedZkSchedule, ResidualGeometry,
    WhiteoutConfig, ZkOpeningSchedule, MASKED_LOG_BASIS, RESIDUAL_RANDOMNESS_LOG_BASIS,
};
use akita_params::{
    derive_transcript_grinding_plan_from_public_shape, CommitmentPayloadMode, CommitmentSliceCount,
    FoldResponseSearch, GrindingQueryKind, PolynomialGroupLayout, ScheduleLookupKey,
    FOLD_RESPONSE_NONCE_BITS,
};
use akita_schedules::{
    expanded_schedule_proof_estimate_bytes, ScheduleAdmission, ValidatedScheduleCatalog,
};

use crate::planner::{find_zk_schedule, find_zk_schedule_offloading_the_root_for_test};

use super::fixtures::{catalog_row, zk_policy_for};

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
    ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_offload_test",
        [catalog_row(planned.schedule.clone())],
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
            [catalog_row(mutated)],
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
