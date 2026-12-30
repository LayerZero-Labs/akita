use akita_config::{proof_optimized::fp128::OneHot, CommitmentConfig, RecursiveCommitmentConfig};
use akita_error::AkitaError;
use akita_params::zk::{
    eval_blinding_cols, outer_blinding_cols, AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry,
    ZkOpeningSchedule, BLINDING_LOG_BASIS, MASKED_LOG_BASIS,
};
use akita_params::{
    derive_transcript_grinding_plan_from_public_shape, CommitmentPayloadMode, CommitmentSliceCount,
    FoldResponseSearch, GrindingQueryKind, PolynomialGroupLayout, ScheduleLookupKey,
    FOLD_RESPONSE_NONCE_BITS,
};
use akita_schedules::{
    expanded_schedule_proof_estimate_bytes, ScheduleAdmission, ValidatedScheduleCatalog,
};

use crate::find_zk_schedule;
use crate::planner::find_zk_schedule_with;
use crate::schedule_params::RootOffload;

use super::fixtures::{catalog_row, zk_policy_for};

#[test]
fn plans_and_admits_default_and_alternate_akita_zk_configs() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    // Every cut level in 2..=7 and both response-digit counts. This key has
    // no schedule with a residual ring dimension of 512.
    let configs = [
        AkitaZkConfig::DEFAULT,
        AkitaZkConfig::new(2, 7, 128).unwrap(),
        AkitaZkConfig::new(2, 8, 256).unwrap(),
        AkitaZkConfig::new(3, 8, 256).unwrap(),
        AkitaZkConfig::new(4, 7, 256).unwrap(),
        AkitaZkConfig::new(5, 8, 128).unwrap(),
        AkitaZkConfig::new(6, 7, 256).unwrap(),
        AkitaZkConfig::new(7, 7, 128).unwrap(),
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

        let residual = ResidualGeometry::new(admitted).expect("residual");
        assert_eq!(residual.config, cfg);
        assert_eq!(residual.cut_level, cfg.cut_level());
        assert_eq!(residual.witness_log_basis, MASKED_LOG_BASIS);
        assert_eq!(residual.randomness_log_basis, BLINDING_LOG_BASIS);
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

        // The level after the cut must be a fold, not the terminal.
        let cut = cfg.cut_level() as usize;
        let mut too_short = schedule.clone();
        too_short.recursive_folds.truncate(cut);
        let err = ZkOpeningSchedule::admit(&too_short, source, policy.claim_ext_degree)
            .expect_err("a cut that reaches the terminal");
        assert!(
            matches!(&err, AkitaError::InvalidSetup(msg)
                if msg.contains(&format!("cut level {cut} reaches the terminal witness"))),
            "{err:?}"
        );

        let levels = std::iter::once(&schedule.root.params)
            .chain(schedule.recursive_folds.iter().map(|fold| &fold.params));
        for (level, params) in levels.enumerate() {
            let own = params.own_group();
            if level <= cut {
                assert_eq!(own.profile.blinding_cols, outer_blinding_cols(own).unwrap());
                assert_eq!(
                    params.eval_blinding_cols,
                    eval_blinding_cols(params).unwrap()
                );
                assert_eq!(params.open().digits.log_basis, MASKED_LOG_BASIS);
            } else if level == cut + 1 {
                assert_eq!(params.payload_mode, CommitmentPayloadMode::Raw);
                assert_eq!(own.opening.log_basis_open, BLINDING_LOG_BASIS);
                assert_eq!(own.profile.outer_slice_count, CommitmentSliceCount::ONE);
                assert_eq!(params.eval_blinding_cols, 0);
                assert_eq!(own.profile.blinding_cols, outer_blinding_cols(own).unwrap());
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
                assert!(a.output_rank() >= akita_params::zk::MIN_RESIDUAL_SIGMA_BINDING_RANK);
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
                assert!(b.output_rank() >= akita_params::zk::MIN_RESIDUAL_SIGMA_BINDING_RANK);
            } else {
                assert_eq!(own.profile.blinding_cols, 0);
                assert_eq!(params.eval_blinding_cols, 0);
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

    // Distinct AkitaZkConfig parameters yield distinct descriptors.
    let unique: std::collections::BTreeSet<_> = descriptors.iter().collect();
    assert_eq!(unique.len(), configs.len());
}

#[test]
fn fp64_catalog_requires_masked_packing_and_canonical_residual_coefficients() {
    use akita_config::proof_optimized::fp64::Dense;
    use akita_params::{CommittedSourceEncoding, OpeningMethod};

    let policy = zk_policy_for::<Dense>();
    assert_eq!(policy.claim_ext_degree, 2);
    let source = Dense::committed_source_contract().unwrap();
    let zk = ZkOpeningSchedule::from_config(AkitaZkConfig::new(2, 7, 256).unwrap());
    let schedule = find_zk_schedule(
        &ScheduleLookupKey::single(PolynomialGroupLayout::singleton(12)),
        source,
        &[],
        &policy,
        Dense::ring_challenge_config,
        zk,
    )
    .expect("plan fp64 extension opening")
    .schedule;
    let admit = |schedule| {
        ValidatedScheduleCatalog::try_new_admitting(
            Dense::schedule_family_name(),
            [catalog_row(schedule)],
            &policy,
            Dense::ring_challenge_config,
            ScheduleAdmission::ZeroKnowledge(source),
        )
    };
    admit(schedule.clone()).expect("admit the planned extension opening");
    let cut = zk.cut_level() as usize;
    for fold in std::iter::once(&schedule.root).chain(&schedule.recursive_folds[..cut]) {
        assert!(matches!(
            fold.params.opening_method(),
            OpeningMethod::SubringCoefficientPacking { .. }
        ));
    }
    assert_eq!(
        schedule.recursive_folds[cut].params.source_encoding,
        CommittedSourceEncoding::CanonicalCoefficientTable
    );

    // At level two, clear extension openings can use evaluation trace.
    let projection = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: 2,
    };
    let mut trace = schedule.clone();
    let masked = &mut trace.recursive_folds[cut - 1].params;
    masked.own_group_mut().opening.opening_method = OpeningMethod::EvaluationTrace;
    masked.source_encoding = projection;
    let err = admit(trace).expect_err("masked extension claims require packing");
    assert!(
        matches!(err, AkitaError::InvalidSetup(msg) if msg.contains("masked extension claims"))
    );

    let mut projected = schedule;
    projected.recursive_folds[cut].params.source_encoding = projection;
    assert!(matches!(admit(projected), Err(AkitaError::InvalidSetup(_))));
}

#[test]
fn forced_root_offload_cannot_fall_back_to_a_direct_root() {
    let policy = zk_policy_for::<OneHot>();
    assert!(!policy.recursive_setup_planning);
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let result = find_zk_schedule_with(
        &key,
        OneHot::committed_source_contract().unwrap(),
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
        RootOffload::Forced {
            required_elements: 0,
        },
    );
    assert!(matches!(result, Err(AkitaError::UnsupportedSchedule(_))));
}

#[test]
fn zk_schedule_with_forced_root_offload_keeps_setup_prefix_unmasked() {
    type Recursive = RecursiveCommitmentConfig<OneHot>;
    let policy = zk_policy_for::<Recursive>();
    let source = Recursive::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));

    let planned = find_zk_schedule_with(
        &key,
        source,
        &[],
        &policy,
        Recursive::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
        RootOffload::Forced {
            required_elements: 0,
        },
    )
    .expect("offloaded ZK schedule");

    let level1 = &planned.schedule.recursive_folds[0].params;
    let prefix = level1
        .setup_prefix()
        .expect("level 1 must consume root setup prefix");
    assert_eq!(prefix.profile.blinding_cols, 0);
    assert_eq!(
        level1.own_group().profile.blinding_cols,
        outer_blinding_cols(level1.own_group()).unwrap()
    );
    assert_eq!(
        level1.eval_blinding_cols,
        eval_blinding_cols(level1).unwrap()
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
    let cut = AkitaZkConfig::DEFAULT.cut_level() as usize;
    let unblinded_prefix = *prefix;
    assert_eq!(unblinded_prefix.profile.blinding_cols, 0);

    for (label, recursive_index, expect_cut_boundary_error) in
        [("cut_level", cut - 1, true), ("cut_level + 1", cut, false)]
    {
        let mut mutated = planned.schedule.clone();
        let mut prefix_for_target = unblinded_prefix;
        // Align the prefix's opening method with the target fold so execution
        // admission passes at `cut_level` and the ZK cut-boundary rule is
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
        if expect_cut_boundary_error {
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
        let cfg = AkitaZkConfig::new(cut_level, 7, 128).unwrap();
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

#[test]
fn zk_planning_rejects_a_multi_chunk_policy_before_the_search() {
    use akita_config::proof_optimized::fp128::OneHotMultiChunkW8R3;

    let policy = akita_config::policy_of::<OneHotMultiChunkW8R3>(
        akita_params::MultiChunkProfileId::W8R3.cfg(),
    );
    assert!(policy.chunks_at_level(0) > 1);
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let error = find_zk_schedule(
        &key,
        OneHot::committed_source_contract().unwrap(),
        &[],
        &policy,
        OneHot::ring_challenge_config,
        ZkOpeningSchedule::DEFAULT,
    )
    .unwrap_err();
    assert!(
        matches!(&error, AkitaError::UnsupportedSchedule(message)
            if message.contains("zero-knowledge level 0 folds")),
        "{error:?}"
    );
}
