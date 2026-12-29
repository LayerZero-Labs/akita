use akita_config::{proof_optimized::fp128::OneHot, CommitmentConfig};
use akita_error::AkitaError;
use akita_params::sis::OpenCommitMatrixParams;
use akita_params::zk::{AkitaZkConfig, ZkOpeningSchedule, MASKED_LOG_BASIS};
use akita_schedules::{ScheduleAdmission, ValidatedScheduleCatalog};

use super::fixtures::{catalog_row, zk_policy_for, DEFAULT_ZK_SCHEDULE};

fn assert_invalid_setup(result: Result<ZkOpeningSchedule, AkitaError>, expected: &str) {
    assert!(
        matches!(&result, Err(AkitaError::InvalidSetup(msg)) if msg.contains(expected)),
        "expected an error containing {expected:?}, got {result:?}"
    );
}

#[test]
fn admit_rejects_tampered_zk_schedules() {
    let source = OneHot::committed_source_contract().unwrap();
    let zk = &*DEFAULT_ZK_SCHEDULE;

    // Q128 requires base-field claims.
    assert_invalid_setup(
        ZkOpeningSchedule::admit(zk, source, 2),
        "unsupported zero-knowledge claim field",
    );

    // Missing cut rejected.
    let mut no_zk = zk.clone();
    no_zk.zk = None;
    assert!(matches!(
        ZkOpeningSchedule::admit(&no_zk, source, 1),
        Err(AkitaError::UnsupportedSchedule(_))
    ));

    // Wrong evaluation blinding width rejected.
    let mut wrong_eval = zk.clone();
    wrong_eval.root.params.eval_blinding_cols = 0;
    assert_invalid_setup(
        ZkOpeningSchedule::admit(&wrong_eval, source, 1),
        "level 0 has the wrong D hiding randomness",
    );

    // Wrong outer blinding width rejected.
    let mut wrong_outer = zk.clone();
    wrong_outer
        .root
        .params
        .own_group_mut()
        .profile
        .blinding_cols = 0;
    assert_invalid_setup(
        ZkOpeningSchedule::admit(&wrong_outer, source, 1),
        "level 0 has the wrong B hiding randomness",
    );

    // Residual ring dimension mismatch rejected.
    let mut wrong_dimension = zk.clone();
    wrong_dimension.zk = Some(ZkOpeningSchedule::from_config(
        AkitaZkConfig::new(3, 7, 256).unwrap(),
    ));
    assert_invalid_setup(
        ZkOpeningSchedule::admit(&wrong_dimension, source, 1),
        "disagrees with configured residual_ring_dimension 256",
    );

    // Fold digits below one-shot requirement rejected.
    let mut weak_fold = zk.clone();
    weak_fold
        .root
        .params
        .own_group_mut()
        .opening
        .num_digits_fold -= 1;
    assert_invalid_setup(
        ZkOpeningSchedule::admit(&weak_fold, source, 1),
        "fold digits in group 0; its one-shot target needs",
    );

    // Level `cut + 1` (recursive fold `cut`) opens the residual commitment at
    // base 16 only.
    let cut = zk.zk.unwrap().cut_level() as usize;
    let mut wrong_residual_basis = zk.clone();
    wrong_residual_basis.recursive_folds[cut]
        .params
        .own_group_mut()
        .opening
        .log_basis_open = MASKED_LOG_BASIS;
    assert_invalid_setup(
        ZkOpeningSchedule::admit(&wrong_residual_basis, source, 1),
        &format!("level {} opens a group at a basis other than 16", cut + 1),
    );

    // Level `cut + 2` is clear and carries no randomness.
    let mut clear_with_randomness = zk.clone();
    clear_with_randomness.recursive_folds[cut + 1]
        .params
        .own_group_mut()
        .profile
        .blinding_cols = 1;
    assert_invalid_setup(
        ZkOpeningSchedule::admit(&clear_with_randomness, source, 1),
        &format!("level {} has the wrong B hiding randomness", cut + 2),
    );
}

/// `admit` counts randomness columns but leaves matrix widths to the catalog
/// audit, so a row whose D matrix drops its evaluation randomness passes
/// `admit` alone and fails catalog admission.
#[test]
fn catalog_admission_checks_the_widths_admit_leaves_to_the_audit() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let mut narrowed = DEFAULT_ZK_SCHEDULE.clone();
    let root = &mut narrowed.root.params;
    assert_ne!(root.eval_blinding_cols, 0);
    let open = root.open_matrix;
    root.open_matrix = OpenCommitMatrixParams::new_unchecked(
        open.security_policy(),
        open.sis_table_key().table_digest,
        open.sis_modulus_profile(),
        open.output_rank(),
        open.input_width() - root.eval_blinding_cols,
        open.coeff_linf_bound(),
        open.ring_dimension(),
    );

    assert_eq!(
        ZkOpeningSchedule::admit(&narrowed, source, policy.claim_ext_degree).unwrap(),
        ZkOpeningSchedule::DEFAULT
    );
    let err = ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_narrow_d",
        [catalog_row(narrowed)],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .expect_err("catalog admission must check the D width");
    assert!(
        matches!(err, AkitaError::InvalidSetup(ref msg) if msg.contains("width disagrees")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn admission_and_catalog_reject_narrowed_residual_inner_log_basis() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    // Narrow ONLY the residual inner `log_basis` from 3 to 2, leaving
    // `num_digits = 1`, matrix widths, and Σ-binding ranks valid.
    let cut = AkitaZkConfig::DEFAULT.cut_level() as usize;
    let mut narrowed = DEFAULT_ZK_SCHEDULE.clone();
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
        [catalog_row(narrowed)],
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
    let mut narrowed_masked = DEFAULT_ZK_SCHEDULE.clone();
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
        [catalog_row(narrowed_masked)],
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
