use akita_config::{proof_optimized::fp128::OneHot, CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::sis::{CommittedSourceClass, CommittedSourceContract};
use akita_params::zk::{AkitaZkConfig, ZkOpeningSchedule};
use akita_schedules::{ScheduleAdmission, ValidatedScheduleCatalog};

use super::fixtures::{
    catalog_row, plan_zk_schedule, zk_policy_for, SingleRowCatalog, TestZkOneHot,
    TestZkOneHotAltDefaultBasis, ALT_BASIS_OWN_POLICY, ALT_BASIS_SAME_POLICY, CHUNKING,
    CLEAR_CATALOG, CLEAR_SCHEDULE, DEFAULT_ZK_SCHEDULE, ZK_CATALOG,
};

#[test]
fn catalog_admission_separates_clear_and_zk_and_roundtrips_artifacts() {
    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let clear = &*CLEAR_SCHEDULE;
    assert_eq!(clear.zk, None);

    // Clear catalog JSON encoding must omit `zk` to keep clear catalog artifacts byte-identical.
    let clear_catalog = ValidatedScheduleCatalog::try_new(
        "fp128_onehot_clear_test",
        [catalog_row(clear.clone())],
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

    let zk = &*DEFAULT_ZK_SCHEDULE;

    // Changing only `response_digits` changes canonical descriptor bytes.
    let mut alt_digits = zk.clone();
    alt_digits.zk = Some(ZkOpeningSchedule::from_config(
        AkitaZkConfig::new(3, 8, 128).unwrap(),
    ));
    assert_ne!(
        zk.canonical_descriptor_bytes(),
        alt_digits.canonical_descriptor_bytes()
    );

    // Clear catalog rejects ZK row; ZK catalog rejects clear row.
    assert!(ValidatedScheduleCatalog::try_new(
        "fp128_onehot_zk_test",
        [catalog_row(zk.clone())],
        &policy,
        OneHot::ring_challenge_config,
    )
    .is_err());
    assert!(ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_test",
        [catalog_row(clear.clone())],
        &policy,
        OneHot::ring_challenge_config,
        ScheduleAdmission::ZeroKnowledge(source),
    )
    .is_err());

    // A valid first row cannot authorize a later row in the other mode.
    for (mode, first, second) in [
        (ScheduleAdmission::Clear, clear, zk),
        (ScheduleAdmission::ZeroKnowledge(source), zk, clear),
    ] {
        let mixed = ValidatedScheduleCatalog::try_new_admitting(
            "fp128_onehot_mixed_test",
            [catalog_row(first.clone()), catalog_row(second.clone())],
            &policy,
            OneHot::ring_challenge_config,
            mode,
        );
        assert!(matches!(mixed, Err(AkitaError::InvalidSetup(_))));
    }

    // ZK catalog accepts ZK row and roundtrips through JSON artifact and binary verifier view.
    let admission = ScheduleAdmission::ZeroKnowledge(source);
    let catalog = ValidatedScheduleCatalog::try_new_admitting(
        "fp128_onehot_zk_test",
        [catalog_row(zk.clone())],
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
    assert_eq!(&clear_view_bytes[..8], b"AKSCVFY3");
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
        zk
    );
}

fn assert_admission_error(err: AkitaError) {
    assert!(
        matches!(err, AkitaError::InvalidSetup(ref msg) if msg.contains("admission")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn trusted_catalog_separates_clear_and_zk_admission_modes() {
    let clear = &*CLEAR_CATALOG;
    let zk = &*ZK_CATALOG;
    let source = OneHot::committed_source_contract().unwrap();

    assert!(
        !std::str::from_utf8(&clear.json)
            .expect("UTF-8 clear JSON")
            .contains("\"zk_root_source\""),
        "clear JSON artifact must omit zk_root_source"
    );

    // Both catalogs use the same family and policy.
    assert_admission_error(
        TrustedScheduleCatalog::<OneHot>::new(zk.catalog.clone(), CHUNKING)
            .expect_err("clear config must reject ZK catalog"),
    );
    assert_admission_error(
        TrustedScheduleCatalog::<OneHot>::from_artifact_bytes(&zk.json, CHUNKING)
            .expect_err("clear config must reject ZK JSON"),
    );
    assert!(TrustedScheduleCatalog::<OneHot>::from_verifier_view(&zk.view, CHUNKING).is_err());

    let bound = TrustedScheduleCatalog::<TestZkOneHot>::new(zk.catalog.clone(), CHUNKING)
        .expect("ZK config binds matching ZK catalog");
    assert_eq!(bound.admission(), ScheduleAdmission::ZeroKnowledge(source));
    let from_json = TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&zk.json, CHUNKING)
        .expect("ZK config loads matching ZK JSON artifact");
    assert_eq!(from_json.catalog_digest(), zk.catalog.catalog_digest());
    let from_view = TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&zk.view, CHUNKING)
        .expect("ZK config loads matching ZK verifier view");
    assert_eq!(from_view.catalog_digest(), zk.catalog.catalog_digest());

    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::new(clear.catalog.clone(), CHUNKING)
            .expect_err("ZK config must reject clear catalog"),
    );
    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&clear.json, CHUNKING)
            .expect_err("ZK config must reject clear JSON"),
    );
    assert!(
        TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&clear.view, CHUNKING).is_err()
    );
}

#[test]
fn trusted_zk_catalog_artifact_requires_root_source_metadata() {
    let json = std::str::from_utf8(&ZK_CATALOG.json).expect("UTF-8 ZK JSON");
    let source_start = json
        .find("  \"zk_root_source\":")
        .expect("ZK JSON contains zk_root_source");
    let rows_start = json[source_start..]
        .find("  \"rows\":")
        .expect("ZK JSON contains rows after zk_root_source")
        + source_start;
    let stripped_json = format!("{}{}", &json[..source_start], &json[rows_start..]);

    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(
            stripped_json.as_bytes(),
            CHUNKING,
        )
        .expect_err("ZK config must reject ZK JSON missing zk_root_source"),
    );
}

#[test]
fn planner_and_catalog_require_the_same_root_field_and_commit_bound() {
    use akita_params::{PolynomialGroupLayout, ScheduleLookupKey};

    let policy = zk_policy_for::<OneHot>();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let json = std::str::from_utf8(&ZK_CATALOG.json).unwrap();
    for (commit, field, original, replacement) in [
        (
            64,
            128,
            "\"log_commit_bound\": 1",
            "\"log_commit_bound\": 64",
        ),
        (1, 64, "\"log_open_bound\": 128", "\"log_open_bound\": 64"),
    ] {
        let source = CommittedSourceContract::try_new(
            OneHot::committed_source_class(),
            akita_params::DecompositionParams {
                log_commit_bound: commit,
                log_open_bound: Some(field),
                ..OneHot::decomposition()
            },
        )
        .unwrap();
        let planned = crate::find_zk_schedule(
            &key,
            source,
            &[],
            &policy,
            OneHot::ring_challenge_config,
            ZkOpeningSchedule::DEFAULT,
        );
        assert!(matches!(planned, Err(AkitaError::InvalidInput(_))));

        let admission = ScheduleAdmission::ZeroKnowledge(source);
        let constructed = ValidatedScheduleCatalog::try_new_admitting(
            OneHot::schedule_family_name(),
            [catalog_row(DEFAULT_ZK_SCHEDULE.clone())],
            &policy,
            OneHot::ring_challenge_config,
            admission,
        );
        // Match the caller's contract in the artifact, leaving the policy intact.
        let altered = json.replacen(original, replacement, 1);
        let loaded = ValidatedScheduleCatalog::from_artifact_bytes_admitting(
            altered.as_bytes(),
            OneHot::schedule_family_name(),
            &policy,
            OneHot::ring_challenge_config,
            admission,
        );
        for result in [constructed, loaded] {
            let err = result.expect_err("inconsistent root source");
            assert!(
                matches!(&err, AkitaError::InvalidSetup(msg) if msg.contains("source contract field and bound")),
                "unexpected error: {err:?}"
            );
        }
    }
}

#[test]
fn zk_catalog_digest_and_encodings_bind_default_root_source_basis() {
    let source = OneHot::committed_source_contract().unwrap();
    let alt_source = TestZkOneHotAltDefaultBasis::committed_source_contract().unwrap();
    assert_ne!(source, alt_source);

    let original = &*ZK_CATALOG;
    let alternate = &*ALT_BASIS_SAME_POLICY;
    assert_ne!(
        original.catalog.catalog_digest(),
        alternate.catalog.catalog_digest(),
        "ZK catalog digest must bind the root producer contract"
    );
    assert_ne!(original.json, alternate.json);
    assert_ne!(original.view, alternate.view);
}

#[test]
fn catalog_constructor_binds_default_root_source_basis() {
    let same_policy = &ALT_BASIS_SAME_POLICY.catalog;
    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::new(same_policy.clone(), CHUNKING)
            .expect_err("new must reject mismatched ZK root producer contract"),
    );

    let alt_source = TestZkOneHotAltDefaultBasis::committed_source_contract().unwrap();
    same_policy
        .validate_binding_admitting(
            OneHot::schedule_family_name(),
            &zk_policy_for::<OneHot>(),
            OneHot::ring_challenge_config,
            ScheduleAdmission::ZeroKnowledge(alt_source),
        )
        .expect("validate_binding_admitting accepts matching root producer contract");

    let own_policy = &ALT_BASIS_OWN_POLICY.catalog;
    let bound =
        TrustedScheduleCatalog::<TestZkOneHotAltDefaultBasis>::new(own_policy.clone(), CHUNKING)
            .expect("alternate-basis config binds its ZK catalog");
    assert_eq!(bound.catalog_digest(), own_policy.catalog_digest());
    assert!(TrustedScheduleCatalog::<TestZkOneHot>::new(own_policy.clone(), CHUNKING).is_err());
}

#[test]
fn catalog_artifact_loader_binds_default_root_source_basis() {
    let same_policy = &*ALT_BASIS_SAME_POLICY;
    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&same_policy.json, CHUNKING)
            .expect_err("from_artifact_bytes must reject mismatched ZK root producer contract"),
    );

    let alt_source = TestZkOneHotAltDefaultBasis::committed_source_contract().unwrap();
    let admission = ScheduleAdmission::ZeroKnowledge(alt_source);
    let decoded = ValidatedScheduleCatalog::from_artifact_bytes_admitting(
        &same_policy.json,
        OneHot::schedule_family_name(),
        &zk_policy_for::<OneHot>(),
        OneHot::ring_challenge_config,
        admission,
    )
    .expect("JSON loader accepts matching root producer contract");
    assert_eq!(
        decoded.catalog_digest(),
        same_policy.catalog.catalog_digest()
    );
    assert_eq!(decoded.admission(), admission);

    let own_policy = &*ALT_BASIS_OWN_POLICY;
    let bound = TrustedScheduleCatalog::<TestZkOneHotAltDefaultBasis>::from_artifact_bytes(
        &own_policy.json,
        CHUNKING,
    )
    .expect("alternate-basis config loads its ZK JSON");
    assert_eq!(bound.catalog_digest(), own_policy.catalog.catalog_digest());
    assert!(TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(
        &own_policy.json,
        CHUNKING
    )
    .is_err());
}

#[test]
fn catalog_verifier_view_loader_binds_default_root_source_basis() {
    let same_policy = &*ALT_BASIS_SAME_POLICY;
    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&same_policy.view, CHUNKING)
            .expect_err("from_verifier_view must reject mismatched ZK root producer contract"),
    );

    let alt_source = TestZkOneHotAltDefaultBasis::committed_source_contract().unwrap();
    let admission = ScheduleAdmission::ZeroKnowledge(alt_source);
    let decoded = ValidatedScheduleCatalog::from_verifier_view_admitting(
        &same_policy.view,
        OneHot::schedule_family_name(),
        &zk_policy_for::<OneHot>(),
        OneHot::ring_challenge_config,
        admission,
    )
    .expect("AKSCVFY3 loader accepts matching root producer contract");
    assert_eq!(
        decoded.catalog_digest(),
        same_policy.catalog.catalog_digest()
    );
    assert_eq!(decoded.admission(), admission);

    let own_policy = &*ALT_BASIS_OWN_POLICY;
    let bound = TrustedScheduleCatalog::<TestZkOneHotAltDefaultBasis>::from_verifier_view(
        &own_policy.view,
        CHUNKING,
    )
    .expect("alternate-basis config loads its ZK verifier view");
    assert_eq!(bound.catalog_digest(), own_policy.catalog.catalog_digest());
    assert!(
        TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&own_policy.view, CHUNKING)
            .is_err()
    );
}

#[test]
fn trusted_zk_catalog_rejects_a_different_root_source_class() {
    let policy = zk_policy_for::<OneHot>();
    let other_source = CommittedSourceContract::try_new(
        CommittedSourceClass::BalancedSignedDigit,
        OneHot::decomposition(),
    )
    .expect("alternate source contract");
    assert_ne!(other_source, OneHot::committed_source_contract().unwrap());
    let other = SingleRowCatalog::one_hot_zk(
        plan_zk_schedule(&policy, other_source),
        &policy,
        other_source,
    );

    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::new(other.catalog, CHUNKING)
            .expect_err("ZK config must reject ZK catalog with mismatched source class"),
    );
    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::from_artifact_bytes(&other.json, CHUNKING)
            .expect_err("ZK config must reject ZK JSON with mismatched source class"),
    );
    assert_admission_error(
        TrustedScheduleCatalog::<TestZkOneHot>::from_verifier_view(&other.view, CHUNKING)
            .expect_err("ZK config must reject ZK view with mismatched source class"),
    );
}

#[test]
fn zk_catalog_holds_one_row_per_cut_level_for_a_lookup_key() {
    use crate::planner::find_zk_schedule;
    use akita_params::{PolynomialGroupLayout, ScheduleLookupKey};

    let policy = zk_policy_for::<OneHot>();
    let source = OneHot::committed_source_contract().unwrap();
    let admission = ScheduleAdmission::ZeroKnowledge(source);
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(24));
    let plan = |cut_level, digits| {
        find_zk_schedule(
            &key,
            source,
            &[],
            &policy,
            OneHot::ring_challenge_config,
            ZkOpeningSchedule::from_config(AkitaZkConfig::new(cut_level, digits, 128).unwrap()),
        )
        .expect("ZK schedule")
        .schedule
    };
    // One row for every supported cut level, 2..=7.
    let cuts: Vec<u32> = (2..=7).collect();
    let schedules: Vec<_> = cuts.iter().map(|&cut| plan(cut, 7)).collect();
    let (cut2, cut3) = (schedules[0].clone(), schedules[1].clone());
    let family = "fp128_onehot_zk_cuts_test";
    let catalog = ValidatedScheduleCatalog::try_new_admitting(
        family,
        schedules.iter().cloned().map(catalog_row),
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .expect("one row per cut level for the same key");
    assert!(
        matches!(catalog.resolve_key(&key), Err(AkitaError::UnsupportedSchedule(ref msg)) if msg.contains("cut levels")),
        "a key with rows at several cut levels needs a cut level"
    );
    let profiles = catalog_row(cut3.clone()).0;
    for schedule in &schedules {
        assert_eq!(catalog_row(schedule.clone()).0, profiles);
    }
    let at_cut = |catalog: &ValidatedScheduleCatalog, cut| {
        catalog
            .resolve_profiles_at_cut(&profiles, 0, Some(cut))
            .map(|row| row.schedule().clone())
    };
    assert!(catalog.resolve_profiles(&profiles, 0).is_err());
    for (&cut, schedule) in cuts.iter().zip(&schedules) {
        assert_eq!(&at_cut(&catalog, cut).unwrap(), schedule);
    }
    for cut in [None, Some(1), Some(8)] {
        assert!(matches!(
            catalog.resolve_profiles_at_cut(&profiles, 0, cut),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
    }

    // The JSON artifact and a verifier view keep every row apart.
    let json = catalog.to_artifact_bytes().unwrap();
    let decoded = ValidatedScheduleCatalog::from_artifact_bytes_admitting(
        &json,
        family,
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .unwrap();
    assert_eq!(decoded.catalog_digest(), catalog.catalog_digest());
    let selections: Vec<_> = cuts
        .iter()
        .map(|&cut| {
            catalog
                .resolve_profiles_at_cut(&profiles, 0, Some(cut))
                .unwrap()
                .selection()
        })
        .collect();
    let view = ValidatedScheduleCatalog::from_verifier_view_admitting(
        &catalog.to_verifier_view(&selections).unwrap(),
        family,
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .unwrap();
    assert_eq!(view.catalog_digest(), catalog.catalog_digest());
    for (&cut, schedule) in cuts.iter().zip(&schedules) {
        assert_eq!(&at_cut(&decoded, cut).unwrap(), schedule);
        assert_eq!(&at_cut(&view, cut).unwrap(), schedule);
    }

    // The other row's digest remains in the commitment, but the verifier
    // cannot use a row that the view did not carry.
    let selected = ValidatedScheduleCatalog::from_verifier_view_admitting(
        &catalog.to_verifier_view(&selections[..1]).unwrap(),
        family,
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .unwrap();
    assert_eq!(selected.catalog_digest(), catalog.catalog_digest());
    assert_eq!(selected.resolve_key(&key).unwrap().schedule(), &cut2);
    assert!(matches!(
        at_cut(&selected, 3),
        Err(AkitaError::UnsupportedSchedule(_))
    ));
    assert!(matches!(
        selected.resolve_selection(selections[1]),
        Err(AkitaError::UnsupportedSchedule(_))
    ));

    // Two rows with the same key and cut level are still a duplicate.
    let cut3_other_digits = plan(3, 8);
    assert_ne!(cut3_other_digits, cut3);
    let duplicate = ValidatedScheduleCatalog::try_new_admitting(
        family,
        [catalog_row(cut3), catalog_row(cut3_other_digits)],
        &policy,
        OneHot::ring_challenge_config,
        admission,
    )
    .expect_err("same key and cut level");
    assert!(
        matches!(duplicate, AkitaError::InvalidSetup(ref msg) if msg.contains("same prover lookup key and cut level")),
        "unexpected error: {duplicate:?}"
    );
}
