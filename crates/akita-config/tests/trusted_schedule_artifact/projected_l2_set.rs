//! The projected-L2 schedule set (`artifacts/schedules-projected-l2/`): it
//! holds an artifact of each of its families and no other, and each binds as
//! trusted to its family's config in canonical bytes and is rejected by
//! policy under the shipped config its family mirrors, which places no
//! projected-L2 level.

use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};
use akita_config::proof_optimized::{fp128, fp64};
use akita_config::test_support::workspace_set_artifact_path;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog, ValidatedScheduleCatalog};
use akita_params::{ChunkedWitnessCfg, ProjectedL2Levels, PROJECTED_L2_SCHEDULE_ARTIFACT_SET};
use std::path::PathBuf;

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// The set's directory, which holds every family's artifact.
fn set_directory() -> PathBuf {
    let path =
        workspace_set_artifact_path::<Fp128DenseProjectedL2>(PROJECTED_L2_SCHEDULE_ARTIFACT_SET);
    path.parent()
        .expect("an artifact's directory")
        .to_path_buf()
}

/// The family names of the set's configs, in the planner's table order.
fn family_names() -> [&'static str; 3] {
    [
        Fp128DenseProjectedL2::schedule_family_name(),
        Fp128OneHotProjectedL2::schedule_family_name(),
        Fp64DenseProjectedL2::schedule_family_name(),
    ]
}

/// Checks `Cfg`'s artifact against `Cfg` and against `Base`, the shipped
/// config it mirrors.
fn check_family<Cfg: CommitmentConfig, Base: CommitmentConfig>() {
    let policy = policy_of::<Cfg>(CHUNKING);
    let placement = policy
        .projected_l2
        .expect("a projected-L2 family places projected-L2 levels");
    assert_eq!(placement.levels, ProjectedL2Levels::Every);
    let base_policy = policy_of::<Base>(CHUNKING);
    assert_eq!(base_policy.projected_l2, None);
    assert_eq!(policy.selection_policy, base_policy.selection_policy);
    assert_ne!(
        akita_schedules::policy_digest(&policy),
        akita_schedules::policy_digest(&base_policy),
        "the placement enters the policy digest"
    );

    let path = workspace_set_artifact_path::<Cfg>(PROJECTED_L2_SCHEDULE_ARTIFACT_SET);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("the set holds {}: {error}", path.display()));
    let catalog = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&bytes, CHUNKING)
        .unwrap_or_else(|error| panic!("{} binds as trusted: {error}", path.display()));
    assert!(
        catalog.rows().next().is_some(),
        "{} has rows",
        path.display()
    );
    assert_eq!(
        catalog.to_artifact_bytes().expect("encode the artifact"),
        bytes,
        "{} is in canonical bytes",
        path.display()
    );

    let error = ValidatedScheduleCatalog::from_artifact_bytes(
        &bytes,
        Cfg::schedule_family_name(),
        &base_policy,
        Base::ring_challenge_config,
    )
    .expect_err("the mirrored shipped policy rejects a projected-L2 artifact");
    assert!(
        error.to_string().contains("policy does not match"),
        "{} must be rejected by policy, got {error}",
        path.display()
    );
    TrustedScheduleCatalog::<Base>::from_artifact_bytes(&bytes, CHUNKING)
        .expect_err("the mirrored shipped config rejects a projected-L2 artifact");
}

#[test]
fn every_projected_l2_set_artifact_binds_to_its_family_alone() {
    check_family::<Fp128DenseProjectedL2, fp128::Dense>();
    check_family::<Fp128OneHotProjectedL2, fp128::OneHot>();
    check_family::<Fp64DenseProjectedL2, fp64::Dense>();

    let names = family_names();
    for entry in std::fs::read_dir(set_directory()).expect("read the projected-L2 set") {
        let path = entry.expect("set entry").path();
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("an artifact name");
        assert_eq!(path.extension().and_then(|ext| ext.to_str()), Some("aks"));
        assert!(
            names.contains(&stem),
            "{} is not a family of the projected-L2 set",
            path.display()
        );
    }
}
