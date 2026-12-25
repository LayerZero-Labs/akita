use super::*;
use sha3::{Digest, Sha3_256};

fn artifact_digest(domain: &[u8], extended: &[u8], files: &[(&str, &[u8])]) -> [u8; 32] {
    let mut hasher = Sha3_256::new();
    hasher.update(domain);
    hasher.update(extended);
    for &(filename, contents) in files {
        hasher.update(
            u64::try_from(contents.len())
                .expect("artifact length fits u64")
                .to_le_bytes(),
        );
        hasher.update(filename.as_bytes());
        hasher.update([0]);
        hasher.update(contents);
    }
    hasher.finalize().into()
}

fn generated_artifact_digest() -> [u8; 32] {
    const DOMAIN: &[u8] = b"akita-sis-table-digest-adps16-quantum-169bit\0";
    const FILES: &[(&str, &[u8])] = &[
        ("q32.rs", include_bytes!("../generated_sis_table/q32.rs")),
        ("q64.rs", include_bytes!("../generated_sis_table/q64.rs")),
        ("q128.rs", include_bytes!("../generated_sis_table/q128.rs")),
        (
            "policy_audit.csv",
            include_bytes!("../generated_sis_table/policy_audit.csv"),
        ),
        (
            "policy_review.txt",
            include_bytes!("../generated_sis_table/policy_review.txt"),
        ),
    ];
    artifact_digest(DOMAIN, &[], FILES)
}

#[test]
fn generated_artifacts_match_runtime_digest() {
    let base_digest = generated_artifact_digest();
    assert_eq!(base_digest, SIS_TABLE_DIGEST);
}

#[cfg(feature = "projected-l2")]
#[test]
fn ring32_artifacts_match_runtime_digest_and_extend_the_production_digest() {
    const DOMAIN: &[u8] = b"akita-sis-table-digest-adps16-quantum-169bit-ring32-outer-opening\0";
    const FILES: &[(&str, &[u8])] = &[
        (
            "q64.rs",
            include_bytes!("../generated_sis_table_ring32/q64.rs"),
        ),
        (
            "q128.rs",
            include_bytes!("../generated_sis_table_ring32/q128.rs"),
        ),
        (
            "policy_audit.csv",
            include_bytes!("../generated_sis_table_ring32/policy_audit.csv"),
        ),
        (
            "policy_review.txt",
            include_bytes!("../generated_sis_table_ring32/policy_review.txt"),
        ),
    ];
    assert_eq!(
        artifact_digest(DOMAIN, &SIS_TABLE_DIGEST, FILES),
        SisTableDigest::RING32_OUTER_OPENING.0,
        "regenerate the ring-32 table after every production table change (CONTRIBUTING.md, Offline SIS table regen)"
    );
}
