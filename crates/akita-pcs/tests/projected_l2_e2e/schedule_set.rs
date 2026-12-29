//! The projected-L2 schedule set end to end: the dense family's checked-in
//! `2^26` row and the one-hot family's `2^30` row each prove, match their
//! byte model, verify, and refuse a wrong claim. Openings of this size take
//! minutes and gigabytes, so the tests run on request:
//!
//! ```text
//! cargo test --release -p akita-pcs --test projected_l2_e2e --features projected-l2 \
//!     -- --ignored schedule_set
//! ```

use super::*;
use akita_config::proof_optimized::projected_l2::{Fp128DenseProjectedL2, Fp128OneHotProjectedL2};

/// `Cfg`'s checked-in catalog in the projected-L2 schedule set.
fn set_catalog<Cfg: CommitmentConfig>() -> TrustedScheduleCatalog<Cfg> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts")
        .join(akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET)
        .join(format!("{}.aks", Cfg::schedule_family_name()));
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&bytes, CHUNKING).unwrap()
}

#[test]
#[ignore = "proves a 2^26 opening; run on request"]
fn the_projected_l2_sets_dense_row_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let fixture = Fixture::with_num_vars(set_catalog::<Fp128DenseProjectedL2>(), 26);
        fixture.prove_and_verify(
            |data| {
                fixture.scheme.batched_prove(
                    &fixture.setup,
                    data,
                    &fixture.backend,
                    SESSION,
                    BasisMode::Lagrange,
                )
            },
            |_| Vec::new(),
        );
    });
}

#[test]
#[ignore = "proves a 2^30 opening; run on request"]
fn the_projected_l2_sets_one_hot_row_proves_and_verifies() {
    common::run_on_large_stack(|| {
        prove_and_verify_one_hot(
            set_catalog::<Fp128OneHotProjectedL2>(),
            "fp128_onehot_projected_l2",
            PolynomialGroupLayout::singleton(30),
        );
    });
}
