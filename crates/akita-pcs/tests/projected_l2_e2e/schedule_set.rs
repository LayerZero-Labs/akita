//! The projected-L2 schedule set end to end: the 128-bit dense family's
//! checked-in `2^26` row proves, matches its byte model, verifies, and
//! refuses a wrong claim. A `2^26` opening takes minutes and gigabytes, so
//! the test runs on request:
//!
//! ```text
//! cargo test --release -p akita-pcs --test projected_l2_e2e --features projected-l2 \
//!     -- --ignored the_projected_l2_sets_dense_row_proves_and_verifies
//! ```

use super::*;
use akita_config::proof_optimized::projected_l2::Fp128DenseProjectedL2;

/// The dense family's row: one polynomial of `2^26` coefficients.
const SET_NV: usize = 26;

#[test]
#[ignore = "proves a 2^26 opening; run on request"]
fn the_projected_l2_sets_dense_row_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts")
            .join(akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET)
            .join(format!(
                "{}.aks",
                Fp128DenseProjectedL2::schedule_family_name()
            ));
        let bytes =
            std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let catalog = TrustedScheduleCatalog::<Fp128DenseProjectedL2>::from_artifact_bytes(
            &bytes,
            ChunkedWitnessCfg::default_non_chunked(),
        )
        .unwrap();
        let fixture = Fixture::with_num_vars(catalog, SET_NV);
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
