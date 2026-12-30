//! End-to-end tests for Akita ZK proofs with an $\ell_2$ response check.
//!
//! 1. Masking-session completeness through `commit_pads`, `prove` and
//!    `AkitaZkVerifierBackend::verify` at both `d = 256 (3 × R_256)` and
//!    `d = 512 (2 × R_512)` with real clear Akita multi-group completion
//!    (`CompletionAux2` + `CpuBackend` + `AkitaVerifier`).
//! 2. Full standalone Akita ZK polynomial opening
//!    (`prove_standalone_zk_opening` -> `verify_standalone_zk_opening`) with
//!    real 2-level binary `cm(u_res)` compression and real clear Akita
//!    completion.
//! 3. Exhaustive tampering & soundness tests verifying every single check rejects.
//! 4. Statistical-independence zero-knowledge test comparing two completely
//!    different witnesses (`w_0 != w_1`) on the same statement shape.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use akita_config::proof_optimized::fp128::OneHot;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::zk::{AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_zk_schedule;
use akita_projection::ProjectionResponse;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::{
    AkitaExpandedSetup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims,
};
use akita_zk::{
    commit_pads, prove, prove_standalone_zk_opening, receive_pad_commitment,
    required_zk_shared_matrix_elements, verify_standalone_zk_opening, AkitaZkSetup,
    AkitaZkVerifierBackend, PadCommitmentParams, PadCommitmentSetup, Q128Profile,
    ResidualCommitmentSetup,
};
use akita_zk_common::{
    FusedSumcheckInstance, SigmaWitnessLayout, TwoLevelBinaryCompression, FUSED_SUMCHECK_POW_BITS,
};
use akita_zk_prover::{prove_fused_sumcheck, prove_sigma};
use jolt_field::{CanonicalEncoding, One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_zk::masking::{
    AffineRow, CommittedPadsView, MaskedOperand, MaskedReader, MaskedSession, OperandShapeDomain,
    PadIndex, PadLayout, ProductOperand, ProductPair, ProductRow, ResidualRelation,
};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

fn run_on_large_stack<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(f)
        .expect("spawn large-stack worker")
        .join()
        .expect("large-stack worker panicked")
}

#[path = "support/completion.rs"]
mod completion_fixture;
use completion_fixture::{plan_aux_catalog, plan_z_catalog, RealAkitaCompletionHarness};

impl RealAkitaCompletionHarness {
    fn cached(nu_z: usize, nu_aux: usize) -> Arc<Self> {
        type Key = (usize, usize);
        type Fixture = Arc<OnceLock<Arc<RealAkitaCompletionHarness>>>;
        static CACHE: OnceLock<Mutex<HashMap<Key, Fixture>>> = OnceLock::new();
        let entry = Arc::clone(
            CACHE
                .get_or_init(Mutex::default)
                .lock()
                .expect("completion fixture cache")
                .entry((nu_z, nu_aux))
                .or_default(),
        );
        Arc::clone(entry.get_or_init(|| {
            let chunking = ChunkedWitnessCfg::default_non_chunked();
            let cat_z = test_catalog(&format!("completion-z-{nu_z}"), chunking, || {
                plan_z_catalog::<akita_zk::CompletionZ31>(nu_z, chunking)
            });
            let cat_aux =
                test_catalog(&format!("completion-aux-{nu_z}-{nu_aux}"), chunking, || {
                    plan_aux_catalog(nu_z, nu_aux, chunking, &cat_z)
                });
            Arc::new(Self::new(nu_z, nu_aux, cat_z, cat_aux))
        }))
    }
}

// Regenerate the checked-in rows with:
//
// AKITA_ZK_REGENERATE_TEST_CATALOGS=1 cargo test -p akita-zk --release \
//     --test akita_zk_e2e -- --test-threads=1
//
// Nextest gives every test its own process. Store the expensive offline planner
// results as catalog artifacts, then validate them through the production loader.
fn test_catalog<Cfg: CommitmentConfig>(
    name: &str,
    chunking: ChunkedWitnessCfg,
    plan: impl FnOnce() -> TrustedScheduleCatalog<Cfg>,
) -> TrustedScheduleCatalog<Cfg> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/akita_zk_e2e/catalogs")
        .join(format!("{name}.json"));
    if std::env::var_os("AKITA_ZK_REGENERATE_TEST_CATALOGS").is_some() {
        let catalog = plan();
        let bytes = catalog
            .catalog()
            .to_artifact_bytes()
            .expect("encode test catalog");
        std::fs::write(&path, bytes).expect("write test catalog");
        return catalog;
    }
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("read test catalog {}: {error}", path.display()));
    TrustedScheduleCatalog::from_artifact_bytes(&bytes, chunking)
        .unwrap_or_else(|error| panic!("admit test catalog {}: {error}", path.display()))
}

/// Test ZK OneHot configuration (`IS_ZK = true`) matching `masked_prefix.rs`.
macro_rules! zk_test_config {
    ($name:ident,$preset:ty,$family:literal) => {
        #[derive(Clone, Copy, Debug)]
        struct $name;

        impl CommitmentConfig for $name {
            type Field = <$preset as CommitmentConfig>::Field;
            type ExtField = <$preset as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                <$preset>::RING_DIMENSION_SCHEDULE;
            const EXT_DEGREE: usize = <$preset>::EXT_DEGREE;
            const IS_ZK: bool = true;

            fn schedule_family_name() -> &'static str {
                $family
            }

            fn decomposition() -> akita_params::DecompositionParams {
                <$preset>::decomposition()
            }

            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
                <$preset>::ring_challenge_config(d)
            }

            fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
                <$preset>::sis_modulus_profile()
            }

            fn opening_basis_range() -> (u32, u32) {
                <$preset>::opening_basis_range()
            }

            fn inner_basis_range() -> (u32, u32) {
                <$preset>::inner_basis_range()
            }

            fn committed_source_class() -> CommittedSourceClass {
                <$preset>::committed_source_class()
            }

            fn recursive_setup_planning() -> bool {
                <$preset>::recursive_setup_planning()
            }
        }
    };
}
zk_test_config!(TestZkOneHot, OneHot, "test_zk_onehot_e2e");
zk_test_config!(
    TestZkDense64,
    akita_config::proof_optimized::fp64::Dense,
    "test_zk_dense64_e2e"
);

/// Build a small pad-only residual relation with both `AffineRow`s and `ProductRow`s.
fn build_pad_only_relation(
    layout: &PadLayout,
    pads: &[F],
    witness_seed: u64,
) -> ResidualRelation<F> {
    let x0 = F::from_u64(witness_seed + 7);
    let x1 = F::from_u64(witness_seed * 3 + 11);
    let x2 = F::from_u64(witness_seed * 5 + 13);
    let x3 = F::from_u64(witness_seed * 7 + 19);
    let x4 = F::from_u64(witness_seed * 11 + 23);

    let m0 = x0 + pads[0];
    let m1 = x1 + pads[1];
    let m2 = x2 + pads[2];
    let m3 = x3 + pads[3];
    let m4 = x4 + pads[4];
    let m5 = (x0 + F::from_u64(3) * x1 - x2) + pads[5];
    let m6 = (x0 * x3 + x2 * x4) + pads[6];
    let m7 = (x0 * x1) + pads[7];

    let mut relation = ResidualRelation::new(layout.clone(), 0);
    // Affine check: (m0 - p0) + 3*(m1 - p1) - (m2 - p2) - (m5 - p5) = 0
    relation.affine.push(
        AffineRow::masked(m0, PadIndex(0))
            .add_scaled(&AffineRow::masked(m1, PadIndex(1)), F::from_u64(3))
            .add_scaled(&AffineRow::masked(m2, PadIndex(2)), -F::one())
            .add_scaled(&AffineRow::masked(m5, PadIndex(5)), -F::one()),
    );
    // Product 1 (2 pairs): x0 * x3 + x2 * x4 = m6 - p6
    relation.products.push(ProductRow {
        first: ProductPair {
            x: ProductOperand::Masked(MaskedOperand {
                masked: m0,
                pad: PadIndex(0),
            }),
            y: AffineRow::masked(m3, PadIndex(3)),
        },
        rest: vec![ProductPair {
            x: ProductOperand::Masked(MaskedOperand {
                masked: m2,
                pad: PadIndex(2),
            }),
            y: AffineRow::masked(m4, PadIndex(4)),
        }],
        z: AffineRow::masked(m6, PadIndex(6)),
    });
    // Product 2 (1 pair): x0 * x1 = m7 - p7
    relation.products.push(ProductRow {
        first: ProductPair {
            x: ProductOperand::Masked(MaskedOperand {
                masked: m0,
                pad: PadIndex(0),
            }),
            y: AffineRow::masked(m1, PadIndex(1)),
        },
        rest: Vec::new(),
        z: AffineRow::masked(m7, PadIndex(7)),
    });
    assert_eq!(relation.first_violation(pads, &[]).unwrap(), None);
    relation
}

/// Public inputs of a pad-only Q128 setup. Each call to [`Self::with_pcs`]
/// builds a fresh setup over the same expanded matrices.
struct PadOnlySetup {
    expanded: Arc<AkitaExpandedSetup<F>>,
    params: PadCommitmentParams,
    operand_pads: Vec<PadIndex>,
}

impl PadOnlySetup {
    fn new(seed: u8, ring_dim: usize, rank_p: usize, layout: &PadLayout) -> Self {
        let params = PadCommitmentParams::new(
            akita_params::SisModulusProfileId::Q128Offset6A23801F,
            ring_dim,
            rank_p,
            layout,
        )
        .unwrap();
        let first_msg_len = SigmaWitnessLayout::required_v_len(None, &params).unwrap();
        let required = required_zk_shared_matrix_elements(None, &params, first_msg_len).unwrap();
        let expanded =
            Arc::new(AkitaExpandedSetup::derive_stream([seed; 32].into(), required).unwrap());
        Self {
            expanded,
            params,
            operand_pads: layout.operand_pads.clone(),
        }
    }

    /// Build the setup for `pcs`. With `()` it only sizes the completion groups.
    fn with_pcs<Pcs: akita_zk::CompletionZWidth>(
        &self,
        pcs: Pcs,
    ) -> AkitaZkSetup<Q128Profile, Pcs> {
        let pad = PadCommitmentSetup::from_expanded(
            Arc::clone(&self.expanded),
            self.params,
            self.operand_pads.clone(),
        )
        .unwrap();
        AkitaZkSetup::<Q128Profile, Pcs>::new(pad, None, pcs).unwrap()
    }
}

#[path = "akita_zk_e2e/roundtrip.rs"]
mod roundtrip;
#[path = "akita_zk_e2e/soundness.rs"]
mod soundness;

#[path = "akita_zk_e2e/falcon.rs"]
mod falcon;
