//! End-to-end integration tests for Whiteout Option A:
//!
//! 1. Direct `WhiteoutBackend` (`ZkBackend` + `ZkBackendProver`) completeness
//!    at both `d = 256 (3 × R_256)` and `d = 512 (2 × R_512)` with real clear
//!    Akita multi-group completion (`CompletionI16` + `CpuBackend` + `AkitaVerifier`).
//! 2. Full standalone Akita ZK polynomial opening (`count_masked_prefix` ->
//!    `commit_pads` -> `prove_masked_prefix` -> `WhiteoutBackend::prove` ->
//!    `verify_masked_prefix` -> `WhiteoutBackend::verify`) with real 2-level
//!    binary `cm(u_a)` compression and real clear Akita completion.
//! 3. Exhaustive tampering & soundness tests verifying every single check rejects.
//! 4. Statistical-independence zero-knowledge test comparing two completely
//!    different witnesses (`w_0 != w_1`) on the same statement shape.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use akita_config::proof_optimized::fp128::OneHot;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::whiteout::{
    AdmittedZkSchedule, ResidualGeometry, WhiteoutConfig, ZkOpeningSchedule,
};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
    PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{find_schedule, find_zk_schedule};
use akita_projection::ProjectionResponse;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::{GroupBatchStatement, MaskedOpeningClaims, OpeningClaims, PolynomialGroupClaims};
use akita_whiteout::backend::{
    prove_standalone_zk_opening, verify_standalone_zk_opening, WhiteoutBackend,
    WhiteoutResidualCommitment, WhiteoutResidualWitness, WhiteoutSetup,
};
use akita_whiteout::completion::{
    AkitaCompletionCommitment, AkitaCompletionHint, AkitaCompletionProof, AkitaCompletionProver,
    AkitaCompletionVerifier, CompletionI16, CompletionPcsProver,
};
use akita_whiteout::pad_commit::PadCommitmentSetup;
use akita_whiteout::sigma::{
    prove_sigma, FirstMessageCommitSetup, ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout,
};
use akita_whiteout::sumcheck::{
    prove_fused_sumcheck, FusedSumcheckInstance, FUSED_SUMCHECK_POW_BITS,
};
use jolt_field::{CanonicalEncoding, One, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_zk::masking::{
    AffineRow, CommittedPadsView, MaskedOperand, MaskedReader, MaskedSession, OperandShapeDomain,
    PadIndex, PadLayout, ProductOperand, ProductPair, ProductRow, ResidualRelation, ZkBackend,
    ZkBackendProver,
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

/// Real clear Akita multi-group completion PCS fixture for `(nu_z, nu_aux)`.
struct RealAkitaCompletionHarness {
    catalog: TrustedScheduleCatalog<CompletionI16>,
    setup: akita_cpu_backend::AkitaProverSetup<F>,
    backend: CpuBackend<F, F>,
    prefixes: akita_prover::SetupPrefixProverRegistry<F, akita_cpu_backend::CommitmentHandle<F, F>>,
    verifier: Arc<akita_verifier::AkitaVerifier<CompletionI16>>,
}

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
        Arc::clone(entry.get_or_init(|| Arc::new(Self::new(nu_z, nu_aux))))
    }

    fn new(nu_z: usize, nu_aux: usize) -> Self {
        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let pre_layout = PolynomialGroupLayout::new(nu_z, 2);
        let final_layout = PolynomialGroupLayout::new(nu_aux, 1);
        let catalog = test_catalog(&format!("completion-{nu_z}-{nu_aux}"), chunking, || {
            plan_completion_catalog(pre_layout, final_layout, chunking)
        });
        let pre_profile = catalog
            .resolve_key(&ScheduleLookupKey::single(pre_layout))
            .expect("completion precommit schedule")
            .profiles()
            .final_group;
        let joint_row = catalog
            .resolve_key(&ScheduleLookupKey {
                precommitteds: vec![pre_profile],
                ..ScheduleLookupKey::single(final_layout)
            })
            .expect("joint completion schedule");

        let scheme = AkitaCommitmentScheme::<CompletionI16>::new(catalog.clone());
        let setup = scheme
            .setup_prover(nu_z.max(nu_aux), 3)
            .expect("completion prover setup");
        let backend = CpuBackend::<F, F>::new(setup.expanded.clone()).expect("completion backend");

        let joint_opening_layout =
            akita_params::OpeningClaimsLayout::from_groups(vec![pre_layout, final_layout]).unwrap();
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            joint_row.schedule(),
            &joint_opening_layout,
        )
        .unwrap();
        let prefixes = backend
            .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
            .unwrap();
        let verifier = Arc::new(
            scheme
                .verifier(scheme.setup_verifier(&setup).unwrap())
                .unwrap(),
        );
        Self {
            catalog,
            setup,
            backend,
            prefixes,
            verifier,
        }
    }

    fn prover_pcs(
        &self,
    ) -> impl CompletionPcsProver<
        F,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    > + '_ {
        let catalog = self.catalog.clone();
        let backend = &self.backend;
        AkitaCompletionProver::new(
            Arc::clone(&self.verifier),
            self.setup.expanded.descriptor().clone(),
            self.catalog.clone(),
            &self.backend,
            &self.prefixes,
            move |z_lo, z_hi, aux, nu_z, nu_aux| {
                let p_lo = SignedBlockPoly::i16(z_lo, nu_z)?;
                let p_hi = SignedBlockPoly::i16(z_hi, nu_z)?;
                let src_z = backend.import_source(vec![p_lo, p_hi])?;
                let out_z = backend.commit(
                    &catalog,
                    &src_z,
                    GroupContext::scheduler_without_precommitted_groups(),
                )?;
                let pre_profiles = PrecommittedGroupProfiles::from_profiles(vec![*out_z
                    .committed_group
                    .profile()])?;
                let p_aux = SignedBlockPoly::i8(aux, nu_aux)?;
                let src_aux = backend.import_source(vec![p_aux])?;
                let out_aux = backend.commit(
                    &catalog,
                    &src_aux,
                    GroupContext::scheduler_with_precommitted_groups(&pre_profiles),
                )?;
                Ok(AkitaCompletionHint {
                    cm_z: out_z.committed_group,
                    handle_z: out_z.private_handle,
                    cm_aux: out_aux.committed_group,
                    handle_aux: out_aux.private_handle,
                })
            },
        )
    }

    fn verifier_pcs(&self) -> AkitaCompletionVerifier<CompletionI16> {
        AkitaCompletionVerifier::new(Arc::clone(&self.verifier))
    }
}

// Regenerate the checked-in rows with:
//
// WHITEOUT_REGENERATE_TEST_CATALOGS=1 cargo test -p akita-whiteout --release \
//     --test whiteout_e2e -- --test-threads=1
//
// Nextest gives every test its own process. Store the expensive offline planner
// results as catalog artifacts, then validate them through the production loader.
fn test_catalog<Cfg: CommitmentConfig>(
    name: &str,
    chunking: ChunkedWitnessCfg,
    plan: impl FnOnce() -> TrustedScheduleCatalog<Cfg>,
) -> TrustedScheduleCatalog<Cfg> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/whiteout_e2e/catalogs")
        .join(format!("{name}.json"));
    if std::env::var_os("WHITEOUT_REGENERATE_TEST_CATALOGS").is_some() {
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

fn plan_completion_catalog(
    pre_layout: PolynomialGroupLayout,
    final_layout: PolynomialGroupLayout,
    chunking: ChunkedWitnessCfg,
) -> TrustedScheduleCatalog<CompletionI16> {
    let policy = policy_of::<CompletionI16>(chunking);
    let source_contract = CompletionI16::committed_source_contract().expect("contract");

    // Row 1: precommitted Group 0 = (Z_lo, Z_hi) of (nu_z, 2).
    let pre_planned = find_schedule(
        &ScheduleLookupKey::single(pre_layout),
        source_contract,
        &[],
        &policy,
        CompletionI16::ring_challenge_config,
    )
    .expect("plan Group 0 schedule");
    let pre_profile = pre_planned.schedule.root.params.own_group().profile;
    let pre_profiles = CommittedGroupBatchProfile::from_profiles(vec![pre_profile]).unwrap();

    // Row 2: joint 2-group opening = [Group 0 (pre), Group 1 Aux (nu_aux, 1)].
    let joint_key = ScheduleLookupKey {
        precommitteds: vec![pre_profile],
        ..ScheduleLookupKey::single(final_layout)
    };
    let joint_planned = find_schedule(
        &joint_key,
        source_contract,
        &[source_contract],
        &policy,
        CompletionI16::ring_challenge_config,
    )
    .expect("plan joint 2-group completion schedule");
    let final_profile = joint_planned.schedule.root.params.own_group().profile;
    let joint_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![pre_profile, final_profile]).unwrap();

    TrustedScheduleCatalog::<CompletionI16>::try_from_rows(
        [
            (pre_profiles, pre_planned.schedule),
            (joint_profiles, joint_planned.schedule),
        ],
        chunking,
    )
    .expect("admit completion catalog")
}

/// Test ZK OneHot configuration (`IS_ZK = true`) matching `masked_prefix.rs`.
#[derive(Clone, Copy, Debug)]
struct TestZkOneHot;

impl CommitmentConfig for TestZkOneHot {
    type Field = F;
    type ExtField = F;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        OneHot::RING_DIMENSION_SCHEDULE;
    const EXT_DEGREE: usize = OneHot::EXT_DEGREE;
    const IS_ZK: bool = true;

    fn schedule_family_name() -> &'static str {
        "test_zk_onehot_whiteout_e2e"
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

#[path = "whiteout_e2e/roundtrip.rs"]
mod roundtrip;
#[path = "whiteout_e2e/soundness.rs"]
mod soundness;
