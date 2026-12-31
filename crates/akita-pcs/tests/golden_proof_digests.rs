//! Golden commitment and proof digests for clear-mode catalog rows.
//!
//! Behavior-preserving changes, and `dev` with no extension selected
//! (`docs/branches.md`, rules 1 and 2), must keep `main`'s commitment and
//! proof bytes. This test pins those bytes for a few
//! cheap catalog rows: a two-level one-hot schedule, a six-level dense schedule,
//! a five-level one-hot schedule, a precommitted multi-group root, and an
//! extension-field opening. Each line records the row, the SHA3-256 digest
//! of the serialized commitments, the proof length, and the SHA3-256 digest
//! of the proof. The setup is seed-expanded and its matrices enter every
//! commitment, so a setup change also moves the commitment digest.
//!
//! These digests pin prover outputs. Change them only when an intended
//! protocol change affects the serialized bytes. The table applies to the
//! default `transcript-keccak` and SHA3-256 digest configuration in both parallel
//! and serial builds. The golden comparison is skipped with `transcript-blake2b`
//! or `keccak256-digests`, including when the digest feature is enabled transitively.
//!
//! ```text
//! cargo nextest run -p akita-pcs --test integration -E 'test(golden_proof_digests)'
//! ```
//!
//! To regenerate, copy the `actual` table from the failure message into
//! `CURRENT_PROTOCOL`.

use super::common::*;
use akita_config::proof_optimized::fp64;
use akita_cpu_backend::{CommitOutput, CpuBackend, CpuSource, GroupContext};
use akita_serialization::AkitaSerialize;
use jolt_field::{ExtField, Ring};

/// Digests under the current protocol (v9).
const CURRENT_PROTOCOL: &[&str] = &[
    "fp128_onehot final=12:1 commitments=585a7fa528f7cdc42bbfee9ad971b2bee0acb2a1f6714f486de340ae06d16a2c proof_len=42610 proof=e4b6c668d4d5c7ab9bbbc573ff90f516d638ac6d39e225129f14e472c089863c",
    "fp128_dense final=14:1 commitments=e31d644f319cc37df129d0cb1ba9bc191e657b7913595c27dfb4788c036713b2 proof_len=68821 proof=68ea05b47aec6a7f539db4bdb428b79157eed67925a5bd2cb689f71441a2f127",
    "fp128_onehot final=18:1 commitments=fa674c084bc34e59763b2526da5c12c4266b8d6376a528fa2b46b76682ca3981 proof_len=66233 proof=de7debf7384ab9c100b697b150e61b05997a01f8ca6fe18428197ee807cc930f",
    "fp128_onehot final=16:1;precommitted=14:1 commitments=152c73e0607a7d106c5abc1726adac8ac7b5058f849c514c1073bb44b71a8c0a proof_len=65520 proof=fdd3fbecacaf4ae885f203bc6acb899c0ff575801b05a0bb5652cba0b8b7f867",
    "fp64_dense final=14:1 commitments=a6cbf724dbd14bde989450eb680f8304e4c9bcab94f43139897624048c41d464 proof_len=61799 proof=247df062d999d5d2dea950737558d6f395137d5bdd97958a4c04c710ea3b67a1",
];

const SESSION: &[u8] = b"golden_proof_digests";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn digest_line<Base: jolt_field::Field>(
    row: &str,
    commitments: &[&CommittedGroup<Base>],
    proof: &[u8],
) -> String
where
    CommittedGroup<Base>: AkitaSerialize,
{
    let mut commitment_bytes = Vec::new();
    for commitment in commitments {
        commitment
            .serialize_compressed(&mut commitment_bytes)
            .expect("serialize commitment");
    }
    format!(
        "{row} commitments={} proof_len={} proof={}",
        hex(&akita_params::digest_descriptor_bytes(&commitment_bytes)),
        proof.len(),
        hex(&akita_params::digest_descriptor_bytes(proof)),
    )
}

/// One fp128 single-group opening.
fn fp128_single_group<Cfg, P>(row: &str, poly: P, point: &[F], opening: F) -> String
where
    Cfg: CommitmentConfig<Field = F, ExtField = F>,
    P: CpuSource<F, F>,
{
    let scheme =
        load_workspace_scheme::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
            .expect("workspace schedule artifact");
    let setup = scheme.setup_prover(point.len(), 1).expect("setup");
    let stack = CpuBackend::new(setup.expanded.clone()).expect("backend");
    let CommitOutput {
        committed_group: commitment,
        private_handle: hint,
    } = stack
        .commit(
            scheme.schedules(),
            &stack.import_source(vec![poly]).expect("source"),
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .expect("commit");
    let prover_data = prove_input::<Cfg>(point, &[opening], &commitment, hint, scheme.schedules());
    let proof = scheme
        .batched_prove(&setup, prover_data, &stack, SESSION, BasisMode::Lagrange)
        .expect("prove");
    if row == "fp128_onehot final=12:1" {
        let verifier = scheme
            .verifier(scheme.setup_verifier(&setup).unwrap())
            .unwrap();
        let verify = |bytes: &[u8]| {
            verifier.batched_verify(
                bytes,
                SESSION,
                verify_input::<Cfg>(point, &[opening], &commitment, scheme.schedules()),
                BasisMode::Lagrange,
                akita_verifier::SetupPolicy::Check(None),
            )
        };
        verify(&proof).unwrap();
        assert!(verify(include_bytes!("../../../fixtures/protocol-v9/proof-v8.bin")).is_err());
    }
    digest_line(row, &[&commitment], &proof)
}

fn fp128_dense_14() -> String {
    const NV: usize = 14;
    let evals = dense_field_evals(NV, 0x601d_0001);
    let point = random_point(NV, 0x601d_0002);
    let opening = dense_opening_lagrange(&evals, &point);
    let poly = DensePoly::<F>::from_field_evals(NV, &evals).expect("dense poly");
    fp128_single_group::<fp128::Dense, _>("fp128_dense final=14:1", poly, &point, opening)
}

fn fp128_onehot(nv: usize) -> String {
    let poly = make_onehot_poly::<fp128::OneHot>(nv, 0x601d_0003 ^ nv as u64);
    let point = random_point(nv, 0x601d_0004 ^ nv as u64);
    let opening = onehot_opening_lagrange(&poly, &point);
    fp128_single_group::<fp128::OneHot, _>(
        &format!("fp128_onehot final={nv}:1"),
        poly,
        &point,
        opening,
    )
}

/// A one-hot final group at `nv = 16` opened jointly with one precommitted
/// one-hot group at `nv = 14`.
fn fp128_onehot_16_precommitted_14() -> String {
    type Cfg = fp128::OneHot;
    const PRE_NV: usize = 14;
    const FINAL_NV: usize = 16;
    let scheme =
        load_workspace_scheme::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
            .expect("workspace schedule artifact");
    let setup = scheme.setup_prover(FINAL_NV, 2).expect("setup");
    let stack = CpuBackend::new(setup.expanded.clone()).expect("backend");

    let pre_poly = make_onehot_poly::<Cfg>(PRE_NV, 0x601d_0005);
    let CommitOutput {
        committed_group: pre_commitment,
        private_handle: pre_hint,
    } = stack
        .commit(
            scheme.schedules(),
            &stack.import_source(vec![pre_poly.clone()]).expect("source"),
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .expect("precommit");
    let final_poly = make_onehot_poly::<Cfg>(FINAL_NV, 0x601d_0006);
    let precommitteds = PrecommittedGroupProfiles::from_profiles(vec![*pre_commitment.profile()])
        .expect("nonempty precommitted groups");
    let CommitOutput {
        committed_group: final_commitment,
        private_handle: final_hint,
    } = stack
        .commit(
            scheme.schedules(),
            &stack
                .import_source(vec![final_poly.clone()])
                .expect("source"),
            GroupContext::scheduler_with_precommitted_groups(&precommitteds),
        )
        .expect("final commit");

    let point = random_point(FINAL_NV, 0x601d_0007);
    let claims = OpeningClaims::from_groups(vec![
        PolynomialGroupClaims::new(
            point[..PRE_NV].to_vec(),
            vec![onehot_opening_lagrange(&pre_poly, &point[..PRE_NV])],
            pre_commitment.clone(),
        )
        .expect("precommitted group"),
        PolynomialGroupClaims::new(
            point.clone(),
            vec![onehot_opening_lagrange(&final_poly, &point)],
            final_commitment.clone(),
        )
        .expect("final group"),
    ])
    .expect("claims");
    let prover_data =
        selected_prover_data::<Cfg>(claims, vec![pre_hint, final_hint], scheme.schedules());
    let proof = scheme
        .batched_prove(&setup, prover_data, &stack, SESSION, BasisMode::Lagrange)
        .expect("prove");
    digest_line(
        "fp128_onehot final=16:1;precommitted=14:1",
        &[&pre_commitment, &final_commitment],
        &proof,
    )
}

/// A dense fp64 opening at an extension-field point.
fn fp64_dense_14() -> String {
    type Cfg = fp64::Dense;
    type Base = fp64::Field;
    type Ext = fp64::ExtensionField;
    const NV: usize = 14;
    let evals: Vec<Base> = (0..1u64 << NV)
        .map(|i| Base::from_u64(i.wrapping_mul(0x9e37_79b9).wrapping_add(17)))
        .collect();
    let point: Vec<Ext> = (0..NV as u64)
        .map(|i| {
            Ext::new(
                Base::from_u64(i.wrapping_mul(5).wrapping_add(3)),
                Base::from_u64(i.wrapping_mul(11).wrapping_add(7)),
            )
        })
        .collect();
    let lifted: Vec<Ext> = evals.iter().map(|&eval| Ext::lift_base(eval)).collect();
    let opening = dense_opening_lagrange(&lifted, &point);

    let scheme =
        load_workspace_scheme::<Cfg>(akita_params::ChunkedWitnessCfg::default_non_chunked())
            .expect("workspace schedule artifact");
    let setup = scheme.setup_prover(NV, 1).expect("setup");
    let stack = CpuBackend::new(setup.expanded.clone()).expect("backend");
    let CommitOutput {
        committed_group: commitment,
        private_handle: hint,
    } = stack
        .commit(
            scheme.schedules(),
            &stack
                .import_source(vec![
                    DensePoly::<Base>::from_field_evals(NV, &evals).expect("poly")
                ])
                .expect("source"),
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .expect("commit");
    let prover_data = prove_input::<Cfg>(&point, &[opening], &commitment, hint, scheme.schedules());
    let proof = scheme
        .batched_prove(&setup, prover_data, &stack, SESSION, BasisMode::Lagrange)
        .expect("prove");
    digest_line("fp64_dense final=14:1", &[&commitment], &proof)
}

#[test]
fn clear_catalog_rows_keep_their_golden_digests() {
    const SHA3_256_EMPTY: [u8; 32] = [
        0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6,
        0x62, 0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa, 0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8,
        0x43, 0x4a,
    ];
    // Cargo can enable the digest feature through another workspace dependency.
    if akita_params::digest_descriptor_bytes(&[]) != SHA3_256_EMPTY {
        return;
    }

    init_rayon_pool();
    run_on_large_stack(|| {
        let actual = [
            fp128_onehot(12),
            fp128_dense_14(),
            fp128_onehot(18),
            fp128_onehot_16_precommitted_14(),
            fp64_dense_14(),
        ];
        let expected = CURRENT_PROTOCOL;
        // Each line starts with its row name, up to " commitments=".
        let moved: Vec<&str> = actual
            .iter()
            .enumerate()
            .filter(|(index, line)| expected.get(*index) != Some(&line.as_str()))
            .map(|(_, line)| line.split(" commitments=").next().unwrap_or(line))
            .collect();
        assert!(
            moved.is_empty() && actual.len() == expected.len(),
            "golden digests moved for {moved:?}; actual:\n{}",
            actual
                .iter()
                .map(|line| format!("    \"{line}\",\n"))
                .collect::<String>(),
        );
    });
}
