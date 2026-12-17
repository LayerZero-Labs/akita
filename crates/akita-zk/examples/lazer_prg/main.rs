//! Akita proving LaZer's PRG expansion statement, matched to LaZer's Table 1.
//!
//! Run with `cargo run --release -p akita-zk --example lazer_prg -- 6 8 10`,
//! giving `log2` of the output count. The statement is LaZer's
//! `benchmark_expansion.py` with `output_in_witness = True`: knowledge of a
//! binary seed and of every expansion step, with the outputs in the witness.
//!
//! Environment:
//! - `LAZER_PRG_TRACE=path` checks our witness against a trace written by
//!   LaZer's `expand_internal` before anything else.
//! - `LAZER_PRG_REPS` (default 3) sets the timed repetitions.
//! - `LAZER_PRG_MODE` is `clear`, `zk` or `both` (default).
//!
//! The prover clock covers the commitment, the sumcheck and the Akita opening,
//! starting from the witness polynomials. The verifier clock covers the whole
//! verification. Setup is reported separately. Proof sizes count the
//! commitment.

#[allow(dead_code)]
#[path = "../../tests/support/completion.rs"]
mod completion_fixture;
mod matrix;
mod sumcheck;
mod witness;
mod zk;

use std::sync::Arc;
use std::time::Instant;

use akita_config::proof_optimized::fp64::DenseBounded;
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_error::AkitaError;
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::custom_source::SignedBlockPoly;
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::find_schedule;
use akita_prover::SelectedProverOpeningData;
use akita_serialization::{AkitaSerialize, Compress};
use akita_transcript::{
    exchange_extension_group, new_prover_channel, new_verifier_channel, public_bytes,
};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use akita_zk::{AkitaZkProfile, Q64Ext2Profile};
use jolt_field::Zero;
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};
use zeroize::Zeroizing;

use sumcheck::{site, Clear, FinalWeights, STAGE_DIGEST, STAGE_EVALS};
use witness::{Expansion, LOG_RING_DEGREE, NUM_POLYS, RING_DEGREE};

pub type B = akita_config::proof_optimized::fp64::Field;
pub type E = akita_config::proof_optimized::fp64::ExtensionField;

const SESSION: &[u8] = b"akita-lazer-prg-expansion";

macro_rules! prg_config {
    ($name:ident, $zk:expr, $family:literal) => {
        #[derive(Clone, Copy, Debug)]
        pub struct $name;

        impl CommitmentConfig for $name {
            type Field = B;
            type ExtField = E;
            const IS_ZK: bool = $zk;
            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                DenseBounded::RING_DIMENSION_SCHEDULE;

            fn schedule_family_name() -> &'static str {
                $family
            }

            /// Binary witness: every coefficient lies in `[-2, 1]`.
            fn decomposition() -> akita_params::DecompositionParams {
                akita_params::DecompositionParams {
                    log_commit_bound: 2,
                    ..DenseBounded::decomposition()
                }
            }

            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
                DenseBounded::ring_challenge_config(d)
            }

            fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
                Q64Ext2Profile::MODULUS_PROFILE
            }

            fn opening_basis_range() -> (u32, u32) {
                DenseBounded::opening_basis_range()
            }

            fn inner_basis_range() -> (u32, u32) {
                DenseBounded::inner_basis_range()
            }

            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                DenseBounded::committed_source_class()
            }
        }
    };
}
prg_config!(PrgClear, false, "lazer_prg_clear");
prg_config!(PrgZk, true, "lazer_prg_zk");

fn reps() -> usize {
    std::env::var("LAZER_PRG_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn random_seed(rng: &mut ChaCha20Rng) -> [witness::Bits; 2] {
    let mut seed = [[0u8; RING_DEGREE]; 2];
    for plane in seed.iter_mut() {
        for slot in plane.iter_mut() {
            *slot = (rng.next_u32() & 1) as u8;
        }
    }
    seed
}

struct Witness {
    steps: usize,
    num_vars: usize,
    signed: Vec<Arc<Zeroizing<Vec<i8>>>>,
    bits: Vec<Vec<u64>>,
}

impl Witness {
    fn new(expansion: &Expansion) -> Self {
        let steps = expansion.steps();
        Self {
            steps,
            num_vars: LOG_RING_DEGREE + steps.trailing_zeros() as usize,
            signed: expansion
                .signed_bytes()
                .into_iter()
                .map(|v| Arc::new(Zeroizing::new(v)))
                .collect(),
            bits: expansion.bit_vectors(),
        }
    }

    fn polys(&self) -> Vec<SignedBlockPoly> {
        self.signed
            .iter()
            .map(|v| SignedBlockPoly::shared_i8(v.clone(), self.num_vars))
            .collect::<Result<_, _>>()
            .expect("witness polynomial")
    }
}

/// Prove and verify in the clear; print the numbers as one JSON line.
fn run_clear(outputs: usize, witness: &Witness, tampered: Option<&Witness>) {
    let (steps, n) = (witness.steps, witness.num_vars);
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let t_setup = Instant::now();
    let policy = policy_of::<PrgClear>(chunking);
    let contract = PrgClear::committed_source_contract().unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(n, NUM_POLYS));
    let planned = find_schedule(
        &key,
        contract,
        &[],
        &policy,
        PrgClear::ring_challenge_config,
    )
    .expect("plan the clear schedule");
    let profiles = CommittedGroupBatchProfile::from_profiles(vec![
        planned.schedule.root.params.own_group().profile,
    ])
    .unwrap();
    let catalog =
        TrustedScheduleCatalog::<PrgClear>::try_from_rows([(profiles, planned.schedule)], chunking)
            .unwrap();
    let scheme = AkitaCommitmentScheme::<PrgClear>::new(catalog.clone());
    let setup = scheme.setup_prover(n, NUM_POLYS).unwrap();
    let backend = CpuBackend::<B, E>::new(setup.expanded.clone()).unwrap();
    let verifier = scheme
        .verifier(scheme.setup_verifier(&setup).unwrap())
        .unwrap();
    let setup_ms = ms(t_setup);

    let prove = |w: &Witness| {
        let polys = w.polys();
        let start = Instant::now();
        let src = backend.import_source(polys).unwrap();
        let commit = backend
            .commit(
                &catalog,
                &src,
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let commit_ms = ms(start);
        let t_sumcheck = Instant::now();
        let mut channel = new_prover_channel(SESSION);
        public_bytes(
            &mut channel,
            site(STAGE_DIGEST, 0),
            commit.committed_group.digest().as_bytes(),
        )
        .unwrap();
        let (point, evals) = sumcheck::prove(&mut Clear(&mut channel), &w.bits, steps).unwrap();
        let mut sent = evals.clone();
        exchange_extension_group::<B, E, _>(&mut channel, site(STAGE_EVALS, 0), &mut sent)
            .unwrap();
        let sumcheck_ms = ms(t_sumcheck);
        let t_open = Instant::now();
        let opening = SelectedProverOpeningData::from_committed_claims::<PrgClear>(
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point,
                evals,
                commit.committed_group.clone(),
            )
            .unwrap()])
            .unwrap(),
            vec![commit.private_handle.clone()],
            &catalog,
        )
        .unwrap();
        let selection = opening.selection();
        scheme
            .batched_prove_embedded(&setup, opening, &backend, &mut channel, BasisMode::Lagrange)
            .expect("clear opening");
        let proof = channel.narg_string().to_vec();
        let open_ms = ms(t_open);
        let total_ms = ms(start);
        (
            proof,
            commit.committed_group,
            selection,
            [total_ms, commit_ms, sumcheck_ms, open_ms],
        )
    };

    let verify = |proof: &[u8],
                  group: &akita_types::CommittedGroup<B>,
                  selection|
     -> Result<(), AkitaError> {
        let mut channel = new_verifier_channel(SESSION, proof);
        public_bytes(&mut channel, site(STAGE_DIGEST, 0), group.digest().as_bytes())?;
        let (challenges, point, claim) = sumcheck::verify(&mut Clear(&mut channel), steps)?;
        let mut evals = vec![E::zero(); NUM_POLYS];
        exchange_extension_group::<B, E, _>(&mut channel, site(STAGE_EVALS, 0), &mut evals)?;
        if FinalWeights::new(&challenges, &point).evaluate(&evals) != claim {
            return Err(AkitaError::InvalidProof);
        }
        let statement = GroupBatchStatement::new(
            selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(point, evals, group)?])?,
        )?;
        let pending = verifier.batched_verify_embedded(
            &mut channel,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )?;
        pending.check_eof(channel)?;
        Ok(())
    };

    if let Some(bad) = tampered {
        let (proof, group, selection, _) = prove(bad);
        let result = verify(&proof, &group, selection);
        println!("  tampered witness: verifier {}", if result.is_err() { "rejects" } else { "ACCEPTS" });
        assert!(result.is_err(), "the verifier accepted a false statement");
    }

    // One warm-up run, then timed runs.
    let (proof, group, selection, _) = prove(witness);
    verify(&proof, &group, selection).expect("clear proof verifies");
    let mut runs = Vec::new();
    for _ in 0..reps() {
        runs.push(prove(witness));
    }
    let mut verify_ms = Vec::new();
    for (proof, group, selection, _) in &runs {
        let start = Instant::now();
        verify(proof, group, *selection).expect("clear proof verifies");
        verify_ms.push(ms(start));
    }
    let column = |i: usize| median(runs.iter().map(|r| r.3[i]).collect());
    let proof_bytes = runs[0].0.len();
    let commitment_bytes = runs[0].1.commitment().serialized_size(Compress::Yes);
    println!(
        "  clear: prove {:.1} ms (commit {:.1}, sumcheck {:.1}, opening {:.1}) | verify {:.2} ms | proof {} B + commitment {} B = {:.1} KiB | setup {:.0} ms",
        column(0),
        column(1),
        column(2),
        column(3),
        median(verify_ms.clone()),
        proof_bytes,
        commitment_bytes,
        (proof_bytes + commitment_bytes) as f64 / 1024.0,
        setup_ms,
    );
    println!(
        "BENCH_JSON {{\"mode\":\"clear\",\"outputs\":{outputs},\"steps\":{steps},\"num_vars\":{n},\"prove_ms\":{:.3},\"commit_ms\":{:.3},\"sumcheck_ms\":{:.3},\"opening_ms\":{:.3},\"verify_ms\":{:.3},\"proof_bytes\":{proof_bytes},\"commitment_bytes\":{commitment_bytes},\"setup_ms\":{setup_ms:.1},\"reps\":{}}}",
        column(0),
        column(1),
        column(2),
        column(3),
        median(verify_ms),
        runs.len(),
    );
}

fn main() {
    if let Ok(path) = std::env::var("LAZER_PRG_TRACE") {
        let text = std::fs::read_to_string(&path).expect("read the LaZer trace");
        witness::matches_lazer_trace(&text).expect("our witness matches LaZer's trace");
        println!("witness matches LaZer's trace in {path}");
    }
    let sizes: Vec<u32> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("log2 of the output count"))
        .collect();
    let sizes = if sizes.is_empty() { vec![6] } else { sizes };
    let mode = std::env::var("LAZER_PRG_MODE").unwrap_or_else(|_| "both".into());
    let mut rng = ChaCha20Rng::seed_from_u64(0x4c5a_5047);
    for log_outputs in sizes {
        let outputs = 1usize << log_outputs;
        let steps = witness::iterations(outputs);
        let t = Instant::now();
        let expansion = witness::expand(random_seed(&mut rng), steps);
        assert!(expansion.check(), "expansion satisfies the relation");
        let w = Witness::new(&expansion);
        println!(
            "\n=== {outputs} outputs: {steps} steps, {} variables, {} binary polynomials (witness {:.0} ms) ===",
            w.num_vars,
            NUM_POLYS,
            ms(t)
        );
        // A false witness: one lift bit flipped in the middle step.
        let tampered = (log_outputs == 6).then(|| {
            let mut bad = Witness::new(&expansion);
            let f = witness::NUM_PLANES + 3;
            let index = (steps / 2) * RING_DEGREE + 17;
            let mut values = (*bad.signed[f]).clone();
            values[index] ^= 1;
            bad.bits[f][index / 64] ^= 1 << (index % 64);
            bad.signed[f] = Arc::new(values);
            bad
        });
        if mode == "clear" || mode == "both" {
            run_clear(outputs, &w, tampered.as_ref());
        }
        if mode == "zk" || mode == "both" {
            zk::run(outputs, &w, tampered.as_ref());
        }
    }
}
