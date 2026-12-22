//! Run with `cargo run --release -p akita-zk --example standalone_bench`.
//!
//! Set `AKITA_ZK_BENCH_SIZES_ONLY=1` for one verified ZK proof per case,
//! without benchmark clocks, warmup, or sampling. Set `AKITA_ZK_BENCH_TAIL`
//! to `direct` or `offload` for the two-polynomial, 18-variable case alone.
//!
//! All clocks measure elapsed wall time (Instant), including waits. No timer
//! measures CPU time. Clear prove and verify are whole calls. Setup is separate.
//! Each prover and each verifier pool warms up once outside the sample set.
//! Size and verification use the first measured proof.
//!
//! StandaloneZkOpeningTimingsNs and AkitaZkProveTimingsNs partition the timed
//! work into disjoint pad_commit, masked_prefix, sigma and six completion
//! phases (commit, projection, product_sumcheck, linear_weights, fused_sumcheck,
//! akita_opening). Inside sigma, coins, cdt and exp sum elapsed intervals over
//! sampler workers. Map and quadratic can run concurrently. Bin, commit and
//! response run sequentially. These diagnostics accumulate across attempts.
//!
//! AkitaZkVerifyTimingsNs has disjoint pad_check, masked_prefix and five tail
//! phases (sigma_verify, projection, product_sumcheck, fused_sumcheck and
//! completion_opening). Matrix_scan and pad_adjoint_eval are separate parts
//! of fused_sumcheck. The tail subtotal excludes gaps between its timers.
//!
//! Only disjoint phases enter the sum. Compute sums and residuals per call
//! before summarizing, since minima and medians need not add. Unattributed
//! time includes masking, transcript work and other gaps outside timers.
//! BENCH_JSON reports milliseconds as [min, median] pairs. Optional span
//! profiles are separate traced runs. Inclusive spans contain their children,
//! self times exclude same-thread children and worker times can overlap.

use std::{sync::Arc, time::Instant};

use akita_config::proof_optimized::{fp128::OneHot, fp64::Dense};
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, CpuSource, DensePoly, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::zk::transport::{DUMMY_TEST_M_NUM, TRANSPORT_M_NUM};
use akita_params::zk::{AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{find_schedule, find_zk_schedule};
use akita_prover::SelectedProverOpeningData;
use akita_serialization::AkitaSerialize;
use akita_types::{
    AkitaExpandedSetup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims,
};
use akita_verifier::{AkitaVerifier, SetupMode, SetupPolicy};
use akita_zk::backend::{
    measure_verification, prove_standalone_zk_opening, verify_standalone_zk_opening,
    AkitaZkVerifyTimingsNs, StandaloneZkOpeningProof, StandaloneZkOpeningTimingsNs,
};
use akita_zk::completion::{
    completion_fp64_z_width, completion_z_width, AkitaCompletionCommitment, AkitaCompletionProof,
    CompletionAux2, CompletionFp64Aux2, CompletionFp64Z18, CompletionFp64Z19, CompletionFp64Z20,
    CompletionFp64Z26, CompletionZ19, CompletionZ20, CompletionZ24, CompletionZ25, CompletionZ26,
    CompletionZ27, CompletionZ28, CompletionZ29, CompletionZ30, CompletionZ31,
};

#[path = "support/completion.rs"]
mod completion_fixture;
#[path = "support/span_profile.rs"]
mod span_profile;
use akita_zk::sigma::{
    FirstMessageCommitSetup, ResidualCommitmentSetup, SigmaParams, SigmaWitnessLayout,
};
use akita_zk::{
    required_zk_shared_matrix_elements, AkitaZkProfile, MatrixWeight, PadCommitmentParams,
    PadCommitmentSetup, ProfileSetup, Q128Profile, Q64Ext2Profile, TwoLevelBinaryCompression,
};
use completion_fixture::{
    plan_aux_catalog, plan_offloaded_aux, plan_z_catalog, RealAkitaCompletionHarness,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, Prime128Offset6A23801F as F, Ring, Zero};
use jolt_zk::masking::{AffineRow, CommittedPadsView, OperandShapeDomain, PadIndex};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

macro_rules! bench_zk_config {
    ($name:ident, $preset:ty, $family:literal) => {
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
bench_zk_config!(BenchZkOneHot, OneHot, "bench_zk_onehot");
bench_zk_config!(BenchZkDense64, Dense, "bench_zk_dense64");

/// Measure canonical wire byte length of a `StandaloneZkOpeningProof` (exact
/// field elements, raw byte buffers, and nonces).
fn standalone_zk_proof_wire_bytes<B: Field + CanonicalEncoding, E: ExtField<B>>(
    p: &StandaloneZkOpeningProof<B, AkitaCompletionCommitment, AkitaCompletionProof, E>,
) -> (usize, usize, usize, usize, usize, usize) {
    let f_bytes = (B::MODULUS_BITS as usize).div_ceil(8);
    let e_bytes = f_bytes * E::DEGREE;
    let pad_cm_b = p.pad_commitment.run_salt.len() + p.pad_commitment.payload.len() * f_bytes;
    let masked_claims_b = (p.masked_evals.len() + p.masked_auxiliary.len()) * e_bytes;
    let prefix_b = p.masked_prefix_narg.len();
    let sigma_b = p.akita_zk_proof.sigma.cm_t_fm.len() * f_bytes
        + p.akita_zk_proof.sigma.attempt_nonce.len()
        + p.akita_zk_proof.sigma.lift.len()
        + usize::from(p.akita_zk_proof.sigma.rho_pow_nonce.is_some()) * 8;
    let c = &p.akita_zk_proof.completion;
    let prod_sc_b = c.product_sumcheck.as_ref().map_or(0, |(_, sc)| {
        e_bytes
            + sc.round_polys.len() * 2 * e_bytes
            + sc.round_nonces.iter().filter(|n| n.is_some()).count() * 8
            + 2 * e_bytes
    });
    let fused_sc_b = c.fused_sumcheck.round_polys.len() * 3 * e_bytes
        + c.fused_sumcheck
            .round_nonces
            .iter()
            .filter(|n| n.is_some())
            .count()
            * 8
        + 2 * e_bytes;
    let pow_nonces_b = [
        c.alpha_eval_nonce,
        c.lambda_nonce,
        c.eta_tau_pad_nonce,
        c.tau_aux_nonce,
        c.gamma_zeta_nonce,
    ]
    .iter()
    .filter(|n| n.is_some())
    .count()
        * 8;
    let proj_and_sc_b = c.packed_projection.len() + prod_sc_b + fused_sc_b + pow_nonces_b;
    let akita_comp_b = c.root_commitment.cm_z_bytes.len()
        + c.root_commitment.cm_aux_bytes.len()
        + c.opening_proof.proof_bytes.len();
    let total = pad_cm_b + masked_claims_b + prefix_b + sigma_b + proj_and_sc_b + akita_comp_b;
    (
        total,
        pad_cm_b + masked_claims_b,
        prefix_b,
        sigma_b,
        proj_and_sc_b,
        akita_comp_b,
    )
}

fn repetitions(name: &str, default: usize) -> usize {
    std::env::var(name).ok().map_or(default, |value| {
        let count: usize = value.parse().expect("positive benchmark repetition count");
        assert!(count > 0);
        count
    })
}

fn min_median(durations: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut samples: Vec<_> = durations.collect();
    samples.sort_unstable_by(f64::total_cmp);
    let middle = samples.len() / 2;
    (
        samples[0],
        (samples[(samples.len() - 1) / 2] + samples[middle]) / 2.0,
    )
}

type Phase<T> = (&'static str, fn(&T) -> u64);

// The crate has no JSON writer. Keys are fixed ASCII identifiers and all
// values are numeric, arrays of numbers or objects built here.
fn report_phases<T>(samples: &[(f64, T)], phases: &[Phase<T>]) -> String {
    let mut fields = Vec::new();
    for &(name, read) in phases {
        let (min, median) = min_median(samples.iter().map(|(_, t)| read(t) as f64 / 1e6));
        print!(" {name}={min:.3}/{median:.3}");
        fields.push(format!(r#""{name}":[{min},{median}]"#));
    }
    println!();
    format!("{{{}}}", fields.join(","))
}

fn report_wall<T>(label: &str, samples: &[(f64, T)], phases: &[Phase<T>]) -> String {
    let sums = samples
        .iter()
        .map(|(_, t)| phases.iter().map(|(_, read)| read(t)).sum::<u64>() as f64 / 1e6);
    let (min, med) = min_median(samples.iter().map(|s| s.0));
    let (sum, sum_med) = min_median(sums.clone());
    let (gap, gap_med) = min_median(samples.iter().zip(sums).map(|((wall, _), sum)| {
        assert!(sum <= *wall, "phase sum exceeds {label} wall time");
        wall - sum
    }));
    println!("    {label} wall (min/median ms) = {min:.3}/{med:.3}");
    println!("      sum of disjoint phases vs total = {sum:.3}/{sum_med:.3} vs {min:.3}/{med:.3}, unattributed = {gap:.3}/{gap_med:.3}");
    print!("      disjoint phases:");
    let phases = report_phases(samples, phases);
    format!(
        r#""wall":[{min},{med}],"sum":[{sum},{sum_med}],"unattributed":[{gap},{gap_med}],"phases":{phases}"#
    )
}

fn report_prover(samples: &[(f64, StandaloneZkOpeningTimingsNs)]) -> String {
    let wall = report_wall(
        "ZK prove",
        samples,
        &[
            ("pad_commit", |t| t.pad_commit_ns),
            ("masked_prefix", |t| t.masked_prefix_ns),
            ("sigma", |t| t.akita_zk.sigma_ns),
            ("completion_commit", |t| t.akita_zk.completion.commit_ns),
            ("projection", |t| t.akita_zk.completion.projection_ns),
            ("product_sumcheck", |t| {
                t.akita_zk.completion.product_sumcheck_ns
            }),
            ("linear_weights", |t| {
                t.akita_zk.completion.linear_weights_ns
            }),
            ("fused_sumcheck", |t| {
                t.akita_zk.completion.fused_sumcheck_ns
            }),
            ("akita_opening", |t| t.akita_zk.completion.akita_opening_ns),
        ],
    );
    print!("        inside sigma (map and quadratic may overlap):");
    let sigma = report_phases(
        samples,
        &[
            ("map", |t| t.akita_zk.sigma.map_ns),
            ("quadratic", |t| t.akita_zk.sigma.quadratic_ns),
            ("bin", |t| t.akita_zk.sigma.bin_ns),
            ("commit", |t| t.akita_zk.sigma.commit_ns),
            ("response", |t| t.akita_zk.sigma.response_ns),
        ],
    );
    print!("        inside sigma (summed worker wall ms):");
    let sampler = report_phases(
        samples,
        &[
            ("coins", |t| t.akita_zk.sigma.coins_ns),
            ("cdt", |t| t.akita_zk.sigma.cdt_ns),
            ("exp", |t| t.akita_zk.sigma.exp_ns),
        ],
    );
    format!(r#"{{{wall},"sigma_detail":{sigma},"sampler_worker_sum":{sampler}}}"#)
}

fn report_verification(threads: usize, samples: &[(f64, AkitaZkVerifyTimingsNs)]) -> String {
    let wall = report_wall(
        &format!("ZK verify ({threads}T)"),
        samples,
        &[
            ("pad_check", |t| t.pad_check),
            ("masked_prefix", |t| t.masked_prefix),
            ("sigma_verify", |t| t.sigma_verify),
            ("projection", |t| t.projection),
            ("product_sumcheck", |t| t.product_sumcheck),
            ("fused_sumcheck", |t| t.fused_sumcheck),
            ("completion_opening", |t| t.completion_opening),
        ],
    );
    print!("        inside fused_sumcheck:");
    let fused = report_phases(
        samples,
        &[
            ("matrix_scan", |t| t.matrix_scan),
            ("pad_adjoint_eval", |t| t.pad_adjoint_eval),
        ],
    );
    print!("        subtotal from sigma_verify through completion_opening:");
    let tail = report_phases(
        samples,
        &[("tail", |t| {
            t.sigma_verify
                + t.projection
                + t.product_sumcheck
                + t.fused_sumcheck
                + t.completion_opening
        })],
    );
    format!(r#"{{"threads":{threads},{wall},"fused_detail":{fused},"subtotal":{tail}}}"#)
}

#[cfg(feature = "parallel")]
const FULL_POOL_THREADS: usize = 16;

#[cfg(feature = "parallel")]
fn verifier_pool_builder(threads: usize) -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(64 * 1024 * 1024)
}

#[derive(Clone, Copy, Debug)]
struct BenchParameters {
    cut_level: u32,
    ring_dim: usize,
}

fn bench_clear(point: &[F], evaluations: &[F], chunk_size: usize) -> String {
    let num_vars = point.len();
    let num_polys = evaluations.len();
    let chunks_per_poly = (1usize << num_vars) / chunk_size;
    #[cfg(feature = "parallel")]
    let verifier_pool = verifier_pool_builder(1).build().unwrap();
    let verify_reps = repetitions("AKITA_ZK_BENCH_VERIFY_REPS", 10);
    let domain = b"akita-zk-standalone-bench";
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let clear_policy = policy_of::<OneHot>(chunking);
    let clear_contract = OneHot::committed_source_contract().unwrap();
    let clear_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(num_vars, num_polys));
    let clear_planned = find_schedule(
        &clear_key,
        clear_contract,
        &[],
        &clear_policy,
        OneHot::ring_challenge_config,
    )
    .expect("plan clear schedule");
    let clear_profiles = CommittedGroupBatchProfile::from_profiles(vec![
        clear_planned.schedule.root.params.own_group().profile,
    ])
    .unwrap();
    let clear_catalog = TrustedScheduleCatalog::<OneHot>::try_from_rows(
        [(clear_profiles, clear_planned.schedule)],
        chunking,
    )
    .unwrap();
    let clear_scheme = AkitaCommitmentScheme::<OneHot>::new(clear_catalog.clone());
    let clear_setup = clear_scheme.setup_prover(num_vars, num_polys).unwrap();
    let clear_backend = CpuBackend::<F, F>::new(clear_setup.expanded.clone()).unwrap();
    let clear_polys = (0..num_polys)
        .map(|p| OneHotPoly::<F, u8>::new(chunk_size, vec![Some(p as u8); chunks_per_poly]))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let clear_src = clear_backend.import_source(clear_polys).unwrap();
    let clear_commit = clear_backend
        .commit(
            &clear_catalog,
            &clear_src,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .unwrap();
    let clear_verifier = clear_scheme
        .verifier(clear_scheme.setup_verifier(&clear_setup).unwrap())
        .unwrap();

    let prove_clear = |measure: bool| {
        let clear_opening = SelectedProverOpeningData::from_committed_claims::<OneHot>(
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.to_vec(),
                evaluations.to_vec(),
                clear_commit.committed_group.clone(),
            )
            .unwrap()])
            .unwrap(),
            vec![clear_commit.private_handle.clone()],
            &clear_catalog,
        )
        .unwrap();
        let selection = clear_opening.selection();
        let t_clear_p = measure.then(Instant::now);
        let clear_proof = clear_scheme
            .batched_prove(
                &clear_setup,
                clear_opening,
                &clear_backend,
                domain,
                BasisMode::Lagrange,
            )
            .expect("clear batched_prove");
        let clear_prove_ms = t_clear_p.map_or(0.0, |start| start.elapsed().as_secs_f64() * 1e3);

        (clear_proof, selection, clear_prove_ms)
    };
    drop(prove_clear(false));
    let (clear_proof, clear_selection, first_ms) = prove_clear(true);
    let prove_reps = repetitions("AKITA_ZK_BENCH_PROVE_REPS", 3);
    let (p_min, p_med) =
        min_median(std::iter::once(first_ms).chain((1..prove_reps).map(|_| prove_clear(true).2)));
    let verify_clear = || {
        let statement = GroupBatchStatement::new(
            clear_selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.to_vec(),
                evaluations.to_vec(),
                &clear_commit.committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap();
        let start = Instant::now();
        clear_verifier
            .batched_verify(
                &clear_proof,
                domain,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
            .expect("clear batched_verify");
        start.elapsed().as_secs_f64() * 1e3
    };
    let verify_clear_1 = || {
        #[cfg(feature = "parallel")]
        return verifier_pool.install(verify_clear);
        #[cfg(not(feature = "parallel"))]
        verify_clear()
    };
    verify_clear_1();
    let (clear_min, clear_median) = min_median((0..verify_reps).map(|_| verify_clear_1()));

    println!(
        "  Clear Akita : proof = {:>7} B ({:.2} KiB) | prove min/median = {p_min:.2}/{p_med:.2} ms | verify (1T) min/median = {clear_min:.2}/{clear_median:.2} ms",
        clear_proof.len(), clear_proof.len() as f64 / 1024.0,
    );
    let clear_bytes = clear_proof.len();
    format!(
        r#"{{"proof_bytes":{clear_bytes},"prove_ms":[{p_min},{p_med}],"verify_1t_ms":[{clear_min},{clear_median}]}}"#
    )
}

type SelectPlanner<A> = fn(u32) -> Option<(u32, CompletionPlanner<A>)>;
type CompletionPlanner<A> =
    fn(usize, usize, ChunkedWitnessCfg, usize) -> RealAkitaCompletionHarness<A>;

// Resolve the width against the actual preset, then use that same catalog
// for the response and for planning the precommitted group in the Aux row.
macro_rules! response_planner {
    ($name:ident, $field:ty, $ext:ty, $width:path, $($z:ty),+ $(,)?) => {
        fn $name<A: CommitmentConfig<Field = $field, ExtField = $ext>>(
            l_box: u32,
        ) -> Option<(u32, CompletionPlanner<A>)> {
            let bits = $width(l_box)?;
            $(
                if bits == <$z>::decomposition().log_commit_bound {
                    return Some((bits, |nu_z, nu_aux, chunking, required| {
                        let z = plan_z_catalog::<$z>(nu_z, chunking);
                        let aux = if A::recursive_setup_planning() {
                            plan_offloaded_aux::<_, A>(nu_z, nu_aux, chunking, &z, required)
                        } else {
                            plan_aux_catalog::<_, A>(nu_z, nu_aux, chunking, &z)
                        };
                        RealAkitaCompletionHarness::new(nu_z, nu_aux, z, aux)
                    }));
                }
            )+
            None
        }
    };
}

response_planner!(
    q128_planner,
    F,
    F,
    completion_z_width,
    CompletionZ19,
    CompletionZ20,
    CompletionZ24,
    CompletionZ25,
    CompletionZ26,
    CompletionZ27,
    CompletionZ28,
    CompletionZ29,
    CompletionZ30,
    CompletionZ31,
);
response_planner!(
    q64_planner,
    akita_config::proof_optimized::fp64::Field,
    akita_config::proof_optimized::fp64::ExtensionField,
    completion_fp64_z_width,
    CompletionFp64Z18,
    CompletionFp64Z19,
    CompletionFp64Z20,
    CompletionFp64Z26,
);

#[test]
fn response_planners_cover_each_symmetric_box_at_the_narrowest_width() {
    fn check<A: CommitmentConfig>(select: SelectPlanner<A>, widths: &[u32]) {
        let mut lower = 0;
        for &bits in widths {
            let edge = 1 << (bits - 1);
            for bound in [lower, edge - 1] {
                assert_eq!(select(bound).unwrap().0, bits);
            }
            lower = edge;
        }
        assert!(select(lower).is_none());
    }
    let widths = &[19, 20, 24, 25, 26, 27, 28, 29, 30, 31];
    check(q128_planner::<CompletionAux2>, widths);
    check(
        q128_planner::<akita_config::RecursiveCommitmentConfig<CompletionAux2>>,
        widths,
    );
    check(q64_planner::<CompletionFp64Aux2>, &[18, 19, 20, 26]);
}

fn bench_case<A: CommitmentConfig<Field = F, ExtField = F>>(
    num_vars: usize,
    num_polys: usize,
    cut_level: u32,
    ring_dim: usize,
    profile_spans: bool,
) {
    let chunk_size = akita_config::unit_onehot_source_chunk_size::<OneHot>().unwrap();
    let chunks_per_poly = (1usize << num_vars) / chunk_size;

    let point: Vec<F> = (0..num_vars)
        .map(|i| F::from_u128_reduced(i as u128 + 3))
        .collect();
    let low_vars = chunk_size.trailing_zeros() as usize;
    let low_weights = akita_params::lagrange_weights(&point[..low_vars]).unwrap();
    let evaluations = low_weights[..num_polys].to_vec();

    println!("\n=== Standalone Akita Clear vs Akita ZK (num_vars={num_vars}, num_polys={num_polys}, cut={cut_level}, d={ring_dim}) ===");
    let clear = (std::env::var("AKITA_ZK_BENCH_SIZES_ONLY").as_deref() != Ok("1"))
        .then(|| bench_clear(&point, &evaluations, chunk_size));

    let polys = (0..num_polys)
        .map(|p| OneHotPoly::<F, u8>::new(chunk_size, vec![Some(p as u8); chunks_per_poly]))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    bench_zk::<
        _,
        _,
        Q128Profile,
        BenchZkOneHot,
        _,
        A,
        128,
        32,
        16,
        6,
        { Q128Profile::FIRST_MSG_SLICES },
    >(
        polys,
        point,
        evaluations,
        BenchParameters {
            cut_level,
            ring_dim,
        },
        clear,
        profile_spans,
        q128_planner::<A>,
    );
}

#[allow(clippy::too_many_arguments)]
fn bench_zk<
    B,
    E,
    P,
    Cfg,
    Poly,
    A,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const NS: usize,
>(
    polys: Vec<Poly>,
    point: Vec<E>,
    evaluations: Vec<E>,
    params: BenchParameters,
    clear: Option<String>,
    profile_spans: bool,
    select: SelectPlanner<A>,
) where
    P: AkitaZkProfile<Field = B, ExtField = E>,
    Cfg: CommitmentConfig<Field = B, ExtField = E>,
    A: CommitmentConfig<Field = B, ExtField = E>,
    B: jolt_field::Field
        + CanonicalEncoding
        + jolt_field::PseudoMersenne
        + jolt_field::Fold
        + spongefish::Encoding
        + jolt_field::Unreduced
        + jolt_field::WithCommitAccumulator
        + akita_serialization::AkitaSerialize
        + akita_serialization::AkitaDeserialize<Context = ()>
        + akita_serialization::Valid,
    B::Wide: From<B> + jolt_field::AdditiveGroup,
    E: akita_types::FpExtEncoding<B>
        + jolt_field::MulBaseUnreduced<B>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + akita_serialization::AkitaSerialize
        + akita_serialization::Valid
        + spongefish::Encoding
        + MatrixWeight<B>
        + 'static,
    Poly: CpuSource<B, E>,
{
    let BenchParameters {
        cut_level,
        ring_dim,
    } = params;
    let num_vars = point.len();
    let num_polys = polys.len();
    let verify_reps = repetitions("AKITA_ZK_BENCH_VERIFY_REPS", 10);
    let prove_reps = repetitions("AKITA_ZK_BENCH_PROVE_REPS", 3);
    let domain = b"akita-zk-standalone-bench";
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(num_vars, num_polys));
    #[cfg(feature = "parallel")]
    let (verifier_pool, verifier_pool_full) = (
        verifier_pool_builder(1).build().unwrap(),
        verifier_pool_builder(FULL_POOL_THREADS).build().unwrap(),
    );
    let zk_policy = policy_of::<Cfg>(chunking);
    let zk_contract = Cfg::committed_source_contract().unwrap();
    let zk_cfg = AkitaZkConfig::new(cut_level, 7, ring_dim).unwrap();
    let zk_planned = find_zk_schedule(
        &key,
        zk_contract,
        &[],
        &zk_policy,
        Cfg::ring_challenge_config,
        ZkOpeningSchedule::from_config(zk_cfg),
    )
    .expect("plan ZK schedule");
    let zk_schedule = zk_planned.schedule;
    let zk_profiles = CommittedGroupBatchProfile::from_profiles(vec![
        zk_schedule.root.params.own_group().profile,
    ])
    .unwrap();
    let zk_catalog = TrustedScheduleCatalog::<Cfg>::try_from_rows(
        [(zk_profiles, zk_schedule.clone())],
        chunking,
    )
    .unwrap();
    let zk_scheme = AkitaCommitmentScheme::<Cfg>::new(zk_catalog.clone());
    let zk_setup = zk_scheme.setup_prover(num_vars, num_polys).unwrap();
    let zk_backend = CpuBackend::<B, E>::new(zk_setup.expanded.clone()).unwrap();
    let zk_src = zk_backend.import_source(polys).unwrap();
    let zk_commit = zk_backend
        .commit(
            &zk_catalog,
            &zk_src,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .unwrap();
    let make_zk_opening = || {
        SelectedProverOpeningData::from_committed_claims::<Cfg>(
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                evaluations.clone(),
                zk_commit.committed_group.clone(),
            )
            .unwrap()])
            .unwrap(),
            vec![zk_commit.private_handle.clone()],
            &zk_catalog,
        )
        .unwrap()
    };
    let zk_opening = make_zk_opening();
    let zk_selection = zk_opening.selection();
    let zk_resolved = zk_catalog.resolve_selection(zk_selection).unwrap();
    let zk_prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
        zk_resolved.schedule(),
        zk_opening.opening_layout(),
    )
    .unwrap();
    let zk_prefixes = zk_backend
        .import_setup_prefixes(&zk_setup.prefix_slots, &zk_prefix_ids)
        .unwrap();
    let zk_verifier = AkitaVerifier::for_selection(
        zk_scheme.setup_verifier(&zk_setup).unwrap(),
        zk_catalog.clone(),
        zk_selection,
        None,
        SetupMode::Check,
    )
    .unwrap();

    let admitted =
        AdmittedZkSchedule::new(zk_resolved.schedule(), zk_contract, Cfg::EXT_DEGREE).unwrap();
    let geometry = ResidualGeometry::new(admitted, <B as CanonicalEncoding>::MODULUS_BITS).unwrap();
    let w_k_len = zk_resolved.schedule().recursive_folds[cut_level as usize - 1].output_witness_len;
    let count_compression = TwoLevelBinaryCompression::<B, D1, D2, N>::from_expanded(
        Arc::clone(&zk_setup.expanded),
        geometry.commitment_len().unwrap(),
    )
    .unwrap();

    let make_zk_stmt = || {
        GroupBatchStatement::new(
            zk_selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![E::zero(); num_polys],
                &zk_commit.committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap()
    };

    let mut count_view = CommittedPadsView::counting();
    let _ = count_view.take(num_polys).unwrap();
    let placeholder: MaskedOpeningClaims<E> = (0..num_polys)
        .map(|i| AffineRow::masked(E::zero(), PadIndex(i)))
        .collect();
    let count_layout = zk_verifier
        .count_masked_prefix(
            &mut count_view,
            make_zk_stmt(),
            placeholder,
            &count_compression,
            BasisMode::Lagrange,
        )
        .unwrap();
    let mut shape = OperandShapeDomain::new(count_view.used());
    count_layout.shape(&mut shape).unwrap();
    let pad_layout = shape.layout().unwrap();

    let (l2_plan, pad_params) =
        PadCommitmentParams::plan_for_residual(&geometry, w_k_len, &pad_layout).unwrap();
    let pad_rank = pad_params.rank_p;
    let first_msg_len = SigmaWitnessLayout::required_v_len(Some(&geometry), &pad_params).unwrap();
    let required =
        required_zk_shared_matrix_elements(Some(&geometry), &pad_params, first_msg_len).unwrap();
    let expanded = if zk_setup.expanded.shared_matrix().num_field_elements() >= required {
        Arc::clone(&zk_setup.expanded)
    } else {
        Arc::new(
            AkitaExpandedSetup::derive_stream(
                zk_setup.expanded.descriptor().setup_seed.clone(),
                required,
            )
            .unwrap(),
        )
    };
    let residual_p =
        ResidualCommitmentSetup::new(geometry.clone(), Arc::clone(&expanded), w_k_len).unwrap();
    let pad_setup_p = PadCommitmentSetup::from_expanded(
        Arc::clone(&expanded),
        pad_params,
        pad_layout.operand_pads.clone(),
    )
    .unwrap();
    let first_msg =
        FirstMessageCommitSetup::<B, D, D1, D2, N, NS>::from_expanded(expanded, first_msg_len)
            .unwrap();
    let wit_layout =
        SigmaWitnessLayout::compute(Some(&residual_p), &pad_setup_p, &first_msg).unwrap();
    assert_eq!(l2_plan.n_z, wit_layout.n_z);
    let sigma_params = SigmaParams::from_l2_plan(&l2_plan).unwrap();
    let nu_z = sigma_params.projection_plan.nu_z() as usize;
    let nu_aux = wit_layout.nu_aux;

    let l_box = sigma_params.z_linf_bound;
    println!(
        "  Whiteout setup={required}, offload={}",
        A::recursive_setup_planning()
    );
    let (response_bits, plan) =
        select(l_box).expect("no completion preset covers the response box");
    let completion = plan(nu_z, nu_aux, chunking, required);
    let comp_prover_pcs = completion.prover_pcs();
    let comp_verifier_pcs = completion.verifier_pcs();

    let zk_setup_p = ProfileSetup::<B, E, _, D, D1, D2, N, NS>::new(
        pad_setup_p,
        Some(residual_p),
        sigma_params.clone(),
        comp_prover_pcs,
    )
    .unwrap();
    let sizes_only = std::env::var("AKITA_ZK_BENCH_SIZES_ONLY").as_deref() == Ok("1");
    let setup_start = (!sizes_only).then(Instant::now);
    let expected_attempts =
        (TRANSPORT_M_NUM as f64 * DUMMY_TEST_M_NUM as f64 / 2.0_f64.powi(80)).powi(64);
    let zk_setup_v = ProfileSetup::<B, E, _, D, D1, D2, N, NS>::new_verifier_only(
        zk_setup.expanded.descriptor().setup_seed.clone(),
        pad_params,
        &pad_layout,
        Some((geometry, w_k_len)),
        sigma_params,
        comp_verifier_pcs,
    )
    .unwrap();
    let tail_setup_ms = setup_start.map_or(0.0, |start| start.elapsed().as_secs_f64() * 1e3);

    akita_zk::prepare_prover(&zk_setup_p);
    let prove = |seed, measure: bool| {
        let opening = make_zk_opening();
        let statement = make_zk_stmt();
        let mut rng = ChaCha20Rng::from_seed([seed; 32]);
        let start = measure.then(Instant::now);
        let (proof, timings) = prove_standalone_zk_opening::<Cfg, _, _, _, _, _, _, _, _>(
            domain,
            zk_setup.expanded.descriptor(),
            &zk_catalog,
            &zk_verifier,
            &zk_backend,
            &zk_prefixes,
            opening,
            statement,
            &evaluations,
            &pad_layout,
            &zk_setup_p,
            BasisMode::Lagrange,
            &mut rng,
        )
        .expect("ZK prove");
        (
            proof,
            timings,
            start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3),
        )
    };
    let seed = if P::EXT_DEGREE == 2 { 0x64u8 } else { 0xa4u8 };
    if !sizes_only {
        drop(prove(seed.wrapping_sub(1), false));
    }
    let (zk_proof, timings, wall) = prove(seed, !sizes_only);
    let verify = |statement| {
        verify_standalone_zk_opening::<Cfg, _, _, _, _, _, _>(
            domain,
            &zk_verifier,
            statement,
            num_polys,
            &pad_layout,
            &zk_setup_v,
            &zk_proof,
            BasisMode::Lagrange,
        )
    };
    if sizes_only {
        verify(make_zk_stmt()).expect("ZK verify");
        let (total, pad, prefix, sigma, proj_sc, comp) = standalone_zk_proof_wire_bytes(&zk_proof);
        let proof = &zk_proof.akita_zk_proof.completion;
        let projection = proof.packed_projection.len();
        let params = zk_setup_v.sigma_params();
        let residual = zk_setup_v.residual_setup().unwrap();
        let w_half = 1u128 << (residual.geometry().witness_log_basis - 1);
        let t_half = 1u128 << (residual.outer_log_basis() - 1);
        let pad_digits = pad_params.nonzero_digit_bound();
        let b_sq = residual.w_k_len() as u128 * w_half.pow(2)
            + residual.t_hat_res_len() as u128 * t_half.pow(2)
            + (residual.r_res_len() + pad_digits) as u128 * 64;
        assert_eq!(
            akita_params::zk::transport::gaussian_width(b_sq),
            Some(params.sigma)
        );
        let opening_setup = zk_verifier.setup().uncompressed_size();
        let tail_setup = zk_setup_v.pad_setup().expanded().uncompressed_size();
        let completion_setup = completion.verifier.setup().uncompressed_size();
        println!(
            "  Transport B_sq={b_sq} sigma={} H_z={} L_box={l_box} response_bits={response_bits} n_z={} nu_z={nu_z} n_aux={} nu_aux={nu_aux} pad_digits={pad_digits}",
            params.sigma, params.z_l2_sq_bound, wit_layout.n_z, wit_layout.n_aux
        );
        println!(
            "  Binding collision_sq={} bucket={} (rank, columns) inner=({}, {}) outer=({}, {}) pad=({pad_rank}, {})",
            l2_plan.collision_l2_sq,
            l2_plan.sis_l2_key.collision_l2_sq,
            residual.inner_rank(),
            residual.block_width(),
            residual.outer_rank(),
            (residual.t_hat_res_len() + residual.r_res_len()) / residual.ring_dim(),
            pad_params.total_cols
        );
        println!(
            "  Verified proof bytes total={total} pad_masked={pad} prefix={prefix} sigma={sigma} projection={projection} sumchecks_and_nonces={} completion={comp} cm_z={} cm_aux={} opening={}",
            proj_sc - projection, proof.root_commitment.cm_z_bytes.len(), proof.root_commitment.cm_aux_bytes.len(), proof.opening_proof.proof_bytes.len()
        );
        println!(
            "  Verifier setup bytes opening={opening_setup} tail_stream={tail_setup} completion={completion_setup} total={} (includes completion prefix registry={})",
            opening_setup + tail_setup + completion_setup,
            completion.verifier.setup().prefix_slots().uncompressed_size(),
        );
        return;
    }
    let mut prove_samples = Vec::with_capacity(prove_reps);
    prove_samples.push((wall, timings));
    for rep in 1..prove_reps {
        let (_, timings, wall) = prove(seed.wrapping_add(rep as u8), true);
        prove_samples.push((wall, timings));
    }
    let attempts: Vec<_> = prove_samples
        .iter()
        .map(|(_, t)| t.akita_zk.sigma_attempts)
        .collect();

    let verify_zk = || {
        let statement = make_zk_stmt();
        let start = Instant::now();
        let (result, timings) = measure_verification(|| verify(statement));
        result.expect("ZK verify");
        (start.elapsed().as_secs_f64() * 1e3, timings)
    };
    let verify_1 = || {
        #[cfg(feature = "parallel")]
        return verifier_pool.install(verify_zk);
        #[cfg(not(feature = "parallel"))]
        verify_zk()
    };
    #[cfg(feature = "parallel")]
    let verify_full = || verifier_pool_full.install(verify_zk);
    verify_1();
    #[cfg(feature = "parallel")]
    verify_full();
    let mut verify_samples_1 = Vec::with_capacity(verify_reps);
    #[cfg(feature = "parallel")]
    let mut verify_samples_full = Vec::with_capacity(verify_reps);
    for _rep in 0..verify_reps {
        #[cfg(feature = "parallel")]
        if _rep % 2 == 1 {
            verify_samples_full.push(verify_full());
        }
        verify_samples_1.push(verify_1());
        #[cfg(feature = "parallel")]
        if _rep % 2 == 0 {
            verify_samples_full.push(verify_full());
        }
    }

    let (zk_total_b, pad_b, prefix_b, sigma_b, proj_sc_b, comp_akita_b) =
        standalone_zk_proof_wire_bytes(&zk_proof);

    println!(
        "  Witness sizes: w_k={w_k_len}, N_z={} (nu_z={nu_z}), N_aux={} (nu_aux={nu_aux}), pads={}, const_ops={}",
        wit_layout.n_z,
        wit_layout.n_aux,
        pad_layout.num_pads,
        pad_layout.operand_pads.len(),
    );
    println!("  Akita ZK : proof = {zk_total_b:>7} B ({:.2} KiB) | prove reps={prove_reps}, verify reps={verify_reps}", zk_total_b as f64 / 1024.0);
    let prover = report_prover(&prove_samples);
    let verify = report_verification(1, &verify_samples_1);
    #[cfg(feature = "parallel")]
    let verify = format!(
        "{verify},{}",
        report_verification(FULL_POOL_THREADS, &verify_samples_full)
    );
    println!("    Completion response: signed {response_bits} bits, L_box={l_box}");
    println!("    Sigma attempts: expected {expected_attempts:.3}, observed {attempts:?}");
    println!("    Verifier-only tail setup: {tail_setup_ms:.2} ms");
    println!(
        "    ZK proof breakdown : pad_cm+masked={} B, prefix_narg={} B, sigma={} B, proj+sumchecks={} B, completion_akita={} B",
        pad_b, prefix_b, sigma_b, proj_sc_b, comp_akita_b
    );
    let clear = clear.as_deref().unwrap_or("null");
    let n_z = wit_layout.n_z;
    let n_aux = wit_layout.n_aux;
    let pads = pad_layout.num_pads;
    let const_ops = pad_layout.operand_pads.len();
    let config = format!(
        r#""num_vars":{num_vars},"num_polys":{num_polys},"cut":{cut_level},"ring_dim":{ring_dim},"pad_rank":{pad_rank},"field_bits":{D}"#
    );
    let witness = format!(
        r#""w_k":{w_k_len},"n_z":{n_z},"nu_z":{nu_z},"n_aux":{n_aux},"nu_aux":{nu_aux},"pads":{pads},"const_ops":{const_ops}"#
    );
    let components = format!(
        r#"{{"pad_masked":{pad_b},"prefix":{prefix_b},"sigma":{sigma_b},"projection_sumchecks":{proj_sc_b},"completion":{comp_akita_b}}}"#
    );
    let proof = format!(
        r#""response_bits":{response_bits},"l_box":{l_box},"proof_bytes":{zk_total_b},"components_bytes":{components}"#
    );
    let repetitions = format!(
        r#""prove_reps":{prove_reps},"verify_reps":{verify_reps},"sigma_attempts":{attempts:?},"expected_attempts":{expected_attempts}"#
    );
    println!(
        r#"BENCH_JSON {{{config},{witness},{proof},{repetitions},"clear":{clear},"tail_setup_ms":{tail_setup_ms},"prove_ms":{prover},"verify_ms":[{verify}]}}"#
    );
    if profile_spans {
        span_profile::report::<P>(1, &verify_samples_1, verify_zk);
        #[cfg(feature = "parallel")]
        span_profile::report::<P>(FULL_POOL_THREADS, &verify_samples_full, verify_zk);
    }
}

fn bench_q64_spans() {
    use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as B};

    const NUM_VARS: usize = 12;
    let evals: Vec<_> = (0..1usize << NUM_VARS)
        .map(|i| B::from_u64((i & 1) as u64))
        .collect();
    let poly = DensePoly::from_field_evals(NUM_VARS, &evals).unwrap();
    let point: Vec<_> = (0..NUM_VARS)
        .map(|i| E::from_base_fn(|k| B::from_u64((i + k + 3) as u64)))
        .collect();
    let evaluation: E = akita_params::lagrange_weights(&point)
        .unwrap()
        .into_iter()
        .skip(1)
        .step_by(2)
        .fold(E::zero(), |sum, weight| sum + weight);
    let params = BenchParameters {
        cut_level: 2,
        ring_dim: 256,
    };
    println!("\n=== Standalone Akita ZK Q64Ext2Profile (num_vars={NUM_VARS}, num_polys=1, {params:?}) ===");
    bench_zk::<
        _,
        _,
        Q64Ext2Profile,
        BenchZkDense64,
        _,
        CompletionFp64Aux2,
        64,
        64,
        32,
        { Q64Ext2Profile::CRT_NUM_PRIMES },
        { Q64Ext2Profile::FIRST_MSG_SLICES },
    >(
        vec![poly],
        point,
        vec![evaluation],
        params,
        None,
        true,
        q64_planner::<CompletionFp64Aux2>,
    );
}

#[test]
#[ignore = "release benchmark comparing standalone Clear Akita vs Akita ZK"]
fn bench_standalone_clear_vs_akita_zk() {
    run_benchmark();
}

pub(crate) fn run_benchmark() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let profile_spans = std::env::var("AKITA_ZK_BENCH_SPANS").as_deref() == Ok("1");
            if let Ok(mode) = std::env::var("AKITA_ZK_BENCH_TAIL") {
                match mode.as_str() {
                    "direct" => bench_case::<CompletionAux2>(18, 2, 2, 256, false),
                    "offload" => bench_case::<
                        akita_config::RecursiveCommitmentConfig<CompletionAux2>,
                    >(18, 2, 2, 256, false),
                    _ => panic!("expected direct or offload"),
                }
                return;
            }
            bench_case::<CompletionAux2>(16, 2, 2, 256, profile_spans);
            if profile_spans {
                bench_q64_spans();
            }
            bench_case::<CompletionAux2>(18, 2, 2, 256, false);
            if std::env::var_os("AKITA_ZK_BENCH_CUT2_ONLY").is_none() {
                bench_case::<CompletionAux2>(18, 2, 3, 256, false);
                bench_case::<CompletionAux2>(18, 2, 4, 256, false);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
