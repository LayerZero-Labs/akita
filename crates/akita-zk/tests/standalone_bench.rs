//! Run with `cargo run --release -p akita-zk --example standalone_bench`.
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
use akita_params::zk::{AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{find_schedule, find_zk_schedule};
use akita_prover::SelectedProverOpeningData;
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
    AkitaCompletionCommitment, AkitaCompletionProof, CompletionAux2, CompletionFp64Aux2,
    CompletionFp64Z26, CompletionZ30, CompletionZ31,
};

#[path = "support/completion.rs"]
mod completion_fixture;
#[path = "support/levels.rs"]
mod levels;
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
    plan_aux_catalog, plan_z_catalog, RealAkitaCompletionHarness, ResponseCatalog,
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
    let pad_cm_b = p.pad_commitment.payload.len() * f_bytes;
    let masked_claims_b = (p.masked_evals.len() + p.masked_auxiliary.len()) * e_bytes;
    let prefix_b = p.masked_prefix_narg.len();
    let sigma_b = p.akita_zk_proof.sigma.cm_t_fm.len() * f_bytes
        + 32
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
const FULL_POOL_THREADS: usize = if option_env!("AKITA_PROFILE_12").is_some() {
    12
} else {
    16
};

#[cfg(feature = "parallel")]
fn verifier_pool_builder(threads: usize) -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(64 * 1024 * 1024)
}

#[derive(Clone, Copy, Debug)]
struct BenchParameters {
    cut_level: u32,
    alpha: u32,
    ring_dim: usize,
    pad_rank: usize,
}

fn bench_case<A: CommitmentConfig<Field = F, ExtField = F>>(
    num_vars: usize,
    num_polys: usize,
    cut_level: u32,
    alpha: u32,
    ring_dim: usize,
    profile_spans: bool,
) {
    #[cfg(feature = "parallel")]
    let verifier_pool = verifier_pool_builder(1).build().unwrap();
    let verify_reps = repetitions("AKITA_ZK_BENCH_VERIFY_REPS", 10);
    let domain = b"akita-zk-standalone-bench";
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let chunk_size = akita_config::unit_onehot_source_chunk_size::<OneHot>().unwrap();
    let chunks_per_poly = (1usize << num_vars) / chunk_size;

    let point: Vec<F> = (0..num_vars)
        .map(|i| F::from_u128_reduced(i as u128 + 3))
        .collect();
    let low_vars = chunk_size.trailing_zeros() as usize;
    let low_weights = akita_params::lagrange_weights(&point[..low_vars]).unwrap();
    let evaluations = low_weights[..num_polys].to_vec();

    // =========================================================================
    // 1. CLEAR AKITA BASELINE (`OneHot`)
    // =========================================================================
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
    levels::schedule("clear", &clear_planned.schedule);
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
                point.clone(),
                evaluations.clone(),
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
                point.clone(),
                evaluations.clone(),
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
    if levels::enabled() {
        let proof = levels::trace("clear_p", || prove_clear(true).0);
        levels::bytes(&[proof.len()]);
        levels::trace("clear_v", verify_clear);
    }
    let (clear_min, clear_median) = min_median((0..verify_reps).map(|_| verify_clear_1()));

    println!("\n=== Standalone Akita Clear vs Akita ZK (num_vars={num_vars}, num_polys={num_polys}, cut={cut_level}, d={ring_dim}, alpha={alpha}) ===");
    println!(
        "  Clear Akita : proof = {:>7} B ({:.2} KiB) | prove min/median = {p_min:.2}/{p_med:.2} ms | verify (1T) min/median = {clear_min:.2}/{clear_median:.2} ms",
        clear_proof.len(), clear_proof.len() as f64 / 1024.0,
    );
    let clear_bytes = clear_proof.len();
    let clear = format!(
        r#"{{"proof_bytes":{clear_bytes},"prove_ms":[{p_min},{p_med}],"verify_1t_ms":[{clear_min},{clear_median}]}}"#
    );
    drop((
        clear_setup,
        clear_backend,
        clear_src,
        clear_verifier,
        clear_proof,
    ));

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
        _,
        _,
        _,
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
            alpha,
            ring_dim,
            pad_rank: if ring_dim == 512 { 2 } else { 3 },
        },
        Some(clear),
        profile_spans,
        |nu_z, nu_aux, l_box, chunking, required| {
            let (cat_z, cat_aux, bits): (ResponseCatalog, _, _) =
                if CompletionZ30::covers_response_box(l_box) {
                    let cat_z = plan_z_catalog::<CompletionZ30>(nu_z, chunking);
                    let cat_aux = if A::recursive_setup_planning() {
                        completion_fixture::plan_offloaded_aux::<_, A>(
                            nu_z, nu_aux, chunking, &cat_z, required,
                        )
                    } else {
                        plan_aux_catalog::<_, A>(nu_z, nu_aux, chunking, &cat_z)
                    };
                    (cat_z.into(), cat_aux, 30)
                } else {
                    let cat_z = plan_z_catalog::<CompletionZ31>(nu_z, chunking);
                    let cat_aux = if A::recursive_setup_planning() {
                        completion_fixture::plan_offloaded_aux::<_, A>(
                            nu_z, nu_aux, chunking, &cat_z, required,
                        )
                    } else {
                        plan_aux_catalog::<_, A>(nu_z, nu_aux, chunking, &cat_z)
                    };
                    (cat_z.into(), cat_aux, 31)
                };
            (
                RealAkitaCompletionHarness::new(nu_z, nu_aux, cat_z, cat_aux),
                bits,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
#[allow(unexpected_cfgs)]
fn bench_zk<
    B,
    E,
    P,
    Cfg,
    Poly,
    S,
    W,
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
    completion: impl FnOnce(
        usize,
        usize,
        u32,
        ChunkedWitnessCfg,
        usize,
    ) -> (RealAkitaCompletionHarness<S, W, A>, u32),
) where
    P: AkitaZkProfile<Field = B, ExtField = E>,
    Cfg: CommitmentConfig<Field = B, ExtField = E>,
    S: CommitmentConfig<Field = B, ExtField = E>,
    W: CommitmentConfig<Field = B, ExtField = E>,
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
        alpha,
        ring_dim,
        pad_rank,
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
    let zk_cfg = AkitaZkConfig::new(cut_level, 7, alpha, ring_dim).unwrap();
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
    levels::schedule("prefix", &zk_schedule);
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

    let pad_params =
        PadCommitmentParams::new(P::MODULUS_PROFILE, ring_dim, pad_rank, &pad_layout).unwrap();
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
    let w_half = 1u128 << (residual_p.geometry().witness_log_basis - 1);
    let t_half = 1u128 << (residual_p.outer_log_basis() - 1);
    let pad_digits = if P::EXT_DEGREE == 2 {
        // Each operand pad has one live digit position per ring.
        wit_layout.pad_len
            - pad_params.num_operand_pads * P::PAD_DIGITS_PER_BASE * P::EXT_DEGREE * 63
    } else {
        wit_layout.pad_len
    };
    let s_priv_l2_sq = (residual_p.w_k_len() as u128) * (w_half * w_half)
        + (residual_p.t_hat_res_len() as u128) * (t_half * t_half)
        + ((residual_p.r_res_len() + pad_digits) as u128) * 64;
    let sigma_params = SigmaParams::from_bounds::<P>(
        wit_layout.n_priv,
        s_priv_l2_sq,
        wit_layout.n_pub,
        if P::EXT_DEGREE == 2 {
            wit_layout.n_pub as u128 * w_half * w_half
        } else {
            0
        },
        f64::from(alpha),
    )
    .unwrap();
    let nu_z = sigma_params.projection_plan.nu_z() as usize;
    let nu_aux = wit_layout.nu_aux;

    let l_box = sigma_params.l_box;
    println!(
        "  Whiteout setup={required}, offload={}",
        A::recursive_setup_planning()
    );
    let (completion, response_bits) = completion(nu_z, nu_aux, l_box, chunking, required);
    if levels::enabled() {
        use akita_types::ImageCompression;
        let n = geometry.commitment_len().unwrap();
        println!(
            "RES {n} {} {}",
            count_compression.payload_len(n).unwrap(),
            count_compression.witness_len(n).unwrap()
        );
        levels::schedule(
            "joint",
            completion
                .cat_aux
                .resolve_selection(completion.selection)
                .unwrap()
                .schedule(),
        );
    }
    let comp_prover_pcs = completion.prover_pcs();
    let comp_verifier_pcs = completion.verifier_pcs();

    let zk_setup_p = ProfileSetup::<B, E, _, D, D1, D2, N, NS>::new(
        pad_setup_p,
        Some(residual_p),
        sigma_params.clone(),
        comp_prover_pcs,
    )
    .unwrap();
    let setup_start = Instant::now();
    let expected_attempts =
        (sigma_params.tau_rej / sigma_params.alpha + 0.5 / sigma_params.alpha.powi(2)).exp();
    let zk_setup_v = ProfileSetup::<B, E, _, D, D1, D2, N, NS>::new_verifier_only(
        zk_setup.expanded.descriptor().setup_seed.clone(),
        pad_params,
        &pad_layout,
        Some((geometry, w_k_len)),
        sigma_params,
        comp_verifier_pcs,
    )
    .unwrap();
    let tail_setup_ms = setup_start.elapsed().as_secs_f64() * 1e3;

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
    drop(prove(seed.wrapping_sub(1), false));
    let (zk_proof, timings, wall) = prove(seed, true);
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

    let verify_proof = |proof: &StandaloneZkOpeningProof<
        B,
        AkitaCompletionCommitment,
        AkitaCompletionProof,
        E,
    >| {
        let statement = make_zk_stmt();
        let start = Instant::now();
        let (result, timings) = measure_verification(|| {
            verify_standalone_zk_opening::<Cfg, _, _, _, _, _, _>(
                domain,
                &zk_verifier,
                statement,
                num_polys,
                &pad_layout,
                &zk_setup_v,
                proof,
                BasisMode::Lagrange,
            )
        });
        result.expect("ZK verify");
        (start.elapsed().as_secs_f64() * 1e3, timings)
    };
    let verify_zk = || verify_proof(&zk_proof);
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

    if levels::enabled() {
        let (p, t, _) = levels::trace("zk_p", || prove(seed, true));
        println!(
            "PROFILE_WIRE {:?} OPEN_NS {}",
            standalone_zk_proof_wire_bytes(&p),
            t.akita_zk.completion.akita_opening_ns
        );
        let c = &p.akita_zk_proof.completion;
        println!(
            "CM {} {}",
            c.root_commitment.cm_z_bytes.len(),
            c.root_commitment.cm_aux_bytes.len()
        );
        // Offload prepends the two setup answers outside the native NARG.
        let answers = if A::recursive_setup_planning() {
            2 * E::DEGREE * B::NUM_BYTES
        } else {
            0
        };
        println!("ANSWERS {answers}");
        levels::bytes(&[
            p.masked_prefix_narg.len(),
            c.opening_proof.proof_bytes.len() - answers,
        ]);
        #[cfg(pc_ranges)]
        {
            use akita_transcript::{new_prover_channel, PrivateProofChannel, ProtocolSiteId};
            let mut groups = std::collections::BTreeMap::<u32, Vec<_>>::new();
            for r in akita_transcript::thread_proof_ranges() {
                if let Some((_, n)) = r.pads {
                    let site = ProtocolSiteId::from_bytes(r.context.site_id);
                    groups
                        .entry(site.level)
                        .or_default()
                        .push((site, vec![E::zero(); n]));
                }
            }
            // Isolate pad addition, allocation and wiping with identical group
            // sizes. The two fresh channels never touch the benchmark proof.
            for rep in 0..5 {
                let mut rng = ChaCha20Rng::from_seed([rep; 32]);
                let mut masked = new_prover_channel(domain);
                let mut clear = new_prover_channel(domain);
                let (mut pads, _) = levels::trace("pad_commit", || {
                    akita_zk::commit_pads(
                        zk_setup_p.pad_setup(),
                        &pad_layout,
                        &mut masked,
                        &mut rng,
                    )
                    .unwrap()
                });
                let mut channel = akita_types::MaskedProverChannel::new(&mut masked, &mut pads);
                for (&level, rows) in &mut groups {
                    let start = levels::cpu_us();
                    for (site, values) in &mut *rows {
                        PrivateProofChannel::<B>::exchange_private_extension_group(
                            &mut channel,
                            *site,
                            values,
                        )
                        .unwrap();
                    }
                    let middle = levels::cpu_us();
                    for (site, values) in &mut *rows {
                        akita_transcript::exchange_extension_group::<B, E, _>(
                            &mut clear, *site, values,
                        )
                        .unwrap();
                    }
                    println!(
                        "MASK {level} {} {}",
                        middle - start,
                        levels::cpu_us() - middle
                    );
                }
            }
        }
        levels::trace("zk_v", || verify_proof(&p));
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
        r#""num_vars":{num_vars},"num_polys":{num_polys},"cut":{cut_level},"ring_dim":{ring_dim},"alpha":{alpha},"pad_rank":{pad_rank},"field_bits":{D}"#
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
        alpha: 8,
        ring_dim: 256,
        pad_rank: 5,
    };
    println!("\n=== Standalone Akita ZK Q64Ext2Profile (num_vars={NUM_VARS}, num_polys=1, {params:?}) ===");
    bench_zk::<
        _,
        _,
        Q64Ext2Profile,
        BenchZkDense64,
        _,
        CompletionFp64Z26,
        CompletionFp64Z26,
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
        |nu_z, nu_aux, l_box, chunking, _| {
            let response_max = CompletionFp64Z26::committed_source_contract()
                .unwrap()
                .declared_bounds()
                .1
                .unwrap();
            assert!(u128::from(l_box) <= response_max);
            let cat_z = plan_z_catalog::<CompletionFp64Z26>(nu_z, chunking);
            let cat_aux = plan_aux_catalog(nu_z, nu_aux, chunking, &cat_z);
            (
                RealAkitaCompletionHarness::new(nu_z, nu_aux, ResponseCatalog::Z30(cat_z), cat_aux),
                26,
            )
        },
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
            if std::env::var_os("AKITA_JOLT_SHAPE").is_some() {
                levels::jolt();
                return;
            }
            let profile_spans = std::env::var("AKITA_ZK_BENCH_SPANS").as_deref() == Ok("1");
            if let Ok(mode) = std::env::var("AKITA_ZK_BENCH_TAIL") {
                match mode.as_str() {
                    "direct" => bench_case::<CompletionAux2>(18, 2, 2, 16, 256, false),
                    "offload" => bench_case::<
                        akita_config::RecursiveCommitmentConfig<CompletionAux2>,
                    >(18, 2, 2, 16, 256, false),
                    _ => panic!("expected direct or offload"),
                }
                return;
            }
            bench_case::<CompletionAux2>(16, 2, 2, 16, 256, profile_spans);
            if profile_spans {
                bench_q64_spans();
            }
            bench_case::<CompletionAux2>(18, 2, 2, 16, 256, false);
            if std::env::var_os("AKITA_ZK_BENCH_CUT2_ONLY").is_none() {
                bench_case::<CompletionAux2>(18, 2, 3, 24, 256, false);
                bench_case::<CompletionAux2>(18, 2, 4, 32, 256, false);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
