//! Standalone Clear Akita vs Akita ZK Polynomial Opening Benchmark (`#[ignore]`).
//!
//! Run in release mode:
//! ```bash
//! cargo test -p akita-zk --test standalone_bench --release -- --ignored --nocapture
//! ```
//!
//! Measures real Clear Akita (`OneHot`) vs Akita ZK (`TestZkOneHot` +
//! `TwoLevelBinaryCompression` + `AkitaZkBackend` + real clear Akita
//! multi-group completion):
//! - Proof size in bytes (Clear vs Akita ZK with component breakdown),
//! - Prover wall time (with per-stage breakdown: pad commit, masked prefix,
//!   Σ-protocol + attempts, completion root commit, projection, product sumcheck,
//!   linear weights, fused sumcheck, clear Akita opening),
//! - Single-threaded verifier wall time for both proofs and parallel Akita ZK verification.

use akita_zk::Q128Profile;
use std::{sync::Arc, time::Instant};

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
use akita_planner::{find_schedule, find_zk_schedule};
use akita_prover::SelectedProverOpeningData;
use akita_types::{
    AkitaExpandedSetup, GroupBatchStatement, MaskedOpeningClaims, OpeningClaims,
    PolynomialGroupClaims,
};
use akita_verifier::{AkitaVerifier, SetupMode, SetupPolicy};
use akita_zk::backend::{
    measure_verification, prove_standalone_zk_opening, verify_standalone_zk_opening, AkitaZkSetup,
    AkitaZkVerifyTimingsNs, StandaloneZkOpeningProof,
};
use akita_zk::completion::{
    AkitaCompletionCommitment, AkitaCompletionProof, CompletionZ30, CompletionZ31,
};

#[path = "support/completion.rs"]
mod completion_fixture;
use akita_zk::sigma::{
    FirstMessageCommitSetup, ResidualCommitmentSetup, SigmaParams, SigmaWitnessLayout,
    FIRST_MSG_SLICES,
};
use akita_zk::{
    required_zk_shared_matrix_elements, PadCommitmentParams, PadCommitmentSetup,
    TwoLevelBinaryCompression,
};
use completion_fixture::{
    plan_aux_catalog, plan_z_catalog, RealAkitaCompletionHarness, ResponseCatalog,
};
use jolt_field::{CanonicalEncoding, Prime128Offset6A23801F as F, Zero};
use jolt_zk::masking::{AffineRow, CommittedPadsView, OperandShapeDomain, PadIndex};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

#[derive(Clone, Copy, Debug)]
struct BenchZkOneHot;

impl CommitmentConfig for BenchZkOneHot {
    type Field = F;
    type ExtField = F;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        OneHot::RING_DIMENSION_SCHEDULE;
    const EXT_DEGREE: usize = OneHot::EXT_DEGREE;
    const IS_ZK: bool = true;

    fn schedule_family_name() -> &'static str {
        "bench_zk_onehot"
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

/// Measure canonical wire byte length of a `StandaloneZkOpeningProof` (exact
/// field elements * 16 bytes + raw byte buffers + nonces, zero JSON overhead).
fn standalone_zk_proof_wire_bytes(
    p: &StandaloneZkOpeningProof<F, AkitaCompletionCommitment, AkitaCompletionProof>,
) -> (usize, usize, usize, usize, usize, usize) {
    let f_bytes = 16usize;
    let pad_cm_b = p.pad_commitment.payload.len() * f_bytes;
    let masked_claims_b = (p.masked_evals.len() + p.masked_auxiliary.len()) * f_bytes;
    let prefix_b = p.masked_prefix_narg.len();
    let sigma_b = p.akita_zk_proof.sigma.cm_t_fm.len() * f_bytes
        + 32
        + usize::from(p.akita_zk_proof.sigma.rho_pow_nonce.is_some()) * 8;
    let c = &p.akita_zk_proof.completion;
    let prod_sc_b = c.product_sumcheck.as_ref().map_or(0, |(_, sc)| {
        f_bytes
            + sc.round_polys.len() * 2 * f_bytes
            + sc.round_nonces.iter().filter(|n| n.is_some()).count() * 8
            + 3 * f_bytes
    });
    let fused_sc_b = c.fused_sumcheck.round_polys.len() * 3 * f_bytes
        + c.fused_sumcheck
            .round_nonces
            .iter()
            .filter(|n| n.is_some())
            .count()
            * 8
        + 2 * f_bytes;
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

fn report_verification(threads: usize, samples: &[(f64, AkitaZkVerifyTimingsNs)]) {
    let (min, median) = min_median(samples.iter().map(|sample| sample.0));
    println!("    ZK verify ({threads}T) min/median: {min:.2}/{median:.2} ms");
    let (min, median) = min_median(samples.iter().map(|(_, t)| {
        (t.sigma_verify
            + t.projection
            + t.product_sumcheck
            + t.fused_sumcheck
            + t.completion_opening) as f64
            / 1e6
    }));
    println!("    ZK tail verify ({threads}T) min/median: {min:.3}/{median:.3} ms");
    type Phase = (&'static str, fn(&AkitaZkVerifyTimingsNs) -> u64);
    let phases: [Phase; 9] = [
        ("pad_check", |t| t.pad_check),
        ("masked_prefix", |t| t.masked_prefix),
        ("sigma_verify", |t| t.sigma_verify),
        ("projection", |t| t.projection),
        ("product_sumcheck", |t| t.product_sumcheck),
        ("fused_sumcheck", |t| t.fused_sumcheck),
        ("matrix_scan", |t| t.matrix_scan),
        ("pad_adjoint_eval", |t| t.pad_adjoint_eval),
        ("completion_opening", |t| t.completion_opening),
    ];
    print!("    Verifier phases ({threads}T min/median ms)");
    for (name, phase) in phases {
        let (min, median) = min_median(samples.iter().map(|sample| phase(&sample.1) as f64 / 1e6));
        print!(" | {name}={min:.3}/{median:.3}");
    }
    println!();
}

fn bench_case(num_vars: usize, num_polys: usize, cut_level: u32, alpha: u32, ring_dim: usize) {
    #[cfg(feature = "parallel")]
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(64 * 1024 * 1024)
            .build()
            .unwrap()
    };
    #[cfg(feature = "parallel")]
    let (verifier_pool, verifier_pool_16) = (pool(1), pool(16));
    let verify_reps = repetitions("AKITA_ZK_BENCH_VERIFY_REPS", 10);
    let prove_reps = repetitions("AKITA_ZK_BENCH_PROVE_REPS", 3);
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
    let clear_opening = SelectedProverOpeningData::from_committed_claims::<OneHot>(
        OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            point.clone(),
            evaluations.clone(),
            clear_commit.committed_group.clone(),
        )
        .unwrap()])
        .unwrap(),
        vec![clear_commit.private_handle],
        &clear_catalog,
    )
    .unwrap();
    let clear_selection = clear_opening.selection();
    let clear_verifier = clear_scheme
        .verifier(clear_scheme.setup_verifier(&clear_setup).unwrap())
        .unwrap();

    let t_clear_p = Instant::now();
    let clear_proof = clear_scheme
        .batched_prove(
            &clear_setup,
            clear_opening,
            &clear_backend,
            domain,
            BasisMode::Lagrange,
        )
        .expect("clear batched_prove");
    let clear_prove_ms = t_clear_p.elapsed().as_secs_f64() * 1e3;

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
    let (clear_min, clear_median) = min_median((0..verify_reps).map(|_| verify_clear_1()));

    // =========================================================================
    // 2. AKITA ZK (`BenchZkOneHot` + `AkitaZkBackend` + Clear Completion)
    // =========================================================================
    let zk_policy = policy_of::<BenchZkOneHot>(chunking);
    let zk_contract = BenchZkOneHot::committed_source_contract().unwrap();
    let zk_cfg = AkitaZkConfig::new(cut_level, 7, alpha, ring_dim).unwrap();
    let zk_planned = find_zk_schedule(
        &clear_key,
        zk_contract,
        &[],
        &zk_policy,
        BenchZkOneHot::ring_challenge_config,
        ZkOpeningSchedule::from_config(zk_cfg),
    )
    .expect("plan ZK schedule");
    let zk_schedule = zk_planned.schedule;
    let zk_profiles = CommittedGroupBatchProfile::from_profiles(vec![
        zk_schedule.root.params.own_group().profile,
    ])
    .unwrap();
    let zk_catalog = TrustedScheduleCatalog::<BenchZkOneHot>::try_from_rows(
        [(zk_profiles, zk_schedule.clone())],
        chunking,
    )
    .unwrap();
    let zk_scheme = AkitaCommitmentScheme::<BenchZkOneHot>::new(zk_catalog.clone());
    let zk_setup = zk_scheme.setup_prover(num_vars, num_polys).unwrap();
    let zk_backend = CpuBackend::<F, F>::new(zk_setup.expanded.clone()).unwrap();
    let zk_polys = (0..num_polys)
        .map(|p| OneHotPoly::<F, u8>::new(chunk_size, vec![Some(p as u8); chunks_per_poly]))
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let zk_src = zk_backend.import_source(zk_polys).unwrap();
    let zk_commit = zk_backend
        .commit(
            &zk_catalog,
            &zk_src,
            GroupContext::scheduler_without_precommitted_groups(),
        )
        .unwrap();
    let make_zk_opening = || {
        SelectedProverOpeningData::from_committed_claims::<BenchZkOneHot>(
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

    let admitted = AdmittedZkSchedule::new(
        zk_resolved.schedule(),
        zk_contract,
        BenchZkOneHot::EXT_DEGREE,
    )
    .unwrap();
    let geometry = ResidualGeometry::new(admitted, <F as CanonicalEncoding>::MODULUS_BITS).unwrap();
    let w_k_len = zk_resolved.schedule().recursive_folds[cut_level as usize - 1].output_witness_len;
    let count_compression = TwoLevelBinaryCompression::<_>::from_expanded(
        Arc::clone(&zk_setup.expanded),
        geometry.commitment_len().unwrap(),
    )
    .unwrap();

    let make_zk_stmt = || {
        GroupBatchStatement::new(
            zk_selection,
            OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![F::zero(); num_polys],
                &zk_commit.committed_group,
            )
            .unwrap()])
            .unwrap(),
        )
        .unwrap()
    };

    let mut count_view = CommittedPadsView::counting();
    let _ = count_view.take(num_polys).unwrap();
    let placeholder: MaskedOpeningClaims<F> = (0..num_polys)
        .map(|i| AffineRow::masked(F::zero(), PadIndex(i)))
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

    let rank_p = if ring_dim == 512 { 2 } else { 3 };
    let pad_params = PadCommitmentParams::new(
        akita_params::SisModulusProfileId::Q128Offset6A23801F,
        ring_dim,
        rank_p,
        &pad_layout,
    )
    .unwrap();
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
    let first_msg = FirstMessageCommitSetup::<_, 128, 32, 16, 6, FIRST_MSG_SLICES>::from_expanded(
        expanded,
        first_msg_len,
    )
    .unwrap();
    let wit_layout =
        SigmaWitnessLayout::compute(Some(&residual_p), &pad_setup_p, &first_msg).unwrap();
    let w_half = 1u128 << (residual_p.geometry().witness_log_basis - 1);
    let t_half = 1u128 << (residual_p.outer_log_basis() - 1);
    let s_priv_l2_sq = (residual_p.w_k_len() as u128) * (w_half * w_half)
        + (residual_p.t_hat_res_len() as u128) * (t_half * t_half)
        + ((residual_p.r_res_len() + wit_layout.pad_len) as u128) * 64;
    let sigma_params = SigmaParams::from_bounds::<Q128Profile>(
        wit_layout.n_priv,
        s_priv_l2_sq,
        wit_layout.n_pub,
        0,
        f64::from(alpha),
    )
    .unwrap();
    let nu_z = sigma_params.projection_plan.nu_z() as usize;
    let nu_aux = wit_layout.nu_aux;

    let l_box = sigma_params.l_box;
    let narrow_response = CompletionZ30::covers_response_box(l_box);
    let (cat_z, cat_aux): (ResponseCatalog, _) = if narrow_response {
        let cat_z = plan_z_catalog::<CompletionZ30>(nu_z, chunking);
        let cat_aux =
            plan_aux_catalog::<_, akita_zk::CompletionAux2>(nu_z, nu_aux, chunking, &cat_z);
        (cat_z.into(), cat_aux)
    } else {
        let cat_z = plan_z_catalog::<CompletionZ31>(nu_z, chunking);
        let cat_aux =
            plan_aux_catalog::<_, akita_zk::CompletionAux2>(nu_z, nu_aux, chunking, &cat_z);
        (cat_z.into(), cat_aux)
    };
    let completion = RealAkitaCompletionHarness::new(nu_z, nu_aux, cat_z, cat_aux);
    let comp_prover_pcs = completion.prover_pcs();
    let comp_verifier_pcs = completion.verifier_pcs();

    let zk_setup_p = AkitaZkSetup::<Q128Profile, _>::new(
        pad_setup_p,
        Some(residual_p),
        sigma_params.clone(),
        comp_prover_pcs,
    )
    .unwrap();
    let setup_start = Instant::now();
    let expected_attempts =
        (sigma_params.tau_rej / sigma_params.alpha + 0.5 / sigma_params.alpha.powi(2)).exp();
    let zk_setup_v = AkitaZkSetup::<Q128Profile, _>::new_verifier_only(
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
    let prove = |seed| {
        let opening = make_zk_opening();
        let statement = make_zk_stmt();
        let mut rng = ChaCha20Rng::from_seed([seed; 32]);
        let start = Instant::now();
        let (proof, timings) =
            prove_standalone_zk_opening::<BenchZkOneHot, _, _, _, _, _, _, _, _>(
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
        (proof, timings, start.elapsed().as_secs_f64() * 1e3)
    };
    let (zk_proof, timings, zk_prove_ms) = prove(0xa4);
    let mut attempts = vec![timings.akita_zk.sigma_attempts];
    for rep in 1..prove_reps {
        attempts.push(
            prove(0xa4u8.wrapping_add(rep as u8))
                .1
                .akita_zk
                .sigma_attempts,
        );
    }

    let verify_zk = || {
        let statement = make_zk_stmt();
        let start = Instant::now();
        let (result, timings) = measure_verification(|| {
            verify_standalone_zk_opening::<BenchZkOneHot, _, _, _, _, _, _>(
                domain,
                &zk_verifier,
                statement,
                num_polys,
                &pad_layout,
                &zk_setup_v,
                &zk_proof,
                BasisMode::Lagrange,
            )
        });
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
    let verify_16 = || verifier_pool_16.install(verify_zk);
    verify_1();
    #[cfg(feature = "parallel")]
    verify_16();
    let mut verify_samples_1 = Vec::with_capacity(verify_reps);
    #[cfg(feature = "parallel")]
    let mut verify_samples_16 = Vec::with_capacity(verify_reps);
    for _rep in 0..verify_reps {
        #[cfg(feature = "parallel")]
        if _rep % 2 == 1 {
            verify_samples_16.push(verify_16());
        }
        verify_samples_1.push(verify_1());
        #[cfg(feature = "parallel")]
        if _rep % 2 == 0 {
            verify_samples_16.push(verify_16());
        }
    }

    let (zk_total_b, pad_b, prefix_b, sigma_b, proj_sc_b, comp_akita_b) =
        standalone_zk_proof_wire_bytes(&zk_proof);

    println!("\n=== Standalone Akita Clear vs Akita ZK (num_vars={num_vars}, num_polys={num_polys}, cut={cut_level}, d={ring_dim}, alpha={alpha}) ===");
    println!(
        "  Witness sizes: w_k={w_k_len}, N_z={} (nu_z={nu_z}), N_aux={} (nu_aux={nu_aux}), pads={}, const_ops={}",
        wit_layout.n_z,
        wit_layout.n_aux,
        pad_layout.num_pads,
        pad_layout.operand_pads.len(),
    );
    println!(
        "  Clear Akita : proof = {:>7} B ({:.2} KiB) | prove = {:>8.2} ms | verify (1T) min/median = {clear_min:.2}/{clear_median:.2} ms",
        clear_proof.len(),
        clear_proof.len() as f64 / 1024.0,
        clear_prove_ms,
    );
    println!(
        "  Akita ZK : proof = {:>7} B ({:.2} KiB) | prove = {:>8.2} ms",
        zk_total_b,
        zk_total_b as f64 / 1024.0,
        zk_prove_ms,
    );
    report_verification(1, &verify_samples_1);
    #[cfg(feature = "parallel")]
    report_verification(16, &verify_samples_16);
    let response_bits = if narrow_response { 30 } else { 31 };
    println!("    Completion response: signed {response_bits} bits, L_box={l_box}");
    println!("    Sigma attempts: expected {expected_attempts:.3}, observed {attempts:?}");
    println!("    Verifier-only tail setup: {tail_setup_ms:.2} ms");
    let sigma = timings.akita_zk.sigma;
    println!("    Sigma subphases (ms, sampler phases summed across workers): coins={:.2} | cdt={:.2} | exp={:.2} | map={:.2} | quadratic={:.2} | bin={:.2} | commit={:.2} | response={:.2}",
        sigma.coins_ns as f64 / 1e6, sigma.cdt_ns as f64 / 1e6, sigma.exp_ns as f64 / 1e6,
        sigma.map_ns as f64 / 1e6, sigma.quadratic_ns as f64 / 1e6, sigma.bin_ns as f64 / 1e6,
        sigma.commit_ns as f64 / 1e6, sigma.response_ns as f64 / 1e6,
    );
    println!(
        "    ZK proof breakdown : pad_cm+masked={} B, prefix_narg={} B, sigma={} B, proj+sumchecks={} B, completion_akita={} B",
        pad_b, prefix_b, sigma_b, proj_sc_b, comp_akita_b
    );
    println!(
        "    ZK prover stages   : pad_commit={:.2} ms | masked_prefix={:.2} ms | sigma ({} att)={:.2} ms | comp_commit={:.2} ms | proj={:.2} ms | prod_sc={:.2} ms | lin_w={:.2} ms | fused_sc={:.2} ms | akita_open={:.2} ms",
        timings.pad_commit_ns as f64 / 1e6,
        timings.masked_prefix_ns as f64 / 1e6,
        timings.akita_zk.sigma_attempts,
        timings.akita_zk.sigma_ns as f64 / 1e6,
        timings.akita_zk.completion.commit_ns as f64 / 1e6,
        timings.akita_zk.completion.projection_ns as f64 / 1e6,
        timings.akita_zk.completion.product_sumcheck_ns as f64 / 1e6,
        timings.akita_zk.completion.linear_weights_ns as f64 / 1e6,
        timings.akita_zk.completion.fused_sumcheck_ns as f64 / 1e6,
        timings.akita_zk.completion.akita_opening_ns as f64 / 1e6,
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
            bench_case(16, 2, 2, 16, 256);
            bench_case(18, 2, 2, 16, 256);
            if std::env::var_os("AKITA_ZK_BENCH_CUT2_ONLY").is_none() {
                bench_case(18, 2, 3, 24, 256);
                bench_case(18, 2, 4, 32, 256);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
