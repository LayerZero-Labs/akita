//! Standalone Clear Akita vs Whiteout ZK Polynomial Opening Benchmark (`#[ignore]`).
//!
//! Run in release mode:
//! ```bash
//! cargo test -p akita-whiteout --test standalone_bench --release -- --ignored --nocapture
//! ```
//!
//! Measures real Clear Akita (`OneHot`) vs Whiteout ZK (`TestZkOneHot` +
//! `TwoLevelBinaryCompression` + `WhiteoutBackend` + real clear Akita
//! multi-group `CompletionI16` completion):
//! - Proof size in bytes (Clear vs Whiteout ZK with component breakdown),
//! - Prover wall time (with per-stage breakdown: pad commit, masked prefix,
//!   Σ-protocol + attempts, completion root commit, projection, product sumcheck,
//!   linear weights, fused sumcheck, clear Akita opening),
//! - Single-threaded verifier wall time (Clear vs Whiteout ZK).

use std::sync::Arc;
use std::time::Instant;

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
use akita_prover::SelectedProverOpeningData;
use akita_types::{GroupBatchStatement, MaskedOpeningClaims, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use akita_whiteout::backend::{
    prove_standalone_zk_opening, verify_standalone_zk_opening, StandaloneZkOpeningProof,
    WhiteoutSetup,
};
use akita_whiteout::completion::{
    AkitaCompletionCommitment, AkitaCompletionHint, AkitaCompletionProof, AkitaCompletionProver,
    AkitaCompletionVerifier, CompletionI16,
};
use akita_whiteout::pad_commit::PadCommitmentSetup;
use akita_whiteout::sigma::{
    FirstMessageCommitSetup, ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout,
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
        "bench_zk_onehot_whiteout"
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
    let sigma_b = p.whiteout_proof.sigma.cm_t_d.len() * f_bytes
        + 32
        + usize::from(p.whiteout_proof.sigma.rho_pow_nonce.is_some()) * 8;
    let c = &p.whiteout_proof.completion;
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
    let proj_and_sc_b =
        c.packed_projection.len() + prod_sc_b + fused_sc_b + pow_nonces_b + 2 * f_bytes;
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

fn bench_case(num_vars: usize, num_polys: usize, cut_level: u32, alpha: f64, ring_dim: usize) {
    let domain = b"akita-whiteout-standalone-bench";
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

    let clear_statement = GroupBatchStatement::new(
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
    #[cfg(feature = "parallel")]
    let verifier_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(64 * 1024 * 1024)
        .build()
        .unwrap();
    let verify_clear = || {
        let t_clear_v = Instant::now();
        clear_verifier
            .batched_verify(
                &clear_proof,
                domain,
                clear_statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
            .expect("clear batched_verify");
        t_clear_v.elapsed().as_secs_f64() * 1e3
    };
    #[cfg(feature = "parallel")]
    let clear_verify_ms = verifier_pool.install(verify_clear);
    #[cfg(not(feature = "parallel"))]
    let clear_verify_ms = verify_clear();

    // =========================================================================
    // 2. WHITEOUT ZK (`BenchZkOneHot` + `WhiteoutBackend` + Clear Completion)
    // =========================================================================
    let zk_policy = policy_of::<BenchZkOneHot>(chunking);
    let zk_contract = BenchZkOneHot::committed_source_contract().unwrap();
    let zk_cfg = WhiteoutConfig::new(cut_level, 7, 80, ring_dim).unwrap();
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
    let zk_opening = SelectedProverOpeningData::from_committed_claims::<BenchZkOneHot>(
        OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            point.clone(),
            evaluations.clone(),
            zk_commit.committed_group.clone(),
        )
        .unwrap()])
        .unwrap(),
        vec![zk_commit.private_handle],
        &zk_catalog,
    )
    .unwrap();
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
    let zk_verifier = zk_scheme
        .verifier(zk_scheme.setup_verifier(&zk_setup).unwrap())
        .unwrap();

    let admitted = AdmittedZkSchedule::new(
        zk_resolved.schedule(),
        zk_contract,
        BenchZkOneHot::EXT_DEGREE,
    )
    .unwrap();
    let geometry = ResidualGeometry::new(admitted, <F as CanonicalEncoding>::MODULUS_BITS).unwrap();
    let w_k_len = zk_resolved.schedule().recursive_folds[cut_level as usize - 1].output_witness_len;
    let anchor_p =
        ResidualAnchorSetup::<F>::new(geometry.clone(), &zk_setup.expanded, w_k_len, [0xa1u8; 32])
            .unwrap();
    let anchor_v =
        ResidualAnchorSetup::<F>::new(geometry, &zk_setup.expanded, w_k_len, [0xa1u8; 32]).unwrap();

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
            anchor_p.u_a_compression(),
            BasisMode::Lagrange,
        )
        .unwrap();
    let mut shape = OperandShapeDomain::new(count_view.used());
    count_layout.shape(&mut shape).unwrap();
    let pad_layout = shape.layout().unwrap();

    let rank_p = if ring_dim == 512 { 2 } else { 3 };
    let pad_setup_p =
        PadCommitmentSetup::<F>::for_layout([0xa2u8; 32], ring_dim, rank_p, &pad_layout).unwrap();
    let pad_setup_v =
        PadCommitmentSetup::<F>::for_layout([0xa2u8; 32], ring_dim, rank_p, &pad_layout).unwrap();
    let v_len = SigmaWitnessLayout::compute_v_len(Some(&anchor_p), &pad_setup_p);
    let first_msg = FirstMessageCommitSetup::<F>::new([0xa3u8; 32], v_len).unwrap();
    let wit_layout =
        SigmaWitnessLayout::compute(Some(&anchor_p), &pad_setup_p, &first_msg).unwrap();
    let w_half = 1u128 << (anchor_p.geometry().witness_log_basis - 1);
    let t_half = 1u128 << (anchor_p.outer_log_basis() - 1);
    let s_priv_l2_sq = (anchor_p.w_k_len() as u128) * (w_half * w_half)
        + (anchor_p.t_hat_a_len() as u128) * (t_half * t_half)
        + ((anchor_p.r_a_len() + wit_layout.pad_len) as u128) * 64;
    let sigma_params = SigmaParams::from_bounds(
        wit_layout.n_priv,
        s_priv_l2_sq,
        wit_layout.n_pub,
        0,
        alpha,
        [0xa3u8; 32],
    )
    .unwrap();
    let nu_z = sigma_params.projection_plan.nu_z() as usize;
    let nu_aux = wit_layout.nu_aux;

    // Build real clear Akita completion PCS for (nu_z, nu_aux).
    let comp_policy = policy_of::<CompletionI16>(chunking);
    let comp_contract = CompletionI16::committed_source_contract().unwrap();
    let pre_layout = PolynomialGroupLayout::new(nu_z, 2);
    let pre_planned = find_schedule(
        &ScheduleLookupKey::single(pre_layout),
        comp_contract,
        &[],
        &comp_policy,
        CompletionI16::ring_challenge_config,
    )
    .unwrap();
    let pre_profile = pre_planned.schedule.root.params.own_group().profile;
    let pre_profiles = CommittedGroupBatchProfile::from_profiles(vec![pre_profile]).unwrap();
    let joint_planned = find_schedule(
        &ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: PolynomialGroupLayout::new(nu_aux, 1),
            precommitteds: vec![pre_profile],
        },
        comp_contract,
        &[comp_contract],
        &comp_policy,
        CompletionI16::ring_challenge_config,
    )
    .unwrap();
    let final_profile = joint_planned.schedule.root.params.own_group().profile;
    let joint_profiles =
        CommittedGroupBatchProfile::from_profiles(vec![pre_profile, final_profile]).unwrap();
    let comp_catalog = TrustedScheduleCatalog::<CompletionI16>::try_from_rows(
        [
            (pre_profiles, pre_planned.schedule),
            (joint_profiles, joint_planned.schedule.clone()),
        ],
        chunking,
    )
    .unwrap();
    let comp_scheme = AkitaCommitmentScheme::<CompletionI16>::new(comp_catalog.clone());
    let comp_setup = comp_scheme.setup_prover(nu_z.max(nu_aux), 3).unwrap();
    let comp_backend = CpuBackend::<F, F>::new(comp_setup.expanded.clone()).unwrap();
    let joint_opening_layout = akita_params::OpeningClaimsLayout::from_groups(vec![
        pre_layout,
        PolynomialGroupLayout::new(nu_aux, 1),
    ])
    .unwrap();
    let comp_prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
        &joint_planned.schedule,
        &joint_opening_layout,
    )
    .unwrap();
    let comp_prefixes = comp_backend
        .import_setup_prefixes(&comp_setup.prefix_slots, &comp_prefix_ids)
        .unwrap();
    let comp_verifier = Arc::new(
        comp_scheme
            .verifier(comp_scheme.setup_verifier(&comp_setup).unwrap())
            .unwrap(),
    );

    let comp_cat_clone = comp_catalog.clone();
    let comp_backend_ref = &comp_backend;
    let comp_prover_pcs = AkitaCompletionProver::new(
        Arc::clone(&comp_verifier),
        comp_setup.expanded.descriptor().clone(),
        comp_catalog,
        &comp_backend,
        &comp_prefixes,
        move |z_lo, z_hi, aux, nz, na| {
            let src_z = comp_backend_ref.import_source(vec![
                SignedBlockPoly::i16(z_lo, nz)?,
                SignedBlockPoly::i16(z_hi, nz)?,
            ])?;
            let out_z = comp_backend_ref.commit(
                &comp_cat_clone,
                &src_z,
                GroupContext::scheduler_without_precommitted_groups(),
            )?;
            let pre_p =
                PrecommittedGroupProfiles::from_profiles(vec![*out_z.committed_group.profile()])?;
            let src_aux = comp_backend_ref.import_source(vec![SignedBlockPoly::i8(aux, na)?])?;
            let out_aux = comp_backend_ref.commit(
                &comp_cat_clone,
                &src_aux,
                GroupContext::scheduler_with_precommitted_groups(&pre_p),
            )?;
            Ok(AkitaCompletionHint {
                cm_z: out_z.committed_group,
                handle_z: out_z.private_handle,
                cm_aux: out_aux.committed_group,
                handle_aux: out_aux.private_handle,
            })
        },
    );
    let comp_verifier_pcs = AkitaCompletionVerifier::new(Arc::clone(&comp_verifier));

    let wo_setup_p = WhiteoutSetup::new(
        pad_setup_p,
        Some(anchor_p),
        sigma_params.clone(),
        comp_prover_pcs,
    )
    .unwrap();
    let wo_setup_v =
        WhiteoutSetup::new(pad_setup_v, Some(anchor_v), sigma_params, comp_verifier_pcs).unwrap();

    let mut rng = ChaCha20Rng::from_seed([0xa4u8; 32]);
    let t_zk_p = Instant::now();
    let (zk_proof, timings) = prove_standalone_zk_opening::<BenchZkOneHot, _, _, _>(
        domain,
        zk_setup.expanded.descriptor(),
        &zk_catalog,
        &zk_verifier,
        &zk_backend,
        &zk_prefixes,
        zk_opening,
        make_zk_stmt(),
        &evaluations,
        &pad_layout,
        &wo_setup_p,
        BasisMode::Lagrange,
        &mut rng,
    )
    .expect("ZK prove");
    let zk_prove_ms = t_zk_p.elapsed().as_secs_f64() * 1e3;

    let verify_zk = || {
        let t_zk_v = Instant::now();
        verify_standalone_zk_opening::<BenchZkOneHot, _>(
            domain,
            &zk_verifier,
            make_zk_stmt(),
            num_polys,
            &pad_layout,
            &wo_setup_v,
            &zk_proof,
            BasisMode::Lagrange,
        )
        .expect("ZK verify");
        t_zk_v.elapsed().as_secs_f64() * 1e3
    };
    #[cfg(feature = "parallel")]
    let zk_verify_ms = verifier_pool.install(verify_zk);
    #[cfg(not(feature = "parallel"))]
    let zk_verify_ms = verify_zk();

    let (zk_total_b, pad_b, prefix_b, sigma_b, proj_sc_b, comp_akita_b) =
        standalone_zk_proof_wire_bytes(&zk_proof);

    println!("\n=== Standalone Akita Clear vs Whiteout ZK (num_vars={num_vars}, num_polys={num_polys}, cut={cut_level}, d={ring_dim}, alpha={alpha}) ===");
    println!(
        "  Witness sizes: N_z={} (nu_z={nu_z}), N_aux={} (nu_aux={nu_aux}), pads={}, const_ops={}",
        wit_layout.n_z,
        wit_layout.n_aux,
        pad_layout.num_pads,
        pad_layout.operand_pads.len(),
    );
    println!(
        "  Clear Akita : proof = {:>7} B ({:.2} KiB) | prove = {:>8.2} ms | verify (1T) = {:>6.2} ms",
        clear_proof.len(),
        clear_proof.len() as f64 / 1024.0,
        clear_prove_ms,
        clear_verify_ms,
    );
    println!(
        "  Whiteout ZK : proof = {:>7} B ({:.2} KiB) | prove = {:>8.2} ms | verify (1T) = {:>6.2} ms",
        zk_total_b,
        zk_total_b as f64 / 1024.0,
        zk_prove_ms,
        zk_verify_ms,
    );
    println!(
        "    ZK proof breakdown : pad_cm+masked={} B, prefix_narg={} B, sigma={} B, proj+sumchecks={} B, completion_akita={} B",
        pad_b, prefix_b, sigma_b, proj_sc_b, comp_akita_b
    );
    println!(
        "    ZK prover stages   : pad_commit={:.2} ms | masked_prefix={:.2} ms | sigma ({} att)={:.2} ms | comp_commit={:.2} ms | proj={:.2} ms | prod_sc={:.2} ms | lin_w={:.2} ms | fused_sc={:.2} ms | akita_open={:.2} ms",
        timings.pad_commit_ns as f64 / 1e6,
        timings.masked_prefix_ns as f64 / 1e6,
        timings.whiteout.sigma_attempts,
        timings.whiteout.sigma_ns as f64 / 1e6,
        timings.whiteout.completion.commit_ns as f64 / 1e6,
        timings.whiteout.completion.projection_ns as f64 / 1e6,
        timings.whiteout.completion.product_sumcheck_ns as f64 / 1e6,
        timings.whiteout.completion.linear_weights_ns as f64 / 1e6,
        timings.whiteout.completion.fused_sumcheck_ns as f64 / 1e6,
        timings.whiteout.completion.akita_opening_ns as f64 / 1e6,
    );
}

#[test]
#[ignore = "release benchmark comparing standalone Clear Akita vs Whiteout ZK"]
fn bench_standalone_clear_vs_whiteout_zk() {
    run_benchmark();
}

pub(crate) fn run_benchmark() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            bench_case(16, 2, 2, 16.0, 256);
            bench_case(18, 2, 2, 16.0, 256);
        })
        .unwrap()
        .join()
        .unwrap();
}
