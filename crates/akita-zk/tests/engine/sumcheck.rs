use akita_algebra::poly::multilinear_eval;
use akita_error::AkitaError;
use akita_projection::Projection;
use akita_projection::ProjectionPlan;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_zk::*;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

#[test]
fn suffix_eq_mle_matches_brute_force_every_active_len() {
    let num_vars = 6usize;
    let domain = 1usize << num_vars;
    let tau: Vec<F> = (0..num_vars)
        .map(|i| F::from_u64(17 + i as u64 * 13))
        .collect();
    let r: Vec<F> = (0..num_vars)
        .map(|i| F::from_u64(31 + i as u64 * 29))
        .collect();
    let eq_tau = eq_table_le(&tau);
    let eq_r = eq_table_le(&r);

    for active_len in 0..=domain {
        let brute: F = (active_len..domain).fold(F::zero(), |acc, j| acc + eq_tau[j] * eq_r[j]);
        let fast = eval_suffix_eq_mle(num_vars, active_len, &tau, &r);
        assert_eq!(fast, brute, "mismatch at active_len={active_len}");
    }
}

#[test]
fn product_sumcheck_completeness_and_tampering() {
    for (nu_prod, n_prod) in [(0usize, 1usize), (4, 11), (8, 197)] {
        let mut rng = ChaCha20Rng::from_seed([0x21u8; 32]);
        let mu: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
        let x: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
        let y: Vec<F> = (0..n_prod).map(|_| F::from_u64(rng.next_u64())).collect();
        let v_prod: F = (0..n_prod).fold(F::zero(), |acc, i| acc + mu[i] * x[i] * y[i]);

        let mut p_tr = new_prover_channel(b"akita-zk-prod-sc-test");
        let (proof, p_out) = prove_product_sumcheck(
            nu_prod,
            &mu,
            &x,
            &y,
            v_prod,
            PRODUCT_SUMCHECK_POW_BITS,
            &mut p_tr,
        )
        .unwrap();

        let next_seed = derive_32_byte_seed::<F, _>(&mut p_tr).unwrap();
        let mut v_tr = new_verifier_channel(b"akita-zk-prod-sc-test", p_tr.narg_string());
        let v_out = verify_product_sumcheck(
            nu_prod,
            v_prod,
            PRODUCT_SUMCHECK_POW_BITS,
            &proof,
            &mut v_tr,
        )
        .unwrap();
        assert_eq!(v_out, p_out);
        assert_eq!(derive_32_byte_seed::<F, _>(&mut v_tr).unwrap(), next_seed);

        // Extra entries must also fail when the product has no rounds.
        let mut extra_poly = proof.clone();
        extra_poly.round_polys.push([F::zero(); 2]);
        let mut extra_nonce = proof.clone();
        extra_nonce.round_nonces.push(None);
        for malformed in [extra_poly, extra_nonce] {
            let mut transcript = new_verifier_channel(b"akita-zk-prod-sc-test", p_tr.narg_string());
            assert_eq!(
                verify_product_sumcheck(
                    nu_prod,
                    v_prod,
                    PRODUCT_SUMCHECK_POW_BITS,
                    &malformed,
                    &mut transcript
                ),
                Err(AkitaError::InvalidProof)
            );
        }

        // Check that terminal claims match exact little-endian MLEs.
        let eq_r = eq_table_le(&v_out.r_prod);
        let exp_u: F = (0..n_prod).fold(F::zero(), |a, i| a + eq_r[i] * mu[i] * x[i]);
        let exp_w: F = (0..n_prod).fold(F::zero(), |a, i| a + eq_r[i] * y[i]);
        assert_eq!(v_out.v_u, exp_u);
        assert_eq!(v_out.v_w, exp_w);

        let mut bad_terminal = proof.clone();
        bad_terminal.v_w += F::one();
        let mut v_bad = new_verifier_channel(b"akita-zk-prod-sc-test", p_tr.narg_string());
        assert_eq!(
            verify_product_sumcheck(
                nu_prod,
                v_prod,
                PRODUCT_SUMCHECK_POW_BITS,
                &bad_terminal,
                &mut v_bad,
            ),
            Err(AkitaError::InvalidProof)
        );

        // Tampering with the initial claim must also fail.
        let mut v_bad = new_verifier_channel(b"akita-zk-prod-sc-test", p_tr.narg_string());
        assert_eq!(
            verify_product_sumcheck(
                nu_prod,
                v_prod + F::one(),
                PRODUCT_SUMCHECK_POW_BITS,
                &proof,
                &mut v_bad
            ),
            Err(AkitaError::InvalidProof)
        );
    }
}

struct FusedFixture {
    instance: FusedSumcheckInstance<F>,
    z: Vec<i32>,
    aux: Vec<i8>,
    a_z_lin: Vec<F>,
    a_aux_lin: Vec<F>,
}

fn build_honest_fused_fixture(
    nu_z: u32,
    active_z_len: usize,
    nu_aux: usize,
    active_aux_len: usize,
    seed_byte: u8,
) -> FusedFixture {
    let mut rng = ChaCha20Rng::from_seed([seed_byte; 32]);
    let dom_z = 1usize << nu_z;
    let dom_aux = 1usize << nu_aux;

    let mut z = vec![0i32; dom_z];
    for slot in &mut z[..active_z_len] {
        *slot = ((rng.next_u32() % 2001) as i32) - 1000;
    }
    let mut aux = vec![0i8; dom_aux];
    for slot in &mut aux[..active_aux_len] {
        *slot = if (rng.next_u32() & 1) == 1 { -1 } else { 0 };
    }

    let b_z_exact: u128 = z
        .iter()
        .map(|&v| (i64::from(v) * i64::from(v)) as u128)
        .sum();
    let h_z_bound = b_z_exact.max(1 << 30);
    let plan = ProjectionPlan::select(nu_z, h_z_bound, 1000, 40).unwrap();
    let seed_pi = [seed_byte.wrapping_add(1); 32];
    let projection = Projection::sample(plan, seed_pi);
    let (y_pi, sum_sq_z) = projection
        .project_and_l2_sq_i32(&z[..active_z_len])
        .unwrap();
    assert_eq!(sum_sq_z, b_z_exact);

    let mut a_z_lin = vec![F::zero(); dom_z];
    for slot in &mut a_z_lin[..active_z_len] {
        *slot = F::from_u64(rng.next_u64());
    }
    let mut a_aux_lin = vec![F::zero(); dom_aux];
    for slot in &mut a_aux_lin[..active_aux_len] {
        *slot = F::from_u64(rng.next_u64());
    }

    let b_eta = (0..active_z_len).fold(F::zero(), |acc, i| {
        acc + a_z_lin[i] * F::from_i64(i64::from(z[i]))
    }) + (0..active_aux_len).fold(F::zero(), |acc, i| {
        acc + a_aux_lin[i] * F::from_i64(i64::from(aux[i]))
    });

    let nu = (nu_z as usize).max(nu_aux);
    let lambda: Vec<F> = (0..plan.num_outputs())
        .map(|_| F::from_u64(rng.next_u64()))
        .collect();
    let tau_grp = F::from_u64(rng.next_u64());
    let tau_pad: Vec<F> = (0..nu).map(|_| F::from_u64(rng.next_u64())).collect();
    let tau_aux: Vec<F> = (0..nu_aux).map(|_| F::from_u64(rng.next_u64())).collect();
    let gamma_lin = F::from_u64(rng.next_u64());
    let zeta = F::from_u64(rng.next_u64());

    let instance = FusedSumcheckInstance {
        projection_plan: plan,
        seed_pi,
        active_z_len,
        nu_aux,
        active_aux_len,
        sum_sq_z,
        y_pi,
        b_eta,
        lambda,
        tau_grp,
        tau_pad,
        tau_aux,
        gamma_lin,
        zeta,
        pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
    };
    FusedFixture {
        instance,
        z,
        aux,
        a_z_lin,
        a_aux_lin,
    }
}

#[test]
fn fused_sumcheck_completeness_across_nu_z_and_aux_orderings() {
    // Test nu_aux < nu_z, nu_aux == nu_z, and nu_aux > nu_z with non-power-of-two active lengths!
    let cases = [
        (10u32, 777usize, 8usize, 193usize, 0x11u8), // nu_aux < nu_z (2-layer)
        (10u32, 901usize, 10usize, 615usize, 0x22u8), // nu_aux == nu_z
        (10u32, 813usize, 12usize, 3001usize, 0x33u8), // nu_aux > nu_z
        (14u32, 11_337usize, 12usize, 3_111usize, 0x44u8), // 3-layer, nu_aux < nu_z
        (16u32, 51_234usize, 14usize, 12_345usize, 0x55u8), // 3-layer, nu_z = 16
    ];

    for (nu_z, active_z, nu_aux, active_aux, seed) in cases {
        let FusedFixture {
            instance,
            z,
            aux,
            a_z_lin,
            a_aux_lin,
        } = build_honest_fused_fixture(nu_z, active_z, nu_aux, active_aux, seed);

        let mut p_tr = new_prover_channel(b"akita-zk-fused-sc-test");
        let (proof, p_ver) =
            prove_fused_sumcheck(&instance, &z, &aux, &a_z_lin, &a_aux_lin, &mut p_tr).unwrap();
        // The completion path skips the zero Aux suffix, seeds affine
        // weights with gamma, and uses the binary-only round-zero formula.
        // The resulting proof and transcript must match the dense path.
        let mut compact_tr = new_prover_channel(b"akita-zk-fused-sc-test");
        let mut scaled = instance.clone();
        scaled.b_eta *= instance.gamma_lin;
        scaled.gamma_lin = F::one();
        let scaled_z: Vec<_> = a_z_lin[..active_z]
            .iter()
            .map(|w| *w * instance.gamma_lin)
            .collect();
        let scaled_aux: Vec<_> = a_aux_lin[..active_aux]
            .iter()
            .map(|w| *w * instance.gamma_lin)
            .collect();
        let compact = prove_fused_sumcheck_with_weights::<F, _, true>(
            &scaled,
            &Projection::sample(instance.projection_plan, instance.seed_pi),
            instance.gamma_lin,
            &z[..active_z],
            &aux[..active_aux],
            &scaled_z,
            &scaled_aux,
            &mut compact_tr,
        )
        .unwrap();
        assert_eq!((&compact.0, &compact.1), (&proof, &p_ver));
        assert_eq!(compact_tr.narg_string(), p_tr.narg_string());
        assert_eq!(proof.round_polys.len(), instance.nu());

        // The next challenge binds the terminal evaluations to the clear opening.
        let session_tag = derive_32_byte_seed::<F, _>(&mut p_tr).unwrap();
        assert_eq!(
            derive_32_byte_seed::<F, _>(&mut compact_tr).unwrap(),
            session_tag
        );
        let mut v_tr = new_verifier_channel(b"akita-zk-fused-sc-test", p_tr.narg_string());
        let v_ver = verify_fused_sumcheck(&instance, &proof, &mut v_tr, |r_z, r_aux| {
            let az = multilinear_eval(&a_z_lin, r_z)?;
            let aaux = multilinear_eval(&a_aux_lin, r_aux)?;
            Ok((az, aaux))
        })
        .unwrap();
        assert_eq!(v_ver, p_ver);
        assert_eq!(derive_32_byte_seed::<F, _>(&mut v_tr).unwrap(), session_tag);

        // Check that v_z == Z(r_z) and v_aux == Aux(r_aux) in little-endian bit order.
        let z_field: Vec<F> = z.iter().map(|&v| F::from_i64(i64::from(v))).collect();
        let aux_field: Vec<F> = aux.iter().map(|&v| F::from_i64(i64::from(v))).collect();
        assert_eq!(v_ver.v_z, multilinear_eval(&z_field, &v_ver.r_z).unwrap());
        assert_eq!(
            v_ver.v_aux,
            multilinear_eval(&aux_field, &v_ver.r_aux).unwrap()
        );
    }
}

#[test]
fn fused_sumcheck_negative_tampering_checks() {
    let FusedFixture {
        instance,
        z,
        aux,
        a_z_lin,
        a_aux_lin,
    } = build_honest_fused_fixture(10, 777, 9, 311, 0x66);

    // (1) Flip 1 active entry of z -> prover rejects immediately on round 0 claim mismatch.
    let mut z_flip = z.clone();
    z_flip[42] += 1;
    let mut p_tr1 = new_prover_channel(b"akita-zk-tamper-1");
    assert!(
        prove_fused_sumcheck(&instance, &z_flip, &aux, &a_z_lin, &a_aux_lin, &mut p_tr1).is_err()
    );

    // (2) Put a nonzero entry in z padding [active_z_len..2^nu_z) -> fails!
    let mut z_pad_bad = z.clone();
    z_pad_bad[instance.active_z_len + 5] = 1;
    // Even if the cheater updates B_z and y_Pi to match the padded z, the canonical
    // zero-padding check inside A_z catches the nonzero padding entry!
    let proj = Projection::sample(instance.projection_plan, instance.seed_pi);
    let (y_pi_bad, sum_sq_z_bad) = proj.project_and_l2_sq_i32(&z_pad_bad).unwrap();
    let mut inst_pad_bad = instance.clone();
    inst_pad_bad.y_pi = y_pi_bad;
    inst_pad_bad.sum_sq_z = sum_sq_z_bad;
    let mut p_tr2 = new_prover_channel(b"akita-zk-tamper-2");
    assert!(prove_fused_sumcheck(
        &inst_pad_bad,
        &z_pad_bad,
        &aux,
        &a_z_lin,
        &a_aux_lin,
        &mut p_tr2
    )
    .is_err());

    // (3) Put a non-binary value (+1 or 2) in aux -> fails even if b_eta is updated!
    for bad_val in [1i8, 2i8] {
        let mut aux_bad = aux.clone();
        let old = aux_bad[17];
        aux_bad[17] = bad_val;
        let mut inst_aux_bad = instance.clone();
        inst_aux_bad.b_eta += a_aux_lin[17] * F::from_i64(i64::from(bad_val) - i64::from(old));
        let mut p_tr3 = new_prover_channel(b"akita-zk-tamper-3");
        assert!(prove_fused_sumcheck(
            &inst_aux_bad,
            &z,
            &aux_bad,
            &a_z_lin,
            &a_aux_lin,
            &mut p_tr3
        )
        .is_err());
    }

    // Produce one valid proof for verifier-side tampering checks (4), (5), (6).
    let mut p_tr = new_prover_channel(b"akita-zk-tamper-v");
    let (proof, _) =
        prove_fused_sumcheck(&instance, &z, &aux, &a_z_lin, &a_aux_lin, &mut p_tr).unwrap();

    let mut short_polys = proof.clone();
    short_polys.round_polys.pop();
    let mut short_nonces = proof.clone();
    short_nonces.round_nonces.pop();
    for malformed in [short_polys, short_nonces] {
        let mut transcript = new_verifier_channel(b"akita-zk-tamper-v", p_tr.narg_string());
        assert_eq!(
            verify_fused_sumcheck(&instance, &malformed, &mut transcript, |_, _| {
                panic!("malformed rounds reached the terminal evaluation")
            }),
            Err(AkitaError::InvalidProof)
        );
    }

    // (4) Tamper B_z by 1 -> verifier rejects!
    let mut inst_bz = instance.clone();
    inst_bz.sum_sq_z += 1;
    let mut v_tr4 = new_verifier_channel(b"akita-zk-tamper-v", p_tr.narg_string());
    assert_eq!(
        verify_fused_sumcheck(&inst_bz, &proof, &mut v_tr4, |r_z, r_aux| {
            Ok((
                multilinear_eval(&a_z_lin, r_z)?,
                multilinear_eval(&a_aux_lin, r_aux)?,
            ))
        }),
        Err(AkitaError::InvalidProof)
    );

    // (5) Tamper 1 coordinate of y_Pi -> verifier rejects!
    let mut inst_ypi = instance.clone();
    inst_ypi.y_pi[3] += 1;
    let mut v_tr5 = new_verifier_channel(b"akita-zk-tamper-v", p_tr.narg_string());
    assert_eq!(
        verify_fused_sumcheck(&inst_ypi, &proof, &mut v_tr5, |r_z, r_aux| {
            Ok((
                multilinear_eval(&a_z_lin, r_z)?,
                multilinear_eval(&a_aux_lin, r_aux)?,
            ))
        }),
        Err(AkitaError::InvalidProof)
    );

    // (6) Tamper 1 round polynomial -> verifier rejects!
    let mut proof_bad = proof.clone();
    proof_bad.round_polys[2][0] += F::one();
    let mut v_tr6 = new_verifier_channel(b"akita-zk-tamper-v", p_tr.narg_string());
    assert_eq!(
        verify_fused_sumcheck(&instance, &proof_bad, &mut v_tr6, |r_z, r_aux| {
            Ok((
                multilinear_eval(&a_z_lin, r_z)?,
                multilinear_eval(&a_aux_lin, r_aux)?,
            ))
        }),
        Err(AkitaError::InvalidProof)
    );
}

#[test]
#[ignore = "M4 Max release timing benchmark for Gaussian payload + norm checks + fused sumcheck at nu_z = 22 and 24"]
fn bench_phase2a_m4_max_timings() {
    use akita_zk::gaussian::sample_gaussian_i32_vec;
    use std::time::Instant;

    for (label, nu_z, active_z, nu_aux, active_aux) in [
        (
            "k=3 (nu_z=22, 2.88M active)",
            22u32,
            2_880_000usize,
            20usize,
            760_000usize,
        ),
        (
            "k=2 (nu_z=24, 13.49M active)",
            24u32,
            13_490_000usize,
            20usize,
            910_000usize,
        ),
    ] {
        let mut rng = ChaCha20Rng::from_seed([0xabu8; 32]);
        let params =
            SigmaParams::from_bounds::<Q128Profile>(active_z, active_z as u128 * 64).unwrap();
        let t0 = Instant::now();
        let z = sample_gaussian_i32_vec(active_z, f64::from(params.sigma), &mut rng).unwrap();
        let dt_gauss = t0.elapsed();
        let t1 = Instant::now();
        let mut norm_sq = 0u128;
        let mut max_abs = 0;
        for &v in &z {
            let mag = v.unsigned_abs();
            norm_sq += u128::from(mag).pow(2);
            max_abs = max_abs.max(mag);
        }
        let accepted = norm_sq <= params.z_l2_sq_bound && max_abs <= params.z_linf_bound;
        let dt_norm = t1.elapsed();
        let plan = params.projection_plan;
        assert_eq!(plan.nu_z(), nu_z);
        let seed_pi = [0xcd; 32];
        let projection = Projection::sample(plan, seed_pi);

        let t2 = Instant::now();
        let (y_pi, sum_sq_z) = projection.project_and_l2_sq_i32(&z).unwrap();
        let dt_proj = t2.elapsed();

        let aux: Vec<i8> = (0..active_aux)
            .map(|i| if i % 2 == 0 { -1 } else { 0 })
            .collect();
        // Sparse/empty linear weights for pure fused sumcheck timing (zero-padding + projection + L2 + binary active).
        let a_z_lin: Vec<F> = Vec::new();
        let a_aux_lin: Vec<F> = Vec::new();

        let nu = (nu_z as usize).max(nu_aux);
        let lambda: Vec<F> = (0..plan.num_outputs())
            .map(|i| F::from_u64(i as u64 + 1))
            .collect();
        let instance = FusedSumcheckInstance {
            projection_plan: plan,
            seed_pi,
            active_z_len: active_z,
            nu_aux,
            active_aux_len: active_aux,
            sum_sq_z,
            y_pi,
            b_eta: F::zero(),
            lambda,
            tau_grp: F::from_u64(7),
            tau_pad: (0..nu).map(|i| F::from_u64(100 + i as u64)).collect(),
            tau_aux: (0..nu_aux).map(|i| F::from_u64(200 + i as u64)).collect(),
            gamma_lin: F::from_u64(13),
            zeta: F::from_u64(19),
            pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
        };

        let mut p_tr = new_prover_channel(b"akita-zk-bench-fused");
        let t3 = Instant::now();
        let (proof, _) =
            prove_fused_sumcheck(&instance, &z, &aux, &a_z_lin, &a_aux_lin, &mut p_tr).unwrap();
        let dt_sc_prove = t3.elapsed();

        let mut v_tr = new_verifier_channel(b"akita-zk-bench-fused", p_tr.narg_string());
        let t4 = Instant::now();
        let _ = verify_fused_sumcheck(&instance, &proof, &mut v_tr, |_, _| {
            Ok((F::zero(), F::zero()))
        })
        .unwrap();
        let dt_sc_verify = t4.elapsed();

        println!("[{label}] gauss={:.2}ms  norm={:.2}ms (acc={})  proj={:.2}ms  fused_sc_prove={:.2}ms  fused_sc_verify={:.3}ms",
            dt_gauss.as_secs_f64() * 1e3,
            dt_norm.as_secs_f64() * 1e3,
            accepted,
            dt_proj.as_secs_f64() * 1e3,
            dt_sc_prove.as_secs_f64() * 1e3,
            dt_sc_verify.as_secs_f64() * 1e3,
        );
    }
}

#[test]
fn q64_fused_sumcheck_authenticates_extension_claims() {
    use jolt_field::{Ext2, ExtField, Prime64Offset59 as Base};
    type E = Ext2<Base>;
    let plan = ProjectionPlan::select_for_modulus(akita_projection::Q64_MODULUS, 14, 1000, 10, 40)
        .unwrap();
    let z = [3, -7, 2];
    let aux = [-1, 0, -1];
    let seed_pi = [0x41; 32];
    let (y_pi, sum_sq_z) = Projection::sample(plan, seed_pi)
        .project_and_l2_sq_i32(&z)
        .unwrap();
    let w = E::new(Base::from_u64(19), Base::from_u64(11));
    let instance = FusedSumcheckInstance {
        projection_plan: plan,
        seed_pi,
        active_z_len: z.len(),
        nu_aux: 2,
        active_aux_len: aux.len(),
        sum_sq_z,
        y_pi,
        b_eta: w * E::from_u64(3),
        lambda: vec![w; plan.num_outputs()],
        tau_grp: w,
        tau_pad: vec![w; 14],
        tau_aux: vec![w; 2],
        gamma_lin: w,
        zeta: w,
        pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
    };
    let mut prover = new_prover_channel(b"q64-fused");
    let (mut proof, claims) =
        prove_fused_sumcheck(&instance, &z, &aux, &[w], &[], &mut prover).unwrap();
    assert_ne!(claims.v_z.base_coefficient(1), Base::zero());
    let verify = |proof: &_| {
        let mut verifier = new_verifier_channel(b"q64-fused", prover.narg_string());
        verify_fused_sumcheck(&instance, proof, &mut verifier, |rz, _| {
            Ok((w * eq_table_le(rz)[0], E::zero()))
        })
    };
    assert_eq!(verify(&proof).unwrap(), claims);
    proof.v_z += E::new(Base::zero(), Base::one());
    assert!(verify(&proof).is_err());
}
