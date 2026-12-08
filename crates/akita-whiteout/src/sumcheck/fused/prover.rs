use super::round_zero::eval_round_zero;
use super::*;

/// Prove the single fused `nu`-round degree-3 sumcheck using multi-threaded
/// streaming [`TransposeEvaluator::eval_slab`] in Round 0 (zero `O(2^nu_z)`
/// allocation for `Pi^T lambda`).
///
/// Slice lengths `z.len()`, `a_z_lin.len()` may be any value `<= 2^nu_z` (entries
/// past the slice end are implicitly `0`); similarly `aux.len()`, `a_aux_lin.len()`
/// may be `<= 2^nu_aux`. Passing slices longer than `active_z_len` / `active_aux_len`
/// lets negative tests populate padding slots directly.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on shape violation, [`AkitaError::InvalidInput`]
/// if the witness violates the initial or intermediate claim, or
/// [`AkitaError::InvalidProof`] on transcript failure.
#[cfg(feature = "prover")]
pub fn prove_fused_sumcheck<F, T>(
    instance: &FusedSumcheckInstance<F>,
    z: &[i32],
    aux: &[i8],
    a_z_lin: &[F],
    a_aux_lin: &[F],
    transcript: &mut T,
) -> Result<(FusedSumcheckProof<F>, FusedSumcheckVerification<F>), AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + ProverTranscript,
{
    instance.validate()?;
    let nu_z = instance.nu_z();
    let nu_aux = instance.nu_aux;
    let nu = instance.nu();
    let dom_z = 1usize << nu_z;
    let dom_aux = 1usize << nu_aux;

    if z.len() > dom_z || a_z_lin.len() > dom_z || aux.len() > dom_aux || a_aux_lin.len() > dom_aux
    {
        return Err(AkitaError::InvalidSize {
            expected: dom_z.max(dom_aux),
            actual: z
                .len()
                .max(a_z_lin.len())
                .max(aux.len())
                .max(a_aux_lin.len()),
        });
    }

    let initial_claim = instance.input_claim();
    transcript.append_values(&[initial_claim]);

    let projection = Projection::sample(instance.projection_plan, instance.seed_pi);
    let pad_z_scale = F::one() - instance.tau_grp;
    let pad_aux_scale = instance.tau_grp;
    let split_pad_z = SplitEqLe::new(&instance.tau_pad[..nu_z]);
    let split_pad_aux = SplitEqLe::new(&instance.tau_pad[..nu_aux]);
    let gamma_lin = instance.gamma_lin;
    let active_z_len = instance.active_z_len;
    let active_aux_len = instance.active_aux_len;

    // Inline closures for raw A_z(idx) and A_aux(idx) including canonical zero-padding checks.
    let eval_az_raw = |idx: usize| -> F {
        let mut val = if idx < a_z_lin.len() {
            a_z_lin[idx]
        } else {
            F::zero()
        };
        if idx >= active_z_len {
            val += pad_z_scale * split_pad_z.eval(idx);
        }
        val
    };
    let eval_aaux_raw = |idx: usize| -> F {
        let mut val = if idx < a_aux_lin.len() {
            a_aux_lin[idx]
        } else {
            F::zero()
        };
        if idx >= active_aux_len {
            val += pad_aux_scale * split_pad_aux.eval(idx);
        }
        val
    };

    let [y0, y1, y2, y3] =
        eval_round_zero(instance, &projection, z, aux, eval_az_raw, eval_aaux_raw)?;
    if y0 + y1 != initial_claim {
        return Err(AkitaError::InvalidInput(
            "fused sumcheck round-0 polynomial does not match initial claim".into(),
        ));
    }

    let mut round_polys = Vec::with_capacity(nu);
    let mut round_nonces = Vec::with_capacity(nu);
    let mut r_full = Vec::with_capacity(nu);

    let coeffs0 = interpolate_deg3_omitting_linear(y0, y1, y2, y3);
    transcript.append_values(&coeffs0);
    let nonce0 = transcript
        .public_grind(instance.pow_bits_per_round)
        .map_err(|_| AkitaError::InvalidProof)?;
    let r0 = transcript
        .challenge()
        .map_err(|_| AkitaError::InvalidProof)?;

    let mut cur_claim = eval_deg3_compressed(initial_claim, coeffs0, r0);
    round_polys.push(coeffs0);
    round_nonces.push(nonce0);
    r_full.push(r0);

    // ------------------------------------------------------------------------
    // Round 0 Pass 2: Streaming fold into 2^{nu_z - 1} and 2^{nu_aux - 1} arrays!
    // ------------------------------------------------------------------------
    let half_z = dom_z / 2;
    let half_aux = dom_aux / 2;
    let mut z_f = vec![F::zero(); half_z];
    let mut lz_f = vec![F::zero(); half_z];

    let fold_z_slab = |eval: &mut TransposeEvaluator<F>,
                       pi_buf: &mut [F],
                       slab_idx: usize,
                       z_dst: &mut [F],
                       lz_dst: &mut [F]|
     -> Result<(), AkitaError> {
        let pair_start = slab_idx * SLAB_PAIRS;
        let pairs = z_dst.len();
        let elem_start = pair_start * 2;
        let elem_len = pairs * 2;
        eval.eval_slab(elem_start, &mut pi_buf[..elem_len])?;

        for local in 0..pairs {
            let idx0 = elem_start + 2 * local;
            let idx1 = idx0 + 1;
            let z0_i = if idx0 < z.len() {
                i64::from(z[idx0])
            } else {
                0
            };
            let z1_i = if idx1 < z.len() {
                i64::from(z[idx1])
            } else {
                0
            };
            z_dst[local] = if z0_i == 0 && z1_i == 0 {
                F::zero()
            } else {
                F::from_i64(z0_i) + r0 * F::from_i64(z1_i - z0_i)
            };

            let az0 = eval_az_raw(idx0);
            let az1 = eval_az_raw(idx1);
            let l0 = if az0.is_zero() {
                pi_buf[2 * local]
            } else {
                pi_buf[2 * local] + gamma_lin * az0
            };
            let l1 = if az1.is_zero() {
                pi_buf[2 * local + 1]
            } else {
                pi_buf[2 * local + 1] + gamma_lin * az1
            };
            lz_dst[local] = l0 + r0 * (l1 - l0);
        }
        Ok(())
    };

    #[cfg(feature = "parallel")]
    {
        z_f.par_chunks_mut(SLAB_PAIRS)
            .zip(lz_f.par_chunks_mut(SLAB_PAIRS))
            .enumerate()
            .try_for_each_init(
                || {
                    let eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)
                        .expect("validated projection and lambda");
                    let pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
                    (eval, pi_buf)
                },
                |(eval, pi_buf), (slab_idx, (z_dst, lz_dst))| {
                    fold_z_slab(eval, pi_buf, slab_idx, z_dst, lz_dst)
                },
            )?;
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)?;
        let mut pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
        for (slab_idx, (z_dst, lz_dst)) in z_f
            .chunks_mut(SLAB_PAIRS)
            .zip(lz_f.chunks_mut(SLAB_PAIRS))
            .enumerate()
        {
            fold_z_slab(&mut eval, &mut pi_buf, slab_idx, z_dst, lz_dst)?;
        }
    }

    let mut aux_f = vec![F::zero(); half_aux];
    let mut laux_f = vec![F::zero(); half_aux];
    #[cfg(feature = "parallel")]
    if half_aux >= PARALLEL_PAIR_THRESHOLD {
        aux_f
            .par_iter_mut()
            .zip(laux_f.par_iter_mut())
            .enumerate()
            .for_each(|(p, (ad, lad))| {
                let idx0 = 2 * p;
                let idx1 = idx0 + 1;
                let a0_i = if idx0 < aux.len() {
                    i64::from(aux[idx0])
                } else {
                    0
                };
                let a1_i = if idx1 < aux.len() {
                    i64::from(aux[idx1])
                } else {
                    0
                };
                *ad = F::from_i64(a0_i) + r0 * F::from_i64(a1_i - a0_i);

                let la0 = gamma_lin * eval_aaux_raw(idx0);
                let la1 = gamma_lin * eval_aaux_raw(idx1);
                *lad = la0 + r0 * (la1 - la0);
            });
    } else {
        for p in 0..half_aux {
            let idx0 = 2 * p;
            let idx1 = idx0 + 1;
            let a0_i = if idx0 < aux.len() {
                i64::from(aux[idx0])
            } else {
                0
            };
            let a1_i = if idx1 < aux.len() {
                i64::from(aux[idx1])
            } else {
                0
            };
            aux_f[p] = F::from_i64(a0_i) + r0 * F::from_i64(a1_i - a0_i);

            let la0 = gamma_lin * eval_aaux_raw(idx0);
            let la1 = gamma_lin * eval_aaux_raw(idx1);
            laux_f[p] = la0 + r0 * (la1 - la0);
        }
    }
    #[cfg(not(feature = "parallel"))]
    for p in 0..half_aux {
        let idx0 = 2 * p;
        let idx1 = idx0 + 1;
        let a0_i = if idx0 < aux.len() {
            i64::from(aux[idx0])
        } else {
            0
        };
        let a1_i = if idx1 < aux.len() {
            i64::from(aux[idx1])
        } else {
            0
        };
        aux_f[p] = F::from_i64(a0_i) + r0 * F::from_i64(a1_i - a0_i);

        let la0 = gamma_lin * eval_aaux_raw(idx0);
        let la1 = gamma_lin * eval_aaux_raw(idx1);
        laux_f[p] = la0 + r0 * (la1 - la0);
    }

    let mut eq_scale = instance.zeta
        * ((F::one() - instance.tau_aux[0]) * (F::one() - r0) + instance.tau_aux[0] * r0);

    // Capture unextended v_z / v_aux right when their respective domain finishes folding.
    let mut v_z_opt = if nu_z == 1 { Some(z_f[0]) } else { None };
    let mut v_aux_opt = if nu_aux == 1 { Some(aux_f[0]) } else { None };

    // ------------------------------------------------------------------------
    // Rounds 1..nu: Parallel folded sumcheck over shrinking tables
    // ------------------------------------------------------------------------
    for round in 1..nu {
        // Z-part contribution at t = 0, 1, 2, 3.
        let z_evals: [F; 4] = if round < nu_z {
            let half = z_f.len() / 2;
            let z_pair_fn = |p: usize| -> [F; 3] {
                let z0 = z_f[2 * p];
                let z1 = z_f[2 * p + 1];
                let z2 = z1 + z1 - z0;
                let l0 = lz_f[2 * p];
                let l1 = lz_f[2 * p + 1];
                let l2 = l1 + l1 - l0;
                [z0 * (z0 + l0), z1 * (z1 + l1), z2 * (z2 + l2)]
            };

            #[cfg(feature = "parallel")]
            let s = if half >= PARALLEL_PAIR_THRESHOLD {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || [F::zero(); 3],
                        |mut acc, p| {
                            let v = z_pair_fn(p);
                            acc[0] += v[0];
                            acc[1] += v[1];
                            acc[2] += v[2];
                            acc
                        },
                    )
                    .reduce(
                        || [F::zero(); 3],
                        |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
                    )
            } else {
                let mut acc = [F::zero(); 3];
                for p in 0..half {
                    let v = z_pair_fn(p);
                    acc[0] += v[0];
                    acc[1] += v[1];
                    acc[2] += v[2];
                }
                acc
            };

            #[cfg(not(feature = "parallel"))]
            let s = {
                let mut acc = [F::zero(); 3];
                for p in 0..half {
                    let v = z_pair_fn(p);
                    acc[0] += v[0];
                    acc[1] += v[1];
                    acc[2] += v[2];
                }
                acc
            };

            let t3 = (s[2] + s[2] + s[2]) - (s[1] + s[1] + s[1]) + s[0];
            [s[0], s[1], s[2], t3]
        } else {
            // Zero-extended high bit: Z~(t) = (1 - t) * z_cur, L_z~(t) = (1 - t) * lz_cur
            // on the unique surviving high assignment (0, ..., 0).
            let val = z_f[0] * (z_f[0] + lz_f[0]);
            let four_val = val + val + val + val;
            [val, F::zero(), val, four_val]
        };

        // Aux-part contribution at t = 0, 1, 2, 3.
        let aux_evals: [F; 4] = if round < nu_aux {
            let half = aux_f.len() / 2;
            let split_eq = SplitEqLe::new(&instance.tau_aux[round + 1..nu_aux]);
            let aux_pair_fn = |p: usize| -> ([F; 4], [F; 4]) {
                let e_base = eq_scale * split_eq.eval(p);
                eval_aux_pair_t0123(
                    aux_f[2 * p],
                    aux_f[2 * p + 1],
                    laux_f[2 * p],
                    laux_f[2 * p + 1],
                    e_base,
                )
            };

            #[cfg(feature = "parallel")]
            let (lin, bin) = if half >= PARALLEL_PAIR_THRESHOLD {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || ([F::zero(); 4], [F::zero(); 4]),
                        |(mut linear, mut binary), p| {
                            let (l, b) = aux_pair_fn(p);
                            for j in 0..4 {
                                linear[j] += l[j];
                                binary[j] += b[j];
                            }
                            (linear, binary)
                        },
                    )
                    .reduce(
                        || ([F::zero(); 4], [F::zero(); 4]),
                        |(linear, binary), (other_linear, other_binary)| {
                            (
                                [
                                    linear[0] + other_linear[0],
                                    linear[1] + other_linear[1],
                                    linear[2] + other_linear[2],
                                    linear[3] + other_linear[3],
                                ],
                                [
                                    binary[0] + other_binary[0],
                                    binary[1] + other_binary[1],
                                    binary[2] + other_binary[2],
                                    binary[3] + other_binary[3],
                                ],
                            )
                        },
                    )
            } else {
                let mut linear = [F::zero(); 4];
                let mut binary = [F::zero(); 4];
                for p in 0..half {
                    let (l, b) = aux_pair_fn(p);
                    for j in 0..4 {
                        linear[j] += l[j];
                        binary[j] += b[j];
                    }
                }
                (linear, binary)
            };

            #[cfg(not(feature = "parallel"))]
            let (lin, bin) = {
                let mut linear = [F::zero(); 4];
                let mut binary = [F::zero(); 4];
                for p in 0..half {
                    let (l, b) = aux_pair_fn(p);
                    for j in 0..4 {
                        linear[j] += l[j];
                        binary[j] += b[j];
                    }
                }
                (linear, binary)
            };

            combine_aux_sums_with_tau(lin, bin, instance.tau_aux[round])
        } else {
            // Zero-extended high bit: Aux~(t) = (1 - t) * aux_cur, L_aux~(t) = (1 - t) * laux_cur,
            // eq_aux(t) = eq_scale (constant across high bits).
            let a = aux_f[0];
            let linear = laux_f[0];
            let eval_at = |one_minus_t: F| -> F {
                let at = one_minus_t * a;
                let lat = one_minus_t * linear;
                lat * at + eq_scale * at * (at + F::one())
            };
            [
                eval_at(F::one()),
                F::zero(),
                eval_at(-F::one()),
                eval_at(-F::from_u64(2)),
            ]
        };

        let y0 = z_evals[0] + aux_evals[0];
        let y1 = z_evals[1] + aux_evals[1];
        let y2 = z_evals[2] + aux_evals[2];
        let y3 = z_evals[3] + aux_evals[3];

        if y0 + y1 != cur_claim {
            return Err(AkitaError::InvalidInput(
                "fused sumcheck round polynomial disagrees with running claim".into(),
            ));
        }

        let coeffs = interpolate_deg3_omitting_linear(y0, y1, y2, y3);
        transcript.append_values(&coeffs);
        let nonce = transcript
            .public_grind(instance.pow_bits_per_round)
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript
            .challenge()
            .map_err(|_| AkitaError::InvalidProof)?;

        cur_claim = eval_deg3_compressed(cur_claim, coeffs, r_k);
        round_polys.push(coeffs);
        round_nonces.push(nonce);
        r_full.push(r_k);

        // Fold Group 0 state.
        if round < nu_z {
            let half = z_f.len() / 2;
            #[cfg(feature = "parallel")]
            if half >= PARALLEL_PAIR_THRESHOLD {
                let mut next_z = vec![F::zero(); half];
                let mut next_lz = vec![F::zero(); half];
                next_z
                    .par_iter_mut()
                    .zip(next_lz.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (zd, lzd))| {
                        *zd = z_f[2 * i] + r_k * (z_f[2 * i + 1] - z_f[2 * i]);
                        *lzd = lz_f[2 * i] + r_k * (lz_f[2 * i + 1] - lz_f[2 * i]);
                    });
                z_f = next_z;
                lz_f = next_lz;
            } else {
                for i in 0..half {
                    z_f[i] = z_f[2 * i] + r_k * (z_f[2 * i + 1] - z_f[2 * i]);
                    lz_f[i] = lz_f[2 * i] + r_k * (lz_f[2 * i + 1] - lz_f[2 * i]);
                }
                z_f.truncate(half);
                lz_f.truncate(half);
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..half {
                    z_f[i] = z_f[2 * i] + r_k * (z_f[2 * i + 1] - z_f[2 * i]);
                    lz_f[i] = lz_f[2 * i] + r_k * (lz_f[2 * i + 1] - lz_f[2 * i]);
                }
                z_f.truncate(half);
                lz_f.truncate(half);
            }
            if round + 1 == nu_z {
                v_z_opt = Some(z_f[0]);
            }
        } else {
            let factor = F::one() - r_k;
            z_f[0] *= factor;
            lz_f[0] *= factor;
        }

        // Fold Group 1 state.
        if round < nu_aux {
            let half = aux_f.len() / 2;
            #[cfg(feature = "parallel")]
            if half >= PARALLEL_PAIR_THRESHOLD {
                let mut next_aux = vec![F::zero(); half];
                let mut next_laux = vec![F::zero(); half];
                next_aux
                    .par_iter_mut()
                    .zip(next_laux.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (ad, lad))| {
                        *ad = aux_f[2 * i] + r_k * (aux_f[2 * i + 1] - aux_f[2 * i]);
                        *lad = laux_f[2 * i] + r_k * (laux_f[2 * i + 1] - laux_f[2 * i]);
                    });
                aux_f = next_aux;
                laux_f = next_laux;
            } else {
                for i in 0..half {
                    aux_f[i] = aux_f[2 * i] + r_k * (aux_f[2 * i + 1] - aux_f[2 * i]);
                    laux_f[i] = laux_f[2 * i] + r_k * (laux_f[2 * i + 1] - laux_f[2 * i]);
                }
                aux_f.truncate(half);
                laux_f.truncate(half);
            }
            #[cfg(not(feature = "parallel"))]
            {
                for i in 0..half {
                    aux_f[i] = aux_f[2 * i] + r_k * (aux_f[2 * i + 1] - aux_f[2 * i]);
                    laux_f[i] = laux_f[2 * i] + r_k * (laux_f[2 * i + 1] - laux_f[2 * i]);
                }
                aux_f.truncate(half);
                laux_f.truncate(half);
            }
            eq_scale *= (F::one() - instance.tau_aux[round]) * (F::one() - r_k)
                + instance.tau_aux[round] * r_k;
            if round + 1 == nu_aux {
                v_aux_opt = Some(aux_f[0]);
            }
        } else {
            let factor = F::one() - r_k;
            aux_f[0] *= factor;
            laux_f[0] *= factor;
        }
    }

    let v_z = v_z_opt.ok_or_else(|| AkitaError::Internal("missing terminal v_z".into()))?;
    let v_aux = v_aux_opt.ok_or_else(|| AkitaError::Internal("missing terminal v_aux".into()))?;
    transcript.append_values(&[v_z, v_aux]);

    // Sanity check terminal identity against cur_claim.
    let expected_terminal = z_f[0] * (z_f[0] + lz_f[0])
        + laux_f[0] * aux_f[0]
        + eq_scale * aux_f[0] * (aux_f[0] + F::one());
    if expected_terminal != cur_claim {
        return Err(AkitaError::InvalidInput(
            "fused sumcheck terminal evaluation disagrees with final claim".into(),
        ));
    }

    let proof = FusedSumcheckProof {
        round_polys,
        round_nonces,
        v_z,
        v_aux,
    };
    let verification = FusedSumcheckVerification {
        r_z: r_full[..nu_z].to_vec(),
        r_aux: r_full[..nu_aux].to_vec(),
        r_full,
        v_z,
        v_aux,
    };
    Ok((proof, verification))
}
