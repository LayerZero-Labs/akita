use super::round_zero::eval_round_zero;
use super::*;
use crate::secret::{field_from_i64_ct, mask_field, wipe_fields, SecretFields};
use akita_algebra::tensor_eq_table;
use akita_projection::transpose::PreparedTranspose;
use akita_zk_common::completion::{eq_eval_le_index, eval_segment_mle_le};
use jolt_field::{Fold, Zero};

/// Prove the single fused degree-3 sumcheck using cache-sized projection slabs.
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
pub fn prove_fused_sumcheck<F, T>(
    instance: &FusedSumcheckInstance<F>,
    z: &[i32],
    aux: &[i8],
    a_z_lin: &[F],
    a_aux_lin: &[F],
    transcript: &mut T,
) -> Result<(FusedSumcheckProof<F>, FusedSumcheckVerification<F>), AkitaError>
where
    F: jolt_field::Unreduced + Fold + Encoding + 'static,
    T: FieldTranscript<F> + ProverTranscript,
{
    let projection = Projection::sample(instance.projection_plan, instance.seed_pi);
    prove_fused_sumcheck_with_weights::<F, T, false>(
        instance,
        &projection,
        instance.gamma_lin,
        z,
        aux,
        a_z_lin,
        a_aux_lin,
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_fused_sumcheck_with_weights<F, T, const PREWEIGHTED_BINARY: bool>(
    instance: &FusedSumcheckInstance<F>,
    projection: &Projection,
    pad_gamma: F,
    z: &[i32],
    aux: &[i8],
    a_z_lin: &[F],
    a_aux_lin: &[F],
    transcript: &mut T,
) -> Result<(FusedSumcheckProof<F>, FusedSumcheckVerification<F>), AkitaError>
where
    F: jolt_field::Unreduced + Fold + Encoding + 'static,
    T: FieldTranscript<F> + ProverTranscript,
{
    instance.validate()?;
    let nu_z = instance.nu_z();
    let nu_aux = instance.nu_aux;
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

    // Preserve the generic transcript API: its trait does not require Send.
    // Exchange only public coefficients, nonces and challenges with the worker.
    let mut bind_round = |coeffs: [F; 3]| {
        transcript.append_values(&coeffs);
        let nonce = transcript
            .public_grind(instance.pow_bits_per_round)
            .map_err(|_| AkitaError::InvalidProof)?;
        let r = transcript
            .challenge()
            .map_err(|_| AkitaError::InvalidProof)?;
        Ok((nonce, r))
    };
    let prove = |bind: &mut dyn FnMut([F; 3]) -> Result<(Option<u64>, F), AkitaError>| {
        prove_rounds::<F, PREWEIGHTED_BINARY>(
            instance,
            projection,
            pad_gamma,
            z,
            aux,
            a_z_lin,
            a_aux_lin,
            initial_claim,
            bind,
        )
    };
    let (proof, verification, terminal_matches) = if akita_constant_time::in_secret_pool() {
        prove(&mut bind_round)?
    } else {
        std::thread::scope(|scope| {
            let (polys_tx, polys_rx) = std::sync::mpsc::sync_channel(0);
            let (binding_tx, binding_rx) = std::sync::mpsc::sync_channel(0);
            let disconnected =
                || AkitaError::Internal("fused sumcheck round exchange closed".into());
            let worker = std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    // Move the endpoints into the pool so they also close on pool failure.
                    secret(move || {
                        prove(&mut |coeffs| {
                            polys_tx.send(coeffs).map_err(|_| disconnected())?;
                            binding_rx.recv().map_err(|_| disconnected())?
                        })
                    })?
                })
                .map_err(|err| AkitaError::Internal(format!("fused sumcheck worker: {err}")))?;
            // Drop the endpoints before joining, including on unwind.
            {
                let binding_tx = binding_tx;
                for coeffs in polys_rx {
                    if binding_tx.send(bind_round(coeffs)).is_err() {
                        break;
                    }
                }
            }
            worker
                .join()
                .unwrap_or_else(|err| std::panic::resume_unwind(err))
        })?
    };
    transcript.append_values(&[proof.v_z, proof.v_aux]);
    if !terminal_matches {
        return Err(AkitaError::InvalidInput(
            "fused sumcheck terminal evaluation disagrees with final claim".into(),
        ));
    }
    Ok((proof, verification))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prove_rounds<F: jolt_field::Unreduced + Fold + 'static, const PREWEIGHTED_BINARY: bool>(
    instance: &FusedSumcheckInstance<F>,
    projection: &Projection,
    pad_gamma: F,
    z: &[i32],
    aux: &[i8],
    a_z_lin: &[F],
    a_aux_lin: &[F],
    initial_claim: F,
    bind_round: &mut dyn FnMut([F; 3]) -> Result<(Option<u64>, F), AkitaError>,
) -> Result<(FusedSumcheckProof<F>, FusedSumcheckVerification<F>, bool), AkitaError> {
    let nu_z = instance.nu_z();
    let nu_aux = instance.nu_aux;
    let nu = instance.nu();

    let pad_z_scale = pad_gamma * (F::one() - instance.tau_grp);
    let pad_aux_scale = pad_gamma * instance.tau_grp;
    let split_pad_z = tensor_eq_table(&instance.tau_pad[..nu_z])?;
    let split_pad_aux = tensor_eq_table(&instance.tau_pad[..nu_aux])?;
    let gamma_lin = instance.gamma_lin;
    let active_z_len = instance.active_z_len;
    let active_aux_len = instance.active_aux_len;

    let eval_aaux = |idx: usize| -> F {
        let weight = a_aux_lin.get(idx).copied().unwrap_or_else(F::zero);
        let mut val = if PREWEIGHTED_BINARY {
            weight
        } else {
            gamma_lin * weight
        };
        if idx >= active_aux_len {
            val += pad_aux_scale * split_pad_aux.evaluate_index(idx);
        }
        val
    };

    let prepared = PreparedTranspose::new(projection, &instance.lambda)?;
    let half_z = z.len().div_ceil(2).max(1);
    let lz_len = 2 * half_z;
    #[cfg(feature = "parallel")]
    let mut lz_f: Vec<F> = if lz_len > 2 * SLAB_PAIRS {
        (0..lz_len)
            .into_par_iter()
            .with_min_len(2 * SLAB_PAIRS)
            .map(|_| F::zero())
            .collect()
    } else {
        vec![F::zero(); lz_len]
    };
    #[cfg(not(feature = "parallel"))]
    let mut lz_f = vec![F::zero(); lz_len];
    let fill_z_lin = |eval: &mut TransposeEvaluator<F, &Projection, &[F]>, start, out: &mut [F]| {
        eval.eval_slab(start, out)?;
        for (local, slot) in out.iter_mut().enumerate() {
            let idx = start + local;
            if let Some(&value) = a_z_lin.get(idx) {
                if PREWEIGHTED_BINARY {
                    *slot += value;
                } else {
                    *slot = gamma_lin.mul_add(value, *slot);
                }
            }
            if idx >= active_z_len {
                *slot += pad_z_scale * split_pad_z.evaluate_index(idx);
            }
        }
        Ok::<_, AkitaError>(())
    };
    let fill_serial = |weights: &mut [F]| {
        let mut eval = prepared.evaluator();
        for (slab, out) in weights.chunks_mut(2 * SLAB_PAIRS).enumerate() {
            fill_z_lin(&mut eval, slab * 2 * SLAB_PAIRS, out)?;
        }
        Ok::<_, AkitaError>(())
    };
    #[cfg(feature = "parallel")]
    if lz_f.len() > 2 * SLAB_PAIRS {
        lz_f.par_chunks_mut(2 * SLAB_PAIRS)
            .enumerate()
            .try_for_each_init(
                || prepared.evaluator(),
                |eval, (slab, out)| fill_z_lin(eval, slab * 2 * SLAB_PAIRS, out),
            )?;
    } else {
        fill_serial(&mut lz_f)?;
    }
    #[cfg(not(feature = "parallel"))]
    fill_serial(&mut lz_f)?;

    let [y0, y1, y2, y3] =
        eval_round_zero::<F, PREWEIGHTED_BINARY>(instance, z, aux, &lz_f, eval_aaux)?;
    if y0 + y1 != initial_claim {
        return Err(AkitaError::InvalidInput(
            "fused sumcheck round-0 polynomial does not match initial claim".into(),
        ));
    }

    let mut round_polys = Vec::with_capacity(nu);
    let mut round_nonces = Vec::with_capacity(nu);
    let mut r_full = Vec::with_capacity(nu);

    let interpolation = [2, 6].map(|n| F::from_u64(n).inverse().expect("large prime field"));
    let coeffs0 = interpolate_deg3_omitting_linear([y0, y1, y2, y3], interpolation);
    let (nonce0, r0) = bind_round(coeffs0)?;

    let mut cur_claim = eval_deg3_compressed(initial_claim, coeffs0, r0);
    round_polys.push(coeffs0);
    round_nonces.push(nonce0);
    r_full.push(r0);

    let half_aux = aux.len().div_ceil(2).max(1);
    let binary_table = [F::zero(), -r0, r0 - F::one(), -F::one()];
    let fold_context = F::precompute(r0);
    let fold_z = |p: usize| {
        let a = i64::from(z.get(2 * p).copied().unwrap_or(0));
        let b = i64::from(z.get(2 * p + 1).copied().unwrap_or(0));
        r0.mul_add(field_from_i64_ct::<F>(b - a), field_from_i64_ct::<F>(a))
    };
    #[cfg(feature = "parallel")]
    let mut z_f = SecretFields::new(if half_z >= PARALLEL_PAIR_THRESHOLD {
        (0..half_z)
            .into_par_iter()
            .with_min_len(256)
            .map(fold_z)
            .collect::<Vec<_>>()
    } else {
        (0..half_z).map(fold_z).collect()
    });
    #[cfg(not(feature = "parallel"))]
    let mut z_f = SecretFields::new((0..half_z).map(fold_z).collect::<Vec<_>>());
    fold_prefix(&mut lz_f, &fold_context, F::zero());
    lz_f.truncate(half_z);

    let fold_aux = |p: usize| {
        let a = i64::from(aux.get(2 * p).copied().unwrap_or(0));
        let b = i64::from(aux.get(2 * p + 1).copied().unwrap_or(0));
        if PREWEIGHTED_BINARY {
            let hi = (a & 1) as u64;
            let lo = (b & 1) as u64;
            mask_field(binary_table[1], (hi ^ 1) & lo)
                + mask_field(binary_table[2], hi & (lo ^ 1))
                + mask_field(binary_table[3], hi & lo)
        } else {
            r0.mul_add(field_from_i64_ct::<F>(b - a), field_from_i64_ct::<F>(a))
        }
    };
    let fold_laux = |p: usize| F::fold_one(&fold_context, eval_aaux(2 * p), eval_aaux(2 * p + 1));
    #[cfg(feature = "parallel")]
    let (mut aux_f, mut laux_f) = if half_aux >= PARALLEL_PAIR_THRESHOLD {
        let aux_f = SecretFields::new(
            (0..half_aux)
                .into_par_iter()
                .with_min_len(256)
                .map(fold_aux)
                .collect::<Vec<_>>(),
        );
        let laux_f = (0..half_aux)
            .into_par_iter()
            .with_min_len(256)
            .map(fold_laux)
            .collect::<Vec<_>>();
        (aux_f, laux_f)
    } else {
        (
            SecretFields::new((0..half_aux).map(fold_aux).collect()),
            (0..half_aux).map(fold_laux).collect(),
        )
    };
    #[cfg(not(feature = "parallel"))]
    let (mut aux_f, mut laux_f) = (
        SecretFields::new((0..half_aux).map(fold_aux).collect::<Vec<_>>()),
        (0..half_aux).map(fold_laux).collect::<Vec<_>>(),
    );
    let mut boundary_scratch = Vec::new();
    let mut boundary_eval = prepared.evaluator();

    let mut eq_scale = instance.zeta
        * ((F::one() - instance.tau_aux[0]) * (F::one() - r0) + instance.tau_aux[0] * r0);

    // Capture unextended v_z / v_aux right when their respective domain finishes folding.
    let mut v_z_opt = if nu_z == 1 { Some(z_f[0]) } else { None };
    let mut v_aux_opt = if nu_aux == 1 { Some(aux_f[0]) } else { None };

    // ------------------------------------------------------------------------
    // Rounds 1..nu: Parallel folded sumcheck over shrinking tables
    // ------------------------------------------------------------------------
    for round in 1..nu {
        // Only a partial pair can use a public weight outside the witness
        // prefix. Its missing high entry represents an aligned Boolean block.
        let folded_linear_pad =
            |index: usize, weights: &[F], scale, active_len: usize, pad: &[F]| {
                let start = index << round;
                let remaining = weights.get(start..).unwrap_or_default();
                let block = &remaining[..remaining.len().min(1 << round)];
                let linear = eval_segment_mle_le(0, block, &r_full);
                let linear = if PREWEIGHTED_BINARY {
                    linear
                } else {
                    gamma_lin * linear
                };
                linear
                    + scale
                        * eq_eval_le_index(&pad[round..], index)
                        * eval_suffix_eq_mle(
                            round,
                            active_len.saturating_sub(start),
                            &pad[..round],
                            &r_full,
                        )
            };
        let missing_z_weight = if round < nu_z && !z_f.len().is_multiple_of(2) {
            let index = z_f.len();
            let width = 1 << round;
            let projected = if width <= 2 * SLAB_PAIRS {
                boundary_scratch.resize(width, F::zero());
                boundary_eval.eval_slab(index << round, &mut boundary_scratch)?;
                eval_segment_mle_le(0, &boundary_scratch, &r_full)
            } else {
                let mut point = r_full.clone();
                point.extend((0..nu_z - round).map(|bit| F::from_u64(((index >> bit) & 1) as u64)));
                projection.eval_transpose_at_point(&instance.lambda, &point)?
            };
            projected
                + folded_linear_pad(
                    index,
                    a_z_lin,
                    pad_z_scale,
                    active_z_len,
                    &instance.tau_pad[..nu_z],
                )
        } else {
            F::zero()
        };
        let missing_aux_weight = if round < nu_aux && !aux_f.len().is_multiple_of(2) {
            folded_linear_pad(
                aux_f.len(),
                a_aux_lin,
                pad_aux_scale,
                active_aux_len,
                &instance.tau_pad[..nu_aux],
            )
        } else {
            F::zero()
        };

        // Z-part contribution at t = 0, 1, 2, 3.
        let z_evals: [F; 4] = if round < nu_z {
            let half = z_f.len().div_ceil(2);
            let accumulate = |mut sums: [ProductSum<F>; 3], p: usize| {
                let z0 = z_f[2 * p];
                let z1 = z_f.get(2 * p + 1).copied().unwrap_or_else(F::zero);
                let z2 = z1 + z1 - z0;
                let l0 = lz_f[2 * p];
                let l1 = lz_f.get(2 * p + 1).copied().unwrap_or(missing_z_weight);
                let l2 = l1 + l1 - l0;
                for ((sum, value), weight) in sums.iter_mut().zip([z0, z1, z2]).zip([l0, l1, l2]) {
                    sum.add_product(value, value + weight);
                }
                sums
            };
            let zero = || [ProductSum::zero(); 3];
            #[cfg(feature = "parallel")]
            let sums = if half >= PARALLEL_PAIR_THRESHOLD {
                (0..half)
                    .into_par_iter()
                    .with_min_len(256)
                    .fold(zero, accumulate)
                    .reduce(zero, |a, b| core::array::from_fn(|i| a[i].merge(b[i])))
            } else {
                (0..half).fold(zero(), accumulate)
            };
            #[cfg(not(feature = "parallel"))]
            let sums = (0..half).fold(zero(), accumulate);
            let s = sums.map(ProductSum::finish);

            quadratic_at_0123(s)
        } else {
            // Zero-extended high bit: Z~(t) = (1 - t) * z_cur, L_z~(t) = (1 - t) * lz_cur
            // on the unique surviving high assignment (0, ..., 0).
            let val = z_f[0] * (z_f[0] + lz_f[0]);
            let four_val = val + val + val + val;
            [val, F::zero(), val, four_val]
        };

        // Aux-part contribution at t = 0, 1, 2, 3.
        let aux_evals: [F; 4] = if round < nu_aux {
            let half = aux_f.len().div_ceil(2);
            let split_eq = tensor_eq_table(&instance.tau_aux[round + 1..nu_aux])?;
            let accumulate = |mut sums: [ProductSum<F>; 6], p: usize| {
                let e_base = eq_scale * split_eq.evaluate_index(p);
                let a0 = aux_f[2 * p];
                let a1 = aux_f.get(2 * p + 1).copied().unwrap_or_else(F::zero);
                let a2 = a1 + a1 - a0;
                let l0 = laux_f[2 * p];
                let l1 = laux_f.get(2 * p + 1).copied().unwrap_or(missing_aux_weight);
                let l2 = l1 + l1 - l0;
                for (i, (a, l)) in [a0, a1, a2].into_iter().zip([l0, l1, l2]).enumerate() {
                    sums[i].add_product(a, l);
                    sums[3 + i].add_product(e_base, a * (a + F::one()));
                }
                sums
            };
            let zero = || [ProductSum::zero(); 6];
            #[cfg(feature = "parallel")]
            let sums = if half >= PARALLEL_PAIR_THRESHOLD {
                (0..half)
                    .into_par_iter()
                    .with_min_len(256)
                    .fold(zero, accumulate)
                    .reduce(zero, |a, b| core::array::from_fn(|i| a[i].merge(b[i])))
            } else {
                (0..half).fold(zero(), accumulate)
            };
            #[cfg(not(feature = "parallel"))]
            let sums = (0..half).fold(zero(), accumulate);
            let [l0, l1, l2, b0, b1, b2] = sums.map(ProductSum::finish);
            let (lin, bin) = ([l0, l1, l2], [b0, b1, b2]);

            combine_aux_sums_with_tau(
                quadratic_at_0123(lin),
                quadratic_at_0123(bin),
                instance.tau_aux[round],
            )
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

        let coeffs = interpolate_deg3_omitting_linear([y0, y1, y2, y3], interpolation);
        let (nonce, r_k) = bind_round(coeffs)?;

        cur_claim = eval_deg3_compressed(cur_claim, coeffs, r_k);
        round_polys.push(coeffs);
        round_nonces.push(nonce);
        r_full.push(r_k);

        let fold_context = F::precompute(r_k);
        if round < nu_z {
            fold_tables(&mut z_f, &mut lz_f, &fold_context, missing_z_weight);
            if round + 1 == nu_z {
                v_z_opt = Some(z_f[0]);
            }
        } else {
            let factor = F::one() - r_k;
            z_f[0] *= factor;
            lz_f[0] *= factor;
        }

        if round < nu_aux {
            fold_tables(&mut aux_f, &mut laux_f, &fold_context, missing_aux_weight);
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
    let expected_terminal = z_f[0] * (z_f[0] + lz_f[0])
        + laux_f[0] * aux_f[0]
        + eq_scale * aux_f[0] * (aux_f[0] + F::one());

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
    Ok((proof, verification, expected_terminal == cur_claim))
}

fn secret<R: Send>(op: impl FnOnce() -> R + Send) -> Result<R, AkitaError> {
    akita_constant_time::run_secret(op)
        .map_err(|err| AkitaError::InvalidSetup(format!("fused sumcheck secret pool: {err}")))
}

#[derive(Clone, Copy)]
struct ProductSum<F: jolt_field::Unreduced> {
    delayed: F::Product,
    canonical: F,
}

impl<F: jolt_field::Unreduced> ProductSum<F> {
    fn zero() -> Self {
        Self {
            delayed: F::Product::zero(),
            canonical: F::zero(),
        }
    }

    #[inline]
    fn add_product(&mut self, lhs: F, rhs: F) {
        if F::SUM_IS_EXACT {
            self.delayed += lhs.mul_unreduced(rhs);
        } else {
            self.canonical = lhs.mul_add(rhs, self.canonical);
        }
    }

    #[cfg(feature = "parallel")]
    fn merge(self, other: Self) -> Self {
        Self {
            delayed: self.delayed + other.delayed,
            canonical: self.canonical + other.canonical,
        }
    }

    fn finish(self) -> F {
        if F::SUM_IS_EXACT {
            F::reduce_product(self.delayed)
        } else {
            self.canonical
        }
    }
}

fn fold_tables<F: Field + Fold>(
    values: &mut SecretFields<F, Vec<F>>,
    weights: &mut Vec<F>,
    context: &F::Ctx,
    last_weight: F,
) {
    let half = values.len().div_ceil(2);
    fold_prefix(values, context, F::zero());
    fold_prefix(weights, context, last_weight);
    let discarded = &mut values[half..];
    #[cfg(feature = "parallel")]
    if discarded.len() >= 2 * PARALLEL_PAIR_THRESHOLD {
        discarded
            .par_chunks_mut(PARALLEL_PAIR_THRESHOLD)
            .for_each(wipe_fields);
    } else {
        wipe_fields(discarded);
    }
    #[cfg(not(feature = "parallel"))]
    wipe_fields(discarded);
    values.truncate(half);
    weights.truncate(half);
}

/// Fold adjacent pairs into a contiguous prefix. After folding the first
/// output, a band [start, end) can read [2*start, 2*end) in parallel when
/// end <= 2*start. Process bands left to right to preserve the unread input.
fn fold_prefix<F: Field + Fold>(table: &mut [F], context: &F::Ctx, missing: F) {
    let half = table.len().div_ceil(2);
    let fold = |pair: &[F]| F::fold_one(context, pair[0], pair.get(1).copied().unwrap_or(missing));
    #[cfg(feature = "parallel")]
    let serial_end = if half >= 2 * PARALLEL_PAIR_THRESHOLD {
        PARALLEL_PAIR_THRESHOLD
    } else {
        half
    };
    #[cfg(not(feature = "parallel"))]
    let serial_end = half;
    for i in 0..serial_end {
        table[i] = fold(&table[2 * i..(2 * i + 2).min(table.len())]);
    }
    #[cfg(feature = "parallel")]
    {
        let mut start = serial_end;
        while start < half {
            let end = (2 * start).min(half);
            let (dst, src) = table.split_at_mut(2 * start);
            dst[start..end]
                .par_iter_mut()
                .zip(src[..(2 * (end - start)).min(src.len())].par_chunks(2))
                .with_min_len(256)
                .for_each(|(out, pair)| *out = fold(pair));
            start = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_projection::{ProjectionPlan, Q64_MODULUS};
    use akita_transcript::new_prover_channel;
    use jolt_field::{Ext2, ExtField, Prime128Offset6A23801F as Q128, Prime64Offset59 as Q64};

    #[test]
    fn compact_rounds_match_explicit_padding_in_both_fields() {
        fn check<B, F>(modulus: u128, nu_z: u32)
        where
            B: Field,
            F: jolt_field::Unreduced
                + Fold
                + ExtField<B>
                + Encoding
                + jolt_transcript::ChallengeCodec
                + 'static,
        {
            let plan = ProjectionPlan::select_for_modulus(modulus, nu_z, 1 << 28, 5, 40).unwrap();
            let nu_aux = 6;
            let seed_pi = [0x49; 32];
            let scale = |i| F::from_base_fn(|k| B::from_u64(i + 3 * k as u64));
            // An input one past the midpoint makes each later boundary pair
            // use a missing high block, including blocks larger than a slab.
            let active_z_len = (1 << (nu_z - 1)) + 1;
            let mut z = vec![0; 1 << nu_z];
            z[0] = -5;
            z[active_z_len - 1] = 3;
            let aux = [-1, 0, -1, -1, 0, 0, -1];
            let projection = Projection::sample(plan, seed_pi);
            let (y_pi, sum_sq_z) = projection.project_and_l2_sq_i32(&z).unwrap();
            // Nonzero public weights deliberately extend beyond both prefixes.
            let a_z_lin: Vec<_> = (0..z.len()).map(|i| scale((i % 83 + 3) as u64)).collect();
            let a_aux_lin: Vec<_> = (0..1 << nu_aux).map(|i| scale(i + 1)).collect();
            let b_eta = a_z_lin[0] * F::from_i64(-5) + a_z_lin[active_z_len - 1] * F::from_u64(3)
                - [0, 2, 3, 6]
                    .into_iter()
                    .map(|i| a_aux_lin[i])
                    .fold(F::zero(), |a, b| a + b);
            let instance = FusedSumcheckInstance {
                projection_plan: plan,
                seed_pi,
                active_z_len,
                active_aux_len: aux.len(),
                nu_aux,
                sum_sq_z,
                y_pi,
                b_eta,
                lambda: (0..plan.num_outputs())
                    .map(|i| scale((i + 3) as u64))
                    .collect(),
                tau_grp: scale(7),
                tau_pad: (0..nu_z).map(|i| scale(u64::from(i) + 9)).collect(),
                tau_aux: (0..nu_aux).map(|i| scale(i as u64 + 11)).collect(),
                gamma_lin: scale(15),
                zeta: scale(21),
                pow_bits_per_round: 2,
            };
            let mut padded_aux = vec![0; 1 << nu_aux];
            padded_aux[..aux.len()].copy_from_slice(&aux);
            let prove = |z: &[i32], aux: &[i8]| {
                let mut transcript = new_prover_channel(b"fused-boundary");
                let proof =
                    prove_fused_sumcheck(&instance, z, aux, &a_z_lin, &a_aux_lin, &mut transcript)
                        .unwrap();
                (proof, transcript.narg_string().to_vec())
            };
            assert_eq!(prove(&z[..active_z_len], &aux), prove(&z, &padded_aux));
        }

        check::<Q128, Q128>(akita_projection::Q128_MODULUS, 18);
        check::<Q64, Ext2<Q64>>(Q64_MODULUS, 16);
    }
}
