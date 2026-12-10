use super::round_zero::eval_round_zero;
use super::*;
use crate::secret::{field_from_i64_ct, mask_field, wipe_fields, SecretFields};
use akita_projection::transpose::PreparedTranspose;
use akita_zk_common::completion::eval_segment_mle_le;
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

    let pad_z_scale = pad_gamma * (F::one() - instance.tau_grp);
    let pad_aux_scale = pad_gamma * instance.tau_grp;
    let split_pad_z = SplitEqLe::new(&instance.tau_pad[..nu_z]);
    let split_pad_aux = SplitEqLe::new(&instance.tau_pad[..nu_aux]);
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
            val += pad_aux_scale * split_pad_aux.eval(idx);
        }
        val
    };

    let prepared = PreparedTranspose::new(projection, &instance.lambda)?;
    let half_z = z.len().div_ceil(2).max(1);
    let z_lin_len = 2 * half_z;
    let mut z_lin = vec![F::zero(); z_lin_len];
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
                *slot += pad_z_scale * split_pad_z.eval(idx);
            }
        }
        Ok::<_, AkitaError>(())
    };
    #[cfg(feature = "parallel")]
    z_lin
        .par_chunks_mut(2 * SLAB_PAIRS)
        .enumerate()
        .try_for_each_init(
            || prepared.evaluator(),
            |eval, (slab, out)| fill_z_lin(eval, slab * 2 * SLAB_PAIRS, out),
        )?;
    #[cfg(not(feature = "parallel"))]
    {
        let mut eval = prepared.evaluator();
        for (slab, out) in z_lin.chunks_mut(2 * SLAB_PAIRS).enumerate() {
            fill_z_lin(&mut eval, slab * 2 * SLAB_PAIRS, out)?;
        }
    }

    let [y0, y1, y2, y3] =
        secret(|| eval_round_zero::<F, PREWEIGHTED_BINARY>(instance, z, aux, &z_lin, eval_aaux))?;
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

    let half_aux = aux.len().div_ceil(2).max(1);
    let mut z_f = SecretFields::new(vec![F::zero(); half_z]);
    let mut lz_f = vec![F::zero(); dom_z / 2];
    let mut aux_f = SecretFields::new(vec![F::zero(); half_aux]);
    let mut laux_f = vec![F::zero(); half_aux];

    let binary_table = [F::zero(), -r0, r0 - F::one(), -F::one()];
    let fold_context = F::precompute(r0);
    secret(|| {
        let fold_z = |p: usize, value: &mut F, weight: &mut F| {
            let a = i64::from(z.get(2 * p).copied().unwrap_or(0));
            let b = i64::from(z.get(2 * p + 1).copied().unwrap_or(0));
            *value = r0.mul_add(field_from_i64_ct::<F>(b - a), field_from_i64_ct::<F>(a));
            *weight = F::fold_one(&fold_context, z_lin[2 * p], z_lin[2 * p + 1]);
        };
        let fold_aux = |p: usize, value: &mut F, weight: &mut F| {
            let a = i64::from(aux.get(2 * p).copied().unwrap_or(0));
            let b = i64::from(aux.get(2 * p + 1).copied().unwrap_or(0));
            *value = if PREWEIGHTED_BINARY {
                let hi = (a & 1) as u64;
                let lo = (b & 1) as u64;
                mask_field(binary_table[1], (hi ^ 1) & lo)
                    + mask_field(binary_table[2], hi & (lo ^ 1))
                    + mask_field(binary_table[3], hi & lo)
            } else {
                r0.mul_add(field_from_i64_ct::<F>(b - a), field_from_i64_ct::<F>(a))
            };
            *weight = F::fold_one(&fold_context, eval_aaux(2 * p), eval_aaux(2 * p + 1));
        };
        fill_pairs(&mut z_f, &mut lz_f, fold_z);
        fill_pairs(&mut aux_f, &mut laux_f, fold_aux);
    })?;
    drop(z_lin);
    // The zero extension has no witness terms, but its public weights are
    // needed when a later round binds a pair across the live boundary.
    let fold_padding =
        |(eval, scratch): &mut (TransposeEvaluator<F, &Projection, &[F]>, Vec<F>),
         (slab, out): (usize, &mut [F])| {
            scratch.resize(2 * out.len(), F::zero());
            fill_z_lin(eval, z_lin_len + slab * 2 * SLAB_PAIRS, scratch)?;
            for (weight, pair) in out.iter_mut().zip(scratch.chunks_exact(2)) {
                *weight = F::fold_one(&fold_context, pair[0], pair[1]);
            }
            Ok::<_, AkitaError>(())
        };
    #[cfg(feature = "parallel")]
    lz_f[half_z..]
        .par_chunks_mut(SLAB_PAIRS)
        .enumerate()
        .try_for_each_init(|| (prepared.evaluator(), Vec::new()), fold_padding)?;
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = (prepared.evaluator(), Vec::new());
        for slab in lz_f[half_z..].chunks_mut(SLAB_PAIRS).enumerate() {
            fold_padding(&mut scratch, slab)?;
        }
    }
    let mut next_values = SecretFields::new(Vec::new());
    let mut next_weights = Vec::new();

    let mut eq_scale = instance.zeta
        * ((F::one() - instance.tau_aux[0]) * (F::one() - r0) + instance.tau_aux[0] * r0);

    // Capture unextended v_z / v_aux right when their respective domain finishes folding.
    let mut v_z_opt = if nu_z == 1 { Some(z_f[0]) } else { None };
    let mut v_aux_opt = if nu_aux == 1 { Some(aux_f[0]) } else { None };

    // ------------------------------------------------------------------------
    // Rounds 1..nu: Parallel folded sumcheck over shrinking tables
    // ------------------------------------------------------------------------
    for round in 1..nu {
        // The only omitted weight needed in this round is the high sibling
        // of a partial Aux pair. Evaluate its public affine and pad blocks.
        let missing_aux_weight = if round < nu_aux && !aux_f.len().is_multiple_of(2) {
            let start = aux_f.len() << round;
            let remaining = a_aux_lin.get(start..).unwrap_or_default();
            let block = &remaining[..remaining.len().min(1 << round)];
            let linear = eval_segment_mle_le(0, block, &r_full);
            let linear = if PREWEIGHTED_BINARY {
                linear
            } else {
                gamma_lin * linear
            };
            let pad = &instance.tau_pad[..nu_aux];
            let high = SplitEqLe::new(&pad[round..]).eval(aux_f.len());
            linear
                + pad_aux_scale
                    * high
                    * eval_suffix_eq_mle(
                        round,
                        active_aux_len.saturating_sub(start),
                        &pad[..round],
                        &r_full,
                    )
        } else {
            F::zero()
        };

        let (z_evals, aux_evals) = secret(|| {
            // Z-part contribution at t = 0, 1, 2, 3.
            let z_evals: [F; 4] = if round < nu_z {
                let half = z_f.len().div_ceil(2);
                let accumulate = |mut sums: [ProductSum<F>; 3], p: usize| {
                    let z0 = z_f[2 * p];
                    let z1 = z_f.get(2 * p + 1).copied().unwrap_or_else(F::zero);
                    let z2 = z1 + z1 - z0;
                    let l0 = lz_f[2 * p];
                    let l1 = lz_f[2 * p + 1];
                    let l2 = l1 + l1 - l0;
                    for ((sum, value), weight) in
                        sums.iter_mut().zip([z0, z1, z2]).zip([l0, l1, l2])
                    {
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
                let split_eq = SplitEqLe::new(&instance.tau_aux[round + 1..nu_aux]);
                let accumulate = |mut sums: [ProductSum<F>; 6], p: usize| {
                    let e_base = eq_scale * split_eq.eval(p);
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

            (z_evals, aux_evals)
        })?;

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

        let fold_context = F::precompute(r_k);
        secret(|| {
            if round < nu_z {
                fold_tables(
                    &mut z_f,
                    &mut lz_f,
                    &mut next_values,
                    &mut next_weights,
                    &fold_context,
                    F::zero(),
                );
                if round + 1 == nu_z {
                    v_z_opt = Some(z_f[0]);
                }
            } else {
                let factor = F::one() - r_k;
                z_f[0] *= factor;
                lz_f[0] *= factor;
            }

            if round < nu_aux {
                fold_tables(
                    &mut aux_f,
                    &mut laux_f,
                    &mut next_values,
                    &mut next_weights,
                    &fold_context,
                    missing_aux_weight,
                );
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
        })?;
    }

    let v_z = v_z_opt.ok_or_else(|| AkitaError::Internal("missing terminal v_z".into()))?;
    let v_aux = v_aux_opt.ok_or_else(|| AkitaError::Internal("missing terminal v_aux".into()))?;
    transcript.append_values(&[v_z, v_aux]);

    // Sanity check terminal identity against cur_claim.
    let expected_terminal = secret(|| {
        z_f[0] * (z_f[0] + lz_f[0])
            + laux_f[0] * aux_f[0]
            + eq_scale * aux_f[0] * (aux_f[0] + F::one())
    })?;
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

fn fill_pairs<F: Field>(
    values: &mut [F],
    weights: &mut [F],
    f: impl Fn(usize, &mut F, &mut F) + Sync,
) {
    #[cfg(feature = "parallel")]
    if values.len() >= PARALLEL_PAIR_THRESHOLD {
        values
            .par_iter_mut()
            .zip(weights)
            .enumerate()
            .for_each(|(i, (v, w))| f(i, v, w));
        return;
    }
    for (i, (v, w)) in values.iter_mut().zip(weights).enumerate() {
        f(i, v, w);
    }
}

fn fold_tables<F: Field + Fold>(
    values: &mut SecretFields<F, Vec<F>>,
    weights: &mut Vec<F>,
    #[cfg_attr(not(feature = "parallel"), allow(unused_variables))] next_values: &mut SecretFields<
        F,
        Vec<F>,
    >,
    #[cfg_attr(not(feature = "parallel"), allow(unused_variables, clippy::ptr_arg))]
    next_weights: &mut Vec<F>,
    context: &F::Ctx,
    last_weight: F,
) {
    let half = values.len().div_ceil(2);
    let weight_half = weights.len().div_ceil(2);
    let fold_value = |values: &[F], i: usize| {
        F::fold_one(
            context,
            values[2 * i],
            values.get(2 * i + 1).copied().unwrap_or_else(F::zero),
        )
    };
    let fold_weight = |weights: &[F], i: usize| {
        F::fold_one(
            context,
            weights[2 * i],
            weights.get(2 * i + 1).copied().unwrap_or(last_weight),
        )
    };
    #[cfg(feature = "parallel")]
    if weight_half >= PARALLEL_PAIR_THRESHOLD {
        next_values.resize(half, F::zero());
        next_weights.resize(weight_half, F::zero());
        let (live_weights, padding_weights) = next_weights.split_at_mut(half);
        next_values
            .par_iter_mut()
            .zip(live_weights)
            .zip(values.par_chunks_mut(2))
            .enumerate()
            .with_min_len(256)
            .for_each(|(i, ((value, weight), pair))| {
                *value = fold_value(pair, 0);
                *weight = fold_weight(weights, i);
                wipe_fields(pair);
            });
        padding_weights
            .par_iter_mut()
            .enumerate()
            .with_min_len(256)
            .for_each(|(i, weight)| *weight = fold_weight(weights, half + i));
        core::mem::swap(values, next_values);
        core::mem::swap(weights, next_weights);
        return;
    }

    for i in 0..half {
        values[i] = fold_value(values, i);
    }
    for i in 0..weight_half {
        weights[i] = fold_weight(weights, i);
    }
    wipe_fields(&mut values[half..]);
    values.truncate(half);
    weights.truncate(weight_half);
}
