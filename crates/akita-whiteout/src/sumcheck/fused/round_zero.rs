use super::{combine_aux_sums_with_tau, FusedSumcheckInstance};
use crate::secret::field_from_i64_ct;
use crate::sumcheck::{eq::SplitEqLe, SLAB_PAIRS};
use akita_error::AkitaError;
use akita_projection::{Projection, TransposeEvaluator};
use jolt_field::{CanonicalEncoding, Field};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(super) fn eval_round_zero<F: Field + CanonicalEncoding + 'static>(
    instance: &FusedSumcheckInstance<F>,
    projection: &Projection,
    z: &[i32],
    aux: &[i8],
    eval_az_raw: impl Fn(usize) -> F + Sync,
    eval_aaux_raw: impl Fn(usize) -> F + Sync,
) -> Result<[F; 4], AkitaError> {
    let nu_aux = instance.nu_aux;
    let gamma_lin = instance.gamma_lin;
    let chunk_len = 2 * SLAB_PAIRS;

    let eval_z_slab_r0 = |eval: &mut TransposeEvaluator<F>,
                          pi_buf: &mut [F],
                          slab_idx: usize,
                          slab: &[i32]|
     -> Result<[F; 3], AkitaError> {
        let elem_start = slab_idx * chunk_len;
        let elem_len = slab.len().next_multiple_of(2);
        eval.eval_slab(elem_start, &mut pi_buf[..elem_len])?;

        // Accumulate pure integer Z(t)^2 terms in u128 (zero field muls!) and
        // Z(t) * L_z(t) terms in F.
        let mut zsq0 = 0u128;
        let mut zsq1 = 0u128;
        let mut zsq2 = 0u128;
        let mut zl0 = F::zero();
        let mut zl1 = F::zero();
        let mut zl2 = F::zero();

        for (local, pair) in slab.chunks(2).enumerate() {
            let idx0 = elem_start + 2 * local;
            let z0_i = i64::from(pair[0]);
            let z1_i = i64::from(pair.get(1).copied().unwrap_or(0));
            let z2_i = 2 * z1_i - z0_i;
            zsq0 += (z0_i * z0_i) as u128;
            zsq1 += (z1_i * z1_i) as u128;
            zsq2 += (i128::from(z2_i) * i128::from(z2_i)) as u128;

            let l0 = gamma_lin.mul_add(eval_az_raw(idx0), pi_buf[2 * local]);
            let l1 = gamma_lin.mul_add(eval_az_raw(idx0 + 1), pi_buf[2 * local + 1]);
            let l2 = l1 + l1 - l0;
            zl0 = field_from_i64_ct::<F>(z0_i).mul_add(l0, zl0);
            zl1 = field_from_i64_ct::<F>(z1_i).mul_add(l1, zl1);
            zl2 = field_from_i64_ct::<F>(z2_i).mul_add(l2, zl2);
        }
        Ok([
            F::from_u128_reduced(zsq0) + zl0,
            F::from_u128_reduced(zsq1) + zl1,
            F::from_u128_reduced(zsq2) + zl2,
        ])
    };

    #[cfg(feature = "parallel")]
    let z_r0: [F; 3] = z
        .par_chunks(chunk_len)
        .enumerate()
        .map_init(
            || {
                let eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)
                    .expect("validated projection and lambda");
                let pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
                (eval, pi_buf)
            },
            |(eval, pi_buf), (slab_idx, slab)| eval_z_slab_r0(eval, pi_buf, slab_idx, slab),
        )
        .try_reduce(
            || [F::zero(); 3],
            |a, b| Ok([a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
        )?;

    #[cfg(not(feature = "parallel"))]
    let z_r0: [F; 3] = {
        let mut eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)?;
        let mut pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
        let mut acc = [F::zero(); 3];
        for (slab_idx, slab) in z.chunks(chunk_len).enumerate() {
            let s = eval_z_slab_r0(&mut eval, &mut pi_buf, slab_idx, slab)?;
            acc[0] += s[0];
            acc[1] += s[1];
            acc[2] += s[2];
        }
        acc
    };

    // Z part has degree 2, so g_z(3) = 3*g_z(2) - 3*g_z(1) + g_z(0).
    let z_r0_t3 = (z_r0[2] + z_r0[2] + z_r0[2]) - (z_r0[1] + z_r0[1] + z_r0[1]) + z_r0[0];

    let split_eq_aux_r0 = SplitEqLe::new(&instance.tau_aux[1..nu_aux]);
    let eval_aux_slab = |(slab_idx, slab): (usize, &[i8])| {
        let mut linear = [F::zero(); 4];
        let mut binary = [F::zero(); 4];
        for (local, pair) in slab.chunks(2).enumerate() {
            let pair_idx = slab_idx * SLAB_PAIRS + local;
            let idx = 2 * pair_idx;
            let mut value = i64::from(pair[0]);
            let delta = i64::from(pair.get(1).copied().unwrap_or(0)) - value;
            let mut lin = eval_aaux_raw(idx);
            let delta_lin = eval_aaux_raw(idx + 1) - lin;
            let eq = split_eq_aux_r0.eval(pair_idx);
            for (linear, binary) in linear.iter_mut().zip(&mut binary) {
                *linear = field_from_i64_ct::<F>(value).mul_add(lin, *linear);
                *binary = F::from_u64((value * (value + 1)) as u64).mul_add(eq, *binary);
                value += delta;
                lin += delta_lin;
            }
        }
        (
            linear.map(|v| v * gamma_lin),
            binary.map(|v| v * instance.zeta),
        )
    };
    let zero = || ([F::zero(); 4], [F::zero(); 4]);
    let merge = |(lin, bin): ([F; 4], [F; 4]), (other_lin, other_bin): ([F; 4], [F; 4])| {
        (
            core::array::from_fn(|j| lin[j] + other_lin[j]),
            core::array::from_fn(|j| bin[j] + other_bin[j]),
        )
    };
    #[cfg(feature = "parallel")]
    let (aux_lin_r0, aux_bin_r0) = aux
        .par_chunks(chunk_len)
        .enumerate()
        .map(eval_aux_slab)
        .reduce(zero, merge);
    #[cfg(not(feature = "parallel"))]
    let (aux_lin_r0, aux_bin_r0) = aux
        .chunks(chunk_len)
        .enumerate()
        .map(eval_aux_slab)
        .fold(zero(), merge);

    let aux_r0 = combine_aux_sums_with_tau(aux_lin_r0, aux_bin_r0, instance.tau_aux[0]);
    let y0 = z_r0[0] + aux_r0[0];
    let y1 = z_r0[1] + aux_r0[1];
    let y2 = z_r0[2] + aux_r0[2];
    let y3 = z_r0_t3 + aux_r0[3];

    Ok([y0, y1, y2, y3])
}
