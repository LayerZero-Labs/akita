use super::{combine_aux_sums_with_tau, FusedSumcheckInstance};
#[cfg(feature = "parallel")]
use crate::sumcheck::PARALLEL_PAIR_THRESHOLD;
use crate::sumcheck::{eq::SplitEqLe, SLAB_PAIRS};
use akita_error::AkitaError;
use akita_projection::{Projection, TransposeEvaluator};
use jolt_field::{CanonicalEncoding, Field};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(super) fn eval_round_zero<F: Field + CanonicalEncoding>(
    instance: &FusedSumcheckInstance<F>,
    projection: &Projection,
    z: &[i32],
    aux: &[i8],
    eval_az_raw: impl Fn(usize) -> F + Sync,
    eval_aaux_raw: impl Fn(usize) -> F + Sync,
) -> Result<[F; 4], AkitaError> {
    let nu_aux = instance.nu_aux;
    let half_z = 1usize << (instance.nu_z() - 1);
    let gamma_lin = instance.gamma_lin;
    let num_z_slabs = half_z.div_ceil(SLAB_PAIRS);

    let eval_z_slab_r0 = |eval: &mut TransposeEvaluator<F>,
                          pi_buf: &mut [F],
                          slab_idx: usize|
     -> Result<[F; 3], AkitaError> {
        let pair_start = slab_idx * SLAB_PAIRS;
        let pair_end = (pair_start + SLAB_PAIRS).min(half_z);
        let pairs = pair_end - pair_start;
        let elem_start = pair_start * 2;
        if elem_start >= z.len() {
            // Every entry in this slab has z == 0, so Z(t) * (Z(t) + L_z(t)) == 0 identically.
            return Ok([F::zero(); 3]);
        }
        let elem_len = pairs * 2;

        eval.eval_slab(elem_start, &mut pi_buf[..elem_len])?;

        // Accumulate pure integer Z(t)^2 terms in u128 (zero field muls!) and
        // Z(t) * L_z(t) terms in F.
        let mut zsq0 = 0u128;
        let mut zsq1 = 0u128;
        let mut zsq2 = 0u128;
        let mut zl0 = F::zero();
        let mut zl1 = F::zero();
        let mut zl2 = F::zero();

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
            if z0_i == 0 && z1_i == 0 {
                continue;
            }
            let z2_i = 2 * z1_i - z0_i;

            zsq0 += (z0_i * z0_i) as u128;
            zsq1 += (z1_i * z1_i) as u128;
            zsq2 += (z2_i * z2_i) as u128;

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
            let l2 = l1 + l1 - l0;

            if z0_i != 0 {
                zl0 += F::from_i64(z0_i) * l0;
            }
            if z1_i != 0 {
                zl1 += F::from_i64(z1_i) * l1;
            }
            if z2_i != 0 {
                zl2 += F::from_i64(z2_i) * l2;
            }
        }
        Ok([
            F::from_u128_reduced(zsq0) + zl0,
            F::from_u128_reduced(zsq1) + zl1,
            F::from_u128_reduced(zsq2) + zl2,
        ])
    };

    #[cfg(feature = "parallel")]
    let z_r0: [F; 3] = (0..num_z_slabs)
        .into_par_iter()
        .map_init(
            || {
                let eval = TransposeEvaluator::new(projection.clone(), &instance.lambda)
                    .expect("validated projection and lambda");
                let pi_buf = vec![F::zero(); 2 * SLAB_PAIRS];
                (eval, pi_buf)
            },
            |(eval, pi_buf), slab_idx| eval_z_slab_r0(eval, pi_buf, slab_idx),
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
        for slab_idx in 0..num_z_slabs {
            let s = eval_z_slab_r0(&mut eval, &mut pi_buf, slab_idx)?;
            acc[0] += s[0];
            acc[1] += s[1];
            acc[2] += s[2];
        }
        acc
    };

    // Z part has degree 2, so g_z(3) = 3*g_z(2) - 3*g_z(1) + g_z(0).
    let z_r0_t3 = (z_r0[2] + z_r0[2] + z_r0[2]) - (z_r0[1] + z_r0[1] + z_r0[1]) + z_r0[0];

    // Round 0 Aux part over 0..half_aux (using SplitEqLe for tau_aux[1..]).
    let half_aux = 1usize << (nu_aux - 1);
    let split_eq_aux_r0 = SplitEqLe::new(&instance.tau_aux[1..nu_aux]);
    let eq_scale_init = instance.zeta;

    let eval_aux_pair_r0 = |pair: usize| -> ([F; 4], [F; 4]) {
        let idx0 = 2 * pair;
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
        let a2_i = 2 * a1_i - a0_i;
        let a3_i = 3 * a1_i - 2 * a0_i;

        let la0 = gamma_lin * eval_aaux_raw(idx0);
        let la1 = gamma_lin * eval_aaux_raw(idx1);
        let d_la = la1 - la0;
        let la2 = la1 + d_la;
        let la3 = la2 + d_la;

        let lin = [
            if a0_i == 0 {
                F::zero()
            } else {
                F::from_i64(a0_i) * la0
            },
            if a1_i == 0 {
                F::zero()
            } else {
                F::from_i64(a1_i) * la1
            },
            if a2_i == 0 {
                F::zero()
            } else {
                F::from_i64(a2_i) * la2
            },
            if a3_i == 0 {
                F::zero()
            } else {
                F::from_i64(a3_i) * la3
            },
        ];

        let e_base = eq_scale_init * split_eq_aux_r0.eval(pair);
        let q0 = a0_i * (a0_i + 1);
        let q1 = a1_i * (a1_i + 1);
        let q2 = a2_i * (a2_i + 1);
        let q3 = a3_i * (a3_i + 1);
        let bin = [
            if q0 == 0 {
                F::zero()
            } else {
                F::from_i64(q0) * e_base
            },
            if q1 == 0 {
                F::zero()
            } else {
                F::from_i64(q1) * e_base
            },
            if q2 == 0 {
                F::zero()
            } else {
                F::from_i64(q2) * e_base
            },
            if q3 == 0 {
                F::zero()
            } else {
                F::from_i64(q3) * e_base
            },
        ];
        (lin, bin)
    };

    #[cfg(feature = "parallel")]
    let (aux_lin_r0, aux_bin_r0) = if half_aux >= PARALLEL_PAIR_THRESHOLD {
        (0..half_aux)
            .into_par_iter()
            .fold(
                || ([F::zero(); 4], [F::zero(); 4]),
                |(mut lin_acc, mut bin_acc), p| {
                    let (l, b) = eval_aux_pair_r0(p);
                    for j in 0..4 {
                        lin_acc[j] += l[j];
                        bin_acc[j] += b[j];
                    }
                    (lin_acc, bin_acc)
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
        let mut lin_acc = [F::zero(); 4];
        let mut bin_acc = [F::zero(); 4];
        for p in 0..half_aux {
            let (l, b) = eval_aux_pair_r0(p);
            for j in 0..4 {
                lin_acc[j] += l[j];
                bin_acc[j] += b[j];
            }
        }
        (lin_acc, bin_acc)
    };

    #[cfg(not(feature = "parallel"))]
    let (aux_lin_r0, aux_bin_r0) = {
        let mut lin_acc = [F::zero(); 4];
        let mut bin_acc = [F::zero(); 4];
        for p in 0..half_aux {
            let (l, b) = eval_aux_pair_r0(p);
            for j in 0..4 {
                lin_acc[j] += l[j];
                bin_acc[j] += b[j];
            }
        }
        (lin_acc, bin_acc)
    };

    let aux_r0 = combine_aux_sums_with_tau(aux_lin_r0, aux_bin_r0, instance.tau_aux[0]);
    let y0 = z_r0[0] + aux_r0[0];
    let y1 = z_r0[1] + aux_r0[1];
    let y2 = z_r0[2] + aux_r0[2];
    let y3 = z_r0_t3 + aux_r0[3];

    Ok([y0, y1, y2, y3])
}
