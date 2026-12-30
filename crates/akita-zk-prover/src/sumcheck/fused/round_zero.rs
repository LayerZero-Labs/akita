use super::{
    combine_aux_sums_with_tau, quadratic_at_0123, quadratic_from_leading, FusedSumcheckInstance,
};
use crate::secret::{mask_field, SmallSignedDot};
use crate::sumcheck::SLAB_PAIRS;
use akita_algebra::{lift_ct, tensor_eq_table, CanonicalEncoding, Field};
use akita_error::AkitaError;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(super) fn eval_round_zero<
    B: Field + CanonicalEncoding,
    F: jolt_field::ExtField<B> + jolt_field::Unreduced + 'static,
    const BINARY: bool,
>(
    instance: &FusedSumcheckInstance<F>,
    z: &[i32],
    aux: &[i8],
    z_lin: &[F],
    eval_aaux: impl Fn(usize) -> F + Sync,
) -> Result<[F; 4], AkitaError> {
    let chunk_len = 2 * SLAB_PAIRS;

    // At every interpolation point, a pair beyond the supplied witness
    // gives 0 * (0 + weight), even when its projection or padding weight
    // is nonzero. An odd final pair still uses both weight coefficients.
    let eval_z_slab = |(slab, values): (usize, &[i32])| {
        let start = slab * chunk_len;
        let mut squares = [0u128; 3];
        // z0, z1 fit i32; 2*z1-z0 fits a signed 34-bit word.
        let mut products = [SmallSignedDot::<F, 31>::new(), SmallSignedDot::new()];
        let mut product_t2 = SmallSignedDot::<F, 33>::new();
        for (local, pair) in values.chunks(2).enumerate() {
            let i = start + 2 * local;
            let z0 = i64::from(pair[0]);
            let z1 = i64::from(pair.get(1).copied().unwrap_or(0));
            let z2 = 2 * z1 - z0;
            squares[0] += (z0 * z0) as u128;
            squares[1] += (z1 * z1) as u128;
            squares[2] += (i128::from(z2) * i128::from(z2)) as u128;

            let l0 = z_lin[i];
            let l1 = z_lin[i + 1];
            products[0].add(z0, l0);
            products[1].add(z1, l1);
            product_t2.add(z2, l1 + l1 - l0);
        }
        let [p0, p1] = products;
        let linear = [p0.reduce(), p1.reduce(), product_t2.reduce()];
        core::array::from_fn(|i| F::from_u128(squares[i]) + linear[i])
    };
    let add_z = |a: [F; 3], b: [F; 3]| core::array::from_fn(|i| a[i] + b[i]);
    let serial_z = || {
        z.chunks(chunk_len)
            .enumerate()
            .map(eval_z_slab)
            .fold([F::zero(); 3], add_z)
    };
    #[cfg(feature = "parallel")]
    let z_sums = if z.len() > chunk_len {
        z.par_chunks(chunk_len)
            .enumerate()
            .map(eval_z_slab)
            .reduce(|| [F::zero(); 3], add_z)
    } else {
        serial_z()
    };
    #[cfg(not(feature = "parallel"))]
    let z_sums = serial_z();

    let split_eq_aux = tensor_eq_table(&instance.tau_aux[1..])?;
    let inner = split_eq_aux.e_in();
    let group_len = 2 * inner.len();
    let eval_aux_slab = |(slab, values): (usize, &[i8])| {
        let mut linear = [F::zero(); 3];
        let mut binary = [F::zero(); 3];
        for (local, pair) in values.chunks(2).enumerate() {
            let p = slab * inner.len() + local;
            let a0 = i64::from(pair[0]);
            let a1 = i64::from(pair.get(1).copied().unwrap_or(0));
            let l0 = eval_aaux(2 * p);
            let l1 = eval_aaux(2 * p + 1);
            let dl = l1 - l0;
            let eq = inner[local];
            if BINARY {
                let bit0 = (a0 & 1) as u64;
                let bit1 = (a1 & 1) as u64;
                linear[0] -= mask_field(l0, bit0);
                linear[1] -= mask_field(l1, bit1);
                linear[2] += mask_field(dl, bit0) - mask_field(dl, bit1);
                binary[2] += mask_field(eq, bit0 ^ bit1);
            } else {
                let delta = a1 - a0;
                for (slot, (a, l)) in linear.iter_mut().zip([(a0, l0), (a1, l1), (delta, dl)]) {
                    *slot = F::lift_base(lift_ct::<B>(a)).mul_add(l, *slot);
                }
                for (slot, q) in
                    binary
                        .iter_mut()
                        .zip([a0 * (a0 + 1), a1 * (a1 + 1), delta * delta])
                {
                    *slot = F::from_u64(q as u64).mul_add(eq, *slot);
                }
            }
        }
        let outer = split_eq_aux.e_out()[slab];
        (linear, binary.map(|x| outer * x))
    };
    let zero = || ([F::zero(); 3], [F::zero(); 3]);
    let merge = |(lin, bin), (other_lin, other_bin)| (add_z(lin, other_lin), add_z(bin, other_bin));
    let serial_aux = || {
        aux.chunks(group_len)
            .enumerate()
            .map(eval_aux_slab)
            .fold(zero(), merge)
    };
    #[cfg(feature = "parallel")]
    let (lin, bin) = if aux.len() > chunk_len {
        aux.par_chunks(group_len)
            .enumerate()
            .map(eval_aux_slab)
            .reduce(zero, merge)
    } else {
        serial_aux()
    };
    #[cfg(not(feature = "parallel"))]
    let (lin, bin) = serial_aux();

    let binary = if BINARY {
        let twice = bin[2] + bin[2];
        [F::zero(), F::zero(), twice, twice + twice + twice]
    } else {
        quadratic_from_leading(bin)
    };
    let aux_sums = combine_aux_sums_with_tau(
        quadratic_from_leading(lin),
        binary.map(|v| v * instance.zeta),
        instance.tau_aux[0],
    );
    let z_sums = quadratic_at_0123(z_sums);
    Ok(core::array::from_fn(|i| z_sums[i] + aux_sums[i]))
}
