use super::{combine_aux_sums_with_tau, quadratic_at_0123, FusedSumcheckInstance};
use crate::secret::SmallSignedDot;
use crate::sumcheck::{eq::SplitEqLe, SLAB_PAIRS};
use jolt_field::{CanonicalEncoding, Field};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub(super) fn eval_round_zero<F: Field + CanonicalEncoding + 'static, const BINARY: bool>(
    instance: &FusedSumcheckInstance<F>,
    z: &[i32],
    aux: &[i8],
    z_lin: &[F],
    eval_aaux: impl Fn(usize) -> F + Sync,
) -> [F; 4] {
    let chunk_len = 2 * SLAB_PAIRS;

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
        core::array::from_fn(|i| F::from_u128_reduced(squares[i]) + linear[i])
    };
    let add_z = |a: [F; 3], b: [F; 3]| core::array::from_fn(|i| a[i] + b[i]);
    #[cfg(feature = "parallel")]
    let z_sums = z
        .par_chunks(chunk_len)
        .enumerate()
        .map(eval_z_slab)
        .reduce(|| [F::zero(); 3], add_z);
    #[cfg(not(feature = "parallel"))]
    let z_sums = z
        .chunks(chunk_len)
        .enumerate()
        .map(eval_z_slab)
        .fold([F::zero(); 3], add_z);

    let split_eq_aux = SplitEqLe::new(&instance.tau_aux[1..]);
    let eval_aux_slab = |(slab, values): (usize, &[i8])| {
        let mut linear = [F::zero(); 3];
        let mut binary = [F::zero(); 3];
        for (local, pair) in values.chunks(2).enumerate() {
            let p = slab * SLAB_PAIRS + local;
            let a0 = i64::from(pair[0]);
            let a1 = i64::from(pair.get(1).copied().unwrap_or(0));
            let a2 = 2 * a1 - a0;
            let l0 = eval_aaux(2 * p);
            let l1 = eval_aaux(2 * p + 1);
            let l2 = l1 + l1 - l0;
            linear[0] = crate::secret::field_from_i64_ct::<F>(a0).mul_add(l0, linear[0]);
            linear[1] = crate::secret::field_from_i64_ct::<F>(a1).mul_add(l1, linear[1]);
            linear[2] = crate::secret::field_from_i64_ct::<F>(a2).mul_add(l2, linear[2]);

            let eq = split_eq_aux.eval(p);
            if BINARY {
                // Over {-1, 0}, endpoint terms vanish and delta^2 is 1
                // exactly when the two bits differ. A field product by
                // this bit avoids a secret branch or gather.
                let different = F::from_u64(((a0 ^ a1) & 1) as u64);
                binary[2] = different.mul_add(eq, binary[2]);
            } else {
                for (slot, a) in binary.iter_mut().zip([a0, a1, a2]) {
                    *slot = F::from_u64((a * (a + 1)) as u64).mul_add(eq, *slot);
                }
            }
        }
        (linear, binary)
    };
    let zero = || ([F::zero(); 3], [F::zero(); 3]);
    let merge = |(lin, bin), (other_lin, other_bin)| (add_z(lin, other_lin), add_z(bin, other_bin));
    #[cfg(feature = "parallel")]
    let (lin, bin) = aux
        .par_chunks(chunk_len)
        .enumerate()
        .map(eval_aux_slab)
        .reduce(zero, merge);
    #[cfg(not(feature = "parallel"))]
    let (lin, bin) = aux
        .chunks(chunk_len)
        .enumerate()
        .map(eval_aux_slab)
        .fold(zero(), merge);

    let binary = if BINARY {
        let twice = bin[2] + bin[2];
        [F::zero(), F::zero(), twice, twice + twice + twice]
    } else {
        quadratic_at_0123(bin)
    };
    let aux_sums = combine_aux_sums_with_tau(
        quadratic_at_0123(lin),
        binary.map(|v| v * instance.zeta),
        instance.tau_aux[0],
    );
    let z_sums = quadratic_at_0123(z_sums);
    core::array::from_fn(|i| z_sums[i] + aux_sums[i])
}
