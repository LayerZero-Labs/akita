//! Karatsuba product of coefficient vectors, before negacyclic reduction.

use crate::Field;

/// `a * b` in `F[X]`, without reduction modulo `X^n + 1`: on return
/// `out[k]` is the coefficient of `X^k` for `k < 2n - 1` and `out[2n - 1]`
/// is zero. Karatsuba recursion down to 8 x 8 schoolbook blocks takes 1728
/// multiplications at `n = 64`, against 4096 for [`CyclotomicRing`]'s `Mul`.
///
/// Control flow and addresses depend only on `n`. Every intermediate value
/// lives in `out` or `scratch`, so a caller with secret inputs can wipe both.
///
/// # Panics
///
/// Panics unless `a` and `b` have the same power-of-two length `n`,
/// `out.len() == 2 * n` and `scratch.len() >= 4 * n`.
///
/// [`CyclotomicRing`]: crate::CyclotomicRing
pub fn karatsuba_product<F: Field>(a: &[F], b: &[F], out: &mut [F], scratch: &mut [F]) {
    let n = a.len();
    assert!(
        n.is_power_of_two() && b.len() == n && out.len() == 2 * n && scratch.len() >= 4 * n,
        "karatsuba_product needs equal power-of-two operands, 2n outputs and 4n scratch"
    );
    multiply(a, b, out, scratch);
}

fn multiply<F: Field>(a: &[F], b: &[F], out: &mut [F], scratch: &mut [F]) {
    let n = a.len();
    if n <= 8 {
        out.fill(F::zero());
        for (i, &ai) in a.iter().enumerate() {
            for (dst, &bj) in out[i..].iter_mut().zip(b) {
                *dst = ai.mul_add(bj, *dst);
            }
        }
        return;
    }

    let half = n / 2;
    let (a0, a1) = a.split_at(half);
    let (b0, b1) = b.split_at(half);
    let (cross, rest) = scratch.split_at_mut(n);
    let (sums, next) = rest.split_at_mut(n);
    let (a_sum, b_sum) = sums.split_at_mut(half);
    let (lo, hi) = out.split_at_mut(n);
    multiply(a0, b0, lo, next);
    multiply(a1, b1, hi, next);
    for i in 0..half {
        a_sum[i] = a0[i] + a1[i];
        b_sum[i] = b0[i] + b1[i];
    }
    multiply(a_sum, b_sum, cross, next);
    for i in 0..n {
        cross[i] -= lo[i] + hi[i];
    }
    for (dst, &v) in out[half..][..n].iter_mut().zip(cross.iter()) {
        *dst += v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CyclotomicRing, Ring, Zero};
    use jolt_field::{Prime128Offset275, Prime64Offset59};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn check<F: Field, const D: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let a = CyclotomicRing::<F, D>::random(&mut rng);
        let b = CyclotomicRing::<F, D>::random(&mut rng);
        let mut out = vec![F::zero(); 2 * D];
        let mut scratch = vec![F::zero(); 4 * D];
        karatsuba_product(a.coefficients(), b.coefficients(), &mut out, &mut scratch);
        let mut schoolbook = vec![F::zero(); 2 * D];
        for (i, &ai) in a.coefficients().iter().enumerate() {
            for (j, &bj) in b.coefficients().iter().enumerate() {
                schoolbook[i + j] += ai * bj;
            }
        }
        assert_eq!(out, schoolbook, "D={D}");
        let reduced =
            CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|i| out[i] - out[i + D]));
        assert_eq!(reduced, a * b, "D={D}");
    }

    #[test]
    fn karatsuba_product_matches_schoolbook() {
        check::<Prime64Offset59, 1>(1);
        check::<Prime64Offset59, 8>(2);
        check::<Prime64Offset59, 16>(3);
        check::<Prime64Offset59, 64>(4);
        check::<Prime128Offset275, 64>(5);
        check::<Prime128Offset275, 256>(6);
    }

    #[test]
    #[should_panic(expected = "power-of-two")]
    fn karatsuba_product_rejects_short_scratch() {
        let a = [Prime64Offset59::from_u64(3); 16];
        let mut out = [Prime64Offset59::zero(); 32];
        let mut scratch = [Prime64Offset59::zero(); 63];
        karatsuba_product(&a, &a, &mut out, &mut scratch);
    }
}
