//! Constant-time CRT-NTT conversions.

use super::{CrtNttParamSet, CyclotomicCrtNtt};
use crate::ntt::butterfly::forward_ntt;

impl<const K: usize, const D: usize> CyclotomicCrtNtt<i32, K, D> {
    /// Overwrite `self` with the negacyclic CRT+NTT image of centered `i32`
    /// coefficients, in time and with memory addresses independent of their
    /// values: one Montgomery product per residue, no lookup table, and no
    /// strategy chosen from the magnitudes.
    ///
    /// Every `i32` is exact: with `R = 2^32`, its Montgomery product with
    /// `R² mod p` stays below `p · 2^31` in magnitude.
    ///
    /// Timing assumes data-independent target integer arithmetic and forward
    /// NTT kernels. Parameters and CPU dispatch are public.
    pub fn assign_centered_i32_ct(
        &mut self,
        coeffs: &[i32; D],
        params: &CrtNttParamSet<i32, K, D>,
    ) {
        for ((limb, prime), tw) in self
            .limbs
            .iter_mut()
            .zip(params.primes.iter())
            .zip(params.twiddles.iter())
        {
            for (dst, &coefficient) in limb.iter_mut().zip(coeffs) {
                *dst = prime.from_canonical(coefficient);
            }
            forward_ntt(limb, *prime, tw, params.kernel_plan);
        }
    }
}
