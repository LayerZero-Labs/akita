//! Public-input batched CRT reconstruction.

#[cfg(test)]
#[path = "radix_sum_tests.rs"]
mod tests;

use super::{CrtNttConvertibleField, CrtNttParamSet, CyclotomicCrtNtt};
use crate::ntt::butterfly::{inverse_ntt, NttTwiddles};
use crate::{CyclotomicRing, MontCoeff, PrimeWidth};
use akita_error::AkitaError;
use std::sync::{Arc, OnceLock};

/// Radix bits of [`CyclotomicCrtNtt::radix_sum_to_ring`] planes.
pub const RADIX_SUM_BITS: u32 = 32;
/// Maximum planes whose shifted residues fit in `u128`.
pub const RADIX_SUM_PLANES: usize = 4;

/// Field-independent CRT constants shared by all products under one parameter set.
/// The inverse tables are built on first use. Their initialization state does
/// not affect parameter equality.
#[derive(Clone, Debug)]
pub(super) struct RadixCrt<W: PrimeWidth, const K: usize, const D: usize> {
    cofactors: [[u64; K]; K],
    modulus: [u64; K],
    reciprocal_bits: [u64; K],
    inverse: Arc<OnceLock<Box<[NttTwiddles<W, D>]>>>,
}

impl<W: PrimeWidth, const K: usize, const D: usize> PartialEq for RadixCrt<W, K, D> {
    fn eq(&self, other: &Self) -> bool {
        self.cofactors == other.cofactors
            && self.modulus == other.modulus
            && self.reciprocal_bits == other.reciprocal_bits
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> Eq for RadixCrt<W, K, D> {}

impl<W: PrimeWidth, const K: usize, const D: usize> RadixCrt<W, K, D> {
    pub(super) fn new(moduli: &[u64; K]) -> Self {
        Self {
            cofactors: core::array::from_fn(|skip| {
                Self::product(
                    moduli
                        .iter()
                        .copied()
                        .enumerate()
                        .filter_map(|(i, p)| (i != skip).then_some(p)),
                )
            }),
            modulus: Self::product(moduli.iter().copied()),
            reciprocal_bits: moduli.map(|p| (1.0 / p as f64).to_bits()),
            inverse: Arc::default(),
        }
    }

    fn product(primes: impl Iterator<Item = u64>) -> [u64; K] {
        let mut words = core::array::from_fn(|i| u64::from(i == 0));
        for prime in primes {
            let mut carry = 0;
            for word in &mut words {
                let wide = u128::from(*word) * u128::from(prime) + carry;
                *word = wide as u64;
                carry = wide >> 64;
            }
        }
        words
    }
}

/// Lift the CRT constants into the output field once for all columns and passes.
pub(super) struct RadixReconstruction<'a, F, W: PrimeWidth, const K: usize, const D: usize> {
    weights: [F; K],
    neg_modulus: F,
    reciprocals: [f64; K],
    inverse: &'a [NttTwiddles<W, D>],
}

impl<'a, F: CrtNttConvertibleField, W: PrimeWidth, const K: usize, const D: usize>
    RadixReconstruction<'a, F, W, K, D>
{
    pub(super) fn new(params: &'a CrtNttParamSet<W, K, D>) -> Self {
        let radix = F::from_u128_reduced(1 << 64);
        let lift = |words: &[u64; K]| {
            words.iter().rev().fold(F::zero(), |acc, &word| {
                acc.mul_add(radix, F::from_u64(word))
            })
        };
        let weights = params.radix_crt.cofactors.each_ref().map(lift);
        let inverse = params.radix_crt.inverse.get_or_init(|| {
            params
                .twiddles
                .iter()
                .zip(params.primes)
                .zip(params.garner.crt_inverse())
                .map(|((twiddles, prime), &factor)| {
                    let mut inverse = twiddles.clone();
                    // Multiply the Montgomery table by the plain cofactor inverse.
                    // The final NTT multiplication then leaves a canonical residue.
                    let factor = MontCoeff::from_raw(W::from_i64(factor as i64));
                    inverse.d_inv_psi_inv =
                        inverse.d_inv_psi_inv.map(|value| prime.mul(value, factor));
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    {
                        inverse.quotients = crate::ntt::avx::MontQuotients::compute(
                            prime,
                            &inverse.fwd_twiddles,
                            &inverse.inv_twiddles,
                            &inverse.psi_pows,
                            &inverse.psi_pows_r2,
                            &inverse.d_inv_psi_inv,
                            inverse.d_inv,
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        inverse.barrett = W::neon_tables(
                            prime,
                            &inverse.fwd_twiddles,
                            &inverse.inv_twiddles,
                            &inverse.psi_pows,
                            &inverse.d_inv_psi_inv,
                            inverse.d_inv,
                        );
                    }
                    inverse
                })
                .collect()
        });
        Self {
            weights,
            neg_modulus: -lift(&params.radix_crt.modulus),
            reciprocals: params.radix_crt.reciprocal_bits.map(f64::from_bits),
            inverse,
        }
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> CyclotomicCrtNtt<W, K, D> {
    /// `Σ_l 2^{32·l} · X_l` in `F`, where `X_l` is the centered integer whose
    /// residues `planes[l]` holds: the weighted sum of up to four planes,
    /// reconstructed by explicit CRT with one field image per coefficient
    /// for all of them, where [`Self::to_ring`] reconstructs each plane by
    /// Garner and lifts it into `F` on its own.
    ///
    /// With `P` the product of the primes and `M_k = P/p_k`, each residue
    /// `x_k` gives `y_k = x_k · M_k^{-1} mod p_k`, and
    /// `X = Σ_k y_k·M_k − u·P` for `u = round(Σ_k y_k/p_k)`. Summed over the
    /// planes, `Σ_l 2^{32·l}·y_{l,k}` and `Σ_l 2^{32·l}·u_l` are exact in
    /// `u128` (every prime is below 2^31, so the shifted terms do not
    /// overlap), which leaves `K + 1` field products per coefficient.
    ///
    /// WARNING: every `X_l` must satisfy `|X_l| < P/4`. `u` is rounded in
    /// `f64`, and the margin keeps `Σ_k y_k/p_k` within `1/4` of it; a plane
    /// past the bound yields a wrong value, not an error. Size the planes
    /// with [`CrtCapacity::supports`](crate::CrtCapacity::supports) at twice
    /// their coefficient bound (`supports` already doubles the bound it
    /// receives, so passing twice the bound checks `4·B < P` for a plane
    /// bound `B`).
    ///
    /// Not constant time: the residues are read through `f64` rounding.
    /// The planes must be public.
    pub fn radix_sum_to_ring<F: CrtNttConvertibleField>(
        planes: &[Self],
        params: &CrtNttParamSet<W, K, D>,
    ) -> Result<CyclotomicRing<F, D>, AkitaError> {
        if planes.len() > RADIX_SUM_PLANES {
            return Err(AkitaError::InvalidSize {
                expected: RADIX_SUM_PLANES,
                actual: planes.len(),
            });
        }
        Ok(Self::radix_sum_prepared(
            planes,
            params,
            &RadixReconstruction::new(params),
        ))
    }

    pub(super) fn radix_sum_prepared<F: CrtNttConvertibleField>(
        planes: &[Self],
        params: &CrtNttParamSet<W, K, D>,
        recon: &RadixReconstruction<'_, F, W, K, D>,
    ) -> CyclotomicRing<F, D> {
        let mut sums = [[[0u32; RADIX_SUM_PLANES]; K]; D];
        let mut quotients = [[0u32; RADIX_SUM_PLANES]; D];
        for (word, plane) in planes.iter().enumerate() {
            let mut fractions = [0f64; D];
            for (k, ((limb, prime), twiddles)) in plane
                .limbs
                .iter()
                .zip(params.primes.iter())
                .zip(recon.inverse.iter())
                .enumerate()
            {
                let mut limb = *limb;
                inverse_ntt(&mut limb, *prime, twiddles, params.kernel_plan);
                for ((sum, fraction), residue) in sums.iter_mut().zip(&mut fractions).zip(limb) {
                    let y = prime.normalize(residue).raw().to_i64() as u32;
                    sum[k][word] = y;
                    *fraction += f64::from(y) * recon.reciprocals[k];
                }
            }
            for (quotient, fraction) in quotients.iter_mut().zip(fractions) {
                quotient[word] = fraction.round() as u32;
            }
        }
        // Each residue and rounded quotient occupies one 32-bit word per plane.
        let pack = |[a, b, c, d]: [u32; RADIX_SUM_PLANES]| {
            let lo = u64::from(a) | (u64::from(b) << 32);
            let hi = u64::from(c) | (u64::from(d) << 32);
            F::from_u128_reduced(u128::from(lo) | (u128::from(hi) << 64))
        };
        CyclotomicRing::from_coefficients(std::array::from_fn(|index| {
            let digits = sums[index].map(pack);
            pack(quotients[index])
                .mul_add(recon.neg_modulus, F::dot_product(&digits, &recon.weights))
        }))
    }
}
