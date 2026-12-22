//! CRT+NTT-domain representation of cyclotomic ring elements.

mod constant_time;
mod radix_sum;
pub use radix_sum::{RADIX_SUM_BITS, RADIX_SUM_PLANES};

use std::array::from_fn;

use crate::ntt::butterfly::NttTwiddles;
use crate::ntt::crt::GarnerData;
use crate::ntt::field_limbs::FieldLimbScales;
use crate::ntt::prime::{MontCoeff, NttPrime, PrimeWidth, I32_LAZY_DOT_BATCH};
use crate::{CanonicalEncoding, CrtCapacity, Field, NttKernelPlan};

/// CRT+NTT-domain representation of a cyclotomic ring element.
///
/// Stores `K` arrays of `D` [`MontCoeff<W>`] values, one per CRT prime.
/// Multiplication is pointwise per prime.
#[repr(transparent)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CyclotomicCrtNtt<W: PrimeWidth, const K: usize, const D: usize> {
    /// Per-prime NTT-domain Montgomery limbs.
    pub limbs: [[MontCoeff<W>; D]; K],
}

/// Field types that can convert to/from the CRT+NTT representation.
///
/// Blanket-implemented for all `Field + CanonicalEncoding` types.
pub trait CrtNttConvertibleField: Field + CanonicalEncoding {}

impl<F: Field + CanonicalEncoding> CrtNttConvertibleField for F {}

/// Bundled CRT+NTT parameters for a fixed width/prime-count/degree tuple.
///
/// Keeps primes/twiddles/Garner constants consistent and avoids passing them
/// independently at every call site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrtNttParamSet<W: PrimeWidth, const K: usize, const D: usize> {
    /// CRT primes with Montgomery constants.
    pub primes: [NttPrime<W>; K],
    /// Per-prime twiddle tables for forward/inverse NTT.
    ///
    /// Boxed because the tables dominate the parameter set (about 200 KB at
    /// `K = 6`, `D = 1024`); inline, every by-value holder of the parameters
    /// would carry them.
    pub twiddles: Box<[NttTwiddles<W, D>; K]>,
    /// Garner reconstruction constants for CRT lift-back.
    pub garner: GarnerData<K>,
    /// Per-prime constants for reducing field coefficients into residues.
    field_scales: [FieldLimbScales; K],
    radix_crt: radix_sum::RadixCrt<W, K, D>,
    /// Host arithmetic kernels selected when this parameter set was prepared.
    kernel_plan: NttKernelPlan,
}

mod convert;
mod lut;
mod mixed;
mod ops;
#[cfg(test)]
mod tests;

pub use lut::{CenteredMontLut, DigitMontLut};
pub use mixed::{
    cyclic_ntt_with_i16_tail_to_ring, mat_vec_i16_with_tail, ntt_with_i16_tail_to_ring,
    I16TailParams,
};

impl<W: PrimeWidth, const K: usize, const D: usize> CrtNttParamSet<W, K, D> {
    /// Host kernel plan selected when these parameters were prepared.
    #[must_use]
    pub const fn kernel_plan(&self) -> NttKernelPlan {
        self.kernel_plan
    }

    /// Number of contiguous products the prepared backend can reduce as one
    /// pointwise dot batch. A value of one preserves column-at-a-time traversal.
    #[must_use]
    pub const fn pointwise_dot_batch_size(&self) -> usize {
        if self.uses_lazy_i32_dot() {
            I32_LAZY_DOT_BATCH
        } else {
            1
        }
    }

    pub(crate) const fn uses_lazy_i32_dot(&self) -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            core::mem::size_of::<W>() == core::mem::size_of::<i32>()
                && self.kernel_plan.uses_avx2_i32_dot()
        }
        #[cfg(target_arch = "aarch64")]
        {
            core::mem::size_of::<W>() == core::mem::size_of::<i32>() && self.kernel_plan.uses_neon()
        }
        #[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
        {
            crate::ntt::jolt::selected::<W, D>(self.kernel_plan)
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "x86_64",
            all(feature = "ntt-inline", target_arch = "riscv64")
        )))]
        {
            false
        }
    }

    /// Build a full parameter set from CRT primes.
    ///
    /// Computes per-prime twiddles and Garner reconstruction constants.
    pub fn new(primes: [NttPrime<W>; K]) -> Self {
        // Collect on the heap: a `[NttTwiddles; K]` value would take hundreds
        // of kilobytes of stack before boxing.
        let twiddles = primes
            .iter()
            .map(|&prime| NttTwiddles::compute(prime))
            .collect::<Box<[_]>>()
            .try_into()
            .expect("one twiddle table per prime");
        let garner = GarnerData::compute(&primes);
        let radix_crt = radix_sum::RadixCrt::new(garner.moduli());
        Self {
            primes,
            twiddles,
            garner,
            field_scales: primes.map(FieldLimbScales::new),
            radix_crt,
            kernel_plan: NttKernelPlan::detect::<W>(),
        }
    }

    /// Exact CRT product capacity of this parameter set.
    pub fn crt_capacity(&self) -> CrtCapacity {
        CrtCapacity::from_prime_moduli(self.primes.iter().map(|prime| prime.p.to_i64() as u128))
    }

    fn reconstruct<F: CrtNttConvertibleField>(&self, canonical: &[[W; D]; K]) -> [F; D] {
        let (weights, _) = self.garner.field_weights::<F>();
        let mut digits = canonical.map(|limb| limb.map(|residue| residue.to_i64()));
        self.garner.centered_mixed_radix(&mut digits);
        from_fn(|index| {
            self.garner
                .digits_to_field(&from_fn(|limb| digits[limb][index]), &weights)
        })
    }

    /// Constant-time CRT reconstruction sharing [`GarnerData`]'s precomputed
    /// inverse, Shoup quotient, and lift tables.
    ///
    /// Uses masked centering and Garner mixed-radix reduction with biased field
    /// lifts ([`crate::lift_biased`]) so neither control flow nor multiplier
    /// operands depend on zero or sign bits of secret digits, and wipes the
    /// intermediate mixed-radix digit buffer on both normal return and unwind
    /// exits.
    fn reconstruct_ct<F: CrtNttConvertibleField>(&self, canonical: &[[W; D]; K]) -> [F; D] {
        let (weights, _) = self.garner.field_weights::<F>();
        let mut digits = WipingBuf::new(canonical.map(|limb| limb.map(|residue| residue.to_i64())));
        self.garner.centered_mixed_radix_ct(&mut digits);
        let bias = weights.iter().fold(F::zero(), |sum, &weight| sum + weight)
            * F::from_u64(crate::LIFT_BIAS);
        from_fn(|index| {
            crate::ntt::crt::digits_to_field_ct(
                &from_fn(|limb| digits[limb][index]),
                &weights,
                bias,
            )
        })
    }
}

pub(super) trait WipeBuffer {
    fn wipe_buffer(&mut self);
}

impl<W: PrimeWidth, const D: usize> WipeBuffer for [MontCoeff<W>; D] {
    #[inline]
    fn wipe_buffer(&mut self) {
        for slot in self.iter_mut() {
            // SAFETY: `slot` points to a valid, aligned `MontCoeff<W>`.
            unsafe {
                core::ptr::write_volatile(slot, MontCoeff::from_raw(W::default()));
            }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> WipeBuffer for [[W; D]; K] {
    #[inline]
    fn wipe_buffer(&mut self) {
        for limb in self.iter_mut() {
            for slot in limb.iter_mut() {
                // SAFETY: `slot` points to a valid, aligned prime-width integer.
                unsafe {
                    core::ptr::write_volatile(slot, W::default());
                }
            }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl<const K: usize, const D: usize> WipeBuffer for [[i64; D]; K] {
    #[inline]
    fn wipe_buffer(&mut self) {
        for limb in self.iter_mut() {
            for slot in limb.iter_mut() {
                // SAFETY: `slot` points to a valid, aligned `i64`.
                unsafe {
                    core::ptr::write_volatile(slot, 0i64);
                }
            }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Stack drop-guard that volatile-zeros a secret buffer on both normal return
/// and unwind exits.
pub(super) struct WipingBuf<T: WipeBuffer>(T);

impl<T: WipeBuffer> WipingBuf<T> {
    #[inline]
    pub(super) fn new(value: T) -> Self {
        Self(value)
    }

    #[inline]
    pub(super) fn wipe(&mut self) {
        self.0.wipe_buffer();
    }
}

impl<T: WipeBuffer> core::ops::Deref for WipingBuf<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: WipeBuffer> core::ops::DerefMut for WipingBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T: WipeBuffer> Drop for WipingBuf<T> {
    fn drop(&mut self) {
        self.0.wipe_buffer();
    }
}
