#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
use std::mem::size_of;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ntt::avx::{self, AvxNttMode};
use crate::ntt::butterfly::forward_ntt;
#[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
use crate::ntt::jolt;
#[cfg(target_arch = "aarch64")]
use crate::ntt::neon;
use crate::ntt::prime::{
    MontCoeff, NttPrime, PrimeWidth, I32_LAZY_DOT_BATCH, I32_SMALL24_LAZY_DOT_BATCH,
    I32_SMALL24_LAZY_DOT_MODULUS_BOUND, I32_SMALL_PRIME_LAZY_DOT_BATCH,
    I32_SMALL_PRIME_LAZY_DOT_MODULUS_BOUND,
};
use crate::{CanonicalEncoding, CyclotomicRing, Field};
use akita_error::AkitaError;

use super::convert::CenteredI16NttConverter;
use super::{CrtNttParamSet, CyclotomicCrtNtt, DigitMontLut};

impl<W: PrimeWidth, const K: usize, const D: usize> CyclotomicCrtNtt<W, K, D> {
    /// The additive identity (all zeros in every CRT limb).
    pub fn zero() -> Self {
        Self {
            limbs: [[MontCoeff::from_raw(W::default()); D]; K],
        }
    }

    /// Multiply a row-major prepared matrix by one signed-i16 ring vector.
    ///
    /// The caller must select this CRT profile from an exact bound covering
    /// `num_cols` and the accepted signed-input class. Shape relationships are
    /// checked before indexing so verifier callers reject malformed prepared
    /// state rather than panicking.
    pub fn mat_vec_i16<F: Field + CanonicalEncoding>(
        matrix: &[Self],
        num_rows: usize,
        num_cols: usize,
        rhs: &[[i16; D]],
        params: &CrtNttParamSet<W, K, D>,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let accumulators = Self::mat_vec_i16_ntt(matrix, num_rows, num_cols, rhs, params)?;
        Ok(accumulators
            .iter()
            .map(|accumulator| accumulator.to_ring(params))
            .collect())
    }

    /// Multiply a prepared matrix by signed-i16 rings, retaining NTT-domain
    /// accumulators so the arithmetic core is independent of the output field.
    pub(crate) fn mat_vec_i16_ntt(
        matrix: &[Self],
        num_rows: usize,
        num_cols: usize,
        rhs: &[[i16; D]],
        params: &CrtNttParamSet<W, K, D>,
    ) -> Result<Vec<Self>, AkitaError> {
        if rhs.len() != num_cols {
            return Err(AkitaError::InvalidSize {
                expected: num_cols,
                actual: rhs.len(),
            });
        }
        let required = num_rows.checked_mul(num_cols).ok_or_else(|| {
            AkitaError::InvalidInput("prepared NTT matrix extent overflow".into())
        })?;
        let matrix = matrix.get(..required).ok_or_else(|| {
            AkitaError::InvalidSetup("prepared NTT matrix prefix is undersized".into())
        })?;
        if num_rows == 0 || num_cols == 0 {
            return Ok(vec![Self::zero(); num_rows]);
        }

        let converter = CenteredI16NttConverter::new(params, rhs);
        let mut accumulators = vec![Self::zero(); num_rows];
        if !params.uses_lazy_i32_dot() {
            let mut transformed = Self::zero();
            for (column, digits) in rhs.iter().enumerate() {
                if digits.iter().all(|&digit| digit == 0) {
                    continue;
                }
                converter.transform_into(digits, &mut transformed);
                for (accumulator, row) in accumulators.iter_mut().zip(matrix.chunks_exact(num_cols))
                {
                    let matrix_entry = row.get(column).ok_or_else(|| {
                        AkitaError::InvalidSetup("prepared NTT matrix row is undersized".into())
                    })?;
                    accumulator.add_assign_pointwise_mul(matrix_entry, &transformed, params);
                }
            }
            return Ok(accumulators);
        }

        const BATCH: usize = I32_LAZY_DOT_BATCH;
        let mut transformed = vec![Self::zero(); BATCH.min(num_cols)];
        for batch_start in (0..num_cols).step_by(BATCH) {
            let batch_end = (batch_start + BATCH).min(num_cols);
            let width = batch_end - batch_start;
            let mut dense = 0;
            for (digits, slot) in rhs[batch_start..batch_end].iter().zip(&mut transformed) {
                if digits.iter().all(|&digit| digit == 0) {
                    break;
                }
                converter.transform_into(digits, slot);
                dense += 1;
            }

            if dense == width {
                for (accumulator, row) in accumulators.iter_mut().zip(matrix.chunks_exact(num_cols))
                {
                    accumulator.add_assign_pointwise_dot(
                        &row[batch_start..batch_end],
                        &transformed[..width],
                        params,
                    );
                }
                continue;
            }
            // Preserve the zero-ring fast path when a batch is not fully dense.
            let scratch = &mut transformed[0];
            for (offset, digits) in rhs[batch_start..batch_end].iter().enumerate() {
                if digits.iter().all(|&digit| digit == 0) {
                    continue;
                }
                converter.transform_into(digits, scratch);
                let column = batch_start + offset;
                for (accumulator, row) in accumulators.iter_mut().zip(matrix.chunks_exact(num_cols))
                {
                    let matrix_entry = row.get(column).ok_or_else(|| {
                        AkitaError::InvalidSetup("prepared NTT matrix row is undersized".into())
                    })?;
                    accumulator.add_assign_pointwise_mul(matrix_entry, scratch, params);
                }
            }
        }
        Ok(accumulators)
    }

    /// Hint the CPU to load every cache line of `self` into L1.
    ///
    /// Batched kernels that read prepared matrix entries only after a burst
    /// of transform work call this before that work, so the loads overlap it.
    /// The hint has no architectural effect. It is emitted only on x86: Apple
    /// cores already prefetch these streams, and explicit `prfm` hints
    /// measured slower there.
    #[inline(always)]
    pub fn prefetch(&self) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::{_mm_prefetch, _MM_HINT_T0};
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            const LINE: usize = 64;

            let base = self.limbs.as_ptr().cast::<i8>();
            for offset in (0..size_of::<Self>()).step_by(LINE) {
                // SAFETY: `offset` stays inside `self`, and a prefetch hint
                // never faults or writes memory.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(base.add(offset)) };
            }
        }
    }

    /// Accumulate a short pointwise dot product in CRT+NTT domain.
    ///
    /// The prepared backend chooses whether to fuse the products or apply the
    /// canonical single-product primitive repeatedly.
    ///
    /// # Panics
    ///
    /// Panics if the slices differ in length or exceed the backend-independent
    /// six-product arithmetic ceiling.
    #[inline(always)]
    pub fn add_assign_pointwise_dot(
        &mut self,
        lhs: &[Self],
        rhs: &[Self],
        params: &CrtNttParamSet<W, K, D>,
    ) {
        assert_eq!(lhs.len(), rhs.len(), "pointwise dot length mismatch");
        assert!(
            lhs.len() <= I32_LAZY_DOT_BATCH,
            "pointwise dot exceeds lazy reduction bound"
        );

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if params.uses_lazy_i32_dot() {
            for k in 0..K {
                let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    lhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    rhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let prime = params.primes[k];
                // SAFETY: the stored plan proves AVX2 support. Pointer arrays
                // contain `lhs.len()` valid D-element limbs, and the dispatch
                // predicate also proves `W == i32`.
                unsafe {
                    avx::pointwise_dot_acc_i32(
                        self.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        lhs.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    )
                }
            }
            return;
        }

        #[cfg(target_arch = "aarch64")]
        if params.uses_lazy_i32_dot() {
            for k in 0..K {
                let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    lhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    rhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let prime = params.primes[k];
                // SAFETY: the stored plan proves NEON support. Pointer arrays
                // contain `lhs.len()` valid D-element limbs, and the dispatch
                // predicate also proves `W == i32`.
                unsafe {
                    neon::pointwise_dot_acc_i32(
                        self.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        lhs.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    )
                }
            }
            return;
        }

        #[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
        if params.uses_lazy_i32_dot() {
            for k in 0..K {
                jolt::pointwise_dot_acc(
                    &mut self.limbs[k],
                    |product| &lhs[product].limbs[k],
                    |product| &rhs[product].limbs[k],
                    lhs.len(),
                    params.primes[k],
                );
            }
            return;
        }

        for (lhs, rhs) in lhs.iter().zip(rhs) {
            self.add_assign_pointwise_mul(lhs, rhs, params);
        }
    }

    #[inline(always)]
    fn add_assign_pointwise_mul_limb(
        acc_limb: &mut [MontCoeff<W>; D],
        lhs_limb: &[MontCoeff<W>; D],
        rhs_limb: &[MontCoeff<W>; D],
        prime: NttPrime<W>,
    ) {
        let mut idx = 0usize;
        while idx + 4 <= D {
            for lane in 0..4 {
                let i = idx + lane;
                let prod = prime.mul(lhs_limb[i], rhs_limb[i]);
                let sum = MontCoeff::from_raw(acc_limb[i].raw().wrapping_add(prod.raw()));
                acc_limb[i] = prime.reduce_range(sum);
            }
            idx += 4;
        }

        while idx < D {
            let prod = prime.mul(lhs_limb[idx], rhs_limb[idx]);
            let sum = MontCoeff::from_raw(acc_limb[idx].raw().wrapping_add(prod.raw()));
            acc_limb[idx] = prime.reduce_range(sum);
            idx += 1;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn add_assign_pointwise_mul_limb_x86(
        acc_limb: &mut [MontCoeff<W>; D],
        lhs_limb: &[MontCoeff<W>; D],
        rhs_limb: &[MontCoeff<W>; D],
        prime: NttPrime<W>,
        mode: AvxNttMode,
    ) {
        // SAFETY: caller checked x86 SIMD dispatch. `MontCoeff<W>` is
        // transparent over the sealed `i16`/`i32` widths and the arrays are
        // valid for `D`.
        unsafe {
            if size_of::<W>() == size_of::<i16>() {
                avx::pointwise_mul_acc_i16(
                    acc_limb.as_mut_ptr() as *mut i16,
                    lhs_limb.as_ptr() as *const i16,
                    rhs_limb.as_ptr() as *const i16,
                    D,
                    prime.p.to_i64() as i16,
                    prime.pinv.to_i64() as i16,
                );
            } else if size_of::<W>() == size_of::<i32>() {
                match mode {
                    AvxNttMode::Avx2 => avx::pointwise_mul_acc_i32(
                        acc_limb.as_mut_ptr() as *mut i32,
                        lhs_limb.as_ptr() as *const i32,
                        rhs_limb.as_ptr() as *const i32,
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    ),
                    AvxNttMode::Avx512 => avx::pointwise_mul_acc_i32_avx512(
                        acc_limb.as_mut_ptr() as *mut i32,
                        lhs_limb.as_ptr() as *const i32,
                        rhs_limb.as_ptr() as *const i32,
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    ),
                }
            }
        }
    }

    /// Transform a short run of signed-i8 columns and accumulate their
    /// pointwise dot product into every output row.
    ///
    /// The backend processes one CRT limb at a time, so six-product lazy
    /// reduction needs `6 * D` scratch coefficients instead of `6 * K * D`.
    /// The caller must select a backend whose [`CrtNttParamSet::pointwise_dot_batch_size`]
    /// is greater than one and pass no more than that many columns.
    ///
    /// # Panics
    ///
    /// Panics if the parameter set does not select the lazy i32 dot kernel, or
    /// if `digits` is empty or exceeds the selected batch size.
    #[inline]
    pub fn add_assign_col_pointwise_dot_i8_multi_with_lut_scratch(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        column_start: usize,
        digits: &[[i8; D]],
        params: &CrtNttParamSet<W, K, D>,
        lut: &DigitMontLut<W, K>,
        scratch: &mut [[MontCoeff<W>; D]; I32_LAZY_DOT_BATCH],
    ) {
        Self::add_assign_col_pointwise_dot_i8_multi_with_lut_slice(
            accs,
            ntt_mat,
            column_start,
            digits,
            params,
            lut,
            scratch.as_mut_slice(),
        );
    }

    /// Accumulate a contiguous batch of `i8` digit columns into each `accs[row]`
    /// using caller-provided scratch space sized for at least `digits.len()`.
    ///
    /// Supports up to [`CrtNttParamSet::small_prime_pointwise_dot_batch_size`]
    /// columns when every prime in `params` satisfies the small-prime bound.
    ///
    /// # Panics
    ///
    /// Panics if `accs.len() != ntt_mat.len()`, if the parameter set does not
    /// select the lazy `i32` dot kernel, if `digits` is empty or exceeds the
    /// allowed batch size, or if `scratch.len() < digits.len()`.
    #[inline]
    pub fn add_assign_col_pointwise_dot_i8_multi_with_lut_slice(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        column_start: usize,
        digits: &[[i8; D]],
        params: &CrtNttParamSet<W, K, D>,
        lut: &DigitMontLut<W, K>,
        scratch: &mut [[MontCoeff<W>; D]],
    ) {
        assert_eq!(accs.len(), ntt_mat.len());
        assert!(
            params.uses_lazy_i32_dot(),
            "lazy pointwise dot requires an i32 batched parameter set"
        );
        let max_batch = params.small_prime_pointwise_dot_batch_size();
        assert!(
            !digits.is_empty() && digits.len() <= max_batch && scratch.len() >= digits.len(),
            "lazy pointwise dot batch must fit the selected kernel"
        );

        let count = digits.len();
        for k in 0..K {
            for (dst, digit) in scratch[..count].iter_mut().zip(digits) {
                lut.fill_ntt_limb::<false, D>(k, digit, params, dst);
            }
            Self::accumulate_prepared_limb_dot_rows(
                accs,
                ntt_mat,
                column_start,
                k,
                &scratch[..count],
                params,
            );
        }
    }

    /// Accumulate a contiguous batch of `{0, 1}` bit columns into each
    /// `accs[row]` using masked twist loads and caller-provided scratch space.
    ///
    /// # Panics
    ///
    /// Panics under the same shape conditions as
    /// [`Self::add_assign_col_pointwise_dot_i8_multi_with_lut_slice`].
    #[inline]
    pub fn add_assign_col_pointwise_dot_bits_multi_with_lut_slice(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        column_start: usize,
        bits: &[[i8; D]],
        params: &CrtNttParamSet<W, K, D>,
        lut: &DigitMontLut<W, K>,
        scratch: &mut [[MontCoeff<W>; D]],
    ) {
        assert_eq!(accs.len(), ntt_mat.len());
        assert!(
            params.uses_lazy_i32_dot(),
            "lazy pointwise dot requires an i32 batched parameter set"
        );
        let max_batch = params.small_prime_pointwise_dot_batch_size();
        assert!(
            !bits.is_empty() && bits.len() <= max_batch && scratch.len() >= bits.len(),
            "lazy pointwise dot batch must fit the selected kernel"
        );

        let count = bits.len();
        for k in 0..K {
            for (dst, bit_ring) in scratch[..count].iter_mut().zip(bits) {
                lut.fill_ntt_bits_limb::<D>(k, bit_ring, params, dst);
            }
            Self::accumulate_prepared_limb_dot_rows(
                accs,
                ntt_mat,
                column_start,
                k,
                &scratch[..count],
                params,
            );
        }
    }

    /// Accumulate `count = rhs_ntt.len()` already-transformed NTT limbs for CRT
    /// limb `k` against every row of `ntt_mat` into `accs`.
    ///
    /// Private to the two batched entries above. The SIMD arms read every
    /// limb as `D` 32-bit residues, pass `count` beside pointer tables of
    /// [`I32_SMALL_PRIME_LAZY_DOT_BATCH`] entries and trust the prepared plan
    /// for the instruction set, so the conditions are asserted here, at the
    /// unsafe boundary, as well as in the callers.
    ///
    /// # Panics
    ///
    /// Panics if `accs.len() != ntt_mat.len()`, if the parameter set does not
    /// select the lazy `i32` dot kernel, or if `rhs_ntt` is empty or exceeds
    /// [`CrtNttParamSet::small_prime_pointwise_dot_batch_size`].
    #[inline]
    fn accumulate_prepared_limb_dot_rows(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        column_start: usize,
        k: usize,
        rhs_ntt: &[[MontCoeff<W>; D]],
        params: &CrtNttParamSet<W, K, D>,
    ) {
        assert_eq!(accs.len(), ntt_mat.len());
        assert!(
            params.uses_lazy_i32_dot(),
            "lazy pointwise dot requires an i32 batched parameter set"
        );
        assert!(
            !rhs_ntt.is_empty() && rhs_ntt.len() <= params.small_prime_pointwise_dot_batch_size(),
            "lazy pointwise dot batch must fit the selected kernel"
        );
        let count = rhs_ntt.len();
        let prime = params.primes[k];
        #[cfg(target_arch = "aarch64")]
        {
            let rhs_pointers: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|index| {
                    rhs_ntt
                        .get(index)
                        .map_or(std::ptr::null(), |entry| entry.as_ptr().cast::<i32>())
                });
            for (acc, matrix_row) in accs.iter_mut().zip(ntt_mat) {
                let lhs_pointers: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                    std::array::from_fn(|index| {
                        rhs_ntt.get(index).map_or(std::ptr::null(), |_| {
                            matrix_row[column_start + index].limbs[k]
                                .as_ptr()
                                .cast::<i32>()
                        })
                    });
                // SAFETY: prepared parameter set validates NEON and pointer lengths.
                unsafe {
                    neon::pointwise_dot_acc_i32(
                        acc.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        count,
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    );
                }
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let rhs_pointers: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|index| {
                    rhs_ntt
                        .get(index)
                        .map_or(std::ptr::null(), |entry| entry.as_ptr().cast::<i32>())
                });
            let p_i32 = prime.p.to_i64() as i32;
            let pinv_i32 = prime.pinv.to_i64() as i32;
            if params.kernel_plan().uses_avx512_transform() {
                for (acc, matrix_row) in accs.iter_mut().zip(ntt_mat) {
                    let lhs_pointers: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                        std::array::from_fn(|index| {
                            rhs_ntt.get(index).map_or(std::ptr::null(), |_| {
                                matrix_row[column_start + index].limbs[k]
                                    .as_ptr()
                                    .cast::<i32>()
                            })
                        });
                    // SAFETY: kernel plan proves AVX-512F/DQ/BW; slices have length D.
                    unsafe {
                        avx::pointwise_dot_acc_i32_avx512(
                            acc.limbs[k].as_mut_ptr().cast::<i32>(),
                            lhs_pointers.as_ptr(),
                            rhs_pointers.as_ptr(),
                            count,
                            D,
                            p_i32,
                            pinv_i32,
                        );
                    }
                }
            } else {
                let mut row = 0;
                while row + 2 <= accs.len() {
                    let (left, right) = accs.split_at_mut(row + 1);
                    let acc0 = &mut left[row];
                    let acc1 = &mut right[0];
                    let row0 = ntt_mat[row];
                    let row1 = ntt_mat[row + 1];
                    let lhs0: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                        std::array::from_fn(|index| {
                            rhs_ntt.get(index).map_or(std::ptr::null(), |_| {
                                row0[column_start + index].limbs[k].as_ptr().cast::<i32>()
                            })
                        });
                    let lhs1: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                        std::array::from_fn(|index| {
                            rhs_ntt.get(index).map_or(std::ptr::null(), |_| {
                                row1[column_start + index].limbs[k].as_ptr().cast::<i32>()
                            })
                        });
                    // SAFETY: kernel plan proves AVX2; acc0/acc1 are disjoint D-element buffers.
                    unsafe {
                        avx::pointwise_dot_acc_i32_2rows(
                            acc0.limbs[k].as_mut_ptr().cast::<i32>(),
                            acc1.limbs[k].as_mut_ptr().cast::<i32>(),
                            lhs0.as_ptr(),
                            lhs1.as_ptr(),
                            rhs_pointers.as_ptr(),
                            count,
                            D,
                            p_i32,
                            pinv_i32,
                        );
                    }
                    row += 2;
                }
                if row < accs.len() {
                    let acc = &mut accs[row];
                    let matrix_row = ntt_mat[row];
                    let lhs_pointers: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                        std::array::from_fn(|index| {
                            rhs_ntt.get(index).map_or(std::ptr::null(), |_| {
                                matrix_row[column_start + index].limbs[k]
                                    .as_ptr()
                                    .cast::<i32>()
                            })
                        });
                    // SAFETY: kernel plan proves AVX2; slices have length D.
                    unsafe {
                        avx::pointwise_dot_acc_i32(
                            acc.limbs[k].as_mut_ptr().cast::<i32>(),
                            lhs_pointers.as_ptr(),
                            rhs_pointers.as_ptr(),
                            count,
                            D,
                            p_i32,
                            pinv_i32,
                        );
                    }
                }
            }
        }
        #[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
        for (acc, matrix_row) in accs.iter_mut().zip(ntt_mat) {
            jolt::pointwise_dot_acc(
                &mut acc.limbs[k],
                |product| &matrix_row[column_start + product].limbs[k],
                |product| &rhs_ntt[product],
                count,
                prime,
            );
        }
    }

    /// Accumulate `mat_row * rhs(digits)` into each `accs[row]` for an arbitrary
    /// number of rows, sharing one digit CRT+NTT conversion across every row.
    ///
    /// `accs[row]` and `ntt_mat[row][col]` are the accumulator and matrix cell
    /// for output row `row`. This generalizes the former single/pair/triple
    /// `_with_lut_scratch` kernels: the rhs conversion (LUT + forward NTT) is
    /// the only shared cost, computed once per CRT limb and reused across all
    /// rows. The per-row multiply-accumulate is identical to the single-row
    /// kernel, so wider `n_a` amortizes the conversion without changing math.
    #[inline]
    pub fn add_assign_col_pointwise_mul_i8_multi_with_lut_scratch(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        col: usize,
        digits: &[i8; D],
        params: &CrtNttParamSet<W, K, D>,
        lut: &DigitMontLut<W, K>,
        scratch: &mut [[MontCoeff<W>; D]; K],
    ) {
        debug_assert_eq!(accs.len(), ntt_mat.len());

        #[cfg(target_arch = "aarch64")]
        if params.kernel_plan.uses_neon() {
            for (k, scratch_limb) in scratch.iter_mut().enumerate() {
                lut.fill_ntt_limb::<false, D>(k, digits, params, scratch_limb);
            }

            for (k, rhs_limb) in scratch.iter().enumerate() {
                let prime = params.primes[k];
                for (acc, mat_row) in accs.iter_mut().zip(ntt_mat.iter()) {
                    let lhs = &mat_row[col];
                    unsafe {
                        if size_of::<W>() == size_of::<i32>() {
                            neon::pointwise_mul_acc_i32(
                                acc.limbs[k].as_mut_ptr() as *mut i32,
                                lhs.limbs[k].as_ptr() as *const i32,
                                rhs_limb.as_ptr() as *const i32,
                                D,
                                prime.p.to_i64() as i32,
                                prime.pinv.to_i64() as i32,
                            );
                        } else {
                            neon::pointwise_mul_acc_i16(
                                acc.limbs[k].as_mut_ptr() as *mut i16,
                                lhs.limbs[k].as_ptr() as *const i16,
                                rhs_limb.as_ptr() as *const i16,
                                D,
                                prime.p.to_i64() as i16,
                                prime.pinv.to_i64() as i16,
                            );
                        }
                    }
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let x86_mode = params.kernel_plan.x86_pointwise_mode();
        for (k, (scratch_limb, tw)) in scratch.iter_mut().zip(params.twiddles.iter()).enumerate() {
            for (dst, &digit) in scratch_limb.iter_mut().zip(digits.iter()) {
                *dst = lut.get(k, digit);
            }
            forward_ntt(scratch_limb, params.primes[k], tw, params.kernel_plan);

            let prime = params.primes[k];
            for (acc, mat_row) in accs.iter_mut().zip(ntt_mat.iter()) {
                let lhs = &mat_row[col];
                let acc_limb = &mut acc.limbs[k];
                let lhs_limb = &lhs.limbs[k];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if let Some(mode) = x86_mode {
                    // SAFETY: guarded by x86 runtime dispatch.
                    unsafe {
                        Self::add_assign_pointwise_mul_limb_x86(
                            acc_limb,
                            lhs_limb,
                            scratch_limb,
                            prime,
                            mode,
                        );
                    }
                    continue;
                }
                Self::add_assign_pointwise_mul_limb(acc_limb, lhs_limb, scratch_limb, prime);
            }
        }
    }

    /// Add another CRT+NTT element in place and reduce each coefficient.
    pub fn add_assign_reduced(&mut self, rhs: &Self, params: &CrtNttParamSet<W, K, D>) {
        #[cfg(all(target_arch = "aarch64", feature = "parallel"))]
        if params.kernel_plan.uses_neon() {
            for k in 0..K {
                let prime = params.primes[k];
                unsafe {
                    if size_of::<W>() == size_of::<i32>() {
                        neon::add_reduce_i32(
                            self.limbs[k].as_mut_ptr() as *mut i32,
                            rhs.limbs[k].as_ptr() as *const i32,
                            D,
                            prime.p.to_i64() as i32,
                        );
                    } else {
                        neon::add_reduce_i16(
                            self.limbs[k].as_mut_ptr() as *mut i16,
                            rhs.limbs[k].as_ptr() as *const i16,
                            D,
                            prime.p.to_i64() as i16,
                        );
                    }
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(mode) = params.kernel_plan.x86_pointwise_mode() {
            if size_of::<W>() == size_of::<i16>() {
                for k in 0..K {
                    let prime = params.primes[k];
                    unsafe {
                        avx::add_reduce_i16(
                            self.limbs[k].as_mut_ptr() as *mut i16,
                            rhs.limbs[k].as_ptr() as *const i16,
                            D,
                            prime.p.to_i64() as i16,
                        );
                    }
                }
                return;
            }
            if size_of::<W>() == size_of::<i32>() {
                for k in 0..K {
                    let prime = params.primes[k];
                    unsafe {
                        match mode {
                            AvxNttMode::Avx2 => avx::add_reduce_i32(
                                self.limbs[k].as_mut_ptr() as *mut i32,
                                self.limbs[k].as_ptr() as *const i32,
                                rhs.limbs[k].as_ptr() as *const i32,
                                D,
                                prime.p.to_i64() as i32,
                            ),
                            AvxNttMode::Avx512 => avx::add_reduce_i32_avx512(
                                self.limbs[k].as_mut_ptr() as *mut i32,
                                self.limbs[k].as_ptr() as *const i32,
                                rhs.limbs[k].as_ptr() as *const i32,
                                D,
                                prime.p.to_i64() as i32,
                            ),
                        }
                    }
                }
                return;
            }
        }

        for (k, (limb, rhs_limb)) in self.limbs.iter_mut().zip(rhs.limbs.iter()).enumerate() {
            let prime = params.primes[k];
            for (a, b) in limb.iter_mut().zip(rhs_limb.iter()) {
                let sum = MontCoeff::from_raw(a.raw().wrapping_add(b.raw()));
                *a = prime.reduce_range(sum);
            }
        }
    }

    /// Accumulate `lhs * rhs` into `self` in CRT+NTT domain.
    ///
    /// On AArch64, this uses the fused NEON pointwise-multiply-accumulate kernel
    /// when available; otherwise it falls back to the scalar loop.
    #[inline(always)]
    pub fn add_assign_pointwise_mul(
        &mut self,
        lhs: &Self,
        rhs: &Self,
        params: &CrtNttParamSet<W, K, D>,
    ) {
        #[cfg(target_arch = "aarch64")]
        if params.kernel_plan.uses_neon() {
            for k in 0..K {
                let prime = params.primes[k];
                unsafe {
                    if size_of::<W>() == size_of::<i32>() {
                        neon::pointwise_mul_acc_i32(
                            self.limbs[k].as_mut_ptr() as *mut i32,
                            lhs.limbs[k].as_ptr() as *const i32,
                            rhs.limbs[k].as_ptr() as *const i32,
                            D,
                            prime.p.to_i64() as i32,
                            prime.pinv.to_i64() as i32,
                        );
                    } else {
                        neon::pointwise_mul_acc_i16(
                            self.limbs[k].as_mut_ptr() as *mut i16,
                            lhs.limbs[k].as_ptr() as *const i16,
                            rhs.limbs[k].as_ptr() as *const i16,
                            D,
                            prime.p.to_i64() as i16,
                            prime.pinv.to_i64() as i16,
                        );
                    }
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let x86_mode = params.kernel_plan.x86_pointwise_mode();
        for k in 0..K {
            let prime = params.primes[k];
            let acc_limb = &mut self.limbs[k];
            let lhs_limb = &lhs.limbs[k];
            let rhs_limb = &rhs.limbs[k];
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if let Some(mode) = x86_mode {
                // SAFETY: guarded by x86 runtime dispatch.
                unsafe {
                    Self::add_assign_pointwise_mul_limb_x86(
                        acc_limb, lhs_limb, rhs_limb, prime, mode,
                    );
                }
                continue;
            }
            Self::add_assign_pointwise_mul_limb(acc_limb, lhs_limb, rhs_limb, prime);
        }
    }
}

impl<const D: usize> CyclotomicCrtNtt<i32, 1, D> {
    /// Maximum number of column products that may be accumulated in one fused
    /// four-row lazy dot reduction for single-prime `params`.
    ///
    /// - `p < 2^24`: [`I32_SMALL24_LAZY_DOT_BATCH`] (384)
    /// - `p < 2^26`: [`I32_SMALL_PRIME_LAZY_DOT_BATCH`] (12)
    /// - `p < 2^30`: [`I32_LAZY_DOT_BATCH`] (6)
    #[must_use]
    pub const fn max_lazy_4row_dot_batch(params: &CrtNttParamSet<i32, 1, D>) -> usize {
        let p = params.primes[0].p;
        if p < I32_SMALL24_LAZY_DOT_MODULUS_BOUND {
            I32_SMALL24_LAZY_DOT_BATCH
        } else if p < I32_SMALL_PRIME_LAZY_DOT_MODULUS_BOUND {
            I32_SMALL_PRIME_LAZY_DOT_BATCH
        } else {
            I32_LAZY_DOT_BATCH
        }
    }

    /// Accumulate a register-resident fused four-row pointwise dot product of
    /// `mat_cols` against `rhs` into `accs` with a single Montgomery reduction.
    ///
    /// # Panics
    ///
    /// Panics if `mat_cols.len() != rhs.len()` or if `rhs.len()` exceeds
    /// [`Self::max_lazy_4row_dot_batch`].
    #[inline]
    pub fn add_assign_pointwise_dot_4rows_colmajor(
        accs: &mut [Self; 4],
        mat_cols: &[&[[MontCoeff<i32>; D]; 4]],
        rhs: &[&[MontCoeff<i32>; D]],
        params: &CrtNttParamSet<i32, 1, D>,
    ) {
        assert_eq!(mat_cols.len(), rhs.len(), "four-row dot length mismatch");
        let count = rhs.len();
        if count == 0 {
            return;
        }
        assert!(
            count <= Self::max_lazy_4row_dot_batch(params),
            "four-row lazy dot exceeds reduction bound"
        );
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        let prime = params.primes[0];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if params.uses_lazy_i32_dot() {
            // SAFETY: `CyclotomicCrtNtt<i32, 1, D>` is `#[repr(transparent)]`
            // over `[[MontCoeff<i32>; D]; 1]`, `MontCoeff<i32>` is transparent
            // over `i32`, `&T` has the same ABI layout as `*const T`, and the
            // kernel plan proves the required x86 SIMD features.
            unsafe {
                let accs_raw = &mut *(accs as *mut [Self; 4]).cast::<[[i32; D]; 4]>();
                let mat_ptrs = mat_cols.as_ptr().cast::<*const [[i32; D]; 4]>();
                let rhs_ptrs = rhs.as_ptr().cast::<*const i32>();
                if params.kernel_plan().uses_avx512_transform() {
                    avx::pointwise_dot_acc_i32_4rows_avx512(
                        accs_raw, mat_ptrs, rhs_ptrs, count, prime.p, prime.pinv,
                    );
                } else {
                    avx::pointwise_dot_acc_i32_4rows_avx2(
                        accs_raw, mat_ptrs, rhs_ptrs, count, prime.p, prime.pinv,
                    );
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if params.uses_lazy_i32_dot() {
            // SAFETY: `CyclotomicCrtNtt<i32, 1, D>` is `#[repr(transparent)]`
            // over `[[MontCoeff<i32>; D]; 1]`, `MontCoeff<i32>` is transparent
            // over `i32`, `&T` has the same ABI layout as `*const T`, and the
            // kernel plan proves NEON availability.
            unsafe {
                let accs_raw = &mut *(accs as *mut [Self; 4]).cast::<[[i32; D]; 4]>();
                let mat_ptrs = mat_cols.as_ptr().cast::<*const [[i32; D]; 4]>();
                let rhs_ptrs = rhs.as_ptr().cast::<*const i32>();
                neon::pointwise_dot_acc_i32_4rows(
                    accs_raw, mat_ptrs, rhs_ptrs, count, prime.p, prime.pinv,
                );
            }
            return;
        }

        Self::add_assign_pointwise_dot_4rows_colmajor_scalar(accs, mat_cols, rhs, params);
    }

    /// Accumulate a fused four-row, two-block pointwise dot product of
    /// `mat_cols` against `rhs_a` and `rhs_b` into `accs_a` and `accs_b` with
    /// one Montgomery reduction per batch, sharing every matrix column load
    /// across both blocks.
    ///
    /// # Panics
    ///
    /// Panics if `mat_cols.len() != rhs_a.len()`, `mat_cols.len() != rhs_b.len()`,
    /// or if `mat_cols.len()` exceeds [`Self::max_lazy_4row_dot_batch`].
    #[inline]
    pub fn add_assign_pointwise_dot_4rows_2blocks_colmajor(
        accs_a: &mut [Self; 4],
        accs_b: &mut [Self; 4],
        mat_cols: &[&[[MontCoeff<i32>; D]; 4]],
        rhs_a: &[&[MontCoeff<i32>; D]],
        rhs_b: &[&[MontCoeff<i32>; D]],
        params: &CrtNttParamSet<i32, 1, D>,
    ) {
        assert_eq!(
            mat_cols.len(),
            rhs_a.len(),
            "four-row two-block dot length mismatch (rhs_a)"
        );
        assert_eq!(
            mat_cols.len(),
            rhs_b.len(),
            "four-row two-block dot length mismatch (rhs_b)"
        );
        let count = mat_cols.len();
        if count == 0 {
            return;
        }
        assert!(
            count <= Self::max_lazy_4row_dot_batch(params),
            "four-row two-block lazy dot exceeds reduction bound"
        );
        #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
        let prime = params.primes[0];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if params.uses_lazy_i32_dot() {
            // SAFETY: `CyclotomicCrtNtt<i32, 1, D>` is `#[repr(transparent)]`
            // over `[[MontCoeff<i32>; D]; 1]`, `MontCoeff<i32>` is transparent
            // over `i32`, `&T` has the same ABI layout as `*const T`, `accs_a`
            // and `accs_b` are disjoint `&mut` references, and the kernel plan
            // proves the required x86 SIMD features.
            unsafe {
                let accs_a_raw = &mut *(accs_a as *mut [Self; 4]).cast::<[[i32; D]; 4]>();
                let accs_b_raw = &mut *(accs_b as *mut [Self; 4]).cast::<[[i32; D]; 4]>();
                let mat_ptrs = mat_cols.as_ptr().cast::<*const [[i32; D]; 4]>();
                let rhs_a_ptrs = rhs_a.as_ptr().cast::<*const i32>();
                let rhs_b_ptrs = rhs_b.as_ptr().cast::<*const i32>();
                if params.kernel_plan().uses_avx512_transform() {
                    avx::pointwise_dot_acc_i32_4rows_2blocks_avx512(
                        accs_a_raw, accs_b_raw, mat_ptrs, rhs_a_ptrs, rhs_b_ptrs, count, prime.p,
                        prime.pinv,
                    );
                } else {
                    avx::pointwise_dot_acc_i32_4rows_2blocks_avx2(
                        accs_a_raw, accs_b_raw, mat_ptrs, rhs_a_ptrs, rhs_b_ptrs, count, prime.p,
                        prime.pinv,
                    );
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if params.uses_lazy_i32_dot() {
            // SAFETY: `CyclotomicCrtNtt<i32, 1, D>` is `#[repr(transparent)]`
            // over `[[MontCoeff<i32>; D]; 1]`, `MontCoeff<i32>` is transparent
            // over `i32`, `&T` has the same ABI layout as `*const T`, `accs_a`
            // and `accs_b` are disjoint `&mut` references, and the kernel plan
            // proves NEON availability.
            unsafe {
                let accs_a_raw = &mut *(accs_a as *mut [Self; 4]).cast::<[[i32; D]; 4]>();
                let accs_b_raw = &mut *(accs_b as *mut [Self; 4]).cast::<[[i32; D]; 4]>();
                let mat_ptrs = mat_cols.as_ptr().cast::<*const [[i32; D]; 4]>();
                let rhs_a_ptrs = rhs_a.as_ptr().cast::<*const i32>();
                let rhs_b_ptrs = rhs_b.as_ptr().cast::<*const i32>();
                neon::pointwise_dot_acc_i32_4rows_2blocks(
                    accs_a_raw, accs_b_raw, mat_ptrs, rhs_a_ptrs, rhs_b_ptrs, count, prime.p,
                    prime.pinv,
                );
            }
            return;
        }

        Self::add_assign_pointwise_dot_4rows_2blocks_colmajor_scalar(
            accs_a, accs_b, mat_cols, rhs_a, rhs_b, params,
        );
    }

    /// Portable scalar reference for
    /// [`Self::add_assign_pointwise_dot_4rows_2blocks_colmajor`].
    #[inline]
    pub fn add_assign_pointwise_dot_4rows_2blocks_colmajor_scalar(
        accs_a: &mut [Self; 4],
        accs_b: &mut [Self; 4],
        mat_cols: &[&[[MontCoeff<i32>; D]; 4]],
        rhs_a: &[&[MontCoeff<i32>; D]],
        rhs_b: &[&[MontCoeff<i32>; D]],
        params: &CrtNttParamSet<i32, 1, D>,
    ) {
        assert_eq!(
            mat_cols.len(),
            rhs_a.len(),
            "four-row two-block dot length mismatch (rhs_a)"
        );
        assert_eq!(
            mat_cols.len(),
            rhs_b.len(),
            "four-row two-block dot length mismatch (rhs_b)"
        );
        Self::add_assign_pointwise_dot_4rows_colmajor_scalar(accs_a, mat_cols, rhs_a, params);
        Self::add_assign_pointwise_dot_4rows_colmajor_scalar(accs_b, mat_cols, rhs_b, params);
    }

    /// Portable scalar reference for [`Self::add_assign_pointwise_dot_4rows_colmajor`].
    #[inline]
    pub fn add_assign_pointwise_dot_4rows_colmajor_scalar(
        accs: &mut [Self; 4],
        mat_cols: &[&[[MontCoeff<i32>; D]; 4]],
        rhs: &[&[MontCoeff<i32>; D]],
        params: &CrtNttParamSet<i32, 1, D>,
    ) {
        assert_eq!(mat_cols.len(), rhs.len(), "four-row dot length mismatch");
        if rhs.is_empty() {
            return;
        }
        assert!(
            rhs.len() <= Self::max_lazy_4row_dot_batch(params),
            "four-row lazy dot exceeds reduction bound"
        );
        let prime = params.primes[0];
        for row in 0..4 {
            let dst = &mut accs[row].limbs[0];
            for i in 0..D {
                let mut sum64 = 0_i64;
                for (col, r) in mat_cols.iter().zip(rhs.iter()) {
                    sum64 += i64::from(col[row][i].raw()) * i64::from(r[i].raw());
                }
                let correction = (sum64 as i32).wrapping_mul(prime.pinv);
                let reduced = ((sum64 - i64::from(correction) * i64::from(prime.p)) >> 32) as i32;
                let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                let sum = MontCoeff::from_raw(dst[i].raw().wrapping_add(reduced.raw()));
                dst[i] = prime.reduce_range(sum);
            }
        }
    }
}
