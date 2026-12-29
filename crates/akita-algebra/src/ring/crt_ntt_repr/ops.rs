#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
use std::mem::size_of;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ntt::avx::{self, AvxNttMode};
use crate::ntt::butterfly::forward_ntt;
#[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
use crate::ntt::jolt;
#[cfg(target_arch = "aarch64")]
use crate::ntt::neon;
use crate::ntt::prime::{MontCoeff, NttPrime, PrimeWidth, I32_LAZY_DOT_BATCH};
use crate::{cfg_into_iter, CanonicalEncoding, CyclotomicRing, Field};
use akita_error::AkitaError;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::convert::CenteredI16NttConverter;
use super::radix_sum::RadixReconstruction;
use super::{CrtNttParamSet, CyclotomicCrtNtt, DigitMontLut, RADIX_SUM_BITS, RADIX_SUM_PLANES};

impl<W: PrimeWidth, const K: usize, const D: usize> CyclotomicCrtNtt<W, K, D> {
    /// The additive identity (all zeros in every CRT limb).
    pub fn zero() -> Self {
        Self {
            limbs: [[MontCoeff::from_raw(W::default()); D]; K],
        }
    }

    /// Overwrite every residue limb with zero using a volatile write so the
    /// compiler cannot elide clearing secret transform scratch.
    #[inline]
    pub fn wipe(&mut self) {
        // SAFETY: `self.limbs` is a valid, aligned `[[MontCoeff<W>; D]; K]`
        // of plain integer residues.
        unsafe {
            core::ptr::write_volatile(&mut self.limbs, [[MontCoeff::from_raw(W::default()); D]; K]);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    /// Largest subplane bit-width in `1..=RADIX_SUM_BITS` whose unsigned digit
    /// maximum `2^b - 1` keeps every [`Self::radix_sum_to_ring`] plane below
    /// `P / 4`.
    fn transposed_subplane_bits(
        rows: usize,
        modulus: u128,
        params: &CrtNttParamSet<W, K, D>,
    ) -> Option<u32> {
        let capacity = params.crt_capacity();
        // `supports_modulus` already doubles `rhs_abs_bound` (`2B < P`).
        // Passing `2 * (2^b - 1)` checks the required `4B < P` once.
        (1..=RADIX_SUM_BITS)
            .rev()
            .find(|&bits| capacity.supports_modulus(rows, D, modulus, 2 * ((1u64 << bits) - 1)))
    }

    /// Compute `out[col] = Σ_row rows[row][col] * weights[row]` from prepared rows.
    ///
    /// All row slices must have equal width. Unsigned 32-bit weight planes are
    /// reconstructed together. If the CRT profile cannot hold a full plane,
    /// smaller subplanes are reconstructed in separate passes and summed in F.
    /// Every pass reserves the factor-four rounding margin required by
    /// [`Self::radix_sum_to_ring`].
    /// Matrix entries must be centered lifts from `F` under `params`.
    /// Both inputs must be public because the computation is variable time.
    /// An empty matrix or a matrix with zero columns yields an empty vector.
    ///
    /// # Errors
    ///
    /// Rejects mismatched row widths or weight counts, field values that exceed
    /// 128 bits, and CRT profiles that cannot reconstruct even a one-bit digit.
    pub fn mat_vec_transposed<F: Field + CanonicalEncoding>(
        rows: &[&[Self]],
        weights: &[CyclotomicRing<F, D>],
        params: &CrtNttParamSet<W, K, D>,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        if rows.len() != weights.len() {
            return Err(AkitaError::InvalidSize {
                expected: rows.len(),
                actual: weights.len(),
            });
        }
        let width = rows.first().map_or(0, |row| row.len());
        if rows.iter().any(|row| row.len() != width) {
            return Err(AkitaError::InvalidInput(
                "transposed matrix rows have unequal widths".into(),
            ));
        }
        if width == 0 {
            return Ok(Vec::new());
        }
        let modulus = (-F::one())
            .to_u128_checked()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| {
                AkitaError::InvalidInput("transposed field modulus exceeds 128 bits".into())
            })?;
        let subplane_bits = Self::transposed_subplane_bits(rows.len(), modulus, params)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("CRT capacity cannot hold a transposed column".into())
            })?;
        let canonical = weights
            .iter()
            .map(|ring| {
                let mut values = [0u128; D];
                for (dst, coefficient) in values.iter_mut().zip(ring.coefficients()) {
                    *dst = coefficient.to_u128_checked().ok_or_else(|| {
                        AkitaError::InvalidInput("transposed weight exceeds 128 bits".into())
                    })?;
                }
                Ok(values)
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        let max = canonical.iter().flatten().copied().max().unwrap_or(0);
        // A u128 has at most RADIX_SUM_PLANES words, even at full width.
        let plane_count =
            ((u128::BITS - max.leading_zeros()).div_ceil(RADIX_SUM_BITS) as usize).max(1);
        // Each pass is plane-major and shares its transformed weights across
        // columns. Narrow profiles split each 32-bit word without overlapping
        // the next word. The last subplane may be shorter than the others.
        let passes: Vec<_> = (0..RADIX_SUM_BITS)
            .step_by(subplane_bits as usize)
            .map(|sub_shift| {
                let bits = subplane_bits.min(RADIX_SUM_BITS - sub_shift);
                let mask = (1u128 << bits) - 1;
                let planes: Vec<Self> = (0..plane_count)
                    .flat_map(|plane| {
                        let shift = RADIX_SUM_BITS * plane as u32 + sub_shift;
                        canonical.iter().map(move |values| {
                            let coefficients =
                                values.map(|value| ((value >> shift) & mask) as i128);
                            Self::from_centered_coefficients(&coefficients, params)
                        })
                    })
                    .collect();
                (F::from_u128_reduced(1u128 << sub_shift), planes)
            })
            .collect();
        let recon = RadixReconstruction::new(params);
        cfg_into_iter!(0..width)
            .map(|column| {
                let mut output = None;
                for (scale, planes) in &passes {
                    let mut sums: [Self; RADIX_SUM_PLANES] = std::array::from_fn(|_| Self::zero());
                    for (sum, plane) in sums.iter_mut().zip(planes.chunks_exact(rows.len())) {
                        for (row, weight) in rows.iter().zip(plane) {
                            sum.add_assign_pointwise_mul(&row[column], weight, params);
                        }
                    }
                    let result = Self::radix_sum_prepared(&sums[..plane_count], params, &recon);
                    output = Some(match output {
                        None => result,
                        Some(accumulator) => accumulator + result.scale(scale),
                    });
                }
                output.ok_or_else(|| {
                    AkitaError::InvalidSetup("transposed reconstruction has no planes".into())
                })
            })
            .collect()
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
        assert_eq!(accs.len(), ntt_mat.len());
        assert!(
            params.uses_lazy_i32_dot(),
            "lazy pointwise dot requires an i32 batched parameter set"
        );
        assert!(
            !digits.is_empty() && digits.len() <= params.pointwise_dot_batch_size(),
            "lazy pointwise dot batch must fit the selected kernel"
        );

        for k in 0..K {
            for (dst, digit) in scratch.iter_mut().zip(digits) {
                lut.fill_ntt_limb::<false, D>(k, digit, params, dst);
            }
            #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
            let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                digits
                    .get(index)
                    .map_or(std::ptr::null(), |_| scratch[index].as_ptr().cast::<i32>())
            });
            let prime = params.primes[k];

            for (acc, matrix_row) in accs.iter_mut().zip(ntt_mat) {
                #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
                let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    digits.get(index).map_or(std::ptr::null(), |_| {
                        matrix_row[column_start + index].limbs[k]
                            .as_ptr()
                            .cast::<i32>()
                    })
                });

                #[cfg(target_arch = "aarch64")]
                unsafe {
                    neon::pointwise_dot_acc_i32(
                        acc.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        digits.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    );
                }

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                unsafe {
                    avx::pointwise_dot_acc_i32(
                        acc.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        digits.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    );
                }
                #[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
                jolt::pointwise_dot_acc(
                    &mut acc.limbs[k],
                    |product| &matrix_row[column_start + product].limbs[k],
                    |product| &scratch[product],
                    digits.len(),
                    prime,
                );
            }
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

#[cfg(test)]
#[path = "transposed_tests.rs"]
mod transposed_tests;
