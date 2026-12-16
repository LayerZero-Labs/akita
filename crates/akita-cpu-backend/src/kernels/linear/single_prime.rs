//! Digit matrix-vector product modulo one small prime.
//!
//! The field kernels of this directory compute an exact integer product
//! through several 30-bit primes and reduce it into the field; their dispatch
//! first checks that the product of the primes exceeds the largest
//! accumulation. The kernel here is another function: its output is defined as
//! the centered residue of the product modulo one prime, so no integer is
//! reconstructed and the exact-product capacity rule does not apply. Its only
//! arithmetic condition is the lazy-reduction bound of the 32-bit pointwise
//! dot: at most [`I32_LAZY_DOT_BATCH`] products are summed before a reduction,
//! which is safe for every prime below `2^30`. Between batches every
//! accumulator is a reduced residue, so the width of a block does not enter.

use super::*;
use akita_algebra::NttPrime;
use akita_error::checked;
use akita_params::SmallCommitPrime;
use akita_types::RingVec;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod rank_two;

#[cfg(test)]
mod split;

/// Exclusive upper bound on a modulus of the 32-bit transform kernels.
const SINGLE_PRIME_MODULUS_BOUND: u64 = 1 << 30;

/// Four contiguous NTT rows of one column with a 64-byte pad so consecutive
/// columns map to distinct L1d cache sets on power-of-two ring dimensions.
#[repr(C, align(64))]
struct Col4Entry<const D: usize> {
    rows: [[MontCoeff<i32>; D]; 4],
    _pad: [i32; 16],
}

/// One transformed NTT limb with a 64-byte pad to avoid L1d cache-set aliasing
/// across batched right-hand-side columns.
#[repr(C, align(64))]
struct PaddedLimb<const D: usize> {
    limb: [MontCoeff<i32>; D],
    _pad: [i32; 16],
}

enum SinglePrimeStorage<const D: usize> {
    RowMajor(Vec<CyclotomicCrtNtt<i32, 1, D>>),
    /// Column-major `[col][row]` layout for four-row matrices so all four rows
    /// of a column sit contiguously in cache for fused four-row accumulation.
    ColMajor4(Vec<Col4Entry<D>>),
}

/// A matrix of centered residues in transform form modulo one prime.
pub(crate) struct SinglePrimeMatrix<const D: usize> {
    prime: SmallCommitPrime,
    params: CrtNttParamSet<i32, 1, D>,
    num_rows: usize,
    num_cols: usize,
    storage: SinglePrimeStorage<D>,
}

impl<const D: usize> core::fmt::Debug for SinglePrimeMatrix<D> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("SinglePrimeMatrix")
            .field("prime", &self.prime)
            .field("ring_dimension", &D)
            .field("num_rows", &self.num_rows)
            .field("num_cols", &self.num_cols)
            .finish_non_exhaustive()
    }
}

impl<const D: usize> SinglePrimeMatrix<D> {
    /// Transform a `num_rows` by `num_cols` matrix modulo `prime`.
    ///
    /// `centered` holds `num_rows * num_cols * D` coefficients in row-major
    /// order, entry `row * num_cols + column` first, each of absolute value at
    /// most `(prime - 1) / 2`.
    ///
    /// # Errors
    ///
    /// Returns an error when the prime is not below `2^30`, when `X^D + 1`
    /// does not split completely modulo the prime, when the shape is empty or
    /// disagrees with the length of `centered`, or when a coefficient is not
    /// centered.
    pub(crate) fn prepare(
        prime: SmallCommitPrime,
        num_rows: usize,
        num_cols: usize,
        centered: &[i32],
    ) -> Result<Self, AkitaError> {
        let modulus = u64::from(prime.modulus());
        if modulus >= SINGLE_PRIME_MODULUS_BOUND || !prime.supports_ring_dimension(D) {
            return Err(AkitaError::InvalidSetup(format!(
                "modulus {modulus} has no one-limb transform at ring dimension {D}"
            )));
        }
        let len = num_rows
            .checked_mul(num_cols)
            .filter(|&len| len > 0)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("single-prime matrix shape is empty or overflows".into())
            })?;
        let expected = len.checked_mul(D).ok_or_else(|| {
            AkitaError::InvalidSetup("single-prime matrix coefficient count overflows".into())
        })?;
        if centered.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: centered.len(),
            });
        }
        let half = u64::from(prime.half());
        if let Some(index) = centered
            .iter()
            .position(|coefficient| u64::from(coefficient.unsigned_abs()) > half)
        {
            return Err(AkitaError::InvalidSetup(format!(
                "single-prime matrix coefficient {index} is not centered modulo {modulus}"
            )));
        }
        // The modulus is below 2^30, so it fits `i32`.
        let modulus = i32::try_from(modulus).map_err(|_| {
            AkitaError::Internal("single-prime modulus does not fit a 32-bit limb".into())
        })?;
        let params = CrtNttParamSet::<i32, 1, D>::new([NttPrime::<i32>::new(modulus)]);
        let storage = if num_rows == 4
            && cfg!(any(
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "aarch64"
            )) {
            let transform_col = |col: usize| -> Col4Entry<D> {
                Col4Entry {
                    rows: from_fn(|row| {
                        let start = (row * num_cols + col) * D;
                        let coefficients: &[i32; D] = centered[start..start + D]
                            .try_into()
                            .expect("exact D-element chunk");
                        CyclotomicCrtNtt::from_centered_i32_coefficients(coefficients, &params)
                            .limbs[0]
                    }),
                    _pad: [0; 16],
                }
            };
            #[cfg(feature = "parallel")]
            let cols = (0..num_cols).into_par_iter().map(transform_col).collect();
            #[cfg(not(feature = "parallel"))]
            let cols = (0..num_cols).map(transform_col).collect();
            SinglePrimeStorage::ColMajor4(cols)
        } else {
            let transform = |entry: &[i32]| {
                let coefficients: &[i32; D] = entry.try_into().expect("exact D-element chunk");
                CyclotomicCrtNtt::from_centered_i32_coefficients(coefficients, &params)
            };
            #[cfg(feature = "parallel")]
            let entries = centered.par_chunks_exact(D).map(transform).collect();
            #[cfg(not(feature = "parallel"))]
            let entries = centered.chunks_exact(D).map(transform).collect();
            SinglePrimeStorage::RowMajor(entries)
        };
        Ok(Self {
            prime,
            params,
            num_rows,
            num_cols,
            storage,
        })
    }

    #[cfg(test)]
    fn to_row_major_entries(&self) -> Vec<CyclotomicCrtNtt<i32, 1, D>> {
        match &self.storage {
            SinglePrimeStorage::RowMajor(entries) => entries.clone(),
            SinglePrimeStorage::ColMajor4(cols) => {
                let mut entries = Vec::with_capacity(4 * self.num_cols);
                for row in 0..4 {
                    for col in cols {
                        entries.push(CyclotomicCrtNtt {
                            limbs: [col.rows[row]],
                        });
                    }
                }
                entries
            }
        }
    }

    /// The prime of this matrix.
    pub(crate) fn prime(&self) -> SmallCommitPrime {
        self.prime
    }

    /// Number of matrix rows.
    pub(crate) fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of matrix columns.
    pub(crate) fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Number of residue products the kernel sums before one reduction.
    pub(crate) fn pointwise_dot_batch_size(&self) -> usize {
        self.params.pointwise_dot_batch_size()
    }
}

fn validate_single_prime_mat_vec_request<const D: usize>(
    matrix: &SinglePrimeMatrix<D>,
    block_ranges: &[Range<usize>],
    shape: DigitShape,
    policy: I8CommitPolicy,
) -> Result<(), AkitaError> {
    if !matches!(policy, I8CommitPolicy::Dense) {
        return Err(AkitaError::InvalidInput(
            "small-modulus commitment supports only dense balanced digits".into(),
        ));
    }
    validate_i8_log_basis(shape.log_basis)?;
    if shape.num_digits == 0 {
        return Err(AkitaError::InvalidInput(
            "small-modulus commitment requires at least one digit".into(),
        ));
    }
    if matrix.pointwise_dot_batch_size() > I32_LAZY_DOT_BATCH {
        return Err(AkitaError::Internal(
            "single-prime lazy dot batch exceeds its reduction bound".into(),
        ));
    }
    for block in block_ranges {
        let width = block.len().checked_mul(shape.num_digits).ok_or_else(|| {
            AkitaError::InvalidInput("small-modulus commitment block width overflows".into())
        })?;
        if width > matrix.num_cols {
            return Err(AkitaError::InvalidInput(format!(
                "digit block of width {width} is wider than the single-prime matrix of width {}",
                matrix.num_cols
            )));
        }
    }
    Ok(())
}

/// One product per block of digit columns, each modulo the prime of `matrix`.
///
/// The result holds one vector of `matrix.num_rows()` rings per block. Every
/// coefficient is the centered residue of the product, in
/// `[-(prime - 1) / 2, (prime - 1) / 2]`, embedded in `F`. A block may be
/// shorter than the matrix width but not longer.
///
/// A digit plane whose coefficients are all zero is left out of the product.
/// Its term is zero modulo the prime, and the final reduction maps every
/// representative of the accumulated residue to the same centered value, so
/// the result is the same with and without the plane.
///
/// # Errors
///
/// Returns an error for a policy other than the dense one, an unsupported
/// digit basis, an empty digit shape, a lazy-dot batch above the bound that is
/// safe for a prime below `2^30`, or a block wider than the matrix, and the
/// errors of the source.
pub(crate) fn single_prime_mat_vec_blocks_i8<F, S, const D: usize>(
    matrix: &SinglePrimeMatrix<D>,
    source: &S,
    block_ranges: &[Range<usize>],
    shape: DigitShape,
    policy: I8CommitPolicy,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    validate_single_prime_mat_vec_request(matrix, block_ranges, shape, policy)?;
    let digit_bound = I8Rows::digit_abs_bound(source, shape);
    match &matrix.storage {
        SinglePrimeStorage::ColMajor4(cols) => {
            if cols.len() != matrix.num_cols || matrix.num_rows != 4 {
                return Err(AkitaError::Internal(
                    "single-prime matrix storage disagrees with its shape".into(),
                ));
            }
            single_prime_mat_vec_blocks_i8_4rows_colmajor::<F, S, D>(
                cols,
                source,
                block_ranges,
                shape,
                digit_bound,
                &matrix.params,
            )
        }
        SinglePrimeStorage::RowMajor(entries) => {
            let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> =
                entries.chunks_exact(matrix.num_cols).collect();
            if rows.len() != matrix.num_rows {
                return Err(AkitaError::Internal(
                    "single-prime matrix storage disagrees with its shape".into(),
                ));
            }
            if shape.num_digits == 1 && block_ranges.len() >= 32 && matrix.num_cols >= 256 {
                return single_prime_mat_vec_blocks_i8_tiled::<F, S, D>(
                    &rows,
                    source,
                    block_ranges,
                    shape,
                    digit_bound,
                    &matrix.params,
                );
            }
            mat_vec_mul_digits_i8_block_parallel::<F, S, i32, 1, D, true>(
                &rows,
                source,
                block_ranges,
                shape,
                digit_bound,
                &matrix.params,
            )
        }
    }
}

/// Same product as [`single_prime_mat_vec_blocks_i8`], writing the finalized
/// inner commitment rings directly into a flat [`RingVec`] in parallel without
/// allocating per-block ring vectors or running a serial flatten copy.
pub(crate) fn single_prime_mat_vec_blocks_i8_ring_vec<F, S, const D: usize>(
    matrix: &SinglePrimeMatrix<D>,
    source: &S,
    block_ranges: &[Range<usize>],
    shape: DigitShape,
    policy: I8CommitPolicy,
) -> Result<RingVec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    validate_single_prime_mat_vec_request(matrix, block_ranges, shape, policy)?;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if rank_two::eligible(matrix, block_ranges, shape) {
        return rank_two::commit(matrix, source, block_ranges, shape);
    }
    if let SinglePrimeStorage::ColMajor4(cols) = &matrix.storage {
        if cols.len() != matrix.num_cols || matrix.num_rows != 4 {
            return Err(AkitaError::Internal(
                "single-prime matrix storage disagrees with its shape".into(),
            ));
        }
        const COL_STRIP: usize = 64;
        let macro_strip_cols = macro_strip_cols_for_entry(size_of::<Col4Entry<D>>(), COL_STRIP);
        let digit_bound = I8Rows::digit_abs_bound(source, shape);
        let (accs, negated_binary) = single_prime_mat_vec_blocks_i8_4rows_colmajor_accs::<S, D>(
            cols,
            source,
            block_ranges,
            shape,
            digit_bound,
            &matrix.params,
            macro_strip_cols,
        )?;
        let ring_count = checked::product([accs.len(), 4])
            .ok_or_else(|| AkitaError::Internal("inner commitment row count overflow".into()))?;
        let finalize_one = |idx: usize| -> [F; D] {
            let acc = &accs[idx / 4][idx % 4];
            let ring: CyclotomicRing<F, D> = if negated_binary {
                -acc.to_ring(&matrix.params)
            } else {
                acc.to_ring(&matrix.params)
            };
            *ring.coefficients()
        };
        #[cfg(feature = "parallel")]
        let flat_rings: Vec<[F; D]> = (0..ring_count).into_par_iter().map(finalize_one).collect();
        #[cfg(not(feature = "parallel"))]
        let flat_rings: Vec<[F; D]> = (0..ring_count).map(finalize_one).collect();
        return RingVec::from_coeffs_with_ring_dim(flat_rings.into_flattened(), D);
    }
    crate::typed_inner_rows(single_prime_mat_vec_blocks_i8::<F, S, D>(
        matrix,
        source,
        block_ranges,
        shape,
        policy,
    )?)
}

/// Portable reference for [`negate_binary_plane_or_zero`].
#[inline]
pub fn negate_binary_plane_or_zero_scalar<const D: usize>(
    plane: &[i8; D],
    dst: &mut [i8; D],
) -> Result<bool, AkitaError> {
    let mut any = 0_u8;
    let mut bad = 0_u8;
    for (&v, out) in plane.iter().zip(dst.iter_mut()) {
        let u = v as u8;
        bad |= u.wrapping_add(1) & 0xFE;
        let bit = u & 1;
        any |= bit;
        *out = bit as i8;
    }
    if bad != 0 {
        return Err(AkitaError::InvalidInput(
            "negated-bit plane contains coefficient outside {-1, 0}".into(),
        ));
    }
    Ok(any == 0)
}

/// NEON implementation of `negate_binary_raw`: validates 16 bytes per step for
/// membership in `{-1, 0}`, writes `-src` (`{0, 1}`) to `dst`, and returns
/// `Ok(true)` if every byte is zero.
///
/// # Safety
///
/// Caller must ensure NEON is available, `src` is valid for `len` readable `i8`
/// elements, `dst` is valid for `len` writable `i8` elements, and `src` and
/// `dst` are either equal (in-place) or non-overlapping.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn negate_binary_raw_neon(
    src: *const i8,
    dst: *mut i8,
    len: usize,
) -> Result<bool, AkitaError> {
    use core::arch::aarch64::*;
    let src_u8 = src.cast::<u8>();
    let dst_u8 = dst.cast::<u8>();
    // SAFETY: caller guarantees NEON availability and pointer validity for `len` bytes.
    let (mut bad, mut any, mut i) = unsafe {
        let ones = vdupq_n_u8(1);
        let mask_fe = vdupq_n_u8(0xFE);
        let mut any_v = vdupq_n_u8(0);
        let mut bad_v = vdupq_n_u8(0);
        let mut i = 0_usize;
        while i + 16 <= len {
            let u = vld1q_u8(src_u8.add(i));
            bad_v = vorrq_u8(bad_v, vandq_u8(vaddq_u8(u, ones), mask_fe));
            let bits = vandq_u8(u, ones);
            any_v = vorrq_u8(any_v, bits);
            vst1q_u8(dst_u8.add(i), bits);
            i += 16;
        }
        (vmaxvq_u8(bad_v), vmaxvq_u8(any_v), i)
    };
    while i < len {
        // SAFETY: `i < len`, in bounds for both `src` and `dst`.
        let u = unsafe { *src_u8.add(i) };
        bad |= u.wrapping_add(1) & 0xFE;
        let bit = u & 1;
        any |= bit;
        // SAFETY: `i < len`, read already completed before writing.
        unsafe {
            *dst_u8.add(i) = bit;
        }
        i += 1;
    }
    if bad != 0 {
        return Err(AkitaError::InvalidInput(
            "negated-bit plane contains coefficient outside {-1, 0}".into(),
        ));
    }
    Ok(any == 0)
}

/// Validate that every byte of `plane` lies in `{-1, 0}`, write `-plane` (`{0, 1}`)
/// into `dst`, and return `Ok(true)` if the plane is all zeros.
#[inline]
pub fn negate_binary_plane_or_zero<const D: usize>(
    plane: &[i8; D],
    dst: &mut [i8; D],
) -> Result<bool, AkitaError> {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON checked above; `plane` and `dst` are disjoint `D`-element arrays.
        return unsafe { negate_binary_raw_neon(plane.as_ptr(), dst.as_mut_ptr(), D) };
    }
    negate_binary_plane_or_zero_scalar(plane, dst)
}

/// Validate in place that every byte of `vals` lies in `{-1, 0}` and overwrite
/// each entry with `-v` (`{0, 1}`).
#[inline]
pub(crate) fn negate_binary_slice_in_place(vals: &mut [i8]) -> Result<(), AkitaError> {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let len = vals.len();
        let ptr = vals.as_mut_ptr();
        // SAFETY: NEON checked above; `ptr` is valid for `len` read/write elements (in-place).
        let _ = unsafe { negate_binary_raw_neon(ptr.cast_const(), ptr, len) }?;
        return Ok(());
    }
    let mut bad = 0_u8;
    for v in vals {
        let u = *v as u8;
        bad |= u.wrapping_add(1) & 0xFE;
        *v = (u & 1) as i8;
    }
    if bad != 0 {
        return Err(AkitaError::InvalidInput(
            "negated-bit plane contains coefficient outside {-1, 0}".into(),
        ));
    }
    Ok(())
}

/// Target byte footprint of one outer column strip of the transformed matrix.
/// Keeps every worker reading from the same L2-sized matrix slice instead of
/// streaming the full matrix once per block tile.
const TARGET_MACRO_STRIP_BYTES: usize = 4 * 1024 * 1024;

#[inline]
fn macro_strip_cols_for_entry(entry_bytes: usize, sub_strip: usize) -> usize {
    let sub_strip = sub_strip.max(1);
    let raw = TARGET_MACRO_STRIP_BYTES / entry_bytes.max(1);
    (raw / sub_strip).max(1) * sub_strip
}

fn single_prime_mat_vec_blocks_i8_4rows_colmajor<F, S, const D: usize>(
    cols: &[Col4Entry<D>],
    source: &S,
    blocks: &[Range<usize>],
    shape: DigitShape,
    digit_bound: u64,
    params: &CrtNttParamSet<i32, 1, D>,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    const COL_STRIP: usize = 64;
    let macro_strip_cols = macro_strip_cols_for_entry(size_of::<Col4Entry<D>>(), COL_STRIP);
    single_prime_mat_vec_blocks_i8_4rows_colmajor_with_strip(
        cols,
        source,
        blocks,
        shape,
        digit_bound,
        params,
        macro_strip_cols,
    )
}

fn single_prime_mat_vec_blocks_i8_4rows_colmajor_with_strip<F, S, const D: usize>(
    cols: &[Col4Entry<D>],
    source: &S,
    blocks: &[Range<usize>],
    shape: DigitShape,
    digit_bound: u64,
    params: &CrtNttParamSet<i32, 1, D>,
    macro_strip_cols: usize,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    let (accs, negated_binary) = single_prime_mat_vec_blocks_i8_4rows_colmajor_accs::<S, D>(
        cols,
        source,
        blocks,
        shape,
        digit_bound,
        params,
        macro_strip_cols,
    )?;

    let finalize = |b_accs: &[CyclotomicCrtNtt<i32, 1, D>; 4]| -> Vec<CyclotomicRing<F, D>> {
        if negated_binary {
            b_accs.iter().map(|acc| -acc.to_ring(params)).collect()
        } else {
            b_accs.iter().map(|acc| acc.to_ring(params)).collect()
        }
    };

    #[cfg(feature = "parallel")]
    let out = accs.par_iter().map(finalize).collect();
    #[cfg(not(feature = "parallel"))]
    let out = accs.iter().map(finalize).collect();
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn fill_rhs_batch<S, const D: usize>(
    source: &S,
    block_idx: usize,
    block_start: usize,
    col_start: usize,
    col_end: usize,
    shape: DigitShape,
    binary_01: bool,
    negated_binary: bool,
    lut: &DigitMontLut<i32, 1>,
    params: &CrtNttParamSet<i32, 1, D>,
    digits: &mut S::I8Scratch,
    rhs_buf: &mut [PaddedLimb<D>],
) -> Result<u64, AkitaError>
where
    S: I8Rows<D>,
{
    let count = col_end - col_start;
    debug_assert!(count <= 64 && count <= rhs_buf.len());
    if negated_binary && shape.num_digits == 1 && D >= 64 && D.is_power_of_two() {
        if let Some(words) =
            source.borrowed_negated_binary_u64(block_idx, block_start, col_start..col_end, shape)
        {
            let words_per_ring = D / 64;
            debug_assert_eq!(words.len(), count * words_per_ring);
            let mut nz_mask = 0_u64;
            for (j, ring_words) in words.chunks_exact(words_per_ring).enumerate() {
                if ring_words.iter().fold(0_u64, |acc, &w| acc | w) == 0 {
                    continue;
                }
                lut.fill_ntt_bits_u64_limb::<D>(0, ring_words, params, &mut rhs_buf[j].limb);
                nz_mask |= 1_u64 << j;
            }
            return Ok(nz_mask);
        }
    }
    let ring_start = col_start / shape.num_digits;
    let ring_end = col_end.div_ceil(shape.num_digits);
    let offset = col_start % shape.num_digits;
    let direct_01 = if negated_binary {
        source.i8_rows_negated_binary_01(
            block_idx,
            block_start,
            ring_start..ring_end,
            shape,
            digits,
        )
    } else {
        None
    };
    let (decoded, already_01) = match direct_01 {
        Some(res) => {
            let (rows, all_zero) = res?;
            if all_zero {
                return Ok(0);
            }
            (rows, true)
        }
        None => (
            source.i8_rows(block_idx, block_start, ring_start..ring_end, shape, digits)?,
            binary_01,
        ),
    };
    let slice = &decoded[offset..offset + count];
    let mut nz_mask = 0_u64;
    let mut pos_plane = [0i8; D];
    for (j, plane) in slice.iter().enumerate() {
        if negated_binary && !already_01 {
            if negate_binary_plane_or_zero(plane, &mut pos_plane)? {
                continue;
            }
            lut.fill_ntt_bits_limb::<D>(0, &pos_plane, params, &mut rhs_buf[j].limb);
        } else {
            if is_zero_plane(plane) {
                continue;
            }
            if already_01 {
                lut.fill_ntt_bits_limb::<D>(0, plane, params, &mut rhs_buf[j].limb);
            } else {
                lut.fill_ntt_limb::<false, D>(0, plane, params, &mut rhs_buf[j].limb);
            }
        }
        nz_mask |= 1_u64 << j;
    }
    Ok(nz_mask)
}

#[allow(
    clippy::type_complexity,
    reason = "the returned tuple is taken apart by its callers"
)]
fn single_prime_mat_vec_blocks_i8_4rows_colmajor_accs<S, const D: usize>(
    cols: &[Col4Entry<D>],
    source: &S,
    blocks: &[Range<usize>],
    shape: DigitShape,
    digit_bound: u64,
    params: &CrtNttParamSet<i32, 1, D>,
    macro_strip_cols: usize,
) -> Result<(Vec<[CyclotomicCrtNtt<i32, 1, D>; 4]>, bool), AkitaError>
where
    S: I8Rows<D>,
{
    if blocks.is_empty() {
        return Ok((Vec::new(), false));
    }
    const MAX_DOT_BATCH: usize = 64;
    const COL_STRIP: usize = 64;

    let dot_batch =
        CyclotomicCrtNtt::<i32, 1, D>::max_lazy_4row_dot_batch(params).min(MAX_DOT_BATCH);
    let block_tile = if blocks.len() >= 56 {
        4
    } else if blocks.len() >= 2 {
        2
    } else {
        1
    };
    let macro_strip_cols = macro_strip_cols.max(COL_STRIP);
    let lut = DigitMontLut::<i32, 1>::new_with_digit_bound(params, digit_bound);
    let binary_01 = source.is_binary_01(shape);
    let negated_binary = !binary_01 && source.is_negated_binary(shape);
    let max_live_width = blocks
        .iter()
        .map(|b| b.len() * shape.num_digits)
        .max()
        .unwrap_or(0);

    let init = || {
        let alloc_buf = || {
            (0..dot_batch)
                .map(|_| PaddedLimb {
                    limb: [MontCoeff::from_raw(0i32); D],
                    _pad: [0; 16],
                })
                .collect::<Vec<_>>()
        };
        (
            source.i8_scratch(shape, dot_batch),
            alloc_buf(),
            alloc_buf(),
        )
    };

    let mut accs = vec![
        [
            CyclotomicCrtNtt::<i32, 1, D>::zero(),
            CyclotomicCrtNtt::<i32, 1, D>::zero(),
            CyclotomicCrtNtt::<i32, 1, D>::zero(),
            CyclotomicCrtNtt::<i32, 1, D>::zero(),
        ];
        blocks.len()
    ];

    #[cfg(not(feature = "parallel"))]
    let mut serial_scratch = init();

    for macro_start in (0..max_live_width).step_by(macro_strip_cols) {
        let macro_end = (macro_start + macro_strip_cols).min(max_live_width);
        let apply_tile = |(digits, rhs_buf_a, rhs_buf_b): &mut (
            S::I8Scratch,
            Vec<PaddedLimb<D>>,
            Vec<PaddedLimb<D>>,
        ),
                          (tile_idx, tile_accs): (
            usize,
            &mut [[CyclotomicCrtNtt<i32, 1, D>; 4]],
        )|
         -> Result<(), AkitaError> {
            let tile_start = tile_idx * block_tile;
            let tile_blocks = &blocks[tile_start..tile_start + tile_accs.len()];
            let tile_max_width = tile_blocks
                .iter()
                .map(|b| b.len() * shape.num_digits)
                .max()
                .unwrap_or(0)
                .min(macro_end);
            if macro_start >= tile_max_width {
                return Ok(());
            }
            let zero_limb = [MontCoeff::from_raw(0i32); D];
            let mut col_refs = [&cols[0].rows; MAX_DOT_BATCH];

            for strip_start in (macro_start..tile_max_width).step_by(COL_STRIP) {
                let strip_end = (strip_start + COL_STRIP).min(tile_max_width);
                let mut local_b = 0usize;
                while local_b < tile_blocks.len() {
                    let block_a = &tile_blocks[local_b];
                    let width_a = block_a.len() * shape.num_digits;
                    if local_b + 1 < tile_blocks.len() {
                        let block_b = &tile_blocks[local_b + 1];
                        let width_b = block_b.len() * shape.num_digits;
                        if strip_start < width_a
                            && strip_start < width_b
                            && strip_end.min(width_a) == strip_end.min(width_b)
                        {
                            let b_end = strip_end.min(width_a);
                            let mut col = strip_start;
                            while col < b_end {
                                let batch_end = (col + dot_batch).min(b_end);
                                let mask_a = fill_rhs_batch(
                                    source,
                                    tile_start + local_b,
                                    block_a.start,
                                    col,
                                    batch_end,
                                    shape,
                                    binary_01,
                                    negated_binary,
                                    &lut,
                                    params,
                                    digits,
                                    rhs_buf_a,
                                )?;
                                let mask_b = fill_rhs_batch(
                                    source,
                                    tile_start + local_b + 1,
                                    block_b.start,
                                    col,
                                    batch_end,
                                    shape,
                                    binary_01,
                                    negated_binary,
                                    &lut,
                                    params,
                                    digits,
                                    rhs_buf_b,
                                )?;
                                let both = mask_a | mask_b;
                                if both != 0 {
                                    if mask_b == 0 {
                                        let mut rhs_a_refs = [&zero_limb; MAX_DOT_BATCH];
                                        let mut bits = mask_a;
                                        let mut nz = 0usize;
                                        while bits != 0 {
                                            let j = bits.trailing_zeros() as usize;
                                            bits &= bits - 1;
                                            col_refs[nz] = &cols[col + j].rows;
                                            rhs_a_refs[nz] = &rhs_buf_a[j].limb;
                                            nz += 1;
                                        }
                                        CyclotomicCrtNtt::add_assign_pointwise_dot_4rows_colmajor(
                                            &mut tile_accs[local_b],
                                            &col_refs[..nz],
                                            &rhs_a_refs[..nz],
                                            params,
                                        );
                                    } else if mask_a == 0 {
                                        let mut rhs_b_refs = [&zero_limb; MAX_DOT_BATCH];
                                        let mut bits = mask_b;
                                        let mut nz = 0usize;
                                        while bits != 0 {
                                            let j = bits.trailing_zeros() as usize;
                                            bits &= bits - 1;
                                            col_refs[nz] = &cols[col + j].rows;
                                            rhs_b_refs[nz] = &rhs_buf_b[j].limb;
                                            nz += 1;
                                        }
                                        CyclotomicCrtNtt::add_assign_pointwise_dot_4rows_colmajor(
                                            &mut tile_accs[local_b + 1],
                                            &col_refs[..nz],
                                            &rhs_b_refs[..nz],
                                            params,
                                        );
                                    } else {
                                        let mut rhs_a_refs = [&zero_limb; MAX_DOT_BATCH];
                                        let mut rhs_b_refs = [&zero_limb; MAX_DOT_BATCH];
                                        let mut bits = both;
                                        let mut nz = 0usize;
                                        while bits != 0 {
                                            let j = bits.trailing_zeros() as usize;
                                            bits &= bits - 1;
                                            col_refs[nz] = &cols[col + j].rows;
                                            rhs_a_refs[nz] = if (mask_a >> j) & 1 != 0 {
                                                &rhs_buf_a[j].limb
                                            } else {
                                                &zero_limb
                                            };
                                            rhs_b_refs[nz] = if (mask_b >> j) & 1 != 0 {
                                                &rhs_buf_b[j].limb
                                            } else {
                                                &zero_limb
                                            };
                                            nz += 1;
                                        }
                                        let (left, right) = tile_accs.split_at_mut(local_b + 1);
                                        CyclotomicCrtNtt::add_assign_pointwise_dot_4rows_2blocks_colmajor(
                                                &mut left[local_b],
                                                &mut right[0],
                                                &col_refs[..nz],
                                                &rhs_a_refs[..nz],
                                                &rhs_b_refs[..nz],
                                                params,
                                            );
                                    }
                                }
                                col = batch_end;
                            }
                            local_b += 2;
                            continue;
                        }
                    }
                    if strip_start < width_a {
                        let b_end = strip_end.min(width_a);
                        let mut col = strip_start;
                        while col < b_end {
                            let batch_end = (col + dot_batch).min(b_end);
                            let mask_a = fill_rhs_batch(
                                source,
                                tile_start + local_b,
                                block_a.start,
                                col,
                                batch_end,
                                shape,
                                binary_01,
                                negated_binary,
                                &lut,
                                params,
                                digits,
                                rhs_buf_a,
                            )?;
                            if mask_a != 0 {
                                let mut rhs_a_refs = [&zero_limb; MAX_DOT_BATCH];
                                let mut bits = mask_a;
                                let mut nz = 0usize;
                                while bits != 0 {
                                    let j = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    col_refs[nz] = &cols[col + j].rows;
                                    rhs_a_refs[nz] = &rhs_buf_a[j].limb;
                                    nz += 1;
                                }
                                CyclotomicCrtNtt::add_assign_pointwise_dot_4rows_colmajor(
                                    &mut tile_accs[local_b],
                                    &col_refs[..nz],
                                    &rhs_a_refs[..nz],
                                    params,
                                );
                            }
                            col = batch_end;
                        }
                    }
                    local_b += 1;
                }
            }
            Ok(())
        };

        #[cfg(feature = "parallel")]
        accs.par_chunks_mut(block_tile)
            .enumerate()
            .try_for_each_init(init, apply_tile)?;
        #[cfg(not(feature = "parallel"))]
        accs.chunks_mut(block_tile)
            .enumerate()
            .try_for_each(|tile| apply_tile(&mut serial_scratch, tile))?;
    }

    Ok((accs, negated_binary))
}

/// Column-strip-outer, block-tiled traversal for single-prime `num_digits == 1`
/// row-major commitments: streams one L2-sized matrix column strip at a time
/// across all blocks instead of walking the full matrix once per block tile.
fn single_prime_mat_vec_blocks_i8_tiled<F, S, const D: usize>(
    ntt_mat: &[&[CyclotomicCrtNtt<i32, 1, D>]],
    source: &S,
    blocks: &[Range<usize>],
    shape: DigitShape,
    digit_bound: u64,
    params: &CrtNttParamSet<i32, 1, D>,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    const STRIP_BATCHES: usize = 4;
    let decode_rings = params.small_prime_pointwise_dot_batch_size().max(1);
    let col_strip = decode_rings * STRIP_BATCHES;
    let entry_bytes = ntt_mat
        .len()
        .saturating_mul(size_of::<CyclotomicCrtNtt<i32, 1, D>>());
    let macro_strip_cols = macro_strip_cols_for_entry(entry_bytes, col_strip);
    single_prime_mat_vec_blocks_i8_tiled_with_strip(
        ntt_mat,
        source,
        blocks,
        shape,
        digit_bound,
        params,
        macro_strip_cols,
    )
}

fn single_prime_mat_vec_blocks_i8_tiled_with_strip<F, S, const D: usize>(
    ntt_mat: &[&[CyclotomicCrtNtt<i32, 1, D>]],
    source: &S,
    blocks: &[Range<usize>],
    shape: DigitShape,
    digit_bound: u64,
    params: &CrtNttParamSet<i32, 1, D>,
    macro_strip_cols: usize,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    const BLOCK_TILE: usize = 8;
    const STRIP_BATCHES: usize = 4;

    let n_a = ntt_mat.len();
    let lut = DigitMontLut::<i32, 1>::new_with_digit_bound(params, digit_bound);
    let binary_01 = source.is_binary_01(shape);
    let negated_binary = !binary_01 && source.is_negated_binary(shape);
    let decode_rings = params.small_prime_pointwise_dot_batch_size().max(1);
    let col_strip = decode_rings * STRIP_BATCHES;
    let macro_strip_cols = macro_strip_cols.max(col_strip);
    let max_live_width = blocks.iter().map(Range::len).max().unwrap_or(0);

    let init = || {
        (
            source.i8_scratch(shape, decode_rings),
            I8ColumnScratch::<i32, 1, D>::new(),
            if negated_binary {
                vec![[0i8; D]; decode_rings]
            } else {
                Vec::new()
            },
        )
    };

    let mut accs = vec![CyclotomicCrtNtt::<i32, 1, D>::zero(); blocks.len() * n_a];

    #[cfg(not(feature = "parallel"))]
    let mut serial_scratch = init();

    for macro_start in (0..max_live_width).step_by(macro_strip_cols) {
        let macro_end = (macro_start + macro_strip_cols).min(max_live_width);
        let apply_tile = |(digits, scratch, pos_buf): &mut (
            S::I8Scratch,
            I8ColumnScratch<i32, 1, D>,
            Vec<[i8; D]>,
        ),
                          (tile_idx, tile_accs): (usize, &mut [CyclotomicCrtNtt<i32, 1, D>])|
         -> Result<(), AkitaError> {
            let tile_start = tile_idx * BLOCK_TILE;
            let tile_len = tile_accs.len() / n_a;
            let tile_blocks = &blocks[tile_start..tile_start + tile_len];
            let tile_max_width = tile_blocks
                .iter()
                .map(Range::len)
                .max()
                .unwrap_or(0)
                .min(macro_end);
            if macro_start >= tile_max_width {
                return Ok(());
            }

            for strip_start in (macro_start..tile_max_width).step_by(col_strip) {
                let strip_end = (strip_start + col_strip).min(tile_max_width);
                for (local_b, block) in tile_blocks.iter().enumerate() {
                    let block_width = block.len();
                    if strip_start >= block_width {
                        continue;
                    }
                    let b_end = strip_end.min(block_width);
                    let b_accs = &mut tile_accs[local_b * n_a..(local_b + 1) * n_a];
                    let mut col = strip_start;
                    while col < b_end {
                        let batch_end = (col + decode_rings).min(b_end);
                        if negated_binary {
                            if let Some(res) = source.i8_rows_negated_binary_01(
                                tile_start + local_b,
                                block.start,
                                col..batch_end,
                                shape,
                                digits,
                            ) {
                                let (rows, all_zero) = res?;
                                if !all_zero {
                                    accumulate_i8_columns::<i32, 1, D, true>(
                                        b_accs, ntt_mat, col, rows, params, &lut, scratch, true,
                                    );
                                }
                                col = batch_end;
                                continue;
                            }
                        }
                        let rows = source.i8_rows(
                            tile_start + local_b,
                            block.start,
                            col..batch_end,
                            shape,
                            digits,
                        )?;
                        if negated_binary {
                            for (dst, src) in pos_buf[..rows.len()].iter_mut().zip(rows.iter()) {
                                let _ = negate_binary_plane_or_zero(src, dst)?;
                            }
                            accumulate_i8_columns::<i32, 1, D, true>(
                                b_accs,
                                ntt_mat,
                                col,
                                &pos_buf[..rows.len()],
                                params,
                                &lut,
                                scratch,
                                true,
                            );
                        } else {
                            accumulate_i8_columns::<i32, 1, D, true>(
                                b_accs, ntt_mat, col, rows, params, &lut, scratch, binary_01,
                            );
                        }
                        col = batch_end;
                    }
                }
            }
            Ok(())
        };

        #[cfg(feature = "parallel")]
        accs.par_chunks_mut(BLOCK_TILE * n_a)
            .enumerate()
            .try_for_each_init(init, apply_tile)?;
        #[cfg(not(feature = "parallel"))]
        accs.chunks_mut(BLOCK_TILE * n_a)
            .enumerate()
            .try_for_each(|tile| apply_tile(&mut serial_scratch, tile))?;
    }

    let finalize = |b_accs: &[CyclotomicCrtNtt<i32, 1, D>]| -> Vec<CyclotomicRing<F, D>> {
        if negated_binary {
            b_accs.iter().map(|acc| -acc.to_ring(params)).collect()
        } else {
            b_accs.iter().map(|acc| acc.to_ring(params)).collect()
        }
    };

    #[cfg(feature = "parallel")]
    let out = accs.par_chunks_exact(n_a).map(finalize).collect();
    #[cfg(not(feature = "parallel"))]
    let out = accs.chunks_exact(n_a).map(finalize).collect();
    Ok(out)
}

#[cfg(test)]
mod tests;
