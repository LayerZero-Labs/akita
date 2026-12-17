//! Extension seam: digit mat-vec products on external compute devices
//! (a16z/jolt#2604).

use super::*;
use crate::sources::block_digits::PackedDigits;
use akita_algebra::ntt::tables::Q128_NUM_PRIMES;
use akita_params::CommitmentSliceGeometry;
use akita_types::{AkitaExpandedSetup, PageAlignedBuffer};
use jolt_field::Prime128Offset6A23801F;
use std::fmt::Debug;
use std::sync::{Arc, OnceLock};
#[cfg(feature = "parallel")]
use std::sync::{Mutex, PoisonError};

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// The first `coeffs.len() / ring_d` rings of the setup matrix, offered to a
/// [`DigitMatVecFieldDeviceFactory`]. A device returns residues modulo
/// `primes`, the CRT primes the CPU backend lifts them with.
pub struct DigitMatVecFieldMatrix<'a> {
    pub ring_d: usize,
    pub primes: &'a [u32],
    pub coeffs: &'a [Prime128Offset6A23801F],
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Packed signed digits for [`DigitMatVecDevice::mat_vec_packed_zero_copy`].
/// Task `(columns, start)` multiplies `columns` by the `columns.len() * ring_d`
/// digits from digit index `start` of `storage`, each `bit_width` bits of two's
/// complement at bit `index * bit_width`. Digits past the end of `storage` are
/// zero. When `page_aligned` is `Some`, `storage` is its slice, so a device may
/// map those pages instead of copying them.
pub struct PackedZeroCopyInput<'a> {
    pub num_rows: usize,
    pub num_cols: usize,
    pub storage: &'a [u8],
    pub page_aligned: Option<&'a PageAlignedBuffer<u8>>,
    pub bit_width: u8,
    pub tasks: &'a [(Range<usize>, usize)],
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Products of the prepared matrix prefix, read as `num_rows` rows of
/// `num_cols` rings, with digit columns. For task `t` the result holds, for
/// each row `r` and prime `k`, the coefficients of `sum_c M[r][c] * digits(c)`
/// over the task's columns modulo `primes[k]`, in `[0, p_k)`, at offset
/// `((t * num_rows + r) * primes.len() + k) * ring_d`.
pub trait DigitMatVecDevice: Debug + Send + Sync {
    /// Products with `i8` digits that `fill` writes, `ring_d` per column, task
    /// after task.
    fn mat_vec(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        fill: &mut dyn FnMut(&mut [i8]),
    ) -> Result<Vec<u32>, AkitaError>;

    /// Products with packed digits; `None` leaves them to the CPU.
    fn mat_vec_packed_zero_copy(
        &self,
        input: &PackedZeroCopyInput<'_>,
    ) -> Option<Result<Vec<u32>, AkitaError>>;
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Prepares a device for a setup-matrix prefix, or returns `None` to keep its
/// products on the CPU.
pub type DigitMatVecFieldDeviceFactory =
    fn(DigitMatVecFieldMatrix<'_>) -> Option<Arc<dyn DigitMatVecDevice>>;

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// The process's digit mat-vec device factory. While it is unset, every
/// commitment product runs on the CPU.
pub static DIGIT_MAT_VEC_FIELD_DEVICE: OnceLock<DigitMatVecFieldDeviceFactory> = OnceLock::new();

/// Prepares a device for the first `num_elements` rings of `expanded`'s
/// matrix, or `None` when the field or CRT profile has no device path.
pub(crate) fn digit_mat_vec_prefix_field_device<F: Field + CanonicalEncoding, const D: usize>(
    expanded: &AkitaExpandedSetup<F>,
    num_elements: usize,
    factory: DigitMatVecFieldDeviceFactory,
) -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError> {
    if !const { crt_profile_selectable::<F>(CrtNttProfile::Q128) } {
        return Ok(None);
    }
    let Some(coeffs) = crate::as_fp128_slice(expanded.shared_matrix().as_field_slice())
        .and_then(|coeffs| coeffs.get(..num_elements.checked_mul(D)?))
    else {
        return Ok(None);
    };
    let ProtocolCrtNttParams::Q128(params) = select_crt_ntt_params::<F, D>()? else {
        return Ok(None);
    };
    let primes = params.primes.map(|prime| prime.p as u32);
    let _span = tracing::info_span!("digit_mat_vec_device_prepare", num_elements).entered();
    Ok(factory(DigitMatVecFieldMatrix {
        ring_d: D,
        primes: &primes,
        coeffs,
    }))
}

pub(crate) struct PackedDigitsMatVec<'a> {
    pub(crate) num_rows: usize,
    pub(crate) num_cols: usize,
    pub(crate) source: &'a PackedDigits<'a>,
    pub(crate) blocks: &'a [Range<usize>],
    pub(crate) shape: DigitShape,
    /// Fewest live columns worth a device round trip.
    pub(crate) min_columns: usize,
}

pub(crate) struct OuterSlicesMatVec<'a, F: Field, const D_A: usize> {
    pub(crate) n_a: usize,
    pub(crate) n_b: usize,
    pub(crate) inner_rows: &'a [&'a [CyclotomicRing<F, D_A>]],
    pub(crate) geometry: &'a CommitmentSliceGeometry,
    pub(crate) num_digits_outer: usize,
    pub(crate) log_basis_outer: u32,
}

fn lift_row_residues<F: Field + CanonicalEncoding, const D: usize>(
    row_residues: &[u32],
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
) -> Result<CyclotomicRing<F, D>, AkitaError> {
    let mut limbs = [[0i32; D]; Q128_NUM_PRIMES];
    for ((limb, chunk), prime) in limbs
        .iter_mut()
        .zip(row_residues.chunks_exact(D))
        .zip(params.primes.iter())
    {
        for (coeff, &residue) in limb.iter_mut().zip(chunk) {
            *coeff = i32::try_from(residue)
                .ok()
                .filter(|&residue| residue < prime.p)
                .ok_or_else(|| {
                    AkitaError::Internal(
                        "device digit mat-vec returned a non-canonical residue".into(),
                    )
                })?;
        }
    }
    Ok(params.ring_from_coefficient_residues::<F>(&limbs))
}

/// Device rows of every block, or `None` when the device declines.
fn device_group_rows<F: Field + CanonicalEncoding, const D: usize>(
    device: &dyn DigitMatVecDevice,
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    req: &PackedDigitsMatVec<'_>,
    chunk_width: usize,
) -> Result<Option<Vec<Vec<CyclotomicRing<F, D>>>>, AkitaError> {
    let PackedDigitsMatVec {
        num_rows,
        num_cols,
        source,
        blocks,
        ..
    } = *req;
    let digits = source.digits;
    // Columns past the stored digits are zero and add nothing to any row.
    let stored_rings = digits
        .stored_len()
        .saturating_sub(digits.start())
        .div_ceil(D);
    let mut tasks = Vec::new();
    let mut block_tasks = Vec::with_capacity(blocks.len());
    for block in blocks {
        let first = tasks.len();
        let live_width = block
            .len()
            .min(num_cols)
            .min(stored_rings.saturating_sub(block.start));
        for start in (0..live_width).step_by(chunk_width) {
            let end = (start + chunk_width).min(live_width);
            tasks.push((start..end, digits.start() + (block.start + start) * D));
        }
        block_tasks.push(first..tasks.len());
    }
    let input = PackedZeroCopyInput {
        num_rows,
        num_cols,
        storage: digits.storage(),
        page_aligned: digits.page_aligned(),
        bit_width: digits.bit_width(),
        tasks: &tasks,
    };
    let Some(residues) = device.mat_vec_packed_zero_copy(&input) else {
        return Ok(None);
    };
    let residues = residues?;
    let task_len = num_rows * Q128_NUM_PRIMES * D;
    if residues.len() != tasks.len() * task_len {
        return Err(AkitaError::Internal(
            "device digit mat-vec returned an unexpected residue count".into(),
        ));
    }
    cfg_iter!(block_tasks)
        .map(|tasks| {
            let mut rows = vec![CyclotomicRing::<F, D>::zero(); num_rows];
            for task in
                residues[tasks.start * task_len..tasks.end * task_len].chunks_exact(task_len)
            {
                for (row, chunk) in rows.iter_mut().zip(task.chunks_exact(Q128_NUM_PRIMES * D)) {
                    *row += lift_row_residues::<F, D>(chunk, params)?;
                }
            }
            Ok(rows)
        })
        .collect::<Result<Vec<_>, AkitaError>>()
        .map(Some)
}

/// Rows of a packed-digit commitment on the device `device` returns, or `None`
/// to run it on the CPU. A device error is logged and leaves it to the CPU.
pub(crate) fn mat_vec_mul_packed_digits_shared<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    req: &PackedDigitsMatVec<'_>,
    device: impl FnOnce() -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError>,
) -> Result<Option<Vec<Vec<CyclotomicRing<F, D>>>>, AkitaError> {
    let PackedDigitsMatVec {
        num_rows,
        num_cols,
        blocks,
        shape,
        min_columns,
        ..
    } = *req;
    let live_columns = blocks
        .iter()
        .map(|block| block.len().min(num_cols))
        .sum::<usize>();
    if blocks.len() < 2
        || live_columns < min_columns
        || shape.num_digits != 1
        || !const { crt_profile_selectable::<F>(CrtNttProfile::Q128) }
    {
        return Ok(None);
    }
    validate_i8_log_basis(shape.log_basis)?;
    let Some(base) = slot.q128_base() else {
        return Ok(None);
    };
    let (Some(matrix), params) = (base.negacyclic(), base.params()) else {
        return Ok(None);
    };
    if num_rows
        .checked_mul(num_cols)
        .and_then(|elements| matrix.get(..elements))
        .is_none()
    {
        return Ok(None);
    }
    let Some(chunk_width) = safe_crt_chunk_width::<F, _, Q128_NUM_PRIMES, D>(
        params,
        num_cols,
        balanced_digit_abs_bound(shape.log_basis),
    ) else {
        return Ok(None);
    };
    let Some(device) = device()? else {
        return Ok(None);
    };
    let _span = tracing::info_span!(
        "digit_mat_vec_device",
        ring_d = D,
        num_rows,
        num_cols,
        blocks = blocks.len()
    )
    .entered();
    device_group_rows::<F, D>(device.as_ref(), params, req, chunk_width).or_else(|error| {
        tracing::warn!(%error, "device digit mat-vec failed; using the host");
        Ok(None)
    })
}

/// Outer commitment rows of every slice on `device`, or `None` to run them on
/// the CPU. A device error is logged and leaves them to the CPU.
pub(crate) fn mat_vec_mul_outer_slices_device<
    F: Field + CanonicalEncoding,
    const D_A: usize,
    const D_B: usize,
>(
    slot: &PreparedNttCache<D_B>,
    device: &dyn DigitMatVecDevice,
    req: &OuterSlicesMatVec<'_, F, D_A>,
) -> Result<Option<Vec<CyclotomicRing<F, D_B>>>, AkitaError> {
    let OuterSlicesMatVec {
        n_a,
        n_b,
        inner_rows,
        geometry,
        num_digits_outer,
        log_basis_outer,
    } = *req;
    if !const { crt_profile_selectable::<F>(CrtNttProfile::Q128) }
        || !D_A.is_multiple_of(D_B)
        || n_a == 0
        || n_b == 0
        || num_digits_outer == 0
        || geometry.blinding_cols() != 0
        || inner_rows.len() != geometry.num_polynomials()
    {
        return Ok(None);
    }
    validate_i8_log_basis(log_basis_outer)?;
    let Some(base) = slot.q128_base() else {
        return Ok(None);
    };
    let (Some(matrix), params) = (base.negacyclic(), base.params()) else {
        return Ok(None);
    };
    let physical_width = geometry.physical_input_width();
    let num_slices = geometry.slice_count().get();
    let max_blocks = geometry.max_blocks_per_slice();
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let role_subcolumns = D_A / D_B;
    let block_ranges = geometry.block_ranges();
    let Some(num_live_blocks) = block_ranges.last().map(|range| range.end) else {
        return Ok(None);
    };
    if physical_width == 0
        || num_slices == 0
        || max_blocks == 0
        || akita_error::checked::product([n_a, role_subcolumns, num_digits_outer])
            != Some(per_block)
        || akita_error::checked::product([geometry.num_polynomials(), max_blocks, per_block])
            != Some(physical_width)
        || n_b
            .checked_mul(physical_width)
            .is_none_or(|n| n > matrix.len())
        || safe_crt_chunk_width::<F, _, Q128_NUM_PRIMES, D_B>(
            params,
            physical_width,
            balanced_digit_abs_bound(log_basis_outer),
        )
        .is_none_or(|w| w < physical_width)
        || num_live_blocks
            .checked_mul(n_a)
            .is_none_or(|rings| inner_rows.iter().any(|rows| rows.len() != rings))
    {
        return Ok(None);
    }

    let tasks = vec![0..physical_width; num_slices];
    let decompose_params = BalancedDecomposePow2Params::<F>::new(num_digits_outer, log_basis_outer);
    let block_i8_len = per_block * D_B;
    let poly_slice_i8_len = max_blocks * block_i8_len;
    let row_i8_len = role_subcolumns * num_digits_outer * D_B;
    let subcol_i8_len = num_digits_outer * D_B;

    let _span = tracing::info_span!(
        "outer_commit_device",
        ring_d = D_B,
        n_b,
        width = physical_width,
        slices = num_slices
    )
    .entered();
    // Slice by slice and polynomial by polynomial: each polynomial's live block
    // planes, then zero planes up to `max_blocks`, as `for_each_outer_slice_input`
    // lays them out.
    let mut fill = |dst: &mut [i8]| {
        debug_assert_eq!(dst.len(), num_slices * physical_width * D_B);
        let mut work = Vec::with_capacity(num_slices * inner_rows.len());
        for (slice_idx, slice_dst) in dst.chunks_exact_mut(physical_width * D_B).enumerate() {
            for (poly_idx, poly_dst) in slice_dst.chunks_exact_mut(poly_slice_i8_len).enumerate() {
                work.push((slice_idx, poly_idx, poly_dst));
            }
        }
        let fill_item = |(slice_idx, poly_idx, poly_dst): (usize, usize, &mut [i8])| {
            let range = &block_ranges[slice_idx];
            let poly_rings = inner_rows[poly_idx];
            let live_len = range.len() * block_i8_len;
            let (live_dst, pad_dst) = poly_dst.split_at_mut(live_len);
            for (block_offset, block_dst) in live_dst.chunks_exact_mut(block_i8_len).enumerate() {
                let block_idx = range.start + block_offset;
                let block_rows = &poly_rings[block_idx * n_a..(block_idx + 1) * n_a];
                if block_rows.iter().all(CyclotomicRing::is_zero) {
                    // A device may hand out a buffer that still holds earlier digits.
                    block_dst.fill(0);
                    continue;
                }
                for (row, row_dst) in block_rows
                    .iter()
                    .zip(block_dst.chunks_exact_mut(row_i8_len))
                {
                    let (subcolumns, remainder) = row.coefficients().as_chunks::<D_B>();
                    debug_assert!(remainder.is_empty());
                    for (coefficients, subcol_dst) in subcolumns
                        .iter()
                        .zip(row_dst.chunks_exact_mut(subcol_i8_len))
                    {
                        akita_algebra::balanced_decompose_coefficients_pow2_i8_into(
                            coefficients,
                            subcol_dst,
                            &decompose_params,
                        );
                    }
                }
            }
            pad_dst.fill(0);
        };
        #[cfg(feature = "parallel")]
        if work.len() > 1 {
            // Dedicated threads: the caller's Rayon workers may all be busy.
            let queue = Mutex::new(work.into_iter());
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..8usize.min(num_slices * inner_rows.len()))
                    .map(|_| {
                        let (queue, fill_item) = (&queue, &fill_item);
                        scope.spawn(move || loop {
                            let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                            let Some(item) = next else {
                                break;
                            };
                            fill_item(item);
                        })
                    })
                    .collect();
                let mut panic_payload = None;
                for handle in handles {
                    if let Err(payload) = handle.join() {
                        panic_payload.get_or_insert(payload);
                    }
                }
                if let Some(payload) = panic_payload {
                    std::panic::resume_unwind(payload);
                }
            });
            return;
        }
        for item in work {
            fill_item(item);
        }
    };

    let residues = match device.mat_vec(n_b, physical_width, &tasks, &mut fill) {
        Ok(residues) => residues,
        Err(error) => {
            tracing::warn!(%error, "device outer commitment mat-vec failed; using the host");
            return Ok(None);
        }
    };
    let row_len = Q128_NUM_PRIMES * D_B;
    if Some(residues.len()) != akita_error::checked::product([num_slices, n_b, row_len]) {
        return Err(AkitaError::Internal(
            "device outer commitment returned an unexpected residue count".into(),
        ));
    }
    residues
        .chunks_exact(row_len)
        .map(|chunk| lift_row_residues::<F, D_B>(chunk, params))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}
