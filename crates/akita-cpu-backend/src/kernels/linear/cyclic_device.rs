//! Extension seam for a compute device that multiplies the cyclic
//! setup-matrix transforms by short signed vectors.

use super::fused_quotients::fused_quotient_digit_bound;
use super::*;
use akita_error::checked;
use akita_params::CommitmentSliceGeometry;
use akita_types::ntt_cache::PreparedNttBaseView;
use std::any::Any;
use std::fmt::Debug;
use std::slice::from_raw_parts;
use std::sync::{Arc, OnceLock};

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Cyclic-domain CRT NTT transforms of the first `num_rows * width`
/// setup-matrix rings, row-major with row stride `width`. Each ring is
/// `num_primes` runs of `ring_d` Montgomery limbs. Run `k` is reduced modulo
/// `primes[k]` and ordered as the forward cyclic NTT whose first butterfly
/// stage multiplies by `fwd_twiddles[k]`, the powers
/// `omega^0, ..., omega^(ring_d / 2 - 1)` in Montgomery form.
///
/// Contract: `matrix_limbs` starts on an [`akita_types::PAGE_ALIGN_BYTES`]
/// boundary, and the `matrix_backing_bytes` bytes from that address are
/// initialized and stay allocated and unchanged until every value stored in
/// `matrix_device_cache` is dropped. The cache belongs to that allocation
/// alone. Akita builds each view from the [`akita_types::PageAlignedBuffer`]
/// holding the transforms, which keeps this contract.
pub struct CyclicMatrixView<'a> {
    pub ring_d: usize,
    pub num_primes: usize,
    pub num_rows: usize,
    pub width: usize,
    pub primes: &'a [i32],
    pub fwd_twiddles: &'a [&'a [i32]],
    pub matrix_limbs: &'a [i32],
    pub matrix_backing_bytes: usize,
    pub matrix_device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Every outer slice of one committed group's B input. `t_hat_flat` holds
/// `planes_per_claim` digit planes of `ring_d` digits per polynomial,
/// polynomial-major. Slice `s` covers blocks `slice_block_ranges[s]`, that is
/// planes `start * per_block .. end * per_block` of each polynomial, laid out
/// in `max_blocks * per_block` matrix columns per polynomial and zero-padded.
/// Valid digits lie in `[-digit_bound, digit_bound)`.
pub struct MultiSliceCyclicInput<'a> {
    pub t_hat_flat: &'a [i8],
    pub planes_per_claim: usize,
    pub per_block: usize,
    pub max_blocks: usize,
    pub slice_block_ranges: &'a [(usize, usize)],
    pub digit_bound: u64,
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// A device for the products of the [`CyclicMatrixView`] rows with short
/// signed ring vectors modulo `X^ring_d - 1`. A method returns `None` to
/// decline, and Akita computes the same rows on the CPU. Otherwise it returns
/// the product rings in the matrix limb layout, each limb the Montgomery
/// residue in `[0, primes[k])` of the exact integer product. Akita offers a
/// product only when the CRT moduli cover it and the right-hand coefficient
/// bound lies below every prime.
pub trait CyclicQuotientDevice: Debug + Send + Sync {
    /// The `num_rows` rings `matrix · z` for `width` rings of centered
    /// coefficients. Declines when a coefficient exceeds `max_allowed_abs` in
    /// absolute value.
    ///
    /// # Safety
    ///
    /// `matrix` keeps the [`CyclicMatrixView`] contract.
    unsafe fn centered_i32_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        z_flat: &[i32],
        max_allowed_abs: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>>;

    /// The rings `matrix · slice_s` for every slice of `input`, slice-major,
    /// `num_rows` per slice. Fails or declines when a digit is out of range.
    ///
    /// # Safety
    ///
    /// `matrix` keeps the [`CyclicMatrixView`] contract.
    unsafe fn multi_slice_i8_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        input: &MultiSliceCyclicInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>>;

    /// The `num_rows` rings `matrix · digits` for `width` rings of digits in
    /// `[-digit_bound, digit_bound)`. Fails or declines when a digit is out of
    /// range.
    ///
    /// # Safety
    ///
    /// `matrix` keeps the [`CyclicMatrixView`] contract.
    unsafe fn single_i8_ntt(
        &self,
        _matrix: &CyclicMatrixView<'_>,
        _digits: &[i8],
        _digit_bound: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        None
    }
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// The device Akita offers cyclic setup-matrix products to. Unset, every
/// product runs on the CPU.
pub static CYCLIC_QUOTIENT_DEVICE: OnceLock<Arc<dyn CyclicQuotientDevice>> = OnceLock::new();

/// `A · z mod (X^D - 1)` for the first `num_rows` setup rows of `slot` from
/// `device`, or `None` when it declines.
pub(crate) fn centered_i32_cyclic_rows_device<F: Field + CanonicalEncoding, const D: usize>(
    device: &dyn CyclicQuotientDevice,
    slot: &PreparedNttCache<D>,
    num_rows: usize,
    z: &[[i32; D]],
    z_max_abs: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let max_allowed_abs = u64::from(z_max_abs).max(1);
    device_cyclic_rows(slot, num_rows, z.len(), max_allowed_abs, num_rows, |view| {
        // SAFETY: `device_cyclic_rows` builds `view` from its page-aligned buffer.
        unsafe { device.centered_i32_cyclic(view, z.as_flattened(), max_allowed_abs) }
    })
}

/// Cyclic B rows of every slice of `geometry` over `t_hat_planes`, slice-major,
/// from `device` in one pass, or `None` when it declines.
pub(crate) fn multi_slice_i8_cyclic_rows_device<F: Field + CanonicalEncoding, const D: usize>(
    device: &dyn CyclicQuotientDevice,
    slot: &PreparedNttCache<D>,
    t_hat_planes: &[[i8; D]],
    geometry: &CommitmentSliceGeometry,
    num_rows: usize,
    log_basis: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let slice_count = geometry.slice_count().get();
    if slice_count < 2
        || geometry.blinding_cols() != 0
        || t_hat_planes.len() != geometry.logical_input_width()
    {
        return None;
    }
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let digit_bound = match fused_quotient_digit_bound(log_basis) {
        Ok(bound) => bound,
        Err(error) => return Some(Err(error)),
    };
    let slice_block_ranges: Vec<(usize, usize)> = geometry
        .block_ranges()
        .iter()
        .map(|range| (range.start, range.end))
        .collect();
    let input = MultiSliceCyclicInput {
        t_hat_flat: t_hat_planes.as_flattened(),
        planes_per_claim: checked::product([geometry.num_live_blocks(), per_block])?,
        per_block,
        max_blocks: geometry.max_blocks_per_slice(),
        slice_block_ranges: &slice_block_ranges,
        digit_bound,
    };
    let output_rings = checked::product([slice_count, num_rows])?;
    device_cyclic_rows(
        slot,
        num_rows,
        geometry.physical_input_width(),
        digit_bound,
        output_rings,
        |view| {
            // SAFETY: `device_cyclic_rows` builds `view` from its page-aligned buffer.
            unsafe { device.multi_slice_i8_cyclic(view, &input) }
        },
    )
}

/// `A · digits mod (X^D - 1)` for the first `num_rows` setup rows of `slot`
/// and the first `num_cols` digit rings from `device`, or `None` when it
/// declines. The caller validates `log_basis`.
pub(crate) fn single_i8_cyclic_rows_device<F: Field + CanonicalEncoding, const D: usize>(
    device: &dyn CyclicQuotientDevice,
    slot: &PreparedNttCache<D>,
    num_rows: usize,
    num_cols: usize,
    digits: &[[i8; D]],
    log_basis: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let digits = digits.get(..num_cols)?;
    let digit_bound = balanced_digit_abs_bound(log_basis);
    device_cyclic_rows(slot, num_rows, num_cols, digit_bound, num_rows, |view| {
        // SAFETY: `device_cyclic_rows` builds `view` from its page-aligned buffer.
        unsafe { device.single_i8_ntt(view, digits.as_flattened(), digit_bound) }
    })
}

/// Offer `run` the view of `slot`'s page-aligned cyclic transforms and decode
/// its `output_rings` rings. `None` when the transforms are not page-aligned,
/// the shape is empty or short, `rhs_abs_bound` reaches a prime, the CRT
/// moduli cannot hold a `width`-term sum with that bound, or `run` declines.
fn device_cyclic_rows<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    num_rows: usize,
    width: usize,
    rhs_abs_bound: u64,
    output_rings: usize,
    run: impl FnOnce(&CyclicMatrixView<'_>) -> Option<Result<Vec<i32>, AkitaError>>,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    macro_rules! offer {
        ($profile:ident, $base:ident) => {
            if const { crt_profile_selectable::<F>(CrtNttProfile::$profile) } {
                if let Some(base) = slot.$base() {
                    return device_cyclic_rows_with_base(
                        base,
                        num_rows,
                        width,
                        rhs_abs_bound,
                        output_rings,
                        run,
                    );
                }
            }
        };
    }
    offer!(Q32, q32_base);
    offer!(Q64, q64_base);
    offer!(Q128, q128_base);
    None
}

fn device_cyclic_rows_with_base<F: Field + CanonicalEncoding, const K: usize, const D: usize>(
    base: PreparedNttBaseView<'_, i32, K, D>,
    num_rows: usize,
    width: usize,
    rhs_abs_bound: u64,
    output_rings: usize,
    run: impl FnOnce(&CyclicMatrixView<'_>) -> Option<Result<Vec<i32>, AkitaError>>,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let buffer = base.cyclic_page_aligned()?;
    let rings = buffer.as_slice();
    let params = base.params();
    let matrix_rings = checked::product([num_rows, width]).filter(|&count| count != 0)?;
    if rings.len() < matrix_rings
        || params
            .primes
            .iter()
            .any(|prime| rhs_abs_bound >= u64::from(prime.p.unsigned_abs()))
        || safe_crt_chunk_width::<F, i32, K, D>(params, width, rhs_abs_bound)? < width
    {
        return None;
    }
    let primes: [i32; K] = from_fn(|k| params.primes[k].p);
    let fwd_twiddles: [&[i32]; K] = from_fn(|k| {
        let powers = params.twiddles[k].fwd_cyclic_powers();
        // SAFETY: `MontCoeff<i32>` is `repr(transparent)` over `i32`.
        unsafe { from_raw_parts(powers.as_ptr().cast::<i32>(), powers.len()) }
    });
    // SAFETY: `CyclotomicCrtNtt<i32, K, D>` is `repr(transparent)` over
    // `[[MontCoeff<i32>; D]; K]` and `MontCoeff<i32>` over `i32`, so the first
    // `matrix_rings` rings are `matrix_rings * K * D` contiguous `i32` limbs.
    let matrix_limbs =
        unsafe { from_raw_parts(rings.as_ptr().cast::<i32>(), matrix_rings * K * D) };
    let view = CyclicMatrixView {
        ring_d: D,
        num_primes: K,
        num_rows,
        width,
        primes: &primes,
        fwd_twiddles: &fwd_twiddles,
        matrix_limbs,
        matrix_backing_bytes: buffer.backing_bytes(),
        matrix_device_cache: Some(buffer.device_cache()),
    };
    Some(run(&view)?.and_then(|limbs| {
        if checked::product([output_rings, K, D]) != Some(limbs.len()) {
            return Err(AkitaError::Internal(format!(
                "cyclic device returned {} limbs for {output_rings} rings",
                limbs.len()
            )));
        }
        Ok(limbs
            .chunks_exact(K * D)
            .map(|ring| {
                let mut crt = CyclotomicCrtNtt::<i32, K, D>::zero();
                for (limb, residues) in crt.limbs.iter_mut().zip(ring.chunks_exact(D)) {
                    for (dst, &residue) in limb.iter_mut().zip(residues) {
                        *dst = MontCoeff::from_raw(residue);
                    }
                }
                crt.to_ring_cyclic(params)
            })
            .collect())
    }))
}
