use super::SubfieldParams;
use akita_error::{checked, AkitaError};

/// Pack a base-field digit evaluation table into the canonical tensor
/// extension ring-subfield representation.
///
/// The logical table is ordered with the packed head variables fastest:
/// `digits[tail * width + head]`. For each tail slot this constructs the
/// extension value whose first `width` canonical basis coordinates are those
/// head digits, then applies the same `psi` layout as
/// [`super::embed_ring_subfield_vector`]. For `width = K = [L:F]`, the physical
/// output length matches the logical input length.
///
/// # Errors
///
/// Returns an error if the width is invalid for the extension degree, if the
/// input is not whole head-slices, or if a packed coefficient would overflow
/// `i8`.
pub fn pack_tensor_base_lift_i8_digits<const D: usize>(
    digits: impl ExactSizeIterator<Item = i8>,
    extension_degree: usize,
    width: usize,
) -> Result<Vec<i8>, AkitaError> {
    let required_len = tensor_base_lift_packed_len::<D>(digits.len(), extension_degree, width)?;
    let mut out = Vec::new();
    out.try_reserve_exact(required_len).map_err(|err| {
        AkitaError::InvalidInput(format!("cannot allocate packed tensor digits: {err}"))
    })?;
    out.resize(required_len, 0);
    pack_tensor_digits::<D>(
        digits,
        extension_degree,
        width,
        &mut out,
        ScratchWiping::Clear,
    )?;
    Ok(out)
}

/// Checked output coefficient length for
/// [`pack_tensor_base_lift_i8_digits_secret_into`].
///
/// Validates `width`, `extension_degree`, `SubfieldParams::<D, K>`,
/// divisibility of `digit_count` by `width`, and checked multiplication of the
/// output ring count by `D` before allocating or mutating secret storage.
pub fn tensor_base_lift_packed_len<const D: usize>(
    digit_count: usize,
    extension_degree: usize,
    width: usize,
) -> Result<usize, AkitaError> {
    if width == 0 || width > extension_degree {
        return Err(AkitaError::InvalidInput(
            "tensor pack width must be in 1..=extension_degree".to_string(),
        ));
    }
    if extension_degree == 1 {
        return Ok(digit_count);
    }
    if !digit_count.is_multiple_of(width) {
        return Err(AkitaError::InvalidSize {
            expected: width,
            actual: digit_count,
        });
    }
    match extension_degree {
        2 => {
            SubfieldParams::<D, 2>::new()?;
        }
        4 => {
            SubfieldParams::<D, 4>::new()?;
        }
        8 => {
            SubfieldParams::<D, 8>::new()?;
        }
        _ => {
            return Err(AkitaError::InvalidInput(format!(
                "unsupported ring-subfield extension degree {extension_degree}"
            )));
        }
    }
    let slots_per_ring = D / extension_degree;
    let tail_len = digit_count / width;
    let ring_count = tail_len.div_ceil(slots_per_ring);
    checked::product([ring_count, D])
        .ok_or_else(|| AkitaError::InvalidInput("packed tensor output length overflow".to_string()))
}

/// Secret-handling counterpart of [`pack_tensor_base_lift_i8_digits`] that
/// writes into an exact-sized, caller-owned output slice (`out`) and keeps
/// ring scratch inside a volatile-wiping drop guard. Coordinates are consumed
/// directly into the scratch.
///
/// Accepting `&mut [i8]` guarantees the helper never reallocates or releases a
/// prior heap buffer when callers reuse a wiping owner. Callers should size
/// `out` with [`tensor_base_lift_packed_len`] and back it with a wiping owner
/// (such as `zeroize::Zeroizing<Vec<i8>>`). On any mid-loop error or unwind,
/// `out` is volatile-zeroed before returning.
pub fn pack_tensor_base_lift_i8_digits_secret_into<const D: usize>(
    digits: impl ExactSizeIterator<Item = i8>,
    extension_degree: usize,
    width: usize,
    out: &mut [i8],
) -> Result<(), AkitaError> {
    let required_len = tensor_base_lift_packed_len::<D>(digits.len(), extension_degree, width)?;
    if out.len() != required_len {
        return Err(AkitaError::InvalidSize {
            expected: required_len,
            actual: out.len(),
        });
    }

    let guard = OutputSliceGuard::new(out);
    pack_tensor_digits::<D>(
        digits,
        extension_degree,
        width,
        guard.out,
        ScratchWiping::Secret,
    )?;
    guard.commit();
    Ok(())
}

/// Pack validated geometry into an exact-sized output.
fn pack_tensor_digits<const D: usize>(
    mut digits: impl ExactSizeIterator<Item = i8>,
    extension_degree: usize,
    width: usize,
    out: &mut [i8],
    wiping: ScratchWiping,
) -> Result<(), AkitaError> {
    let tail_len = digits.len() / width;
    let mut next_digit = || {
        digits
            .next()
            .ok_or_else(|| AkitaError::Internal("tensor digit iterator ended early".into()))
    };
    if extension_degree == 1 {
        for slot in out {
            *slot = next_digit()?;
        }
        return Ok(());
    }

    let stride = D / (2 * extension_degree);
    let slots_per_ring = D / extension_degree;
    let overflow = || AkitaError::InvalidInput("packed tensor digit overflow".into());
    let mut scratch = RingScratch::<D> {
        coefficients: [0; D],
        wiping,
    };
    for (ring, tail_start) in out
        .chunks_exact_mut(D)
        .zip((0..tail_len).step_by(slots_per_ring))
    {
        let packed = &mut scratch.coefficients;
        packed.fill(0);
        for slot in 0..(tail_len - tail_start).min(slots_per_ring) {
            let high = slot >= stride;
            let shift = if high { slot - stride + D / 2 } else { slot };
            packed[shift] = packed[shift]
                .checked_add(i16::from(next_digit()?))
                .ok_or_else(overflow)?;
            for coordinate in 1..width {
                let digit = i16::from(next_digit()?);
                let offset = coordinate * stride;
                let positive = shift + offset;
                // The low slot's negative exponent wraps through X^D = -1.
                let reflected = if high {
                    shift - offset
                } else {
                    shift + D - offset
                };
                let reflected_digit = if high { digit } else { -digit };
                packed[positive] = packed[positive].checked_add(digit).ok_or_else(overflow)?;
                packed[reflected] = packed[reflected]
                    .checked_add(reflected_digit)
                    .ok_or_else(overflow)?;
            }
        }
        for (dst, &coeff) in ring.iter_mut().zip(packed.iter()) {
            *dst = i8::try_from(coeff).map_err(|_| overflow())?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ScratchWiping {
    Clear,
    Secret,
}

struct RingScratch<const D: usize> {
    coefficients: [i16; D],
    wiping: ScratchWiping,
}

impl<const D: usize> Drop for RingScratch<D> {
    fn drop(&mut self) {
        if matches!(self.wiping, ScratchWiping::Secret) {
            volatile_wipe(&mut self.coefficients);
        }
    }
}

fn volatile_wipe<T: Copy + Default>(slice: &mut [T]) {
    for slot in slice {
        // SAFETY: `slot` points to a valid, aligned element.
        unsafe {
            core::ptr::write_volatile(slot, T::default());
        }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Guard that volatile-zeros a caller-owned output slice if packing exits via
/// an error or unwind before [`Self::commit`].
struct OutputSliceGuard<'a> {
    out: &'a mut [i8],
    committed: bool,
}

impl<'a> OutputSliceGuard<'a> {
    #[inline]
    fn new(out: &'a mut [i8]) -> Self {
        Self {
            out,
            committed: false,
        }
    }

    #[inline]
    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for OutputSliceGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            volatile_wipe(self.out);
        }
    }
}
