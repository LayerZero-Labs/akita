//! Encoding and streaming construction of packed signed digits.

#[cfg(test)]
use std::sync::Arc;

use crate::opaque::opening_data::OpeningData;
use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use zeroize::Zeroize;

use super::{
    encoded_byte_len, scalar, signed_digit_bounds,
    storage::{PackedStorage, VECTOR_LOAD_PADDING},
    validate_bit_width, validate_bounds, PackedSignedDigits, SignedDigitBounds, DIGITS_PER_BLOCK,
};

/// Avoid Rayon scheduling for the small recursive tails where serial packing
/// is cheaper. Large ring-switch outputs cross this threshold by orders of
/// magnitude and encode independent 64-digit blocks in parallel.
#[cfg(feature = "parallel")]
const PARALLEL_ENCODE_THRESHOLD: usize = 1 << 16;

#[cfg(test)]
impl From<Arc<[i8]>> for PackedSignedDigits {
    fn from(digits: Arc<[i8]>) -> Self {
        Self::from_clear_slice(&digits)
    }
}

impl PackedSignedDigits {
    /// Pack signed `i8` digits using the minimum two's-complement bit width.
    pub fn from_i8_digits_auto(digits: Vec<i8>) -> Self {
        Self::from_clear_slice(&digits)
    }

    /// Only clear inputs may select a width from observed extrema.
    pub(crate) fn from_clear_slice(digits: &[i8]) -> Self {
        let bounds = signed_digit_bounds(digits.iter().copied());
        let bit_width = minimum_signed_bit_width(bounds);
        let len = digits.len();
        let encoded_len = encoded_byte_len(len, bit_width);
        // A slice has at most isize::MAX elements. Payload bytes are at
        // most len, so adding the fixed padding cannot overflow usize.
        let mut storage = PackedStorage::allocate_zeroed(encoded_len + VECTOR_LOAD_PADDING, false);
        encode_digits(digits, bit_width, &mut storage.make_mut()[..encoded_len]);
        Self {
            storage,
            encoded_len,
            len,
            bit_width,
            bounds,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_i8_digits(digits: Vec<i8>, bit_width: u8) -> Result<Self, AkitaError> {
        Self::from_i8_digits_with_secrecy(&digits, bit_width, false)
    }

    pub(crate) fn from_i8_digits_with_secrecy(
        digits: &[i8],
        bit_width: u8,
        secret: bool,
    ) -> Result<Self, AkitaError> {
        let mut writer =
            PackedSignedDigitWriter::new_with_secrecy(digits.len(), bit_width, secret)?;
        writer.write_at(0, digits)?;
        writer.finish()
    }
}

/// Builder for a packed digit stream emitted in physical order.
///
/// Writes must be monotonic. Gaps are zeroes, which the zeroed storage already
/// holds, so alignment padding costs nothing. Whole 64-digit blocks encode
/// directly into storage; only the block split by the current position waits
/// in `pending` until a later write or [`Self::finish`] completes it.
pub(crate) struct PackedSignedDigitWriter {
    storage: PackedStorage,
    encoded_len: usize,
    len: usize,
    bit_width: u8,
    position: usize,
    /// Digits of the block containing `position`; those at or past `position`
    /// are zero.
    pending: [i8; DIGITS_PER_BLOCK],
    bounds: SignedDigitBounds,
}

impl Drop for PackedSignedDigitWriter {
    fn drop(&mut self) {
        if self.storage.is_secret() {
            self.pending.zeroize();
            self.bounds.negative_abs_max.zeroize();
            self.bounds.positive_max.zeroize();
        }
    }
}

/// Conservative byte-allocation cap, leaving room for local SIMD padding.
const MAX_STORAGE_LEN: usize = isize::MAX as usize - VECTOR_LOAD_PADDING;

#[cfg(test)]
std::thread_local! {
    static SCRATCH_WIPES: std::cell::RefCell<Option<Vec<(usize, bool)>>> =
        const { std::cell::RefCell::new(None) };
}

impl PackedSignedDigitWriter {
    #[cfg(test)]
    pub(crate) fn new(len: usize, bit_width: u8) -> Result<Self, AkitaError> {
        Self::new_with_secrecy(len, bit_width, false)
    }

    pub(crate) fn new_with_secrecy(
        len: usize,
        bit_width: u8,
        secret: bool,
    ) -> Result<Self, AkitaError> {
        validate_bit_width(bit_width)?;
        let encoded_len = encoded_byte_len(len, bit_width);
        // Byte allocations are capped at isize::MAX; reject larger layouts
        // before the allocator can panic.
        let storage_len = checked::sum([encoded_len, VECTOR_LOAD_PADDING])
            .filter(|&storage_len| storage_len <= MAX_STORAGE_LEN)
            .ok_or_else(|| {
                AkitaError::InvalidInput("packed signed-digit storage length overflow".into())
            })?;
        Ok(Self {
            storage: PackedStorage::allocate_zeroed(storage_len, secret),
            encoded_len,
            len,
            bit_width,
            position: 0,
            pending: [0; DIGITS_PER_BLOCK],
            bounds: SignedDigitBounds::ZERO,
        })
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    #[cfg(test)]
    pub(crate) fn record_scratch_wipes() {
        SCRATCH_WIPES.set(Some(Vec::new()));
    }

    #[cfg(test)]
    pub(crate) fn take_scratch_wipes() -> Vec<(usize, bool)> {
        SCRATCH_WIPES.take().expect("scratch recording is disabled")
    }

    /// Keep temporary digits under the destination's policy through the write,
    /// including when the writer rejects the range.
    pub(crate) fn write_with_scratch(
        &mut self,
        start: usize,
        len: usize,
        fill: impl FnOnce(&mut [i8], bool),
    ) -> Result<(), AkitaError> {
        let secret = self.storage.is_secret();
        let mut digits = OpeningData::new(vec![0i8; len], secret, |digits| {
            #[cfg(test)]
            let nonzero = digits.iter().any(|&digit| digit != 0);
            digits.as_mut_slice().zeroize();
            #[cfg(test)]
            {
                assert!(digits.iter().all(|&digit| digit == 0));
                SCRATCH_WIPES.with_borrow_mut(|recording| {
                    if let Some(wipes) = recording {
                        wipes.push((digits.len(), nonzero));
                    }
                });
            }
        });
        fill(&mut digits, secret);
        self.write_at(start, &digits)
    }

    pub(crate) fn write_at(&mut self, start: usize, mut digits: &[i8]) -> Result<(), AkitaError> {
        if start < self.position {
            return Err(AkitaError::InvalidInput(
                "packed signed-digit writes must be in physical order".into(),
            ));
        }
        let end = start.checked_add(digits.len()).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit write length overflow".into())
        })?;
        if end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: end,
            });
        }
        // Skip the gap, completing the split block first if the write starts
        // past it. Compare block indices: the end of the final partial block
        // need not be representable.
        let split = self.position % DIGITS_PER_BLOCK;
        if split != 0 && start / DIGITS_PER_BLOCK > self.position / DIGITS_PER_BLOCK {
            self.flush_pending(self.position - split)?;
        }
        self.position = start;

        let offset = self.position % DIGITS_PER_BLOCK;
        if offset != 0 {
            let take = (DIGITS_PER_BLOCK - offset).min(digits.len());
            self.pending[offset..offset + take].copy_from_slice(&digits[..take]);
            self.position += take;
            digits = &digits[take..];
            if self.position.is_multiple_of(DIGITS_PER_BLOCK) {
                self.flush_pending(self.position - DIGITS_PER_BLOCK)?;
            }
        }
        let whole = digits.len() - digits.len() % DIGITS_PER_BLOCK;
        if whole != 0 {
            let encoded_start = encoded_byte_len(self.position, self.bit_width);
            let encoded_end = encoded_start + encoded_byte_len(whole, self.bit_width);
            let storage = self.storage.get_mut().ok_or_else(|| {
                AkitaError::Internal("packed write storage is not uniquely owned".into())
            })?;
            let bounds = encode_digits(
                &digits[..whole],
                self.bit_width,
                storage.get_mut(encoded_start..encoded_end).ok_or_else(|| {
                    AkitaError::Internal(
                        "streaming digit encoder whole-block range is outside its storage".into(),
                    )
                })?,
            );
            self.bounds.include_bounds(bounds);
            self.position += whole;
            digits = &digits[whole..];
        }
        self.pending[..digits.len()].copy_from_slice(digits);
        self.position += digits.len();
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<PackedSignedDigits, AkitaError> {
        let split = self.position % DIGITS_PER_BLOCK;
        if split != 0 {
            self.flush_pending(self.position - split)?;
        }
        // Validate the actual digits before discarding their extrema. Secret
        // consumers may only use the range implied by the public width.
        if self.storage.is_secret() {
            if !self
                .bounds
                .fits_balanced_log_basis(u32::from(self.bit_width))
            {
                return Err(AkitaError::InvalidInput(format!(
                    "secret digits do not fit signed {}-bit storage",
                    self.bit_width
                )));
            }
            let half = 1u8 << (self.bit_width - 1);
            self.bounds = SignedDigitBounds {
                negative_abs_max: half,
                positive_max: half - 1,
            };
        } else {
            validate_bounds(self.bounds, self.bit_width)?;
        }
        let storage = std::mem::replace(&mut self.storage, PackedStorage::Empty);
        if storage.is_secret() {
            self.pending.zeroize();
        }
        Ok(PackedSignedDigits {
            storage,
            encoded_len: self.encoded_len,
            len: self.len,
            bit_width: self.bit_width,
            bounds: self.bounds,
        })
    }

    /// Encode the pending block starting at digit `block_start` and clear it.
    fn flush_pending(&mut self, block_start: usize) -> Result<(), AkitaError> {
        let block_len = (self.len - block_start).min(DIGITS_PER_BLOCK);
        let encoded_start = encoded_byte_len(block_start, self.bit_width);
        let encoded_end = encoded_start + encoded_byte_len(block_len, self.bit_width);
        let secret = self.storage.is_secret();
        let storage = self.storage.get_mut().ok_or_else(|| {
            AkitaError::Internal("packed flush storage is not uniquely owned".into())
        })?;
        let bounds = encode_digits(
            &self.pending[..block_len],
            self.bit_width,
            storage.get_mut(encoded_start..encoded_end).ok_or_else(|| {
                AkitaError::Internal(
                    "streaming digit encoder pending-block range is outside its storage".into(),
                )
            })?,
        );
        self.bounds.include_bounds(bounds);
        if secret {
            self.pending.zeroize();
        } else {
            self.pending = [0; DIGITS_PER_BLOCK];
        }
        Ok(())
    }
}

impl akita_types::WitnessCoefficientSink for PackedSignedDigitWriter {
    fn write_coefficients(&mut self, start: usize, coefficients: &[i8]) -> Result<(), AkitaError> {
        self.write_at(start, coefficients)
    }
}

fn minimum_signed_bit_width(bounds: SignedDigitBounds) -> u8 {
    // SignedDigitBounds is built only from i8 extrema. Eight bits therefore
    // cover the remaining case after testing the seven narrower widths.
    for bit_width in 1..8 {
        let half = 1u16 << (bit_width - 1);
        if u16::from(bounds.negative_abs_max) <= half && u16::from(bounds.positive_max) < half {
            return bit_width;
        }
    }
    8
}

/// Encode `digits` from a block boundary and return their bounds.
fn encode_digits(digits: &[i8], bit_width: u8, output: &mut [u8]) -> SignedDigitBounds {
    debug_assert_eq!(output.len(), encoded_byte_len(digits.len(), bit_width));
    let block_bytes = usize::from(bit_width) * 8;
    let encode = |output: &mut [u8], digits: &[i8]| {
        output
            .chunks_mut(block_bytes)
            .zip(digits.chunks(DIGITS_PER_BLOCK))
            .for_each(|(encoded, source)| scalar::encode_block(source, bit_width, encoded));
        signed_digit_bounds(digits.iter().copied())
    };

    #[cfg(feature = "parallel")]
    if digits.len() >= PARALLEL_ENCODE_THRESHOLD {
        const TASK_BLOCKS: usize = 64;
        return output
            .par_chunks_mut(block_bytes * TASK_BLOCKS)
            .zip(digits.par_chunks(DIGITS_PER_BLOCK * TASK_BLOCKS))
            .map(|(output, digits)| encode(output, digits))
            .reduce(
                || SignedDigitBounds::ZERO,
                |mut bounds, task| {
                    bounds.include_bounds(task);
                    bounds
                },
            );
    }

    encode(output, digits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_stays_in_the_final_partial_block_at_the_index_boundary() {
        // A length this large cannot be allocated on a 64-bit host, so build the
        // writer state directly: a split final block whose end is not a `usize`.
        let mut pending = [0; DIGITS_PER_BLOCK];
        pending[(usize::MAX - 3) % DIGITS_PER_BLOCK] = -1;
        let mut writer = PackedSignedDigitWriter {
            storage: PackedStorage::allocate_zeroed(VECTOR_LOAD_PADDING, false),
            encoded_len: 0,
            len: usize::MAX,
            bit_width: 2,
            position: usize::MAX - 2,
            pending,
            bounds: SignedDigitBounds::ZERO,
        };
        writer.write_at(usize::MAX - 1, &[1]).unwrap();
        assert_eq!(writer.position(), usize::MAX);
        assert_eq!(writer.pending[DIGITS_PER_BLOCK - 4..], [-1, 0, 1, 0]);
    }
}
