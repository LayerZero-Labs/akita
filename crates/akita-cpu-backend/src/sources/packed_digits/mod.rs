//! Exact packed storage for bounded signed prover digits.

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod scalar;
mod storage;
mod writer;
#[cfg(target_arch = "x86_64")]
mod x86_64;

pub(crate) use writer::PackedSignedDigitWriter;

use std::{iter::FusedIterator, ops::Range};

use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use zeroize::Zeroize;

use storage::{PackedStorage, VECTOR_LOAD_PADDING};

const DIGITS_PER_BLOCK: usize = 64;

/// Exact signed extrema observed while packing a digit buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SignedDigitBounds {
    negative_abs_max: u8,
    positive_max: u8,
}

impl SignedDigitBounds {
    const ZERO: Self = Self {
        negative_abs_max: 0,
        positive_max: 0,
    };

    pub(crate) fn negative_abs_max(self) -> u8 {
        self.negative_abs_max
    }

    pub(crate) fn positive_max(self) -> u8 {
        self.positive_max
    }

    /// Whether every observed digit lies in the balanced base-`2^log_basis`
    /// interval `[-2^(log_basis - 1), 2^(log_basis - 1) - 1]`.
    pub(crate) fn fits_balanced_log_basis(self, log_basis: u32) -> bool {
        let Some(abs_bound) = akita_params::balanced_signed_digit_abs_bound(log_basis) else {
            return false;
        };
        u64::from(self.negative_abs_max) <= abs_bound && u64::from(self.positive_max) < abs_bound
    }

    fn include_bounds(&mut self, bounds: Self) {
        self.negative_abs_max = self.negative_abs_max.max(bounds.negative_abs_max);
        self.positive_max = self.positive_max.max(bounds.positive_max);
    }
}

/// Immutable exact-width two's-complement packed signed digits.
///
/// Every group of 64 digits starts on a byte boundary because a block occupies
/// exactly `8 * bit_width` bytes. The zero suffix belongs to storage safety,
/// not to the encoded payload: architecture decoders may issue bounded word
/// vector loads that extend past the final payload byte.
#[derive(Clone, Eq, PartialEq)]
pub struct PackedSignedDigits {
    storage: PackedStorage,
    encoded_len: usize,
    len: usize,
    bit_width: u8,
    bounds: SignedDigitBounds,
}

impl core::fmt::Debug for PackedSignedDigits {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut debug = f.debug_struct("PackedSignedDigits");
        debug
            .field("encoded_len", &self.encoded_len)
            .field("len", &self.len)
            .field("bit_width", &self.bit_width)
            .field("secret", &self.is_secret());
        if self.is_secret() {
            debug.finish_non_exhaustive()
        } else {
            debug
                .field("storage", &self.storage)
                .field("bounds", &self.bounds)
                .finish()
        }
    }
}

impl Default for PackedSignedDigits {
    fn default() -> Self {
        Self {
            storage: PackedStorage::allocate_zeroed(VECTOR_LOAD_PADDING, false),
            encoded_len: 0,
            len: 0,
            bit_width: 1,
            bounds: SignedDigitBounds::ZERO,
        }
    }
}

impl PackedSignedDigits {
    /// Whether this buffer carries secret hiding digits and wipes on final drop.
    pub(crate) fn is_secret(&self) -> bool {
        self.storage.is_secret()
    }

    /// Adopt an owned encoded payload and append local vector-load padding.
    pub(crate) fn import_encoded(
        len: usize,
        bit_width: u8,
        bytes: Vec<u8>,
    ) -> Result<Self, AkitaError> {
        validate_bit_width(bit_width)?;
        let encoded_len = encoded_byte_len(len, bit_width);
        if bytes.len() != encoded_len {
            return Err(AkitaError::InvalidInput(
                "imported packed digit length mismatch".into(),
            ));
        }
        let tail_bits = checked::product([len, bit_width as usize]).ok_or_else(|| {
            AkitaError::InvalidInput("imported packed digit length overflow".into())
        })? % 8;
        if tail_bits != 0
            && bytes
                .last()
                .is_some_and(|last| last & !((1 << tail_bits) - 1) != 0)
        {
            return Err(AkitaError::InvalidInput(
                "imported packed digits have nonzero tail bits".into(),
            ));
        }
        let mut packed = Self {
            storage: PackedStorage::adopt_encoded(bytes)?,
            encoded_len,
            len,
            bit_width,
            bounds: SignedDigitBounds::ZERO,
        };
        packed.bounds = packed.view().scan_bounds();
        Ok(packed)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn bit_width(&self) -> u8 {
        self.bit_width
    }

    pub(crate) fn bounds(&self) -> SignedDigitBounds {
        self.bounds
    }

    pub(crate) fn encoded_bytes(&self) -> &[u8] {
        &self.storage.as_slice()[..self.encoded_len]
    }

    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = i8> + '_ {
        self.view().iter()
    }

    pub(crate) fn view(&self) -> PackedSignedDigitView<'_> {
        PackedSignedDigitView {
            storage: self.storage.as_slice(),
            stored_len: self.len,
            bit_width: self.bit_width,
            bounds: self.bounds,
            vector_safe: true,
            secret: self.storage.is_secret(),
            start: 0,
            len: self.len,
        }
    }

    pub(crate) fn zero_padded(&self, len: usize) -> Result<PackedSignedDigitView<'_>, AkitaError> {
        if len < self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: len,
            });
        }
        Ok(PackedSignedDigitView {
            storage: self.storage.as_slice(),
            stored_len: self.len,
            bit_width: self.bit_width,
            bounds: self.bounds,
            vector_safe: true,
            secret: self.storage.is_secret(),
            start: 0,
            len,
        })
    }

    #[cfg(test)]
    pub(crate) fn decode(&self) -> Vec<i8> {
        let mut decoded = vec![0i8; self.len];
        self.decode_into(&mut decoded)
            .expect("fresh output has the exact packed digit length");
        decoded
    }

    #[cfg(test)]
    pub(crate) fn decode_into(&self, output: &mut [i8]) -> Result<(), AkitaError> {
        if output.len() != self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: output.len(),
            });
        }
        decode_prefix(self, output);
        Ok(())
    }
}

/// A logical zero-padded view without a second allocation of the witness.
#[derive(Clone, Copy)]
pub(crate) struct PackedSignedDigitView<'a> {
    storage: &'a [u8],
    stored_len: usize,
    bit_width: u8,
    bounds: SignedDigitBounds,
    vector_safe: bool,
    secret: bool,
    start: usize,
    len: usize,
}

impl core::fmt::Debug for PackedSignedDigitView<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.secret {
            f.debug_struct("PackedSignedDigitView")
                .field("stored_len", &self.stored_len)
                .field("bit_width", &self.bit_width)
                .field("start", &self.start)
                .field("len", &self.len)
                .field("secret", &true)
                .finish_non_exhaustive()
        } else {
            f.debug_struct("PackedSignedDigitView")
                .field("storage", &self.storage)
                .field("stored_len", &self.stored_len)
                .field("bit_width", &self.bit_width)
                .field("bounds", &self.bounds)
                .field("vector_safe", &self.vector_safe)
                .field("secret", &false)
                .field("start", &self.start)
                .field("len", &self.len)
                .finish()
        }
    }
}

impl<'a> PackedSignedDigitView<'a> {
    /// Scan a validated view in independent blocks, without per-digit iterator overhead.
    pub(crate) fn scan_bounds(self) -> SignedDigitBounds {
        const CHUNK: usize = 1 << 16;
        let scan = |chunk: usize| {
            let start = chunk * CHUNK;
            let end = start + (self.len - start).min(CHUNK);
            if self.bit_width == 8 && self.start + end <= self.stored_len {
                return signed_digit_bounds(
                    self.storage[self.start + start..self.start + end]
                        .iter()
                        .map(|&byte| byte as i8),
                );
            }
            let mut bounds = SignedDigitBounds::ZERO;
            let mut decoded = [0i8; 4096];
            for offset in (start..end).step_by(decoded.len()) {
                let count = (end - offset).min(decoded.len());
                self.decode_validated_range(offset, &mut decoded[..count]);
                bounds.include_bounds(signed_digit_bounds(decoded[..count].iter().copied()));
            }
            bounds
        };
        let chunks = self.len.div_ceil(CHUNK);
        let combine = |mut bounds: SignedDigitBounds, chunk| {
            bounds.include_bounds(chunk);
            bounds
        };
        #[cfg(feature = "parallel")]
        if self.len >= CHUNK {
            return (0..chunks)
                .into_par_iter()
                .map(scan)
                .reduce(|| SignedDigitBounds::ZERO, combine);
        }
        (0..chunks).map(scan).fold(SignedDigitBounds::ZERO, combine)
    }

    #[inline]
    fn decode_stored(self, index: usize) -> i8 {
        if self.vector_safe {
            scalar::decode_at(self.storage, index, self.bit_width)
        } else {
            scalar::decode_at_zero_padded(self.storage, index, self.bit_width)
        }
    }

    #[cfg(test)]
    pub(crate) fn from_encoded(
        storage: &'a [u8],
        live_len: usize,
        stored_len: usize,
        physical_len: usize,
        bit_width: u8,
        negative_abs_max: u8,
        positive_max: u8,
    ) -> Result<Self, AkitaError> {
        validate_bit_width(bit_width)?;
        if live_len == 0 || live_len > stored_len || stored_len > physical_len {
            return Err(AkitaError::InvalidInput(
                "packed signed-digit view has inconsistent extents".into(),
            ));
        }
        let stored_bits =
            checked::product([stored_len, usize::from(bit_width)]).ok_or_else(|| {
                AkitaError::InvalidInput("packed signed-digit stored length overflow".into())
            })?;
        let expected_bytes = checked::div_ceil(stored_bits, 8).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit byte length overflow".into())
        })?;
        if storage.len() != expected_bytes {
            return Err(AkitaError::InvalidSize {
                expected: expected_bytes,
                actual: storage.len(),
            });
        }
        let used_final_bits = stored_bits % 8;
        if used_final_bits != 0 {
            let unused_mask = !((1u8 << used_final_bits) - 1);
            if storage.last().is_some_and(|byte| byte & unused_mask != 0) {
                return Err(AkitaError::InvalidInput(
                    "packed signed-digit payload has non-canonical trailing bits".into(),
                ));
            }
        }
        let bounds = SignedDigitBounds {
            negative_abs_max,
            positive_max,
        };
        validate_bounds(bounds, bit_width)?;
        let mut decoded_bounds = SignedDigitBounds {
            negative_abs_max: 0,
            positive_max: 0,
        };
        for index in 0..stored_len {
            let digit = scalar::decode_at_zero_padded(storage, index, bit_width);
            if digit < 0 {
                decoded_bounds.negative_abs_max =
                    decoded_bounds.negative_abs_max.max(digit.unsigned_abs());
            } else {
                decoded_bounds.positive_max = decoded_bounds.positive_max.max(digit as u8);
            }
        }
        if decoded_bounds != bounds {
            return Err(AkitaError::InvalidInput(format!(
                "packed signed-digit bounds [-{}, {}] disagree with decoded stored bounds [-{}, {}]",
                bounds.negative_abs_max,
                bounds.positive_max,
                decoded_bounds.negative_abs_max,
                decoded_bounds.positive_max,
            )));
        }
        Ok(Self {
            storage,
            stored_len,
            bit_width,
            bounds,
            vector_safe: false,
            secret: false,
            start: 0,
            len: physical_len,
        })
    }

    pub(crate) fn len(self) -> usize {
        self.len
    }

    pub(crate) const fn bit_width(self) -> u8 {
        self.bit_width
    }

    pub(crate) const fn is_secret(self) -> bool {
        self.secret
    }

    #[cfg(test)]
    pub(crate) fn block_count(self) -> usize {
        self.len.div_ceil(DIGITS_PER_BLOCK)
    }

    #[cfg(test)]
    pub(crate) fn uses_vector_safe_storage(self) -> bool {
        self.vector_safe
    }

    pub(crate) fn bounds(self) -> SignedDigitBounds {
        self.bounds
    }

    pub(crate) fn get(self, index: usize) -> Option<i8> {
        if index >= self.len {
            return None;
        }
        let source_index = self.start + index;
        Some(if source_index < self.stored_len {
            self.decode_stored(source_index)
        } else {
            0
        })
    }

    #[inline(always)]
    pub(crate) fn at(self, index: usize) -> i8 {
        self.get(index).expect("packed digit index is in bounds")
    }

    pub(crate) fn slice(self, range: Range<usize>) -> Result<Self, AkitaError> {
        if range.start > range.end || range.end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: range.end,
            });
        }
        Ok(Self {
            storage: self.storage,
            stored_len: self.stored_len,
            bit_width: self.bit_width,
            bounds: self.bounds,
            vector_safe: self.vector_safe,
            secret: self.secret,
            start: self.start + range.start,
            len: range.len(),
        })
    }

    pub(crate) fn iter(self) -> PackedSignedDigitIter<'a> {
        PackedSignedDigitIter {
            view: self,
            position: 0,
            decoded_start: 0,
            decoded_len: 0,
            decoded: [0; DIGITS_PER_BLOCK],
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_array<const N: usize>(self, start: usize) -> Result<[i8; N], AkitaError> {
        let mut output = [0i8; N];
        self.decode_range(start, &mut output)?;
        Ok(output)
    }

    pub(crate) fn decode_range(self, start: usize, output: &mut [i8]) -> Result<usize, AkitaError> {
        let end = start.checked_add(output.len()).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit decode range overflow".into())
        })?;
        if end > self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.len,
                actual: end,
            });
        }

        Ok(self.decode_validated_range(start, output))
    }

    // Callers own a range within the validated view; no fallible work remains.
    fn decode_validated_range(self, start: usize, output: &mut [i8]) -> usize {
        output.fill(0);
        let source_start = self.start + start;
        let source_end = source_start + output.len();
        let live_end = self.stored_len.min(source_end);
        if source_start >= live_end {
            return 0;
        }
        let live = live_end - source_start;
        let scalar_prefix =
            (DIGITS_PER_BLOCK - source_start % DIGITS_PER_BLOCK).min(live) % DIGITS_PER_BLOCK;
        for (offset, slot) in output.iter_mut().take(scalar_prefix).enumerate() {
            *slot = self.decode_stored(source_start + offset);
        }
        let block_start = source_start + scalar_prefix;
        let full_blocks = (live - scalar_prefix) / DIGITS_PER_BLOCK;
        for (offset, block) in output[scalar_prefix..]
            .as_chunks_mut::<DIGITS_PER_BLOCK>()
            .0
            .iter_mut()
            .take(full_blocks)
            .enumerate()
        {
            decode_full_block_view(
                self.storage,
                self.bit_width,
                self.vector_safe,
                self.secret,
                block_start / DIGITS_PER_BLOCK + offset,
                block,
            );
        }
        let decoded = scalar_prefix + full_blocks * DIGITS_PER_BLOCK;
        for (offset, slot) in output
            .iter_mut()
            .skip(decoded)
            .take(live - decoded)
            .enumerate()
        {
            *slot = self.decode_stored(source_start + decoded + offset);
        }
        live
    }

    #[cfg(test)]
    pub(crate) fn decode_block(
        self,
        block_index: usize,
        output: &mut [i8; DIGITS_PER_BLOCK],
    ) -> Result<usize, AkitaError> {
        let start = checked::product([block_index, DIGITS_PER_BLOCK]).ok_or_else(|| {
            AkitaError::InvalidInput("packed signed-digit block offset overflow".into())
        })?;
        if start >= self.len {
            return Err(AkitaError::InvalidSize {
                expected: self.block_count(),
                actual: block_index,
            });
        }

        self.decode_range(start, output)
    }
}

pub(crate) struct PackedSignedDigitIter<'a> {
    view: PackedSignedDigitView<'a>,
    position: usize,
    decoded_start: usize,
    decoded_len: usize,
    decoded: [i8; DIGITS_PER_BLOCK],
}

impl Drop for PackedSignedDigitIter<'_> {
    fn drop(&mut self) {
        if self.view.is_secret() {
            self.decoded.zeroize();
        }
    }
}

impl Iterator for PackedSignedDigitIter<'_> {
    type Item = i8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.view.len() {
            return None;
        }
        if self.position < self.decoded_start
            || self.position >= self.decoded_start + self.decoded_len
        {
            self.refill();
        }
        let value = self.decoded[self.position - self.decoded_start];
        self.position += 1;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.view.len() - self.position;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for PackedSignedDigitIter<'_> {}
impl FusedIterator for PackedSignedDigitIter<'_> {}

impl PackedSignedDigitIter<'_> {
    #[inline(always)]
    fn refill(&mut self) {
        self.decoded_start = self.position;
        let source_position = self.view.start + self.position;
        let until_aligned =
            (DIGITS_PER_BLOCK - source_position % DIGITS_PER_BLOCK) % DIGITS_PER_BLOCK;
        let batch_len = if until_aligned == 0 {
            DIGITS_PER_BLOCK
        } else {
            until_aligned
        };
        self.decoded_len = (self.view.len() - self.position).min(batch_len);
        // position < view.len() comes from next(), and decoded_len is bounded
        // by the remaining view length, so this range is valid by construction.
        self.view
            .decode_validated_range(self.decoded_start, &mut self.decoded[..self.decoded_len]);
    }
}

#[cfg(test)]
fn decode_prefix(digits: &PackedSignedDigits, output: &mut [i8]) {
    let full_blocks = output.len() / DIGITS_PER_BLOCK;
    for (block_index, block) in output
        .chunks_exact_mut(DIGITS_PER_BLOCK)
        .take(full_blocks)
        .enumerate()
    {
        let block: &mut [i8; DIGITS_PER_BLOCK] = block.try_into().expect("exact chunk length");
        decode_full_block(digits, block_index, block);
    }
    for (index, slot) in output
        .iter_mut()
        .enumerate()
        .skip(full_blocks * DIGITS_PER_BLOCK)
    {
        *slot = scalar::decode_at(&digits.storage, index, digits.bit_width);
    }
}

#[inline]
#[cfg(test)]
fn decode_full_block(
    digits: &PackedSignedDigits,
    block_index: usize,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    decode_full_block_view(
        &digits.storage,
        digits.bit_width,
        true,
        digits.storage.is_secret(),
        block_index,
        output,
    );
}

#[inline]
fn decode_full_block_view(
    storage: &[u8],
    bit_width: u8,
    vector_safe: bool,
    secret: bool,
    block_index: usize,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    let byte_offset = block_index * usize::from(bit_width) * 8;
    let encoded = &storage[byte_offset..];
    if !vector_safe {
        scalar::decode_full_block_zero_padded(encoded, bit_width, output);
        return;
    }
    debug_assert!(encoded.len() >= usize::from(bit_width) * 8 + VECTOR_LOAD_PADDING);
    if secret {
        // Write secret digits directly into the caller's guarded output buffer
        // without staging through plain SIMD scratch arrays (e.g. x86 BMI2/AVX2
        // `[u64; 4]`).
        scalar::decode_full_block(encoded, bit_width, output);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if x86_64::try_decode_full_block(encoded, bit_width, output) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is part of the baseline AArch64 architecture.
        unsafe { aarch64::decode_full_block(encoded, bit_width, output) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    scalar::decode_full_block(encoded, bit_width, output);

    #[cfg(target_arch = "x86_64")]
    scalar::decode_full_block(encoded, bit_width, output);
}

fn encoded_byte_len(len: usize, bit_width: u8) -> usize {
    // Precondition: bit_width is already validated to 1..=8. Divide first
    // to avoid overflowing the bit count. Each full eight-digit group uses
    // at most eight bytes, and the tail uses at most one byte per digit,
    // so the result is at most len and neither product nor sum can overflow.
    len / 8 * usize::from(bit_width) + (len % 8 * usize::from(bit_width)).div_ceil(8)
}

fn validate_bit_width(bit_width: u8) -> Result<(), AkitaError> {
    if !(1..=8).contains(&bit_width) {
        return Err(AkitaError::InvalidInput(format!(
            "packed signed-digit width must be in 1..=8, got {bit_width}"
        )));
    }
    Ok(())
}

fn validate_bounds(bounds: SignedDigitBounds, bit_width: u8) -> Result<(), AkitaError> {
    let half = 1i16 << (bit_width - 1);
    if i16::from(bounds.negative_abs_max) <= half && i16::from(bounds.positive_max) < half {
        return Ok(());
    }
    Err(AkitaError::InvalidInput(format!(
        "digit bounds [-{}, {}] do not fit signed {bit_width}-bit storage",
        bounds.negative_abs_max, bounds.positive_max,
    )))
}

fn signed_digit_bounds(digits: impl Iterator<Item = i8>) -> SignedDigitBounds {
    // Folding from zero makes the minimum's magnitude the largest negative
    // magnitude and the maximum the largest nonnegative digit.
    let (min, max) = digits.fold((0i8, 0i8), |(min, max), digit| {
        (min.min(digit), max.max(digit))
    });
    SignedDigitBounds {
        negative_abs_max: min.unsigned_abs(),
        positive_max: max as u8,
    }
}

#[cfg(test)]
mod tests;
