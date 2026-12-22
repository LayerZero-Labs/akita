//! Canonical scalar signed-digit codec.

use super::DIGITS_PER_BLOCK;

/// Byte offset and in-byte shift of digit `index`.
///
/// Splits the index by eight before scaling, like `encoded_byte_len`: the
/// byte offset is at most `index` for every supported width, so an absolute
/// index near `usize::MAX` cannot overflow the way `index * bit_width` does.
#[inline]
pub(super) fn bit_position(index: usize, bit_width: u8) -> (usize, usize) {
    let width = usize::from(bit_width);
    let tail_bits = index % 8 * width;
    (index / 8 * width + tail_bits / 8, tail_bits % 8)
}

#[inline]
pub(super) fn encode_at(storage: &mut [u8], index: usize, bit_width: u8, digit: i8) {
    let (byte_offset, shift) = bit_position(index, bit_width);
    let mask = bit_mask(bit_width);
    let raw = (digit as u8) & mask;
    storage[byte_offset] |= raw << shift;
    if shift + usize::from(bit_width) > 8 {
        storage[byte_offset + 1] |= raw >> (8 - shift);
    }
}

/// Encode one byte-aligned block of at most 64 digits.
///
/// Sixty-four digits always occupy an integral number of bytes for every
/// supported width, so callers can encode separate blocks concurrently.
#[inline]
pub(super) fn encode_block(source: &[i8], bit_width: u8, output: &mut [u8]) {
    debug_assert!(source.len() <= DIGITS_PER_BLOCK);
    debug_assert_eq!(
        output.len(),
        (source.len() * usize::from(bit_width)).div_ceil(8)
    );
    if bit_width == 8 {
        for (slot, &digit) in output.iter_mut().zip(source) {
            *slot = digit as u8;
        }
        return;
    }
    if source.len() == DIGITS_PER_BLOCK {
        return match bit_width {
            1 => encode_groups::<1>(source, output),
            2 => encode_groups::<2>(source, output),
            3 => encode_groups::<3>(source, output),
            4 => encode_groups::<4>(source, output),
            5 => encode_groups::<5>(source, output),
            6 => encode_groups::<6>(source, output),
            7 => encode_groups::<7>(source, output),
            _ => unreachable!("validated digit width"),
        };
    }
    for (index, &digit) in source.iter().enumerate() {
        encode_at(output, index, bit_width, digit);
    }
}

// Eight W-bit digits occupy exactly W bytes. The public width fixes all
// shifts, and each output byte is written once even when digits straddle it.
#[inline]
fn encode_groups<const W: usize>(digits: &[i8], output: &mut [u8]) {
    let mask = bit_mask(W as u8);
    for (src, dst) in digits
        .as_chunks::<8>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<W>().0)
    {
        let mut word = 0u64;
        for (i, &digit) in src.iter().enumerate() {
            word |= u64::from(digit as u8 & mask) << (i * W);
        }
        for (i, byte) in dst.iter_mut().enumerate() {
            *byte = (word >> (i * 8)) as u8;
        }
    }
}

#[inline]
pub(super) fn decode_at(storage: &[u8], index: usize, bit_width: u8) -> i8 {
    let (byte_offset, shift) = bit_position(index, bit_width);
    let word = u16::from(storage[byte_offset]) | (u16::from(storage[byte_offset + 1]) << 8);
    let raw = ((word >> shift) as u8) & bit_mask(bit_width);
    sign_extend(raw, bit_width)
}

#[inline]
pub(super) fn decode_at_zero_padded(storage: &[u8], index: usize, bit_width: u8) -> i8 {
    let (byte_offset, shift) = bit_position(index, bit_width);
    let low = storage.get(byte_offset).copied().unwrap_or(0);
    let high = storage.get(byte_offset + 1).copied().unwrap_or(0);
    let word = u16::from(low) | (u16::from(high) << 8);
    let raw = ((word >> shift) as u8) & bit_mask(bit_width);
    sign_extend(raw, bit_width)
}

pub(super) fn decode_full_block(
    encoded: &[u8],
    bit_width: u8,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    match bit_width {
        1 => decode_groups::<1>(encoded, output),
        2 => decode_groups::<2>(encoded, output),
        3 => decode_groups::<3>(encoded, output),
        4 => decode_groups::<4>(encoded, output),
        5 => decode_groups::<5>(encoded, output),
        6 => decode_groups::<6>(encoded, output),
        7 => decode_groups::<7>(encoded, output),
        8 => decode_groups::<8>(encoded, output),
        _ => unreachable!("validated digit width"),
    }
}

#[inline]
fn decode_groups<const W: usize>(encoded: &[u8], output: &mut [i8; DIGITS_PER_BLOCK]) {
    // The owned storage has vector-load padding. The mask discards any
    // bytes read past this group. Write straight into the guarded output.
    let mask = bit_mask(W as u8);
    for (group, digits) in output.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let bytes = encoded[group * W..].first_chunk::<8>().unwrap();
        let word = u64::from_le_bytes(*bytes);
        for (i, slot) in digits.iter_mut().enumerate() {
            *slot = sign_extend((word >> (i * W)) as u8 & mask, W as u8);
        }
    }
}

pub(super) fn decode_full_block_zero_padded(
    encoded: &[u8],
    bit_width: u8,
    output: &mut [i8; DIGITS_PER_BLOCK],
) {
    for (index, slot) in output.iter_mut().enumerate() {
        *slot = decode_at_zero_padded(encoded, index, bit_width);
    }
}

#[inline]
const fn bit_mask(bit_width: u8) -> u8 {
    if bit_width == 8 {
        u8::MAX
    } else {
        (1u8 << bit_width) - 1
    }
}

#[inline]
const fn sign_extend(raw: u8, bit_width: u8) -> i8 {
    if bit_width == 8 {
        return raw as i8;
    }
    let sign = 1u8 << (bit_width - 1);
    ((raw ^ sign).wrapping_sub(sign)) as i8
}
