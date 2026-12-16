//! Stride-eight bit packing at ring degree 1024, read from packed ring words.
//!
//! With an embedding stride of eight, the eight coefficients of one subring
//! index are one byte of the ring's packed bits. That byte selects a subset
//! of the position's eight fused weights, so a ring adds one tabulated subset
//! sum per subring index and no coefficient is unpacked to a byte first.

use super::{subset_sums, zero_vec, AkitaError, FusedPackingWeights, BIT_STRIDE};
use crate::opaque::SubringCoefficientPackingPlan;
use akita_types::FpExtEncoding;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Ext2, ExtField, Field, Prime64Offset59, Ring};

type Base = Prime64Offset59;
type Weight = Ext2<Base>;
/// Entry `b` holds the sum of the weights `j` of one position for which bit
/// `j` of `b` is set: both canonical coordinates, each as two 32-bit pieces.
type Table = [[u32; 4]; 256];
type Sum = [u64; 4];

const RING: usize = 1024;
const STRIDE: usize = 8;
const SUBRING: usize = RING / STRIDE;
const RING_WORDS: usize = RING / 64;
const BLOCK_LEN: usize = 2 * SUBRING;
/// Blocks that share one pass over the position tables.
const BLOCK_TILE: usize = 4;
/// Fewer live blocks do not repay the tables.
const MIN_BLOCKS: usize = 8;
/// Each output piece sums at most this many 32-bit table pieces, so it stays
/// below `2^43`. The shared tables take 4 KiB per position, 8 MiB at most.
const MAX_WIDTH: usize = 2048;

fn position_table(weights: &[Weight; STRIDE]) -> Table {
    let (groups, _) = weights.as_chunks::<BIT_STRIDE>();
    let low = subset_sums(&groups[0]);
    let high = subset_sums(&groups[1]);
    std::array::from_fn(|index| {
        let sum = low[index & 15] + high[index >> 4];
        let a = sum.c0().to_canonical_u64();
        let b = sum.c1().to_canonical_u64();
        [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
    })
}

/// Add the table entries selected by the bytes of one ring. Byte `k` of the
/// ring's little-endian words holds the eight coefficients of subring index
/// `k`.
#[inline]
fn add_ring_portable(words: &[u64; RING_WORDS], table: &Table, sums: &mut [Sum; SUBRING]) {
    for (word, sums) in words.iter().zip(sums.chunks_exact_mut(8)) {
        if *word == 0 {
            continue;
        }
        for (acc, byte) in sums.iter_mut().zip(word.to_le_bytes()) {
            for (piece, addend) in acc.iter_mut().zip(table[usize::from(byte)]) {
                *piece += u64::from(addend);
            }
        }
    }
}

/// [`add_ring_portable`] with the four pieces of an entry added in two
/// widening vector steps.
///
/// # Safety
///
/// The CPU must have NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_ring_neon(words: &[u64; RING_WORDS], table: &Table, sums: &mut [Sum; SUBRING]) {
    use std::arch::aarch64::*;

    for (word, sums) in words.iter().zip(sums.chunks_exact_mut(8)) {
        if *word == 0 {
            continue;
        }
        for (acc, byte) in sums.iter_mut().zip(word.to_le_bytes()) {
            // A byte indexes one of the 256 entries. An entry is four `u32`
            // and a sum is four `u64`, read and written as two pairs.
            let term = vld1q_u32(table[usize::from(byte)].as_ptr());
            let ptr = acc.as_mut_ptr();
            vst1q_u64(ptr, vaddw_u32(vld1q_u64(ptr), vget_low_u32(term)));
            vst1q_u64(ptr.add(2), vaddw_high_u32(vld1q_u64(ptr.add(2)), term));
        }
    }
}

/// The packed words of a ring of coefficients that are all 0 or 1.
fn pack_bits<const D: usize>(ring: &[i8; D]) -> Result<[u64; RING_WORDS], AkitaError> {
    let mut words = [0u64; RING_WORDS];
    let mut seen = 0u8;
    for (word, cells) in words.iter_mut().zip(ring.chunks_exact(64)) {
        for (bit, &cell) in cells.iter().enumerate() {
            seen |= cell as u8;
            *word |= u64::from(cell as u8 & 1) << bit;
        }
    }
    if seen > 1 {
        return Err(AkitaError::InvalidInput(
            "bit coefficient packing met a coefficient other than 0 or 1".into(),
        ));
    }
    Ok(words)
}

/// The shape of an opening this kernel serves.
struct Shape {
    width: usize,
    num_blocks: usize,
    live_positions: usize,
}

fn shape<F, E, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
) -> Option<Shape>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
{
    let plan = SubringCoefficientPackingPlan {
        tables: fused_weights.tables(),
    };
    plan.validate::<D>(source_num_vars).ok()?;
    let point = plan.tables.point();
    let geometry = point.geometry();
    let width = point.num_positions_per_block();
    let serves = D == RING
        && geometry.subring_embedding_stride() == STRIDE
        && geometry.challenge_subring_dimension() == SUBRING
        && geometry.extension_degree() == 2
        && E::DEGREE == 2
        && geometry.partial_base_field_width() == BLOCK_LEN
        && std::any::TypeId::of::<F>() == std::any::TypeId::of::<Base>()
        && point.num_live_blocks() >= MIN_BLOCKS
        && (1..=MAX_WIDTH).contains(&width)
        && point.num_live_positions() != 0
        && fused_weights.values().len() == width * STRIDE;
    serves.then(|| Shape {
        width,
        num_blocks: point.num_live_blocks(),
        live_positions: point.num_live_positions(),
    })
}

/// Canonical partials of a source whose coefficients are all 0 or 1, at ring
/// degree 1024 and embedding stride eight over the 64-bit prime field with a
/// quadratic extension, or `None` when the opening has another shape or the
/// source lends no packed words for its first ring. On `None` the caller
/// uses [`super::bit_coefficient_packing_partials`], whose result this kernel
/// equals.
///
/// `ring_words_at(position)` lends the 16 packed words of one ring, bit `i`
/// of the ring being coefficient `i`, or `None`. A source may decline any
/// ring. A ring it declines, or lends at another length, is read through
/// `ring_at(position)`, the zero-extended coefficients of that ring, exactly
/// as the unpacked kernel reads it.
///
/// # Errors
///
/// An error of `ring_at` is returned. A ring from `ring_at` that holds a
/// coefficient other than 0 or 1 is rejected with
/// [`AkitaError::InvalidInput`].
pub(crate) fn bit_coefficient_packing_partials_stride8<'a, F, E, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    ring_words_at: impl Fn(usize) -> Option<&'a [u64]> + Sync,
    ring_at: impl Fn(usize) -> Result<[i8; D], AkitaError> + Sync,
) -> Option<Result<Vec<F>, AkitaError>>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F>,
{
    let shape = shape::<F, E, D>(fused_weights, source_num_vars)?;
    ring_words_at(0)?;
    Some(fill(fused_weights.values(), &shape, ring_words_at, ring_at))
}

#[tracing::instrument(skip_all, name = "coefficient_packing_bit_partials")]
fn fill<'a, F, E, const D: usize>(
    weights: &[E],
    shape: &Shape,
    ring_words_at: impl Fn(usize) -> Option<&'a [u64]> + Sync,
    ring_at: impl Fn(usize) -> Result<[i8; D], AkitaError> + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F>,
{
    let output_len = shape.num_blocks.checked_mul(BLOCK_LEN).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing output length overflow".into())
    })?;
    // Only additions follow, so the two base coordinates of a weight are
    // summed independently in their canonical form.
    let mut canonical = Vec::with_capacity(weights.len());
    for weight in weights {
        let [a, b] = weight.ext_coords() else {
            return Err(AkitaError::InvalidSetup(
                "coefficient-packing extension encoding width mismatch".into(),
            ));
        };
        let read = |v: &F| {
            let mut bytes = [0; 8];
            v.to_bytes_le(&mut bytes);
            Base::from_u64(u64::from_le_bytes(bytes))
        };
        canonical.push(Weight::new(read(a), read(b)));
    }
    let (positions, _) = canonical.as_chunks::<STRIDE>();
    let tables: Vec<Table> = cfg_into_iter!(0..positions.len())
        .map(|position| position_table(&positions[position]))
        .collect();

    #[cfg(target_arch = "aarch64")]
    let neon = std::arch::is_aarch64_feature_detected!("neon");
    let add = |words: &[u64; RING_WORDS], table: &Table, sums: &mut [Sum; SUBRING]| {
        #[cfg(target_arch = "aarch64")]
        if neon {
            // SAFETY: NEON was detected.
            unsafe { add_ring_neon(words, table, sums) };
            return;
        }
        add_ring_portable(words, table, sums);
    };

    let mut output = zero_vec::<F>(output_len)?;
    cfg_chunks_mut!(output, BLOCK_TILE * BLOCK_LEN)
        .enumerate()
        .try_for_each(|(tile, out)| -> Result<(), AkitaError> {
            let mut sums = vec![[[0u64; 4]; SUBRING]; out.len() / BLOCK_LEN];
            // Use each 4 KiB table for up to four blocks while it is in L1.
            for (position, table) in tables.iter().enumerate() {
                for (block, sums) in sums.iter_mut().enumerate() {
                    let ring = (tile * BLOCK_TILE + block) * shape.width + position;
                    if ring >= shape.live_positions {
                        continue;
                    }
                    let lent = ring_words_at(ring)
                        .and_then(|words| <&[u64; RING_WORDS]>::try_from(words).ok());
                    match lent {
                        Some(words) => add(words, table, sums),
                        None => add(&pack_bits(&ring_at(ring)?)?, table, sums),
                    }
                }
            }
            for (sums, dst) in sums.iter().zip(out.chunks_exact_mut(BLOCK_LEN)) {
                let (c0, c1) = dst.split_at_mut(SUBRING);
                let reduce = |lo, hi| F::from_u128(u128::from(lo) + (u128::from(hi) << 32));
                for ((&[a, b, c, d], x), y) in sums.iter().zip(c0).zip(c1) {
                    *x = reduce(a, b);
                    *y = reduce(c, d);
                }
            }
            Ok(())
        })?;
    Ok(output)
}
