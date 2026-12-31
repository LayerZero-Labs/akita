use std::ops::Range;

use crate::CommittedGroupParams;
use akita_error::{checked, AkitaError};

use super::MAX_WITNESS_CHUNKS;

/// Maximum number of strictly increasing power-of-two alignment steps in one
/// canonical witness tail. Any sequence of power-of-two alignments folds into
/// strictly increasing alignments because every smaller alignment divides every
/// larger one.
const MAX_WITNESS_TAIL_STEPS: usize = 16;

/// One alignment-then-advance step in the canonical witness tail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct WitnessTailStep {
    alignment: usize,
    len: usize,
}

/// Canonical alignment-and-advance schedule of a witness tail.
///
/// Any sequence of power-of-two alignments and length advances folds into
/// strictly increasing alignments without losing dependence on the starting
/// cursor: when `a <= b` are powers of two, `align_up(align_up(c, b) + x, a)`
/// equals `align_up(c, b) + align_up(x, a)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WitnessTailShape {
    steps: [WitnessTailStep; MAX_WITNESS_TAIL_STEPS],
    num_steps: usize,
}

impl std::hash::Hash for WitnessTailShape {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.steps[..self.num_steps.min(MAX_WITNESS_TAIL_STEPS)].hash(state);
    }
}

impl WitnessTailShape {
    /// Tail shape with a single unaligned span of `len` coefficients.
    #[must_use]
    pub const fn from_len(len: usize) -> Self {
        let mut steps = [WitnessTailStep {
            alignment: 0,
            len: 0,
        }; MAX_WITNESS_TAIL_STEPS];
        if len == 0 {
            Self {
                steps,
                num_steps: 0,
            }
        } else {
            steps[0] = WitnessTailStep { alignment: 1, len };
            Self {
                steps,
                num_steps: 1,
            }
        }
    }

    /// Record a power-of-two alignment step.
    pub fn push_align(&mut self, alignment: usize) -> Result<(), AkitaError> {
        self.push_step(alignment, 0)
    }

    /// Record an unaligned length advance.
    pub fn push_len(&mut self, len: usize) -> Result<(), AkitaError> {
        self.push_step(1, len)
    }

    /// Record aligning the cursor up to `alignment` and then advancing by `len`.
    pub fn push_step(&mut self, alignment: usize, len: usize) -> Result<(), AkitaError> {
        if !alignment.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "witness tail alignment must be a power of two".into(),
            ));
        }
        if alignment == 1 && len == 0 {
            return Ok(());
        }
        if self.num_steps > 0 {
            let last = &mut self.steps[self.num_steps - 1];
            if alignment <= last.alignment {
                last.len = checked::align_up(last.len, alignment)
                    .and_then(|aligned| aligned.checked_add(len))
                    .ok_or_else(|| AkitaError::InvalidSetup("witness tail overflow".into()))?;
                return Ok(());
            }
            if last.len == 0 {
                last.alignment = alignment;
                last.len = len;
                return Ok(());
            }
        }
        if self.num_steps >= MAX_WITNESS_TAIL_STEPS {
            return Err(AkitaError::InvalidSetup(
                "witness tail exceeded alignment step cap".into(),
            ));
        }
        self.steps[self.num_steps] = WitnessTailStep { alignment, len };
        self.num_steps += 1;
        Ok(())
    }

    /// Replay the canonical tail schedule starting at `cursor`.
    pub fn apply(self, mut cursor: usize) -> Result<usize, AkitaError> {
        if self.num_steps > MAX_WITNESS_TAIL_STEPS {
            return Err(AkitaError::InvalidSetup(
                "invalid witness tail shape".into(),
            ));
        }
        for step in &self.steps[..self.num_steps] {
            if !step.alignment.is_power_of_two() {
                return Err(AkitaError::InvalidSetup(
                    "invalid witness tail alignment".into(),
                ));
            }
            cursor = checked::align_up(cursor, step.alignment)
                .and_then(|aligned| aligned.checked_add(step.len))
                .ok_or_else(|| AkitaError::InvalidSetup("witness tail overflow".into()))?;
        }
        Ok(cursor)
    }
}

/// Chunk-major body lengths and shared tail before successor alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WitnessChunkShape {
    pub body_lengths: [usize; MAX_WITNESS_CHUNKS],
    pub num_chunks: usize,
    pub tail: WitnessTailShape,
}

impl std::hash::Hash for WitnessChunkShape {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.num_chunks.hash(state);
        self.body_lengths[..self.num_chunks.min(MAX_WITNESS_CHUNKS)].hash(state);
        self.tail.hash(state);
    }
}

impl WitnessChunkShape {
    /// Pad multi-chunk bodies to the consumer's block width; merge owners when
    /// chunking contracts, retaining the complete shared tail in the last owner.
    pub fn align(
        self,
        block_len: usize,
        num_chunks: usize,
    ) -> Result<(usize, Vec<usize>), AkitaError> {
        if !block_len.is_power_of_two()
            || num_chunks == 0
            || !num_chunks.is_power_of_two()
            || !self.num_chunks.is_power_of_two()
            || self.num_chunks > MAX_WITNESS_CHUNKS
            || !self.num_chunks.is_multiple_of(num_chunks)
        {
            return Err(AkitaError::InvalidSetup(
                "invalid inherited witness chunks".into(),
            ));
        }
        let body_alignment = if self.num_chunks > 1 { block_len } else { 1 };
        let mut cursor = 0usize;
        let mut ends = Vec::with_capacity(num_chunks);
        for (index, &len) in self.body_lengths[..self.num_chunks].iter().enumerate() {
            let padded = checked::align_up(len, body_alignment)
                .and_then(|len| cursor.checked_add(len))
                .ok_or_else(|| AkitaError::InvalidSetup("witness chunk padding overflow".into()))?;
            cursor = padded;
            if (index + 1).is_multiple_of(self.num_chunks / num_chunks) {
                ends.push(cursor / block_len);
            }
        }
        let len = self.tail.apply(cursor)?;
        if let Some(last) = ends.last_mut() {
            *last = len.div_ceil(block_len);
        }
        if num_chunks == 1 {
            ends.clear();
        }
        Ok((len, ends))
    }
}

impl CommittedGroupParams {
    /// Schedule-owned partition of one source group. Frozen groups retain the
    /// proportional root partition; a recursive witness inherits its owners.
    pub fn witness_block_ranges(
        &self,
        group_index: usize,
        num_chunks: usize,
    ) -> Result<Vec<Range<usize>>, AkitaError> {
        let params = if group_index == self.preceding_group_count() {
            self.final_group()
        } else {
            *self
                .preceding_group_params(group_index)
                .ok_or(AkitaError::InvalidSetup("missing witness group".into()))?
        };
        let inherited = if group_index == self.preceding_group_count() {
            self.witness_chunk_ends.as_slice()
        } else {
            &[]
        };
        resolve_witness_block_ranges(params.num_live_blocks(), num_chunks, inherited)
    }
}

/// Resolve inherited witness boundaries, or use the proportional partition
/// when a producer has no inherited chunk ownership.
pub fn resolve_witness_block_ranges(
    num_live_blocks: usize,
    num_chunks: usize,
    inherited: &[usize],
) -> Result<Vec<Range<usize>>, AkitaError> {
    if inherited.is_empty() {
        return dyadic_block_ranges(num_live_blocks, num_chunks);
    }
    if inherited.len() != num_chunks
        || !num_chunks.is_power_of_two()
        || num_chunks > MAX_WITNESS_CHUNKS
        || inherited.last() != Some(&num_live_blocks)
    {
        return Err(AkitaError::InvalidSetup(
            "inherited witness partition has wrong extent".into(),
        ));
    }
    let mut start = 0;
    inherited
        .iter()
        .map(|&end| {
            if end < start {
                return Err(AkitaError::InvalidSetup(
                    "inherited witness partition is unordered".into(),
                ));
            }
            let range = start..end;
            start = end;
            Ok(range)
        })
        .collect()
}

/// Partition an exact live block prefix into canonical dyadic ranges.
///
/// Part `i` of `P` owns
/// `[floor(i * B / P), floor((i + 1) * B / P))`, where `B` is
/// `num_live_blocks`. The quotient and remainder calculation below evaluates
/// those endpoints without forming the overflow prone product `i * B`. Every
/// product in the equivalent calculation uses checked arithmetic. When one
/// supported part count divides another, every boundary of the coarser
/// partition is a boundary of the finer partition.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when either count is zero, the part
/// count is not a power of two, the part count exceeds the verifier cap, or
/// endpoint arithmetic overflows. When there are more parts than live blocks,
/// consecutive equal boundaries produce empty ranges while preserving all part
/// indices.
pub fn dyadic_block_ranges(
    num_live_blocks: usize,
    num_parts: usize,
) -> Result<Vec<Range<usize>>, AkitaError> {
    if num_parts == 0 || num_parts > MAX_WITNESS_CHUNKS || num_live_blocks == 0 {
        return Err(AkitaError::InvalidSetup(
            "dyadic block partition geometry is malformed".into(),
        ));
    }
    if !num_parts.is_power_of_two() {
        return Err(AkitaError::InvalidSetup(
            "dyadic block partition count must be a power of two".into(),
        ));
    }
    let base = num_live_blocks / num_parts;
    let remainder = num_live_blocks % num_parts;
    let boundary = |index: usize| -> Result<usize, AkitaError> {
        let base_offset = base.checked_mul(index).ok_or_else(|| {
            AkitaError::InvalidSetup("dyadic block partition boundary overflow".into())
        })?;
        let remainder_offset = remainder.checked_mul(index).ok_or_else(|| {
            AkitaError::InvalidSetup("dyadic block partition boundary overflow".into())
        })? / num_parts;
        base_offset.checked_add(remainder_offset).ok_or_else(|| {
            AkitaError::InvalidSetup("dyadic block partition boundary overflow".into())
        })
    };

    let mut ranges = Vec::with_capacity(num_parts);
    for part_index in 0..num_parts {
        let start = boundary(part_index)?;
        let end = boundary(part_index + 1)?;
        if start > end {
            return Err(AkitaError::InvalidSetup(
                "dyadic block partition boundaries are not ordered".into(),
            ));
        }
        ranges.push(start..end);
    }
    if ranges.first().is_none_or(|range| range.start != 0)
        || ranges
            .last()
            .is_none_or(|range| range.end != num_live_blocks)
    {
        return Err(AkitaError::InvalidSetup(
            "dyadic block partition does not cover the live blocks".into(),
        ));
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;

    #[test]
    fn dyadic_chunks_use_proportional_boundaries() {
        assert_eq!(
            dyadic_block_ranges(13, 4).expect("chunk ranges"),
            vec![0..3, 3..6, 6..9, 9..13]
        );
        assert_eq!(
            dyadic_block_ranges(10, 4).expect("chunk ranges"),
            vec![0..2, 2..5, 5..7, 7..10]
        );
        assert_eq!(
            dyadic_block_ranges(4, 8).expect("chunk ranges with empty slots"),
            vec![0..0, 0..1, 1..1, 1..2, 2..2, 2..3, 3..3, 3..4]
        );
    }

    #[test]
    fn dyadic_chunk_partitions_are_balanced_and_nested() {
        let supported_parts = [1usize, 2, 4, 8, 16, 32, 64];
        for num_live_blocks in 1usize..=512 {
            let counts = supported_parts;
            let partitions = counts
                .iter()
                .map(|&parts| {
                    dyadic_block_ranges(num_live_blocks, parts).expect("dyadic partition")
                })
                .collect::<Vec<_>>();

            for (&parts, ranges) in counts.iter().zip(&partitions) {
                assert_eq!(ranges.first().expect("first range").start, 0);
                assert_eq!(ranges.last().expect("last range").end, num_live_blocks);
                assert_eq!(ranges.len(), parts);
                assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
                let min_len = ranges.iter().map(Range::len).min().expect("minimum");
                let max_len = ranges.iter().map(Range::len).max().expect("maximum");
                assert!(max_len - min_len <= 1);
                for (part_index, range) in ranges.iter().enumerate() {
                    let expected_start = ((part_index as u128) * (num_live_blocks as u128)
                        / (parts as u128)) as usize;
                    let expected_end = (((part_index + 1) as u128) * (num_live_blocks as u128)
                        / (parts as u128)) as usize;
                    assert_eq!(range, &(expected_start..expected_end));
                }
            }

            for (coarse_index, coarse) in partitions.iter().enumerate() {
                for fine in partitions.iter().skip(coarse_index) {
                    let fine_boundaries = fine
                        .iter()
                        .map(|range| range.start)
                        .chain(std::iter::once(num_live_blocks))
                        .collect::<Vec<_>>();
                    assert!(coarse
                        .iter()
                        .map(|range| range.start)
                        .chain(std::iter::once(num_live_blocks))
                        .all(|boundary| fine_boundaries.contains(&boundary)));
                }
            }
        }
    }

    #[test]
    fn dyadic_chunk_partition_validates_counts_without_overflow() {
        for (blocks, parts) in [(0, 1), (8, 0), (8, 3), (128, 128)] {
            assert!(matches!(
                dyadic_block_ranges(blocks, parts),
                Err(AkitaError::InvalidSetup(_))
            ));
        }
        let ranges =
            dyadic_block_ranges(usize::MAX, MAX_WITNESS_CHUNKS).expect("maximum block count");
        assert_eq!(ranges.first().expect("first range").start, 0);
        assert_eq!(ranges.last().expect("last range").end, usize::MAX);
    }
}
