//! Partitioned decompose-fold accumulation (element- and position-partitioned).

use super::narrow_accum::{
    sparse_mul_acc as sparse_mul_acc_narrow, sparse_mul_acc_i16 as sparse_mul_acc_i16_narrow,
    sparse_mul_acc_i16_terms as sparse_mul_acc_i16_narrow_terms,
    sparse_mul_acc_terms as sparse_mul_acc_narrow_terms,
};
use super::rotated_accum::{accumulate_rotated_digit_plane, should_use_rotated_challenge};
use super::shifted_accum::{
    shifted_mul_acc, shifted_mul_acc_i16, shifts_windows, ShiftScratch, ShiftedChallenge,
};
use super::wide_shifted_accum::{wide_shifted_mul_acc, WideShiftedChallenge};
use super::windowed_accum::{gathers_windows, windowed_mul_acc, I8DigitSpan, WindowedChallenge};
use super::{
    fill_rotated_challenge, sparse_mul_acc, sparse_mul_acc_i16, sparse_mul_acc_i16_pm1,
    sparse_mul_acc_pm1, SignedDigitBasis, ValidatedSparseChallenge, ValidatedSparseChallenges,
};
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_error::{checked, AkitaError};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;

use crate::opaque::{
    sparse_challenge_norms, DecomposeFoldWitness, FoldAccumulatorRanges, FoldResponse,
};
use crate::sources::block_digits::{
    BlockDigits, DigitPlaneSet, DigitPlanes, DigitShape, LiveRings,
};

pub(crate) struct PreparedPm1Challenge {
    positive: Vec<u32>,
    negative: Vec<u32>,
}

pub(crate) enum WidePlan<const D: usize> {
    Rotated(Box<[[i16; D]; D]>),
    Shifted(Box<WideShiftedChallenge>),
    Pm1(PreparedPm1Challenge),
    Generic,
}

/// How one unchunked narrow pass multiplies a digit plane by its challenge.
pub(crate) enum NarrowKernel {
    /// Whole-window gathers for subring-embedded challenges.
    Windowed(WindowedChallenge),
    /// Register-blocked windows for `±1`/`±2` challenges at any positions.
    Shifted(ShiftedChallenge),
    /// One accumulator pass per challenge term.
    Terms,
}

enum ChallengePlan<const D: usize> {
    Wide(WidePlan<D>),
    /// One unchunked pass with the kernel that serves the challenge.
    NarrowFull(u64, NarrowKernel),
    NarrowChunked(Vec<Range<usize>>),
}

struct PreparedChallenge<'a, const D: usize> {
    challenge: ValidatedSparseChallenge<'a, D>,
    plan: ChallengePlan<D>,
    block_start: usize,
}

fn prepare_wide_plan<const D: usize>(challenge: &SparseChallenge) -> ChallengePlan<D> {
    let mut positive = Vec::with_capacity(challenge.positions.len());
    let mut negative = Vec::with_capacity(challenge.positions.len());
    for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
        match coefficient {
            1 => positive.push(position),
            -1 => negative.push(position),
            _ => return ChallengePlan::Wide(WidePlan::Generic),
        }
    }
    ChallengePlan::Wide(WidePlan::Pm1(PreparedPm1Challenge { positive, negative }))
}

fn prepare_challenge<const D: usize>(
    digit_abs_bound: u64,
    window_span: Option<I8DigitSpan>,
    shifts: bool,
    challenge: &SparseChallenge,
) -> ChallengePlan<D> {
    if should_use_rotated_challenge::<D>(challenge) {
        let mut rotated = Box::new([[0i16; D]; D]);
        fill_rotated_challenge::<D>(rotated.as_mut(), challenge);
        return ChallengePlan::Wide(WidePlan::Rotated(rotated));
    }
    if digit_abs_bound == 0 {
        return ChallengePlan::NarrowFull(0, NarrowKernel::Terms);
    }

    let max_chunk_mass = i16::MAX as u64 / digit_abs_bound;
    // `None` when one term outweighs a narrow chunk or the bound overflows.
    let contribution_bound = challenge
        .coeffs
        .iter()
        .try_fold(0u64, |total_mass, coefficient| {
            let term_mass = u64::from(coefficient.unsigned_abs());
            if term_mass > max_chunk_mass {
                return None;
            }
            total_mass.checked_add(term_mass)
        })
        .and_then(|total_mass| digit_abs_bound.checked_mul(total_mass));
    if let Some(contribution_bound) = contribution_bound.filter(|&bound| bound <= i16::MAX as u64) {
        let kernel = window_span
            .and_then(|span| WindowedChallenge::new::<D>(challenge, span))
            .map(NarrowKernel::Windowed)
            .or_else(|| {
                shifts
                    .then(|| ShiftedChallenge::new::<D>(challenge, digit_abs_bound))
                    .flatten()
                    .map(NarrowKernel::Shifted)
            })
            .unwrap_or(NarrowKernel::Terms);
        return ChallengePlan::NarrowFull(contribution_bound, kernel);
    }
    if let Some(shifted) = shifts
        .then(|| WideShiftedChallenge::new::<D>(challenge, digit_abs_bound))
        .flatten()
    {
        return ChallengePlan::Wide(WidePlan::Shifted(Box::new(shifted)));
    }
    if contribution_bound.is_none() {
        return prepare_wide_plan(challenge);
    }

    let mut chunk_mass = 0u64;
    let mut chunk_start = 0usize;
    let mut term_ranges = Vec::new();
    for (term_idx, coefficient) in challenge.coeffs.iter().enumerate() {
        let term_mass = u64::from(coefficient.unsigned_abs());
        if chunk_mass + term_mass > max_chunk_mass {
            term_ranges.push(chunk_start..term_idx);
            chunk_start = term_idx;
            chunk_mass = 0;
        }
        chunk_mass += term_mass;
    }
    if chunk_start < challenge.coeffs.len() {
        term_ranges.push(chunk_start..challenge.coeffs.len());
    }
    ChallengePlan::NarrowChunked(term_ranges)
}

fn partition_thread_count(num_positions_per_block: usize) -> usize {
    #[cfg(feature = "parallel")]
    let num_threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let num_threads = 1;
    num_threads.min(num_positions_per_block.max(1)).max(1)
}

/// Target byte footprint of one tile's accumulator so every worker stays
/// inside L1d (32 positions = 32 KiB at `D = 512`, `num_digits = 1` in `i16`,
/// or 128 positions = 32 KiB at `D = 64`, `num_digits = 1` in `i32`).
const L1_TILE_BYTES: usize = 32 * 1024;

fn position_tile_len<const D: usize>(
    num_positions_per_block: usize,
    num_digits: usize,
    uses_narrow: bool,
) -> usize {
    let actual_threads = partition_thread_count(num_positions_per_block);
    let base = if actual_threads <= 8 {
        num_positions_per_block.div_ceil(actual_threads).max(1)
    } else {
        let tiles_per_thread = actual_threads.div_ceil(4).clamp(1, 4);
        num_positions_per_block
            .div_ceil(actual_threads.saturating_mul(tiles_per_thread))
            .max(1)
    };
    let cell_bytes = if uses_narrow {
        std::mem::size_of::<i16>()
    } else {
        std::mem::size_of::<i32>()
    };
    let pos_bytes = num_digits
        .saturating_mul(D)
        .saturating_mul(cell_bytes)
        .max(1);
    let l1_tile = (L1_TILE_BYTES / pos_bytes).max(1);
    base.min(l1_tile)
}

impl<const D: usize> DigitPlaneSet<D> for &[i8; D] {
    #[inline]
    fn accumulate_wide(
        self,
        acc: &mut [[i32; D]],
        challenge: ValidatedSparseChallenge<'_, D>,
        plan: &WidePlan<D>,
    ) {
        match plan {
            WidePlan::Rotated(rotated) => {
                accumulate_rotated_digit_plane(self, rotated.as_ref(), &mut acc[0])
            }
            WidePlan::Shifted(shifted) => wide_shifted_mul_acc(self, shifted, &mut acc[0]),
            WidePlan::Pm1(pm1) => {
                sparse_mul_acc_pm1(self, &pm1.positive, &pm1.negative, &mut acc[0])
            }
            WidePlan::Generic => sparse_mul_acc(self, challenge, &mut acc[0]),
        }
    }

    #[inline]
    fn accumulate_narrow(
        self,
        acc: &mut [[i16; D]],
        challenge: &SparseChallenge,
        kernel: &NarrowKernel,
        shift: &mut ShiftScratch<D>,
    ) {
        match kernel {
            NarrowKernel::Windowed(windowed) => windowed_mul_acc(self, windowed, &mut acc[0]),
            NarrowKernel::Shifted(shifted) => shifted_mul_acc(self, shifted, shift, &mut acc[0]),
            NarrowKernel::Terms => sparse_mul_acc_narrow(self, challenge, &mut acc[0]),
        }
    }

    #[inline]
    fn accumulate_chunked_narrow(
        self,
        narrow: &mut [[i16; D]],
        wide: &mut [[i32; D]],
        challenge: &SparseChallenge,
        term_ranges: &[Range<usize>],
    ) {
        for term_range in term_ranges {
            sparse_mul_acc_narrow_terms(
                self,
                &challenge.positions[term_range.clone()],
                &challenge.coeffs[term_range.clone()],
                &mut narrow[0],
            );
            flush_narrow_accumulator(narrow, wide, true);
        }
    }
}

impl<const D: usize> DigitPlaneSet<D> for DigitPlanes<'_, D> {
    #[inline]
    fn accumulate_wide(
        self,
        acc: &mut [[i32; D]],
        challenge: ValidatedSparseChallenge<'_, D>,
        plan: &WidePlan<D>,
    ) {
        match self {
            Self::I8(planes) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    match plan {
                        WidePlan::Rotated(rotated) => {
                            accumulate_rotated_digit_plane(plane, rotated.as_ref(), dst)
                        }
                        WidePlan::Shifted(shifted) => wide_shifted_mul_acc(plane, shifted, dst),
                        WidePlan::Pm1(pm1) => {
                            sparse_mul_acc_pm1(plane, &pm1.positive, &pm1.negative, dst)
                        }
                        WidePlan::Generic => sparse_mul_acc(plane, challenge, dst),
                    }
                }
            }
            Self::I16(planes) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    match plan {
                        WidePlan::Rotated(rotated) => {
                            accumulate_rotated_digit_plane(plane, rotated.as_ref(), dst)
                        }
                        WidePlan::Shifted(shifted) => wide_shifted_mul_acc(plane, shifted, dst),
                        WidePlan::Pm1(pm1) => {
                            sparse_mul_acc_i16_pm1(plane, &pm1.positive, &pm1.negative, dst)
                        }
                        WidePlan::Generic => sparse_mul_acc_i16(plane, challenge, dst),
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn accumulate_narrow(
        self,
        acc: &mut [[i16; D]],
        challenge: &SparseChallenge,
        kernel: &NarrowKernel,
        shift: &mut ShiftScratch<D>,
    ) {
        match (self, kernel) {
            (Self::I8(planes), NarrowKernel::Windowed(windowed)) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    windowed_mul_acc(plane, windowed, dst);
                }
            }
            (Self::I8(planes), NarrowKernel::Shifted(shifted)) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    shifted_mul_acc(plane, shifted, shift, dst);
                }
            }
            (Self::I8(planes), NarrowKernel::Terms) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    sparse_mul_acc_narrow(plane, challenge, dst);
                }
            }
            (Self::I16(planes), NarrowKernel::Shifted(shifted)) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    shifted_mul_acc_i16(plane, shifted, shift, dst);
                }
            }
            (Self::I16(planes), NarrowKernel::Windowed(_) | NarrowKernel::Terms) => {
                for (plane, dst) in planes.iter().zip(acc) {
                    sparse_mul_acc_i16_narrow(plane, challenge, dst);
                }
            }
        }
    }

    fn accumulate_chunked_narrow(
        self,
        narrow: &mut [[i16; D]],
        wide: &mut [[i32; D]],
        challenge: &SparseChallenge,
        term_ranges: &[Range<usize>],
    ) {
        for term_range in term_ranges {
            let positions = &challenge.positions[term_range.clone()];
            let coefficients = &challenge.coeffs[term_range.clone()];
            match self {
                Self::I8(planes) => {
                    for (plane, dst) in planes.iter().zip(narrow.iter_mut()) {
                        sparse_mul_acc_narrow_terms(plane, positions, coefficients, dst);
                    }
                }
                Self::I16(planes) => {
                    for (plane, dst) in planes.iter().zip(narrow.iter_mut()) {
                        sparse_mul_acc_i16_narrow_terms(plane, positions, coefficients, dst);
                    }
                }
            }
            flush_narrow_accumulator(narrow, wide, true);
        }
    }
}

#[inline]
fn flush_narrow_accumulator<const D: usize>(
    narrow: &mut [[i16; D]],
    wide: &mut [[i32; D]],
    reset: bool,
) {
    debug_assert_eq!(narrow.len(), wide.len());
    for (narrow_ring, wide_ring) in narrow.iter_mut().zip(wide) {
        for (narrow_coeff, wide_coeff) in narrow_ring.iter_mut().zip(wide_ring) {
            *wide_coeff += i32::from(*narrow_coeff);
            if reset {
                *narrow_coeff = 0;
            }
        }
    }
}

/// Wide accumulation is total for every challenge; narrow accumulation owns
/// its flush bound and shift scratch while borrowing its `i16` tile buffer.
enum FoldAccumulator<'a, const D: usize> {
    Wide(&'a mut [[i32; D]]),
    Narrow {
        wide: &'a mut [[i32; D]],
        narrow: &'a mut [[i16; D]],
        bound: u64,
        shift: ShiftScratch<D>,
    },
}

#[inline(never)]
fn accumulate_wide_range<S: BlockDigits<D>, const D: usize>(
    source: &S,
    scratch: &mut S::Scratch,
    ring_range: Range<usize>,
    shape: DigitShape,
    wide: &mut [[i32; D]],
    challenge: ValidatedSparseChallenge<'_, D>,
    plan: &WidePlan<D>,
) -> Result<(), AkitaError> {
    let num_digits = shape.num_digits;
    for (local, ring) in ring_range.enumerate() {
        let planes = source.digit_planes(ring, shape, scratch)?;
        let base = local * num_digits;
        planes.accumulate_wide(&mut wide[base..base + num_digits], challenge, plan);
    }
    Ok(())
}

impl<const D: usize> FoldAccumulator<'_, D> {
    fn accumulate<S: BlockDigits<D>>(
        &mut self,
        source: &S,
        scratch: &mut S::Scratch,
        ring_range: Range<usize>,
        shape: DigitShape,
        prepared: &PreparedChallenge<'_, D>,
    ) -> Result<(), AkitaError> {
        let num_digits = shape.num_digits;
        let challenge = prepared.challenge.challenge();
        match (&mut *self, &prepared.plan) {
            (
                Self::Narrow {
                    wide,
                    narrow,
                    bound,
                    shift,
                },
                ChallengePlan::NarrowFull(contribution, kernel),
            ) => {
                if *bound + contribution > i16::MAX as u64 {
                    flush_narrow_accumulator(narrow, wide, true);
                    *bound = 0;
                }
                if num_digits == 1 {
                    if let NarrowKernel::Shifted(shifted) = kernel {
                        for (local, ring) in ring_range.enumerate() {
                            if !source.try_accumulate_shifted_narrow(
                                ring,
                                shape,
                                shifted,
                                shift,
                                &mut narrow[local],
                            )? {
                                let planes = source.digit_planes(ring, shape, scratch)?;
                                planes.accumulate_narrow(
                                    &mut narrow[local..local + 1],
                                    challenge,
                                    kernel,
                                    shift,
                                );
                            }
                        }
                        *bound += contribution;
                        return Ok(());
                    }
                }
                for (local, ring) in ring_range.enumerate() {
                    let planes = source.digit_planes(ring, shape, scratch)?;
                    let base = local * num_digits;
                    planes.accumulate_narrow(
                        &mut narrow[base..base + num_digits],
                        challenge,
                        kernel,
                        shift,
                    );
                }
                *bound += contribution;
            }
            (
                Self::Narrow {
                    wide,
                    narrow,
                    bound,
                    ..
                },
                ChallengePlan::NarrowChunked(ranges),
            ) => {
                if *bound != 0 {
                    flush_narrow_accumulator(narrow, wide, true);
                    *bound = 0;
                }
                for (local, ring) in ring_range.enumerate() {
                    let planes = source.digit_planes(ring, shape, scratch)?;
                    let base = local * num_digits;
                    planes.accumulate_chunked_narrow(
                        &mut narrow[base..base + num_digits],
                        &mut wide[base..base + num_digits],
                        challenge,
                        ranges,
                    );
                }
            }
            (accumulator, plan) => {
                let wide = match accumulator {
                    Self::Wide(wide) => wide,
                    Self::Narrow {
                        wide,
                        narrow,
                        bound,
                        ..
                    } => {
                        if *bound != 0 {
                            flush_narrow_accumulator(narrow, wide, true);
                            *bound = 0;
                        }
                        wide
                    }
                };
                let plan = match plan {
                    ChallengePlan::Wide(plan) => plan,
                    ChallengePlan::NarrowFull(..) | ChallengePlan::NarrowChunked(_) => {
                        &WidePlan::Generic
                    }
                };
                accumulate_wide_range(
                    source,
                    scratch,
                    ring_range,
                    shape,
                    wide,
                    prepared.challenge,
                    plan,
                )?;
            }
        }
        Ok(())
    }

    fn finish(self) {
        if let Self::Narrow {
            wide,
            narrow,
            bound,
            ..
        } = self
        {
            if bound != 0 {
                flush_narrow_accumulator(narrow, wide, false);
            }
        }
    }
}

/// One response per block range of `chunk_ranges`, exact in any width.
///
/// The `i32` accumulators run over each range whole when
/// [`FoldAccumulatorRanges`] certifies it, and over its parts otherwise.
pub(crate) fn element_partitioned_decompose_fold<S: BlockDigits<D>, const D: usize>(
    source: &S,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions_per_block: usize,
    shape: DigitShape,
) -> Result<Vec<FoldResponse>, AkitaError> {
    let accumulator_ranges = FoldAccumulatorRanges::certify::<D>(
        chunk_ranges,
        1,
        source.digit_abs_bound(shape),
        |blocks| {
            challenges
                .get(blocks.clone())
                .map(sparse_challenge_norms)
                .ok_or_else(|| {
                    AkitaError::InvalidInput("fold chunk range exceeds the challenges".into())
                })
        },
    )?;
    let rows = element_partitioned_decompose_fold_with_tiling(
        source,
        challenges,
        accumulator_ranges
            .as_ref()
            .map_or(chunk_ranges, FoldAccumulatorRanges::parts),
        num_positions_per_block,
        shape,
        None,
    )?;
    match accumulator_ranges {
        None => Ok(rows
            .into_iter()
            .map(FoldResponse::from_centered_rows)
            .collect()),
        Some(accumulator_ranges) => accumulator_ranges.combine(rows),
    }
}

fn element_partitioned_decompose_fold_with_tiling<S: BlockDigits<D>, const D: usize>(
    source: &S,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions_per_block: usize,
    shape: DigitShape,
    position_tile_override: Option<usize>,
) -> Result<Vec<Vec<[i32; D]>>, AkitaError> {
    let num_digits = shape.num_digits;
    let inner_width = checked::product([num_positions_per_block, num_digits])
        .ok_or_else(|| AkitaError::InvalidInput("partitioned fold inner width overflow".into()))?;
    let digit_abs_bound = source.digit_abs_bound(shape);
    let window_span = source.i8_digit_span(shape).filter(|_| gathers_windows());
    let shifts = shifts_windows();
    chunk_ranges
        .iter()
        .map(|range| {
            if inner_width == 0 || num_digits == 0 {
                return Ok(Vec::new());
            }
            let ring_start = (range.start * num_positions_per_block).min(source.num_rings());
            let ring_end = (range.end * num_positions_per_block).min(source.num_rings());
            let challenges = ValidatedSparseChallenges::<D>::new(
                &challenges[range.clone()],
                ring_end - ring_start,
                num_positions_per_block,
            )?;
            let plans = challenges
                .iter()
                .enumerate()
                .map(|(block_idx, challenge)| PreparedChallenge {
                    challenge,
                    plan: prepare_challenge::<D>(
                        digit_abs_bound,
                        window_span,
                        shifts,
                        challenge.challenge(),
                    ),
                    block_start: ring_start + block_idx * num_positions_per_block,
                })
                .collect::<Vec<_>>();
            let uses_narrow_accumulation = plans.iter().any(|prepared| {
                matches!(
                    prepared.plan,
                    ChallengePlan::NarrowFull(..) | ChallengePlan::NarrowChunked(_)
                )
            });
            let position_tile = position_tile_override
                .unwrap_or_else(|| {
                    position_tile_len::<D>(
                        num_positions_per_block,
                        num_digits,
                        uses_narrow_accumulation,
                    )
                })
                .clamp(1, num_positions_per_block);
            let tile_elems = position_tile * num_digits;
            let mut out = vec![[0i32; D]; inner_width];

            // A position tile owns its sums, flush bound and decoder scratch
            // across all blocks. Finish it while the sums are still local.
            cfg_chunks_mut!(out, tile_elems)
                .enumerate()
                .try_for_each(|(tile_idx, acc)| {
                    let elem_start = tile_idx * position_tile;
                    if elem_start >= num_positions_per_block {
                        return Ok(());
                    }
                    let elem_end = elem_start + acc.len() / num_digits;
                    let mut digit_scratch = source.scratch(shape, 1);
                    let mut narrow_buf = if uses_narrow_accumulation {
                        vec![[0i16; D]; acc.len()]
                    } else {
                        Vec::new()
                    };
                    let mut accumulator = if uses_narrow_accumulation {
                        FoldAccumulator::Narrow {
                            wide: acc,
                            narrow: &mut narrow_buf,
                            bound: 0,
                            shift: ShiftScratch::new(),
                        }
                    } else {
                        FoldAccumulator::Wide(acc)
                    };
                    for prepared in &plans {
                        let start = prepared.block_start + elem_start;
                        if start >= ring_end {
                            continue;
                        }
                        let end = (prepared.block_start + elem_end).min(ring_end);
                        accumulator.accumulate::<S>(
                            source,
                            &mut digit_scratch,
                            start..end,
                            shape,
                            prepared,
                        )?;
                    }
                    accumulator.finish();
                    Ok::<(), AkitaError>(())
                })?;
            Ok(out)
        })
        .collect()
}

/// Element-partitioned accumulation for multi-digit dense witnesses.
pub fn balanced_ring_decompose_fold_partitioned<F: Field + CanonicalEncoding, const D: usize>(
    coeffs: &[CyclotomicRing<F, D>],
    challenges: &[SparseChallenge],
    num_positions_per_block: usize,
    params: &BalancedDecomposePow2Params<F>,
) -> Result<DecomposeFoldWitness, AkitaError> {
    let basis = SignedDigitBasis::new(params.log_basis())?;
    element_partitioned_decompose_fold::<_, D>(
        &LiveRings {
            coeffs,
            params,
            basis,
        },
        challenges,
        std::slice::from_ref(&(0..challenges.len())),
        num_positions_per_block,
        DigitShape {
            num_digits: params.levels(),
            log_basis: params.log_basis(),
        },
    )?
    .pop()
    .ok_or_else(|| AkitaError::Internal("partitioned fold omitted its output".into()))?
    .into_narrow()
}

#[cfg(test)]
mod tests {
    use super::super::shifted_accum::routes::{self, Routes};
    use super::*;
    use crate::commitment::SignedBlockDecoder;
    use crate::sources::signed_blocks::{Decoded, I8Slice, SignedBlockDigits};
    use jolt_field::Prime64Offset59 as F;

    struct PackedTestDecoder {
        words: Vec<u64>,
        overrides: Vec<(usize, i8)>,
        enable_direct_01: bool,
    }

    impl SignedBlockDecoder for PackedTestDecoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            let end = start + out.len();
            for (i, slot) in out.iter_mut().enumerate() {
                let idx = start + i;
                let bit = (self.words[idx >> 6] >> (idx & 63)) & 1;
                *slot = -(bit as i8);
            }
            for &(cell_idx, val) in &self.overrides {
                if cell_idx >= start && cell_idx < end {
                    out[cell_idx - start] = val;
                }
            }
        }

        fn decode_negated_binary_01_i8(
            &self,
            start: usize,
            out: &mut [i8],
        ) -> Option<Result<bool, AkitaError>> {
            if !self.enable_direct_01 {
                return None;
            }
            let end = start + out.len();
            let mut any = 0u8;
            for (i, slot) in out.iter_mut().enumerate() {
                let idx = start + i;
                let bit = ((self.words[idx >> 6] >> (idx & 63)) & 1) as u8;
                *slot = bit as i8;
                any |= bit;
            }
            if !self.overrides.is_empty() {
                let mut touched = false;
                for &(cell_idx, val) in &self.overrides {
                    if cell_idx >= start && cell_idx < end {
                        if val != 0 && val != -1 {
                            return Some(Err(AkitaError::InvalidInput(
                                "negated-bit plane contains coefficient outside {-1, 0}".into(),
                            )));
                        }
                        out[cell_idx - start] = -val;
                        touched = true;
                    }
                }
                if touched {
                    return Some(Ok(out.iter().all(|&b| b == 0)));
                }
            }
            Some(Ok(any == 0))
        }
    }

    fn make_challenges<const D: usize>(count: usize, seed_init: u64) -> Vec<SparseChallenge> {
        let mut seed = seed_init;
        (0..count)
            .map(|b| {
                // Non-aligned positions so ShiftedChallenge (not WindowedChallenge) is chosen.
                let mut positions = Vec::with_capacity(9);
                let mut coeffs = Vec::with_capacity(9);
                for t in 0..9usize {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let pos = if t == 0 {
                        ((b * 3 + 1) % D) as u32 | 1
                    } else {
                        ((seed >> 33) as usize % D) as u32
                    };
                    positions.push(pos.min((D - 1) as u32));
                    coeffs.push([1i8, -1, 2, -2][((seed >> 29) as usize) % 4]);
                }
                SparseChallenge {
                    positions: positions.into(),
                    coeffs: coeffs.into(),
                }
            })
            .collect()
    }

    fn reference_fold<const D: usize>(
        values: &[i8],
        challenges: &[SparseChallenge],
        num_positions_per_block: usize,
    ) -> Vec<[i32; D]> {
        let num_rings = values.len().div_ceil(D);
        let mut out = vec![[0i32; D]; num_positions_per_block];
        for (block_idx, challenge) in challenges.iter().enumerate() {
            let block_start = block_idx * num_positions_per_block;
            if block_start >= num_rings {
                break;
            }
            let block_end = (block_start + num_positions_per_block).min(num_rings);
            for (local, ring) in (block_start..block_end).enumerate() {
                let mut plane = [0i8; D];
                let start = ring * D;
                let live = values.len().saturating_sub(start).min(D);
                plane[..live].copy_from_slice(&values[start..start + live]);
                super::super::sparse_mul_acc_scalar::<D>(&plane, challenge, &mut out[local]);
            }
        }
        out
    }

    /// Challenges of `terms` unit terms: on even blocks at multiples of
    /// eight, as a challenge of the subring of index eight has them, on odd
    /// blocks anywhere, both with terms at the first and the last position.
    fn unit_term_challenges<const D: usize>(
        count: usize,
        terms: usize,
        seed_init: u64,
    ) -> Vec<SparseChallenge> {
        let mut seed = seed_init;
        (0..count)
            .map(|block| {
                let step = if block % 2 == 0 { 8 } else { 1 };
                let mut slots: Vec<usize> = (1..D / step - 1).collect();
                // At both tested degrees, D - step falls inside a 16-coefficient window,
                // which rules out whole-window gathers even on subring blocks.
                let mut positions = vec![0u32, ((D / step - 1) * step) as u32];
                let mut coeffs = Vec::with_capacity(terms);
                for term in 0..terms {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    if term >= 2 {
                        let slot = slots.swap_remove((seed >> 33) as usize % slots.len());
                        positions.push((slot * step) as u32);
                    }
                    coeffs.push(if (seed >> 29) & 1 == 0 { 1i8 } else { -1 });
                }
                SparseChallenge {
                    positions: positions.into(),
                    coeffs: coeffs.into(),
                }
            })
            .collect()
    }

    /// Checks the routes of one fold of one-digit rings that the fused
    /// kernel serves: every ring is offered to it and none is left to the
    /// unfused kernel. With the byte fold (AArch64, 31 unit terms at degree
    /// 512 or 1024) every ring that is not zero takes it, and no ring takes
    /// it otherwise. When the per-term kernel is forced, no ring reaches
    /// the shifted kernel.
    fn assert_fused_routes(
        routes: Routes,
        rings: usize,
        folded: usize,
        byte_fold: bool,
        case: &str,
    ) {
        let shifted = shifts_windows();
        let arm = cfg!(target_arch = "aarch64") && shifted;
        assert_eq!(routes.fused, if shifted { rings } else { 0 }, "{case}");
        assert_eq!(routes.unfused, 0, "{case}");
        assert_eq!(routes.unfused_byte_folds, 0, "{case}");
        let byte_folds = if arm && byte_fold { folded } else { 0 };
        assert_eq!(routes.fused_byte_folds, byte_folds, "{case}");
        if arm {
            assert_eq!(routes.fused_gathers, folded - byte_folds, "{case}");
        } else {
            // The vector kernels of an x86-64 build are not counted.
            assert!(routes.fused_gathers <= folded, "{case}");
        }
    }

    /// One-digit base-eight rings under unit terms take the shifted kernel's
    /// fused path, on one worker and on several. On AArch64 that path runs
    /// the byte fold under 31 terms, at degrees 512 and 1024, and the window
    /// gather under 30 or 32. The routes of every fold are checked.
    fn unit_term_fold_case<const D: usize>(terms: usize) {
        let shape = DigitShape {
            num_digits: 1,
            log_basis: 3,
        };
        let (num_blocks, positions) = (9usize, 5usize);
        let total_rings = num_blocks * positions - 2;
        let live_len = total_rings * D - 11;
        let num_vars = (total_rings * D).next_power_of_two().trailing_zeros() as usize;
        let mut seed = 0x3311_7755_u64 ^ (D as u64);
        let words: Vec<u64> = (0..live_len.div_ceil(64))
            .map(|word| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // The third ring is zero.
                if word / (D / 64) == 2 {
                    0
                } else {
                    seed | 1
                }
            })
            .collect();
        let challenges = unit_term_challenges::<D>(num_blocks, terms, 0x5151 ^ (D as u64));
        for (enable_direct_01, overrides) in [
            (true, Vec::new()),
            (false, Vec::new()),
            (
                true,
                vec![(3, -2i8), (live_len / 2, 1i8), (live_len - 1, -3i8)],
            ),
        ] {
            let decoder = PackedTestDecoder {
                words: words.clone(),
                overrides,
                enable_direct_01,
            };
            let mut flat = vec![0i8; live_len];
            decoder.decode_i8(0, &mut flat);
            let expected = reference_fold::<D>(&flat, &challenges, positions);
            let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                Decoded(&decoder),
                num_vars,
                live_len,
                total_rings * D,
                None,
                None,
            )
            .unwrap();
            for threads in [1, 3] {
                let (got, routes) = routes::recorded(threads, || {
                    element_partitioned_decompose_fold::<_, D>(
                        &source,
                        &challenges,
                        std::slice::from_ref(&(0..num_blocks)),
                        positions,
                        shape,
                    )
                });
                let case = format!("degree {D}, {terms} terms, {threads} workers");
                assert_eq!(
                    got.unwrap()
                        .pop()
                        .unwrap()
                        .into_narrow()
                        .unwrap()
                        .centered_coeffs_owned::<D>(),
                    expected,
                    "{case}"
                );
                // Every ring is offered to the fused kernel and every ring
                // but the zero one is folded.
                assert_fused_routes(routes, total_rings, total_rings - 1, terms == 31, &case);
            }
        }
    }

    #[test]
    fn fused_fold_of_31_unit_terms_matches_reference_at_degrees_512_and_1024() {
        unit_term_fold_case::<512>(31);
        unit_term_fold_case::<1024>(31);
    }

    /// One term fewer or more than the byte fold serves.
    #[test]
    fn fused_fold_of_30_and_32_unit_terms_matches_reference() {
        unit_term_fold_case::<512>(30);
        unit_term_fold_case::<1024>(32);
    }

    /// Digits of -4 under 31 terms of -1 add 124 to the last coefficient of
    /// a ring. After 264 blocks the narrow sum of a position holds 32,736
    /// there, the last such sum inside `i16`, and block 265 must flush it
    /// first. Both counts match the wide reference for whole and ragged
    /// position tiles, with every ring on the fused path.
    #[test]
    fn narrow_sums_at_the_flush_boundary_match_the_wide_reference() {
        const D: usize = 512;
        let shape = DigitShape {
            num_digits: 1,
            log_basis: 3,
        };
        let positions = 3usize;
        let challenge = || SparseChallenge {
            positions: [0, D as u32 - 1]
                .into_iter()
                .chain((1..30).map(|term| term * 17))
                .collect(),
            coeffs: vec![-1i8; 31].into(),
        };
        for num_blocks in [264usize, 265] {
            let total_rings = num_blocks * positions - 1;
            let live_len = total_rings * D;
            let num_vars = live_len.next_power_of_two().trailing_zeros() as usize;
            let flat = vec![-4i8; live_len];
            let challenges: Vec<_> = (0..num_blocks).map(|_| challenge()).collect();
            let expected = reference_fold::<D>(&flat, &challenges, positions);
            assert_eq!(expected[0][D - 1], 124 * num_blocks as i32);
            let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                I8Slice(&flat),
                num_vars,
                live_len,
                live_len,
                None,
                None,
            )
            .unwrap();
            for tile in [positions, 2, 1] {
                let (got, routes) = routes::recorded(3, || {
                    element_partitioned_decompose_fold_with_tiling::<_, D>(
                        &source,
                        &challenges,
                        std::slice::from_ref(&(0..num_blocks)),
                        positions,
                        shape,
                        Some(tile),
                    )
                });
                let case = format!("{num_blocks} blocks, tile {tile}");
                assert_eq!(got.unwrap().pop().unwrap(), expected, "{case}");
                assert_fused_routes(routes, total_rings, total_rings, true, &case);
            }
        }
    }

    #[test]
    fn fused_windowed_fold_matches_reference_across_block_and_tile_counts() {
        const D: usize = 64;
        let shape = DigitShape {
            num_digits: 1,
            log_basis: 3,
        };

        // Exercise ragged position tiles and a partial last block.
        for (num_blocks, positions, pos_tile) in
            [(1usize, 53usize, 7usize), (141, 53, 7), (1_128, 37, 11)]
        {
            let total_rings = num_blocks * positions - if num_blocks > 1 { 5 } else { 0 };
            let live_len = total_rings * D - 11;
            let num_vars = (total_rings * D).next_power_of_two().trailing_zeros() as usize;
            let num_words = live_len.div_ceil(64);
            let mut seed = 0x7711_2233_u64 ^ (num_blocks as u64);
            let words: Vec<u64> = (0..num_words)
                .map(|w| {
                    if w % 9 == 0 {
                        0
                    } else {
                        seed = seed
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        seed
                    }
                })
                .collect();
            let challenges = make_challenges::<D>(num_blocks, 0x9999 ^ (num_blocks as u64));

            // Test direct {0, 1} decoder, fallback decoder, and relaxed non-bit overrides (-2, +1).
            for (enable_direct_01, overrides) in [
                (true, Vec::new()),
                (false, Vec::new()),
                (
                    true,
                    vec![(3, -2i8), (live_len / 2, 1i8), (live_len - 1, -3i8)],
                ),
            ] {
                let decoder = PackedTestDecoder {
                    words: words.clone(),
                    overrides,
                    enable_direct_01,
                };
                let mut flat = vec![0i8; live_len];
                decoder.decode_i8(0, &mut flat);

                let expected = reference_fold::<D>(&flat, &challenges, positions);
                let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                    Decoded(&decoder),
                    num_vars,
                    live_len,
                    total_rings * D,
                    None,
                    None,
                )
                .unwrap();

                let single_tile = element_partitioned_decompose_fold_with_tiling::<_, D>(
                    &source,
                    &challenges,
                    std::slice::from_ref(&(0..num_blocks)),
                    positions,
                    shape,
                    Some(positions),
                )
                .unwrap()
                .pop()
                .unwrap();
                assert_eq!(single_tile, expected, "single_tile blocks={num_blocks}");

                let tiled = element_partitioned_decompose_fold_with_tiling::<_, D>(
                    &source,
                    &challenges,
                    std::slice::from_ref(&(0..num_blocks)),
                    positions,
                    shape,
                    Some(pos_tile),
                )
                .unwrap()
                .pop()
                .unwrap();
                assert_eq!(tiled, expected, "tiled blocks={num_blocks}");

                // Also exercise resident I8Slice through the fused path.
                if enable_direct_01 {
                    let resident = SignedBlockDigits::<F, _, D>::new_with_live_len(
                        I8Slice(&flat),
                        num_vars,
                        live_len,
                        total_rings * D,
                        None,
                        None,
                    )
                    .unwrap();
                    let resident_out = element_partitioned_decompose_fold_with_tiling::<_, D>(
                        &resident,
                        &challenges,
                        std::slice::from_ref(&(0..num_blocks)),
                        positions,
                        shape,
                        Some(pos_tile),
                    )
                    .unwrap()
                    .pop()
                    .unwrap();
                    assert_eq!(resident_out, expected, "resident blocks={num_blocks}");
                }
            }
        }
    }

    /// Twelve `±3` terms at digit bound 1024 outweigh one narrow chunk (mass
    /// 36 against 31) and fall outside the wide shifted plan, so they chunk
    /// at mass 30 and 6 whether or not the shifted kernels run.
    #[test]
    fn wide_shifted_plan_leaves_triple_terms_chunked_narrow() {
        let triple = SparseChallenge {
            positions: (0..12).map(|index| (index * 5) as u32).collect(),
            coeffs: (0..12)
                .map(|index| if index % 3 == 0 { -3 } else { 3 })
                .collect(),
        };
        for shifts in [false, true] {
            let ChallengePlan::NarrowChunked(ranges) =
                prepare_challenge::<64>(1024, None, shifts, &triple)
            else {
                panic!("shifts {shifts}: expected the chunked narrow plan");
            };
            assert_eq!(ranges, [0..10, 10..12], "shifts {shifts}");
        }
    }

    /// The wide shifted plan against the scalar rotate-and-add fold, at
    /// degrees 56, 64 and 128 (strips of 32 + 16 + 8, 64 and 2 × 64), for
    /// `i16` digits up to `i16::MIN` (the complement plane off x86-64), up to
    /// `i16::MAX`, and the `i8` kernel. Every challenge, one with a zero term,
    /// plans wide shifted when the shifted kernels run, so the default-tiled
    /// fold runs the wide accumulator. Small digits also match the 8-bit
    /// narrow path.
    #[test]
    fn wide_shifted_fold_matches_scalar_reference_and_8bit_path() {
        use super::super::sparse_mul_acc_i16_scalar;
        use crate::sources::block_digits::I16CoeffRings;
        use crate::sources::packed_digits::PackedSignedDigits;
        use crate::sources::witness_coeffs::CoeffView;
        use rand::{rngs::StdRng, Rng, SeedableRng};

        /// The fold of `blocks` blocks of `positions` rings of `cells`, with
        /// `mul_acc(plane, block, acc)` per ring.
        fn fold_rings<const D: usize>(
            cells: &[i16],
            blocks: usize,
            positions: usize,
            mut mul_acc: impl FnMut(&[i16; D], usize, &mut [i32; D]),
        ) -> Vec<[i32; D]> {
            let num_rings = cells.len().div_ceil(D);
            let mut out = vec![[0i32; D]; positions];
            for block in 0..blocks {
                let block_start = block * positions;
                let block_end = (block_start + positions).min(num_rings);
                for (local, ring) in (block_start..block_end).enumerate() {
                    let mut plane = [0i16; D];
                    let start = ring * D;
                    let live = cells.len().saturating_sub(start).min(D);
                    plane[..live].copy_from_slice(&cells[start..start + live]);
                    mul_acc(&plane, block, &mut out[local]);
                }
            }
            out
        }

        fn make_i16_challenges<const D: usize>(
            rng: &mut StdRng,
            count: usize,
        ) -> Vec<SparseChallenge> {
            (0..count)
                .map(|block| match block {
                    0 => {
                        // Production-shape 41-term ±1/±2 challenge with boundary positions.
                        let mut positions = vec![0u32, (D - 1) as u32];
                        let mut coeffs = vec![-2i8, 2i8];
                        while positions.len() < 41.min(D) {
                            positions.push(rng.gen_range(0..D as u32));
                            coeffs.push(if positions.len() <= 10 {
                                if rng.gen_bool(0.5) {
                                    2
                                } else {
                                    -2
                                }
                            } else if rng.gen_bool(0.5) {
                                1
                            } else {
                                -1
                            });
                        }
                        SparseChallenge {
                            positions: positions.into(),
                            coeffs: coeffs.into(),
                        }
                    }
                    1 => SparseChallenge {
                        positions: vec![0, 1, (D / 2) as u32, (D - 1) as u32].into(),
                        coeffs: vec![1, -1, 1, -1].into(),
                    },
                    2 => SparseChallenge {
                        positions: vec![0, (D - 1) as u32, 3].into(),
                        coeffs: vec![-2, 2, -2].into(),
                    },
                    3 => SparseChallenge {
                        positions: vec![0, 5, 9].into(),
                        coeffs: vec![0, 1, -2].into(),
                    },
                    _ => {
                        let terms = 17.min(D);
                        let positions = (0..terms).map(|_| rng.gen_range(0..D as u32)).collect();
                        let coeffs = (0..terms)
                            .map(|_| [-2i8, -1, 1, 2][rng.gen_range(0..4)])
                            .collect();
                        SparseChallenge { positions, coeffs }
                    }
                })
                .collect()
        }

        fn check_degree<const D: usize>(rng: &mut StdRng) {
            let shape = DigitShape {
                num_digits: 1,
                log_basis: 16,
            };
            let (blocks, positions) = (6usize, 7usize);
            let num_rings = blocks * positions - 1;
            let live_len = num_rings * D - 5;
            let challenges = make_i16_challenges::<D>(rng, blocks);

            for (label, min_val, max_val, abs_max) in [
                ("full_i16", i16::MIN, i16::MAX, 32_768u64),
                ("symmetric_i16", -i16::MAX, i16::MAX, 32_767u64),
                ("small_i8_via_wide", -128i16, 127i16, 32_768u64),
            ] {
                let mut cells: Vec<i16> = (0..live_len)
                    .map(|_| rng.gen_range(min_val..=max_val))
                    .collect();
                cells[0] = min_val;
                cells[1] = max_val;
                cells[D - 1] = min_val;
                cells[live_len - 1] = max_val;

                let expected = fold_rings::<D>(&cells, blocks, positions, |plane, block, acc| {
                    sparse_mul_acc_i16_scalar(plane, &challenges[block], acc)
                });
                for (block, challenge) in challenges.iter().enumerate() {
                    assert!(
                        matches!(
                            prepare_challenge::<D>(abs_max, None, true, challenge),
                            ChallengePlan::Wide(WidePlan::Shifted(_))
                        ),
                        "D={D} {label} block {block}"
                    );
                }
                let source = I16CoeffRings {
                    cells: &cells,
                    num_rings,
                    abs_max,
                };
                let got = element_partitioned_decompose_fold::<_, D>(
                    &source,
                    &challenges,
                    std::slice::from_ref(&(0..blocks)),
                    positions,
                    shape,
                )
                .unwrap()
                .pop()
                .unwrap()
                .into_narrow()
                .unwrap()
                .centered_coeffs_owned::<D>();
                assert_eq!(got, expected, "D={D} {label}");

                let tiled = element_partitioned_decompose_fold_with_tiling::<_, D>(
                    &source,
                    &challenges,
                    std::slice::from_ref(&(0..blocks)),
                    positions,
                    shape,
                    Some(3),
                )
                .unwrap()
                .pop()
                .unwrap();
                assert_eq!(tiled, expected, "D={D} {label} tiled");

                if label == "small_i8_via_wide" {
                    // An `i8` plane takes the plan only past production
                    // masses (`‖c‖₁ >= 256` at bound 128): run the kernel.
                    let i8_plans: Vec<_> = challenges
                        .iter()
                        .map(|challenge| WideShiftedChallenge::new::<D>(challenge, 128).unwrap())
                        .collect();
                    let i8_got = fold_rings::<D>(&cells, blocks, positions, |plane, block, acc| {
                        wide_shifted_mul_acc(&plane.map(|v| v as i8), &i8_plans[block], acc)
                    });
                    assert_eq!(i8_got, expected, "D={D} i8 kernel");

                    let packed = PackedSignedDigits::from_i8_digits_auto(
                        cells.iter().map(|&v| v as i8).collect(),
                    );
                    let packed_source = packed.view().block_digits::<D>(num_rings).unwrap();
                    let packed_got = element_partitioned_decompose_fold::<_, D>(
                        &packed_source,
                        &challenges,
                        std::slice::from_ref(&(0..blocks)),
                        positions,
                        DigitShape {
                            num_digits: 1,
                            log_basis: 8,
                        },
                    )
                    .unwrap()
                    .pop()
                    .unwrap()
                    .into_narrow()
                    .unwrap()
                    .centered_coeffs_owned::<D>();
                    assert_eq!(got, packed_got, "D={D} i16 vs 8-bit path");
                }
            }
        }

        let mut rng = StdRng::seed_from_u64(0x16f0_1d64);
        check_degree::<56>(&mut rng);
        check_degree::<64>(&mut rng);
        check_degree::<128>(&mut rng);
    }
}
