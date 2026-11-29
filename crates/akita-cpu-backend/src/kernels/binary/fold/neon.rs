//! AArch64 row-pair fold over a data-independent schedule.
//!
//! The portable pair kernel walks the columns in order and adds every shifted
//! word to one of six counters (sign, word offset). How far each addition
//! carries depends on that counter's input count, so its branches follow the
//! interleaving of terms: about one misprediction per input. The challenges
//! are shared by every row, so here they are sorted once into one list per
//! counter, in column order. Each row pair then
//!
//! 1. copies its two words of every column into a contiguous buffer: the
//!    source stride is `scalar_rows` words, a large power of two, so the
//!    columns of one row pair alias in the caches and are read once;
//! 2. returns zero responses when every word is zero, and uses the portable
//!    kernel, which skips zero column pairs, when most column pairs are zero;
//! 3. otherwise reduces each list in batches of sixteen inputs with a
//!    Harley-Seal carry-save tree held in NEON registers (residues of weight
//!    1, 2, 4 and 8), so that only the weight-16 outputs, the final residues
//!    and a tail of fewer than sixteen inputs enter a streaming counter.
//!
//! Every input is the same shifted word as in the portable kernel, only added
//! in another order, so every count, and hence every response, is the same
//! integer. The streaming counter has [`COUNTER_PLANES`] planes; the weighted
//! number of vectors it receives is the number of inputs, at most the weight
//! sum `B < 2^P`, plus 15 for the residues, below `2^COUNTER_PLANES` for every
//! `P` this kernel accepts.

use super::{expand_pair_planes, finish_pair, fold_row_pair};
use akita_algebra::binary::field_switch::SwitchField;
use akita_challenges::BinaryChallenge;
use akita_error::{checked, AkitaError};
use core::arch::aarch64::{
    uint64x2_t, vbslq_u64, vcombine_u64, vcreate_u64, vdupq_n_s64, vdupq_n_u64, veorq_u64,
    vgetq_lane_u64, vorrq_u64, vshlq_u64,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Planes of the streaming counter: weights `1..=2^20`.
const COUNTER_PLANES: usize = 21;

/// Inputs per Harley-Seal batch.
const BATCH: usize = 16;

/// Bits of a schedule entry that hold the in-word shift.
const SHIFT_BITS: u32 = 6;

/// One shifted word of both rows, as `(low, high, spill)` vectors of
/// `[row 2p, row 2p + 1]`.
type Lanes = [uint64x2_t; 3];

/// The two words of one column of a row pair, as `[low words, high words]`.
type Column = [uint64x2_t; 2];

/// For each counter, `sign * 3 + position / 64`, the inputs it counts in
/// column order, each `(column << SHIFT_BITS) | (position % 64)`.
struct Schedule {
    lists: [Vec<u32>; 6],
}

impl Schedule {
    fn new(challenges: &[BinaryChallenge]) -> Result<Self, AkitaError> {
        let mut lists: [Vec<u32>; 6] = Default::default();
        for (column, challenge) in challenges.iter().enumerate() {
            let column = u32::try_from(column)
                .ok()
                .filter(|&column| column < 1 << (u32::BITS - SHIFT_BITS))
                .ok_or(AkitaError::InvalidProof)?;
            for term in challenge.terms() {
                let position = u32::from(term.position);
                // Challenge validation bounds position below 162: offset 0, 1 or 2.
                let counter = usize::from(term.coefficient != 1) * 3 + (position / 64) as usize;
                lists
                    .get_mut(counter)
                    .ok_or(AkitaError::InvalidProof)?
                    .push((column << SHIFT_BITS) | (position % 64));
            }
        }
        Ok(Self { lists })
    }
}

/// Fold every row pair into `result` (zeroed, two rows per pair), after the
/// caller validated the geometry and challenges and checked that the weight
/// sum is below `2^P`. Return `false`, with `result` unchanged, when `P`
/// exceeds what the counter holds; the caller then uses the portable kernel.
pub(super) fn fold_row_pairs<H: SwitchField, const P: usize>(
    source: &[H::Source],
    scalar_rows: usize,
    challenges: &[BinaryChallenge],
    result: &mut [[i64; 162]],
) -> Result<bool, AkitaError> {
    if P >= COUNTER_PLANES {
        return Ok(false);
    }
    let schedule = Schedule::new(challenges)?;
    let fold = |buffer: &mut Vec<Column>, (pair, responses): (usize, &mut [[i64; 162]])| {
        let row = checked::product([pair, 2]).ok_or(AkitaError::InvalidProof)?;
        // SAFETY: this module is compiled only for targets whose baseline
        // includes NEON (`target_feature = "neon"`), so every CPU running this
        // code has the feature `fold_pair` enables.
        unsafe {
            fold_pair::<H, P>(
                &schedule,
                source,
                scalar_rows,
                row,
                challenges,
                responses,
                buffer,
            )
        }
    };
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        result
            .par_chunks_mut(2)
            .enumerate()
            .try_for_each_init(Vec::new, fold)?;
        return Ok(true);
    }
    let mut buffer = Vec::new();
    result
        .chunks_mut(2)
        .enumerate()
        .try_for_each(|item| fold(&mut buffer, item))?;
    Ok(true)
}

/// Fold rows `row` and `row + 1` (see the module documentation).
#[target_feature(enable = "neon")]
fn fold_pair<H: SwitchField, const P: usize>(
    schedule: &Schedule,
    source: &[H::Source],
    rows: usize,
    row: usize,
    challenges: &[BinaryChallenge],
    responses: &mut [[i64; 162]],
    buffer: &mut Vec<Column>,
) -> Result<(), AkitaError> {
    let words_at = |column: usize| {
        let index = checked::mul_add(column, rows, row).ok_or(AkitaError::InvalidProof)?;
        match source.get(index..index + 2) {
            Some(&[first, second]) => Ok::<[u128; 2], AkitaError>([first.into(), second.into()]),
            _ => Err(AkitaError::InvalidProof),
        }
    };
    let columns = challenges.len();
    buffer.clear();
    buffer
        .try_reserve(columns)
        .map_err(|_| AkitaError::InvalidInput("integer fold buffer allocation failed".into()))?;
    let mut zero_pairs = 0;
    for column in 0..columns {
        let [first, second] = words_at(column)?;
        zero_pairs += usize::from(first | second == 0);
        buffer.push([
            vcombine_u64(vcreate_u64(first as u64), vcreate_u64(second as u64)),
            vcombine_u64(
                vcreate_u64((first >> 64) as u64),
                vcreate_u64((second >> 64) as u64),
            ),
        ]);
    }
    if zero_pairs == columns {
        responses.fill([0; 162]);
        return Ok(());
    }
    if zero_pairs * 2 > columns {
        return fold_row_pair::<P>(challenges, responses, words_at);
    }
    let mut planes = [[[0u64; 6]; COUNTER_PLANES]; 6];
    for (planes, list) in planes.iter_mut().zip(&schedule.lists) {
        *planes = count(list, buffer)?;
    }
    let (positive, negative) = planes.split_at(3);
    let mut products = [[0i64; 323]; 2];
    for (offset, (positive, negative)) in positive.iter().zip(negative).enumerate() {
        expand_pair_planes(&mut products, offset, positive, negative);
    }
    finish_pair(responses, products)
}

/// Count one list's inputs; return the counter's planes, interleaved
/// `[a0, b0, a1, b1, a2, b2]` as in the portable kernel.
#[target_feature(enable = "neon")]
fn count(list: &[u32], buffer: &[Column]) -> Result<[[u64; 6]; COUNTER_PLANES], AkitaError> {
    let mut counter = Counter::new();
    // Residues of weight 1, 2, 4 and 8.
    let mut residues = [zero(); 4];
    let (batches, tail) = list.as_chunks::<BATCH>();
    for batch in batches {
        let sixteens = sixteen(&mut residues, buffer, batch)?;
        counter.add_at(4, sixteens);
    }
    for &entry in tail {
        counter.add_at(0, input(buffer, entry)?);
    }
    for (level, residue) in residues.into_iter().enumerate() {
        counter.add_at(level, residue);
    }
    Ok(counter.planes())
}

/// Add sixteen inputs to the residues; return the weight-16 carry.
#[inline]
#[target_feature(enable = "neon")]
fn sixteen(
    residues: &mut [Lanes; 4],
    buffer: &[Column],
    batch: &[u32; BATCH],
) -> Result<Lanes, AkitaError> {
    let [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15] = *batch;
    let [ones, twos, fours, eights] = *residues;
    let (twos_a, ones) = csa(ones, input(buffer, e0)?, input(buffer, e1)?);
    let (twos_b, ones) = csa(ones, input(buffer, e2)?, input(buffer, e3)?);
    let (fours_a, twos) = csa(twos, twos_a, twos_b);
    let (twos_a, ones) = csa(ones, input(buffer, e4)?, input(buffer, e5)?);
    let (twos_b, ones) = csa(ones, input(buffer, e6)?, input(buffer, e7)?);
    let (fours_b, twos) = csa(twos, twos_a, twos_b);
    let (eights_a, fours) = csa(fours, fours_a, fours_b);
    let (twos_a, ones) = csa(ones, input(buffer, e8)?, input(buffer, e9)?);
    let (twos_b, ones) = csa(ones, input(buffer, e10)?, input(buffer, e11)?);
    let (fours_a, twos) = csa(twos, twos_a, twos_b);
    let (twos_a, ones) = csa(ones, input(buffer, e12)?, input(buffer, e13)?);
    let (twos_b, ones) = csa(ones, input(buffer, e14)?, input(buffer, e15)?);
    let (fours_b, twos) = csa(twos, twos_a, twos_b);
    let (eights_b, fours) = csa(fours, fours_a, fours_b);
    let (sixteens, eights) = csa(eights, eights_a, eights_b);
    *residues = [ones, twos, fours, eights];
    Ok(sixteens)
}

/// Both rows' words of the entry's column, shifted left by its in-word shift
/// `s < 64`: `(low << s, high << s | low >> (64 - s), high >> (64 - s))`.
/// A negative vector shift count shifts right, and a count of `-64` gives
/// zero, so `s = 0` has no spill.
#[inline]
#[target_feature(enable = "neon")]
fn input(buffer: &[Column], entry: u32) -> Result<Lanes, AkitaError> {
    let &[low, high] = buffer
        .get((entry >> SHIFT_BITS) as usize)
        .ok_or(AkitaError::InvalidProof)?;
    let shift = i64::from(entry & ((1 << SHIFT_BITS) - 1));
    let left = vdupq_n_s64(shift);
    let right = vdupq_n_s64(shift - 64);
    Ok([
        vshlq_u64(low, left),
        vorrq_u64(vshlq_u64(high, left), vshlq_u64(low, right)),
        vshlq_u64(high, right),
    ])
}

#[inline]
#[target_feature(enable = "neon")]
fn zero() -> Lanes {
    [vdupq_n_u64(0); 3]
}

/// Return the weight-two carry and weight-one sum of three bit vectors.
#[inline]
#[target_feature(enable = "neon")]
fn csa(a: Lanes, b: Lanes, c: Lanes) -> (Lanes, Lanes) {
    let [a0, a1, a2] = a;
    let [b0, b1, b2] = b;
    let [c0, c1, c2] = c;
    let (p0, p1, p2) = (veorq_u64(a0, b0), veorq_u64(a1, b1), veorq_u64(a2, b2));
    // The majority is `c` where `a` and `b` differ, and `a` where they agree.
    (
        [
            vbslq_u64(p0, c0, a0),
            vbslq_u64(p1, c1, a1),
            vbslq_u64(p2, c2, a2),
        ],
        [veorq_u64(p0, c0), veorq_u64(p1, c1), veorq_u64(p2, c2)],
    )
}

/// The portable kernel's streaming carry-save counter, on NEON vectors,
/// accepting vectors of any weight `2^level`.
///
/// At each weight, `sum` holds a residue and `pending` holds one vector
/// exactly when that bit of `inputs` is set; `inputs` is the weighted number
/// of vectors received, kept below `2^COUNTER_PLANES` by the caller.
struct Counter {
    sum: [Lanes; COUNTER_PLANES],
    pending: [Lanes; COUNTER_PLANES],
    inputs: u32,
}

impl Counter {
    #[target_feature(enable = "neon")]
    fn new() -> Self {
        Self {
            sum: [zero(); COUNTER_PLANES],
            pending: [zero(); COUNTER_PLANES],
            inputs: 0,
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn add_at(&mut self, level: usize, mut input: Lanes) {
        let mut occupied = self.inputs >> level;
        self.inputs += 1 << level;
        for (sum, pending) in self.sum.iter_mut().zip(&mut self.pending).skip(level) {
            if occupied & 1 == 0 {
                *pending = input;
                return;
            }
            (input, *sum) = csa(*sum, *pending, input);
            occupied >>= 1;
        }
    }

    #[target_feature(enable = "neon")]
    fn planes(mut self) -> [[u64; 6]; COUNTER_PLANES] {
        let mut carry = zero();
        for (sum, pending) in self.sum.iter_mut().zip(self.pending) {
            let input = if self.inputs & 1 == 0 {
                zero()
            } else {
                pending
            };
            (carry, *sum) = csa(*sum, input, carry);
            self.inputs >>= 1;
        }
        self.sum.map(|[low, high, spill]| {
            [
                vgetq_lane_u64::<0>(low),
                vgetq_lane_u64::<1>(low),
                vgetq_lane_u64::<0>(high),
                vgetq_lane_u64::<1>(high),
                vgetq_lane_u64::<0>(spill),
                vgetq_lane_u64::<1>(spill),
            ]
        })
    }
}
