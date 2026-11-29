//! x86-64 AVX-512 row-octet fold over a data-independent schedule.
//!
//! The same plan as the AArch64 row-pair kernel (`neon.rs`), with eight rows
//! per task in the 64-bit lanes of 512-bit vectors. The challenges are sorted
//! once into one list per counter (sign, word offset), in column order. Each
//! group of eight adjacent rows then
//!
//! 1. copies its words of every column into a contiguous buffer, split into
//!    low and high 64-bit halves (lane `i` is row `8p + i`): the source stride
//!    is `scalar_rows` words, a large power of two, so one row octet's columns
//!    alias in the caches and are read once, two cache lines per column;
//! 2. returns zero responses when every word is zero, and uses the portable
//!    pair kernel, which skips zero column pairs, when most columns are zero;
//! 3. otherwise reduces each list in batches of sixteen inputs with a
//!    Harley-Seal carry-save tree (residues of weight 1, 2, 4 and 8, each
//!    carry-save step two `vpternlogq`), so that only the weight-16 outputs,
//!    the final residues and a tail of fewer than sixteen inputs enter a
//!    streaming counter.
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
use core::arch::x86_64::{
    __m512i, _mm512_load_si512, _mm512_or_si512, _mm512_set1_epi64, _mm512_setzero_si512,
    _mm512_sllv_epi64, _mm512_srlv_epi64, _mm512_store_si512, _mm512_ternarylogic_epi64,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Planes of the streaming counter: weights `1..=2^20`.
const COUNTER_PLANES: usize = 21;

/// Inputs per Harley-Seal batch.
const BATCH: usize = 16;

/// Rows per task, one per 64-bit lane.
const ROWS: usize = 8;

/// Bits of a schedule entry that hold the in-word shift.
const SHIFT_BITS: u32 = 6;

/// One shifted word of the eight rows, as `(low, high, spill)` vectors.
type Lanes = [__m512i; 3];

/// The eight rows' words of one column: low halves, then high halves.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Column([[u64; ROWS]; 2]);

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

/// Fold every row octet into `result` (zeroed, eight rows per octet), after
/// the caller validated the geometry and challenges and checked that the
/// weight sum is below `2^P`. Return `false`, with `result` unchanged, when
/// the host lacks AVX-512F, the row count is not a multiple of eight, or `P`
/// exceeds what the counter holds; the caller then uses the portable kernel.
pub(super) fn fold_row_octets<H: SwitchField, const P: usize>(
    source: &[H::Source],
    scalar_rows: usize,
    challenges: &[BinaryChallenge],
    result: &mut [[i64; 162]],
) -> Result<bool, AkitaError> {
    if P >= COUNTER_PLANES
        || !scalar_rows.is_multiple_of(ROWS)
        || !std::arch::is_x86_feature_detected!("avx512f")
    {
        return Ok(false);
    }
    let schedule = Schedule::new(challenges)?;
    let fold = |buffer: &mut Vec<Column>, (octet, responses): (usize, &mut [[i64; 162]])| {
        let row = checked::product([octet, ROWS]).ok_or(AkitaError::InvalidProof)?;
        // SAFETY: AVX-512F was detected above.
        unsafe {
            fold_octet::<H, P>(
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
            .par_chunks_mut(ROWS)
            .enumerate()
            .try_for_each_init(Vec::new, fold)?;
        return Ok(true);
    }
    let mut buffer = Vec::new();
    result
        .chunks_mut(ROWS)
        .enumerate()
        .try_for_each(|item| fold(&mut buffer, item))?;
    Ok(true)
}

/// Fold rows `row..row + 8` (see the module documentation).
#[target_feature(enable = "avx512f")]
fn fold_octet<H: SwitchField, const P: usize>(
    schedule: &Schedule,
    source: &[H::Source],
    rows: usize,
    row: usize,
    challenges: &[BinaryChallenge],
    responses: &mut [[i64; 162]],
    buffer: &mut Vec<Column>,
) -> Result<(), AkitaError> {
    let columns = challenges.len();
    if responses.len() != ROWS {
        return Err(AkitaError::InvalidProof);
    }
    buffer.clear();
    buffer
        .try_reserve(columns)
        .map_err(|_| AkitaError::InvalidInput("integer fold buffer allocation failed".into()))?;
    let mut zero_columns = 0;
    for column in 0..columns {
        let start = checked::mul_add(column, rows, row).ok_or(AkitaError::InvalidProof)?;
        let words = source
            .get(start..start + ROWS)
            .ok_or(AkitaError::InvalidProof)?;
        let mut entry = Column([[0; ROWS]; 2]);
        let mut any = 0u128;
        let [low, high] = &mut entry.0;
        for ((&word, low), high) in words.iter().zip(low).zip(high) {
            let word: u128 = word.into();
            any |= word;
            *low = word as u64;
            *high = (word >> 64) as u64;
        }
        zero_columns += usize::from(any == 0);
        buffer.push(entry);
    }
    if zero_columns == columns {
        responses.fill([0; 162]);
        return Ok(());
    }
    if zero_columns * 2 > columns {
        for (pair, responses) in responses.chunks_mut(2).enumerate() {
            let first = row + 2 * pair;
            fold_row_pair::<P>(challenges, responses, |column| {
                let index =
                    checked::mul_add(column, rows, first).ok_or(AkitaError::InvalidProof)?;
                match source.get(index..index + 2) {
                    Some(&[first, second]) => Ok([first.into(), second.into()]),
                    _ => Err(AkitaError::InvalidProof),
                }
            })?;
        }
        return Ok(());
    }
    let mut planes = [[[[0u64; ROWS]; 3]; COUNTER_PLANES]; 6];
    for (planes, list) in planes.iter_mut().zip(&schedule.lists) {
        *planes = count(list, buffer)?;
    }
    let pairs = planes.each_ref().map(row_pairs);
    let (positive, negative) = pairs.split_at(3);
    for (pair, responses) in responses.chunks_mut(2).enumerate() {
        let mut products = [[0i64; 323]; 2];
        for (offset, (positive, negative)) in positive.iter().zip(negative).enumerate() {
            let (Some(positive), Some(negative)) = (positive.get(pair), negative.get(pair)) else {
                return Err(AkitaError::InvalidProof);
            };
            expand_pair_planes(&mut products, offset, positive, negative);
        }
        finish_pair(responses, products)?;
    }
    Ok(())
}

/// One counter's planes for the octet's four row pairs, each in the portable
/// pair layout `[a0, b0, a1, b1, a2, b2]` of rows `2 k` and `2 k + 1`.
fn row_pairs(
    planes: &[[[u64; ROWS]; 3]; COUNTER_PLANES],
) -> [[[u64; 6]; COUNTER_PLANES]; ROWS / 2] {
    let mut pairs = [[[0u64; 6]; COUNTER_PLANES]; ROWS / 2];
    for (weight, [low, high, spill]) in planes.iter().enumerate() {
        let lanes = low
            .as_chunks::<2>()
            .0
            .iter()
            .zip(high.as_chunks::<2>().0)
            .zip(spill.as_chunks::<2>().0);
        for (pair, ((&[a0, b0], &[a1, b1]), &[a2, b2])) in pairs.iter_mut().zip(lanes) {
            if let Some(plane) = pair.get_mut(weight) {
                *plane = [a0, b0, a1, b1, a2, b2];
            }
        }
    }
    pairs
}

/// Count one list's inputs; return the counter's planes as
/// `[low, high, spill]` words of the eight rows.
#[target_feature(enable = "avx512f")]
fn count(
    list: &[u32],
    buffer: &[Column],
) -> Result<[[[u64; ROWS]; 3]; COUNTER_PLANES], AkitaError> {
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
#[target_feature(enable = "avx512f")]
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

/// The eight rows' words of the entry's column, shifted left by its in-word
/// shift `s < 64`: `(low << s, high << s | low >> (64 - s), high >> (64 - s))`.
/// A variable shift by 64 gives zero, so `s = 0` has no spill.
#[inline]
#[target_feature(enable = "avx512f")]
fn input(buffer: &[Column], entry: u32) -> Result<Lanes, AkitaError> {
    let column = buffer
        .get((entry >> SHIFT_BITS) as usize)
        .ok_or(AkitaError::InvalidProof)?;
    // SAFETY: `Column` is 64-byte aligned and holds two vectors of eight words.
    let (low, high) = unsafe {
        (
            _mm512_load_si512(column.0[0].as_ptr().cast()),
            _mm512_load_si512(column.0[1].as_ptr().cast()),
        )
    };
    let shift = i64::from(entry & ((1 << SHIFT_BITS) - 1));
    let left = _mm512_set1_epi64(shift);
    let right = _mm512_set1_epi64(64 - shift);
    Ok([
        _mm512_sllv_epi64(low, left),
        _mm512_or_si512(_mm512_sllv_epi64(high, left), _mm512_srlv_epi64(low, right)),
        _mm512_srlv_epi64(high, right),
    ])
}

#[inline]
#[target_feature(enable = "avx512f")]
fn zero() -> Lanes {
    [_mm512_setzero_si512(); 3]
}

/// Return the weight-two carry (majority, `0xe8`) and weight-one sum
/// (parity, `0x96`) of three bit vectors.
#[inline]
#[target_feature(enable = "avx512f")]
fn csa(a: Lanes, b: Lanes, c: Lanes) -> (Lanes, Lanes) {
    let [a0, a1, a2] = a;
    let [b0, b1, b2] = b;
    let [c0, c1, c2] = c;
    (
        [
            _mm512_ternarylogic_epi64::<0xe8>(a0, b0, c0),
            _mm512_ternarylogic_epi64::<0xe8>(a1, b1, c1),
            _mm512_ternarylogic_epi64::<0xe8>(a2, b2, c2),
        ],
        [
            _mm512_ternarylogic_epi64::<0x96>(a0, b0, c0),
            _mm512_ternarylogic_epi64::<0x96>(a1, b1, c1),
            _mm512_ternarylogic_epi64::<0x96>(a2, b2, c2),
        ],
    )
}

/// The portable kernel's streaming carry-save counter, on AVX-512 vectors,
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
    #[target_feature(enable = "avx512f")]
    fn new() -> Self {
        Self {
            sum: [zero(); COUNTER_PLANES],
            pending: [zero(); COUNTER_PLANES],
            inputs: 0,
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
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

    #[target_feature(enable = "avx512f")]
    fn planes(mut self) -> [[[u64; ROWS]; 3]; COUNTER_PLANES] {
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
        self.sum.map(|lanes| {
            lanes.map(|lane| {
                let mut words = Column([[0; ROWS]; 2]);
                // SAFETY: `Column` is 64-byte aligned; its first eight words
                // receive the vector.
                unsafe { _mm512_store_si512(words.0[0].as_mut_ptr().cast(), lane) };
                words.0[0]
            })
        })
    }
}
