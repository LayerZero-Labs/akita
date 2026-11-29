//! Characteristic-zero response folding with bit-sliced carry-save counters.
//!
//! Each sign counts shifted source words in six-word bit vectors. A streaming
//! tree combines pairs at each weight: sixteen inputs emit one weight-sixteen
//! vector, and counting uses fewer carry-save additions than inputs. The
//! schedule depends only on that count, not on source bits or carries.
//!
//! The checked sum B of challenge weights bounds the inputs to either sign.
//! For B <= i16::MAX, fifteen unsigned bit planes hold every count, including
//! pending vectors; the input counter is a u32. Final normalization cannot emit
//! a nonzero weight-32768 carry. Word shifts retain their spill and all shift
//! distances are below the word width. The signed product has magnitude <= B.
//! Reduction has magnitude <= B at degrees 243..322, <= 2B at 162..242, and
//! <= 4B in the response, so i64 arithmetic cannot overflow. Larger weight sums
//! use the twenty-plane counter of [`fold_wide`](super::fold_wide),
//! which itself defers sums above `2^20 - 1` or overflowing ones to the
//! reference's checked arithmetic and overflow errors.
//!
//! On AArch64, row pairs use the scheduled NEON kernel (`fold/neon.rs`);
//! on x86-64 with AVX-512F, row octets use the scheduled AVX-512 kernel
//! (`fold/x86.rs`): the same inputs added in a fixed, data-independent
//! order, with the same counts and responses.

#![deny(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::unreachable,
    clippy::unwrap_used
)]

use akita_algebra::binary::field_switch::{embed_source, SwitchField};
use akita_challenges::{BinaryChallenge, BinaryChallengeProfile};
use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

/// Fold source columns with the scalar-ring validation and integer semantics.
///
/// Count the shifted source words separately for positive and negative terms,
/// subtract their integer counts, and reduce modulo `Y^162 + Y^81 + 1`.
/// The checked weight sum selects the bounded counter, the twenty-plane wide
/// counter, or the checked wide accumulator.
/// With `parallel`, independent rows write disjoint response slots; without it,
/// the same row kernel runs serially.
pub fn fold_integer<H: SwitchField>(
    source: &[H::Source],
    scalar_rows: usize,
    columns: usize,
    challenges: &[BinaryChallenge],
    profile: &BinaryChallengeProfile,
) -> Result<Vec<[i64; 162]>, AkitaError> {
    validate_fold(source.len(), scalar_rows, columns, challenges, profile)?;
    let bound = checked::sum(challenges.iter().map(BinaryChallenge::weight));
    if bound.is_none_or(|bound| bound > i16::MAX as usize) {
        return super::fold_wide::fold_validated_wide::<H>(
            source,
            scalar_rows,
            columns,
            challenges,
            profile,
            bound,
        );
    }
    fold_rows::<H, NARROW_PLANES>(source, scalar_rows, challenges)
}

/// Bit planes of the narrow counter: weights `1..=2^14`, enough for weight
/// sums up to `i16::MAX`.
const NARROW_PLANES: usize = 15;

/// Fold every row with `P`-plane counters, after the caller validated the
/// geometry and challenges and checked that the weight sum is below `2^P`.
///
/// Rows pair up (two adjacent rows per task, see [`fold_row_pair`]); a single
/// row uses the one-row kernel. Shared by the narrow and wide entry points.
pub(crate) fn fold_rows<H: SwitchField, const P: usize>(
    source: &[H::Source],
    scalar_rows: usize,
    challenges: &[BinaryChallenge],
) -> Result<Vec<[i64; 162]>, AkitaError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(scalar_rows)
        .map_err(|_| AkitaError::InvalidInput("integer response allocation failed".into()))?;
    result.resize(scalar_rows, [0i64; 162]);

    if scalar_rows == 1 {
        let response = result.first_mut().ok_or(AkitaError::InvalidProof)?;
        fold_row::<P>(challenges, response, |column| {
            let word = *source.get(column).ok_or(AkitaError::InvalidProof)?;
            Ok(word.into())
        })?;
        return Ok(result);
    }
    // Rows are a power of two above one, so they pair up. Pair p holds rows
    // 2p and 2p + 1, adjacent in every column.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if neon::fold_row_pairs::<H, P>(source, scalar_rows, challenges, &mut result)? {
        return Ok(result);
    }
    #[cfg(target_arch = "x86_64")]
    if x86::fold_row_octets::<H, P>(source, scalar_rows, challenges, &mut result)? {
        return Ok(result);
    }
    let fold = |(pair, responses): (usize, &mut [[i64; 162]])| {
        let row = checked::product([pair, 2]).ok_or(AkitaError::InvalidProof)?;
        fold_row_pair::<P>(challenges, responses, |column| {
            let index =
                checked::mul_add(column, scalar_rows, row).ok_or(AkitaError::InvalidProof)?;
            match source.get(index..index + 2) {
                Some(&[first, second]) => Ok([first.into(), second.into()]),
                _ => Err(AkitaError::InvalidProof),
            }
        })
    };
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        result.par_chunks_mut(2).enumerate().try_for_each(fold)?;
        return Ok(result);
    }
    result.chunks_mut(2).enumerate().try_for_each(fold)?;
    Ok(result)
}

/// Fold two adjacent rows with one set of counters.
///
/// Counter vectors interleave the rows' words, `[a0, b0, a1, b1, a2, b2]`,
/// so one carry-save step serves both rows in two-lane SIMD. Shifted words
/// are counted per word offset `position / 64` in three-word vectors
/// `(low, high, spill)`; the offset is applied when the planes are expanded.
/// This halves the counter width of the one-row kernel's six-word vectors.
/// Every count is the same integer as in `fold_row`, so are the responses.
fn fold_row_pair<const P: usize>(
    challenges: &[BinaryChallenge],
    responses: &mut [[i64; 162]],
    mut words_at: impl FnMut(usize) -> Result<[u128; 2], AkitaError>,
) -> Result<(), AkitaError> {
    // Index: sign (positive, negative), then word offset.
    let mut counters: [[BitCounter<P>; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| BitCounter::new()));
    for (column, challenge) in challenges.iter().enumerate() {
        let [first, second] = words_at(column)?;
        if first | second == 0 {
            continue;
        }
        for term in challenge.terms() {
            let position = usize::from(term.position);
            let shift = position % 64;
            let low = [first << shift, second << shift];
            // Splitting the right shift keeps the zero-shift case below 128.
            let spill = [
                (first >> (127 - shift)) >> 1,
                (second >> (127 - shift)) >> 1,
            ];
            let input = [
                low[0] as u64,
                low[1] as u64,
                (low[0] >> 64) as u64,
                (low[1] >> 64) as u64,
                spill[0] as u64,
                spill[1] as u64,
            ];
            let sign = usize::from(term.coefficient != 1);
            // Challenge validation bounds position below 162: offset 0, 1 or 2.
            counters
                .get_mut(sign)
                .and_then(|counters| counters.get_mut(position / 64))
                .ok_or(AkitaError::InvalidProof)?
                .add(input);
        }
    }
    let [positive, negative] = counters;
    let mut products = [[0i64; 323]; 2];
    for (offset, (positive, negative)) in positive.into_iter().zip(negative).enumerate() {
        expand_pair_planes(
            &mut products,
            offset,
            &positive.planes(),
            &negative.planes(),
        );
    }
    finish_pair(responses, products)
}

/// Add the signed counts of one word offset to both rows' products.
///
/// `positive[w]` and `negative[w]` are the weight-`2^w` planes of the two
/// signs, interleaved `[a0, b0, a1, b1, a2, b2]` for rows `a` and `b`; word
/// `j` of offset `offset` covers product degrees `64 * (offset + j)..`.
/// Planes that are zero in both signs add nothing and are skipped.
fn expand_pair_planes(
    products: &mut [[i64; 323]; 2],
    offset: usize,
    positive: &[[u64; 6]],
    negative: &[[u64; 6]],
) {
    for (weight, (positive, negative)) in positive.iter().zip(negative).enumerate() {
        if positive.iter().chain(negative).all(|&word| word == 0) {
            continue;
        }
        let [pa0, pb0, pa1, pb1, pa2, pb2] = *positive;
        let [na0, nb0, na1, nb1, na2, nb2] = *negative;
        let lanes = [
            [(pa0, na0), (pa1, na1), (pa2, na2)],
            [(pb0, nb0), (pb1, nb1), (pb2, nb2)],
        ];
        for (product, words) in products.iter_mut().zip(lanes) {
            for (chunk, (positive, negative)) in product.chunks_mut(64).skip(offset).zip(words) {
                for (bit, coefficient) in chunk.iter_mut().enumerate() {
                    let difference =
                        ((positive >> bit) & 1) as i64 - ((negative >> bit) & 1) as i64;
                    *coefficient += difference * (1i64 << weight);
                }
            }
        }
    }
}

/// Reduce both rows' products and write their responses.
fn finish_pair(responses: &mut [[i64; 162]], products: [[i64; 323]; 2]) -> Result<(), AkitaError> {
    for (response, mut product) in responses.iter_mut().zip(products) {
        reduce_product(&mut product)?;
        for (destination, &coefficient) in response.iter_mut().zip(&product) {
            *destination = coefficient;
        }
    }
    Ok(())
}

/// Reduce a degree-322 integer product modulo `Y^162 + Y^81 + 1` in place.
fn reduce_product(product: &mut [i64; 323]) -> Result<(), AkitaError> {
    for degree in (162..323).rev() {
        let leading = *product.get(degree).ok_or(AkitaError::InvalidProof)?;
        *product.get_mut(degree).ok_or(AkitaError::InvalidProof)? = 0;
        for position in [degree - 162, degree - 81] {
            *product.get_mut(position).ok_or(AkitaError::InvalidProof)? -= leading;
        }
    }
    Ok(())
}

fn fold_row<const P: usize>(
    challenges: &[BinaryChallenge],
    response: &mut [i64; 162],
    mut word_at: impl FnMut(usize) -> Result<u128, AkitaError>,
) -> Result<(), AkitaError> {
    let mut positive = BitCounter::<P>::new();
    let mut negative = BitCounter::<P>::new();
    for (column, challenge) in challenges.iter().enumerate() {
        // Source.into() is the low 128 coordinates of embed_source, with zeros
        // in the remaining 34 coordinates, for both sealed SwitchField types.
        let word = word_at(column)?;
        // A zero word adds nothing to either counter.
        if word == 0 {
            continue;
        }
        for term in challenge.terms() {
            let position = usize::from(term.position);
            let shift = position % 64;
            let low = word << shift;
            // Splitting the right shift keeps the zero-shift case below 128.
            let spill = (word >> (127 - shift)) >> 1;
            let lo = low as u64;
            let hi = (low >> 64) as u64;
            let spill = spill as u64;
            // Challenge validation bounds position below 162, hence the word
            // offset is 0, 1 or 2 and all three shifted limbs fit the vector.
            let shifted = match position / 64 {
                0 => [lo, hi, spill, 0, 0, 0],
                1 => [0, lo, hi, spill, 0, 0],
                _ => [0, 0, lo, hi, spill, 0],
            };
            if term.coefficient == 1 {
                positive.add(shifted);
            } else {
                negative.add(shifted);
            }
        }
    }
    let positive = positive.planes();
    let negative = negative.planes();
    let mut product = [0i64; 323];
    for (weight, (positive, negative)) in positive.iter().zip(&negative).enumerate() {
        for ((chunk, &positive), &negative) in product.chunks_mut(64).zip(positive).zip(negative) {
            for (bit, coefficient) in chunk.iter_mut().enumerate() {
                let difference = ((positive >> bit) & 1) as i64 - ((negative >> bit) & 1) as i64;
                *coefficient += difference * (1i64 << weight);
            }
        }
    }
    reduce_product(&mut product)?;
    for (destination, &coefficient) in response.iter_mut().zip(&product) {
        *destination = coefficient;
    }
    Ok(())
}

/// A streaming carry-save tree with `P` weights `1..=2^(P-1)`.
///
/// At each weight, `sum` holds a residue and `pending` holds one input exactly
/// when that bit of `inputs` is set. Each pair of inputs joins the residue in
/// one carry-save addition and sends its carry to the next weight. After n
/// inputs, the weighted sum of residues and active pending vectors is the
/// exact count at every source position. Callers keep n below `2^P`.
struct BitCounter<const P: usize> {
    sum: [[u64; 6]; P],
    pending: [[u64; 6]; P],
    inputs: u32,
}

impl<const P: usize> BitCounter<P> {
    fn new() -> Self {
        Self {
            sum: [[0; 6]; P],
            pending: [[0; 6]; P],
            inputs: 0,
        }
    }

    #[inline]
    fn add(&mut self, mut input: [u64; 6]) {
        let mut occupied = self.inputs;
        self.inputs += 1;
        for (sum, pending) in self.sum.iter_mut().zip(&mut self.pending) {
            if occupied & 1 == 0 {
                *pending = input;
                return;
            }
            (input, *sum) = carry_save(*sum, *pending, input);
            occupied >>= 1;
        }
    }

    fn planes(mut self) -> [[u64; 6]; P] {
        let mut carry = [0; 6];
        for (sum, pending) in self.sum.iter_mut().zip(self.pending) {
            let input = if self.inputs & 1 == 0 {
                [0; 6]
            } else {
                pending
            };
            (carry, *sum) = carry_save(*sum, input, carry);
            self.inputs >>= 1;
        }
        self.sum
    }
}

/// Return the weight-two carry and weight-one sum of three bit vectors.
#[inline]
fn carry_save(a: [u64; 6], b: [u64; 6], c: [u64; 6]) -> ([u64; 6], [u64; 6]) {
    let mut carry = [0; 6];
    let mut sum = [0; 6];
    for ((((carry, sum), a), b), c) in carry.iter_mut().zip(&mut sum).zip(a).zip(b).zip(c) {
        let pair = a ^ b;
        *sum = pair ^ c;
        *carry = (a & b) | (pair & c);
    }
    (carry, sum)
}

/// Fold binary source columns in the integer scalar trinomial ring.
///
/// Accumulation and reduction are checked signed integer operations, prior to
/// either the prime embedding or the modulo-two projection.
pub fn fold_integer_wide<H: SwitchField>(
    source: &[H::Source],
    scalar_rows: usize,
    columns: usize,
    challenges: &[BinaryChallenge],
    profile: &BinaryChallengeProfile,
) -> Result<Vec<[i64; 162]>, AkitaError> {
    validate_fold(source.len(), scalar_rows, columns, challenges, profile)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(scalar_rows)
        .map_err(|_| AkitaError::InvalidInput("integer response allocation failed".into()))?;
    for row in 0..scalar_rows {
        let mut product = [0i128; 323];
        for (column, challenge) in challenges.iter().enumerate() {
            let index =
                checked::mul_add(column, scalar_rows, row).ok_or(AkitaError::InvalidProof)?;
            let word = *source.get(index).ok_or(AkitaError::InvalidProof)?;
            let bits = embed_source::<H>(word).to_bytes();
            for term in challenge.terms() {
                for bit in 0..162 {
                    let byte = bits.get(bit / 8).ok_or(AkitaError::InvalidProof)?;
                    if byte & (1u8 << (bit % 8)) == 0 {
                        continue;
                    }
                    let position = usize::from(term.position)
                        .checked_add(bit)
                        .ok_or(AkitaError::InvalidProof)?;
                    let accumulator = product.get_mut(position).ok_or(AkitaError::InvalidProof)?;
                    *accumulator = accumulator
                        .checked_add(i128::from(term.coefficient))
                        .ok_or_else(|| {
                            AkitaError::InvalidInput("integer fold accumulator overflow".into())
                        })?;
                }
            }
        }
        for degree in (162..323).rev() {
            let leading = *product.get(degree).ok_or(AkitaError::InvalidProof)?;
            *product.get_mut(degree).ok_or(AkitaError::InvalidProof)? = 0;
            let reduced = degree - 162;
            for position in [reduced, reduced + 81] {
                let accumulator = product.get_mut(position).ok_or(AkitaError::InvalidProof)?;
                *accumulator = accumulator.checked_sub(leading).ok_or_else(|| {
                    AkitaError::InvalidInput("integer fold reduction overflow".into())
                })?;
            }
        }
        let mut response = [0i64; 162];
        for (destination, &coefficient) in response.iter_mut().zip(product.iter()) {
            *destination = i64::try_from(coefficient)
                .map_err(|_| AkitaError::InvalidInput("integer response exceeds i64".into()))?;
        }
        result.push(response);
    }
    Ok(result)
}

/// Validate the characteristic-zero fold boundary before allocating responses.
pub(super) fn validate_fold(
    source_len: usize,
    scalar_rows: usize,
    columns: usize,
    challenges: &[BinaryChallenge],
    profile: &BinaryChallengeProfile,
) -> Result<(), AkitaError> {
    let length = checked::product([scalar_rows, columns])
        .ok_or_else(|| AkitaError::InvalidInput("integer fold size overflow".into()))?;
    if !scalar_rows.is_power_of_two()
        || !columns.is_power_of_two()
        || source_len != length
        || challenges.len() != columns
    {
        return Err(AkitaError::InvalidInput(
            "integer fold geometry mismatch".into(),
        ));
    }
    for challenge in challenges {
        if profile.scalar_ring().degree() != 162 {
            return Err(AkitaError::InvalidInput(
                "binary challenge parity requires scalar degree 162".into(),
            ));
        }
        challenge.validate(profile)?;
    }
    Ok(())
}
