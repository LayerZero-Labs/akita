//! Compact-witness engine for the leading quotient-factored coefficient rounds.
//!
//! The first `min(coefficient_bits, MAX_PREFIX_ROUNDS)` coefficient rounds run
//! while the witness is still packed signed digits. One scan at construction
//! records everything those rounds need, and the witness is folded to field
//! elements only once, in the last prefix round.
//!
//! - The relation weight `alpha(c) * lane_weight(x)` and every structured
//!   linear weight are linear in the witness, so the scan contracts the lane
//!   coordinate immediately: `alpha_mass[c] = sum_x lane_weight(x) * w(c, x)`,
//!   and each linear source keeps the analogous mass per source lane. A
//!   coefficient round of the relation term is then a product sumcheck between
//!   these short vectors and the folded `alpha` and source tables.
//! - Each witness quad (four consecutive coefficients) is recorded by its digit
//!   class. After the first two challenges a quad's folded value depends only
//!   on its class. Class histograms weighted by the equality factor over the
//!   variables after the quad give the first two range-image messages (through
//!   the `{0, 1, Infinity}^2` grid). For `b <= 8` they also give the third one
//!   (through the even/odd quad split and the histogram of class differences);
//!   basis 16 has too many class differences for a histogram and reads the
//!   third message from the class lookups below.
//! - Each later prefix round reads the folded witness as a sum of class lookups
//!   into challenge-scaled copies of the two-round quad fold. The last prefix
//!   round writes the folded witness for the ordinary suffix path.

mod scan;

use super::prefix_cache::Stage2PrefixCache;
use super::wide_mass::WideMass;
use super::*;
use crate::opaque::sumcheck::relation_range_image::evaluation_trace::PreparedLaneWeights;
use crate::opaque::sumcheck::{add_assign_all, parallel_tasks, sum_partials};
use akita_algebra::eq_poly::EqPolynomial;

/// Minimum lanes per parallel scan task.
const MIN_SCAN_TASK_LANES: usize = 256;

/// Lanes the scan decodes and adds to the relation masses together.
const SCAN_CHUNK_LANES: usize = 256;

/// Minimum folded-witness pairs per parallel lookup-round task.
const MIN_LOOKUP_TASK_PAIRS: usize = 1 << 12;

/// Range-image message of one prefix round.
pub(super) enum PrefixNormRound<'a, E: Field> {
    /// Complete message, already scaled by the split-equality scalar.
    Polynomial(UnivariatePoly<E>),
    /// Inner message that the split-equality factor still multiplies.
    Terms(NormRoundTerms<'a, E>),
}

/// Leading-round state built from one scan of the compact witness.
pub(super) struct CompactQuotientPrefix<E: Field> {
    b: usize,
    digit_bits: usize,
    /// Last coefficient round the engine serves; it materializes the witness.
    last_round: usize,
    /// Digit class of every witness quad, in witness order.
    classes: Vec<u16>,
    /// Serves rounds 2 onward and the materialization when present.
    device: Option<Box<dyn PrefixDevice<E>>>,
    norm_cache: Stage2PrefixCache<E>,
    /// Whether round 2 is read from the histograms below (`b <= 8`).
    histogram_round2: bool,
    /// Round-2 equality weight of each quad class, for even and odd quads.
    even_histogram: Vec<E>,
    odd_histogram: Vec<E>,
    /// Round-2 equality weight of each odd-minus-even quad digit difference.
    delta_histogram: Vec<E>,
    relation_moments: CoefficientRelationMoments<E>,
    /// Folded value of every quad class after the first two challenges.
    quad_fold: Vec<E>,
    challenges: Vec<E>,
}

/// Radix of one digit of a quad difference: differences span `2b - 1` values.
#[inline]
fn delta_radix(b: usize) -> usize {
    2 * b - 1
}

/// Coefficient-direction contractions shared by compact and ordinary factored rounds.
pub(super) struct CoefficientRelationMoments<E: Field> {
    alpha_mass: Vec<E>,
    source_mass: Vec<Vec<E>>,
}

impl<E: Field> CoefficientRelationMoments<E> {
    fn new(alpha_mass: Vec<E>, source_mass: Vec<Vec<E>>) -> Self {
        Self {
            alpha_mass,
            source_mass,
        }
    }

    pub(super) fn relation_message(
        &self,
        alpha: &[E],
        linear_terms: &PreparedProverLinearTerms<E>,
    ) -> RoundMessage<E> {
        let mut rel = RoundMessage::zero();
        let masses = std::iter::once((&self.alpha_mass, alpha)).chain(
            self.source_mass
                .iter()
                .zip(linear_terms.sources.iter().map(|source| &source.values[..])),
        );
        for (mass, weight) in masses {
            debug_assert_eq!(mass.len(), weight.len());
            for (mass, weight) in mass.chunks_exact(2).zip(weight.chunks_exact(2)) {
                rel.at_one += mass[1] * weight[1];
                rel.quadratic += (mass[1] - mass[0]) * (weight[1] - weight[0]);
            }
        }
        rel
    }
}

impl<E: Field + Fold> CoefficientRelationMoments<E> {
    pub(super) fn bind(&mut self, challenge: E) {
        fold_evals_in_place(&mut self.alpha_mass, challenge);
        for mass in &mut self.source_mass {
            if !mass.is_empty() {
                fold_evals_in_place(mass, challenge);
            }
        }
    }
}

struct CoefficientMassChunk<E: Field> {
    alpha_mass: Vec<E>,
    source_mass: Vec<E>,
}

impl<E: Field> CoefficientMassChunk<E> {
    fn merge(mut self, other: Self) -> Self {
        add_assign_all(&mut self.alpha_mass, &other.alpha_mass);
        add_assign_all(&mut self.source_mass, &other.source_mass);
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_basis32_lane_range<E: Field + Unreduced + 'static>(
    witness: PackedSignedDigitView<'_>,
    lane_weights: &[E],
    linear_terms: &PreparedProverLinearTerms<E>,
    source_blocks: &[usize],
    source_block_count: usize,
    coeff_count: usize,
    chunk_lanes: usize,
    digit_capacity: usize,
    first_lane: usize,
    end_lane: usize,
) -> Option<CoefficientMassChunk<E>> {
    let mut alpha_mass = WideMass::<E, 32>::new(1, coeff_count, 32);
    let mut source_mass = WideMass::<E, 32>::new(source_block_count, coeff_count, 32);
    if first_lane == end_lane {
        return Some(CoefficientMassChunk {
            alpha_mass: alpha_mass.finish(),
            source_mass: source_mass.finish(),
        });
    }
    let mut digits = vec![0i8; digit_capacity];
    let mut alpha_rows = Vec::with_capacity(chunk_lanes);
    let mut source_rows = BlockRows::<E, 32>::new(source_block_count);
    let mut first = first_lane;
    while first < end_lane {
        let lanes = (end_lane - first).min(chunk_lanes);
        let digit_len = lanes * coeff_count;
        let chunk = &mut digits[..digit_len];
        witness.decode_range(first * coeff_count, chunk).ok()?;
        alpha_rows.clear();
        alpha_rows.extend(
            lane_weights[first..first + lanes]
                .iter()
                .copied()
                .zip(0u32..),
        );
        alpha_mass.add_rows(0, &alpha_rows, chunk);
        for row in 0..lanes {
            linear_terms.for_each_source_term(first + row, |factor, source_index, source_lane| {
                let block = source_blocks[source_index] + source_lane;
                source_rows.push(block, factor, row as u32);
            });
        }
        source_rows.add_to(&mut source_mass, chunk);
        first += lanes;
    }
    Some(CoefficientMassChunk {
        alpha_mass: alpha_mass.finish(),
        source_mass: source_mass.finish(),
    })
}

impl<E: Field + Unreduced + 'static> CoefficientRelationMoments<E> {
    /// Contract a basis-32 packed witness without building any norm-class table.
    pub(super) fn from_basis32(
        witness: &PackedSignedDigits,
        lane_weights: &[E],
        linear_terms: &PreparedProverLinearTerms<E>,
        live_lane_count: usize,
        coeff_count: usize,
    ) -> Option<Self> {
        if coeff_count == 0
            || !coeff_count.is_power_of_two()
            || linear_terms.coeff_count != coeff_count
            || matches!(&linear_terms.lane_weights, PreparedLaneWeights::Dense(_))
            || live_lane_count.checked_mul(coeff_count)? != witness.len()
            || lane_weights.len() < live_lane_count
            || !witness.bounds().fits_balanced_log_basis(5)
        {
            return None;
        }
        let mut source_blocks = Vec::with_capacity(linear_terms.sources.len());
        let mut source_block_count = 0usize;
        for source in &linear_terms.sources {
            source_blocks.push(source_block_count);
            source_block_count = source_block_count.checked_add(source.lane_count)?;
        }
        source_block_count.checked_mul(coeff_count)?;
        let chunk_lanes = SCAN_CHUNK_LANES;
        let digit_capacity = chunk_lanes.checked_mul(coeff_count)?;

        let task_lanes = live_lane_count
            .div_ceil(parallel_tasks(TASKS_PER_THREAD))
            .max(MIN_SCAN_TASK_LANES);
        let task_count = live_lane_count.div_ceil(task_lanes).max(1);
        let witness = witness.view();
        let scan = |task: usize| {
            let first_lane = task * task_lanes;
            let end_lane = first_lane + (live_lane_count - first_lane).min(task_lanes);
            scan_basis32_lane_range(
                witness,
                lane_weights,
                linear_terms,
                &source_blocks,
                source_block_count,
                coeff_count,
                chunk_lanes,
                digit_capacity,
                first_lane,
                end_lane,
            )
        };
        #[cfg(feature = "parallel")]
        let totals = if task_count == 1 {
            scan(0)?
        } else {
            (0..task_count)
                .into_par_iter()
                .map(scan)
                .reduce_with(|left, right| Some(left?.merge(right?)))??
        };
        #[cfg(not(feature = "parallel"))]
        let totals = (0..task_count)
            .map(scan)
            .reduce(|left, right| Some(left?.merge(right?)))??;
        let source_mass = source_blocks
            .iter()
            .zip(&linear_terms.sources)
            .map(|(&block, source)| {
                let start = block.checked_mul(coeff_count)?;
                let end = block
                    .checked_add(source.lane_count)?
                    .checked_mul(coeff_count)?;
                Some(totals.source_mass.get(start..end)?.to_vec())
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self::new(totals.alpha_mass, source_mass))
    }
}

/// Source-mass rows of one scan chunk, grouped by mass block.
struct BlockRows<E, const MAX_DIGIT_BASIS: usize = 16> {
    /// `(block, factor, row)` in visit order.
    visits: Vec<(usize, E, u32)>,
    /// Per-block row count; zero outside [`add_to`](Self::add_to).
    counts: Vec<usize>,
    /// Blocks with at least one row, in first-visit order.
    touched: Vec<usize>,
    grouped: Vec<(E, u32)>,
}

impl<E: Field + Unreduced + 'static, const MAX_DIGIT_BASIS: usize> BlockRows<E, MAX_DIGIT_BASIS> {
    fn new(block_count: usize) -> Self {
        Self {
            visits: Vec::new(),
            counts: vec![0; block_count],
            touched: Vec::new(),
            grouped: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, block: usize, factor: E, row: u32) {
        if self.counts[block] == 0 {
            self.touched.push(block);
        }
        self.counts[block] += 1;
        self.visits.push((block, factor, row));
    }

    /// Add every row to its block of `mass`, one call per block, and clear.
    fn add_to(&mut self, mass: &mut WideMass<E, MAX_DIGIT_BASIS>, digits: &[i8]) {
        // Counting sort: `counts` becomes each block's write cursor.
        let mut start = 0;
        for &block in &self.touched {
            let count = self.counts[block];
            self.counts[block] = start;
            start += count;
        }
        self.grouped.clear();
        self.grouped.resize(self.visits.len(), (E::zero(), 0));
        for &(block, factor, row) in &self.visits {
            self.grouped[self.counts[block]] = (factor, row);
            self.counts[block] += 1;
        }
        let mut start = 0;
        for &block in &self.touched {
            let end = self.counts[block];
            for rows in self.grouped[start..end].chunks(mass.max_rows()) {
                mass.add_rows(block, rows, digits);
            }
            self.counts[block] = 0;
            start = end;
        }
        self.visits.clear();
        self.touched.clear();
    }
}

/// Accumulate the range-image inner terms of pairs `pairs` of the folded
/// witness at round `2 + log2(G)`, optionally writing the folded pairs.
///
/// Folded entry `m` is `sum_{i < G} lookups[i][classes[m * G + i]]`, where
/// `lookups[i]` is the two-round quad fold scaled by the equality weight of
/// `i` over the challenges after the first two.
#[allow(clippy::too_many_arguments)]
fn lookup_pairs<E: Field + Unreduced, const G: usize, const SKIP_LINEAR: bool>(
    lookups: &[E],
    class_count: usize,
    classes: &[u16],
    eq_low: &[E],
    eq_high: &[E],
    pairs: std::ops::Range<usize>,
    mut out: Option<&mut [E]>,
) -> [E; 3] {
    let low_mask = eq_low.len() - 1;
    let low_bits = eq_low.len().trailing_zeros();
    let fold_entry = |entry: usize| {
        let entry_classes = &classes[entry * G..entry * G + G];
        let mut value = lookups[usize::from(entry_classes[0])];
        for (offset, &class) in entry_classes.iter().enumerate().skip(1) {
            value += lookups[offset * class_count + usize::from(class)];
        }
        value
    };

    let mut totals = [E::zero(); 3];
    let mut block_start = pairs.start;
    while block_start < pairs.end {
        let high = block_start >> low_bits;
        let block_end = ((high + 1) << low_bits).min(pairs.end);
        let mut inner = ProductNorm::<E, SKIP_LINEAR>::zero();
        for pair in block_start..block_end {
            let w0 = fold_entry(2 * pair);
            let w1 = fold_entry(2 * pair + 1);
            if let Some(out) = out.as_deref_mut() {
                let local = 2 * (pair - pairs.start);
                out[local] = w0;
                out[local + 1] = w1;
            }
            let dw = w1 - w0;
            let e_in = eq_low[pair & low_mask];
            inner.add(w0, dw, e_in);
        }
        let e_out = eq_high[high];
        for (total, inner) in totals.iter_mut().zip(inner.reduce()) {
            *total += e_out * inner;
        }
        block_start = block_end;
    }
    totals
}

impl<E: Field + Ring + Unreduced> CompactQuotientPrefix<E> {
    #[inline]
    pub(super) fn challenges(&self) -> &[E] {
        &self.challenges
    }

    #[inline]
    pub(super) fn last_round(&self) -> usize {
        self.last_round
    }

    #[inline]
    pub(super) fn has_device(&self) -> bool {
        self.device.is_some()
    }

    /// The device after the last prefix round, for the last bind and lane rounds.
    pub(super) fn take_device(&mut self) -> Option<Box<dyn PrefixDevice<E>>> {
        self.device.take()
    }

    /// Relation and structured-linear message of the current round.
    pub(super) fn relation_message(
        &self,
        alpha: &[E],
        linear_terms: &PreparedProverLinearTerms<E>,
    ) -> RoundMessage<E> {
        self.relation_moments.relation_message(alpha, linear_terms)
    }

    /// Range-image message of a round that keeps the witness compact.
    pub(super) fn norm_round<'a>(
        &mut self,
        split_eq: &GruenSplitEq<E>,
        recovery: Option<PreparedLinearQRecovery<'a, E>>,
    ) -> Result<PrefixNormRound<'a, E>, AkitaError> {
        Ok(match (self.challenges.len(), &mut self.device) {
            (0, _) => PrefixNormRound::Polynomial(self.norm_cache.round0_norm_poly()),
            (1, _) => {
                PrefixNormRound::Polynomial(self.norm_cache.round1_norm_poly(self.challenges[0]))
            }
            (_, Some(device)) => {
                let lookups = Self::lookup_table(&self.challenges, &self.quad_fold);
                PrefixNormRound::Terms(device.norm_terms(&lookups, split_eq, recovery)?)
            }
            (2, _) if self.histogram_round2 => PrefixNormRound::Terms(self.round2_norm_terms()),
            (round, _) => {
                PrefixNormRound::Terms(self.lookup_round_terms(round, split_eq, recovery, None))
            }
        })
    }

    /// Materialize the witness folded by every challenge so far and return it
    /// with the range-image message of the last prefix round.
    pub(super) fn materialize<'a>(
        &mut self,
        witness: PackedSignedDigitView<'_>,
        split_eq: &GruenSplitEq<E>,
        recovery: Option<PreparedLinearQRecovery<'a, E>>,
    ) -> Result<(Vec<E>, PrefixNormRound<'a, E>), AkitaError> {
        debug_assert_eq!(self.challenges.len(), self.last_round);
        if let Some(mut device) = self.device.take() {
            let terms = device.norm_terms(
                &Self::lookup_table(&self.challenges, &self.quad_fold),
                split_eq,
                recovery,
            )?;
            return Ok((device.into_values()?, PrefixNormRound::Terms(terms)));
        }
        Ok(match self.last_round {
            1 => {
                let r0 = self.challenges[0];
                let half = (self.b / 2) as i16;
                let lut = CompactPairFoldLut::from_contiguous_range(-half, half - 1, r0);
                (
                    RelationRoundState::<E>::materialize_compact_witness(witness, &lut),
                    PrefixNormRound::Polynomial(self.norm_cache.round1_norm_poly(r0)),
                )
            }
            2 if self.histogram_round2 => (
                cfg_iter!(self.classes)
                    .map(|&class| self.quad_fold[usize::from(class)])
                    .collect(),
                PrefixNormRound::Terms(self.round2_norm_terms()),
            ),
            round => {
                let mut folded = vec![E::zero(); self.classes.len() >> (round - 2)];
                let terms = self.lookup_round_terms(round, split_eq, recovery, Some(&mut folded));
                (folded, PrefixNormRound::Terms(terms))
            }
        })
    }

    /// Round-2 range-image terms from the class histograms.
    ///
    /// The folded witness at a quad is linear in its digits, so the round-2
    /// slope of an even/odd quad pair is the quad fold of their digit
    /// difference.
    fn round2_norm_terms<'a>(&self) -> NormRoundTerms<'a, E> {
        let mut at_zero = E::zero();
        let mut at_one = E::zero();
        for ((&fold, &even), &odd) in self
            .quad_fold
            .iter()
            .zip(&self.even_histogram)
            .zip(&self.odd_histogram)
        {
            let norm = fold * (fold + E::one());
            at_zero += even * norm;
            at_one += odd * norm;
        }

        let radix = delta_radix(self.b);
        let quad_weights = self.quad_weights();
        let digit_terms: [Vec<E>; 4] = std::array::from_fn(|digit| {
            (0..radix)
                .map(|value| quad_weights[digit] * E::from_i64(value as i64 - (self.b as i64 - 1)))
                .collect()
        });
        let mut at_infinity = E::zero();
        // The scan allocates radix^4 entries and never resizes this histogram.
        // Nested chunks expose each complete row directly, without a fallible next().
        debug_assert_eq!(self.delta_histogram.len(), radix.pow(4));
        let delta_plane_len = radix * radix;
        let delta_cube_len = delta_plane_len * radix;
        let cubes = self.delta_histogram.chunks_exact(delta_cube_len);
        for (d3, cube) in digit_terms[3].iter().zip(cubes) {
            for (d2, plane) in digit_terms[2]
                .iter()
                .zip(cube.chunks_exact(delta_plane_len))
            {
                let high = *d3 + *d2;
                for (d1, row) in digit_terms[1].iter().zip(plane.chunks_exact(radix)) {
                    let upper = high + *d1;
                    for (&weight, d0) in row.iter().zip(&digit_terms[0]) {
                        if !weight.is_zero() {
                            let slope = upper + *d0;
                            at_infinity += weight * (slope * slope);
                        }
                    }
                }
            }
        }
        NormRoundTerms::Full([at_zero, at_one - at_zero - at_infinity, at_infinity])
    }

    /// Equality weights of the quad corners `[00, 10, 01, 11]` at `(r0, r1)`.
    fn quad_weights(&self) -> [E; 4] {
        let (r0, r1) = (self.challenges[0], self.challenges[1]);
        let (s0, s1) = (E::one() - r0, E::one() - r1);
        [s0 * s1, r0 * s1, s0 * r1, r0 * r1]
    }

    /// The two-round quad fold scaled by the equality weight of each group
    /// offset over the challenges after the first two, offset major.
    fn lookup_table(challenges: &[E], quad_fold: &[E]) -> Vec<E> {
        EqPolynomial::evals(&challenges[2..])
            .expect("compact prefix challenge count is bounded")
            .iter()
            .flat_map(|&weight| quad_fold.iter().map(move |&fold| weight * fold))
            .collect()
    }

    fn lookup_round_terms<'a>(
        &self,
        round: usize,
        split_eq: &GruenSplitEq<E>,
        recovery: Option<PreparedLinearQRecovery<'a, E>>,
        out: Option<&mut [E]>,
    ) -> NormRoundTerms<'a, E> {
        let totals = match (round, recovery.is_some()) {
            (2, false) => self.lookup_round::<1, false>(split_eq, out),
            (2, true) => self.lookup_round::<1, true>(split_eq, out),
            (3, false) => self.lookup_round::<2, false>(split_eq, out),
            (3, true) => self.lookup_round::<2, true>(split_eq, out),
            (4, false) => self.lookup_round::<4, false>(split_eq, out),
            (4, true) => self.lookup_round::<4, true>(split_eq, out),
            (5, false) => self.lookup_round::<8, false>(split_eq, out),
            (5, true) => self.lookup_round::<8, true>(split_eq, out),
            (6, false) => self.lookup_round::<16, false>(split_eq, out),
            (6, true) => self.lookup_round::<16, true>(split_eq, out),
            _ => unreachable!("compact prefix rounds are capped by MAX_PREFIX_ROUNDS"),
        };
        NormRoundTerms::from_totals(totals, recovery)
    }

    fn lookup_round<const G: usize, const SKIP_LINEAR: bool>(
        &self,
        split_eq: &GruenSplitEq<E>,
        out: Option<&mut [E]>,
    ) -> [E; 3] {
        let class_count = self.quad_fold.len();
        let lookups = Self::lookup_table(&self.challenges, &self.quad_fold);
        debug_assert_eq!(lookups.len(), G * class_count);
        let (eq_low, eq_high) = split_eq.remaining_eq_tables();
        let pair_count = self.classes.len() / (2 * G);
        let task_pairs = pair_count
            .div_ceil(parallel_tasks(TASKS_PER_THREAD))
            .max(MIN_LOOKUP_TASK_PAIRS);
        let run = |task: usize, out: Option<&mut [E]>| {
            let start = task * task_pairs;
            lookup_pairs::<E, G, SKIP_LINEAR>(
                &lookups,
                class_count,
                &self.classes,
                eq_low,
                eq_high,
                start..(start + task_pairs).min(pair_count),
                out,
            )
        };
        let parts: Vec<[E; 3]> = match out {
            Some(out) => cfg_chunks_mut!(out, 2 * task_pairs)
                .enumerate()
                .map(|(task, chunk)| run(task, Some(chunk)))
                .collect(),
            None => cfg_into_iter!(0..pair_count.div_ceil(task_pairs))
                .map(|task| run(task, None))
                .collect(),
        };
        sum_partials(E::zero(), parts)
    }
}

/// A few tasks per worker for load balance.
const TASKS_PER_THREAD: usize = 4;

impl<E: Field + Ring + Unreduced + Fold> CompactQuotientPrefix<E> {
    /// Bind the relation masses and record `r`.
    pub(super) fn bind(&mut self, r: E) {
        self.relation_moments.bind(r);
        self.challenges.push(r);
        if self.challenges.len() == 2 {
            let half = (self.b / 2) as i64;
            let quad_weights = self.quad_weights();
            let digit_terms: [Vec<E>; 4] = std::array::from_fn(|digit| {
                (0..self.b as i64)
                    .map(|value| quad_weights[digit] * E::from_i64(value - half))
                    .collect()
            });
            let mask = self.b - 1;
            self.quad_fold = (0..1usize << (4 * self.digit_bits))
                .map(|class| {
                    (0..4).fold(E::zero(), |sum, digit| {
                        sum + digit_terms[digit][(class >> (self.digit_bits * digit)) & mask]
                    })
                })
                .collect();
        }
    }
}

impl<E: Field + Ring + Unreduced> RelationRangeImageProver<E> {
    #[cfg(test)]
    pub(super) fn compact_quotient_prefix(&self) -> Option<&CompactQuotientPrefix<E>> {
        match &self.phase {
            Phase::CompactPrefix { engine, .. } => Some(engine),
            Phase::Coefficient { .. } | Phase::Lane { .. } | Phase::LaneDevice { .. } => None,
        }
    }
}

impl<E: Field + Ring + Unreduced> RelationRoundState<E> {
    pub(super) fn norm_poly_from_prefix(&self, norm: PrefixNormRound<'_, E>) -> UnivariatePoly<E> {
        match norm {
            PrefixNormRound::Polynomial(poly) => poly,
            PrefixNormRound::Terms(terms) => self.norm_poly_from_terms(terms),
        }
    }

    /// `(combined, range-image)` messages of a compact-prefix round.
    pub(super) fn compact_prefix_round_message(
        &self,
        prefix: &mut CompactQuotientPrefix<E>,
        weights: &RelationWeightFactorization<E>,
    ) -> Result<(RoundMessage<E>, UnivariatePoly<E>), AkitaError> {
        let norm = prefix.norm_round(&self.split_eq, self.split_eq.prepare_linear_q_recovery())?;
        let norm_poly = self.norm_poly_from_prefix(norm);
        let mut message =
            prefix.relation_message(weights.common_alpha_factor(), &self.linear_terms);
        message.add_assign(RoundMessage::from_polynomial(&norm_poly));
        Ok((message, norm_poly))
    }
}

impl<E: Field + Ring + Unreduced + Fold> RelationRoundState<E> {
    /// Bind `r` in a compact-prefix round. The round before the last prefix
    /// round also materializes the folded witness and caches the last prefix
    /// round's message.
    pub(super) fn ingest_compact_prefix_challenge(
        &mut self,
        weights: &mut RelationWeightFactorization<E>,
        engine: &mut CompactQuotientPrefix<E>,
        r: E,
    ) {
        fold_evals_in_place(weights.common_alpha_factor_mut(), r);
        self.split_eq.bind(r);
        self.linear_terms.fold_coefficients(r);
        engine.bind(r);
    }
}
