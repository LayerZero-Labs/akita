//! The round kernels of a projected-L2 Stage 2.
//!
//! With `L = ω₁ + ω₂` the summand `ω₀ + ω₁·w + ω₂·w(w + 1)` is
//! `ω₀ + L·w + ω₂·w²`. On a pair whose tables are `f(t) = f₀ + t·Δf`, the
//! round message gathers in monomial form: `ω₀` adds only its value at
//! zero, since the claim fixes the linear coefficient; `L·w` adds `l₀·w₀`
//! and `Δl·Δw`; and on a pair where `ω₂` is one value `q` on both children,
//! `q·w²` adds `q·w₀²` and `q·Δw²`. A run of such pairs therefore sums `w₀²`
//! and `Δw²` once and multiplies by `q` once. Only a pair whose children
//! differ in `ω₂` adds a cubic coefficient.
//!
//! Every bind writes the next level's tables and gathers the next round's
//! sums from them in the same pass, while they are in cache.

use super::quadratic::{PairSegment, QuadraticPairs};
use crate::opaque::sumcheck::relation_range_image::ProductSum;
use crate::sources::witness_coeffs::CoeffView;
use akita_algebra::PairFold;
use akita_error::AkitaError;
use akita_sumcheck::{fold_small_pair, CompactPairFoldLut};
use jolt_field::solinas::parallel::*;
use jolt_field::{Field, Fold, Ring, Unreduced, Zero};
use std::ops::{Add, Range};

/// Next-level pairs per task of a bind.
const BIND_TASK_PAIRS: usize = 1 << 10;

/// The dense part of a round's message in monomial form: the constant,
/// quadratic and cubic coefficients. The linear coefficient follows from
/// the round's claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DenseSums<E> {
    pub(super) constant: E,
    pub(super) quadratic: E,
    pub(super) cubic: E,
}

impl<E: Field> Add for DenseSums<E> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            constant: self.constant + other.constant,
            quadratic: self.quadratic + other.quadratic,
            cubic: self.cubic + other.cubic,
        }
    }
}

impl<E: Field> DenseSums<E> {
    pub(super) fn zero() -> Self {
        Self {
            constant: E::zero(),
            quadratic: E::zero(),
            cubic: E::zero(),
        }
    }

    /// `q(t)·w(t)²` on one pair, with `q` and `w` the children.
    #[inline]
    fn add_quadratic_pair(&mut self, [q0, q1]: [E; 2], [w0, w1]: [E; 2]) {
        let (dq, dw) = (q1 - q0, w1 - w0);
        let (square, cross, slope) = (w0.square(), w0 * dw, dw.square());
        self.constant += q0 * square;
        let cross = dq * cross;
        self.quadratic += q0 * slope + cross + cross;
        self.cubic += dq * slope;
    }
}

/// [`DenseSums`] of the pairs `pairs` of bound field tables `w` and `l`,
/// which hold the pairs' children from the first pair of `pairs` on.
pub(super) fn field_pair_sums<E: Field + Unreduced>(
    w: &[E],
    l: &[E],
    pairs: Range<usize>,
    quadratic: &QuadraticPairs<E>,
) -> DenseSums<E> {
    let first = pairs.start;
    let (mut constant, mut slope) = (ProductSum::<E>::zero(), ProductSum::<E>::zero());
    let mut sums = DenseSums::zero();
    quadratic.for_each_segment(pairs, |segment, form| {
        let cells = 2 * (segment.start - first)..2 * (segment.end - first);
        let (w, l) = (&w[cells.clone()], &l[cells]);
        match form {
            PairSegment::Zero => {
                for (w, l) in w.chunks_exact(2).zip(l.chunks_exact(2)) {
                    constant.add(l[0], w[0]);
                    slope.add(l[1] - l[0], w[1] - w[0]);
                }
            }
            PairSegment::Uniform(q) => {
                let (mut square, mut slope_square) = (ProductSum::zero(), ProductSum::zero());
                for (w, l) in w.chunks_exact(2).zip(l.chunks_exact(2)) {
                    let dw = w[1] - w[0];
                    constant.add(l[0], w[0]);
                    slope.add(l[1] - l[0], dw);
                    square.add(w[0], w[0]);
                    slope_square.add(dw, dw);
                }
                sums.constant += q * square.finish();
                sums.quadratic += q * slope_square.finish();
            }
            PairSegment::Explicit(children) => {
                for ((w, l), &q) in w.chunks_exact(2).zip(l.chunks_exact(2)).zip(children) {
                    constant.add(l[0], w[0]);
                    slope.add(l[1] - l[0], w[1] - w[0]);
                    sums.add_quadratic_pair(q, [w[0], w[1]]);
                }
            }
        }
    });
    sums.constant += constant.finish();
    sums.quadratic += slope.finish();
    sums
}

/// `2^15`, which lifts an `i16` cell to a nonnegative `u64`.
const CELL_OFFSET: i32 = 1 << 15;

/// `2^16`, which lifts a difference of two `i16` cells to a nonnegative
/// `u64`.
const SLOPE_OFFSET: i32 = 1 << 16;

/// [`DenseSums`] of the pairs `pairs` of a compact witness `w`, as `i32`
/// cells, and a field table `l`, both holding the pairs' children from the
/// first pair of `pairs` on.
///
/// `l·w` lifts each cell by [`CELL_OFFSET`] and each slope by
/// [`SLOPE_OFFSET`] and subtracts the lift once, so every product is a
/// field element times a nonnegative small integer; the squares are
/// integers, exact below `2^63` for the fill's windows.
pub(super) fn compact_pair_sums<E: Field + Unreduced>(
    w: &[i32],
    l: &[E],
    pairs: Range<usize>,
    quadratic: &QuadraticPairs<E>,
) -> DenseSums<E> {
    let first = pairs.start;
    let lift = |value: i32, offset: i32| u64::from((value + offset).unsigned_abs());
    let mut constant: E::SmallProduct = Zero::zero();
    let mut slope: E::SmallProduct = Zero::zero();
    let (mut even_sum, mut slope_sum) = (E::zero(), E::zero());
    let mut sums = DenseSums::zero();
    quadratic.for_each_segment(pairs, |segment, form| {
        let cells = 2 * (segment.start - first)..2 * (segment.end - first);
        let (w, l) = (&w[cells.clone()], &l[cells]);
        let mut squares = [0u64; 2];
        for (w, l) in w.chunks_exact(2).zip(l.chunks_exact(2)) {
            let (dw, dl) = (w[1] - w[0], l[1] - l[0]);
            constant += l[0].mul_u64_unreduced(lift(w[0], CELL_OFFSET));
            slope += dl.mul_u64_unreduced(lift(dw, SLOPE_OFFSET));
            even_sum += l[0];
            slope_sum += dl;
            if let PairSegment::Uniform(_) = form {
                let (even, dw) = (i64::from(w[0]), i64::from(dw));
                squares[0] += (even * even).unsigned_abs();
                squares[1] += (dw * dw).unsigned_abs();
            }
        }
        match form {
            PairSegment::Zero => {}
            PairSegment::Uniform(q) => {
                sums.constant += q * E::from_u64(squares[0]);
                sums.quadratic += q * E::from_u64(squares[1]);
            }
            PairSegment::Explicit(children) => {
                for (w, &q) in w.chunks_exact(2).zip(children) {
                    let w = [w[0], w[1]].map(|cell| E::from_i64(i64::from(cell)));
                    sums.add_quadratic_pair(q, w);
                }
            }
        }
    });
    sums.constant += E::reduce_small_product(constant)
        - even_sum * E::from_u64(CELL_OFFSET.unsigned_abs().into());
    sums.quadratic += E::reduce_small_product(slope)
        - slope_sum * E::from_u64(SLOPE_OFFSET.unsigned_abs().into());
    sums
}

/// A witness level that a bind folds: each output is the fold of two
/// consecutive cells.
pub(super) trait WitnessFold<E>: Sync {
    /// `out[i]` is the fold of cells `start + 2i` and `start + 2i + 1`,
    /// zero past the witness.
    ///
    /// # Errors
    ///
    /// Returns the store's error when it refuses a read.
    fn fold_into(&self, start: usize, out: &mut [E]) -> Result<(), AkitaError>;
}

/// A bound field table and the fold of the challenge it binds.
pub(super) struct FieldFold<'a, E: Fold> {
    pub(super) values: &'a [E],
    pub(super) fold: PairFold<E>,
}

impl<E: Field + Fold + Unreduced + 'static> WitnessFold<E> for FieldFold<'_, E> {
    #[inline]
    fn fold_into(&self, start: usize, out: &mut [E]) -> Result<(), AkitaError> {
        let input = self
            .values
            .get(start..start + 2 * out.len())
            .ok_or_else(|| AkitaError::Internal("a bound table ends before its fold".into()))?;
        self.fold.fold_pairs(input, out);
        Ok(())
    }
}

/// Cells per range a [`CompactFold`] reads from its store at once.
const COMPACT_READ: usize = 4 * BIND_TASK_PAIRS;

/// The witness store before its first or second bind, folded through a
/// lookup table when its cells span few values.
///
/// Before the second bind a level-1 cell is the first fold of two stored
/// cells, so the store stands for the first-bound witness without a table
/// of its own.
pub(super) struct CompactFold<S, E: Fold> {
    view: S,
    folder: CompactFolder<E>,
    /// The fold of the second variable's challenge, once the first is
    /// bound.
    second: Option<PairFold<E>>,
}

enum CompactFolder<E: Field> {
    Table(CompactPairFoldLut<E>),
    Direct(E),
}

/// The most distinct cell values a [`CompactFold`] tabulates.
///
/// [`CoeffView::first_bind`] folds a whole store once and tabulates every
/// packed store, up to 256 values (a 1 MiB table). This fold runs inside
/// the first and second binds' passes, whose other tables stream through
/// the same caches, so it tabulates only ranges whose table stays within
/// 64 KiB and folds wider stores directly.
const LUT_MAX_VALUES: u16 = 64;

impl<S: CoeffView, E: Field + Ring + Unreduced + Fold + 'static> CompactFold<S, E> {
    /// The store's first bind at `first`.
    pub(super) fn new(view: S, first: E) -> Self {
        let extrema = view.extrema();
        let (low, high) = (extrema.negative_abs_max(), extrema.positive_max());
        let folder = match (i16::try_from(low), i16::try_from(high)) {
            (Ok(low), Ok(high)) if low.unsigned_abs() + high.unsigned_abs() < LUT_MAX_VALUES => {
                CompactFolder::Table(CompactPairFoldLut::from_contiguous_range(-low, high, first))
            }
            _ => CompactFolder::Direct(first),
        };
        Self {
            view,
            folder,
            second: None,
        }
    }

    /// The store's second bind at `second`, after its first at `first`.
    pub(super) fn second(view: S, first: E, second: E) -> Self {
        Self {
            second: Some(PairFold::new(second)),
            ..Self::new(view, first)
        }
    }

    /// The first-bound cell of stored cells `even` and `odd`.
    #[inline]
    fn first_fold(&self, even: i16, odd: i16) -> E {
        match &self.folder {
            CompactFolder::Table(table) => table.fold(even, odd),
            CompactFolder::Direct(challenge) => fold_small_pair(even, odd, *challenge),
        }
    }
}

impl<S: CoeffView, E: Field + Ring + Unreduced + Fold + 'static> WitnessFold<E>
    for CompactFold<S, E>
{
    fn fold_into(&self, start: usize, out: &mut [E]) -> Result<(), AkitaError> {
        // Stored cells per output, and the first stored cell.
        let (per, first) = match self.second {
            Some(_) => (4, 2 * start),
            None => (2, start),
        };
        let mut cells = [S::Coeff::default(); COMPACT_READ];
        // The first-bound cells of a block, which the second bind folds.
        let mut bound = match self.second {
            Some(_) => vec![E::zero(); COMPACT_READ / 2],
            None => Vec::new(),
        };
        for (block, out) in out.chunks_mut(COMPACT_READ / per).enumerate() {
            let first = first + block * COMPACT_READ;
            let live = self.view.len().saturating_sub(first).min(per * out.len());
            let cells = &mut cells[..per * out.len()];
            cells[live..].fill(S::Coeff::default());
            // A range past the store reads no cell: the store refuses a
            // read that starts past its end.
            if live > 0 {
                self.view.read_range(first, &mut cells[..live])?;
            }
            let fold = |pair: &[S::Coeff]| self.first_fold(pair[0].into(), pair[1].into());
            match &self.second {
                None => {
                    for (slot, pair) in out.iter_mut().zip(cells.chunks_exact(2)) {
                        *slot = fold(pair);
                    }
                }
                Some(second) => {
                    let bound = &mut bound[..2 * out.len()];
                    for (slot, pair) in bound.iter_mut().zip(cells.chunks_exact(2)) {
                        *slot = fold(pair);
                    }
                    second.fold_pairs(bound, out);
                }
            }
        }
        Ok(())
    }
}

/// The outputs of one bind: the next level's witness and, on a shifted
/// level, `ω₀`, each over the cells it computes, and the count of `L` cells
/// it computes, which the bind writes over the first cells of `L`'s table.
/// Without a witness table the bind folds the witness for the next round's
/// sums alone.
pub(super) struct BindOutputs<'a, E> {
    pub(super) witness: Option<&'a mut [E]>,
    pub(super) linear: usize,
    pub(super) public: Option<&'a mut [E]>,
}

/// Bind one variable at `challenge`: fold the witness and `public` into
/// `outputs`, fold `linear` in place into its first `outputs.linear` cells
/// and, when the next round has `next` pairs of `ω₂`, gather its
/// [`DenseSums`] from the outputs in the same pass, with `ω₀`'s value at
/// zero added to the constant.
///
/// Each output holds the next level's cells up to an even count, and each
/// input table the two children of every output cell.
///
/// `L` folds in waves of tasks so that it needs no second table: task `k`
/// reads cells `2kT..2(k + 1)T` and writes `kT..(k + 1)T`, where `T` is the
/// cells a task writes. Task 0 runs first, then tasks `2^j..2^{j + 1}` for
/// `j = 0, 1, ..`: a wave writes below `2^{j + 1} T`, where the cells it
/// reads begin, and the tasks it overwrites all ran in earlier waves. Each
/// task folds straight into its cells; task 0 reads a copy of its input.
///
/// # Errors
///
/// Returns the witness's error when its store refuses a read. `linear` is
/// then partly folded, and the caller must discard the prover.
pub(super) fn bind_and_sum<E, W>(
    witness: &W,
    linear: &mut [E],
    public: Option<&[E]>,
    challenge: E,
    outputs: BindOutputs<'_, E>,
    next: Option<&QuadraticPairs<E>>,
) -> Result<DenseSums<E>, AkitaError>
where
    E: Field + Unreduced + Fold + 'static,
    W: WitnessFold<E>,
{
    let BindOutputs {
        witness: witness_outputs,
        linear: cells,
        public: public_outputs,
    } = outputs;
    let public_fits = match (public, &public_outputs) {
        (Some(public), Some(out)) => out.len() <= cells && 2 * out.len() <= public.len(),
        (None, None) => true,
        _ => false,
    };
    if witness_outputs
        .as_ref()
        .is_some_and(|out| out.len() != cells)
        || linear.len() < 2 * cells
        || !public_fits
    {
        return Err(AkitaError::Internal(
            "projected L2 Stage 2 bind tables differ in length".into(),
        ));
    }
    let fold = PairFold::new(challenge);
    let task = 2 * BIND_TASK_PAIRS;
    let tasks = cells.div_ceil(task);
    let mut witness_tasks = task_slices(witness_outputs, task, tasks).into_iter();
    let mut public_tasks = task_slices(public_outputs, task, tasks).into_iter();
    // One task: its `L` cells from `input`, and the next round's sums.
    let run = |index: usize,
               input: &[E],
               linear_out: &mut [E],
               witness_out: Option<&mut [E]>,
               public_out: Option<&mut [E]>|
     -> Result<DenseSums<E>, AkitaError> {
        let start = index * task;
        let mut scratch = Vec::new();
        let witness_out = match witness_out {
            Some(out) => out,
            None => {
                scratch.resize(linear_out.len(), E::zero());
                scratch.as_mut_slice()
            }
        };
        witness.fold_into(2 * start, witness_out)?;
        fold.fold_pairs(input, linear_out);
        let mut sums = DenseSums::zero();
        if let (Some(public_out), Some(public)) = (public_out, public) {
            fold.fold_pairs(&public[2 * start..], public_out);
            if next.is_some() {
                sums.constant = public_out.iter().step_by(2).copied().sum();
            }
        }
        if let Some(next) = next {
            let pairs = start / 2..(start + linear_out.len()) / 2;
            sums = sums + field_pair_sums(witness_out, linear_out, pairs, next);
        }
        Ok(sums)
    };
    let mut total = DenseSums::zero();
    let mut wave = 0..tasks.min(1);
    while !wave.is_empty() {
        let (head, tail) = linear.split_at_mut(2 * wave.start * task);
        let written = wave.start * task..(wave.end * task).min(cells);
        let first_input;
        let jobs: Vec<(usize, &[E], &mut [E])> = if wave.start == 0 {
            // Task 0 reads the cells it writes, so it reads a copy of them.
            first_input = tail[..2 * written.len()].to_vec();
            vec![(0, first_input.as_slice(), &mut tail[..written.len()])]
        } else {
            wave.clone()
                .zip(tail.chunks(2 * task))
                .zip(head[written].chunks_mut(task))
                .map(|((index, input), out)| (index, input, out))
                .collect()
        };
        let jobs: Vec<_> = jobs
            .into_iter()
            .zip(witness_tasks.by_ref())
            .zip(public_tasks.by_ref())
            .collect();
        let partials = cfg_into_iter!(jobs)
            .map(|(((index, input, out), witness_out), public_out)| {
                run(index, input, out, witness_out, public_out)
            })
            .collect::<Result<Vec<_>, AkitaError>>()?;
        total = partials.into_iter().fold(total, Add::add);
        wave = wave.end..(2 * wave.end).min(tasks);
    }
    Ok(total)
}

/// `outputs` in slices of `task` cells, one per task of `tasks`, `None`
/// past its end or without it.
fn task_slices<E>(outputs: Option<&mut [E]>, task: usize, tasks: usize) -> Vec<Option<&mut [E]>> {
    match outputs {
        Some(outputs) => outputs
            .chunks_mut(task)
            .map(Some)
            .chain(std::iter::repeat_with(|| None))
            .take(tasks)
            .collect(),
        None => (0..tasks).map(|_| None).collect(),
    }
}

#[cfg(test)]
#[path = "rounds_tests.rs"]
mod tests;
