//! The quadratic weight `ω₂` of a projected-L2 Stage 2, as runs.
//!
//! `ω₂` is each square set's `ρ_σ·χ_σ`, constant on runs of cells, plus on a
//! compressed level the compression check's `ρ_C·ẽq(τ_C, x)` on its
//! support. [`QuadraticRuns`] holds a level's table as uniform runs and
//! explicit cells, zero elsewhere. Binding a variable maps a uniform run to
//! the uniform run of its inner pairs, and only a pair at an odd end of a
//! run, or one with an explicit child, needs its two values; so the explicit
//! cells stay few until the runs themselves are a few cells long.

use akita_algebra::PairFold;
use jolt_field::{Field, Fold};
use std::ops::Range;

/// A piece of a level's table.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Piece<E> {
    /// `value` on every cell of `cells`.
    Uniform { cells: Range<usize>, value: E },
    /// `values[i]` on cell `start + i`.
    Explicit { start: usize, values: Vec<E> },
}

impl<E> Piece<E> {
    fn start(&self) -> usize {
        match self {
            Self::Uniform { cells, .. } => cells.start,
            Self::Explicit { start, .. } => *start,
        }
    }

    fn end(&self) -> usize {
        match self {
            Self::Uniform { cells, .. } => cells.end,
            Self::Explicit { start, values } => start + values.len(),
        }
    }
}

/// A level's `ω₂`: ascending, disjoint, nonempty pieces, zero elsewhere.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct QuadraticRuns<E> {
    pieces: Vec<Piece<E>>,
}

/// One round's pairs of `ω₂`, by ascending, disjoint, nonempty runs of pair
/// indices; a pair outside every run reads zero on both children.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct QuadraticPairs<E> {
    runs: Vec<PairRun<E>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PairRun<E> {
    /// Both children of every pair of `pairs` read `value`.
    Uniform { pairs: Range<usize>, value: E },
    /// `values[i]` holds the children of pair `start + i`.
    Explicit { start: usize, values: Vec<[E; 2]> },
}

impl<E> PairRun<E> {
    fn start(&self) -> usize {
        match self {
            Self::Uniform { pairs, .. } => pairs.start,
            Self::Explicit { start, .. } => *start,
        }
    }

    fn end(&self) -> usize {
        match self {
            Self::Uniform { pairs, .. } => pairs.end,
            Self::Explicit { start, values } => start + values.len(),
        }
    }
}

/// The pairs of a range of pair indices that share one form of `ω₂`.
pub(super) enum PairSegment<'a, E> {
    /// `ω₂` vanishes on both children.
    Zero,
    /// Both children read the value.
    Uniform(E),
    /// The children of each pair, in order.
    Explicit(&'a [[E; 2]]),
}

/// The value of a table at ascending cells, read through its pieces.
struct Cursor<'a, E> {
    pieces: &'a [Piece<E>],
    next: usize,
}

impl<E: Field> Cursor<'_, E> {
    /// The value at `cell`; each call names a cell at or past the last.
    fn value_at(&mut self, cell: usize) -> E {
        while self
            .pieces
            .get(self.next)
            .is_some_and(|piece| piece.end() <= cell)
        {
            self.next += 1;
        }
        match self.pieces.get(self.next) {
            Some(Piece::Uniform { cells, value }) if cells.start <= cell => *value,
            Some(Piece::Explicit { start, values }) if *start <= cell => values[cell - start],
            _ => E::zero(),
        }
    }
}

impl<E: Field + Fold> QuadraticRuns<E> {
    /// The table `Σ_k coefficient_k·χ_{runs_k} + Σ_i explicit_i·χ_{cell_i}`,
    /// for `uniform` runs that may overlap and `explicit` cells in
    /// increasing order.
    pub(super) fn new(uniform: &[(Range<usize>, E)], explicit: &[(usize, E)]) -> Self {
        let mut events: Vec<(usize, E)> = uniform
            .iter()
            .filter(|(run, value)| !run.is_empty() && !value.is_zero())
            .flat_map(|(run, value)| [(run.start, *value), (run.end, -*value)])
            .collect();
        events.sort_unstable_by_key(|&(cell, _)| cell);
        let mut runs: Vec<Piece<E>> = Vec::new();
        let mut level = E::zero();
        let mut events = events.into_iter().peekable();
        while let Some((cell, delta)) = events.next() {
            level += delta;
            while let Some((_, delta)) = events.next_if(|&(next, _)| next == cell) {
                level += delta;
            }
            if let Some(&(next, _)) = events.peek() {
                if !level.is_zero() {
                    runs.push(Piece::Uniform {
                        cells: cell..next,
                        value: level,
                    });
                }
            }
        }
        Self::overlay(runs, explicit)
    }

    /// `runs` with `explicit` added on its cells.
    fn overlay(runs: Vec<Piece<E>>, explicit: &[(usize, E)]) -> Self {
        let mut cells: Vec<(usize, E)> = Vec::with_capacity(explicit.len());
        for &(cell, value) in explicit {
            match cells.last_mut() {
                Some((last, sum)) if *last == cell => *sum += value,
                _ => cells.push((cell, value)),
            }
        }
        let mut pieces = Vec::with_capacity(runs.len() + 1);
        let mut cursor = Cursor {
            pieces: &runs,
            next: 0,
        };
        let mut emitted = 0;
        let mut index = 0;
        while index < cells.len() {
            let start = cells[index].0;
            let mut end = index + 1;
            while end < cells.len() && cells[end].0 == cells[end - 1].0 + 1 {
                end += 1;
            }
            push_uniform(&runs, emitted..start, &mut pieces);
            let values = cells[index..end]
                .iter()
                .map(|&(cell, value)| cursor.value_at(cell) + value)
                .collect::<Vec<_>>();
            emitted = start + values.len();
            pieces.push(Piece::Explicit { start, values });
            index = end;
        }
        push_uniform(&runs, emitted..usize::MAX, &mut pieces);
        Self { pieces }
    }

    /// The value at cell 0, the table's value once every variable is bound.
    pub(super) fn first(&self) -> E {
        Cursor {
            pieces: &self.pieces,
            next: 0,
        }
        .value_at(0)
    }

    /// The table's pairs for the round that binds its lowest variable.
    pub(super) fn pairs(&self) -> QuadraticPairs<E> {
        let mut runs: Vec<PairRun<E>> = Vec::with_capacity(self.pieces.len() + 1);
        let mut cursor = Cursor {
            pieces: &self.pieces,
            next: 0,
        };
        let mut explicit = |pair: usize, runs: &mut Vec<PairRun<E>>| {
            if runs.last().is_some_and(|run| run.end() > pair) {
                return;
            }
            let children = [cursor.value_at(2 * pair), cursor.value_at(2 * pair + 1)];
            match runs.last_mut() {
                Some(PairRun::Explicit { start, values }) if *start + values.len() == pair => {
                    values.push(children);
                }
                _ => runs.push(PairRun::Explicit {
                    start: pair,
                    values: vec![children],
                }),
            }
        };
        for piece in &self.pieces {
            let (start, end) = (piece.start(), piece.end());
            match piece {
                Piece::Uniform { value, .. } => {
                    if start % 2 == 1 {
                        explicit(start / 2, &mut runs);
                    }
                    let inner = start.div_ceil(2)..end / 2;
                    if !inner.is_empty() {
                        runs.push(PairRun::Uniform {
                            pairs: inner,
                            value: *value,
                        });
                    }
                    if end % 2 == 1 {
                        explicit(end / 2, &mut runs);
                    }
                }
                Piece::Explicit { .. } => {
                    for pair in start / 2..end.div_ceil(2) {
                        explicit(pair, &mut runs);
                    }
                }
            }
        }
        QuadraticPairs { runs }
    }
}

/// Push the parts of the uniform `runs` inside `window`.
fn push_uniform<E: Copy>(runs: &[Piece<E>], window: Range<usize>, out: &mut Vec<Piece<E>>) {
    let from = runs.partition_point(|run| run.end() <= window.start);
    for run in &runs[from..] {
        let Piece::Uniform { cells, value } = run else {
            continue;
        };
        if cells.start >= window.end {
            break;
        }
        let clipped = cells.start.max(window.start)..cells.end.min(window.end);
        if !clipped.is_empty() {
            out.push(Piece::Uniform {
                cells: clipped,
                value: *value,
            });
        }
    }
}

impl<E: Field + Fold + 'static> QuadraticPairs<E> {
    /// The next level's table, each pair folded at `challenge`.
    pub(super) fn bind(&self, challenge: E) -> QuadraticRuns<E> {
        let fold = PairFold::new(challenge);
        let mut pieces: Vec<Piece<E>> = Vec::with_capacity(self.runs.len());
        for run in &self.runs {
            match run {
                PairRun::Uniform { pairs, value } => pieces.push(Piece::Uniform {
                    cells: pairs.clone(),
                    value: *value,
                }),
                PairRun::Explicit { start, values } => {
                    // A run that continues the last explicit piece folds
                    // onto its end.
                    let out = match pieces.last_mut() {
                        Some(Piece::Explicit {
                            start: last,
                            values: last_values,
                        }) if *last + last_values.len() == *start => last_values,
                        _ => {
                            pieces.push(Piece::Explicit {
                                start: *start,
                                values: Vec::with_capacity(values.len()),
                            });
                            let Some(Piece::Explicit { values, .. }) = pieces.last_mut() else {
                                unreachable!("an explicit piece was just pushed")
                            };
                            values
                        }
                    };
                    let from = out.len();
                    out.resize(from + values.len(), E::zero());
                    fold.fold_pairs(values.as_flattened(), &mut out[from..]);
                }
            }
        }
        QuadraticRuns { pieces }
    }
}

impl<E: Copy> QuadraticPairs<E> {
    /// Call `visit` on the segments that cover the pairs `window`, in order,
    /// each with its pair range and its form of `ω₂`.
    pub(super) fn for_each_segment(
        &self,
        window: Range<usize>,
        mut visit: impl FnMut(Range<usize>, PairSegment<'_, E>),
    ) {
        let mut at = window.start;
        let first = self.runs.partition_point(|run| run.end() <= at);
        for run in &self.runs[first..] {
            if at >= window.end {
                return;
            }
            let (start, end) = (run.start().max(at), run.end().min(window.end));
            if start >= window.end {
                break;
            }
            if at < start {
                visit(at..start, PairSegment::Zero);
            }
            match run {
                PairRun::Uniform { value, .. } => visit(start..end, PairSegment::Uniform(*value)),
                PairRun::Explicit {
                    start: first,
                    values,
                } => visit(
                    start..end,
                    PairSegment::Explicit(&values[start - first..end - first]),
                ),
            }
            at = end;
        }
        if at < window.end {
            visit(at..window.end, PairSegment::Zero);
        }
    }
}

#[cfg(test)]
#[path = "quadratic_tests.rs"]
mod tests;
