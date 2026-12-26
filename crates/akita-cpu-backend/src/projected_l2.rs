//! CPU kernels of the projected L2 norm check (#538).
//!
//! A projected-L2 level bounds its response, opening and inner-image cells by
//! a random integer projection of each part `P_j` and the exact square sum of
//! each square set `σ` (`specs/projected-l2-norm-check.md`). These kernels
//! compute the prover's side from the next witness's coefficient store:
//!
//! - [`project_segments`]: every part's image `y_j = Π_j·w_j` and every square
//!   sum `S_σ = Σ_{i∈σ} w_i²`, in one streamed pass per part;
//! - [`add_square_set_weights`]: `Σ_σ c_σ·χ_σ` on a window of the Stage 2
//!   domain, which gives the square terms' weights;
//! - [`add_projection_weights`]: `Π_jᵀλ_j` on the cells of `P_j` in a
//!   window, streamed from the sampled cores without materializing `Π_j`;
//! - [`ProjectionBoundary`]: the round-by-round corrections that turn the
//!   merged table `χ_{P_j}·v_j` into the product `χ̃_{P_j}·ṽ_j` the verifier
//!   evaluates, on the pairs that straddle a boundary of `P_j`.
//!
//! The kernels trust the partition and plane alignment that
//! `FoldProofShape::derive` checks on the shape.

mod boundary;
mod project;
mod weights;

pub use boundary::{ProjectionBoundary, StraddlingPair};
pub use project::project_segments;
pub use weights::{add_projection_weights, add_square_set_weights};

use akita_error::AkitaError;
use akita_params::{ProjectedL2Shape, SquareSetCells};
use std::ops::Range;

/// The cells of one part `P_j`: the union of its square sets, as ascending
/// maximal runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartCells {
    runs: Vec<Range<usize>>,
    domain_len: usize,
}

impl PartCells {
    /// The cells of part `part` of `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when `part` is out of range.
    pub fn new(shape: &ProjectedL2Shape, part: usize) -> Result<Self, AkitaError> {
        if part >= shape.parts().len() {
            return Err(AkitaError::InvalidInput(format!(
                "part {part} of a level with {} parts",
                shape.parts().len()
            )));
        }
        let domain_len = 1usize << shape.domain_vars();
        let mut cells: Vec<_> = shape
            .square_sets()
            .iter()
            .zip(shape.square_set_cells())
            .filter(|(set, _)| set.part() == part)
            .flat_map(|(_, cells)| runs(&cells, 0..domain_len).collect::<Vec<_>>())
            .collect();
        cells.sort_unstable_by_key(|run| run.start);
        let mut merged: Vec<Range<usize>> = Vec::with_capacity(cells.len());
        for run in cells {
            match merged.last_mut() {
                Some(last) if run.start <= last.end => last.end = last.end.max(run.end),
                _ => merged.push(run),
            }
        }
        Ok(Self {
            runs: merged,
            domain_len,
        })
    }

    /// The runs, ascending and separated by at least one cell.
    #[must_use]
    pub fn runs(&self) -> &[Range<usize>] {
        &self.runs
    }

    /// `2^ν`, the length of the Stage 2 domain.
    #[must_use]
    pub const fn domain_len(&self) -> usize {
        self.domain_len
    }

    /// Whether `cell` lies in the part.
    fn contains(&self, cell: usize) -> bool {
        let next = self.runs.partition_point(|run| run.start <= cell);
        next > 0 && self.runs[next - 1].end > cell
    }

    /// Whether any cell of `window` lies in the part.
    fn overlaps(&self, window: Range<usize>) -> bool {
        self.within(window).next().is_some()
    }

    /// The runs clipped to `window`, ascending and nonempty.
    fn within(&self, window: Range<usize>) -> impl Iterator<Item = Range<usize>> + '_ {
        let first = self.runs.partition_point(|run| run.end <= window.start);
        self.runs[first..]
            .iter()
            .take_while(move |run| run.start < window.end)
            .map(move |run| run.start.max(window.start)..run.end.min(window.end))
    }
}

/// The cells of `set` inside `window`, as ascending disjoint runs.
fn runs(set: &SquareSetCells, window: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    // An interval is one block, its span; a plane is one ring element of
    // every `δ` along its span.
    let (span, offset, len, period) = match set {
        SquareSetCells::Interval(span) => (span.clone(), 0, span.len(), span.len()),
        SquareSetCells::Plane {
            span,
            plane,
            planes,
        } => (
            span.clone(),
            plane * planes.width(),
            planes.width(),
            planes.count() * planes.width(),
        ),
    };
    let (lo, hi) = (window.start.max(span.start), window.end.min(span.end));
    let period = period.max(1);
    let first = lo.saturating_sub(span.start + offset) / period;
    (first..)
        .map(move |block| {
            let start = span.start + offset + block * period;
            start.max(lo)..(start + len).min(hi)
        })
        .take_while(move |run| run.start < hi)
        .filter(|run| !run.is_empty())
}
