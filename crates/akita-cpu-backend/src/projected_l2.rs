//! CPU kernels of the projected L2 norm check (#538).
//!
//! A projected-L2 level bounds its response, opening and inner-image cells by
//! a random integer projection of each part `P_j` and the exact square sum of
//! each square set `σ` (`specs/projected-l2-norm-check.md`). These kernels
//! compute the prover's side from the next witness's coefficient store:
//!
//! - [`project_parts`]: every part's image `y_j = Π_j·w_j` and every square
//!   sum `S_σ = Σ_{i∈σ} w_i²`, in one streamed pass per part;
//! - [`add_square_set_weights`]: `Σ_σ c_σ·χ_σ` on a window of the Stage 2
//!   domain, which gives the square-set terms' weights;
//! - [`add_projection_window`]: `Π_jᵀλ_j` on the cells of `P_j` in a
//!   window, streamed from the sampled cores without materializing `Π_j`;
//! - [`ProjectionBoundary`]: the round-by-round corrections that turn the
//!   merged table `χ_{P_j}·v_j` into the product `χ̃_{P_j}·ṽ_j` the verifier
//!   evaluates, on the pairs that straddle a boundary of `P_j`;
//! - [`shift_field_planes`]: the top-carry shift of a field segment's digits.
//!
//! The kernels trust the partition and plane alignment that
//! `FoldProofShape::derive` checks on the shape.

mod boundary;
mod field_shift;
mod project;
mod weights;

pub use boundary::{ProjectionBoundary, StraddlingPair};
pub use field_shift::shift_field_planes;
pub use project::project_parts;
pub use weights::{add_projection_window, add_square_set_weights};

/// Cells per window of the Stage 2 round-0 fill, which adds each part's
/// projection weights through one evaluator per part for each Rayon job.
pub const FILL_WINDOW: usize = 1 << 13;

use akita_error::AkitaError;
use akita_params::ProjectedL2Shape;
use std::ops::Range;

/// The cells of one part `P_j`: the union of its square sets, as ascending
/// maximal runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartCells {
    runs: Vec<Range<usize>>,
    domain_vars: usize,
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
        let domain_vars = shape.domain_vars();
        let mut cells: Vec<_> = shape
            .square_sets()
            .iter()
            .zip(shape.square_set_cells())
            .filter(|(set, _)| set.part() == part)
            .flat_map(|(_, cells)| cells.runs(0..1 << domain_vars).collect::<Vec<_>>())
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
            domain_vars,
        })
    }

    /// The runs, ascending and separated by at least one cell.
    #[must_use]
    pub fn runs(&self) -> &[Range<usize>] {
        &self.runs
    }

    /// `ν`, the variables of the Stage 2 domain.
    #[must_use]
    pub const fn domain_vars(&self) -> usize {
        self.domain_vars
    }

    /// `2^ν`, the length of the Stage 2 domain.
    #[must_use]
    pub const fn domain_len(&self) -> usize {
        1 << self.domain_vars
    }

    /// Whether `cell` lies in the part.
    fn contains(&self, cell: usize) -> bool {
        let next = self.runs.partition_point(|run| run.start <= cell);
        next > 0 && self.runs[next - 1].end > cell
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
