//! CPU kernels of the projected L2 norm check (#538).
//!
//! A projected-L2 level bounds its response, opening and inner-image cells by
//! a random integer projection of each part `P_j` and the exact square sum of
//! each square set `σ` (`specs/projected-l2-norm-check.md`). These kernels
//! compute the prover's side from the packed next witness:
//!
//! - [`project_segments`]: every part's image `y_j = Π_j·w_j` and every square
//!   sum `S_σ = Σ_{i∈σ} w_i²`, in one streamed pass per part;
//! - [`add_square_set_weights`]: `Σ_σ c_σ·χ_σ` on a window of the Stage 2
//!   domain, which gives the square terms' weights and each part's indicator
//!   `χ_{P_j}`;
//! - [`fill_projection_transpose`]: `Π_jᵀλ_j` on a window, streamed from the
//!   sampled cores without materializing `Π_j`.
//!
//! The kernels trust the partition and plane alignment that
//! `FoldProofShape::derive` checks on the shape.

mod project;
mod weights;

pub use project::project_segments;
pub use weights::{add_square_set_weights, fill_projection_transpose};

use akita_params::SquareSetCells;
use std::ops::Range;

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
