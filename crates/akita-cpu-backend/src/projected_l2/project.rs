//! Images and exact square sums of a projected-L2 level.

use super::runs;
use crate::sources::packed_digits::{PackedSignedDigitView, PackedSignedDigits};
use akita_error::AkitaError;
use akita_params::{ProjectedL2Shape, ProjectedSquareSet, SquareSetCells};
use akita_projection::{Projection, ProjectionImage, ProjectionInput};
use akita_types::ProjectedL2Message;
use std::ops::Range;

/// Cells decoded per packed read.
const DECODE_CHUNK: usize = 256;

/// Compute a projected-L2 level's message: every part's image
/// `y_j = Π_j·w_j` and every square set's exact square sum, in shape order.
///
/// `projections[j]` is part `j`'s projection, sampled from its seed with the
/// plan [`ProjectedL2Shape::projection_plan`] selects. Each part is one
/// streamed pass over its cells of `digits`: layer 0 of the projection reads
/// them a few fibers at a time, and the same read folds them into the square
/// sums, so no part-sized copy exists. The projection rejects a cell above
/// the part's bound `X_j`, which keeps every accumulator exact.
///
/// Returns `None` when an image fails its plan's acceptance check: the fold
/// attempt aborts and the prover retries at the next nonce. A returned message
/// passes every check of the verifier's decode.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] when the projections do not match the
/// shape's parts, a cell exceeds its part's bound, a square sum exceeds its
/// cap, or the response norm the sums bound exceeds `cap_Z2`
/// ([`ProjectedL2Shape::check_response_norm`]), which the fold's response
/// acceptance rules out, and [`AkitaError::InvalidSize`] when a square set
/// ends past the witness.
pub fn project_segments(
    digits: &PackedSignedDigits,
    shape: &ProjectedL2Shape,
    projections: &[Projection],
) -> Result<Option<ProjectedL2Message>, AkitaError> {
    if projections.len() != shape.parts().len() {
        return Err(AkitaError::InvalidInput(format!(
            "{} projections for {} projected parts",
            projections.len(),
            shape.parts().len()
        )));
    }
    let mut images = Vec::with_capacity(projections.len());
    let mut square_sums = vec![0u128; shape.square_sets().len()];
    for (part, projection) in projections.iter().enumerate() {
        let plan = shape.projection_plan(part)?;
        if projection.plan() != plan {
            return Err(AkitaError::InvalidInput(format!(
                "projection of part {part} was not sampled for its plan"
            )));
        }
        let cells = PartReader::new(digits.view(), shape, part)?;
        let (y, sums) = projection.project_input(&cells)?;
        for ((set_index, set, _), sum) in cells.sets.iter().zip(sums) {
            if sum > set.cap() {
                return Err(AkitaError::InvalidInput(format!(
                    "square set {set_index} sums to {sum}, above its cap {}",
                    set.cap()
                )));
            }
            square_sums[*set_index] = sum;
        }
        let image = ProjectionImage::new(y);
        if image.verify(&plan).is_err() {
            return Ok(None);
        }
        images.push(image);
    }
    shape
        .check_response_norm(&square_sums)
        .map_err(|error| match error {
            AkitaError::InvalidProof => AkitaError::InvalidInput(
                "the response norm the square sums bound exceeds cap_Z2".into(),
            ),
            other => other,
        })?;
    Ok(Some(ProjectedL2Message {
        images,
        square_sums,
    }))
}

/// The cells of one projected part, summarized by the square sum of each of
/// its square sets. [`ProjectionInput::read`] holds the kernel's only access
/// to the witness store.
struct PartReader<'a> {
    digits: PackedSignedDigitView<'a>,
    /// The part's square sets with their shape indices and cells, in shape
    /// order.
    sets: Vec<(usize, &'a ProjectedSquareSet, SquareSetCells)>,
    support: Range<usize>,
}

impl<'a> PartReader<'a> {
    fn new(
        digits: PackedSignedDigitView<'a>,
        shape: &'a ProjectedL2Shape,
        part: usize,
    ) -> Result<Self, AkitaError> {
        let sets: Vec<_> = shape
            .square_sets()
            .iter()
            .zip(shape.square_set_cells())
            .enumerate()
            .filter(|(_, (set, _))| set.part() == part)
            .map(|(index, (set, cells))| (index, set, cells))
            .collect();
        let support = sets
            .iter()
            .map(|(_, set, _)| set.span())
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
            .unwrap_or(0..0);
        if support.end > digits.len() {
            return Err(AkitaError::InvalidSize {
                expected: digits.len(),
                actual: support.end,
            });
        }
        Ok(Self {
            digits,
            sets,
            support,
        })
    }
}

impl ProjectionInput for PartReader<'_> {
    type Summary = Vec<u128>;

    fn support(&self) -> Range<usize> {
        self.support.clone()
    }

    fn empty_summary(&self) -> Vec<u128> {
        vec![0; self.sets.len()]
    }

    fn read(&self, start: usize, out: &mut [i32], sums: &mut Vec<u128>) -> Result<u32, AkitaError> {
        out.fill(0);
        let window = start..start + out.len();
        let mut digits = [0i8; DECODE_CHUNK];
        let mut max_abs = 0u32;
        for ((_, _, set), sum) in self.sets.iter().zip(sums.iter_mut()) {
            for run in runs(set, window.clone()) {
                let cells = &mut out[run.start - start..run.end - start];
                for (offset, cells) in (run.start..)
                    .step_by(DECODE_CHUNK)
                    .zip(cells.chunks_mut(DECODE_CHUNK))
                {
                    let digits = &mut digits[..cells.len()];
                    self.digits.decode_range(offset, digits)?;
                    // At most 256 squares of at most 2^14 each.
                    let mut chunk_sum = 0u32;
                    for (cell, &digit) in cells.iter_mut().zip(digits.iter()) {
                        let magnitude = u32::from(digit.unsigned_abs());
                        max_abs = max_abs.max(magnitude);
                        chunk_sum += magnitude * magnitude;
                        *cell = i32::from(digit);
                    }
                    *sum += u128::from(chunk_sum);
                }
            }
        }
        Ok(max_abs)
    }

    fn merge(&self, sums: &mut Vec<u128>, other: Vec<u128>) {
        for (sum, other) in sums.iter_mut().zip(other) {
            *sum += other;
        }
    }
}
