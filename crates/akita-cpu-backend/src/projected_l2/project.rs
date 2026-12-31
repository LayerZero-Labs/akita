//! Images and exact square sums of a projected-L2 level.

use crate::sources::witness_coeffs::{CoeffKernel, CoeffView, WitnessCoeffs};
use akita_error::AkitaError;
use akita_params::{ProjectedL2Shape, ProjectedSquareSet, ShiftedResponseSums, SquareSetCells};
use akita_projection::{Projection, ProjectionImage, ProjectionInput};
use akita_types::ProjectedL2Message;
use std::ops::{AddAssign, Range};

/// Cells decoded per packed read.
const DECODE_CHUNK: usize = 256;

/// Compute a projected-L2 level's message: every part's image
/// `y_j = Π_j·w_j` and every square set's exact square sum, in shape order,
/// and on a level that shifts its response by `shift` every plane's linear
/// sum.
///
/// `coeffs` is the next witness's store, read through its `CoeffView`, and
/// `projections[j]` is part `j`'s projection, sampled from its seed with the
/// plan [`ProjectedL2Shape::projection_plan`] selects. Each part is one
/// streamed pass over its cells of `coeffs`: layer 0 of the projection reads
/// them a few fibers at a time, and the same read folds them into the square
/// sums, so no part-sized copy exists. The projection rejects a cell above the
/// part's bound `X_j`, which keeps every accumulator exact.
///
/// Returns `None` when an image fails its plan's acceptance check: the fold
/// attempt aborts and the prover retries at the next nonce. A returned message
/// passes every check of the verifier's decode.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] when the projections do not match the
/// shape's parts, a cell exceeds its part's bound, a square sum exceeds its
/// cap, `shift` does not match the shape's, or the sums fail the
/// response-norm check ([`ProjectedL2Shape::check_response_norm`]), which the
/// fold's response acceptance rules out, and [`AkitaError::InvalidSize`] when
/// a square set ends past the witness.
#[tracing::instrument(skip_all, name = "project_recursive_witness")]
pub fn project_parts(
    coeffs: &WitnessCoeffs,
    shape: &ProjectedL2Shape,
    projections: &[Projection],
    shift: Option<i128>,
) -> Result<Option<ProjectedL2Message>, AkitaError> {
    coeffs.dispatch(ProjectParts {
        shape,
        projections,
        shift,
    })
}

struct ProjectParts<'a> {
    shape: &'a ProjectedL2Shape,
    projections: &'a [Projection],
    shift: Option<i128>,
}

/// The digit sum of each response plane of a shifted level, in plane order;
/// empty on a level that shifts nothing.
fn plane_linear_sums<S: CoeffView>(
    view: S,
    shape: &ProjectedL2Shape,
) -> Result<Vec<i128>, AkitaError> {
    let Some(response) = shape.response_shift() else {
        return Ok(Vec::new());
    };
    let mut sums = vec![0i128; response.linear_sum_bounds().len()];
    let mut decoded = [S::Coeff::default(); DECODE_CHUNK];
    for cells in shape.square_set_cells() {
        let SquareSetCells::Plane { span, plane, .. } = &cells else {
            continue;
        };
        let sum = sums.get_mut(*plane).ok_or_else(|| {
            AkitaError::InvalidInput("a response plane outside the shift's planes".into())
        })?;
        for run in cells.runs(span.clone()) {
            for offset in run.clone().step_by(DECODE_CHUNK) {
                let decoded = &mut decoded[..DECODE_CHUNK.min(run.end - offset)];
                view.read_range(offset, decoded)?;
                *sum += decoded
                    .iter()
                    .map(|&cell| i128::from(Into::<i32>::into(cell)))
                    .sum::<i128>();
            }
        }
    }
    Ok(sums)
}

impl CoeffKernel for ProjectParts<'_> {
    type Output = Result<Option<ProjectedL2Message>, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        let Self {
            shape,
            projections,
            shift,
        } = self;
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
            let cells = PartReader::new(view, shape, part)?;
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
        let linear_sums = plane_linear_sums(view, shape)?;
        let shifted = match (shift, linear_sums.is_empty()) {
            (Some(shift), false) => Some(ShiftedResponseSums {
                shift,
                linear_sums: &linear_sums,
            }),
            (None, true) => None,
            (Some(_), true) | (None, false) => {
                return Err(AkitaError::InvalidInput(
                    "the witness's response shift differs from the level's".into(),
                ))
            }
        };
        shape
            .check_response_norm(&square_sums, shifted)
            .map_err(|error| match error {
                AkitaError::InvalidProof => AkitaError::InvalidInput(
                    "the projected L2 sums fail the response-norm check".into(),
                ),
                other => other,
            })?;
        Ok(Some(ProjectedL2Message {
            images,
            square_sums,
            linear_sums,
        }))
    }
}

/// The cells of one projected part, summarized by the square sum of each of
/// its square sets. [`ProjectionInput::read`] holds the kernel's only access
/// to the witness store.
struct PartReader<'a, S> {
    view: S,
    /// The part's square sets with their shape indices and cells, in shape
    /// order.
    sets: Vec<(usize, &'a ProjectedSquareSet, SquareSetCells)>,
    support: Range<usize>,
    /// Whether the squares of a [`DECODE_CHUNK`] of the store's cells sum
    /// within `u32`, by the store's extrema.
    narrow: bool,
}

impl<'a, S: CoeffView> PartReader<'a, S> {
    fn new(view: S, shape: &'a ProjectedL2Shape, part: usize) -> Result<Self, AkitaError> {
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
        if support.end > view.len() {
            return Err(AkitaError::InvalidSize {
                expected: view.len(),
                actual: support.end,
            });
        }
        let extrema = view.extrema();
        let magnitude = u64::from(extrema.negative_abs_max().max(extrema.positive_max()));
        Ok(Self {
            view,
            sets,
            support,
            narrow: magnitude * magnitude * DECODE_CHUNK as u64 <= u64::from(u32::MAX),
        })
    }
}

impl<S: CoeffView> ProjectionInput for PartReader<'_, S> {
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
        let mut decoded = [S::Coeff::default(); DECODE_CHUNK];
        let mut max_abs = 0u32;
        for ((_, _, set), sum) in self.sets.iter().zip(sums.iter_mut()) {
            for run in set.runs(window.clone()) {
                let cells = &mut out[run.start - start..run.end - start];
                for (offset, cells) in (run.start..)
                    .step_by(DECODE_CHUNK)
                    .zip(cells.chunks_mut(DECODE_CHUNK))
                {
                    let decoded = &mut decoded[..cells.len()];
                    self.view.read_range(offset, decoded)?;
                    *sum += if self.narrow {
                        widen::<_, u32>(decoded, cells, &mut max_abs)
                    } else {
                        widen::<_, u64>(decoded, cells, &mut max_abs)
                    };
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

/// Writes `decoded` into `cells` as `i32`, raises `max_abs` to their largest
/// magnitude and returns the sum of their squares, accumulated in `A`. A cell
/// converts to `i16`, so a square fits `u32`; the caller picks an `A` that
/// holds the chunk's sum.
#[inline(always)]
fn widen<C, A>(decoded: &[C], cells: &mut [i32], max_abs: &mut u32) -> u128
where
    C: Copy + Into<i16>,
    A: Default + From<u32> + AddAssign + Into<u128>,
{
    let mut sum = A::default();
    for (cell, &coeff) in cells.iter_mut().zip(decoded) {
        let value = i32::from(coeff.into());
        let magnitude = value.unsigned_abs();
        *max_abs = (*max_abs).max(magnitude);
        sum += A::from(magnitude * magnitude);
        *cell = value;
    }
    sum.into()
}
