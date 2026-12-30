//! Witness cells of a projected-L2 square set and their multilinear
//! indicators, which the Stage 2 square-set and part-image terms weight.

use super::ResponsePlanes;
use akita_algebra::EqPolynomial;
use akita_error::AkitaError;
use jolt_field::Field;
use std::ops::Range;

/// The witness cells of one square set, as its indicator reads them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SquareSetCells {
    /// Every cell of the span.
    Interval(Range<usize>),
    /// The cells `i` of `span` with `⌊(i − span.start)/a⌋ ≡ plane (mod δ)`.
    Plane {
        /// Cells of a response piece, starting at a ring element's first cell.
        span: Range<usize>,
        /// Fold digit `k < δ`.
        plane: usize,
        /// The response's planes.
        planes: ResponsePlanes,
    },
}

impl SquareSetCells {
    /// The multilinear extension of the cells' indicator at `point`, in the
    /// little-endian address order of the Stage 2 witness (`point[t]` binds
    /// address bit `t`).
    ///
    /// An interval `[x, y)` evaluates to `prefix(r, y) − prefix(r, x)`
    /// ([`EqPolynomial::prefix_sum`]). Plane `k` of a span whose ends are
    /// multiples of `δ·a` evaluates to `(prefix(r, y) − prefix(r, x))·eq(k,
    /// r_mid)`, with `r_mid` the variables of address bits `log₂ a ≤ t <
    /// log₂(δ·a)`: the interval factor reads only the bits at or above
    /// `log₂(δ·a)` and the plane factor only the middle bits, so the product
    /// of the two extensions is the extension of the product.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] when the span does not fit the
    /// `2^point.len()` addresses, and [`AkitaError::UnsupportedSchedule`] for
    /// a plane whose span ends are not multiples of `δ·a`, at or past `δ`, or
    /// whose `δ` or `a` is not a power of two.
    pub fn indicator_at<E: Field>(&self, point: &[E]) -> Result<E, AkitaError> {
        match self {
            Self::Interval(span) => interval_indicator(span, point),
            Self::Plane {
                span,
                plane,
                planes,
            } => {
                let stride = planes.stride();
                if !planes.count().is_power_of_two()
                    || !planes.width().is_power_of_two()
                    || !span.start.is_multiple_of(stride)
                    || !span.end.is_multiple_of(stride)
                    || *plane >= planes.count()
                {
                    return Err(AkitaError::UnsupportedSchedule(
                        "a projected L2 plane off its fold digits or plane period".into(),
                    ));
                }
                let low = planes.width().trailing_zeros() as usize;
                let middle = point
                    .get(low..low + planes.count().trailing_zeros() as usize)
                    .ok_or(AkitaError::InvalidSize {
                        expected: low + planes.count().trailing_zeros() as usize,
                        actual: point.len(),
                    })?;
                let plane_factor =
                    middle
                        .iter()
                        .enumerate()
                        .fold(E::one(), |product, (bit, &coordinate)| {
                            if (*plane >> bit) & 1 == 1 {
                                product * coordinate
                            } else {
                                product * (E::one() - coordinate)
                            }
                        });
                Ok(interval_indicator(span, point)? * plane_factor)
            }
        }
    }

    /// The cells inside `window`, as ascending, disjoint, nonempty runs: the
    /// clipped span of an interval, and for plane `k` the `a` cells at offset
    /// `k·a` of every period of `δ·a` cells along the span. For a plane below
    /// `δ` whose span ends are multiples of `δ·a`, which `indicator_at`
    /// requires and the level checks ensure, these are the cells whose
    /// indicator [`Self::indicator_at`] extends; `runs` checks neither.
    pub fn runs(&self, window: Range<usize>) -> impl Iterator<Item = Range<usize>> {
        let (span, offset, len, period) = match self {
            Self::Interval(span) => (span.clone(), 0, span.len(), span.len()),
            Self::Plane {
                span,
                plane,
                planes,
            } => (
                span.clone(),
                plane.saturating_mul(planes.width()),
                planes.width(),
                planes.stride(),
            ),
        };
        let (lo, hi) = (window.start.max(span.start), window.end.min(span.end));
        let base = span.start.saturating_add(offset);
        let period = period.max(1);
        let first = lo.saturating_sub(base) / period;
        (first..)
            .map(move |block| {
                let start = base.saturating_add(block.saturating_mul(period));
                start.max(lo)..start.saturating_add(len).min(hi)
            })
            .take_while(move |run| run.start < hi)
            .filter(|run| !run.is_empty())
    }
}

fn interval_indicator<E: Field>(span: &Range<usize>, point: &[E]) -> Result<E, AkitaError> {
    if span.start > span.end {
        return Err(AkitaError::InvalidSize {
            expected: span.end,
            actual: span.start,
        });
    }
    Ok(EqPolynomial::prefix_sum(point, span.end)? - EqPolynomial::prefix_sum(point, span.start)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GadgetDigits;
    use akita_algebra::poly::multilinear_eval;
    use jolt_field::{Prime32Offset99, Ring};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    type F = Prime32Offset99;

    fn random_point(vars: usize, rng: &mut StdRng) -> Vec<F> {
        (0..vars).map(|_| F::from_u64(rng.gen())).collect()
    }

    /// Membership read straight from the cells' definition.
    fn contains(cells: &SquareSetCells, index: usize) -> bool {
        match cells {
            SquareSetCells::Interval(span) => span.contains(&index),
            SquareSetCells::Plane {
                span,
                plane,
                planes,
            } => {
                span.contains(&index)
                    && ((index - span.start) / planes.width()) % planes.count() == *plane
            }
        }
    }

    /// The indicator's extension from its full table over the `2^vars`
    /// addresses.
    fn table_extension(cells: &SquareSetCells, point: &[F]) -> F {
        let table = (0..1usize << point.len())
            .map(|index| F::from_bool(contains(cells, index)))
            .collect::<Vec<_>>();
        multilinear_eval(&table, point).unwrap()
    }

    #[test]
    fn indicators_equal_the_extension_of_their_tables() {
        let mut rng = StdRng::seed_from_u64(7);
        let planes = ResponsePlanes::new(GadgetDigits::new(3, 4), 2).unwrap();
        let cases = [
            SquareSetCells::Interval(3..45),
            SquareSetCells::Interval(0..64),
            SquareSetCells::Interval(17..17),
            SquareSetCells::Plane {
                span: 0..64,
                plane: 0,
                planes,
            },
            SquareSetCells::Plane {
                span: 8..56,
                plane: 3,
                planes,
            },
        ];
        for cells in &cases {
            let point = random_point(6, &mut rng);
            assert_eq!(
                cells.indicator_at(&point).unwrap(),
                table_extension(cells, &point),
                "{cells:?}"
            );
        }
    }

    /// Over windows that start and end inside, between and outside a set's
    /// runs, the runs are ascending, disjoint and nonempty, and cover exactly
    /// the window's member cells.
    #[test]
    fn runs_cover_exactly_the_member_cells_of_a_window() {
        let planes = ResponsePlanes::new(GadgetDigits::new(3, 4), 2).unwrap();
        let cases = [
            SquareSetCells::Interval(3..45),
            SquareSetCells::Interval(17..17),
            SquareSetCells::Plane {
                span: 8..56,
                plane: 3,
                planes,
            },
            SquareSetCells::Plane {
                span: 0..64,
                plane: 0,
                planes,
            },
        ];
        for cells in &cases {
            for window in [0..64, 0..0, 5..6, 9..10, 13..31, 40..70, 64..80] {
                let runs: Vec<_> = cells.runs(window.clone()).collect();
                assert!(
                    runs.iter().all(|run| !run.is_empty()),
                    "{cells:?} {window:?}"
                );
                assert!(
                    runs.windows(2).all(|pair| pair[0].end < pair[1].start),
                    "{cells:?} {window:?}"
                );
                let covered: Vec<_> = runs.into_iter().flatten().collect();
                let members: Vec<_> = window.clone().filter(|&i| contains(cells, i)).collect();
                assert_eq!(covered, members, "{cells:?} {window:?}");
            }
        }
    }

    #[test]
    fn a_plane_off_its_period_or_its_fold_digits_is_refused() {
        let planes = ResponsePlanes::new(GadgetDigits::new(3, 2), 4).unwrap();
        for (span, plane) in [(4..36, 1), (0..32, 2)] {
            let cells = SquareSetCells::Plane {
                span,
                plane,
                planes,
            };
            assert!(matches!(
                cells.indicator_at(&[F::from_u64(3); 6]),
                Err(AkitaError::UnsupportedSchedule(_))
            ));
        }
    }
}
