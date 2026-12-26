//! Witness cells of a projected-L2 square set and their multilinear
//! indicators, which the Stage 2 square and projection terms weight.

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
    /// a plane whose span ends are not multiples of `δ·a`, or whose `δ` or `a`
    /// is not a power of two.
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
                        "a projected L2 plane whose span is not aligned to its plane period".into(),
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

    /// The indicator's extension from its full table over the `2^vars`
    /// addresses, membership read straight from the cells' definition.
    fn table_extension(cells: &SquareSetCells, point: &[F]) -> F {
        let table = (0..1usize << point.len())
            .map(|index| {
                F::from_bool(match cells {
                    SquareSetCells::Interval(span) => span.contains(&index),
                    SquareSetCells::Plane {
                        span,
                        plane,
                        planes,
                    } => {
                        span.contains(&index)
                            && ((index - span.start) / planes.width()) % planes.count() == *plane
                    }
                })
            })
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

    #[test]
    fn a_plane_off_its_period_is_refused() {
        let cells = SquareSetCells::Plane {
            span: 4..36,
            plane: 1,
            planes: ResponsePlanes::new(GadgetDigits::new(3, 2), 4).unwrap(),
        };
        assert!(matches!(
            cells.indicator_at(&[F::from_u64(3); 6]),
            Err(AkitaError::UnsupportedSchedule(_))
        ));
    }
}
