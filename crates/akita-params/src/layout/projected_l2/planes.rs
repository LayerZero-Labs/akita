//! The response's fold-digit planes and the bound their square sums give on
//! the response norm.

use super::ProjectedCells;
use crate::layout::digit_math::isqrt_ceil;
#[cfg(feature = "projected-l2")]
use crate::GadgetDigits;
use akita_error::AkitaError;

/// The response's fold-digit planes: `count` planes of radix `2^log_radix`,
/// the level's response digits
/// ([`crate::CommittedGroupParams::projected_response_digits`]),
/// interleaved per ring element of `width` cells
/// (`WitnessUnitLayout::z_coefficient_index`). One plane bounds the response
/// norm by the square sum of `I_Z` itself; more planes bound it by
/// `(Σ_k B^k·⌈√s_k⌉)²` over their plane sums `s_k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponsePlanes {
    count: usize,
    log_radix: u32,
    width: usize,
}

impl ResponsePlanes {
    /// The planes of `digits` over ring elements of `width` cells. `None`
    /// when the radix is not below `2^128` or `count·width`, the period of
    /// the plane pattern, overflows.
    #[cfg(feature = "projected-l2")]
    pub(crate) fn new(digits: GadgetDigits, width: usize) -> Option<Self> {
        1u128.checked_shl(digits.log_basis)?;
        digits.num_digits.checked_mul(width)?;
        Some(Self {
            count: digits.num_digits,
            log_radix: digits.log_basis,
            width,
        })
    }

    /// `δ`, the number of planes.
    #[must_use]
    pub const fn count(self) -> usize {
        self.count
    }

    /// `B`, the radix of a fold digit, which fits `u128` by construction.
    #[must_use]
    pub const fn radix(self) -> u128 {
        1u128 << self.log_radix
    }

    /// `a`, the cells of one ring element.
    #[must_use]
    pub const fn width(self) -> usize {
        self.width
    }

    /// Whether the response has one plane, so that its square sum bounds
    /// `‖z‖²` itself.
    pub(crate) const fn is_single(self) -> bool {
        self.count == 1
    }

    /// `δ·a`, the period of the plane pattern; [`Self::new`] checked that it
    /// fits.
    #[cfg(feature = "projected-l2")]
    pub(crate) const fn stride(self) -> usize {
        self.count * self.width
    }
}

/// `(Σ_k B^k·⌈√s_k⌉)²` over the plane sums `s_k`, `k = 0, 1, …`, of radix
/// `B`: a bound on `‖z‖²` when `s_k` bounds the squared norm of plane `k`,
/// because `z = Σ_k B^k·z_k` and the norm is subadditive. `None` on overflow.
pub(crate) fn digit_norm_bound(radix: u128, plane_sums: &[u128]) -> Option<u128> {
    let mut weight = 1u128;
    let mut root_sum = 0u128;
    for (plane, &sum) in plane_sums.iter().enumerate() {
        if plane > 0 {
            weight = weight.checked_mul(radix)?;
        }
        root_sum = root_sum.checked_add(weight.checked_mul(isqrt_ceil(sum))?)?;
    }
    root_sum.checked_mul(root_sum)
}

/// The values of a level's response square sets, each `(cells, v_σ)`
/// bounding its set's squared norm, summed per plane; the sets of the
/// opening and the inner image are skipped. `Ok(None)` on overflow.
///
/// # Errors
///
/// Returns [`AkitaError::Internal`] when a response set does not match the
/// plane count or names a plane outside the level, which the level checks
/// rule out.
pub(super) fn response_plane_sums(
    planes: ResponsePlanes,
    sets: impl IntoIterator<Item = (ProjectedCells, u128)>,
) -> Result<Option<Vec<u128>>, AkitaError> {
    let single = planes.is_single();
    let mut plane_sums = vec![0u128; planes.count()];
    for (cells, value) in sets {
        let plane = match cells {
            ProjectedCells::Response if single => 0,
            ProjectedCells::ResponsePlane { plane } if !single => plane as usize,
            ProjectedCells::Opening | ProjectedCells::InnerImage => continue,
            ProjectedCells::Response | ProjectedCells::ResponsePlane { .. } => {
                return Err(AkitaError::Internal(
                    "a projected L2 response set does not match the plane count".into(),
                ))
            }
        };
        let sum = plane_sums.get_mut(plane).ok_or_else(|| {
            AkitaError::Internal(
                "a projected L2 response set names a plane outside the level".into(),
            )
        })?;
        let Some(next) = sum.checked_add(value) else {
            return Ok(None);
        };
        *sum = next;
    }
    Ok(Some(plane_sums))
}

/// The bound on `‖z‖²` that the plane sums `plane_sums`
/// ([`response_plane_sums`]) give, the quantity of the response-norm check:
/// the one sum with one plane, and [`digit_norm_bound`] over the plane sums
/// with `δ ≥ 2` planes. `None` on overflow.
pub(super) fn response_norm_bound(planes: ResponsePlanes, plane_sums: &[u128]) -> Option<u128> {
    match plane_sums {
        [response] if planes.is_single() => Some(*response),
        _ => digit_norm_bound(planes.radix(), plane_sums),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_digit_norm_bound_weights_rounded_plane_roots() {
        // ⌈√10⌉ + 4·⌈√16⌉ + 16·⌈√0⌉ = 4 + 16.
        assert_eq!(digit_norm_bound(4, &[10, 16, 0]), Some(400));
        assert_eq!(digit_norm_bound(4, &[u128::MAX, 0, 0]), None);
    }
}
