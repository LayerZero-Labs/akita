//! The response shift of a projected-L2 level under the digit-norm route
//! (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
//!
//! The prover decomposes `z + T·1` for a public `T`. Write `B` for the
//! radix, `δ ≥ 2` for the planes, `N` for the cells of one plane,
//! `M = B^{δ−1}`, `L = (M − 1)/(B − 1)` (the lower planes' weight sum),
//! `H_low = (B/2)·L` and `u_B = (B² + 2)/12`. [`choose_response_shift`] picks
//! `T` so that every lower plane's square sum is at most `N·u_B` and, with
//! `Λ = √(N·u_B)·L`, the top plane's is at most `((‖z‖ + Λ)/M)² + N/4`.
//! Every bound below reads the acceptance cap `Z_acc ≥ ‖z‖²`, and rounds each
//! square root up, so each is at least its real-valued formula.

use super::{response_top_plane, ResponsePlaneWeights};
use crate::layout::digit_math::isqrt_ceil;
use crate::signed_digit::balanced_digit_abs;
use crate::signed_digit::balanced_signed_digit_abs_bound;
use crate::sis::decomposition_digits::checked_digit_series;
use crate::GadgetDigits;
use akita_algebra::ring::cyclotomic::decompose_centering_threshold;
use akita_error::AkitaError;

/// The plane weights of a shifted response; `None` at one plane, below radix
/// 2, or on overflow.
fn shifted_plane_weights(digits: GadgetDigits) -> Option<ResponsePlaneWeights> {
    if response_top_plane(digits).ok()? == 0 {
        return None;
    }
    ResponsePlaneWeights::of(digits)
}

/// `a + b mod q` for `a, b < q`.
#[cfg(feature = "projected-l2")]
const fn add_mod(a: u128, b: u128, modulus: u128) -> u128 {
    let (sum, carry) = a.overflowing_add(b);
    if carry || sum >= modulus {
        sum.wrapping_sub(modulus)
    } else {
        sum
    }
}

/// `Σ_k b^k mod q` over the `δ'` planes of `digits`, radix `b = 2^log_basis`:
/// the residue of the sum of a shifted field segment's plane weights, whose
/// inverse `μ_g` scales the segment's Stage 2 correction. `None` below
/// modulus 2.
#[cfg(feature = "projected-l2")]
pub(crate) fn field_segment_weight_residue(digits: GadgetDigits, modulus: u128) -> Option<u128> {
    if modulus < 2 {
        return None;
    }
    let (mut weight, mut sum) = (1 % modulus, 0u128);
    for _ in 0..digits.num_digits {
        sum = add_mod(sum, weight, modulus);
        for _ in 0..digits.log_basis {
            weight = add_mod(weight, weight, modulus);
        }
    }
    Some(sum)
}

/// A field element's centered values `x ∈ [θ + 1 − q, θ]` under the
/// decomposition into `digits`, `θ` its centering threshold
/// ([`decompose_centering_threshold`]): `(q − 1 − θ, θ)`, the reach below and
/// above zero. `None` below modulus 2 or outside radix `2..2^128`.
fn centered_reach(digits: GadgetDigits, modulus: u128) -> Option<(u128, u128)> {
    if !(1..128).contains(&digits.log_basis) {
        return None;
    }
    let threshold = decompose_centering_threshold(digits.num_digits, digits.log_basis, modulus);
    let negative = modulus.checked_sub(1)?.checked_sub(threshold)?;
    Some((negative, threshold))
}

/// Whether `x ≤ factor·M` for `M = b^{δ' − 1}`, the top digit's weight among
/// the `δ'` digits of `digits`; a reach past `u128` holds every `x`. `None`
/// with no digit.
fn within_top_reach(digits: GadgetDigits, x: u128, factor: u128) -> Option<bool> {
    let top_plane = u32::try_from(digits.num_digits.checked_sub(1)?).ok()?;
    let top_weight = top_plane
        .checked_mul(digits.log_basis)
        .and_then(|bits| 1u128.checked_shl(bits));
    Some(match top_weight.map(|weight| weight.checked_mul(factor)) {
        Some(Some(reach)) => x <= reach,
        Some(None) => true,
        None => factor > 0 || x == 0,
    })
}

/// Whether every digit of a field segment, `ê` or `t̂`, of `digits` stays in
/// the balanced range `[−b/2, b/2)` under every shift of every input
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
///
/// The shifted digits recompose `x + T` with balanced lower digits, and
/// `T = Σ_{k < δ' − 1} t_k·b^k` with `t_k ∈ [−b/2, b/2)` spans exactly the
/// lower planes' reach. So the top digit stays balanced for every centered
/// value `x` ([`centered_reach`]) and `T` exactly when
/// `−(b/2)·M ≤ x ≤ (b/2 − 1)·M`, `M = b^{δ' − 1}`, the top digit's own reach.
/// False with no digit or at a radix without a signed-digit storage kernel.
pub(crate) fn field_segment_shift_stays_balanced(digits: GadgetDigits, modulus: u128) -> bool {
    let Some(half) = balanced_signed_digit_abs_bound(digits.log_basis).map(u128::from) else {
        return false;
    };
    let Some((negative, positive)) = centered_reach(digits, modulus) else {
        return false;
    };
    within_top_reach(digits, negative, half) == Some(true)
        && within_top_reach(digits, positive, half - 1) == Some(true)
}

/// The depths a shifted field segment, `ê` or `t̂`, may store over the
/// canonical `canonical` (`specs/projected-l2-norm-check.md`, Protocol:
/// shifts and flip bits), the canonical depth first. Where every shifted
/// digit stays balanced, the canonical depth alone. Otherwise, at a radix
/// `b ≥ 4`, the canonical depth under a top-carry shift, whose top digit
/// leaves the balanced range by at most one
/// ([`shifted_field_segment_digit_bound`]), and one more digit where that
/// carry plane holds `{−1, 0, 1}` and keeps every lower digit balanced. At
/// `b ≥ 4` the carry plane appears exactly where `log₂ b` divides
/// `⌈log₂ q⌉`. Empty where none applies, as at radix 2.
pub fn shifted_field_segment_depths(canonical: GadgetDigits, modulus: u128) -> Vec<GadgetDigits> {
    if field_segment_shift_stays_balanced(canonical, modulus) {
        return vec![canonical];
    }
    let mut depths = Vec::with_capacity(2);
    if shifted_field_segment_digit_bound(canonical, modulus).is_some() {
        depths.push(canonical);
    }
    if let Some(carry) = canonical
        .num_digits
        .checked_add(1)
        .map(|num_digits| GadgetDigits::new(canonical.log_basis, num_digits))
        .filter(|&carry| {
            field_segment_shift_stays_balanced(carry, modulus)
                && FieldSegmentShiftForm::of(carry, modulus) == FieldSegmentShiftForm::CarryPlane
        })
    {
        depths.push(carry);
    }
    depths
}

/// The bound `β` with every digit of a shifted field segment over `digits`
/// in `[−β, β)`, the range a digit kernel reading the segment must take:
/// `b/2` where every shifted digit stays balanced
/// ([`field_segment_shift_stays_balanced`]), the carry plane's depth
/// included; `b/2 + 2` for a top-carry segment at a radix `b ≥ 4` whose top
/// digit, within `[−b/2, b/2]` unshifted, moves by at most one. `None`
/// otherwise, as at radix 2.
#[must_use]
pub fn shifted_field_segment_digit_bound(digits: GadgetDigits, modulus: u128) -> Option<u64> {
    let half = balanced_signed_digit_abs_bound(digits.log_basis)?;
    if field_segment_shift_stays_balanced(digits, modulus) {
        return Some(half);
    }
    (digits.log_basis >= 2
        && digits.num_digits > 0
        && matches!(
            FieldSegmentShiftForm::of(digits, modulus),
            FieldSegmentShiftForm::TopCarry { .. }
        ))
    .then(|| half.checked_add(2))
    .flatten()
}

impl crate::CommittedGroupParams {
    /// The bound `β` with every digit of the field segment `cells`, the
    /// opening digits `ê` or the inner-image digits `t̂`, in `[−β, β)`,
    /// where the level shifts that segment
    /// ([`shifted_field_segment_digit_bound`] of its stored digits); `None`
    /// where it does not, its digits balanced.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for cells other than `ê` and
    /// `t̂`, or a shifted segment with no bound.
    pub fn shifted_digit_bound(
        &self,
        cells: super::ProjectedCells,
    ) -> Result<Option<u64>, AkitaError> {
        let (shifted, digits) = match cells {
            super::ProjectedCells::Opening => (
                self.projected_l2
                    .as_ref()
                    .is_some_and(|stored| stored.shifts.opening),
                self.open().digits,
            ),
            super::ProjectedCells::InnerImage => (
                self.projected_l2
                    .as_ref()
                    .is_some_and(|stored| stored.shifts.inner_image),
                self.outer().digits,
            ),
            _ => {
                return Err(AkitaError::InvalidSetup(
                    "only the opening and inner-image digits take a field-segment shift".into(),
                ))
            }
        };
        if !shifted {
            return Ok(None);
        }
        let modulus = self.inner().matrix.sis_modulus_profile().modulus();
        shifted_field_segment_digit_bound(digits, modulus)
            .map(Some)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "a shifted segment of {} digits of radix 2^{} has no digit bound",
                    digits.num_digits, digits.log_basis
                ))
            })
    }
}

/// How the top digit plane of a shifted field segment, `ê` or `t̂`, absorbs
/// the shift (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip
/// bits). Greedy with carries leaves each lower plane at most `n·u_b` either
/// way; the form bounds the top plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FieldSegmentShiftForm {
    /// The top digit, within its unshifted range `[d_min, d_max]` over the
    /// centered values ([`unshifted_top_digit_reach`]), moves by at most one:
    /// it is at most `top` in magnitude, the least of `max(−d_min, d_max) + 1`
    /// and `b/2 + 1`, the bound of a top digit within `[−b/2, b/2]` moved by
    /// one. Where the shift leaves the balanced range, the top digit widens
    /// within that bound ([`shifted_field_segment_digit_bound`]).
    TopCarry {
        /// The top digit's bound.
        top: u128,
    },
    /// Every centered value lies within the top digit's weight `M`, so the top
    /// digit is a carry in `{−1, 0, 1}`: `x + T` lies within
    /// `[−M − H, M + H']` for `[−H, H']` the lower planes' reach.
    CarryPlane,
}

/// `max(−d_min, d_max)` for `[d_min, d_max]` the range of the top digit of the
/// balanced decomposition of a centered value `x ∈ [−negative, positive]`
/// into `digits`: with `M = b^{δ' − 1}` and `H = (b/2)·(M − 1)/(b − 1)`, the
/// lower digits recompose the residue of `x` in `[−H, M − 1 − H]`, so the
/// top digit is `⌊(x + H)/M⌋`. `None` with no digit, below radix 2 or on
/// overflow.
fn unshifted_top_digit_reach(digits: GadgetDigits, negative: u128, positive: u128) -> Option<u128> {
    digits.num_digits.checked_sub(1)?;
    let weights = ResponsePlaneWeights::of(digits)?;
    let above = positive.checked_add(weights.low_reach)? / weights.top_weight;
    let below = negative
        .saturating_sub(weights.low_reach)
        .div_ceil(weights.top_weight);
    Some(above.max(below))
}

impl FieldSegmentShiftForm {
    /// The form of a shifted segment over `digits` of a field of modulus
    /// `modulus`: [`Self::CarryPlane`] where every centered value
    /// ([`centered_reach`]) lies within `M = b^{δ' − 1}`, [`Self::TopCarry`],
    /// which bounds every depth, otherwise.
    pub(crate) fn of(digits: GadgetDigits, modulus: u128) -> Self {
        let reach = centered_reach(digits, modulus);
        let carries = reach.is_some_and(|(negative, positive)| {
            within_top_reach(digits, negative, 1) == Some(true)
                && within_top_reach(digits, positive, 1) == Some(true)
        });
        if carries {
            return Self::CarryPlane;
        }
        let balanced = balanced_digit_abs(digits.log_basis).map_or(u128::MAX, |half| half + 1);
        let unshifted = reach
            .and_then(|(negative, positive)| unshifted_top_digit_reach(digits, negative, positive))
            .map_or(u128::MAX, |reach| reach.saturating_add(1));
        Self::TopCarry {
            top: unshifted.min(balanced),
        }
    }

    /// Bound on a cell of a segment of radix `2^log_basis` in this form: a
    /// balanced digit, one more under [`Self::TopCarry`]; a carry is at most
    /// one, within a balanced digit.
    pub(crate) fn digit_abs(self, log_basis: u32) -> Result<u128, AkitaError> {
        let half = super::projected_digit_abs(log_basis)?;
        Ok(match self {
            Self::TopCarry { .. } => half + 1,
            Self::CarryPlane => half,
        })
    }

    /// The envelope of a segment of `scalars` field scalars over `digits`
    /// (`δ' ≥ 1` planes of radix `b`) in this form:
    /// `⌈n·((δ' − 1)·(b² + 2)/12 + h²)⌉`, with `h` the top digit's bound
    /// `top` under [`Self::TopCarry`] and `h = 1`, the carry, under
    /// [`Self::CarryPlane`]. `None` on overflow or below radix 2.
    pub(crate) fn segment_cap(self, digits: GadgetDigits, scalars: u128) -> Option<u128> {
        let lower_planes = u128::try_from(digits.num_digits.checked_sub(1)?).ok()?;
        let half = super::projected_digit_abs(digits.log_basis).ok()?;
        let radix = half.checked_mul(2)?;
        let top = match self {
            Self::TopCarry { top } => top,
            Self::CarryPlane => 1,
        };
        let twelfths = lower_planes
            .checked_mul(radix.checked_mul(radix)?.checked_add(2)?)?
            .checked_add(top.checked_mul(top)?.checked_mul(12)?)?;
        Some(scalars.checked_mul(twelfths)?.div_ceil(12))
    }
}

/// `⌈N·u_B⌉`, the cap of a lower plane of `cells` cells.
pub(crate) fn shifted_lower_plane_cap(digits: GadgetDigits, cells: u128) -> Option<u128> {
    let weights = shifted_plane_weights(digits)?;
    Some(weights.twelve_u()?.checked_mul(cells)?.div_ceil(12))
}

/// `⌈((√Z_acc + Λ)/M)² + N/4⌉`, the cap of the top plane of `cells` cells:
/// `(12·Z_acc + N·(B² + 2)·L² + 12·L·r + 3·N·M²)/(12·M²)` rounded up, with
/// `r = ⌈√⌈Z_acc·N·(B² + 2)/3⌉⌉ ≥ 2√Z_acc·Λ/L`.
pub(crate) fn shifted_top_plane_cap(
    acceptance_cap: u128,
    digits: GadgetDigits,
    cells: u128,
) -> Option<u128> {
    let weights = shifted_plane_weights(digits)?;
    let twelve_u = weights.twelve_u()?;
    let cross = isqrt_ceil(
        acceptance_cap
            .checked_mul(cells)?
            .checked_mul(twelve_u)?
            .div_ceil(3),
    );
    let square_scale = weights.top_weight.checked_mul(weights.top_weight)?;
    let numerator = acceptance_cap
        .checked_mul(12)?
        .checked_add(
            cells
                .checked_mul(twelve_u)?
                .checked_mul(weights.low_weight_sum)?
                .checked_mul(weights.low_weight_sum)?,
        )?
        .checked_add(weights.low_weight_sum.checked_mul(12)?.checked_mul(cross)?)?
        .checked_add(cells.checked_mul(3)?.checked_mul(square_scale)?)?;
    Some(numerator.div_ceil(square_scale.checked_mul(12)?))
}

/// `⌈(√Z_acc + 2Λ + Σ_k B^k/√N)²⌉`, the shifted route's `cap_Z2` at `N =
/// cells`: `⌈s²/N⌉` with `s = ⌈√(N·Z_acc)⌉ + ⌈√⌈N²·L²·(B² + 2)/3⌉⌉ + Σ_k
/// B^k ≥ √N·(√Z_acc + 2Λ) + Σ_k B^k`. The last term covers the response-norm
/// check's rounding of its plane roots.
pub(crate) fn shifted_response_norm_cap(
    acceptance_cap: u128,
    digits: GadgetDigits,
    cells: u128,
) -> Option<u128> {
    let weights = shifted_plane_weights(digits)?;
    if cells == 0 {
        return None;
    }
    let lambda_term = isqrt_ceil(
        cells
            .checked_mul(cells)?
            .checked_mul(weights.low_weight_sum)?
            .checked_mul(weights.low_weight_sum)?
            .checked_mul(weights.twelve_u()?)?
            .div_ceil(3),
    );
    let root = isqrt_ceil(cells.checked_mul(acceptance_cap)?)
        .checked_add(lambda_term)?
        .checked_add(checked_digit_series(digits.log_basis, digits.num_digits)?)?;
    Some(root.checked_mul(root)?.div_ceil(cells))
}

/// `T_max`, the largest `|T|` an honest prover sends for a response with
/// `‖z‖² ≤ Z_acc` over `N = cells` coefficients:
/// `H_low + M·⌊(s + 2·H_low)/M + 1/2⌋` with `s = ⌈√⌈Z_acc/N⌉⌉`.
/// [`choose_response_shift`]'s lower part lies in `[−H_low, M − 1 − H_low]`,
/// and its recentering multiple of `M` rounds the top plane's mean, whose
/// magnitude is at most `(|z̄| + 2·H_low)/M ≤ (√(Z_acc/N) + 2·H_low)/M`.
pub(crate) fn response_shift_bound(
    acceptance_cap: u128,
    digits: GadgetDigits,
    cells: u128,
) -> Option<u128> {
    let weights = shifted_plane_weights(digits)?;
    if cells == 0 {
        return None;
    }
    let rms = isqrt_ceil(acceptance_cap.div_ceil(cells));
    let doubled = rms
        .checked_add(weights.low_reach.checked_mul(2)?)?
        .checked_mul(2)?
        .checked_add(weights.top_weight)?;
    let recentering = doubled / weights.top_weight.checked_mul(2)?;
    weights
        .low_reach
        .checked_add(weights.top_weight.checked_mul(recentering)?)
}

/// The shift `T` the prover sends for the response coefficients `z` under
/// the response digits `digits` (`δ ≥ 2`).
///
/// Each lower plane `k` takes the shift digit `t_k ∈ [−B/2, B/2)` that
/// minimizes the square sum of its balanced digits, read from the plane's
/// residue histogram in `O(N + B)`; the carries pass to plane `k + 1`. A
/// residue window averages `N·u_B`, so the minimum is at most that. The top
/// plane is then recentered: `T` adds `−M·⌊ū + 1/2⌋`, `ū` the mean of its
/// values, so its square sum is at most `‖u − ū·1‖² + N/4`. Balanced digits
/// lie in `[−B/2, B/2)`, as in the prover's response decomposition.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] on an empty response, at one plane,
/// at a radix whose balanced digits no witness cell stores
/// ([`crate::SignedDigitKernel::for_log_basis`]), and when an intermediate
/// leaves `i128`.
pub fn choose_response_shift<C: Copy + Into<i128>>(
    z: &[C],
    digits: GadgetDigits,
) -> Result<i128, AkitaError> {
    let invalid = |detail: &str| AkitaError::InvalidInput(format!("response shift: {detail}"));
    let half = balanced_signed_digit_abs_bound(digits.log_basis)
        .map(i128::from)
        .ok_or_else(|| invalid("no witness cell stores the radix's digits"))?;
    let weights =
        shifted_plane_weights(digits).ok_or_else(|| invalid("not a digit-norm response"))?;
    let radix = i128::try_from(weights.radix).map_err(|_| invalid("the radix leaves i128"))?;
    let count = i128::try_from(z.len()).map_err(|_| invalid("too many coefficients"))?;
    if count == 0 {
        return Err(invalid("no coefficient"));
    }
    let balanced = |value: i128| {
        let residue = value.rem_euclid(radix);
        if residue >= half {
            residue - radix
        } else {
            residue
        }
    };
    let slot = |value: i128| usize::try_from(value.rem_euclid(radix)).ok();
    let mut values: Vec<i128> = z.iter().map(|&value| value.into()).collect();
    let mut histogram = vec![0i128; slot(radix - 1).map_or(0, |last| last + 1)];
    let mut shift = 0i128;
    let mut weight = 1i128;
    for _ in 1..digits.num_digits {
        histogram.iter_mut().for_each(|cells| *cells = 0);
        for &value in &values {
            if let Some(cells) = slot(value).and_then(|index| histogram.get_mut(index)) {
                *cells += 1;
            }
        }
        // `Σ h·bal(r + t)` and `Σ h·bal(r + t)²` at `t = −B/2`. Moving `t`
        // up by one raises every balanced residue by one except the one at
        // `B/2 − 1`, which wraps to `−B/2`, whose square is that of the
        // unwrapped `B/2`.
        let (mut first, mut second) = histogram.iter().zip(0i128..).fold(
            (0i128, 0i128),
            |(first, second), (&cells, residue)| {
                let digit = balanced(residue - half);
                (first + cells * digit, second + cells * digit * digit)
            },
        );
        let mut best = (second, -half);
        for digit in -half..half - 1 {
            let wrapped = slot(half - 1 - digit)
                .and_then(|index| histogram.get(index))
                .copied()
                .ok_or_else(|| invalid("a residue leaves the histogram"))?;
            second += 2 * first + count;
            first += count - radix * wrapped;
            if second < best.0 {
                best = (second, digit + 1);
            }
        }
        let digit = best.1;
        for value in &mut values {
            let carried = value
                .checked_add(digit)
                .and_then(|shifted| shifted.checked_sub(balanced(shifted)))
                .ok_or_else(|| invalid("a carry leaves i128"))?;
            *value = carried / radix;
        }
        shift = weight
            .checked_mul(digit)
            .and_then(|step| shift.checked_add(step))
            .ok_or_else(|| invalid("the shift leaves i128"))?;
        weight = weight
            .checked_mul(radix)
            .ok_or_else(|| invalid("a plane weight leaves i128"))?;
    }
    let sum = values
        .iter()
        .try_fold(0i128, |sum, &value| sum.checked_add(value))
        .ok_or_else(|| invalid("the top plane's sum leaves i128"))?;
    let rounded_mean = sum
        .checked_mul(2)
        .and_then(|doubled| doubled.checked_add(count))
        .ok_or_else(|| invalid("the top plane's mean leaves i128"))?
        .div_euclid(2 * count);
    weight
        .checked_mul(rounded_mean)
        .and_then(|step| shift.checked_sub(step))
        .ok_or_else(|| invalid("the shift leaves i128"))
}

/// Fixed little-endian two's-complement width of a signed value of magnitude
/// at most `abs`: the least whose range holds `[−abs, abs]`, zero at `abs =
/// 0`, whose value can only be zero.
#[must_use]
pub const fn signed_value_bytes(abs: u128) -> usize {
    if abs == 0 {
        0
    } else {
        ((u128::BITS - abs.leading_zeros()) as usize + 1).div_ceil(8)
    }
}

#[cfg(test)]
mod tests;
