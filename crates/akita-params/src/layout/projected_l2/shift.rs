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

/// Whether every digit of a field segment, `ê` or `t̂`, of `digits` stays in
/// the balanced range `[−b/2, b/2)` under every top-carry shift of every
/// input (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
///
/// A field element decomposes from its centered value `x ∈ [θ + 1 − q, θ]`,
/// `θ` the decomposition's centering threshold
/// ([`decompose_centering_threshold`]). The shifted digits recompose `x + T`
/// with balanced lower digits, and `T = Σ_{k < δ' − 1} t_k·b^k` with
/// `t_k ∈ [−b/2, b/2)` spans exactly the lower planes' reach. So the top
/// digit stays balanced for every `x` and `T` exactly when
/// `−(b/2)·M ≤ x ≤ (b/2 − 1)·M`, `M = b^{δ' − 1}`, the top digit's own reach.
/// False with no digit or at a radix without a signed-digit storage kernel.
pub(crate) fn field_segment_shift_stays_balanced(digits: GadgetDigits, modulus: u128) -> bool {
    let (Some(half), Some(top_plane)) = (
        balanced_signed_digit_abs_bound(digits.log_basis).map(u128::from),
        digits.num_digits.checked_sub(1),
    ) else {
        return false;
    };
    let threshold = decompose_centering_threshold(digits.num_digits, digits.log_basis, modulus);
    let Some(negative) = modulus
        .checked_sub(1)
        .and_then(|largest| largest.checked_sub(threshold))
    else {
        return false;
    };
    // `None` when `M` is past `u128`.
    let top_weight = u32::try_from(top_plane)
        .ok()
        .and_then(|plane| plane.checked_mul(digits.log_basis))
        .and_then(|bits| 1u128.checked_shl(bits));
    // `x ≤ factor·M`, a reach past `u128` holding every `x`.
    let within = |x: u128, factor: u128| match top_weight.map(|weight| weight.checked_mul(factor)) {
        Some(Some(reach)) => x <= reach,
        Some(None) => true,
        None => factor > 0 || x == 0,
    };
    within(negative, half) && within(threshold, half - 1)
}

/// The top-carry envelope of a shifted field segment, `ê` or `t̂`, of `scalars`
/// field scalars over `digits` (`δ' ≥ 1` planes of radix `b`):
/// `⌈n·((δ' − 1)·(b² + 2)/12 + (b/2 + 1)²)⌉`. Greedy with carries leaves each
/// lower plane at most `n·u_b`, and the top digit, within `[−b/2, b/2]`
/// unshifted ([`super::projected_digit_abs`]), moves by at most one. `None`
/// on overflow or below radix 2.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn shifted_field_segment_cap(digits: GadgetDigits, scalars: u128) -> Option<u128> {
    let lower_planes = u128::try_from(digits.num_digits.checked_sub(1)?).ok()?;
    let half = super::projected_digit_abs(digits.log_basis).ok()?;
    let radix = half.checked_mul(2)?;
    let top = half.checked_add(1)?;
    let twelfths = lower_planes
        .checked_mul(radix.checked_mul(radix)?.checked_add(2)?)?
        .checked_add(top.checked_mul(top)?.checked_mul(12)?)?;
    Some(scalars.checked_mul(twelfths)?.div_ceil(12))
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
