use akita_error::AkitaError;
use akita_params::is_i8_log_basis;
use jolt_field::Field;

/// The shift of one field segment's digits, top-carry or carry-plane
/// (`specs/projected-l2-norm-check.md`, Protocol: shifts and flip bits).
///
/// `planes` holds groups of `depth` consecutive `[i8; D]` planes; plane `k`
/// of a group holds digit `k`, in radix `b = 2^log_basis`, of each of `D`
/// scalars. For each lower plane `k` in turn this picks the `t_k ∈ [−b/2,
/// b/2)` whose balanced digits of `d + c + t_k`, under each scalar's carry
/// `c ∈ {−1, 0, 1}`, have the least sum of squares, and rewrites the plane to
/// those digits with their carries; the top plane absorbs the last carry.
/// Each scalar's digits then recompose `x + T` over the integers, with
/// `T = Σ_{k < depth − 1} t_k·b^k`, which this returns in `F`.
///
/// The least sum is at most the mean over `t_k`, `n·(b² + 2)/12` for `n`
/// scalars. The lower digits stay balanced, so a top digit is
/// `⌊(x + T + H)/M⌋ ∈ [⌊x/M⌋, ⌈x/M⌉]` for `M = b^{depth − 1}` and `H` the
/// lower planes' negative reach, which gives the shifted segment's envelope
/// and its cell bound `b/2 + 1`. At a carry-plane depth, one past the
/// canonical depth, every value lies within the top digit's weight, so the
/// top plane ends in `{−1, 0, 1}`.
///
/// # Errors
///
/// Returns [`AkitaError::Internal`] when `planes` is not whole groups of
/// `depth` planes, the radix has no 8-bit digit kernel
/// ([`is_i8_log_basis`]), or a top digit leaves `i8`. Prover admission takes
/// a shifted segment only where the bound its shift keeps every digit within
/// fits 8-bit digit planes (`ProverCapacity::admit_fold`,
/// `CommittedGroupParams::shifted_digit_bound`), so an admitted level never
/// leaves `i8`, and the digit kernels read the segment at that bound.
pub fn shift_field_planes<F: Field, const D: usize>(
    planes: &mut [[i8; D]],
    depth: usize,
    log_basis: u32,
) -> Result<F, AkitaError> {
    if depth == 0 || !planes.len().is_multiple_of(depth) || !is_i8_log_basis(log_basis) {
        return Err(AkitaError::Internal(
            "a shifted field segment's digit planes are malformed".into(),
        ));
    }
    let radix = 1i32 << log_basis;
    let half = radix / 2;
    let balanced = |value: i32| (value + half).rem_euclid(radix) - half;
    let groups = planes.len() / depth;
    let mut carries = vec![0i32; groups * D];
    let mut shift = F::zero();
    let mut weight = F::one();
    for plane in 0..depth - 1 {
        let digits = |planes: &[[i8; D]], group: usize| planes[group * depth + plane];
        let mut histogram = vec![0u64; radix as usize];
        for group in 0..groups {
            for (digit, carry) in digits(planes, group)
                .iter()
                .zip(&carries[group * D..(group + 1) * D])
            {
                histogram[(i32::from(*digit) + carry).rem_euclid(radix) as usize] += 1;
            }
        }
        let cost = |step: i32| {
            histogram
                .iter()
                .enumerate()
                .map(|(residue, &count)| {
                    let digit = i64::from(balanced(residue as i32 + step));
                    u128::from(count) * (digit * digit) as u128
                })
                .sum::<u128>()
        };
        let step = (-half..half)
            .min_by_key(|&step| cost(step))
            .ok_or_else(|| AkitaError::Internal("an empty digit radix".into()))?;
        for group in 0..groups {
            let row = &mut planes[group * depth + plane];
            for (digit, carry) in row.iter_mut().zip(&mut carries[group * D..(group + 1) * D]) {
                let value = i32::from(*digit) + *carry + step;
                let shifted = balanced(value);
                *carry = (value - shifted) / radix;
                // A balanced digit of an 8-bit kernel's radix fits `i8`.
                *digit = shifted as i8;
            }
        }
        shift += F::from_i64(i64::from(step)) * weight;
        weight *= F::from_u64(radix as u64);
    }
    for group in 0..groups {
        let row = &mut planes[group * depth + depth - 1];
        for (digit, carry) in row.iter_mut().zip(&carries[group * D..(group + 1) * D]) {
            *digit = i8::try_from(i32::from(*digit) + carry).map_err(|_| {
                AkitaError::Internal("a shifted top digit leaves its digit type".into())
            })?;
        }
    }
    Ok(shift)
}
