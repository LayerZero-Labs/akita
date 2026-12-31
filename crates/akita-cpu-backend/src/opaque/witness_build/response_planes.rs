//! The fold digits `ẑ` of a centered, shifted response row.

/// Decompose a centered response row, shifted by `shift`, into its fold
/// digits `ẑ`: every plane but the last holds a balanced digit of radix
/// `2^log_basis`, and the last holds the remaining carry, so
/// `z + shift = Σ_k 2^(k·log_basis)·ẑ_k` exactly. For a value in the balanced
/// range of `out.len()` digits the carry is the balanced top digit. Returns
/// whether every digit fits the digit type `T`; a digit that does not is
/// truncated, and the caller rejects the row.
///
/// `log_basis` lies in `1..=31` whenever there are two or more planes, and
/// `|shift| < 2^62`.
#[must_use]
pub(crate) fn decompose_response_planes<T, const D: usize>(
    centered: &[i32; D],
    out: &mut [[T; D]],
    log_basis: u32,
    shift: i64,
) -> bool
where
    T: Copy + From<i8> + TryFrom<i64>,
{
    let Some((top, low)) = out.split_last_mut() else {
        return true;
    };
    let mut carry = centered.map(|c| i64::from(c) + shift);
    let mut fits = true;
    let mut store = |digit: &mut T, value: i64| {
        let cell = T::try_from(value);
        fits &= cell.is_ok();
        *digit = cell.unwrap_or_else(|_| T::from(value as i8));
    };
    if !low.is_empty() {
        debug_assert!((1..=31).contains(&log_basis));
        // A shifted `i32` input stays within `i64` at every step: each carry
        // is at most the previous one in magnitude.
        let half_b = 1i64 << (log_basis - 1);
        let b = half_b << 1;
        let mask = b - 1;
        for plane in low {
            for (digit, c) in plane.iter_mut().zip(&mut carry) {
                let d = *c & mask;
                let balanced = if d >= half_b { d - b } else { d };
                *c = (*c - balanced) >> log_basis;
                store(digit, balanced);
            }
        }
    }
    for (digit, c) in top.iter_mut().zip(carry) {
        store(digit, c);
    }
    fits
}

/// Whether every digit [`decompose_response_planes`] writes for centered
/// values in `[min, max]` fits `i8`. Its lower digits are balanced in
/// `[−b/2, b/2)`, which `i8` holds up to radix `2^8`, and its top digit,
/// `⌊(c + T + H)/b^{δ−1}⌋` with `H = (b/2)·Σ_{k<δ−1} b^k` the lower digits'
/// reach, is monotone in the centered value `c`, so `min` and `max` bound it.
/// False where a lower digit can leave `i8` or the weights leave `i128`.
pub(crate) fn response_planes_fit_i8(
    min: i32,
    max: i32,
    log_basis: u32,
    num_digits: usize,
    shift: i64,
) -> bool {
    let lower_planes = num_digits.saturating_sub(1);
    if lower_planes > 0 && !(1..=8).contains(&log_basis) {
        return false;
    }
    let Some(top_bits) = u32::try_from(lower_planes)
        .ok()
        .and_then(|planes| planes.checked_mul(log_basis))
        .filter(|&bits| bits < 126)
    else {
        return false;
    };
    let reach = if lower_planes == 0 {
        0
    } else {
        // `(b/2)·(b^{δ−1} − 1)/(b − 1)`.
        (((1i128 << top_bits) - 1) / ((1i128 << log_basis) - 1)) << (log_basis - 1)
    };
    let top = |value: i32| (i128::from(value) + i128::from(shift) + reach) >> top_bits;
    i8::try_from(top(min)).is_ok() && i8::try_from(top(max)).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// The `i8` fit of a response range is exactly whether
    /// [`decompose_response_planes`] writes every digit of its two ends into
    /// `i8` cells, and every value between them then fits too.
    #[test]
    fn the_i8_fit_of_a_range_matches_the_decomposition_of_its_ends() {
        const D: usize = 4;
        let mut rng = StdRng::seed_from_u64(0x6669_7438);
        for (log_basis, depth) in [(1, 1), (3, 1), (3, 2), (4, 3), (8, 2), (8, 4), (9, 2)] {
            for _ in 0..200 {
                let spread = 1i32 << rng.gen_range(0..31);
                let (a, b) = (
                    rng.gen_range(-spread..=spread),
                    rng.gen_range(-spread..=spread),
                );
                let (min, max) = (a.min(b), a.max(b));
                let shift = rng.gen_range(-(1i64 << 40)..=1 << 40) >> rng.gen_range(0..41);
                let fits = |values: [i32; D]| {
                    let mut planes = vec![[0i8; D]; depth];
                    decompose_response_planes(&values, &mut planes, log_basis, shift)
                };
                let middle = min + (max - min) / 2;
                let ends = fits([min, max, min, max]);
                let expected = ends && (log_basis <= 8 || depth == 1);
                assert_eq!(
                    response_planes_fit_i8(min, max, log_basis, depth, shift),
                    expected,
                    "radix 2^{log_basis}, {depth} digits, [{min}, {max}], shift {shift}"
                );
                if expected {
                    assert!(fits([middle, min, max, middle]));
                }
            }
        }
    }
}
