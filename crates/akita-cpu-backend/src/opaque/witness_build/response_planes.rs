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
/// `[−b/2, b/2)`, which `i8` holds up to radix `2^8`, and its top digit, the
/// final carry, only grows with the centered value, so decomposing `min` and
/// `max` bounds it over the whole range. Exact at radix up to `2^8` or with
/// one fold digit; past radix `2^8` with lower digits, conservatively false,
/// since a lower digit can leave `i8`.
pub(crate) fn response_planes_fit_i8(
    min: i32,
    max: i32,
    log_basis: u32,
    num_digits: usize,
    shift: i64,
) -> bool {
    if num_digits > 1 && !(1..=8).contains(&log_basis) {
        return false;
    }
    let mut planes = vec![[0i8; 2]; num_digits];
    decompose_response_planes(&[min, max], &mut planes, log_basis, shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[lo, hi]`, the centered values whose top digit fits `i8` at `digits`
    /// digits of radix `2^log_basis` under `shift`: the top digit is
    /// `⌊(c + T + H)/M⌋` with `M = b^{δ−1}` and `H = Σ_{k<δ−1} (b/2)·b^k`,
    /// so it lies in `[−128, 127]` exactly for
    /// `c ∈ [−128·M − T − H, 128·M − 1 − T − H]`.
    fn i8_top_range(log_basis: u32, digits: usize, shift: i64) -> (i64, i64) {
        let radix = 1i64 << log_basis;
        let (mut weight, mut reach) = (1i64, 0i64);
        for _ in 1..digits {
            reach += radix / 2 * weight;
            weight *= radix;
        }
        (
            -128 * weight - shift - reach,
            128 * weight - 1 - shift - reach,
        )
    }

    /// At radix up to `2^8`, a range fits exactly when it lies within the
    /// top digit's `i8` range: the largest and smallest fitting values fit,
    /// one past either does not, at shifts of both signs, and every value
    /// between the edges decomposes into `i8` cells. Past radix `2^8` a lower
    /// digit can reach `±b/2`, so only a single digit fits.
    #[test]
    fn the_i8_fit_of_a_range_is_exactly_the_top_digit_range() {
        for (log_basis, digits) in [
            (1, 1),
            (3, 1),
            (1, 5),
            (3, 2),
            (2, 4),
            (4, 3),
            (8, 2),
            (8, 3),
        ] {
            for shift in [-1_000_003, -37, 0, 5, 77_777] {
                let (lo, hi) = i8_top_range(log_basis, digits, shift);
                let (lo, hi) = (i32::try_from(lo).unwrap(), i32::try_from(hi).unwrap());
                let fits = |min, max| response_planes_fit_i8(min, max, log_basis, digits, shift);
                let context = format!("radix 2^{log_basis}, {digits} digits, shift {shift}");
                assert!(fits(lo, hi), "{context}: [{lo}, {hi}]");
                assert!(fits(lo, lo) && fits(hi, hi), "{context}");
                assert!(!fits(lo - 1, hi), "{context}: {} fits", lo - 1);
                assert!(!fits(lo, hi + 1), "{context}: {} fits", hi + 1);
                assert!(!fits(lo - 1, lo - 1) && !fits(hi + 1, hi + 1), "{context}");
                let stride = usize::try_from((hi - lo) / 4096).unwrap().max(1);
                let interior = (lo..lo + 300)
                    .chain((lo..=hi).step_by(stride))
                    .chain(hi - 300..=hi);
                for value in interior.filter(|value| (lo..=hi).contains(value)) {
                    let mut planes = vec![[0i8; 1]; digits];
                    assert!(
                        decompose_response_planes(&[value], &mut planes, log_basis, shift),
                        "{context}: {value}"
                    );
                }
            }
        }
        for (log_basis, digits) in [(9, 2), (16, 3)] {
            assert!(!response_planes_fit_i8(0, 0, log_basis, digits, 0));
        }
        assert!(response_planes_fit_i8(-128, 127, 9, 1, 0));
        assert!(!response_planes_fit_i8(-128, 128, 9, 1, 0));
    }
}
