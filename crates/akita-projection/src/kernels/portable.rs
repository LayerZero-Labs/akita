//! Portable integer projection kernels. The SIMD backends also use them for
//! the elements, rows and columns that do not fill a whole vector or tile.

use super::{common_len, Dot, SelectorLimbLut};

/// The portable backend.
pub(crate) struct Portable;

impl<T: Copy + Into<i64>> Dot<T> for Portable {
    const STEP: usize = 1;

    /// # Safety
    ///
    /// None: this backend uses no special instructions.
    unsafe fn dot<const R: usize, const F: usize>(c: [&[i8]; R], x: [&[T]; F]) -> [[i64; F]; R] {
        let n = common_len(&c, &x);
        let (c, x) = (c.map(|c| &c[..n]), x.map(|x| &x[..n]));
        let mut sums = [[0i64; F]; R];
        for p in 0..n {
            for (sums, c) in sums.iter_mut().zip(c) {
                let k = i64::from(c[p]);
                for (sum, x) in sums.iter_mut().zip(x) {
                    *sum += k * x[p].into();
                }
            }
        }
        sums
    }
}

/// Compute `(sum_a z_a^2, max_a |z_a|)` in portable Rust.
#[inline]
pub(crate) fn l2_sq_and_max_abs_i32(z: &[i32]) -> (u128, u32) {
    let mut sum = 0u128;
    let mut max_abs = 0u32;
    for &v in z {
        let a = v.unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
        let a64 = u64::from(a);
        sum += u128::from(a64 * a64);
    }
    (sum, max_abs)
}

pub(crate) fn accum_selector_limb_rows(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[SelectorLimbLut],
    first: bool,
) {
    if first {
        acc.fill([0; 4]);
    }
    let width = acc.len();
    for (row_index, lut) in luts.iter().enumerate() {
        let row = &bytes[row_index * stride + start..][..width];
        for (slot, &selector) in acc.iter_mut().zip(row) {
            for (sum, limb) in slot.iter_mut().zip(lut[usize::from(selector)]) {
                *sum += u64::from(limb);
            }
        }
    }
}
