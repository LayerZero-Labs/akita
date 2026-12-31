//! Portable tiled integer projection kernels.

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

/// Portable 2x4 tiled layer-0 kernel (`i32 -> i64`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_layer_i32_tile4(
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fibers: [&[i32]; 4],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    debug_assert_eq!(coeffs_i8.len(), rows * radix);
    let [z0, z1, z2, z3] = fibers;
    debug_assert_eq!(z0.len(), radix);
    debug_assert_eq!(z1.len(), radix);
    debug_assert_eq!(z2.len(), radix);
    debug_assert_eq!(z3.len(), radix);

    let mut row = 0usize;
    while row + 2 <= rows {
        let c0 = &coeffs_i8[row * radix..][..radix];
        let c1 = &coeffs_i8[(row + 1) * radix..][..radix];
        let (mut a00, mut a01, mut a02, mut a03) = (0i64, 0i64, 0i64, 0i64);
        let (mut a10, mut a11, mut a12, mut a13) = (0i64, 0i64, 0i64, 0i64);
        for p in 0..radix {
            let k0 = i64::from(c0[p]);
            let k1 = i64::from(c1[p]);
            let v0 = i64::from(z0[p]);
            let v1 = i64::from(z1[p]);
            let v2 = i64::from(z2[p]);
            let v3 = i64::from(z3[p]);
            a00 += k0 * v0;
            a01 += k0 * v1;
            a02 += k0 * v2;
            a03 += k0 * v3;
            a10 += k1 * v0;
            a11 += k1 * v1;
            a12 += k1 * v2;
            a13 += k1 * v3;
        }
        let d0 = &mut out[row * out_stride + col_off..][..4];
        d0[0] = a00;
        d0[1] = a01;
        d0[2] = a02;
        d0[3] = a03;
        let d1 = &mut out[(row + 1) * out_stride + col_off..][..4];
        d1[0] = a10;
        d1[1] = a11;
        d1[2] = a12;
        d1[3] = a13;
        row += 2;
    }
    while row < rows {
        let c0 = &coeffs_i8[row * radix..][..radix];
        let (mut a0, mut a1, mut a2, mut a3) = (0i64, 0i64, 0i64, 0i64);
        for p in 0..radix {
            let k0 = i64::from(c0[p]);
            a0 += k0 * i64::from(z0[p]);
            a1 += k0 * i64::from(z1[p]);
            a2 += k0 * i64::from(z2[p]);
            a3 += k0 * i64::from(z3[p]);
        }
        let d0 = &mut out[row * out_stride + col_off..][..4];
        d0[0] = a0;
        d0[1] = a1;
        d0[2] = a2;
        d0[3] = a3;
        row += 1;
    }
}

/// Portable single-fiber layer-0 kernel (`i32 -> i64`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_layer_i32_single(
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fiber: &[i32],
    out: &mut [i64],
    out_stride: usize,
    col_off: usize,
) {
    debug_assert_eq!(coeffs_i8.len(), rows * radix);
    debug_assert_eq!(fiber.len(), radix);
    for row in 0..rows {
        let c = &coeffs_i8[row * radix..][..radix];
        let mut acc = 0i64;
        for (&ci, &zi) in c.iter().zip(fiber) {
            acc += i64::from(ci) * i64::from(zi);
        }
        out[row * out_stride + col_off] = acc;
    }
}

/// Portable tiled `i64 -> i64` dense ternary layer for one group.
pub(crate) fn dense_layer_i64_group(
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    coeffs_group: &[i8],
    input_group: &[i64],
    out_group: &mut [i64],
) {
    let k = c_in * radix;
    let next = remaining / radix;
    debug_assert_eq!(coeffs_group.len(), c_out * k);
    debug_assert_eq!(input_group.len(), c_in * remaining);
    debug_assert_eq!(out_group.len(), c_out * next);

    let mut x_tile = vec![0i64; 4 * k];
    let mut rem = 0usize;
    while rem + 4 <= next {
        for i in 0..c_in {
            let base = i * remaining + rem * radix;
            for r in 0..4 {
                x_tile[r * k + i * radix..][..radix]
                    .copy_from_slice(&input_group[base + r * radix..][..radix]);
            }
        }
        let x0 = &x_tile[0..k];
        let x1 = &x_tile[k..2 * k];
        let x2 = &x_tile[2 * k..3 * k];
        let x3 = &x_tile[3 * k..4 * k];

        let mut o = 0usize;
        while o + 2 <= c_out {
            let c0 = &coeffs_group[o * k..][..k];
            let c1 = &coeffs_group[(o + 1) * k..][..k];
            let (mut a00, mut a01, mut a02, mut a03) = (0i64, 0i64, 0i64, 0i64);
            let (mut a10, mut a11, mut a12, mut a13) = (0i64, 0i64, 0i64, 0i64);
            for p in 0..k {
                let k0 = i64::from(c0[p]);
                let k1 = i64::from(c1[p]);
                let v0 = x0[p];
                let v1 = x1[p];
                let v2 = x2[p];
                let v3 = x3[p];
                a00 = a00.wrapping_add(k0.wrapping_mul(v0));
                a01 = a01.wrapping_add(k0.wrapping_mul(v1));
                a02 = a02.wrapping_add(k0.wrapping_mul(v2));
                a03 = a03.wrapping_add(k0.wrapping_mul(v3));
                a10 = a10.wrapping_add(k1.wrapping_mul(v0));
                a11 = a11.wrapping_add(k1.wrapping_mul(v1));
                a12 = a12.wrapping_add(k1.wrapping_mul(v2));
                a13 = a13.wrapping_add(k1.wrapping_mul(v3));
            }
            out_group[o * next + rem..][..4].copy_from_slice(&[a00, a01, a02, a03]);
            out_group[(o + 1) * next + rem..][..4].copy_from_slice(&[a10, a11, a12, a13]);
            o += 2;
        }
        while o < c_out {
            let c0 = &coeffs_group[o * k..][..k];
            let (mut a0, mut a1, mut a2, mut a3) = (0i64, 0i64, 0i64, 0i64);
            for p in 0..k {
                let k0 = i64::from(c0[p]);
                a0 = a0.wrapping_add(k0.wrapping_mul(x0[p]));
                a1 = a1.wrapping_add(k0.wrapping_mul(x1[p]));
                a2 = a2.wrapping_add(k0.wrapping_mul(x2[p]));
                a3 = a3.wrapping_add(k0.wrapping_mul(x3[p]));
            }
            out_group[o * next + rem..][..4].copy_from_slice(&[a0, a1, a2, a3]);
            o += 1;
        }
        rem += 4;
    }

    while rem < next {
        let x0 = &mut x_tile[..k];
        for i in 0..c_in {
            let src = &input_group[i * remaining + rem * radix..][..radix];
            x0[i * radix..][..radix].copy_from_slice(src);
        }
        let x0 = &x_tile[..k];
        for o in 0..c_out {
            let c0 = &coeffs_group[o * k..][..k];
            let mut acc = 0i64;
            for (&ci, &xi) in c0.iter().zip(x0) {
                acc = acc.wrapping_add(i64::from(ci).wrapping_mul(xi));
            }
            out_group[o * next + rem] = acc;
        }
        rem += 1;
    }
}

pub(crate) fn accum_selector_limb_rows(
    acc: &mut [[u64; 4]],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[super::SelectorLimbLut],
    first: bool,
) {
    if first {
        acc.fill([0; 4]);
    }
    let width = acc.len();
    let row = |row_index: usize| &bytes[row_index * stride + start..][..width];
    // Four rows at a time: each column's sums load and store once per four
    // table lookups.
    let (quads, rest) = luts.as_chunks::<4>();
    for (quad_index, [lut0, lut1, lut2, lut3]) in quads.iter().enumerate() {
        let base_row = quad_index * 4;
        let (row0, row1, row2, row3) = (
            row(base_row),
            row(base_row + 1),
            row(base_row + 2),
            row(base_row + 3),
        );
        for (column, slot) in acc.iter_mut().enumerate() {
            let entries = [
                lut0[usize::from(row0[column])],
                lut1[usize::from(row1[column])],
                lut2[usize::from(row2[column])],
                lut3[usize::from(row3[column])],
            ];
            for (limb, sum) in slot.iter_mut().enumerate() {
                *sum += entries
                    .iter()
                    .map(|entry| u64::from(entry[limb]))
                    .sum::<u64>();
            }
        }
    }
    for (offset, lut) in rest.iter().enumerate() {
        let row = row(quads.len() * 4 + offset);
        for (slot, &selector) in acc.iter_mut().zip(row) {
            for (sum, limb) in slot.iter_mut().zip(lut[usize::from(selector)]) {
                *sum += u64::from(limb);
            }
        }
    }
}
