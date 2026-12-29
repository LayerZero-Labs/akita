//! Direct checks of the layer drivers on every available backend against an
//! `i128` reference. They cover each row, fiber and element tail without
//! depending on the Rayon thread count.

use super::{dense_layer_i64_group, first_layer_i32, Backend};

const BACKENDS: [Backend; 4] = [
    Backend::Portable,
    Backend::Neon,
    Backend::Avx2,
    Backend::Avx512,
];

/// Rows or outputs per call: the tile heights 1, 2 and 4 with each remainder.
const ROWS: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];

/// Sentinel for output cells a call must not write.
const UNTOUCHED: i64 = 0x5A5A_5A5A_5A5A_5A5A;

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn ternary(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    (0..len).map(|_| (lcg(&mut state) % 3) as i8 - 1).collect()
}

/// Values that start with the extremes and then vary pseudo-randomly in
/// `-bound..=bound`.
fn values(len: usize, bound: i64, seed: u64) -> Vec<i64> {
    let mut state = seed;
    let span = u128::from(bound.unsigned_abs()) * 2 + 1;
    (0..len)
        .map(|i| match i % 7 {
            0 => bound,
            3 => -bound,
            _ => ((u128::from(lcg(&mut state)) % span) as i128 - i128::from(bound)) as i64,
        })
        .collect()
}

fn available() -> impl Iterator<Item = Backend> {
    BACKENDS
        .into_iter()
        .filter(|backend| backend.is_available())
}

#[test]
fn first_layer_matches_i128_reference_for_every_tail() {
    for (case, (rows, radix)) in ROWS
        .into_iter()
        .flat_map(|rows| [1, 3, 4, 7, 8, 9, 15, 16, 17, 33].map(|radix| (rows, radix)))
        .enumerate()
    {
        let coeffs = ternary(rows * radix, case as u64);
        // Up to eleven fibers, the last one full, one short or one element long.
        for short in [0, 1, radix - 1] {
            let len = (11 * radix).saturating_sub(short);
            let z: Vec<i32> = values(len, i64::from(i32::MAX), 7 * case as u64 + short as u64)
                .into_iter()
                .map(|v| {
                    if v == -i64::from(i32::MAX) {
                        i32::MIN
                    } else {
                        v as i32
                    }
                })
                .collect();
            let active = len.div_ceil(radix);
            for fibers in [0..active, 1..active, 3..active.min(9), 0..active.min(5)] {
                let width = fibers.len();
                let stride = width + 2;
                let expected: Vec<i128> = (0..rows)
                    .flat_map(|row| {
                        let (coeffs, z) = (&coeffs, &z);
                        fibers.clone().map(move |fiber| {
                            (0..radix)
                                .filter(|&p| fiber * radix + p < z.len())
                                .map(|p| {
                                    i128::from(coeffs[row * radix + p])
                                        * i128::from(z[fiber * radix + p])
                                })
                                .sum()
                        })
                    })
                    .collect();
                for backend in available() {
                    let mut out = vec![UNTOUCHED; rows * stride];
                    first_layer_i32(
                        backend,
                        &coeffs,
                        radix,
                        &z,
                        fibers.clone(),
                        &mut out,
                        stride,
                    );
                    for row in 0..rows {
                        let got = &out[row * stride..][..stride];
                        let want = &expected[row * width..][..width];
                        assert!(
                            got[..width].iter().zip(want).all(|(&g, &w)| i128::from(g) == w),
                            "{backend:?} rows={rows} radix={radix} len={len} fibers={fibers:?} row={row}"
                        );
                        assert_eq!(
                            got[width..],
                            [UNTOUCHED; 2],
                            "{backend:?} wrote past its fibers"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dense_layer_matches_i128_reference_for_every_tail() {
    let mut case = 0u64;
    for c_in in [1, 2, 3] {
        for radix in [1, 2, 3, 4, 5, 8, 16, 17] {
            for next in [1, 2, 3, 4, 5, 6, 9] {
                for c_out in ROWS {
                    case += 1;
                    let k = c_in * radix;
                    let remaining = next * radix;
                    let coeffs = ternary(c_out * k, case);
                    // Every sum of `k` such terms fits in `i64`.
                    let input = values(c_in * remaining, i64::MAX / k as i64, case);
                    let expected: Vec<i128> = (0..c_out * next)
                        .map(|cell| {
                            let (o, rem) = (cell / next, cell % next);
                            (0..c_in)
                                .flat_map(|i| (0..radix).map(move |a| (i, a)))
                                .map(|(i, a)| {
                                    i128::from(coeffs[o * k + i * radix + a])
                                        * i128::from(input[i * remaining + rem * radix + a])
                                })
                                .sum()
                        })
                        .collect();
                    for backend in available() {
                        let mut out = vec![UNTOUCHED; c_out * next];
                        dense_layer_i64_group(
                            backend, c_in, radix, remaining, &coeffs, &input, &mut out,
                        );
                        assert!(
                            out.iter().zip(&expected).all(|(&g, &w)| i128::from(g) == w),
                            "{backend:?} c_in={c_in} radix={radix} next={next} c_out={c_out}"
                        );
                    }
                }
            }
        }
    }
}
