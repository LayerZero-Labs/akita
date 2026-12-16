use super::*;
use jolt_field::{Prime64Offset59, Ring};

type F = Prime64Offset59;
const D: usize = 64;
const MODULUS: i64 = 8_404_993;

fn centered(value: i64) -> i64 {
    let residue = value.rem_euclid(MODULUS);
    if residue > (MODULUS - 1) / 2 {
        residue - MODULUS
    } else {
        residue
    }
}

/// Deterministic values in `[-bound, bound]`.
fn sequence(seed: &mut u64, bound: i64) -> i64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let span = (2 * bound + 1) as u64;
    ((*seed >> 33) % span) as i64 - bound
}

#[test]
fn single_prime_product_matches_schoolbook_residues() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (3usize, 9usize);
    let mut seed = 7u64;
    let matrix_coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix =
        SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &matrix_coefficients).unwrap();
    let log_basis = 3u32;
    let widths = [num_cols, num_cols - 2];
    let digits: Vec<Vec<[i8; D]>> = widths
        .iter()
        .map(|&width| {
            (0..width)
                .map(|_| from_fn(|_| sequence(&mut seed, 3) as i8))
                .collect()
        })
        .collect();
    let blocks: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
    let source = DigitRows {
        blocks: &blocks,
        digit_abs_bound: balanced_digit_abs_bound(log_basis),
    };
    let mut start = 0;
    let ranges: Vec<Range<usize>> = widths
        .iter()
        .map(|&width| {
            let range = start..start + width;
            start = range.end;
            range
        })
        .collect();
    let products = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        DigitShape {
            num_digits: 1,
            log_basis,
        },
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(products.len(), widths.len());
    for (block, product) in digits.iter().zip(&products) {
        assert_eq!(product.len(), num_rows);
        for (row, ring) in product.iter().enumerate() {
            let mut expected = [0i64; D];
            for (column, digit) in block.iter().enumerate() {
                let entry = &matrix_coefficients[(row * num_cols + column) * D..][..D];
                for (i, &a) in entry.iter().enumerate() {
                    for (j, &s) in digit.iter().enumerate() {
                        let term = i64::from(a) * i64::from(s);
                        if i + j < D {
                            expected[i + j] = (expected[i + j] + term).rem_euclid(MODULUS);
                        } else {
                            expected[i + j - D] = (expected[i + j - D] - term).rem_euclid(MODULUS);
                        }
                    }
                }
            }
            for (coefficient, &value) in ring.coefficients().iter().zip(&expected) {
                assert_eq!(*coefficient, F::from_i64(centered(value)));
            }
        }
    }
}

#[test]
fn degree_1024_product_matches_schoolbook() {
    const N: usize = 1024;
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let mut seed = 7;
    let coefficients: Vec<i32> = (0..2 * N)
        .map(|_| sequence(&mut seed, MODULUS / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<N>::prepare(prime, 2, 1, &coefficients).unwrap();
    let digit: [[i8; N]; 1] = [from_fn(|_| sequence(&mut seed, 3) as i8)];
    let source = DigitRows {
        blocks: &[&digit[..]],
        digit_abs_bound: balanced_digit_abs_bound(3),
    };
    let products = single_prime_mat_vec_blocks_i8::<F, _, N>(
        &matrix,
        &source,
        core::slice::from_ref(&(0..1)),
        DigitShape {
            num_digits: 1,
            log_basis: 3,
        },
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(products.len(), 1);
    assert_eq!(products[0].len(), 2);
    for (row, ring) in products[0].iter().enumerate() {
        let expected = schoolbook_row(&coefficients, 1, row, &digit).map(centered);
        // Independent packed-integer convolution. Cyclic wrap flips these signs.
        assert_eq!(expected[0], [-2_330_260, 2_739_895][row]);
        for (&actual, value) in ring.coefficients().iter().zip(expected) {
            assert_eq!(actual, F::from_i64(value));
        }
    }
}

const NUM_ROWS: usize = 2;
/// Period, in planes, of the zero pattern of the zero-run tests.
const PERIOD: usize = 64;
/// Zero planes at the end of every period.
const ZERO_RUN: usize = 5;
const NUM_COLS: usize = 3 * PERIOD;

/// Coefficients of row `row` of the product with `block`, in `[0, MODULUS)`,
/// by the schoolbook rule for `X^N + 1`. Zero planes are multiplied like
/// any other.
fn schoolbook_row<const N: usize>(
    coefficients: &[i32],
    num_cols: usize,
    row: usize,
    block: &[[i8; N]],
) -> [i64; N] {
    let mut sums = [0i64; N];
    for (column, digit) in block.iter().enumerate() {
        let entry = &coefficients[(row * num_cols + column) * N..][..N];
        for (i, &a) in entry.iter().enumerate() {
            for (j, &s) in digit.iter().enumerate() {
                let term = i64::from(a) * i64::from(s);
                if i + j < N {
                    sums[i + j] += term;
                } else {
                    sums[i + j - N] -= term;
                }
            }
        }
    }
    sums.map(|sum| sum.rem_euclid(MODULUS))
}

/// A plane the zero test keeps: its last coefficient is one.
fn live_plane(seed: &mut u64) -> [i8; D] {
    let mut plane: [i8; D] = from_fn(|_| sequence(seed, 3) as i8);
    plane[D - 1] = 1;
    plane
}

/// A block of `width` planes that are zero exactly where `is_zero` says.
fn block_with_zero_planes(
    seed: &mut u64,
    width: usize,
    is_zero: impl Fn(usize) -> bool,
) -> Vec<[i8; D]> {
    (0..width)
        .map(|column| {
            if is_zero(column) {
                [0; D]
            } else {
                live_plane(seed)
            }
        })
        .collect()
}

/// Checks the product of the blocks `digits` against the same kernel
/// without its zero test and against schoolbook residues.
fn assert_matches_product_without_zero_test(digits: &[Vec<[i8; D]>]) {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let mut seed = 11u64;
    let coefficients: Vec<i32> = (0..NUM_ROWS * NUM_COLS * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, NUM_ROWS, NUM_COLS, &coefficients).unwrap();
    let log_basis = 3u32;
    let shape = DigitShape {
        num_digits: 1,
        log_basis,
    };
    let digit_bound = balanced_digit_abs_bound(log_basis);
    let blocks: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
    let source = DigitRows {
        blocks: &blocks,
        digit_abs_bound: digit_bound,
    };
    let mut start = 0;
    let ranges: Vec<Range<usize>> = digits
        .iter()
        .map(|block| {
            let range = start..start + block.len();
            start = range.end;
            range
        })
        .collect();
    let products = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(NUM_COLS).collect();
    let without_zero_test = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, false>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    assert_eq!(products, without_zero_test);
    assert_eq!(products.len(), digits.len());
    for (block, product) in digits.iter().zip(&products) {
        assert_eq!(product.len(), NUM_ROWS);
        for (row, ring) in product.iter().enumerate() {
            let expected = schoolbook_row(&coefficients, NUM_COLS, row, block);
            for (coefficient, &value) in ring.coefficients().iter().zip(&expected) {
                assert_eq!(*coefficient, F::from_i64(centered(value)));
            }
        }
    }
}

#[test]
fn zero_plane_skip_keeps_product_without_zero_planes() {
    let mut seed = 21u64;
    // Widths below, at and above one lazy-dot batch, and a full matrix row.
    let digits: Vec<Vec<[i8; D]>> = [1, 5, 6, 7, 20, NUM_COLS]
        .into_iter()
        .map(|width| block_with_zero_planes(&mut seed, width, |_| false))
        .collect();
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn zero_plane_skip_keeps_product_with_periodic_zero_runs() {
    let mut seed = 22u64;
    // The last planes of every period are zero. Against batches of six the
    // zero run of the first three periods starts five, three and one planes
    // into a batch. The blocks end right after a zero run, with the last
    // batch whole or cut short, and inside a zero run.
    let tail = |column: usize| column % PERIOD >= PERIOD - ZERO_RUN;
    let digits: Vec<Vec<[i8; D]>> = [PERIOD, 2 * PERIOD, 3 * PERIOD, 3 * PERIOD - 2]
        .into_iter()
        .map(|width| block_with_zero_planes(&mut seed, width, tail))
        .collect();
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn zero_plane_skip_keeps_product_with_zero_runs_at_every_batch_offset() {
    let mut seed = 23u64;
    // Segment `s` of twelve planes holds a run of zero planes that starts
    // `s` planes into a batch of six.
    let run = |column: usize| (column / 12..column / 12 + ZERO_RUN).contains(&(column % 12));
    let digits = vec![block_with_zero_planes(&mut seed, 72, run)];
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn zero_plane_skip_keeps_product_with_one_zero_plane_at_batch_ends() {
    let mut seed = 24u64;
    // With batches of six: the first plane of the block, the last plane of
    // a batch, the first plane of a batch, and the last plane of the block.
    let zero = |column: usize| [0, 11, 18, 23].contains(&column);
    let digits = vec![block_with_zero_planes(&mut seed, 24, zero)];
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn zero_plane_skip_keeps_product_with_a_zero_block() {
    let mut seed = 25u64;
    let digits = vec![
        block_with_zero_planes(&mut seed, 20, |_| false),
        vec![[0; D]; 20],
        block_with_zero_planes(&mut seed, 9, |_| false),
    ];
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn zero_plane_skip_keeps_product_when_every_plane_is_zero() {
    let digits = vec![vec![[0i8; D]; NUM_COLS], vec![[0i8; D]; 7]];
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn zero_plane_skip_keeps_planes_with_some_zero_coefficients() {
    let mut seed = 26u64;
    // Planes with one nonzero coefficient, and a plane that is zero past a
    // nonzero prefix, between zero planes: none of them may be left out.
    let single = |index: usize, value: i8| {
        let mut plane = [0i8; D];
        plane[index] = value;
        plane
    };
    let mut prefix = live_plane(&mut seed);
    prefix[D / 4..].fill(0);
    prefix[0] = -1;
    let digits = vec![vec![
        single(0, 1),
        [0; D],
        single(D - 1, -1),
        prefix,
        [0; D],
        single(D / 2, 2),
        single(D - 1, 3),
        live_plane(&mut seed),
        prefix,
        [0; D],
        [0; D],
        single(1, -3),
        prefix,
    ]];
    assert_matches_product_without_zero_test(&digits);
}

#[test]
fn single_prime_tiled_path_matches_untiled_with_mixed_widths_and_zero_planes() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 260usize);
    let mut seed = 99u64;
    let coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let digits: Vec<Vec<[i8; D]>> = (0..37usize)
        .map(|b| {
            let width = if b == 36 {
                113
            } else if b % 5 == 0 {
                190
            } else {
                num_cols
            };
            (0..width)
                .map(|col| {
                    if (b + col) % 11 == 0 {
                        [0i8; D]
                    } else {
                        from_fn(|_| i8::from(sequence(&mut seed, 1) > 0))
                    }
                })
                .collect()
        })
        .collect();
    let blocks: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
    let source = DigitRows {
        blocks: &blocks,
        digit_abs_bound: digit_bound,
    };
    let mut start = 0;
    let ranges: Vec<Range<usize>> = digits
        .iter()
        .map(|block| {
            let r = start..start + block.len();
            start = r.end;
            r
        })
        .collect();
    let tiled = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let untiled = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    assert_eq!(tiled, untiled);
}

#[test]
fn single_prime_prepare_and_tiled_match_reference_on_boundary_inputs() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let half = prime.half() as i32;
    let (num_rows, num_cols) = (4usize, 257usize);
    let mut coefficients = vec![0i32; num_rows * num_cols * D];
    for entry in 0..num_rows * num_cols {
        let base = entry * D;
        match entry % 5 {
            0 => {} // all zero
            1 => coefficients[base..base + D].fill(1),
            2 => coefficients[base..base + D].fill(half),
            3 => coefficients[base..base + D].fill(-half),
            _ => {
                for j in 0..D {
                    coefficients[base + j] = if j % 2 == 0 { half } else { -half };
                }
            }
        }
    }
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    // Verify prepare matches direct field-ring conversion entry by entry on first 10 entries.
    let row_major_entries = matrix.to_row_major_entries();
    for entry in 0..10 {
        let chunk = &coefficients[entry * D..(entry + 1) * D];
        let ring = CyclotomicRing::<F, D>::from_coefficients(from_fn(|j| {
            let c = chunk[j];
            if c >= 0 {
                F::from_u64(c as u64)
            } else {
                -F::from_u64(c.unsigned_abs() as u64)
            }
        }));
        let expected = CyclotomicCrtNtt::from_ring(&ring, &matrix.params);
        assert_eq!(row_major_entries[entry], expected, "prepare entry {entry}");
    }

    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let digits: Vec<Vec<[i8; D]>> = (0..33usize)
        .map(|b| {
            let width = if b == 32 { 131 } else { num_cols };
            let fill = match b % 4 {
                0 => [0i8; D],
                1 => [1i8; D],
                2 => [3i8; D],
                _ => [-4i8; D],
            };
            vec![fill; width]
        })
        .collect();
    let blocks: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
    let source = DigitRows {
        blocks: &blocks,
        digit_abs_bound: digit_bound,
    };
    let mut start = 0;
    let ranges: Vec<Range<usize>> = digits
        .iter()
        .map(|block| {
            let r = start..start + block.len();
            start = r.end;
            r
        })
        .collect();
    let tiled = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let untiled = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    assert_eq!(tiled, untiled);
}

#[test]
fn single_prime_matrix_refuses_bad_inputs() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    assert!(SinglePrimeMatrix::<D>::prepare(prime, 1, 1, &[0; D - 1]).is_err());
    let mut not_centered = [0i32; D];
    not_centered[0] = 4_202_497;
    assert!(SinglePrimeMatrix::<D>::prepare(prime, 1, 1, &not_centered).is_err());
    assert!(SinglePrimeMatrix::<D>::prepare(prime, 0, 1, &[]).is_err());
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, 1, 1, &[1; D]).unwrap();
    let wide = vec![[0i8; D]; 2];
    let blocks: Vec<&[[i8; D]]> = vec![wide.as_slice()];
    let source = DigitRows {
        blocks: &blocks,
        digit_abs_bound: balanced_digit_abs_bound(3),
    };
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    assert!(single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        std::slice::from_ref(&(0..2)),
        shape,
        I8CommitPolicy::Dense
    )
    .is_err());
    assert!(single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        std::slice::from_ref(&(0..1)),
        shape,
        I8CommitPolicy::Recursive { raw: false }
    )
    .is_err());
}

#[test]
fn single_prime_4row_colmajor_matches_rowmajor_across_max_lazy_batch() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 410usize);
    let mut seed = 0x9988_7766_5544_3322_u64;
    let matrix_coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix =
        SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &matrix_coefficients).unwrap();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 2,
    };
    let digit_bound = balanced_digit_abs_bound(2);
    let digits: Vec<Vec<[i8; D]>> = (0..10usize)
        .map(|b| {
            let width = if b == 9 { 391 } else { num_cols };
            (0..width)
                .map(|c| {
                    if (b + c) % 11 == 0 {
                        [0i8; D]
                    } else {
                        from_fn(|k| ((b * 7 + c * 13 + k) % 2) as i8)
                    }
                })
                .collect()
        })
        .collect();
    let blocks: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
    let source = DigitRows {
        blocks: &blocks,
        digit_abs_bound: digit_bound,
    };
    let mut start = 0;
    let ranges: Vec<Range<usize>> = digits
        .iter()
        .map(|block| {
            let r = start..start + block.len();
            start = r.end;
            r
        })
        .collect();
    let colmajor = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let reference = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    assert_eq!(colmajor, reference);
}

fn assert_negate_binary_size<const N: usize>() {
    // All-zero plane.
    let zeros = [0_i8; N];
    let mut dst = [1_i8; N];
    assert!(negate_binary_plane_or_zero(&zeros, &mut dst).unwrap());
    assert_eq!(dst, [0_i8; N]);
    let mut inplace = zeros;
    negate_binary_slice_in_place(&mut inplace).unwrap();
    assert_eq!(inplace, [0_i8; N]);

    // All-(-1) plane.
    let ones = [-1_i8; N];
    assert!(!negate_binary_plane_or_zero(&ones, &mut dst).unwrap());
    assert_eq!(dst, [1_i8; N]);
    let mut inplace = ones;
    negate_binary_slice_in_place(&mut inplace).unwrap();
    assert_eq!(inplace, [1_i8; N]);

    // Mixed deterministic pattern compared against scalar.
    let mixed: [i8; N] = from_fn(|i| if (i * 7 + 3) % 5 < 2 { -1 } else { 0 });
    let mut dst_ref = [0_i8; N];
    let z_ref = negate_binary_plane_or_zero_scalar(&mixed, &mut dst_ref).unwrap();
    let z_act = negate_binary_plane_or_zero(&mixed, &mut dst).unwrap();
    assert_eq!(z_act, z_ref);
    assert_eq!(dst, dst_ref);
    let mut inplace = mixed;
    negate_binary_slice_in_place(&mut inplace).unwrap();
    assert_eq!(inplace, dst_ref);

    // Single invalid byte at start, middle, and last index rejected.
    for &bad_val in &[1_i8, -2_i8, 127_i8, -128_i8] {
        for pos in [0, N / 2, N - 1] {
            let mut bad = zeros;
            bad[pos] = bad_val;
            assert!(negate_binary_plane_or_zero(&bad, &mut dst).is_err());
            let mut bad_in = bad;
            assert!(negate_binary_slice_in_place(&mut bad_in).is_err());
        }
    }
}

#[test]
fn negate_binary_plane_and_inplace_match_scalar() {
    assert_negate_binary_size::<1>();
    assert_negate_binary_size::<15>();
    assert_negate_binary_size::<16>();
    assert_negate_binary_size::<17>();
    assert_negate_binary_size::<31>();
    assert_negate_binary_size::<64>();
    assert_negate_binary_size::<512>();
}

mod negated_bits;
