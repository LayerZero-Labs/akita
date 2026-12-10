use super::*;

#[test]
fn mat_vec_mul_digits_i8_matches_num_digits_one_roundtrip() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..3)
        .map(|i| {
            (0..6)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = (i as i64 * 19 + j as i64 * 7 + k as i64) % 7;
                        F::from_i64(raw - 3)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let digit_blocks: Vec<Vec<[i8; D]>> = vec![
        (0..6)
            .map(|j| std::array::from_fn(|k| ((j + 2 * k) % 7) as i8 - 3))
            .collect(),
        (0..4)
            .map(|j| std::array::from_fn(|k| ((2 * j + k) % 7) as i8 - 3))
            .collect(),
        vec![],
    ];

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = digit_blocks
        .iter()
        .map(|block| {
            block
                .iter()
                .map(|digit| {
                    let coeffs = std::array::from_fn(|k| F::from_i64(digit[k] as i64));
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();
    let digit_block_slices: Vec<&[[i8; D]]> = digit_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let via_roundtrip = mat_vec_mul_i8_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                1,
                log_basis,
                &params,
            );
            let direct = mat_vec_mul_digits_i8_with_params_for_log_basis(
                &ntt_mat,
                &digit_block_slices,
                log_basis,
                &params,
            );
            assert_eq!(via_roundtrip, direct);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_i8_matches_direct_digits_on_block_parallel_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..2)
        .map(|i| {
            (0..6)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((17 * i as i64 + 5 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let digit_blocks: Vec<Vec<[i8; D]>> = (0..16)
        .map(|block_idx| {
            (0..6)
                .map(|digit_idx| {
                    std::array::from_fn(|k| {
                        (((block_idx as i16 * 3 + digit_idx as i16 * 5 + k as i16) % 7) - 3) as i8
                    })
                })
                .collect()
        })
        .collect();

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = digit_blocks
        .iter()
        .map(|block| {
            block
                .chunks(num_digits)
                .map(|digits_for_ring| {
                    let coeffs = std::array::from_fn(|k| {
                        let mut acc = 0i64;
                        let mut place = 1i64;
                        for digit in digits_for_ring {
                            acc += i64::from(digit[k]) * place;
                            place <<= log_basis;
                        }
                        F::from_i64(acc)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();
    let digit_block_slices: Vec<&[[i8; D]]> = digit_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let via_roundtrip = mat_vec_mul_i8_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let direct = mat_vec_mul_digits_i8_with_params_for_log_basis(
                &ntt_mat,
                &digit_block_slices,
                log_basis,
                &params,
            );
            assert_eq!(via_roundtrip, direct);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_i8_roundtrip_matches_direct_digits_on_multi_tile_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;
    let num_live_blocks = 4;
    let rings_per_block = 1_400;
    let digits_per_block = rings_per_block * num_digits;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..5)
        .map(|i| {
            (0..digits_per_block)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((17 * i as i64 + 5 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let digit_blocks: Vec<Vec<[i8; D]>> = (0..num_live_blocks)
        .map(|block_idx| {
            (0..digits_per_block)
                .map(|digit_idx| {
                    std::array::from_fn(|k| {
                        (((block_idx as i16 * 3 + digit_idx as i16 * 5 + k as i16) % 7) - 3) as i8
                    })
                })
                .collect()
        })
        .collect();

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = digit_blocks
        .iter()
        .map(|block| {
            block
                .chunks(num_digits)
                .map(|digits_for_ring| {
                    let coeffs = std::array::from_fn(|k| {
                        let mut acc = 0i64;
                        let mut place = 1i64;
                        for digit in digits_for_ring {
                            acc += i64::from(digit[k]) * place;
                            place <<= log_basis;
                        }
                        F::from_i64(acc)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();
    let digit_block_slices: Vec<&[[i8; D]]> = digit_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let via_roundtrip = mat_vec_mul_i8_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let dense = mat_vec_mul_i8_dense_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let direct = mat_vec_mul_digits_i8_with_params_for_log_basis(
                &ntt_mat,
                &digit_block_slices,
                log_basis,
                &params,
            );
            assert_eq!(via_roundtrip, direct);
            assert_eq!(dense, direct);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_i8_dense_fast_path_matches_generic_on_block_parallel_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..2)
        .map(|i| {
            (0..6)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((13 * i as i64 + 7 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = (0..16)
        .map(|block_idx| {
            (0..2)
                .map(|ring_idx| {
                    let coeffs = std::array::from_fn(|k| {
                        let d0 = ((block_idx as i64 + 2 * ring_idx as i64 + k as i64) % 7) - 3;
                        let d1 = ((2 * block_idx as i64 + ring_idx as i64 + 3 * k as i64) % 7) - 3;
                        let d2 = ((3 * block_idx as i64 + ring_idx as i64 + 5 * k as i64) % 7) - 3;
                        F::from_i64(d0 + (d1 << log_basis) + (d2 << (2 * log_basis)))
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let generic = mat_vec_mul_i8_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let dense = mat_vec_mul_i8_dense_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            assert_eq!(dense, generic);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_i8_dense_single_row_matches_generic_on_block_parallel_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = vec![(0..6)
        .map(|j| {
            let coeffs = std::array::from_fn(|k| {
                let raw = ((7 * j as i64 + k as i64) % 9) - 4;
                F::from_i64(raw)
            });
            CyclotomicRing::from_coefficients(coeffs)
        })
        .collect()];

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = (0..16)
        .map(|block_idx| {
            (0..2)
                .map(|ring_idx| {
                    let coeffs = std::array::from_fn(|k| {
                        let d0 = ((block_idx as i64 + 2 * ring_idx as i64 + k as i64) % 7) - 3;
                        let d1 = ((2 * block_idx as i64 + ring_idx as i64 + 3 * k as i64) % 7) - 3;
                        let d2 = ((3 * block_idx as i64 + ring_idx as i64 + 5 * k as i64) % 7) - 3;
                        F::from_i64(d0 + (d1 << log_basis) + (d2 << (2 * log_basis)))
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let generic = mat_vec_mul_i8_dense_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let single = super::mat_vec_mul_i8_dense_single_row_with_params(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            )
            .unwrap();
            let generic_single: Vec<CyclotomicRing<F, D>> =
                generic.into_iter().map(|row| row[0]).collect();
            assert_eq!(single, generic_single);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_i8_dense_three_rows_match_schoolbook_on_block_parallel_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..3)
        .map(|i| {
            (0..6)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((17 * i as i64 + 9 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = (0..16)
        .map(|block_idx| {
            (0..2)
                .map(|ring_idx| {
                    let coeffs = std::array::from_fn(|k| {
                        let d0 = ((block_idx as i64 + 2 * ring_idx as i64 + k as i64) % 7) - 3;
                        let d1 = ((2 * block_idx as i64 + ring_idx as i64 + 3 * k as i64) % 7) - 3;
                        let d2 = ((3 * block_idx as i64 + ring_idx as i64 + 5 * k as i64) % 7) - 3;
                        F::from_i64(d0 + (d1 << log_basis) + (d2 << (2 * log_basis)))
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let generic = mat_vec_mul_i8_dense_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let digit_blocks: Vec<Vec<[i8; D]>> = ring_blocks
                .iter()
                .map(|block| decompose_block_i8(block, num_digits, log_basis))
                .collect();
            let reference = schoolbook_digit_mat_vec(&mat, &digit_blocks);
            assert_eq!(generic, reference);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_digits_i8_three_rows_match_schoolbook_on_block_parallel_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..3)
        .map(|i| {
            (0..6)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((17 * i as i64 + 9 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let digit_blocks: Vec<Vec<[i8; D]>> = (0..16)
        .map(|block_idx| {
            (0..6)
                .map(|digit_idx| {
                    std::array::from_fn(|k| {
                        (((block_idx as i64 + 2 * digit_idx as i64 + k as i64) % 7) - 3) as i8
                    })
                })
                .collect()
        })
        .collect();

    let digit_block_slices: Vec<&[[i8; D]]> = digit_blocks.iter().map(Vec::as_slice).collect();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let generic = mat_vec_mul_digits_i8_with_params_for_log_basis::<
                F,
                i32,
                Q32_NUM_PRIMES,
                D,
            >(&ntt_mat, &digit_block_slices, log_basis, &params);
            let reference = schoolbook_digit_mat_vec(&mat, &digit_blocks);
            assert_eq!(generic, reference);
        }
        _ => panic!("unexpected parameter family"),
    }
}

// Block-parallel and column-tiled matvec must produce byte-identical ring output for
// wide rows (n_a 5..=7) across EVERY CRT+NTT parameter family the commit path can
// select: Q32 (<= 32-bit moduli), Q64 (64-bit), and Q128 (fp128). Raising
// `DENSE_I8_BLOCK_PARALLEL_MAX_ROWS` only changes which path runs, never the result,
// so this guards that invariant for all field families, not just fp32. One `#[test]`
// per family pinpoints a regression to the offending CRT family.
macro_rules! block_parallel_matches_column_tiled_wide_rows_test {
    ($name:ident, $field:ty, $d:literal, $variant:ident, $width:ident, $num_primes:ident) => {
        #[test]
        fn $name() {
            type F = $field;
            const D: usize = $d;
            // Wide enough to push the column-tiled reference path across >= 2 cache tiles
            // on both aarch64 (4 MiB L2) and x86_64 (1 MiB L2), so the block-parallel
            // single-accumulator result is checked against the tiled
            // accumulate-then-`add_ntt_into` combine.
            let width = 5_500;
            // Keep the reference on the column-tiled path:
            // `mat_vec_mul_digits_i8_with_params` only takes the block-parallel branch
            // when `num_live_blocks >= 16`.
            let num_live_blocks = 2;

            let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..7)
                .map(|i| {
                    (0..width)
                        .map(|j| {
                            let coeffs = std::array::from_fn(|k| {
                                let raw = ((17 * i as i64 + 9 * j as i64 + k as i64) % 9) - 4;
                                F::from_i64(raw)
                            });
                            CyclotomicRing::from_coefficients(coeffs)
                        })
                        .collect()
                })
                .collect();

            let digit_blocks: Vec<Vec<[i8; D]>> = (0..num_live_blocks)
                .map(|block_idx| {
                    (0..width)
                        .map(|digit_idx| {
                            std::array::from_fn(|k| {
                                (((block_idx as i64 + 2 * digit_idx as i64 + k as i64) % 7) - 3)
                                    as i8
                            })
                        })
                        .collect()
                })
                .collect();
            let digit_block_slices: Vec<&[[i8; D]]> =
                digit_blocks.iter().map(Vec::as_slice).collect();

            match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
                ProtocolCrtNttParams::$variant(params) => {
                    let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
                    let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
                    let log_basis = 3;
                    for n_a in 5..=7 {
                        let column_tiled =
                            mat_vec_mul_digits_i8_with_params::<F, $width, $num_primes, D>(
                                &ntt_mat[..n_a],
                                &digit_block_slices,
                                log_basis,
                                &params,
                            )
                            .unwrap();
                        let source = crate::sources::block_digits::DigitRows {
                            blocks: &digit_block_slices,
                            digit_abs_bound: super::balanced_digit_abs_bound(log_basis),
                        };
                        let mut start = 0;
                        let ranges = digit_block_slices
                            .iter()
                            .map(|block| {
                                let range = start..start + block.len();
                                start = range.end;
                                range
                            })
                            .collect::<Vec<_>>();
                        let block_parallel = super::mat_vec_mul_digits_i8_block_parallel::<
                            F,
                            _,
                            $width,
                            $num_primes,
                            D,
                            true,
                        >(
                            &ntt_mat[..n_a],
                            &source,
                            &ranges,
                            crate::sources::block_digits::DigitShape {
                                num_digits: 1,
                                log_basis,
                            },
                            super::balanced_digit_abs_bound(log_basis),
                            &params,
                        )
                        .unwrap();
                        assert_eq!(
                            block_parallel, column_tiled,
                            "block-parallel must match column-tiled for n_a={n_a}"
                        );
                    }
                }
                _ => panic!("unexpected parameter family"),
            }
        }
    };
}

block_parallel_matches_column_tiled_wide_rows_test!(
    mat_vec_mul_digits_i8_block_parallel_matches_column_tiled_for_wide_rows,
    Fp64<4294967197>,
    64,
    Q32,
    i32,
    Q32_NUM_PRIMES
);
block_parallel_matches_column_tiled_wide_rows_test!(
    mat_vec_mul_digits_i8_block_parallel_matches_column_tiled_for_wide_rows_q64,
    Prime64Offset59,
    64,
    Q64,
    i32,
    Q64_NUM_PRIMES
);
block_parallel_matches_column_tiled_wide_rows_test!(
    mat_vec_mul_digits_i8_block_parallel_matches_column_tiled_for_wide_rows_q128,
    Prime128Offset275,
    64,
    Q128,
    i32,
    Q128_NUM_PRIMES
);

#[test]
fn mat_vec_mul_digits_i8_sparse_batches_match_schoolbook() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_live_blocks = 7;
    let digits_per_block = 5;
    let total_planes = num_live_blocks * digits_per_block;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..5)
        .map(|i| {
            (0..digits_per_block)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((13 * i as i64 + 17 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let positions: Vec<(usize, usize)> = (0..total_planes)
        .map(|idx| {
            let permuted = (idx * 11) % total_planes;
            (permuted % num_live_blocks, permuted / num_live_blocks)
        })
        .collect();

    for live_count in [0usize, 15, 16, 17, 31] {
        let mut digit_blocks = vec![vec![[0i8; D]; digits_per_block]; num_live_blocks];
        for (live_idx, &(block_idx, col)) in positions.iter().take(live_count).enumerate() {
            digit_blocks[block_idx][col] = std::array::from_fn(|k| {
                let raw = ((live_idx as i16 * 5 + col as i16 * 3 + k as i16) % 7) - 3;
                if raw == 0 {
                    1
                } else {
                    raw as i8
                }
            });
        }

        let digit_block_slices: Vec<&[[i8; D]]> = digit_blocks.iter().map(Vec::as_slice).collect();
        match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
            ProtocolCrtNttParams::Q32(params) => {
                let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
                let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
                let expected = schoolbook_digit_mat_vec(&mat, &digit_blocks);
                let block_path =
                    mat_vec_mul_digits_i8_with_params_for_log_basis::<F, i32, Q32_NUM_PRIMES, D>(
                        &ntt_mat,
                        &digit_block_slices,
                        log_basis,
                        &params,
                    );
                assert_eq!(block_path, expected, "block path mismatch at {live_count}");
            }
            _ => panic!("unexpected parameter family"),
        }
    }
}

#[test]
fn mat_vec_mul_digits_i8_sparse_ragged_tail_matches_schoolbook() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_live_blocks = 7;
    let digits_per_block = 5;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..5)
        .map(|i| {
            (0..digits_per_block)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((19 * i as i64 + 7 * j as i64 + 3 * k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let mut digit_blocks = vec![vec![[0i8; D]; digits_per_block]; num_live_blocks];
    for col in 0..(digits_per_block - 1) {
        for (block_idx, block) in digit_blocks.iter_mut().enumerate() {
            if (block_idx + 2 * col) % 3 == 0 {
                block[col] = std::array::from_fn(|k| {
                    let raw = ((block_idx as i16 + col as i16 * 5 + k as i16) % 7) - 3;
                    if raw == 0 {
                        -1
                    } else {
                        raw as i8
                    }
                });
            }
        }
    }

    let block_slices = digit_blocks.iter().map(Vec::as_slice).collect::<Vec<_>>();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let expected = schoolbook_digit_mat_vec(&mat, &digit_blocks);
            let block_path = mat_vec_mul_digits_i8_with_params_for_log_basis::<
                F,
                i32,
                Q32_NUM_PRIMES,
                D,
            >(&ntt_mat, &block_slices, log_basis, &params);
            assert_eq!(block_path, expected);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_digits_i8_ragged_sparse_batches_match_schoolbook() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..5)
        .map(|row| {
            (0..9)
                .map(|col| {
                    CyclotomicRing::from_coefficients(std::array::from_fn(|index| {
                        F::from_i64(((row * 13 + col * 7 + index) % 9) as i64 - 4)
                    }))
                })
                .collect()
        })
        .collect();
    let plane = |seed: usize| std::array::from_fn(|index| (((seed + index) % 7) as i8) - 3);
    // A full batch, partial batch, and empty block share the same reusable
    // transform slots; zero planes switch between dense and sparse order.
    let blocks = vec![
        vec![
            plane(0),
            [0; D],
            plane(2),
            plane(3),
            plane(4),
            plane(5),
            plane(6),
            plane(7),
            plane(8),
        ],
        vec![plane(9), plane(10), plane(11)],
        vec![],
    ];
    let block_slices = blocks.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let expected = schoolbook_digit_mat_vec(&mat, &blocks);
    let params = match select_crt_ntt_params::<F, D>().unwrap() {
        ProtocolCrtNttParams::Q32(params) => params,
        _ => panic!("unexpected parameter family"),
    };
    let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
    let ntt_mat = ntt_mat_vecs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let actual = mat_vec_mul_digits_i8_with_params_for_log_basis::<F, i32, Q32_NUM_PRIMES, D>(
        &ntt_mat,
        &block_slices,
        3,
        &params,
    );
    assert_eq!(actual, expected);
}

// Zero planes cut the columns of the block-parallel path into runs of nonzero
// planes. The result must equal the same path without its zero test and the
// schoolbook product.
#[test]
fn mat_vec_mul_digits_i8_block_parallel_zero_runs_match_dense_and_schoolbook() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let width = 40;
    let log_basis = 3;
    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..3)
        .map(|row| {
            (0..width)
                .map(|col| {
                    CyclotomicRing::from_coefficients(std::array::from_fn(|index| {
                        F::from_i64(((row * 13 + col * 7 + index) % 9) as i64 - 4)
                    }))
                })
                .collect()
        })
        .collect();
    // Never zero: the first coefficient is one.
    let plane = |seed: usize| -> [i8; D] {
        let mut digits = std::array::from_fn(|index| (((seed + index) % 7) as i8) - 3);
        digits[0] = 1;
        digits
    };
    // Blocks 0 to 5 hold runs of five zero planes that start that many planes
    // into a batch of six, block 6 one zero plane first and last, block 7 no
    // zero plane, block 8 only zero planes.
    let blocks: Vec<Vec<[i8; D]>> = (0..9usize)
        .map(|block| {
            (0..width)
                .map(|col| {
                    let zero = match block {
                        0..=5 => (block..block + 5).contains(&(col % 12)),
                        6 => col == 0 || col == width - 1,
                        7 => false,
                        _ => true,
                    };
                    if zero {
                        [0; D]
                    } else {
                        plane(block * width + col)
                    }
                })
                .collect()
        })
        .collect();
    let block_slices = blocks.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let expected = schoolbook_digit_mat_vec(&mat, &blocks);
    let params = match select_crt_ntt_params::<F, D>().unwrap() {
        ProtocolCrtNttParams::Q32(params) => params,
        _ => panic!("unexpected parameter family"),
    };
    let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
    let ntt_mat = ntt_mat_vecs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let source = crate::sources::block_digits::DigitRows {
        blocks: &block_slices,
        digit_abs_bound: super::balanced_digit_abs_bound(log_basis),
    };
    let ranges = (0..blocks.len())
        .map(|block| block * width..(block + 1) * width)
        .collect::<Vec<_>>();
    let shape = crate::sources::block_digits::DigitShape {
        num_digits: 1,
        log_basis,
    };
    let with_zero_test =
        super::mat_vec_mul_digits_i8_block_parallel::<F, _, i32, Q32_NUM_PRIMES, D, true>(
            &ntt_mat,
            &source,
            &ranges,
            shape,
            super::balanced_digit_abs_bound(log_basis),
            &params,
        )
        .unwrap();
    let without_zero_test =
        super::mat_vec_mul_digits_i8_block_parallel::<F, _, i32, Q32_NUM_PRIMES, D, false>(
            &ntt_mat,
            &source,
            &ranges,
            shape,
            super::balanced_digit_abs_bound(log_basis),
            &params,
        )
        .unwrap();
    assert_eq!(with_zero_test, without_zero_test);
    assert_eq!(with_zero_test, expected);
}

// A window wider than one lazy-dot batch. With the zero test on, a run that
// starts after a zero plane is cut at the batch width counted from its own
// first plane, so the batched kernel takes groups that the batches counted
// from the first column never form. The accumulators must convert to the same
// ring elements as the one-column kernel applied plane by plane, with the zero
// test on and off, and those must equal the schoolbook product.
#[test]
fn accumulate_i8_columns_runs_cut_at_batch_width_match_one_column_kernel() {
    use crate::kernels::linear::block_parallel::{accumulate_i8_columns, I8ColumnScratch};

    type F = Fp64<4294967197>;
    const D: usize = 64;
    const K: usize = Q32_NUM_PRIMES;
    let log_basis = 3;
    let column_start = 3;
    // Never zero: the first coefficient is one.
    let plane = |seed: usize| -> [i8; D] {
        let mut digits = std::array::from_fn(|index| (((seed + index) % 7) as i8) - 3);
        digits[0] = 1;
        digits
    };
    // Two zero planes, eight nonzero planes, one zero plane, two nonzero
    // planes. With a batch of six and the zero test on, the runs are planes
    // 2 to 7, planes 8 and 9, and planes 11 and 12.
    let mut digits: Vec<[i8; D]> = (0..13).map(plane).collect();
    for zero in [0, 1, 10] {
        digits[zero] = [0; D];
    }
    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..3)
        .map(|row| {
            (0..column_start + digits.len())
                .map(|col| {
                    CyclotomicRing::from_coefficients(std::array::from_fn(|index| {
                        F::from_i64(((row * 13 + col * 7 + index) % 9) as i64 - 4)
                    }))
                })
                .collect()
        })
        .collect();
    let params = match select_crt_ntt_params::<F, D>().unwrap() {
        ProtocolCrtNttParams::Q32(params) => params,
        _ => panic!("unexpected parameter family"),
    };
    let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
    let ntt_mat = ntt_mat_vecs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let lut = akita_algebra::DigitMontLut::<i32, K>::new_with_digit_bound(
        &params,
        super::balanced_digit_abs_bound(log_basis),
    );
    let to_rings = |accs: &[CyclotomicCrtNtt<i32, K, D>]| -> Vec<CyclotomicRing<F, D>> {
        accs.iter().map(|acc| acc.to_ring(&params)).collect()
    };

    let mut one_column_accs = vec![CyclotomicCrtNtt::<i32, K, D>::zero(); mat.len()];
    let mut rhs = [[akita_algebra::ntt::MontCoeff::from_raw(0i32); D]; K];
    for (offset, digit) in digits.iter().enumerate() {
        CyclotomicCrtNtt::add_assign_col_pointwise_mul_i8_multi_with_lut_scratch(
            &mut one_column_accs,
            &ntt_mat,
            column_start + offset,
            digit,
            &params,
            &lut,
            &mut rhs,
        );
    }
    let one_column = to_rings(&one_column_accs);

    let mut with_zero_test = vec![CyclotomicCrtNtt::<i32, K, D>::zero(); mat.len()];
    accumulate_i8_columns::<i32, K, D, true>(
        &mut with_zero_test,
        &ntt_mat,
        column_start,
        &digits,
        &params,
        &lut,
        &mut I8ColumnScratch::new(),
    );
    let mut without_zero_test = vec![CyclotomicCrtNtt::<i32, K, D>::zero(); mat.len()];
    accumulate_i8_columns::<i32, K, D, false>(
        &mut without_zero_test,
        &ntt_mat,
        column_start,
        &digits,
        &params,
        &lut,
        &mut I8ColumnScratch::new(),
    );
    assert_eq!(to_rings(&with_zero_test), one_column);
    assert_eq!(to_rings(&without_zero_test), one_column);

    let mat_window = mat
        .iter()
        .map(|row| row[column_start..].to_vec())
        .collect::<Vec<_>>();
    let schoolbook = schoolbook_digit_mat_vec(&mat_window, std::slice::from_ref(&digits));
    assert_eq!(schoolbook, vec![one_column]);
}

#[test]
fn mat_vec_mul_i8_block_parallel_path_matches_predecomposed_digits() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..2)
        .map(|i| {
            (0..6)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((19 * i as i64 + 11 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = (0..16)
        .map(|block_idx| {
            (0..2)
                .map(|ring_idx| {
                    let coeffs = std::array::from_fn(|k| {
                        let d0 = ((block_idx as i64 + ring_idx as i64 + k as i64) % 7) - 3;
                        let d1 = ((2 * block_idx as i64 + ring_idx as i64 + k as i64) % 7) - 3;
                        let d2 = ((3 * block_idx as i64 + ring_idx as i64 + k as i64) % 7) - 3;
                        F::from_i64(d0 + (d1 << log_basis) + (d2 << (2 * log_basis)))
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices: Vec<&[CyclotomicRing<F, D>]> =
        ring_blocks.iter().map(Vec::as_slice).collect();

    let digit_blocks = ring_blocks
        .iter()
        .map(|block| decompose_block_i8(block, num_digits, log_basis))
        .collect::<Vec<_>>();
    let digit_block_slices = digit_blocks.iter().map(Vec::as_slice).collect::<Vec<_>>();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let block_path = mat_vec_mul_i8_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let digit_path = mat_vec_mul_digits_i8_with_params_for_log_basis::<
                F,
                i32,
                Q32_NUM_PRIMES,
                D,
            >(&ntt_mat, &digit_block_slices, log_basis, &params);
            assert_eq!(block_path, digit_path);
        }
        _ => panic!("unexpected parameter family"),
    }
}

#[test]
fn mat_vec_mul_i8_matches_direct_digits_on_multi_tile_path() {
    type F = Fp64<4294967197>;
    const D: usize = 64;
    let log_basis = 3;
    let num_digits = 3;
    let num_live_blocks = 4;
    let rings_per_block = 1_400;
    let digits_per_block = rings_per_block * num_digits;

    let mat: Vec<Vec<CyclotomicRing<F, D>>> = (0..5)
        .map(|i| {
            (0..digits_per_block)
                .map(|j| {
                    let coeffs = std::array::from_fn(|k| {
                        let raw = ((19 * i as i64 + 11 * j as i64 + k as i64) % 9) - 4;
                        F::from_i64(raw)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let digit_blocks: Vec<Vec<[i8; D]>> = (0..num_live_blocks)
        .map(|block_idx| {
            (0..digits_per_block)
                .map(|digit_idx| {
                    std::array::from_fn(|k| {
                        (((block_idx as i16 * 5 + digit_idx as i16 + 3 * k as i16) % 7) - 3) as i8
                    })
                })
                .collect()
        })
        .collect();

    let ring_blocks: Vec<Vec<CyclotomicRing<F, D>>> = digit_blocks
        .iter()
        .map(|block| {
            block
                .chunks(num_digits)
                .map(|digits_for_ring| {
                    let coeffs = std::array::from_fn(|k| {
                        let mut acc = 0i64;
                        let mut place = 1i64;
                        for digit in digits_for_ring {
                            acc += i64::from(digit[k]) * place;
                            place <<= log_basis;
                        }
                        F::from_i64(acc)
                    });
                    CyclotomicRing::from_coefficients(coeffs)
                })
                .collect()
        })
        .collect();

    let ring_block_slices = ring_blocks.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let digit_block_slices = digit_blocks.iter().map(Vec::as_slice).collect::<Vec<_>>();

    match select_crt_ntt_params::<F, D>().expect("CRT+NTT params should exist") {
        ProtocolCrtNttParams::Q32(params) => {
            let ntt_mat_vecs = precompute_dense_mat_ntt_with_params(&mat, &params);
            let ntt_mat: Vec<&[_]> = ntt_mat_vecs.iter().map(Vec::as_slice).collect();
            let via_roundtrip = mat_vec_mul_i8_with_params_for_log_basis(
                &ntt_mat,
                &ring_block_slices,
                num_digits,
                log_basis,
                &params,
            );
            let direct = mat_vec_mul_digits_i8_with_params_for_log_basis::<F, i32, Q32_NUM_PRIMES, D>(
                &ntt_mat,
                &digit_block_slices,
                log_basis,
                &params,
            );
            assert_eq!(via_roundtrip, direct);
        }
        _ => panic!("unexpected parameter family"),
    }
}
