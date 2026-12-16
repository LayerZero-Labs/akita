use super::*;

struct NegatedBitRows<'a, const D: usize> {
    blocks: &'a [&'a [[i8; D]]],
    digit_abs_bound: u64,
}

impl<const D: usize> I8Rows<D> for NegatedBitRows<'_, D> {
    type I8Scratch = ();
    fn i8_scratch(&self, _shape: DigitShape, _max_rings: usize) {}
    fn digit_abs_bound(&self, _shape: DigitShape) -> u64 {
        self.digit_abs_bound
    }
    fn is_negated_binary(&self, shape: DigitShape) -> bool {
        shape.num_digits == 1
    }
    fn i8_rows<'a>(
        &'a self,
        block_index: usize,
        _block_start: usize,
        rings: Range<usize>,
        _shape: DigitShape,
        _s: &'a mut (),
    ) -> Result<&'a [[i8; D]], AkitaError> {
        Ok(&self.blocks[block_index][rings])
    }
}

#[test]
fn strip_outer_matches_block_parallel_across_block_and_column_counts() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 277usize);
    let mut seed = 0x51a7_3319_u64;
    let coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);

    // Reuse a pool of distinct random planes so 1,128 blocks build quickly
    // while still covering mixed widths, zero planes, and non-multiple counts.
    let general_pool: Vec<[i8; D]> = (0..64)
        .map(|i| {
            if i % 9 == 0 {
                [0i8; D]
            } else {
                from_fn(|_| sequence(&mut seed, 3) as i8)
            }
        })
        .collect();
    let negbit_pool: Vec<[i8; D]> = (0..64)
        .map(|i| {
            if i % 9 == 0 {
                [0i8; D]
            } else {
                from_fn(|_| {
                    if sequence(&mut seed, 1) > 0 {
                        -1i8
                    } else {
                        0i8
                    }
                })
            }
        })
        .collect();

    for &num_blocks in &[1usize, 141, 1_128] {
        for (negated, pool) in [(false, &general_pool), (true, &negbit_pool)] {
            let digits: Vec<Vec<[i8; D]>> = (0..num_blocks)
                .map(|b| {
                    let width = if b + 1 == num_blocks && num_blocks > 1 {
                        193
                    } else if b % 17 == 3 {
                        139
                    } else {
                        num_cols
                    };
                    (0..width)
                        .map(|c| pool[(b * 13 + c * 7) % pool.len()])
                        .collect()
                })
                .collect();
            let block_slices: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
            let mut start = 0;
            let ranges: Vec<Range<usize>> = digits
                .iter()
                .map(|block| {
                    let r = start..start + block.len();
                    start = r.end;
                    r
                })
                .collect();

            if negated {
                let source = NegatedBitRows {
                    blocks: &block_slices,
                    digit_abs_bound: digit_bound,
                };
                let expected = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
                    &rows,
                    &source,
                    &ranges,
                    shape,
                    digit_bound,
                    &matrix.params,
                )
                .unwrap();
                let prod = single_prime_mat_vec_blocks_i8::<F, _, D>(
                    &matrix,
                    &source,
                    &ranges,
                    shape,
                    I8CommitPolicy::Dense,
                )
                .unwrap();
                assert_eq!(prod, expected, "prod negbit blocks={num_blocks}");
                if let SinglePrimeStorage::ColMajor4(cols) = &matrix.storage {
                    let stripped =
                        single_prime_mat_vec_blocks_i8_4rows_colmajor_with_strip::<F, _, D>(
                            cols,
                            &source,
                            &ranges,
                            shape,
                            digit_bound,
                            &matrix.params,
                            128,
                        )
                        .unwrap();
                    assert_eq!(
                        stripped, expected,
                        "colmajor strip negbit blocks={num_blocks}"
                    );
                }
                let row_stripped = single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
                    &rows,
                    &source,
                    &ranges,
                    shape,
                    digit_bound,
                    &matrix.params,
                    96,
                )
                .unwrap();
                assert_eq!(
                    row_stripped, expected,
                    "rowmajor strip negbit blocks={num_blocks}"
                );
            } else {
                let source = DigitRows {
                    blocks: &block_slices,
                    digit_abs_bound: digit_bound,
                };
                let expected = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
                    &rows,
                    &source,
                    &ranges,
                    shape,
                    digit_bound,
                    &matrix.params,
                )
                .unwrap();
                let prod = single_prime_mat_vec_blocks_i8::<F, _, D>(
                    &matrix,
                    &source,
                    &ranges,
                    shape,
                    I8CommitPolicy::Dense,
                )
                .unwrap();
                assert_eq!(prod, expected, "prod general blocks={num_blocks}");
                if let SinglePrimeStorage::ColMajor4(cols) = &matrix.storage {
                    let stripped =
                        single_prime_mat_vec_blocks_i8_4rows_colmajor_with_strip::<F, _, D>(
                            cols,
                            &source,
                            &ranges,
                            shape,
                            digit_bound,
                            &matrix.params,
                            128,
                        )
                        .unwrap();
                    assert_eq!(
                        stripped, expected,
                        "colmajor strip general blocks={num_blocks}"
                    );
                }
                let row_stripped = single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
                    &rows,
                    &source,
                    &ranges,
                    shape,
                    digit_bound,
                    &matrix.params,
                    96,
                )
                .unwrap();
                assert_eq!(
                    row_stripped, expected,
                    "rowmajor strip general blocks={num_blocks}"
                );
            }
        }
    }
}

#[test]
fn strip_outer_refuses_non_bit_cell_in_negated_binary_mode() {
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 277usize);
    let mut seed = 0xfeed_cafe_u64;
    let coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);

    let num_blocks = 141usize;
    let base_plane: [i8; D] = from_fn(|i| if i % 3 == 0 { -1i8 } else { 0i8 });
    let base_digits: Vec<Vec<[i8; D]>> = (0..num_blocks)
        .map(|_| vec![base_plane; num_cols])
        .collect();
    let mut start = 0;
    let ranges: Vec<Range<usize>> = base_digits
        .iter()
        .map(|block| {
            let r = start..start + block.len();
            start = r.end;
            r
        })
        .collect();

    for &(bad_block, bad_col, bad_coeff, bad_val) in &[
        (0usize, 0usize, 0usize, 1i8),
        (70, 150, D / 2, -2i8),
        (140, num_cols - 1, D - 1, 127i8),
        (140, num_cols - 1, 0, -128i8),
    ] {
        let mut digits = base_digits.clone();
        digits[bad_block][bad_col][bad_coeff] = bad_val;
        let block_slices: Vec<&[[i8; D]]> = digits.iter().map(Vec::as_slice).collect();
        let source = NegatedBitRows {
            blocks: &block_slices,
            digit_abs_bound: digit_bound,
        };
        if let SinglePrimeStorage::ColMajor4(cols) = &matrix.storage {
            let res = single_prime_mat_vec_blocks_i8_4rows_colmajor_with_strip::<F, _, D>(
                cols,
                &source,
                &ranges,
                shape,
                digit_bound,
                &matrix.params,
                128,
            );
            assert!(
                matches!(res, Err(AkitaError::InvalidInput(_))),
                "colmajor must reject bad_val={bad_val} at ({bad_block}, {bad_col})"
            );
        }
        let res = single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
            &rows,
            &source,
            &ranges,
            shape,
            digit_bound,
            &matrix.params,
            96,
        );
        assert!(
            matches!(res, Err(AkitaError::InvalidInput(_))),
            "rowmajor must reject bad_val={bad_val} at ({bad_block}, {bad_col})"
        );
    }
}

struct DirectNegatedBitDecoder {
    words: Vec<u64>,
    overrides: Vec<(usize, i8)>,
}

impl crate::commitment::SignedBlockDecoder for DirectNegatedBitDecoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        let end = start + out.len();
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = start + i;
            let bit = (self.words[idx >> 6] >> (idx & 63)) & 1;
            *slot = -(bit as i8);
        }
        for &(cell_idx, val) in &self.overrides {
            if cell_idx >= start && cell_idx < end {
                out[cell_idx - start] = val;
            }
        }
    }

    fn decode_negated_binary_01_i8(
        &self,
        start: usize,
        out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        let end = start + out.len();
        let mut any = 0u8;
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = start + i;
            let bit = ((self.words[idx >> 6] >> (idx & 63)) & 1) as u8;
            *slot = bit as i8;
            any |= bit;
        }
        if !self.overrides.is_empty() {
            let mut touched = false;
            for &(cell_idx, val) in &self.overrides {
                if cell_idx >= start && cell_idx < end {
                    if val != 0 && val != -1 {
                        return Some(Err(AkitaError::InvalidInput(
                            "negated-bit plane contains coefficient outside {-1, 0}".into(),
                        )));
                    }
                    out[cell_idx - start] = -val;
                    touched = true;
                }
            }
            if touched {
                return Some(Ok(out.iter().all(|&b| b == 0)));
            }
        }
        Some(Ok(any == 0))
    }
}

#[test]
fn direct_negated_binary_decode_matches_reference_and_refuses_bad_cells() {
    use crate::commitment::AcceptedReach;
    use crate::sources::signed_blocks::{Decoded, SignedBlockDigits};

    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 277usize);
    let mut seed = 0x1234_9876_u64;
    let coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let accepted = AcceptedReach {
        modulus: 1u128 << 60,
        centering_threshold: (1u128 << 59) - 1,
        negative_abs: Some(1),
        positive: Some(0),
    };

    for &num_blocks in &[1usize, 141] {
        let total_rings = num_blocks * num_cols - if num_blocks > 1 { 84 } else { 0 };
        let live_len = total_rings * D - 13;
        let num_vars = (total_rings * D).next_power_of_two().trailing_zeros() as usize;
        let num_words = (live_len).div_ceil(64);
        let words: Vec<u64> = (0..num_words)
            .map(|w| {
                if (w / (D / 64)).is_multiple_of(7) {
                    0
                } else {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    seed
                }
            })
            .collect();
        let ranges: Vec<Range<usize>> = (0..total_rings)
            .step_by(num_cols)
            .map(|s| s..(s + num_cols).min(total_rings))
            .collect();

        let decoder = DirectNegatedBitDecoder {
            words: words.clone(),
            overrides: Vec::new(),
        };
        let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
            Decoded(&decoder),
            num_vars,
            live_len,
            total_rings * D,
            Some(accepted),
            Some((-1, 0)),
        )
        .unwrap();

        let expected = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
            &rows,
            &source,
            &ranges,
            shape,
            digit_bound,
            &matrix.params,
        )
        .unwrap();
        let prod = single_prime_mat_vec_blocks_i8::<F, _, D>(
            &matrix,
            &source,
            &ranges,
            shape,
            I8CommitPolicy::Dense,
        )
        .unwrap();
        assert_eq!(prod, expected, "direct 01 prod blocks={num_blocks}");
        if let SinglePrimeStorage::ColMajor4(cols) = &matrix.storage {
            let colmajor = single_prime_mat_vec_blocks_i8_4rows_colmajor_with_strip::<F, _, D>(
                cols,
                &source,
                &ranges,
                shape,
                digit_bound,
                &matrix.params,
                128,
            )
            .unwrap();
            assert_eq!(colmajor, expected, "direct 01 colmajor blocks={num_blocks}");
        }
        let rowmajor = single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
            &rows,
            &source,
            &ranges,
            shape,
            digit_bound,
            &matrix.params,
            96,
        )
        .unwrap();
        assert_eq!(rowmajor, expected, "direct 01 rowmajor blocks={num_blocks}");

        // Non-bit cell injected at start, middle, and tail must be refused.
        for &(cell_idx, bad_val) in &[
            (0usize, 1i8),
            (live_len / 2, -2i8),
            (live_len - 1, 127i8),
            (live_len - 1, -128i8),
        ] {
            let bad_decoder = DirectNegatedBitDecoder {
                words: words.clone(),
                overrides: vec![(cell_idx, bad_val)],
            };
            let bad_source = SignedBlockDigits::<F, _, D>::new_with_live_len(
                Decoded(&bad_decoder),
                num_vars,
                live_len,
                total_rings * D,
                Some(accepted),
                Some((-1, 0)),
            )
            .unwrap();
            assert!(
                matches!(
                    single_prime_mat_vec_blocks_i8::<F, _, D>(
                        &matrix,
                        &bad_source,
                        &ranges,
                        shape,
                        I8CommitPolicy::Dense,
                    ),
                    Err(AkitaError::InvalidInput(_))
                ),
                "direct 01 colmajor must reject bad_val={bad_val} at cell {cell_idx}"
            );
            assert!(
                matches!(
                    single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
                        &rows,
                        &bad_source,
                        &ranges,
                        shape,
                        digit_bound,
                        &matrix.params,
                        96,
                    ),
                    Err(AkitaError::InvalidInput(_))
                ),
                "direct 01 rowmajor must reject bad_val={bad_val} at cell {cell_idx}"
            );
        }
    }
}

struct LyingDirectHookDecoder {
    words: Vec<u64>,
    emit_non_bit: Option<(usize, i8)>,
    lie_all_zero: bool,
}

impl crate::commitment::SignedBlockDecoder for LyingDirectHookDecoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = start + i;
            let bit = ((self.words[idx >> 6] >> (idx & 63)) & 1) as i8;
            *slot = -bit;
        }
    }

    fn decode_negated_binary_01_i8(
        &self,
        start: usize,
        out: &mut [i8],
    ) -> Option<Result<bool, AkitaError>> {
        let end = start + out.len();
        let mut any = 0u8;
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = start + i;
            let bit = ((self.words[idx >> 6] >> (idx & 63)) & 1) as u8;
            *slot = bit as i8;
            any |= bit;
        }
        if let Some((cell_idx, val)) = self.emit_non_bit {
            if cell_idx >= start && cell_idx < end {
                out[cell_idx - start] = val;
                any |= val as u8;
            }
        }
        if self.lie_all_zero {
            Some(Ok(true))
        } else {
            Some(Ok(any == 0))
        }
    }
}

#[test]
fn direct_negated_binary_refuses_lying_hook_emitting_non_bit() {
    use crate::commitment::AcceptedReach;
    use crate::sources::signed_blocks::{Decoded, SignedBlockDigits};

    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 73usize);
    let mut seed = 0x51a7_2301_u64;
    let coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let accepted = AcceptedReach {
        modulus: 1u128 << 60,
        centering_threshold: (1u128 << 59) - 1,
        negative_abs: Some(1),
        positive: Some(0),
    };
    let total_rings = num_cols;
    let live_len = total_rings * D - 7;
    let num_vars = (total_rings * D).next_power_of_two().trailing_zeros() as usize;
    let words = vec![0xA5A5_5A5A_u64; live_len.div_ceil(64)];
    let ranges = [std::ops::Range {
        start: 0,
        end: total_rings,
    }];

    let bad_cell = 3 * D + 11;
    let decoder = LyingDirectHookDecoder {
        words,
        emit_non_bit: Some((bad_cell, 2)),
        lie_all_zero: false,
    };
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        Decoded(&decoder),
        num_vars,
        live_len,
        total_rings * D,
        Some(accepted),
        Some((-1, 0)),
    )
    .unwrap();

    assert!(
        matches!(
            single_prime_mat_vec_blocks_i8::<F, _, D>(
                &matrix,
                &source,
                &ranges,
                shape,
                I8CommitPolicy::Dense,
            ),
            Err(AkitaError::InvalidInput(_))
        ),
        "4-row colmajor must refuse a lying direct hook that emits 2"
    );
    assert!(
        matches!(
            single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
                &rows,
                &source,
                &ranges,
                shape,
                digit_bound,
                &matrix.params,
                32,
            ),
            Err(AkitaError::InvalidInput(_))
        ),
        "rowmajor tiled must refuse a lying direct hook that emits 2"
    );
    assert!(
        matches!(
            source.values_negated_binary_01(bad_cell / D),
            Some(Err(AkitaError::InvalidInput(_)))
        ),
        "values_negated_binary_01 must refuse a lying direct hook that emits 2"
    );
}

#[test]
fn direct_negated_binary_ignores_lying_all_zero_flag() {
    use crate::commitment::AcceptedReach;
    use crate::sources::signed_blocks::{Decoded, SignedBlockDigits};

    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let (num_rows, num_cols) = (4usize, 73usize);
    let mut seed = 0x77b2_1199_u64;
    let coefficients: Vec<i32> = (0..num_rows * num_cols * D)
        .map(|_| sequence(&mut seed, (MODULUS - 1) / 2) as i32)
        .collect();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let accepted = AcceptedReach {
        modulus: 1u128 << 60,
        centering_threshold: (1u128 << 59) - 1,
        negative_abs: Some(1),
        positive: Some(0),
    };
    let total_rings = num_cols;
    let live_len = total_rings * D - 7;
    let num_vars = (total_rings * D).next_power_of_two().trailing_zeros() as usize;
    let words = vec![0xA5A5_5A5A_u64; live_len.div_ceil(64)];
    let ranges = [std::ops::Range {
        start: 0,
        end: total_rings,
    }];

    let decoder = LyingDirectHookDecoder {
        words,
        emit_non_bit: None,
        lie_all_zero: true,
    };
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        Decoded(&decoder),
        num_vars,
        live_len,
        total_rings * D,
        Some(accepted),
        Some((-1, 0)),
    )
    .unwrap();

    let expected = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    assert!(
        expected
            .iter()
            .flatten()
            .any(|ring| ring.coefficients().iter().any(|&c| c != F::from_i64(0))),
        "reference commitment must be non-zero so a lying all_zero flag is detectable"
    );

    let prod = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(
        prod, expected,
        "4-row colmajor must ignore a lying all_zero=true flag from the direct hook"
    );

    let rowmajor = single_prime_mat_vec_blocks_i8_tiled_with_strip::<F, _, D>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
        32,
    )
    .unwrap();
    assert_eq!(
        rowmajor, expected,
        "rowmajor tiled must ignore a lying all_zero=true flag from the direct hook"
    );
}

#[test]
fn single_prime_ring_vec_matches_typed_inner_rows() {
    use crate::commitment::AcceptedReach;
    use crate::sources::signed_blocks::{I8Slice, SignedBlockDigits};
    const D: usize = 512;
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let num_rows = 4;
    let num_cols = 40;
    let mut seed = 0x5150_7A1B_u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let half = prime.half() as i64;
    let coefficients = (0..num_rows * num_cols * D)
        .map(|_| ((next_u64() % (2 * half as u64 + 1)) as i64 - half) as i32)
        .collect::<Vec<_>>();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let num_blocks = 5;
    let total_rings = num_blocks * num_cols;
    let live_len = total_rings * D;
    let num_vars = live_len.next_power_of_two().trailing_zeros() as usize;
    let values = (0..live_len)
        .map(|_| -((next_u64() & 1) as i8))
        .collect::<Vec<_>>();
    let accepted = AcceptedReach {
        modulus: 1u128 << 60,
        centering_threshold: (1u128 << 59) - 1,
        negative_abs: Some(1),
        positive: Some(0),
    };
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        I8Slice(&values),
        num_vars,
        live_len,
        live_len,
        Some(accepted),
        Some((-1, 0)),
    )
    .unwrap();
    let ranges = (0..num_blocks)
        .map(|b| b * num_cols..(b + 1) * num_cols)
        .collect::<Vec<_>>();

    let direct = single_prime_mat_vec_blocks_i8_ring_vec::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    let expected = crate::typed_inner_rows(
        single_prime_mat_vec_blocks_i8::<F, _, D>(
            &matrix,
            &source,
            &ranges,
            shape,
            I8CommitPolicy::Dense,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(direct.ring_dim(), expected.ring_dim());
    assert_eq!(direct.coeffs(), expected.coeffs());

    let empty = single_prime_mat_vec_blocks_i8_ring_vec::<F, _, D>(
        &matrix,
        &source,
        &[],
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(empty.ring_dim(), D);
    assert!(empty.coeffs().is_empty());
}

#[test]
fn single_prime_2block_fused_handles_sparse_and_ragged_blocks() {
    use crate::commitment::AcceptedReach;
    use crate::sources::signed_blocks::{I8Slice, SignedBlockDigits};
    const D: usize = 64;
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let num_rows = 4;
    let num_cols = 80;
    let mut seed = 0x2B10_C001_u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let half = prime.half() as i64;
    let coefficients = (0..num_rows * num_cols * D)
        .map(|_| ((next_u64() % (2 * half as u64 + 1)) as i64 - half) as i32)
        .collect::<Vec<_>>();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();

    // 5 blocks: (0: all-zero, 1: dense), (2: even-ring-zero, 3: odd-ring-zero), (4: ragged short).
    let block_lens = [num_cols, num_cols, num_cols, num_cols, 37];
    let total_rings: usize = block_lens.iter().sum();
    let live_len = total_rings * D;
    let num_vars = live_len.next_power_of_two().trailing_zeros() as usize;
    let mut values = vec![0i8; live_len];
    let mut ring_cursor = 0usize;
    let mut ranges = Vec::new();
    for (b_idx, &blen) in block_lens.iter().enumerate() {
        ranges.push(ring_cursor..ring_cursor + blen);
        for r in 0..blen {
            let keep = match b_idx {
                0 => false,
                1 => true,
                2 => r % 2 == 1,
                3 => r % 2 == 0,
                _ => true,
            };
            if keep {
                let base = (ring_cursor + r) * D;
                for c in 0..D {
                    values[base + c] = -((next_u64() & 1) as i8);
                }
            }
        }
        ring_cursor += blen;
    }
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let accepted = AcceptedReach {
        modulus: 1u128 << 60,
        centering_threshold: (1u128 << 59) - 1,
        negative_abs: Some(1),
        positive: Some(0),
    };
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        I8Slice(&values),
        num_vars,
        live_len,
        live_len,
        Some(accepted),
        Some((-1, 0)),
    )
    .unwrap();

    let expected = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    let got = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(got, expected);
}

#[test]
fn single_prime_packed_u64_negated_bit_path_matches_reference() {
    use crate::commitment::AcceptedReach;
    use crate::sources::signed_blocks::{Decoded, SignedBlockDigits};
    const D: usize = 512;
    let prime = SmallCommitPrime::try_new(8_404_993).unwrap();
    let num_rows = 4;
    let num_cols = 40;
    let mut seed = 0x9AC0_0064_u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let half = prime.half() as i64;
    let coefficients = (0..num_rows * num_cols * D)
        .map(|_| ((next_u64() % (2 * half as u64 + 1)) as i64 - half) as i32)
        .collect::<Vec<_>>();
    let matrix = SinglePrimeMatrix::<D>::prepare(prime, num_rows, num_cols, &coefficients).unwrap();
    let row_major = matrix.to_row_major_entries();
    let rows: Vec<&[CyclotomicCrtNtt<i32, 1, D>]> = row_major.chunks_exact(num_cols).collect();

    struct PackedU64Decoder {
        words: Vec<u64>,
        live_bits: usize,
    }
    impl crate::commitment::SignedBlockDecoder for PackedU64Decoder {
        fn decode_i8(&self, start: usize, out: &mut [i8]) {
            for (i, dst) in out.iter_mut().enumerate() {
                let idx = start + i;
                *dst = -(((self.words[idx >> 6] >> (idx & 63)) & 1) as i8);
            }
        }
        fn borrowed_negated_binary_u64(&self, start: usize, num_bits: usize) -> Option<&[u64]> {
            if !start.is_multiple_of(64)
                || !num_bits.is_multiple_of(64)
                || start + num_bits > self.live_bits
            {
                return None;
            }
            Some(&self.words[start / 64..(start + num_bits) / 64])
        }
    }

    let num_blocks = 3;
    let total_rings = num_blocks * num_cols;
    let live_bits = total_rings * D;
    let num_vars = live_bits.next_power_of_two().trailing_zeros() as usize;
    let mut words = (0..live_bits / 64).map(|_| next_u64()).collect::<Vec<_>>();
    // Zero out one whole ring in block 1 to exercise the zero-ring skip.
    for w in &mut words[(num_cols + 5) * (D / 64)..(num_cols + 6) * (D / 64)] {
        *w = 0;
    }
    let decoder = PackedU64Decoder { words, live_bits };
    let shape = DigitShape {
        num_digits: 1,
        log_basis: 3,
    };
    let digit_bound = balanced_digit_abs_bound(3);
    let accepted = AcceptedReach {
        modulus: 1u128 << 60,
        centering_threshold: (1u128 << 59) - 1,
        negative_abs: Some(1),
        positive: Some(0),
    };
    let source = SignedBlockDigits::<F, _, D>::new_with_live_len(
        Decoded(&decoder),
        num_vars,
        live_bits,
        live_bits,
        Some(accepted),
        Some((-1, 0)),
    )
    .unwrap();
    let ranges = (0..num_blocks)
        .map(|b| b * num_cols..(b + 1) * num_cols)
        .collect::<Vec<_>>();

    let expected = mat_vec_mul_digits_i8_block_parallel::<F, _, i32, 1, D, true>(
        &rows,
        &source,
        &ranges,
        shape,
        digit_bound,
        &matrix.params,
    )
    .unwrap();
    let got = single_prime_mat_vec_blocks_i8::<F, _, D>(
        &matrix,
        &source,
        &ranges,
        shape,
        I8CommitPolicy::Dense,
    )
    .unwrap();
    assert_eq!(got, expected);
}
