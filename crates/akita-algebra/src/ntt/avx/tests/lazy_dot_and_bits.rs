use super::*;

#[test]
fn avx2_and_avx512_lazy_dot_boundary_and_tail_lengths_match_scalar() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let has_avx512 = avx512_transform_available();

    fn check_len<const D: usize>(raw_prime: i32, max_count: usize, has_avx512: bool) {
        let prime = NttPrime::compute(raw_prime);
        let max_pos = [MontCoeff::from_raw(prime.p - 1); D];
        let max_neg = [MontCoeff::from_raw(1 - prime.p); D];
        let zeros = [MontCoeff::from_raw(0); D];
        let ones = [MontCoeff::from_raw(1); D];
        let mont_ones = [MontCoeff::from_raw(prime.mont); D];
        let alt_max: [MontCoeff<i32>; D] = std::array::from_fn(|i| {
            MontCoeff::from_raw(if i % 2 == 0 { prime.p - 1 } else { 1 - prime.p })
        });
        let rand_a = random_mont_array::<_, D>(prime, 0x9901 ^ (D as u64));
        let rand_b = random_mont_array::<_, D>(prime, 0x9902 ^ (D as u64));
        let rand_c = random_mont_array::<_, D>(prime, 0x9903 ^ (D as u64));

        // Cover all-zero, all-one, maximum positive/negative magnitudes, and random vectors.
        type Case<const N: usize> = (
            &'static str,
            [MontCoeff<i32>; N],
            [MontCoeff<i32>; N],
            [MontCoeff<i32>; N],
            [MontCoeff<i32>; N],
        );
        let cases: [Case<D>; 6] = [
            ("all_zero", zeros, zeros, zeros, zeros),
            ("all_one_raw", ones, ones, ones, ones),
            ("all_one_mont", mont_ones, mont_ones, mont_ones, mont_ones),
            ("max_pos", max_pos, max_pos, max_pos, max_pos),
            ("max_neg_pos", max_neg, max_neg, max_pos, max_pos),
            ("alt_and_random", rand_a, alt_max, rand_b, rand_c),
        ];

        for (label, init, l0_pat, l1_pat, r_pat) in cases {
            let lhs0: [[MontCoeff<i32>; D]; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|k| {
                    if label == "alt_and_random" && k > 0 {
                        random_mont_array(prime, 0xa100 + k as u64)
                    } else {
                        l0_pat
                    }
                });
            let lhs1: [[MontCoeff<i32>; D]; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|k| {
                    if label == "alt_and_random" && k > 0 {
                        random_mont_array(prime, 0xb100 + k as u64)
                    } else {
                        l1_pat
                    }
                });
            let rhs: [[MontCoeff<i32>; D]; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|k| {
                    if label == "alt_and_random" && k > 0 {
                        random_mont_array(prime, 0xc100 + k as u64)
                    } else {
                        r_pat
                    }
                });
            let lhs0_ptrs: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|i| lhs0[i].as_ptr().cast::<i32>());
            let lhs1_ptrs: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|i| lhs1[i].as_ptr().cast::<i32>());
            let rhs_ptrs: [*const i32; I32_SMALL_PRIME_LAZY_DOT_BATCH] =
                std::array::from_fn(|i| rhs[i].as_ptr().cast::<i32>());

            for count in [0usize, 1, max_count / 2, max_count] {
                let mut expected0 = init;
                let mut expected1 = init;
                for product in 0..count {
                    scalar_pointwise_i32(&mut expected0, &lhs0[product], &rhs[product], prime);
                    scalar_pointwise_i32(&mut expected1, &lhs1[product], &rhs[product], prime);
                }

                let mut avx2_single = init;
                // SAFETY: runtime AVX2 verified above; pointers cover D elements.
                unsafe {
                    pointwise_dot_acc_i32(
                        avx2_single.as_mut_ptr().cast::<i32>(),
                        lhs0_ptrs.as_ptr(),
                        rhs_ptrs.as_ptr(),
                        count,
                        D,
                        prime.p,
                        prime.pinv,
                    );
                }
                assert_eq!(
                    canonical(&avx2_single, prime.p),
                    canonical(&expected0, prime.p),
                    "avx2 single {label} p={raw_prime} D={D} count={count}"
                );
                assert!(
                    avx2_single.iter().all(|c| c.raw().abs() < prime.p),
                    "avx2 single range {label} p={raw_prime} D={D} count={count}"
                );

                let mut two0 = init;
                let mut two1 = init;
                // SAFETY: runtime AVX2 verified above; acc0 and acc1 are disjoint.
                unsafe {
                    pointwise_dot_acc_i32_2rows(
                        two0.as_mut_ptr().cast::<i32>(),
                        two1.as_mut_ptr().cast::<i32>(),
                        lhs0_ptrs.as_ptr(),
                        lhs1_ptrs.as_ptr(),
                        rhs_ptrs.as_ptr(),
                        count,
                        D,
                        prime.p,
                        prime.pinv,
                    );
                }
                assert_eq!(
                    canonical(&two0, prime.p),
                    canonical(&expected0, prime.p),
                    "avx2 2rows row0 {label} p={raw_prime} D={D} count={count}"
                );
                assert_eq!(
                    canonical(&two1, prime.p),
                    canonical(&expected1, prime.p),
                    "avx2 2rows row1 {label} p={raw_prime} D={D} count={count}"
                );
                assert!(
                    two0.iter().all(|c| c.raw().abs() < prime.p)
                        && two1.iter().all(|c| c.raw().abs() < prime.p),
                    "avx2 2rows range {label} p={raw_prime} D={D} count={count}"
                );

                if has_avx512 {
                    let mut avx512_out = init;
                    // SAFETY: runtime AVX-512F/DQ/BW verified above.
                    unsafe {
                        pointwise_dot_acc_i32_avx512(
                            avx512_out.as_mut_ptr().cast::<i32>(),
                            lhs0_ptrs.as_ptr(),
                            rhs_ptrs.as_ptr(),
                            count,
                            D,
                            prime.p,
                            prime.pinv,
                        );
                    }
                    assert_eq!(
                        canonical(&avx512_out, prime.p),
                        canonical(&expected0, prime.p),
                        "avx512 {label} p={raw_prime} D={D} count={count}"
                    );
                    assert!(
                        avx512_out.iter().all(|c| c.raw().abs() < prime.p),
                        "avx512 range {label} p={raw_prime} D={D} count={count}"
                    );
                }
            }
        }
    }

    for &(raw_prime, max_count) in &[
        (8_404_993_i32, I32_SMALL_PRIME_LAZY_DOT_BATCH),
        (67_108_859_i32, I32_SMALL_PRIME_LAZY_DOT_BATCH),
        (Q128_RAW_PRIMES[0], I32_LAZY_DOT_BATCH),
    ] {
        check_len::<1>(raw_prime, max_count, has_avx512);
        check_len::<7>(raw_prime, max_count, has_avx512);
        check_len::<8>(raw_prime, max_count, has_avx512);
        check_len::<9>(raw_prime, max_count, has_avx512);
        check_len::<15>(raw_prime, max_count, has_avx512);
        check_len::<16>(raw_prime, max_count, has_avx512);
        check_len::<17>(raw_prime, max_count, has_avx512);
        check_len::<31>(raw_prime, max_count, has_avx512);
        check_len::<32>(raw_prime, max_count, has_avx512);
        check_len::<33>(raw_prime, max_count, has_avx512);
    }
}

#[test]
fn forward_ntt_bits_matches_scalar_for_i32_and_i16() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let has_avx512 = avx512_transform_available();

    fn bit_patterns<const D: usize>() -> Vec<[i8; D]> {
        let mut patterns: Vec<[i8; D]> = vec![
            [0i8; D],
            [1i8; D],
            std::array::from_fn(|i| i8::from(i % 2 == 0)),
            std::array::from_fn(|i| i8::from(i % 2 == 1)),
        ];
        for mask in 0..16u8 {
            let quarter = D / 4;
            patterns.push(std::array::from_fn(|i| {
                i8::from(((mask >> (i / quarter)) & 1) != 0)
            }));
        }
        for idx in [0usize, 1, 7, 8, 15, 16, D - 1] {
            let mut impulse = [0i8; D];
            impulse[idx] = 1;
            patterns.push(impulse);
        }
        for &threshold in &[1u64, 16, 64, 128, 240] {
            let mut state = 0x5eed_cafe_1234_u64 ^ (D as u64) ^ (threshold << 16);
            let bits: [i8; D] = std::array::from_fn(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                i8::from((state >> 56) < threshold)
            });
            patterns.push(bits);
        }
        patterns
    }

    fn check_i32<const D: usize>(raw_prime: i32, has_avx512: bool) {
        let prime = NttPrime::compute(raw_prime);
        let tw = NttTwiddles::<i32, D>::compute(prime);
        for bits in bit_patterns::<D>() {
            let mut scalar = bits.map(|b| MontCoeff::from_raw(if b != 0 { prime.mont } else { 0 }));
            scalar_forward_ntt(&mut scalar, prime, &tw);
            let mut avx2_bits = [MontCoeff::from_raw(0i32); D];
            // SAFETY: runtime AVX2 detection checked above; arrays hold D elements.
            unsafe {
                forward_ntt_bits_i32(&mut avx2_bits, &bits, prime, &tw, false);
            }
            assert_eq!(
                canonical(&avx2_bits, prime.p),
                canonical(&scalar, prime.p),
                "avx2 bits vs scalar D={D} p={raw_prime}"
            );
            assert!(avx2_bits.iter().all(|c| (0..prime.p).contains(&c.raw())));
            if has_avx512 {
                let mut avx512_bits = [MontCoeff::from_raw(0i32); D];
                // SAFETY: runtime AVX-512F/DQ/BW detection checked above.
                unsafe {
                    forward_ntt_bits_i32(&mut avx512_bits, &bits, prime, &tw, true);
                }
                assert_eq!(avx512_bits, avx2_bits, "avx512 bits D={D} p={raw_prime}");
            }
        }
    }

    fn check_i16<const D: usize>(raw_prime: i16) {
        let prime = NttPrime::compute(raw_prime);
        let tw = NttTwiddles::<i16, D>::compute(prime);
        for bits in bit_patterns::<D>() {
            let mut scalar = bits.map(|b| MontCoeff::from_raw(if b != 0 { prime.mont } else { 0 }));
            scalar_forward_ntt(&mut scalar, prime, &tw);
            let mut avx2_bits = [MontCoeff::from_raw(0i16); D];
            // SAFETY: runtime AVX2 detection checked above; arrays hold D elements.
            unsafe {
                forward_ntt_bits_i16(&mut avx2_bits, &bits, prime, &tw);
            }
            assert_eq!(
                canonical(&avx2_bits, prime.p),
                canonical(&scalar, prime.p),
                "avx2 i16 bits vs scalar D={D} p={raw_prime}"
            );
            assert!(avx2_bits.iter().all(|c| (0..prime.p).contains(&c.raw())));
        }
    }

    for &raw_prime in &[8_404_993_i32, Q128_RAW_PRIMES[0]] {
        check_i32::<64>(raw_prime, has_avx512);
        check_i32::<512>(raw_prime, has_avx512);
        check_i32::<1024>(raw_prime, has_avx512);
    }
    for &raw_prime in &[I16_TAIL_PRIME.p, 15_361_i16] {
        check_i16::<64>(raw_prime);
        check_i16::<512>(raw_prime);
    }
}

#[test]
fn avx2_and_avx512_four_row_acc64_lazy_dot_matches_scalar_at_max_batch() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let has_avx512 = avx512_transform_available();

    fn check_dim<const D: usize>(raw_prime: i32, has_avx512: bool) {
        use crate::ntt::prime::I32_SMALL24_LAZY_DOT_BATCH;
        let prime = NttPrime::<i32>::compute(raw_prime);
        let p = prime.p;
        let max_mag = p - 1;
        let count = I32_SMALL24_LAZY_DOT_BATCH;

        let mut seed = 0x51a7_4092_1337_cafe_u64 ^ (D as u64) ^ (p as u64);
        let mut next = || -> i32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mag = ((seed >> 33) % (p as u64)) as i32;
            if (seed >> 62) & 1 == 0 {
                mag
            } else {
                -mag
            }
        };

        type Case<const N: usize> = (&'static str, Vec<[[i32; N]; 4]>, Vec<[i32; N]>);
        let cases: [Case<D>; 5] = [
            (
                "all_zero",
                vec![[[0i32; D]; 4]; count],
                vec![[0i32; D]; count],
            ),
            (
                "all_one",
                vec![[[1i32; D]; 4]; count],
                vec![[1i32; D]; count],
            ),
            (
                "max_pos_384",
                vec![[[max_mag; D]; 4]; count],
                vec![[max_mag; D]; count],
            ),
            (
                "max_neg_384",
                vec![[[-max_mag; D]; 4]; count],
                vec![[max_mag; D]; count],
            ),
            (
                "random_384",
                (0..count)
                    .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| next())))
                    .collect(),
                (0..count)
                    .map(|_| std::array::from_fn(|_| next()))
                    .collect(),
            ),
        ];

        for (label, mat_cols, rhs) in cases {
            let init_accs: [[i32; D]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| next()));

            // Exact scalar reference in i128.
            let mut expected = init_accs;
            for row in 0..4 {
                for i in 0..D {
                    let mut sum = 0_i128;
                    for k in 0..count {
                        sum += i128::from(mat_cols[k][row][i]) * i128::from(rhs[k][i]);
                    }
                    let t = (sum as i32).wrapping_mul(prime.pinv);
                    let reduced = ((sum - i128::from(t) * i128::from(p)) >> 32) as i32;
                    let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                    let total = MontCoeff::from_raw(expected[row][i].wrapping_add(reduced.raw()));
                    expected[row][i] = prime.reduce_range(total).raw();
                }
            }

            let mat_ptrs: Vec<*const [[i32; D]; 4]> =
                mat_cols.iter().map(|c| c as *const _).collect();
            let rhs_ptrs: Vec<*const i32> = rhs.iter().map(|r| r.as_ptr()).collect();

            // AVX2 over full 384-column lazy batch in one register-resident reduction.
            let mut avx2_accs = init_accs;
            unsafe {
                super::pointwise_dot_acc_i32_4rows_avx2(
                    &mut avx2_accs,
                    mat_ptrs.as_ptr(),
                    rhs_ptrs.as_ptr(),
                    count,
                    prime.p,
                    prime.pinv,
                );
            }
            for row in 0..4 {
                for i in 0..D {
                    assert_eq!(
                        avx2_accs[row][i].rem_euclid(p),
                        expected[row][i].rem_euclid(p),
                        "AVX2 4-row dot mismatch on {label}, D={D}, p={p}, row={row}, i={i}"
                    );
                    assert!(
                        avx2_accs[row][i].abs() < p,
                        "AVX2 output out of (-p, p) on {label}"
                    );
                }
            }

            if has_avx512 {
                let mut avx512_accs = init_accs;
                unsafe {
                    super::pointwise_dot_acc_i32_4rows_avx512(
                        &mut avx512_accs,
                        mat_ptrs.as_ptr(),
                        rhs_ptrs.as_ptr(),
                        count,
                        prime.p,
                        prime.pinv,
                    );
                }
                for row in 0..4 {
                    for i in 0..D {
                        assert_eq!(
                            avx512_accs[row][i].rem_euclid(p),
                            expected[row][i].rem_euclid(p),
                            "AVX-512 4-row dot mismatch on {label}, D={D}, p={p}, row={row}, i={i}"
                        );
                        assert!(
                            avx512_accs[row][i].abs() < p,
                            "AVX-512 output out of (-p, p) on {label}"
                        );
                    }
                }
            }
        }
    }

    for &raw_prime in &[8_404_993_i32, 16_770_049_i32] {
        check_dim::<7>(raw_prime, has_avx512);
        check_dim::<15>(raw_prime, has_avx512);
        check_dim::<17>(raw_prime, has_avx512);
        check_dim::<64>(raw_prime, has_avx512);
    }
}

#[test]
fn pointwise_dot_4rows_2blocks_matches_scalar() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let has_avx512 = avx512_transform_available();

    fn check_dim<const D: usize>(raw_prime: i32, has_avx512: bool) {
        let prime = NttPrime::<i32>::compute(raw_prime);
        let p = prime.p;
        let max_val = p - 1;
        let mut seed = 0x5150_2B10_u64 ^ (D as u64) ^ (raw_prime as u64);
        let mut next_centered = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (seed >> 16) as i64 % (2 * i64::from(p) - 1);
            (u - i64::from(p - 1)) as i32
        };

        for &(count, mode) in &[
            (0usize, 0usize),
            (1, 3),
            (64, 3),
            (384, 1),
            (384, 2),
            (384, 3),
        ] {
            let init_a: [[i32; D]; 4] =
                core::array::from_fn(|_| core::array::from_fn(|_| next_centered()));
            let init_b: [[i32; D]; 4] =
                core::array::from_fn(|_| core::array::from_fn(|_| next_centered()));
            let mat_cols: Vec<[[i32; D]; 4]> = (0..count)
                .map(|_| {
                    core::array::from_fn(|_| {
                        core::array::from_fn(|_| match mode {
                            1 => max_val,
                            2 => -max_val,
                            _ => next_centered(),
                        })
                    })
                })
                .collect();
            let rhs_a: Vec<[i32; D]> = (0..count)
                .map(|_| {
                    core::array::from_fn(|_| match mode {
                        1 | 2 => max_val,
                        _ => next_centered(),
                    })
                })
                .collect();
            let rhs_b: Vec<[i32; D]> = (0..count)
                .map(|_| {
                    core::array::from_fn(|_| match mode {
                        1 => -max_val,
                        2 => max_val,
                        _ => next_centered(),
                    })
                })
                .collect();

            let mut exp_a = init_a;
            let mut exp_b = init_b;
            for row in 0..4 {
                for i in 0..D {
                    let mut sum_a = 0_i128;
                    let mut sum_b = 0_i128;
                    for k in 0..count {
                        let mv = i128::from(mat_cols[k][row][i]);
                        sum_a += mv * i128::from(rhs_a[k][i]);
                        sum_b += mv * i128::from(rhs_b[k][i]);
                    }
                    for (slot, sum) in [(&mut exp_a[row][i], sum_a), (&mut exp_b[row][i], sum_b)] {
                        if count == 0 {
                            continue;
                        }
                        let t = (sum as i32).wrapping_mul(prime.pinv);
                        let reduced = ((sum - i128::from(t) * i128::from(p)) >> 32) as i32;
                        let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                        let total = MontCoeff::from_raw((*slot).wrapping_add(reduced.raw()));
                        *slot = prime.reduce_range(total).raw();
                    }
                }
            }

            let mat_ptrs: Vec<*const [[i32; D]; 4]> =
                mat_cols.iter().map(|c| c as *const _).collect();
            let rhs_a_ptrs: Vec<*const i32> = rhs_a.iter().map(|r| r.as_ptr()).collect();
            let rhs_b_ptrs: Vec<*const i32> = rhs_b.iter().map(|r| r.as_ptr()).collect();

            let mut avx2_a = init_a;
            let mut avx2_b = init_b;
            unsafe {
                super::pointwise_dot_acc_i32_4rows_2blocks_avx2(
                    &mut avx2_a,
                    &mut avx2_b,
                    mat_ptrs.as_ptr(),
                    rhs_a_ptrs.as_ptr(),
                    rhs_b_ptrs.as_ptr(),
                    count,
                    prime.p,
                    prime.pinv,
                );
            }
            for row in 0..4 {
                for i in 0..D {
                    assert_eq!(avx2_a[row][i].rem_euclid(p), exp_a[row][i].rem_euclid(p));
                    assert_eq!(avx2_b[row][i].rem_euclid(p), exp_b[row][i].rem_euclid(p));
                    if count > 0 {
                        assert!(avx2_a[row][i].abs() < p && avx2_b[row][i].abs() < p);
                    }
                }
            }

            if has_avx512 {
                let mut a512 = init_a;
                let mut b512 = init_b;
                unsafe {
                    super::pointwise_dot_acc_i32_4rows_2blocks_avx512(
                        &mut a512,
                        &mut b512,
                        mat_ptrs.as_ptr(),
                        rhs_a_ptrs.as_ptr(),
                        rhs_b_ptrs.as_ptr(),
                        count,
                        prime.p,
                        prime.pinv,
                    );
                }
                for row in 0..4 {
                    for i in 0..D {
                        assert_eq!(a512[row][i].rem_euclid(p), exp_a[row][i].rem_euclid(p));
                        assert_eq!(b512[row][i].rem_euclid(p), exp_b[row][i].rem_euclid(p));
                        if count > 0 {
                            assert!(a512[row][i].abs() < p && b512[row][i].abs() < p);
                        }
                    }
                }
            }
        }
    }

    for &raw_prime in &[8_404_993_i32, 16_770_049_i32] {
        check_dim::<7>(raw_prime, has_avx512);
        check_dim::<15>(raw_prime, has_avx512);
        check_dim::<17>(raw_prime, has_avx512);
        check_dim::<64>(raw_prime, has_avx512);
    }
}

#[test]
fn forward_ntt_bits_u64_matches_byte_path() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let has_avx512 = avx512_transform_available();

    fn check_dim<const D: usize>(raw_prime: i32, has_avx512: bool) {
        let prime = NttPrime::<i32>::compute(raw_prime);
        let tw = NttTwiddles::<i32, D>::compute(prime);
        let mut seed = 0x5150_B175_u64 ^ (D as u64);
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        let nwords = D / 64;
        let patterns: Vec<Vec<u64>> = vec![
            vec![0_u64; nwords],
            vec![u64::MAX; nwords],
            vec![0xAAAA_AAAA_AAAA_AAAA_u64; nwords],
            vec![0x5555_5555_5555_5555_u64; nwords],
            (0..nwords).map(|_| next_u64()).collect(),
            (0..nwords).map(|_| next_u64()).collect(),
        ];
        for words in &patterns {
            let mut bits = [0i8; D];
            for (w_idx, &w) in words.iter().enumerate() {
                for bit in 0..64 {
                    bits[w_idx * 64 + bit] = ((w >> bit) & 1) as i8;
                }
            }
            let mut ref_avx2 = [MontCoeff::from_raw(0_i32); D];
            let mut got_avx2 = [MontCoeff::from_raw(0_i32); D];
            let mut scalar: [MontCoeff<i32>; D] =
                core::array::from_fn(|i| prime.from_canonical(i32::from(bits[i])));
            crate::ntt::butterfly::forward_ntt(
                &mut scalar,
                prime,
                &tw,
                crate::ntt::NttKernelPlan::SCALAR,
            );
            unsafe {
                super::forward_ntt_bits_i32(&mut ref_avx2, &bits, prime, &tw, false);
                super::forward_ntt_bits_u64_i32(&mut got_avx2, words, prime, &tw, false);
            }
            assert_eq!(got_avx2, ref_avx2);
            for i in 0..D {
                assert!(got_avx2[i].raw() >= 0 && got_avx2[i].raw() < prime.p);
                assert_eq!(
                    prime.to_canonical(got_avx2[i]),
                    prime.to_canonical(scalar[i])
                );
            }
            if has_avx512 {
                let mut ref_512 = [MontCoeff::from_raw(0_i32); D];
                let mut got_512 = [MontCoeff::from_raw(0_i32); D];
                unsafe {
                    super::forward_ntt_bits_i32(&mut ref_512, &bits, prime, &tw, true);
                    super::forward_ntt_bits_u64_i32(&mut got_512, words, prime, &tw, true);
                }
                assert_eq!(got_512, ref_512);
                for i in 0..D {
                    assert!(got_512[i].raw() >= 0 && got_512[i].raw() < prime.p);
                    assert_eq!(
                        prime.to_canonical(got_512[i]),
                        prime.to_canonical(scalar[i])
                    );
                }
            }
        }
    }

    for &raw_prime in &[8_404_993_i32, 16_770_049_i32] {
        check_dim::<64>(raw_prime, has_avx512);
        check_dim::<128>(raw_prime, has_avx512);
        check_dim::<256>(raw_prime, has_avx512);
        check_dim::<512>(raw_prime, has_avx512);
    }
}

#[test]
#[ignore = "requires AVX-512F/DQ/BW hardware or emulation"]
fn avx512_hardware_tests_do_not_skip() {
    assert!(
        avx512_transform_available(),
        "AVX-512F/DQ/BW is unavailable"
    );
    q128_i32_crt_ops_match_scalar_at_vector_boundaries();
    avx512_ntt_i32_transforms_match_scalar();
    fused_ntt_i32_matches_scalar();
    avx512_pointwise_mul_acc_i32_matches_scalar_with_tail();
    avx512_add_reduce_i32_matches_scalar_with_tail();
    avx2_and_avx512_lazy_dot_boundary_and_tail_lengths_match_scalar();
    forward_ntt_bits_matches_scalar_for_i32_and_i16();
    avx2_and_avx512_four_row_acc64_lazy_dot_matches_scalar_at_max_batch();
}
