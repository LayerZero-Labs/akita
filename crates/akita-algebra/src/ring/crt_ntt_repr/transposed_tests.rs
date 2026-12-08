use super::*;
use crate::tables::{
    q128_primes, Q128_NUM_PRIMES, Q32_NUM_PRIMES, Q32_PRIMES, Q64_NUM_PRIMES, Q64_PRIMES,
};
use jolt_field::{
    One, Prime128Offset275, Prime128Offset6A23801F, Prime32Offset99, Prime64Offset59, Ring,
};
use rand::{rngs::StdRng, SeedableRng};

fn schoolbook_transposed<F: Field, const D: usize>(
    matrix: &[Vec<CyclotomicRing<F, D>>],
    weights: &[CyclotomicRing<F, D>],
) -> Vec<CyclotomicRing<F, D>> {
    let width = matrix.first().map_or(0, Vec::len);
    (0..width)
        .map(|col| {
            let mut out = [F::zero(); D];
            // Independent schoolbook negacyclic convolution, in F.
            for (row, weight) in matrix.iter().zip(weights) {
                for (i, a) in row[col].coefficients().iter().enumerate() {
                    for (j, b) in weight.coefficients().iter().enumerate() {
                        if i + j < D {
                            out[i + j] += *a * *b;
                        } else {
                            out[i + j - D] -= *a * *b;
                        }
                    }
                }
            }
            CyclotomicRing::from_coefficients(out)
        })
        .collect()
}

fn oracle<F: Field + CanonicalEncoding, const K: usize, const D: usize>(
    primes: [NttPrime<i32>; K],
) {
    let params = CrtNttParamSet::new(primes);
    let mut rng = StdRng::seed_from_u64(0xc03);
    for (num_rows, width) in [(1, 1), (3, 5), (5, 2)] {
        let mut matrix: Vec<Vec<CyclotomicRing<F, D>>> = (0..num_rows)
            .map(|_| {
                (0..width)
                    .map(|_| CyclotomicRing::random(&mut rng))
                    .collect()
            })
            .collect();
        // Include maximal centered coefficients of both signs in every case.
        let half = F::from_u128_reduced((-F::one()).to_u128_checked().unwrap().div_ceil(2));
        matrix[0][0].coeffs[0] = half;
        matrix[0][0].coeffs[D - 1] = -half;
        let ntt: Vec<Vec<_>> = matrix
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| CyclotomicCrtNtt::from_ring(entry, &params))
                    .collect()
            })
            .collect();
        let rows: Vec<&[_]> = ntt.iter().map(Vec::as_slice).collect();
        let mut weights: Vec<CyclotomicRing<F, D>> = (0..num_rows)
            .map(|_| CyclotomicRing::random(&mut rng))
            .collect();
        for case in 0..4 {
            match case {
                1 => {
                    weights.fill(CyclotomicRing::from_coefficients([-F::one(); D]));
                }
                2 => {
                    weights.fill(CyclotomicRing::zero());
                }
                3 => {
                    weights.fill(CyclotomicRing::one());
                }
                _ => {}
            }
            let expected = schoolbook_transposed(&matrix, &weights);
            assert_eq!(
                CyclotomicCrtNtt::mat_vec_transposed(&rows, &weights, &params).unwrap(),
                expected
            );
        }
    }
}

#[test]
fn transposed_matches_schoolbook_for_all_field_profiles() {
    oracle::<Prime32Offset99, Q32_NUM_PRIMES, 64>(Q32_PRIMES);
    oracle::<Prime64Offset59, Q64_NUM_PRIMES, 128>(Q64_PRIMES);
    oracle::<Prime128Offset275, Q128_NUM_PRIMES, 64>(q128_primes());
    oracle::<Prime128Offset6A23801F, Q128_NUM_PRIMES, 256>(q128_primes());
}

#[test]
fn transposed_subplane_threshold_q64_d64() {
    type F = Prime64Offset59;
    const D: usize = 64;
    let params = CrtNttParamSet::<i32, Q64_NUM_PRIMES, D>::new(Q64_PRIMES);
    let modulus = (-F::one()).to_u128_checked().unwrap() + 1;

    // Q64 primes, D = 64, 4 rows: 16-bit subplanes fit (2 passes per 32-bit word),
    // while 17-bit subplanes do not.
    let subplane_bits = CyclotomicCrtNtt::transposed_subplane_bits(4, modulus, &params);
    assert_eq!(subplane_bits, Some(16));
    assert_eq!(RADIX_SUM_BITS.div_ceil(subplane_bits.unwrap()), 2);
    assert!(!params
        .crt_capacity()
        .supports_modulus(4, D, modulus, 2 * ((1u64 << 17) - 1)));

    // 7 rows still fits 16-bit subplanes (pushing |X_l| past P/8, below P/4);
    // 8 rows steps down to 15-bit subplanes.
    assert_eq!(
        CyclotomicCrtNtt::transposed_subplane_bits(7, modulus, &params),
        Some(16)
    );
    assert_eq!(
        CyclotomicCrtNtt::transposed_subplane_bits(8, modulus, &params),
        Some(15)
    );

    // At the 1-bit digit-maximum boundary (2^1 - 1 = 1), `2 * 1 = 2` fits
    // while `2 * 2^1 = 4` would reject valid row counts.
    let max_rows = params
        .crt_capacity()
        .max_safe_width_for_modulus(D, modulus, 2)
        .unwrap();
    assert_eq!(
        CyclotomicCrtNtt::transposed_subplane_bits(max_rows, modulus, &params),
        Some(1)
    );
    assert_eq!(
        CyclotomicCrtNtt::transposed_subplane_bits(max_rows + 1, modulus, &params),
        None
    );
    assert!(!params
        .crt_capacity()
        .supports_modulus(max_rows, D, modulus, 4));

    // Verify exact reconstruction against schoolbook arithmetic at 4 rows and
    // at the tightest 16-bit threshold (7 rows) with worst-case centered matrix
    // entries and maximal 16-bit weight digits of both signs.
    let half = F::from_u128_reduced(modulus / 2);
    let mut rng = StdRng::seed_from_u64(0x64_0040);
    for num_rows in [4, 7] {
        let matrix: Vec<Vec<CyclotomicRing<F, D>>> = (0..num_rows)
            .map(|_| {
                vec![
                    CyclotomicRing::from_coefficients([half; D]),
                    CyclotomicRing::from_coefficients([-half; D]),
                    CyclotomicRing::random(&mut rng),
                ]
            })
            .collect();
        let ntt: Vec<Vec<_>> = matrix
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| CyclotomicCrtNtt::from_ring(entry, &params))
                    .collect()
            })
            .collect();
        let rows: Vec<&[_]> = ntt.iter().map(Vec::as_slice).collect();
        let weight_cases = [
            vec![CyclotomicRing::from_coefficients([-F::one(); D]); num_rows],
            vec![
                CyclotomicRing::from_coefficients([F::from_u64(0xFFFF_FFFF_0000_FFFF); D]);
                num_rows
            ],
            (0..num_rows)
                .map(|_| CyclotomicRing::random(&mut rng))
                .collect(),
        ];
        for weights in weight_cases {
            let expected = schoolbook_transposed(&matrix, &weights);
            assert_eq!(
                CyclotomicCrtNtt::mat_vec_transposed(&rows, &weights, &params).unwrap(),
                expected,
                "Q64 D=64 transposed mismatch at {num_rows} rows"
            );
        }
    }
}

#[test]
fn transposed_checks_shapes_and_crt_margin() {
    type F = Prime128Offset275;
    type Ntt = CyclotomicCrtNtt<i32, Q32_NUM_PRIMES, 64>;
    let params = CrtNttParamSet::new(Q32_PRIMES);
    let entry = Ntt::zero();
    let row = [entry];
    let weights = [CyclotomicRing::<F, 64>::one()];
    assert!(Ntt::mat_vec_transposed::<F>(&[&row], &[], &params).is_err());
    assert!(Ntt::mat_vec_transposed(&[&row, &[]], &[weights[0]; 2], &params).is_err());
    // Q32 primes cannot hold a product with Q128 matrix coefficients.
    assert!(Ntt::mat_vec_transposed(&[&row], &weights, &params).is_err());
    assert!(Ntt::mat_vec_transposed::<F>(&[], &[], &params)
        .unwrap()
        .is_empty());
    assert!(Ntt::mat_vec_transposed(&[&[]], &weights, &params)
        .unwrap()
        .is_empty());
}
