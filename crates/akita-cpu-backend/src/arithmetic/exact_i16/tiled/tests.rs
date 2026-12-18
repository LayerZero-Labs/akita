use super::*;
use crate::arithmetic::prepared_tests::prepared;
use crate::arithmetic::CpuBackend;
use crate::device_buffers::set_device_shared_buffers;
use crate::kernels::linear::I8CommitPolicy;
use crate::sources::block_digits::LiveRings;
use crate::sources::poly_helpers::SignedDigitBasis;
use crate::validation::signed_digit_kernel_for_setup;
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_params::balanced_signed_digit_abs_bound;
use akita_types::NttTransformDomain;
use jolt_field::{Prime128Offset6A23801F, Prime32Offset99, Prime64Offset59, Ring};

fn assert_tiled_matches_schoolbook<F: Field + CanonicalEncoding, const D: usize>(
    block_ranges: &[Range<usize>],
    max_pos: usize,
    num_digits: usize,
    log_basis: u32,
) {
    let row_width = max_pos * num_digits;
    let rhs_abs_bound = balanced_signed_digit_abs_bound(log_basis).unwrap();
    let q = field_modulus::<F>().unwrap();
    let (half_q, digit_bound) = ((q - 1) / 2, 1i128 << (log_basis - 1));
    let matrix: Vec<CyclotomicRing<F, D>> = (0..row_width)
        .map(|col| {
            CyclotomicRing::from_coefficients(std::array::from_fn(|j| match (col + j) % 5 {
                0 => F::from_u128_reduced(half_q),
                1 => -F::from_u128_reduced(half_q),
                2 => F::from_u128_reduced(half_q - 1),
                3 => -F::from_u128_reduced(half_q - 1),
                _ => {
                    let lo = (col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let hi = (col as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                    F::from_u128_reduced(((u128::from(hi) << 64) | u128::from(lo)) % q)
                }
            }))
        })
        .collect();
    let num_rings = block_ranges.iter().map(|r| r.end).max().unwrap_or(0).max(1);
    let coeffs: Vec<CyclotomicRing<F, D>> = (0..num_rings)
        .map(|r| {
            CyclotomicRing::from_coefficients(std::array::from_fn(|j| {
                let idx = r * D + j;
                match idx % 8 {
                    0 => F::from_u128_reduced(half_q),
                    1 => -F::from_u128_reduced(half_q),
                    2 => F::from_i128(digit_bound),
                    3 => F::from_i128(-digit_bound),
                    4 => F::from_i128(digit_bound - 1),
                    5 => F::from_i128(-(digit_bound - 1)),
                    6 => F::from_i128(0),
                    _ => F::from_u64((idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
                }
            }))
        })
        .collect();
    let shape = DigitShape {
        num_digits,
        log_basis,
    };
    let params = BalancedDecomposePow2Params::<F>::new(num_digits, log_basis);
    let source = LiveRings {
        coeffs: &coeffs,
        params: &params,
        basis: SignedDigitBasis::new(log_basis).unwrap(),
    };
    let capacity = CrtCapacity::from_prime_moduli(Q32_PRIMES.map(|p| p.p as u128));
    let split = LimbSplit::fitting(
        u128::BITS - q.leading_zeros(),
        &capacity,
        D,
        row_width,
        rhs_abs_bound,
    )
    .unwrap();
    let tiled = TiledLimbMatrix::<D>::build(&matrix, num_digits, split)
        .commit_rows::<F, _>(&source, block_ranges, shape)
        .unwrap();

    let expected: Vec<Vec<CyclotomicRing<F, D>>> = block_ranges
        .iter()
        .map(|rings| {
            let row = coeffs[rings.clone()]
                .iter()
                .flat_map(|ring| {
                    let mut digits = vec![[0i16; D]; num_digits];
                    ring.balanced_decompose_pow2_i16_into(&mut digits, &params);
                    digits
                })
                .zip(&matrix)
                .fold(CyclotomicRing::zero(), |acc, (digits, entry)| {
                    acc + *entry * CyclotomicRing::from_coefficients(digits.map(F::from_i16))
                });
            vec![row]
        })
        .collect();
    assert_eq!(
        tiled, expected,
        "D={D} digits={num_digits} basis={log_basis}"
    );
}

#[test]
fn tiled_commit_matches_schoolbook_product() {
    type Fp128 = Prime128Offset6A23801F;
    assert_tiled_matches_schoolbook::<Fp128, 64>(
        &[
            0..9,
            9..18,
            18..18,
            18..27,
            27..36,
            36..45,
            45..54,
            54..61,
            61..61,
        ],
        9,
        5,
        14,
    );
    assert_tiled_matches_schoolbook::<Fp128, 256>(&[0..6, 6..12, 12..16, 16..16], 6, 5, 14);
    for num_digits in 1..=I32_LAZY_DOT_BATCH {
        assert_tiled_matches_schoolbook::<Fp128, 32>(
            &[0..5, 5..10, 10..10, 10..14, 14..17],
            5,
            num_digits,
            14,
        );
    }
    assert_tiled_matches_schoolbook::<Fp128, 32>(&[0..4, 4..8, 8..11], 4, 4, 16);
    assert_tiled_matches_schoolbook::<Prime64Offset59, 32>(&[0..5, 5..9, 9..9, 9..13], 5, 5, 14);
    assert_tiled_matches_schoolbook::<Prime32Offset99, 32>(&[0..5, 5..9, 9..12], 5, 3, 14);
}

#[test]
fn tiled_path_serves_single_row_live_digits_only_when_switched_on() {
    type F = Prime64Offset59;
    const D: usize = 64;
    let shape = DigitShape {
        num_digits: 6,
        log_basis: 11,
    };
    let block_ranges = [0..4, 4..7, 7..7];
    let row_width = 4 * shape.num_digits;
    let params = BalancedDecomposePow2Params::<F>::new(shape.num_digits, shape.log_basis);
    let coeffs: Vec<CyclotomicRing<F, D>> = (0..7u64)
        .map(|r| {
            CyclotomicRing::from_coefficients(std::array::from_fn(|j| {
                F::from_u64((r * 64 + j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            }))
        })
        .collect();
    let source = LiveRings {
        coeffs: &coeffs,
        params: &params,
        basis: SignedDigitBasis::new(shape.log_basis).unwrap(),
    };
    let kernel = signed_digit_kernel_for_setup(shape.log_basis, "test").unwrap();
    let commit = |prepared: &CpuPreparedSetup<F>, n_a| {
        CpuBackend::<F, F>::for_arithmetic_tests()
            .commit_rows::<_, D>(
                prepared,
                n_a,
                row_width,
                &source,
                &block_ranges,
                shape,
                kernel,
                false,
                I8CommitPolicy::Dense,
            )
            .unwrap()
    };
    let exact_keys = |prepared: &CpuPreparedSetup<F>| {
        let mut rows: Vec<_> = prepared
            .shared_ntt
            .lock()
            .unwrap()
            .keys()
            .filter(|key| matches!(key.domain, NttTransformDomain::ExactNegacyclicI16 { .. }))
            .map(|key| key.num_ring_elements / row_width)
            .collect();
        rows.sort_unstable();
        rows
    };

    let _guard = crate::device_buffers::lock_device_shared_buffers(false);
    let switched_off = prepared();
    let expected = commit(&switched_off, 1);
    assert!(switched_off.tiled_i16.lock().unwrap().is_empty());
    assert_eq!(exact_keys(&switched_off), [1]);

    let switched_on = prepared();
    set_device_shared_buffers(true);
    let tiled = commit(&switched_on, 1);
    commit(&switched_on, 2);
    set_device_shared_buffers(false);
    assert_eq!(tiled, expected);
    assert_eq!(switched_on.tiled_i16.lock().unwrap().len(), 1);
    assert_eq!(exact_keys(&switched_on), [2]);
    let exact_bytes = switched_on.shared_ntt_cache_bytes();
    assert!(switched_on.drop_built_ntt_slots().unwrap() > exact_bytes);
    assert!(switched_on.tiled_i16.lock().unwrap().is_empty());

    let bound = balanced_signed_digit_abs_bound(shape.log_basis).unwrap();
    for (width, num_digits, rhs_abs_bound) in [
        (row_width, 7, bound),
        (row_width + 1, shape.num_digits, bound),
        (row_width, shape.num_digits, u64::MAX),
    ] {
        assert!(switched_on
            .tiled_i16_matrix::<D>(width, num_digits, rhs_abs_bound)
            .unwrap()
            .is_none());
    }
    assert!(switched_on
        .tiled_i16_matrix::<16>(row_width, shape.num_digits, bound)
        .unwrap()
        .is_none());
}
