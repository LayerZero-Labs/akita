use super::super::butterfly::{
    forward_ntt as scalar_forward_ntt, forward_ntt_cyclic as scalar_forward_ntt_cyclic,
    inverse_ntt as scalar_inverse_ntt, inverse_ntt_cyclic as scalar_inverse_ntt_cyclic,
    NttTwiddles,
};
use super::super::prime::{MontCoeff, NttPrime, I32_LAZY_DOT_BATCH};
use super::super::tables::Q128_RAW_PRIMES;
use super::super::NttKernelPlan;
use super::*;

fn random_mont_array_i32<const D: usize>(prime: NttPrime<i32>, seed: u64) -> [MontCoeff<i32>; D] {
    let mut state = seed;
    std::array::from_fn(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let val = ((state >> 33) as i64 % prime.p as i64) as i32;
        prime.from_canonical(val)
    })
}

fn random_raw_mont_array_i32<const D: usize>(
    prime: NttPrime<i32>,
    seed: u64,
) -> [MontCoeff<i32>; D] {
    let mut state = seed;
    let width = i64::from(prime.p) * 2 - 1;
    std::array::from_fn(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let raw = (state as i64).rem_euclid(width) - (i64::from(prime.p) - 1);
        MontCoeff::from_raw(raw as i32)
    })
}

fn random_mont_array_i16<const D: usize>(prime: NttPrime<i16>, seed: u64) -> [MontCoeff<i16>; D] {
    let mut state = seed;
    std::array::from_fn(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let val = ((state >> 33) as i64 % prime.p as i64) as i16;
        prime.from_canonical(val)
    })
}

const TEST_PRIME_I32: i32 = 1073692673;
const TEST_PRIME_I16: i16 = crate::ntt::tables::I16_TAIL_PRIME.p;

fn assert_neon_ntt_i32_matches_scalar<const D: usize>() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    let tw = NttTwiddles::<i32, D>::compute(prime);
    let input = random_mont_array_i32::<D>(prime, 0xCAFE);

    let mut neon_result = input;
    unsafe { forward_ntt_i32(&mut neon_result, prime, &tw) };

    let mut scalar_result = input;
    scalar_forward_ntt(&mut scalar_result, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        let n = prime.to_canonical(neon_result[i]);
        let s = prime.to_canonical(scalar_result[i]);
        assert_eq!(n, s, "D={D} forward mismatch at {i}: neon={n}, scalar={s}");
    }

    let mut neon_result = input;
    unsafe { inverse_ntt_i32(&mut neon_result, prime, &tw) };

    let mut scalar_result = input;
    scalar_inverse_ntt(&mut scalar_result, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        let n = prime.to_canonical(neon_result[i]);
        let s = prime.to_canonical(scalar_result[i]);
        assert_eq!(n, s, "D={D} inverse mismatch at {i}: neon={n}, scalar={s}");
    }
}

#[test]
fn neon_ntt_i32_matches_scalar_at_target_dimensions() {
    assert_neon_ntt_i32_matches_scalar::<64>();
    assert_neon_ntt_i32_matches_scalar::<128>();
    assert_neon_ntt_i32_matches_scalar::<256>();
    assert_neon_ntt_i32_matches_scalar::<512>();
    assert_neon_ntt_i32_matches_scalar::<1024>();
    assert_neon_ntt_i32_matches_scalar::<2048>();
}

#[test]
fn neon_forward_inverse_roundtrip_i32() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    let tw = NttTwiddles::<i32, 512>::compute(prime);
    let input = random_mont_array_i32::<512>(prime, 0xDEAD);
    let canonical_input: Vec<i32> = input.iter().map(|c| prime.to_canonical(*c)).collect();

    let mut a = input;
    unsafe {
        forward_ntt_i32(&mut a, prime, &tw);
        inverse_ntt_i32(&mut a, prime, &tw);
    }

    for i in 0..512 {
        let result = prime.to_canonical(a[i]);
        assert_eq!(
            result, canonical_input[i],
            "roundtrip mismatch at index {i}"
        );
    }
}

fn assert_neon_i8_forward_matches_scalar<const D: usize>() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    let tw = NttTwiddles::<i32, D>::compute(prime);
    let digits = std::array::from_fn(|i| (i as i8).wrapping_mul(37).wrapping_add(11));

    let mut neon = [MontCoeff::from_raw(0); D];
    unsafe { forward_ntt_i8_i32(&mut neon, &digits, prime, &tw) };

    let mut scalar = std::array::from_fn(|i| prime.from_canonical(i32::from(digits[i])));
    scalar_forward_ntt(&mut scalar, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        assert_eq!(
            prime.to_canonical(neon[i]),
            prime.to_canonical(scalar[i]),
            "D={D} fused i8 forward mismatch at {i}"
        );
    }
}

#[test]
fn neon_i8_forward_ntt_matches_scalar() {
    assert_neon_i8_forward_matches_scalar::<8>();
    assert_neon_i8_forward_matches_scalar::<64>();
    assert_neon_i8_forward_matches_scalar::<512>();
    assert_neon_i8_forward_matches_scalar::<1024>();
}

#[test]
fn neon_cyclic_ntt_i32_matches_scalar() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    let tw = NttTwiddles::<i32, 512>::compute(prime);
    let input = random_mont_array_i32::<512>(prime, 0xFACE);

    let mut neon_fwd = input;
    unsafe { forward_ntt_cyclic_i32(&mut neon_fwd, prime, &tw) };

    let mut scalar_fwd = input;
    scalar_forward_ntt_cyclic(&mut scalar_fwd, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..512 {
        let n = prime.to_canonical(neon_fwd[i]);
        let s = prime.to_canonical(scalar_fwd[i]);
        assert_eq!(n, s, "forward cyclic mismatch at {i}: neon={n}, scalar={s}");
    }

    let mut neon_inv = neon_fwd;
    unsafe { inverse_ntt_cyclic_i32(&mut neon_inv, prime, &tw) };

    let mut scalar_inv = scalar_fwd;
    scalar_inverse_ntt_cyclic(&mut scalar_inv, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..512 {
        let n = prime.to_canonical(neon_inv[i]);
        let s = prime.to_canonical(scalar_inv[i]);
        assert_eq!(n, s, "inverse cyclic mismatch at {i}: neon={n}, scalar={s}");
    }
}

#[test]
fn neon_pointwise_mul_acc_i32_matches_scalar() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    const D: usize = 512;
    let acc_init = random_mont_array_i32::<D>(prime, 0x1111);
    let lhs = random_mont_array_i32::<D>(prime, 0x2222);
    let rhs = random_mont_array_i32::<D>(prime, 0x3333);

    let mut neon_acc = acc_init;
    unsafe {
        pointwise_mul_acc_i32(
            neon_acc.as_mut_ptr() as *mut i32,
            lhs.as_ptr() as *const i32,
            rhs.as_ptr() as *const i32,
            D,
            prime.p,
            prime.pinv,
        );
    }

    let mut scalar_acc = acc_init;
    for i in 0..D {
        let prod = prime.mul(lhs[i], rhs[i]);
        let sum = MontCoeff::from_raw(scalar_acc[i].raw().wrapping_add(prod.raw()));
        scalar_acc[i] = prime.reduce_range(sum);
    }

    for i in 0..D {
        let n = prime.to_canonical(neon_acc[i]);
        let s = prime.to_canonical(scalar_acc[i]);
        assert_eq!(n, s, "pointwise mul acc mismatch at {i}");
    }
}

#[test]
fn neon_pointwise_mul_acc_i32_handles_scalar_tail() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    const D: usize = 6;
    let acc_init = random_mont_array_i32::<D>(prime, 0x4444);
    let lhs = random_mont_array_i32::<D>(prime, 0x5555);
    let rhs = random_mont_array_i32::<D>(prime, 0x6666);

    let mut neon_acc = acc_init;
    unsafe {
        pointwise_mul_acc_i32(
            neon_acc.as_mut_ptr() as *mut i32,
            lhs.as_ptr() as *const i32,
            rhs.as_ptr() as *const i32,
            D,
            prime.p,
            prime.pinv,
        );
    }

    let mut scalar_acc = acc_init;
    for i in 0..D {
        let prod = prime.mul(lhs[i], rhs[i]);
        let sum = MontCoeff::from_raw(scalar_acc[i].raw().wrapping_add(prod.raw()));
        scalar_acc[i] = prime.reduce_range(sum);
    }

    assert_eq!(neon_acc, scalar_acc);
}

#[test]
fn neon_pointwise_dot_acc_i32_matches_scalar() {
    const D: usize = 19;
    for raw_prime in Q128_RAW_PRIMES {
        let prime = NttPrime::compute(raw_prime);
        let edge_values = [
            0,
            1,
            -1,
            prime.p - 1,
            1 - prime.p,
            prime.p / 2,
            -(prime.p / 2),
            0x4000_1234_i32,
            -0x3fff_4321_i32,
        ];
        let lhs: [[MontCoeff<i32>; D]; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
            if index == 0 {
                std::array::from_fn(|i| MontCoeff::from_raw(edge_values[i % edge_values.len()]))
            } else {
                random_raw_mont_array_i32(prime, 0x1000 + index as u64)
            }
        });
        let rhs: [[MontCoeff<i32>; D]; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
            if index + 1 == I32_LAZY_DOT_BATCH {
                std::array::from_fn(|i| MontCoeff::from_raw(edge_values[i % edge_values.len()]))
            } else {
                random_raw_mont_array_i32(prime, 0x2000 + index as u64)
            }
        });
        let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] =
            std::array::from_fn(|index| lhs[index].as_ptr().cast::<i32>());
        let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] =
            std::array::from_fn(|index| rhs[index].as_ptr().cast::<i32>());

        for count in 1..=I32_LAZY_DOT_BATCH {
            let initial = random_mont_array_i32::<D>(prime, 0x3000 + count as u64);
            let mut actual = initial;
            unsafe {
                pointwise_dot_acc_i32(
                    actual.as_mut_ptr().cast::<i32>(),
                    lhs_pointers.as_ptr(),
                    rhs_pointers.as_ptr(),
                    count,
                    D,
                    prime.p,
                    prime.pinv,
                );
            }
            let mut expected = initial;
            for product in 0..count {
                for i in 0..D {
                    let value = prime.mul(lhs[product][i], rhs[product][i]);
                    let sum = MontCoeff::from_raw(expected[i].raw().wrapping_add(value.raw()));
                    expected[i] = prime.reduce_range(sum);
                }
            }
            assert_eq!(actual, expected, "prime={raw_prime}, count={count}");
        }
    }
}

#[test]
fn neon_centered_i8_to_mont_i32_matches_scalar() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    let mut coefficients: Vec<i8> = (i8::MIN..=i8::MAX).collect();
    coefficients.extend_from_slice(&[i8::MIN, 0, i8::MAX]);
    let mut actual = vec![0i32; coefficients.len()];
    // SAFETY: both buffers contain 259 non-overlapping elements.
    unsafe {
        centered_i8_to_mont_i32(
            actual.as_mut_ptr(),
            coefficients.as_ptr(),
            coefficients.len(),
            prime.p,
            prime.pinv,
            prime.montsq,
        );
    }
    let expected: Vec<i32> = coefficients
        .iter()
        .map(|&coefficient| prime.from_canonical(i32::from(coefficient)).raw())
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn neon_centered_i16_to_mont_i16_matches_scalar() {
    let prime = NttPrime::compute(TEST_PRIME_I16);
    let coefficients = [
        i16::MIN,
        -30_000,
        -13_698,
        -1,
        0,
        1,
        13_696,
        30_000,
        i16::MAX,
        -17,
        42,
        -2048,
        4096,
    ];
    let mut actual = [0i16; 13];
    unsafe {
        centered_i16_to_mont_i16(
            actual.as_mut_ptr(),
            coefficients.as_ptr(),
            coefficients.len(),
            prime.p,
            prime.pinv,
            prime.montsq,
        );
    }

    for (index, (&coefficient, &converted)) in coefficients.iter().zip(&actual).enumerate() {
        let expected = prime.from_canonical(coefficient);
        assert_eq!(
            prime.to_canonical(MontCoeff::from_raw(converted)),
            prime.to_canonical(expected),
            "Montgomery conversion mismatch at {index}",
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn neon_add_reduce_i32_handles_scalar_tail() {
    let prime = NttPrime::compute(TEST_PRIME_I32);
    const D: usize = 6;
    let acc_init = random_mont_array_i32::<D>(prime, 0x7777);
    let other = random_mont_array_i32::<D>(prime, 0x8888);

    let mut neon_acc = acc_init;
    unsafe {
        add_reduce_i32(
            neon_acc.as_mut_ptr() as *mut i32,
            other.as_ptr() as *const i32,
            D,
            prime.p,
        );
    }

    let mut scalar_acc = acc_init;
    for i in 0..D {
        let sum = MontCoeff::from_raw(scalar_acc[i].raw().wrapping_add(other[i].raw()));
        scalar_acc[i] = prime.reduce_range(sum);
    }

    assert_eq!(neon_acc, scalar_acc);
}

#[cfg(feature = "parallel")]
#[test]
fn neon_add_reduce_i16_handles_scalar_tail() {
    let prime = NttPrime::compute(TEST_PRIME_I16);
    const D: usize = 6;
    let acc_init = random_mont_array_i16::<D>(prime, 0x7777);
    let other = random_mont_array_i16::<D>(prime, 0x8888);

    let mut neon_acc = acc_init;
    unsafe {
        add_reduce_i16(
            neon_acc.as_mut_ptr() as *mut i16,
            other.as_ptr() as *const i16,
            D,
            prime.p,
        );
    }

    let mut scalar_acc = acc_init;
    for i in 0..D {
        let sum = MontCoeff::from_raw(scalar_acc[i].raw().wrapping_add(other[i].raw()));
        scalar_acc[i] = prime.reduce_range(sum);
    }

    assert_eq!(neon_acc, scalar_acc);
}

fn assert_neon_ntt_i16_matches_scalar<const D: usize>() {
    let prime = NttPrime::compute(TEST_PRIME_I16);
    let tw = NttTwiddles::<i16, D>::compute(prime);
    let input = random_mont_array_i16::<D>(prime, 0xABCD);

    let mut neon_result = input;
    unsafe { forward_ntt_i16(&mut neon_result, prime, &tw) };

    let mut scalar_result = input;
    scalar_forward_ntt(&mut scalar_result, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        let n = prime.to_canonical(neon_result[i]);
        let s = prime.to_canonical(scalar_result[i]);
        assert_eq!(
            n, s,
            "D={D} i16 forward mismatch at {i}: neon={n}, scalar={s}"
        );
    }

    let mut neon_result = input;
    unsafe { inverse_ntt_i16(&mut neon_result, prime, &tw) };

    let mut scalar_result = input;
    scalar_inverse_ntt(&mut scalar_result, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        let n = prime.to_canonical(neon_result[i]);
        let s = prime.to_canonical(scalar_result[i]);
        assert_eq!(
            n, s,
            "D={D} i16 inverse mismatch at {i}: neon={n}, scalar={s}"
        );
    }
}

#[test]
fn neon_ntt_i16_matches_scalar_at_fallback_and_target_dimensions() {
    assert_neon_ntt_i16_matches_scalar::<2>();
    assert_neon_ntt_i16_matches_scalar::<4>();
    assert_neon_ntt_i16_matches_scalar::<8>();
    assert_neon_ntt_i16_matches_scalar::<16>();
    assert_neon_ntt_i16_matches_scalar::<64>();
    assert_neon_ntt_i16_matches_scalar::<128>();
    assert_neon_ntt_i16_matches_scalar::<256>();
    assert_neon_ntt_i16_matches_scalar::<512>();
    assert_neon_ntt_i16_matches_scalar::<1024>();
    assert_neon_ntt_i16_matches_scalar::<2048>();
}

#[test]
fn neon_forward_inverse_roundtrip_i16() {
    let prime = NttPrime::compute(TEST_PRIME_I16);
    let tw = NttTwiddles::<i16, 64>::compute(prime);
    let input = random_mont_array_i16::<64>(prime, 0x7777);
    let canonical_input: Vec<i16> = input.iter().map(|c| prime.to_canonical(*c)).collect();

    let mut a = input;
    unsafe {
        forward_ntt_i16(&mut a, prime, &tw);
        inverse_ntt_i16(&mut a, prime, &tw);
    }

    for i in 0..64 {
        let result = prime.to_canonical(a[i]);
        assert_eq!(result, canonical_input[i], "i16 roundtrip mismatch at {i}");
    }
}

fn assert_neon_cyclic_i16_matches_scalar<const D: usize>() {
    let prime = NttPrime::compute(TEST_PRIME_I16);
    let tw = NttTwiddles::<i16, D>::compute(prime);
    let input = random_mont_array_i16::<D>(prime, 0x9999);

    let mut neon_fwd = input;
    unsafe { forward_ntt_cyclic_i16(&mut neon_fwd, prime, &tw) };

    let mut scalar_fwd = input;
    scalar_forward_ntt_cyclic(&mut scalar_fwd, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        let n = prime.to_canonical(neon_fwd[i]);
        let s = prime.to_canonical(scalar_fwd[i]);
        assert_eq!(n, s, "D={D} i16 fwd cyclic mismatch at {i}");
    }

    let mut neon_inv = neon_fwd;
    unsafe { inverse_ntt_cyclic_i16(&mut neon_inv, prime, &tw) };

    let mut scalar_inv = scalar_fwd;
    scalar_inverse_ntt_cyclic(&mut scalar_inv, prime, &tw, NttKernelPlan::SCALAR);

    for i in 0..D {
        let n = prime.to_canonical(neon_inv[i]);
        let s = prime.to_canonical(scalar_inv[i]);
        assert_eq!(n, s, "D={D} i16 inv cyclic mismatch at {i}");
    }
}

#[test]
fn neon_cyclic_i16_matches_scalar() {
    assert_neon_cyclic_i16_matches_scalar::<2>();
    assert_neon_cyclic_i16_matches_scalar::<4>();
    assert_neon_cyclic_i16_matches_scalar::<8>();
    assert_neon_cyclic_i16_matches_scalar::<64>();
}

fn assert_neon_pointwise_mul_acc_i16_matches_scalar<const D: usize>() {
    let prime = NttPrime::compute(TEST_PRIME_I16);
    let acc_init = random_mont_array_i16::<D>(prime, 0xAAAA);
    let lhs = random_mont_array_i16::<D>(prime, 0xBBBB);
    let rhs = random_mont_array_i16::<D>(prime, 0xCCCC);

    let mut neon_acc = acc_init;
    unsafe {
        pointwise_mul_acc_i16(
            neon_acc.as_mut_ptr() as *mut i16,
            lhs.as_ptr() as *const i16,
            rhs.as_ptr() as *const i16,
            D,
            prime.p,
            prime.pinv,
        );
    }

    let mut scalar_acc = acc_init;
    for i in 0..D {
        let prod = prime.mul(lhs[i], rhs[i]);
        let sum = MontCoeff::from_raw(scalar_acc[i].raw().wrapping_add(prod.raw()));
        scalar_acc[i] = prime.reduce_range(sum);
    }

    for i in 0..D {
        let n = prime.to_canonical(neon_acc[i]);
        let s = prime.to_canonical(scalar_acc[i]);
        assert_eq!(n, s, "D={D} i16 pointwise mul acc mismatch at {i}");
    }
}

#[test]
fn neon_pointwise_mul_acc_i16_matches_scalar() {
    assert_neon_pointwise_mul_acc_i16_matches_scalar::<1>();
    assert_neon_pointwise_mul_acc_i16_matches_scalar::<2>();
    assert_neon_pointwise_mul_acc_i16_matches_scalar::<6>();
    assert_neon_pointwise_mul_acc_i16_matches_scalar::<64>();
}

#[test]
fn neon_pointwise_dot_acc_i32_small_prime_batch_12_matches_scalar() {
    const D: usize = 19;
    let prime = NttPrime::compute(8_404_993_i32);
    for count in 0..=12_usize {
        let acc_init = random_mont_array_i32::<D>(prime, 0x1010 ^ (count as u64));
        let lhs_vecs: Vec<[MontCoeff<i32>; D]> = (0..count)
            .map(|k| {
                if k == 0 {
                    [MontCoeff::from_raw(prime.p - 1); D]
                } else if k == 1 {
                    [MontCoeff::from_raw(1 - prime.p); D]
                } else {
                    random_mont_array_i32::<D>(prime, 0x2000 + k as u64 * 17)
                }
            })
            .collect();
        let rhs_vecs: Vec<[MontCoeff<i32>; D]> = (0..count)
            .map(|k| {
                if k == 0 {
                    [MontCoeff::from_raw(prime.p - 1); D]
                } else if k == 1 {
                    [MontCoeff::from_raw(1 - prime.p); D]
                } else {
                    random_mont_array_i32::<D>(prime, 0x3000 + k as u64 * 31)
                }
            })
            .collect();
        let lhs_ptrs: Vec<*const i32> = lhs_vecs.iter().map(|v| v.as_ptr().cast()).collect();
        let rhs_ptrs: Vec<*const i32> = rhs_vecs.iter().map(|v| v.as_ptr().cast()).collect();

        let mut neon_acc = acc_init;
        unsafe {
            pointwise_dot_acc_i32(
                neon_acc.as_mut_ptr().cast(),
                lhs_ptrs.as_ptr(),
                rhs_ptrs.as_ptr(),
                count,
                D,
                prime.p,
                prime.pinv,
            );
        }

        let mut scalar_acc = acc_init;
        for i in 0..D {
            let mut sum = 0_i64;
            for k in 0..count {
                sum += i64::from(lhs_vecs[k][i].raw()) * i64::from(rhs_vecs[k][i].raw());
            }
            let corr = (sum as i32).wrapping_mul(prime.pinv);
            let red = ((sum - i64::from(corr) * i64::from(prime.p)) >> 32) as i32;
            let red = prime.reduce_range(MontCoeff::from_raw(red));
            let tot = MontCoeff::from_raw(scalar_acc[i].raw().wrapping_add(red.raw()));
            scalar_acc[i] = prime.reduce_range(tot);
        }
        for i in 0..D {
            assert_eq!(
                prime.to_canonical(neon_acc[i]),
                prime.to_canonical(scalar_acc[i]),
                "small-prime batch={count} mismatch at i={i}"
            );
        }
    }
}

fn assert_neon_pointwise_dot_4rows_matches_scalar<const D: usize>(
    raw_prime: i32,
    counts: &[usize],
) {
    let prime = NttPrime::compute(raw_prime);
    for &count in counts {
        for mode in 0..4_u64 {
            let init_accs: [[i32; D]; 4] = core::array::from_fn(|r| {
                let arr = random_mont_array_i32::<D>(prime, 0x5000 + mode * 13 + r as u64);
                core::array::from_fn(|i| match mode {
                    0 => 0,
                    1 => prime.p - 1,
                    2 => 1 - prime.p,
                    _ => arr[i].raw(),
                })
            });
            let cols: Vec<[[i32; D]; 4]> = (0..count)
                .map(|k| {
                    core::array::from_fn(|r| {
                        let arr = random_mont_array_i32::<D>(
                            prime,
                            0x6000 + mode * 97 + (k * 4 + r) as u64,
                        );
                        core::array::from_fn(|i| match mode {
                            0 => 0,
                            1 => prime.p - 1,
                            2 => 1 - prime.p,
                            _ => arr[i].raw(),
                        })
                    })
                })
                .collect();
            let rhs: Vec<[i32; D]> = (0..count)
                .map(|k| {
                    let arr = random_mont_array_i32::<D>(prime, 0x7000 + mode * 53 + k as u64);
                    core::array::from_fn(|i| match mode {
                        0 => 0,
                        1 => prime.p - 1,
                        2 => prime.p - 1,
                        _ => arr[i].raw(),
                    })
                })
                .collect();

            let col_ptrs: Vec<*const [[i32; D]; 4]> =
                cols.iter().map(|c| c as *const [[i32; D]; 4]).collect();
            let rhs_ptrs: Vec<*const i32> = rhs.iter().map(|r| r.as_ptr()).collect();

            let mut neon_accs = init_accs;
            unsafe {
                pointwise_dot_acc_i32_4rows(
                    &mut neon_accs,
                    col_ptrs.as_ptr(),
                    rhs_ptrs.as_ptr(),
                    count,
                    prime.p,
                    prime.pinv,
                );
            }

            let mut scalar_accs = init_accs;
            for row in 0..4 {
                for i in 0..D {
                    let mut sum64 = 0_i64;
                    for k in 0..count {
                        sum64 += i64::from(cols[k][row][i]) * i64::from(rhs[k][i]);
                    }
                    let corr = (sum64 as i32).wrapping_mul(prime.pinv);
                    let red = ((sum64 - i64::from(corr) * i64::from(prime.p)) >> 32) as i32;
                    let red = prime.reduce_range(MontCoeff::from_raw(red));
                    let tot = MontCoeff::from_raw(scalar_accs[row][i].wrapping_add(red.raw()));
                    scalar_accs[row][i] = prime.reduce_range(tot).raw();
                }
            }

            for row in 0..4 {
                for i in 0..D {
                    if count > 0 {
                        assert!(
                            neon_accs[row][i] >= 0 && neon_accs[row][i] < prime.p,
                            "out of [0, p) range at D={D} p={raw_prime} count={count} mode={mode}"
                        );
                    }
                    assert_eq!(
                        prime.to_canonical(MontCoeff::from_raw(neon_accs[row][i])),
                        prime.to_canonical(MontCoeff::from_raw(scalar_accs[row][i])),
                        "4-row dot mismatch at D={D} p={raw_prime} count={count} mode={mode} row={row} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn neon_pointwise_dot_acc_i32_4rows_matches_scalar() {
    assert_neon_pointwise_dot_4rows_matches_scalar::<1>(8_404_993, &[0, 1, 6, 32]);
    assert_neon_pointwise_dot_4rows_matches_scalar::<3>(8_404_993, &[0, 1, 7, 32]);
    assert_neon_pointwise_dot_4rows_matches_scalar::<4>(8_404_993, &[1, 12, 32]);
    assert_neon_pointwise_dot_4rows_matches_scalar::<19>(8_404_993, &[0, 1, 6, 12, 32, 384]);
    assert_neon_pointwise_dot_4rows_matches_scalar::<64>(8_404_993, &[1, 17, 32]);
    assert_neon_pointwise_dot_4rows_matches_scalar::<512>(8_404_993, &[1, 32]);
    assert_neon_pointwise_dot_4rows_matches_scalar::<19>(TEST_PRIME_I32, &[0, 1, 6]);
}

fn assert_neon_pointwise_dot_4rows_2blocks_matches_scalar<const D: usize>(
    raw_prime: i32,
    counts: &[usize],
) {
    let prime = NttPrime::<i32>::compute(raw_prime);
    for &count in counts {
        for mode in 0..4u64 {
            let init_a: [[i32; D]; 4] = core::array::from_fn(|row| {
                let arr = random_mont_array_i32::<D>(prime, 0xA000 + mode * 31 + row as u64);
                core::array::from_fn(|i| match mode {
                    0 => 0,
                    1 => prime.p - 1,
                    2 => 0,
                    _ => arr[i].raw(),
                })
            });
            let init_b: [[i32; D]; 4] = core::array::from_fn(|row| {
                let arr = random_mont_array_i32::<D>(prime, 0xB000 + mode * 37 + row as u64);
                core::array::from_fn(|i| match mode {
                    0 => prime.p - 1,
                    1 => 0,
                    2 => prime.p - 1,
                    _ => arr[i].raw(),
                })
            });
            let cols: Vec<[[i32; D]; 4]> = (0..count)
                .map(|k| {
                    core::array::from_fn(|row| {
                        let arr = random_mont_array_i32::<D>(
                            prime,
                            0xC000 + mode * 41 + (k * 4 + row) as u64,
                        );
                        core::array::from_fn(|i| match mode {
                            0 => 0,
                            1 => prime.p - 1,
                            2 => -(prime.p - 1),
                            _ => arr[i].raw(),
                        })
                    })
                })
                .collect();
            let rhs_a: Vec<[i32; D]> = (0..count)
                .map(|k| {
                    let arr = random_mont_array_i32::<D>(prime, 0xD000 + mode * 53 + k as u64);
                    core::array::from_fn(|i| match mode {
                        0 => 0,
                        1 | 2 => prime.p - 1,
                        _ => arr[i].raw(),
                    })
                })
                .collect();
            let rhs_b: Vec<[i32; D]> = (0..count)
                .map(|k| {
                    let arr = random_mont_array_i32::<D>(prime, 0xE000 + mode * 59 + k as u64);
                    core::array::from_fn(|i| match mode {
                        0 => 0,
                        1 => -(prime.p - 1),
                        2 => prime.p - 1,
                        _ => arr[i].raw(),
                    })
                })
                .collect();

            let col_ptrs: Vec<*const [[i32; D]; 4]> =
                cols.iter().map(|c| c as *const [[i32; D]; 4]).collect();
            let rhs_a_ptrs: Vec<*const i32> = rhs_a.iter().map(|r| r.as_ptr()).collect();
            let rhs_b_ptrs: Vec<*const i32> = rhs_b.iter().map(|r| r.as_ptr()).collect();

            let mut neon_a = init_a;
            let mut neon_b = init_b;
            unsafe {
                pointwise_dot_acc_i32_4rows_2blocks(
                    &mut neon_a,
                    &mut neon_b,
                    col_ptrs.as_ptr(),
                    rhs_a_ptrs.as_ptr(),
                    rhs_b_ptrs.as_ptr(),
                    count,
                    prime.p,
                    prime.pinv,
                );
            }

            let mut scalar_a = init_a;
            let mut scalar_b = init_b;
            for row in 0..4 {
                for i in 0..D {
                    let mut sum_a = 0_i64;
                    let mut sum_b = 0_i64;
                    for k in 0..count {
                        let mv = i64::from(cols[k][row][i]);
                        sum_a += mv * i64::from(rhs_a[k][i]);
                        sum_b += mv * i64::from(rhs_b[k][i]);
                    }
                    for (slot, sum64) in [
                        (&mut scalar_a[row][i], sum_a),
                        (&mut scalar_b[row][i], sum_b),
                    ] {
                        if count == 0 {
                            continue;
                        }
                        let corr = (sum64 as i32).wrapping_mul(prime.pinv);
                        let red = ((sum64 - i64::from(corr) * i64::from(prime.p)) >> 32) as i32;
                        let red = prime.reduce_range(MontCoeff::from_raw(red));
                        let tot = MontCoeff::from_raw((*slot).wrapping_add(red.raw()));
                        *slot = prime.reduce_range(tot).raw();
                    }
                }
            }

            for row in 0..4 {
                for i in 0..D {
                    if count > 0 {
                        assert!(
                            neon_a[row][i] >= 0 && neon_a[row][i] < prime.p,
                            "out of [0, p) range on a at D={D} p={raw_prime} count={count} mode={mode}"
                        );
                        assert!(
                            neon_b[row][i] >= 0 && neon_b[row][i] < prime.p,
                            "out of [0, p) range on b at D={D} p={raw_prime} count={count} mode={mode}"
                        );
                    }
                    assert_eq!(
                        prime.to_canonical(MontCoeff::from_raw(neon_a[row][i])),
                        prime.to_canonical(MontCoeff::from_raw(scalar_a[row][i])),
                        "4-row 2-block dot mismatch on a at D={D} p={raw_prime} count={count} mode={mode}"
                    );
                    assert_eq!(
                        prime.to_canonical(MontCoeff::from_raw(neon_b[row][i])),
                        prime.to_canonical(MontCoeff::from_raw(scalar_b[row][i])),
                        "4-row 2-block dot mismatch on b at D={D} p={raw_prime} count={count} mode={mode}"
                    );
                }
            }
        }
    }
}

#[test]
fn neon_pointwise_dot_acc_i32_4rows_2blocks_matches_scalar() {
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<1>(8_404_993, &[0, 1, 6, 32]);
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<3>(8_404_993, &[0, 1, 7, 32]);
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<4>(8_404_993, &[1, 12, 64]);
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<19>(
        8_404_993,
        &[0, 1, 6, 12, 64, 384],
    );
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<64>(8_404_993, &[1, 17, 64]);
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<512>(8_404_993, &[1, 64]);
    assert_neon_pointwise_dot_4rows_2blocks_matches_scalar::<19>(TEST_PRIME_I32, &[0, 1, 6]);
}

fn assert_neon_forward_ntt_bits_matches<const D: usize>(raw_prime: i32) {
    let prime = NttPrime::compute(raw_prime);
    let tw = NttTwiddles::<i32, D>::compute(prime);
    let mut patterns: Vec<[i8; D]> = vec![
        [0_i8; D],
        [1_i8; D],
        core::array::from_fn(|i| (((i * 37 + i / 3 + 5) % 7) < 3) as i8),
        core::array::from_fn(|i| (i & 1) as i8),
    ];
    if D == 512 {
        let mut state = 0x49bc_f011_u32;
        for _ in 0..32 {
            patterns.push(core::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state & 1) as i8
            }));
        }
    }
    for pos in [0, 1.min(D - 1), D / 4, D / 2, D - 1] {
        let mut impulse = [0_i8; D];
        impulse[pos] = 1;
        patterns.push(impulse);
    }
    for (pat_idx, bits) in patterns.iter().enumerate() {
        let mut neon_bits = [MontCoeff::from_raw(0_i32); D];
        let mut neon_i8 = [MontCoeff::from_raw(0_i32); D];
        let mut scalar: [MontCoeff<i32>; D] =
            core::array::from_fn(|i| prime.from_canonical(i32::from(bits[i])));
        unsafe {
            forward_ntt_bits_i32(&mut neon_bits, bits, prime, &tw);
            forward_ntt_i8_i32(&mut neon_i8, bits, prime, &tw);
        }
        scalar_forward_ntt(&mut scalar, prime, &tw, NttKernelPlan::SCALAR);
        for i in 0..D {
            if D >= 32 {
                assert!(
                    neon_bits[i].raw() >= 0 && neon_bits[i].raw() < prime.p,
                    "out of canonical [0, p) at D={D} p={raw_prime} pat={pat_idx} i={i}"
                );
            }
            assert_eq!(
                prime.to_canonical(neon_bits[i]),
                prime.to_canonical(scalar[i]),
                "bits vs scalar mismatch at D={D} p={raw_prime} pat={pat_idx} i={i}"
            );
            assert_eq!(
                prime.to_canonical(neon_bits[i]),
                prime.to_canonical(neon_i8[i]),
                "bits vs i8 mismatch at D={D} p={raw_prime} pat={pat_idx} i={i}"
            );
        }
    }
}

#[test]
fn neon_forward_ntt_bits_i32_matches_scalar_and_i8() {
    for &raw_prime in &[8_404_993_i32, TEST_PRIME_I32, Q128_RAW_PRIMES[0]] {
        assert_neon_forward_ntt_bits_matches::<2>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<16>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<32>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<64>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<128>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<256>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<512>(raw_prime);
        assert_neon_forward_ntt_bits_matches::<1024>(raw_prime);
    }
}

#[test]
fn neon_forward_ntt_bits_u64_matches_byte_path() {
    fn check_dim<const D: usize>(raw_prime: i32) {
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
            let mut ref_out = [MontCoeff::from_raw(0_i32); D];
            let mut got_out = [MontCoeff::from_raw(0_i32); D];
            unsafe {
                forward_ntt_bits_i32(&mut ref_out, &bits, prime, &tw);
                forward_ntt_bits_u64_i32(&mut got_out, words, prime, &tw);
            }
            assert_eq!(got_out, ref_out);
        }
    }

    for &raw_prime in &[8_404_993_i32, TEST_PRIME_I32, Q128_RAW_PRIMES[0]] {
        check_dim::<64>(raw_prime);
        check_dim::<128>(raw_prime);
        check_dim::<256>(raw_prime);
        check_dim::<512>(raw_prime);
    }
}
