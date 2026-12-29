use super::*;
use crate::forward::project_and_l2_sq_i32;
use crate::kernels::{accum_selector_limb_rows, Backend, SelectorLimbLut};
use akita_algebra::EqPolynomial;
use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};

/// Reference recursive little-endian MLE evaluator matching
/// `akita_algebra::poly::multilinear_eval` exactly.
fn mle_eval_le_reference<F: Field>(evals: &[F], point: &[F]) -> F {
    match point.split_last() {
        None => {
            assert_eq!(evals.len(), 1);
            evals[0]
        }
        Some((&r_msb, rest)) => {
            let half = evals.len() / 2;
            let lo = mle_eval_le_reference(&evals[..half], rest);
            let hi = mle_eval_le_reference(&evals[half..], rest);
            lo + r_msb * (hi - lo)
        }
    }
}

fn field_from_i64(v: i64) -> F {
    if v >= 0 {
        F::from_u64(v as u64)
    } else {
        -F::from_u64(v.unsigned_abs())
    }
}

fn deterministic_field_vec(len: usize, seed: u64) -> Vec<F> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let lo = s;
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let hi = s & 0x3FFF_FFFF_FFFF_FFFF;
            F::from_u64(hi) * F::from_u64(1u64 << 32) * F::from_u64(1u64 << 32) + F::from_u64(lo)
        })
        .collect()
}

#[test]
fn transpose_inner_product_and_verifier_mle_identities_hold() {
    for (case_idx, &nu_z) in [10u32, 12, 14, 15, 18, 20].iter().enumerate() {
        let plan = ProjectionPlan::select(nu_z, 1u128 << 60, 1_000_000, 40).unwrap();
        let seed = [(case_idx as u8).wrapping_mul(53).wrapping_add(7); 32];
        let n = plan.domain_len();

        // Deterministic non-power-of-two active z vector (tests implicit zero-padding too).
        let z_len = (n - (n / 7)).min(1 << 15);
        let mut state = 0x1234_5678_9ABC_DEF1u64 ^ (nu_z as u64);
        let z: Vec<i32> = (0..z_len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state % 2_000_001) as i64 - 1_000_000) as i32
            })
            .collect();

        let lambda = deterministic_field_vec(plan.num_outputs(), 1000 + case_idx as u64);
        let r = deterministic_field_vec(nu_z as usize, 2000 + case_idx as u64);

        // 1. Forward pass: <lambda, Pi z>
        let (y, _bz) = project_and_l2_sq_i32(&plan, seed, &z).unwrap();
        let lhs: F = lambda
            .iter()
            .zip(&y)
            .fold(F::zero(), |acc, (&l, &yi)| acc + l * field_from_i64(yi));

        // 2. Streaming transpose in odd, unaligned slabs to stress fiber/a2 cache boundaries!
        let mut full_w = vec![F::zero(); n];
        let mut evaluator = TransposeEvaluator::from_seed(plan, seed, &lambda).unwrap();
        let slab_sizes = [13usize, 257, 1024, 333, 4096];
        let mut pos = 0usize;
        let mut step = 0usize;
        while pos < n {
            let take = slab_sizes[step % slab_sizes.len()].min(n - pos);
            evaluator
                .eval_slab(pos, &mut full_w[pos..pos + take])
                .unwrap();
            pos += take;
            step += 1;
        }

        // Cross-check free function `eval_transpose_slab` on an unaligned mid-domain slice.
        let mid_start = n / 3 + 7;
        let mid_len = 519.min(n - mid_start);
        let mut mid_slab = vec![F::zero(); mid_len];
        eval_transpose_slab(&plan, seed, &lambda, mid_start, &mut mid_slab).unwrap();
        assert_eq!(mid_slab, full_w[mid_start..mid_start + mid_len]);

        // Identity 1: <lambda, Pi z> == <Pi^T lambda, z>
        let rhs: F = full_w[..z.len()]
            .iter()
            .zip(&z)
            .fold(F::zero(), |acc, (&wi, &zi)| {
                acc + wi * field_from_i64(i64::from(zi))
            });
        assert_eq!(lhs, rhs, "inner product identity failed at nu_z={nu_z}");

        // Identity 2: MLE(Pi^T lambda)(r) == eval_transpose_at_point(plan, seed, lambda, r)
        let expected_eval = mle_eval_le_reference(&full_w, &r);
        let actual_eval = eval_transpose_at_point(&plan, seed, &lambda, &r).unwrap();
        assert_eq!(
            actual_eval, expected_eval,
            "verifier MLE eval mismatch at nu_z={nu_z}"
        );
        assert_eq!(
            Projection::sample(plan, seed)
                .eval_transpose_at_point(&lambda, &r)
                .unwrap(),
            expected_eval,
            "materialized MLE eval mismatch at nu_z={nu_z}",
        );
    }
}

#[test]
fn a_balanced_q128_plan_agrees_with_its_forward_pass_and_its_table() {
    let nu_z = 27;
    let plan = ProjectionPlan::select(nu_z, 1u128 << 40, 1_000_000, 40).unwrap();
    assert_ne!(plan.radices()[1..], [64, 64]);
    let seed = [0x27; 32];
    let lambda = deterministic_field_vec(plan.num_outputs(), 27);

    let z_len = 3 * plan.radices()[0] + 11;
    let mut state = 0x2700_0000_0000_0001u64;
    let z: Vec<i32> = (0..z_len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) % 2_000_001) as i32 - 1_000_000
        })
        .collect();
    let (y, _bz) = project_and_l2_sq_i32(&plan, seed, &z).unwrap();
    let lhs = lambda
        .iter()
        .zip(&y)
        .fold(F::zero(), |acc, (&l, &yi)| acc + l * field_from_i64(yi));
    let mut w = vec![F::zero(); z_len];
    eval_transpose_slab(&plan, seed, &lambda, 0, &mut w).unwrap();
    let rhs = w.iter().zip(&z).fold(F::zero(), |acc, (&wi, &zi)| {
        acc + wi * field_from_i64(i64::from(zi))
    });
    assert_eq!(lhs, rhs);

    for address in [0, z_len - 1, (1 << 26) + 12_345, (1 << nu_z) - 1] {
        let point: Vec<F> = (0..nu_z)
            .map(|bit| F::from_u64(((address >> bit) & 1) as u64))
            .collect();
        let mut entry = [F::zero()];
        eval_transpose_slab(&plan, seed, &lambda, address, &mut entry).unwrap();
        assert_eq!(
            eval_transpose_at_point(&plan, seed, &lambda, &point).unwrap(),
            entry[0],
            "address {address}"
        );
    }
}

#[test]
fn prepared_workers_share_indices_and_seek_independently() {
    let plan = ProjectionPlan::select(18, 1u128 << 60, 1_000_000, 40).unwrap();
    let projection = Projection::sample(plan, [0x36; 32]);
    let lambda = deterministic_field_vec(plan.num_outputs(), 17);
    let prepared = PreparedTranspose::new(&projection, &lambda).unwrap();
    let mut first = prepared.evaluator();
    let mut second = prepared.evaluator();
    assert!(Arc::ptr_eq(&first.tables, &second.tables));
    assert_eq!(
        first.tables.l0_indices.len(),
        projection.cores()[0].bytes.len()
    );

    // Cross a middle-layer boundary, seek backwards, then reuse the first
    // worker after the second has selected a different fiber.
    let boundary = plan.radices()[0] * plan.radices()[1];
    for (worker, start) in [
        (&mut first, boundary - 1),
        (&mut second, plan.domain_len() - 3),
    ] {
        let mut slab = [F::zero(); 3];
        worker.eval_slab(start, &mut slab).unwrap();
        for (offset, value) in slab.into_iter().enumerate() {
            let column = projection.column_i128(start + offset);
            let expected = lambda
                .iter()
                .zip(column)
                .fold(F::zero(), |sum, (&w, c)| sum + w * F::from_i128(c));
            assert_eq!(value, expected);
        }
    }
    let mut a = [F::zero(); 3];
    let mut b = a;
    first.eval_slab(boundary, &mut a).unwrap();
    second.eval_slab(boundary, &mut b).unwrap();
    assert_eq!(a, b);
    first.eval_slab(plan.domain_len(), &mut []).unwrap();
    assert!(matches!(
        first.eval_slab(usize::MAX, &mut a),
        Err(AkitaError::InvalidSize { .. })
    ));
}

#[test]
fn transpose_point_matches_second_tile_at_nu_z_22() {
    let plan = ProjectionPlan::select(22, 1u128 << 60, 1_000_000, 40).unwrap();
    let seed = [0x73; 32];
    let lambda = deterministic_field_vec(plan.num_outputs(), 22);
    let tile = super::selectors::TILE;
    let low_radix = plan.radices()[0];
    assert!(low_radix >= 2 * tile);

    // Fix the high bits to select the second tile and evaluate at a
    // non-Boolean point inside that tile.
    let mut point = vec![F::zero(); 22];
    let low_bits = tile.trailing_zeros() as usize;
    point[..low_bits].copy_from_slice(&deterministic_field_vec(low_bits, 256));
    point[low_bits] = F::one();
    let mut slab = vec![F::zero(); tile];
    eval_transpose_slab(&plan, seed, &lambda, tile, &mut slab).unwrap();
    let expected = mle_eval_le_reference(&slab, &point[..low_bits]);
    assert_eq!(
        eval_transpose_at_point(&plan, seed, &lambda, &point).unwrap(),
        expected,
    );
    assert_eq!(
        Projection::sample(plan, seed)
            .eval_transpose_at_point(&lambda, &point)
            .unwrap(),
        expected,
    );
}

#[test]
fn transpose_point_matches_column_in_second_upper_tile() {
    use jolt_field::Prime64Offset59 as G;

    let plan =
        ProjectionPlan::select_for_modulus(Q64_MODULUS, 26, 300_000, (1 << 31) - 1, 40).unwrap();
    assert_eq!(plan.num_layers(), 2);
    let upper_digit = super::selectors::TILE + 1;
    assert!(upper_digit < plan.radices()[1]);

    // A Boolean point selects one column. Keep the low digit in the first tile.
    let index = upper_digit * plan.radices()[0] + 3;
    let point: Vec<_> = (0..plan.nu_z())
        .map(|bit| G::from_u64(((index >> bit) & 1) as u64))
        .collect();
    let seed = [0x73; 32];
    let projection = Projection::sample(plan, seed);
    let lambda: Vec<_> = (1..=plan.num_outputs() as u64).map(G::from_u64).collect();
    let expected = lambda
        .iter()
        .zip(projection.column_i128(index))
        .fold(G::zero(), |sum, (&w, c)| sum + w * G::from_i128(c));

    assert_eq!(
        eval_transpose_at_point(&plan, seed, &lambda, &point).unwrap(),
        expected
    );
    assert_eq!(
        projection.eval_transpose_at_point(&lambda, &point).unwrap(),
        expected
    );
}

#[test]
fn transpose_supports_q64_and_ext2_fields() {
    use jolt_field::{Ext2, Prime64Offset59 as G};
    type G2 = Ext2<G>;

    let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 10, 1u128 << 50, 1000, 40).unwrap();
    let seed = [0x39; 32];
    let projection = Projection::sample(plan, seed);
    let lambda: Vec<_> = (1..=plan.num_outputs())
        .map(|i| G::from_u64(i as u64))
        .collect();
    let r: Vec<_> = (2..12).map(G::from_u64).collect();
    let mut slab = vec![G::zero(); plan.domain_len()];
    TransposeEvaluator::new(projection.clone(), &lambda)
        .unwrap()
        .eval_slab(0, &mut slab)
        .unwrap();
    let expected = mle_eval_le_reference(&slab, &r);
    assert_eq!(
        eval_transpose_at_point(&plan, seed, &lambda, &r).unwrap(),
        expected
    );
    assert_eq!(
        projection.eval_transpose_at_point(&lambda, &r).unwrap(),
        expected
    );

    let lambda_ext: Vec<_> = (1..=plan.num_outputs() as u64)
        .map(|i| G2::new(G::from_u64(i), G::from_u64(i * 3 + 1)))
        .collect();
    let r_ext: Vec<_> = (2..12)
        .map(|i| G2::new(G::from_u64(i), G::from_u64(i + 5)))
        .collect();
    let mut slab_ext = vec![G2::zero(); plan.domain_len()];
    eval_transpose_slab(&plan, seed, &lambda_ext, 0, &mut slab_ext).unwrap();
    let expected_ext = mle_eval_le_reference(&slab_ext, &r_ext);
    assert_eq!(
        eval_transpose_at_point(&plan, seed, &lambda_ext, &r_ext).unwrap(),
        expected_ext
    );
    assert_eq!(
        projection
            .eval_transpose_at_point(&lambda_ext, &r_ext)
            .unwrap(),
        expected_ext
    );
}

#[test]
fn transpose_rejects_mismatched_field_modulus() {
    use jolt_field::{Ext2, Prime64Offset59};

    fn check_paths<G: Field + 'static>(plan: ProjectionPlan) {
        let seed = [0x42; 32];
        let projection = Projection::sample(plan, seed);
        let lambda = vec![G::one(); plan.num_outputs()];
        let r = vec![G::one(); plan.nu_z() as usize];
        let mut slab = [G::zero(); 8];
        assert!(matches!(
            eval_transpose_at_point(&plan, seed, &lambda, &r),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            projection.eval_transpose_at_point(&lambda, &r),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            eval_transpose_slab(&plan, seed, &lambda, 0, &mut slab),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            PreparedTranspose::new(&projection, &lambda),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            TransposeEvaluator::new(projection, &lambda),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            TransposeEvaluator::from_seed(plan, seed, &lambda),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    let q128_plan = ProjectionPlan::select(10, 1u128 << 50, 1000, 40).unwrap();
    let q64_plan =
        ProjectionPlan::select_for_modulus(Q64_MODULUS, 10, 1u128 << 50, 1000, 40).unwrap();
    check_paths::<Prime64Offset59>(q128_plan);
    check_paths::<Ext2<Prime64Offset59>>(q128_plan);
    check_paths::<F>(q64_plan);
}

#[test]
fn batched_limb_kernels_match_portable_across_row_and_column_tails() {
    let stride = 37;
    let bytes: Vec<u8> = (0..128 * stride)
        .map(|i| (i * 103 + i / 13) as u8)
        .collect();
    let luts: Vec<SelectorLimbLut> = (0..128)
        .map(|row| {
            core::array::from_fn(|byte| {
                core::array::from_fn(|limb| u32::MAX - (row * 1024 + byte * 4 + limb) as u32)
            })
        })
        .collect();
    for rows in [0, 1, 3, 4, 7, 8, 11, 44, 128] {
        let luts = &luts[..rows];
        for width in [1, 3, 4, 29, 34] {
            for first in [false, true] {
                let mut expected = [[17; 4]; 34];
                accum_selector_limb_rows(
                    Backend::Portable,
                    &mut expected[..width],
                    &bytes,
                    stride,
                    3,
                    luts,
                    first,
                );
                for backend in [
                    Backend::Portable,
                    Backend::Neon,
                    Backend::Avx2,
                    Backend::Avx512,
                ]
                .into_iter()
                .filter(|b| b.is_available())
                {
                    let mut actual = [[17; 4]; 34];
                    accum_selector_limb_rows(
                        backend,
                        &mut actual[..width],
                        &bytes,
                        stride,
                        3,
                        luts,
                        first,
                    );
                    assert_eq!(
                        actual, expected,
                        "{backend:?}, rows={rows}, width={width}, first={first}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "single-threaded release timing for the two verifier entry points"]
fn bench_verifier_transpose() {
    use core::hint::black_box;
    use std::time::{Duration, Instant};

    const SAMPLES: usize = 101;
    for nu_z in [18, 20, 22, 24] {
        let plan = ProjectionPlan::select(nu_z, 1u128 << 60, 1_000_000, 40).unwrap();
        let seed = [0x42; 32];
        let lambda = deterministic_field_vec(plan.num_outputs(), 1000);
        let r = deterministic_field_vec(nu_z as usize, 2000);
        let streaming =
            || black_box(eval_transpose_at_point(&plan, black_box(seed), &lambda, &r).unwrap());
        let materialized = || {
            black_box(
                Projection::sample(plan, black_box(seed))
                    .eval_transpose_at_point(&lambda, &r)
                    .unwrap(),
            )
        };
        for _ in 0..10 {
            assert_eq!(streaming(), materialized());
        }
        let mut stream_times = [Duration::ZERO; SAMPLES];
        let mut sampled_times = [Duration::ZERO; SAMPLES];
        for (stream_time, sample_time) in stream_times.iter_mut().zip(&mut sampled_times) {
            let start = Instant::now();
            streaming();
            *stream_time = start.elapsed();
            let start = Instant::now();
            materialized();
            *sample_time = start.elapsed();
        }
        stream_times.sort_unstable();
        sampled_times.sort_unstable();
        std::println!(
            "nu_z={nu_z} streaming={:.3} us materialized={:.3} us",
            stream_times[SAMPLES / 2].as_secs_f64() * 1e6,
            sampled_times[SAMPLES / 2].as_secs_f64() * 1e6,
        );
    }
}

#[test]
fn transpose_rejects_mismatched_dimensions() {
    let plan = ProjectionPlan::select(10, 1u128 << 50, 1000, 40).unwrap();
    let seed = [0x99; 32];
    let good_lambda = vec![F::one(); plan.num_outputs()];
    let bad_lambda = vec![F::one(); plan.num_outputs() - 1];
    let good_r = vec![F::one(); 10];
    let bad_r = vec![F::one(); 9];

    assert!(matches!(
        eval_transpose_at_point(&plan, seed, &bad_lambda, &good_r),
        Err(AkitaError::InvalidSize { .. })
    ));
    assert!(matches!(
        eval_transpose_at_point(&plan, seed, &good_lambda, &bad_r),
        Err(AkitaError::InvalidPointDimension {
            expected: 10,
            actual: 9
        })
    ));
    assert!(matches!(
        TransposeEvaluator::from_seed(plan, seed, &bad_lambda),
        Err(AkitaError::InvalidSize { .. })
    ));
    let mut buf = vec![F::zero(); 10];
    assert!(matches!(
        eval_transpose_slab(&plan, seed, &good_lambda, 1020, &mut buf),
        Err(AkitaError::InvalidSize { .. })
    ));
}

/// At every bound prefix, the eq-weighted sum of a block's cells is the
/// verifier's point evaluation at the prefix followed by the block's bits,
/// and the folds return that sum on blocks spread over the domain.
/// [`TransposeFolds`] of `plan`'s projection from a fixed seed agree, at
/// every bound prefix of `point`, with the dense block sums of its slab and
/// with point evaluation on Boolean suffixes.
fn check_folds<E: Field + 'static>(plan: ProjectionPlan, lambda: &[E], point: &[E]) {
    let projection = Projection::sample(plan, [0x4b; 32]);
    let nu_z = plan.nu_z() as usize;
    let mut cells = vec![E::zero(); plan.domain_len()];
    TransposeEvaluator::new(projection.clone(), lambda)
        .unwrap()
        .eval_slab(0, &mut cells)
        .unwrap();
    let prepared = PreparedTranspose::new(&projection, lambda).unwrap();
    let mut folds = prepared.folds();
    for k in 0..=nu_z {
        assert_eq!(folds.bound(), k);
        let prefix = &point[..k];
        let blocks = 1usize << (nu_z - k);
        let eq = EqPolynomial::evals(prefix).unwrap();
        let dense = |block: usize| -> E {
            eq.iter()
                .zip(&cells[block << k..(block + 1) << k])
                .map(|(&e, &v)| e * v)
                .sum()
        };
        for block in [0, blocks / 3, blocks - 1] {
            let bits: Vec<E> = (0..nu_z - k)
                .map(|bit| E::from_u64(((block >> bit) & 1) as u64))
                .collect();
            let full: Vec<E> = prefix.iter().chain(&bits).copied().collect();
            let expected = projection.eval_transpose_at_point(lambda, &full).unwrap();
            assert_eq!(dense(block), expected, "nu_z {nu_z}, k {k}, block {block}");
        }
        let spread: Vec<usize> = (0..blocks).step_by((blocks / 40).max(1)).collect();
        let expected: Vec<E> = spread.iter().map(|&block| dense(block)).collect();
        assert_eq!(
            folds.blocks(&spread).unwrap(),
            expected,
            "nu_z {nu_z}, k {k}"
        );
        assert!(matches!(
            folds.blocks(&[0, blocks]),
            Err(AkitaError::InvalidSize { .. })
        ));
        if k < nu_z {
            folds.bind(point[k]).unwrap();
        }
    }
    assert!(matches!(
        folds.bind(point[0]),
        Err(AkitaError::InvalidPointDimension { .. })
    ));
}

#[test]
fn folds_match_point_evaluation_with_boolean_suffix() {
    use jolt_field::{Ext2, FpExt4, Prime64Offset59 as G};
    type G2 = Ext2<G>;
    type G4 = FpExt4<G>;
    for nu_z in [12, 15] {
        let plan = ProjectionPlan::select(nu_z, 1u128 << 60, 1_000_000, 40).unwrap();
        let lambda = deterministic_field_vec(plan.num_outputs(), 31);
        check_folds(plan, &lambda, &deterministic_field_vec(nu_z as usize, 32));
    }
    let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 14, 1u128 << 50, 1000, 40).unwrap();
    let ext = |i: u64| G2::new(G::from_u64(i * 7 + 3), G::from_u64(i * i + 1));
    let lambda: Vec<_> = (0..plan.num_outputs() as u64).map(ext).collect();
    let point: Vec<_> = (100..114).map(ext).collect();
    check_folds(plan, &lambda, &point);
    // A field without a lane encoding takes the field-arithmetic paths.
    let lambda: Vec<G4> = (0..plan.num_outputs() as u64)
        .map(|i| G4::from_u64(i * i + 5))
        .collect();
    let point: Vec<G4> = (200..214).map(G4::from_u64).collect();
    check_folds(plan, &lambda, &point);
}

/// Stored lane sums are `Σ_i lanes[i]·2^{16i}` in the field, for every
/// field with a lane encoding: Q128 at the lane extremes, at the two sums
/// whose first carry lands next to a multiple of `2^128` (`−2^128` and
/// `2^129 − 1`, which take the wrap correction), and on pseudo-random lanes,
/// through the four-cell path and, for the last two cells, its tail; Q64
/// (the low four lanes) and `Ext2<Q64>` (two such halves) on the same lanes,
/// whose magnitudes reach `2^79`, and at sums next to `±2^64`.
#[test]
fn stored_lane_sums_match_field_arithmetic() {
    use jolt_field::{Ext2, Prime64Offset59 as G};
    fn sum<E: Field>(lanes: &[i32]) -> E {
        let radix = E::from_u64(1 << 16);
        lanes.iter().rev().fold(E::zero(), |sum, &lane| {
            sum * radix + E::from_i64(lane.into())
        })
    }
    fn check<E: Field + 'static>(cells: &[[i32; 8]], expected: &[E]) {
        let mut stored = vec![E::one(); cells.len()];
        wide::store::<E, false>(cells, &mut stored);
        assert_eq!(stored, expected);
        wide::store::<E, true>(cells, &mut stored);
        let doubled: Vec<E> = expected.iter().map(|&value| value + value).collect();
        assert_eq!(stored, doubled);
    }
    let extremes = [i32::MIN + 1, -(1 << 16), -1, 0, 1, 1 << 16, i32::MAX];
    let wraps = [
        [0, 0, 0, 0, 0, 0, 0, -(1 << 16)],
        [65535, 65535, 65535, 65535, 65535, 65535, 65535, 131_071],
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut cells: Vec<[i32; 8]> = extremes
        .iter()
        .flat_map(|&a| extremes.iter().map(move |&b| [a, b, a, b, b, a, b, a]))
        .collect();
    cells.extend(wraps);
    cells.extend((0..201).map(|_| {
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i32).max(i32::MIN + 1)
        })
    }));
    cells.extend(wraps);
    assert_eq!(cells.len() % 4, 2);
    let expected: Vec<F> = cells.iter().map(|lanes| sum(lanes)).collect();
    check(&cells, &expected);

    // `−2^64`, `−1`, `2^64 − 1` and `2^64`: the sign and fold of the Q64 decode.
    let near_2_64 = [
        [0, 0, 0, -(1 << 16)],
        [-1, 0, 0, 0],
        [65535; 4],
        [0, 0, 0, 1 << 16],
    ];
    let halves: Vec<[i32; 4]> = cells
        .iter()
        .flat_map(|&[a0, a1, a2, a3, b0, b1, b2, b3]| [[a0, a1, a2, a3], [b0, b1, b2, b3]])
        .chain(near_2_64)
        .collect();
    let q64: Vec<[i32; 8]> = halves
        .iter()
        .map(|&[a0, a1, a2, a3]| [a0, a1, a2, a3, 0, 0, 0, 0])
        .collect();
    let expected: Vec<G> = halves.iter().map(|half| sum(half)).collect();
    check(&q64, &expected);
    let expected: Vec<Ext2<G>> = cells
        .iter()
        .map(|lanes| Ext2::new(sum(&lanes[..4]), sum(&lanes[4..])))
        .collect();
    check(&cells, &expected);
}

/// The Q64 fallback topologies at `nu_z = 10` have more 16-row batches than
/// 256-column tiles at their upper layer, so the streamed evaluator splits
/// each group's rows there.
#[test]
fn fallback_topologies_split_upper_layer_rows_at_q64() {
    use jolt_field::Prime64Offset59 as G;

    for (h_z, groups, widths) in [
        (360_287_970_189_639_680, 2, [128, 128]),
        (504_403_158_265_495_552, 1, [384, 384]),
        (1_441_151_880_758_558_720, 1, [512, 512]),
    ] {
        let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 10, h_z, 512, 40).unwrap();
        assert_eq!((plan.groups(), plan.widths()), (groups, &widths[..]));
        let (c_in, c_out, radix) = (widths[0], widths[1], plan.radices()[1]);
        assert!((c_in * radix).div_ceil(256) < c_out.div_ceil(4).div_ceil(16));

        let seed = [widths[0] as u8; 32];
        let lambda: Vec<_> = (1..=plan.num_outputs() as u64)
            .map(|i| G::from_u64(i * 7 + 3))
            .collect();
        let r: Vec<_> = (0..10u64).map(|i| G::from_u64(i * 11 + 2)).collect();
        let mut slab = vec![G::zero(); plan.domain_len()];
        eval_transpose_slab(&plan, seed, &lambda, 0, &mut slab).unwrap();
        assert_eq!(
            eval_transpose_at_point(&plan, seed, &lambda, &r).unwrap(),
            mle_eval_le_reference(&slab, &r),
        );
    }
}

mod layouts;
