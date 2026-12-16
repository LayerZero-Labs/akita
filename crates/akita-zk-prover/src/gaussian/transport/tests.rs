use super::*;
use crate::gaussian::{SamplerPlan, SecretRng};
use akita_constant_time::run_secret;
use akita_params::zk::transport::{z_l2_sq_bound, z_linf_bound, DUMMY_TEST_M_NUM, TRANSPORT_M_NUM};
use std::io::Write;

#[test]
fn mixed_rings_match_negacyclic_multiplication() {
    let mut rng = SecretRng::from_seed(&[11; 32]);
    let mut end = 0;
    let mut segments = Vec::new();
    for d in [128, 256, 512, 64, 192] {
        let start = end;
        end += 5 * d;
        segments.push((start..end, d));
    }
    let layout = RingLayout(segments);
    for _ in 0..3 {
        let s: Vec<i8> = (0..end)
            .map(|_| (rng.next_u32() % 255) as i16 - 127)
            .map(|x| x as i8)
            .collect();
        let mut z: Vec<i32> = (0..end).map(|_| (rng.next_u32() as i32) >> 6).collect();
        let c0 = core::array::from_fn(|_| 4 * ((rng.next_u32() % 31) as i8 - 15));
        let t = core::array::from_fn(|_| (rng.next_u32() % 7) as i8 - 3);
        let windows = Windows::new(&s, layout.clone());
        let mut expected_y = z.clone();
        let mut expected_z = z.clone();
        let mut g = [0i64; 64];
        let mut dots = [0i64; 64];
        for (range, d) in &layout.0 {
            for start in range.clone().step_by(*d) {
                for k in 0..*d {
                    for j in 0..64 {
                        let pos = k + j * d / 64;
                        let dest = start + pos % d;
                        let v = i32::from(s[start + k]) * if pos < *d { 1 } else { -1 };
                        expected_y[dest] -= v * i32::from(c0[j]);
                        expected_z[dest] += v * i32::from(t[j]);
                        g[j] += i64::from(v) * i64::from(s[dest]);
                        dots[j] += i64::from(v) * i64::from(z[dest]);
                    }
                }
            }
        }
        let mut y = vec![0; end];
        assert_eq!(*windows.gram(), g);
        assert_eq!(*windows.mask_and_correlations(&z, &c0, &mut y), dots);
        assert_eq!(y, expected_y);
        let norms = windows.response_and_norms(&mut z, &t);
        assert_eq!(z, expected_z);
        assert_eq!(
            norms.0,
            z.iter()
                .map(|&x| u128::from(x.unsigned_abs()).pow(2))
                .sum::<u128>()
        );
        assert_eq!(norms.1, z.iter().map(|x| x.unsigned_abs()).max().unwrap());
    }
}

#[test]
fn norm_blocks_widen_before_the_total_exceeds_u64() {
    // Include a partial last block in each polynomial. The last
    // coordinate alone sets the maximum.
    const D: usize = (1 << 11) + 64;
    let s = vec![0; 3 * D];
    let windows = Windows::new(&s, RingLayout(vec![(0..s.len(), D)]));
    let mut z = vec![-((1 << 26) - 2); s.len()];
    z[s.len() - 1] = (1 << 26) - 1;
    let expected = z
        .iter()
        .map(|&x| (i128::from(x) * i128::from(x)) as u128)
        .sum::<u128>();
    assert!(expected > u128::from(u64::MAX));
    assert_eq!(
        windows.response_and_norms(&mut z, &[0; 64]),
        (expected, (1 << 26) - 1)
    );
}

#[test]
fn invalid_witness_or_ring_partition_fails() {
    let new =
        |s: &[i8], d, sigma| TransportSampler::new(s, RingLayout(vec![(0..s.len(), d)]), sigma);
    assert!(new(&[-128; 128], 128, 65536).is_err());
    assert!(new(&[1; 256], 128, 63).is_err());
    assert!(new(&[1; 256], 128, 64).is_ok());
    assert!(new(&[1; 256], 96, 64).is_err());
    assert!(new(&[1; 256], 192, 64).is_err());
}

#[derive(Default)]
struct Histogram {
    accepted: usize,
    lift: [[usize; 7]; 4],
    z: [usize; 15],
}

fn chi_square(counts: &[usize], weights: &[f64]) -> f64 {
    let scale = counts.iter().sum::<usize>() as f64 / weights.iter().sum::<f64>();
    counts
        .iter()
        .zip(weights)
        .map(|(&count, &w)| {
            let expected = scale * w;
            assert!(expected >= 5.);
            (count as f64 - expected).powi(2) / expected
        })
        .sum()
}

#[test]
#[ignore = "two million full N=256 attempts, run in release mode"]
fn transport_distribution() {
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    const SIGMA: u32 = 64;
    const RUNS: usize = 1_000_000;
    let l2 = z_l2_sq_bound(SIGMA, 256).unwrap();
    let linf = z_linf_bound(SIGMA, 256).unwrap();
    let plan = SamplerPlan::for_sigma(f64::from(SIGMA)).unwrap();
    for (id, s) in [
        [1; 256],
        core::array::from_fn(|i| if i % 4 == 0 { -2 } else { 0 }),
    ]
    .iter()
    .enumerate()
    {
        let counts = run_secret(|| {
            let sampler = TransportSampler::new(s, RingLayout(vec![(0..256, 128)]), SIGMA).unwrap();
            let batch = |i: usize| {
                let mut seed = [id as u8; 32];
                seed[..8].copy_from_slice(&(i as u64).to_le_bytes());
                let mut rng = SecretRng::from_seed(&seed);
                let mut counts = Histogram::default();
                for _ in 0..RUNS / 1000 {
                    let c0 = start::sample(&mut rng);
                    let mut z = [0; 256];
                    plan.sample_into(&mut z, &mut rng).unwrap();
                    let d = sampler
                        .windows
                        .mask_and_correlations(&z, &c0, &mut [0; 256]);
                    let mut label = Label([0; 16]);
                    rng.fill_bytes(&mut label.0);
                    let (t, ok) = sampler.run_steps(&c0, &d, &label, &mut rng);
                    let (sq, max) = sampler.windows.response_and_norms(&mut z, &t);
                    let lift = ChallengeLift(core::array::from_fn(|k| c0[k] + t[k]));
                    if accept(ok, &lift, (sq, max), l2, linf) {
                        counts.accepted += 1;
                        // One coefficient per attempt. Pool both tails.
                        let r = label.residue(0) as usize;
                        let m = (i32::from(lift.0[0]) - r as i32) / 4;
                        counts.lift[r][(m + 3).clamp(0, 6) as usize] += 1;
                        counts.z[((z[0] + 16).div_euclid(32) + 7).clamp(0, 14) as usize] += 1;
                    }
                }
                counts
            };
            #[cfg(feature = "parallel")]
            let batches = (0..1000).into_par_iter().map(batch).collect::<Vec<_>>();
            #[cfg(not(feature = "parallel"))]
            let batches = (0..1000).map(batch).collect::<Vec<_>>();
            let mut total = Histogram::default();
            for h in batches {
                total.accepted += h.accepted;
                for r in 0..4 {
                    for j in 0..7 {
                        total.lift[r][j] += h.lift[r][j];
                    }
                }
                for j in 0..15 {
                    total.z[j] += h.z[j];
                }
            }
            total
        })
        .unwrap();
        let p = (2f64.powi(80) / (TRANSPORT_M_NUM as f64 * DUMMY_TEST_M_NUM as f64)).powi(64);
        let deviation =
            (counts.accepted as f64 - RUNS as f64 * p) / (RUNS as f64 * p * (1. - p)).sqrt();
        assert!(deviation.abs() < 6., "survival deviation {deviation}");
        let lift_chi: [f64; 4] = core::array::from_fn(|r| {
            let mut mass = [0.; 7];
            for k in -20i32..=20 {
                mass[(k + 3).clamp(0, 6) as usize] +=
                    (-f64::from(4 * k + r as i32).powi(2) / 32.).exp();
            }
            chi_square(&counts.lift[r], &mass)
        });
        let mut mass = [0.; 15];
        for k in -1024i32..=1024 {
            mass[((k + 16).div_euclid(32) + 7).clamp(0, 14) as usize] +=
                (-0.5 * (f64::from(k) / 64.).powi(2)).exp();
        }
        let z_chi = chi_square(&counts.z, &mass);
        writeln!(
            std::io::stdout().lock(),
            "witness={id} accepted={} deviation={deviation} lift_chi={lift_chi:?} z_chi={z_chi}",
            counts.accepted
        )
        .unwrap();
        // Chi-square upper tails below 10^-6 for 6 and 14 degrees of freedom.
        assert!(lift_chi.iter().all(|&x| x < 40.) && z_chi < 56.);
    }
}

/// The cut-3 J20 row, with the measured dimensions supplied by the catalog.
#[test]
#[ignore = "run separately with RAYON_NUM_THREADS=1 and 16 in release mode"]
fn bench_transport_j20() {
    use std::hint::black_box;
    use std::time::Instant;
    let parameter = |key: &str| std::env::var(key).unwrap().parse::<usize>().unwrap();
    let n = parameter("TRANSPORT_N");
    let pad = parameter("TRANSPORT_PAD");
    let sigma = parameter("TRANSPORT_SIGMA") as u32;
    let plan = SamplerPlan::for_sigma(f64::from(sigma)).unwrap();
    let l2 = z_l2_sq_bound(sigma, n).unwrap();
    let linf = z_linf_bound(sigma, n).unwrap();
    let layout = RingLayout(vec![(0..n - pad, 256), (n - pad..n, 256)]);
    run_secret(|| {
        let mut rng = SecretRng::from_seed(&[0xab; 32]);
        let s: Vec<i8> = (0..n).map(|_| (rng.next_u32() & 7) as i8 - 4).collect();
        let t0 = Instant::now();
        let sampler = TransportSampler::new(&s, layout, sigma).unwrap();
        let setup = t0.elapsed();
        let mut scalar = Vec::new();
        let mut full = Vec::new();
        let mut z = vec![0; n];
        let mut y = vec![0; n];
        for i in 0..12 {
            let begin = Instant::now();
            let c = start::sample(&mut rng);
            plan.sample_into(&mut z, &mut rng).unwrap();
            let d = sampler.windows.mask_and_correlations(&z, &c, &mut y);
            let mut label = Label([0; 16]);
            rng.fill_bytes(&mut label.0);
            let before = Instant::now();
            let (t, ok) = sampler.run_steps(&c, &d, &label, &mut rng);
            let elapsed = before.elapsed();
            let norms = sampler.windows.response_and_norms(&mut z, &t);
            let lift = ChallengeLift(core::array::from_fn(|j| c[j] + t[j]));
            black_box((accept(ok, &lift, norms, l2, linf), &y, &z));
            if i != 0 {
                full.push(begin.elapsed());
                scalar.push(elapsed);
            }
        }
        scalar.sort();
        full.sort();
        writeln!(
            std::io::stdout().lock(),
            "n={n} pad={pad} sigma={sigma} setup={setup:?} steps={:?} full={:?}",
            scalar[5],
            full[5]
        )
        .unwrap();
    })
    .unwrap();
}

#[test]
fn response_caps_include_the_boundary_and_reject_each_violation() {
    let lift = ChallengeLift([1; 64]);
    let norms = (3000, 40);
    assert!(accept(1, &lift, norms, 3000, 40));
    assert!(!accept(1, &lift, norms, 2999, 40));
    assert!(!accept(1, &lift, norms, 3000, 39));
    assert!(!accept(0, &lift, norms, 3000, 40));
    assert!(!accept(1, &ChallengeLift([32; 64]), norms, 3000, 40));
}

#[test]
fn accepted_responses_are_centered_along_the_witness() {
    const TRIALS: usize = 4000;
    const SIGMA: u32 = 6400;
    let plan = SamplerPlan::for_sigma(f64::from(SIGMA)).unwrap();
    let l2 = z_l2_sq_bound(SIGMA, 256).unwrap();
    let linf = z_linf_bound(SIGMA, 256).unwrap();
    let (count, first, projection, squares) = run_secret(|| {
        let s: [i8; 256] = core::array::from_fn(|j| if j & 1 == 0 { 100 } else { -100 });
        let sampler = TransportSampler::new(&s, RingLayout(vec![(0..256, 128)]), SIGMA).unwrap();
        let mut rng = SecretRng::from_seed(&[0x99; 32]);
        let mut count = 0;
        let mut first = 0i64;
        let mut projection = 0i64;
        let mut squares = 0u128;
        for _ in 0..TRIALS {
            let c0 = start::sample(&mut rng);
            let mut z = [0; 256];
            plan.sample_into(&mut z, &mut rng).unwrap();
            let d = sampler
                .windows
                .mask_and_correlations(&z, &c0, &mut [0; 256]);
            let mut label = Label([0; 16]);
            rng.fill_bytes(&mut label.0);
            let (t, ok) = sampler.run_steps(&c0, &d, &label, &mut rng);
            let norms = sampler.windows.response_and_norms(&mut z, &t);
            let lift = ChallengeLift(core::array::from_fn(|k| c0[k] + t[k]));
            if accept(ok, &lift, norms, l2, linf) {
                count += 1;
                first += i64::from(z[0]);
                projection += z
                    .iter()
                    .zip(&s)
                    .map(|(&x, &y)| i64::from(x) * i64::from(y))
                    .sum::<i64>();
                squares += norms.0;
            }
        }
        (count, first, projection, squares)
    })
    .unwrap();
    let p = (2f64.powi(80) / (TRANSPORT_M_NUM as f64 * DUMMY_TEST_M_NUM as f64)).powi(64);
    let accepted = f64::from(count);
    assert!((accepted - TRIALS as f64 * p).abs() < 4.5 * (TRIALS as f64 * p * (1. - p)).sqrt());
    let sigma = f64::from(SIGMA);
    let limit = 4.5 * sigma * accepted.sqrt();
    assert!((first as f64).abs() < limit);
    assert!((projection as f64).abs() < limit * 1600.);
    assert!((squares as f64 / (accepted * 256. * sigma * sigma) - 1.).abs() < 0.03);
}
