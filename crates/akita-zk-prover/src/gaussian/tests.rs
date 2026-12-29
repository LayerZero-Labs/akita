use super::cdt_tables::{PROPOSALS, ROWS};
use super::*;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

const ONE_Q64: u128 = 1 << 64;

#[test]
fn cdt_matches_scalar_at_all_thresholds() {
    use super::cdt::CdtKernel;
    let kernels = [CdtKernel::Scalar, CdtKernel::detect()].into_iter();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let kernels =
        kernels.chain(std::arch::is_x86_feature_detected!("avx2").then_some(CdtKernel::Avx2));
    let mut rng = ChaCha20Rng::from_seed([0xcdu8; 32]);
    assert_eq!(PROPOSALS.len(), ROWS.len());
    for (&(_, table), &rows) in PROPOSALS.iter().zip(ROWS) {
        let mut coins = Vec::new();
        let mut magnitudes = Vec::new();
        let mut check = |coin: [u64; 3]| {
            let expected = rows
                .iter()
                .map(|&entry| super::fixed::sub(coin, entry).1 as u32)
                .sum::<u32>();
            let mut bytes = [0; 36];
            for (dst, word) in bytes[4..28].chunks_exact_mut(8).zip(coin) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            coins.push(bytes);
            magnitudes.push(expected);
        };
        check([0; 3]);
        check([u64::MAX; 3]);
        for &entry in rows {
            check(entry);
            check(super::fixed::sub(entry, [1, 0, 0]).0);
            let successor = super::fixed::sub(entry.map(|word| !word), [1, 0, 0]).0;
            check(successor.map(|word| !word));
        }
        for _ in 0..4096 {
            check(core::array::from_fn(|_| rng.next_u64()));
        }
        let mut out = vec![u32::MAX; coins.len()];
        for implementation in kernels.clone() {
            out.fill(u32::MAX);
            implementation.sample_many(table, &coins, &mut out);
            assert_eq!(out, magnitudes);
            for n in 1..=15 {
                out[..n].fill(u32::MAX);
                implementation.sample_many(table, &coins[..n], &mut out[..n]);
                assert_eq!(out[..n], magnitudes[..n]);
            }
        }
    }
}

#[test]
fn exp_neg_ct_matches_f64_across_0_to_44() {
    let mut max_rel_err = 0.0_f64;
    // Dense grid across [0, 44], including exact multiples of ln(2) and tiny values.
    for step in 0..=4400 {
        let x = (step as f64) * 0.01;
        let x_q64 = (x * (ONE_Q64 as f64)).round() as u128;
        let exact = (-x).exp();
        let got = exp_neg_ct_to_f64(x_q64);
        let rel_err = (got - exact).abs() / exact;
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
        assert!(
            rel_err < 1e-15,
            "exp(-{x}) rel_err={rel_err:.3e} >= 1e-15 (got={got:.17e}, exact={exact:.17e})"
        );
    }
    // Boundary points near multiples of ln(2).
    for k in 0..=63 {
        for delta in [-1e-12_f64, 0.0, 1e-12] {
            let x = (k as f64) * core::f64::consts::LN_2 + delta;
            if x < 0.0 || x > 44.0 {
                continue;
            }
            let x_q64 = (x * (ONE_Q64 as f64)).round() as u128;
            let exact = (-x).exp();
            let got = exp_neg_ct_to_f64(x_q64);
            let rel_err = (got - exact).abs() / exact;
            assert!(
                rel_err < 1e-15,
                "boundary k={k} x={x}: rel_err={rel_err:.3e}"
            );
        }
    }
    assert!(max_rel_err < 1e-15);
}

#[test]
fn gaussian_moments_and_chi_square_across_scales() {
    let mut rng = ChaCha20Rng::from_seed([0x42u8; 32]);
    let n = 100_000usize;
    let sigmas = [
        1.55,
        1.55 * 16.0,        // 1.55 * 2^4
        1.55 * 4096.0,      // 1.55 * 2^12
        1.55 * 1_048_576.0, // 1.55 * 2^20
        50_000.0,           // arbitrary non-power-of-two sigma
    ];

    for &sigma in &sigmas {
        let samples = sample_gaussian_i32_vec(n, sigma, &mut rng).unwrap();
        assert_eq!(samples.len(), n);

        check_distribution(sigma, &samples);
    }
}

fn check_distribution(sigma: f64, samples: &[i32]) {
    let n = samples.len();
    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / (n as f64);
    let var = samples
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let m4 = samples
        .iter()
        .map(|&x| {
            let d = f64::from(x) - mean;
            d * d * d * d
        })
        .sum::<f64>()
        / (n as f64);
    let kurtosis = m4 / (var * var);

    // Standard error of mean is sigma / sqrt(n); allow 4.5 sigma.
    let se_mean = sigma / (n as f64).sqrt();
    assert!(
        mean.abs() < 4.5 * se_mean,
        "sigma={sigma}: mean={mean} exceeds 4.5*SE ({})",
        4.5 * se_mean
    );

    // Relative standard error of sample variance is sqrt(2/n) ~ 0.0045; allow 3%.
    let rel_var_err = (var - sigma * sigma).abs() / (sigma * sigma);
    assert!(
        rel_var_err < 0.03,
        "sigma={sigma}: var={var} differs from sigma^2={} by {:.3}%",
        sigma * sigma,
        rel_var_err * 100.0
    );

    // Kurtosis of Gaussian is 3.0; allow +-0.12 at N = 100k.
    assert!(
        (kurtosis - 3.0).abs() < 0.12,
        "sigma={sigma}: kurtosis={kurtosis} far from 3.0"
    );

    // 8-bin chi-square goodness-of-fit test on z / sigma.
    // Use half-integer boundaries or exact discrete bin probabilities when sigma is small
    // so the discrete mass at z = 0 is accounted for exactly.
    let bounds = [-1.5_f64, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
    let mut counts = [0usize; 8];
    for &x in samples {
        let t = f64::from(x) / sigma;
        let bin = bounds.iter().filter(|&&b| t >= b).count();
        counts[bin] += 1;
    }
    let probs: [f64; 8] = if sigma <= 1000.0 {
        // Exact discrete Gaussian bin probabilities over Z.
        let r_max = (12.0 * sigma).ceil() as i32;
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        let mut bin_w = [0.0_f64; 8];
        let mut total_w = 0.0_f64;
        for z in -r_max..=r_max {
            let w = (-(f64::from(z) * f64::from(z)) * inv_2s2).exp();
            let t = f64::from(z) / sigma;
            let bin = bounds.iter().filter(|&&b| t >= b).count();
            bin_w[bin] += w;
            total_w += w;
        }
        bin_w.map(|w| w / total_w)
    } else {
        let cdfs = [
            0.06680720126885807,
            0.15865525393145707,
            0.3085375387259869,
            0.5,
            0.6914624612740131,
            0.8413447460685429,
            0.9331927987311419,
        ];
        let mut p = [0.0_f64; 8];
        p[0] = cdfs[0];
        for i in 1..7 {
            p[i] = cdfs[i] - cdfs[i - 1];
        }
        p[7] = 1.0 - cdfs[6];
        p
    };
    let chi2: f64 = counts
        .iter()
        .zip(probs.iter())
        .map(|(&c, &p)| {
            if p == 0.0 {
                assert_eq!(c, 0, "sigma={sigma}: unexpected sample in zero-prob bin");
                0.0
            } else {
                let exp = (n as f64) * p;
                let diff = (c as f64) - exp;
                (diff * diff) / exp
            }
        })
        .sum();
    // 7 degrees of freedom: p = 1e-4 threshold is 29.9.
    assert!(
        chi2 < 30.0,
        "sigma={sigma}: chi2={chi2:.2} too large (counts={counts:?})"
    );
}

#[test]
fn acceptance_and_distribution_at_proposal_boundaries() {
    use super::fixed::{divide_pow2, Dyadic};

    let mut rng = ChaCha20Rng::from_seed([0xa6; 32]);
    let mut samples = vec![0; 100_000];
    let mut check = |sigma: f64, width: u64, shift: u32| {
        let plan = SamplerPlan::for_sigma(sigma).unwrap();
        assert_eq!(plan.shift_m, shift);
        let inv = if width == 155 {
            plan.inv_base
        } else {
            divide_pow2(10000, 2 * u128::from(width).pow(2), 256).unwrap()
        };
        assert_eq!(plan.inv_prop, inv, "sigma={sigma}, proposal={width}");

        // The Poisson correction to sqrt(2*pi)*sigma is below one
        // binary64 ulp throughout the supported range.
        let base = sigma / f64::from(1u32 << shift);
        let extra = if width <= 310 {
            0.0
        } else {
            (2.0 * std::f64::consts::PI).sqrt().recip()
        };
        let p = base / (width as f64 / 100.0 + extra);
        assert!((0.8542..=1.0).contains(&p), "sigma={sigma}, p={p}");
        let trials = plan.sample_into(&mut samples, &mut rng).unwrap().trials;
        // Trials to n successes follow a negative binomial distribution.
        let n = samples.len() as f64;
        let sd = (n * (1.0 - p)).sqrt() / p;
        assert!(
            (trials as f64 - n / p).abs() <= 6.0 * sd + 1.0,
            "sigma={sigma}, observed={}, expected={p}",
            n / trials as f64
        );
        check_distribution(sigma, &samples);
    };

    check(BASE_SIGMA_155, 155, 0);
    for pair in PROPOSALS.windows(2) {
        let lower = pair[0].0;
        let upper = pair[1].0;
        // Find the first binary64 strictly above the exact lower edge.
        let boundary = lower as f64 / 100.0;
        let above = if lower != 155
            && Dyadic::positive(boundary)
                .unwrap()
                .cmp_hundredths(lower)
                .is_gt()
        {
            boundary
        } else {
            boundary.next_up()
        };
        for shift in [0, 1, 2, 3, 20] {
            if shift == 0 || lower >= 310 {
                check(above * f64::from(1u32 << shift), upper, shift);
            }
        }
    }
    check(MAX_GAUSSIAN_SIGMA, 420, 24);
}

#[test]
fn exp_q192_matches_decimal_vectors() {
    use super::fixed::sub;

    for (x, expected, expected_shift) in super::exp_vectors::EXP_CASES {
        let (got, shift) = exp_neg_mantissa_shift_ct(x);
        assert_eq!(shift, expected_shift, "range reduction at {x:x?}");
        let (forward, borrow) = sub(got, expected);
        let diff = if borrow == 0 {
            forward
        } else {
            sub(expected, got).0
        };
        // 2 ulps is stricter than 2^-180 relative error for normalized mantissas.
        assert!(
            diff[2] == 0 && diff[1] == 0 && diff[0] <= 2,
            "{x:x?}: {diff:x?}"
        );
    }
    assert_eq!(exp_neg_mantissa_shift_ct([0, 0, 0, 178]), ([0; 3], 256));
}

#[test]
fn cdt_order_and_exact_sampler_boundaries() {
    use super::fixed::{sub, ExactInvTwoSigmaSq};
    use super::sampler::SamplerPlan;

    for &table in ROWS {
        assert_ne!(*table.last().unwrap(), [0; 3]);
        assert!(table.windows(2).all(|w| sub(w[1], w[0]).1 == 1));
    }
    for (sigma, shift) in [
        (1.55, 0),
        (1.55 + 1e-13, 0),
        (3.10, 0),
        (3.10 + 1e-13, 0),
        (4.40, 0),
        (6.20, 1),
    ] {
        let plan = SamplerPlan::for_sigma(sigma).unwrap();
        assert_eq!(plan.shift_m, shift);
        assert_eq!(
            plan.inv_base,
            ExactInvTwoSigmaSq::from_f64(sigma)
                .unwrap()
                .base_q256(shift)
        );
        assert_eq!(sub(plan.inv_base, plan.inv_prop).1, 0);
    }
    for sigma in [1.55, 3.10] {
        let a = SamplerPlan::for_sigma(sigma).unwrap();
        let b = SamplerPlan::for_sigma(sigma + 1e-13).unwrap();
        assert_ne!(a.inv_base, b.inv_base);
    }
}

#[test]
fn gaussian_tables_match_certified_generator() {
    use std::process::Command;
    let script = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../scripts/gen_gaussian_tables.py"
    );
    let out = std::env::temp_dir().join(format!("akita-gaussian-tables-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    let output = match Command::new("python3").arg(script).arg(&out).output() {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("skipping the Gaussian table check: python3 is not on PATH");
            return;
        }
        Err(error) => panic!("cannot run python3: {error}"),
    };
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let read = |name| std::fs::read_to_string(out.join(name)).unwrap();
    let generated = [
        read("cdt_tables.rs"),
        read("exp_tables.rs"),
        read("exp_vectors.rs"),
    ];
    std::fs::remove_dir_all(&out).unwrap();
    assert_eq!(generated[0], include_str!("cdt_tables.rs"));
    assert_eq!(generated[1], include_str!("exp_tables.rs"));
    assert_eq!(generated[2], include_str!("exp_vectors.rs"));
}
