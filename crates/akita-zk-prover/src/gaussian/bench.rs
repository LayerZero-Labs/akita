use super::*;
use akita_zk_common::{Q128Profile, SigmaParams};
use std::time::Instant;

#[cfg(target_os = "macos")]
fn load() -> String {
    let output = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

#[cfg(not(target_os = "macos"))]
fn load() -> String {
    "unavailable".to_owned()
}

// RAYON_NUM_THREADS=1 cargo test -p akita-zk-prover --release --lib -- bench_jolt_k16 --ignored --nocapture
#[test]
#[ignore = "single-worker production vector timings"]
fn bench_jolt_k16() {
    #[cfg(feature = "parallel")]
    assert_eq!(run_secret(rayon::current_num_threads).unwrap(), 1);
    // Frozen planner outputs for RecursiveCommitmentConfig<fp128::OneHot>,
    // K=16, log_t+4 variables, 64 columns, single chunk, default cut 3,
    // d=128 and pad rank 7. As in standalone_bench, count the padded
    // witness in the output length but only live digits in the norm.
    // Columns: log_t, live w, padded w, t_hat_res, r_res, pad digits.
    for (log_t, live, padded, t, r, pads) in [
        (20, 795_456, 917_504, 200_704, 28_800, 79_232),
        (24, 1_267_776, 1_310_720, 286_720, 28_800, 80_896),
    ] {
        let n_priv = padded + t + r + pads;
        let norm_sq = live as u128 * 4 * 4 + (t + r + pads) as u128 * 8 * 8;
        let mut samples = vec![0; n_priv];
        // Also straddle the former 4.40 cliff at 44/45 and 37/38.
        for alpha in [24, 32, 37, 38, 40, 41, 44, 45, 62, 80] {
            let params =
                SigmaParams::from_bounds::<Q128Profile>(n_priv, norm_sq, 0, 0, f64::from(alpha))
                    .unwrap();
            let plan = SamplerPlan::for_sigma(params.sigma).unwrap();
            let start_load = load();
            let mut times = run_secret(|| {
                let mut rng = SecretRng::from_seed(&[0x42; 32]);
                plan.sample_into(&mut samples, &mut rng).unwrap();
                core::array::from_fn::<_, 7, _>(|_| {
                    let start = Instant::now();
                    plan.sample_into(&mut samples, &mut rng).unwrap();
                    let elapsed = start.elapsed();
                    std::hint::black_box(&samples);
                    elapsed
                })
            })
            .unwrap();
            let end_load = load();
            times.sort_unstable();
            println!(
                "T=2^{log_t} n={n_priv} alpha={alpha} sigma={} median={:.3}ms loads={start_load} {end_load}",
                params.sigma,
                times[3].as_secs_f64() * 1000.0,
            );
        }
    }
}

#[test]
#[ignore = "Whiteout sampler timings"]
fn bench_whiteout_cdt() {
    // K16 at log_t 20 and 24. Add the admitted prefix's 8192 extra
    // radix-16 blinding digits to the isolated planner's norm bound.
    for (n, norm) in [(1_309_952, 32_403_456u128), (1_806_592, 39_022_592)] {
        for alpha in [16, 32] {
            let params = SigmaParams::from_bounds::<Q128Profile>(
                n,
                norm + 8192 * 64,
                0,
                0,
                f64::from(alpha),
            )
            .unwrap();
            let plan = SamplerPlan::for_sigma(params.sigma).unwrap();
            let mut samples = vec![0; n];
            let mut rng = SecretRng::from_seed(&[0x42; 32]);
            plan.sample_into(&mut samples, &mut rng).unwrap();
            let start_load = load();
            #[cfg(target_os = "macos")]
            let cpu = || {
                unsafe extern "C" {
                    fn clock_gettime_nsec_np(id: u32) -> u64;
                }
                // SAFETY: Darwin CLOCK_PROCESS_CPUTIME_ID is 12 and takes no pointers.
                unsafe { clock_gettime_nsec_np(12) }
            };
            #[cfg(target_os = "macos")]
            let before = cpu();
            let start = Instant::now();
            for _ in 0..3 {
                plan.sample_into(&mut samples, &mut rng).unwrap();
                std::hint::black_box(&samples);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / 3.0;
            #[cfg(target_os = "macos")]
            let cpu_ms = (cpu() - before) as f64 / 3e6;
            #[cfg(not(target_os = "macos"))]
            let cpu_ms = f64::NAN;
            println!(
                "Z={n} alpha={alpha} ms={ms:.3} cpu={cpu_ms:.3} loads={start_load} {}",
                load()
            );
        }
    }
}
