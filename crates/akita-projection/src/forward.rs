//! Prover forward pass `y = Pi z` (`i32 -> i64 -> i64`) fused with exact `B_z = sum z_a^2`.
//!
//! Layer 0 reads `&[i32]` directly and pads only the last partial fiber.
//! The same pass over the active chunks computes
//! `B_z = sum_a z_a^2: u128` and checks `|z_a| <= plan.z_abs_cap()`.
//! Subsequent layers execute exact `i64 -> i64` dense ternary contractions,
//! provably overflow-free under [`ProjectionPlan::select`].
//!
//! With the [certified radix bounds](crate::transpose), layer zero holds
//! at most 16 MiB of expanded coefficients and a 128 KiB tail. Both the
//! output and the collected tiles hold at most `4 * 56 * 32768` i64s
//! (56 MiB each). The dense layers release those tiles and coefficients
//! before expanding up to `512 * 512 * 2048` bytes (512 MiB) of coefficients.
//! Each active dense worker packs at most four fibers of `512 * 2048` i64s
//! (32 MiB). These are conservative payload bounds across all profiles,
//! excluding the sampled cores, the input and allocator overhead.

use akita_error::AkitaError;

use crate::core::Projection;
use crate::kernels::{self, Backend};
use crate::plan::ProjectionPlan;

/// Evaluate `(y_Pi, B_z) = (Pi z, ||z||_2^2)` on raw `i32` coordinates `z`
/// using the fastest available SIMD backend (and Rayon parallelism when
/// `feature = "parallel"` is enabled).
///
/// Indices `z.len()..plan.domain_len()` are treated as zero without copying `z`.
///
/// # Errors
///
/// - Returns [`AkitaError::InvalidSize`] if `z.len() > plan.domain_len()`.
/// - Returns [`AkitaError::InvalidInput`] if any coordinate exceeds
///   `plan.z_abs_cap()` (preventing any possibility of `i64` overflow).
pub fn project_and_l2_sq_i32(
    plan: &ProjectionPlan,
    seed: [u8; 32],
    z: &[i32],
) -> Result<(Vec<i64>, u128), AkitaError> {
    let projection = Projection::sample(*plan, seed);
    projection.project_and_l2_sq_i32(z)
}

impl Projection {
    /// Evaluate `(y_Pi, B_z)` on raw `i32` coordinates using [`Backend::best_available`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `z.len() > self.plan().domain_len()`,
    /// or [`AkitaError::InvalidInput`] if any `|z_a| > self.plan().z_abs_cap()`.
    pub fn project_and_l2_sq_i32(&self, z: &[i32]) -> Result<(Vec<i64>, u128), AkitaError> {
        self.project_and_l2_sq_i32_with_backend(z, Backend::best_available())
    }

    /// Evaluate `(y_Pi, B_z)` using a specific kernel [`Backend`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `z.len() > self.plan().domain_len()`,
    /// or [`AkitaError::InvalidInput`] if any `|z_a| > self.plan().z_abs_cap()`,
    /// or [`AkitaError::InvalidInput`] if `backend` is not available on this CPU.
    pub fn project_and_l2_sq_i32_with_backend(
        &self,
        z: &[i32],
        backend: Backend,
    ) -> Result<(Vec<i64>, u128), AkitaError> {
        if !backend.is_available() {
            return Err(AkitaError::InvalidInput(format!(
                "projection kernel backend {backend:?} is not available on this target"
            )));
        }
        let plan = self.plan();
        let domain_len = plan.domain_len();
        if z.len() > domain_len {
            return Err(AkitaError::InvalidSize {
                expected: domain_len,
                actual: z.len(),
            });
        }

        // Layer 0: i32 -> i64 fused with B_z and max_abs check.
        let core0 = &self.cores()[0];
        let r0 = core0.radix;
        let rows0 = core0.groups * core0.c_out;
        let fibers = domain_len / r0;
        let active_fibers = z.len().div_ceil(r0);
        let coeffs0 = core0.expand_coeffs();

        let (mut current, sum_sq_z, max_abs) =
            run_layer0_i32(backend, &coeffs0, rows0, r0, fibers, active_fibers, z);

        drop(coeffs0);

        if u64::from(max_abs) > plan.z_abs_cap() {
            return Err(AkitaError::InvalidInput(format!(
                "projection input magnitude {max_abs} exceeds plan z_abs_cap {}",
                plan.z_abs_cap()
            )));
        }

        // Layers 1..L: i64 -> i64 dense ternary contractions.
        let mut remaining = fibers;
        for core in &self.cores()[1..] {
            let next = remaining / core.radix;
            let coeffs = core.expand_coeffs();
            let mut next_buf = vec![0i64; core.groups * core.c_out * next];
            run_dense_layer_i64(
                backend,
                core.groups,
                core.c_in,
                core.c_out,
                core.radix,
                remaining,
                &coeffs,
                &current,
                &mut next_buf,
            );
            current = next_buf;
            remaining = next;
        }
        debug_assert_eq!(remaining, 1);
        debug_assert_eq!(current.len(), plan.num_outputs());
        Ok((current, sum_sq_z))
    }
}

/// Execute Layer 0 (`i32 -> i64`) over active fibers while fusing exact
/// `B_z = sum z_a^2` and `max_abs = max |z_a|`.
fn run_layer0_i32(
    backend: Backend,
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    fibers: usize,
    active_fibers: usize,
    z: &[i32],
) -> (Vec<i64>, u128, u32) {
    let mut out = vec![0i64; rows * fibers];
    if active_fibers == 0 {
        return (out, 0, 0);
    }

    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;

    #[cfg(feature = "parallel")]
    if split_rows(threads, rows, active_fibers) {
        use rayon::prelude::*;
        let row_tile = rows.div_ceil(threads * 2);
        let ((), (norm, max_abs)) = rayon::join(
            || {
                out.par_chunks_mut(row_tile * fibers)
                    .zip(coeffs_i8.par_chunks(row_tile * radix))
                    .for_each(|(out, coeffs)| {
                        kernels::first_layer_i32(
                            backend,
                            coeffs,
                            radix,
                            z,
                            0..active_fibers,
                            out,
                            fibers,
                        );
                    });
            },
            || kernels::l2_sq_and_max_abs_i32(backend, z),
        );
        return (out, norm, max_abs);
    }

    // Each tile holds at most 64 fibers x 512 rows x 8 bytes = 256 KiB.
    // Collection retains all active tiles until the scatter below, so the
    // total payload is rows * active_fibers i64s in addition to out.
    let chunk_fibers = active_fibers.div_ceil(threads).clamp(4, 64);
    let num_chunks = active_fibers.div_ceil(chunk_fibers);
    let process_chunk = |c: usize| {
        let start = c * chunk_fibers;
        let end = (start + chunk_fibers).min(active_fibers);
        let len = end - start;
        let mut local = vec![0; rows * len];
        kernels::first_layer_i32(backend, coeffs_i8, radix, z, start..end, &mut local, len);
        let (norm, max_abs) =
            kernels::l2_sq_and_max_abs_i32(backend, &z[start * radix..(end * radix).min(z.len())]);
        (start, len, local, norm, max_abs)
    };

    #[cfg(feature = "parallel")]
    let chunk_results: Vec<_> = {
        use rayon::prelude::*;
        if num_chunks > 1 && threads > 1 {
            (0..num_chunks).into_par_iter().map(process_chunk).collect()
        } else {
            (0..num_chunks).map(process_chunk).collect()
        }
    };
    #[cfg(not(feature = "parallel"))]
    let chunk_results: Vec<_> = (0..num_chunks).map(process_chunk).collect();

    let mut sum_sq_z_total = 0u128;
    let mut max_abs_total = 0u32;
    for (f_start, len, local, sum_sq_z_chunk, max_abs_chunk) in chunk_results {
        sum_sq_z_total += sum_sq_z_chunk;
        if max_abs_chunk > max_abs_total {
            max_abs_total = max_abs_chunk;
        }
        for row in 0..rows {
            out[row * fibers + f_start..][..len].copy_from_slice(&local[row * len..][..len]);
        }
    }

    (out, sum_sq_z_total, max_abs_total)
}

/// Whether layer 0 splits coefficient rows across threads: too few active
/// fibers to give each thread four, and enough rows to give each thread four.
#[cfg(feature = "parallel")]
fn split_rows(threads: usize, rows: usize, active_fibers: usize) -> bool {
    threads > 1 && active_fibers < threads * 4 && rows >= threads * 4
}

/// Execute a dense `i64 -> i64` ternary layer across all groups.
#[allow(clippy::too_many_arguments)]
fn run_dense_layer_i64(
    backend: Backend,
    groups: usize,
    c_in: usize,
    c_out: usize,
    radix: usize,
    remaining: usize,
    coeffs_i8: &[i8],
    input: &[i64],
    out: &mut [i64],
) {
    let k = c_in * radix;
    let next = remaining / radix;
    let coeff_group_stride = c_out * k;
    let in_group_stride = c_in * remaining;
    let out_group_stride = c_out * next;

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let threads = rayon::current_num_threads();
        if threads > 1 {
            let row_tile = c_out.div_ceil(threads.div_ceil(groups) * 2).max(1);
            out.par_chunks_exact_mut(out_group_stride)
                .enumerate()
                .for_each(|(group, out_group)| {
                    let input = &input[group * in_group_stride..][..in_group_stride];
                    let coeffs = &coeffs_i8[group * coeff_group_stride..][..coeff_group_stride];
                    let eval_rows = |(out, coeffs): (&mut [i64], &[i8])| {
                        kernels::dense_layer_i64_group(
                            backend, c_in, radix, remaining, coeffs, input, out,
                        );
                    };
                    if groups < threads {
                        out_group
                            .par_chunks_mut(row_tile * next)
                            .zip(coeffs.par_chunks(row_tile * k))
                            .for_each(eval_rows);
                    } else {
                        eval_rows((out_group, coeffs));
                    }
                });
            return;
        }
    }

    for g in 0..groups {
        kernels::dense_layer_i64_group(
            backend,
            c_in,
            radix,
            remaining,
            &coeffs_i8[g * coeff_group_stride..][..coeff_group_stride],
            &input[g * in_group_stride..][..in_group_stride],
            &mut out[g * out_group_stride..][..out_group_stride],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BACKENDS: [Backend; 4] = [
        Backend::Portable,
        Backend::Neon,
        Backend::Avx2,
        Backend::Avx512,
    ];

    /// Exact layer-by-layer reference using decoded coefficients and `i128` sums.
    fn reference_i128(projection: &Projection, z: &[i32]) -> (Vec<i128>, u128) {
        let mut cur: Vec<i128> = {
            let core0 = &projection.cores()[0];
            let fibers = projection.plan().domain_len() / core0.radix;
            let mut layer0 = vec![0i128; core0.groups * core0.c_out * fibers];
            for g in 0..core0.groups {
                for o in 0..core0.c_out {
                    for rem in 0..fibers {
                        let mut acc = 0i128;
                        let base = rem * core0.radix;
                        for a in 0..core0.radix {
                            let idx = base + a;
                            if idx < z.len() {
                                acc += i128::from(core0.at(g, o, 0, a)) * i128::from(z[idx]);
                            }
                        }
                        layer0[(g * core0.c_out + o) * fibers + rem] = acc;
                    }
                }
            }
            layer0
        };
        let mut remaining = projection.plan().domain_len() / projection.cores()[0].radix;
        for core in &projection.cores()[1..] {
            let next = remaining / core.radix;
            let mut next_layer = vec![0i128; core.groups * core.c_out * next];
            for g in 0..core.groups {
                for o in 0..core.c_out {
                    for rem in 0..next {
                        let mut acc = 0i128;
                        for i in 0..core.c_in {
                            for a in 0..core.radix {
                                acc += i128::from(core.at(g, o, i, a))
                                    * cur[(g * core.c_in + i) * remaining + rem * core.radix + a];
                            }
                        }
                        next_layer[(g * core.c_out + o) * next + rem] = acc;
                    }
                }
            }
            cur = next_layer;
            remaining = next;
        }
        let sum_sq_z: u128 = z
            .iter()
            .map(|&v| {
                let a = u128::from(v.unsigned_abs());
                a * a
            })
            .sum();
        (cur, sum_sq_z)
    }

    fn deterministic_z(len: usize, cap: i32, seed: u64) -> Vec<i32> {
        let mut state = seed | 1;
        let span = (2i64 * i64::from(cap) + 1) as u64;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (state % span) as i64 - i64::from(cap);
                v as i32
            })
            .collect()
    }

    /// `(nu_z, z.len(), cap)`: two- and three-layer plans with exact, partial,
    /// short and empty inputs.
    const CASES: [(u32, usize, i32); 9] = [
        (10, 1024, 50_000),
        (10, 777, 50_000),
        (10, 0, 50_000),
        (12, 3001, 500_000),
        (12, 5, 500_000),
        // Magnitudes near 70 million.
        (14, 16_384, 70_000_000),
        (14, 11_111, 70_000_000),
        (14, 100, 70_000_000),
        (15, 25_003, 70_000_000),
    ];

    /// Check every backend against the `i128` reference on one case. Return
    /// the layer-0 `(rows, active fibers)` of each plan.
    fn check_backends(case_idx: usize, nu_z: u32, len: usize, cap: i32) -> Vec<(usize, usize)> {
        let mut shapes = Vec::new();
        for (modulus, h_z) in [
            (crate::Q128_MODULUS, 1u128 << 67),
            (crate::Q64_MODULUS, 300_000),
        ] {
            let plan =
                ProjectionPlan::select_for_modulus(modulus, nu_z, h_z, cap as u64, 40).unwrap();
            let seed = [(case_idx as u8).wrapping_mul(37).wrapping_add(11); 32];
            let proj = Projection::sample(plan, seed);
            let z = deterministic_z(len, cap, 0xDEAD_BEEF ^ (case_idx as u64));
            let core0 = &proj.cores()[0];
            shapes.push((core0.groups * core0.c_out, len.div_ceil(core0.radix)));

            let (ref_y, ref_bz) = reference_i128(&proj, &z);
            let ref_y_i64: Vec<i64> = ref_y.iter().map(|&v| i64::try_from(v).unwrap()).collect();

            let (port_y, port_bz) = proj
                .project_and_l2_sq_i32_with_backend(&z, Backend::Portable)
                .unwrap();
            assert_eq!(port_y, ref_y_i64, "portable y mismatch at case {case_idx}");
            assert_eq!(port_bz, ref_bz, "portable B_z mismatch at case {case_idx}");

            for backend in BACKENDS {
                if !backend.is_available() {
                    assert!(matches!(
                        proj.project_and_l2_sq_i32_with_backend(&z, backend),
                        Err(AkitaError::InvalidInput(_))
                    ));
                    continue;
                }
                let (y, bz) = proj
                    .project_and_l2_sq_i32_with_backend(&z, backend)
                    .unwrap();
                assert_eq!(y, port_y, "{backend:?} y mismatch at case {case_idx}");
                assert_eq!(bz, port_bz, "{backend:?} B_z mismatch at case {case_idx}");
            }

            // Also verify free function matches.
            let (free_y, free_bz) = project_and_l2_sq_i32(&plan, seed, &z).unwrap();
            assert_eq!(free_y, ref_y_i64);
            assert_eq!(free_bz, ref_bz);
        }
        shapes
    }

    #[test]
    fn portable_simd_and_i128_reference_match_bit_for_bit() {
        // Architecture jobs must fail if their intended kernel would be skipped.
        if let Ok(required) = std::env::var("AKITA_REQUIRE_PROJECTION_BACKEND") {
            assert!(
                BACKENDS
                    .iter()
                    .any(|b| b.is_available() && format!("{b:?}") == required),
                "required projection backend {required} unavailable"
            );
        }
        for (case_idx, &(nu_z, len, cap)) in CASES.iter().enumerate() {
            check_backends(case_idx, nu_z, len, cap);
        }
    }

    /// Fix the Rayon thread count so that both layer-0 schedules (split rows
    /// and fiber chunks) and the dense row tiles run on any machine.
    #[cfg(feature = "parallel")]
    #[test]
    fn backends_match_with_fixed_thread_counts() {
        for threads in [2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let shapes: Vec<_> = pool.install(|| {
                CASES
                    .iter()
                    .enumerate()
                    .flat_map(|(case_idx, &(nu_z, len, cap))| {
                        check_backends(case_idx, nu_z, len, cap)
                    })
                    .collect()
            });
            assert!(
                shapes
                    .iter()
                    .any(|&(rows, active)| active > 0 && split_rows(threads, rows, active)),
                "no case splits rows with {threads} threads: {shapes:?}"
            );
            assert!(
                shapes
                    .iter()
                    .any(|&(rows, active)| active > 4 && !split_rows(threads, rows, active)),
                "no case chunks fibers with {threads} threads: {shapes:?}"
            );
        }
    }

    #[test]
    fn l2_sq_and_max_abs_handles_i32_min_cleanly() {
        // Exercise full SIMD vectors as well as the scalar tail.
        let mut z = [i32::MIN; 19];
        z[..9].copy_from_slice(&[i32::MIN, i32::MAX, 0, -1, 1, i32::MIN, 42, -999, i32::MIN]);
        let expected = kernels::l2_sq_and_max_abs_i32(Backend::Portable, &z);
        assert_eq!(expected.1, 1u32 << 31);
        for backend in BACKENDS.into_iter().filter(|b| b.is_available()) {
            assert_eq!(
                kernels::l2_sq_and_max_abs_i32(backend, &z),
                expected,
                "{backend:?} norm mismatch",
            );
        }
    }

    #[test]
    fn forward_rejects_oversized_input_and_cap_violation() {
        let plan = ProjectionPlan::select(10, 1u128 << 50, 1000, 40).unwrap();
        let seed = [0x5A; 32];
        // Length > 2^10
        let too_long = vec![0i32; 1025];
        assert!(matches!(
            project_and_l2_sq_i32(&plan, seed, &too_long),
            Err(AkitaError::InvalidSize {
                expected: 1024,
                actual: 1025
            })
        ));
        // Coordinate magnitude > z_abs_cap
        let mut too_big = vec![0i32; 1024];
        too_big[513] = -1001;
        assert!(matches!(
            project_and_l2_sq_i32(&plan, seed, &too_big),
            Err(AkitaError::InvalidInput(_))
        ));
    }

    #[test]
    fn forward_matches_dense_columns_directly() {
        for modulus in [crate::Q128_MODULUS, crate::Q64_MODULUS] {
            let plan =
                ProjectionPlan::select_for_modulus(modulus, 10, 1u128 << 50, 1000, 40).unwrap();
            let proj = Projection::sample(plan, [0x33; 32]);
            let z = deterministic_z(700, 1000, 99);
            let mut expected = vec![0i128; plan.num_outputs()];
            for (idx, &zi) in z.iter().enumerate() {
                for (acc, c) in expected.iter_mut().zip(proj.column_i128(idx)) {
                    *acc += c * i128::from(zi);
                }
            }
            let expected: Vec<_> = expected
                .into_iter()
                .map(|v| i64::try_from(v).unwrap())
                .collect();
            assert_eq!(proj.project_and_l2_sq_i32(&z).unwrap().0, expected);
            for backend in BACKENDS.into_iter().filter(|b| b.is_available()) {
                let (actual, _) = proj
                    .project_and_l2_sq_i32_with_backend(&z, backend)
                    .unwrap();
                assert_eq!(actual, expected, "{backend:?} modulus {modulus}");
            }
        }
    }

    #[test]
    #[ignore = "manual M4 Max release benchmark; run with --release -- --ignored --nocapture"]
    fn bench_m4_max_nu22_and_nu24() {
        use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};
        use std::time::Instant;

        for (nu_z, active_len, h_z, z_cap) in [
            (22u32, 2_880_000usize, 1u128 << 67, 73_000_000u64),
            (22u32, 1usize << 22, 1u128 << 67, 73_000_000u64),
            (24u32, 13_490_000usize, 1u128 << 70, 113_000_000u64),
            (24u32, 1usize << 24, 1u128 << 70, 113_000_000u64),
        ] {
            let plan = ProjectionPlan::select(nu_z, h_z, z_cap, 40).unwrap();
            let seed = [0x42; 32];
            let z = deterministic_z(active_len, 10_000_000, 0xCAFE_BABE);

            // Warmup + measure end-to-end (including ChaCha12 sampling).
            let _ = project_and_l2_sq_i32(&plan, seed, &z).unwrap();
            let iters = 5;
            let t0 = Instant::now();
            let mut sink_bz = 0u128;
            for _ in 0..iters {
                let (y, bz) = project_and_l2_sq_i32(&plan, seed, &z).unwrap();
                sink_bz ^= bz ^ (y[0] as u128);
            }
            let fwd_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

            // Measure verifier eval_transpose_at_point (1T, including ChaCha12 sampling).
            let lambda: Vec<F> = (0..plan.num_outputs())
                .map(|i| F::from_u64(3 + 17 * (i as u64)))
                .collect();
            let r: Vec<F> = (0..nu_z)
                .map(|i| F::from_u64(101 + 29 * (i as u64)))
                .collect();
            let _ = crate::eval_transpose_at_point(&plan, seed, &lambda, &r).unwrap();
            let v_iters = 50;
            let tv0 = Instant::now();
            let mut v_acc = F::zero();
            for _ in 0..v_iters {
                v_acc += crate::eval_transpose_at_point(&plan, seed, &lambda, &r).unwrap();
            }
            let vfy_ms = tv0.elapsed().as_secs_f64() * 1e3 / (v_iters as f64);

            // Also measure eval_transpose_at_point with pre-sampled cores.
            let proj = Projection::sample(plan, seed);
            let tv1 = Instant::now();
            for _ in 0..v_iters {
                v_acc += proj.eval_transpose_at_point(&lambda, &r).unwrap();
            }
            let vfy_nosample_ms = tv1.elapsed().as_secs_f64() * 1e3 / (v_iters as f64);

            std::println!(
                "nu_z={nu_z:2} active={active_len:10} | fwd={fwd_ms:7.2} ms | vfy_total={vfy_ms:6.3} ms (eval_only={vfy_nosample_ms:6.3} ms) | sink={sink_bz:#x} v={v_acc:?}"
            );
        }
    }
}
