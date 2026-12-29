//! Prover forward pass `y = Pi w`.
//!
//! Layer 0 reads its input through [`ProjectionInput`], whole fibers at a
//! time, and skips the fibers outside the input's support; every layer
//! evaluates only the positions that its input reaches. The input folds every
//! cell it reads into its own summary; the raw `i32` entry point
//! [`project_and_l2_sq_i32`] summarizes `B_z = sum_a z_a^2: u128`. The pass
//! checks `|w_a| <= plan.z_abs_cap()` after layer 0, before any upper layer.
//!
//! When `z_abs_cap` keeps the layer-0 sums, and for three layers the
//! middle-layer sums, within `i32`, those layers run on `i32` lanes through
//! lookup tables of signed sums, and the top layer sums their outputs exactly
//! in `i64`. Otherwise layer 0 runs on the `i32 -> i64` backend kernels and
//! the upper layers execute exact `i64 -> i64` dense ternary contractions,
//! provably overflow-free under [`ProjectionPlan::select`].
//!
//! On lanes, the pass holds one `i32` per layer-0 fiber and row slot
//! (`4 * ceil(c_0 / 4)` slots per group: at most 22 MiB, for the 32,768
//! fibers of a plan over `2^30`), and each worker sixteen fibers of cells,
//! one table batch (32 KiB) and the sums of sixteen fibers (11 KiB). When
//! only layer 0 fits on lanes, the pass also holds its rows widened to `i64`
//! (`groups * c_0` per fiber, 43 MiB over `2^30`) beside the lane rows, 65 MiB
//! at peak.
//!
//! Otherwise, with the [certified radix bounds](crate::transpose), layer zero
//! holds at most 16 MiB of expanded coefficients and reads at most four
//! fibers, 512 KiB, per worker, or all active fibers at once when there are
//! fewer than four per worker. Both the output and the collected tiles hold
//! at most `4 * 56 * 32768` i64s (56 MiB each). The dense layers release
//! those tiles and coefficients before expanding up to `512 * 512 * 2048`
//! bytes (512 MiB) of coefficients. Each active dense worker packs at most
//! four fibers of `512 * 2048` i64s (32 MiB). These are conservative payload
//! bounds of the four-group layout across all profiles, excluding the sampled
//! cores, the input and allocator overhead.
//!
//! The other layouts hold more fibers. The four-layer layout reaches 2^19 of
//! them over `2^34`: on lanes, 352 MiB of lane rows and 688 MiB of widened
//! rows, about 1.04 GiB at peak; otherwise 688 MiB each for layer zero's
//! output and its collected tiles. The twelve-group layout reaches 2^17
//! over `2^30`, on `(8192, 32, 16, 16, 16)`: 96 MiB of lane rows and
//! 180 MiB of widened rows, 276 MiB at peak; otherwise 180 MiB each for the
//! output and the tiles. Their upper layers stay within the dense bounds
//! above.

use akita_error::{checked, AkitaError};
use std::ops::Range;

use crate::core::Projection;
use crate::kernels::{self, Backend};
use crate::plan::ProjectionPlan;

mod lanes;

/// The cells of a forward-pass input, read in runs of whole layer-0 fibers.
///
/// Every cell outside [`Self::support`] is zero, and the pass never reads a
/// fiber that lies wholly outside it. Each cell of the other fibers is read
/// exactly once, so a reader can fold the cells it reads into a summary.
pub trait ProjectionInput: Sync {
    /// What a reader gathers from the cells it reads.
    type Summary: Send;

    /// The range of cells that may be nonzero.
    fn support(&self) -> Range<usize>;

    /// The summary of no cells.
    fn empty_summary(&self) -> Self::Summary;

    /// Write cells `start..start + out.len()` into `out`, zero outside the
    /// support, fold them into `summary`, and return the largest magnitude
    /// among them.
    ///
    /// # Errors
    ///
    /// Returns the error of a source that cannot produce the cells.
    fn read(
        &self,
        start: usize,
        out: &mut [i32],
        summary: &mut Self::Summary,
    ) -> Result<u32, AkitaError>;

    /// Fold `other`, the summary of cells disjoint from those of `summary`,
    /// into `summary`.
    fn merge(&self, summary: &mut Self::Summary, other: Self::Summary);
}

/// Raw `i32` coordinates, summarized by their exact squared norm.
struct RawCells<'a> {
    cells: &'a [i32],
    backend: Backend,
}

impl ProjectionInput for RawCells<'_> {
    type Summary = u128;

    fn support(&self) -> Range<usize> {
        0..self.cells.len()
    }

    fn empty_summary(&self) -> u128 {
        0
    }

    fn read(&self, start: usize, out: &mut [i32], summary: &mut u128) -> Result<u32, AkitaError> {
        let live = self
            .cells
            .get(start..)
            .map_or(&[][..], |rest| &rest[..rest.len().min(out.len())]);
        out[..live.len()].copy_from_slice(live);
        out[live.len()..].fill(0);
        let (sum_sq, max_abs) = kernels::l2_sq_and_max_abs_i32(self.backend, live);
        *summary += sum_sq;
        Ok(max_abs)
    }

    fn merge(&self, summary: &mut u128, other: u128) {
        *summary += other;
    }
}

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

    /// Evaluate `(y_Pi, B_z)` using a specific kernel [`Backend`]. Layers
    /// that run on `i32` lanes select their AVX2 build by CPU instead.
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
        self.project_with_backend(&RawCells { cells: z, backend }, backend)
    }

    /// Evaluate `y_Pi = Pi w` on the cells of `input`, with the summary the
    /// input gathered from them, using [`Backend::best_available`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if the input's support ends past
    /// `self.plan().domain_len()`, or [`AkitaError::InvalidInput`] if any
    /// `|w_a| > self.plan().z_abs_cap()`.
    pub fn project_input<I: ProjectionInput>(
        &self,
        input: &I,
    ) -> Result<(Vec<i64>, I::Summary), AkitaError> {
        self.project_with_backend(input, Backend::best_available())
    }

    fn project_with_backend<I: ProjectionInput>(
        &self,
        input: &I,
        backend: Backend,
    ) -> Result<(Vec<i64>, I::Summary), AkitaError> {
        if !backend.is_available() {
            return Err(AkitaError::InvalidInput(format!(
                "projection kernel backend {backend:?} is not available on this target"
            )));
        }
        let plan = self.plan();
        let domain_len = plan.domain_len();
        let support = input.support();
        if support.end > domain_len {
            return Err(AkitaError::InvalidSize {
                expected: domain_len,
                actual: support.end,
            });
        }

        if support.is_empty() {
            return Ok((vec![0; plan.num_outputs()], input.empty_summary()));
        }

        // Each layer holds only the window of positions its input reaches,
        // widened to the next layer's radix; the positions outside are zero.
        let cores = self.cores();
        let next_radix = |layer: usize| cores.get(layer + 1).map_or(1, |core| core.radix);
        let lane_layers = lanes::lane_layers(self);
        let (mut current, mut window, summary, done) = if lane_layers > 0 {
            lanes::project(self, input, lane_layers)?
        } else {
            let core0 = &cores[0];
            let r0 = core0.radix;
            let rows0 = core0.groups * core0.c_out;
            let coeffs0 = core0.expand_coeffs();
            let (meeting, r1) = (support.start / r0..support.end.div_ceil(r0), next_radix(0));
            let window = meeting.start / r1 * r1
                ..checked::align_up(meeting.end, r1)
                    .ok_or_else(|| AkitaError::Internal("a projection window overflows".into()))?;
            let (current, summary, max_abs) =
                run_layer0(backend, &coeffs0, rows0, r0, window.clone(), input)?;
            if u64::from(max_abs) > plan.z_abs_cap() {
                return Err(AkitaError::InvalidInput(format!(
                    "projection input magnitude {max_abs} exceeds plan z_abs_cap {}",
                    plan.z_abs_cap()
                )));
            }
            (current, window, summary, 1)
        };

        // Layers 1..L: i64 -> i64 dense ternary contractions.
        for (layer, core) in cores.iter().enumerate().skip(done) {
            let reached = window.start / core.radix..window.end / core.radix;
            let next = next_radix(layer);
            let next_window = reached.start / next * next
                ..checked::align_up(reached.end, next)
                    .ok_or_else(|| AkitaError::Internal("a projection window overflows".into()))?;
            let coeffs = core.expand_coeffs();
            let rows = core.groups * core.c_out;
            let mut next_buf = vec![0i64; rows * reached.len()];
            run_dense_layer_i64(
                backend,
                core.groups,
                core.c_in,
                core.c_out,
                core.radix,
                window.len(),
                &coeffs,
                &current,
                &mut next_buf,
            );
            current = if next_window == reached {
                next_buf
            } else {
                let mut widened = vec![0i64; rows * next_window.len()];
                for (dst, src) in widened
                    .chunks_exact_mut(next_window.len())
                    .zip(next_buf.chunks_exact(reached.len()))
                {
                    dst[reached.start - next_window.start..][..reached.len()].copy_from_slice(src);
                }
                widened
            };
            window = next_window;
        }
        debug_assert_eq!(window, 0..1);
        debug_assert_eq!(current.len(), plan.num_outputs());
        Ok((current, summary))
    }
}

/// Layer 0 on whole fibers `cells` into `out`, laid out `[row][stride]`, at
/// columns from `col_off`.
fn project_fibers(
    backend: Backend,
    coeffs: &[i8],
    radix: usize,
    cells: &[i32],
    out: &mut [i64],
    stride: usize,
    col_off: usize,
) {
    let rows = coeffs.len() / radix;
    let mut tiles = cells.chunks_exact(4 * radix);
    let mut col = col_off;
    for tile in &mut tiles {
        let fibers4 = core::array::from_fn(|i| &tile[i * radix..][..radix]);
        kernels::first_layer_i32_tile4(backend, coeffs, rows, radix, fibers4, out, stride, col);
        col += 4;
    }
    for fiber in tiles.remainder().chunks_exact(radix) {
        kernels::first_layer_i32_single(backend, coeffs, rows, radix, fiber, out, stride, col);
        col += 1;
    }
}

/// Layer 0 of a forward pass: its output, the input's summary and `max |w_a|`.
type Layer0<S> = (Vec<i64>, S, u32);

/// Execute Layer 0 (`i32 -> i64`) over the fibers that meet the input's
/// support, into the fibers of `window`.
fn run_layer0<I: ProjectionInput>(
    backend: Backend,
    coeffs_i8: &[i8],
    rows: usize,
    radix: usize,
    window: Range<usize>,
    input: &I,
) -> Result<Layer0<I::Summary>, AkitaError> {
    let width = window.len();
    let mut out = vec![0i64; rows * width];
    let support = input.support();
    if support.is_empty() {
        return Ok((out, input.empty_summary(), 0));
    }
    let first = support.start / radix;
    let active_fibers = support.end.div_ceil(radix) - first;

    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;

    // Few fibers: read them once and split the rows across workers.
    #[cfg(feature = "parallel")]
    if threads > 1 && active_fibers < threads * 4 && rows >= threads * 4 {
        use rayon::prelude::*;
        let mut cells = vec![0i32; active_fibers * radix];
        let mut summary = input.empty_summary();
        let max_abs = input.read(first * radix, &mut cells, &mut summary)?;
        let row_tile = rows.div_ceil(threads * 2);
        let col = first - window.start;
        out.par_chunks_mut(row_tile * width)
            .zip(coeffs_i8.par_chunks(row_tile * radix))
            .for_each(|(out, coeffs)| {
                project_fibers(backend, coeffs, radix, &cells, out, width, col);
            });
        return Ok((out, summary, max_abs));
    }

    // Each tile holds at most 64 fibers x 512 rows x 8 bytes = 256 KiB.
    // Collection retains all active tiles until the scatter below, so the
    // total payload is rows * active_fibers i64s in addition to out.
    let chunk_fibers = active_fibers.div_ceil(threads).clamp(4, 64);
    let num_chunks = active_fibers.div_ceil(chunk_fibers);
    let process_chunk = |c: usize| {
        let start = first + c * chunk_fibers;
        let end = (start + chunk_fibers).min(first + active_fibers);
        let len = end - start;
        let mut local = vec![0; rows * len];
        let mut cells = vec![0i32; 4 * radix];
        let mut summary = input.empty_summary();
        let mut max_abs = 0u32;
        for run in (start..end).step_by(4) {
            let cells = &mut cells[..(end - run).min(4) * radix];
            max_abs = max_abs.max(input.read(run * radix, cells, &mut summary)?);
            project_fibers(
                backend,
                coeffs_i8,
                radix,
                cells,
                &mut local,
                len,
                run - start,
            );
        }
        Ok::<_, AkitaError>((start, len, local, summary, max_abs))
    };

    #[cfg(feature = "parallel")]
    let chunk_results: Vec<_> = {
        use rayon::prelude::*;
        if num_chunks > 1 && threads > 1 {
            (0..num_chunks)
                .into_par_iter()
                .map(process_chunk)
                .collect::<Result<_, _>>()?
        } else {
            (0..num_chunks)
                .map(process_chunk)
                .collect::<Result<_, _>>()?
        }
    };
    #[cfg(not(feature = "parallel"))]
    let chunk_results: Vec<_> = (0..num_chunks)
        .map(process_chunk)
        .collect::<Result<_, _>>()?;

    let mut summary = input.empty_summary();
    let mut max_abs_total = 0u32;
    for (f_start, len, local, chunk_summary, max_abs_chunk) in chunk_results {
        input.merge(&mut summary, chunk_summary);
        max_abs_total = max_abs_total.max(max_abs_chunk);
        for row in 0..rows {
            out[row * width + f_start - window.start..][..len]
                .copy_from_slice(&local[row * len..][..len]);
        }
    }

    Ok((out, summary, max_abs_total))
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
                            backend,
                            c_in,
                            out.len() / next,
                            radix,
                            remaining,
                            coeffs,
                            input,
                            out,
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
            c_out,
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

    /// A coordinate cap whose layer-zero sums leave `i32` at every layer-zero
    /// radix of at least two, so no layer runs in lanes.
    const ABOVE_LANES: i32 = 1 << 30;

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

    #[test]
    fn portable_simd_and_i128_reference_match_bit_for_bit() {
        let cases = [
            // 2-layer exact, partial, and empty inputs
            (10u32, 1024usize, 50_000i32),
            (10, 777, 50_000),
            (10, 0, 50_000),
            (12, 3001, 500_000),
            // 2-layer inputs above the lane bound, which reach the backend
            // kernels.
            (10, 1024, ABOVE_LANES),
            (12, 3001, ABOVE_LANES),
            // Three-layer exact and partial inputs with magnitudes near 70 million.
            (14, 16_384, 70_000_000),
            (14, 11_111, 70_000_000),
            (15, 25_003, 70_000_000),
        ];

        // Architecture jobs must fail if their intended kernel would be skipped.
        if let Ok(required) = std::env::var("AKITA_REQUIRE_PROJECTION_BACKEND") {
            assert!(
                BACKENDS
                    .iter()
                    .any(|b| b.is_available() && format!("{b:?}") == required),
                "required projection backend {required} unavailable"
            );
        }
        for (case_idx, &(nu_z, len, cap)) in cases.iter().enumerate() {
            for (modulus, h_z) in [
                (crate::Q128_MODULUS, 1u128 << 67),
                (crate::Q64_MODULUS, 300_000),
            ] {
                let plan =
                    ProjectionPlan::select_for_modulus(modulus, nu_z, h_z, cap as u64, 40).unwrap();
                let seed = [(case_idx as u8).wrapping_mul(37).wrapping_add(11); 32];
                let proj = Projection::sample(plan, seed);
                if cap == ABOVE_LANES {
                    assert_eq!(lanes::lane_layers(&proj), 0, "case {case_idx}");
                }
                let z = deterministic_z(len, cap, 0xDEAD_BEEF ^ (case_idx as u64));

                let (ref_y, ref_bz) = reference_i128(&proj, &z);
                let ref_y_i64: Vec<i64> =
                    ref_y.iter().map(|&v| i64::try_from(v).unwrap()).collect();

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
        }
    }

    #[test]
    fn l2_sq_and_max_abs_handles_i32_min_cleanly() {
        // Exercise a full AVX-512 vector as well as the scalar tail.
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

    /// Cells of `z` inside `support`, summarized by the runs read.
    struct Window<'a> {
        z: &'a [i32],
        support: Range<usize>,
    }

    impl ProjectionInput for Window<'_> {
        type Summary = Vec<Range<usize>>;

        fn support(&self) -> Range<usize> {
            self.support.clone()
        }

        fn empty_summary(&self) -> Self::Summary {
            Vec::new()
        }

        fn read(
            &self,
            start: usize,
            out: &mut [i32],
            runs: &mut Self::Summary,
        ) -> Result<u32, AkitaError> {
            runs.push(start..start + out.len());
            for (i, cell) in out.iter_mut().enumerate() {
                *cell = if self.support.contains(&(start + i)) {
                    self.z[start + i]
                } else {
                    0
                };
            }
            Ok(out.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0))
        }

        fn merge(&self, runs: &mut Self::Summary, other: Self::Summary) {
            runs.extend(other);
        }
    }

    #[test]
    fn project_input_reads_each_meeting_fiber_once() {
        for nu_z in [12, 14] {
            let plan = ProjectionPlan::select(nu_z, 1u128 << 60, 1000, 40).unwrap();
            check_supports(&plan);
        }
    }

    /// Supports inside one fiber, across a few, past the first upper-layer
    /// block and over most of the domain.
    fn check_supports(plan: &ProjectionPlan) {
        let proj = Projection::sample(*plan, [0x17; 32]);
        let radix = proj.cores()[0].radix;
        let fibers = plan.domain_len() / radix;
        let z = deterministic_z(plan.domain_len(), 1000, 7);
        for support in [
            0..0,
            radix / 2..radix / 2 + 3,
            3 * radix + 1..9 * radix - 1,
            fibers / 3 * radix + 3..fibers * 2 / 3 * radix,
            radix..plan.domain_len() - 5 * radix / 2,
        ] {
            let mut masked = vec![0i32; plan.domain_len()];
            masked[support.clone()].copy_from_slice(&z[support.clone()]);
            let (expected, _) = reference_i128(&proj, &masked);
            let window = Window {
                z: &z,
                support: support.clone(),
            };
            let (y, mut runs) = proj.project_input(&window).unwrap();
            let y: Vec<i128> = y.into_iter().map(i128::from).collect();
            assert_eq!(y, expected, "support {support:?}");
            runs.sort_by_key(|run| run.start);
            let meeting = support.start / radix..support.end.div_ceil(radix);
            let read = runs.first().map_or(0..0, |run| run.start..run.start);
            let read = runs.iter().fold(read, |read, run| {
                assert_eq!(run.start, read.end, "support {support:?}");
                read.start..run.end
            });
            if support.is_empty() {
                assert!(runs.is_empty());
            } else {
                assert_eq!(read, meeting.start * radix..meeting.end * radix);
            }
        }
    }

    /// The twelve-group plans at `ν = 13` on `(256, 32)` and at `ν = 16` on
    /// `(256, 16, 16)` take one and two lane layers, and match the dense
    /// columns across several fibers and middle-layer positions.
    #[test]
    fn twelve_group_lane_layers_match_dense_columns() {
        for (nu_z, radices, lane_layers) in [(13, &[256, 32][..], 1), (16, &[256, 16, 16], 2)] {
            let plan = ProjectionPlan::select_with_layout(
                crate::ProjectionLayout::TwelveGroup,
                crate::Q128_MODULUS,
                nu_z,
                1 << 40,
                1000,
                40,
            )
            .unwrap();
            assert_eq!(plan.radices(), radices);
            let proj = Projection::sample(plan, [0x5c; 32]);
            assert_eq!(lanes::lane_layers(&proj), lane_layers, "nu_z {nu_z}");
            let z = deterministic_z(5000, 1000, u64::from(nu_z));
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
        }
    }

    #[test]
    fn forward_matches_dense_columns_directly() {
        for (modulus, cap) in [
            (crate::Q128_MODULUS, 1000),
            (crate::Q64_MODULUS, 1000),
            (crate::Q128_MODULUS, ABOVE_LANES),
            (crate::Q64_MODULUS, ABOVE_LANES),
        ] {
            let plan = ProjectionPlan::select_for_modulus(modulus, 10, 1u128 << 50, cap as u64, 40)
                .unwrap();
            let proj = Projection::sample(plan, [0x33; 32]);
            if cap == ABOVE_LANES {
                assert_eq!(lanes::lane_layers(&proj), 0, "modulus {modulus}");
            }
            let z = deterministic_z(700, cap, 99);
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
                assert_eq!(actual, expected, "{backend:?} modulus {modulus} cap {cap}");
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
