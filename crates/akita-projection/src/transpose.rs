//! Streaming transpose evaluator `(Pi^T lambda)[slab]` and sub-ms verifier
//! tensor evaluator `(Pi^T lambda)(r)`.
//!
//! ## Multilinear Bit-Order Convention (Akita Little-Endian)
//!
//! Consistent with `akita_algebra::EqPolynomial` and `akita_algebra::poly::multilinear_eval`,
//! all multilinear evaluation points `r = [r_0, r_1, ..., r_{nu_z - 1}]` use
//! **little-endian** bit order:
//!
//! - `r[0]` binds bit `0` (least-significant bit) of the domain index `idx`,
//! - `r[nu_z - 1]` binds bit `nu_z - 1` (most-significant bit) of `idx`.
//!
//! Because [`Projection`] decomposes `idx = a_0 + r_0 * (a_1 + r_1 * a_2)`
//! (for 3 layers; `idx = a_0 + r_0 * a_1` for 2 layers) with power-of-two
//! radices `r_l = 2^{b_l}`, the point splits contiguously in little-endian order:
//!
//! - Layer `0` (`a_0`): `&r[0 .. b_0]`
//! - Layer `1` (`a_1`): `&r[b_0 .. b_0 + b_1]`
//! - Layer `2` (`a_2`, 3-layer): `&r[b_0 + b_1 .. nu_z]`
//!
//! Hence `eq_LE(r, idx) = prod_{l=0}^{L-1} eq_LE(r_l, a_l)`, allowing the
//! verifier to contract `lambda` backwards through the `L` small ternary cores
//! without materializing any `O(2^nu_z)` vector.

use alloc::vec;
use alloc::vec::Vec;
use akita_error::AkitaError;
use jolt_field::Field;

use crate::core::{Projection, TernaryCore, SELECTOR_BASE3_INDEX};
use crate::plan::ProjectionPlan;

/// Build the little-endian equality table `eq[a] = prod_k (bit_k(a) ? r[k] : 1 - r[k])`
/// of length `1 << r.len()`.
pub(crate) fn eq_table_le<F: Field>(r: &[F]) -> Vec<F> {
    let n = 1usize << r.len();
    let mut table = vec![F::zero(); n];
    table[0] = F::one();
    for (k, &rk) in r.iter().enumerate() {
        let half = 1usize << k;
        for i in 0..half {
            let v = table[i];
            let hi = v * rk;
            table[i] = v - hi;
            table[i + half] = hi;
        }
    }
    table
}

/// Build direct 256-entry signed-sum lookup tables per `(group, output_block)`.
///
/// Each table takes 80 field additions/subtractions and zero field multiplications,
/// mapping every selector byte to `sum_{j=0}^{3} selector_coefficient(byte, j) * boundary[g, 4*block + j]`.
fn build_selector_luts<F: Field>(groups: usize, c_out: usize, boundary: &[F]) -> Vec<[F; 256]> {
    let blocks = c_out.div_ceil(4);
    debug_assert_eq!(boundary.len(), groups * c_out);
    let mut luts = Vec::with_capacity(groups * blocks);
    for g in 0..groups {
        for block in 0..blocks {
            let mut b = [F::zero(); 4];
            for (j, slot) in b.iter_mut().enumerate() {
                let o = 4 * block + j;
                if o < c_out {
                    *slot = boundary[g * c_out + o];
                }
            }
            // Incremental base-3 table over {-1, 0, +1}^4: 80 adds/subs, 0 muls.
            let mut lut81 = [F::zero(); 81];
            let mut stride = 1usize;
            for &bj in &b {
                for k in 0..stride {
                    let v = lut81[k];
                    lut81[stride + k] = v;
                    lut81[2 * stride + k] = v + bj;
                    lut81[k] = v - bj;
                }
                stride *= 3;
            }
            let lut256: [F; 256] =
                core::array::from_fn(|byte| lut81[usize::from(SELECTOR_BASE3_INDEX[byte])]);
            luts.push(lut256);
        }
    }
    luts
}

/// Contract `boundary` (laid out `[group][output]`) through `core` using 4-output
/// selector LUTs.
///
/// Returns `v[(g * c_in + i) * radix + a] = sum_o boundary[g, o] * core[g, o, i, a]`
/// when `sum_groups == false`, or summed across groups `v[i * radix + a]` when
/// `sum_groups == true`.
fn contract_core_selectors<F: Field>(
    core: &TernaryCore,
    boundary: &[F],
    sum_groups: bool,
) -> Vec<F> {
    let blocks = core.output_blocks();
    let luts = build_selector_luts(core.groups, core.c_out, boundary);
    let width = core.c_in * core.radix;
    let out_groups = if sum_groups { 1 } else { core.groups };
    let mut out = vec![F::zero(); out_groups * width];

    const TILE: usize = 256;
    for og in 0..out_groups {
        let gb_range = if sum_groups {
            0..core.groups * blocks
        } else {
            og * blocks..(og + 1) * blocks
        };
        for start in (0..width).step_by(TILE) {
            let len = TILE.min(width - start);
            let dst = &mut out[og * width + start..][..len];
            for gb in gb_range.clone() {
                let row = &core.bytes[gb * width + start..][..len];
                let lut = &luts[gb];
                for (acc, &byte) in dst.iter_mut().zip(row) {
                    *acc += lut[usize::from(byte)];
                }
            }
        }
    }
    out
}

/// Contract layer 0 (`c_in = 1`, `sum_groups = true`) and immediately evaluate
/// its inner product with split little-endian equality weights `eq_lo[lo] * eq_hi[hi]`
/// (`a_0 = lo + tile * hi`), without allocating a `radix`-length vector.
fn contract_layer0_dot_split<F: Field>(
    core0: &TernaryCore,
    boundary: &[F],
    eq_lo: &[F],
    eq_hi: &[F],
) -> F {
    debug_assert_eq!(core0.c_in, 1);
    debug_assert_eq!(eq_lo.len() * eq_hi.len(), core0.radix);
    let luts = build_selector_luts(core0.groups, core0.c_out, boundary);
    let tile = eq_lo.len();
    let mut acc = vec![F::zero(); tile];
    let mut total = F::zero();
    for (hi_idx, &w_hi) in eq_hi.iter().enumerate() {
        let start = hi_idx * tile;
        acc.fill(F::zero());
        for (gb, lut) in luts.iter().enumerate() {
            let row = &core0.bytes[gb * core0.radix + start..][..tile];
            for (slot, &byte) in acc.iter_mut().zip(row) {
                *slot += lut[usize::from(byte)];
            }
        }
        total += w_hi * F::dot_product(&acc, eq_lo);
    }
    total
}

/// Stateful streaming evaluator for `(Pi^T lambda)[slab_start..slab_start + len]`
/// with **O(1)** working memory (`~350 KiB`, zero `O(2^nu_z)` allocation).
///
/// Prover fused-sumcheck loops should construct one [`TransposeEvaluator`] and
/// stream consecutive slabs through [`Self::eval_slab`] to reuse the sampled
/// cores, collapsed upper-layer weights, and per-fiber LUTs.
pub struct TransposeEvaluator<F: Field> {
    projection: Projection,
    /// For 2-layer: `w_1` of shape `[g][c_0][r_1]`.
    /// For 3-layer: `w_2` of shape `[g][c_1][r_2]`.
    top_contracted: Vec<F>,
    /// For 3-layer: cached `a_2` index currently expanded into `cached_w1_slice`.
    cached_a2: Option<usize>,
    /// For 3-layer: `w_1[:, :, a_2]` of shape `[g][c_0][r_1]`.
    cached_w1_slice: Vec<F>,
    /// Cached `fiber = a_1 + r_1 * a_2` whose layer-0 LUTs are stored in `cached_l0_luts`.
    cached_fiber: Option<usize>,
    /// Cached 4-output selector LUTs for layer 0 at `cached_fiber`.
    cached_l0_luts: Vec<[F; 256]>,
}

impl<F: Field> TransposeEvaluator<F> {
    /// Create a streaming evaluator from a sampled [`Projection`] and weights `lambda`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `lambda.len() != projection.plan().num_outputs()`.
    pub fn new(projection: Projection, lambda: &[F]) -> Result<Self, AkitaError> {
        let expected = projection.plan().num_outputs();
        if lambda.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: lambda.len(),
            });
        }
        let top_core = projection
            .cores()
            .last()
            .ok_or_else(|| AkitaError::Internal("projection has no layers".into()))?;
        let top_contracted = contract_core_selectors(top_core, lambda, false);
        Ok(Self {
            projection,
            top_contracted,
            cached_a2: None,
            cached_w1_slice: Vec::new(),
            cached_fiber: None,
            cached_l0_luts: Vec::new(),
        })
    }

    /// Sample the projection from `seed` and create a [`TransposeEvaluator`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `lambda.len() != plan.num_outputs()`.
    pub fn from_seed(
        plan: ProjectionPlan,
        seed: [u8; 32],
        lambda: &[F],
    ) -> Result<Self, AkitaError> {
        Self::new(Projection::sample(plan, seed), lambda)
    }

    /// Underlying [`ProjectionPlan`].
    #[inline]
    #[must_use]
    pub const fn plan(&self) -> ProjectionPlan {
        self.projection.plan()
    }

    /// Ensure `self.cached_l0_luts` holds the layer-0 selector LUTs for `fiber = idx / r_0`.
    fn prepare_fiber_luts(&mut self, fiber: usize) {
        if self.cached_fiber == Some(fiber) {
            return;
        }
        let cores = self.projection.cores();
        let groups = self.projection.plan().groups();
        let c0 = cores[0].c_out;

        let u_fiber: Vec<F> = if cores.len() == 2 {
            // 2-layer: fiber == a_1, top_contracted is w_1[g][i_1][a_1].
            let r1 = cores[1].radix;
            let a1 = fiber;
            let mut u = Vec::with_capacity(groups * c0);
            for g in 0..groups {
                for i1 in 0..c0 {
                    u.push(self.top_contracted[(g * c0 + i1) * r1 + a1]);
                }
            }
            u
        } else {
            // 3-layer: fiber = a_1 + r_1 * a_2.
            let r1 = cores[1].radix;
            let r2 = cores[2].radix;
            let c1 = cores[1].c_out;
            let a1 = fiber % r1;
            let a2 = fiber / r1;

            if self.cached_a2 != Some(a2) {
                // Gather boundary w_2[g, i_2, a_2] (length g * c_1 = 172) and contract
                // through core 1 to obtain w_1[g, i_1, a_1] for this fixed a_2 (~176 KiB).
                let mut b2 = Vec::with_capacity(groups * c1);
                for g in 0..groups {
                    for i2 in 0..c1 {
                        b2.push(self.top_contracted[(g * c1 + i2) * r2 + a2]);
                    }
                }
                self.cached_w1_slice = contract_core_selectors(&cores[1], &b2, false);
                self.cached_a2 = Some(a2);
            }
            let mut u = Vec::with_capacity(groups * c0);
            for g in 0..groups {
                for i1 in 0..c0 {
                    u.push(self.cached_w1_slice[(g * c0 + i1) * r1 + a1]);
                }
            }
            u
        };

        self.cached_l0_luts = build_selector_luts(groups, c0, &u_fiber);
        self.cached_fiber = Some(fiber);
    }

    /// Fill `out` with `(Pi^T lambda)[slab_start..slab_start + out.len()]`.
    ///
    /// Supports arbitrary aligned or unaligned `slab_start` and `out.len()`,
    /// allocating zero `O(2^nu_z)` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `slab_start + out.len() > plan.domain_len()`.
    pub fn eval_slab(&mut self, slab_start: usize, out: &mut [F]) -> Result<(), AkitaError> {
        let domain_len = self.projection.plan().domain_len();
        let slab_end = slab_start
            .checked_add(out.len())
            .ok_or(AkitaError::InvalidSize {
                expected: domain_len,
                actual: usize::MAX,
            })?;
        if slab_end > domain_len {
            return Err(AkitaError::InvalidSize {
                expected: domain_len,
                actual: slab_end,
            });
        }
        if out.is_empty() {
            return Ok(());
        }

        let r0 = self.projection.cores()[0].radix;
        let mut written = 0usize;
        while written < out.len() {
            let idx = slab_start + written;
            let fiber = idx / r0;
            let a0_start = idx % r0;
            let take = (r0 - a0_start).min(out.len() - written);

            self.prepare_fiber_luts(fiber);

            let core0 = &self.projection.cores()[0];
            let luts = &self.cached_l0_luts;
            let dst = &mut out[written..written + take];
            dst.fill(F::zero());

            const TILE: usize = 256;
            for local_off in (0..take).step_by(TILE) {
                let len = TILE.min(take - local_off);
                let slice = &mut dst[local_off..local_off + len];
                let a_pos = a0_start + local_off;
                for (gb, lut) in luts.iter().enumerate() {
                    let row = &core0.bytes[gb * r0 + a_pos..][..len];
                    for (acc, &byte) in slice.iter_mut().zip(row) {
                        *acc += lut[usize::from(byte)];
                    }
                }
            }

            written += take;
        }
        Ok(())
    }
}

/// Evaluate a slab `(Pi^T lambda)[slab_start..slab_start + out.len()]` directly
/// from `seed`, with zero `O(2^nu_z)` allocation.
///
/// For streaming many consecutive slabs in a fused sumcheck, prefer reusing a
/// single [`TransposeEvaluator`] so cores and upper-layer contractions are not
/// recomputed per slab.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSize`] if `lambda.len() != plan.num_outputs()`
/// or `slab_start + out.len() > plan.domain_len()`.
pub fn eval_transpose_slab<F: Field>(
    plan: &ProjectionPlan,
    seed: [u8; 32],
    lambda: &[F],
    slab_start: usize,
    out: &mut [F],
) -> Result<(), AkitaError> {
    let mut eval = TransposeEvaluator::from_seed(*plan, seed, lambda)?;
    eval.eval_slab(slab_start, out)
}

/// Verifier sub-millisecond evaluation of `MLE(Pi^T lambda)(r)` directly from
/// `seed`, where `r` is in **Akita little-endian** bit order (`r[0]` = LSB,
/// `r[nu_z - 1]` = MSB).
///
/// # Errors
///
/// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != plan.num_outputs()`.
/// - Returns [`AkitaError::InvalidPointDimension`] if `r.len() != plan.nu_z() as usize`.
pub fn eval_transpose_at_point<F: Field>(
    plan: &ProjectionPlan,
    seed: [u8; 32],
    lambda: &[F],
    r: &[F],
) -> Result<F, AkitaError> {
    let expected_out = plan.num_outputs();
    if lambda.len() != expected_out {
        return Err(AkitaError::InvalidSize {
            expected: expected_out,
            actual: lambda.len(),
        });
    }
    let expected_dim = plan.nu_z() as usize;
    if r.len() != expected_dim {
        return Err(AkitaError::InvalidPointDimension {
            expected: expected_dim,
            actual: r.len(),
        });
    }
    let projection = Projection::sample(*plan, seed);
    projection.eval_transpose_at_point(lambda, r)
}

impl Projection {
    /// Evaluate `MLE(Pi^T lambda)(r)` using this pre-sampled [`Projection`],
    /// with `r` in **Akita little-endian** bit order (`r[0]` = LSB, `r[nu_z - 1]` = MSB).
    ///
    /// # Errors
    ///
    /// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != self.plan().num_outputs()`.
    /// - Returns [`AkitaError::InvalidPointDimension`] if `r.len() != self.plan().nu_z() as usize`.
    pub fn eval_transpose_at_point<F: Field>(&self, lambda: &[F], r: &[F]) -> Result<F, AkitaError> {
        let plan = self.plan();
        let expected_out = plan.num_outputs();
        if lambda.len() != expected_out {
            return Err(AkitaError::InvalidSize {
                expected: expected_out,
                actual: lambda.len(),
            });
        }
        let expected_dim = plan.nu_z() as usize;
        if r.len() != expected_dim {
            return Err(AkitaError::InvalidPointDimension {
                expected: expected_dim,
                actual: r.len(),
            });
        }

        // Precompute little-endian bit slices per layer:
        // Layer 0 owns bits 0..b_0 (LSB), Layer 1 owns b_0..b_0+b_1, etc.
        let cores = self.cores();
        let mut bit_starts = [0usize; crate::plan::MAX_LAYERS];
        let mut bit_lens = [0usize; crate::plan::MAX_LAYERS];
        let mut offset = 0usize;
        for (l, core) in cores.iter().enumerate() {
            let bits = core.radix.trailing_zeros() as usize;
            bit_starts[l] = offset;
            bit_lens[l] = bits;
            offset += bits;
        }
        debug_assert_eq!(offset, expected_dim);

        let mut boundary = lambda.to_vec();
        for l in (0..cores.len()).rev() {
            let core = &cores[l];
            let r_l = &r[bit_starts[l]..bit_starts[l] + bit_lens[l]];
            if l == 0 {
                // Split r_0 (little-endian) into low (LSB, <= 8 bits) and high (MSB) tables.
                let low_bits = bit_lens[0].min(8);
                let eq_lo = eq_table_le(&r_l[..low_bits]);
                let eq_hi = eq_table_le(&r_l[low_bits..]);
                return Ok(contract_layer0_dot_split(core, &boundary, &eq_lo, &eq_hi));
            }
            let eq_l = eq_table_le(r_l);
            let contracted = contract_core_selectors(core, &boundary, false);
            let mut next_boundary = Vec::with_capacity(core.groups * core.c_in);
            for channel in contracted.chunks_exact(core.radix) {
                next_boundary.push(F::dot_product(channel, &eq_l));
            }
            boundary = next_boundary;
        }
        Err(AkitaError::Internal(
            "projection had zero layers during transpose evaluation".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::project_and_l2_sq_i32;
    use jolt_field::{One, Prime128Offset6A23801F as F, Ring, Zero};

    /// Reference recursive little-endian MLE evaluator matching
    /// `akita_algebra::poly::multilinear_eval` exactly.
    fn mle_eval_le_reference(evals: &[F], point: &[F]) -> F {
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
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let lo = s;
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let hi = s & 0x3FFF_FFFF_FFFF_FFFF;
                F::from_u64(hi) * F::from_u64(1u64 << 32) * F::from_u64(1u64 << 32) + F::from_u64(lo)
            })
            .collect()
    }

    #[test]
    fn transpose_inner_product_and_verifier_mle_identities_hold() {
        for (case_idx, &nu_z) in [10u32, 12, 14, 15].iter().enumerate() {
            let plan = ProjectionPlan::select(nu_z, 1u128 << 60, 1_000_000, 40).unwrap();
            let seed = [(case_idx as u8).wrapping_mul(53).wrapping_add(7); 32];
            let n = plan.domain_len();

            // Deterministic non-power-of-two active z vector (tests implicit zero-padding too).
            let z_len = n - (n / 7);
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
        let mut buf = vec![F::zero(); 10];
        assert!(matches!(
            eval_transpose_slab(&plan, seed, &good_lambda, 1020, &mut buf),
            Err(AkitaError::InvalidSize { .. })
        ));
    }
}
