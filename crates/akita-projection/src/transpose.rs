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
//! Since `eq_LE(r, idx) = prod_{l=0}^{L-1} eq_LE(r_l, a_l)`, the verifier
//! contracts `lambda` backwards through the `L` ternary cores and avoids
//! allocating a full-domain vector.
//!
//! The streaming SIMD selector contraction adapts Quang Dao's [FastBool]
//! to Akita's ChaCha12 sampler and production primes. [Projection Certificates]
//! contains the Lean soundness and completeness proofs for the construction.
//!
//! [FastBool]: https://github.com/quangvdao/fast-bool
//! [Projection Certificates]: https://github.com/quangvdao/projection-certificates

use akita_error::AkitaError;
use core::borrow::Borrow;
use jolt_field::Field;

use crate::core::{Projection, TernaryCore};
use crate::plan::{ProjectionPlan, Q128_MODULUS, Q64_MODULUS};

mod point;
mod selectors;

pub use point::{dot_product, eval_transpose_at_point};
use selectors::SelectorLuts;

fn check_eval_field<F: Field>(plan: &ProjectionPlan) -> Result<(), AkitaError> {
    let modulus = plan.modulus();
    // Each certified modulus is prime. Its image is zero in F exactly when
    // F has that characteristic, including when F is an extension field.
    if !matches!(modulus, Q64_MODULUS | Q128_MODULUS) || F::from_u128(modulus) != F::zero() {
        return Err(AkitaError::InvalidSetup(format!(
            "projection plan modulus {modulus} does not match evaluation field characteristic"
        )));
    }
    Ok(())
}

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

/// Contract each group's boundary through its selector rows to produce
/// `[group][input][address]` weights.
fn contract_core_selectors<F: Field + 'static>(core: &TernaryCore, boundary: &[F]) -> Vec<F> {
    let width = core.c_in * core.radix;
    let group_bytes = core.output_blocks() * width;
    let mut out = vec![F::zero(); core.groups * width];
    let mut luts = SelectorLuts::new();
    for ((weights, bytes), dst) in boundary
        .chunks_exact(core.c_out)
        .zip(core.bytes.chunks_exact(group_bytes))
        .zip(out.chunks_exact_mut(width))
    {
        luts.rebuild(core.c_out, weights);
        luts.contract(bytes, width, 0, dst);
    }
    out
}

/// Stateful streaming evaluator for `(Pi^T lambda)[slab_start..slab_start + len]`
/// using the sampled cores and per-layer scratch space.
///
/// Prover fused-sumcheck loops should construct one [`TransposeEvaluator`] and
/// stream consecutive slabs through [`Self::eval_slab`] to reuse the sampled
/// cores, collapsed upper-layer weights, and per-fiber LUTs.
pub struct TransposeEvaluator<F: Field + 'static, P = Projection, W = Vec<F>> {
    projection: P,
    /// For 2-layer: `w_1` of shape `[g][c_0][r_1]`.
    /// For 3-layer: `w_2` of shape `[g][c_1][r_2]`.
    top_contracted: W,
    /// For 3-layer: cached `a_2` index currently expanded into `cached_w1_slice`.
    cached_a2: Option<usize>,
    /// For 3-layer: `w_1[:, :, a_2]` of shape `[g][c_0][r_1]`.
    cached_w1_slice: Vec<F>,
    /// Cached `fiber = a_1 + r_1 * a_2` whose layer-0 LUTs are stored in `cached_l0_luts`.
    cached_fiber: Option<usize>,
    /// Cached 4-output selector LUTs for layer 0 at `cached_fiber`.
    cached_l0_luts: SelectorLuts<F>,
}

impl<F: Field + 'static> TransposeEvaluator<F> {
    /// Create a streaming evaluator from a sampled [`Projection`] and weights `lambda`.
    ///
    /// # Errors
    ///
    /// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
    ///   from the projection plan's modulus.
    /// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != projection.plan().num_outputs()`.
    pub fn new(projection: Projection, lambda: &[F]) -> Result<Self, AkitaError> {
        let top_contracted = prepare_top(&projection, lambda)?;
        Ok(Self::with_top(projection, top_contracted))
    }

    /// Sample the projection from `seed` and create a [`TransposeEvaluator`].
    ///
    /// # Errors
    ///
    /// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
    ///   from the plan's modulus.
    /// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != plan.num_outputs()`.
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
}

/// Public projection and upper-layer contraction shared by slab workers.
pub struct PreparedTranspose<'a, F: Field + 'static> {
    projection: &'a Projection,
    top_contracted: Vec<F>,
}

impl<'a, F: Field + 'static> PreparedTranspose<'a, F> {
    /// Contract the upper layer once for this projection and lambda.
    ///
    /// # Errors
    ///
    /// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
    ///   from the projection plan's modulus.
    /// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != projection.plan().num_outputs()`.
    pub fn new(projection: &'a Projection, lambda: &[F]) -> Result<Self, AkitaError> {
        Ok(Self {
            projection,
            top_contracted: prepare_top(projection, lambda)?,
        })
    }

    /// Create mutable worker scratch space borrowing the shared weights.
    pub fn evaluator(&self) -> TransposeEvaluator<F, &Projection, &[F]> {
        TransposeEvaluator::with_top(self.projection, self.top_contracted.as_slice())
    }
}

fn prepare_top<F: Field + 'static>(
    projection: &Projection,
    lambda: &[F],
) -> Result<Vec<F>, AkitaError> {
    let plan = projection.plan();
    check_eval_field::<F>(&plan)?;
    let expected = plan.num_outputs();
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
    Ok(contract_core_selectors(top_core, lambda))
}

impl<F: Field + 'static, P: Borrow<Projection>, W: AsRef<[F]>> TransposeEvaluator<F, P, W> {
    fn with_top(projection: P, top_contracted: W) -> Self {
        Self {
            projection,
            top_contracted,
            cached_a2: None,
            cached_w1_slice: Vec::new(),
            cached_fiber: None,
            cached_l0_luts: SelectorLuts::new(),
        }
    }

    /// Ensure `self.cached_l0_luts` holds the layer-0 selector LUTs for `fiber = idx / r_0`.
    fn prepare_fiber_luts(&mut self, fiber: usize) {
        if self.cached_fiber == Some(fiber) {
            return;
        }
        let cores = self.projection.borrow().cores();
        let groups = self.projection.borrow().plan().groups();
        let c0 = cores[0].c_out;

        let u_fiber: Vec<F> = if cores.len() == 2 {
            // 2-layer: fiber == a_1, top_contracted is w_1[g][i_1][a_1].
            let r1 = cores[1].radix;
            let a1 = fiber;
            let mut u = Vec::with_capacity(groups * c0);
            for g in 0..groups {
                for i1 in 0..c0 {
                    u.push(self.top_contracted.as_ref()[(g * c0 + i1) * r1 + a1]);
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
                        b2.push(self.top_contracted.as_ref()[(g * c1 + i2) * r2 + a2]);
                    }
                }
                self.cached_w1_slice = contract_core_selectors(&cores[1], &b2);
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

        self.cached_l0_luts.rebuild(c0, &u_fiber);
        self.cached_fiber = Some(fiber);
    }

    /// Fill `out` with `(Pi^T lambda)[slab_start..slab_start + out.len()]`.
    ///
    /// The evaluator supports aligned and unaligned slabs and avoids allocating
    /// a full-domain vector.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `slab_start + out.len() > plan.domain_len()`.
    pub fn eval_slab(&mut self, slab_start: usize, out: &mut [F]) -> Result<(), AkitaError> {
        let domain_len = self.projection.borrow().plan().domain_len();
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

        let r0 = self.projection.borrow().cores()[0].radix;
        let mut written = 0usize;
        while written < out.len() {
            let idx = slab_start + written;
            let fiber = idx / r0;
            let a0_start = idx % r0;
            let take = (r0 - a0_start).min(out.len() - written);

            self.prepare_fiber_luts(fiber);
            self.cached_l0_luts.contract(
                &self.projection.borrow().cores()[0].bytes,
                r0,
                a0_start,
                &mut out[written..written + take],
            );

            written += take;
        }
        Ok(())
    }
}

/// Evaluate a slab `(Pi^T lambda)[slab_start..slab_start + out.len()]` directly
/// from `seed`. The evaluator avoids allocating a full-domain vector.
///
/// For streaming many consecutive slabs in a fused sumcheck, prefer reusing a
/// single [`TransposeEvaluator`] so cores and upper-layer contractions are not
/// recomputed per slab.
///
/// # Errors
///
/// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
///   from the plan's modulus.
/// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != plan.num_outputs()`
///   or `slab_start + out.len() > plan.domain_len()`.
pub fn eval_transpose_slab<F: Field + 'static>(
    plan: &ProjectionPlan,
    seed: [u8; 32],
    lambda: &[F],
    slab_start: usize,
    out: &mut [F],
) -> Result<(), AkitaError> {
    let mut eval = TransposeEvaluator::from_seed(*plan, seed, lambda)?;
    eval.eval_slab(slab_start, out)
}

#[cfg(test)]
mod tests;
