//! Streaming transpose evaluator `(Pi^T lambda)[slab]`, block folds of its
//! extension for the prover's sumcheck, and the verifier
//! tensor evaluator `(Pi^T lambda)(r)`.
//!
//! ## Multilinear Bit-Order Convention (Akita Little-Endian)
//!
//! Consistent with `akita_algebra::EqPolynomial::evals` and `akita_algebra::poly::multilinear_eval`,
//! all multilinear evaluation points `r = [r_0, r_1, ..., r_{nu_z - 1}]` use
//! **little-endian** bit order:
//!
//! - `r[0]` binds bit `0` (least-significant bit) of the domain index `idx`,
//! - `r[nu_z - 1]` binds bit `nu_z - 1` (most-significant bit) of `idx`.
//!
//! Because [`Projection`] decomposes `idx = a_0 + r_0 * (a_1 + r_1 * (a_2 + …))`
//! over its `L` layers with power-of-two radices `r_l = 2^{b_l}`, the point
//! splits contiguously in little-endian order:
//!
//! - Layer `0` (`a_0`): `&r[0 .. b_0]`
//! - Layer `1` (`a_1`): `&r[b_0 .. b_0 + b_1]`
//! - Layer `l` (`a_l`): `&r[b_0 + … + b_{l-1} .. b_0 + … + b_l]`
//!
//! Since `eq_LE(r, idx) = prod_{l=0}^{L-1} eq_LE(r_l, a_l)`, the verifier
//! contracts `lambda` backwards through the `L` ternary cores and avoids
//! allocating a full-domain vector.
//!
//! ## Temporary storage
//!
//! These bounds count live buffer payloads for Q128, Q64 and Q64 Ext2
//! (at most 16 bytes per field element). They exclude caller inputs and
//! outputs, allocator overhead, unused capacity and thread stacks beyond
//! the named scratch arrays. For other fields of size `S`, replace each
//! 32-byte accumulator and 16-byte table entry with one `S`-byte element.
//!
//! Every plan caps the first radix at 32,768. Up to 26 address bits, any
//! topology plans: Q128 keeps upper radices of 64 there, and the balanced
//! splits have upper radix at most 2,048 for two layers, or 128 and 256
//! respectively for three layers. Past 26 address bits, up to 30, only the
//! primary topology `4g × (43, 43, 40)` plans, on radices at most
//! `[32768, 128, 256]` for both moduli, within the same bounds except the
//! top contraction of the block folds and the lane pass below. These
//! conservative bounds can be reproduced by enumerating the planner's
//! power-of-two splits at each change in the radix limits. For each candidate
//! fan-in, keep the largest coordinate cap satisfying its layer inequality.
//! As the cap increases, a split can only drop out of the feasible set.
//!
//! The other layouts keep the structures of this module within the same
//! bounds; [`crate::forward`] states the forward pass's. The twelve-group
//! topologies (at most 22 channels, up to six layers, up to 30 address bits)
//! plan on upper radices at most `[64, 32, 32, 16, 8]`, and the four-layer
//! topology `4g × (43, 43, 43, 40)`, up to 34 address bits at Q128, on upper
//! radices at most `[128, 64, 64]`. Topologies of four or more layers take
//! the field paths: the carry-free lanes serve two and three layers only.
//!
//! **Point evaluation from a seed.** A layer splits into units of one
//! 256-column tile and a run of four-output rows: the rows of one group at
//! an upper layer and of every group at layer zero, or one 16-row batch where
//! the layer has fewer tiles than batches. A unit streams its selectors 16
//! rows at a time into 4,096 selector bytes, 64 bytes of ChaCha scratch, an
//! 8 KiB limb tile and up to 256 decoded elements, and adds its partial sums
//! into an accumulator: a next boundary of at most 512 elements at an upper
//! layer, one element at layer zero. A worker runs one unit at a time; under
//! `verifier-parallel` it also holds one accumulator per Rayon split pending
//! on its stack. The lookup tables of a layer's groups use at most
//! `128 * 256 * 16 = 512 KiB`, two boundaries use at most 16 KiB together,
//! and the largest equality table uses 32 KiB. The two layer-zero equality
//! tables together have at most 256 + 128 entries. Thus the payload stays
//! below 1 MiB, plus each worker's unit buffers and accumulators. An upper
//! layer whose rows fit one tile and whose selectors take at most 64 KiB
//! streams instead in one pass on the calling thread, into a 64 KiB buffer,
//! an 8 KiB limb tile and 256 decoded elements. A sampled
//! point evaluation borrows the cores and contracts one group at a time
//! through an 8 KiB limb tile.
//!
//! **Slab evaluation.** [`PreparedTranspose`] shares the sampled cores,
//! one top contraction (at most `512 * 2048` elements, 16 MiB), its encoding
//! in 32-byte carry-free lanes for Q128, Q64 and Q64 Ext2 (32 MiB), and one
//! cached base-3 index per layer-zero byte (at most `128 * 32768 = 4 MiB`).
//! A three-layer plan also caches one index per middle-layer byte (at most
//! `4 * 14 * 56 * 128` bytes, under 0.5 MiB), and a layer-zero radix of at
//! most 128 caches each column's nonzero rows (under 64 KiB). The cores
//! themselves use `groups * ceil(c_out / 4) * c_in * radix` bytes per layer,
//! at most 4 MiB for layer zero and 128 MiB for all upper layers combined.
//! That gives a shared bound of 185 MiB after preparation. Allow another
//! 4 MiB if collecting indices into an `Arc` first builds a temporary
//! vector. On the lane path each worker holds one middle-layer slice of at
//! most `128 * 4 * 56` lanes (896 KiB), at most 14 lookup tables (36 KiB)
//! and one lane accumulator per cell of a run inside one fiber (at most
//! 1 MiB), under 2 MiB in all. Other fields keep at most 512 fiber weights,
//! 128 lookup tables, an 8 KiB limb tile and, when adding, one element per
//! cell of a run. An owned [`TransposeEvaluator`] pays the shared storage
//! cost for each instance.
//!
//! **Block folds.** [`TransposeFolds`] owns one worker's scratch and adds,
//! while layer zero is bound, an equality table and one block's cell values
//! (at most 16,384 elements each, and 32,768 for the table during the bind
//! that completes layer zero); while a middle layer is bound, its folded
//! table (at most `4 * 56 * 128` elements, 448 KiB) and `lambda` contracted
//! down to its outputs at every upper address (at most `4 * 43 * 256`
//! elements, 688 KiB, on the primary over `2^30`, and at most 884,736
//! elements, under 14 MiB, for the twelve-group and four-layer topologies);
//! and on the top layer one value per top address. Reading
//! many blocks at once adds one worker's scratch per thread on layer zero.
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
use std::sync::Arc;

use crate::core::{Projection, TernaryCore};
use crate::kernels::lanes::Base3Indices;
use crate::plan::{ProjectionPlan, Q128_MODULUS, Q64_MODULUS};

mod folds;
mod point;
mod selectors;
mod wide;

pub use folds::TransposeFolds;
pub use point::{dot_product, eval_transpose_at_point};
use selectors::{SelectorIndex, SelectorLuts};
use wide::{WideScratch, WideTables};

fn check_eval_inputs<F: Field>(plan: &ProjectionPlan, lambda: &[F]) -> Result<(), AkitaError> {
    let modulus = plan.modulus();
    // Each certified modulus is prime. Its image is zero in F exactly when
    // F has that characteristic, including when F is an extension field.
    if !matches!(modulus, Q64_MODULUS | Q128_MODULUS) || F::from_u128(modulus) != F::zero() {
        return Err(AkitaError::InvalidSetup(format!(
            "projection plan modulus {modulus} does not match evaluation field characteristic"
        )));
    }
    let expected = plan.num_outputs();
    if lambda.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: lambda.len(),
        });
    }
    Ok(())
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
        luts.rebuild(core.c_out, weights, SelectorIndex::Byte);
        luts.contract(bytes, width, 0, dst);
    }
    out
}

/// Upper-layer contraction and layer-zero indices of one projection and
/// boundary, shared by slab workers.
struct Tables<F> {
    /// `w_{L-1}` of shape `[g][c_{L-2}][r_{L-1}]`.
    top_contracted: Vec<F>,
    l0_indices: Base3Indices,
    wide: Option<Arc<WideTables>>,
}

impl<F: Field + 'static> Tables<F> {
    fn new(projection: &Projection, lambda: &[F]) -> Result<Self, AkitaError> {
        let top_contracted = prepare_top(projection, lambda)?;
        Ok(Self {
            wide: WideTables::new(projection, &top_contracted).map(Arc::new),
            top_contracted,
            // All fibers use the same public selectors. Convert them once so
            // each new boundary needs just the 81 distinct signed sums per
            // block.
            l0_indices: Base3Indices::new(&projection.cores()[0].bytes),
        })
    }
}

/// Per-worker scratch space of a [`TransposeEvaluator`].
enum Scratch<F: Field + 'static> {
    Wide(WideScratch),
    Field(FieldScratch<F>),
}

struct FieldScratch<F: Field + 'static> {
    fiber_weights: Vec<F>,
    /// From three layers on, entry `k < L - 2` holds the upper address
    /// `fiber / (r_1 · … · r_{k+1})` whose contraction `cached_slices[k]`
    /// holds.
    cached_suffix: Vec<Option<usize>>,
    /// Entry `k`: `w_{k+1}` at the cached upper address, of shape
    /// `[g][c_k][r_{k+1}]`.
    cached_slices: Vec<Vec<F>>,
    /// Cached `fiber = a_1 + r_1 * (a_2 + …)` whose layer-0 LUTs are stored in `cached_l0_luts`.
    cached_fiber: Option<usize>,
    /// Cached 4-output selector LUTs for layer 0 at `cached_fiber`.
    cached_l0_luts: SelectorLuts<F>,
    /// Layer-0 values of the current run when adding into the output.
    tile: Vec<F>,
}

/// Stateful streaming evaluator for `(Pi^T lambda)[slab_start..slab_start + len]`
/// using the sampled cores and per-layer scratch space.
///
/// Prover fused-sumcheck loops should construct one [`TransposeEvaluator`] and
/// stream consecutive slabs through [`Self::eval_slab`] to reuse the sampled
/// cores, collapsed upper-layer weights, and per-fiber lookup tables.
pub struct TransposeEvaluator<F: Field + 'static, P = Projection> {
    projection: P,
    tables: Arc<Tables<F>>,
    scratch: Scratch<F>,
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
        check_eval_inputs(&projection.plan(), lambda)?;
        let tables = Arc::new(Tables::new(&projection, lambda)?);
        Ok(Self::with_tables(projection, tables))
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
        // Reject an incompatible field or boundary before sampling any cores.
        check_eval_inputs(&plan, lambda)?;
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
///
/// `P` holds the projection: a borrow, or an owner such as `Arc<Projection>`
/// for folds that outlive the caller's projections.
pub struct PreparedTranspose<F: Field + 'static, P = Projection> {
    projection: P,
    tables: Arc<Tables<F>>,
}

impl<F: Field + 'static, P: Borrow<Projection>> PreparedTranspose<F, P> {
    /// Contract the upper layer once for this projection and lambda.
    ///
    /// # Errors
    ///
    /// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
    ///   from the projection plan's modulus.
    /// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != projection.plan().num_outputs()`.
    pub fn new(projection: P, lambda: &[F]) -> Result<Self, AkitaError> {
        check_eval_inputs(&projection.borrow().plan(), lambda)?;
        let tables = Arc::new(Tables::new(projection.borrow(), lambda)?);
        Ok(Self { projection, tables })
    }

    /// The sampled projection.
    #[must_use]
    pub fn projection(&self) -> &Projection {
        self.projection.borrow()
    }

    /// `2^ν / r_top`, the cells that share one top-layer address. An
    /// evaluator caches the upper layers' weights of the block it last
    /// read, so a worker given whole blocks derives them once per block.
    #[must_use]
    pub fn top_block_len(&self) -> usize {
        let plan = self.projection().plan();
        plan.domain_len() / plan.radices().last().copied().unwrap_or(1)
    }

    /// Create mutable worker scratch space borrowing the shared weights.
    pub fn evaluator(&self) -> TransposeEvaluator<F, &Projection> {
        TransposeEvaluator::with_tables(self.projection.borrow(), Arc::clone(&self.tables))
    }

    /// Block values of `MLE(Pi^T lambda)` as its low variables are bound.
    pub fn folds(&self) -> TransposeFolds<F, P>
    where
        P: Clone,
    {
        TransposeFolds::new(self.projection.clone(), Arc::clone(&self.tables))
    }
}

fn prepare_top<F: Field + 'static>(
    projection: &Projection,
    lambda: &[F],
) -> Result<Vec<F>, AkitaError> {
    let top_core = projection
        .cores()
        .last()
        .ok_or_else(|| AkitaError::Internal("projection has no layers".into()))?;
    Ok(contract_core_selectors(top_core, lambda))
}

impl<F: Field + 'static> FieldScratch<F> {
    /// Ensure `self.cached_l0_luts` holds the layer-0 selector LUTs for `fiber = idx / r_0`.
    fn prepare_fiber_luts(&mut self, cores: &[TernaryCore], top_contracted: &[F], fiber: usize) {
        if self.cached_fiber == Some(fiber) {
            return;
        }
        let r1 = cores[1].radix;
        let a1 = fiber % r1;
        let levels = cores.len() - 2;
        if self.cached_suffix.len() != levels {
            self.cached_suffix = vec![None; levels];
            self.cached_slices = vec![Vec::new(); levels];
        }
        // Contract from the top down, refreshing each level whose upper
        // address changed and every level below it.
        let mut stale = false;
        for k in (0..levels).rev() {
            let suffix = fiber
                / cores[1..=k + 1]
                    .iter()
                    .map(|core| core.radix)
                    .product::<usize>();
            if stale || self.cached_suffix[k] != Some(suffix) {
                let parent = &cores[k + 2];
                let digit = suffix % parent.radix;
                let parent_slice = if k + 1 == levels {
                    top_contracted
                } else {
                    &self.cached_slices[k + 1]
                };
                let boundary: Vec<_> = parent_slice
                    .chunks_exact(parent.radix)
                    .map(|channel| channel[digit])
                    .collect();
                self.cached_slices[k] = contract_core_selectors(&cores[k + 1], &boundary);
                self.cached_suffix[k] = Some(suffix);
                stale = true;
            }
        }
        let w1 = self
            .cached_slices
            .first()
            .map_or(top_contracted, Vec::as_slice);

        self.fiber_weights.clear();
        self.fiber_weights
            .extend(w1.chunks_exact(r1).map(|channel| channel[a1]));
        self.cached_l0_luts
            .rebuild(cores[0].c_out, &self.fiber_weights, SelectorIndex::Base3);
        self.cached_fiber = Some(fiber);
    }

    fn fiber<const ADD: bool>(
        &mut self,
        cores: &[TernaryCore],
        tables: &Tables<F>,
        fiber: usize,
        first: usize,
        out: &mut [F],
    ) {
        self.prepare_fiber_luts(cores, &tables.top_contracted, fiber);
        let r0 = cores[0].radix;
        if ADD {
            let mut tile = std::mem::take(&mut self.tile);
            tile.resize(out.len(), F::zero());
            self.cached_l0_luts
                .contract(&tables.l0_indices, r0, first, &mut tile);
            for (slot, &value) in out.iter_mut().zip(&tile) {
                *slot += value;
            }
            self.tile = tile;
        } else {
            self.cached_l0_luts
                .contract(&tables.l0_indices, r0, first, out);
        }
    }
}

impl<F: Field + 'static, P: Borrow<Projection>> TransposeEvaluator<F, P> {
    fn with_tables(projection: P, tables: Arc<Tables<F>>) -> Self {
        let scratch = if let Some(wide) = &tables.wide {
            Scratch::Wide(WideScratch::new(Arc::clone(wide)))
        } else {
            Scratch::Field(FieldScratch {
                fiber_weights: Vec::new(),
                cached_suffix: Vec::new(),
                cached_slices: Vec::new(),
                cached_fiber: None,
                cached_l0_luts: SelectorLuts::new(),
                tile: Vec::new(),
            })
        };
        Self {
            projection,
            tables,
            scratch,
        }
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
        self.run::<false>(slab_start, out)
    }

    /// Add `(Pi^T lambda)[slab_start..slab_start + out.len()]` to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSize`] if `slab_start + out.len() > plan.domain_len()`.
    pub fn add_slab(&mut self, slab_start: usize, out: &mut [F]) -> Result<(), AkitaError> {
        self.run::<true>(slab_start, out)
    }

    fn run<const ADD: bool>(&mut self, slab_start: usize, out: &mut [F]) -> Result<(), AkitaError> {
        let projection = self.projection.borrow();
        let domain_len = projection.plan().domain_len();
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

        let cores = projection.cores();
        let tables = &*self.tables;
        let r0 = cores[0].radix;
        let mut written = 0usize;
        while written < out.len() {
            let idx = slab_start + written;
            let fiber = idx / r0;
            let first = idx % r0;
            let take = (r0 - first).min(out.len() - written);
            let run = &mut out[written..written + take];
            match &mut self.scratch {
                Scratch::Wide(scratch) => {
                    scratch.fiber::<F, ADD>(cores, &tables.l0_indices, fiber, first, run);
                }
                Scratch::Field(scratch) => scratch.fiber::<ADD>(cores, tables, fiber, first, run),
            }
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
