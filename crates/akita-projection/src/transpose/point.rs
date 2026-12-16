use akita_error::AkitaError;
use core::any::Any;
use jolt_field::{Ext2, Field, Prime64Offset59, Unreduced, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::check_eval_field;
use super::selectors::{
    accum_selector_field_rows, reduce_limbs, SelectorIndex, SelectorLuts, TILE,
};
use crate::core::{Projection, TernaryCore, PROJECTION_CHACHA_ROUNDS};
use crate::kernels::chacha::{fill_at, ChaChaScratch};
use crate::kernels::{accum_selector_limb_rows, Backend};
use crate::plan::ProjectionPlan;
use akita_algebra::eq_evals;

const BATCH_ROWS: usize = 16;

/// Dot product using a single extension reduction for the Q64 claim field.
#[inline]
pub fn dot_product<F: Field + 'static>(a: &[F], b: &[F]) -> F {
    type Ext = Ext2<Prime64Offset59>;
    let mut result = F::zero();
    if let Some(output) = (&mut result as &mut dyn Any).downcast_mut::<Ext>() {
        let mut sum = <Ext as Unreduced>::Product::zero();
        // SAFETY: the successful downcast proves F is Ext. Keep each
        // slice's original length and borrow both inputs only for this loop.
        let (a, b) = unsafe {
            (
                std::slice::from_raw_parts(a.as_ptr().cast::<Ext>(), a.len()),
                std::slice::from_raw_parts(b.as_ptr().cast::<Ext>(), b.len()),
            )
        };
        for (a, b) in a.iter().zip(b) {
            sum += a.mul_unreduced(*b);
        }
        *output = Ext::reduce_product(sum);
        result
    } else {
        F::dot_product(a, b)
    }
}

/// Evaluate `MLE(Pi^T lambda)(r)` by streaming the core selectors from `seed`.
/// The point uses Akita's little-endian bit order (`r[0]` binds the least
/// significant bit).
///
/// The verifier avoids allocating a full-domain vector. The first-layer limb
/// accumulator uses 32 bytes per radix entry, in addition to the selector
/// buffers and lookup tables. For a Q128 three-layer plan, the first radix is
/// `2^nu_z / 4096`. At `nu_z = 24`, the radix is 4096 and the accumulator uses
/// 128 KiB.
///
/// # Errors
///
/// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
///   from the plan's modulus.
/// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != plan.num_outputs()`.
/// - Returns [`AkitaError::InvalidPointDimension`] if `r.len() != plan.nu_z() as usize`.
pub fn eval_transpose_at_point<F: Field + 'static>(
    plan: &ProjectionPlan,
    seed: [u8; 32],
    lambda: &[F],
    r: &[F],
) -> Result<F, AkitaError> {
    eval_point(plan, CoreSource::Seed(seed), lambda, r)
}

impl Projection {
    /// Evaluate `MLE(Pi^T lambda)(r)` using this pre-sampled [`Projection`].
    /// The point uses Akita's little-endian bit order (`r[0]` binds the least
    /// significant bit).
    ///
    /// This evaluator avoids allocating a full-domain vector.
    ///
    /// # Errors
    ///
    /// - Returns [`AkitaError::InvalidSetup`] if the characteristic of `F` differs
    ///   from the projection plan's modulus.
    /// - Returns [`AkitaError::InvalidSize`] if `lambda.len() != self.plan().num_outputs()`.
    /// - Returns [`AkitaError::InvalidPointDimension`] if `r.len() != self.plan().nu_z() as usize`.
    pub fn eval_transpose_at_point<F: Field + 'static>(
        &self,
        lambda: &[F],
        r: &[F],
    ) -> Result<F, AkitaError> {
        eval_point(&self.plan(), CoreSource::Sampled(self.cores()), lambda, r)
    }
}

enum CoreSource<'a> {
    Seed([u8; 32]),
    Sampled(&'a [TernaryCore]),
}

enum LayerSelectors<'a> {
    Sampled(&'a [u8]),
    Stream([u8; 32]),
}

impl CoreSource<'_> {
    fn layer<'a>(&'a self, plan: &ProjectionPlan, layer: usize) -> LayerSelectors<'a> {
        match self {
            Self::Seed(seed) => LayerSelectors::Stream(TernaryCore::layer_key(
                seed,
                layer,
                plan.groups(),
                plan.widths()[layer],
                if layer == 0 {
                    1
                } else {
                    plan.widths()[layer - 1]
                },
                plan.radices()[layer],
            )),
            Self::Sampled(cores) => LayerSelectors::Sampled(&cores[layer].bytes),
        }
    }
}

fn eval_point<F: Field + 'static>(
    plan: &ProjectionPlan,
    source: CoreSource<'_>,
    lambda: &[F],
    r: &[F],
) -> Result<F, AkitaError> {
    check_eval_field::<F>(plan)?;
    let expected = plan.num_outputs();
    if lambda.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: lambda.len(),
        });
    }
    let expected = plan.nu_z() as usize;
    if r.len() != expected {
        return Err(AkitaError::InvalidPointDimension {
            expected,
            actual: r.len(),
        });
    }

    // The validated plan fixes every core dimension and partitions the point
    // into contiguous digits, starting with the least significant layer.
    let mut luts = SelectorLuts::new();
    let mut field_acc = Vec::new();
    let mut limb_acc = Vec::new();
    let mut boundary = lambda.to_vec();
    let mut next_boundary = Vec::new();
    let mut remaining = r;
    for layer in (1..plan.num_layers()).rev() {
        let radix = plan.radices()[layer];
        let c_out = plan.widths()[layer];
        let c_in = plan.widths()[layer - 1];
        let width = c_in * radix;
        let group_bytes = c_out.div_ceil(4) * width;
        let (rest, digit) = remaining.split_at(remaining.len() - radix.trailing_zeros() as usize);
        remaining = rest;
        let eq = eq_evals(digit)?;

        let selectors = source.layer(plan, layer);
        next_boundary.clear();
        let mut tile = [F::zero(); TILE];
        for (group, weights) in boundary.chunks_exact(c_out).enumerate() {
            luts.rebuild(c_out, weights, SelectorIndex::Byte);
            let mut fold = |fill: &mut dyn FnMut(usize, &mut [F])| {
                next_boundary.extend((0..c_in).map(|channel| {
                    let mut sum = F::zero();
                    for (part, eq) in eq.chunks(TILE).enumerate() {
                        let tile = &mut tile[..eq.len()];
                        fill(channel * radix + part * TILE, tile);
                        sum += dot_product(tile, eq);
                    }
                    sum
                }));
            };
            match &selectors {
                LayerSelectors::Sampled(core) => {
                    let group_selectors = &core[group * group_bytes..][..group_bytes];
                    fold(&mut |start, dst| luts.contract(group_selectors, width, start, dst));
                }
                LayerSelectors::Stream(key) => match &luts {
                    SelectorLuts::Limbs(luts) => {
                        limb_acc.resize(width, [0; 4]);
                        let kernel = Backend::best_available();
                        stream_batches(
                            key,
                            group * group_bytes,
                            &mut limb_acc,
                            luts,
                            |dst, bytes, stride, start, luts, first| {
                                accum_selector_limb_rows(
                                    kernel, dst, bytes, stride, start, luts, first,
                                );
                            },
                        );
                        fold(&mut |start, dst| {
                            reduce_limbs(&limb_acc[start..][..dst.len()], dst);
                        });
                    }
                    SelectorLuts::Field(luts) => {
                        field_acc.resize(width, F::zero());
                        stream_batches(
                            key,
                            group * group_bytes,
                            &mut field_acc,
                            luts,
                            accum_selector_field_rows,
                        );
                        fold(&mut |start, dst| {
                            dst.copy_from_slice(&field_acc[start..][..dst.len()])
                        });
                    }
                },
            }
        }
        core::mem::swap(&mut boundary, &mut next_boundary);
    }

    let (lo, hi) = remaining.split_at(remaining.len().min(TILE.trailing_zeros() as usize));
    let eq_lo = eq_evals(lo)?;
    let eq_hi = eq_evals(hi)?;
    let radix = plan.radices()[0];
    luts.rebuild(plan.widths()[0], &boundary, SelectorIndex::Byte);
    let value = match source.layer(plan, 0) {
        LayerSelectors::Sampled(core) => dot_tiles(&eq_lo, &eq_hi, |start, out| {
            luts.contract(core, radix, start, out)
        }),
        LayerSelectors::Stream(key) => match luts {
            SelectorLuts::Limbs(luts) => {
                let mut acc = vec![[0; 4]; radix];
                let backend = Backend::best_available();
                stream_dot(
                    &key,
                    &mut acc,
                    &luts,
                    |columns, rows, stride, start, luts, first| {
                        accum_selector_limb_rows(
                            backend, columns, rows, stride, start, luts, first,
                        );
                    },
                    (&eq_lo, &eq_hi),
                    reduce_limbs,
                )
            }
            SelectorLuts::Field(luts) => {
                let mut acc = vec![F::zero(); radix];
                stream_dot(
                    &key,
                    &mut acc,
                    &luts,
                    accum_selector_field_rows,
                    (&eq_lo, &eq_hi),
                    |columns, dst: &mut [F]| dst.copy_from_slice(columns),
                )
            }
        },
    };
    Ok(value)
}

/// Accumulate selector rows for the group beginning at `base`.
fn stream_batches<A: Send, L: Sync>(
    key: &[u8; 32],
    base: usize,
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool) + Sync,
) {
    stream_with_tail(
        key,
        base,
        acc,
        luts,
        add_rows,
        |_, _| (),
        || (),
        |(), ()| (),
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_dot<A: Send, L: Sync, F: Field + 'static>(
    key: &[u8; 32],
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool) + Sync,
    (eq_lo, eq_hi): (&[F], &[F]),
    decode: impl Fn(&[A], &mut [F]) + Sync,
) -> F {
    stream_with_tail(
        key,
        0,
        acc,
        luts,
        add_rows,
        |tile, acc| {
            let mut scratch = [F::zero(); TILE];
            let weights = &mut scratch[..eq_lo.len()];
            decode(acc, weights);
            dot_product(weights, eq_lo) * eq_hi[tile]
        },
        F::zero,
        |a, b| a + b,
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_with_tail<A: Send, L: Sync, R: Send>(
    key: &[u8; 32],
    base: usize,
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool) + Sync,
    finish: impl Fn(usize, &[A]) -> R + Sync,
    zero: impl Fn() -> R + Sync + Send,
    merge: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    let width = acc.len();
    let backend = Backend::best_available();
    let update = |(tile, columns): (usize, &mut [A])| {
        let mut bytes = [0; BATCH_ROWS * TILE];
        let mut scratch = ChaChaScratch::default();
        // Rows are four-output blocks. At layer zero the rows of successive
        // groups are adjacent, so the batch index also accounts for the group.
        for (batch, luts) in luts.chunks(BATCH_ROWS).enumerate() {
            for (r, dst) in bytes.chunks_mut(TILE).take(luts.len()).enumerate() {
                let row = batch * BATCH_ROWS + r;
                let offset = base + row * width + tile * TILE;
                fill_at::<PROJECTION_CHACHA_ROUNDS>(
                    backend,
                    key,
                    offset as u64,
                    &mut dst[..columns.len()],
                    &mut scratch,
                );
            }
            add_rows(columns, &bytes, TILE, 0, luts, batch == 0);
        }
        finish(tile, columns)
    };
    #[cfg(feature = "parallel")]
    if width >= 4096 && rayon::current_num_threads() > 1 {
        return acc
            .par_chunks_mut(TILE)
            .enumerate()
            .with_min_len(4)
            .map(update)
            .reduce(zero, merge);
    }
    acc.chunks_mut(TILE)
        .enumerate()
        .map(update)
        .fold(zero(), merge)
}

fn dot_tiles<F: Field + 'static>(
    eq_lo: &[F],
    eq_hi: &[F],
    mut fill_tile: impl FnMut(usize, &mut [F]),
) -> F {
    let mut scratch = [F::zero(); TILE];
    let tile = &mut scratch[..eq_lo.len()];
    let mut total = F::zero();
    for (hi, &weight) in eq_hi.iter().enumerate() {
        fill_tile(hi * eq_lo.len(), tile);
        total += weight * dot_product(tile, eq_lo);
    }
    total
}
