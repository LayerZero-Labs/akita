use akita_error::AkitaError;
use core::any::{Any, TypeId};
use jolt_field::{Ext2, Field, Prime64Offset59, Unreduced, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use shake::digest::XofReader;
use shake::Shake128Reader;

use super::eq_table_le;
use super::selectors::{accum_selector_field_rows, reduce_limbs, SelectorLuts, TILE};
use crate::core::{Projection, TernaryCore};
use crate::kernels::{accum_selector_limb_rows, Backend};
use crate::plan::ProjectionPlan;

const BATCH_ROWS: usize = 16;

/// Dot product using a single extension reduction for the Q64 claim field.
#[inline]
pub fn dot_product<F: Field + 'static>(a: &[F], b: &[F]) -> F {
    type Ext = Ext2<Prime64Offset59>;
    if TypeId::of::<F>() == TypeId::of::<Ext>() {
        let mut sum = <Ext as Unreduced>::Product::zero();
        for (a, b) in a.iter().zip(b) {
            let a = (a as &dyn Any)
                .downcast_ref::<Ext>()
                .expect("Q64 extension");
            let b = (b as &dyn Any)
                .downcast_ref::<Ext>()
                .expect("Q64 extension");
            sum += a.mul_unreduced(*b);
        }
        let mut result = F::zero();
        *(&mut result as &mut dyn Any)
            .downcast_mut::<Ext>()
            .expect("Q64 extension") = Ext::reduce_product(sum);
        result
    } else {
        F::dot_product(a, b)
    }
}

/// Evaluate `MLE(Pi^T lambda)(r)` by streaming the core selectors from `seed`.
/// The point uses Akita's little-endian bit order (`r[0]` binds the least
/// significant bit).
///
/// # Errors
///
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
    /// # Errors
    ///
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
    Stream(&'a mut Shake128Reader),
}

impl CoreSource<'_> {
    fn layer<'a>(
        &'a self,
        plan: &ProjectionPlan,
        layer: usize,
        reader: &'a mut Option<Shake128Reader>,
    ) -> LayerSelectors<'a> {
        match self {
            Self::Seed(seed) => LayerSelectors::Stream(reader.insert(TernaryCore::xof(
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
            ))),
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
    let mut reader = None;
    let mut bytes = Vec::new();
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
        let eq = eq_table_le(digit);

        let mut selectors = source.layer(plan, layer, &mut reader);
        next_boundary.clear();
        let mut tile = [F::zero(); TILE];
        for (group, weights) in boundary.chunks_exact(c_out).enumerate() {
            luts.rebuild(c_out, weights);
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
            match &mut selectors {
                LayerSelectors::Sampled(core) => {
                    let group_selectors = &core[group * group_bytes..][..group_bytes];
                    fold(&mut |start, dst| luts.contract(group_selectors, width, start, dst));
                }
                LayerSelectors::Stream(reader) => match &luts {
                    SelectorLuts::Limbs(luts) => {
                        limb_acc.resize(width, [0; 4]);
                        let kernel = Backend::best_available();
                        stream_batches(
                            reader,
                            &mut bytes,
                            &mut limb_acc,
                            luts,
                            |dst, bytes, stride, start, luts, first| {
                                accum_selector_limb_rows(
                                    kernel, dst, bytes, stride, start, luts, first,
                                );
                            },
                        );
                        fold(&mut |start, dst| {
                            for (slot, &sum) in dst.iter_mut().zip(&limb_acc[start..]) {
                                *slot = reduce_limbs(sum);
                            }
                        });
                    }
                    SelectorLuts::Field(luts) => {
                        field_acc.resize(width, F::zero());
                        stream_batches(
                            reader,
                            &mut bytes,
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
    let eq_lo = eq_table_le(lo);
    let eq_hi = eq_table_le(hi);
    let radix = plan.radices()[0];
    luts.rebuild(plan.widths()[0], &boundary);
    let value = match source.layer(plan, 0, &mut reader) {
        LayerSelectors::Sampled(core) => dot_tiles(&eq_lo, &eq_hi, |start, out| {
            luts.contract(core, radix, start, out)
        }),
        LayerSelectors::Stream(reader) => match luts {
            SelectorLuts::Limbs(luts) => {
                let mut acc = vec![[0; 4]; radix];
                let backend = Backend::best_available();
                stream_dot(
                    reader,
                    &mut bytes,
                    &mut acc,
                    &luts,
                    |columns, rows, stride, start, luts, first| {
                        accum_selector_limb_rows(
                            backend, columns, rows, stride, start, luts, first,
                        );
                    },
                    (&eq_lo, &eq_hi),
                    |columns, dst| {
                        for (slot, &sum) in dst.iter_mut().zip(columns) {
                            *slot = reduce_limbs(sum);
                        }
                    },
                )
            }
            SelectorLuts::Field(luts) => {
                let mut acc = vec![F::zero(); radix];
                stream_dot(
                    reader,
                    &mut bytes,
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

/// Read whole selector rows in SHAKE order. A batch updates every column
/// before the next read, so each column keeps its sum across all groups.
fn stream_batches<A: Send, L: Sync>(
    reader: &mut Shake128Reader,
    bytes: &mut Vec<u8>,
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool) + Sync,
) {
    stream_with_tail(
        reader,
        bytes,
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
    reader: &mut Shake128Reader,
    bytes: &mut Vec<u8>,
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool) + Sync,
    (eq_lo, eq_hi): (&[F], &[F]),
    decode: impl Fn(&[A], &mut [F]) + Sync,
) -> F {
    stream_with_tail(
        reader,
        bytes,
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
    reader: &mut Shake128Reader,
    bytes: &mut Vec<u8>,
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool) + Sync,
    finish: impl Fn(usize, &[A]) -> R + Sync,
    zero: impl Fn() -> R + Sync + Send,
    merge: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    let width = acc.len();
    bytes.resize(BATCH_ROWS.min(luts.len()) * width, 0);
    let batches = luts.chunks(BATCH_ROWS);
    let last = batches.len().saturating_sub(1);
    for (batch, luts) in batches.enumerate() {
        let rows = &mut bytes[..luts.len() * width];
        reader.read(rows);
        let update = |(tile, columns): (usize, &mut [A])| {
            add_rows(columns, rows, width, tile * TILE, luts, batch == 0);
            if batch == last {
                finish(tile, columns)
            } else {
                zero()
            }
        };
        #[cfg(feature = "parallel")]
        if width >= 4096 && rayon::current_num_threads() > 1 {
            let value = acc
                .par_chunks_mut(TILE)
                .enumerate()
                .with_min_len(4)
                .map(update)
                .reduce(&zero, &merge);
            if batch == last {
                return value;
            }
            continue;
        }
        let value = acc
            .chunks_mut(TILE)
            .enumerate()
            .map(update)
            .fold(zero(), &merge);
        if batch == last {
            return value;
        }
    }
    zero()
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
