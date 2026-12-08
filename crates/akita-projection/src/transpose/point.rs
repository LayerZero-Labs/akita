use akita_error::AkitaError;
use jolt_field::Field;
use shake::digest::XofReader;
use shake::Shake128Reader;

use super::eq_table_le;
use super::selectors::{accum_selector_field_rows, reduce_limbs, SelectorLuts, TILE};
use crate::core::{Projection, TernaryCore};
use crate::kernels::{accum_selector_limb_rows, Backend};
use crate::plan::ProjectionPlan;

const BATCH_ROWS: usize = 8;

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
    let mut contracted = Vec::new();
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
        if matches!(selectors, LayerSelectors::Stream(_)) {
            bytes.resize(group_bytes, 0);
        }
        contracted.resize(width, F::zero());
        next_boundary.clear();
        for (group, weights) in boundary.chunks_exact(c_out).enumerate() {
            let group_selectors = match &mut selectors {
                LayerSelectors::Sampled(core) => &core[group * group_bytes..][..group_bytes],
                LayerSelectors::Stream(reader) => {
                    reader.read(&mut bytes);
                    &bytes
                }
            };
            luts.rebuild(c_out, weights);
            luts.contract(group_selectors, width, 0, &mut contracted);
            next_boundary.extend(
                contracted
                    .chunks_exact(radix)
                    .map(|channel| F::dot_product(channel, &eq)),
            );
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
                stream_batches(
                    reader,
                    &mut bytes,
                    &mut acc,
                    &luts,
                    |columns, rows, stride, start, luts, first| {
                        accum_selector_limb_rows(
                            backend, columns, rows, stride, start, luts, first,
                        );
                    },
                );
                dot_tiles(&eq_lo, &eq_hi, |start, out| {
                    let sums = &acc[start..][..out.len()];
                    for (slot, &sum) in out.iter_mut().zip(sums) {
                        *slot = reduce_limbs(sum);
                    }
                })
            }
            SelectorLuts::Field(luts) => {
                let mut acc = vec![F::zero(); radix];
                stream_batches(
                    reader,
                    &mut bytes,
                    &mut acc,
                    &luts,
                    accum_selector_field_rows,
                );
                dot_tiles(&eq_lo, &eq_hi, |start, out| {
                    out.copy_from_slice(&acc[start..][..out.len()]);
                })
            }
        },
    };
    Ok(value)
}

/// Read whole selector rows in SHAKE order. A batch updates every column
/// before the next read, so each column keeps its sum across all groups.
fn stream_batches<A, L>(
    reader: &mut impl XofReader,
    bytes: &mut Vec<u8>,
    acc: &mut [A],
    luts: &[L],
    add_rows: impl Fn(&mut [A], &[u8], usize, usize, &[L], bool),
) {
    let radix = acc.len();
    bytes.resize(BATCH_ROWS.min(luts.len()) * radix, 0);
    for (batch, luts) in luts.chunks(BATCH_ROWS).enumerate() {
        let rows = &mut bytes[..luts.len() * radix];
        reader.read(rows);
        for (tile, columns) in acc.chunks_mut(TILE).enumerate() {
            add_rows(columns, rows, radix, tile * TILE, luts, batch == 0);
        }
    }
}

fn dot_tiles<F: Field>(eq_lo: &[F], eq_hi: &[F], mut fill_tile: impl FnMut(usize, &mut [F])) -> F {
    let mut scratch = [F::zero(); TILE];
    let tile = &mut scratch[..eq_lo.len()];
    let mut total = F::zero();
    for (hi, &weight) in eq_hi.iter().enumerate() {
        fill_tile(hi * eq_lo.len(), tile);
        total += weight * F::dot_product(tile, eq_lo);
    }
    total
}
