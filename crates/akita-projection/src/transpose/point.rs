use akita_error::AkitaError;
use core::any::Any;
use core::ops::Range;
use jolt_field::{Ext2, Field, Prime64Offset59, Unreduced, Zero};

use super::check_eval_inputs;
use super::selectors::{
    accum_selector_field_rows, reduce_limbs, SelectorIndex, SelectorLuts, TILE,
};
use crate::core::{Projection, TernaryCore, PROJECTION_CHACHA_ROUNDS};
use crate::kernels::chacha::{fill_at, ChaChaScratch};
use crate::kernels::{accum_selector_limb_rows, Backend};
use crate::plan::ProjectionPlan;
use akita_algebra::EqPolynomial;
#[cfg(feature = "verifier-parallel")]
use rayon::prelude::*;

const BATCH_ROWS: usize = 16;

/// Largest selector byte count of an upper layer that streams in one pass.
const ONE_PASS_BYTES: usize = 64 * 1024;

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
/// This is the verifier's evaluator. It streams the selectors through the
/// portable kernels in every build, so the `simd` and `parallel` features,
/// which a prover dependency may turn on, leave the verifier's code path
/// unchanged. With `verifier-parallel`, which `akita-types`' `parallel` turns
/// on (the verifier's, the prover's and the CPU backend's `parallel` all turn
/// that on), Rayon workers take whole units of one tile and a run of rows;
/// the split changes neither the kernels nor the value. See the
/// [module documentation](crate::transpose) for the buffer bounds.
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
    check_eval_inputs(plan, lambda)?;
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
    let mut boundary = lambda.to_vec();
    let mut remaining = r;
    for layer in (1..plan.num_layers()).rev() {
        let radix = plan.radices()[layer];
        let c_out = plan.widths()[layer];
        let c_in = plan.widths()[layer - 1];
        let (rest, digit) = remaining.split_at(remaining.len() - radix.trailing_zeros() as usize);
        remaining = rest;
        let eq = EqPolynomial::evals(digit)?;
        let contraction = UpperLayer {
            groups: boundary.len() / c_out,
            rows: c_out.div_ceil(4),
            c_in,
            radix,
            eq: &eq,
        };
        boundary = match source.layer(plan, layer) {
            LayerSelectors::Sampled(core) => {
                contraction.contract_sampled(core, &boundary, c_out, &mut luts)
            }
            LayerSelectors::Stream(key) => {
                luts.rebuild(c_out, &boundary, SelectorIndex::Byte);
                contraction.stream(&key, &luts)
            }
        };
    }

    let (lo, hi) = remaining.split_at(remaining.len().min(TILE.trailing_zeros() as usize));
    let eq_lo = EqPolynomial::evals(lo)?;
    let eq_hi = EqPolynomial::evals(hi)?;
    let radix = plan.radices()[0];
    let c_out = plan.widths()[0];
    luts.rebuild(c_out, &boundary, SelectorIndex::Byte);
    let value = match source.layer(plan, 0) {
        LayerSelectors::Sampled(core) => dot_tiles(&eq_lo, &eq_hi, |start, out| {
            luts.contract(core, radix, start, out)
        }),
        LayerSelectors::Stream(key) => {
            let rows = boundary.len() / c_out * c_out.div_ceil(4);
            stream_layer_zero(&key, &luts, rows, radix, (&eq_lo, &eq_hi))
        }
    };
    Ok(value)
}

/// The contraction of one upper layer of every group: output `g·c_in + c` is
/// `Σ_d eq[d]·(Π_gᵀ b_g)[c·radix + d]` for group `g`'s boundary `b_g`, whose
/// `rows` four-output blocks each select over `c_in·radix` columns.
struct UpperLayer<'a, F> {
    groups: usize,
    rows: usize,
    c_in: usize,
    radix: usize,
    eq: &'a [F],
}

impl<F: Field + 'static> UpperLayer<'_, F> {
    fn width(&self) -> usize {
        self.c_in * self.radix
    }

    /// The contraction from the sampled `core`, one group at a time.
    fn contract_sampled(
        &self,
        core: &[u8],
        boundary: &[F],
        c_out: usize,
        luts: &mut SelectorLuts<F>,
    ) -> Vec<F> {
        let width = self.width();
        let group_bytes = self.rows * width;
        let mut next = Vec::with_capacity(self.groups * self.c_in);
        let mut tile = [F::zero(); TILE];
        for (group, weights) in boundary.chunks_exact(c_out).enumerate() {
            luts.rebuild(c_out, weights, SelectorIndex::Byte);
            let group_selectors = &core[group * group_bytes..][..group_bytes];
            next.extend((0..self.c_in).map(|channel| {
                let mut sum = F::zero();
                for (part, eq) in self.eq.chunks(TILE).enumerate() {
                    let tile = &mut tile[..eq.len()];
                    let start = channel * self.radix + part * TILE;
                    luts.contract(group_selectors, width, start, tile);
                    sum += dot_product(tile, eq);
                }
                sum
            }));
        }
        next
    }

    /// The contraction from the selectors streamed from `key`, with `luts`
    /// built over every group's boundary. A layer whose rows fit one tile and
    /// whose selectors take at most [`ONE_PASS_BYTES`] streams in one pass
    /// ([`Self::stream_one_pass`]). Otherwise a unit streams rows of one group
    /// ([`unit_rows`]) into one tile and adds its channels' partial sums.
    fn stream(&self, key: &[u8; 32], luts: &SelectorLuts<F>) -> Vec<F> {
        let width = self.width();
        if width <= TILE && self.groups * self.rows * width <= ONE_PASS_BYTES {
            return self.stream_one_pass(key, luts);
        }
        let tiles = width.div_ceil(TILE);
        let unit_rows = unit_rows(self.rows, tiles);
        let splits = self.rows.div_ceil(unit_rows);
        let outputs = self.groups * self.c_in;
        fold_units(
            self.groups * splits * tiles,
            || vec![F::zero(); outputs],
            |mut next, unit| {
                let (tile, split, group) =
                    (unit % tiles, unit / tiles % splits, unit / tiles / splits);
                let first_row = group * self.rows + split * unit_rows;
                let rows = first_row..first_row + unit_rows.min(self.rows - split * unit_rows);
                let start = tile * TILE;
                let mut values = [F::zero(); TILE];
                let values = &mut values[..TILE.min(width - start)];
                stream_tile(key, luts, rows, width, start, values);
                let end = start + values.len();
                for channel in start / self.radix..end.div_ceil(self.radix) {
                    let lo = start.max(channel * self.radix);
                    let hi = end.min((channel + 1) * self.radix);
                    let digit = lo - channel * self.radix;
                    next[group * self.c_in + channel] += dot_product(
                        &values[lo - start..hi - start],
                        &self.eq[digit..digit + hi - lo],
                    );
                }
                next
            },
            |mut next, other| {
                for (sum, partial) in next.iter_mut().zip(other) {
                    *sum += partial;
                }
                next
            },
        )
    }

    /// The contraction from one keystream over every group's selectors,
    /// decoding each group's rows into one tile. One pass covers whole
    /// ChaCha blocks, where a pass per row of a narrow layer would discard
    /// part of a block at each row's ends.
    fn stream_one_pass(&self, key: &[u8; 32], luts: &SelectorLuts<F>) -> Vec<F> {
        let width = self.width();
        let group_bytes = self.rows * width;
        let mut bytes = vec![0; self.groups * group_bytes];
        fill_at::<PROJECTION_CHACHA_ROUNDS>(
            Backend::Portable,
            key,
            0,
            &mut bytes,
            &mut ChaChaScratch::default(),
        );
        let mut sums = [[0; 4]; TILE];
        let mut values = [F::zero(); TILE];
        let (sums, values) = (&mut sums[..width], &mut values[..width]);
        let mut next = Vec::with_capacity(self.groups * self.c_in);
        for (group, selectors) in bytes.chunks_exact(group_bytes).enumerate() {
            let first_row = group * self.rows;
            decode_rows(
                luts,
                first_row..first_row + self.rows,
                selectors,
                width,
                (&mut *sums, &mut *values),
                true,
            );
            finish_rows(luts, sums, values);
            next.extend(
                values
                    .chunks_exact(self.radix)
                    .map(|channel| dot_product(channel, self.eq)),
            );
        }
        next
    }
}

/// Layer zero's value from the selectors streamed from `key`, whose `rows`
/// four-output blocks of every group each select over `radix` columns: the
/// sum over tiles `t` of `eq_hi[t]·⟨eq_lo, (Π₀ᵀb)[t]⟩`, one unit per tile and
/// run of [`unit_rows`] rows.
fn stream_layer_zero<F: Field + 'static>(
    key: &[u8; 32],
    luts: &SelectorLuts<F>,
    rows: usize,
    radix: usize,
    (eq_lo, eq_hi): (&[F], &[F]),
) -> F {
    let tiles = radix.div_ceil(TILE);
    let unit_rows = unit_rows(rows, tiles);
    fold_units(
        tiles * rows.div_ceil(unit_rows),
        F::zero,
        |sum, unit| {
            let (tile, split) = (unit % tiles, unit / tiles);
            let first_row = split * unit_rows;
            let start = tile * TILE;
            let mut values = [F::zero(); TILE];
            let values = &mut values[..eq_lo.len()];
            stream_tile(
                key,
                luts,
                first_row..rows.min(first_row + unit_rows),
                radix,
                start,
                values,
            );
            sum + dot_product(values, eq_lo) * eq_hi[tile]
        },
        |a, b| a + b,
    )
}

/// Rows a unit streams into its tile: every row, unless a layer has fewer
/// tiles than row batches, where each batch is a unit of its own. A split
/// tile decodes and contracts once per batch.
fn unit_rows(rows: usize, tiles: usize) -> usize {
    if tiles < rows.div_ceil(BATCH_ROWS) {
        BATCH_ROWS
    } else {
        rows
    }
}

/// Decode into `values` the sum over `rows` of a row-major selector matrix of
/// `width` columns, streamed from `key`, of each row's selectors through its
/// table in `luts`, for the columns from `start`. When the columns are whole
/// rows, one keystream pass covers a batch of rows.
fn stream_tile<F: Field + 'static>(
    key: &[u8; 32],
    luts: &SelectorLuts<F>,
    rows: Range<usize>,
    width: usize,
    start: usize,
    values: &mut [F],
) {
    let columns = values.len();
    let whole_rows = start == 0 && columns == width;
    let mut bytes = [0; BATCH_ROWS * TILE];
    let mut scratch = ChaChaScratch::default();
    let mut sums = [[0; 4]; TILE];
    let sums = &mut sums[..columns];
    for (index, first) in rows.clone().step_by(BATCH_ROWS).enumerate() {
        let batch = first..rows.end.min(first + BATCH_ROWS);
        let stride = if whole_rows {
            fill_at::<PROJECTION_CHACHA_ROUNDS>(
                Backend::Portable,
                key,
                (first * width) as u64,
                &mut bytes[..batch.len() * width],
                &mut scratch,
            );
            width
        } else {
            for (row, dst) in batch.clone().zip(bytes.chunks_mut(TILE)) {
                fill_at::<PROJECTION_CHACHA_ROUNDS>(
                    Backend::Portable,
                    key,
                    (row * width + start) as u64,
                    &mut dst[..columns],
                    &mut scratch,
                );
            }
            TILE
        };
        decode_rows(
            luts,
            batch,
            &bytes,
            stride,
            (&mut *sums, &mut *values),
            index == 0,
        );
    }
    finish_rows(luts, sums, values);
}

/// Add each of `rows` of `bytes`, `stride` apart, through its table in
/// `luts`: into the limb sums `sums` for limb tables, into `values`
/// otherwise; `first` starts the sums afresh.
fn decode_rows<F: Field + 'static>(
    luts: &SelectorLuts<F>,
    rows: Range<usize>,
    bytes: &[u8],
    stride: usize,
    (sums, values): (&mut [[u64; 4]], &mut [F]),
    first: bool,
) {
    match luts {
        SelectorLuts::Limbs(luts) => {
            accum_selector_limb_rows(
                Backend::Portable,
                sums,
                bytes,
                stride,
                0,
                &luts[rows],
                first,
            );
        }
        SelectorLuts::Field(luts) => {
            accum_selector_field_rows(values, bytes, stride, 0, &luts[rows], first);
        }
    }
}

/// Reduce the limb sums of [`decode_rows`] into `values`.
fn finish_rows<F: Field + 'static>(luts: &SelectorLuts<F>, sums: &[[u64; 4]], values: &mut [F]) {
    if let SelectorLuts::Limbs(_) = luts {
        reduce_limbs(sums, values);
    }
}

/// Fold `step` over `0..count` from `zero` and merge the partial folds:
/// across Rayon workers with `verifier-parallel`, on the calling thread
/// otherwise. Every fold of this evaluator adds field elements, so the
/// split leaves the value unchanged.
fn fold_units<R: Send>(
    count: usize,
    zero: impl Fn() -> R + Sync + Send,
    step: impl Fn(R, usize) -> R + Sync + Send,
    #[cfg_attr(
        not(feature = "verifier-parallel"),
        expect(unused_variables, reason = "only parallel folds merge")
    )]
    merge: impl Fn(R, R) -> R + Sync + Send,
) -> R {
    #[cfg(feature = "verifier-parallel")]
    let folded = (0..count)
        .into_par_iter()
        .fold(&zero, &step)
        .reduce(&zero, merge);
    #[cfg(not(feature = "verifier-parallel"))]
    let folded = (0..count).fold(zero(), step);
    folded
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
