//! Pass-fused field-switch rounds with an implicit batched-weight table.
//!
//! The batched weights never need storing. Before any binding, entry `x` of
//! the weight table is `L_0(eq(point, x))` for the F2-linear map
//! `L_0(v) = sum_m rows_m v_m` from the host field to F162. Binding the low
//! index bit at `r_k` maps `eq(point[k..], 2i)` and `eq(point[k..], 2i + 1)`
//! to `(1 + p_k) e` and `p_k e` with `e = eq(point[k + 1..], i)`, so, by
//! linearity, the bound table is `L_{k+1}(eq(point[k + 1..], .))` with
//! `L_{k+1}(x) = L_k((1 + p_k) x) + r_k L_k(x)`.
//!
//! [`bind_first_implicit`] and [`fold_round_implicit`] therefore keep only the
//! bound source table: each pass recomputes the weights it needs from the
//! map's byte tables and the equality factors of the remaining coordinates
//! (one 128-bit product and sixteen table reads per entry) instead of
//! writing a weight table and reading it back in the next round. That halves
//! the memory traffic and the allocations of [`bind_first`] and
//! [`fold_round`]. Every message, bound source entry and terminal value is
//! the same field element as theirs.
//!
//! [`bind_first`]: super::bind_first
//! [`fold_round`]: super::fold_round

use std::mem::MaybeUninit;

use akita_error::{checked, AkitaError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    accumulate, embed, ensure_available, equality, finish, mul128, mul162, row_weights, ByteMap,
    Source, SwitchField, F, H, LO_VARS,
};
#[cfg(feature = "parallel")]
use super::{merge_sums, BIND_CHUNK, KERNEL_BIND_CHUNK};

/// The batched-weight map `L_k` after `k` bindings, and the coordinates
/// `point[k..]` its equality argument still ranges over.
pub struct ImplicitWeights {
    images: [F; 128],
    map: ByteMap,
    rest: Vec<H>,
}

/// Equality factors of `rest`: entry `i` of its equality table is
/// `low[i & (low.len() - 1)] * high[i >> log2(low.len())]`.
struct Factors {
    low: Vec<H>,
    high: Vec<H>,
}

impl Factors {
    fn new(rest: &[H]) -> Result<Self, AkitaError> {
        let split = rest.len().min(LO_VARS);
        Ok(Self {
            low: equality(&rest[..split])?,
            high: equality(&rest[split..])?,
        })
    }

    /// The weight of entry `index` under `map`.
    #[inline(always)]
    fn weight(&self, map: &ByteMap, index: usize) -> F {
        let shift = self.low.len().trailing_zeros();
        map.apply(mul128(
            self.low[index & (self.low.len() - 1)],
            self.high[index >> shift],
        ))
    }
}

/// [`super::bind_first`] without the weight table: returns the half-length
/// bound source, the weights of the next round, and that round's constant and
/// quadratic coefficients.
pub fn bind_first_implicit(
    source: &[u128],
    point: &[H],
    batch_point: &[F],
    r: F,
) -> Result<(Vec<F>, ImplicitWeights, [F; 2]), AkitaError> {
    bind_with(Source::Logical(source), point, batch_point, r)
}

/// [`bind_first_implicit`] reading kernel order (see
/// [`super::bind_first_kernel`]).
pub fn bind_first_kernel_implicit(
    kernel: &[u128],
    columns: usize,
    point: &[H],
    batch_point: &[F],
    r: F,
) -> Result<(Vec<F>, ImplicitWeights, [F; 2]), AkitaError> {
    if !columns.is_power_of_two() || columns < 2 || columns > kernel.len() {
        return Err(AkitaError::InvalidInput(
            "kernel order needs a power-of-two column count of at least two".into(),
        ));
    }
    let source = Source::Kernel {
        kernel,
        columns,
        rows: kernel.len() / columns,
    };
    bind_with(source, point, batch_point, r)
}

fn bind_with(
    source: Source<'_>,
    point: &[H],
    batch_point: &[F],
    r: F,
) -> Result<(Vec<F>, ImplicitWeights, [F; 2]), AkitaError> {
    ensure_available()?;
    let len = source.len();
    if point.len() < 2 {
        return Err(AkitaError::InvalidPointDimension {
            expected: 2,
            actual: point.len(),
        });
    }
    let expected = checked::pow2(point.len())
        .ok_or_else(|| AkitaError::InvalidInput("field-switch domain size overflow".into()))?;
    if len != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: len,
        });
    }
    let rows = row_weights::<H>(batch_point)?;
    // L_1(e_m) = L_0((1 + p_0) e_m) + r L_0(e_m) with L_0(e_m) = rows_m.
    let scaled = (point[0] + H::ONE).basis_products();
    let images: [F; 128] = std::array::from_fn(|m| {
        let [lo, hi] = scaled[m].to_words();
        let bits = u128::from(lo) | (u128::from(hi) << 64);
        let mut value = r * rows[m];
        let mut rest = bits;
        while rest != 0 {
            value += rows[rest.trailing_zeros() as usize];
            rest &= rest - 1;
        }
        value
    });
    let weights = ImplicitWeights {
        images,
        map: ByteMap::new(&images),
        rest: point[1..].to_vec(),
    };
    let factors = Factors::new(&weights.rest)?;
    let half = len / 2;
    let mut a = Vec::with_capacity(half);
    #[cfg(feature = "parallel")]
    let sums = {
        // Kernel-order tasks first copy their rows into an L1-sized buffer.
        let chunk = match source {
            Source::Logical(_) => BIND_CHUNK,
            Source::Kernel { .. } => KERNEL_BIND_CHUNK,
        }
        .min(half);
        a.spare_capacity_mut()[..half]
            .par_chunks_mut(chunk)
            .enumerate()
            .map_init(Vec::new, |local, (index, out)| {
                let start = index * chunk;
                let carriers = match source {
                    Source::Logical(source) => &source[2 * start..2 * (start + out.len())],
                    Source::Kernel { .. } => {
                        local.resize(2 * out.len(), 0u128);
                        source.gather(2 * start, local);
                        &local[..]
                    }
                };
                // SAFETY: binding runs after `available()` (enforced above on
                // x86-64); chunks are even and `carriers` covers their pairs.
                unsafe { bind_chunk(carriers, start, &factors, &weights.map, r, out) }
            })
            .reduce(|| [[0u128; 6]; 2], merge_sums)
    };
    #[cfg(not(feature = "parallel"))]
    let sums = {
        let mut local = Vec::new();
        let carriers = match source {
            Source::Logical(source) => source,
            Source::Kernel { .. } => {
                local.resize(len, 0u128);
                source.gather(0, &mut local);
                &local[..]
            }
        };
        // SAFETY: as above, with one even chunk covering every output.
        unsafe {
            bind_chunk(
                carriers,
                0,
                &factors,
                &weights.map,
                r,
                &mut a.spare_capacity_mut()[..half],
            )
        }
    };
    // SAFETY: the chunks partition the first `half` slots and `bind_chunk`
    // wrote every slot of its chunk.
    unsafe { a.set_len(half) };
    Ok((a, weights, sums.map(finish)))
}

/// Write one chunk of the bound source and return its pair sums.
///
/// # Safety
///
/// The caller must have checked `available()`. `out` has even length;
/// `carriers` holds the chunk's carriers in logical order, twice that length.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn bind_chunk(
    carriers: &[u128],
    start: usize,
    factors: &Factors,
    map: &ByteMap,
    r: F,
    out: &mut [MaybeUninit<F>],
) -> [[u128; 6]; 2] {
    let mut sums = [[0u128; 6]; 2];
    let mut previous = (F::ZERO, F::ZERO);
    for (offset, (a, pair)) in out.iter_mut().zip(carriers.chunks_exact(2)).enumerate() {
        let bound_b = factors.weight(map, start + offset);
        let (even, odd) = (pair[0], pair[1]);
        let difference = even ^ odd;
        let mut bound_a = embed(even);
        if difference != 0 {
            bound_a += mul162(r, embed(difference));
        }
        a.write(bound_a);
        if offset % 2 == 0 {
            previous = (bound_a, bound_b);
        } else {
            accumulate(&mut sums[0], previous.0, previous.1);
            accumulate(&mut sums[1], previous.0 + bound_a, previous.1 + bound_b);
        }
    }
    sums
}

/// Bind the low variable of the source table `a` at `r` into `out_a`, advance
/// `weights` past it, and return the next round's constant and quadratic
/// coefficients, as [`super::fold_round`] does for an explicit weight table.
///
/// `a` has a power-of-two length of at least four, `2^k` for the `k`
/// coordinates `weights` still ranges over. `out_a` is cleared and refilled,
/// keeping its allocation.
pub fn fold_round_implicit(
    a: &[F],
    weights: &mut ImplicitWeights,
    r: F,
    out_a: &mut Vec<F>,
) -> Result<[F; 2], AkitaError> {
    ensure_available()?;
    if a.len() < 4
        || !a.len().is_power_of_two()
        || weights.rest.len() != a.len().trailing_zeros() as usize
    {
        return Err(AkitaError::InvalidInput(
            "field-switch round table needs a power-of-two length >= 4 matching its weights".into(),
        ));
    }
    // L_{k+1}(e_m) = L_k((1 + p_k) e_m) + r L_k(e_m).
    let scaled = (weights.rest[0] + H::ONE).basis_products();
    let images: [F; 128] =
        std::array::from_fn(|m| weights.map.apply(scaled[m]) + r * weights.images[m]);
    weights.images = images;
    weights.map = ByteMap::new(&images);
    weights.rest.remove(0);
    let factors = Factors::new(&weights.rest)?;
    let map = &weights.map;
    let half = a.len() / 2;
    out_a.clear();
    out_a.reserve(half);
    #[cfg(feature = "parallel")]
    let sums = {
        let chunk = BIND_CHUNK.min(half);
        out_a.spare_capacity_mut()[..half]
            .par_chunks_mut(chunk)
            .zip(a.par_chunks(2 * chunk))
            .enumerate()
            .map(|(index, (out, a))| {
                // SAFETY: folding runs after `available()` (enforced above on
                // x86-64); every chunk is even with inputs of twice its length.
                unsafe { fold_chunk(a, r, index * chunk, &factors, map, out) }
            })
            .reduce(|| [[0u128; 6]; 2], merge_sums)
    };
    #[cfg(not(feature = "parallel"))]
    // SAFETY: as above, with a single even chunk.
    let sums = unsafe {
        fold_chunk(
            a,
            r,
            0,
            &factors,
            map,
            &mut out_a.spare_capacity_mut()[..half],
        )
    };
    // SAFETY: the chunks partition the first `half` slots and `fold_chunk`
    // wrote every slot of its chunk.
    unsafe { out_a.set_len(half) };
    Ok(sums.map(finish))
}

/// # Safety
///
/// The caller must have checked `available()`. `a` has twice the (even)
/// output length; `start` is the chunk's first output index.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    target_feature(enable = "aes")
)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "pclmulqdq,avx512f,avx512bw,avx512vbmi,gfni")
)]
unsafe fn fold_chunk(
    a: &[F],
    r: F,
    start: usize,
    factors: &Factors,
    map: &ByteMap,
    out: &mut [MaybeUninit<F>],
) -> [[u128; 6]; 2] {
    let mut sums = [[0u128; 6]; 2];
    for (i, (out, a)) in out.chunks_exact_mut(2).zip(a.chunks_exact(4)).enumerate() {
        let a0 = a[0] + mul162(r, a[0] + a[1]);
        let a1 = a[2] + mul162(r, a[2] + a[3]);
        out[0].write(a0);
        out[1].write(a1);
        let index = start + 2 * i;
        let b0 = factors.weight(map, index);
        let b1 = factors.weight(map, index + 1);
        accumulate(&mut sums[0], a0, b0);
        accumulate(&mut sums[1], a0 + a1, b0 + b1);
    }
    sums
}
