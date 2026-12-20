//! Two rows of the degree-1024 inner commitment. Keep the entire dot in
//! signed double-width lanes and pay for one REDC per output, just before
//! the inverse transform. Only the flat commitment uses this layout.

use super::*;

mod simd;
#[cfg(test)]
mod tests;

const N: usize = 1024;
const WIDTH: usize = 2048;
const Q: i32 = 8_404_993;
const BATCH: usize = 16;
const STRIP: usize = 256;
const TILE: usize = 4;
// Only the final tile may end with an unpaired block.
const _: () = assert!(TILE.is_multiple_of(2));

pub(super) fn eligible<const D: usize>(
    matrix: &SinglePrimeMatrix<D>,
    blocks: &[Range<usize>],
    shape: DigitShape,
) -> bool {
    D == N
        && matrix.num_rows == 2
        && matrix.num_cols == WIDTH
        && matrix.params.primes[0].p == Q
        && shape.num_digits == 1
        && !blocks.is_empty()
        && blocks.iter().all(|b| b.len() == WIDTH)
        && matrix.params.small_prime_pointwise_dot_batch_size() > 1
        && simd::available()
}

// Each dot visits the two rows together for 16 adjacent slots. Keep
// all 16 columns of this panel contiguous instead of 4096 bytes apart.
#[repr(C, align(64))]
struct Panel([[[i32; 16]; 2]; BATCH]);

#[repr(C, align(64))]
struct Limb {
    data: [i32; N],
    _pad: [i32; 16],
}

type Acc = [[i64; N]; 2];

struct Scratch<T> {
    digits: T,
    rhs: [Vec<Limb>; 2],
}

struct Kernel<'a, S, const D: usize> {
    source: &'a S,
    shape: DigitShape,
    params: &'a CrtNttParamSet<i32, 1, D>,
    tables: simd::Tables,
    signed_lut: Option<DigitMontLut<i32, 1>>,
    negated: bool,
}

impl<S: I8Rows<D>, const D: usize> Kernel<'_, S, D> {
    // The bit transform stores four vectors per group. Lane j of vector k
    // holds frequency 4*j + k within that group. Pack the matrix in this
    // order once and scatter the sums back before the inverse, saving a
    // transpose for every input ring. Signed digits use the ordinary order.
    #[inline]
    fn frequency(&self, slot: usize) -> usize {
        if self.signed_lut.is_none() {
            const GROUP: usize = 4 * simd::LANES;
            let base = slot / GROUP * GROUP;
            base + 4 * (slot % simd::LANES) + (slot % GROUP) / simd::LANES
        } else {
            slot
        }
    }

    fn fill(
        &self,
        index: usize,
        block: &Range<usize>,
        col: usize,
        digits: &mut S::I8Scratch,
        dst: &mut [Limb],
    ) -> Result<bool, AkitaError> {
        let range = col..col + BATCH;
        let mut any = false;
        if self.negated {
            if let Some(words) = self.source.borrowed_negated_binary_u64(
                index,
                block.start,
                range.clone(),
                self.shape,
            ) {
                let (rings, tail) = words.as_chunks::<{ N / 64 }>();
                if !tail.is_empty() || rings.len() != BATCH {
                    return Err(AkitaError::InvalidInput("invalid packed bit extent".into()));
                }
                for (bits, out) in rings.iter().zip(dst) {
                    if bits.iter().all(|&w| w == 0) {
                        out.data.fill(0);
                    } else {
                        self.tables.packed(bits, &mut out.data);
                        any = true;
                    }
                }
                return Ok(any);
            }
        }

        let direct = if self.negated {
            self.source.i8_rows_negated_binary_01(
                index,
                block.start,
                range.clone(),
                self.shape,
                digits,
            )
        } else {
            None
        };
        let (planes, needs_negation) = match direct {
            Some(result) => (result?.0, false),
            None => (
                self.source
                    .i8_rows(index, block.start, range, self.shape, digits)?,
                self.negated,
            ),
        };
        if planes.len() != BATCH {
            return Err(AkitaError::InvalidInput("invalid digit plane count".into()));
        }
        let mut bits = [0i8; D];
        for (plane, out) in planes.iter().zip(dst) {
            let zero = if needs_negation {
                negate_binary_plane_or_zero(plane, &mut bits)?
            } else {
                is_zero_plane(plane)
            };
            if zero {
                out.data.fill(0);
                continue;
            }
            any = true;
            if let Some(lut) = &self.signed_lut {
                let mut limb = [MontCoeff::from_raw(0); D];
                lut.fill_ntt_limb::<false, D>(0, plane, self.params, &mut limb);
                for (d, x) in out.data.iter_mut().zip(limb) {
                    *d = x.raw();
                }
            } else {
                let src = if needs_negation { &bits } else { plane };
                self.tables.bytes(src, &mut out.data)?;
            }
        }
        Ok(any)
    }
}

// Dispatch happens on the caller before any parallel work. Isolate concurrent tests.
#[cfg(test)]
std::thread_local! {
    static COMMIT_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[tracing::instrument(skip_all, name = "rank_two::commit")]
pub(super) fn commit<F, S, const D: usize>(
    matrix: &SinglePrimeMatrix<D>,
    source: &S,
    blocks: &[Range<usize>],
    shape: DigitShape,
) -> Result<RingVec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I8Rows<D>,
{
    #[cfg(test)]
    COMMIT_ENTRIES.set(COMMIT_ENTRIES.get() + 1);

    let SinglePrimeStorage::RowMajor(entries) = &matrix.storage else {
        return Err(AkitaError::Internal("expected row-major matrix".into()));
    };
    if entries.len() != 2 * WIDTH || !eligible(matrix, blocks, shape) {
        return Err(AkitaError::Internal("invalid two-row kernel input".into()));
    }
    let count = checked::product([blocks.len(), 2])
        .ok_or_else(|| AkitaError::Internal("inner commitment row count overflow".into()))?;
    let params = &matrix.params;
    let binary = source.is_binary_01(shape);
    let negated = !binary && source.is_negated_binary(shape);
    let kernel = Kernel {
        source,
        shape,
        params,
        tables: simd::Tables::new(params),
        signed_lut: (!binary && !negated)
            .then(|| DigitMontLut::new_with_digit_bound(params, source.digit_abs_bound(shape))),
        negated,
    };
    let init = || Scratch {
        digits: source.i8_scratch(shape, BATCH),
        rhs: from_fn(|_| {
            (0..BATCH)
                .map(|_| Limb {
                    data: [0; N],
                    _pad: [0; 16],
                })
                .collect()
        }),
    };
    let mut accs = vec![[[0i64; N]; 2]; blocks.len()];
    let mut panels: Vec<Panel> = (0..STRIP / BATCH * (N / 16))
        .map(|_| Panel([[[0; 16]; 2]; BATCH]))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let mut serial = init();

    for start in (0..WIDTH).step_by(STRIP) {
        let pack = |(idx, panel): (usize, &mut Panel)| {
            let col = start + (idx / (N / 16)) * BATCH;
            let base = (idx % (N / 16)) * 16;
            for (j, pair) in panel.0.iter_mut().enumerate() {
                for (row, lanes) in pair.iter_mut().enumerate() {
                    let limb = &entries[row * WIDTH + col + j].limbs[0];
                    *lanes = from_fn(|i| limb[kernel.frequency(base + i)].raw());
                }
            }
        };
        #[cfg(feature = "parallel")]
        panels.par_iter_mut().enumerate().for_each(pack);
        #[cfg(not(feature = "parallel"))]
        panels.iter_mut().enumerate().for_each(pack);

        // Reuse each 128 KiB panel group for two successive pairs in L2.
        let apply = |scratch: &mut Scratch<S::I8Scratch>, (idx, tile): (usize, &mut [Acc])| {
            for (k, group) in panels.chunks_exact(N / 16).enumerate() {
                let col = start + k * BATCH;
                for (offset, pair) in tile.chunks_mut(2).enumerate() {
                    let first = idx * TILE + 2 * offset;
                    let mut live = false;
                    for (b, rhs) in scratch.rhs.iter_mut().enumerate() {
                        let i = first + b;
                        if let Some(block) = blocks.get(i) {
                            live |= kernel.fill(i, block, col, &mut scratch.digits, rhs)?;
                        } else {
                            for x in rhs {
                                x.data.fill(0);
                            }
                        }
                    }
                    if live {
                        kernel.tables.dot(pair, group, &scratch.rhs);
                    }
                }
            }
            Ok::<(), AkitaError>(())
        };
        #[cfg(feature = "parallel")]
        accs.par_chunks_mut(TILE)
            .enumerate()
            .try_for_each_init(init, apply)?;
        #[cfg(not(feature = "parallel"))]
        accs.chunks_mut(TILE)
            .enumerate()
            .try_for_each(|item| apply(&mut serial, item))?;
    }

    // The matrix has |x| < q. The bit transform has |y| < 8q and the
    // ordinary signed transform has |y| < q. Even after subtracting the
    // signed Montgomery correction, 2048*8*q^2 + 2^31*q < 2^61.
    // The high half can exceed q, so reduce it fully before the inverse.
    let finish = |idx: usize| -> [F; D] {
        let sums = &accs[idx / 2][idx % 2];
        let mut acc = CyclotomicCrtNtt::<i32, 1, D>::zero();
        for (slot, &sum) in sums.iter().enumerate() {
            let out = &mut acc.limbs[0][kernel.frequency(slot)];
            let t = (sum as i32).wrapping_mul(params.primes[0].pinv);
            let high = (sum - i64::from(t) * i64::from(Q)) >> 32;
            *out = MontCoeff::from_raw(high.rem_euclid(i64::from(Q)) as i32);
        }
        let ring: CyclotomicRing<F, D> = acc.to_ring(params);
        let ring = if negated { -ring } else { ring };
        *ring.coefficients()
    };
    #[cfg(feature = "parallel")]
    let flat: Vec<[F; D]> = (0..count).into_par_iter().map(finish).collect();
    #[cfg(not(feature = "parallel"))]
    let flat: Vec<[F; D]> = (0..count).map(finish).collect();
    RingVec::from_coeffs_with_ring_dim(flat.into_flattened(), D)
}
