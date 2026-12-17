//! Tiled exact signed-`i16` commitment of one setup row on aarch64.
//!
//! The setup row is split into balanced limbs ([`LimbSplit`]) whose exact
//! products with balanced digits fit the two Q32 CRT primes. Its transforms
//! are stored per tile of `pos_tile` ring positions as
//! `[prime][j_vec][column][limb][4]`, so the NEON dot kernel streams each tile
//! once for up to [`BLOCK_TILE`] blocks, reducing after at most
//! [`MAX_CENTERED_LAZY_PRODUCTS`] centered products.

use super::super::prepared::ErasedCpuNttCache;
use super::super::CpuPreparedSetup;
use crate::sources::block_digits::{DigitShape, I16Rows};
use akita_algebra::ntt::crt::CrtCapacity;
use akita_algebra::ntt::prime::I32_LAZY_DOT_BATCH;
use akita_algebra::ntt::tables::{Q32_MAX_RING_D, Q32_NUM_PRIMES, Q32_PRIMES};
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, MontCoeff};
use akita_error::AkitaError;
use akita_params::field_modulus;
use akita_types::ntt_cache::LimbSplit;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;
use std::sync::Arc;

const BLOCK_TILE: usize = 8;
// `20 * (p/2)^2 + 2^31 * p < i64::MAX` for `p < 2^30`.
const MAX_CENTERED_LAZY_PRODUCTS: usize = 20;

/// Identity of a tiled matrix in [`CpuPreparedSetup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::arithmetic) struct TiledI16Key {
    ring_d: usize,
    row_width: usize,
    num_digits: usize,
    rhs_abs_bound: u64,
}

pub(super) struct TiledLimbMatrix<const D: usize> {
    params: CrtNttParamSet<i32, Q32_NUM_PRIMES, D>,
    split: LimbSplit,
    num_pos: usize,
    pos_tile: usize,
    num_digits: usize,
    data: Vec<MontCoeff<i32>>,
}

impl<const D: usize> TiledLimbMatrix<D> {
    fn cols_per_group(&self) -> usize {
        self.pos_tile * self.num_digits
    }

    fn prime_stride(&self) -> usize {
        D / 4 * self.cols_per_group() * self.split.count() * 4
    }

    fn build<F: Field + CanonicalEncoding>(
        entries: &[CyclotomicRing<F, D>],
        num_digits: usize,
        split: LimbSplit,
    ) -> Self {
        let num_pos = entries.len() / num_digits;
        let mut matrix = Self {
            params: CrtNttParamSet::new(Q32_PRIMES),
            split,
            num_pos,
            pos_tile: (MAX_CENTERED_LAZY_PRODUCTS / num_digits).max(1),
            num_digits,
            data: Vec::new(),
        };
        let (pos_tile, prime_stride) = (matrix.pos_tile, matrix.prime_stride());
        let limb_stride = split.count() * 4;
        let vec_stride = matrix.cols_per_group() * limb_stride;
        let group_stride = Q32_NUM_PRIMES * prime_stride;
        let mut data = vec![MontCoeff::from_raw(0); num_pos.div_ceil(pos_tile) * group_stride];
        let params = &matrix.params;
        cfg_chunks_mut!(data, group_stride)
            .enumerate()
            .for_each(|(pg, group)| {
                let mut low = [0i128; D];
                let columns =
                    pg * pos_tile * num_digits..((pg + 1) * pos_tile).min(num_pos) * num_digits;
                for (col_in_group, entry) in entries[columns].iter().enumerate() {
                    let mut rest = entry.centered_coefficients_i128();
                    for limb in 0..split.count() {
                        let value = if limb + 1 < split.count() {
                            split.take_low_limb(&mut rest, &mut low);
                            &low
                        } else {
                            &rest
                        };
                        let ntt = CyclotomicCrtNtt::from_centered_coefficients(value, params);
                        for (k, (src, prime)) in ntt.limbs.iter().zip(params.primes).enumerate() {
                            let base = k * prime_stride + col_in_group * limb_stride + limb * 4;
                            for (j_vec, lanes) in src.chunks_exact(4).enumerate() {
                                let dst = base + j_vec * vec_stride;
                                for (slot, lane) in group[dst..dst + 4].iter_mut().zip(lanes) {
                                    *slot = MontCoeff::from_raw(prime.center(lane.raw()));
                                }
                            }
                        }
                    }
                }
            });
        matrix.data = data;
        matrix
    }

    /// Commitment rows of `block_ranges` against this matrix row.
    pub(super) fn commit_rows<F, S>(
        &self,
        source: &S,
        block_ranges: &[Range<usize>],
        shape: DigitShape,
    ) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        S: I16Rows<D>,
    {
        let (num_digits, limb_count) = (self.num_digits, self.split.count());
        let (pos_tile, cols_per_group, prime_stride) =
            (self.pos_tile, self.cols_per_group(), self.prime_stride());
        let group_stride = Q32_NUM_PRIMES * prime_stride;
        let rhs_vec_stride = cols_per_group * 4;
        let rhs_block_stride = D / 4 * rhs_vec_stride;
        let acc_block_stride = limb_count * D;

        let active_blocks: Vec<(usize, Range<usize>)> = block_ranges
            .iter()
            .cloned()
            .enumerate()
            .filter(|(_, range)| !range.is_empty())
            .collect();
        let mut out = vec![vec![CyclotomicRing::<F, D>::zero()]; block_ranges.len()];
        if active_blocks.is_empty() {
            return Ok(out);
        }
        #[cfg(feature = "parallel")]
        let num_groups = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "parallel"))]
        let num_groups = 1usize;
        let weights: Vec<F> = (1..limb_count)
            .map(|limb| F::pow2(self.split.bits() as usize * limb))
            .collect();

        let run_group = |group: &[(usize, Range<usize>)]| {
            let group_len = group.len();
            let max_pos = group.iter().map(|(_, r)| r.len()).max().unwrap_or(0);
            if max_pos > self.num_pos {
                return Err(AkitaError::InvalidSize {
                    expected: self.num_pos * num_digits,
                    actual: max_pos * num_digits,
                });
            }
            // `((k * group_len + b) * limb_count + limb) * D`: a block's limbs
            // are contiguous for the multi-limb dot kernel.
            let mut acc =
                vec![MontCoeff::from_raw(0); Q32_NUM_PRIMES * group_len * acc_block_stride];
            // `[k][bi][j_vec][m][4]`.
            let mut rhs_tile =
                vec![MontCoeff::from_raw(0); Q32_NUM_PRIMES * BLOCK_TILE * rhs_block_stride];
            let mut scratch = source.i16_scratch(shape, pos_tile);
            let mut active_in_pg: Vec<(usize, usize)> = Vec::with_capacity(group_len);

            for pg in 0..max_pos.div_ceil(pos_tile) {
                let pos_start = pg * pos_tile;
                let pg_len = (pos_start + pos_tile).min(max_pos) - pos_start;
                active_in_pg.clear();
                active_in_pg.extend(group.iter().enumerate().filter_map(|(b, (_, range))| {
                    let avail = range.len().saturating_sub(pos_start).min(pg_len);
                    (avail > 0).then_some((b, avail))
                }));

                for chunk in active_in_pg.chunks(BLOCK_TILE) {
                    for (bi, &(b, avail)) in chunk.iter().enumerate() {
                        let ring_start = group[b].1.start + pos_start;
                        let rows =
                            source.i16_rows(ring_start..ring_start + avail, shape, &mut scratch)?;
                        for k in 0..Q32_NUM_PRIMES {
                            let rhs_dst = &mut rhs_tile[(k * BLOCK_TILE + bi) * rhs_block_stride..];
                            for (m, digits) in rows[..avail * num_digits].iter().enumerate() {
                                // SAFETY: `rhs_dst` holds `D / 4 * rhs_vec_stride`
                                // elements and `m < cols_per_group`, so every
                                // `m * 4 + j_vec * rhs_vec_stride .. +4` is in bounds.
                                unsafe {
                                    CyclotomicCrtNtt::forward_ntt_centered_i16_limb_centered_packed(
                                        rhs_dst.as_mut_ptr().add(m * 4),
                                        rhs_vec_stride,
                                        digits,
                                        k,
                                        &self.params,
                                    );
                                }
                            }
                        }
                    }

                    let first_avail = chunk[0].1;
                    let uniform = chunk.iter().all(|&(_, avail)| avail == first_avail);
                    for k in 0..Q32_NUM_PRIMES {
                        let lhs_base = self.data[pg * group_stride + k * prime_stride..].as_ptr();
                        let acc_prime = acc[k * group_len * acc_block_stride..].as_mut_ptr();
                        let mut rhs_bases = [std::ptr::null(); BLOCK_TILE];
                        for (bi, base) in rhs_bases.iter_mut().enumerate().take(chunk.len()) {
                            *base = rhs_tile[(k * BLOCK_TILE + bi) * rhs_block_stride..].as_ptr();
                        }
                        let run_blocks = |accs: &[*mut MontCoeff<i32>],
                                          rhss: &[*const MontCoeff<i32>],
                                          avail: usize| {
                            // SAFETY: the tile and every `rhss` hold `cols_per_group`
                            // centered packed columns, `avail * num_digits <=
                            // cols_per_group <= 20`, and the `accs` are disjoint
                            // `limb_count * D` slices of `acc`.
                            unsafe {
                                CyclotomicCrtNtt::pointwise_dot_acc_limb_packed_blocks(
                                    accs,
                                    lhs_base,
                                    rhss,
                                    avail * num_digits,
                                    cols_per_group,
                                    limb_count,
                                    k,
                                    &self.params,
                                );
                            }
                        };
                        if uniform {
                            let mut acc_ptrs = [std::ptr::null_mut(); BLOCK_TILE];
                            for (ptr, &(b, _)) in acc_ptrs.iter_mut().zip(chunk) {
                                // SAFETY: `b < group_len`, and the `b` of a chunk are distinct.
                                *ptr = unsafe { acc_prime.add(b * acc_block_stride) };
                            }
                            run_blocks(
                                &acc_ptrs[..chunk.len()],
                                &rhs_bases[..chunk.len()],
                                first_avail,
                            );
                        } else {
                            for (&(b, avail), &rhs) in chunk.iter().zip(&rhs_bases) {
                                // SAFETY: `b < group_len`.
                                let acc_ptr = unsafe { acc_prime.add(b * acc_block_stride) };
                                run_blocks(&[acc_ptr], &[rhs], avail);
                            }
                        }
                    }
                }
            }

            let mut acc_ntt = CyclotomicCrtNtt::<i32, Q32_NUM_PRIMES, D>::zero();
            Ok(group
                .iter()
                .enumerate()
                .map(|(b, &(block, _))| {
                    let mut row = CyclotomicRing::<F, D>::zero();
                    for limb in 0..limb_count {
                        for (k, dst) in acc_ntt.limbs.iter_mut().enumerate() {
                            let start = ((k * group_len + b) * limb_count + limb) * D;
                            dst.copy_from_slice(&acc[start..start + D]);
                        }
                        let limb_ring = acc_ntt.to_ring::<F>(&self.params);
                        match limb.checked_sub(1) {
                            None => row = limb_ring,
                            Some(weight) => {
                                limb_ring.scale_accumulate_into(&mut row, weights[weight])
                            }
                        }
                    }
                    (block, row)
                })
                .collect::<Vec<_>>())
        };

        let rows: Vec<Vec<(usize, CyclotomicRing<F, D>)>> =
            cfg_chunks!(active_blocks, active_blocks.len().div_ceil(num_groups))
                .map(run_group)
                .collect::<Result<_, _>>()?;
        for (block, row) in rows.into_iter().flatten() {
            out[block][0] = row;
        }
        Ok(out)
    }
}

impl<F: Field + CanonicalEncoding> CpuPreparedSetup<F> {
    /// Tiled form of the first setup row's `row_width` columns, or `None` when
    /// the shape has none.
    pub(super) fn tiled_i16_matrix<const D: usize>(
        &self,
        row_width: usize,
        num_digits: usize,
        rhs_abs_bound: u64,
    ) -> Result<Option<Arc<TiledLimbMatrix<D>>>, AkitaError> {
        if !(32..=Q32_MAX_RING_D).contains(&D)
            || !(1..=I32_LAZY_DOT_BATCH).contains(&num_digits)
            || !row_width.is_multiple_of(num_digits)
        {
            return Ok(None);
        }
        let Ok(modulus) = field_modulus::<F>() else {
            return Ok(None);
        };
        let capacity = CrtCapacity::from_prime_moduli(Q32_PRIMES.map(|prime| prime.p as u128));
        let Some(split) = LimbSplit::fitting(
            u128::BITS - modulus.leading_zeros(),
            &capacity,
            D,
            row_width,
            rhs_abs_bound,
        ) else {
            return Ok(None);
        };
        let key = TiledI16Key {
            ring_d: D,
            row_width,
            num_digits,
            rhs_abs_bound,
        };
        let slot = crate::cache::get_or_build(
            &self.tiled_i16,
            "tiled i16 cache lock poisoned",
            |cache| cache.get(&key).cloned(),
            || {
                let row = self.expanded.shared_matrix().ring_view::<D>(1, row_width)?;
                let matrix = TiledLimbMatrix::<D>::build(row.as_slice(), num_digits, split);
                Ok(ErasedCpuNttCache {
                    ring_d: D,
                    cache_bytes: std::mem::size_of_val(matrix.data.as_slice()),
                    cache: Arc::new(matrix),
                })
            },
            |cache, candidate| {
                cache.insert(key, candidate);
            },
        )?;
        Arc::clone(&slot.cache)
            .downcast::<TiledLimbMatrix<D>>()
            .map(Some)
            .map_err(|_| AkitaError::Internal("tiled i16 cache type mismatch".into()))
    }
}

#[cfg(test)]
mod tests;
