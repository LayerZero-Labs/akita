//! NEON kernels over packed tiles for tiled exact signed-`i16` products.
//!
//! A packed tile interleaves columns by groups of four NTT lanes: the four
//! lanes `4j..4j + 4` of column `m` (and, on the matrix side, of each limb of
//! that column) sit next to those of column `m + 1`, so one dot product over a
//! column group streams contiguous vectors.

use crate::ntt::neon;
use crate::ntt::prime::MontCoeff;

use super::{CrtNttParamSet, CyclotomicCrtNtt};

impl<const K: usize, const D: usize> CyclotomicCrtNtt<i32, K, D> {
    /// Transform centered `i16` coefficients into the negacyclic NTT of CRT
    /// prime `limb` and store the centered residues (`|x| <= p/2`) of lanes
    /// `4j..4j + 4` at `dst_packed + j * dst_vec_stride`.
    ///
    /// # Safety
    ///
    /// `D >= 32`, `limb < K`, and `dst_packed` must be valid for
    /// `(D / 4 - 1) * dst_vec_stride + 4` writable elements.
    #[inline]
    pub unsafe fn forward_ntt_centered_i16_limb_centered_packed(
        dst_packed: *mut MontCoeff<i32>,
        dst_vec_stride: usize,
        coefficients: &[i16; D],
        limb: usize,
        params: &CrtNttParamSet<i32, K, D>,
    ) {
        neon::forward_ntt_centered_i16_i32_centered_packed(
            dst_packed,
            dst_vec_stride,
            coefficients,
            params.primes[limb],
            &params.twiddles[limb],
        );
    }

    /// For each block `b`, add to limb `l`, lane `i` of `acc_ptrs[b]` the
    /// Montgomery product sum over `m < count` of matrix column `m`, limb `l`
    /// of `lhs_base` with column `m` of `rhs_bases[b]`, modulo CRT prime
    /// `prime_idx`. `lhs_base` is a packed tile of `cols_per_group` columns
    /// with `limb_count` limbs each; `rhs_bases[b]` one of `cols_per_group`
    /// columns.
    ///
    /// # Safety
    ///
    /// `count <= cols_per_group`, `count <= 20`, `D % 4 == 0`,
    /// `prime_idx < K` and `acc_ptrs.len() == rhs_bases.len()`. `lhs_base` and
    /// every `rhs_bases[b]` must be readable for their packed tiles and hold
    /// centered residues (`|x| <= p/2`); the `acc_ptrs[b]` must be mutually
    /// disjoint and writable for `limb_count * D` elements.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "prover-only kernel entry takes raw tile pointers and their geometry"
    )]
    pub unsafe fn pointwise_dot_acc_limb_packed_blocks(
        acc_ptrs: &[*mut MontCoeff<i32>],
        lhs_base: *const MontCoeff<i32>,
        rhs_bases: &[*const MontCoeff<i32>],
        count: usize,
        cols_per_group: usize,
        limb_count: usize,
        prime_idx: usize,
        params: &CrtNttParamSet<i32, K, D>,
    ) {
        let prime = params.primes[prime_idx];
        // SAFETY: `MontCoeff<i32>` is `#[repr(transparent)]` over `i32`, so the
        // pointer slices have identical layout.
        let acc_i32 =
            std::slice::from_raw_parts(acc_ptrs.as_ptr().cast::<*mut i32>(), acc_ptrs.len());
        let rhs_i32 =
            std::slice::from_raw_parts(rhs_bases.as_ptr().cast::<*const i32>(), rhs_bases.len());
        neon::pointwise_dot_acc_i32_packed_limbs(
            acc_i32,
            lhs_base.cast::<i32>(),
            rhs_i32,
            count,
            cols_per_group,
            limb_count,
            D,
            prime.p,
            prime.pinv,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::tables::{Q32_NUM_PRIMES, Q32_PRIMES};
    use crate::ntt::NttKernelPlan;

    type Params<const D: usize> = CrtNttParamSet<i32, Q32_NUM_PRIMES, D>;

    fn packed_transform_matches_portable_transform<const D: usize>() {
        let params = Params::<D>::new(Q32_PRIMES);
        let mut portable = params.clone();
        portable.kernel_plan = NttKernelPlan::SCALAR;
        let (cols_per_group, num_j_vecs, vec_stride) = (20usize, D / 4, 80usize);
        let patterns: [[i16; D]; 5] = [
            [0; D],
            [i16::MAX; D],
            [i16::MIN; D],
            std::array::from_fn(|i| if i % 2 == 0 { 8192 } else { -8192 }),
            std::array::from_fn(|i| ((i as i32 * 257 - 113) % 16385 - 8192) as i16),
        ];
        let sentinel = MontCoeff::from_raw(0x55aa_55aa_u32 as i32);
        for (pattern, coefficients) in patterns.iter().enumerate() {
            let reference = CyclotomicCrtNtt::from_centered_coefficients(
                &coefficients.map(i128::from),
                &portable,
            );
            for limb in 0..Q32_NUM_PRIMES {
                let prime = params.primes[limb];
                let col = (pattern * 3 + limb) % cols_per_group;
                let mut packed = vec![sentinel; num_j_vecs * vec_stride];
                // SAFETY: `packed` holds `num_j_vecs * vec_stride` elements and
                // `col < cols_per_group`.
                unsafe {
                    CyclotomicCrtNtt::forward_ntt_centered_i16_limb_centered_packed(
                        packed.as_mut_ptr().add(col * 4),
                        vec_stride,
                        coefficients,
                        limb,
                        &params,
                    );
                }
                for (index, value) in packed.iter().enumerate() {
                    let (j_vec, m, lane) = (index / vec_stride, index % vec_stride / 4, index % 4);
                    let expected = if m == col {
                        prime.center(reference.limbs[limb][j_vec * 4 + lane].raw())
                    } else {
                        sentinel.raw()
                    };
                    assert_eq!(value.raw(), expected, "D={D} pattern={pattern} limb={limb}");
                }
            }
        }
    }

    #[test]
    fn packed_transform_matches_portable_transform_at_every_degree() {
        packed_transform_matches_portable_transform::<32>();
        packed_transform_matches_portable_transform::<64>();
        packed_transform_matches_portable_transform::<128>();
        packed_transform_matches_portable_transform::<1024>();
    }

    #[test]
    fn packed_dot_matches_wide_integer_reference() {
        const D: usize = 32;
        let params = Params::<D>::new(Q32_PRIMES);
        let num_j_vecs = D / 4;
        for prime_idx in 0..Q32_NUM_PRIMES {
            let prime = params.primes[prime_idx];
            let (half, p) = (prime.p / 2, i128::from(prime.p));
            let inv_r = i128::from(prime.to_canonical(MontCoeff::from_raw(1)));
            for limb_count in [2usize, 3, 5] {
                for count in [1usize, 5, 10, 15, 18, 20] {
                    let cols_per_group = count.max(5);
                    let (lhs_stride, rhs_stride) =
                        (cols_per_group * limb_count * 4, cols_per_group * 4);
                    for blocks in [1usize, 2, 3, 5, 8] {
                        let lhs: Vec<_> = (0..num_j_vecs * lhs_stride)
                            .map(|idx| {
                                let (j_vec, rem) = (idx / lhs_stride, idx % lhs_stride);
                                let (ml, lane) = (rem / 4, rem % 4);
                                let (m, limb, i) =
                                    (ml / limb_count, ml % limb_count, j_vec * 4 + lane);
                                MontCoeff::from_raw(match (limb + m + i) % 4 {
                                    0 => half,
                                    1 => -half,
                                    2 => half - m as i32 - limb as i32,
                                    _ => -(half - i as i32),
                                })
                            })
                            .collect();
                        let rhs: Vec<_> = (0..blocks * num_j_vecs * rhs_stride)
                            .map(|idx| {
                                let (b, rem) = (
                                    idx / (num_j_vecs * rhs_stride),
                                    idx % (num_j_vecs * rhs_stride),
                                );
                                let (j_vec, r2) = (rem / rhs_stride, rem % rhs_stride);
                                let (m, i) = (r2 / 4, j_vec * 4 + r2 % 4);
                                MontCoeff::from_raw(if (b + m + i) % 2 == 0 { half } else { -half })
                            })
                            .collect();
                        let mut acc: Vec<_> = (0..blocks * limb_count * D)
                            .map(|idx| {
                                let (b, rem) = (idx / (limb_count * D), idx % (limb_count * D));
                                let (limb, i) = (rem / D, rem % D);
                                MontCoeff::from_raw(if (b + limb + i) % 2 == 0 {
                                    prime.p - 1
                                } else {
                                    ((i + limb * 17) as i32 * 137) % prime.p
                                })
                            })
                            .collect();
                        let initial = acc.clone();
                        let acc_ptrs: Vec<_> = (0..blocks)
                            .map(|b| acc[b * limb_count * D..].as_mut_ptr())
                            .collect();
                        let rhs_ptrs: Vec<_> = (0..blocks)
                            .map(|b| rhs[b * num_j_vecs * rhs_stride..].as_ptr())
                            .collect();
                        // SAFETY: disjoint slices sized for the packed layout.
                        unsafe {
                            CyclotomicCrtNtt::pointwise_dot_acc_limb_packed_blocks(
                                &acc_ptrs,
                                lhs.as_ptr(),
                                &rhs_ptrs,
                                count,
                                cols_per_group,
                                limb_count,
                                prime_idx,
                                &params,
                            );
                        }
                        for (a_idx, value) in acc.iter().enumerate() {
                            let (b, rem) = (a_idx / (limb_count * D), a_idx % (limb_count * D));
                            let (limb, i) = (rem / D, rem % D);
                            let (j_vec, lane) = (i / 4, i % 4);
                            let sum: i128 = (0..count)
                                .map(|m| {
                                    let l = lhs
                                        [j_vec * lhs_stride + (m * limb_count + limb) * 4 + lane]
                                        .raw();
                                    let r = rhs[b * num_j_vecs * rhs_stride
                                        + j_vec * rhs_stride
                                        + m * 4
                                        + lane]
                                        .raw();
                                    i128::from(l) * i128::from(r)
                                })
                                .sum();
                            let expected = (i128::from(initial[a_idx].raw())
                                + (sum.rem_euclid(p) * inv_r).rem_euclid(p))
                            .rem_euclid(p);
                            assert_eq!(i128::from(value.raw()).rem_euclid(p), expected);
                        }
                    }
                }
            }
        }
    }
}
