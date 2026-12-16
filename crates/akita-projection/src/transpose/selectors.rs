use core::any::{Any, TypeId};
use jolt_field::{Ext2, Field, Prime128Offset6A23801F, Prime64Offset59, PseudoMersenne, Ring};

use crate::core::SELECTOR_BASE3_INDEX;
use crate::kernels::{accum_selector_limb_rows, Backend, SelectorLimbLut};

pub(super) const TILE: usize = 256;

type Q64Ext2 = Ext2<Prime64Offset59>;

#[derive(Clone, Copy)]
pub(super) enum SelectorIndex {
    Byte,
    Base3,
}

pub(super) enum SelectorLuts<F: Field + 'static> {
    Field(Vec<[F; 256]>),
    Limbs(Vec<SelectorLimbLut>),
}

impl<F: Field + 'static> SelectorLuts<F> {
    pub(super) fn new() -> Self {
        let field = TypeId::of::<F>();
        if field == TypeId::of::<Prime128Offset6A23801F>()
            || field == TypeId::of::<Prime64Offset59>()
            || field == TypeId::of::<Q64Ext2>()
        {
            Self::Limbs(Vec::new())
        } else {
            Self::Field(Vec::new())
        }
    }

    /// Build a table for each four-output block of each group in the boundary.
    /// The final block of each group is padded with zero coefficients.
    pub(super) fn rebuild(&mut self, c_out: usize, boundary: &[F], index: SelectorIndex) {
        let count = (boundary.len() / c_out) * c_out.div_ceil(4);
        let blocks = boundary
            .chunks_exact(c_out)
            .flat_map(|group| group.chunks(4));
        if let Self::Limbs(luts) = self {
            luts.resize_with(count, || [[0; 4]; 256]);
            let built = blocks.clone().zip(luts).try_for_each(|(block, lut)| {
                let field = TypeId::of::<F>();
                if field == TypeId::of::<Prime128Offset6A23801F>() {
                    build_limb_lut(lut, index, block, |value: Prime128Offset6A23801F| {
                        let canonical = value.to_canonical_u128();
                        core::array::from_fn(|j| (canonical >> (32 * j)) as u32)
                    })
                } else if field == TypeId::of::<Prime64Offset59>() {
                    build_limb_lut(lut, index, block, |value: Prime64Offset59| {
                        let [lo, hi] = encode_q64(value);
                        [lo, hi, 0, 0]
                    })
                } else {
                    build_limb_lut(lut, index, block, |value: Q64Ext2| {
                        let [a0, a1] = encode_q64(value.c0());
                        let [b0, b1] = encode_q64(value.c1());
                        [a0, a1, b0, b1]
                    })
                }
            });
            if built.is_some() {
                return;
            }
            *self = Self::Field(Vec::new());
        }
        if let Self::Field(luts) = self {
            luts.resize_with(count, || [F::zero(); 256]);
            for (block, lut) in blocks.zip(luts) {
                let mut weights = [F::zero(); 4];
                weights[..block.len()].copy_from_slice(block);
                build_selector_lut(lut, index, weights, core::convert::identity);
            }
        }
    }

    /// Fill consecutive output columns from the rows of a materialized core.
    pub(super) fn contract(&self, bytes: &[u8], stride: usize, start: usize, out: &mut [F]) {
        match self {
            Self::Field(luts) => {
                for (tile, dst) in out.chunks_mut(TILE).enumerate() {
                    accum_selector_field_rows(dst, bytes, stride, start + tile * TILE, luts, true);
                }
            }
            Self::Limbs(luts) => {
                let backend = Backend::best_available();
                let mut scratch = [[0; 4]; TILE];
                for (tile, dst) in out.chunks_mut(TILE).enumerate() {
                    let acc = &mut scratch[..dst.len()];
                    accum_selector_limb_rows(
                        backend,
                        acc,
                        bytes,
                        stride,
                        start + tile * TILE,
                        luts,
                        true,
                    );
                    reduce_limbs(acc, dst);
                }
            }
        }
    }
}

fn encode_q64(value: Prime64Offset59) -> [u32; 2] {
    let canonical = value.to_canonical_u64();
    [canonical as u32, (canonical >> 32) as u32]
}

fn build_limb_lut<F: Field + 'static, T: Field + 'static>(
    lut: &mut SelectorLimbLut,
    index: SelectorIndex,
    block: &[F],
    encode: impl FnMut(T) -> [u32; 4],
) -> Option<()> {
    let mut weights = [T::zero(); 4];
    for (slot, value) in weights.iter_mut().zip(block) {
        *slot = *(value as &dyn Any).downcast_ref::<T>()?;
    }
    build_selector_lut(lut, index, weights, encode);
    Some(())
}

/// An incremental base-3 table uses 80 field additions/subtractions and zero
/// multiplications. Keep the 256-entry stride for every SIMD backend.
fn build_selector_lut<F: Field, T: Copy>(
    lut: &mut [T; 256],
    index: SelectorIndex,
    weights: [F; 4],
    encode: impl FnMut(F) -> T,
) {
    let mut lut81 = [F::zero(); 81];
    let mut stride = 1;
    for weight in weights {
        for k in 0..stride {
            let v = lut81[k];
            lut81[stride + k] = v;
            lut81[2 * stride + k] = v + weight;
            lut81[k] = v - weight;
        }
        stride *= 3;
    }
    let encoded = lut81.map(encode);
    match index {
        SelectorIndex::Byte => *lut = SELECTOR_BASE3_INDEX.map(|i| encoded[usize::from(i)]),
        SelectorIndex::Base3 => lut[..81].copy_from_slice(&encoded),
    }
}

pub(super) fn accum_selector_field_rows<F: Field>(
    acc: &mut [F],
    bytes: &[u8],
    stride: usize,
    start: usize,
    luts: &[[F; 256]],
    first: bool,
) {
    if first {
        acc.fill(F::zero());
    }
    let width = acc.len();
    for (row_index, lut) in luts.iter().enumerate() {
        let row = &bytes[row_index * stride + start..][..width];
        for (sum, &byte) in acc.iter_mut().zip(row) {
            *sum += lut[usize::from(byte)];
        }
    }
}

/// Reduce the independent limb sums. The widest certified layer uses 128
/// selector rows. Prime128 uses four little-endian limbs, and Q64 uses two per
/// base-field coefficient.
pub(super) fn reduce_limbs<F: Field + 'static>(sums: &[[u64; 4]], dst: &mut [F]) {
    let pair = |lo, hi| u128::from(lo) + (u128::from(hi) << 32);
    if TypeId::of::<F>() == TypeId::of::<Prime64Offset59>() {
        for (slot, &[lo, hi, _, _]) in dst.iter_mut().zip(sums) {
            *slot = F::from_u128(pair(lo, hi));
        }
    } else if TypeId::of::<F>() == TypeId::of::<Q64Ext2>() {
        // SAFETY: F is exactly Q64Ext2 and dst is exclusively borrowed.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q64Ext2>(), dst.len())
        };
        for (slot, &[a0, a1, b0, b1]) in dst.iter_mut().zip(sums) {
            *slot = Q64Ext2::new(
                Prime64Offset59::from_u128(pair(a0, a1)),
                Prime64Offset59::from_u128(pair(b0, b1)),
            );
        }
    } else {
        for (slot, &limbs) in dst.iter_mut().zip(sums) {
            *slot = F::from_u128(reduce_prime128(limbs));
        }
    }
}

fn reduce_prime128(limbs: [u64; 4]) -> u128 {
    const OFFSET: u128 = Prime128Offset6A23801F::OFFSET;
    let mut low = 0;
    let mut carry = 0;
    for (j, limb) in limbs.into_iter().enumerate() {
        let sum = u128::from(limb) + carry;
        low |= u128::from(sum as u32) << (32 * j);
        carry = sum >> 32;
    }
    // Each carry is at most 2^32, even for arbitrary u64 limbs. Folding the
    // high word leaves at most one overflow bit. In that case the wrapped
    // low word is less than carry * OFFSET, so folding again fits in u128.
    let (folded, overflow) = low.overflowing_add(carry * OFFSET);
    // The production field's Ring::from_u128 calls from_u128_reduced.
    folded + u128::from(overflow) * OFFSET
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::portable;
    use crate::plan::{ProjectionPlan, Q128_MODULUS, Q64_MODULUS};
    use crate::{eval_transpose_at_point, Projection};
    use jolt_field::{CanonicalEncoding, FpExt4, Prime31Offset19, Zero};

    #[test]
    fn production_field_uses_limb_luts_for_full_width_canonical_weights() {
        type F = Prime128Offset6A23801F;
        let values = [
            F::zero(),
            F::from_u128(Q128_MODULUS - 1),
            F::from_u128(1 << 127),
        ];
        let mut luts = SelectorLuts::new();
        luts.rebuild(values.len(), &values, SelectorIndex::Byte);
        assert!(matches!(luts, SelectorLuts::Limbs(_)));
    }

    #[test]
    fn deferred_reduction_handles_44_maximum_limb_rows_and_refolds_carry() {
        type F = Prime128Offset6A23801F;
        let mut acc = [[0; 4]];
        let lut = [[u32::MAX; 4]; 256];
        let mut expected = 0u128;
        let term = u128::MAX - Q128_MODULUS;
        for row in 0..44 {
            portable::accum_selector_limb_rows(&mut acc, &[255], 1, 0, &[lut], row == 0);
            expected = if expected >= Q128_MODULUS - term {
                expected - (Q128_MODULUS - term)
            } else {
                expected + term
            };
        }
        assert_eq!(acc[0], [44 * u64::from(u32::MAX); 4]);
        let mut output = [F::zero()];
        reduce_limbs(&acc, &mut output);
        assert_eq!(output[0].to_u128_checked(), Some(expected));

        // 2 * 2^128 - 1 has a low word of u128::MAX and overflows the first fold.
        let max = u64::from(u32::MAX);
        reduce_limbs(&[[max, max, max, max + (1 << 32)]], &mut output);
        assert_eq!(output[0].to_u128_checked(), Some(2 * F::OFFSET - 1),);
    }

    #[test]
    fn q64_limb_luts_match_generic_field_contraction() {
        let q64 = |i| Prime64Offset59::from_u128(Q64_MODULUS - i);
        let base: Vec<_> = (1..=254).map(q64).collect();
        let extension: Vec<_> = (1..=254)
            .map(|i| Q64Ext2::new(q64(i), q64(i * 3)))
            .collect();
        compare_limb_and_field_luts(&base);
        compare_limb_and_field_luts(&extension);
        assert!(matches!(
            SelectorLuts::<Prime31Offset19>::new(),
            SelectorLuts::Field(_)
        ));
    }

    fn compare_limb_and_field_luts<F: Field + 'static>(boundary: &[F]) {
        // Two groups with zero padding in their last selector blocks.
        let c_out = 127usize;
        let stride = TILE + 7;
        let rows = 2 * c_out.div_ceil(4);
        let selectors: Vec<_> = (0..rows * stride).map(|i| (i * 13) as u8).collect();
        let mut fast = SelectorLuts::new();
        fast.rebuild(c_out, boundary, SelectorIndex::Byte);
        assert!(matches!(fast, SelectorLuts::Limbs(_)));
        let mut generic = SelectorLuts::Field(Vec::new());
        generic.rebuild(c_out, boundary, SelectorIndex::Byte);
        let mut actual = vec![F::zero(); stride];
        let mut expected = vec![F::zero(); stride];
        fast.contract(&selectors, stride, 0, &mut actual);
        generic.contract(&selectors, stride, 0, &mut expected);
        assert_eq!(actual, expected);

        // The odd multiplier and stride cover every byte in each row.
        // Reuse both LUT buffers with the indices used by layer zero.
        let indices: Vec<_> = selectors
            .iter()
            .map(|&b| SELECTOR_BASE3_INDEX[usize::from(b)])
            .collect();
        for luts in [&mut fast, &mut generic] {
            luts.rebuild(c_out, boundary, SelectorIndex::Base3);
            luts.contract(&indices, stride, 0, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn q64_ext2_sampled_and_streamed_point_evaluation_match_dense_column() {
        let seed = [73; 32];
        let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 14, 300_000, 512, 40).unwrap();
        let projection = Projection::sample(plan, seed);
        let index = 0x218a;
        let r: Vec<_> = (0..plan.nu_z())
            .map(|bit| Q64Ext2::from_u64((index >> bit) & 1))
            .collect();
        let lambda: Vec<_> = (0..plan.num_outputs() as u64)
            .map(|i| {
                Q64Ext2::new(
                    -Prime64Offset59::from_u64(i),
                    Prime64Offset59::from_u64(i + 1),
                )
            })
            .collect();
        let column: Vec<_> = projection
            .column_i128(index as usize)
            .into_iter()
            .map(Q64Ext2::from_i128)
            .collect();
        let expected = Q64Ext2::dot_product(&lambda, &column);
        assert_eq!(
            projection.eval_transpose_at_point(&lambda, &r).unwrap(),
            expected
        );
        assert_eq!(
            eval_transpose_at_point(&plan, seed, &lambda, &r).unwrap(),
            expected
        );
    }

    #[test]
    fn wide_generic_field_stream_matches_sampled_and_dense_column() {
        type F = FpExt4<Prime64Offset59>;
        let plan = ProjectionPlan::select_for_modulus(Q64_MODULUS, 24, 300_000, 512, 40).unwrap();
        assert!(plan.radices()[0] >= 4096);
        assert!(matches!(SelectorLuts::<F>::new(), SelectorLuts::Field(_)));
        let seed = [0x57; 32];
        let projection = Projection::sample(plan, seed);
        let index = 0x76_b5db;
        let point: Vec<_> = (0..plan.nu_z())
            .map(|bit| F::from_u64((index >> bit) & 1))
            .collect();
        let lambda: Vec<_> = (1..=plan.num_outputs() as u64).map(F::from_u64).collect();
        let column: Vec<_> = projection
            .column_i128(index as usize)
            .into_iter()
            .map(F::from_i128)
            .collect();
        let expected = F::dot_product(&lambda, &column);
        assert_eq!(
            projection.eval_transpose_at_point(&lambda, &point).unwrap(),
            expected
        );
        assert_eq!(
            eval_transpose_at_point(&plan, seed, &lambda, &point).unwrap(),
            expected
        );
    }
}
