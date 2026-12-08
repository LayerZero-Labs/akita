use core::any::{Any, TypeId};
use jolt_field::{Field, Prime128Offset6A23801F, PseudoMersenne, Zero};

use crate::core::SELECTOR_BASE3_INDEX;
use crate::kernels::{accum_selector_limb_rows, Backend, SelectorLimbLut};

pub(super) const TILE: usize = 256;

pub(super) enum SelectorLuts<F: Field + 'static> {
    Field(Vec<[F; 256]>),
    Limbs(Vec<SelectorLimbLut>),
}

impl<F: Field + 'static> SelectorLuts<F> {
    pub(super) fn new() -> Self {
        if TypeId::of::<F>() == TypeId::of::<Prime128Offset6A23801F>() {
            Self::Limbs(Vec::new())
        } else {
            Self::Field(Vec::new())
        }
    }

    /// Build a table for each four-output block of each group in the boundary.
    /// The final block of each group is padded with zero coefficients.
    pub(super) fn rebuild(&mut self, c_out: usize, boundary: &[F]) {
        let blocks = boundary
            .chunks_exact(c_out)
            .flat_map(|group| group.chunks(4));
        if let Self::Limbs(luts) = self {
            luts.clear();
            let built: Option<()> = blocks.clone().try_for_each(|block| {
                let mut weights = [Prime128Offset6A23801F::zero(); 4];
                for (slot, value) in weights.iter_mut().zip(block) {
                    *slot = *(value as &dyn Any).downcast_ref::<Prime128Offset6A23801F>()?;
                }
                luts.push(build_selector_lut(weights, |value| {
                    let canonical = value.to_canonical_u128();
                    core::array::from_fn(|j| (canonical >> (32 * j)) as u32)
                }));
                Some(())
            });
            if built.is_some() {
                return;
            }
            *self = Self::Field(Vec::new());
        }
        if let Self::Field(luts) = self {
            luts.clear();
            luts.extend(blocks.map(|block| {
                let mut weights = [F::zero(); 4];
                weights[..block.len()].copy_from_slice(block);
                build_selector_lut(weights, core::convert::identity)
            }));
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
                    for (slot, &sum) in dst.iter_mut().zip(acc.iter()) {
                        *slot = reduce_limbs(sum);
                    }
                }
            }
        }
    }
}

/// An incremental base-3 table uses 80 field additions/subtractions and zero
/// multiplications. Expand the 81 distinct signed sums to direct byte indices.
fn build_selector_lut<F: Field, T: Copy>(weights: [F; 4], encode: impl FnMut(F) -> T) -> [T; 256] {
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
    SELECTOR_BASE3_INDEX.map(|i| encoded[usize::from(i)])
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

/// Carry and fold a sum of little-endian radix-`2^32` limbs. Callers use this
/// only for the production prime. Even across all 44 rows of layer 0 each
/// lane is at most `44 * u32::MAX < 2^38`. Upper layers sum at most 11 rows.
pub(super) fn reduce_limbs<F: Field>(limbs: [u64; 4]) -> F {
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
    F::from_u128(folded + u128::from(overflow) * OFFSET)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::portable;
    use crate::plan::Q128_MODULUS;
    use jolt_field::{CanonicalEncoding, Ring};

    #[test]
    fn production_field_uses_limb_luts_for_full_width_canonical_weights() {
        type F = Prime128Offset6A23801F;
        let values = [
            F::zero(),
            F::from_u128(Q128_MODULUS - 1),
            F::from_u128(1 << 127),
        ];
        let mut luts = SelectorLuts::new();
        luts.rebuild(values.len(), &values);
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
        assert_eq!(reduce_limbs::<F>(acc[0]).to_u128_checked(), Some(expected));

        // 2 * 2^128 - 1 has a low word of u128::MAX and overflows the first fold.
        let max = u64::from(u32::MAX);
        assert_eq!(
            reduce_limbs::<F>([max, max, max, max + (1 << 32)]).to_u128_checked(),
            Some(2 * F::OFFSET - 1),
        );
    }
}
