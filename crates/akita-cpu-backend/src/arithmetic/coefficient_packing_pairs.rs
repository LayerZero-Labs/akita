//! Stride-four bit packing over pairs of positions in the same live block.

use super::{bit_word, is_bit_word, subset_index, subset_sums, AkitaError, BIT_STRIDE};
use akita_types::FpExtEncoding;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Ext2, Field, Prime64Offset59, Ring};
use std::arch::aarch64::*;

type Base = Prime64Offset59;
type Weight = Ext2<Base>;
type Table = [[u32; 4]; 256];
type Sum = [u64; 4];

const BLOCK_TILE: usize = 4;

fn pair_table(weights: &[Weight; 8]) -> Table {
    let (groups, _) = weights.as_chunks::<BIT_STRIDE>();
    let first = subset_sums(&groups[0]);
    let second = subset_sums(&groups[1]);
    std::array::from_fn(|index| {
        let sum = first[index & 15] + second[index >> 4];
        let a = sum.c0().to_canonical_u64();
        let b = sum.c1().to_canonical_u64();
        [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]
    })
}

// Each output sees at most 2048 canonical table entries. Adding the four
// 32-bit pieces independently is exact in u64, for both extension coordinates.
// The only field reductions in the accumulation are at block completion.
#[target_feature(enable = "neon")]
unsafe fn add_pair(
    first: &[[i8; 4]],
    second: &[[i8; 4]],
    table: &Table,
    sums: &mut [Sum],
) -> Result<(), AkitaError> {
    assert_eq!(first.len(), sums.len());
    assert_eq!(second.len(), sums.len());
    let mut seen = vdupq_n_u8(0);
    let mut chunks = sums.chunks_exact_mut(16);
    for (i, dst) in chunks.by_ref().enumerate() {
        // One lane is one subring coordinate. Deinterleave its four source
        // bytes. Invalid input can select only a u8 index and is rejected below.
        let a = vld4q_u8(first.as_ptr().add(16 * i).cast());
        let b = vld4q_u8(second.as_ptr().add(16 * i).cast());
        let nibbles =
            |x: uint8x16x4_t| vsliq_n_u8::<3>(vsliq_n_u8::<2>(vsliq_n_u8::<1>(x.0, x.1), x.2), x.3);
        let union = |x: uint8x16x4_t| vorrq_u8(vorrq_u8(x.0, x.1), vorrq_u8(x.2, x.3));
        seen = vorrq_u8(seen, vorrq_u8(union(a), union(b)));
        let indices = vsliq_n_u8::<4>(nibbles(a), nibbles(b));
        let mut selectors = [0u8; 16];
        vst1q_u8(selectors.as_mut_ptr(), indices);
        for (acc, index) in dst.iter_mut().zip(selectors) {
            let term = vld1q_u32(table[usize::from(index)].as_ptr());
            let ptr = acc.as_mut_ptr();
            vst1q_u64(ptr, vaddw_u32(vld1q_u64(ptr), vget_low_u32(term)));
            vst1q_u64(ptr.add(2), vaddw_high_u32(vld1q_u64(ptr.add(2)), term));
        }
    }
    let mut valid = vmaxvq_u8(seen) <= 1;
    let tail = chunks.into_remainder();
    let start = first.len() - tail.len();
    for ((acc, &a), &b) in tail.iter_mut().zip(&first[start..]).zip(&second[start..]) {
        let (a, b) = (bit_word(a), bit_word(b));
        valid &= is_bit_word(a | b);
        let term = table[subset_index(a) | (subset_index(b) << 4)];
        for (piece, addend) in acc.iter_mut().zip(term) {
            *piece += u64::from(addend);
        }
    }
    if !valid {
        return Err(AkitaError::InvalidInput(
            "bit coefficient packing met a coefficient other than 0 or 1".into(),
        ));
    }
    Ok(())
}

/// Requires NEON and the eight-byte canonical encoding of Prime64Offset59.
pub(super) unsafe fn fill<F: Field + CanonicalEncoding, E: FpExtEncoding<F>, const D: usize>(
    weights: &[E],
    live_positions: usize,
    output: &mut [F],
    ring_at: impl Fn(usize) -> Result<[i8; D], AkitaError> + Sync,
) -> Result<(), AkitaError> {
    let width = weights.len() / BIT_STRIDE;
    let subring = D / BIT_STRIDE;
    let block_len = 2 * subring;
    // Convert at most 16,384 weights per opening. Only addition is needed
    // below, so the two base coordinates may be summed independently.
    let mut canonical = Vec::with_capacity(weights.len());
    for weight in weights {
        let [a, b] = weight.ext_coords() else {
            return Err(AkitaError::InvalidSetup(
                "coefficient-packing extension encoding width mismatch".into(),
            ));
        };
        let read = |v: &F| {
            let mut bytes = [0; 8];
            v.to_bytes_le(&mut bytes);
            Base::from_u64(u64::from_le_bytes(bytes))
        };
        canonical.push(Weight::new(read(a), read(b)));
    }
    let (pairs, rem) = canonical.as_chunks::<8>();
    debug_assert!(rem.is_empty());
    let tables: Vec<_> = cfg_into_iter!(0..pairs.len())
        .map(|i| pair_table(&pairs[i]))
        .collect();
    cfg_chunks_mut!(output, BLOCK_TILE * block_len)
        .enumerate()
        .try_for_each(|(tile, out)| {
            let mut sums = vec![[0; 4]; out.len() / 2];
            // Use each 4 KiB table for up to four blocks while it is in L1.
            for (pair, table) in tables.iter().enumerate() {
                for (b, block) in sums.chunks_exact_mut(subring).enumerate() {
                    let pos = (tile * BLOCK_TILE + b) * width + 2 * pair;
                    if pos >= live_positions {
                        continue;
                    }
                    let a = ring_at(pos)?;
                    let b = if pos + 1 < live_positions {
                        ring_at(pos + 1)?
                    } else {
                        [0; D]
                    };
                    // SAFETY: production dispatch checks NEON. Each slice has
                    // one four-byte group per sum, including the zero-filled tail.
                    unsafe { add_pair(a.as_chunks::<4>().0, b.as_chunks::<4>().0, table, block)? };
                }
            }
            for (block, dst) in sums
                .chunks_exact(subring)
                .zip(out.chunks_exact_mut(block_len))
            {
                let (c0, c1) = dst.split_at_mut(subring);
                let reduce = |lo, hi| F::from_u128(u128::from(lo) + (u128::from(hi) << 32));
                for ((&[a, b, c, d], x), y) in block.iter().zip(c0).zip(c1) {
                    *x = reduce(a, b);
                    *y = reduce(c, d);
                }
            }
            Ok(())
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arithmetic::coefficient_packing::{
        bit_coefficient_packing_partials, FusedPackingWeights,
    };
    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_partials;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
    use rand::{rngs::StdRng, RngCore, SeedableRng};

    fn random_weight(rng: &mut StdRng) -> Weight {
        Weight::new(
            Base::from_u64(rng.next_u64()),
            Base::from_u64(rng.next_u64()),
        )
    }

    #[test]
    fn paired_packing_matches_scalar_nibbles_across_lengths() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let mut rng = StdRng::seed_from_u64(730593);
        let weights = std::array::from_fn(|_| random_weight(&mut rng));
        let table = pair_table(&weights);
        let (halves, _) = weights.as_chunks::<4>();
        let (a, b) = (subset_sums(&halves[0]), subset_sums(&halves[1]));
        for len in [0, 1, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129] {
            let mut sums = vec![[0; 4]; len];
            let mut expected = vec![Weight::from_u64(0); len];
            for step in 0..37 {
                let mut ring = || {
                    (0..len)
                        .map(|_| {
                            std::array::from_fn(|_| match step {
                                0 => 0,
                                1 => 1,
                                _ => (rng.next_u32() & 1) as i8,
                            })
                        })
                        .collect::<Vec<_>>()
                };
                let (first, second) = (ring(), ring());
                unsafe { add_pair(&first, &second, &table, &mut sums) }.unwrap();
                for ((dst, &x), &y) in expected.iter_mut().zip(&first).zip(&second) {
                    *dst += a[subset_index(bit_word(x))];
                    *dst += b[subset_index(bit_word(y))];
                }
            }
            for ([a, b, c, d], expected) in sums.into_iter().zip(expected) {
                let reduce = |lo, hi| Base::from_u128(u128::from(lo) + (u128::from(hi) << 32));
                assert_eq!(Weight::new(reduce(a, b), reduce(c, d)), expected);
            }
        }
    }

    #[test]
    fn paired_packing_maximum_width_carries_match_the_scalar_sum() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let nearly_full = Weight::new(-Base::from_u64(1), -Base::from_u64(2));
        let table = pair_table(&[nearly_full; 8]);
        let first = [[1; 4]; 17];
        let second = [[1; 4]; 17];
        let mut sums = [[0; 4]; 17];
        for _ in 0..2048 {
            unsafe { add_pair(&first, &second, &table, &mut sums) }.unwrap();
        }
        let expected = nearly_full * Weight::from_u64(8 * 2048);
        for [a, b, c, d] in sums {
            let reduce = |lo, hi| Base::from_u128(u128::from(lo) + (u128::from(hi) << 32));
            assert_eq!(Weight::new(reduce(a, b), reduce(c, d)), expected);
        }
    }

    #[test]
    fn paired_packing_rejects_invalid_bytes_in_either_ring_and_tail() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let table = [[0; 4]; 256];
        for group in [0, 15, 16] {
            for slot in 0..4 {
                for invalid in [-128, -1, 2, 127] {
                    let mut bad = [[1; 4]; 17];
                    bad[group][slot] = invalid;
                    let good = [[0; 4]; 17];
                    for (a, b) in [(&good, &bad), (&bad, &good)] {
                        let got = unsafe { add_pair(a, b, &table, &mut [[0; 4]; 17]) };
                        assert!(matches!(got, Err(AkitaError::InvalidInput(_))));
                    }
                }
            }
        }
    }

    #[test]
    fn paired_packing_dispatch_matches_flat_partial_last_block() {
        const D: usize = 512;
        const WIDTH: usize = 4;
        const LIVE: usize = 129;
        const VARS: usize = 17;
        let mut rng = StdRng::seed_from_u64(14073);
        let point: Vec<_> = (0..VARS).map(|_| random_weight(&mut rng)).collect();
        let geometry = SubringCoefficientPackingGeometry::try_new(2, D, D / 4).unwrap();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            LIVE,
            WIDTH,
            VARS,
            &point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point).unwrap();
        let weights = FusedPackingWeights::new(&tables).unwrap();
        let rings: Vec<[i8; D]> = (0..LIVE)
            .map(|_| std::array::from_fn(|_| (rng.next_u32() & 1) as i8))
            .collect();
        let actual = bit_coefficient_packing_partials::<Base, Weight, D>(&weights, VARS, |pos| {
            Ok(rings[pos])
        })
        .unwrap();
        let fields = rings
            .as_flattened()
            .iter()
            .map(|&x| Base::from_u64(x as u64))
            .collect::<Vec<_>>();
        let expected = coefficient_packing_partials::<Base, Weight>(
            geometry,
            LIVE,
            WIDTH,
            &fields,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap();
        assert_eq!(actual, expected);
    }
}
