use super::{RingValueSource, RingValues};
use crate::sources::poly_helpers::{
    fused_evaluate_and_fold_base, fused_evaluate_and_fold_materialized,
};
use akita_algebra::CyclotomicRing;
use akita_error::{checked, AkitaError};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Unreduced, Zero};

pub(crate) fn evaluate_and_fold_base<F, S, const D: usize>(
    source: &S,
    live_block_weights: &[F],
    position_weights: &[F],
    num_positions_per_block: usize,
    num_live_blocks: usize,
) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError>
where
    F: Field + CanonicalEncoding + Unreduced,
    S: RingValueSource<F, D>,
{
    let folded = cfg_into_iter!(0..num_live_blocks)
        .map(|block_idx| {
            let mut acc = [F::zero(); D];
            // Integer coefficients sum `scalar * |value|` unreduced, one sum
            // per sign, and reduce once per block. Exact: a sum takes one term
            // per `position_weights` entry, at most `isize::MAX / 16 < 2^59`
            // for 16-byte `Fp128`. Each `Fp128` term adds a `mul_wide_u64`
            // limb below 2^64 to every slot, and `Fp128::reduce_small_product`
            // is exact for up to 2^62 terms. The Fp32 and Fp64 accumulators,
            // which `FpExt2<Fp64>` keeps one per coordinate, take 2^64 terms;
            // the other extension impls reduce each term.
            let mut small_sums = [[F::SmallProduct::zero(); D]; 2];
            for (col_idx, &scalar) in position_weights
                .iter()
                .take(num_positions_per_block)
                .enumerate()
            {
                let Some(index) = checked::product([block_idx, num_positions_per_block])
                    .and_then(|base| checked::sum([base, col_idx]))
                    .filter(|&index| index < source.num_rings())
                else {
                    break;
                };
                let ring = source.values(index)?;
                for (k, coefficient) in acc.iter_mut().enumerate() {
                    if let Some(value) = ring.small_coeff(k) {
                        small_sums[usize::from(value < 0)][k] +=
                            scalar.mul_u64_unreduced(u64::from(value.unsigned_abs()));
                    } else {
                        let value = ring.coeff(k);
                        if value != F::zero() {
                            *coefficient += scalar * value;
                        }
                    }
                }
            }
            let [positive, negative] = small_sums;
            for ((coefficient, positive), negative) in acc.iter_mut().zip(positive).zip(negative) {
                *coefficient +=
                    F::reduce_small_product(positive) - F::reduce_small_product(negative);
            }
            Ok(CyclotomicRing::from_coefficients(acc))
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    Ok(fused_evaluate_and_fold_base(folded, live_block_weights))
}

pub(crate) fn evaluate_and_fold_ring<F, S, const D: usize>(
    source: &S,
    live_block_weights: &[CyclotomicRing<F, D>],
    position_weights: &[CyclotomicRing<F, D>],
    num_positions_per_block: usize,
    num_live_blocks: usize,
) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError>
where
    F: Field + CanonicalEncoding,
    S: RingValueSource<F, D>,
{
    let folded = cfg_into_iter!(0..num_live_blocks)
        .map(|block_idx| {
            let mut acc = CyclotomicRing::<F, D>::zero();
            for (col_idx, scalar) in position_weights
                .iter()
                .take(num_positions_per_block)
                .enumerate()
            {
                let Some(index) = checked::product([block_idx, num_positions_per_block])
                    .and_then(|base| checked::sum([base, col_idx]))
                    .filter(|&index| index < source.num_rings())
                else {
                    break;
                };
                let values = source.values(index)?;
                let ring = CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|k| {
                    values.coeff(k)
                }));
                ring.mul_accumulate_sparse_rhs_into(scalar, &mut acc);
            }
            Ok(acc)
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    Ok(fused_evaluate_and_fold_materialized(
        folded,
        live_block_weights,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{One, Prime128Offset275, Ring};

    type F = Prime128Offset275;
    const D: usize = 8;

    struct TestSource(Vec<([Option<i32>; D], [F; D])>);

    impl RingValues<F, D> for &([Option<i32>; D], [F; D]) {
        fn coeff(&self, k: usize) -> F {
            self.1[k]
        }
        fn small_coeff(&self, k: usize) -> Option<i32> {
            self.0[k]
        }
    }

    impl RingValueSource<F, D> for TestSource {
        type Values<'a>
            = &'a ([Option<i32>; D], [F; D])
        where
            Self: 'a;
        fn num_rings(&self) -> usize {
            self.0.len()
        }
        fn values(&self, index: usize) -> Result<Self::Values<'_>, AkitaError> {
            Ok(&self.0[index])
        }
    }

    #[test]
    fn evaluate_and_fold_base_extreme_signed_digits_match_direct_reference() {
        let extreme_digits: [[i32; D]; 5] = [
            [
                i8::MIN.into(),
                i8::MAX.into(),
                i16::MIN.into(),
                i16::MAX.into(),
                0,
                -1,
                1,
                i32::MIN,
            ],
            [
                i32::MAX,
                i16::MIN.into(),
                i8::MAX.into(),
                i8::MIN.into(),
                1,
                -1,
                0,
                i32::MIN + 1,
            ],
            [i32::MIN; D],
            [i32::MAX; D],
            [
                0,
                i32::MIN,
                0,
                i32::MAX,
                i8::MIN.into(),
                i16::MAX.into(),
                0,
                -1,
            ],
        ];
        let mut rings: Vec<_> = extreme_digits
            .iter()
            .map(|d| (d.map(Some), d.map(F::from_i32)))
            .collect();
        (rings[4].0[0], rings[4].1[0]) = (None, -F::from_u64(42));
        (rings[4].0[3], rings[4].1[3]) = (None, F::from_u64(1_000_003));

        let source = TestSource(rings);
        let pos_w = [-F::one(), -F::from_u64(2), -F::from_u64(17)];
        let blk_w = [-F::from_u64(5), -F::from_u64(13)];
        let (actual_eval, actual_folded) =
            evaluate_and_fold_base(&source, &blk_w, &pos_w, 3, 2).unwrap();

        let expected_folded: Vec<_> = (0..2)
            .map(|b| {
                let mut acc = [F::zero(); D];
                for (c, &w) in pos_w.iter().enumerate() {
                    if let Some((_, full)) = source.0.get(b * 3 + c) {
                        for (dst, &v) in acc.iter_mut().zip(full) {
                            *dst += w * v;
                        }
                    }
                }
                CyclotomicRing::from_coefficients(acc)
            })
            .collect();
        let expected_eval = CyclotomicRing::from_coefficients(std::array::from_fn(|k| {
            expected_folded
                .iter()
                .zip(&blk_w)
                .map(|(b, &w)| w * b.coefficients()[k])
                .sum()
        }));

        assert_eq!(actual_folded, expected_folded);
        assert_eq!(actual_eval, expected_eval);
    }
}
