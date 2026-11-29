//! Shared checked construction for coefficient-packing backend kernels.

use crate::opaque::SubringCoefficientPackingPlan;
use akita_error::{checked, AkitaError};
use akita_types::FpExtEncoding;
use jolt_field::solinas::parallel::*;
use jolt_field::{AdditiveGroup, ExtField, Field, MulBaseUnreduced, Unreduced};

fn zero_vec<T: AdditiveGroup>(len: usize) -> Result<Vec<T>, AkitaError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        AkitaError::InvalidInput(format!(
            "coefficient-packing output allocation failed for {len} elements"
        ))
    })?;
    values.resize(len, T::zero());
    Ok(values)
}

/// Position × packing weights tied to the prepared tables that produced them.
pub(crate) struct FusedPackingWeights<'a, E: Field> {
    tables: &'a akita_types::SubringCoefficientPackingTables<E>,
    values: Vec<E>,
}

impl<'a, E: Field> FusedPackingWeights<'a, E> {
    /// Precompute the tensor product reused by every claim in one opening batch.
    #[tracing::instrument(skip_all, name = "coefficient_packing_prepare_weights")]
    pub(crate) fn new(
        tables: &'a akita_types::SubringCoefficientPackingTables<E>,
    ) -> Result<Self, AkitaError> {
        let len = Self::required_len(tables)?;
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(|_| {
            AkitaError::InvalidInput("coefficient-packing fused weight allocation failed".into())
        })?;
        for &position_weight in tables.position_weights() {
            values.extend(
                tables
                    .packing_weights()
                    .iter()
                    .map(|&packing_weight| position_weight * packing_weight),
            );
        }
        Ok(Self { tables, values })
    }

    pub(crate) fn required_len(
        tables: &akita_types::SubringCoefficientPackingTables<E>,
    ) -> Result<usize, AkitaError> {
        let point = tables.point();
        checked::product([
            point.num_positions_per_block(),
            point.geometry().subring_embedding_stride(),
        ])
        .ok_or_else(|| {
            AkitaError::InvalidSetup("coefficient-packing fused weight length overflow".into())
        })
    }

    pub(crate) fn tables(&self) -> &'a akita_types::SubringCoefficientPackingTables<E> {
        self.tables
    }

    pub(crate) fn values(&self) -> &[E] {
        &self.values
    }
}

/// One block of a coefficient-packing partial: its fused weights (`stride`
/// per position), the `s` subring accumulators it fills, and its live
/// positions.
pub(crate) struct PackingBlock<'a, E> {
    pub(crate) fused_weights: &'a [E],
    pub(crate) s: usize,
    pub(crate) stride: usize,
    pub(crate) first_position: usize,
    pub(crate) live_in_block: usize,
}

/// Construct canonical partials from an A-ring position source.
///
/// The source callback runs once per position. Dense sources borrow their ring
/// coefficients, while packed recursive sources decode one D-sized ring into an
/// owned array. The arithmetic loop is shared and reads the prepared position
/// through `coefficient` without repeating source validation or decoding.
#[tracing::instrument(skip_all, name = "coefficient_packing_partials")]
pub(crate) fn coefficient_packing_partials_from_position_source<F, E, P, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    nonzero_positions: usize,
    position_at: impl Fn(usize) -> Result<P, AkitaError> + Sync,
    coefficient: impl Fn(usize, usize, &P) -> F + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F>,
    P: Sync,
{
    partials_by_block::<F, E, D>(fused_weights, source_num_vars, nonzero_positions, |block| {
        let PackingBlock {
            fused_weights,
            s,
            stride,
            first_position,
            live_in_block,
        } = *block;
        let packed = if E::SUM_IS_EXACT {
            let mut products = zero_vec::<<E as Unreduced>::Product>(s)?;
            // Small strides expose more independent subring accumulators
            // than products per accumulator. At larger strides, preserve
            // contiguous source traversal and break the dependency chain
            // with a four-product reduction tree.
            if stride <= 8 {
                for (position_in_block, weights) in fused_weights
                    .chunks_exact(stride)
                    .take(live_in_block)
                    .enumerate()
                {
                    let position =
                        first_position
                            .checked_add(position_in_block)
                            .ok_or_else(|| {
                                AkitaError::Internal(
                                    "exact coefficient-packing position overflow".into(),
                                )
                            })?;
                    let source_position = position_at(position)?;
                    for (packing_index, &weight) in weights.iter().enumerate() {
                        for (subring_index, accumulator) in products.iter_mut().enumerate() {
                            let coefficient_index = subring_index * stride + packing_index;
                            let source = coefficient(position, coefficient_index, &source_position);
                            *accumulator += weight.mul_base_unreduced(source);
                        }
                    }
                }
            } else {
                for (position_in_block, weights) in fused_weights
                    .chunks_exact(stride)
                    .take(live_in_block)
                    .enumerate()
                {
                    let position =
                        first_position
                            .checked_add(position_in_block)
                            .ok_or_else(|| {
                                AkitaError::Internal(
                                    "chunked coefficient-packing position overflow".into(),
                                )
                            })?;
                    let source_position = position_at(position)?;
                    let mut coefficient_index = 0;
                    for accumulator in &mut products {
                        let mut chunks = weights.chunks_exact(4);
                        for chunk in &mut chunks {
                            let source0 =
                                coefficient(position, coefficient_index, &source_position);
                            let source1 =
                                coefficient(position, coefficient_index + 1, &source_position);
                            let source2 =
                                coefficient(position, coefficient_index + 2, &source_position);
                            let source3 =
                                coefficient(position, coefficient_index + 3, &source_position);
                            let product0 = chunk[0].mul_base_unreduced(source0);
                            let product1 = chunk[1].mul_base_unreduced(source1);
                            let product2 = chunk[2].mul_base_unreduced(source2);
                            let product3 = chunk[3].mul_base_unreduced(source3);
                            *accumulator += (product0 + product1) + (product2 + product3);
                            coefficient_index += 4;
                        }
                        for &weight in chunks.remainder() {
                            let source = coefficient(position, coefficient_index, &source_position);
                            *accumulator += weight.mul_base_unreduced(source);
                            coefficient_index += 1;
                        }
                    }
                    debug_assert_eq!(coefficient_index, D);
                }
            }
            products.into_iter().map(E::reduce_product).collect()
        } else {
            let mut reduced = zero_vec::<E>(s)?;
            for (position_in_block, weights) in fused_weights
                .chunks_exact(stride)
                .take(live_in_block)
                .enumerate()
            {
                let position = first_position
                    .checked_add(position_in_block)
                    .ok_or_else(|| {
                        AkitaError::Internal("reduced coefficient-packing position overflow".into())
                    })?;
                let source_position = position_at(position)?;
                let mut coefficient_index = 0;
                for accumulator in &mut reduced {
                    for &weight in weights {
                        let source = coefficient(position, coefficient_index, &source_position);
                        *accumulator += weight.mul_base(source);
                        coefficient_index += 1;
                    }
                }
                debug_assert_eq!(coefficient_index, D);
            }
            reduced
        };

        Ok(packed)
    })
}

/// Bias that maps every `i8` coefficient into `[0, 255]`.
const SMALL_COEFFICIENT_BIAS: i16 = 128;

/// [`coefficient_packing_partials_from_position_source`] for a source of
/// signed bytes: `coefficient` returns each source coefficient as an `i8`.
///
/// A fused weight times a small integer is a short widening product, and the
/// products of a subring accumulator are summed unreduced and reduced once.
/// Biasing every coefficient by 128 keeps the loop free of sign branches and
/// puts every multiplier in `[0, 255]` by construction: each accumulator then
/// holds `sum w (c + 128)`, and the block's `128 * sum w` (the same for every
/// subring index, since all of them read the same weights) is subtracted after
/// the reduction. The partials are the same field elements as the generic
/// loop's. An accumulator adds at most `stride * live_in_block` products, the
/// length of the in-memory fused weights, far below the `2^62` terms an
/// unreduced 128-bit accumulator holds.
#[tracing::instrument(skip_all, name = "coefficient_packing_partials")]
pub(crate) fn coefficient_packing_partials_from_small_source<F, E, P, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    nonzero_positions: usize,
    position_at: impl Fn(usize) -> Result<P, AkitaError> + Sync,
    coefficient: impl Fn(usize, usize, &P) -> i8 + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F>,
    P: Sync,
{
    partials_by_block::<F, E, D>(fused_weights, source_num_vars, nonzero_positions, |block| {
        let PackingBlock {
            fused_weights,
            s,
            stride,
            first_position,
            live_in_block,
        } = *block;
        let mut sums = zero_vec::<<E as Unreduced>::SmallProduct>(s)?;
        let mut weight_total = E::zero();
        for (position_in_block, weights) in fused_weights
            .chunks_exact(stride)
            .take(live_in_block)
            .enumerate()
        {
            let position = first_position
                .checked_add(position_in_block)
                .ok_or_else(|| {
                    AkitaError::Internal("small coefficient-packing position overflow".into())
                })?;
            let source_position = position_at(position)?;
            for &weight in weights {
                weight_total += weight;
            }
            let mut coefficient_index = 0;
            for sum in &mut sums {
                for &weight in weights {
                    let biased =
                        i16::from(coefficient(position, coefficient_index, &source_position))
                            + SMALL_COEFFICIENT_BIAS;
                    // `biased` is in [0, 255] for every i8, so the cast is exact.
                    *sum += weight.mul_u64_unreduced(biased.unsigned_abs().into());
                    coefficient_index += 1;
                }
            }
            debug_assert_eq!(coefficient_index, D);
        }
        let offset = weight_total * E::from_u64(SMALL_COEFFICIENT_BIAS.unsigned_abs().into());
        Ok(sums
            .into_iter()
            .map(|sum| E::reduce_small_product(sum) - offset)
            .collect())
    })
}

/// The shared frame of the partial constructions: validate the plan, fill
/// every block's `s` accumulators with `block_values` (in parallel), and lay
/// them out as base-field coordinates.
fn partials_by_block<F, E, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    nonzero_positions: usize,
    block_values: impl Fn(&PackingBlock<'_, E>) -> Result<Vec<E>, AkitaError> + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    let plan = SubringCoefficientPackingPlan {
        tables: fused_weights.tables(),
    };
    plan.validate::<D>(source_num_vars)?;
    let point = plan.tables.point();
    let geometry = point.geometry();
    if E::DEGREE != geometry.extension_degree() {
        return Err(AkitaError::InvalidSetup(
            "coefficient-packing field extension degree mismatch".into(),
        ));
    }
    if nonzero_positions > point.num_live_positions() {
        return Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: nonzero_positions,
        });
    }
    let num_blocks = point.num_live_blocks();
    let partial_width = geometry.partial_base_field_width();
    let output_len = num_blocks.checked_mul(partial_width).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing output length overflow".into())
    })?;
    let s = geometry.challenge_subring_dimension();
    let stride = geometry.subring_embedding_stride();
    let fused_weights = fused_weights.values();

    let block_coordinates = cfg_into_iter!(0..num_blocks)
        .map(|block_index| {
            let first_position = block_index
                .checked_mul(point.num_positions_per_block())
                .ok_or_else(|| {
                    AkitaError::InvalidInput("coefficient-packing block offset overflow".into())
                })?;
            let live_in_block = point
                .num_live_positions()
                .checked_sub(first_position)
                .ok_or_else(|| {
                    AkitaError::Internal(
                        "coefficient-packing block starts beyond the live positions".into(),
                    )
                })?
                .min(point.num_positions_per_block())
                .min(nonzero_positions.saturating_sub(first_position));
            let packed = block_values(&PackingBlock {
                fused_weights,
                s,
                stride,
                first_position,
                live_in_block,
            })?;

            let mut output_coordinates = zero_vec::<F>(partial_width)?;
            for (subring_index, coefficient) in packed.into_iter().enumerate() {
                let coordinates = coefficient.ext_coords();
                if coordinates.len() != geometry.extension_degree() {
                    return Err(AkitaError::InvalidSetup(
                        "coefficient-packing extension encoding width mismatch".into(),
                    ));
                }
                for (extension_coordinate, &coordinate) in coordinates.iter().enumerate() {
                    let local_index = geometry
                        .partial_base_field_coordinate_index(extension_coordinate, subring_index)?;
                    *output_coordinates.get_mut(local_index).ok_or_else(|| {
                        AkitaError::Internal(
                            "coefficient-packing output coordinate is outside its geometry".into(),
                        )
                    })? = coordinate;
                }
            }
            Ok(output_coordinates)
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    let mut output = Vec::new();
    output.try_reserve_exact(output_len).map_err(|_| {
        AkitaError::InvalidInput(format!(
            "coefficient-packing output allocation failed for {output_len} elements"
        ))
    })?;
    for coordinates in block_coordinates {
        output.extend(coordinates);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_partials;
    use crate::opaque::{
        CpuBackend, RootOpeningSource, SubringCoefficientPackingBatchKernel,
        SubringCoefficientPackingPlan,
    };
    use crate::opaque::{DensePoly, OneHotPoly, RecursiveWitnessFlat};
    use akita_algebra::CyclotomicRing;
    use akita_error::AkitaError;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{
        FpExtEncoding, PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables,
    };
    use jolt_field::{
        CanonicalEncoding, Ext2, ExtField, Field, FpExt4, One, Prime128OffsetA7F7, Prime32Offset99,
        Prime64Offset59, Ring,
    };

    type F = Prime32Offset99;
    type E = FpExt4<F>;
    const D: usize = 256;

    fn prepared_tables() -> SubringCoefficientPackingTables<E> {
        let geometry = SubringCoefficientPackingGeometry::try_new(4, D, 64).unwrap();
        let point = (0..9)
            .map(|index| E::from_u64((index + 2) as u64))
            .collect::<Vec<_>>();
        PreparedSubringCoefficientPackingPoint::new(geometry, BasisMode::Lagrange, 2, 4, 9, &point)
            .and_then(SubringCoefficientPackingTables::new)
            .unwrap()
    }

    fn assert_dense_matches_reference<T, U, const RING_D: usize>(s: usize)
    where
        T: Field + CanonicalEncoding + Ring,
        U: ExtField<T> + FpExtEncoding<T> + Ring + jolt_field::MulBaseUnreduced<T>,
    {
        const POSITIONS: usize = 32;
        let geometry = SubringCoefficientPackingGeometry::try_new(U::DEGREE, RING_D, s).unwrap();
        let point_len = (POSITIONS * RING_D).next_power_of_two().trailing_zeros() as usize;
        let public_point = (0..point_len)
            .map(|index| U::from_u64((index + 3) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            POSITIONS,
            4,
            point_len,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        for prefix in [0, 1, RING_D + 1, POSITIONS * RING_D - 1, POSITIONS * RING_D] {
            let source = (0..POSITIONS * RING_D)
                .map(|index| {
                    if index < prefix {
                        T::from_i64((index % 13) as i64 - 6)
                    } else {
                        T::zero()
                    }
                })
                .collect::<Vec<_>>();
            let expected = coefficient_packing_partials::<T, U>(
                geometry,
                POSITIONS,
                4,
                &source,
                tables.position_weights(),
                tables.packing_weights(),
            )
            .unwrap();
            for poly in [
                DensePoly::from_field_prefix(point_len, source[..prefix].to_vec()).unwrap(),
                DensePoly::from_field_evals(point_len, source).unwrap(),
            ] {
                let polys = [&poly];
                let batch =
                    <DensePoly<T> as RootOpeningSource<T, RING_D>>::opening_batch(&polys).unwrap();
                let got = CpuBackend::<T, U>::for_arithmetic_tests()
                    .coefficient_packing_partials_batch(
                        None,
                        batch,
                        SubringCoefficientPackingPlan { tables: &tables },
                    )
                    .unwrap();
                assert_eq!(got[0].coordinates(), expected);
            }
        }
    }

    #[test]
    fn dense_kernel_matches_flat_reference_with_signed_coefficients() {
        let tables = prepared_tables();
        let point = tables.point();
        let rings = (0..2)
            .map(|position| {
                CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|coefficient| {
                    F::from_i64(((position * D + coefficient) % 11) as i64 - 5)
                }))
            })
            .collect::<Vec<_>>();
        let source = rings
            .iter()
            .flat_map(|ring| ring.coefficients().iter().copied())
            .collect::<Vec<_>>();
        let expected = coefficient_packing_partials::<F, E>(
            point.geometry(),
            point.num_live_positions(),
            point.num_positions_per_block(),
            &source,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap();
        let poly = DensePoly::from_ring_coeffs(rings).unwrap();
        let polys = [&poly];
        let batch = <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&polys).unwrap();
        let got = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(
                None,
                batch,
                SubringCoefficientPackingPlan { tables: &tables },
            )
            .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].coordinates(), expected);
    }

    #[test]
    fn deferred_reduction_matches_reference_near_the_modulus() {
        const POSITIONS: usize = 8;
        const POSITIONS_PER_BLOCK: usize = 4;
        const SOURCE_NUM_VARS: usize = 11;
        const MAX_CANONICAL: u32 = 0xffff_ff9c;

        let geometry = SubringCoefficientPackingGeometry::try_new(4, D, 64).unwrap();
        let public_point = (0..SOURCE_NUM_VARS)
            .map(|index| {
                E::from_base_slice(&std::array::from_fn::<_, 4, _>(|coordinate| {
                    let offset = ((29 * index + 17 * coordinate + 1) % 97) as u32;
                    F::from_u64(u64::from(MAX_CANONICAL - offset))
                }))
            })
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            POSITIONS,
            POSITIONS_PER_BLOCK,
            SOURCE_NUM_VARS,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        let rings = (0..POSITIONS)
            .map(|position| {
                CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|coefficient| {
                    let offset = ((31 * position + 43 * coefficient + 3) % 101) as u32;
                    F::from_u64(u64::from(MAX_CANONICAL - offset))
                }))
            })
            .collect::<Vec<_>>();
        let source = rings
            .iter()
            .flat_map(|ring| ring.coefficients().iter().copied())
            .collect::<Vec<_>>();
        let expected = coefficient_packing_partials::<F, E>(
            geometry,
            POSITIONS,
            POSITIONS_PER_BLOCK,
            &source,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap();
        let poly = DensePoly::from_ring_coeffs(rings).unwrap();
        let polys = [&poly];
        let batch = <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&polys).unwrap();
        let got = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(
                None,
                batch,
                SubringCoefficientPackingPlan { tables: &tables },
            )
            .unwrap();

        assert_eq!(got[0].coordinates(), expected);
    }

    #[test]
    fn dense_kernel_covers_every_production_extension_degree() {
        assert_dense_matches_reference::<Prime32Offset99, FpExt4<Prime32Offset99>, 256>(64);
        assert_dense_matches_reference::<Prime32Offset99, FpExt4<Prime32Offset99>, 512>(64);
        assert_dense_matches_reference::<Prime32Offset99, FpExt4<Prime32Offset99>, 1024>(64);
        assert_dense_matches_reference::<Prime64Offset59, Ext2<Prime64Offset59>, 128>(64);
        assert_dense_matches_reference::<Prime128OffsetA7F7, Prime128OffsetA7F7, 128>(64);
    }

    /// The small-integer construction against the generic loop over the same
    /// packed digits, with a full and a partial live length and digits at both
    /// ends of their range.
    fn assert_digit_partials_match_generic<F, E, const D: usize>(subring_dimension: usize)
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + FpExtEncoding<F> + jolt_field::MulBaseUnreduced<F>,
    {
        use crate::sources::block_digits::PackedDigits;
        use crate::sources::dense::{digit_seam_packing_partials, seam_packing_partials};
        use crate::sources::packed_digits::PackedSignedDigits;
        const POSITIONS: usize = 6;
        let num_vars = (POSITIONS * D).next_power_of_two().ilog2() as usize;
        let geometry =
            SubringCoefficientPackingGeometry::try_new(E::DEGREE, D, subring_dimension).unwrap();
        let public_point = (0..num_vars)
            .map(|index| E::from_u64((index as u64 + 3) * 0x9e37_79b9))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            POSITIONS,
            4,
            num_vars,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point).unwrap();
        let fused = super::FusedPackingWeights::new(&tables).unwrap();
        let digits = (0..POSITIONS * D)
            .map(|index| ((index * 7919) % 16) as i8 - 8)
            .collect::<Vec<_>>();
        let packed = PackedSignedDigits::from_i8_digits_auto(digits);
        let source = PackedDigits {
            digits: packed.view(),
            num_rings: POSITIONS,
        };
        for live in [POSITIONS * D, POSITIONS * D - D / 2 - 3] {
            let expected =
                seam_packing_partials::<F, E, _, D>(&source, live, num_vars, &fused).unwrap();
            let got =
                digit_seam_packing_partials::<F, E, D>(&source, live, num_vars, &fused).unwrap();
            assert_eq!(got, expected, "live {live}");
        }
    }

    #[test]
    fn digit_partials_match_the_generic_loop() {
        // The selected geometry: a 128-bit field, D = 512, subring dimension 64.
        assert_digit_partials_match_generic::<
            jolt_field::Prime128Offset275,
            jolt_field::Prime128Offset275,
            512,
        >(64);
        assert_digit_partials_match_generic::<Prime128OffsetA7F7, Prime128OffsetA7F7, 128>(64);
        assert_digit_partials_match_generic::<F, E, D>(64);
    }

    #[test]
    fn recursive_batch_preserves_claim_order_and_partial_final_block() {
        let geometry = SubringCoefficientPackingGeometry::try_new(4, D, 64).unwrap();
        let public_point = (0..11)
            .map(|index| E::from_u64((index + 5) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            6,
            4,
            11,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        let source_digits = (0..2)
            .map(|claim| {
                (0..6 * D)
                    .map(|index| ((claim * 6 * D + index) % 17) as i8 - 8)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let sources = source_digits
            .iter()
            .map(|digits| {
                RecursiveWitnessFlat::from_i8_digits(digits.clone())
                    .align_for_commitment_ring_dim(D)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let refs = sources.iter().collect::<Vec<_>>();
        let batch =
            <RecursiveWitnessFlat as RootOpeningSource<F, D>>::opening_batch(&refs).unwrap();
        let got = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(
                None,
                batch,
                SubringCoefficientPackingPlan { tables: &tables },
            )
            .unwrap();
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|partials| {
            partials.num_live_blocks() == 2 && partials.coordinates().len() == 2 * 4 * 64
        }));
        for (claim, partials) in got.iter().enumerate() {
            let source = source_digits[claim]
                .iter()
                .copied()
                .map(F::from_i8)
                .collect::<Vec<_>>();
            let expected = coefficient_packing_partials::<F, E>(
                geometry,
                6,
                4,
                &source,
                tables.position_weights(),
                tables.packing_weights(),
            )
            .unwrap();
            assert_eq!(partials.coordinates(), expected);
        }
    }

    #[test]
    fn onehot_and_dense_kernels_emit_identical_coordinates() {
        let tables = prepared_tables();
        let hot = [17usize, 255usize];
        let rings = hot
            .iter()
            .map(|&hot_index| {
                CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|coefficient| {
                    F::from_u64(u64::from(coefficient == hot_index))
                }))
            })
            .collect::<Vec<_>>();
        let dense = DensePoly::from_ring_coeffs(rings).unwrap();
        let onehot = OneHotPoly::<F>::new(256, hot.map(Some).to_vec()).unwrap();
        let dense_refs = [&dense];
        let onehot_refs = [&onehot];
        let dense_batch =
            <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&dense_refs).unwrap();
        let onehot_batch =
            <OneHotPoly<F> as RootOpeningSource<F, D>>::opening_batch(&onehot_refs).unwrap();
        let plan = SubringCoefficientPackingPlan { tables: &tables };
        let dense_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, dense_batch, plan)
            .unwrap();
        let onehot_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, onehot_batch, plan)
            .unwrap();
        assert_eq!(dense_partials, onehot_partials);

        let repeated_refs = vec![&onehot; 8];
        let repeated_batch =
            <OneHotPoly<F> as RootOpeningSource<F, D>>::opening_batch(&repeated_refs).unwrap();
        let repeated_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, repeated_batch, plan)
            .unwrap();
        assert!(repeated_partials
            .iter()
            .all(|partials| partials == &dense_partials[0]));
    }

    #[test]
    fn dense_and_onehot_reject_recursive_style_live_prefixes() {
        let geometry = SubringCoefficientPackingGeometry::try_new(4, D, 64).unwrap();
        let public_point = (0..11)
            .map(|index| E::from_u64((index + 3) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            6,
            4,
            11,
            &public_point,
        )
        .expect("recursive-style live prefix point");
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        let dense = DensePoly::from_ring_coeffs::<D>(vec![CyclotomicRing::zero(); 8]).unwrap();
        let onehot = OneHotPoly::<F>::new(
            D,
            vec![
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                None,
                None,
            ],
        )
        .unwrap();
        let dense_refs = [&dense];
        let onehot_refs = [&onehot];
        let dense_batch =
            <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&dense_refs).unwrap();
        let onehot_batch =
            <OneHotPoly<F> as RootOpeningSource<F, D>>::opening_batch(&onehot_refs).unwrap();
        let plan = SubringCoefficientPackingPlan { tables: &tables };

        assert!(matches!(
            CpuBackend::<F, E>::for_arithmetic_tests().coefficient_packing_partials_batch(
                None,
                dense_batch,
                plan
            ),
            Err(AkitaError::InvalidSize {
                expected: 6,
                actual: 8,
            })
        ));
        assert!(matches!(
            CpuBackend::<F, E>::for_arithmetic_tests().coefficient_packing_partials_batch(None, onehot_batch, plan),
            Err(AkitaError::InvalidSize {
                expected,
                actual,
            }) if expected == 6 * D && actual == 8 * D
        ));
    }

    #[test]
    fn onehot_scatter_matches_dense_with_nontrivial_embedding_stride() {
        const LARGE_D: usize = 1024;
        let geometry = SubringCoefficientPackingGeometry::try_new(4, LARGE_D, 64).unwrap();
        assert_eq!(geometry.subring_embedding_stride(), 16);
        let public_point = (0..11)
            .map(|index| E::from_u64((index + 7) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            2,
            4,
            11,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        let hot = [17usize, 1009usize];
        let dense = DensePoly::from_ring_coeffs(
            hot.iter()
                .map(|&hot_index| {
                    CyclotomicRing::<F, LARGE_D>::from_coefficients(std::array::from_fn(
                        |coefficient| F::from_u64(u64::from(coefficient == hot_index)),
                    ))
                })
                .collect(),
        )
        .unwrap();
        let onehot = OneHotPoly::<F>::new(LARGE_D, hot.map(Some).to_vec()).unwrap();
        let dense_refs = [&dense];
        let onehot_refs = [&onehot];
        let dense_batch =
            <DensePoly<F> as RootOpeningSource<F, LARGE_D>>::opening_batch(&dense_refs).unwrap();
        let onehot_batch =
            <OneHotPoly<F> as RootOpeningSource<F, LARGE_D>>::opening_batch(&onehot_refs).unwrap();
        let plan = SubringCoefficientPackingPlan { tables: &tables };
        let dense_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, dense_batch, plan)
            .unwrap();
        let onehot_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, onehot_batch, plan)
            .unwrap();
        assert_eq!(dense_partials, onehot_partials);
    }

    #[test]
    fn onehot_chunk_spanning_packing_blocks_matches_dense_at_boundaries() {
        const ONEHOT_K: usize = 2048;
        const NUM_POSITIONS: usize = 16;
        const POSITIONS_PER_BLOCK: usize = 4;
        const _: () = assert!(ONEHOT_K > D * POSITIONS_PER_BLOCK);
        let geometry = SubringCoefficientPackingGeometry::try_new(4, D, 64).unwrap();
        let public_point = (0..12)
            .map(|index| E::from_u64((index + 11) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            NUM_POSITIONS,
            POSITIONS_PER_BLOCK,
            12,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        let hot_by_claim = [
            [Some(1023usize), Some(17usize)],
            [Some(1024usize), Some(2047usize)],
            [Some(1025usize), None],
        ];
        let onehot = hot_by_claim
            .iter()
            .map(|indices| OneHotPoly::<F>::new(ONEHOT_K, indices.to_vec()).unwrap())
            .collect::<Vec<_>>();
        let dense = hot_by_claim
            .iter()
            .map(|indices| {
                let hot_fields = indices
                    .iter()
                    .enumerate()
                    .filter_map(|(chunk, hot)| hot.map(|hot| chunk * ONEHOT_K + hot))
                    .collect::<Vec<_>>();
                DensePoly::from_ring_coeffs(
                    (0..NUM_POSITIONS)
                        .map(|position| {
                            CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(
                                |coefficient| {
                                    let field = position * D + coefficient;
                                    F::from_u64(u64::from(hot_fields.contains(&field)))
                                },
                            ))
                        })
                        .collect(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let onehot_refs = onehot.iter().collect::<Vec<_>>();
        let dense_refs = dense.iter().collect::<Vec<_>>();
        let onehot_batch =
            <OneHotPoly<F> as RootOpeningSource<F, D>>::opening_batch(&onehot_refs).unwrap();
        let dense_batch =
            <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&dense_refs).unwrap();
        let plan = SubringCoefficientPackingPlan { tables: &tables };
        let onehot_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, onehot_batch, plan)
            .unwrap();
        let dense_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, dense_batch, plan)
            .unwrap();

        assert_eq!(onehot_partials, dense_partials);
    }

    #[test]
    fn recursive_live_prefix_matches_zero_padded_dense_source() {
        let tables = prepared_tables();
        let live_digits = (0..300)
            .map(|index| match index % 5 {
                0 => -1,
                1 => 1,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let recursive = RecursiveWitnessFlat::from_i8_digits(live_digits.clone())
            .align_for_commitment_ring_dim(D)
            .unwrap();
        let mut padded = live_digits;
        padded.resize(2 * D, 0);
        let rings = padded
            .chunks_exact(D)
            .map(|coefficients| {
                CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|index| {
                    F::from_i8(coefficients[index])
                }))
            })
            .collect::<Vec<_>>();
        let dense = DensePoly::from_ring_coeffs(rings).unwrap();
        let dense_refs = [&dense];
        let recursive_refs = [&recursive];
        let dense_batch =
            <DensePoly<F> as RootOpeningSource<F, D>>::opening_batch(&dense_refs).unwrap();
        let recursive_batch =
            <RecursiveWitnessFlat as RootOpeningSource<F, D>>::opening_batch(&recursive_refs)
                .unwrap();
        let plan = SubringCoefficientPackingPlan { tables: &tables };
        let dense_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, dense_batch, plan)
            .unwrap();
        let recursive_partials = CpuBackend::<F, E>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, recursive_batch, plan)
            .unwrap();
        assert_eq!(dense_partials, recursive_partials);
    }

    #[test]
    fn prepared_point_rejects_same_ring_count_with_different_source_arity() {
        type Base = Prime128OffsetA7F7;
        const RING_D: usize = 128;
        let geometry = SubringCoefficientPackingGeometry::try_new(1, RING_D, 64).unwrap();
        let public_point = (0..6)
            .map(|index| Base::from_u64((index + 1) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            1,
            1,
            6,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point.clone()).unwrap();
        let lower_arity = DensePoly::from_field_evals(5, vec![Base::one(); 32]).unwrap();
        let refs = [&lower_arity];
        let batch =
            <DensePoly<Base> as RootOpeningSource<Base, RING_D>>::opening_batch(&refs).unwrap();
        assert!(CpuBackend::<Base, Base>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(
                None,
                batch,
                SubringCoefficientPackingPlan { tables: &tables },
            )
            .is_err());
    }
}

/// The small-integer partials against the generic loop on random geometries,
/// digit ranges up to the full i8 range (one-sided and single-valued too),
/// zero-padded views, several thread counts, and every field shape: those
/// that take the small-integer path (`!SUM_IS_EXACT`) and two that keep the
/// generic loop. Adopted from a review probe.
#[cfg(all(test, feature = "parallel"))]
mod small_source_oracle {
    use crate::sources::block_digits::PackedDigits;
    use crate::sources::dense::{digit_seam_packing_partials, seam_packing_partials};
    use crate::sources::packed_digits::PackedSignedDigits;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{
        FpExtEncoding, PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables,
    };
    use jolt_field::{CanonicalEncoding, Ext2, ExtField, Field, FpExt4, FpExt8, Unreduced};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn probe<F, E, const D: usize>(seed: u64, trials: usize) -> usize
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + FpExtEncoding<F> + jolt_field::MulBaseUnreduced<F>,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut compared = 0;
        for trial in 0..trials {
            let positions = rng.gen_range(1..=13usize);
            let per_block = 1usize << rng.gen_range(0..=3);
            let num_vars = (positions.next_power_of_two() * D).ilog2() as usize;
            let Ok(geometry) = SubringCoefficientPackingGeometry::try_new(E::DEGREE, D, 64) else {
                return 0;
            };
            let public_point = (0..num_vars)
                .map(|_| E::from_u64(rng.gen::<u64>()))
                .collect::<Vec<_>>();
            let point = PreparedSubringCoefficientPackingPoint::new(
                geometry,
                BasisMode::Lagrange,
                positions,
                per_block,
                num_vars,
                &public_point,
            )
            .unwrap();
            let tables = SubringCoefficientPackingTables::new(point).unwrap();
            let fused = super::FusedPackingWeights::new(&tables).unwrap();
            // A random digit range, including the i8 extremes and one-sided ranges.
            let (lo, hi): (i8, i8) = match trial % 6 {
                0 => (-128, 127),
                1 => (0, rng.gen_range(0..=127)),
                2 => (rng.gen_range(-128..=-1), 0),
                3 => (-128, -128),
                4 => (127, 127),
                _ => {
                    let a = rng.gen_range(-128..=127i16);
                    let b = rng.gen_range(-128..=127i16);
                    (a.min(b) as i8, a.max(b) as i8)
                }
            };
            // Stored digits may be shorter than the positions (zero-padded view).
            let stored = if trial % 3 == 0 {
                rng.gen_range(0..=positions * D)
            } else {
                positions * D
            };
            let digits = (0..stored)
                .map(|_| rng.gen_range(i16::from(lo)..=i16::from(hi)) as i8)
                .collect::<Vec<_>>();
            let packed = PackedSignedDigits::from_i8_digits_auto(digits);
            let view = packed.zero_padded(positions * D).unwrap();
            let source = PackedDigits {
                digits: view,
                num_rings: positions,
            };
            let lives = [
                positions * D,
                rng.gen_range(0..=positions * D),
                rng.gen_range(0..=positions * D),
                (positions - 1) * D + 1,
            ];
            for live in lives {
                let expected = seam_packing_partials::<F, E, _, D>(&source, live, num_vars, &fused);
                let got = digit_seam_packing_partials::<F, E, D>(&source, live, num_vars, &fused);
                match (&expected, &got) {
                    (Ok(a), Ok(b)) => assert_eq!(a, b, "seed {seed} trial {trial} live {live}"),
                    (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}")),
                    _ => panic!("outcome differs seed {seed} trial {trial} live {live}: {expected:?} vs {got:?}"),
                }
                compared += 1;
            }
        }
        compared
    }

    fn run<F, E, const D: usize>(label: &str, trials: usize)
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F> + FpExtEncoding<F> + jolt_field::MulBaseUnreduced<F>,
    {
        let compared = probe::<F, E, D>(0x5eed ^ D as u64, trials);
        eprintln!(
            "small-source oracle {label} D={D} sum_is_exact={} compared={compared}",
            <E as Unreduced>::SUM_IS_EXACT
        );
        assert!(compared > 0, "{label}: geometry rejected");
    }

    #[test]
    fn small_integer_partials_match_the_generic_loop_on_every_field_shape() {
        use jolt_field::{
            Prime128Offset275 as P128, Prime128OffsetA7F7 as Q128, Prime32Offset99 as P32,
            Prime64Offset59 as P64,
        };
        let pools = [1usize, 3, 16];
        for threads in pools {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(64 << 20)
                .build()
                .unwrap();
            pool.install(|| {
                run::<P128, P128, 512>("p128", 60);
                run::<P128, P128, 1024>("p128", 20);
                run::<Q128, Q128, 128>("q128", 60);
                run::<P64, P64, 256>("p64", 60);
                run::<P32, P32, 128>("p32", 60);
                run::<P32, FpExt8<P32>, 512>("p32-ext8", 30);
                run::<P128, Ext2<P128>, 128>("p128-ext2", 40);
                run::<P128, FpExt4<P128>, 256>("p128-ext4", 30);
                run::<P64, FpExt4<P64>, 256>("p64-ext4", 30);
                run::<P64, Ext2<P64>, 256>("p64-ext2(exact)", 20);
                run::<P32, FpExt4<P32>, 256>("p32-ext4(exact)", 20);
            });
        }
    }
}
