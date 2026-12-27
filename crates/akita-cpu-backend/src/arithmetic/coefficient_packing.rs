//! Shared checked construction for coefficient-packing backend kernels.

#[path = "coefficient_packing_i16.rs"]
mod i16_kernel;
#[cfg(target_arch = "aarch64")]
#[path = "coefficient_packing_pairs.rs"]
mod paired;
#[path = "coefficient_packing_stride8.rs"]
mod stride8;

pub(crate) use i16_kernel::try_i16_coefficient_packing_partials;
pub(crate) use stride8::bit_coefficient_packing_partials_stride8;
#[cfg(test)]
pub(crate) use stride8::tests::take_last_fill as take_last_stride8_fill;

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

/// The signed base-8 digit alphabet, in increasing order.
const SMALL_DIGITS: [i8; 8] = [-4, -3, -2, -1, 0, 1, 2, 3];

/// Index of `digit` in `SMALL_DIGITS`; a digit outside that alphabet maps to
/// an index of at least `SMALL_DIGITS.len()`.
#[inline]
fn small_digit_index(digit: i8) -> u8 {
    digit.wrapping_sub(SMALL_DIGITS[0]) as u8
}

/// Whether every digit of one ring lies in `SMALL_DIGITS`.
///
/// The alphabet has a power-of-two size, so the indices are all below it
/// exactly when their bitwise OR is.
fn is_small_digit_ring(digits: &[i8]) -> bool {
    let seen = digits
        .iter()
        .fold(0u8, |seen, &digit| seen | small_digit_index(digit));
    usize::from(seen) < SMALL_DIGITS.len()
}

/// Position × packing weights tied to the prepared tables that produced them.
pub(crate) struct FusedPackingWeights<'a, E: Field> {
    tables: &'a akita_types::SubringCoefficientPackingTables<E>,
    values: Vec<E>,
    /// Byte tables of the stride-eight packed bit kernel, built by the first
    /// opening of the batch that kernel serves and read by the later ones.
    stride8_tables: stride8::PositionTables,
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
        Ok(Self {
            tables,
            values,
            stride8_tables: stride8::PositionTables::default(),
        })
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

    /// Test hook: how many times the stride-eight packed bit kernel built
    /// its position tables from these weights, and how many openings it
    /// served with them.
    #[cfg(test)]
    pub(crate) fn stride8_table_builds_and_reads(&self) -> (usize, usize) {
        self.stride8_tables.builds_and_reads()
    }
}

/// Construct canonical partials from an A-ring position source.
///
/// The source callback runs once per position. Dense sources borrow their ring
/// coefficients, while packed recursive sources decode one D-sized ring into an
/// owned array. The arithmetic loop is shared and reads the prepared position
/// through `coefficient` without repeating source validation or decoding.
///
/// `small_digits` returns the stored digits of a position when
/// `coefficient(position, k, ring)` is `F::from_i8` of digit `k` for every
/// `k`, and `None` otherwise. With deferred reduction at strides up to 8, a
/// ring whose digits all lie in `SMALL_DIGITS` adds, per weight, one of the
/// eight reduced products `weight * digit` to a reduced sum in place of one
/// deferred product per coefficient. Both forms sum the same field products,
/// so the reduced totals agree.
#[tracing::instrument(skip_all, name = "coefficient_packing_partials")]
pub(crate) fn coefficient_packing_partials_from_position_source<F, E, P, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    nonzero_positions: usize,
    position_at: impl Fn(usize) -> Result<P, AkitaError> + Sync,
    coefficient: impl Fn(usize, usize, &P) -> F + Sync,
    small_digits: impl Fn(usize, &P) -> Option<&[i8; D]> + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F>,
    P: Sync,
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
            let packed = if E::SUM_IS_EXACT {
                let mut products = zero_vec::<<E as Unreduced>::Product>(s)?;
                let mut small_sums = zero_vec::<E>(s)?;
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
                        let digits = small_digits(position, &source_position)
                            .filter(|digits| is_small_digit_ring(digits.as_slice()));
                        if let Some(digits) = digits {
                            for (packing_index, &weight) in weights.iter().enumerate() {
                                let multiples =
                                    SMALL_DIGITS.map(|digit| weight.mul_base(F::from_i8(digit)));
                                let column = digits[packing_index..].iter().step_by(stride);
                                for (sum, &digit) in small_sums.iter_mut().zip(column) {
                                    *sum += multiples[usize::from(small_digit_index(digit))];
                                }
                            }
                            continue;
                        }
                        for (packing_index, &weight) in weights.iter().enumerate() {
                            for (subring_index, accumulator) in products.iter_mut().enumerate() {
                                let coefficient_index = subring_index * stride + packing_index;
                                let source =
                                    coefficient(position, coefficient_index, &source_position);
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
                                let source =
                                    coefficient(position, coefficient_index, &source_position);
                                *accumulator += weight.mul_base_unreduced(source);
                                coefficient_index += 1;
                            }
                        }
                        debug_assert_eq!(coefficient_index, D);
                    }
                }
                products
                    .into_iter()
                    .zip(small_sums)
                    .map(|(product, small_sum)| E::reduce_product(product) + small_sum)
                    .collect()
            } else {
                let mut reduced = zero_vec::<E>(s)?;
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
                                    "reduced coefficient-packing position overflow".into(),
                                )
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

/// Embedding stride served by `bit_coefficient_packing_partials`: one subring
/// index reads this many coefficients of a ring.
pub(crate) const BIT_STRIDE: usize = 4;

/// Number of subsets of the `BIT_STRIDE` fused weights of one ring.
const BIT_SUBSETS: usize = 1 << BIT_STRIDE;

/// The low bit of each byte of a word of `BIT_STRIDE` coefficients.
const BIT_WORD_LOW_BITS: u32 = 0x0101_0101;

/// Multiplier that moves the low bit of byte `j` of a word to bit `24 + j`.
/// On a word masked by `BIT_WORD_LOW_BITS`, the partial products that stay
/// inside the word occupy distinct bits, so no carry reaches bits 24 to 27
/// and no bit above 27 is set.
const BIT_WORD_GATHER: u32 = (1 << 24) | (1 << 17) | (1 << 10) | (1 << 3);

/// The coefficients of one subring index as one little-endian word.
#[inline]
fn bit_word(cells: [i8; BIT_STRIDE]) -> u32 {
    u32::from_le_bytes(cells.map(|cell| cell as u8))
}

/// Whether every byte of `word` is 0 or 1.
#[inline]
fn is_bit_word(word: u32) -> bool {
    (word & !BIT_WORD_LOW_BITS) == 0
}

/// The index whose bit `j` is the low bit of byte `j` of `word`. It is below
/// `BIT_SUBSETS` for every word.
#[inline]
fn subset_index(word: u32) -> usize {
    ((word & BIT_WORD_LOW_BITS).wrapping_mul(BIT_WORD_GATHER) >> 24) as usize
}

/// The sum of every subset of `weights`: entry `index` is the sum of the
/// weights `j` for which bit `j` of `index` is set.
fn subset_sums<E: Field>(weights: &[E; BIT_STRIDE]) -> [E; BIT_SUBSETS] {
    let mut sums = [E::zero(); BIT_SUBSETS];
    for (bit, &weight) in weights.iter().enumerate() {
        // The subsets that hold weight `bit` and no later weight are the
        // subsets of the earlier weights with this weight added.
        let (below, above) = sums.split_at_mut(1 << bit);
        above[0] = weight;
        for (sum, &base) in above.iter_mut().zip(below.iter()).skip(1) {
            *sum = base + weight;
        }
    }
    sums
}

/// Construct canonical partials from a source whose coefficients are all 0
/// or 1, at any embedding stride that is a positive multiple of `BIT_STRIDE`.
///
/// `ring_at(position)` returns the zero-extended coefficients of one ring.
/// The partial of subring index `k` of a block is the sum, over the block's
/// live positions and the packing indices `j`, of the fused weight of
/// `(position, j)` for each coefficient `k * stride + j` equal to 1. Each
/// `BIT_STRIDE`-coefficient group of a subring index selects a subset of its
/// four fused weights, so a ring adds one tabulated subset sum per group.
/// Every field addition returns the reduced element, so the partials equal
/// those of `coefficient_packing_partials_from_position_source` on the same
/// coefficients.
///
/// # Errors
///
/// A ring that holds a coefficient other than 0 or 1 is rejected with
/// [`AkitaError::InvalidInput`], and so is every source that contains one.
#[tracing::instrument(skip_all, name = "coefficient_packing_bit_partials")]
pub(crate) fn bit_coefficient_packing_partials<F, E, const D: usize>(
    fused_weights: &FusedPackingWeights<'_, E>,
    source_num_vars: usize,
    ring_at: impl Fn(usize) -> Result<[i8; D], AkitaError> + Sync,
) -> Result<Vec<F>, AkitaError>
where
    F: Field + jolt_field::CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F>,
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
    let stride = geometry.subring_embedding_stride();
    if stride == 0 || !stride.is_multiple_of(BIT_STRIDE) {
        return Err(AkitaError::InvalidSetup(
            "bit coefficient packing requires an embedding stride that is a positive multiple of four"
                .into(),
        ));
    }
    let num_blocks = point.num_live_blocks();
    let partial_width = geometry.partial_base_field_width();
    let output_len = num_blocks.checked_mul(partial_width).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing output length overflow".into())
    })?;
    let s = geometry.challenge_subring_dimension();
    // The paired table is 4 KiB per two positions. Amortize its construction
    // over many blocks and cap the total shared table at 8 MiB.
    #[cfg(target_arch = "aarch64")]
    if D == 512
        && stride == BIT_STRIDE
        && E::DEGREE == 2
        && std::any::TypeId::of::<F>() == std::any::TypeId::of::<jolt_field::Prime64Offset59>()
        && num_blocks >= 32
        && (2..=4096).contains(&point.num_positions_per_block())
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        let mut output = zero_vec::<F>(output_len)?;
        // SAFETY: NEON was detected, and F is the canonical 64-bit prime.
        unsafe {
            paired::fill(
                fused_weights.values(),
                point.num_live_positions(),
                &mut output,
                ring_at,
            )?;
        }
        return Ok(output);
    }
    let groups_per_coeff = stride / BIT_STRIDE;
    let fused_values = fused_weights.values();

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
                .min(point.num_positions_per_block());
            let mut sums = zero_vec::<E>(s)?;
            let positions = first_position..first_position + live_in_block;
            let ring_weights = fused_values.chunks_exact(stride);
            if groups_per_coeff == 1 {
                for (position, weights) in positions.zip(ring_weights) {
                    let ring = ring_at(position)?;
                    let (weight_groups, _) = weights.as_chunks::<BIT_STRIDE>();
                    let table = subset_sums(&weight_groups[0]);
                    let (groups, _) = ring.as_chunks::<BIT_STRIDE>();
                    let mut seen = 0;
                    for (sum, &group) in sums.iter_mut().zip(groups) {
                        let word = bit_word(group);
                        seen |= word;
                        *sum += table[subset_index(word)];
                    }
                    if !is_bit_word(seen) {
                        return Err(AkitaError::InvalidInput(
                            "bit coefficient packing met a coefficient other than 0 or 1".into(),
                        ));
                    }
                }
            } else {
                let mut tables = vec![[E::zero(); BIT_SUBSETS]; groups_per_coeff];
                for (position, weights) in positions.zip(ring_weights) {
                    let ring = ring_at(position)?;
                    let (weight_groups, _) = weights.as_chunks::<BIT_STRIDE>();
                    for (table, weight_group) in tables.iter_mut().zip(weight_groups) {
                        *table = subset_sums(weight_group);
                    }
                    let (ring_groups, _) = ring.as_chunks::<BIT_STRIDE>();
                    let mut seen = 0;
                    for (sum, subring_groups) in sums
                        .iter_mut()
                        .zip(ring_groups.chunks_exact(groups_per_coeff))
                    {
                        for (table, &group) in tables.iter().zip(subring_groups) {
                            let word = bit_word(group);
                            seen |= word;
                            *sum += table[subset_index(word)];
                        }
                    }
                    if !is_bit_word(seen) {
                        return Err(AkitaError::InvalidInput(
                            "bit coefficient packing met a coefficient other than 0 or 1".into(),
                        ));
                    }
                }
            }

            let mut output_coordinates = zero_vec::<F>(partial_width)?;
            for (subring_index, coefficient) in sums.into_iter().enumerate() {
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
    use super::{is_small_digit_ring, SMALL_DIGITS};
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
        CanonicalEncoding, Ext2, ExtField, Field, FpExt4, One, Prime128Offset6A23801F,
        Prime32Offset99, Prime64Offset59, Ring,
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
        assert_dense_matches_reference::<Prime128Offset6A23801F, Prime128Offset6A23801F, 128>(64);
    }

    fn next_digit(state: &mut u32, modulus: u32) -> i8 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*state >> 16) % modulus) as i8
    }

    /// Eight rings in two blocks of four. Rings 0 to 3 stay in the signed
    /// base-8 alphabet (ring 1 is all -4, ring 2 all 3, ring 3 all zero); rings
    /// 4 to 6 each leave it, and ring 7 stays in it.
    fn mixed_alphabet_digits<const RING_D: usize>() -> Vec<i8> {
        let mut state = 0x9e37_79b9;
        let mut digits = vec![0i8; 8 * RING_D];
        for digit in &mut digits {
            *digit = next_digit(&mut state, 8) - 4;
        }
        digits[RING_D..2 * RING_D].fill(-4);
        digits[2 * RING_D..3 * RING_D].fill(3);
        digits[3 * RING_D..4 * RING_D].fill(0);
        digits[4 * RING_D + 5] = 4;
        digits[6 * RING_D - 1] = -5;
        for digit in &mut digits[6 * RING_D..7 * RING_D] {
            *digit = next_digit(&mut state, 17) - 8;
        }
        digits[6 * RING_D] = 8;
        digits[6 * RING_D + 1] = -8;
        digits
    }

    fn assert_small_digits_match_general<T, U, const RING_D: usize>(s: usize)
    where
        T: Field + CanonicalEncoding + Ring,
        U: ExtField<T> + FpExtEncoding<T> + Ring + jolt_field::MulBaseUnreduced<T>,
    {
        let geometry = SubringCoefficientPackingGeometry::try_new(U::DEGREE, RING_D, s).unwrap();
        let point_len = (8 * RING_D).trailing_zeros() as usize;
        let public_point = (0..point_len)
            .map(|index| U::from_u64((index + 7) as u64))
            .collect::<Vec<_>>();
        let point = PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            8,
            4,
            point_len,
            &public_point,
        )
        .unwrap();
        let tables = SubringCoefficientPackingTables::new(point).unwrap();
        let plan = SubringCoefficientPackingPlan { tables: &tables };
        let digits = mixed_alphabet_digits::<RING_D>();
        let rings = digits
            .chunks_exact(RING_D)
            .map(|ring| {
                CyclotomicRing::<T, RING_D>::from_coefficients(std::array::from_fn(|index| {
                    T::from_i8(ring[index])
                }))
            })
            .collect::<Vec<_>>();
        let dense = DensePoly::from_ring_coeffs(rings).unwrap();
        let recursive = RecursiveWitnessFlat::from_i8_digits(digits)
            .align_for_commitment_ring_dim(RING_D)
            .unwrap();
        let dense_refs = [&dense];
        let recursive_refs = [&recursive];
        let dense_batch =
            <DensePoly<T> as RootOpeningSource<T, RING_D>>::opening_batch(&dense_refs).unwrap();
        let recursive_batch =
            <RecursiveWitnessFlat as RootOpeningSource<T, RING_D>>::opening_batch(&recursive_refs)
                .unwrap();
        let general = CpuBackend::<T, U>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, dense_batch, plan)
            .unwrap();
        let small = CpuBackend::<T, U>::for_arithmetic_tests()
            .coefficient_packing_partials_batch(None, recursive_batch, plan)
            .unwrap();
        assert_eq!(small, general);
    }

    #[test]
    fn small_digit_ring_check_accepts_exactly_the_signed_base_8_alphabet() {
        for digit in i8::MIN..=i8::MAX {
            assert_eq!(
                is_small_digit_ring(&[0, digit, -4, 3]),
                SMALL_DIGITS.contains(&digit)
            );
        }
        assert!(is_small_digit_ring(&[]));
        assert!(is_small_digit_ring(&SMALL_DIGITS));
    }

    #[test]
    fn small_digit_rings_match_the_general_kernel() {
        assert_small_digits_match_general::<Prime32Offset99, FpExt4<Prime32Offset99>, 256>(64);
        assert_small_digits_match_general::<Prime64Offset59, Ext2<Prime64Offset59>, 128>(64);
        assert_small_digits_match_general::<Prime64Offset59, Ext2<Prime64Offset59>, 512>(128);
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
        type Base = Prime128Offset6A23801F;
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

#[cfg(test)]
mod bit_tests {
    use super::*;
    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_partials;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
    use jolt_field::{FpExt4, Prime32Offset99, Ring};

    type B = Prime32Offset99;
    type X = FpExt4<B>;
    type Rings = [[i8; RING]; POSITIONS];
    type Tables = SubringCoefficientPackingTables<X>;

    const RING: usize = 256;
    const SUBRING: usize = 64;
    const POSITIONS: usize = 2;
    const PER_BLOCK: usize = 4;
    const VARS: usize = 9;

    /// A point coordinate with every extension part nonzero.
    fn coordinate(index: usize) -> X {
        X::from_base_fn(|part| B::from_u64((7 + 5 * index + 3 * part) as u64))
    }

    fn tables() -> Tables {
        let geometry = SubringCoefficientPackingGeometry::try_new(4, RING, SUBRING).unwrap();
        let public_point = (0..VARS).map(coordinate).collect::<Vec<_>>();
        PreparedSubringCoefficientPackingPoint::new(
            geometry,
            BasisMode::Lagrange,
            POSITIONS,
            PER_BLOCK,
            VARS,
            &public_point,
        )
        .and_then(SubringCoefficientPackingTables::new)
        .unwrap()
    }

    /// Rings of bits: the first pseudo-random, the second all ones.
    fn bit_rings() -> Rings {
        let mut state = 0x9e37_79b9u32;
        let mut rings = [[1; RING]; POSITIONS];
        for cell in &mut rings[0] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *cell = ((state >> 16) & 1) as i8;
        }
        rings
    }

    /// The bit kernel on resident rings.
    fn kernel(rings: &Rings, tables: &Tables) -> Result<Vec<B>, AkitaError> {
        let weights = FusedPackingWeights::new(tables)?;
        let ring_at = |position: usize| Ok(rings[position]);
        bit_coefficient_packing_partials::<B, X, RING>(&weights, VARS, ring_at)
    }

    /// The flat reference's partials of resident rings.
    fn reference(rings: &Rings, tables: &Tables) -> Vec<B> {
        let source = rings
            .as_flattened()
            .iter()
            .map(|&value| B::from_i8(value))
            .collect::<Vec<_>>();
        coefficient_packing_partials::<B, X>(
            tables.point().geometry(),
            POSITIONS,
            PER_BLOCK,
            &source,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap()
    }

    #[test]
    fn subset_index_reads_the_low_bit_of_each_byte() {
        for index in 0..BIT_SUBSETS {
            let cells = std::array::from_fn(|bit| ((index >> bit) & 1) as i8);
            let word = bit_word(cells);
            assert!(is_bit_word(word));
            assert_eq!(subset_index(word), index);
        }
    }

    #[test]
    fn bit_word_check_accepts_exactly_bytes_zero_and_one() {
        for slot in 0..BIT_STRIDE {
            for value in i8::MIN..=i8::MAX {
                let mut cells = [1; BIT_STRIDE];
                cells[slot] = value;
                let word = bit_word(cells);
                assert_eq!(is_bit_word(word), (0..=1).contains(&value));
                assert!(subset_index(word) < BIT_SUBSETS);
            }
        }
    }

    #[test]
    fn subset_sums_add_the_weights_selected_by_each_index() {
        let tables = tables();
        let fused = FusedPackingWeights::new(&tables).unwrap();
        let (ring_weights, _) = fused.values().as_chunks::<BIT_STRIDE>();
        for weights in ring_weights {
            for (index, &sum) in subset_sums(weights).iter().enumerate() {
                let mut expected = X::from_u64(0);
                for (bit, &weight) in weights.iter().enumerate() {
                    if ((index >> bit) & 1) == 1 {
                        expected += weight;
                    }
                }
                assert_eq!(sum, expected);
            }
        }
    }

    #[test]
    fn bit_kernel_matches_the_flat_reference() {
        let tables = tables();
        let (zeros, ones) = ([[0; RING]; POSITIONS], [[1; RING]; POSITIONS]);
        for rings in [bit_rings(), zeros, ones] {
            let got = kernel(&rings, &tables).unwrap();
            assert_eq!(got, reference(&rings, &tables));
        }
    }

    #[test]
    fn bit_kernel_rejects_a_coefficient_other_than_a_bit() {
        let tables = tables();
        for stray in [2, -1, 3, i8::MIN, i8::MAX] {
            for cell in [0, 5, RING - 1, RING, 2 * RING - 1] {
                let mut rings = bit_rings();
                rings.as_flattened_mut()[cell] = stray;
                let got = kernel(&rings, &tables);
                assert!(matches!(got, Err(AkitaError::InvalidInput(_))));
            }
        }
    }
}
