use akita_error::AkitaError;
#[cfg(test)]
use akita_types::DigitBlocks;

/// A single unblinded polynomial with equally wide slices already has the
/// matrix's input layout. Other plans need padding or randomness assembly.
pub(crate) fn full_outer_slice_views<'a, const D: usize>(
    inputs: &[&'a [[i8; D]]],
    geometry: &akita_params::CommitmentSliceGeometry,
) -> Option<std::slice::ChunksExact<'a, [i8; D]>> {
    let [planes] = *inputs else { return None };
    let width = geometry.physical_input_width();
    let ranges = geometry.block_ranges();
    if geometry.blinding_cols() != 0
        || geometry.num_polynomials() != 1
        || width == 0
        || width.checked_mul(ranges.len()) != Some(planes.len())
        || !ranges
            .iter()
            .all(|r| r.len() == geometry.max_blocks_per_slice())
    {
        return None;
    }
    Some(planes.chunks_exact(width))
}

/// View flat slice-major randomness coefficients as `D`-coefficient rings.
pub(crate) fn randomness_planes<const D: usize>(
    randomness: &[i8],
) -> Result<Vec<[i8; D]>, AkitaError> {
    randomness
        .chunks(D)
        .map(|ring| {
            <[i8; D]>::try_from(ring).map_err(|_| {
                AkitaError::Internal("hiding randomness is not a whole number of rings".into())
            })
        })
        .collect()
}

/// Validate one committed group's per-polynomial plane counts, then stream its
/// canonical B slices through one reusable physical-width buffer.
///
/// `randomness` holds the slice-major blinding rings, with
/// `geometry.blinding_cols()` rings after each slice's padded message columns.
/// It is empty for a clear commitment.
pub(crate) fn for_each_outer_slice_input<'a, const D_B: usize>(
    polynomial_planes: impl IntoIterator<Item = &'a [[i8; D_B]]>,
    randomness: &[[i8; D_B]],
    geometry: &akita_params::CommitmentSliceGeometry,
    mut consume: impl FnMut(&[[i8; D_B]]) -> Result<(), AkitaError>,
) -> Result<(), AkitaError> {
    if randomness.len() != geometry.total_blinding_cols()? {
        return Err(AkitaError::Internal(
            "B slice randomness disagrees with the frozen randomness width".into(),
        ));
    }
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let num_live_blocks = geometry
        .block_ranges()
        .last()
        .map(|range| range.end)
        .ok_or_else(|| AkitaError::Internal("B commitment has no slices".into()))?;
    let expected_planes = num_live_blocks
        .checked_mul(per_block)
        .ok_or_else(|| AkitaError::Internal("B slice plane count overflow".into()))?;
    let polynomial_planes = polynomial_planes.into_iter().collect::<Vec<_>>();
    if polynomial_planes.is_empty()
        || polynomial_planes
            .iter()
            .any(|planes| planes.len() != expected_planes)
    {
        return Err(AkitaError::Internal(
            "B slice digit planes disagree with frozen block geometry".into(),
        ));
    }

    if let Some(mut views) = full_outer_slice_views(&polynomial_planes, geometry) {
        return views.try_for_each(consume);
    }
    let max_blocks = geometry.max_blocks_per_slice();
    let expected_width = geometry.physical_input_width();
    let mut input = Vec::with_capacity(expected_width);
    let mut slice_randomness = randomness.chunks(geometry.blinding_cols().max(1));
    for range in geometry.block_ranges() {
        input.clear();
        let plane_start = range
            .start
            .checked_mul(per_block)
            .ok_or_else(|| AkitaError::Internal("B slice input start offset overflow".into()))?;
        let plane_end = range
            .end
            .checked_mul(per_block)
            .ok_or_else(|| AkitaError::Internal("B slice input end offset overflow".into()))?;
        for planes in &polynomial_planes {
            input.extend_from_slice(planes.get(plane_start..plane_end).ok_or_else(|| {
                AkitaError::Internal("B slice plane range exceeds frozen digit storage".into())
            })?);
            let padding = (max_blocks - range.len())
                .checked_mul(per_block)
                .ok_or_else(|| AkitaError::Internal("B slice padding overflow".into()))?;
            let padded_len = input
                .len()
                .checked_add(padding)
                .filter(|len| *len <= geometry.message_input_width())
                .ok_or_else(|| {
                    AkitaError::Internal(
                        "padded B slice input exceeds physical matrix width".into(),
                    )
                })?;
            input.resize(padded_len, [0i8; D_B]);
        }
        if geometry.blinding_cols() != 0 {
            input.extend_from_slice(slice_randomness.next().ok_or_else(|| {
                AkitaError::Internal("B slice randomness is missing a slice".into())
            })?);
        }
        if input.len() != expected_width {
            return Err(AkitaError::Internal(
                "assembled B slice input width differs from physical matrix width".into(),
            ));
        }
        consume(&input)?;
    }
    Ok(())
}

#[cfg(test)]
fn validate_outer_slice_digits<'a, const D_B: usize>(
    polynomial_digits: impl IntoIterator<Item = &'a DigitBlocks>,
    geometry: &akita_params::CommitmentSliceGeometry,
) -> Result<Vec<&'a [[i8; D_B]]>, AkitaError> {
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let num_live_blocks = geometry
        .block_ranges()
        .last()
        .map(|range| range.end)
        .ok_or_else(|| AkitaError::InvalidSetup("B commitment has no slices".into()))?;
    polynomial_digits
        .into_iter()
        .map(|digits| {
            if digits.block_count() != num_live_blocks
                || digits.block_sizes().iter().any(|&size| size != per_block)
            {
                return Err(AkitaError::InvalidSetup(
                    "B slice input does not match the frozen block geometry".into(),
                ));
            }
            digits.typed_planes::<D_B>()
        })
        .collect()
}

#[cfg(test)]
fn outer_slice_inputs<const D_B: usize>(
    polynomial_digits: &[&DigitBlocks],
    geometry: &akita_params::CommitmentSliceGeometry,
) -> Result<Vec<Vec<[i8; D_B]>>, AkitaError> {
    let mut inputs = Vec::with_capacity(geometry.slice_count().get());
    let polynomial_planes =
        validate_outer_slice_digits::<D_B>(polynomial_digits.iter().copied(), geometry)?;
    for_each_outer_slice_input::<D_B>(polynomial_planes, &[], geometry, |input| {
        inputs.push(input.to_vec());
        Ok(())
    })?;
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::CommitmentSliceGeometry;

    #[test]
    fn outer_slice_inputs_are_polynomial_major_and_zero_padded() {
        let first =
            DigitBlocks::new(vec![10, 11, 12, 13, 14], vec![1; 5], 1).expect("first digit blocks");
        let second =
            DigitBlocks::new(vec![20, 21, 22, 23, 24], vec![1; 5], 1).expect("second digit blocks");
        let geometry = CommitmentSliceGeometry::try_new(
            akita_params::CommitmentSliceCount::TWO,
            5,
            2,
            1,
            1,
            1,
            1,
        )
        .expect("slice geometry");

        let inputs = outer_slice_inputs::<1>(&[&first, &second], &geometry).expect("slice inputs");
        assert_eq!(
            inputs,
            vec![
                vec![[10], [11], [0], [20], [21], [0]],
                vec![[12], [13], [14], [22], [23], [24]],
            ]
        );
    }

    #[test]
    fn full_outer_slices_borrow_the_canonical_polynomial_planes() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0xacb1);
        for count in [
            akita_params::CommitmentSliceCount::TWO,
            akita_params::CommitmentSliceCount::FOUR,
        ] {
            let geometry = CommitmentSliceGeometry::try_new(count, 32, 1, 1, 1, 1, 1).unwrap();
            let planes: Vec<[i8; 8]> = (0..32).map(|_| rng.gen()).collect();
            let views: Vec<_> = full_outer_slice_views(&[&planes], &geometry)
                .unwrap()
                .collect();
            for (slice, range) in views.iter().zip(geometry.block_ranges()) {
                let reference = planes[range.clone()].to_vec();
                assert_eq!(*slice, reference);
                assert_eq!(slice.as_ptr(), planes[range.clone()].as_ptr());
            }
            assert!(full_outer_slice_views(&[&planes[..31]], &geometry).is_none());
            assert!(full_outer_slice_views(&[&planes, &planes], &geometry).is_none());
            let blinded = geometry.with_blinding_cols(1).unwrap();
            let padded = vec![[0i8; 8]; blinded.physical_input_width() * count.get()];
            assert!(full_outer_slice_views(&[&padded], &blinded).is_none());
        }
    }

    #[test]
    fn hiding_randomness_follows_each_padded_slice() {
        let digits = DigitBlocks::new(vec![1, 2, 3, 4, 5], vec![1; 5], 1).expect("digit blocks");
        let geometry = CommitmentSliceGeometry::try_new(
            akita_params::CommitmentSliceCount::TWO,
            5,
            1,
            1,
            1,
            1,
            1,
        )
        .and_then(|geometry| geometry.with_blinding_cols(2))
        .expect("slice geometry");
        let planes = digits.typed_planes::<1>().expect("typed planes");
        let randomness = [[-4], [3], [-1], [0]];
        let mut inputs = Vec::new();
        for_each_outer_slice_input::<1>(std::iter::once(planes), &randomness, &geometry, |input| {
            inputs.push(input.to_vec());
            Ok(())
        })
        .expect("stream slices");
        assert_eq!(
            inputs,
            vec![
                vec![[1], [2], [0], [-4], [3]],
                vec![[3], [4], [5], [-1], [0]],
            ]
        );
        assert!(for_each_outer_slice_input::<1>(
            std::iter::once(planes),
            &randomness[..3],
            &geometry,
            |_| Ok(()),
        )
        .is_err());
    }

    #[test]
    fn outer_slice_stream_reuses_one_physical_width_buffer() {
        let digits = DigitBlocks::new((0..13).collect(), vec![1; 13], 1).expect("digit blocks");
        let geometry = CommitmentSliceGeometry::try_new(
            akita_params::CommitmentSliceCount::FOUR,
            13,
            1,
            1,
            1,
            1,
            1,
        )
        .expect("slice geometry");
        let planes = digits.typed_planes::<1>().expect("typed planes");
        let mut addresses = Vec::new();

        for_each_outer_slice_input::<1>(std::iter::once(planes), &[], &geometry, |input| {
            assert_eq!(input.len(), geometry.physical_input_width());
            addresses.push(input.as_ptr());
            Ok(())
        })
        .expect("stream slices");

        assert_eq!(addresses.len(), 4);
        assert!(addresses.windows(2).all(|pair| pair[0] == pair[1]));
    }

    #[test]
    fn sliced_b_images_match_independent_block_diagonal_oracle_for_all_counts() {
        const BLOCKS: usize = 9;
        const POLYS: usize = 2;
        const PER_BLOCK: usize = 2;
        const ROWS: usize = 3;

        let polynomial_digits = (0..POLYS)
            .map(|polynomial| {
                let digits = (0..BLOCKS * PER_BLOCK)
                    .map(|index| (1 + polynomial * 31 + index) as i8)
                    .collect::<Vec<_>>();
                DigitBlocks::new(digits, vec![PER_BLOCK; BLOCKS], 1).unwrap()
            })
            .collect::<Vec<_>>();

        for slice_count in akita_params::CommitmentSliceCount::ALL {
            let geometry =
                CommitmentSliceGeometry::try_new(slice_count, BLOCKS, POLYS, PER_BLOCK, 1, 1, 1)
                    .unwrap();
            let matrix = (0..ROWS)
                .map(|row| {
                    (0..geometry.physical_input_width())
                        .map(|column| 1 + (row as i64 + 1) * 17 + column as i64)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let production_inputs =
                outer_slice_inputs::<1>(&polynomial_digits.iter().collect::<Vec<_>>(), &geometry)
                    .unwrap();
            let production_image = production_inputs
                .iter()
                .flat_map(|input| {
                    let matrix = &matrix;
                    matrix.iter().map(move |row| {
                        row.iter()
                            .zip(input)
                            .map(|(&matrix_entry, digit)| matrix_entry * i64::from(digit[0]))
                            .sum::<i64>()
                    })
                })
                .collect::<Vec<_>>();

            let slices = slice_count.get();
            let max_blocks = BLOCKS.div_ceil(slices);
            let mut oracle_image = Vec::with_capacity(slices * ROWS);
            for slice_index in 0..slices {
                let start = BLOCKS * slice_index / slices;
                let end = BLOCKS * (slice_index + 1) / slices;
                for row in &matrix {
                    let mut image = 0i64;
                    for polynomial in 0..POLYS {
                        for global_block in start..end {
                            let local_block = global_block - start;
                            for offset in 0..PER_BLOCK {
                                let physical_column =
                                    (polynomial * max_blocks + local_block) * PER_BLOCK + offset;
                                let digit = 1 + polynomial * 31 + global_block * PER_BLOCK + offset;
                                image += row[physical_column] * digit as i64;
                            }
                        }
                    }
                    oracle_image.push(image);
                }
            }
            assert_eq!(production_image, oracle_image);

            let production_compressed = production_image
                .iter()
                .enumerate()
                .map(|(index, &value)| (index as i64 + 3) * value)
                .sum::<i64>();
            let oracle_compressed = oracle_image
                .iter()
                .enumerate()
                .map(|(index, &value)| (index as i64 + 3) * value)
                .sum::<i64>();
            assert_eq!(production_compressed, oracle_compressed);
        }
    }
}
