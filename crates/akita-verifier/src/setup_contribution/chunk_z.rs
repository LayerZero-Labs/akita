//! Lifted Z-column weights for eight overlapping response chunks.
use akita_algebra::{
    eq_poly::EqPolynomial,
    offset_eq::{EqPairTensorFamily, EqPairTensorWeights, OffsetEqWindow},
    ring::scalar_powers_with_stride,
};
use akita_error::AkitaError;
use jolt_field::Field;

/// Contract the digit and projection lanes once per chunk. Other tensor
/// shapes use the general role materializer in the caller.
pub(super) fn chunk_z_weights<E: Field>(
    point: &[E],
    tensors: &[EqPairTensorFamily<E>],
    columns: usize,
    lanes: usize,
    alpha: E,
    coefficient_block_len: usize,
) -> Result<Option<Vec<E>>, AkitaError> {
    // This is the measured eight-chunk kernel. Bound its column scratch and
    // low-coordinate table independently of the untrusted relation address.
    if tensors.len() != 8
        || !(128..=65_536).contains(&columns)
        || !lanes.is_power_of_two()
        || lanes > 16
    {
        return Ok(None);
    }
    let Some(stride) = tensors
        .first()
        .and_then(|t| t.axes.first())
        .map(|a| a.right_stride)
    else {
        return Ok(None);
    };
    if !stride.is_power_of_two() || stride > 128 {
        return Ok(None);
    }
    let Some((low_point, high_point)) = point.split_at_checked(stride.ilog2() as usize) else {
        return Ok(None);
    };
    let mut chunks = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let [column, digit] = tensor.axes.as_slice() else {
            return Ok(None);
        };
        let EqPairTensorWeights::Dense(digits) = &digit.weights else {
            return Ok(None);
        };
        if tensor.left_offset != 0
            || column.len != columns
            || column.left_stride != 1
            || column.right_stride != stride
            || !matches!(column.weights, EqPairTensorWeights::Unit)
            || digit.left_stride != 0
            || digit.right_stride != lanes
            || digits.len() != digit.len
            || digit.len.checked_mul(lanes) != Some(stride)
        {
            return Ok(None);
        }
        // The last column's final projected digit is at offset columns*stride-1.
        // Both factors are bounded above before this multiplication.
        tensor
            .right_offset
            .checked_add(columns * stride - 1)
            .ok_or_else(|| AkitaError::InvalidSetup("chunk Z relation address overflow".into()))?;
        chunks.push((tensor.right_offset, tensor.scalar, digits));
    }
    let low_eq = EqPolynomial::evals(low_point)?;
    let high_eq = OffsetEqWindow::new(high_point)?;
    let powers = scalar_powers_with_stride(alpha, coefficient_block_len, lanes)?;
    let mut result = vec![E::zero(); columns];
    let mut weights = vec![E::zero(); columns + 1];
    for (offset, scalar, digits) in chunks {
        // At most one carry into the high bits: phase + digit*lanes + lane < 2*stride.
        let (wrap, rest) = low_eq.split_at(offset % stride);
        let mut coefficients = digits
            .iter()
            .flat_map(|d| powers.iter().map(move |p| *d * *p));
        let mut contract = |eq: &[E]| {
            eq.iter()
                .zip(&mut coefficients)
                .fold(E::zero(), |sum, (w, c)| sum + *w * c)
                * scalar
        };
        let current = contract(rest);
        let carry = contract(wrap);
        high_eq.fill_interval(offset / stride, &mut weights)?;
        if carry.is_zero() {
            for (out, w) in result.iter_mut().zip(&weights) {
                *out += current * *w;
            }
        } else {
            for (out, [w, next]) in result.iter_mut().zip(weights.array_windows::<2>()) {
                *out += current * *w + carry * *next;
            }
        }
    }
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::offset_eq::{materialize_eq_tensor_left, EqPairTensorAxis};
    use akita_types::project_role_tensors;
    use jolt_field::{Prime128Offset6A23801F as F, Ring};

    #[test]
    fn chunk_columns_match_projected_tensors() {
        const COLUMNS: usize = 128;
        const STRIDE: usize = 16;
        let alpha = F::from_u64(7);
        for lanes in [1, 2, 8] {
            for unaligned in [false, true] {
                // Include a chunk extending beyond the last nonzero equality coordinate.
                let mut tensors = (0..8)
                    .map(|i| {
                        let offset = i * 512 + usize::from(unaligned && i == 7) * (STRIDE - 1);
                        EqPairTensorFamily::new(
                            0,
                            offset,
                            F::from_u64(i as u64 + 1),
                            vec![
                                EqPairTensorAxis::unit(COLUMNS, 1, STRIDE),
                                EqPairTensorAxis::dense(
                                    0,
                                    lanes,
                                    (0..STRIDE / lanes)
                                        .map(|j| F::from_u64((j + i + 2) as u64))
                                        .collect::<Vec<_>>(),
                                ),
                            ],
                        )
                        .unwrap()
                    })
                    .collect::<Vec<_>>();
                let projected = if lanes == 1 {
                    tensors.clone()
                } else {
                    project_role_tensors(&tensors, lanes, alpha, 64).unwrap()
                };
                for point in [
                    (0..12).map(|i| F::from_u64(i + 2)).collect::<Vec<_>>(),
                    (0..12).map(|i| F::from_u64(i % 2)).collect(),
                ] {
                    let reference = materialize_eq_tensor_left(
                        &OffsetEqWindow::new(&point).unwrap(),
                        &projected,
                        COLUMNS,
                    )
                    .unwrap();
                    assert_eq!(
                        chunk_z_weights(&point, &tensors, COLUMNS, lanes, alpha, 64)
                            .unwrap()
                            .unwrap(),
                        reference
                    );
                }
                tensors[7].axes[0].right_stride = 1;
                assert!(
                    chunk_z_weights(&[alpha; 12], &tensors, COLUMNS, lanes, alpha, 64)
                        .unwrap()
                        .is_none()
                );
            }
        }
    }
}
