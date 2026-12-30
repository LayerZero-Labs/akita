use super::*;

/// Evaluate `sum_{k=0}^{seg.len()-1} seg[k] * eq_LE(r, offset + k)` in `O(seg.len())`
/// time and `O(1024)` memory (zero `O(2^nu)` allocation).
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] if the segment ends past `2^r.len()`.
pub fn eval_segment_mle_le<F: Field>(offset: usize, seg: &[F], r: &[F]) -> Result<F, AkitaError> {
    let fits = offset
        .checked_add(seg.len())
        .is_some_and(|end| akita_error::checked::pow2(r.len()).is_none_or(|domain| end <= domain));
    if !fits {
        return Err(AkitaError::InvalidInput(
            "segment exceeds the evaluation domain".into(),
        ));
    }
    if seg.is_empty() {
        return Ok(F::zero());
    }
    let lo_bits = r.len().min(10);
    let width = 1usize << lo_bits;
    let eq_lo = eq_evals(&r[..lo_bits])?;
    let hi_point = &r[lo_bits..];

    let mut total = F::zero();
    let mut base = offset;
    let mut remaining = seg;
    while !remaining.is_empty() {
        let lo = base % width;
        let count = remaining.len().min(width - lo);
        let dot = F::dot_product(&remaining[..count], &eq_lo[lo..lo + count]);
        total = dot.mul_add(eq_eval_at_index(hi_point, base >> lo_bits), total);
        remaining = &remaining[count..];
        base += count;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime128Offset6A23801F as B, Prime64Offset59 as F, Ring, Zero};

    #[test]
    fn segment_evaluation_rejects_indices_past_the_domain() {
        let r: Vec<F> = (0..12).map(|i| F::from_u64(5 + 3 * i)).collect();
        let eq = eq_evals(&r).unwrap();
        let seg: Vec<F> = (0..1500).map(|i| F::from_u64(i * i + 1)).collect();
        let offset = 4096 - seg.len();
        assert_eq!(
            eval_segment_mle_le(offset, &seg, &r).unwrap(),
            F::dot_product(&seg, &eq[offset..])
        );
        assert!(eval_segment_mle_le(offset + 1, &seg, &r).is_err());
        assert!(eval_segment_mle_le(4096, &[], &r).unwrap().is_zero());
        assert!(eval_segment_mle_le(4097, &[], &r).is_err());
        let w = [F::from_u64(3); 16];
        assert!(adjoint::eval_g1_transpose_mle_le::<B, _>(0, &w, &r).is_ok());
        assert!(adjoint::eval_g1_transpose_mle_le::<B, _>(4096 - 16 * 128 + 16, &w, &r).is_err());
    }
}
