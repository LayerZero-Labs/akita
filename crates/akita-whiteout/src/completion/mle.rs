use super::*;

/// Evaluate `eq_LE(point, idx)` in `O(point.len())` field ops.
#[inline]
pub(crate) fn eq_eval_le_index<F: Field>(point: &[F], idx: usize) -> F {
    let mut acc = F::one();
    for (bit, &rk) in point.iter().enumerate() {
        if ((idx >> bit) & 1) == 1 {
            acc *= rk;
        } else {
            acc *= F::one() - rk;
        }
    }
    acc
}

/// Evaluate `sum_{k=0}^{seg.len()-1} seg[k] * eq_LE(r, offset + k)` in `O(seg.len())`
/// time and `O(1024)` memory (zero `O(2^nu)` allocation).
pub fn eval_segment_mle_le<F: Field>(offset: usize, seg: &[F], r: &[F]) -> F {
    if seg.is_empty() {
        return F::zero();
    }
    let lo_bits = r.len().min(10);
    let width = 1usize << lo_bits;
    let eq_lo = eq_table_le(&r[..lo_bits]);
    let hi_point = &r[lo_bits..];

    let mut total = F::zero();
    let mut base = offset;
    let mut remaining = seg;
    while !remaining.is_empty() {
        let lo = base % width;
        let count = remaining.len().min(width - lo);
        let dot = F::dot_product(&remaining[..count], &eq_lo[lo..lo + count]);
        total = dot.mul_add(eq_eval_le_index(hi_point, base >> lo_bits), total);
        remaining = &remaining[count..];
        base += count;
    }
    total
}
