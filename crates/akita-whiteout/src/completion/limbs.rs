use super::*;

/// Radix multiplier `2^16 = 65536` recombining balanced `i16` limbs `Z = Z_lo + 2^16 * Z_hi`.
pub const LIMB_RADIX_U64: u64 = 1u64 << 16;
/// Losslessly split `z: i32` (with `|z| < 2^30`) into balanced `(z_lo: i16, z_hi: i16)`
/// satisfying `i32::from(z_lo) + (i32::from(z_hi) << 16) == z`.
#[inline]
pub fn split_i32_to_i16_limbs(z: i32) -> Result<(i16, i16), AkitaError> {
    if z.unsigned_abs() >= (1u32 << 30) {
        return Err(AkitaError::InvalidInput(format!(
            "z coordinate {z} exceeds lossless i16 limb bound 2^30"
        )));
    }
    let z_lo = z as i16;
    let z_hi = ((i64::from(z) - i64::from(z_lo)) >> 16) as i16;
    debug_assert_eq!(i32::from(z_lo) + (i32::from(z_hi) << 16), z);
    Ok((z_lo, z_hi))
}

/// Split a raw `z: &[i32]` vector into power-of-two padded `(z_lo, z_hi)` of length `2^nu_z`.
#[cfg(feature = "prover")]
pub fn split_z_to_i16_limbs(z: &[i32], nu_z: usize) -> Result<(Vec<i16>, Vec<i16>), AkitaError> {
    let dom = 1usize << nu_z;
    if z.len() > dom {
        return Err(AkitaError::InvalidSize {
            expected: dom,
            actual: z.len(),
        });
    }
    let mut z_lo = vec![0i16; dom];
    let mut z_hi = vec![0i16; dom];
    for (idx, &val) in z.iter().enumerate() {
        let (lo, hi) = split_i32_to_i16_limbs(val)?;
        z_lo[idx] = lo;
        z_hi[idx] = hi;
    }
    Ok((z_lo, z_hi))
}

/// Evaluate the little-endian multilinear extension of an `i16` slice (zero-padded
/// to `2^r.len()`) at `r` using `O(1024)` scratch memory.
#[cfg(feature = "prover")]
pub fn eval_i16_mle_le<F: Field>(vals: &[i16], r: &[F]) -> F {
    let lo_bits = r.len().min(10);
    let lo_mask = (1usize << lo_bits) - 1;
    let eq_lo = eq_table_le(&r[..lo_bits]);
    let hi_point = &r[lo_bits..];

    let mut total = F::zero();
    let mut cur_hi = usize::MAX;
    let mut block_acc = F::zero();
    for (idx, &v) in vals.iter().enumerate() {
        let hi = idx >> lo_bits;
        if hi != cur_hi {
            if cur_hi != usize::MAX && !block_acc.is_zero() {
                total += eq_eval_le_index(hi_point, cur_hi) * block_acc;
            }
            cur_hi = hi;
            block_acc = F::zero();
        }
        if v != 0 {
            block_acc += F::from_i64(i64::from(v)) * eq_lo[idx & lo_mask];
        }
    }
    if cur_hi != usize::MAX && !block_acc.is_zero() {
        total += eq_eval_le_index(hi_point, cur_hi) * block_acc;
    }
    total
}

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
    let lo_mask = (1usize << lo_bits) - 1;
    let eq_lo = eq_table_le(&r[..lo_bits]);
    let hi_point = &r[lo_bits..];

    let mut total = F::zero();
    let mut cur_hi = usize::MAX;
    let mut block_acc = F::zero();
    for (k, &val) in seg.iter().enumerate() {
        if val.is_zero() {
            continue;
        }
        let idx = offset + k;
        let hi = idx >> lo_bits;
        if hi != cur_hi {
            if cur_hi != usize::MAX && !block_acc.is_zero() {
                total += eq_eval_le_index(hi_point, cur_hi) * block_acc;
            }
            cur_hi = hi;
            block_acc = F::zero();
        }
        block_acc += val * eq_lo[idx & lo_mask];
    }
    if cur_hi != usize::MAX && !block_acc.is_zero() {
        total += eq_eval_le_index(hi_point, cur_hi) * block_acc;
    }
    total
}
