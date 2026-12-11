use super::*;

/// Evaluate the little-endian equality polynomial `eq_LE(a, b) = prod_k ((1 - a_k)(1 - b_k) + a_k b_k)`.
#[must_use]
pub fn eq_eval_le<F: Field>(a: &[F], b: &[F]) -> F {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = F::one();
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let term = (F::one() - ai) * (F::one() - bi) + ai * bi;
        acc *= term;
    }
    acc
}

/// Build the little-endian equality table `table[idx] = eq_LE(point, idx)` of length `1 << point.len()`.
#[must_use]
pub fn eq_table_le<F: Field>(point: &[F]) -> Vec<F> {
    eq_table_le_scaled(point, F::one())
}

pub fn eq_table_le_scaled<F: Field>(point: &[F], seed: F) -> Vec<F> {
    let n = 1usize << point.len();
    let mut table = vec![F::zero(); n];
    fill_eq_table_le_scaled(point, seed, &mut table);
    table
}

/// Build the first `prefix_len` scaled little-endian equality weights.
pub(crate) fn eq_table_le_prefix_scaled<F: Field>(
    point: &[F],
    prefix_len: usize,
    scale: F,
) -> Result<Vec<F>, AkitaError> {
    if prefix_len == 0 {
        return Ok(Vec::new());
    }
    let domain = akita_error::checked::pow2(point.len())
        .ok_or_else(|| AkitaError::InvalidInput("equality table domain overflows usize".into()))?;
    if prefix_len > domain {
        return Err(AkitaError::InvalidSize {
            expected: domain,
            actual: prefix_len,
        });
    }
    let mut table = Vec::new();
    table
        .try_reserve_exact(prefix_len)
        .map_err(|_| AkitaError::InvalidInput("unable to allocate equality table prefix".into()))?;
    table.resize(prefix_len, F::zero());
    fill_eq_table_le_scaled(point, scale, &mut table);
    Ok(table)
}

fn fill_eq_table_le_scaled<F: Field>(point: &[F], seed: F, table: &mut [F]) {
    // Every index in the prefix has zero bits above its largest index.
    let active_bits = (usize::BITS - (table.len() - 1).leading_zeros()) as usize;
    let (active, fixed_zero) = point.split_at(active_bits);
    table[0] = fixed_zero.iter().fold(seed, |v, &r| v - v * r);

    for (k, &r) in active.iter().enumerate() {
        let half = 1usize << k;
        let end = (2 * half).min(table.len());
        let (low, high) = table[..end].split_at_mut(half);
        let (paired, unpaired) = low.split_at_mut(high.len());
        for (lo, hi) in paired.iter_mut().zip(high) {
            *hi = *lo * r;
            *lo -= *hi;
        }
        for lo in unpaired {
            *lo -= *lo * r;
        }
    }
}

/// Evaluate the multilinear extension of the canonical zero-padding indicator
/// `1_{j in [active_len, 2^num_vars)} * eq_LE(tau, j)` at `r` in `O(num_vars)` field operations:
///
/// ```text
/// sum_{j = active_len}^{2^num_vars - 1} eq_LE(tau, j) * eq_LE(r, j)
/// ```
///
/// Uses exact dyadic decomposition of `[active_len, 2^num_vars)` from MSB to LSB.
#[must_use]
pub fn eval_suffix_eq_mle<F: Field>(num_vars: usize, active_len: usize, tau: &[F], r: &[F]) -> F {
    debug_assert_eq!(tau.len(), num_vars);
    debug_assert_eq!(r.len(), num_vars);
    let domain = 1usize << num_vars;
    if active_len >= domain {
        return F::zero();
    }
    // Precompute suffix_prod[b] = prod_{i=0}^{b-1} ((1 - tau[i])(1 - r[i]) + tau[i] r[i]).
    let mut suffix_prod = Vec::with_capacity(num_vars + 1);
    suffix_prod.push(F::one());
    for i in 0..num_vars {
        let factor = (F::one() - tau[i]) * (F::one() - r[i]) + tau[i] * r[i];
        suffix_prod.push(*suffix_prod.last().unwrap() * factor);
    }
    if active_len == 0 {
        return suffix_prod[num_vars];
    }

    let mut total = F::zero();
    let mut prefix = F::one();
    for b in (0..num_vars).rev() {
        let bit_is_one = ((active_len >> b) & 1) == 1;
        let eq0 = (F::one() - tau[b]) * (F::one() - r[b]);
        let eq1 = tau[b] * r[b];
        if bit_is_one {
            // Matching active_len's prefix requires bit b = 1; bit b = 0 is < active_len.
            prefix *= eq1;
        } else {
            // Setting bit b = 1 makes all 2^b lower indices strictly >= active_len.
            total += prefix * eq1 * suffix_prod[b];
            prefix *= eq0;
        }
    }
    // Finally include the exact boundary index j == active_len.
    total + prefix
}

/// Split-equality table representing `eq_LE(point, idx) = lo[idx & mask] * hi[idx >> lo_bits]`
/// using `O(2^{n/2})` memory (never `O(2^n)`).
pub struct SplitEqLe<F: Field> {
    lo_bits: usize,
    lo_mask: usize,
    lo: Vec<F>,
    hi: Vec<F>,
}

impl<F: Field> SplitEqLe<F> {
    pub fn new(point: &[F]) -> Self {
        let lo_bits = point.len() / 2;
        let lo = eq_table_le(&point[..lo_bits]);
        let hi = eq_table_le(&point[lo_bits..]);
        Self {
            lo_bits,
            lo_mask: (1usize << lo_bits) - 1,
            lo,
            hi,
        }
    }

    #[inline(always)]
    pub fn eval(&self, idx: usize) -> F {
        self.lo[idx & self.lo_mask] * self.hi[idx >> self.lo_bits]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime64Offset59, Ring};

    #[test]
    fn equality_prefix_matches_full_table() {
        for (bits, prefix_len) in [
            (0, 0),
            (0, 1),
            (6, 1),
            (6, 32),
            (6, 64),
            (14, 9_108),
            (14, 15_652),
            (15, 16_548),
        ] {
            let point: Vec<_> = (0..bits)
                .map(|i| Prime64Offset59::from_u64(i + 2))
                .collect();
            let scale = Prime64Offset59::from_u64(19);
            let prefix = eq_table_le_prefix_scaled(&point, prefix_len, scale).unwrap();
            assert_eq!(prefix, eq_table_le_scaled(&point, scale)[..prefix_len]);
            for (index, &weight) in prefix.iter().enumerate() {
                let expected = point.iter().enumerate().fold(scale, |acc, (bit, &r)| {
                    acc * if index & (1 << bit) == 0 {
                        Prime64Offset59::from_u64(1) - r
                    } else {
                        r
                    }
                });
                assert_eq!(weight, expected);
            }
        }
    }

    #[test]
    fn equality_prefix_checks_the_domain_before_allocating() {
        let scale = Prime64Offset59::from_u64(19);
        assert!(eq_table_le_prefix_scaled(&[scale], 3, scale).is_err());
        let point = [scale; usize::BITS as usize];
        assert!(eq_table_le_prefix_scaled(&point, 0, scale)
            .unwrap()
            .is_empty());
        assert!(eq_table_le_prefix_scaled(&point, 1, scale).is_err());
        assert!(eq_table_le_prefix_scaled(
            &point[..point.len() - 1],
            1 << (usize::BITS - 1),
            scale
        )
        .is_err());
    }
}
