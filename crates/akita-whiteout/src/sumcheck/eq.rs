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

pub(crate) fn eq_table_le_scaled<F: Field>(point: &[F], seed: F) -> Vec<F> {
    let n = 1usize << point.len();
    let mut table = vec![F::zero(); n];
    table[0] = seed;
    for (k, &rk) in point.iter().enumerate() {
        let half = 1usize << k;
        for i in 0..half {
            let v = table[i];
            let hi = v * rk;
            table[i] = v - hi;
            table[i + half] = hi;
        }
    }
    table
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
pub(crate) struct SplitEqLe<F: Field> {
    lo_bits: usize,
    lo_mask: usize,
    lo: Vec<F>,
    hi: Vec<F>,
}

impl<F: Field> SplitEqLe<F> {
    pub(crate) fn new(point: &[F]) -> Self {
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
    pub(crate) fn eval(&self, idx: usize) -> F {
        self.lo[idx & self.lo_mask] * self.hi[idx >> self.lo_bits]
    }
}
