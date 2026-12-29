use super::*;

/// Evaluate the multilinear extension of the canonical zero-padding indicator
/// `1_{j in [active_len, 2^num_vars)} * eq_LE(tau, j)` at `r` in `O(num_vars)` field operations:
///
/// ```text
/// sum_{j = active_len}^{2^num_vars - 1} eq_LE(tau, j) * eq_LE(r, j)
/// ```
///
/// Uses exact dyadic decomposition of `[active_len, 2^num_vars)` from MSB to LSB.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSize`] if `tau` or `r` does not have
/// `num_vars` coordinates, and [`AkitaError::InvalidInput`] if `2^num_vars`
/// overflows `usize`.
pub fn eval_suffix_eq_mle<F: Field>(
    num_vars: usize,
    active_len: usize,
    tau: &[F],
    r: &[F],
) -> Result<F, AkitaError> {
    for point in [tau, r] {
        if point.len() != num_vars {
            return Err(AkitaError::InvalidSize {
                expected: num_vars,
                actual: point.len(),
            });
        }
    }
    let domain = akita_error::checked::pow2(num_vars)
        .ok_or_else(|| AkitaError::InvalidInput("suffix equality domain overflow".into()))?;
    if active_len >= domain {
        return Ok(F::zero());
    }
    // Precompute suffix_prod[b] = prod_{i=0}^{b-1} ((1 - tau[i])(1 - r[i]) + tau[i] r[i]).
    let mut suffix_prod = Vec::with_capacity(num_vars + 1);
    let mut product = F::one();
    suffix_prod.push(product);
    for i in 0..num_vars {
        let factor = (F::one() - tau[i]) * (F::one() - r[i]) + tau[i] * r[i];
        product *= factor;
        suffix_prod.push(product);
    }
    if active_len == 0 {
        return Ok(product);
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
    Ok(total + prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Prime64Offset59 as F, Ring, Zero};

    #[test]
    fn suffix_equality_matches_the_dense_sum() {
        let tau: Vec<F> = (0..5).map(|i| F::from_u64(3 + i)).collect();
        let r: Vec<F> = (0..5).map(|i| F::from_u64(17 + 2 * i)).collect();
        let eq_tau = akita_algebra::eq_evals(&tau).unwrap();
        let eq_r = akita_algebra::eq_evals(&r).unwrap();
        for active_len in 0..=32 {
            let dense = (active_len..32).fold(F::zero(), |acc, j| acc + eq_tau[j] * eq_r[j]);
            assert_eq!(eval_suffix_eq_mle(5, active_len, &tau, &r).unwrap(), dense);
        }
        assert!(eval_suffix_eq_mle(5, 0, &tau[..4], &r).is_err());
        assert!(eval_suffix_eq_mle(5, 0, &tau, &r[..4]).is_err());
    }
}
