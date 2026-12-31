//! Field maps for the Galois collapse of subring coefficient packing.

use akita_error::{checked, AkitaError};
use jolt_field::{registered_prime_offset_spec, PseudoMersenne};
use jolt_poly::lagrange::lagrange_evals_at_nodes;

use crate::FpExtEncoding;

#[cfg(any(test, feature = "test-support"))]
pub mod reference;
#[cfg(test)]
mod tests;

/// Validated maps for `E/K` of degree k inside `S = K[Y]/(Y^s + 1)`.
#[derive(Debug, Clone)]
pub struct GaloisCollapse<F, E> {
    s: usize,
    m: usize,
    inv_two_k: F,
    // Row d, column b gives the destination and sign of sigma^d(theta_b).
    powers: [[(u8, bool); 4]; 4],
    extension: core::marker::PhantomData<E>,
}

fn check_len(actual: usize, expected: usize) -> Result<(), AkitaError> {
    if actual != expected {
        return Err(AkitaError::InvalidSize { expected, actual });
    }
    Ok(())
}

impl<F: PseudoMersenne, E: FpExtEncoding<F>> GaloisCollapse<F, E> {
    /// Precompute the signed permutations of the theta basis under sigma^d.
    ///
    /// # Errors
    /// Requires k in {2, 4}, a registered prime q = 5 mod 8 above 2k - 2,
    /// and a power-of-two dimension s divisible by 2k.
    pub fn new(s: usize) -> Result<Self, AkitaError> {
        let k = E::DEGREE;
        if !matches!(k, 2 | 4) {
            return Err(AkitaError::InvalidSetup(
                "collapse requires degree 2 or 4".into(),
            ));
        }
        let m = checked::exact_div(s, 2 * k)
            .filter(|_| s.is_power_of_two())
            .ok_or_else(|| {
                AkitaError::InvalidSetup("collapse requires power-of-two s divisible by 2k".into())
            })?;
        let q = registered_prime_offset_spec(F::MODULUS_BITS, F::OFFSET)
            .map(|prime| prime.modulus)
            .filter(|q| q % 8 == 5 && *q > (2 * k - 2) as u128)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "collapse requires a registered prime q = 5 mod 8 above 2k - 2".into(),
                )
            })?;

        // Reflect b q^d modulo 4k, then use theta_(2k-b) = -theta_b.
        let period = 4 * k;
        let step = (q % period as u128) as usize;
        let mut power = 1;
        let mut powers = [[(0, false); 4]; 4];
        for row in powers.iter_mut().take(k) {
            for (b, entry) in row.iter_mut().take(k).enumerate() {
                let exponent = (b * power) % period;
                let reflected = exponent.min(period - exponent);
                *entry = (reflected.min(2 * k - reflected) as u8, reflected > k);
            }
            power = (power * step) % period;
        }
        let inv_two_k = F::from_u64((2 * k) as u64)
            .inverse()
            .ok_or_else(|| AkitaError::InvalidSetup("2k is zero in K".into()))?;
        Ok(Self {
            s,
            m,
            inv_two_k,
            powers,
            extension: core::marker::PhantomData,
        })
    }

    /// Apply sigma^d by a signed permutation of theta coordinates.
    pub fn frobenius(&self, x: E, d: usize) -> E {
        let mut coords = [F::zero(); 4];
        let row = self.powers.get(d % E::DEGREE).into_iter().flatten();
        for (&value, &(destination, negate)) in x.ext_coords().iter().zip(row) {
            if let Some(slot) = coords.get_mut(usize::from(destination)) {
                *slot = if negate { -value } else { value };
            }
        }
        match (E::DEGREE, coords) {
            (2, [a, b, ..]) => E::from_base_slice(&[a, b]),
            (_, all) => E::from_base_slice(&all),
        }
    }

    /// Apply sigma^(-d) using the order k of sigma.
    pub fn inverse_frobenius(&self, x: E, d: usize) -> E {
        self.frobenius(x, E::DEGREE - d % E::DEGREE)
    }

    /// The trace adjoint P(y) has coordinates y_0/k and (y_bm - y_(s-bm))/(2k).
    ///
    /// # Errors
    /// Returns an error unless y has s coefficients.
    pub fn project(&self, y: &[F]) -> Result<E, AkitaError> {
        check_len(y.len(), self.s)?;
        let mut slots = y.iter().step_by(self.m);
        let mut scratch = [F::zero(); 4];
        let coords = scratch
            .get_mut(..E::DEGREE)
            .ok_or_else(|| AkitaError::InvalidSetup("invalid theta degree".into()))?;
        let missing = || AkitaError::InvalidInput("missing theta coefficient".into());
        for (b, coord) in coords.iter_mut().enumerate() {
            let low = *slots.next().ok_or_else(missing)?;
            let high = if b == 0 {
                -low
            } else {
                *slots.next_back().ok_or_else(missing)?
            };
            *coord = (low - high) * self.inv_two_k;
        }
        Ok(E::from_base_slice(coords))
    }

    /// Prepare T_kappa(theta_b) = sum_r kappa_r sigma^(-r)(theta_b) once
    /// per fold. Applying the returned K-linear map costs k base scalings.
    ///
    /// # Errors
    /// Returns an error unless kappa has k entries.
    pub fn t_kappa(&self, kappa: &[E]) -> Result<impl Fn(E) -> E, AkitaError> {
        check_len(kappa.len(), E::DEGREE)?;
        let mut columns = [E::zero(); 4];
        for (b, column) in columns.iter_mut().take(E::DEGREE).enumerate() {
            let theta = E::from_base_fn(|i| F::from_bool(i == b));
            *column = kappa
                .iter()
                .enumerate()
                .map(|(r, &weight)| weight * self.inverse_frobenius(theta, r))
                .sum();
        }
        Ok(move |x: E| {
            columns
                .iter()
                .zip(x.ext_coords())
                .map(|(&column, &scalar)| column.mul_base(scalar))
                .sum()
        })
    }

    /// Both prover and verifier use the same node order for the branch
    /// weights kappa and the target H(tau). Return both from H(0), ..., H(2k-2).
    ///
    /// # Errors
    /// Rejects a value count other than 2k - 1 or repeated interpolation nodes.
    pub fn interpolate(&self, tau: E, values: &[E]) -> Result<(Vec<E>, E), AkitaError> {
        let k = E::DEGREE;
        check_len(values.len(), 2 * k - 1)?;
        let nodes: Vec<_> = (0..values.len()).map(|i| E::from_u64(i as u64)).collect();
        let branches = nodes
            .get(..k)
            .ok_or_else(|| AkitaError::InvalidSetup("missing branch nodes".into()))?;
        let invalid = |err: jolt_poly::lagrange::LagrangeNodesError| {
            AkitaError::InvalidSetup(err.to_string())
        };
        let kappa = lagrange_evals_at_nodes(branches, tau).map_err(invalid)?;
        let weights = lagrange_evals_at_nodes(&nodes, tau).map_err(invalid)?;
        Ok((
            kappa,
            weights.into_iter().zip(values).map(|(w, &y)| w * y).sum(),
        ))
    }

    /// Recover a_(k-1) = sigma^(-(k-1))(v - sum_(r<k-1) sigma^r(a_r)).
    ///
    /// # Errors
    /// Returns an error unless the diagonal prefix has k - 1 entries.
    pub fn last_diagonal(&self, v: E, diagonal: &[E]) -> Result<E, AkitaError> {
        check_len(diagonal.len(), E::DEGREE - 1)?;
        let mut remainder = v;
        for (r, &value) in diagonal.iter().enumerate() {
            remainder -= self.frobenius(value, r);
        }
        Ok(self.inverse_frobenius(remainder, diagonal.len()))
    }
}
