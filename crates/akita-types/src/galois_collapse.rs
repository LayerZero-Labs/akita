//! Field maps for the Galois collapse of subring coefficient packing.

use akita_error::{checked, AkitaError};
use jolt_field::{registered_prime_offset_spec, ExtField, Field, PseudoMersenne};

use crate::{field_reduction::embed_subfield_into, FpExtEncoding};

#[cfg(any(test, feature = "test-support"))]
pub mod reference;
#[cfg(test)]
mod tests;

// Largest ring-subfield encoding in FpExtEncoding. Keep coordinate scratch
// on the stack, including on the prover's per-coefficient path.
const MAX_DEGREE: usize = 8;

/// Validated maps for `E/K` of degree `k` inside `S = K[Y]/(Y^s + 1)`.
/// Construct once per geometry and reuse across branches and openings.
pub struct GaloisCollapse<F, E> {
    s: usize,
    m: usize,
    inv_two_k: F,
    // Row d, column b gives the destination and sign of sigma^d(theta_b).
    powers: Vec<Vec<(usize, bool)>>,
    branches: Nodes<F>,
    evaluations: Nodes<F>,
    extension: core::marker::PhantomData<E>,
}

fn check_len(actual: usize, expected: usize) -> Result<(), AkitaError> {
    if actual != expected {
        return Err(AkitaError::InvalidSize { expected, actual });
    }
    Ok(())
}

fn inverse<F: Field>(denominator: F) -> Result<F, AkitaError> {
    denominator
        .inverse()
        .ok_or_else(|| AkitaError::InvalidSetup("zero denominator in Galois collapse".into()))
}

/// Inverse Lagrange denominators in K on consecutive nodes starting at zero.
struct Nodes<F>(Vec<F>);

impl<F: Field> Nodes<F> {
    fn new(count: usize) -> Result<Self, AkitaError> {
        let mut inverses = Vec::with_capacity(count);
        for n in 0..count {
            let t = F::from_u64(n as u64);
            inverses.push(inverse(
                (0..count)
                    .filter(|&j| j != n)
                    .map(|j| t - F::from_u64(j as u64))
                    .product::<F>(),
            )?);
        }
        Ok(Self(inverses))
    }

    fn weights<'a, E: ExtField<F> + 'a>(&'a self, tau: E) -> impl Iterator<Item = E> + 'a {
        self.0.iter().enumerate().map(move |(n, &scale)| {
            (0..self.0.len())
                .filter(|&j| j != n)
                .map(|j| tau - E::from_u64(j as u64))
                .product::<E>()
                .mul_base(scale)
        })
    }
}

impl<F: PseudoMersenne, E: FpExtEncoding<F>> GaloisCollapse<F, E> {
    /// Require a registered prime q = 5 mod 8, q > 2k - 2, powers of two
    /// k > 1 and s, and 2k dividing s. Precompute all powers of sigma and
    /// the interpolation denominators over K.
    pub fn new(s: usize) -> Result<Self, AkitaError> {
        let k = E::DEGREE;
        if k <= 1 || !k.is_power_of_two() || k > MAX_DEGREE {
            return Err(AkitaError::InvalidSetup(
                "invalid Galois collapse degree".into(),
            ));
        }
        let two_k = checked::product([2, k])
            .ok_or_else(|| AkitaError::InvalidSetup("degree overflow".into()))?;
        let m = checked::exact_div(s, two_k)
            .filter(|_| s.is_power_of_two())
            .ok_or_else(|| {
                AkitaError::InvalidSetup("collapse requires power-of-two s divisible by 2k".into())
            })?;
        let q = registered_prime_offset_spec(F::MODULUS_BITS, F::OFFSET)
            .map(|prime| prime.modulus)
            .filter(|q| q % 8 == 5 && *q > (two_k - 2) as u128)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "collapse requires a registered prime q = 5 mod 8 above 2k - 2".into(),
                )
            })?;

        // Reduce b q^d modulo 4k. Reflection leaves theta unchanged,
        // and theta_(2k-b) = -theta_b for 0 < b < k.
        let period = checked::product([4, k])
            .ok_or_else(|| AkitaError::InvalidSetup("theta period overflow".into()))?;
        let step = (q % period as u128) as usize;
        let mut power = 1;
        let mut powers = Vec::with_capacity(k);
        for _ in 0..k {
            let mut row = Vec::with_capacity(k);
            for b in 0..k {
                // Both factors are below 4 MAX_DEGREE.
                let exponent = (b * power) % period;
                let reflected = exponent.min(period - exponent);
                row.push((reflected.min(two_k - reflected), reflected > k));
            }
            powers.push(row);
            power = (power * step) % period;
        }
        Ok(Self {
            s,
            m,
            powers,
            inv_two_k: inverse(F::from_u64(two_k as u64))?,
            branches: Nodes::new(k)?,
            evaluations: Nodes::new(two_k - 1)?,
            extension: core::marker::PhantomData,
        })
    }

    /// Apply sigma^d by a signed permutation of theta coordinates.
    pub fn frobenius(&self, x: E, d: usize) -> Result<E, AkitaError> {
        let row = self
            .powers
            .get(d % E::DEGREE)
            .ok_or_else(|| AkitaError::InvalidSetup("missing Frobenius power".into()))?;
        check_len(x.ext_coords().len(), E::DEGREE)?;
        let mut scratch = [F::zero(); MAX_DEGREE];
        let coords = scratch
            .get_mut(..E::DEGREE)
            .ok_or_else(|| AkitaError::InvalidSetup("invalid theta degree".into()))?;
        for (&(destination, negate), &value) in row.iter().zip(x.ext_coords()) {
            *coords
                .get_mut(destination)
                .ok_or_else(|| AkitaError::InvalidSetup("invalid theta permutation".into()))? =
                if negate { -value } else { value };
        }
        Ok(E::from_base_slice(coords))
    }

    /// Apply sigma^(-d) using the order k of sigma.
    pub fn inverse_frobenius(&self, x: E, d: usize) -> Result<E, AkitaError> {
        self.frobenius(x, E::DEGREE - d % E::DEGREE)
    }

    /// Write iota(x) into s coefficients, with iota(theta_0) = 1 and
    /// iota(theta_b) = Y^(bm) - Y^(s-bm) for b > 0.
    pub fn iota(&self, x: E, out: &mut [F]) -> Result<(), AkitaError> {
        check_len(out.len(), self.s)?;
        check_len(x.ext_coords().len(), E::DEGREE)?;
        embed_subfield_into(x.ext_coords(), self.m, out);
        Ok(())
    }

    /// The trace adjoint P(y) has coordinates y_0/k and (y_bm - y_(s-bm))/(2k).
    pub fn project(&self, y: &[F]) -> Result<E, AkitaError> {
        check_len(y.len(), self.s)?;
        let mut slots = y.iter().step_by(self.m);
        let mut scratch = [F::zero(); MAX_DEGREE];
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

    /// T_kappa(x) = sum_r kappa_r sigma^(-r)(x).
    pub fn t_kappa(&self, x: E, kappa: &[E]) -> Result<E, AkitaError> {
        check_len(kappa.len(), E::DEGREE)?;
        kappa
            .iter()
            .enumerate()
            .try_fold(E::zero(), |sum, (r, &weight)| {
                Ok(sum + weight * self.inverse_frobenius(x, r)?)
            })
    }

    /// Return kappa_r = L_r(tau) on nodes 0 through k - 1.
    pub fn lagrange_weights(&self, tau: E) -> Vec<E> {
        self.branches.weights(tau).collect()
    }

    /// Interpolate H(tau) from H(0), ..., H(2k - 2).
    pub fn interpolate(&self, tau: E, values: &[E]) -> Result<E, AkitaError> {
        check_len(values.len(), self.evaluations.0.len())?;
        Ok(self
            .evaluations
            .weights(tau)
            .zip(values)
            .map(|(weight, &value)| weight * value)
            .sum())
    }

    /// Recover a_(k-1) = sigma^(-(k-1))(v - sum_(r<k-1) sigma^r(a_r)).
    pub fn last_diagonal(&self, v: E, diagonal: &[E]) -> Result<E, AkitaError> {
        check_len(diagonal.len(), E::DEGREE - 1)?;
        let mut remainder = v;
        for (r, &value) in diagonal.iter().enumerate() {
            remainder -= self.frobenius(value, r)?;
        }
        self.inverse_frobenius(remainder, diagonal.len())
    }
}
