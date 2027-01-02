//! Factored scalar and folded-source weights for one packing group.

use super::{check_len, GaloisCollapse};
use crate::FpExtEncoding;
use akita_error::AkitaError;
use jolt_field::Field;

impl<F: Field, E: FpExtEncoding<F>> GaloisCollapse<F, E> {
    /// Return omega_r(j) = P(V_r Y^j) for every branch and tail coefficient.
    ///
    /// # Errors
    /// The table must contain one basis weight for each of the s tail entries.
    pub fn omega_branches(&self, tail: &[E]) -> Result<Vec<Vec<E>>, AkitaError> {
        check_len(tail.len(), self.s)?;
        let mut branches = Vec::with_capacity(E::DEGREE);
        for r in 0..E::DEGREE {
            let weights: Vec<_> = tail.iter().map(|&x| self.inverse_frobenius(x, r)).collect();
            let mut omega: Vec<_> = weights
                .iter()
                .map(|&x| x.mul_base(self.inv_two_k + self.inv_two_k))
                .collect();
            // P(Y^t) is supported at 0 and +/- b m. The two shifts have
            // the same sign until a shift crosses the negacyclic boundary.
            for b in 1..E::DEGREE {
                let shift = b * self.m;
                let dual = E::from_base_fn(|i| F::from_bool(i == b)).mul_base(self.inv_two_k);
                let (low, high) = weights
                    .split_at_checked(shift)
                    .ok_or(AkitaError::InvalidProof)?;
                let (head, end) = weights
                    .split_at_checked(self.s - shift)
                    .ok_or(AkitaError::InvalidProof)?;
                let right = high.iter().copied().chain(low.iter().map(|&x| -x));
                let left = end.iter().map(|&x| -x).chain(head.iter().copied());
                for ((value, plus), minus) in omega.iter_mut().zip(right).zip(left) {
                    *value += dual * (plus + minus);
                }
            }
            branches.push(omega);
        }
        Ok(branches)
    }

    /// High-index factors of C_d(j) for the packing Z terms. For lifted
    /// products j has one high slot. In the reduced ring every theta shift
    /// is a multiple of m, so C_d(m h + l) = Gamma_d[h] alpha^l.
    pub(crate) fn z_coefficients(
        &self,
        kappa: &[E],
        powers: &[E],
        reduced: bool,
    ) -> Result<Vec<Vec<E>>, AkitaError> {
        let k = E::DEGREE;
        check_len(kappa.len(), k)?;
        check_len(powers.len(), self.s)?;
        let high_count = if reduced { 2 * k } else { 1 };
        let mut gamma: Vec<_> = (0..k).map(|_| Vec::with_capacity(high_count)).collect();
        let mut psi = vec![E::zero(); k];
        for h in 0..high_count {
            psi.fill(E::zero());
            for b in 0..k {
                let theta = E::from_base_fn(|i| F::from_bool(i == b));
                let dual = theta.mul_base(if b == 0 {
                    self.inv_two_k + self.inv_two_k
                } else {
                    self.inv_two_k
                });
                let mut image = E::zero();
                for (j, coordinate) in self.iota(theta) {
                    let degree = j + h * self.m;
                    let term = powers
                        .get(degree % self.s)
                        .ok_or(AkitaError::InvalidProof)?
                        .mul_base(coordinate);
                    image += if degree < self.s { term } else { -term };
                }
                for (d, coefficient) in psi.iter_mut().enumerate() {
                    *coefficient += image * self.frobenius(dual, d);
                }
            }
            for (d, branch) in gamma.iter_mut().enumerate() {
                branch.push(
                    psi.iter()
                        .cycle()
                        .skip(d)
                        .zip(kappa)
                        .enumerate()
                        .map(|(r, (&weight, &coefficient))| {
                            weight * self.frobenius(coefficient, d + r)
                        })
                        .sum(),
                );
            }
        }
        Ok(gamma)
    }
}
