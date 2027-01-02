//! The terminal checks the collapsed consistency and opening rows directly.

use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_types::{FpExtEncoding, GaloisCollapse, SubringCoefficientPackingTables};
use jolt_field::Field;

/// Contract the recomposed digit response with the position and packing
/// weights. Accumulate the s extension values first, so the sparse subfield
/// embedding runs only once per coefficient.
pub(super) fn consistency_target<F: Field, E: FpExtEncoding<F>>(
    tables: &SubringCoefficientPackingTables<E>,
    maps: Option<&GaloisCollapse<F, E>>,
    kappa: &[E],
    z: &[i16],
    gadget: &[F],
) -> Result<Vec<F>, AkitaError> {
    let geometry = tables.point().geometry();
    let d_a = geometry.a_ring_dimension();
    let s = geometry.challenge_subring_dimension();
    let rho = geometry.subring_embedding_stride();
    let width = d_a
        .checked_mul(gadget.len())
        .filter(|&n| n > 0)
        .ok_or(AkitaError::InvalidProof)?;
    if z.len()
        != width
            .checked_mul(tables.position_weights().len())
            .ok_or(AkitaError::InvalidProof)?
    {
        return Err(AkitaError::InvalidProof);
    }
    let transform = maps.map(|maps| maps.t_kappa(kappa)).transpose()?;
    let mut sums = vec![E::zero(); s];
    for (&position, digits) in tables.position_weights().iter().zip(z.chunks_exact(width)) {
        for (a, &packing) in tables.packing_weights().iter().enumerate() {
            let weight = position * packing;
            let lambda = transform.as_ref().map_or(weight, |apply| apply(weight));
            for (&scalar, digit) in gadget.iter().zip(digits.chunks_exact(d_a)) {
                let multiplier = lambda.mul_base(scalar);
                for (sum, &value) in sums.iter_mut().zip(digit.iter().skip(a).step_by(rho)) {
                    *sum += multiplier.mul_base(F::from_i64(i64::from(value)));
                }
            }
        }
    }
    let Some(maps) = maps else {
        return sums
            .into_iter()
            .map(|x| x.degree_one_base().ok_or(AkitaError::InvalidProof))
            .collect();
    };
    let mut target = vec![F::zero(); s];
    for (j, value) in sums.into_iter().enumerate() {
        for (offset, coefficient) in maps.iota(value) {
            let index = offset + j;
            let slot = target.get_mut(index % s).ok_or(AkitaError::InvalidProof)?;
            if index < s {
                *slot += coefficient;
            } else {
                *slot -= coefficient;
            }
        }
    }
    Ok(target)
}

/// Evaluate the one scalar claim, including the block recovered in S.
pub(super) fn scalar_opening<F: Field, E: FpExtEncoding<F>, const S: usize>(
    tables: &SubringCoefficientPackingTables<E>,
    maps: Option<&GaloisCollapse<F, E>>,
    kappa: &[E],
    sent: &[CyclotomicRing<F, S>],
    last: &CyclotomicRing<F, S>,
) -> Result<E, AkitaError> {
    if sent.len().checked_add(1) != Some(tables.live_block_weights().len())
        || S != tables.tail_weights().len()
    {
        return Err(AkitaError::InvalidProof);
    }
    let omega = maps
        .map(|maps| maps.omega_branches(tables.tail_weights()))
        .transpose()?;
    let mut result = E::zero();
    for (block, &u) in sent.iter().chain([last]).zip(tables.live_block_weights()) {
        let evaluate = |weights: &[E]| -> E {
            weights
                .iter()
                .zip(block.coefficients())
                .map(|(&weight, &value)| weight.mul_base(value))
                .sum()
        };
        if let (Some(maps), Some(branches)) = (maps, &omega) {
            for (r, (&factor, branch)) in kappa.iter().zip(branches).enumerate() {
                result += factor * maps.inverse_frobenius(u, r) * evaluate(branch);
            }
        } else {
            result += u * evaluate(tables.tail_weights());
        }
    }
    Ok(result)
}
