//! Evaluate the scalar opening row with one contraction per Frobenius term.
//! In each chunk the digit stride is d_D and a new D unit starts after
//! max(s, d_D) times the digit depth. Unused slots have zero block weight.

use akita_algebra::offset_eq::eval_affine_digit_intervals;
use akita_error::AkitaError;
use akita_params::{basis_weights_prefix, OpeningDUnit};
use akita_types::ValidatedCoefficientPackingGroup;
use jolt_field::Field;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PackedDirect<E: Field> {
    coefficient_count: usize,
    digit_stride: usize,
    unit_stride: usize,
    digits: Arc<[E]>,
    scalar: E,
    // Each role stores the claim bases in window order, shared by all terms.
    bases_by_role: Vec<Vec<usize>>,
    terms: Vec<ScalarTerm<E>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ScalarTerm<E> {
    omega: Vec<E>,
    claims: Vec<E>,
    // One block-weight vector per live slot in each witness chunk.
    block_weights: Vec<Vec<E>>,
}

impl<E: Field> PackedDirect<E> {
    pub(super) fn new<F: Field>(
        group: &ValidatedCoefficientPackingGroup<'_, '_, F, E>,
        digits: Arc<[E]>,
    ) -> Result<Self, AkitaError> {
        let s = group.geometry().challenge_subring_dimension();
        let d = OpeningDUnit::new(s, group.d_d())?;
        let coefficient_count = s.min(group.d_d());
        let digit_stride = group.d_d() / coefficient_count;
        let unit_stride = (d.width / coefficient_count)
            .checked_mul(digits.len())
            .ok_or(AkitaError::InvalidProof)?;
        let windows = group
            .witness_layout()
            .units_for_group(group.group_index())?
            .flat_map(|unit| {
                unit.global_block_range()
                    .take(d.slots)
                    .enumerate()
                    .map(move |(slot, block)| (unit, slot, block))
            });
        let mut bases_by_role = Vec::new();
        for role in 0..d.ring_elements {
            let mut bases = Vec::new();
            for (unit, _, block) in windows.clone() {
                for claim in 0..group.num_claims() {
                    let address = unit.e_coefficient_index(
                        group.d_d(),
                        group.num_claims(),
                        digits.len(),
                        claim,
                        block,
                        role,
                        0,
                        0,
                    )?;
                    bases.push(
                        akita_error::checked::exact_div(address, coefficient_count)
                            .ok_or(AkitaError::InvalidProof)?,
                    );
                }
            }
            bases_by_role.push(bases);
        }
        let mut terms = Vec::new();
        for branch in group.branches() {
            let weights = basis_weights_prefix(
                &branch.block_point,
                group.prepared_point().basis(),
                group.num_live_blocks(),
            )?;
            let mut block_weights = Vec::new();
            for (unit, slot, _) in windows.clone() {
                let blocks = weights
                    .get(unit.global_block_range())
                    .ok_or(AkitaError::InvalidProof)?;
                block_weights.push(blocks.iter().skip(slot).step_by(d.slots).copied().collect());
            }
            terms.push(ScalarTerm {
                omega: branch.omega.clone(),
                claims: branch.claims.clone(),
                block_weights,
            });
        }
        Ok(Self {
            coefficient_count,
            digit_stride,
            unit_stride,
            digits,
            scalar: group.scalar_claim_weight(),
            bases_by_role,
            terms,
        })
    }

    pub(super) fn evaluate(&self, point: &[E]) -> Result<E, AkitaError> {
        let (low, high) = point
            .split_at_checked(self.coefficient_count.trailing_zeros() as usize)
            .ok_or(AkitaError::InvalidProof)?;
        let equality = akita_algebra::eq_evals_prefix(low, self.coefficient_count)?;
        let mut total = E::zero();
        for term in &self.terms {
            for (omega, bases) in term
                .omega
                .chunks_exact(self.coefficient_count)
                .zip(&self.bases_by_role)
            {
                let coefficient: E = omega.iter().zip(&equality).map(|(&w, &eq)| w * eq).sum();
                // The validated group has one nonempty set of claims per window.
                for (blocks, bases) in term
                    .block_weights
                    .iter()
                    .zip(bases.chunks_exact(term.claims.len()))
                {
                    total += coefficient
                        * eval_affine_digit_intervals(
                            high,
                            bases,
                            0,
                            blocks.len(),
                            self.unit_stride,
                            self.digit_stride,
                            &self.digits,
                            blocks.as_slice(),
                            &[],
                            &term.claims,
                        )?;
                }
            }
        }
        Ok(self.scalar * total)
    }
}
