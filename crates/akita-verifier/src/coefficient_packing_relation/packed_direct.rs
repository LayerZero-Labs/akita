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
    terms: Vec<ScalarTerm<E>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ScalarTerm<E> {
    omega: Vec<E>,
    claims: Vec<E>,
    windows: Vec<Window<E>>,
}

/// In one witness chunk, a fixed slot of each successive D unit.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Window<E> {
    bases: Vec<usize>,
    blocks: Vec<E>,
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
        let mut terms = Vec::new();
        for branch in group.branches() {
            let weights = basis_weights_prefix(
                &branch.block_point,
                group.prepared_point().basis(),
                group.num_live_blocks(),
            )?;
            let mut windows = Vec::new();
            for unit in group
                .witness_layout()
                .units_for_group(group.group_index())?
            {
                let blocks = weights
                    .get(unit.global_block_range())
                    .ok_or(AkitaError::InvalidProof)?;
                for (slot, block) in unit.global_block_range().take(d.slots).enumerate() {
                    let bases = (0..group.num_claims())
                        .map(|claim| {
                            let address = unit.e_coefficient_index(
                                group.d_d(),
                                group.num_claims(),
                                digits.len(),
                                claim,
                                block,
                                0,
                                0,
                                0,
                            )?;
                            akita_error::checked::exact_div(address, coefficient_count)
                                .ok_or(AkitaError::InvalidProof)
                        })
                        .collect::<Result<_, _>>()?;
                    windows.push(Window {
                        bases,
                        blocks: blocks.iter().skip(slot).step_by(d.slots).copied().collect(),
                    });
                }
            }
            terms.push(ScalarTerm {
                omega: branch.omega.clone(),
                claims: branch.claims.clone(),
                windows,
            });
        }
        Ok(Self {
            coefficient_count,
            digit_stride,
            unit_stride,
            digits,
            scalar: group.scalar_claim_weight(),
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
            for (role, omega) in term.omega.chunks_exact(self.coefficient_count).enumerate() {
                let coefficient: E = omega.iter().zip(&equality).map(|(&w, &eq)| w * eq).sum();
                let offset = role
                    .checked_mul(self.digits.len())
                    .ok_or(AkitaError::InvalidProof)?;
                for window in &term.windows {
                    let bases = window
                        .bases
                        .iter()
                        .map(|base| base.checked_add(offset).ok_or(AkitaError::InvalidProof))
                        .collect::<Result<Vec<_>, _>>()?;
                    total += coefficient
                        * eval_affine_digit_intervals(
                            high,
                            &bases,
                            0,
                            window.blocks.len(),
                            self.unit_stride,
                            self.digit_stride,
                            &self.digits,
                            window.blocks.as_slice(),
                            &[],
                            &term.claims,
                        )?;
                }
            }
        }
        Ok(self.scalar * total)
    }
}
