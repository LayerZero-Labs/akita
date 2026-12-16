//! Integer quotient term of the lifted inner rows of small-modulus groups.
//!
//! An inner row of a small-modulus group holds over the integers only after
//! the multiple of the group's prime is removed:
//! `sum c * t - sum M * z - prime * k = (X^d + 1) * r`. The digits of `k`
//! sit in the witness tail under the digit range check, and this module
//! evaluates the weight `-eq_tau1[row] * prime * sum_i b^i * k_i(alpha)` of
//! those digits.

use super::{canonical_relation_lane_index, evaluate_lane_segment};
use crate::relation::prepared_point::PreparedLiftedRelationPoint;
use crate::relation::RelationMatrixEvaluator;
use akita_error::AkitaError;
use akita_params::{gadget_row_scalars, RelationRowFamily, RelationWitnessGeometry};
use akita_types::{small_modulus_field_element, FpExtEncoding};
use jolt_field::{CanonicalEncoding, ExtField, Field, Ring};

const DIRECT_ROOT_REQUIRED: &str = "small-modulus group requires a direct root setup";

/// Whether the level of `evaluator` has a small-modulus group, by its
/// group parameters or by integer quotient rows in its witness layout.
///
/// # Errors
///
/// Returns an error if a group's parameters cannot be resolved.
pub(super) fn level_has_small_modulus_group<E: Field>(
    evaluator: &RelationMatrixEvaluator<E>,
) -> Result<bool, AkitaError> {
    let context = &evaluator.flat_context;
    if !context.witness_layout.integer_quotient_rows().is_empty() {
        return Ok(true);
    }
    for group_index in 0..context.opening_batch.num_groups() {
        let group_params = context
            .level_params
            .group_params(&context.opening_batch, group_index)?;
        if group_params.profile.small_modulus_matrix_key().is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Refuse a level with a small-modulus group on an evaluation path whose
/// setup contribution speaks of the shared matrix only.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] if the level has a small-modulus
/// group, and any error of [`level_has_small_modulus_group`].
pub(super) fn refuse_small_modulus_groups<E: Field>(
    evaluator: &RelationMatrixEvaluator<E>,
) -> Result<(), AkitaError> {
    if level_has_small_modulus_group(evaluator)? {
        return Err(AkitaError::InvalidSetup(DIRECT_ROOT_REQUIRED.into()));
    }
    Ok(())
}

/// Evaluate the integer quotient term of every lifted inner row.
///
/// The rows expected are exactly one for each A row of each group whose
/// relation layout declares integer quotient rows, with that declaration's
/// prime and digit count and the group's inner ring dimension, attached to
/// the `Inner` relation row of the same group and A row. The witness layout
/// must hold those rows and no other, and a group declares them exactly when
/// its parameters name a small-modulus matrix. The value is zero for a level
/// without such a group.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidProof`] if the witness layout's integer
/// quotient rows differ from the expected set in any of these respects, and
/// any error of the layout's address function or of the lane evaluation.
pub(super) fn evaluate_integer_quotient_rows<F, E>(
    evaluator: &RelationMatrixEvaluator<E>,
    prepared_point: &PreparedLiftedRelationPoint<E>,
    row_families: &[RelationRowFamily],
) -> Result<E, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: FpExtEncoding<F> + Ring + ExtField<F>,
{
    let context = &evaluator.flat_context;
    let layout = &context.witness_layout;
    let integer_rows = layout.integer_quotient_rows();
    let relation_geometry = RelationWitnessGeometry::for_level(
        &context.level_params,
        &context.opening_batch,
        context.extension_degree,
    )?;

    let mut expected_rows = 0usize;
    for group in &relation_geometry.rhs_layout().groups {
        let group_params = context
            .level_params
            .group_params(&context.opening_batch, group.group_index)?;
        let matrix_key = group_params.profile.small_modulus_matrix_key();
        let (declared, key) = match (group.integer_quotient, matrix_key) {
            (None, None) => continue,
            (Some(declared), Some(key)) => (declared, key),
            _ => return Err(AkitaError::InvalidProof),
        };
        if u64::from(declared.prime.modulus()) != u64::from(key.prime.modulus())
            || key.rows != group.n_a
            || key.ring_dimension != group.role_dims.d_a()
        {
            return Err(AkitaError::InvalidProof);
        }
        for a_row in 0..group.n_a {
            let matches = integer_rows
                .iter()
                .filter(|row| row.group_index() == group.group_index && row.a_row() == a_row)
                .count();
            if matches != 1 {
                return Err(AkitaError::InvalidProof);
            }
        }
        expected_rows = expected_rows
            .checked_add(group.n_a)
            .ok_or(AkitaError::InvalidProof)?;
    }
    if integer_rows.len() != expected_rows {
        return Err(AkitaError::InvalidProof);
    }

    let mut evaluation = E::zero();
    for row in integer_rows {
        let group = relation_geometry
            .rhs_layout()
            .groups
            .iter()
            .find(|group| group.group_index == row.group_index())
            .ok_or(AkitaError::InvalidProof)?;
        let declared = group.integer_quotient.ok_or(AkitaError::InvalidProof)?;
        let modulus = u64::from(declared.prime.modulus());
        let depth = usize::from(declared.depth);
        let ring_dimension = group.role_dims.d_a();
        if u64::from(row.prime().modulus()) != modulus
            || usize::from(row.depth()) != depth
            || row.ring_dimension() != ring_dimension
        {
            return Err(AkitaError::InvalidProof);
        }
        match row_families.get(row.relation_row()) {
            Some(RelationRowFamily::Inner {
                group_index,
                row: a_row,
                geometry,
            }) if *group_index == row.group_index()
                && *a_row == row.a_row()
                && geometry.polynomial_modulus_dimension() == ring_dimension => {}
            _ => return Err(AkitaError::InvalidProof),
        }
        let row_weight = evaluator
            .eq_tau1
            .get(row.relation_row())
            .copied()
            .ok_or(AkitaError::InvalidProof)?;
        let role_factors = prepared_point.for_dimension(ring_dimension)?;
        let gadget = gadget_row_scalars::<F>(depth, evaluator.log_basis);
        if gadget.len() != depth {
            return Err(AkitaError::InvalidProof);
        }
        let mut row_evaluation = E::zero();
        for (digit, &scalar) in gadget.iter().enumerate() {
            let physical_coefficient =
                layout.k_coefficient_index(row.group_index(), row.a_row(), digit, 0)?;
            let lane_start = canonical_relation_lane_index(
                evaluator.relation_address_geometry,
                physical_coefficient,
            )?;
            let lane_evaluation = evaluate_lane_segment(
                prepared_point.relation_address().equality_window(),
                lane_start,
                &role_factors.lane_powers,
            )?;
            row_evaluation += lane_evaluation.mul_base(scalar);
        }
        let prime = E::one().mul_base(small_modulus_field_element::<F>(modulus));
        evaluation -= row_evaluation * row_weight * prime;
    }
    Ok(evaluation)
}
