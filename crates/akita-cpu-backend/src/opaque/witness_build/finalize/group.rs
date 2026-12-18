//! Prepare the T digits and native inner rows consumed by witness emission and the quotient.

use super::super::assembly::GroupFoldedOpening;
use crate::device_buffers::device_shared_buffers;
use crate::kernels::linear::decompose_commit_blocks_into;
use akita_error::AkitaError;
use akita_params::{
    dispatch_for_field, CommitmentRingDims, CommittedGroupParams, OpeningClaimsLayout, RingRole,
};
use akita_types::{DigitBlocks, RingVec};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};

pub(crate) struct PreparedRingSwitchGroup<F: Field + CanonicalEncoding> {
    pub(crate) params: akita_params::GroupOpenPhaseParams,
    pub(crate) role_dims: CommitmentRingDims,
    pub(crate) e_hat: DigitBlocks,
    pub(crate) t_hat: DigitBlocks,
    /// Slice-major B hiding randomness of the consumed commitment.
    pub(crate) outer_randomness: Vec<i8>,
    /// Block-major native-A rows: `[block][A row][coefficient]`.
    pub(crate) recomposed_inner_rows: RingVec<F>,
    pub(crate) folded_opening: GroupFoldedOpening<F>,
    pub(crate) fold: crate::opaque::CpuAcceptedFold<F>,
}

/// Consumer-owned per-group inputs retained for recursive witness construction.
pub(crate) struct RingRelationGroupWitness<F: Field + CanonicalEncoding> {
    fold: crate::opaque::CpuAcceptedFold<F>,
    e_hat: DigitBlocks,
    folded_opening: GroupFoldedOpening<F>,
    inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
    role_dims: CommitmentRingDims,
}

impl<F: Field + CanonicalEncoding> RingRelationGroupWitness<F> {
    pub(crate) fn from_parts(
        fold: crate::opaque::CpuAcceptedFold<F>,
        e_hat: DigitBlocks,
        e_folded: RingVec<F>,
        inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
        role_dims: CommitmentRingDims,
    ) -> Self {
        Self {
            fold,
            e_hat,
            folded_opening: akita_types::OpeningFamily::EvaluationTrace(e_folded),
            inner_relation,
            role_dims,
        }
    }

    pub(crate) fn from_coefficient_packing_parts(
        fold: crate::opaque::CpuAcceptedFold<F>,
        e_hat: DigitBlocks,
        product: crate::arithmetic::coefficient_packing_fold::CoefficientPackingFoldProduct<F>,
        inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
        role_dims: CommitmentRingDims,
    ) -> Self {
        Self {
            fold,
            e_hat,
            folded_opening: akita_types::OpeningFamily::SubringCoefficientPacking(product),
            inner_relation,
            role_dims,
        }
    }

    fn ensure_role_dim<const D: usize>(&self, role: RingRole) -> Result<(), AkitaError> {
        let expected = self.role_dims.dim_for(role);
        if D != expected {
            return Err(AkitaError::Internal(format!(
                "ring relation witness role {role:?} expects d={expected}, requested D={D}"
            )));
        }
        match role {
            RingRole::Inner => {
                self.fold.ensure_ring_dim::<D>()?;
                if let akita_types::OpeningFamily::EvaluationTrace(e_folded) = &self.folded_opening
                {
                    if !e_folded.can_decode_vec(D) {
                        return Err(AkitaError::Internal(format!(
                            "folded E row width mismatch: expected {D}, actual {}",
                            e_folded.coeff_len(),
                        )));
                    }
                }
            }
            RingRole::Opening if self.e_hat.digit_stride() != D => {
                return Err(AkitaError::Internal(format!(
                    "E digit stride mismatch: expected {D}, actual {}",
                    self.e_hat.digit_stride(),
                )));
            }
            RingRole::Opening | RingRole::Outer => {}
        }
        Ok(())
    }

    /// Consume a group's retained material, reusing its inner row storage when possible.
    pub(super) fn prepare(
        self,
        lp: &CommittedGroupParams,
        opening_batch: &OpeningClaimsLayout,
        group_index: usize,
    ) -> Result<PreparedRingSwitchGroup<F>, AkitaError> {
        let group_lp = lp.group_params(opening_batch, group_index)?;
        let group_dims = lp.group_role_dims(opening_batch, group_index)?;
        if self.role_dims != group_dims {
            return Err(AkitaError::Internal(format!(
                "ring-switch witness group {group_index} role dimensions differ from the level"
            )));
        }
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            group_dims.d_a(),
            |D_G| self.ensure_role_dim::<D_G>(RingRole::Inner)
        )?;
        dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Opening),
            F,
            group_dims.d_d(),
            |D_G| self.ensure_role_dim::<D_G>(RingRole::Opening)
        )?;
        let Self {
            fold,
            e_hat,
            folded_opening,
            inner_relation,
            ..
        } = self;
        let polynomial_count = opening_batch.group_layout(group_index)?.num_polynomials();
        if inner_relation.ring_dimension() != group_dims.d_a() {
            return Err(AkitaError::Internal(format!(
                "inner-relation ring dimension mismatch: expected {}, actual {}",
                group_dims.d_a(),
                inner_relation.ring_dimension(),
            )));
        }
        let inner_rows_by_polynomial = inner_relation.rows();
        if inner_rows_by_polynomial.len() != polynomial_count {
            return Err(AkitaError::InvalidSize {
                expected: polynomial_count,
                actual: inner_rows_by_polynomial.len(),
            });
        }
        let expected_rings_per_polynomial = group_lp
            .num_live_blocks()
            .checked_mul(group_lp.a_rows_len())
            .ok_or_else(|| AkitaError::Internal("commitment hint row count overflow".into()))?;
        let coefficients_per_polynomial = expected_rings_per_polynomial
            .checked_mul(group_dims.d_a())
            .ok_or_else(|| {
                AkitaError::Internal("commitment hint coefficient count overflow".into())
            })?;
        let expected_coefficients = polynomial_count
            .checked_mul(coefficients_per_polynomial)
            .ok_or_else(|| {
                AkitaError::Internal("commitment hint coefficient count overflow".into())
            })?;
        let build_t_hat = || {
            dispatch_for_field!(
                ProtocolDispatchSlot::Role(RingRole::Inner),
                F,
                group_dims.d_a(),
                |D_G| {
                    dispatch_for_field!(
                        ProtocolDispatchSlot::Role(RingRole::Outer),
                        F,
                        group_dims.d_b(),
                        |D_B| {
                            let mut blocks =
                                Vec::with_capacity(polynomial_count * group_lp.num_live_blocks());
                            for rows in inner_rows_by_polynomial {
                                let typed_rows = rows.as_ring_slice::<D_G>().map_err(|_| {
                                    AkitaError::Internal(
                                        "commitment hint row ring storage is invalid".into(),
                                    )
                                })?;
                                if typed_rows.len() != expected_rings_per_polynomial {
                                    return Err(AkitaError::Internal(format!(
                                        "commitment hint row count mismatch: expected \
                                         {expected_rings_per_polynomial}, actual {}",
                                        typed_rows.len(),
                                    )));
                                }
                                blocks.extend(typed_rows.chunks_exact(group_lp.a_rows_len()));
                            }
                            decompose_commit_blocks_into::<F, D_G, D_B>(
                                &blocks,
                                group_lp.num_digits_outer(),
                                group_lp.log_basis_outer(),
                            )
                        }
                    )
                }
            )
        };
        let outer_randomness = inner_relation.outer_randomness().to_vec();
        let (t_hat, recomposed_inner_rows) = if polynomial_count == 1 {
            // `build_t_hat` checks this row's ring count before it is moved.
            let t_hat = build_t_hat()?;
            let row = inner_relation.into_rows().pop().ok_or_else(|| {
                AkitaError::Internal(
                    "prepared ring-switch group has no inner coefficient row".into(),
                )
            })?;
            (t_hat, row)
        } else {
            let recompose = || -> Result<RingVec<F>, AkitaError> {
                let mut coefficients = Vec::with_capacity(expected_coefficients);
                cfg_chunks_mut!(
                    &mut coefficients.spare_capacity_mut()[..expected_coefficients],
                    coefficients_per_polynomial
                )
                .zip(cfg_iter!(inner_rows_by_polynomial))
                .try_for_each(|(destination, rows)| {
                    if rows.coeffs().len() != destination.len() {
                        return Err(AkitaError::InvalidSize {
                            expected: destination.len(),
                            actual: rows.coeffs().len(),
                        });
                    }
                    destination.write_copy_of_slice(rows.coeffs());
                    Ok(())
                })?;
                // SAFETY: `expected_coefficients` is `polynomial_count` chunks
                // of `coefficients_per_polynomial`, the zip pairs each chunk
                // with one of the `polynomial_count` rows checked above, and
                // the closure fully wrote every chunk before returning `Ok`.
                unsafe { coefficients.set_len(expected_coefficients) };
                RingVec::from_coeffs_with_ring_dim(coefficients, group_dims.d_a())
            };
            // Part of the device schedule; see `set_device_shared_buffers`.
            if device_shared_buffers() {
                let (t_hat, recomposed) = cfg_join!(build_t_hat, recompose);
                (t_hat?, recomposed?)
            } else {
                (build_t_hat()?, recompose()?)
            }
        };
        let expected_randomness = group_lp
            .profile
            .derive_slice_geometry()?
            .total_blinding_cols()?
            .checked_mul(group_dims.d_b())
            .ok_or_else(|| AkitaError::Internal("B randomness length overflow".into()))?;
        if outer_randomness.len() != expected_randomness {
            return Err(AkitaError::Internal(
                "consumed commitment's B randomness disagrees with its profile".into(),
            ));
        }
        Ok(PreparedRingSwitchGroup {
            params: group_lp,
            role_dims: group_dims,
            e_hat,
            t_hat,
            outer_randomness,
            recomposed_inner_rows,
            folded_opening,
            fold,
        })
    }
}
