use super::coefficient_packing;
use super::d_rows;
use super::finalize::{RelationDQuotientWitness, RingRelationGroupWitness};
use crate::opaque::{opening_data::OpeningData, OperationCtx, SubringCoefficientPackingPartials};
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_error::AkitaError;
use akita_params::CommittedGroupParams;
use akita_types::{DigitBlocks, RingVec};
use jolt_field::{CanonicalEncoding, Field};

enum ConsumerOpeningKind<F: Field> {
    EvaluationTrace {
        e_folded: OpeningData<RingVec<F>>,
    },
    CoefficientPacking {
        partials_by_claim: Vec<SubringCoefficientPackingPartials<F>>,
    },
}

/// Opaque consumer state joining prepared opening rows to their E digits.
pub(crate) struct PreparedOpeningWitness<F: Field> {
    e_hat: OpeningData<DigitBlocks>,
    kind: ConsumerOpeningKind<F>,
}

fn decompose_opening_rows<F: Field + CanonicalEncoding, const D: usize>(
    pre_folded_e: &[&[akita_algebra::CyclotomicRing<F, D>]],
    role_subcolumns: usize,
    depth_open: usize,
    log_basis: u32,
    secret: bool,
) -> Result<OpeningData<DigitBlocks>, AkitaError> {
    let params = BalancedDecomposePow2Params::new(depth_open, log_basis);
    let total_rows: usize = pre_folded_e.iter().map(|rows| rows.len()).sum();
    if role_subcolumns == 0 || !total_rows.is_multiple_of(role_subcolumns) {
        return Err(AkitaError::Internal(
            "E rows do not form complete native-role subcolumn groups".into(),
        ));
    }
    let planes_per_semantic = role_subcolumns
        .checked_mul(depth_open)
        .ok_or_else(|| AkitaError::Internal("E digit block width overflow".into()))?;
    let mut e_hat = OpeningData::new(
        DigitBlocks::zeroed(vec![planes_per_semantic; total_rows / role_subcolumns], D)?,
        secret,
        DigitBlocks::zeroize_digits,
    );
    let mut offset = 0usize;
    for folded_rows in pre_folded_e {
        for row in *folded_rows {
            let planes = &mut e_hat.typed_planes_mut::<D>()?[offset..offset + depth_open];
            if secret {
                akita_algebra::balanced_decompose_coefficients_pow2_i8_secret_into(
                    row.coefficients(),
                    planes.as_flattened_mut(),
                    &params,
                );
            } else {
                row.balanced_decompose_pow2_i8_into_with_params(planes, &params);
            }
            offset += depth_open;
        }
    }
    Ok(e_hat)
}

impl<F: Field + CanonicalEncoding> PreparedOpeningWitness<F> {
    pub(crate) fn evaluation_trace<const D: usize>(
        folded_by_claim: &OpeningData<Vec<RingVec<F>>>,
        role_subcolumns: usize,
        depth_open: usize,
        log_basis: u32,
    ) -> Result<Self, AkitaError> {
        let typed = folded_by_claim
            .iter()
            .map(|rows| {
                rows.as_ring_slice::<D>().map_err(|_| {
                    AkitaError::Internal("prepared opening row ring storage is invalid".into())
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let secret = folded_by_claim.is_secret();
        let e_hat =
            decompose_opening_rows::<F, D>(&typed, role_subcolumns, depth_open, log_basis, secret)?;
        let mut coefficients =
            Vec::with_capacity(folded_by_claim.iter().map(RingVec::coeff_len).sum());
        for rows in folded_by_claim.iter() {
            coefficients.extend_from_slice(rows.coeffs());
        }
        let e_folded = OpeningData::new(
            RingVec::from_coeffs(coefficients),
            secret,
            RingVec::zeroize_coeffs,
        );
        Ok(Self {
            e_hat,
            kind: ConsumerOpeningKind::EvaluationTrace { e_folded },
        })
    }

    pub(crate) fn coefficient_packing<const D: usize>(
        level: &CommittedGroupParams,
        opening_batch: &akita_params::OpeningClaimsLayout,
        geometry: &akita_params::RelationWitnessGeometry,
        group_index: usize,
        partials_by_claim: Vec<SubringCoefficientPackingPartials<F>>,
    ) -> Result<Self, AkitaError> {
        let e_hat = coefficient_packing::materialize_coefficient_packing_d_input::<F, D>(
            level,
            opening_batch,
            geometry,
            group_index,
            &partials_by_claim,
            partials_by_claim
                .iter()
                .any(SubringCoefficientPackingPartials::is_secret),
        )?;
        Ok(Self {
            e_hat,
            kind: ConsumerOpeningKind::CoefficientPacking { partials_by_claim },
        })
    }

    fn e_hat(&self) -> &OpeningData<DigitBlocks> {
        &self.e_hat
    }

    pub(crate) fn into_relation_witness(
        self,
        fold: crate::opaque::CpuAcceptedFold<F>,
        challenges: akita_types::GroupFoldChallenges,
        inner_relation: crate::opaque::OpaqueInnerRelationState<F>,
        role_dims: akita_params::CommitmentRingDims,
    ) -> Result<RingRelationGroupWitness<F>, AkitaError> {
        match (self.kind, challenges) {
            (
                ConsumerOpeningKind::EvaluationTrace { e_folded },
                akita_types::OpeningFamily::EvaluationTrace(_),
            ) => Ok(RingRelationGroupWitness::from_parts(
                fold,
                self.e_hat,
                e_folded,
                inner_relation,
                role_dims,
            )),
            (
                ConsumerOpeningKind::CoefficientPacking { partials_by_claim },
                akita_types::OpeningFamily::SubringCoefficientPacking(challenges),
            ) => {
                let product = coefficient_packing::fold_coefficient_packing_group(
                    challenges.geometry(),
                    &partials_by_claim,
                    challenges.canonical(),
                    self.e_hat.is_secret(),
                )?;
                Ok(RingRelationGroupWitness::from_coefficient_packing_parts(
                    fold,
                    self.e_hat,
                    product,
                    inner_relation,
                    role_dims,
                ))
            }
            _ => Err(AkitaError::InvalidSetup(
                "prepared opening material and fold challenges disagree".into(),
            )),
        }
    }
}

type PreparedGroupWitnessOutput<F, E> = (
    PreparedOpeningWitness<F>,
    akita_prover::backend::PreparedRelationOpening<F, E>,
    Vec<E>,
);

pub(super) fn prepare_group_opening_witness<F, E, const D: usize>(
    handle: &crate::opaque::CpuPreparedOpeningHandle<F, E>,
    level: &CommittedGroupParams,
    opening_batch: &akita_params::OpeningClaimsLayout,
    geometry: &akita_params::RelationWitnessGeometry,
    group_index: usize,
    group_dims: akita_params::CommitmentRingDims,
) -> Result<PreparedGroupWitnessOutput<F, E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: jolt_field::ExtField<F>,
{
    let (opening, public) =
        handle.relation_opening::<D>(level, opening_batch, geometry, group_index, group_dims)?;
    Ok((opening, public, handle.scalar_openings().to_vec()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_opening_relation_rows<F, RB, const D: usize>(
    ring_switch_ctx: &OperationCtx<'_, F, RB>,
    opening_batch: &akita_params::OpeningClaimsLayout,
    openings: &[PreparedOpeningWitness<F>],
    has_preceding_groups: bool,
    d_row_len: usize,
    log_basis: u32,
    relation_mode: akita_params::RingRelationMode,
    randomness: &[i8],
) -> Result<(RingVec<F>, RelationDQuotientWitness<F>), AkitaError>
where
    F: Field + CanonicalEncoding,
    RB: crate::opaque::RingSwitchProveBackend<F, D> + crate::opaque::DigitRowsComputeBackend<F>,
{
    let concatenated = has_preceding_groups
        .then(|| {
            coefficient_packing::concatenate_group_d_inputs::<D>(
                opening_batch,
                &openings
                    .iter()
                    .map(PreparedOpeningWitness::e_hat)
                    .collect::<Vec<_>>(),
            )
        })
        .transpose()?;
    let e_hat = concatenated
        .as_ref()
        .or_else(|| openings.first().map(PreparedOpeningWitness::e_hat))
        .ok_or_else(|| {
            AkitaError::Internal(
                "prepared opening relation has no first or concatenated E digit input".into(),
            )
        })?;
    // The D hiding randomness is appended as trailing ring columns after every
    // group's opening columns, matching the widened D view. When masks are
    // present, assemble the combined D input inside a wiping owner so secret
    // mask digits never enter a non-wiping `DigitBlocks` allocation.
    let base_planes = e_hat.typed_planes::<D>()?;
    let secret = e_hat.is_secret() || !randomness.is_empty();
    let hidden = (!randomness.is_empty())
        .then(|| -> Result<zeroize::Zeroizing<Vec<[i8; D]>>, AkitaError> {
            let mask_planes = crate::arithmetic::randomness_planes::<D>(randomness)?;
            let total = base_planes
                .len()
                .checked_add(mask_planes.len())
                .ok_or_else(|| AkitaError::Internal("D-role plane count overflow".into()))?;
            let mut combined = zeroize::Zeroizing::new(Vec::new());
            combined.try_reserve_exact(total).map_err(|_| {
                AkitaError::Internal("D-role secret buffer allocation failed".into())
            })?;
            combined.extend_from_slice(base_planes);
            combined.extend_from_slice(&mask_planes);
            Ok(combined)
        })
        .transpose()?;
    let d_planes: &[[i8; D]] = hidden.as_deref().map_or(base_planes, Vec::as_slice);
    if d_row_len == 0 {
        let quotients = match relation_mode {
            akita_params::RingRelationMode::QuotientLift => {
                RelationDQuotientWitness::QuotientLift(RingVec::from_coeffs(Vec::new()))
            }
            akita_params::RingRelationMode::ReducedEvaluation => {
                RelationDQuotientWitness::ReducedEvaluation
            }
        };
        return Ok((RingVec::from_coeffs(Vec::new()), quotients));
    }
    match d_rows::compute_relation_d_rows::<F, RB, D>(
        ring_switch_ctx,
        d_row_len,
        log_basis,
        d_planes,
        relation_mode,
        secret,
    )? {
        d_rows::RelationDRows::QuotientLift { reduced, quotients } => Ok((
            RingVec::from_ring_elems(&reduced),
            RelationDQuotientWitness::QuotientLift(RingVec::from_ring_elems(&quotients)),
        )),
        d_rows::RelationDRows::ReducedEvaluation { reduced } => Ok((
            RingVec::from_ring_elems(&reduced),
            RelationDQuotientWitness::ReducedEvaluation,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque::SubringCoefficientPackingPlan;
    use akita_params::SisModulusProfileId;
    use akita_types::{coefficient_packing_fixture, SubringCoefficientPackingTables};
    use jolt_field::{One, Prime128Offset6A23801F as F};

    #[test]
    fn clear_kernel_fallback_inherits_secrecy_through_e_digits() {
        let fixture = coefficient_packing_fixture::<F, F>(
            SisModulusProfileId::Q128Offset6A23801F,
            64,
            64,
            64,
            6,
            4,
            9,
            2,
            2,
        );
        let tables = SubringCoefficientPackingTables::new(fixture.prepared_point).unwrap();
        let point = tables.point();
        let mut partials = (0..2)
            .map(|_| {
                SubringCoefficientPackingPartials::new(
                    point.geometry(),
                    point.num_live_blocks(),
                    vec![F::one(); 128],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let assemble = |claims| {
            PreparedOpeningWitness::coefficient_packing::<64>(
                &fixture.params,
                &fixture.opening_batch,
                fixture.relation_plan.relation_witness_geometry(),
                0,
                claims,
            )
            .unwrap()
        };
        let clear = SubringCoefficientPackingPlan {
            tables: &tables,
            secret: false,
        };
        clear.protect_partials(&mut partials);
        let public = assemble(partials.clone());
        assert!(!public.e_hat().is_secret());
        assert!(public.e_hat().digits().iter().any(|&digit| digit != 0));

        let private = SubringCoefficientPackingPlan {
            secret: true,
            ..clear
        };
        let original = partials[0].coordinates().as_ptr();
        private.protect_partials(&mut partials);
        assert_eq!(partials[0].coordinates().as_ptr(), original);
        assert!(partials
            .iter()
            .all(SubringCoefficientPackingPartials::is_secret));
        let protected = assemble(partials.clone());
        assert!(protected.e_hat().is_secret());
        assert_eq!(protected.e_hat().digits(), public.e_hat().digits());

        clear.protect_partials(&mut partials);
        assert!(partials
            .iter()
            .all(SubringCoefficientPackingPartials::is_secret));
    }
}
