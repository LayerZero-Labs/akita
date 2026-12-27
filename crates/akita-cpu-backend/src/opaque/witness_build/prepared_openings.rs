use super::coefficient_packing;
use super::d_rows;
use super::finalize::{RelationDQuotientWitness, RingRelationGroupWitness};
use crate::opaque::OperationCtx;
use crate::validation::signed_digit_kernel_for_setup;
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_params::{CommittedGroupParams, SignedDigitKernel};
use akita_types::{DigitBlocks, RingVec};
use jolt_field::{CanonicalEncoding, Field};
use std::sync::Arc;

/// The opening digits `ê`, at the width their radix selects
/// ([`SignedDigitKernel::for_log_basis`]). `I16` digits come only from an
/// evaluation trace on a level `akita_params::ProverCapacity::admit_fold`
/// admits them on, and the kernels with no 16-bit form refuse them.
#[derive(Clone, Debug)]
pub(crate) enum OpeningDigits {
    I8(DigitBlocks),
    I16(DigitBlocks<i16>),
}

impl OpeningDigits {
    pub(crate) fn digit_stride(&self) -> usize {
        match self {
            Self::I8(digits) => digits.digit_stride(),
            Self::I16(digits) => digits.digit_stride(),
        }
    }

    pub(crate) fn total_planes(&self) -> usize {
        match self {
            Self::I8(digits) => digits.total_planes(),
            Self::I16(digits) => digits.total_planes(),
        }
    }

    /// The digits as 8-bit planes, for `reader`, which has no 16-bit form.
    pub(crate) fn i8_digits(&self, reader: &str) -> Result<&DigitBlocks, AkitaError> {
        match self {
            Self::I8(digits) => Ok(digits),
            Self::I16(_) => Err(AkitaError::UnsupportedSchedule(format!(
                "16-bit opening digits reach {reader}, which reads 8-bit planes only"
            ))),
        }
    }
}

#[derive(Clone)]
enum ConsumerOpeningKind<F: Field> {
    EvaluationTrace {
        e_folded: Arc<RingVec<F>>,
    },
    CoefficientPacking {
        partials_by_claim: Arc<[crate::opaque::SubringCoefficientPackingPartials<F>]>,
    },
}

/// Opaque consumer state joining prepared opening rows to their E digits.
/// Cloning it shares its rows and digits.
#[derive(Clone)]
pub(crate) struct PreparedOpeningWitness<F: Field> {
    e_hat: Arc<OpeningDigits>,
    kind: ConsumerOpeningKind<F>,
}

fn decompose_opening_rows<F: Field + CanonicalEncoding, const D: usize>(
    pre_folded_e: &[&[CyclotomicRing<F, D>]],
    role_subcolumns: usize,
    depth_open: usize,
    log_basis: u32,
) -> Result<OpeningDigits, AkitaError> {
    let total_rows: usize = pre_folded_e.iter().map(|rows| rows.len()).sum();
    if role_subcolumns == 0 || !total_rows.is_multiple_of(role_subcolumns) {
        return Err(AkitaError::Internal(
            "E rows do not form complete native-role subcolumn groups".into(),
        ));
    }
    if depth_open == 0 {
        return Err(AkitaError::Internal("E rows have no opening digits".into()));
    }
    let planes_per_semantic = role_subcolumns
        .checked_mul(depth_open)
        .ok_or_else(|| AkitaError::Internal("E digit block width overflow".into()))?;
    let block_sizes = vec![planes_per_semantic; total_rows / role_subcolumns];
    let kernel = signed_digit_kernel_for_setup(log_basis, "for prover opening decomposition")?;
    let params = BalancedDecomposePow2Params::new(depth_open, log_basis);
    Ok(match kernel {
        SignedDigitKernel::I8 => OpeningDigits::I8(decompose_rows_into(
            pre_folded_e,
            block_sizes,
            depth_open,
            |row, planes| row.balanced_decompose_pow2_i8_into_with_params(planes, &params),
        )?),
        SignedDigitKernel::I16 => OpeningDigits::I16(decompose_rows_into(
            pre_folded_e,
            block_sizes,
            depth_open,
            |row, planes| row.balanced_decompose_pow2_i16_into(planes, &params),
        )?),
    })
}

fn decompose_rows_into<F: Field, T: Copy + Default, const D: usize>(
    pre_folded_e: &[&[CyclotomicRing<F, D>]],
    block_sizes: Vec<usize>,
    depth_open: usize,
    decompose: impl Fn(&CyclotomicRing<F, D>, &mut [[T; D]]),
) -> Result<DigitBlocks<T>, AkitaError> {
    let mut e_hat = DigitBlocks::zeroed(block_sizes, D)?;
    let mut planes = e_hat.typed_planes_mut::<D>()?.chunks_exact_mut(depth_open);
    for row in pre_folded_e.iter().flat_map(|rows| rows.iter()) {
        let out = planes
            .next()
            .ok_or_else(|| AkitaError::Internal("E rows exceed their digit planes".into()))?;
        decompose(row, out);
    }
    Ok(e_hat)
}

impl<F: Field + CanonicalEncoding> PreparedOpeningWitness<F> {
    pub(crate) fn evaluation_trace<const D: usize>(
        folded_by_claim: &[RingVec<F>],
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
        let e_hat = decompose_opening_rows::<F, D>(&typed, role_subcolumns, depth_open, log_basis)?;
        let e_folded = RingVec::from_coeffs(
            folded_by_claim
                .iter()
                .flat_map(|block| block.coeffs().iter().copied())
                .collect(),
        );
        Ok(Self {
            e_hat: Arc::new(e_hat),
            kind: ConsumerOpeningKind::EvaluationTrace {
                e_folded: Arc::new(e_folded),
            },
        })
    }

    pub(crate) fn coefficient_packing<const D: usize>(
        level: &CommittedGroupParams,
        opening_batch: &akita_params::OpeningClaimsLayout,
        geometry: &akita_params::RelationWitnessGeometry,
        group_index: usize,
        partials_by_claim: Vec<crate::opaque::SubringCoefficientPackingPartials<F>>,
    ) -> Result<Self, AkitaError> {
        let e_hat = coefficient_packing::materialize_coefficient_packing_d_input::<F, D>(
            level,
            opening_batch,
            geometry,
            group_index,
            &partials_by_claim,
        )?;
        Ok(Self {
            e_hat: Arc::new(OpeningDigits::I8(e_hat)),
            kind: ConsumerOpeningKind::CoefficientPacking {
                partials_by_claim: partials_by_claim.into(),
            },
        })
    }

    fn e_hat(&self) -> &OpeningDigits {
        &self.e_hat
    }

    /// Shift the evaluation-trace opening digits `ê` to decompose
    /// `x̄ + T_E·1` ([`crate::projected_l2::shift_field_planes`]) and return
    /// `T_E`. The folded rows stay unshifted: the consistency rows' quotient
    /// reads `x̄`, and Stage 2's `ω₀` cancels the excess `T_E`.
    #[cfg(feature = "projected-l2")]
    pub(crate) fn shift_opening_digits<const D: usize>(
        &mut self,
        depth_open: usize,
        log_basis: u32,
    ) -> Result<F, AkitaError> {
        if !matches!(self.kind, ConsumerOpeningKind::EvaluationTrace { .. }) {
            return Err(AkitaError::UnsupportedSchedule(
                "a shifted opening segment of a coefficient-packing opening".into(),
            ));
        }
        let OpeningDigits::I8(e_hat) = Arc::get_mut(&mut self.e_hat).ok_or_else(|| {
            AkitaError::Internal("opening digits are shared before their shift".into())
        })?
        else {
            return Err(AkitaError::UnsupportedSchedule(
                "a shifted opening segment of 16-bit opening digits".into(),
            ));
        };
        crate::projected_l2::shift_field_planes::<F, D>(
            e_hat.typed_planes_mut::<D>()?,
            depth_open,
            log_basis,
        )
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
            coefficient_packing::concatenate_group_d_inputs(
                opening_batch,
                &openings
                    .iter()
                    .map(|opening| opening.e_hat().i8_digits("the multi-group D input"))
                    .collect::<Result<Vec<_>, _>>()?,
            )
            .map(OpeningDigits::I8)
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
    // The D hiding randomness is one trailing block after every group's
    // opening columns, matching the widened D view.
    let hidden = (!randomness.is_empty())
        .then(|| {
            let e_hat = e_hat.i8_digits("the D hiding randomness")?;
            let mut digits = e_hat.digits().to_vec();
            digits.extend_from_slice(randomness);
            let mut block_sizes = e_hat.block_sizes().to_vec();
            block_sizes.push(randomness.len() / D);
            DigitBlocks::new(digits, block_sizes, D).map(OpeningDigits::I8)
        })
        .transpose()?;
    let e_hat = hidden.as_ref().unwrap_or(e_hat);
    if d_row_len == 0 {
        let quotients = match relation_mode {
            akita_params::RingRelationMode::QuotientLift => {
                RelationDQuotientWitness::QuotientLift(Arc::new(RingVec::from_coeffs(Vec::new())))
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
        e_hat,
        relation_mode,
    )? {
        d_rows::RelationDRows::QuotientLift { reduced, quotients } => Ok((
            RingVec::from_ring_elems(&reduced),
            RelationDQuotientWitness::QuotientLift(Arc::new(RingVec::from_ring_elems(&quotients))),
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
    use akita_params::sis::compute_num_digits_field_width;
    use jolt_field::{Prime64Offset59, Ring};

    type F = Prime64Offset59;
    const D: usize = 64;

    fn recompose<T: Copy + Into<i64>>(planes: &[[T; D]], log_basis: u32) -> CyclotomicRing<F, D> {
        let radix = F::from_u64(1 << log_basis);
        let coeffs = std::array::from_fn(|k| {
            planes.iter().rev().fold(F::from_u64(0), |acc, plane| {
                acc * radix + F::from_i64(plane[k].into())
            })
        });
        CyclotomicRing::from_coefficients(coeffs)
    }

    /// Opening digits take the width their radix selects and recompose
    /// their row; past radix 2^16 no kernel holds them.
    #[test]
    fn opening_digits_take_the_width_of_their_radix_and_recompose_their_row() {
        let row = CyclotomicRing::<F, D>::from_coefficients(std::array::from_fn(|k| {
            -F::from_u64(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(k as u64 + 1))
        }));
        for (log_basis, wide) in [(8, false), (9, true), (16, true)] {
            let depth = compute_num_digits_field_width(F::MODULUS_BITS, log_basis);
            let digits = decompose_opening_rows::<F, D>(&[&[row]], 1, depth, log_basis).unwrap();
            let recomposed = match &digits {
                OpeningDigits::I8(digits) => {
                    recompose(digits.typed_planes::<D>().unwrap(), log_basis)
                }
                OpeningDigits::I16(digits) => {
                    recompose(digits.typed_planes::<D>().unwrap(), log_basis)
                }
            };
            assert_eq!(matches!(digits, OpeningDigits::I16(_)), wide, "{log_basis}");
            assert_eq!(recomposed, row, "{log_basis}");
        }
        assert!(matches!(
            decompose_opening_rows::<F, D>(&[&[row]], 1, 8, 17),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}
