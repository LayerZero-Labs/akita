//! Canonical source/point/opening preparation shared by both wire adapters.
use super::*;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn prepare_openings<'claims, 'source, F, E, B>(
    opening: &OperationCtx<'_, F, B>,
    block_claims: &ProverOpeningData<
        'claims,
        E,
        OpeningSource<'source, B::CommitmentHandle, B::WitnessHandle>,
        F,
    >,
    protocol_points: &[Vec<E>],
    level_params: &CommittedGroupParams,
    basis: BasisMode,
    pad_base_evals: bool,
    check_claims: bool,
    mut point_message: impl FnMut(usize, &[E]) -> Result<(), AkitaError>,
) -> Result<
    (
        Vec<crate::backend::PreparedGroupOpening<E, B::PreparedOpeningHandle>>,
        Vec<E>,
    ),
    AkitaError,
>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Unreduced + PseudoMersenne + 'static,
    <F as Unreduced>::Wide: From<F> + AdditiveGroup,
    E: FpExtEncoding<F>
        + ChallengeCodec
        + ExtField<F>
        + Unreduced
        + Fold
        + Ring
        + MulBaseUnreduced<F>
        + AkitaSerialize
        + 'static,
    B: ProverBackend<F, E>,
{
    let backend = opening.backend();
    let session = opening.proof_session();
    let context = opening.proof_context();
    let opening_batch = block_claims.opening_layout().clone();
    let opening_method = level_params.opening_method();
    if !matches!(opening_method, akita_params::OpeningMethod::EvaluationTrace) && !check_claims {
        return Err(AkitaError::Internal(
            "coefficient packing cannot consume an extension-opening reduction".into(),
        ));
    }
    let final_group_index = level_params.validate_opening_batch(&opening_batch)?;
    let mut requests = Vec::with_capacity(opening_batch.num_groups());
    for (group_index, group_lp) in level_params.groups().iter().enumerate() {
        let ring_dimension = group_lp.inner_commit_matrix_params().ring_dimension();
        let group_alpha_bits = ring_dimension.trailing_zeros() as usize;
        let group_protocol_point = protocol_points.get(group_index).ok_or_else(|| {
            AkitaError::Internal("fold protocol point is missing for opening group".into())
        })?;
        if matches!(
            group_lp.opening_method(),
            akita_params::OpeningMethod::EvaluationTrace
        ) {
            let target_len = akita_error::checked::sum([
                group_alpha_bits,
                group_lp.position_index_bits(),
                group_lp.block_index_bits(),
            ])
            .ok_or_else(|| AkitaError::Internal("group opening point length overflow".into()))?;
            let allow_short_point = pad_base_evals && group_index == final_group_index;
            if group_protocol_point.len() > target_len
                || (!allow_short_point && group_protocol_point.len() != target_len)
            {
                return Err(AkitaError::Internal(format!(
                    "fold protocol point dimension mismatch: expected {target_len}, actual {}",
                    group_protocol_point.len(),
                )));
            }
        }
        let source = *block_claims.group(group_index)?;
        let logical_len = match source {
            OpeningSource::Commitment(h) => 1usize
                .checked_shl(u32::try_from(h.metadata().num_vars()).map_err(|_| {
                    AkitaError::Internal("commitment handle variable count exceeds u32".into())
                })?)
                .ok_or_else(|| {
                    AkitaError::Internal("commitment handle logical length overflow".into())
                })?,
            OpeningSource::Witness(h) => h.manifest().logical_len(),
        };
        let plan = crate::backend::ValidatedRecursiveGroupOpeningPlan::new(
            group_protocol_point,
            basis,
            ring_dimension,
            group_lp.num_positions_per_block(),
            group_lp.num_live_blocks(),
            group_alpha_bits,
            group_lp.opening_method(),
            logical_len,
        );
        requests.push(crate::backend::GroupOpeningRequest {
            context: context.for_group(group_index),
            source,
            plan,
        });
    }
    let prepared_group_openings = backend.prepare_openings(session, &requests)?;
    if prepared_group_openings.len() != requests.len() {
        return Err(AkitaError::InvalidSize {
            expected: requests.len(),
            actual: prepared_group_openings.len(),
        });
    }
    let mut scalar_openings = Vec::with_capacity(opening_batch.num_total_polynomials());
    for (group_index, prepared) in prepared_group_openings.iter().enumerate() {
        if prepared.scalar_openings().len()
            != opening_batch.group_layout(group_index)?.num_polynomials()
        {
            return Err(AkitaError::Internal(
                "fold backend scalar opening count differs from group layout".into(),
            ));
        }
        if check_claims {
            let claims = block_claims
                .opening_claims()
                .groups()
                .get(group_index)
                .ok_or_else(|| {
                    AkitaError::Internal("fold opening claim group is missing".into())
                })?;
            if prepared.scalar_openings() != claims.evaluations() {
                // Level 0 carries caller claims; later levels carry prover-generated claims.
                return Err(if context.fold_level() == 0 {
                    AkitaError::InvalidInput(
                        "claimed evaluation differs from the committed polynomial opening".into(),
                    )
                } else {
                    AkitaError::Internal(
                        "fold scalar opening differs from the generated recursive claim".into(),
                    )
                });
            }
        }
        if pad_base_evals {
            point_message(group_index, requests[group_index].plan.point())?;
        }
        scalar_openings.extend_from_slice(prepared.scalar_openings());
    }
    Ok((prepared_group_openings, scalar_openings))
}
