use super::*;
use crate::schedule_params::ProjectedL2Offer;

pub(super) fn attach_source_moments(
    ctx: &SuffixCtx<'_>,
    state: SuffixState<'_>,
    is_root_level: bool,
    candidates: Vec<FoldCandidate>,
) -> Result<Vec<PlannedFoldCandidate>, AkitaError> {
    let policy = ctx.policy;
    let incoming_setup_prefix = state.topology.incoming_setup_prefix();
    let mut candidates_with_source = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let FoldCandidate {
            params,
            next_witness_len,
            checked_level,
        } = candidate;
        let opening_layout = params.opening_layout_for_final_group(params.group())?;
        // A fold that cannot be priced, such as one whose challenge message
        // exceeds the message limit, can never be planned.
        let fold_cost = match akita_params::FoldChallengeCost::new(&params, &opening_layout) {
            Ok(cost) => cost,
            Err(AkitaError::InvalidSetup(_)) => continue,
            Err(error) => return Err(error),
        };
        let current_opening_layout = &opening_layout;
        let opening_reduction_bytes = if params
            .opening_method()
            .requires_extension_opening_reduction(policy.claim_ext_degree)
        {
            akita_params::extension_opening_reduction_level_bytes(
                policy.challenge_field_bits()?,
                policy.claim_ext_degree,
                opening_layout.aggregate_polynomial_group_layout()?,
            )?
        } else {
            0
        };
        let chunk_shape = if params.witness_chunk.num_chunks > 1 {
            Some(
                akita_params::WitnessLayout::new(
                    &params,
                    &opening_layout,
                    &akita_params::RelationWitnessGeometry::for_level(
                        &params,
                        &opening_layout,
                        policy.claim_ext_degree,
                    )?,
                    params.witness_chunk.num_chunks,
                    akita_params::RelationQuotientPlan::for_field_bits(
                        &params,
                        policy.decomposition.field_bits(),
                    )?,
                )?
                .chunk_shape()?,
            )
        } else {
            None
        };
        // Under an offer that chains projected-L2 levels, the level after a
        // projected-L2 one takes a projected-L2 form or the terminal, neither
        // of which reads a source moment (`search::process_candidate_batch`),
        // so the states after one share their memo entries across moments.
        let reads_moment = params.projected_l2.is_none()
            || !ctx.projected_l2_offer.is_some_and(ProjectedL2Offer::chains);
        let next_source_moment = if policy.selective_l2_response_model_enabled() && reads_moment {
            let source_groups = if is_root_level {
                crate::response_model::root_group_source_moments(
                    &params,
                    current_opening_layout,
                    ctx.root_source_contract.ok_or_else(|| {
                        AkitaError::InvalidSetup("root batch is missing its source contract".into())
                    })?,
                    ctx.precommitted_source_contracts,
                )?
            } else if let Some(natural_prefix_len) = incoming_setup_prefix {
                let prefix_params = params.group_params(current_opening_layout, 0)?;
                let prefix_moment = crate::response_model::uniform_field_source_moment(
                    natural_prefix_len,
                    policy.decomposition.field_bits(),
                    prefix_params.log_basis_inner(),
                    prefix_params.num_digits_inner(),
                )?;
                vec![
                    prefix_moment,
                    state.source_moment.ok_or_else(|| {
                        AkitaError::InvalidSetup("recursive response source is missing".into())
                    })?,
                ]
            } else {
                vec![state.source_moment.ok_or_else(|| {
                    AkitaError::InvalidSetup("recursive response source is missing".into())
                })?]
            };
            Some(crate::response_model::next_source_moment(
                &params,
                current_opening_layout,
                &source_groups,
                policy.decomposition.field_bits(),
                policy.claim_ext_degree,
            )?)
        } else {
            None
        };
        let check = || {
            akita_params::CheckedFoldLevel::new(
                &params,
                current_opening_layout,
                policy.claim_ext_degree,
                state.predecessor(ctx.level_zero_is_root),
            )
        };
        let checked_level = match checked_level {
            // The generator checked the level at the balanced-digit bound of
            // the request's source, which is this state's predecessor.
            Some(checked_level) => {
                debug_assert_eq!(check().as_ref(), Ok(&*checked_level));
                checked_level
            }
            None => Arc::new(check()?),
        };
        let next_projected = state.successor_projected(
            ctx.level_zero_is_root,
            &params,
            &checked_level,
            ctx.rounds_projected_sources(),
        )?;
        candidates_with_source.push(PlannedFoldCandidate {
            chunk_shape,
            params,
            checked_level,
            fold_cost,
            next_witness_len,
            opening_reduction_bytes,
            next_source_moment,
            next_projected,
            projected_level_bytes: std::cell::OnceCell::new(),
        });
    }
    Ok(candidates_with_source)
}
