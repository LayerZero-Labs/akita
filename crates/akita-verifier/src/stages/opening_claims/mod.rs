//! Opening-claim prefix replay, one module per scheduled opening method, and
//! the shared evaluation-batch draw that finalizes the fold prefix.

use crate::claims::ClaimReplay;
use akita_error::AkitaError;
use akita_params::OpeningClaimsLayout;
use akita_transcript::ChallengeCodec;
use akita_types::{OpeningFamily, PreparedOpeningPoint};
use jolt_field::{CanonicalEncoding, Field};

mod coefficient_packing;
mod extension_claim;
mod single_field;

pub(crate) use coefficient_packing::{
    verify_coefficient_packing_root_prefix, verify_coefficient_packing_suffix_prefix,
};
pub(crate) use extension_claim::{
    verify_extension_claim_suffix_prefix, verify_extension_claim_terminal_suffix,
};
pub(crate) use single_field::prepare_single_field_suffix_groups;

/// Common prepared fold prefix consumed by root and suffix finishing logic.
pub(crate) struct FoldPrefix<F: Field, E: Field, V = E> {
    pub(crate) prepared_points: Vec<PreparedFoldOpeningPoint<F, E>>,
    pub(crate) row_coefficients: Vec<E>,
    pub(crate) kappa: Vec<E>,
    pub(crate) trace_eval_target: V,
    pub(crate) trace_claim_coefficients: Vec<E>,
    pub(crate) scalar_openings: Vec<V>,
}

pub(crate) type PreparedFoldOpeningPoint<F, E> = OpeningFamily<
    PreparedOpeningPoint<F, E>,
    akita_types::PreparedSubringCoefficientPackingPoint<E>,
>;

/// Fold material fixed before the shared opening payload is absorbed.
pub(crate) struct FoldClaimMaterial<F: Field, E: Field, V = E> {
    pub(crate) prepared_points: Vec<PreparedFoldOpeningPoint<F, E>>,
    pub(crate) openings: Vec<V>,
    pub(crate) reduction_final_claims: Option<Vec<E>>,
    pub(crate) reduction_factors: Option<Vec<E>>,
}

#[allow(clippy::type_complexity)]
pub(crate) fn finalize_claims<F, E, G: ClaimReplay<F, E>>(
    method: akita_params::OpeningMethod,
    payload: &akita_params::CommitmentPayloadGeometry,
    opening_shape: &OpeningClaimsLayout,
    material: FoldClaimMaterial<F, E, G::Claim>,
    grinding: &mut G,
    level: u32,
) -> Result<(FoldPrefix<F, E, G::Claim>, akita_types::RingVec<F>), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: akita_types::FpExtEncoding<F> + ChallengeCodec,
{
    if material.openings.len() != opening_shape.num_total_polynomials()
        || material.prepared_points.len() != opening_shape.num_groups()
    {
        return Err(AkitaError::InvalidProof);
    }
    let receive_payload = |grinding: &mut G| {
        grinding
            .receive_public_field_group(
                akita_types::FoldSite::OpeningPayload {
                    level,
                    ring_dimension: payload.transcript_ring_dimension(),
                }
                .id()?,
                payload.transmitted_coefficients(),
            )
            .map(akita_types::RingVec::from_coeffs)
    };
    let early_payload = if method.requires_collapse(E::DEGREE) {
        None
    } else {
        Some(receive_payload(grinding)?)
    };
    let row_coefficients = akita_types::row_coefficients::<F, E, _>(
        opening_shape,
        akita_params::GrindingSite::EvaluationBatch { level },
        grinding,
    )?;
    let trace_claim_coefficients = material.reduction_factors.as_ref().map_or_else(
        || Ok(row_coefficients.clone()),
        |factors| opening_shape.scale_row_coefficients_by_group(&row_coefficients, factors),
    )?;
    let trace_eval_target = if let Some(final_claims) = &material.reduction_final_claims {
        if final_claims.len() != row_coefficients.len() || material.reduction_factors.is_none() {
            return Err(AkitaError::InvalidProof);
        }
        G::clear_path(
            final_claims
                .iter()
                .zip(&row_coefficients)
                .fold(E::zero(), |acc, (&claim, &coefficient)| {
                    acc + coefficient * claim
                }),
        )?
    } else {
        if material.reduction_factors.is_some() {
            return Err(AkitaError::InvalidProof);
        }
        opening_shape.batched_claim(
            &trace_claim_coefficients,
            &material.openings,
            G::constant(E::zero()),
            |acc, opening, coefficient| G::add(acc, &G::scale(opening, coefficient)),
        )?
    };
    let (kappa, trace_eval_target, opening_payload) = match early_payload {
        Some(rows) => (Vec::new(), trace_eval_target, rows),
        None => {
            let &[target] = G::clear_values(std::slice::from_ref(&trace_eval_target))? else {
                return Err(AkitaError::InvalidProof);
            };
            let (kappa, collapsed) =
                akita_types::collapse_claim::<F, E, _>(grinding, level, method, target, None)?;
            (kappa, G::clear_path(collapsed)?, receive_payload(grinding)?)
        }
    };
    Ok((
        FoldPrefix {
            kappa,
            prepared_points: material.prepared_points,
            row_coefficients,
            trace_eval_target,
            trace_claim_coefficients,
            scalar_openings: material.openings,
        },
        opening_payload,
    ))
}
