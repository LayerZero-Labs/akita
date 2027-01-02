//! Terminal fold dispatch: replay the terminal transcript and hand the revealed
//! response to the direct terminal checks.

use super::suffix::SuffixVerifierState;
use super::NextWitness;
use crate::prepared_cache::TerminalNttCache;
use crate::stages::opening_claims::verify_extension_claim_terminal_suffix;
use crate::terminal::direct::{verify_terminal_ring_relations, TerminalClaim, TerminalFields};
use akita_challenges::FoldDraw;
use akita_error::AkitaError;
use akita_params::{OpeningClaimsLayout, OpeningMethod, TerminalFoldParams};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::{
    prepare_opening_point, FpExtEncoding, GroupFoldChallenges,
    PreparedSubringCoefficientPackingPoint, RingVec, SubringCoefficientPackingTables,
};
use akita_types::{FoldResponseReplay, GrindingReplay};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, PseudoMersenne, Ring};

pub(super) fn verify_terminal_suffix<F, E>(
    terminal_ntt: &TerminalNttCache,
    grinding: &mut akita_types::VerifierGrinding<'_, '_>,
    level: u32,
    current_state: &SuffixVerifierState<F, E>,
    scheduled: &TerminalFoldParams,
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + PseudoMersenne,
    E: FpExtEncoding<F>
        + ExtField<F>
        + Ring
        + AkitaSerialize
        + MulBaseUnreduced<F>
        + ChallengeCodec,
{
    if current_state.witness_len != scheduled.input_witness_len
        || current_state.setup_prefix_opening.is_some()
    {
        return Err(AkitaError::InvalidProof);
    }
    let group = scheduled
        .response_shape
        .layout
        .groups
        .first()
        .ok_or(AkitaError::InvalidProof)?;
    let NextWitness::TerminalT {
        sent: t_sent,
        last_block_digest: t_last_block_digest,
    } = &current_state.witness
    else {
        return Err(AkitaError::Internal(
            "terminal scheduled after an outer payload witness".into(),
        ));
    };
    if scheduled.response_shape.layout.groups.len() != 1
        || t_sent.coeff_len() != group.t_field_elems
        || !t_sent.can_decode_vec(scheduled.d_a())
    {
        return Err(AkitaError::InvalidProof);
    }
    // The `t` prefix and its last-block digest were absorbed when they were
    // received as the next witness.
    let recursive_num_vars = scheduled.recursive_opening_num_vars()?;
    if current_state.opening_point.len() > recursive_num_vars {
        return Err(AkitaError::InvalidProof);
    }
    let point = &current_state.opening_point;
    let opening = current_state.opening;
    let method = scheduled.opening_method;
    let reduction = if method.requires_extension_opening_reduction(E::DEGREE) {
        let replay = verify_extension_claim_terminal_suffix::<F, E>(
            point,
            opening,
            &OpeningClaimsLayout::new(point.len(), 1)?,
            current_state.basis,
            scheduled,
            grinding,
            level,
        )?;
        let group = replay
            .groups
            .into_iter()
            .next()
            .ok_or(AkitaError::InvalidProof)?;
        let (claims, factors) = replay.final_relation.ok_or(AkitaError::InvalidProof)?;
        Some((
            group,
            *claims.first().ok_or(AkitaError::InvalidProof)?,
            *factors.first().ok_or(AkitaError::InvalidProof)?,
        ))
    } else {
        None
    };
    akita_transcript::public_extensions::<F, E, _>(
        grinding.state_mut(),
        akita_types::FoldSite::TerminalPoint { level }.id()?,
        reduction
            .as_ref()
            .map_or(point.as_slice(), |(group, _, _)| group.protocol.as_slice()),
    )?;
    akita_transcript::public_extensions::<F, E, _>(
        grinding.state_mut(),
        akita_types::FoldSite::TerminalOpening { level }.id()?,
        std::slice::from_ref(&opening),
    )?;
    let claim = match method {
        OpeningMethod::EvaluationTrace => {
            let (prepared, target, scale) = if let Some((group, target, scale)) = reduction {
                (group.prepared, target, scale)
            } else {
                let prepared = akita_params::dispatch_for_field!(
                    ProtocolDispatchSlot::Role(RingRole::Inner),
                    F,
                    scheduled.d_a(),
                    |D| prepare_opening_point::<F, E, D>(
                        point,
                        current_state.basis,
                        scheduled.blocks.positions_per_block,
                        scheduled.blocks.live_blocks,
                        scheduled.d_a().trailing_zeros() as usize,
                    )
                )?;
                (prepared, opening, E::one())
            };
            TerminalClaim::Trace {
                prepared,
                target,
                scale,
            }
        }
        OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension,
        } => {
            let geometry = akita_params::SubringCoefficientPackingGeometry::try_new(
                E::DEGREE,
                scheduled.d_a(),
                challenge_subring_dimension,
            )?;
            let tables =
                SubringCoefficientPackingTables::new(PreparedSubringCoefficientPackingPoint::new(
                    geometry,
                    current_state.basis,
                    scheduled.blocks.live_ring_elements_per_claim,
                    scheduled.blocks.positions_per_block,
                    point.len(),
                    point,
                )?)?;
            let (kappa, target) = if method.requires_collapse(E::DEGREE) {
                akita_types::collapse_claim::<F, E, _>(grinding, level, method, opening, None)?
            } else {
                (Vec::new(), opening)
            };
            TerminalClaim::Packing {
                tables,
                kappa,
                target,
            }
        }
    };
    let e_fields = akita_transcript::receive_field_group::<F>(
        grinding.state_mut(),
        akita_types::FoldSite::TerminalEFields { level }.id()?,
        group.e_field_elems,
    )
    .map(RingVec::from_coeffs)?;
    // Both segments omit their last block. The predecessor fold bound the `t`
    // digest next to the carried state, and the `e` digest arrives here, before
    // the fold challenges.
    let last_block_digests = crate::terminal::direct::LastBlockDigests {
        t: *t_last_block_digest,
        e: akita_transcript::receive_field_digest(
            grinding.state_mut(),
            akita_types::FoldSite::TerminalEDigest { level }.id()?,
        )?,
    };
    grinding.read_fold_response(akita_params::GrindingSite::FoldResponse { level })?;
    let family = scheduled.fold_challenge_family()?;
    let challenges = {
        let mut draw = akita_challenges::VerifierFoldDraw::new(grinding.state_mut(), level, 0);
        draw.draw_fold_challenges(&family, scheduled.blocks.live_blocks, 1)?
            .ok_or(AkitaError::InvalidProof)?
    };
    grinding.record_fold_challenges(level, 0, scheduled.blocks.live_blocks)?;
    let z_payload = akita_transcript::receive_bounded_bytes(
        grinding.state_mut(),
        akita_types::FoldSite::TerminalZPayload { level }.id()?,
        group.z_payload_bytes,
    )?;
    scheduled.validate_terminal_linf_cap(group.z_linf_cap)?;
    let challenges =
        GroupFoldChallenges::from_sample(family, &scheduled.inner.matrix, E::DEGREE, challenges)?;
    verify_terminal_ring_relations(
        terminal_ntt,
        &challenges,
        &claim,
        scheduled,
        TerminalFields {
            e: &e_fields,
            t: t_sent,
            z_payload: &z_payload,
        },
        &last_block_digests,
    )
}
