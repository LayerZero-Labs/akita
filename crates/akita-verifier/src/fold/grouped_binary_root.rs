//! Replay of a grouped P128 root (`akita_types::binary_source::grouped_root`):
//! the singleton root's checks for every slot, one common witness, one Stage 3
//! on the envelope prefix. The replay is serial.

use super::FoldVerifyOutput;
use crate::stages::stage1::Stage1Verifier;
use akita_algebra::eq_poly::EqPolynomial;
use akita_challenges::VerifierFoldDraw;
use akita_error::AkitaError;
use akita_params::{
    DigitRangePlan, FoldParams, GrindingSite, OpeningClaimsLayout, SetupContributionMode,
    SumcheckProtocol,
};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::binary_source::{
    binary_projection_values, binary_root_batch_challenges, binary_root_tape,
    decode_binary_root_tape, grouped_envelope_prefix, grouped_root_statement,
    BinaryCommittedGroupManifest, BinaryProjectionRows, BinaryWordClaim, GroupedRootLayout,
    GroupedRootPublic, GroupedSlotRelation,
};
use akita_types::opening_claims::GroupClaimKind;
use akita_types::{
    AkitaVerifierSetup, CommittedGroup, DigitRangeEqualityPoint, FpExtEncoding, GrindingReplay,
    OpeningClaims, RingVec,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};

/// The slots of a grouped statement: every group binary and word-only.
fn grouped_slots<'c, E: Clone, C>(
    claims: &'c OpeningClaims<'_, E, C>,
) -> Result<Vec<(&'c BinaryCommittedGroupManifest, &'c BinaryWordClaim)>, AkitaError> {
    claims
        .groups()
        .iter()
        .map(|group| match group.kind() {
            GroupClaimKind::Binary {
                manifest,
                claim: Some(claim),
                prime,
            } if prime.planes().is_empty() => Ok((manifest.as_ref(), claim)),
            _ => Err(AkitaError::InvalidProof),
        })
        .collect()
}

/// Replay the grouped root, then hand its output and the transcript to
/// `continuation`.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_root_then<F, E, R>(
    setup: &AkitaVerifierSetup<F>,
    grinding: &mut akita_types::VerifierGrinding<'_, '_>,
    claims: &OpeningClaims<'_, E, &CommittedGroup<F>>,
    _opening_batch: &OpeningClaimsLayout,
    next_fold: Option<&FoldParams>,
    setup_policy: &mut crate::SetupPolicy<'_, '_, E>,
    continuation: impl FnOnce(
        &mut akita_types::VerifierGrinding<'_, '_>,
        &mut crate::SetupPolicy<'_, '_, E>,
        FoldVerifyOutput<F, E>,
    ) -> Result<R, AkitaError>,
) -> Result<R, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring,
    E: FpExtEncoding<F>
        + ExtField<F>
        + Ring
        + AkitaSerialize
        + MulBaseUnreduced<F>
        + ChallengeCodec,
{
    let _span = tracing::info_span!("grouped_root_verify").entered();
    let slots = grouped_slots(claims)?;
    let manifests = slots
        .iter()
        .map(|(manifest, _)| *manifest)
        .collect::<Vec<_>>();
    for manifest in &manifests {
        manifest
            .field_profile()
            .admit_root(akita_params::field_modulus::<F>()?, E::DEGREE)?;
    }
    let next = next_fold.ok_or_else(|| {
        AkitaError::InvalidSetup("grouped root requires an ordinary successor fold".into())
    })?;
    if next.predecessor_setup_contribution_mode() != SetupContributionMode::Recursive {
        return Err(AkitaError::InvalidSetup(
            "grouped root requires a typed setup-prefix successor".into(),
        ));
    }
    let destination = next.params.d_a();
    let layout = GroupedRootLayout::new(&manifests, destination)?;
    let typed_prefix = next
        .params
        .setup_prefix()
        .and_then(|p| p.slot_id())
        .ok_or(AkitaError::InvalidProof)?;
    let envelope = grouped_envelope_prefix(&manifests, destination)?;
    let typed_prefix_len = typed_prefix.n_prefix()?;
    envelope.validate_prefix(typed_prefix_len)?;
    let typed_identity = envelope.identity(layout.envelope_manifest(), &typed_prefix)?;
    if setup.prefix_context(&typed_prefix) != Some(typed_identity.as_slice()) {
        return Err(AkitaError::InvalidInput(
            "grouped statement differs from its prepared envelope prefix".into(),
        ));
    }
    let logical_len = next.input_witness_len;
    // Order 0.
    let statement = slots
        .iter()
        .zip(claims.groups())
        .map(|((manifest, claim), group)| (*manifest, *claim, group.commitment().rows().coeffs()))
        .collect::<Vec<_>>();
    grouped_root_statement::<F, E, _>(grinding.state_mut(), &statement)?;
    // Order 2.
    let mut terminals = Vec::with_capacity(slots.len());
    for (manifest, claim) in &slots {
        terminals.push(crate::binary_field_switch::verify_field_switch(
            manifest.descriptor(),
            claim,
            grinding.state_mut(),
        )?);
    }
    let public = GroupedRootPublic::new(
        &manifests,
        &terminals,
        &setup.expanded().descriptor,
        logical_len,
        destination,
    )?;
    let domain_len = public.domain_len()?;
    if !domain_len.is_power_of_two() {
        return Err(AkitaError::InvalidProof);
    }
    let num_vars = domain_len.trailing_zeros() as usize;
    // Order 3.
    let mut d_payloads = Vec::with_capacity(slots.len());
    for manifest in &manifests {
        let payload_len = akita_error::checked::product([
            manifest.d_label(true, 0)?.rank as usize,
            manifest.b_ring_dimension(),
        ])
        .ok_or(AkitaError::InvalidProof)?;
        d_payloads.push(akita_transcript::receive_field_group::<F>(
            grinding.state_mut(),
            akita_types::FoldSite::OpeningPayload {
                level: 0,
                ring_dimension: manifest.b_ring_dimension(),
            }
            .id()?,
            payload_len,
        )?);
    }
    // Order 4: one nonce and gate, then every slot's tape.
    grinding.read_fold_response(GrindingSite::FoldResponse { level: 0 })?;
    let mut challenges = Vec::with_capacity(slots.len());
    for (index, manifest) in manifests.iter().enumerate() {
        let descriptor = manifest.descriptor();
        let (columns, owners) = (
            descriptor.index_map().columns(),
            descriptor.polynomials().len(),
        );
        let group = u32::try_from(index).map_err(|_| AkitaError::InvalidProof)?;
        let tape = {
            let mut draw = VerifierFoldDraw::new(grinding.state_mut(), 0, group);
            binary_root_tape(&mut draw, columns, owners)?.ok_or(AkitaError::InvalidProof)?
        };
        grinding.record_fold_challenges(
            0,
            group,
            akita_error::checked::product([columns, owners]).ok_or(AkitaError::InvalidProof)?,
        )?;
        challenges.push(
            decode_binary_root_tape(&tape, columns, owners)
                .ok()
                .flatten()
                .ok_or(AkitaError::InvalidProof)?,
        );
    }
    // Order 5.
    let successor_payload_len = next
        .params
        .outer_payload_geometry()?
        .transmitted_coefficients();
    let next_witness = akita_transcript::receive_field_group::<F>(
        grinding.state_mut(),
        akita_types::FoldSite::NextWitnessPayload { level: 0 }.id()?,
        successor_payload_len,
    )
    .map(RingVec::from_coeffs)?;
    // Order 6.
    let mut projections = Vec::with_capacity(slots.len());
    let mut projected = Vec::with_capacity(slots.len());
    for slot in public.slots() {
        let bounds = slot.plan().projection_bounds();
        if bounds.quotient().is_some() {
            return Err(AkitaError::InvalidProof);
        }
        projections.push(BinaryProjectionRows::draw(grinding.state_mut(), bounds)?);
        projected.push(binary_projection_values(grinding.state_mut(), bounds, &[0; 7])?.to_vec());
    }
    // Order 7.
    let alpha = grinding.grinded_ext_challenge::<E>(GrindingSite::RingSwitchAlpha { level: 0 })?;
    let tau0 =
        grinding.grinded_ext_challenges::<E>(GrindingSite::Tau0Point { level: 0 }, num_vars)?;
    let batches = binary_root_batch_challenges::<E, _>(grinding, public.batch_count())?;
    let mut rho = Vec::with_capacity(slots.len());
    for (index, rows) in projections.iter().enumerate() {
        rho.push(
            rows.batch(
                &public
                    .slot_batches(index, &batches)?
                    .get(..7)
                    .ok_or(AkitaError::InvalidProof)?
                    .try_into()
                    .map_err(|_| AkitaError::InvalidProof)?,
            )?,
        );
    }
    let lift = |values: &[F]| values.iter().copied().map(E::lift_base).collect::<Vec<_>>();
    let commitments = claims
        .groups()
        .iter()
        .map(|group| lift(group.commitment().rows().coeffs()))
        .collect::<Vec<_>>();
    let d_lifted = d_payloads
        .iter()
        .map(|payload| lift(payload))
        .collect::<Vec<_>>();
    let inputs = (0..slots.len())
        .map(|index| GroupedSlotRelation {
            challenges: &challenges[index],
            rho: &rho[index],
            projected_values: &projected[index],
            commitment: &commitments[index],
            d_payload: &d_lifted[index],
            matrix: None,
        })
        .collect::<Vec<_>>();
    let (relation, negative_bits) = public.relation::<F, E>(inputs, alpha, &batches)?;
    // Orders 8 and 9.
    let equality_point =
        DigitRangeEqualityPoint::from_column_then_ring_challenges(&tau0, num_vars, 0)?;
    let stage1 = Stage1Verifier::new(equality_point, DigitRangePlan::new(8)?)
        .verify::<F>(grinding, None, 0)?;
    let gamma = grinding.grinded_ext_challenge::<E>(GrindingSite::Stage2Batch { level: 0 })?;
    let replay = {
        let mut channel = akita_types::GrindingSumcheckVerifier::<F, E>::new(
            grinding,
            SumcheckProtocol::Stage2,
            0,
            0,
        );
        akita_sumcheck::verify_sumcheck_rounds::<F, E, _>(
            &mut channel,
            0,
            relation.claim() + gamma * stage1.range_image_evaluation,
            akita_sumcheck::SumcheckShape::new(num_vars, 3)?,
        )?
    };
    let witness_eval = akita_types::stage2_w_eval::<F, E, _>(grinding, 0, E::zero())?;
    // Order 10.
    if setup.prefix_slots().get(&typed_prefix).is_none() {
        return Err(AkitaError::InvalidProof);
    }
    let rho_refs = rho.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let stage3 = crate::stages::stage3::verify_stage3_session::<F, E>(
        typed_prefix_len.trailing_zeros() as usize,
        &typed_identity,
        grinding,
        0,
        |stage3_point| {
            public.stage3_weight(
                &envelope,
                stage3_point,
                &replay.challenges,
                alpha,
                &batches,
                &rho_refs,
            )
        },
    )?;
    let relation_evaluation = relation.evaluate(&replay.challenges)?;
    let negative_bit_weight = akita_types::native_root_relation::NativeRootWeights::new(
        domain_len,
        negative_bits,
        E::zero(),
    )?
    .evaluate(&replay.challenges)?;
    let expected = (relation_evaluation + stage3.claim) * witness_eval
        + (negative_bit_weight + gamma * EqPolynomial::mle(&stage1.point, &replay.challenges)?)
            * witness_eval
            * (witness_eval + E::one());
    if replay.output_claim != expected {
        return Err(AkitaError::InvalidProof);
    }
    let output = FoldVerifyOutput {
        challenges: replay.challenges,
        setup_prefix_opening: Some((stage3.challenges.clone(), stage3.setup_prefix_eval)),
        next_witness: super::NextWitness::OuterPayload(next_witness),
        opening: witness_eval,
    };
    continuation(grinding, setup_policy, output)
}
