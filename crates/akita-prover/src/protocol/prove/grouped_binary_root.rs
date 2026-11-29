//! The grouped P128 root: several binary slots, each with one word claim, in
//! one opening (`akita_types::binary_source::grouped_root`).
//!
//! Order: the grouped statement; every slot's field switch; every slot's D;
//! one response nonce and column work gate, then every slot's column tape in
//! one squeeze run; one outgoing commitment; every slot's projections; one
//! independent batch; Stage 1, Stage 2, Stage 3 on the envelope prefix.

use super::*;
use akita_challenges::{PreviewFoldDraw, ProverFoldDraw};
use akita_params::{
    DigitRangePlan, FlatBooleanDomain, GrindingSite, NextWitnessBindingPolicy,
    SetupContributionMode,
};
use akita_types::binary_source::{
    binary_projection_values, binary_root_batch_challenges, binary_root_challenges,
    grouped_envelope_prefix, grouped_root_statement, BinaryAOperand, BinaryCommittedGroupManifest,
    BinaryFieldSwitchSourceRequest, BinaryKernelCarriers, BinaryProjectionRequest,
    BinaryProjectionRows, BinaryProjectionWitness, BinaryWordClaim, GroupedRootLayout,
    GroupedRootPublic, GroupedSlotRelation, GroupedSlotWitnessRequest,
};
use akita_types::opening_claims::GroupClaimKind;
use akita_types::GrindingReplay;
use jolt_field::AdditiveGroup;

/// The slots of a grouped statement: every group binary, word-only.
pub(crate) fn grouped_slots<'c, E: Clone, C>(
    claims: &'c akita_types::OpeningClaims<'_, E, C>,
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
            _ => Err(AkitaError::InvalidInput(
                "a grouped root opens word-only binary groups".into(),
            )),
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub(super) fn prove_root<Cfg, B>(
    expanded: &akita_types::AkitaSetupDescriptor,
    prefix_slots: &SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    backend: &B,
    claims: &akita_types::OpeningClaims<'_, Cfg::ExtField, akita_types::Commitment<Cfg::Field>>,
    handles: &[B::CommitmentHandle],
    schedule: &FoldSchedule,
    proof_session: &B::ProofSessionHandle,
    grinding: &mut akita_types::ProverGrinding<'_>,
    basis: BasisMode,
) -> Result<
    ProveLevelOutput<Cfg::Field, Cfg::ExtField, B::CommitmentMaterialHandle, B::WitnessHandle>,
    AkitaError,
>
where
    Cfg: CommitmentConfig,
    Cfg::Field: CanonicalEncoding + AkitaSerialize + Unreduced + PseudoMersenne + Ring + 'static,
    <Cfg::Field as Unreduced>::Wide: From<Cfg::Field> + AdditiveGroup,
    Cfg::ExtField: FpExtEncoding<Cfg::Field>
        + ExtField<Cfg::Field>
        + Unreduced
        + Fold
        + Ring
        + MulBaseUnreduced<Cfg::Field>
        + AkitaSerialize
        + 'static,
    B: ProverBackend<Cfg::Field, Cfg::ExtField> + 'static,
{
    let slots = grouped_slots(claims)?;
    if handles.len() != slots.len() || basis != BasisMode::Lagrange {
        return Err(AkitaError::InvalidInput(
            "unsupported grouped root geometry".into(),
        ));
    }
    let _level_span = tracing::info_span!("grouped_root_level").entered();
    let manifests = slots
        .iter()
        .map(|(manifest, _)| *manifest)
        .collect::<Vec<_>>();
    for manifest in &manifests {
        manifest.field_profile().admit_root(
            akita_params::field_modulus::<Cfg::Field>()?,
            Cfg::ExtField::DEGREE,
        )?;
    }
    let next = schedule
        .recursive_folds
        .first()
        .ok_or(AkitaError::InvalidProof)?;
    if next.predecessor_setup_contribution_mode() != SetupContributionMode::Recursive {
        return Err(AkitaError::InvalidInput(
            "grouped root requires a typed setup-prefix successor".into(),
        ));
    }
    let destination = next.params.d_a();
    let layout = GroupedRootLayout::new(&manifests, destination)?;
    let logical_len = schedule.root.output_witness_len;
    // Order 0.
    let statement = slots
        .iter()
        .zip(claims.groups())
        .map(|((manifest, claim), group)| (*manifest, *claim, group.commitment().rows().coeffs()))
        .collect::<Vec<_>>();
    grouped_root_statement::<Cfg::Field, Cfg::ExtField, _>(grinding.state_mut(), &statement)?;
    let context = backend.proof_context(proof_session, 0)?;
    // Order 2: every slot's field switch.
    let span = tracing::info_span!("grouped_root_field_switches").entered();
    let mut terminals = Vec::with_capacity(slots.len());
    for (index, ((manifest, claim), handle)) in slots.iter().zip(handles).enumerate() {
        let (_, source) = backend.prepare_root_group(
            proof_session,
            &context.for_group(index),
            handle,
            &BinaryFieldSwitchSourceRequest {
                manifest: (*manifest).clone(),
                polynomial: *claim.polynomial(),
            },
        )?;
        let terminal = if let Some(kernel) = source.downcast_ref::<BinaryKernelCarriers>() {
            crate::binary_field_switch::prove_field_switch_kernel(
                manifest.descriptor(),
                claim,
                kernel,
                grinding.state_mut(),
            )?
        } else {
            let carriers = source.downcast_ref::<Vec<u128>>().ok_or_else(|| {
                AkitaError::Internal("backend field-switch source type mismatch".into())
            })?;
            crate::binary_field_switch::prove_field_switch(
                manifest.descriptor(),
                claim,
                carriers,
                grinding.state_mut(),
            )?
        };
        terminals.push(terminal);
    }
    drop(span);
    let public =
        GroupedRootPublic::new(&manifests, &terminals, expanded, logical_len, destination)?;
    // Order 3: every slot's D, all before any column challenge.
    let span = tracing::info_span!("grouped_root_d_commitments").entered();
    let mut preparations = Vec::with_capacity(slots.len());
    let mut d_payloads = Vec::with_capacity(slots.len());
    for (index, ((manifest, terminal), handle)) in
        manifests.iter().zip(&terminals).zip(handles).enumerate()
    {
        let (d_payload, preparation) = backend.prepare_root_group(
            proof_session,
            &context.for_group(index),
            handle,
            &GroupedSlotWitnessRequest {
                manifest: (*manifest).clone(),
                claim: terminal.clone(),
                plan: public.slots()[index].plan().clone(),
            },
        )?;
        if d_payload.len()
            != akita_error::checked::product([
                manifest.d_label(true, 0)?.rank as usize,
                manifest.b_ring_dimension(),
            ])
            .ok_or(AkitaError::InvalidProof)?
        {
            return Err(AkitaError::InvalidProof);
        }
        akita_transcript::send_field_group(
            grinding.state_mut(),
            akita_types::FoldSite::OpeningPayload {
                level: 0,
                ring_dimension: 64,
            }
            .id()?,
            &d_payload,
        )?;
        preparations.push(preparation);
        d_payloads.push(d_payload);
    }
    drop(span);
    // Order 4: one nonce and gate, then every slot's tape.
    let shapes = manifests
        .iter()
        .map(|manifest| {
            let descriptor = manifest.descriptor();
            (
                descriptor.index_map().columns(),
                descriptor.polynomials().len(),
            )
        })
        .collect::<Vec<_>>();
    let site = GrindingSite::FoldResponse { level: 0 };
    let span = tracing::info_span!("grouped_root_response_build").entered();
    let preparation_refs = preparations
        .iter()
        .map(|preparation| preparation.as_ref() as &(dyn std::any::Any + Send + Sync))
        .collect::<Vec<_>>();
    let mut accepted = None;
    for nonce in 0..akita_params::FOLD_RESPONSE_ATTEMPTS {
        let mut preview = grinding.preview_fold_response(site, nonce)?;
        let work = preview.take_work()?;
        let mut challenges = Vec::with_capacity(shapes.len());
        let mut exhausted = false;
        for &(columns, owners) in &shapes {
            match binary_root_challenges(&mut PreviewFoldDraw::new(&mut preview), columns, owners)?
            {
                Some(drawn) => challenges.push(drawn),
                None => {
                    exhausted = true;
                    break;
                }
            }
        }
        if exhausted {
            continue;
        }
        if let Some(witness) = backend.build_grouped_root(
            proof_session,
            &context,
            &preparation_refs,
            &challenges,
            logical_len,
            destination,
        )? {
            accepted = Some((work, challenges, witness));
            break;
        }
    }
    let (work, preview_challenges, witness) = accepted
        .ok_or_else(|| AkitaError::InvalidInput("grouped response rejection exhausted".into()))?;
    drop(span);
    grinding.commit_fold_response(site, work)?;
    let mut challenges = Vec::with_capacity(shapes.len());
    for (index, &(columns, owners)) in shapes.iter().enumerate() {
        let group = u32::try_from(index).map_err(|_| AkitaError::InvalidProof)?;
        challenges.push(
            binary_root_challenges(
                &mut ProverFoldDraw::new(grinding.state_mut(), 0, group),
                columns,
                owners,
            )?
            .ok_or_else(|| {
                AkitaError::Internal("grouped column tape exhausted on replay".into())
            })?,
        );
        grinding.record_fold_challenges(
            0,
            group,
            akita_error::checked::product([columns, owners]).ok_or(AkitaError::InvalidProof)?,
        )?;
    }
    if challenges != preview_challenges {
        return Err(AkitaError::Internal(
            "grouped response preview disagrees with replay".into(),
        ));
    }
    // Order 5.
    let span = tracing::info_span!("grouped_root_outgoing_commit").entered();
    let committed = fold::commit_next_witness::<Cfg::Field, Cfg::ExtField, B>(
        backend,
        grinding,
        0,
        fold::FoldSuccessorParams::Recursive(next),
        logical_len,
        NextWitnessBindingPolicy::OuterPayload,
        witness,
    )?;
    drop(span);
    let mut witness = committed.witness_handle;
    // Order 6: every slot's projections.
    let span = tracing::info_span!("grouped_root_projections").entered();
    let mut residuals = Vec::with_capacity(slots.len());
    let mut projected = Vec::with_capacity(slots.len());
    for (index, (slot, handle)) in public.slots().iter().zip(handles).enumerate() {
        let bounds = slot.plan().projection_bounds();
        if bounds.quotient().is_some() {
            return Err(AkitaError::InvalidProof);
        }
        let rows = BinaryProjectionRows::draw(grinding.state_mut(), bounds)?;
        let (_, residual) = backend.prepare_root_group(
            proof_session,
            &context.for_group(index),
            handle,
            &BinaryProjectionRequest {
                challenges: challenges[index].clone(),
            },
        )?;
        let residual = residual
            .downcast::<BinaryProjectionWitness>()
            .map_err(|_| {
                AkitaError::Internal("backend projection residual type mismatch".into())
            })?;
        let values = binary_projection_values(
            grinding.state_mut(),
            bounds,
            &rows.project(&residual.residuals, bounds)?,
        )?
        .to_vec();
        projected.push(values);
        residuals.push((rows, residual));
    }
    drop(span);
    // Order 7.
    let alpha = grinding
        .grinded_ext_challenge::<Cfg::ExtField>(GrindingSite::RingSwitchAlpha { level: 0 })?;
    let domain_len = public.domain_len()?;
    let domain = FlatBooleanDomain::new(logical_len, domain_len.trailing_zeros() as usize)?;
    if domain.domain_len() != domain_len {
        return Err(AkitaError::InvalidProof);
    }
    let tau0 = grinding.grinded_ext_challenges::<Cfg::ExtField>(
        GrindingSite::Tau0Point { level: 0 },
        domain.num_vars(),
    )?;
    let batches = binary_root_batch_challenges::<Cfg::ExtField, _>(grinding, public.batch_count())?;
    let mut rho = Vec::with_capacity(slots.len());
    for (index, (rows, _)) in residuals.iter().enumerate() {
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
    let lift = |values: &[Cfg::Field]| {
        values
            .iter()
            .copied()
            .map(Cfg::ExtField::lift_base)
            .collect::<Vec<_>>()
    };
    let commitments = claims
        .groups()
        .iter()
        .map(|group| lift(group.commitment().rows().coeffs()))
        .collect::<Vec<_>>();
    let d_lifted = d_payloads
        .iter()
        .map(|payload| lift(payload))
        .collect::<Vec<_>>();
    let span = tracing::info_span!("grouped_root_relation_compile").entered();
    let public = residuals
        .iter()
        .enumerate()
        .fold(public, |public, (index, (_, residual))| {
            public.with_slot_digit_setup(index, residual.digit_setup.clone())
        });
    let inputs = (0..slots.len())
        .map(|index| {
            let (_, residual) = &residuals[index];
            GroupedSlotRelation {
                challenges: &challenges[index],
                rho: &rho[index],
                projected_values: &projected[index],
                commitment: &commitments[index],
                d_payload: &d_lifted[index],
                matrix: Some(match &residual.prepared_a {
                    Some(prepared) => BinaryAOperand::prepared::<Cfg::Field>(prepared),
                    None => BinaryAOperand::new::<Cfg::Field>(&residual.matrix),
                }),
            }
        })
        .collect::<Vec<_>>();
    let (relation, negative_binary_weights) =
        public.relation::<Cfg::Field, Cfg::ExtField>(inputs, alpha, &batches)?;
    drop(residuals);
    drop(span);
    let relation_claim = relation.claim();
    // Order 8: Stage 1 over the common witness.
    let span = tracing::info_span!("grouped_root_stage1").entered();
    let range = DigitRangePlan::new(8)?;
    let session = backend.begin_root_digit_range(&witness, domain, &tau0, range)?;
    let stage1 = fold::sumcheck::prove_stage1_session::<Cfg::Field, Cfg::ExtField, B>(
        backend, session, range, domain, tau0, None, grinding, 0,
    )?;
    drop(span);
    // Order 9.
    let gamma =
        grinding.grinded_ext_challenge::<Cfg::ExtField>(GrindingSite::Stage2Batch { level: 0 })?;
    let span = tracing::info_span!("grouped_root_stage2").entered();
    if relation.table_len() != domain.domain_len() {
        return Err(AkitaError::InvalidProof);
    }
    let session = backend.begin_root_relation(
        &witness,
        relation,
        negative_binary_weights,
        relation_claim,
        &stage1.point,
        stage1.range_image_evaluation,
        gamma,
    )?;
    let stage2 = fold::sumcheck::prove_stage2_session::<Cfg::Field, Cfg::ExtField, B>(
        backend,
        session,
        grinding,
        0,
        domain.num_vars(),
        relation_claim + gamma * stage1.range_image_evaluation,
    )?;
    akita_types::stage2_w_eval::<Cfg::Field, Cfg::ExtField, _>(
        grinding,
        0,
        stage2.witness_evaluation,
    )?;
    drop(span);
    // Order 10: Stage 3 on the envelope prefix.
    let span = tracing::info_span!("grouped_root_stage3").entered();
    let prefix = next
        .params
        .setup_prefix()
        .and_then(|p| p.slot_id())
        .ok_or_else(|| AkitaError::InvalidInput("grouped root has no typed prefix slot".into()))?;
    let prepared_prefix = prefix_slots.get(&prefix).ok_or_else(|| {
        AkitaError::InvalidInput("grouped root typed prefix was not prepared".into())
    })?;
    let envelope = grouped_envelope_prefix(&manifests, destination)?;
    let rho_refs = rho.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let weights = public.stage3_blocks(
        &envelope,
        prefix.n_prefix()?,
        &stage2.challenges,
        alpha,
        &batches,
        &rho_refs,
    )?;
    let (claim, session) = backend.begin_typed_stage3(crate::backend::TypedStage3Request {
        session: proof_session,
        level: 0,
        prefix: &prepared_prefix.commitment_handle,
        weights,
    })?;
    akita_types::stage3_public_slot(
        grinding,
        0,
        &envelope.identity(layout.envelope_manifest(), &prefix)?,
    )?;
    akita_types::stage3_claim::<Cfg::Field, Cfg::ExtField, _>(grinding, 0, claim)?;
    let stage3 = fold::sumcheck::prove_stage3_session::<Cfg::Field, Cfg::ExtField, B>(
        backend,
        session,
        claim,
        prefix.n_prefix()?.trailing_zeros() as usize,
        grinding,
        0,
    )?;
    backend.advance_witness_level(&mut witness)?;
    drop(span);
    Ok(ProveLevelOutput {
        next_state: SuffixProverState {
            witness_handle: witness,
            commitment_material: committed.commitment_material_handle,
            public: FoldPublicState {
                level: 1,
                binding: committed.binding,
                sumcheck_challenges: stage2.challenges,
                opening: stage2.witness_evaluation,
                setup_prefix_opening: Some((stage3.setup_prefix_point, stage3.setup_prefix_eval)),
            },
        },
    })
}
