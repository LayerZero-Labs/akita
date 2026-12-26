//! Replay of the explicitly selected binary root inside the ordinary grouped proof.

use super::{FoldVerifyOutput, SetupPrefixOpening};
use crate::stages::stage1::Stage1Verifier;
use akita_challenges::VerifierFoldDraw;
use akita_error::AkitaError;
use akita_params::{
    DigitRangePlan, FoldSchedule, GrindingSite, OpeningClaimsLayout, SetupContributionMode,
    SetupPrefixSlotId, SumcheckProtocol,
};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::binary::{
    audit_binary_root_direct_setup_row, binary_projection_values, binary_root_batch_challenges,
    binary_root_challenges, binary_root_direct_setup_value, binary_root_p64_batch_challenges,
    binary_root_statement, BinaryProjectionRows, BinaryRootPublic, BinaryTypedPrefix,
    BINARY_ROOT_LOG_DIGIT_BOUND,
};
use akita_types::opening_claims::GroupClaimKind;
use akita_types::{
    AkitaVerifierSetup, CommittedGroup, DigitRangeEqualityPoint, FoldResponseReplay, FpExtEncoding,
    GrindingReplay, NormCheckTerms, OpeningClaims, RelationSumcheckWeights, RingVec,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};

/// What the typed setup transition holds besides the row: the first
/// successor's prefix slot and the typed layout prepared in it.
struct TypedSetup {
    slot: SetupPrefixSlotId,
    layout: BinaryTypedPrefix,
    prefix_len: usize,
    identity: Vec<u8>,
}

/// Replay the binary root that opens the first group of `claims` under
/// `schedule`.
///
/// The row's first successor selects the root's setup transition, and
/// nothing else does. With a setup prefix the transition is typed: the
/// prover sends the setup contribution of the A, B and D rows as the claim of
/// a Stage 3 sumcheck over the prepared typed prefix, and the successor opens
/// that prefix. Without one the transition is direct: the row must pass
/// [`audit_binary_root_direct_setup_row`] for these claims, the proof holds
/// no Stage 3 message, and this verifier computes the contribution itself
/// with [`binary_root_direct_setup_value`] at the Stage 2 point, from the
/// setup seed, the manifest, the root's witness plan and challenges it has
/// already drawn. Every message through the Stage 2 witness evaluation is the
/// same in both transitions, and so is the final check, which reads the
/// contribution from the one source or the other.
pub(super) fn verify_root<F, E>(
    setup: &AkitaVerifierSetup<F>,
    grinding: &mut akita_types::VerifierGrinding<'_, '_>,
    claims: &OpeningClaims<'_, E, &CommittedGroup<F>>,
    opening_batch: &OpeningClaimsLayout,
    schedule: &FoldSchedule,
) -> Result<FoldVerifyOutput<F, E>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring,
    E: FpExtEncoding<F>
        + ExtField<F>
        + Ring
        + AkitaSerialize
        + MulBaseUnreduced<F>
        + ChallengeCodec,
{
    let _span = tracing::info_span!("binary_root_verify").entered();
    let root_params = &schedule.root_fold().params;
    if !(1..=2).contains(&claims.num_groups()) {
        return Err(AkitaError::InvalidSetup(
            "binary root requires its admitted proof prime and at most one ordinary group".into(),
        ));
    }
    let group = claims.groups().first().ok_or(AkitaError::InvalidProof)?;
    let GroupClaimKind::Binary {
        manifest,
        claim,
        prime,
    } = group.kind()
    else {
        return Err(AkitaError::InvalidProof);
    };
    manifest
        .field_profile()
        .admit_root(akita_params::field_modulus::<F>()?, E::DEGREE)?;
    let ordinary = claims.groups().get(1);
    let ordinary_profile = match ordinary {
        Some(group)
            if matches!(group.kind(), GroupClaimKind::Ordinary) && group.num_evaluations() == 1 =>
        {
            Some(root_params.group_params(opening_batch, 1)?.profile)
        }
        Some(_) => return Err(AkitaError::InvalidProof),
        None => None,
    };
    // This replay evaluates the rows of the ordinary group over the field
    // only: it has no integer quotient term and no scan of a small-prime
    // matrix. A group that commits modulo a small prime is refused before
    // anything is absorbed or drawn.
    if ordinary_profile.is_some_and(|profile| profile.small_modulus_matrix_key().is_some()) {
        return Err(AkitaError::InvalidSetup(
            "a binary root does not admit a small-modulus group".into(),
        ));
    }
    let next = schedule.recursive_folds.first().ok_or_else(|| {
        AkitaError::InvalidSetup("binary root requires an ordinary successor fold".into())
    })?;
    let typed_setup = match next.predecessor_setup_contribution_mode() {
        SetupContributionMode::Recursive => {
            let slot = next
                .params
                .setup_prefix()
                .and_then(|p| p.slot_id())
                .ok_or(AkitaError::InvalidProof)?;
            let layout = BinaryTypedPrefix::new(manifest, prime.planes().len(), next.params.d_a())?;
            let prefix_len = slot.n_prefix()?;
            let identity = layout.identity(manifest, &slot)?;
            if setup.prefix_context(&slot) != Some(identity.as_slice()) {
                return Err(AkitaError::InvalidInput(
                    "binary statement differs from its prepared typed prefix".into(),
                ));
            }
            Some(TypedSetup {
                slot,
                layout,
                prefix_len,
                identity,
            })
        }
        SetupContributionMode::Direct => {
            // The claims' plan function audits such a row before the
            // instance descriptor is bound. This entry audits it again with
            // the same function, so that no path to the direct transition
            // depends on the caller's plan.
            audit_binary_root_direct_setup_row(
                schedule,
                manifest,
                prime.planes().len(),
                ordinary_profile,
            )?;
            None
        }
    };
    // The trusted catalog validates this transition against its producer.
    // Native roots have their own coefficient geometry; recomputing an
    // ordinary root layout here would disagree with the selected prover row.
    let logical_len = next.input_witness_len;
    let ordinary_statement = ordinary
        .zip(ordinary_profile)
        .map(|(ordinary, profile)| {
            let compression = profile.outer_compression_plan()?;
            let dimension = compression
                .maps()
                .last()
                .ok_or(AkitaError::InvalidProof)?
                .ring_dimension();
            Ok::<_, AkitaError>((
                dimension,
                ordinary.commitment().rows().coeffs(),
                ordinary.point(),
                ordinary.evaluations(),
            ))
        })
        .transpose()?;
    binary_root_statement::<F, E, _>(
        grinding.state_mut(),
        manifest,
        claim,
        prime,
        group.commitment().rows().coeffs(),
        ordinary_statement,
    )?;
    let terminal = crate::binary_field_switch::verify_field_switch(
        manifest.descriptor(),
        claim,
        grinding.state_mut(),
    )?;
    let span = tracing::info_span!("binary_root_public_new").entered();
    let public = BinaryRootPublic::new(
        manifest,
        &terminal,
        prime,
        &setup.expanded().descriptor,
        logical_len,
        next.params.d_a(),
        ordinary_profile,
    )?;
    drop(span);
    let domain_len = public.plan().repacking().domain_len();
    if !domain_len.is_power_of_two() {
        return Err(AkitaError::InvalidProof);
    }
    let num_vars = domain_len.trailing_zeros() as usize;

    let payload_len = akita_error::checked::product([
        manifest.d_label(prime.planes().len())?.rank as usize,
        manifest.b_ring_dimension(),
    ])
    .ok_or(AkitaError::InvalidProof)?;
    let d_payload = akita_transcript::receive_field_group::<F>(
        grinding.state_mut(),
        akita_types::FoldSite::OpeningPayload {
            level: 0,
            ring_dimension: manifest.b_ring_dimension(),
        }
        .id()?,
        payload_len,
    )?;
    grinding.read_fold_response(GrindingSite::FoldResponse { level: 0 })?;
    let columns = manifest.descriptor().index_map().columns();
    let owners = manifest.descriptor().polynomials().len();
    let challenges = {
        let mut draw = VerifierFoldDraw::new(grinding.state_mut(), 0, 0);
        binary_root_challenges(&mut draw, columns, owners)?
    };
    grinding.record_fold_challenges(
        0,
        0,
        akita_error::checked::product([columns, owners]).ok_or(AkitaError::InvalidProof)?,
    )?;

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
    let bounds = public.plan().projection_bounds();
    let projections = if bounds.quotient().is_none() {
        Some(BinaryProjectionRows::draw(grinding.state_mut(), bounds)?)
    } else {
        None
    };
    let projected_values = if projections.is_some() {
        binary_projection_values(grinding.state_mut(), bounds, &[0; 7])?.to_vec()
    } else {
        Vec::new()
    };
    let alpha = grinding.grinded_ext_challenge::<E>(GrindingSite::RingSwitchAlpha { level: 0 })?;
    let tau0 =
        grinding.grinded_ext_challenges::<E>(GrindingSite::Tau0Point { level: 0 }, num_vars)?;
    let batches = {
        let _span = tracing::info_span!("binary_root_tau1_draw").entered();
        if bounds.quotient().is_some() {
            binary_root_p64_batch_challenges::<F, E, _>(grinding, public.batch_count())?
        } else {
            binary_root_batch_challenges::<E, _>(grinding, public.batch_count())?
        }
    };
    let lift = |values: &[F]| values.iter().copied().map(E::lift_base).collect::<Vec<_>>();
    let ordinary_payload = ordinary.map(|group| lift(group.commitment().rows().coeffs()));
    let ordinary_claim = ordinary
        .zip(ordinary_payload.as_deref())
        .map(|(group, payload)| {
            Ok::<_, AkitaError>((
                group.point(),
                *group
                    .evaluations()
                    .first()
                    .ok_or(AkitaError::InvalidProof)?,
                payload,
            ))
        })
        .transpose()?;
    let rho = match &projections {
        Some(projections) => projections.batch(
            &batches
                .get(..7)
                .ok_or(AkitaError::InvalidProof)?
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?,
        )?,
        None => Vec::new(),
    };
    let span = tracing::info_span!("binary_root_relation_compile").entered();
    let (relation, negative_bits) = public.relation(
        &challenges,
        alpha,
        &batches,
        &rho,
        &projected_values,
        &lift(group.commitment().rows().coeffs()),
        &lift(&d_payload),
        ordinary_claim,
        None,
    )?;
    let authentication = public.authentication_batches(&batches)?.map(<[E]>::to_vec);
    let (rho, _) = public.coefficient_inputs(&batches, &rho, &projected_values)?;
    drop(batches);
    drop(span);

    let span = tracing::info_span!("binary_root_stage1_stage2_replay").entered();
    let equality_point =
        DigitRangeEqualityPoint::from_column_then_ring_challenges(&tau0, num_vars, 0)?;
    let stage1 = Stage1Verifier::new(
        equality_point,
        DigitRangePlan::new(1 << BINARY_ROOT_LOG_DIGIT_BOUND)?,
    )
    .verify::<F, _>(grinding, None, 0)?;
    let norm_check = NormCheckTerms::RangeImage {
        point: &stage1.point,
        range_image_evaluation: stage1.range_image_evaluation,
        batching: grinding.grinded_ext_challenge::<E>(GrindingSite::Stage2Batch { level: 0 })?,
    };
    let mut channel = akita_types::GrindingSumcheckVerifier::<F, E, _>::new(
        grinding,
        SumcheckProtocol::Stage2,
        0,
        0,
    );
    let replay = akita_sumcheck::verify_sumcheck_rounds::<F, E, _>(
        &mut channel,
        0,
        relation.claim() + norm_check.claim(),
        akita_sumcheck::SumcheckShape::new(num_vars, 3)?,
    )?;
    let witness_eval = akita_types::stage2_w_eval::<F, E, _>(grinding, 0, E::zero())?;
    drop(span);
    let negative_bit_weight = akita_types::native_root_relation::NativeRootWeights::new(
        domain_len,
        negative_bits,
        E::zero(),
    )?
    .evaluate(&replay.challenges)?;
    // The setup contribution of the A, B and D rows at the Stage 2 point,
    // and the prefix opening the successor owes for it. The typed transition
    // reads the contribution from the proof and reduces it to that opening.
    // The direct transition reads nothing from the proof and absorbs
    // nothing: the seed's digest and the schedule are in the instance
    // descriptor, the manifest and the prime manifest are in the root
    // statement, and the remaining arguments are challenges.
    let mut replay_setup = || -> Result<(E, Option<SetupPrefixOpening<E>>), AkitaError> {
        let batches = [authentication[0].as_slice(), authentication[1].as_slice()];
        let Some(typed) = &typed_setup else {
            let _span = tracing::info_span!("binary_root_direct_setup").entered();
            let value = binary_root_direct_setup_value::<F, E>(
                &setup.expanded().descriptor.setup_seed.seed,
                manifest,
                public.plan(),
                &rho,
                &replay.challenges,
                alpha,
                batches,
            )?;
            return Ok((value, None));
        };
        if setup.prefix_slots().get(&typed.slot).is_none() {
            return Err(AkitaError::InvalidProof);
        }
        let _span = tracing::info_span!("binary_root_typed_stage3").entered();
        let product = akita_types::binary::BinaryAProduct::new(
            public.plan(),
            &rho,
            &replay.challenges,
            typed.prefix_len,
        )?;
        let stage3 = crate::stages::stage3::verify_stage3_session::<F, E>(
            typed.prefix_len.trailing_zeros() as usize,
            &typed.identity,
            grinding,
            0,
            |point| {
                Ok(product.evaluate(point)?
                    + typed
                        .layout
                        .digit_weight(point, &replay.challenges, alpha, batches)?)
            },
        )?;
        Ok((
            stage3.claim,
            Some((stage3.challenges, stage3.setup_prefix_eval)),
        ))
    };
    let evaluate_relation = || {
        let _span = tracing::info_span!("binary_root_relation_evaluate").entered();
        relation.evaluate(&replay.challenges)
    };
    // The relation evaluation reads only the Stage 2 point, so a pool task
    // evaluates it while this thread replays Stage 3 on the transcript or
    // computes the direct setup value. Errors keep their order: an error of
    // the setup contribution is returned first.
    #[cfg(feature = "parallel")]
    let (setup_replay, relation_evaluation) = if rayon::current_num_threads() > 1 {
        let mut relation_evaluation = None;
        let setup_replay = rayon::in_place_scope(|scope| {
            scope.spawn(|_| relation_evaluation = Some(evaluate_relation()));
            replay_setup()
        });
        (
            setup_replay,
            relation_evaluation.unwrap_or_else(|| {
                Err(AkitaError::Internal(
                    "binary root relation evaluation did not run".into(),
                ))
            }),
        )
    } else {
        (replay_setup(), evaluate_relation())
    };
    #[cfg(not(feature = "parallel"))]
    let (setup_replay, relation_evaluation) = (replay_setup(), evaluate_relation());
    let (setup_contribution, setup_prefix_opening) = setup_replay?;
    let relation_evaluation = relation_evaluation?;
    let weights = RelationSumcheckWeights {
        public: E::zero(),
        linear: relation_evaluation + setup_contribution,
        quadratic: negative_bit_weight,
    } + norm_check.weights_at(&replay.challenges)?;
    let expected = weights.output_claim(witness_eval);
    drop(relation);
    if replay.output_claim != expected {
        return Err(AkitaError::InvalidProof);
    }
    Ok(FoldVerifyOutput {
        challenges: replay.challenges,
        setup_prefix_opening,
        next_witness: super::NextWitness::OuterPayload(next_witness),
        opening: witness_eval,
        #[cfg(feature = "projected-l2")]
        successor_inner_image_shift: None,
    })
}
