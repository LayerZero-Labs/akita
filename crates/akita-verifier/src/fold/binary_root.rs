//! Replay of the explicitly selected binary root inside the ordinary grouped proof.

use super::FoldVerifyOutput;
use crate::stages::stage1::Stage1Verifier;
use akita_algebra::eq_poly::EqPolynomial;
use akita_challenges::VerifierFoldDraw;
use akita_error::AkitaError;
use akita_params::{
    CommittedGroupParams, DigitRangePlan, FoldParams, GrindingSite, OpeningClaimsLayout,
    SetupContributionMode, SumcheckProtocol,
};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::binary_source::{
    binary_projection_values, binary_root_batch_challenges, binary_root_p64_batch_challenges,
    binary_root_statement, binary_root_tape, decode_binary_root_tape, BinaryProjectionRows,
    BinaryRootPublic,
};
use akita_types::opening_claims::GroupClaimKind;
use akita_types::{
    AkitaVerifierSetup, CommittedGroup, DigitRangeEqualityPoint, FpExtEncoding, GrindingReplay,
    OpeningClaims, RingVec,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};

/// Replay the binary root, then hand its output and the transcript to
/// `continuation`.
///
/// The root relation's evaluation at the Stage 2 point and the final output
/// comparison read no transcript; they run on the pool while Stage 3 and the
/// continuation replay the rest of the proof. Errors keep their program
/// order: Stage 3, the relation evaluation, the output comparison, then the
/// continuation. With a setup accumulator the root completes before the
/// continuation starts.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_root_then<F, E, R>(
    setup: &AkitaVerifierSetup<F>,
    grinding: &mut akita_types::VerifierGrinding<'_, '_>,
    claims: &OpeningClaims<'_, E, &CommittedGroup<F>>,
    opening_batch: &OpeningClaimsLayout,
    root_params: &CommittedGroupParams,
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
    let _span = tracing::info_span!("binary_root_verify").entered();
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
    let next = next_fold.ok_or_else(|| {
        AkitaError::InvalidSetup("binary root requires an ordinary successor fold".into())
    })?;
    if next.predecessor_setup_contribution_mode() != SetupContributionMode::Recursive {
        return Err(AkitaError::InvalidSetup(
            "binary root requires a typed setup-prefix successor".into(),
        ));
    }
    let typed_prefix = next
        .params
        .setup_prefix()
        .and_then(|p| p.slot_id())
        .ok_or(AkitaError::InvalidProof)?;
    let typed = akita_types::binary_source::BinaryTypedPrefix::new(
        manifest,
        claim.is_some(),
        prime.planes().len(),
        next.params.d_a(),
    )?;
    let typed_prefix_len = typed_prefix.n_prefix()?;
    let typed_identity = typed.identity(manifest, &typed_prefix)?;
    if setup.prefix_context(&typed_prefix) != Some(typed_identity.as_slice()) {
        return Err(AkitaError::InvalidInput(
            "binary statement differs from its prepared typed prefix".into(),
        ));
    }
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
        claim.as_ref(),
        prime,
        group.commitment().rows().coeffs(),
        ordinary_statement,
    )?;
    let terminal = claim
        .as_ref()
        .map(|claim| {
            crate::binary_field_switch::verify_field_switch(
                manifest.descriptor(),
                claim,
                grinding.state_mut(),
            )
        })
        .transpose()?;
    let span = tracing::info_span!("binary_root_public_new").entered();
    let public = BinaryRootPublic::new(
        manifest,
        terminal.as_ref(),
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
        manifest
            .d_label(claim.is_some(), prime.planes().len())?
            .rank as usize,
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
    let tape = {
        let mut draw = VerifierFoldDraw::new(grinding.state_mut(), 0, 0);
        binary_root_tape(&mut draw, columns, owners)?.ok_or(AkitaError::InvalidProof)?
    };
    grinding.record_fold_challenges(
        0,
        0,
        akita_error::checked::product([columns, owners]).ok_or(AkitaError::InvalidProof)?,
    )?;
    // Decoding the tape reads only its bytes. It may run after the messages
    // that follow it; every error below keeps the place the serial decoder
    // gave it (the decode precedes all of them). Decoded inside the challenge
    // message, any decode failure read as `InvalidProof`; so it does here
    // (the caller rejects the transcript on every error).
    let decode = || {
        decode_binary_root_tape(&tape, columns, owners)
            .ok()
            .flatten()
            .ok_or(AkitaError::InvalidProof)
    };
    let lift = |values: &[F]| values.iter().copied().map(E::lift_base).collect::<Vec<_>>();
    let ordinary_payload = ordinary.map(|group| lift(group.commitment().rows().coeffs()));
    let commitment = lift(group.commitment().rows().coeffs());
    let d_payload = lift(&d_payload);
    let draws = (|| {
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
        let alpha =
            grinding.grinded_ext_challenge::<E>(GrindingSite::RingSwitchAlpha { level: 0 })?;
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
        Ok::<_, AkitaError>((
            next_witness,
            projected_values,
            alpha,
            tau0,
            batches,
            ordinary_claim,
            rho,
        ))
    })();
    let (next_witness, projected_values, alpha, tau0, batches, ordinary_claim, rho) = match draws {
        Ok(draws) => draws,
        Err(error) => {
            decode()?;
            return Err(error);
        }
    };
    let compile = |challenges: &akita_challenges::Challenges| {
        let _span = tracing::info_span!("binary_root_relation_compile").entered();
        public.relation(
            challenges,
            alpha,
            &batches,
            &rho,
            &projected_values,
            &commitment,
            &d_payload,
            ordinary_claim,
            None,
        )
    };
    // Everything after the compile that the transcript needs: the Stage 1
    // and Stage 2 replay from the relation's claim, then Stage 3.
    let authentication_and_rho = || {
        let authentication = public.authentication_batches(&batches)?.map(<[E]>::to_vec);
        let (rho, _) = public.coefficient_inputs(&batches, &rho, &projected_values)?;
        Ok::<_, AkitaError>((authentication, rho))
    };
    let replay_stage2 = |grinding: &mut akita_types::VerifierGrinding<'_, '_>, claim: E| {
        let _span = tracing::info_span!("binary_root_stage1_stage2_replay").entered();
        let equality_point =
            DigitRangeEqualityPoint::from_column_then_ring_challenges(&tau0, num_vars, 0)?;
        let stage1 = Stage1Verifier::new(equality_point, DigitRangePlan::new(8)?)
            .verify::<F>(grinding, None, 0)?;
        let gamma = grinding.grinded_ext_challenge::<E>(GrindingSite::Stage2Batch { level: 0 })?;
        let mut channel = akita_types::GrindingSumcheckVerifier::<F, E>::new(
            grinding,
            SumcheckProtocol::Stage2,
            0,
            0,
        );
        let replay = akita_sumcheck::verify_sumcheck_rounds::<F, E, _>(
            &mut channel,
            0,
            claim + gamma * stage1.range_image_evaluation,
            akita_sumcheck::SumcheckShape::new(num_vars, 3)?,
        )?;
        let witness_eval = akita_types::stage2_w_eval::<F, E, _>(grinding, 0, E::zero())?;
        Ok::<_, AkitaError>((stage1.point, gamma, replay, witness_eval))
    };
    let replay_stage3 = |grinding: &mut akita_types::VerifierGrinding<'_, '_>,
                         rho: &[[E; 648]],
                         authentication: &[Vec<E>; 2],
                         point: &[E]| {
        let _span = tracing::info_span!("binary_root_typed_stage3").entered();
        if setup.prefix_slots().get(&typed_prefix).is_none() {
            return Err(AkitaError::InvalidProof);
        }
        let product = akita_types::binary_source::BinaryAProduct::new(
            public.plan(),
            rho,
            point,
            typed_prefix_len,
        )?;
        crate::stages::stage3::verify_stage3_session::<F, E>(
            typed_prefix_len.trailing_zeros() as usize,
            &typed_identity,
            grinding,
            0,
            |stage3_point| {
                Ok(product.evaluate(stage3_point)?
                    + typed.digit_weight(
                        stage3_point,
                        point,
                        alpha,
                        [&authentication[0], &authentication[1]],
                    )?)
            },
        )
    };
    // The relation and negative-bit weights at the Stage 2 point, and the
    // root's output comparison; none of them reads the transcript.
    let check = |relation: &akita_types::native_root_relation::NativeRootWeights<E>,
                 negative_bits: Vec<(usize, E)>,
                 tail: &RootTail<E>| {
        let _span = tracing::info_span!("binary_root_relation_evaluate").entered();
        let relation_evaluation = relation.evaluate(&tail.point)?;
        let negative_bit_weight = akita_types::native_root_relation::NativeRootWeights::new(
            domain_len,
            negative_bits,
            E::zero(),
        )?
        .evaluate(&tail.point)?;
        let expected = (relation_evaluation + tail.stage3_claim) * tail.witness_eval
            + (negative_bit_weight
                + tail.gamma * EqPolynomial::mle(&tail.stage1_point, &tail.point)?)
                * tail.witness_eval
                * (tail.witness_eval + E::one());
        if tail.output_claim != expected {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    };
    let output = |tail: &RootTail<E>, stage3: &crate::stages::stage3::SetupSumcheckReplay<E>| {
        FoldVerifyOutput {
            challenges: tail.point.clone(),
            setup_prefix_opening: Some((stage3.challenges.clone(), stage3.setup_prefix_eval)),
            next_witness: super::NextWitness::OuterPayload(next_witness),
            opening: tail.witness_eval,
        }
    };

    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 && setup_policy.accumulator().is_none() {
        // The relation's claim does not need the column challenges, so the
        // tape decode, the relation compile and the final check run on the
        // pool while this thread replays Stage 1, 2, 3 and the suffix.
        // A claim that fails here fails inside the compile too; the serial
        // order below then reports the error at the compile's place.
        let claim = public
            .relation_claim::<F, E>(
                alpha,
                &batches,
                &rho,
                &projected_values,
                &commitment,
                &d_payload,
            )
            .ok()
            .flatten();
        if let Some(claim) = claim {
            return pipelined_root_tail(
                grinding,
                setup_policy,
                claim,
                || {
                    let challenges = decode().map_err(|error| (ROOT_DECODE, error))?;
                    let (relation, negative_bits) =
                        compile(&challenges).map_err(|error| (ROOT_COMPILE, error))?;
                    if relation.claim() != claim {
                        return Err((
                            ROOT_COMPILE,
                            AkitaError::Internal(
                                "binary root claim differs from its compiled relation".into(),
                            ),
                        ));
                    }
                    Ok((relation, negative_bits))
                },
                check,
                |grinding, claim| {
                    let (authentication, rho) =
                        authentication_and_rho().map_err(|error| (ROOT_INPUTS, error))?;
                    let (stage1_point, gamma, replay, witness_eval) =
                        replay_stage2(grinding, claim).map_err(|error| (ROOT_REPLAY, error))?;
                    let stage3 = replay_stage3(grinding, &rho, &authentication, &replay.challenges)
                        .map_err(|error| (ROOT_REPLAY, error))?;
                    let tail = RootTail {
                        point: replay.challenges,
                        output_claim: replay.output_claim,
                        witness_eval,
                        gamma,
                        stage1_point,
                        stage3_claim: stage3.claim,
                    };
                    Ok((tail, stage3))
                },
                output,
                continuation,
            );
        }
    }
    // Serial order: decode, compile, replay, check, continuation.
    let challenges = decode()?;
    let (relation, negative_bits) = compile(&challenges)?;
    let (authentication, rho) = authentication_and_rho()?;
    let (stage1_point, gamma, replay, witness_eval) = replay_stage2(grinding, relation.claim())?;
    let stage3 = replay_stage3(grinding, &rho, &authentication, &replay.challenges)?;
    let tail = RootTail {
        point: replay.challenges,
        output_claim: replay.output_claim,
        witness_eval,
        gamma,
        stage1_point,
        stage3_claim: stage3.claim,
    };
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 && setup_policy.accumulator().is_none() {
        let output = output(&tail, &stage3);
        return super::defer_check(
            || check(&relation, negative_bits, &tail),
            || continuation(grinding, setup_policy, output),
        );
    }
    check(&relation, negative_bits, &tail)?;
    let output = output(&tail, &stage3);
    continuation(grinding, setup_policy, output)
}

/// The replayed Stage 2 and Stage 3 values the root's output check reads.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
struct RootTail<E> {
    point: Vec<E>,
    output_claim: E,
    witness_eval: E,
    gamma: E,
    stage1_point: Vec<E>,
    stage3_claim: E,
}

// Program positions of the root's steps, for keeping the serial error order
// when steps run out of order: decode, (draws,) compile, the compile's
// coefficient inputs, the Stage 1-3 replay, the output check, continuation.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const ROOT_DECODE: u8 = 0;
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const ROOT_COMPILE: u8 = 2;
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const ROOT_INPUTS: u8 = 3;
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const ROOT_REPLAY: u8 = 4;
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const ROOT_CHECK: u8 = 5;
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const ROOT_CONTINUATION: u8 = 6;

/// The root tail when the relation's claim is known before its compile:
/// `prepare` (decode and compile) and then `check` run on the pool, while
/// `replay` (Stage 1, 2 and 3) and `continuation` run on this thread. The
/// error returned is the one at the earliest program position, which is the
/// error the serial order returns.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn pipelined_root_tail<F, E, R, W, X>(
    grinding: &mut akita_types::VerifierGrinding<'_, '_>,
    setup_policy: &mut crate::SetupPolicy<'_, '_, E>,
    claim: E,
    prepare: impl FnOnce() -> Result<(W, X), (u8, AkitaError)> + Send,
    check: impl FnOnce(&W, X, &RootTail<E>) -> Result<(), AkitaError> + Send,
    replay: impl FnOnce(
        &mut akita_types::VerifierGrinding<'_, '_>,
        E,
    ) -> Result<
        (RootTail<E>, crate::stages::stage3::SetupSumcheckReplay<E>),
        (u8, AkitaError),
    >,
    output: impl FnOnce(
        &RootTail<E>,
        &crate::stages::stage3::SetupSumcheckReplay<E>,
    ) -> FoldVerifyOutput<F, E>,
    continuation: impl FnOnce(
        &mut akita_types::VerifierGrinding<'_, '_>,
        &mut crate::SetupPolicy<'_, '_, E>,
        FoldVerifyOutput<F, E>,
    ) -> Result<R, AkitaError>,
) -> Result<R, AkitaError>
where
    F: Field,
    E: Field,
{
    let (tail_sender, tail_receiver) = std::sync::mpsc::channel::<std::sync::Arc<RootTail<E>>>();
    let mut pooled = None;
    let inline = rayon::in_place_scope(|scope| {
        let slot = &mut pooled;
        scope.spawn(move |_| {
            *slot = Some((|| {
                let (relation, negative_bits) = prepare()?;
                // The replay stops before Stage 3 ends when it fails; then
                // there is no output to check.
                let Ok(tail) = tail_receiver.recv() else {
                    return Ok(());
                };
                check(&relation, negative_bits, &tail).map_err(|error| (ROOT_CHECK, error))
            })());
        });
        let (tail, stage3) = replay(grinding, claim)?;
        let tail = std::sync::Arc::new(tail);
        let output = output(&tail, &stage3);
        // A closed receiver means the pool step failed first; it wins below.
        let _ = tail_sender.send(tail);
        drop(tail_sender);
        continuation(grinding, setup_policy, output).map_err(|error| (ROOT_CONTINUATION, error))
    });
    let pooled = pooled.unwrap_or_else(|| {
        Err((
            ROOT_DECODE,
            AkitaError::Internal("binary root pool step did not run".into()),
        ))
    });
    match (pooled, inline) {
        (Err((pool_at, pool_error)), Err((inline_at, inline_error))) => {
            Err(if pool_at < inline_at {
                pool_error
            } else {
                inline_error
            })
        }
        (Err((_, error)), Ok(_)) => Err(error),
        (Ok(()), inline) => inline.map_err(|(_, error)| error),
    }
}

impl<Cfg: akita_config::CommitmentConfig> crate::AkitaVerifier<Cfg> {
    /// Verify only the selected carrier segment; the returned whole-source
    /// evaluation must still be authenticated by the owning root/PCS opening.
    pub fn verify_selected_carrier<C: akita_transcript::full_prefix::BorrowedPcsChannel>(
        claim: &akita_types::binary_source::SelectedCarrierClaim,
        proof: &akita_types::binary_source::SelectedCarrierProof,
        channel: &mut C,
    ) -> Result<akita_types::binary_source::SelectedCarrierTerminalClaim, AkitaError> {
        use akita_algebra::binary::{
            field_switch::SwitchPartials, BinaryField128 as H, BinaryField162 as B,
        };
        use akita_types::binary_source::{field_switch_round_value, SelectedCarrierChannel};
        let mut io = SelectedCarrierChannel::verifier(claim, proof, channel)?;
        let mut values = [0u128; 128];
        io.partials(&mut values)?;
        let partials = io.guard(SwitchPartials::<H>::try_from_values(values.to_vec()))?;
        io.guard(claim.check_partials(&partials))?;
        let lambda = io.row_selector()?;
        let mut product = io.guard(partials.batch(&lambda))?;
        let mut point = Vec::with_capacity(22);
        for round in 0..22 {
            let mut coefficients = [B::ZERO; 2];
            let challenge = io.round(round, &mut coefficients)?;
            product =
                field_switch_round_value(product, coefficients[0], coefficients[1], challenge);
            point.push(challenge);
        }
        let mut value = B::ZERO;
        io.terminal(&mut value)?;
        let terminal = io.guard(claim.terminal(&lambda, &point, product, value))?;
        io.finish()?;
        Ok(terminal)
    }
}
