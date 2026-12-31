//! Fold orchestration for Akita proofs.
//!
//! `verify` selects the root and suffix paths, `root` and `suffix` prepare
//! each fold's replay inputs, `challenges` draws the fold challenges,
//! `relation_instance` builds the fold's public ring relation, and `terminal`
//! dispatches the terminal fold. [`verify_fold`] runs the per-fold
//! stage checks from [`crate::stages`] in transcript order. FoldSchedule and
//! config dispatch stay with the scheme crate until the verifier-facing
//! config boundary is extracted.

mod admission;
#[cfg(feature = "binary")]
mod binary_root;
mod challenges;
mod ordinary_root;
#[cfg(feature = "binary")]
mod prime_readings;
mod relation_instance;
mod root;
mod suffix;
mod terminal;
mod verify;

use crate::claims::ClaimReplay;
use crate::relation::RingSwitchReplay;
use crate::stages::opening_claims::FoldPrefix;
use crate::stages::opening_semantics::{prepare_opening_semantics, OpeningSemanticsInput};
#[cfg(feature = "projected-l2")]
use crate::stages::projected_l2::{ProjectedL2Received, ProjectedL2Replay, SegmentShifts};
use crate::stages::relation_claim::prepare_relation_claim;
use crate::stages::ring_switch::{ring_switch_relation_plan, ring_switch_verifier};
use crate::stages::stage1::verify_stage1;
use crate::stages::stage2::{
    replay_stage2, validate_stage2_replay, NormCheckReplay, RelationSumcheckTerms, RelationTerm,
};
use crate::stages::stage3::verify_stage3;
use akita_error::AkitaError;
use akita_params::{BasisMode, CommittedGroupParams, FoldProofShape, OpeningClaimsLayout};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_transcript::FIELD_DIGEST_BYTES;
use akita_types::{AkitaVerifierSetup, FpExtEncoding, RingVec};
use challenges::derive_multi_group_stage1_challenges;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};
use relation_instance::{assemble_relation_instance, validate_fold_payloads};

/// Setup behavior selected once after this fold's Stage 2 rounds.
pub(crate) enum FoldSetup<'a, 'b, E: Field> {
    Ordinary,
    Deferred(&'a mut crate::SetupClaimAccumulator<'b, E>),
    Offloaded(crate::setup_batch::PreparedOuterSetup<E>),
}

pub(crate) type SetupPrefixOpening<E> = (Vec<E>, E);

pub(crate) struct PreparedFoldReplay<'a, F: Field, E: Field, V = E> {
    pub(crate) lp: &'a CommittedGroupParams,
    pub(crate) level: u32,
    pub(crate) opening_payload: RingVec<F>,
    pub(crate) opening_shape: OpeningClaimsLayout,
    pub(crate) commitment_payloads: Vec<RingVec<F>>,
    pub(crate) prefix: FoldPrefix<F, E, V>,
    pub(crate) w_len: usize,
    pub(crate) fold_shape: FoldProofShape,
    pub(crate) next_witness: NextWitnessPlan,
    pub(crate) next_witness_ring_dim: usize,
    pub(crate) next_opening_source_len: usize,
    pub(crate) stage3: Option<&'a CommittedGroupParams>,
    pub(crate) evaluation_trace_basis: BasisMode,
    /// The top-carry shifts of the level's `ê` and `t̂`.
    #[cfg(feature = "projected-l2")]
    pub(crate) segment_shifts: SegmentShifts<F>,
}

#[derive(Clone, Copy)]
pub(crate) enum NextWitnessPlan {
    /// The successor's outer payload, of
    /// [`FoldProofShape::next_outer_payload_coeffs`] coefficients.
    OuterPayload,
    TerminalT {
        coefficient_count: usize,
    },
}

/// Witness a fold hands to its successor, in the shape [`NextWitnessPlan`] fixed.
pub(crate) enum NextWitness<F: Field> {
    /// Outer payload carried into the next recursive fold.
    OuterPayload(RingVec<F>),
    /// Terminal `t` state without its last block, which the terminal
    /// recomputes and checks against `last_block_digest`.
    TerminalT {
        sent: RingVec<F>,
        last_block_digest: [u8; FIELD_DIGEST_BYTES],
    },
}

pub(crate) struct FoldVerifyOutput<F: Field, E: Field, V = E> {
    pub(crate) challenges: Vec<E>,
    pub(crate) setup_prefix_opening: Option<SetupPrefixOpening<E>>,
    pub(crate) next_witness: NextWitness<F>,
    pub(crate) opening: V,
    /// `T_T` of the successor's `t̂`, from this level's shift message.
    #[cfg(feature = "projected-l2")]
    pub(crate) successor_inner_image_shift: Option<F>,
}

/// Refuse a projected-L2 level in a verifier built without its norm check,
/// once the level's opening claims are bound and reduced, before its opening
/// payload and norm-check messages.
///
/// # Errors
///
/// Returns [`AkitaError::UnsupportedSchedule`] on such a level.
pub(crate) fn check_norm_check_support(fold_shape: &FoldProofShape) -> Result<(), AkitaError> {
    if cfg!(feature = "projected-l2") || fold_shape.projected_l2().is_none() {
        Ok(())
    } else {
        Err(AkitaError::UnsupportedSchedule(
            "verifying a projected L2 level requires the projected-l2 feature".into(),
        ))
    }
}

/// Replay one complete fold directly from the Spongefish argument.
///
/// Stage order is the transcript order: fold response, fold challenges,
/// successor witness, the projected-L2 seeds, message and image challenges on
/// a projected-L2 level, ring switch, Stage 1 on a digit-range level, Stage 2
/// rounds, Stage 3, and the Stage 2 output check, which needs the Stage 3
/// setup claim.
#[inline(never)]
pub(crate) fn verify_fold<F, E, G: ClaimReplay<F, E>>(
    setup: &AkitaVerifierSetup<F>,
    grinding: &mut G,
    prepared: PreparedFoldReplay<'_, F, E, G::Claim>,
    setup_policy: &mut crate::SetupPolicy<'_, '_, E>,
    setup_checks: &mut crate::stages::stage2::PendingSetupChecks<E>,
) -> Result<FoldVerifyOutput<F, E, G::Claim>, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring,
    E: FpExtEncoding<F>
        + ExtField<F>
        + Ring
        + AkitaSerialize
        + MulBaseUnreduced<F>
        + ChallengeCodec,
{
    let level = prepared.level;
    let relation_geometry = validate_fold_payloads(&prepared)?;
    let fold_challenges_span = tracing::info_span!("fold_challenges", level).entered();
    grinding.read_fold_response(akita_params::GrindingSite::FoldResponse { level })?;
    let group_challenges = derive_multi_group_stage1_challenges::<F, E, _>(
        grinding,
        level,
        &prepared.opening_shape,
        prepared.lp,
    )?;
    drop(fold_challenges_span);
    let relation_instance =
        assemble_relation_instance(&prepared, &relation_geometry, group_challenges)?;
    let next_witness = receive_next_witness(grinding, &prepared)?;
    #[cfg(feature = "projected-l2")]
    let projected_l2 = prepared
        .fold_shape
        .projected_l2()
        .map(|shape| ProjectedL2Received::receive(grinding, level, shape, prepared.segment_shifts))
        .transpose()?;
    #[cfg(feature = "projected-l2")]
    let successor_inner_image_shift = projected_l2
        .as_ref()
        .and_then(ProjectedL2Received::successor_inner_image_shift);
    let ring_switch_replay = RingSwitchReplay {
        setup: setup.expanded(),
        relation: &relation_instance,
        row_coefficients: &prepared.prefix.row_coefficients,
        lp: prepared.lp,
        opening_source_len: prepared.next_opening_source_len,
        opening_ring_dim: prepared.next_witness_ring_dim,
    };
    let relation_plan = ring_switch_relation_plan(&ring_switch_replay, prepared.w_len)?;
    let rs = ring_switch_verifier::<F, E, _>(
        &ring_switch_replay,
        &relation_plan,
        &prepared.fold_shape,
        grinding,
        level,
    )?;
    let relation = prepare_relation_claim::<F, E, _>(
        prepared.lp,
        relation_plan,
        &relation_instance,
        &prepared.prefix,
        &rs,
    )?;
    let digit_range = |grinding: &mut G| {
        let stage1 = verify_stage1::<F, E, _>(
            &rs,
            prepared.lp,
            &relation.range_image_plan,
            grinding,
            level,
            &prepared.fold_shape,
        )?;
        Ok::<_, AkitaError>((
            NormCheckReplay::DigitRange {
                point: stage1.point,
                range_image_evaluation: stage1.range_image_evaluation,
                batching: stage1.batching_coeff,
            },
            stage1.response_norm,
            stage1.compression,
        ))
    };
    #[cfg(feature = "projected-l2")]
    let (norm_check, response_norm, compression) = match projected_l2 {
        Some(received) => {
            let ProjectedL2Replay { terms, compression } =
                received.stage2_terms(&rs, grinding, level)?;
            (NormCheckReplay::ProjectedL2(terms), None, compression)
        }
        None => digit_range(grinding)?,
    };
    #[cfg(not(feature = "projected-l2"))]
    let (norm_check, response_norm, compression) = digit_range(grinding)?;
    let stage2_span = tracing::info_span!(
        "stage2_verifier",
        level,
        relation_mode = ?prepared.lp.ring_relation_mode,
        reduced = prepared.lp.ring_relation_mode.is_reduced_evaluation(),
    )
    .entered();
    let opening_semantics = prepare_opening_semantics::<F, E, _>(
        grinding,
        &OpeningSemanticsInput {
            lp: prepared.lp,
            opening_batch: relation_instance.opening_batch(),
            w_len: prepared.w_len,
            evaluation_trace_basis: prepared.evaluation_trace_basis,
            prefix: &prepared.prefix,
        },
        &rs,
        &relation,
    )?;
    let stage2_terms = RelationSumcheckTerms {
        norm_check: norm_check.terms(),
        relation: RelationTerm {
            claim: relation.claim,
            weights: &rs.relation_matrix_evaluator,
            alpha: rs.alpha,
            field: std::marker::PhantomData,
        },
        opening: opening_semantics,
        response_norm,
        compression,
        shift_scales: norm_check.shift_scales(),
    };
    let stage2_rounds = replay_stage2::<F, E, _>(
        grinding,
        level,
        &stage2_terms,
        prepared.fold_shape.stage2_sumcheck(),
    )?;
    let defer = matches!(setup_policy, crate::SetupPolicy::Defer(_));
    let fold_setup = if let Some(accumulator) = setup_policy.accumulator() {
        let inherited = accumulator
            .batch
            .as_ref()
            .filter(|(target, _)| *target == level)
            .map(|(_, statement)| statement);
        match (prepared.stage3, inherited) {
            (Some(successor), Some(inherited)) => {
                FoldSetup::Offloaded(crate::setup_batch::prepare_outer_setup::<F, E, _>(
                    setup,
                    &rs,
                    &stage2_rounds.challenges,
                    successor,
                    grinding,
                    level,
                    inherited,
                )?)
            }
            (Some(_), None) => FoldSetup::Ordinary,
            (None, inherited) => {
                if let Some(inherited) = inherited {
                    let coefficients =
                        akita_types::setup_claims::transcript::batch_coefficients::<F, E, _>(
                            grinding,
                            level,
                            inherited.claims().len(),
                        )?;
                    if defer {
                        accumulator
                            .pending
                            .extend(inherited.claims().iter().cloned());
                    } else {
                        crate::setup_batch::decide_setup_batch(
                            setup.expanded(),
                            inherited,
                            &coefficients,
                        )?;
                    }
                }
                if defer {
                    FoldSetup::Deferred(accumulator)
                } else {
                    FoldSetup::Ordinary
                }
            }
        }
    } else {
        FoldSetup::Ordinary
    };
    let stage3 = prepared
        .stage3
        .map(|next_params| {
            verify_stage3::<F, E, _>(
                setup,
                &rs,
                &stage2_rounds.challenges,
                next_params,
                grinding,
                level,
                &fold_setup,
            )
        })
        .transpose()?;
    let stage2 = validate_stage2_replay::<F, E, G>(
        setup,
        &rs,
        stage3.as_ref().map(|replay| replay.claim),
        &stage2_terms,
        stage2_rounds,
        fold_setup,
        setup_checks,
    )?;
    drop(stage2_span);
    Ok(FoldVerifyOutput {
        challenges: stage2.point,
        setup_prefix_opening: stage3.map(|replay| (replay.challenges, replay.setup_prefix_eval)),
        next_witness,
        opening: stage2.witness_eval,
        #[cfg(feature = "projected-l2")]
        successor_inner_image_shift,
    })
}

/// Receive the successor witness payload for the next fold or the terminal.
///
/// The terminal recomputes the last block of its `t` state, so that block
/// arrives as a digest.
fn receive_next_witness<F, E, G: ClaimReplay<F, E>>(
    grinding: &mut G,
    prepared: &PreparedFoldReplay<'_, F, E, G::Claim>,
) -> Result<NextWitness<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
{
    let witness = match prepared.next_witness {
        NextWitnessPlan::OuterPayload => grinding.receive_public_field_group(
            akita_types::FoldSite::NextWitnessPayload {
                level: prepared.level,
            }
            .id()?,
            prepared.fold_shape.next_outer_payload_coeffs(),
        )?,
        NextWitnessPlan::TerminalT { coefficient_count } => grinding.receive_field_group(
            akita_types::FoldSite::NextWitnessInnerState {
                level: prepared.level,
            }
            .id()?,
            coefficient_count,
        )?,
    };
    let witness = RingVec::from_coeffs(witness);
    if prepared.next_witness_ring_dim == 0 {
        return Err(AkitaError::InvalidProof);
    }
    match prepared.next_witness {
        NextWitnessPlan::OuterPayload => Ok(NextWitness::OuterPayload(witness)),
        NextWitnessPlan::TerminalT { .. } => {
            if !witness.can_decode_vec(prepared.next_witness_ring_dim) {
                return Err(AkitaError::InvalidProof);
            }
            let last_block_digest = grinding.receive_field_digest(
                akita_types::FoldSite::NextWitnessInnerStateDigest {
                    level: prepared.level,
                }
                .id()?,
            )?;
            Ok(NextWitness::TerminalT {
                sent: witness,
                last_block_digest,
            })
        }
    }
}

/// Receive a fold's opening payload, public in both modes.
fn receive_opening_payload<F, E, G: ClaimReplay<F, E>>(
    grinding: &mut G,
    level: u32,
    geometry: &akita_params::CommitmentPayloadGeometry,
) -> Result<RingVec<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
{
    grinding
        .receive_public_field_group(
            akita_types::FoldSite::OpeningPayload {
                level,
                ring_dimension: geometry.transcript_ring_dimension(),
            }
            .id()?,
            geometry.transmitted_coefficients(),
        )
        .map(RingVec::from_coeffs)
}
