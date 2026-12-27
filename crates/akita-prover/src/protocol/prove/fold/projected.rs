//! A projected-L2 level's fold attempts and norm-check terms (#538).
//!
//! A projected-L2 level accepts its fold response at nonce `n` only when the
//! response passes the fold acceptance check and every part's image passes
//! its plan. The images exist only after the successor witness is bound and
//! fixes the seeds, so one attempt commits the response, builds and binds the
//! successor witness, squeezes the seeds and projects; an attempt whose image
//! check fails continues at the next nonce from the state before it
//! ([`ProverGrinding::attempt`]). On a level that shifts its response the
//! successor witness's digits fix the shift, which the attempt sends between
//! the binding and the seeds, with the successor's inner-image shift that the
//! binding's digits fix. The accepted attempt ends with the level's
//! message, after which the prover draws `λ`, runs the ring switch, and draws
//! the Stage 2 batching coefficients.

use super::{commit_next_witness, CommittedNextWitness, FoldSuccessorParams};
use crate::backend::{
    NormCheckInputs, OperationCtx, PreparedRelationGroupPublic, ProjectedL2NormCheckInputs,
    ProverBackend,
};
use crate::protocol::ring_relation::{FoldedRingRelation, PendingRingRelationFold};
use crate::FoldResponseError;
use akita_error::AkitaError;
use akita_params::{FoldProofShape, GrindingSite, NextWitnessBindingPolicy, ProjectedL2Shape};
use akita_projection::Projection;
use akita_serialization::AkitaSerialize;
use akita_transcript::{ChallengeCodec, PrivateProofChannel, ProverChannel};
use akita_types::{
    projected_l2_message, projected_l2_shifts, FpExtEncoding, GrindingReplay,
    ProjectedL2LevelShifts, ProjectedL2Message, ProjectedL2Shifts, ProjectedL2Terms,
    ProverGrinding, ProverGrindingChannel, RingRelationInstance,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, Ring, Unreduced};

/// The accepted fold attempt of a projected-L2 level.
pub(super) struct ProjectedFold<F, E, B>
where
    F: Field + CanonicalEncoding,
    E: Field,
    B: ProverBackend<F, E>,
{
    pub(super) instance: RingRelationInstance<F>,
    pub(super) committed: CommittedNextWitness<F, B::WitnessHandle, B::CommitmentMaterialHandle>,
    pub(super) accepted: AcceptedProjection<F>,
}

/// The top-carry shifts of a level's own segments, sent before its shift message:
/// `T_E` after its opening payload, `T_T` in its predecessor's shift
/// message.
#[derive(Clone, Copy)]
pub(super) struct SegmentShifts<F> {
    pub(super) opening: Option<F>,
    pub(super) inner_image: Option<F>,
}

/// What a projected-L2 level's accepted attempt bound after its successor
/// witness: its shift message, one seed per part, the projections sampled
/// from them, and the level's message, with the shifts of its own segments.
pub(super) struct AcceptedProjection<F> {
    shifts: ProjectedL2Shifts<F>,
    segment_shifts: SegmentShifts<F>,
    seeds: Vec<[u8; 32]>,
    projections: Vec<Projection>,
    message: ProjectedL2Message,
}

/// A projected-L2 level's accepted projection with its image challenges `λ`.
pub(super) struct ChallengedProjection<F, E> {
    accepted: AcceptedProjection<F>,
    lambda: Vec<E>,
}

/// A projected-L2 level's Stage 2 terms with the projections its parts were
/// sampled with.
pub(super) struct ProjectedL2Proof<E> {
    projections: Vec<Projection>,
    terms: ProjectedL2Terms<E>,
}

/// Run fold attempts on a projected-L2 level from nonce 0 until one is
/// accepted, and carry the accepted one to the live transcript.
///
/// # Errors
///
/// Returns [`FoldResponseError::FoldOverflow`] when a one-shot response
/// fails, an error when the nonce space is exhausted, and the error of any
/// step of an attempt.
#[allow(clippy::too_many_arguments)]
pub(super) fn attempt_fold<F, E, B, C>(
    ctx: &OperationCtx<'_, F, B>,
    pending: &PendingRingRelationFold<F, E, B>,
    groups: &[PreparedRelationGroupPublic<F, E>],
    grinding: &mut ProverGrinding<'_, C>,
    level: u32,
    shape: &ProjectedL2Shape,
    next_params: FoldSuccessorParams<'_>,
    expected_output_witness_len: usize,
    next_witness_binding: NextWitnessBindingPolicy,
    segment_shifts: SegmentShifts<F>,
) -> Result<ProjectedFold<F, E, B>, FoldResponseError>
where
    C: ProverGrindingChannel,
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Unreduced + 'static,
    <F as Unreduced>::Wide: From<F>,
    E: FpExtEncoding<F> + ChallengeCodec + ExtField<F> + AkitaSerialize,
    B: ProverBackend<F, E>,
{
    let backend = ctx.backend();
    let mut start = 0;
    loop {
        let attempt = grinding.attempt(|replay: &mut ProverGrinding<'_, ProverChannel>| {
            let (
                nonce,
                FoldedRingRelation {
                    instance,
                    witness_handle,
                },
            ) = pending.fold_attempt(
                ctx,
                groups,
                replay,
                level,
                start,
                segment_shifts.inner_image,
            )?;
            // A nonce lies below `FOLD_RESPONSE_ATTEMPTS`.
            start = nonce + 1;
            let committed = commit_next_witness::<F, E, B, ProverChannel>(
                backend,
                replay,
                level,
                next_params,
                expected_output_witness_len,
                next_witness_binding,
                witness_handle,
            )?;
            let shifts = if !shape.has_shift_message() {
                ProjectedL2Shifts::default()
            } else {
                backend.recursive_witness_shifts(
                    &committed.witness_handle,
                    &committed.commitment_material_handle,
                )?
            };
            projected_l2_shifts::<F, _>(replay, level, shape, Some(&shifts))?;
            let seeds = replay.projection_seeds(level, shape.parts().len())?;
            let projections = seeds
                .iter()
                .enumerate()
                .map(|(part, &seed)| Ok(Projection::sample(shape.projection_plan(part)?, seed)))
                .collect::<Result<Vec<_>, AkitaError>>()?;
            let Some(message) = backend.project_recursive_witness(
                &committed.witness_handle,
                shape,
                &projections,
            )?
            else {
                tracing::info!(level, nonce, "projected L2 image check failed");
                return Ok(None);
            };
            projected_l2_message::<F, _>(replay, level, shape, shifts.response, Some(&message))?;
            Ok::<_, FoldResponseError>(Some(ProjectedFold {
                instance,
                committed,
                accepted: AcceptedProjection {
                    shifts,
                    segment_shifts,
                    seeds,
                    projections,
                    message,
                },
            }))
        })?;
        if let Some(fold) = attempt {
            return Ok(fold);
        }
    }
}

impl<F: Field + CanonicalEncoding> AcceptedProjection<F> {
    /// `T_T` of the successor, which this level's shift message carries.
    pub(super) const fn successor_inner_image_shift(&self) -> Option<F> {
        self.shifts.successor_inner_image
    }

    /// Draw the level's image challenges `λ`, after its message.
    pub(super) fn draw_lambda<E, C>(
        self,
        grinding: &mut ProverGrinding<'_, C>,
        level: u32,
        shape: &ProjectedL2Shape,
    ) -> Result<ChallengedProjection<F, E>, AkitaError>
    where
        C: ProverGrindingChannel + PrivateProofChannel<F>,
        E: ExtField<F> + ChallengeCodec,
    {
        let lambda = grinding.grinded_ext_challenges::<E>(
            GrindingSite::ProjectionLambda { level },
            shape.image_challenges(),
        )?;
        Ok(ChallengedProjection {
            accepted: self,
            lambda,
        })
    }
}

impl<F: Field + CanonicalEncoding, E: Field> ChallengedProjection<F, E> {
    /// Draw `ρ_σ` for every square set, then `ρ_{Π,j}` for every part, then
    /// on a shifted level `ρ_{L,k}` for every plane, at the level's
    /// `Stage2Batch` site, after the compression check's coefficient, and
    /// form the level's terms.
    pub(super) fn terms<C>(
        self,
        grinding: &mut ProverGrinding<'_, C>,
        level: u32,
        shape: &ProjectedL2Shape,
    ) -> Result<ProjectedL2Proof<E>, AkitaError>
    where
        C: ProverGrindingChannel + PrivateProofChannel<F>,
        E: ExtField<F> + ChallengeCodec,
    {
        let batching = grinding.grinded_ext_challenges::<E>(
            GrindingSite::Stage2Batch { level },
            shape.stage2_batching_coefficients(),
        )?;
        let AcceptedProjection {
            shifts,
            segment_shifts,
            seeds,
            projections,
            message,
        } = self.accepted;
        let terms = ProjectedL2Terms::new(
            shape,
            &seeds,
            &message,
            &ProjectedL2LevelShifts {
                response: shifts.response,
                opening: segment_shifts.opening.map(E::lift_base),
                inner_image: segment_shifts.inner_image.map(E::lift_base),
                compression_flip: shifts.compression_flip,
            },
            &self.lambda,
            &batching,
        )?;
        Ok(ProjectedL2Proof { projections, terms })
    }
}

impl<E: Field> ProjectedL2Proof<E> {
    /// The Stage 2 inputs of the norm check of a level of shape `fold_shape`.
    pub(super) fn stage2<'a>(
        &'a self,
        fold_shape: &'a FoldProofShape,
    ) -> Result<NormCheckInputs<'a, E>, AkitaError> {
        Ok(NormCheckInputs::ProjectedL2(ProjectedL2NormCheckInputs {
            shape: super::projected_shape(fold_shape)?,
            terms: &self.terms,
            projections: &self.projections,
        }))
    }
}
