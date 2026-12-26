//! Verifier of a projected-L2 level's norm check (#538).
//!
//! A projected-L2 level runs no Stage 1. After the successor witness the
//! level receives its shift message, its response shift `T` and its
//! compression flip bit `f` where it has them; then it squeezes one seed per
//! part, receives one message of images, square sums and, on a shifted level,
//! linear sums, and draws the image challenges `λ`; the ring switch follows,
//! drawing `τ_C` at the level's `Tau0Point` site only when the payload is
//! compressed. The decoders reject a shift above `T_max`, a flip byte other
//! than `0` or `1`, an image outside its plan, a square sum above its cap and
//! sums that fail the response-norm check. Stage 2 then proves the square and linear sums exact
//! and the images the parts' projections ([`akita_types::ProjectedL2Terms`]).

use crate::claims::ClaimReplay;
use crate::stages::ring_switch::RingSwitchVerifyOutput;
use crate::stages::stage2::CompressionTerms;
use akita_error::AkitaError;
use akita_params::{GrindingSite, ProjectedL2Shape};
use akita_transcript::ChallengeCodec;
use akita_types::{
    projected_l2_message, projected_l2_shifts, ProjectedL2Message, ProjectedL2Shifts,
    ProjectedL2Terms,
};
use jolt_field::{CanonicalEncoding, ExtField, Field};

/// What a projected-L2 level receives before its ring switch.
pub(crate) struct ProjectedL2Front<'s, E> {
    shape: &'s ProjectedL2Shape,
    shifts: ProjectedL2Shifts,
    seeds: Vec<[u8; 32]>,
    message: ProjectedL2Message,
    lambda: Vec<E>,
}

/// A projected-L2 level's Stage 2 terms with the compression terms drawn
/// with them.
pub(crate) struct ProjectedL2Replay<'a, E: Field> {
    pub(crate) terms: ProjectedL2Terms<E>,
    pub(crate) compression: Option<CompressionTerms<'a, E>>,
}

impl<'s, E> ProjectedL2Front<'s, E>
where
    E: Field + ChallengeCodec,
{
    /// Receive the level's shift message, squeeze its seeds, receive and
    /// decode its message, and draw `λ`, in that order.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidProof`] when the message fails to decode
    /// or its checks, and the replay's error on a rejected transcript.
    pub(crate) fn receive<F, G>(
        grinding: &mut G,
        level: u32,
        shape: &'s ProjectedL2Shape,
    ) -> Result<Self, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
        G: ClaimReplay<F, E>,
    {
        let shifts = projected_l2_shifts::<F, _>(grinding, level, shape, None)?;
        let seeds = grinding.projection_seeds(level, shape.parts().len())?;
        let message = projected_l2_message::<F, _>(grinding, level, shape, shifts.response, None)?;
        let lambda = grinding.grinded_ext_challenges::<E>(
            GrindingSite::ProjectionLambda { level },
            shape.image_challenges(),
        )?;
        Ok(Self {
            shape,
            shifts,
            seeds,
            message,
            lambda,
        })
    }

    /// Draw the level's Stage 2 coefficients after its ring switch and form
    /// its terms: the compression check's `ρ_C` at `τ_C` on a compressed
    /// payload, then the batching coefficients of [`Self::terms`].
    ///
    /// # Errors
    ///
    /// The replay's error on a rejected transcript.
    pub(crate) fn stage2_terms<'a, F, G>(
        self,
        rs: &'a RingSwitchVerifyOutput<E>,
        grinding: &mut G,
        level: u32,
    ) -> Result<ProjectedL2Replay<'a, E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
        G: ClaimReplay<F, E>,
    {
        let mut compression =
            CompressionTerms::draw::<F, G>(rs, rs.tau0.as_deref(), grinding, level)?;
        if let Some(flip) = self.shifts.compression_flip {
            compression
                .as_mut()
                .ok_or_else(|| {
                    AkitaError::Internal("a flip bit on a level without compression terms".into())
                })?
                .flipped = flip;
        }
        Ok(ProjectedL2Replay {
            terms: self.terms::<F, G>(grinding, level)?,
            compression,
        })
    }

    /// Draw `ρ_σ` for every square set, then `ρ_{Π,j}` for every part, then
    /// on a shifted level `ρ_{L,k}` for every plane, at the level's
    /// `Stage2Batch` site, and form the level's terms.
    ///
    /// # Errors
    ///
    /// The replay's error on a rejected transcript.
    fn terms<F, G>(self, grinding: &mut G, level: u32) -> Result<ProjectedL2Terms<E>, AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
        G: ClaimReplay<F, E>,
    {
        let batching = grinding.grinded_ext_challenges::<E>(
            GrindingSite::Stage2Batch { level },
            self.shape.stage2_batching_coefficients(),
        )?;
        ProjectedL2Terms::new(
            self.shape,
            &self.seeds,
            &self.message,
            &self.shifts,
            &self.lambda,
            &batching,
        )
    }
}

#[cfg(test)]
#[path = "projected_l2/tests.rs"]
mod tests;
