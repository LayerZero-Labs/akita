//! Proof-stream grammar of the projected L2 norm check's message (#538).
//!
//! A projected-L2 level absorbs one message after its seeds: every part's
//! packed image, then every square sum at its fixed width, in shape order.

use crate::GrindingReplay;
use akita_error::AkitaError;
use akita_params::ProjectedL2Shape;
use akita_projection::ProjectionImage;
use akita_transcript::{
    PrivateProofChannel, ProofChannel, ProtocolContextRecord, ProtocolMessageKind, ProtocolSiteId,
    SITE_FAMILY_PROJECTED_L2,
};
use jolt_field::{CanonicalEncoding, Field};

/// The values of one projected-L2 message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Message {
    /// One image per part.
    pub images: Vec<ProjectionImage>,
    /// One exact square sum per square set.
    pub square_sums: Vec<u128>,
}

impl ProjectedL2Message {
    /// Encode the message in the level's fixed layout.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when the message does not match
    /// the shape's part and square-set counts, an image fails its plan, a
    /// square sum exceeds its cap, or the square sums bound a response norm
    /// above `cap_Z2` ([`ProjectedL2Shape::check_response_norm`]): every check
    /// the receiver applies, so a prover message fails here, before the
    /// transcript absorbs it.
    pub fn encode(&self, shape: &ProjectedL2Shape) -> Result<Vec<u8>, AkitaError> {
        if self.images.len() != shape.parts().len()
            || self.square_sums.len() != shape.square_sets().len()
        {
            return Err(AkitaError::InvalidInput(
                "projected L2 message does not match its shape".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(shape.message_bytes());
        for (part, image) in self.images.iter().enumerate() {
            bytes.extend(image.encode_packed(&shape.projection_plan(part)?)?);
        }
        for (set, &sum) in shape.square_sets().iter().zip(&self.square_sums) {
            if sum > set.cap() {
                return Err(AkitaError::InvalidInput(
                    "projected L2 square sum exceeds its cap".into(),
                ));
            }
            bytes.extend_from_slice(&sum.to_le_bytes()[..set.square_sum_bytes()]);
        }
        shape
            .check_response_norm(&self.square_sums)
            .map_err(|error| match error {
                AkitaError::InvalidProof => AkitaError::InvalidInput(
                    "projected L2 square sums bound a response norm above cap_Z2".into(),
                ),
                other => other,
            })?;
        Ok(bytes)
    }

    /// Decode a received message, checking every image against its plan,
    /// every square sum against its cap, and the response norm the square
    /// sums bound against `cap_Z2`
    /// ([`ProjectedL2Shape::check_response_norm`]).
    fn decode(shape: &ProjectedL2Shape, bytes: &[u8]) -> Result<Self, AkitaError> {
        if bytes.len() != shape.message_bytes() {
            return Err(AkitaError::InvalidProof);
        }
        let mut rest = bytes;
        let mut take = |len: usize| {
            let (head, tail) = rest.split_at_checked(len).ok_or(AkitaError::InvalidProof)?;
            rest = tail;
            Ok::<_, AkitaError>(head)
        };
        let images = shape
            .parts()
            .iter()
            .enumerate()
            .map(|(part, part_shape)| {
                ProjectionImage::decode_packed(
                    &shape.projection_plan(part)?,
                    take(part_shape.packed_image_bytes())?,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let square_sums = shape
            .square_sets()
            .iter()
            .map(|set| {
                let mut word = [0u8; 16];
                let width = set.square_sum_bytes();
                word.get_mut(..width)
                    .ok_or(AkitaError::InvalidProof)?
                    .copy_from_slice(take(width)?);
                let sum = u128::from_le_bytes(word);
                if sum > set.cap() {
                    return Err(AkitaError::InvalidProof);
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>, _>>()?;
        shape.check_response_norm(&square_sums)?;
        Ok(Self {
            images,
            square_sums,
        })
    }
}

/// Exchange a projected-L2 level's message and decode it.
///
/// The prover passes its message, which is encoded here; the verifier passes
/// `None` and receives the message from the channel.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] on a masked channel, whose plain
/// exchange would publish the integers, or for a prover message that does not
/// encode in the shape's layout, before any transcript activity; and
/// [`AkitaError::InvalidProof`] when the received message has an image outside
/// its plan, a square sum above its cap or a response norm above `cap_Z2`,
/// after which the transcript is poisoned.
pub fn projected_l2_message<F, G>(
    grinding: &mut G,
    level: u32,
    shape: &ProjectedL2Shape,
    message: Option<&ProjectedL2Message>,
) -> Result<ProjectedL2Message, AkitaError>
where
    F: Field + CanonicalEncoding,
    G: GrindingReplay<State: PrivateProofChannel<F>>,
{
    let state = grinding.state_mut();
    if state.is_masked() {
        return Err(AkitaError::InvalidInput(
            "projected L2 norm check requires a clear channel".into(),
        ));
    }
    let mut bytes = match message {
        Some(message) => message.encode(shape)?,
        None => vec![0; shape.message_bytes()],
    };
    if bytes.len() != shape.message_bytes() {
        return Err(AkitaError::InvalidInput(
            "projected L2 message is not its shape's length".into(),
        ));
    }
    let len = u64::try_from(bytes.len())
        .map_err(|_| AkitaError::InvalidInput("projected L2 message length overflow".into()))?;
    state.context(ProtocolContextRecord::new(
        ProtocolSiteId {
            family: SITE_FAMILY_PROJECTED_L2,
            level,
            ..ProtocolSiteId::default()
        }
        .to_bytes(),
        ProtocolMessageKind::ProofAtoms as u32,
        len,
        len,
        0,
    ));
    state.exchange(&mut bytes)?;
    let decoded = ProjectedL2Message::decode(shape, &bytes);
    state.guard(decoded)
}

#[cfg(all(test, feature = "prover"))]
#[path = "projected_l2_sites/tests.rs"]
mod tests;
