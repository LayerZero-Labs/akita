//! Proof-stream grammar of the projected L2 norm check's messages (#538).
//!
//! A projected-L2 level absorbs one message after its seeds: every part's
//! packed image, then every square sum at its fixed width, in shape order,
//! then on a shifted level every plane's linear sum at its fixed width. A
//! level with a shift or a flip bit first absorbs its shift message, after
//! the successor witness's binding and before the seeds: the response shift
//! `T` at its fixed width, then the successor's inner-image shift `T_T` as
//! one canonical field element, then the compression flip bit `f` as one
//! byte, `0` or `1`, each only on a level that has it. A level that shifts
//! its opening digits absorbs `T_E`, one canonical field element, right after
//! its opening payload (`specs/projected-l2-norm-check.md`, Protocol: shifts
//! and flip bits). `T_E` and `T_T` take any canonical value: they enter the
//! relation only modulo `q`. Signed values are two's complement,
//! little-endian.

use crate::GrindingReplay;
use akita_error::AkitaError;
use akita_params::{signed_value_bytes, ProjectedL2Shape, ShiftedResponseSums};
use akita_projection::ProjectionImage;
use akita_transcript::{
    PrivateProofChannel, ProofChannel, ProtocolContextRecord, ProtocolMessageKind, ProtocolSiteId,
    SITE_FAMILY_PROJECTED_L2,
};
use jolt_field::{CanonicalEncoding, Field};

/// The stage of a level's shift message within its projected-L2 sites; the
/// level's later message keeps stage 0.
const SHIFT_MESSAGE_STAGE: u32 = 1;

/// The stage of a level's opening shift `T_E` within its projected-L2 sites.
const OPENING_SHIFT_STAGE: u32 = 2;

/// The values of a projected-L2 level's shift message, each present exactly
/// when the level's shape has it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProjectedL2Shifts<F> {
    /// `T`, the response shift.
    pub response: Option<i128>,
    /// `T_T`, the shift of the successor's inner-image digits, which this
    /// level's binding fixes.
    pub successor_inner_image: Option<F>,
    /// `f`, the compression flip bit.
    pub compression_flip: Option<bool>,
}

impl<F> ProjectedL2Shifts<F> {
    /// Whether these values are the ones `shape` sends.
    #[must_use]
    pub fn match_shape(&self, shape: &ProjectedL2Shape) -> bool {
        self.response.is_some() == shape.response_shift().is_some()
            && self.successor_inner_image.is_some() == shape.successor_inner_image_shift()
            && self.compression_flip.is_some() == shape.compression_flip()
    }
}

/// The values of one projected-L2 message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Message {
    /// One image per part.
    pub images: Vec<ProjectionImage>,
    /// One exact square sum per square set.
    pub square_sums: Vec<u128>,
    /// On a shifted level, one linear sum `L_k` per response plane: the sum
    /// of the plane's digits. Empty on a level that shifts nothing.
    pub linear_sums: Vec<i128>,
}

/// Append `value` in two's complement, little-endian, in `width` bytes.
fn push_signed(bytes: &mut Vec<u8>, value: i128, width: usize) -> Result<(), AkitaError> {
    let fits = width >= 16 || {
        let bits = 8 * width as u32;
        bits > 0 && value >= -(1i128 << (bits - 1)) && value < (1i128 << (bits - 1))
    };
    let le = value.to_le_bytes();
    match le.get(..width) {
        Some(head) if fits => {
            bytes.extend_from_slice(head);
            Ok(())
        }
        _ => Err(AkitaError::InvalidInput(
            "a projected L2 signed value exceeds its width".into(),
        )),
    }
}

/// Read a two's complement, little-endian value of `bytes.len() ≤ 16` bytes.
fn read_signed(bytes: &[u8]) -> Result<i128, AkitaError> {
    let negative = bytes.last().is_some_and(|&top| top & 0x80 != 0);
    let mut word = [if negative { 0xff } else { 0 }; 16];
    word.get_mut(..bytes.len())
        .ok_or(AkitaError::InvalidProof)?
        .copy_from_slice(bytes);
    Ok(i128::from_le_bytes(word))
}

impl ProjectedL2Message {
    /// The linear sums with the level's shift, as the shifted response-norm
    /// check reads them; `None` on a level that shifts nothing.
    fn shifted_sums(
        &self,
        shape: &ProjectedL2Shape,
        shift: Option<i128>,
    ) -> Result<Option<ShiftedResponseSums<'_>>, AkitaError> {
        match (shape.response_shift(), shift) {
            (None, None) if self.linear_sums.is_empty() => Ok(None),
            (Some(response), Some(shift))
                if self.linear_sums.len() == response.linear_sum_bounds().len() =>
            {
                Ok(Some(ShiftedResponseSums {
                    shift,
                    linear_sums: &self.linear_sums,
                }))
            }
            _ => Err(AkitaError::InvalidInput(
                "projected L2 linear sums or shift do not match the level's shift".into(),
            )),
        }
    }

    /// Encode the message in the level's fixed layout; `shift` is the
    /// level's response shift `T`, `None` on a level that shifts nothing.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidInput`] when the message does not match
    /// the shape's part, square-set and plane counts or its shift, an image
    /// fails its plan, a square sum exceeds its cap, or the sums fail the
    /// response-norm check ([`ProjectedL2Shape::check_response_norm`]):
    /// every check the receiver applies, so a prover message fails here,
    /// before the transcript absorbs it.
    pub fn encode(
        &self,
        shape: &ProjectedL2Shape,
        shift: Option<i128>,
    ) -> Result<Vec<u8>, AkitaError> {
        if self.images.len() != shape.parts().len()
            || self.square_sums.len() != shape.square_sets().len()
        {
            return Err(AkitaError::InvalidInput(
                "projected L2 message does not match its shape".into(),
            ));
        }
        let shifted = self.shifted_sums(shape, shift)?;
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
        if let Some(response) = shape.response_shift() {
            for (&sum, &bound) in self.linear_sums.iter().zip(response.linear_sum_bounds()) {
                push_signed(&mut bytes, sum, signed_value_bytes(bound))?;
            }
        }
        shape
            .check_response_norm(&self.square_sums, shifted)
            .map_err(|error| match error {
                AkitaError::InvalidProof => AkitaError::InvalidInput(
                    "projected L2 sums fail the response-norm check".into(),
                ),
                other => other,
            })?;
        Ok(bytes)
    }

    /// Decode a received message, checking every image against its plan,
    /// every square sum against its cap, and the response-norm check
    /// ([`ProjectedL2Shape::check_response_norm`]) with the level's shift.
    fn decode(
        shape: &ProjectedL2Shape,
        bytes: &[u8],
        shift: Option<i128>,
    ) -> Result<Self, AkitaError> {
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
        let linear_sums = shape
            .response_shift()
            .map(|response| {
                response
                    .linear_sum_bounds()
                    .iter()
                    .map(|&bound| read_signed(take(signed_value_bytes(bound))?))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let message = Self {
            images,
            square_sums,
            linear_sums,
        };
        shape.check_response_norm(&message.square_sums, message.shifted_sums(shape, shift)?)?;
        Ok(message)
    }
}

/// Exchange a projected-L2 level's shift message and decode it; a level
/// with no shift and no flip bit exchanges nothing and returns the empty
/// values.
///
/// The prover passes its values, which are encoded here; the verifier passes
/// `None` and receives them from the channel.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] on a masked channel, for prover
/// values that do not match the shape's shifts, or a response shift above
/// `T_max`, before any transcript activity; and [`AkitaError::InvalidProof`]
/// when the received response shift fails the shift check `|T| ≤ T_max`,
/// `T_T` is not canonical, or the flip byte is neither `0` nor `1`, after
/// which the transcript is poisoned.
pub fn projected_l2_shifts<F, G>(
    grinding: &mut G,
    level: u32,
    shape: &ProjectedL2Shape,
    shifts: Option<&ProjectedL2Shifts<F>>,
) -> Result<ProjectedL2Shifts<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    G: GrindingReplay<State: PrivateProofChannel<F>>,
{
    if shifts.is_some_and(|shifts| !shifts.match_shape(shape)) {
        return Err(AkitaError::InvalidInput(
            "projected L2 shifts do not match the level's shifts".into(),
        ));
    }
    if !shape.has_shift_message() {
        return Ok(ProjectedL2Shifts::default());
    }
    let width = shape.shift_message_bytes(F::NUM_BYTES);
    let response_width = shape
        .response_shift()
        .map_or(0, |response| response.shift_bytes());
    let mut bytes = Vec::with_capacity(width);
    match shifts {
        Some(shifts) => {
            if let (Some(response), Some(shift)) = (shape.response_shift(), shifts.response) {
                response.check_shift(shift).map_err(|_| {
                    AkitaError::InvalidInput("projected L2 shift above T_max".into())
                })?;
                push_signed(&mut bytes, shift, response_width)?;
            }
            if let Some(shift) = shifts.successor_inner_image {
                bytes.extend_from_slice(&shift.to_bytes_le_vec());
            }
            if let Some(flip) = shifts.compression_flip {
                bytes.push(u8::from(flip));
            }
        }
        None => bytes.resize(width, 0),
    }
    exchange_checked(grinding, level, SHIFT_MESSAGE_STAGE, bytes, |bytes| {
        decode_shifts(shape, response_width, bytes)
    })
}

/// Exchange a projected-L2 level's opening shift `T_E` right after its
/// opening payload; a level that does not shift its opening digits
/// (`shifts_opening`, [`ProjectedL2Shape::opening_shift`]) exchanges nothing
/// and returns `None`.
///
/// The prover passes its shift; the verifier passes `None` and receives it.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] on a masked channel or for a prover
/// shift the shape does not send, before any transcript activity; and
/// [`AkitaError::InvalidProof`] for a non-canonical element, after which the
/// transcript is poisoned.
pub fn projected_l2_opening_shift<F, G>(
    grinding: &mut G,
    level: u32,
    shifts_opening: bool,
    shift: Option<F>,
) -> Result<Option<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    G: GrindingReplay<State: PrivateProofChannel<F>>,
{
    if !shifts_opening {
        return match shift {
            Some(_) => Err(AkitaError::InvalidInput(
                "an opening shift on a level that does not shift its opening digits".into(),
            )),
            None => Ok(None),
        };
    }
    let bytes = shift.map_or_else(|| vec![0; F::NUM_BYTES], |shift| shift.to_bytes_le_vec());
    exchange_checked(grinding, level, OPENING_SHIFT_STAGE, bytes, |bytes| {
        F::from_bytes_le_checked(bytes)
            .map(Some)
            .ok_or(AkitaError::InvalidProof)
    })
}

/// Exchange `bytes` at the level's projected-L2 site `stage` on a clear
/// channel and decode them; a decoding failure poisons the transcript.
fn exchange_checked<F, G, T>(
    grinding: &mut G,
    level: u32,
    stage: u32,
    mut bytes: Vec<u8>,
    decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
) -> Result<T, AkitaError>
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
    let len = u64::try_from(bytes.len())
        .map_err(|_| AkitaError::InvalidInput("projected L2 shift length overflow".into()))?;
    state.context(ProtocolContextRecord::new(
        ProtocolSiteId {
            family: SITE_FAMILY_PROJECTED_L2,
            level,
            stage,
            ..ProtocolSiteId::default()
        }
        .to_bytes(),
        ProtocolMessageKind::ProofAtoms as u32,
        len,
        len,
        0,
    ));
    state.exchange(&mut bytes)?;
    let decoded = decode(&bytes);
    state.guard(decoded)
}

/// The values of a received shift message whose response shift takes its
/// first `response_width` bytes.
fn decode_shifts<F: CanonicalEncoding>(
    shape: &ProjectedL2Shape,
    response_width: usize,
    bytes: &[u8],
) -> Result<ProjectedL2Shifts<F>, AkitaError> {
    let (response_bytes, rest) = bytes
        .split_at_checked(response_width)
        .ok_or(AkitaError::InvalidProof)?;
    let response = shape
        .response_shift()
        .map(|response| {
            let shift = read_signed(response_bytes)?;
            response.check_shift(shift)?;
            Ok::<_, AkitaError>(shift)
        })
        .transpose()?;
    let inner_width = if shape.successor_inner_image_shift() {
        F::NUM_BYTES
    } else {
        0
    };
    let (inner_bytes, flip_bytes) = rest
        .split_at_checked(inner_width)
        .ok_or(AkitaError::InvalidProof)?;
    let successor_inner_image = shape
        .successor_inner_image_shift()
        .then(|| F::from_bytes_le_checked(inner_bytes).ok_or(AkitaError::InvalidProof))
        .transpose()?;
    let compression_flip = match (shape.compression_flip(), flip_bytes) {
        (false, []) => None,
        (true, [0]) => Some(false),
        (true, [1]) => Some(true),
        _ => return Err(AkitaError::InvalidProof),
    };
    Ok(ProjectedL2Shifts {
        response,
        successor_inner_image,
        compression_flip,
    })
}

/// Exchange a projected-L2 level's message and decode it.
///
/// The prover passes its message, which is encoded here; the verifier passes
/// `None` and receives the message from the channel. `shift` is the level's
/// response shift ([`projected_l2_shifts`]), `None` on a level that shifts
/// nothing.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] on a masked channel, whose plain
/// exchange would publish the integers, or for a prover message that does not
/// encode in the shape's layout, before any transcript activity; and
/// [`AkitaError::InvalidProof`] when the received message has an image outside
/// its plan, a square sum above its cap or sums that fail the response-norm
/// check, after which the transcript is poisoned.
pub fn projected_l2_message<F, G>(
    grinding: &mut G,
    level: u32,
    shape: &ProjectedL2Shape,
    shift: Option<i128>,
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
        Some(message) => message.encode(shape, shift)?,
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
    let decoded = ProjectedL2Message::decode(shape, &bytes, shift);
    state.guard(decoded)
}

#[cfg(all(test, feature = "prover"))]
#[path = "projected_l2_sites/tests.rs"]
mod tests;
