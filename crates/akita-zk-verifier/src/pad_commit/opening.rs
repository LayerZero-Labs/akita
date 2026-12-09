use super::*;

/// Verify shape and absorb a compressed pad commitment via [`CommittedPadsView::receive`]
/// (matching [`jolt_zk::masking::ZkBackend::receive_pad_commitment`]).
///
/// # Errors
///
/// Returns [`ZkError::InvalidLayout`] if `layout` disagrees with `setup` or if
/// `commitment.payload.len() != COMPRESSED_PAYLOAD_LEN`.
pub fn receive_pad_commitment<F, T>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    commitment: AkitaZkPadCommitment<F>,
    transcript: &mut T,
) -> Result<CommittedPadsView<AkitaZkPadCommitment<F>>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: JoltTranscript,
{
    setup.validate_layout(layout)?;
    if commitment.payload.len() != COMPRESSED_PAYLOAD_LEN {
        return Err(ZkError::InvalidLayout {
            reason: "compressed pad commitment payload length mismatch",
        });
    }
    Ok(CommittedPadsView::receive(
        layout.clone(),
        commitment,
        transcript,
    ))
}

/// Read and absorb the 16-element [`PadPayload<F>`] from a NARG [`VerifierTranscript`]
/// via [`CommittedPadsView::receive_payload`] (matching [`jolt_zk::masking::MaskedGroupOpening`]).
pub fn receive_pad_payload<F, T>(
    setup: &PadCommitmentSetup<F>,
    layout: &PadLayout,
    transcript: &mut T,
) -> Result<CommittedPadsView<PadPayload<F>>, ZkError>
where
    F: Field + CanonicalEncoding,
    T: VerifierTranscript,
{
    setup.validate_layout(layout)?;
    CommittedPadsView::receive_payload(layout.clone(), COMPRESSED_PAYLOAD_LEN, transcript)
}
