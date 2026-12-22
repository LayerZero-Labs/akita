use super::*;

/// Verify shape and absorb a compressed pad commitment via [`CommittedPadsView::receive`]
/// (matching [`jolt_zk::masking::ZkBackend::receive_pad_commitment`]).
///
/// # Errors
///
/// Returns [`ZkError::InvalidLayout`] if `layout` disagrees with `setup` or if
/// `commitment.payload.len() != D2`.
pub fn receive_pad_commitment<F, E, T, const D1: usize, const D2: usize, const N: usize>(
    setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    layout: &PadLayout,
    commitment: AkitaZkPadCommitment<F>,
    transcript: &mut T,
) -> Result<CommittedPadsView<AkitaZkPadCommitment<F>>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: JoltTranscript,
{
    setup.validate_layout(layout)?;
    if commitment.payload.len() != D2 {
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

/// Read and absorb the 32-byte run salt and the `D2`-element [`PadPayload<F>`] from a NARG [`VerifierTranscript`]
/// via [`CommittedPadsView::receive_payload`] (matching [`jolt_zk::masking::MaskedGroupOpening`]).
pub fn receive_pad_payload<F, E, T, const D1: usize, const D2: usize, const N: usize>(
    setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    layout: &PadLayout,
    transcript: &mut T,
) -> Result<CommittedPadsView<PadPayload<F>>, ZkError>
where
    F: Field + CanonicalEncoding,
    T: VerifierTranscript,
{
    setup.validate_layout(layout)?;
    transcript
        .prover_message::<[u8; 32]>()
        .map_err(|_| ZkError::TranscriptRejected)?;
    CommittedPadsView::receive_payload(layout.clone(), D2, transcript)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Ext2, Prime64Offset59 as Base, Zero};

    #[test]
    fn q64_pad_commitment_requires_32_base_coefficients() {
        let layout = PadLayout::new(1, 0).unwrap();
        let setup =
            PadCommitmentSetup::<Base, Ext2<Base>, 64, 32, 4>::for_layout([0; 32], 256, 6, &layout)
                .unwrap();
        for len in [16, 31, 32, 33] {
            let cm = AkitaZkPadCommitment {
                run_salt: [0; 32],
                payload: alloc::vec![Base::zero(); len],
            };
            let mut transcript = akita_transcript::new_verifier_channel(b"q64 pad length", &[]);
            let received = receive_pad_commitment(&setup, &layout, cm, &mut transcript);
            assert_eq!(received.is_ok(), len == 32);
        }
    }
}
