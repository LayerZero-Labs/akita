use super::*;

/// Verified public Σ-protocol state returned by [`verify_sigma_transcript`].
#[derive(Clone, Debug)]
pub struct SigmaVerifierState<F: Field + CanonicalEncoding> {
    /// Compiled residual quadratic `Q_\mu` for the replayed `\rho`.
    pub quadratic: CompiledResidualQuadratic<F>,
    /// Replayed sparse challenge `c ∈ R_64` passing the 1-bit work gate `W = 0`.
    pub challenge: SparseChallenge,
}

/// Replay and verify the Fiat-Shamir transcript steps of the $\Sigma$-protocol
/// (`\rho`, PoW check, `cm(t_D)`, 1-bit work gate `W = 0`, and challenge `c`)
/// over a [`CheckedTranscript`].
///
/// # Errors
///
/// Returns [`ZkError`] if `relation` or `message` has invalid shape, PoW fails,
/// `W != 0`, or challenge decoding fails.
pub fn verify_sigma_transcript<F, T>(
    relation: &ResidualRelation<F>,
    pad_setup: &PadCommitmentSetup<F>,
    has_anchor: bool,
    message: &SigmaProofMessage<F>,
    transcript: &mut T,
) -> Result<SigmaVerifierState<F>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
{
    if message.cm_t_d.len() != COMPRESSED_PAYLOAD_LEN {
        return Err(ZkError::InvalidRelation {
            reason: "compressed cm(t_D) payload length mismatch",
        });
    }

    // 1. Replay rho with PoW check.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    transcript
        .check_public_grind(rho_pow_bits, message.rho_pow_nonce)
        .map_err(|_| ZkError::TranscriptRejected)?;
    let rho = transcript
        .challenge_vector(ell)
        .map_err(|_| ZkError::ChallengeRejected)?;
    let quadratic = CompiledResidualQuadratic::compile(relation, pad_setup, has_anchor, &rho)?;

    // 2. Absorb cm(t_D) and attempt_nonce; verify 1-bit work gate W == 0 and decode c.
    transcript.append_values(&message.cm_t_d);
    transcript.append(&message.attempt_nonce);
    let raw = transcript
        .challenge_vector(3)
        .map_err(|_| ZkError::ChallengeRejected)?;
    if (raw[0].encode().as_ref()[0] & 1) != 0 {
        return Err(ZkError::TranscriptRejected);
    }
    let mut c_seed = [0u8; 32];
    c_seed[..16].copy_from_slice(raw[1].encode().as_ref());
    c_seed[16..].copy_from_slice(raw[2].encode().as_ref());
    let challenges = sample_indexed_challenges_from_seed(
        &c_seed,
        CHALLENGE_RING_DIM,
        1,
        &D64_SELECTIVE_L2_CHALLENGE_CONFIG,
        Some(OperatorNormRejection::D64_SELECTIVE_L2),
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let challenge = challenges
        .into_iter()
        .next()
        .ok_or(ZkError::ChallengeRejected)?;

    Ok(SigmaVerifierState {
        quadratic,
        challenge,
    })
}
