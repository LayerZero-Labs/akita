use super::*;

/// Public challenge state returned by [`verify_sigma_transcript`].
#[derive(Clone, Debug)]
pub struct SigmaVerifierState<F: Field> {
    /// Compiled residual quadratic `Q_\mu` for the replayed `\rho`.
    pub quadratic: CompiledResidualQuadratic<F>,
    /// Checked challenge lift `c ∈ R_64` passing the 1-bit work gate `W = 0`.
    pub lift: ChallengeLift,
}

/// Replay and verify the Fiat-Shamir transcript steps of the $\Sigma$-protocol
/// (`\rho`, PoW check, `cm(t_fm)`, 1-bit work gate `W = 0`, and challenge `c`)
/// over a [`CheckedTranscript`].
///
/// It first binds the statement with
/// [`akita_zk_common::absorb_sigma_statement`]: the pad setup seed, σ from
/// `params`, `pad_payload` and `residual`, which is present exactly when the
/// relation has a cut-level residual. This checks only the transcript
/// prefix. The response still needs a completion proof.
///
/// # Errors
///
/// Returns [`ZkError`] if `relation` or `message` has invalid shape, PoW fails,
/// `W != 0`, or challenge decoding fails.
pub fn verify_sigma_transcript<F, E, T, const D1: usize, const D2: usize, const N: usize>(
    relation: &ResidualRelation<E>,
    pad_setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    params: &SigmaParams,
    pad_payload: &[F],
    residual: Option<&ResidualCommitment<F, E>>,
    message: &SigmaProofMessage<F>,
    transcript: &mut T,
) -> Result<SigmaVerifierState<E>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    E: jolt_field::ExtField<F> + Encoding,
    T: FieldTranscript<E> + FieldTranscript<ChallengeBytes<24>> + CheckedTranscript,
{
    if message.cm_t_fm.len() != D2 {
        return Err(ZkError::InvalidRelation {
            reason: "compressed cm(t_fm) payload length mismatch",
        });
    }

    // 1. Replay rho with PoW check.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    absorb_sigma_statement::<F, E>(
        transcript,
        &pad_setup.seed(),
        params.sigma(),
        pad_payload,
        residual,
    );
    transcript
        .check_public_grind(rho_pow_bits, message.rho_pow_nonce)
        .map_err(|_| ZkError::TranscriptRejected)?;
    let rho = FieldTranscript::<E>::challenge_vector(transcript, ell)
        .map_err(|_| ZkError::ChallengeRejected)?;
    let quadratic =
        CompiledResidualQuadratic::compile(relation, pad_setup, residual.is_some(), &rho)?;

    // 2. Absorb cm(t_fm) and attempt_nonce; verify 1-bit work gate W == 0 and decode c.
    transcript.append_values(&message.cm_t_fm);
    transcript.append(&message.attempt_nonce);
    let bytes = FieldTranscript::<ChallengeBytes<24>>::challenge(transcript)
        .map_err(|_| ZkError::ChallengeRejected)?;
    let challenge = SigmaChallenge::from_challenge(&bytes);
    if challenge.pow_bit {
        return Err(ZkError::TranscriptRejected);
    }
    let lift = ChallengeLift::decode(&challenge.label, &message.lift)?;
    transcript.append(&message.lift);
    Ok(SigmaVerifierState { quadratic, lift })
}
