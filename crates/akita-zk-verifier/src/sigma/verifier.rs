use super::*;

/// Verified public Σ-protocol state returned by [`verify_sigma_transcript`].
#[derive(Clone, Debug)]
pub struct SigmaVerifierState<F: Field> {
    /// Compiled residual quadratic `Q_\mu` for the replayed `\rho`.
    pub quadratic: CompiledResidualQuadratic<F>,
    /// Replayed sparse challenge `c ∈ R_64` passing the 1-bit work gate `W = 0`.
    pub challenge: SparseChallenge,
}

/// Replay and verify the Fiat-Shamir transcript steps of the $\Sigma$-protocol
/// (`\rho`, PoW check, `cm(t_fm)`, 1-bit work gate `W = 0`, and challenge `c`)
/// over a [`CheckedTranscript`].
///
/// # Errors
///
/// Returns [`ZkError`] if `relation` or `message` has invalid shape, PoW fails,
/// `W != 0`, or challenge decoding fails.
pub fn verify_sigma_transcript<F, E, T, const D1: usize, const D2: usize, const N: usize>(
    relation: &ResidualRelation<E>,
    pad_setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    has_residual: bool,
    message: &SigmaProofMessage<F>,
    transcript: &mut T,
) -> Result<SigmaVerifierState<E>, ZkError>
where
    F: Field + CanonicalEncoding + Encoding,
    E: jolt_field::ExtField<F> + Encoding,
    T: FieldTranscript<E> + CheckedTranscript,
{
    if message.cm_t_fm.len() != D2 {
        return Err(ZkError::InvalidRelation {
            reason: "compressed cm(t_fm) payload length mismatch",
        });
    }

    // 1. Replay rho with PoW check.
    let ell = compute_aggregation_ell(relation, pad_setup.params().num_operand_pads)?;
    let rho_pow_bits = aggregation_rho_pow_bits(ell);
    transcript.append_bytes(SIGMA_TRANSCRIPT_DOMAIN);
    transcript
        .check_public_grind(rho_pow_bits, message.rho_pow_nonce)
        .map_err(|_| ZkError::TranscriptRejected)?;
    let rho = transcript
        .challenge_vector(ell)
        .map_err(|_| ZkError::ChallengeRejected)?;
    let quadratic = CompiledResidualQuadratic::compile(relation, pad_setup, has_residual, &rho)?;

    // 2. Absorb cm(t_fm) and attempt_nonce; verify 1-bit work gate W == 0 and decode c.
    transcript.append_values(&message.cm_t_fm);
    transcript.append(&message.attempt_nonce);
    let raw = transcript
        .challenge_vector(3)
        .map_err(|_| ZkError::ChallengeRejected)?;
    let [gate, left, right] = raw.as_slice() else {
        return Err(ZkError::ChallengeRejected);
    };
    if gate
        .encode()
        .as_ref()
        .first()
        .ok_or(ZkError::ChallengeRejected)?
        & 1
        != 0
    {
        return Err(ZkError::TranscriptRejected);
    }
    let c_seed = akita_zk_common::completion::seed_from_challenge_pair(left, right)
        .map_err(|_| ZkError::ChallengeRejected)?;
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
