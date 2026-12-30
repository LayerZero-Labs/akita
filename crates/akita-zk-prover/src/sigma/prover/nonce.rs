use super::*;

/// Private until the transport and all three caps succeed.
pub(super) struct Query {
    pub(super) nonce: [u8; 32],
    pub(super) label: Label,
}

impl Drop for Query {
    fn drop(&mut self) {
        self.nonce.zeroize();
        self.label.0.zeroize();
    }
}

pub(super) fn search<F: CanonicalEncoding + Encoding>(
    commitment: &[F],
    oracle: impl Fn(&[u8], &mut [u8]),
    rng: &mut impl RngCore,
) -> Result<Query, AkitaZkProverError> {
    let len = commitment.len() * F::NUM_BYTES;
    let mut candidate = Zeroizing::new(vec![0u8; len + 32]);
    let (prefix, _) = candidate.split_at_mut(len);
    for (dst, x) in prefix.chunks_exact_mut(F::NUM_BYTES).zip(commitment) {
        dst.copy_from_slice(x.encode().as_ref());
    }
    // With a fresh nonce, the random oracle's work bit is independent of
    // the commitment, witness and label. Only that bit controls the search.
    for _ in 0..MAX_ATTEMPT_NONCE_TRIALS {
        rng.fill_bytes(&mut candidate[len..]);
        let mut tape = ChallengeBytes([0; 24]);
        oracle(&candidate, &mut tape.0);
        let mut query = SigmaChallenge::from_challenge(&tape);
        tape.0.zeroize();
        if !query.pow_bit {
            let mut nonce = [0; 32];
            nonce.copy_from_slice(&candidate[len..]);
            return Ok(Query {
                nonce,
                label: query.label,
            });
        }
        query.label.0.zeroize();
        candidate[len..].zeroize();
    }
    Err(AkitaZkProverError::NonceSearchFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::Ring;
    use core::cell::Cell;
    use jolt_field::Prime64Offset59;

    #[test]
    fn work_gate_keeps_first_success_and_exhaustion_is_fatal() {
        let calls = Cell::new(0usize);
        let accepted_nonce = Cell::new([0u8; 32]);
        let oracle = |candidate: &[u8], out: &mut [u8]| {
            let i = calls.get();
            if i == 7 {
                accepted_nonce.set(candidate[candidate.len() - 32..].try_into().unwrap());
            }
            out.fill(i as u8);
            out[0] = u8::from(i < 7);
            calls.set(i + 1);
        };
        let mut rng = SecretRng::from_seed(&[7; 32]);
        let cm = [Prime64Offset59::from_u64(8); 32];
        let chosen = search(&cm, oracle, &mut rng).unwrap();
        assert_eq!(calls.get(), 8);
        assert_eq!(chosen.label.0, [7; 16]);
        assert_eq!(chosen.nonce, accepted_nonce.get());
        calls.set(0);
        let result = search(
            &cm,
            |_, out| {
                out[0] = 1;
                calls.set(calls.get() + 1);
            },
            &mut rng,
        );
        assert_eq!(calls.get(), 256);
        assert!(matches!(result, Err(AkitaZkProverError::NonceSearchFailed)));
        assert!(!AkitaZkProverError::NonceSearchFailed.is_rerunnable());
    }
}
