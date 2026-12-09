use super::*;

/// Verify the degree-2 product sumcheck proof over a [`CheckedTranscript`].
///
/// Rejects [`jolt_transcript::ShapeTranscript`] at compile time:
///
/// ```compile_fail,E0277
/// use akita_zk_common::sumcheck::ProductSumcheckProof;
/// use akita_zk_verifier::sumcheck::verify_product_sumcheck;
/// use jolt_field::{Prime128Offset6A23801F as F, Zero};
/// use jolt_transcript::{Keccak, ShapeTranscript};
///
/// fn reject_shape(proof: &ProductSumcheckProof<F>, tr: &mut ShapeTranscript<Keccak>) {
///     let _ = verify_product_sumcheck(2, F::zero(), 2, proof, tr);
/// }
/// ```
///
/// # Errors
///
/// Returns [`AkitaError::InvalidProof`] on round-count mismatch, PoW verification
/// failure, transcript error, or terminal identity failure.
pub fn verify_product_sumcheck<F, T>(
    num_vars: usize,
    claim: F,
    pow_bits: u32,
    proof: &ProductSumcheckProof<F>,
    transcript: &mut T,
) -> Result<ProductSumcheckVerification<F>, AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
{
    if num_vars > MAX_PRODUCT_SUMCHECK_VARS {
        return Err(AkitaError::InvalidSetup(format!(
            "product sumcheck num_vars {num_vars} exceeds max {MAX_PRODUCT_SUMCHECK_VARS}"
        )));
    }
    if proof.round_polys.len() != num_vars || proof.round_nonces.len() != num_vars {
        return Err(AkitaError::InvalidProof);
    }

    transcript.append_values(&[claim]);

    let mut cur_claim = claim;
    let mut r_prod = Vec::with_capacity(num_vars);
    for round in 0..num_vars {
        let coeffs = proof.round_polys[round];
        transcript.append_values(&coeffs);
        transcript
            .check_public_grind(pow_bits, proof.round_nonces[round])
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript
            .challenge()
            .map_err(|_| AkitaError::InvalidProof)?;
        cur_claim = eval_deg2_compressed(cur_claim, coeffs, r_k);
        r_prod.push(r_k);
    }

    transcript.append_values(&[proof.u_eval, proof.w_eval, proof.v_eval]);
    if proof.u_eval * proof.w_eval - proof.v_eval != cur_claim {
        return Err(AkitaError::InvalidProof);
    }

    Ok(ProductSumcheckVerification {
        r_prod,
        u_eval: proof.u_eval,
        w_eval: proof.w_eval,
        v_eval: proof.v_eval,
    })
}
