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
    nu_prod: usize,
    v_prod: F,
    pow_bits: u32,
    proof: &ProductSumcheckProof<F>,
    transcript: &mut T,
) -> Result<ProductSumcheckVerification<F>, AkitaError>
where
    F: Field + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
{
    if nu_prod > MAX_PRODUCT_SUMCHECK_VARS {
        return Err(AkitaError::InvalidSetup(format!(
            "product sumcheck nu_prod {nu_prod} exceeds max {MAX_PRODUCT_SUMCHECK_VARS}"
        )));
    }
    let SingleReduction {
        challenges: r_prod,
        output_claim: cur_claim,
    } = replay_whiteout_rounds(
        transcript,
        nu_prod,
        v_prod,
        pow_bits,
        &proof.round_polys,
        &proof.round_nonces,
    )?;

    transcript.append_values(&[proof.v_u, proof.v_w]);
    if proof.v_u * proof.v_w != cur_claim {
        return Err(AkitaError::InvalidProof);
    }

    Ok(ProductSumcheckVerification {
        r_prod,
        v_u: proof.v_u,
        v_w: proof.v_w,
    })
}
