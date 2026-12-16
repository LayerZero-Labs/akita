use super::*;

/// Prove `sum_{j=0}^{2^nu_prod - 1} mu_j * X_j * Y_j = v_prod` via an
/// `nu_prod`-round degree-2 sumcheck with per-round PoW grinding (`pow_bits`).
///
/// Inputs `mu`, `x`, `y` must have equal length `<= 2^nu_prod` (zero-padded
/// to `2^nu_prod`). Returns the proof and its terminal affine claims `(r_prod, v_u, v_w)`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on shape violation, [`AkitaError::InvalidInput`]
/// if the witness contradicts `v_prod`, or [`AkitaError::InvalidProof`] on transcript failure.
pub fn prove_product_sumcheck<F, T>(
    nu_prod: usize,
    mu: &[F],
    x: &[F],
    y: &[F],
    v_prod: F,
    pow_bits: u32,
    transcript: &mut T,
) -> Result<(ProductSumcheckProof<F>, ProductSumcheckVerification<F>), AkitaError>
where
    F: Field + Encoding,
    T: FieldTranscript<F> + ProverTranscript,
{
    if nu_prod > MAX_PRODUCT_SUMCHECK_VARS {
        return Err(AkitaError::InvalidSetup(format!(
            "product sumcheck nu_prod {nu_prod} exceeds max {MAX_PRODUCT_SUMCHECK_VARS}"
        )));
    }
    let domain = 1usize << nu_prod;
    if mu.len() != x.len() || x.len() != y.len() || x.len() > domain {
        return Err(AkitaError::InvalidSize {
            expected: domain,
            actual: x.len(),
        });
    }

    use crate::secret::{wipe_fields, SecretFields};

    // Fold mu into U_j = mu_j * X_j so U * W has degree 2.
    let mut u = SecretFields::new(vec![F::zero(); domain]);
    let mut w = SecretFields::new(vec![F::zero(); domain]);
    for i in 0..x.len() {
        u[i] = mu[i] * x[i];
        w[i] = y[i];
    }

    let check_sum = (0..domain).fold(F::zero(), |acc, i| acc + u[i] * w[i]);
    if check_sum != v_prod {
        return Err(AkitaError::InvalidInput(
            "product sumcheck witness does not match input claim".into(),
        ));
    }

    transcript.append_values(&[v_prod]);

    let mut cur_claim = v_prod;
    let mut round_polys = Vec::with_capacity(nu_prod);
    let mut round_nonces = Vec::with_capacity(nu_prod);
    let mut r_prod = Vec::with_capacity(nu_prod);

    for _round in 0..nu_prod {
        let half = u.len() / 2;
        let mut c0 = F::zero();
        let mut g1 = F::zero();
        let mut c2 = F::zero();
        for i in 0..half {
            let u0 = u[2 * i];
            let u1 = u[2 * i + 1];
            let w0 = w[2 * i];
            let w1 = w[2 * i + 1];

            c0 += u0 * w0;
            g1 += u1 * w1;
            c2 += (u1 - u0) * (w1 - w0);
        }
        if c0 + g1 != cur_claim {
            return Err(AkitaError::InvalidInput(
                "product sumcheck round polynomial disagrees with running claim".into(),
            ));
        }

        let coeffs = [c0, c2];
        transcript.append_values(&coeffs);
        let nonce = transcript
            .public_grind(pow_bits)
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript
            .challenge()
            .map_err(|_| AkitaError::InvalidProof)?;

        cur_claim = eval_deg2_compressed(cur_claim, coeffs, r_k);
        round_polys.push(coeffs);
        round_nonces.push(nonce);
        r_prod.push(r_k);

        for i in 0..half {
            u[i] = u[2 * i] + r_k * (u[2 * i + 1] - u[2 * i]);
            w[i] = w[2 * i] + r_k * (w[2 * i + 1] - w[2 * i]);
        }
        for values in [&mut u, &mut w] {
            wipe_fields(&mut values[half..]);
            values.truncate(half);
        }
    }

    let v_u = u[0];
    let v_w = w[0];
    debug_assert_eq!(v_u * v_w, cur_claim);
    transcript.append_values(&[v_u, v_w]);

    let proof = ProductSumcheckProof {
        round_polys,
        round_nonces,
        v_u,
        v_w,
    };
    let verification = ProductSumcheckVerification { r_prod, v_u, v_w };
    Ok((proof, verification))
}
