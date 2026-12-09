use super::*;

/// Prove `sum_{j=0}^{2^num_vars - 1} mu_j * (X_j * Y_j - Z_j) = claim` via an
/// `a`-round degree-2 sumcheck with per-round PoW grinding (`pow_bits`).
///
/// Inputs `mu`, `x`, `y`, `z` must have equal length `<= 2^num_vars` (zero-padded
/// to `2^num_vars`). Returns the proof and its terminal affine claims `(r_prod, u_eval, w_eval, v_eval)`.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on shape violation, [`AkitaError::InvalidInput`]
/// if the witness contradicts `claim`, or [`AkitaError::InvalidProof`] on transcript failure.
#[allow(clippy::too_many_arguments)]
pub fn prove_product_sumcheck<F, T>(
    num_vars: usize,
    mu: &[F],
    x: &[F],
    y: &[F],
    z: &[F],
    claim: F,
    pow_bits: u32,
    transcript: &mut T,
) -> Result<(ProductSumcheckProof<F>, ProductSumcheckVerification<F>), AkitaError>
where
    F: Field + CanonicalEncoding + Encoding,
    T: FieldTranscript<F> + ProverTranscript,
{
    if num_vars > MAX_PRODUCT_SUMCHECK_VARS {
        return Err(AkitaError::InvalidSetup(format!(
            "product sumcheck num_vars {num_vars} exceeds max {MAX_PRODUCT_SUMCHECK_VARS}"
        )));
    }
    let domain = 1usize << num_vars;
    if mu.len() != x.len() || x.len() != y.len() || y.len() != z.len() || x.len() > domain {
        return Err(AkitaError::InvalidSize {
            expected: domain,
            actual: x.len(),
        });
    }

    use crate::secret::{wipe_fields, SecretFields};

    // Fold mu into U_j = mu_j * X_j and V_j = mu_j * Z_j so U*W - V has degree 2.
    let mut u = SecretFields::new(vec![F::zero(); domain]);
    let mut w = SecretFields::new(vec![F::zero(); domain]);
    let mut v = SecretFields::new(vec![F::zero(); domain]);
    for i in 0..x.len() {
        u[i] = mu[i] * x[i];
        w[i] = y[i];
        v[i] = mu[i] * z[i];
    }

    let check_sum = (0..domain).fold(F::zero(), |acc, i| acc + u[i] * w[i] - v[i]);
    if check_sum != claim {
        return Err(AkitaError::InvalidInput(
            "product sumcheck witness does not match input claim".into(),
        ));
    }

    transcript.append_values(&[claim]);

    let mut cur_claim = claim;
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut round_nonces = Vec::with_capacity(num_vars);
    let mut r_prod = Vec::with_capacity(num_vars);

    for _round in 0..num_vars {
        let half = u.len() / 2;
        let mut c0 = F::zero();
        let mut g1 = F::zero();
        let mut c2 = F::zero();
        for i in 0..half {
            let u0 = u[2 * i];
            let u1 = u[2 * i + 1];
            let w0 = w[2 * i];
            let w1 = w[2 * i + 1];
            let v0 = v[2 * i];
            let v1 = v[2 * i + 1];
            c0 += u0 * w0 - v0;
            g1 += u1 * w1 - v1;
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
            v[i] = v[2 * i] + r_k * (v[2 * i + 1] - v[2 * i]);
        }
        for values in [&mut u, &mut w, &mut v] {
            wipe_fields(&mut values[half..]);
            values.truncate(half);
        }
    }

    let u_eval = u[0];
    let w_eval = w[0];
    let v_eval = v[0];
    debug_assert_eq!(u_eval * w_eval - v_eval, cur_claim);
    transcript.append_values(&[u_eval, w_eval, v_eval]);

    let proof = ProductSumcheckProof {
        round_polys,
        round_nonces,
        u_eval,
        w_eval,
        v_eval,
    };
    let verification = ProductSumcheckVerification {
        r_prod,
        u_eval,
        w_eval,
        v_eval,
    };
    Ok((proof, verification))
}
