use super::*;

/// Verify the single fused `nu`-round degree-3 sumcheck over a [`CheckedTranscript`].
///
/// Replays all `nu` rounds, evaluates `(Pi^T lambda)(r_z)` via
/// [`akita_projection::eval_transpose_at_point`], adds the `O(nu)` canonical
/// zero-padding terms to `eval_linear_weights(r_z, r_aux)`, verifies the
/// terminal identity, and returns the two terminal opening claims `(r_z, v_z)`
/// and `(r_aux, v_aux)`.
///
/// Rejects [`jolt_transcript::ShapeTranscript`] at compile time:
///
/// ```compile_fail,E0277
/// use akita_zk_common::{FusedSumcheckInstance, FusedSumcheckProof};
/// use akita_zk_verifier::verify_fused_sumcheck;
/// use jolt_field::{Prime128Offset6A23801F as F, Zero};
/// use jolt_transcript::{Keccak, ShapeTranscript};
///
/// fn reject_shape(
///     inst: &FusedSumcheckInstance<F>,
///     proof: &FusedSumcheckProof<F>,
///     tr: &mut ShapeTranscript<Keccak>,
/// ) {
///     let _ = verify_fused_sumcheck(inst, proof, tr, |_, _| Ok((F::zero(), F::zero())));
/// }
/// ```
///
/// # Errors
///
/// Returns [`AkitaError::InvalidProof`] on proof shape mismatch, PoW failure,
/// transcript error, or terminal identity failure.
pub fn verify_fused_sumcheck<F, T, E>(
    instance: &FusedSumcheckInstance<F>,
    proof: &FusedSumcheckProof<F>,
    transcript: &mut T,
    eval_linear_weights: E,
) -> Result<FusedSumcheckVerification<F>, AkitaError>
where
    F: Field + Encoding + 'static,
    T: FieldTranscript<F> + CheckedTranscript,
    E: FnOnce(&[F], &[F]) -> Result<(F, F), AkitaError> + Send,
{
    instance.validate()?;
    let nu_z = instance.nu_z();
    let nu_aux = instance.nu_aux;
    let nu = instance.nu();

    if proof.round_polys.len() != nu || proof.round_nonces.len() != nu {
        return Err(AkitaError::InvalidProof);
    }

    let initial_claim = instance.input_claim();
    transcript.append_values(&[initial_claim]);

    let mut cur_claim = initial_claim;
    let mut r_full = Vec::with_capacity(nu);
    for round in 0..nu {
        let coeffs = proof.round_polys[round];
        transcript.append_values(&coeffs);
        transcript
            .check_public_grind(instance.pow_bits_per_round, proof.round_nonces[round])
            .map_err(|_| AkitaError::InvalidProof)?;
        let r_k = transcript
            .challenge()
            .map_err(|_| AkitaError::InvalidProof)?;
        cur_claim = eval_deg3_compressed(cur_claim, coeffs, r_k);
        r_full.push(r_k);
    }

    transcript.append_values(&[proof.v_z, proof.v_aux]);

    let r_z = &r_full[..nu_z];
    let r_aux = &r_full[..nu_aux];

    let z_hi_factor = r_full[nu_z..]
        .iter()
        .fold(F::one(), |acc, &rk| acc * (F::one() - rk));
    let aux_hi_factor = r_full[nu_aux..]
        .iter()
        .fold(F::one(), |acc, &rk| acc * (F::one() - rk));

    let z_tilde = z_hi_factor * proof.v_z;
    let aux_tilde = aux_hi_factor * proof.v_aux;

    let projection = || {
        eval_transpose_at_point(
            &instance.projection_plan,
            instance.seed_pi,
            &instance.lambda,
            r_z,
        )
    };
    let linear = || eval_linear_weights(r_z, r_aux);
    #[cfg(feature = "parallel")]
    let (linear, projection) = if rayon::current_num_threads() > 1 {
        // The first closure runs on this thread, where the verifier records timings.
        rayon::join(linear, projection)
    } else {
        (linear(), projection())
    };
    #[cfg(not(feature = "parallel"))]
    let (linear, projection) = (linear(), projection());
    let pi_tilde = z_hi_factor * projection?;
    let (a_z_lin_at_rz, a_aux_lin_at_raux) = linear?;
    let a_z_pad = (F::one() - instance.tau_grp)
        * eval_suffix_eq_mle(nu_z, instance.active_z_len, &instance.tau_pad[..nu_z], r_z);
    let a_aux_pad = instance.tau_grp
        * eval_suffix_eq_mle(
            nu_aux,
            instance.active_aux_len,
            &instance.tau_pad[..nu_aux],
            r_aux,
        );

    let a_z_tilde = z_hi_factor * (a_z_lin_at_rz + a_z_pad);
    let a_aux_tilde = aux_hi_factor * (a_aux_lin_at_raux + a_aux_pad);
    let eq_aux_at_raux = eq_eval_le(&instance.tau_aux, r_aux);

    let expected = z_tilde * (z_tilde + pi_tilde)
        + instance.gamma_lin * (a_z_tilde * z_tilde + a_aux_tilde * aux_tilde)
        + instance.zeta * eq_aux_at_raux * aux_tilde * (aux_tilde + F::one());

    if expected != cur_claim {
        return Err(AkitaError::InvalidProof);
    }

    Ok(FusedSumcheckVerification {
        r_z: r_z.to_vec(),
        r_aux: r_aux.to_vec(),
        r_full,
        v_z: proof.v_z,
        v_aux: proof.v_aux,
    })
}
