use super::*;

/// Interpolate degree-3 monomial coefficients `[c0, c2, c3]` (omitting `c1`)
/// from evaluations at 0, 1, 2, and 3.
#[cfg(feature = "prover")]
#[inline]
fn interpolate_deg3_omitting_linear<F: Field>(y0: F, y1: F, y2: F, y3: F) -> [F; 3] {
    let d2 = y2 - y1 - y1 + y0;
    let three_y2 = y2 + y2 + y2;
    let three_y1 = y1 + y1 + y1;
    let d3 = y3 - three_y2 + three_y1 - y0;
    let inv2 = F::from_u64(2)
        .inverse()
        .expect("odd prime has inverse of 2");
    let inv6 = F::from_u64(6)
        .inverse()
        .expect("odd prime has inverse of 6");
    let c3 = d3 * inv6;
    let c2 = (d2 - d3) * inv2;
    [y0, c2, c3]
}

/// Evaluate a degree-3 compressed round polynomial `[c0, c2, c3]` (omitting `c1`) at `r`
/// given `g(0) + g(1) = claim`.
#[inline]
fn eval_deg3_compressed<F: Field>(claim: F, coeffs: [F; 3], r: F) -> F {
    let [c0, c2, c3] = coeffs;
    let c1 = claim - c0 - c0 - c2 - c3;
    c0 + r * (c1 + r * (c2 + r * c3))
}
/// Public statement for the single fused `nu`-round degree-3 sumcheck
/// (`nu = max(nu_z, nu_aux)`):
///
/// ```text
/// B_z + <lambda, y_Pi> + gamma_lin * b_eta
///   = sum_{x in {0,1}^nu} [
///       Z~(x) * (Z~(x) + (Pi^T lambda)~(x))
///       + gamma_lin * (A_z~(x) * Z~(x) + A_aux~(x) * Aux~(x))
///       + zeta * eq_aux(tau_aux, x) * Aux~(x) * (Aux~(x) + 1)
///     ]
/// ```
///
/// where `A_z` includes `(1 - tau_grp) * 1_{j >= N_z} * eq_LE(tau_pad[..nu_z], j)`
/// and `A_aux` includes `tau_grp * 1_{j >= N_aux} * eq_LE(tau_pad[..nu_aux], j)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedSumcheckInstance<F> {
    /// Certified structured ternary projection plan (`nu_z = projection_plan.nu_z()`).
    pub projection_plan: ProjectionPlan,
    /// Public 32-byte seed defining `Pi`.
    pub seed_pi: [u8; 32],
    /// Active length `N_z <= 2^nu_z` of Group 0 (`[z]`); indices `[N_z, 2^nu_z)` are zero-checked.
    pub active_z_len: usize,
    /// Log2 padded domain length `nu_aux >= 1` of Group 1 (`[aux]`).
    pub nu_aux: usize,
    /// Active length `N_aux <= 2^nu_aux` of Group 1 (`[aux]`); indices `[N_aux, 2^nu_aux)` are zero-checked.
    pub active_aux_len: usize,
    /// Claimed exact squared Euclidean norm `B_z = ||z||_2^2 < q`.
    pub b_z: u128,
    /// Claimed clear structured projection output `y_Pi = Pi z` (length `projection_plan.num_outputs()`).
    pub y_pi: Vec<i64>,
    /// Batched affine linear target `b_eta`.
    pub b_eta: F,
    /// Projection batching weights `lambda` (length `projection_plan.num_outputs()`).
    pub lambda: Vec<F>,
    /// Group-separator challenge `tau_grp` distinguishing Group 0 vs Group 1 zero-padding.
    pub tau_grp: F,
    /// Padding equality point `tau_pad` (length `nu = max(nu_z, nu_aux)`, little-endian).
    pub tau_pad: Vec<F>,
    /// Binary auxiliary check point `tau_aux` (length `nu_aux`, little-endian).
    pub tau_aux: Vec<F>,
    /// Mixing scalar `gamma_lin` for affine + padding constraints.
    pub gamma_lin: F,
    /// Mixing scalar `zeta` for binary `Aux * (Aux + 1) = 0` constraints.
    pub zeta: F,
    /// Local PoW bits per degree-3 round (default [`FUSED_SUMCHECK_POW_BITS`] = 2).
    pub pow_bits_per_round: u32,
}

impl<F: Field + CanonicalEncoding> FusedSumcheckInstance<F> {
    /// Domain exponent `nu_z` of Group 0 (`[z]`).
    #[inline]
    #[must_use]
    pub const fn nu_z(&self) -> usize {
        self.projection_plan.nu_z() as usize
    }

    /// Fused sumcheck round count `nu = max(nu_z, nu_aux)`.
    #[inline]
    #[must_use]
    pub fn nu(&self) -> usize {
        self.nu_z().max(self.nu_aux)
    }

    /// Validate all public shape invariants before allocating any tables.
    pub fn validate(&self) -> Result<(), AkitaError> {
        let nu_z = self.nu_z();
        let nu_aux = self.nu_aux;
        let nu = self.nu();
        if nu_aux == 0 || nu > MAX_FUSED_SUMCHECK_VARS {
            return Err(AkitaError::InvalidSetup(format!(
                "invalid fused sumcheck dimensions: nu_z={nu_z}, nu_aux={nu_aux}"
            )));
        }
        let dom_z = 1usize << nu_z;
        let dom_aux = 1usize << nu_aux;
        if self.active_z_len > dom_z || self.active_aux_len > dom_aux {
            return Err(AkitaError::InvalidSetup(
                "active witness length exceeds power-of-two domain".into(),
            ));
        }
        let m_pi = self.projection_plan.num_outputs();
        if self.y_pi.len() != m_pi || self.lambda.len() != m_pi {
            return Err(AkitaError::InvalidSize {
                expected: m_pi,
                actual: self.y_pi.len().min(self.lambda.len()),
            });
        }
        if self.tau_pad.len() != nu {
            return Err(AkitaError::InvalidPointDimension {
                expected: nu,
                actual: self.tau_pad.len(),
            });
        }
        if self.tau_aux.len() != nu_aux {
            return Err(AkitaError::InvalidPointDimension {
                expected: nu_aux,
                actual: self.tau_aux.len(),
            });
        }
        let modulus = (-F::one())
            .to_u128_checked()
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| AkitaError::InvalidSetup("field modulus exceeds u128".into()))?;
        if self.b_z >= modulus {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    /// Initial fused sumcheck claim `B_z + <lambda, y_Pi> + gamma_lin * b_eta`.
    #[must_use]
    pub fn input_claim(&self) -> F {
        let proj_dot = self
            .lambda
            .iter()
            .zip(self.y_pi.iter())
            .fold(F::zero(), |acc, (&l, &y)| acc + l * F::from_i64(y));
        F::from_u128_reduced(self.b_z) + proj_dot + self.gamma_lin * self.b_eta
    }
}

/// Serialized proof of the single fused `nu`-round degree-3 sumcheck.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedSumcheckProof<F> {
    /// Compressed degree-3 round polynomials `[c0, c2, c3]` (omitting `c1`), length `nu`.
    pub round_polys: Vec<[F; 3]>,
    /// Per-round public PoW nonces (`None` when `pow_bits_per_round == 0`), length `nu`.
    pub round_nonces: Vec<Option<u64>>,
    /// Terminal opening claim `v_z = Z(r_z)` for Group 0.
    pub v_z: F,
    /// Terminal opening claim `v_aux = Aux(r_aux)` for Group 1.
    pub v_aux: F,
}

/// Verified terminal opening claims emitted by [`verify_fused_sumcheck`] (and [`prove_fused_sumcheck`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedSumcheckVerification<F> {
    /// Full `nu`-coordinate sumcheck challenge point `r` (little-endian).
    pub r_full: Vec<F>,
    /// Group 0 (`[z]`) opening point `r_z = r[..nu_z]` (little-endian).
    pub r_z: Vec<F>,
    /// Group 0 (`[z]`) claimed evaluation `v_z = Z(r_z)`.
    pub v_z: F,
    /// Group 1 (`[aux]`) opening point `r_aux = r[..nu_aux]` (little-endian).
    pub r_aux: Vec<F>,
    /// Group 1 (`[aux]`) claimed evaluation `v_aux = Aux(r_aux)`.
    pub v_aux: F,
}

/// Helper: evaluate `s_aux` contribution at `t = 0, 1, 2, 3` for a folded `(aux0, aux1, laux0, laux1)`
/// pair with base equality weight `e_base` (pulling `(1 - tau_k), tau_k, (2*tau_k - 1), (3*tau_k - 2)`
/// outside the loop!).
#[cfg(feature = "prover")]
#[inline(always)]
fn eval_aux_pair_t0123<F: Field>(
    aux0: F,
    aux1: F,
    laux0: F,
    laux1: F,
    e_base: F,
) -> ([F; 4], [F; 4]) {
    let d_aux = aux1 - aux0;
    let d_laux = laux1 - laux0;
    let aux2 = aux1 + d_aux;
    let aux3 = aux2 + d_aux;
    let laux2 = laux1 + d_laux;
    let laux3 = laux2 + d_laux;

    let lin = [laux0 * aux0, laux1 * aux1, laux2 * aux2, laux3 * aux3];
    let bin = [
        e_base * aux0 * (aux0 + F::one()),
        e_base * aux1 * (aux1 + F::one()),
        e_base * aux2 * (aux2 + F::one()),
        e_base * aux3 * (aux3 + F::one()),
    ];
    (lin, bin)
}

/// Combine linear `[t0..t3]` and `tau_k`-unweighted binary `[t0..t3]` sums into total `[t0..t3]`.
#[cfg(feature = "prover")]
#[inline]
fn combine_aux_sums_with_tau<F: Field>(lin: [F; 4], bin_unweighted: [F; 4], tau_k: F) -> [F; 4] {
    let one = F::one();
    let e0 = one - tau_k;
    let e1 = tau_k;
    let d_e = e1 - e0;
    let e2 = e1 + d_e;
    let e3 = e2 + d_e;
    [
        lin[0] + e0 * bin_unweighted[0],
        lin[1] + e1 * bin_unweighted[1],
        lin[2] + e2 * bin_unweighted[2],
        lin[3] + e3 * bin_unweighted[3],
    ]
}

#[cfg(feature = "prover")]
mod prover;
#[cfg(feature = "prover")]
mod round_zero;
#[cfg(feature = "prover")]
pub use prover::prove_fused_sumcheck;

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
/// use akita_whiteout::sumcheck::{
///     verify_fused_sumcheck, FusedSumcheckInstance, FusedSumcheckProof,
/// };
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
    F: Field + CanonicalEncoding + Encoding + 'static,
    T: FieldTranscript<F> + CheckedTranscript,
    E: FnOnce(&[F], &[F]) -> Result<(F, F), AkitaError>,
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

    let pi_at_rz = eval_transpose_at_point(
        &instance.projection_plan,
        instance.seed_pi,
        &instance.lambda,
        r_z,
    )?;
    let pi_tilde = z_hi_factor * pi_at_rz;

    let (a_z_lin_at_rz, a_aux_lin_at_raux) = eval_linear_weights(r_z, r_aux)?;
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
