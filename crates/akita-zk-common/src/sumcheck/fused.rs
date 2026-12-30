use super::*;
use jolt_poly::{eval_round_wire, WireFormat};

/// Evaluate a degree-3 compressed round polynomial `[c0, c2, c3]` (omitting `c1`) at `r`
/// given `g(0) + g(1) = claim`.
#[inline]
pub fn eval_deg3_compressed<F: Field>(claim: F, coeffs: [F; 3], r: F) -> F {
    eval_round_wire(WireFormat::Compressed, &coeffs, claim, r)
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
    pub sum_sq_z: u128,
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

impl<F: Field> FusedSumcheckInstance<F> {
    /// Build the completion's fused instance (Section 4.3, step 6). Prover
    /// and verifier both call this, so `b_eta` comes from the unit-scale
    /// weights in `batch` on both sides and `gamma_lin` scales them inside
    /// the sumcheck. `pad` is `tau_grp` followed by `tau_pad`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_completion(
        projection_plan: ProjectionPlan,
        seed_pi: [u8; 32],
        layout: &crate::SigmaWitnessLayout,
        response: akita_projection::ProjectionResponse,
        batch: &crate::completion::weights::AffineBatchWeights<F>,
        lambda: Vec<F>,
        pad: &[F],
        tau_aux: Vec<F>,
        [gamma_lin, zeta]: [F; 2],
    ) -> Result<Self, AkitaError> {
        let (&tau_grp, tau_pad) = pad.split_first().ok_or(AkitaError::InvalidProof)?;
        Ok(Self {
            projection_plan,
            seed_pi,
            active_z_len: layout.n_z,
            nu_aux: layout.nu_aux,
            active_aux_len: layout.n_aux,
            sum_sq_z: response.sum_sq_z,
            y_pi: response.y,
            b_eta: batch.b_eta,
            lambda,
            tau_grp,
            tau_pad: tau_pad.to_vec(),
            tau_aux,
            gamma_lin,
            zeta,
            pow_bits_per_round: FUSED_SUMCHECK_POW_BITS,
        })
    }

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
        let modulus = self.projection_plan.modulus();
        if F::from_u128(modulus) != F::zero() {
            return Err(AkitaError::InvalidSetup(
                "projection and sumcheck characteristics differ".into(),
            ));
        }
        if self.sum_sq_z >= modulus || self.sum_sq_z > self.projection_plan.h_z_bound() {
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
        F::from_u128(self.sum_sq_z) + proj_dot + self.gamma_lin * self.b_eta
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

/// Verified terminal opening claims emitted by the prover and verifier.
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
