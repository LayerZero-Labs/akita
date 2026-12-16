use super::*;

/// Checked public parameters for the Whiteout $\ell_2$ $\Sigma$-protocol and
/// structured projection norm bound.
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaParams {
    /// Common Gaussian standard deviation `\sigma = \alpha \Gamma_op ||s_priv||_2`.
    pub sigma: f64,
    /// Rejection-sampling scaling parameter `\alpha`.
    pub alpha: f64,
    /// Rejection-sampling tail parameter `\tau_rej` (default [`DEFAULT_REJ1_TAU`]).
    pub tau_rej: f64,
    /// Private chi-square squared-norm cap `H_priv`.
    pub h_priv: u128,
    /// Public squared-norm allowance `H_pub`.
    pub h_pub: u128,
    /// Total squared-norm cap `H_z = H_priv + H_pub < q`.
    pub h_z: u128,
    /// Optional high-probability coordinate box cap `L_box` (`< 2^30`).
    pub l_box: u32,
    /// Maximum Σ-protocol attempts before returning `AkitaZkProverError::AttemptsExhausted`.
    pub max_attempts: usize,
    /// Certified structured ternary projection plan for Group 0 (`[z]`).
    pub projection_plan: ProjectionPlan,
    pub(crate) n_priv: usize,
    pub(crate) n_pub: usize,
    pub(crate) sis_l2_key: Option<akita_params::sis::SisL2TableKey>,
    pub(crate) transport: Option<TransportMod5Params>,
}

impl SigmaParams {
    /// Construct [`SigmaParams`] directly from a planner-selected [`AkitaZkL2Plan`].
    pub fn from_l2_plan(plan: &AkitaZkL2Plan, alpha: f64) -> Result<Self, AkitaError> {
        if alpha != f64::from(plan.rej1_alpha) {
            return Err(AkitaError::InvalidSetup(
                "Rej1 alpha differs from the response plan".into(),
            ));
        }
        let l_box = u32::try_from(plan.l_box_cap)
            .map_err(|_| AkitaError::InvalidSetup("l_box_cap exceeds u32".into()))?;
        if l_box >= (1u32 << 30) {
            return Err(AkitaError::InvalidSetup(format!(
                "l_box {l_box} must be < 2^30 for signed response completion"
            )));
        }
        Ok(Self {
            sigma: plan.gaussian_sigma,
            alpha,
            tau_rej: DEFAULT_REJ1_TAU,
            h_priv: plan.h_priv_bound,
            h_pub: plan.h_pub_bound,
            h_z: plan.h_z_bound,
            l_box,
            max_attempts: DEFAULT_MAX_SIGMA_ATTEMPTS,
            projection_plan: plan.projection,
            n_priv: plan.n_priv,
            n_pub: plan.n_pub,
            sis_l2_key: Some(plan.sis_l2_key),
            transport: None,
        })
    }

    /// Construct [`SigmaParams`] from a certified [`akita_params::zk::AkitaZkTransportL2Plan`].
    pub fn from_transport_l2_plan(
        plan: &akita_params::zk::AkitaZkTransportL2Plan,
    ) -> Result<Self, AkitaError> {
        if plan.base.n_pub != 0 {
            return Err(AkitaError::InvalidSetup(
                "TransportMod5 requires n_pub == 0".into(),
            ));
        }
        let l_box = u32::try_from(plan.base.l_box_cap)
            .map_err(|_| AkitaError::InvalidSetup("l_box_cap exceeds u32".into()))?;
        if u64::from(l_box) > akita_params::zk::l2_plan::TRANSPORT_MOD5_MAX_L_BOX {
            return Err(AkitaError::InvalidSetup(format!(
                "transport l_box {l_box} exceeds S1 certified preset capacity"
            )));
        }
        Ok(Self {
            sigma: plan.base.gaussian_sigma,
            alpha: f64::from(plan.base.rej1_alpha),
            tau_rej: DEFAULT_REJ1_TAU,
            h_priv: plan.base.h_priv_bound,
            h_pub: 0,
            h_z: plan.base.h_z_bound,
            l_box,
            max_attempts: TRANSPORT_MAX_ATTEMPTS,
            projection_plan: plan.base.projection,
            n_priv: plan.base.n_priv,
            n_pub: 0,
            sis_l2_key: Some(plan.base.sis_l2_key),
            transport: Some(TransportMod5Params {
                scale_k: plan.scale_k,
                s_priv_l2_sq_bound: plan.s_priv_l2_sq_bound,
            }),
        })
    }

    /// Build exact [`SigmaParams`] for candidate C1 (`TransportMod5`) directly from
    /// `(n_priv, s_priv_l2_sq_bound)` (used by standalone tests and pad-only setups).
    pub fn from_bounds_transport<P: crate::AkitaZkProfile>(
        n_priv: usize,
        s_priv_l2_sq_bound: u128,
    ) -> Result<Self, AkitaError> {
        if n_priv == 0 || !n_priv.is_multiple_of(CHALLENGE_RING_DIM) {
            return Err(AkitaError::InvalidSetup(
                "TransportMod5 requires positive n_priv divisible by 64".into(),
            ));
        }
        let scale_k = akita_params::zk::transport_mod5_scale_k(s_priv_l2_sq_bound)?;
        let sigma = akita_params::zk::TRANSPORT_MOD5_SIGMA_U * (scale_k as f64);
        akita_params::zk::check_transport_mod5_crt_range(sigma, n_priv, s_priv_l2_sq_bound)?;
        let n_priv_f = n_priv as f64;
        let t_chi = 128.0 * core::f64::consts::LN_2;
        let chi_mult = 1.0 + 2.0 * (t_chi / n_priv_f).sqrt() + 2.0 * (t_chi / n_priv_f);
        let h_priv_f = (chi_mult * n_priv_f * sigma * sigma * (1.0 + 1e-12)).ceil();
        if !h_priv_f.is_finite() || h_priv_f <= 0.0 || h_priv_f >= (u128::MAX as f64) {
            return Err(AkitaError::InvalidSetup("H_priv overflow".into()));
        }
        let h_priv = h_priv_f as u128;
        let l_box = akita_params::zk::l2_plan::gaussian_box_cap(
            sigma,
            n_priv,
            akita_params::zk::DEFAULT_BOX_CAP_FAILURE_BITS,
        )?;
        if l_box > akita_params::zk::l2_plan::TRANSPORT_MOD5_MAX_L_BOX {
            return Err(AkitaError::InvalidSetup(
                "transport response box exceeds S1 certified completion capacity".into(),
            ));
        }
        let l_box = l_box as u32;
        let nu_z = if n_priv <= 1 {
            akita_projection::MIN_NU_Z
        } else {
            (usize::BITS - (n_priv - 1).leading_zeros()).max(akita_projection::MIN_NU_Z)
        };
        let projection_plan = ProjectionPlan::select_for_modulus(
            P::MODULUS_U128,
            nu_z,
            h_priv,
            u64::from(l_box),
            40,
        )?;
        Ok(Self {
            sigma,
            alpha: 0.0,
            tau_rej: DEFAULT_REJ1_TAU,
            h_priv,
            h_pub: 0,
            h_z: h_priv,
            l_box,
            max_attempts: TRANSPORT_MAX_ATTEMPTS,
            projection_plan,
            n_priv,
            n_pub: 0,
            sis_l2_key: None,
            transport: Some(TransportMod5Params {
                scale_k,
                s_priv_l2_sq_bound,
            }),
        })
    }

    /// Transport-specific parameters when [`akita_params::zk::SigmaSamplerMode::TransportMod5`] is active.
    #[inline]
    #[must_use]
    pub const fn transport_params(&self) -> Option<&TransportMod5Params> {
        self.transport.as_ref()
    }

    /// Number of public response coordinates.
    #[inline]
    #[must_use]
    pub const fn n_pub(&self) -> usize {
        self.n_pub
    }

    /// Selected sampler mode for these parameters.
    #[inline]
    #[must_use]
    pub const fn sampler_mode(&self) -> akita_params::zk::SigmaSamplerMode {
        match self.transport {
            Some(_) => akita_params::zk::SigmaSamplerMode::TransportMod5,
            None => akita_params::zk::SigmaSamplerMode::Rej1,
        }
    }

    /// Weak-opening collision multiplier (`144` for `Rej1`, `3520` for `TransportMod5`).
    #[inline]
    #[must_use]
    pub const fn weak_opening_factor(&self) -> u64 {
        self.sampler_mode().weak_opening_factor()
    }

    /// Build exact [`SigmaParams`] for any `(n_priv, s_priv_l2_sq_bound, n_pub, s_pub_l2_sq_bound, alpha)`.
    ///
    /// Uses the Laurent–Massart `2^-128` chi-square tail bound for `H_priv`,
    /// `2^-40` union-bound Gaussian box cap `L_box`, and `ProjectionPlan::select`.
    pub fn from_bounds<P: crate::AkitaZkProfile>(
        n_priv: usize,
        s_priv_l2_sq_bound: u128,
        n_pub: usize,
        s_pub_l2_sq_bound: u128,
        alpha: f64,
    ) -> Result<Self, AkitaError> {
        if n_priv == 0 || !alpha.is_finite() || alpha <= 0.0 {
            return Err(AkitaError::InvalidSetup(
                "invalid n_priv or alpha for SigmaParams".into(),
            ));
        }
        let gamma_op = 18.0_f64;
        let sigma = (alpha * gamma_op * (s_priv_l2_sq_bound.max(1) as f64).sqrt()).max(1.55);
        let n_priv_f = n_priv as f64;
        let t_chi = 128.0 * core::f64::consts::LN_2;
        let chi_mult = 1.0 + 2.0 * (t_chi / n_priv_f).sqrt() + 2.0 * (t_chi / n_priv_f);
        let h_priv_f = (chi_mult * n_priv_f * sigma * sigma * (1.0 + 1e-12)).ceil();
        if !h_priv_f.is_finite() || h_priv_f <= 0.0 || h_priv_f >= (u128::MAX as f64) {
            return Err(AkitaError::InvalidSetup("H_priv overflow".into()));
        }
        let h_priv = h_priv_f as u128;
        let h_pub = 324u128
            .checked_mul(s_pub_l2_sq_bound)
            .ok_or_else(|| AkitaError::InvalidSetup("H_pub overflow".into()))?;
        let h_z = h_priv
            .checked_add(h_pub)
            .ok_or_else(|| AkitaError::InvalidSetup("H_z overflow".into()))?;

        let l_box = akita_params::zk::l2_plan::gaussian_box_cap(
            sigma,
            n_priv,
            akita_params::zk::DEFAULT_BOX_CAP_FAILURE_BITS,
        )?;
        if l_box >= 1 << 30 {
            return Err(AkitaError::InvalidSetup(
                "response box exceeds signed completion capacity".into(),
            ));
        }
        let l_box = l_box as u32;
        let n_z = n_priv
            .checked_add(n_pub)
            .ok_or_else(|| AkitaError::InvalidSetup("response length overflows usize".into()))?;
        let nu_z = if n_z <= 1 {
            akita_projection::MIN_NU_Z
        } else {
            (usize::BITS - (n_z - 1).leading_zeros()).max(akita_projection::MIN_NU_Z)
        };
        let projection_plan =
            ProjectionPlan::select_for_modulus(P::MODULUS_U128, nu_z, h_z, u64::from(l_box), 40)?;
        Ok(Self {
            sigma,
            alpha,
            tau_rej: DEFAULT_REJ1_TAU,
            h_priv,
            h_pub,
            h_z,
            l_box,
            max_attempts: DEFAULT_MAX_SIGMA_ATTEMPTS,
            projection_plan,
            n_priv,
            n_pub,
            sis_l2_key: None,
            transport: None,
        })
    }
}

/// Exact public offset map of Group 0 (`[z]`) and Group 1 (`[aux]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigmaWitnessLayout {
    /// Base coordinates per claim-field coefficient.
    pub claim_extension_degree: usize,
    pub first_msg_commitment_len: usize,
    pub compression_d1: usize,
    pub compression_d2: usize,
    /// Whether an Akita residual commitment is present.
    pub has_residual: bool,
    /// Offset of `w_k` inside `[z]` (always `0`).
    pub w_k_offset: usize,
    /// Padded length of `w_k` inside `[z]` (`0` when `!has_residual`).
    pub w_k_padded_len: usize,
    /// Offset of `t_hat_res` inside `[z]`.
    pub t_hat_res_offset: usize,
    /// Length of `t_hat_res` inside `[z]`.
    pub t_hat_res_len: usize,
    /// Offset of `r_res` inside `[z]`.
    pub r_res_offset: usize,
    /// Length of `r_res` inside `[z]`.
    pub r_res_len: usize,
    /// Offset of the pad segment in `[z]`.
    pub pad_offset: usize,
    /// Length of the pad segment in `[z]`.
    pub pad_len: usize,
    /// Total active length `N_z` of Group 0 (`[z]`).
    pub n_z: usize,
    /// Public coordinate spans inside `0..w_k_padded_len` (disjoint, ascending).
    pub public_spans: Vec<Range<usize>>,
    /// Number of private coordinates `N_priv`.
    pub n_priv: usize,
    /// Number of public coordinates `N_pub`.
    pub n_pub: usize,
    /// Scalar length of `f_res_inner` (inner residual equations, `0` if `!has_residual`).
    pub f_res_inner_len: usize,
    /// Scalar length of `f_res_outer` (outer residual equation, `0` if `!has_residual`).
    pub f_res_outer_len: usize,
    /// Scalar length of `f_pad` (`rank_p * d_p`).
    pub f_pad_len: usize,
    /// Total length of `first_msg = (f_res_inner || f_res_outer || f_pad || e0 || e1 || e2)`.
    pub first_msg_len: usize,
    /// Offset of `Bin(first_msg)` inside `[aux]` (always `0`).
    pub bin_first_msg_offset: usize,
    /// Length of `Bin(first_msg)` inside `[aux]` (`128 * first_msg_len`).
    pub bin_first_msg_len: usize,
    /// Offset of `Bin(theta)` inside `[aux]`.
    pub bin_theta_offset: usize,
    /// Length of `Bin(theta)` inside `[aux]` (`128 * 63 = 8064`).
    pub bin_theta_len: usize,
    /// Offset of `xi_res` inside `[aux]` (empty when `!has_residual`).
    pub xi_res_offset: usize,
    /// Length of `xi_{res,1}` inside `xi_res`.
    pub xi_a1_len: usize,
    /// Length of `xi_{res,2}` inside `xi_res`.
    pub xi_a2_len: usize,
    /// Offset of `xi_p` inside `[aux]`.
    pub xi_p_offset: usize,
    /// Length of `xi_{p,1}` inside `xi_p`.
    pub xi_p1_len: usize,
    /// Length of `xi_{p,2}` inside `xi_p`.
    pub xi_p2_len: usize,
    /// Offset of `xi_fm` inside `[aux]`.
    pub xi_fm_offset: usize,
    /// Length of `xi_{fm,1}` inside `xi_fm`.
    pub xi_fm1_len: usize,
    /// Length of `xi_{fm,2}` inside `xi_fm`.
    pub xi_fm2_len: usize,
    /// Total active length `N_aux` of Group 1 (`[aux]`).
    pub n_aux: usize,
    /// Log2 domain size `nu_aux >= 10` for Group 1 (`[aux]`).
    pub nu_aux: usize,
}

impl SigmaWitnessLayout {
    /// Compute the deterministic Group 0 and Group 1 layout from the setups.
    pub fn compute<
        F: Field + CanonicalEncoding,
        E,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    >(
        residual: Option<&ResidualCommitmentSetup<F, D1, D2, N>>,
        pad_setup: &PadCommitmentSetup<F, E, D1, D2, N>,
        first_msg_setup: &FirstMessageCommitSetup<F, D, D1, D2, N, S>,
    ) -> Result<Self, AkitaError> {
        let (
            has_residual,
            w_k_padded_len,
            t_hat_res_len,
            r_res_len,
            public_spans,
            f_res_inner_len,
            f_res_outer_len,
            xi_a1_len,
            xi_a2_len,
        ) = if let Some(a) = residual {
            (
                true,
                a.w_k_padded_len(),
                a.t_hat_res_len(),
                a.r_res_len(),
                a.geometry().public_spans.clone(),
                a.inner_image_len(),
                a.outer_image_len(),
                a.u_res_compression().xi1_len(),
                a.u_res_compression().xi2_len(),
            )
        } else {
            (false, 0, 0, 0, Vec::new(), 0, 0, 0, 0)
        };

        let w_k_offset = 0;
        let t_hat_res_offset = w_k_padded_len;
        let r_res_offset = t_hat_res_offset + t_hat_res_len;
        let pad_offset = r_res_offset + r_res_len;
        let pad_len = pad_setup.params().total_digits();
        let n_z = pad_offset + pad_len;

        let mut n_pub = 0usize;
        for span in &public_spans {
            if span.start > span.end || span.end > w_k_padded_len {
                return Err(AkitaError::InvalidSetup(
                    "public_span out of range of w_k_padded_len".into(),
                ));
            }
            n_pub += span.end - span.start;
        }
        let n_priv = n_z - n_pub;

        let f_pad_len = pad_setup.params().image_len;
        let claim_extension_degree = pad_setup.params().claim_extension_degree();
        let first_msg_len = Self::compute_first_msg_len(residual, pad_setup);
        if first_msg_setup.first_msg_len() != first_msg_len {
            return Err(AkitaError::InvalidSetup(format!(
                "first_msg_setup first_msg_len {} disagrees with layout first_msg_len {first_msg_len}",
                first_msg_setup.first_msg_len()
            )));
        }

        let field_bits = usize::try_from(F::MODULUS_BITS)
            .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
        let bin_first_msg_offset = 0usize;
        debug_assert!(bin_first_msg_offset.is_multiple_of(S * D));
        let bin_first_msg_len = first_msg_len * field_bits;
        let bin_theta_offset = bin_first_msg_offset + bin_first_msg_len;
        let bin_theta_len = QUOTIENT_THETA_LEN * claim_extension_degree * field_bits;
        let xi_res_offset = bin_theta_offset + bin_theta_len;
        let xi_p_offset = xi_res_offset + xi_a1_len + xi_a2_len;
        let xi_p1_len = pad_setup.compression().xi1_len();
        let xi_p2_len = pad_setup.compression().xi2_len();
        let xi_fm_offset = xi_p_offset + xi_p1_len + xi_p2_len;
        let xi_fm1_len = first_msg_setup.compression().xi1_len();
        let xi_fm2_len = first_msg_setup.compression().xi2_len();
        let n_aux = xi_fm_offset + xi_fm1_len + xi_fm2_len;

        let nu_aux = aux_domain_exponent(n_aux)?;

        Ok(Self {
            claim_extension_degree,
            first_msg_commitment_len: FirstMessageCommitSetup::<F, D, D1, D2, N, S>::IMAGE_LEN,
            compression_d1: D1,
            compression_d2: D2,
            has_residual,
            w_k_offset,
            w_k_padded_len,
            t_hat_res_offset,
            t_hat_res_len,
            r_res_offset,
            r_res_len,
            pad_offset,
            pad_len,
            n_z,
            public_spans,
            n_priv,
            n_pub,
            f_res_inner_len,
            f_res_outer_len,
            f_pad_len,
            first_msg_len,
            bin_first_msg_offset,
            bin_first_msg_len,
            bin_theta_offset,
            bin_theta_len,
            xi_res_offset,
            xi_a1_len,
            xi_a2_len,
            xi_p_offset,
            xi_p1_len,
            xi_p2_len,
            xi_fm_offset,
            xi_fm1_len,
            xi_fm2_len,
            n_aux,
            nu_aux,
        })
    }

    /// Offset of `e0` inside `first_msg` (in field elements).
    #[inline]
    #[must_use]
    pub const fn e0_offset(&self) -> usize {
        self.f_res_inner_len + self.f_res_outer_len + self.f_pad_len
    }

    /// Offset of `e1` inside `first_msg` (in field elements).
    #[inline]
    #[must_use]
    pub const fn e1_offset(&self) -> usize {
        self.e0_offset() + self.claim_extension_degree * CHALLENGE_RING_DIM
    }

    /// Offset of `e2` inside `first_msg` (in field elements).
    #[inline]
    #[must_use]
    pub const fn e2_offset(&self) -> usize {
        self.e1_offset() + self.claim_extension_degree * CHALLENGE_RING_DIM
    }

    /// Compute `first_msg_len` directly from `(residual, pad_setup)` before constructing [`FirstMessageCommitSetup`].
    #[must_use]
    pub fn compute_first_msg_len<
        F: Field + CanonicalEncoding,
        E,
        const D1: usize,
        const D2: usize,
        const N: usize,
    >(
        residual: Option<&ResidualCommitmentSetup<F, D1, D2, N>>,
        pad_setup: &PadCommitmentSetup<F, E, D1, D2, N>,
    ) -> usize {
        let residual_f = residual.map_or(0, |a| a.inner_image_len() + a.outer_image_len());
        residual_f
            + pad_setup.params().image_len
            + 3 * pad_setup.params().claim_extension_degree() * CHALLENGE_RING_DIM
    }

    /// Compute the first-message length before expanding the public matrix.
    pub fn required_v_len(
        residual: Option<&ResidualGeometry>,
        pad: &crate::PadCommitmentParams,
    ) -> Result<usize, AkitaError> {
        use akita_error::checked::{product, sum};
        let overflow = || AkitaError::InvalidSetup("first-message length overflow".into());
        let (inner, outer) = if let Some(residual) = residual {
            let profile = &residual.profile;
            let inner = product([
                profile.blocks.live_blocks,
                profile.inner.matrix.output_rank(),
                profile.inner.matrix.ring_dimension(),
            ])
            .ok_or_else(overflow)?;
            (inner, residual.commitment_len()?)
        } else {
            (0, 0)
        };
        sum([
            inner,
            outer,
            pad.image_len,
            3 * pad.claim_extension_degree() * CHALLENGE_RING_DIM,
        ])
        .ok_or_else(overflow)
    }

    /// Whether coordinate `idx ∈ 0..n_z` lies in a public span.
    #[inline]
    #[must_use]
    pub fn is_public(&self, idx: usize) -> bool {
        self.public_spans.iter().any(|s| s.contains(&idx))
    }
}

/// Serialized wire proof fragment emitted by the $\Sigma$-protocol before completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SigmaProofMessage<F> {
    /// Optional PoW nonce protecting `\rho` (length `ell` aggregation challenges).
    pub rho_pow_nonce: Option<u64>,
    /// Compressed first-message commitment `cm(t_fm)` (16 field elements).
    pub cm_t_fm: Vec<F>,
    /// 32-byte accepted attempt nonce `n` passing the 1-bit work gate `W = 0`.
    pub attempt_nonce: [u8; 32],
}

/// Price the smallest completion domain that carries the entire binary
/// witness. Unused domain coordinates are constrained to zero by completion.
fn aux_domain_exponent(n_aux: usize) -> Result<usize, AkitaError> {
    akita_error::checked::ceil_log2(n_aux.max(1 << 10))
        .filter(|&nu| nu <= MAX_FUSED_SUMCHECK_VARS)
        .ok_or_else(|| {
            AkitaError::InvalidSetup(format!(
                "Aux length {n_aux} exceeds the fused sumcheck domain"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_domain_uses_twenty_bits_only_when_the_entire_witness_fits() {
        assert_eq!(aux_domain_exponent(1).unwrap(), 10);
        assert_eq!(aux_domain_exponent((1 << 20) - 1).unwrap(), 20);
        assert_eq!(aux_domain_exponent(1 << 20).unwrap(), 20);
        assert_eq!(aux_domain_exponent((1 << 20) + 1).unwrap(), 21);
        assert_eq!(aux_domain_exponent(1_060_736).unwrap(), 21);
        assert!(aux_domain_exponent(usize::MAX).is_err());
    }
}
