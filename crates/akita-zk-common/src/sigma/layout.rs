use super::*;

/// Public parameters for the full Gaussian response and its projection.
///
/// The fields are private: the setup derives them from its fixed public
/// layout, so a caller cannot choose σ.
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaParams {
    sigma: u32,
    z_l2_sq_bound: u128,
    z_linf_bound: u32,
    max_attempts: usize,
    projection_plan: ProjectionPlan,
    n_z: usize,
}

impl SigmaParams {
    /// Size σ, `H_z`, `β_∞` and the projection from the residual geometry,
    /// the logical residual witness length and the pad geometry (spec A8).
    /// The pad and residual rings may have different dimensions.
    pub(crate) fn for_layout(
        residual: Option<(&ResidualGeometry, &ResidualDimensions, usize)>,
        pad: &crate::PadCommitmentParams,
    ) -> Result<Self, AkitaError> {
        use akita_params::balanced_signed_digit_abs_bound as digit_bound;
        use akita_params::zk::l2_plan::{ResponseBounds, ResponseLayout};
        use akita_params::zk::DEFAULT_PROJECTION_HONEST_ABORT_BITS;
        let invalid = || AkitaError::InvalidSetup("invalid Akita ZK response layout".into());
        let mut layout = ResponseLayout {
            radix_digits: pad.nonzero_digit_bound(),
            n_z: SigmaWitnessLayout::response_len(residual.map(|(_, d, _)| d), pad)?,
            ..ResponseLayout::default()
        };
        if let Some((geometry, dimensions, w_k_len)) = residual {
            dimensions.validate_witness(w_k_len)?;
            layout.witness_digits = w_k_len;
            layout.witness_abs_bound =
                digit_bound(geometry.witness_log_basis).ok_or_else(invalid)?;
            layout.outer_digits = dimensions.t_hat;
            layout.outer_digit_abs_bound =
                digit_bound(geometry.profile.outer.digits.log_basis).ok_or_else(invalid)?;
            layout.radix_digits = layout
                .radix_digits
                .checked_add(dimensions.blinding)
                .ok_or_else(invalid)?;
        }
        let bounds = ResponseBounds::for_layout(pad.modulus_profile.modulus(), &layout)?;
        Ok(Self {
            sigma: bounds.sigma(),
            z_l2_sq_bound: bounds.z_l2_sq_bound(),
            z_linf_bound: bounds.z_linf_bound(),
            max_attempts: DEFAULT_MAX_SIGMA_ATTEMPTS,
            projection_plan: bounds.projection(DEFAULT_PROJECTION_HONEST_ABORT_BITS)?,
            n_z: layout.n_z,
        })
    }

    /// Public Gaussian width σ, independent of the actual witness norm.
    #[must_use]
    pub const fn sigma(&self) -> u32 {
        self.sigma
    }

    /// Squared Euclidean cap `H_z` on the response.
    #[must_use]
    pub const fn z_l2_sq_bound(&self) -> u128 {
        self.z_l2_sq_bound
    }

    /// Coordinate cap `β_∞` on the response.
    #[must_use]
    pub const fn z_linf_bound(&self) -> u32 {
        self.z_linf_bound
    }

    /// Maximum number of Gaussian transport attempts.
    #[must_use]
    pub const fn max_attempts(&self) -> usize {
        self.max_attempts
    }

    /// Certified structured projection for the response.
    #[must_use]
    pub const fn projection_plan(&self) -> ProjectionPlan {
        self.projection_plan
    }

    /// Response length `N_z` covered by these bounds.
    #[must_use]
    pub const fn n_z(&self) -> usize {
        self.n_z
    }

    /// Lower the attempt count and the coordinate cap so that a test can
    /// force the prover to exhaust its attempts. σ and `H_z` are unchanged,
    /// and lower caps only make the prover reject more attempts.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn with_test_caps(mut self, max_attempts: usize, z_linf_bound: u32) -> Self {
        self.max_attempts = max_attempts;
        self.z_linf_bound = z_linf_bound;
        self
    }
}

/// Consecutive payload segments paired with their native polynomial degrees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingLayout(pub Vec<(Range<usize>, usize)>);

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
    rings: RingLayout,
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
    /// Rotation by X^(d/64) uses each segment's own ring dimension d.
    #[must_use]
    pub fn ring_layout(&self) -> RingLayout {
        self.rings.clone()
    }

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
                a.inner_image_len(),
                a.outer_image_len(),
                a.u_res_compression().xi1_len(),
                a.u_res_compression().xi2_len(),
            )
        } else {
            (false, 0, 0, 0, 0, 0, 0, 0)
        };

        let w_k_offset = 0;
        let t_hat_res_offset = w_k_padded_len;
        let r_res_offset = t_hat_res_offset + t_hat_res_len;
        let pad_offset = residual.map_or(0, ResidualCommitmentSetup::total_residual_len);
        let pad_len = pad_setup.params().total_digits();
        let n_z = Self::response_len(
            residual.map(ResidualCommitmentSetup::dimensions),
            &pad_setup.params(),
        )?;
        let mut segments = Vec::with_capacity(2);
        if let Some(residual) = residual {
            segments.push((0..pad_offset, residual.ring_dim()));
        }
        segments.push((pad_offset..n_z, pad_setup.params().ring_dim));

        let f_pad_len = pad_setup.params().image_len;
        let claim_extension_degree = pad_setup.params().claim_extension_degree();
        let first_msg_len = Self::required_v_len(
            residual.map(ResidualCommitmentSetup::geometry),
            &pad_setup.params(),
        )?;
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
            rings: RingLayout(segments),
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

    /// Response length `N_z`: the residual segment followed by the pad segment.
    pub(crate) fn response_len(
        residual: Option<&ResidualDimensions>,
        pad: &crate::PadCommitmentParams,
    ) -> Result<usize, AkitaError> {
        residual
            .map_or(0, |r| r.total)
            .checked_add(pad.total_digits())
            .ok_or_else(|| AkitaError::InvalidSetup("response length overflow".into()))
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
}

/// Serialized wire proof fragment emitted by the $\Sigma$-protocol before completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SigmaProofMessage<F> {
    /// Optional PoW nonce protecting `\rho` (length `ell` aggregation challenges).
    pub rho_pow_nonce: Option<u64>,
    /// Compressed first-message commitment `cm(t_fm)` (16 Q128 or 32 Q64 elements).
    pub cm_t_fm: Vec<F>,
    /// 32-byte accepted attempt nonce `n` passing the 1-bit work gate `W = 0`.
    pub attempt_nonce: [u8; 32],
    /// Two signed lift offsets per byte, low nibble first.
    pub lift: [u8; 32],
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
