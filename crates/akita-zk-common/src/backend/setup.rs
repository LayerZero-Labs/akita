use akita_algebra::{CanonicalEncoding, Field};
use akita_error::AkitaError;
use akita_params::sis::{
    min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
    DEFAULT_SIS_SECURITY_POLICY,
};
use akita_params::zk::{ResidualGeometry, MIN_RESIDUAL_SIGMA_BINDING_RANK};
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use alloc::{format, sync::Arc};
use jolt_zk::masking::PadLayout;

use crate::pad_commit::{PadCommitmentParams, PadCommitmentSetup};
use crate::sigma::{
    first_message_matrix_elements, residual_matrix_elements, slices_for_profile,
    FirstMessageCommitSetup, ResidualCommitmentSetup, SigmaParams, SigmaWitnessLayout,
};

/// Exact public stream prefix length for the active Akita ZK tail matrices.
/// The matrix views overlap at offset zero, so the required length is the maximum.
pub fn required_zk_shared_matrix_elements(
    residual: Option<&ResidualGeometry>,
    pad: &PadCommitmentParams,
    first_msg_len: usize,
) -> Result<usize, AkitaError> {
    let residual_elements = residual
        .map(residual_matrix_elements)
        .transpose()?
        .unwrap_or(0);
    Ok(residual_elements
        .max(pad.required_matrix_elements()?)
        .max(first_message_matrix_elements(
            pad.modulus_profile,
            first_msg_len,
            slices_for_profile(pad.modulus_profile),
        )?))
}

/// Complete public setup for the Akita ZK backend.
pub type AkitaZkSetup<P, Pcs> = <P as crate::AkitaZkProfile>::Setup<Pcs>;

/// Concrete matrices selected by a sealed Whiteout profile.
pub struct ProfileSetup<
    F: Field + CanonicalEncoding,
    E,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize = 1,
> {
    pad_setup: PadCommitmentSetup<F, E, D1, D2, N>,
    residual_setup: Option<ResidualCommitmentSetup<F, D1, D2, N>>,
    first_msg_setup: FirstMessageCommitSetup<F, D, D1, D2, N, S>,
    layout: SigmaWitnessLayout,
    sigma_params: SigmaParams,
    completion_pcs: Pcs,
}

impl<
        F: Field + CanonicalEncoding,
        E: jolt_field::ExtField<F>,
        Pcs: crate::completion::CompletionPcsVerifier<F, E>,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > ProfileSetup<F, E, Pcs, D, D1, D2, N, S>
{
    /// Derive only the public tail's required setup prefix for verification.
    ///
    /// The caller provides the completion verifier for its selected row.
    /// This constructor derives the coefficient matrices from the seed and
    /// leaves the prover's CRT-NTT caches uninitialized.
    pub fn new_verifier_only(
        seed: AkitaSetupSeed,
        pad_params: PadCommitmentParams,
        pad_layout: &PadLayout,
        residual: Option<(ResidualGeometry, usize)>,
        sigma_params: SigmaParams,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError> {
        let geometry = residual.as_ref().map(|(geometry, _)| geometry);
        let first_msg_len = SigmaWitnessLayout::required_v_len(geometry, &pad_params)?;
        let required = required_zk_shared_matrix_elements(geometry, &pad_params, first_msg_len)?;
        let expanded = Arc::new(AkitaExpandedSetup::derive_stream(seed, required)?);
        let pad = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            pad_params,
            pad_layout.operand_pads.clone(),
        )?;
        let residual = residual
            .map(|(geometry, w_k_len)| ResidualCommitmentSetup::new(geometry, expanded, w_k_len))
            .transpose()?;
        Self::new(pad, residual, sigma_params, completion_pcs)
    }

    /// Construct and validate a complete [`AkitaZkSetup`] from its components.
    ///
    /// Deterministically derives `A_fm` ([`FirstMessageCommitSetup`]) and the
    /// exact Group 0 / Group 1 [`SigmaWitnessLayout`], checking that `N_z <= 2^{nu_z}`.
    pub fn new(
        mut pad_setup: PadCommitmentSetup<F, E, D1, D2, N>,
        mut residual_setup: Option<ResidualCommitmentSetup<F, D1, D2, N>>,
        sigma_params: SigmaParams,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError> {
        let invalid_binding = || {
            AkitaError::InvalidSetup(
                "Akita ZK residual binding parameters fail the SIS certificate".into(),
            )
        };
        let pad = pad_setup.params();
        if S != slices_for_profile(pad.modulus_profile) {
            return Err(AkitaError::InvalidSetup(
                "incorrect first-message slice count for the modulus profile".into(),
            ));
        }
        if sigma_params.projection_plan.modulus() != pad.modulus_profile.modulus() {
            return Err(invalid_binding());
        }
        let collision = u128::from(sigma_params.weak_opening_factor())
            .pow(2)
            .checked_mul(sigma_params.h_z)
            .ok_or_else(invalid_binding)?;
        let key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            pad.modulus_profile,
            pad.ring_dim as u32,
            collision,
        )
        .ok_or_else(invalid_binding)?;
        let key = if let Some(plan_key) = sigma_params.sis_l2_key {
            if plan_key.ring_dimension != key.ring_dimension
                || plan_key.modulus_profile != key.modulus_profile
                || plan_key.collision_l2_sq < key.collision_l2_sq
            {
                return Err(invalid_binding());
            }
            plan_key
        } else {
            key
        };
        let check_rank = |rank, cols| {
            rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK
                && min_secure_l2_rank(key, cols).is_some_and(|needed| rank >= needed)
        };
        if !check_rank(pad.rank_p, pad.total_cols as u64) {
            return Err(invalid_binding());
        }
        if let Some(residual) = &residual_setup {
            let outer_width =
                (residual.t_hat_res_len() + residual.r_res_len()) / residual.ring_dim();
            if residual.ring_dim() != pad.ring_dim
                || !check_rank(residual.inner_rank(), residual.block_width() as u64)
                || !check_rank(residual.outer_rank(), outer_width as u64)
            {
                return Err(invalid_binding());
            }
        }
        if sigma_params.h_priv.checked_add(sigma_params.h_pub) != Some(sigma_params.h_z)
            || sigma_params.projection_plan.h_z_bound() != sigma_params.h_z
            || sigma_params.l_box >= (1 << 30)
            || sigma_params.projection_plan.z_abs_cap() != u64::from(sigma_params.l_box)
        {
            return Err(AkitaError::InvalidSetup(
                "inconsistent Akita ZK response bounds".into(),
            ));
        }
        // Each equation block applies one offset-zero shared matrix to one
        // witness segment. It links to other segments through an image or a
        // gadget. No block takes M*x + M*y on independent inputs, so aliasing
        // the public storage does not add an (e_i, -e_i) cancellation kernel.
        let expanded = pad_setup.expanded();
        if residual_setup
            .as_ref()
            .is_some_and(|residual| !Arc::ptr_eq(expanded, residual.expanded()))
        {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK tail requires one shared expanded setup".into(),
            ));
        }
        let geometry = residual_setup
            .as_ref()
            .map(ResidualCommitmentSetup::geometry);
        let first_msg_len = SigmaWitnessLayout::required_v_len(geometry, &pad)?;
        let required = required_zk_shared_matrix_elements(geometry, &pad, first_msg_len)?;
        if expanded.shared_matrix().num_field_elements() < required {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK tail requires {required} shared matrix elements"
            )));
        }
        let mut first_msg_setup =
            FirstMessageCommitSetup::from_expanded(Arc::clone(expanded), first_msg_len)?;
        let layout =
            SigmaWitnessLayout::compute(residual_setup.as_ref(), &pad_setup, &first_msg_setup)?;
        if layout.n_priv > sigma_params.n_priv || layout.n_pub != sigma_params.n_pub {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK witness layout exceeds the certified response geometry".into(),
            ));
        }
        if sigma_params.transport_params().is_some() {
            // Fix 2: TransportMod5 admits no public coordinates and requires
            // the private response to be a whole number of R_64 blocks.
            // `layout.n_pub == sigma_params.n_pub` holds by the check above.
            if sigma_params.n_pub != 0
                || !layout.public_spans.is_empty()
                || !layout.n_priv.is_multiple_of(crate::CHALLENGE_RING_DIM)
                || !sigma_params
                    .n_priv
                    .is_multiple_of(crate::CHALLENGE_RING_DIM)
            {
                return Err(AkitaError::InvalidSetup(
                    "TransportMod5 requires n_pub == 0 and 64-aligned n_priv".into(),
                ));
            }
            // Enforce the certified-box cap at setup time so a stock Z24..Z31
            // completion verifier fails closed immediately when wired to
            // TransportMod5 (review F19, finding F19-1 / open point O3).
            let max_cert_box = completion_pcs.certified_setup_response_box()?;
            let cap = crate::completion::transport_max_certified_response_box()?;
            if max_cert_box > cap {
                return Err(AkitaError::InvalidSetup(format!(
                    "transport completion setup certified response box {max_cert_box} exceeds cap {cap}"
                )));
            }
        }
        let dom_z = 1usize << sigma_params.projection_plan.nu_z();
        if layout.n_z > dom_z {
            return Err(AkitaError::InvalidSetup(format!(
                "active witness length N_z={} exceeds projection domain 2^{}={dom_z}",
                layout.n_z,
                sigma_params.projection_plan.nu_z()
            )));
        }
        if let Some(residual) = &mut residual_setup {
            use crate::pad_commit::matrix::PadMatrixImpl as Pad;
            use crate::sigma::residual::matrix::ResidualMatrixImpl as Residual;

            match (pad_setup.matrix_mut(), residual.matrix_mut()) {
                (Pad::D128(p), Residual::D128(a)) => p.prefix.share(&mut a.prefix),
                (Pad::D256(p), Residual::D256(a)) => p.prefix.share(&mut a.prefix),
                (Pad::D512(p), Residual::D512(a)) => p.prefix.share(&mut a.prefix),
                _ => return Err(invalid_binding()),
            }
        }
        {
            let mut compressors =
                vec![&mut pad_setup.compression, &mut first_msg_setup.compression];
            if let Some(residual) = &mut residual_setup {
                compressors.push(&mut residual.u_res_compression);
            }
            crate::pad_commit::TwoLevelBinaryCompression::share_prepared_prefixes(&mut compressors);
        }
        Ok(Self {
            pad_setup,
            residual_setup,
            first_msg_setup,
            layout,
            sigma_params,
            completion_pcs,
        })
    }
}

impl<
        F: Field + CanonicalEncoding,
        E: jolt_field::ExtField<F>,
        Pcs,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > ProfileSetup<F, E, Pcs, D, D1, D2, N, S>
{
    /// Pad commitment setup (`A_p`, `L`, 2-level binary compression).
    #[inline]
    #[must_use]
    pub fn pad_setup(&self) -> &PadCommitmentSetup<F, E, D1, D2, N> {
        &self.pad_setup
    }

    /// Optional Akita cut-level residual commitment setup (`A_res`, `[B_res | B'_res]`, `u_res` compression).
    #[inline]
    #[must_use]
    pub fn residual_setup(&self) -> Option<&ResidualCommitmentSetup<F, D1, D2, N>> {
        self.residual_setup.as_ref()
    }

    /// Binding first-message commitment setup (`A_fm`, 2-level binary compression).
    #[inline]
    #[must_use]
    pub fn first_msg_setup(&self) -> &FirstMessageCommitSetup<F, D, D1, D2, N, S> {
        &self.first_msg_setup
    }

    /// Deterministic Group 0 / Group 1 witness offset layout.
    #[inline]
    #[must_use]
    pub fn layout(&self) -> &SigmaWitnessLayout {
        &self.layout
    }

    /// Checked Σ-protocol and structured projection parameters.
    #[inline]
    #[must_use]
    pub fn sigma_params(&self) -> &SigmaParams {
        &self.sigma_params
    }

    /// Underlying clear completion PCS verifier/prover.
    #[inline]
    #[must_use]
    pub fn completion_pcs(&self) -> &Pcs {
        &self.completion_pcs
    }
}
