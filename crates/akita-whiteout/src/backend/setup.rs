use akita_algebra::{CanonicalEncoding, Field};
use akita_error::AkitaError;
use akita_params::sis::{
    min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisModulusProfileId,
    DEFAULT_SIS_SECURITY_POLICY,
};
use akita_params::whiteout::{
    ResidualGeometry, DEFAULT_WEAK_OPENING_FACTOR, MIN_RESIDUAL_SIGMA_BINDING_RANK,
};
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use alloc::{format, sync::Arc};
use jolt_zk::masking::PadLayout;

use crate::pad_commit::{PadCommitmentParams, PadCommitmentSetup};
use crate::sigma::{
    anchor_matrix_elements, first_message_matrix_elements, FirstMessageCommitSetup,
    ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout,
};

/// Exact public stream prefix length for the active Akita ZK tail matrices.
pub fn required_zk_shared_matrix_elements(
    anchor: Option<&ResidualGeometry>,
    pad: &PadCommitmentParams,
    v_len: usize,
) -> Result<usize, AkitaError> {
    let anchor_elements = anchor.map(anchor_matrix_elements).transpose()?.unwrap_or(0);
    Ok(anchor_elements
        .max(pad.required_matrix_elements()?)
        .max(first_message_matrix_elements(v_len)?))
}

/// Complete public setup for [`WhiteoutBackend`](super::WhiteoutBackend).
pub struct WhiteoutSetup<F: Field + CanonicalEncoding, Pcs> {
    pub(super) pad_setup: PadCommitmentSetup<F>,
    pub(super) anchor_setup: Option<ResidualAnchorSetup<F>>,
    pub(super) first_msg_setup: FirstMessageCommitSetup<F>,
    pub(super) layout: SigmaWitnessLayout,
    pub(super) sigma_params: SigmaParams,
    pub(super) completion_pcs: Pcs,
}

impl<F: Field + CanonicalEncoding, Pcs> WhiteoutSetup<F, Pcs> {
    /// Derive only the public tail's required setup prefix for verification.
    ///
    /// The caller provides the completion verifier for its selected row.
    /// This constructor derives the coefficient matrices from the seed and
    /// leaves the prover's CRT-NTT caches uninitialized.
    pub fn new_verifier_only(
        seed: AkitaSetupSeed,
        pad_params: PadCommitmentParams,
        pad_layout: &PadLayout,
        anchor: Option<(ResidualGeometry, usize)>,
        sigma_params: SigmaParams,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError> {
        let geometry = anchor.as_ref().map(|(geometry, _)| geometry);
        let v_len = SigmaWitnessLayout::required_v_len(geometry, &pad_params)?;
        let required = required_zk_shared_matrix_elements(geometry, &pad_params, v_len)?;
        let expanded = Arc::new(AkitaExpandedSetup::derive_stream(seed, required)?);
        let pad = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            pad_params,
            pad_layout.operand_pads.clone(),
        )?;
        let anchor = anchor
            .map(|(geometry, w_k_len)| ResidualAnchorSetup::new(geometry, expanded, w_k_len))
            .transpose()?;
        Self::new(pad, anchor, sigma_params, completion_pcs)
    }

    /// Construct and validate a complete [`WhiteoutSetup`] from its components.
    ///
    /// Deterministically derives `A_D` ([`FirstMessageCommitSetup`]) and the
    /// exact Group 0 / Group 1 [`SigmaWitnessLayout`], checking that `N_z <= 2^{nu_z}`.
    pub fn new(
        #[cfg_attr(not(feature = "prover"), allow(unused_mut))] mut pad_setup: PadCommitmentSetup<
            F,
        >,
        #[cfg_attr(not(feature = "prover"), allow(unused_mut))] mut anchor_setup: Option<
            ResidualAnchorSetup<F>,
        >,
        sigma_params: SigmaParams,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError> {
        let invalid_binding = || {
            AkitaError::InvalidSetup(
                "Whiteout residual binding parameters fail the SIS certificate".into(),
            )
        };
        let pad = pad_setup.params();
        let collision = u128::from(DEFAULT_WEAK_OPENING_FACTOR)
            .pow(2)
            .checked_mul(sigma_params.h_z)
            .ok_or_else(invalid_binding)?;
        let key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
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
        if let Some(anchor) = &anchor_setup {
            let outer_width = (anchor.t_hat_a_len() + anchor.r_a_len()) / anchor.ring_dim();
            if anchor.ring_dim() != pad.ring_dim
                || !check_rank(anchor.n_a(), anchor.cols_a() as u64)
                || !check_rank(anchor.n_b(), outer_width as u64)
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
                "inconsistent Whiteout response bounds".into(),
            ));
        }
        // Each equation block applies one offset-zero shared matrix to one
        // witness segment. It links to other segments through an image or a
        // gadget. No block takes M*x + M*y on independent inputs, so aliasing
        // the public storage does not add an (e_i, -e_i) cancellation kernel.
        let expanded = pad_setup.expanded();
        if anchor_setup
            .as_ref()
            .is_some_and(|anchor| !Arc::ptr_eq(expanded, anchor.expanded()))
        {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK tail requires one shared expanded setup".into(),
            ));
        }
        let geometry = anchor_setup.as_ref().map(ResidualAnchorSetup::geometry);
        let v_len = SigmaWitnessLayout::required_v_len(geometry, &pad)?;
        let required = required_zk_shared_matrix_elements(geometry, &pad, v_len)?;
        if expanded.shared_matrix().num_field_elements() < required {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK tail requires {required} shared matrix elements"
            )));
        }
        #[cfg_attr(not(feature = "prover"), allow(unused_mut))]
        let mut first_msg_setup =
            FirstMessageCommitSetup::from_expanded(Arc::clone(expanded), v_len)?;
        let layout =
            SigmaWitnessLayout::compute(anchor_setup.as_ref(), &pad_setup, &first_msg_setup)?;
        if layout.n_priv > sigma_params.n_priv || layout.n_pub != sigma_params.n_pub {
            return Err(AkitaError::InvalidSetup(
                "Whiteout witness layout exceeds the certified response geometry".into(),
            ));
        }
        let dom_z = 1usize << sigma_params.projection_plan.nu_z();
        if layout.n_z > dom_z {
            return Err(AkitaError::InvalidSetup(format!(
                "active witness length N_z={} exceeds projection domain 2^{}={dom_z}",
                layout.n_z,
                sigma_params.projection_plan.nu_z()
            )));
        }
        #[cfg(feature = "prover")]
        {
            let mut compressors =
                vec![&mut pad_setup.compression, &mut first_msg_setup.compression];
            if let Some(anchor) = &mut anchor_setup {
                compressors.push(&mut anchor.u_a_compression);
            }
            crate::pad_commit::TwoLevelBinaryCompression::share_prover_tables(&mut compressors);
        }
        Ok(Self {
            pad_setup,
            anchor_setup,
            first_msg_setup,
            layout,
            sigma_params,
            completion_pcs,
        })
    }

    /// Prepare the public CRT-NTT matrices before starting a proof.
    #[cfg(feature = "prover")]
    pub fn prepare_prover(&self) {
        let anchor = self.anchor_setup.as_ref();
        let pad = &self.pad_setup;
        let first = &self.first_msg_setup;
        let prepare_anchor = || {
            if let Some(anchor) = anchor {
                anchor.prepare_prover();
            }
        };
        #[cfg(feature = "parallel")]
        rayon::join(
            || pad.prepare_prover(),
            || rayon::join(|| first.prepare_prover(), prepare_anchor),
        );
        #[cfg(not(feature = "parallel"))]
        {
            pad.prepare_prover();
            first.prepare_prover();
            prepare_anchor();
        }
    }

    /// Pad commitment setup (`A_p`, `L`, 2-level binary compression).
    #[inline]
    #[must_use]
    pub fn pad_setup(&self) -> &PadCommitmentSetup<F> {
        &self.pad_setup
    }

    /// Optional Akita cut-level residual anchor setup (`A_a`, `[B_a | B'_a]`, `u_a` compression).
    #[inline]
    #[must_use]
    pub fn anchor_setup(&self) -> Option<&ResidualAnchorSetup<F>> {
        self.anchor_setup.as_ref()
    }

    /// Binding first-message commitment setup (`A_D`, 2-level binary compression).
    #[inline]
    #[must_use]
    pub fn first_msg_setup(&self) -> &FirstMessageCommitSetup<F> {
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
