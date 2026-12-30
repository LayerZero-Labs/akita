use akita_algebra::{CanonicalEncoding, Field};
use akita_error::AkitaError;
use akita_params::sis::{
    min_secure_l2_rank, sis_l2_table_key_for_collision_sq, SisL2TableDigest,
    DEFAULT_SIS_SECURITY_POLICY,
};
use akita_params::zk::{
    transport::WEAK_OPENING_FACTOR, ResidualGeometry, MIN_RESIDUAL_SIGMA_BINDING_RANK,
};
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use alloc::{format, sync::Arc};
use jolt_zk::masking::PadLayout;

use crate::completion::CompletionZWidth;
use crate::pad_commit::{PadCommitmentParams, PadCommitmentSetup};
use crate::sigma::{
    first_message_matrix_elements, slices_for_profile, FirstMessageCommitSetup,
    ResidualCommitmentSetup, ResidualDimensions, SigmaParams, SigmaWitnessLayout,
};

/// Exact public stream prefix length for the active Akita ZK tail matrices.
/// The matrix views overlap at offset zero, so the required length is the maximum.
pub fn required_zk_shared_matrix_elements(
    residual: Option<&ResidualGeometry>,
    pad: &PadCommitmentParams,
    first_msg_len: usize,
) -> Result<usize, AkitaError> {
    let dimensions = residual
        .map(|g| ResidualDimensions::new(g, pad.modulus_profile))
        .transpose()?;
    shared_matrix_elements(dimensions.as_ref(), pad, first_msg_len)
}

fn shared_matrix_elements(
    residual: Option<&ResidualDimensions>,
    pad: &PadCommitmentParams,
    first_msg_len: usize,
) -> Result<usize, AkitaError> {
    Ok(residual
        .map_or(0, |r| r.matrix_elements)
        .max(pad.required_matrix_elements()?)
        .max(first_message_matrix_elements(
            pad.modulus_profile,
            first_msg_len,
            slices_for_profile(pad.modulus_profile)?,
        )?))
}

// Spec A14 step 1 commits z directly with a signed width covering β, so the
// width must hold every value in [-β, β].
fn check_completion_width(
    pcs: &impl CompletionZWidth,
    sigma_params: &SigmaParams,
) -> Result<(), AkitaError> {
    let Some(width) = pcs.completion_z_width() else {
        return Ok(());
    };
    let beta = sigma_params.z_linf_bound();
    let covers = width
        .checked_sub(1)
        .and_then(|shift| 1u64.checked_shl(shift))
        .is_some_and(|edge| u64::from(beta) < edge);
    if !covers {
        return Err(AkitaError::InvalidSetup(format!(
            "completion z width {width} does not cover the response bound {beta}"
        )));
    }
    Ok(())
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
    pad_layout: PadLayout,
    layout: SigmaWitnessLayout,
    sigma_params: SigmaParams,
    completion_pcs: Pcs,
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
    /// Derive only the public tail's required setup prefix for verification.
    ///
    /// The caller provides the completion verifier for its selected row.
    /// This constructor derives the coefficient matrices from the seed and
    /// leaves the prover's CRT-NTT caches uninitialized. It derives the
    /// response parameters from the layout ([`SigmaParams`]) and rejects a
    /// completion verifier whose z width does not cover the response bound.
    pub fn new_verifier_only(
        seed: AkitaSetupSeed,
        pad_params: PadCommitmentParams,
        pad_layout: &PadLayout,
        residual: Option<(ResidualGeometry, usize)>,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError>
    where
        Pcs: CompletionZWidth,
    {
        if pad_layout.num_pads != pad_params.num_pads
            || pad_layout.operand_pads.len() != pad_params.num_operand_pads
        {
            return Err(AkitaError::InvalidSetup(
                "pad layout counts differ from the supplied geometry".into(),
            ));
        }
        let (first_msg_len, required, sigma_params) = Self::preflight(
            &pad_params,
            residual.as_ref().map(|(geometry, len)| (geometry, *len)),
        )?;
        check_completion_width(&completion_pcs, &sigma_params)?;
        let expanded = Arc::new(AkitaExpandedSetup::derive_stream(seed, required)?);
        let pad = PadCommitmentSetup::from_expanded(
            Arc::clone(&expanded),
            pad_params,
            pad_layout.operand_pads.clone(),
        )?;
        let residual = residual
            .map(|(geometry, w_k_len)| ResidualCommitmentSetup::new(geometry, expanded, w_k_len))
            .transpose()?;
        Self::assemble(
            pad,
            pad_layout.clone(),
            residual,
            sigma_params,
            completion_pcs,
            first_msg_len,
        )
    }

    // Size the response from the layout and check every binding rank before
    // deriving any coefficients. Both constructors run this check.
    fn preflight(
        pad: &PadCommitmentParams,
        residual: Option<(&ResidualGeometry, usize)>,
    ) -> Result<(usize, usize, SigmaParams), AkitaError> {
        let invalid_binding = || {
            AkitaError::InvalidSetup(
                "Akita ZK residual binding parameters fail the SIS certificate".into(),
            )
        };
        if crate::TwoLevelBinaryCompression::<F, D1, D2, N>::profile()? != pad.modulus_profile
            || E::DEGREE != pad.claim_extension_degree()
            || D != pad.modulus_profile.field_bits() as usize
            || S != slices_for_profile(pad.modulus_profile)?
        {
            return Err(AkitaError::InvalidSetup(
                "incorrect field or matrix dimensions for the modulus profile".into(),
            ));
        }
        let dimensions = residual
            .map(|(geometry, _)| ResidualDimensions::new(geometry, pad.modulus_profile))
            .transpose()?;
        let geometry = residual.map(|(g, _)| g);
        let first_msg_len = SigmaWitnessLayout::required_v_len(geometry, pad)?;
        let required = shared_matrix_elements(dimensions.as_ref(), pad, first_msg_len)?;
        let sigma_params = SigmaParams::for_layout(
            residual
                .zip(dimensions.as_ref())
                .map(|((geometry, len), dimensions)| (geometry, dimensions, len)),
            pad,
        )?;
        let collision = u128::from(WEAK_OPENING_FACTOR)
            .pow(2)
            .checked_mul(sigma_params.z_l2_sq_bound())
            .ok_or_else(invalid_binding)?;
        let key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            pad.modulus_profile,
            pad.ring_dim as u32,
            collision,
        )
        .ok_or_else(invalid_binding)?;
        let check_rank = |key, rank, cols| {
            rank >= MIN_RESIDUAL_SIGMA_BINDING_RANK
                && min_secure_l2_rank(key, cols).is_some_and(|needed| rank >= needed)
        };
        if !check_rank(key, pad.rank_p, pad.total_cols as u64) {
            return Err(invalid_binding());
        }
        if let Some(geometry) = geometry {
            let inner = &geometry.profile.inner.matrix;
            let outer = &geometry.profile.outer.matrix;
            let residual_key = sis_l2_table_key_for_collision_sq(
                DEFAULT_SIS_SECURITY_POLICY,
                SisL2TableDigest::CURRENT,
                pad.modulus_profile,
                inner.ring_dimension() as u32,
                collision,
            )
            .ok_or_else(invalid_binding)?;
            if !check_rank(
                residual_key,
                inner.output_rank(),
                inner.input_width() as u64,
            ) || !check_rank(
                residual_key,
                outer.output_rank(),
                outer.input_width() as u64,
            ) {
                return Err(invalid_binding());
            }
        }
        Ok((first_msg_len, required, sigma_params))
    }

    /// Construct and validate a complete [`AkitaZkSetup`] from its components.
    ///
    /// Deterministically derives `A_fm` ([`FirstMessageCommitSetup`]), the
    /// exact Group 0 / Group 1 [`SigmaWitnessLayout`] and the response
    /// parameters ([`SigmaParams`]). Rejects a pad layout that disagrees
    /// with `pad_setup`, and a completion PCS whose z width does not cover
    /// the response bound.
    pub fn new(
        pad_setup: PadCommitmentSetup<F, E, D1, D2, N>,
        pad_layout: &PadLayout,
        residual_setup: Option<ResidualCommitmentSetup<F, D1, D2, N>>,
        completion_pcs: Pcs,
    ) -> Result<Self, AkitaError>
    where
        Pcs: CompletionZWidth,
    {
        pad_setup.validate_layout(pad_layout).map_err(|_| {
            AkitaError::InvalidSetup("pad layout differs from the pad setup".into())
        })?;
        let (first_msg_len, required, sigma_params) = Self::preflight(
            &pad_setup.params(),
            residual_setup.as_ref().map(|r| (r.geometry(), r.w_k_len())),
        )?;
        check_completion_width(&completion_pcs, &sigma_params)?;
        if pad_setup.expanded().shared_matrix().num_field_elements() < required {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK tail requires {required} shared matrix elements"
            )));
        }
        Self::assemble(
            pad_setup,
            pad_layout.clone(),
            residual_setup,
            sigma_params,
            completion_pcs,
            first_msg_len,
        )
    }

    fn assemble(
        mut pad_setup: PadCommitmentSetup<F, E, D1, D2, N>,
        pad_layout: PadLayout,
        mut residual_setup: Option<ResidualCommitmentSetup<F, D1, D2, N>>,
        sigma_params: SigmaParams,
        completion_pcs: Pcs,
        first_msg_len: usize,
    ) -> Result<Self, AkitaError> {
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
        let mut first_msg_setup =
            FirstMessageCommitSetup::from_expanded(Arc::clone(expanded), first_msg_len)?;
        let layout =
            SigmaWitnessLayout::compute(residual_setup.as_ref(), &pad_setup, &first_msg_setup)?;
        if let Some(residual) = &mut residual_setup {
            use crate::pad_commit::matrix::PadMatrixImpl as Pad;
            use crate::sigma::residual::matrix::ResidualMatrixImpl as Residual;

            match (pad_setup.matrix_mut(), residual.matrix_mut()) {
                (Pad::D128(p), Residual::D128(a)) => p.prefix.share(&mut a.prefix),
                (Pad::D256(p), Residual::D256(a)) => p.prefix.share(&mut a.prefix),
                (Pad::D512(p), Residual::D512(a)) => p.prefix.share(&mut a.prefix),
                // Distinct ring dimensions need separate NTT caches.
                _ => {}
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
            pad_layout,
            layout,
            sigma_params,
            completion_pcs,
        })
    }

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

    /// Pad layout the setup was built for: pad count, auxiliary range and
    /// operand pads.
    #[inline]
    #[must_use]
    pub fn pad_layout(&self) -> &PadLayout {
        &self.pad_layout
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AkitaZkProfile, PadSlotLocation, Q128Profile, Q64Ext2Profile};
    use jolt_field::{Ext2, Prime128Offset6A23801F, Prime64Offset59, Zero};
    use jolt_zk::masking::PadIndex;

    fn residual_geometry() -> ResidualGeometry {
        use akita_params::sis::SisTableDigest;
        use akita_params::zk::AkitaZkConfig;
        use akita_params::{
            BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
            InnerCommitMatrixParams, OuterCommitMatrixParams, PolynomialGroupLayout, RoleParams,
        };

        let modulus = Q128Profile::MODULUS_PROFILE;
        let policy = DEFAULT_SIS_SECURITY_POLICY;
        let digest = SisTableDigest::CURRENT;
        let inner = InnerCommitMatrixParams::new_unchecked(policy, digest, modulus, 4, 4, 8, 256);
        // Two blocks of four rows with 32 digits each, plus 129 Q128 blinding columns.
        let outer = OuterCommitMatrixParams::new_unchecked(policy, digest, modulus, 4, 385, 8, 256);
        ResidualGeometry {
            config: AkitaZkConfig::new(2, 7, 256).unwrap(),
            cut_level: 2,
            witness_log_basis: 4,
            profile: GroupCommitPhaseParams {
                version: GroupCommitPhaseParams::VERSION,
                group: PolynomialGroupLayout::new(3, 1),
                blocks: BlockGeometry::new(8, 4, 2),
                outer_slice_count: CommitmentSliceCount::ONE,
                inner: RoleParams::new(GadgetDigits::new(4, 1), inner),
                outer: RoleParams::new(GadgetDigits::new(4, 32), outer),
                blinding_cols: 129,
            },
            randomness_log_basis: 4,
            public_spans: Vec::new(),
        }
    }

    #[test]
    fn verifier_preflight_counts_the_entire_padded_residual() {
        type Setup = AkitaZkSetup<Q128Profile, ()>;
        let layout = PadLayout::new(1, 0).unwrap();
        let geometry = residual_geometry();
        let padded = 8 * 256;
        let logical = padded - 5;
        let (plan, pad) =
            PadCommitmentParams::plan_for_residual(&geometry, logical, &layout).unwrap();
        let n_z = padded + (256 + 129) * 256 + pad.total_digits();
        assert_eq!(plan.n_z(), n_z);
        let check = |g, len| Setup::preflight(&pad, Some((g, len)));
        let (first, required, sigma) = check(&geometry, logical).unwrap();
        // The setup sizes the response from its layout exactly as the planner does.
        assert_eq!(
            (sigma.n_z(), sigma.sigma(), sigma.z_l2_sq_bound()),
            (plan.n_z(), plan.sigma(), plan.z_l2_sq_bound())
        );
        assert_eq!(
            (sigma.z_linf_bound(), sigma.projection_plan()),
            (plan.z_linf_bound(), plan.projection())
        );
        // A shorter logical witness lowers B², never the caller.
        assert!(check(&geometry, 1).unwrap().2.sigma() < sigma.sigma());
        for len in [0, padded + 1] {
            assert!(matches!(
                check(&geometry, len),
                Err(AkitaError::InvalidSetup(_))
            ));
        }
        let mut changed = geometry.clone();
        changed.profile.blinding_cols += 1;
        assert!(matches!(
            check(&changed, logical),
            Err(AkitaError::InvalidSetup(_))
        ));

        let setup = Setup::new_verifier_only(
            [17; 32].into(),
            pad,
            &layout,
            Some((geometry.clone(), logical)),
            (),
        )
        .unwrap();
        assert_eq!(setup.sigma_params(), &sigma);
        assert_eq!(setup.layout().n_z, n_z);
        assert_eq!(setup.layout().first_msg_len, first);
        let expanded = setup.pad_setup().expanded();
        assert_eq!(expanded.shared_matrix().num_field_elements(), required);
        let residual = setup.residual_setup().unwrap();
        assert_eq!(residual.w_k_len(), logical);
        assert_eq!(residual.w_k_padded_len(), padded);
        assert_eq!(residual.t_hat_res_len(), 256 * 256);
        assert_eq!(residual.r_res_len(), 129 * 256);

        let pad_setup = PadCommitmentSetup::from_expanded(
            Arc::clone(expanded),
            pad,
            layout.operand_pads.clone(),
        )
        .unwrap();
        let direct = ResidualCommitmentSetup::new(geometry, Arc::clone(expanded), logical).unwrap();
        let assembled = Setup::new(pad_setup, &layout, Some(direct), ()).unwrap();
        assert_eq!(assembled.layout(), setup.layout());
        assert_eq!(assembled.sigma_params(), &sigma);
        assert_eq!(assembled.pad_layout(), &layout);
        let pad_setup = PadCommitmentSetup::from_expanded(Arc::clone(expanded), pad, Vec::new());
        assert!(matches!(
            Setup::new(pad_setup.unwrap(), &PadLayout::new(2, 0).unwrap(), None, ()),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    #[test]
    fn residual_setup_rechecks_gadget_digits_before_sizing() {
        use akita_params::GadgetDigits;
        type F = Prime128Offset6A23801F;
        let geometry = residual_geometry();
        let pad = PadCommitmentParams::new(
            Q128Profile::MODULUS_PROFILE,
            256,
            4,
            &PadLayout::new(1, 0).unwrap(),
        )
        .unwrap();
        let first = SigmaWitnessLayout::required_v_len(Some(&geometry), &pad).unwrap();
        let required = required_zk_shared_matrix_elements(Some(&geometry), &pad, first).unwrap();
        let expanded =
            Arc::new(AkitaExpandedSetup::<F>::derive_stream([31; 32].into(), required).unwrap());
        let build = |g| ResidualCommitmentSetup::<F>::new(g, Arc::clone(&expanded), 2048);
        assert!(build(geometry.clone()).is_ok());
        let mut two_planes = geometry.clone();
        two_planes.profile.inner.digits.num_digits = 2;
        assert!(matches!(
            build(two_planes),
            Err(AkitaError::InvalidSetup(_))
        ));
        for digits in [GadgetDigits::new(64, 32), GadgetDigits::new(4, 0)] {
            let mut changed = geometry.clone();
            changed.profile.outer.digits = digits;
            assert!(matches!(
                required_zk_shared_matrix_elements(Some(&changed), &pad, first),
                Err(AkitaError::InvalidSetup(_))
            ));
            assert!(matches!(build(changed), Err(AkitaError::InvalidSetup(_))));
        }
    }

    #[test]
    fn gadget_adjoint_checks_both_block_ends() {
        use jolt_field::{Prime128Offset6A23801F as F, Ring};
        let geometry = residual_geometry();
        let dims = ResidualDimensions::new(&geometry, Q128Profile::MODULUS_PROFILE).unwrap();
        let expanded =
            AkitaExpandedSetup::<F>::derive_stream([37; 32].into(), dims.matrix_elements).unwrap();
        let setup = ResidualCommitmentSetup::<F>::new(geometry, Arc::new(expanded), 2048).unwrap();
        let eta = [F::from_u64(3); 11];
        let point = [F::from_u64(5); 16];
        let scale = F::from_u64(7);
        let eval = |row, col| setup.eval_g_outer_transpose_mle_le(&eta, scale, row, col, &point);
        let row = (1 << eta.len()) - setup.inner_rank() * setup.ring_dim();
        let col = (1 << point.len()) - setup.inner_rank() * setup.outer_digits() * setup.ring_dim();
        let weights = akita_algebra::eq_evals_mapped(&eta, |weight| weight * scale).unwrap();
        let dense = setup.eval_g_outer_transpose(&weights[row..]).unwrap();
        assert_eq!(
            eval(row, col).unwrap(),
            crate::eval_segment_mle_le(col, &dense, &point).unwrap()
        );
        let last_aligned = usize::MAX - (setup.ring_dim() - 1);
        for offset in [row + setup.ring_dim(), 1 << eta.len(), last_aligned] {
            assert!(matches!(
                eval(offset, col),
                Err(AkitaError::InvalidInput(_))
            ));
        }
        for offset in [col + setup.ring_dim(), 1 << point.len(), last_aligned] {
            assert!(matches!(
                eval(row, offset),
                Err(AkitaError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn verifier_setup_checks_layout_and_includes_both_q64_blinding_rows() {
        type Setup = AkitaZkSetup<Q64Ext2Profile, ()>;
        let layout = PadLayout::new(1, 0).unwrap();
        let params =
            PadCommitmentParams::new(Q64Ext2Profile::MODULUS_PROFILE, 256, 6, &layout).unwrap();
        let n_z = params.total_digits();
        let build = |layout: &PadLayout| {
            Setup::new_verifier_only([19; 32].into(), params, layout, None, ())
        };
        assert!(matches!(
            build(&PadLayout::new(2, 0).unwrap()),
            Err(AkitaError::InvalidSetup(_))
        ));
        let setup = build(&layout).unwrap();
        assert_eq!(setup.layout().n_z, n_z);
        // A pad-only response counts only pad and blinding digits in B².
        let b_sq = params.nonzero_digit_bound() as u128 * 64;
        let bounds =
            akita_params::zk::l2_plan::ResponseBounds::new(Q64Ext2Profile::MODULUS_U128, n_z, b_sq)
                .unwrap();
        let sigma = setup.sigma_params();
        assert_eq!((sigma.n_z(), sigma.sigma()), (n_z, bounds.sigma()));
        assert_eq!(setup.layout().n_aux, 302_976);
        let required =
            required_zk_shared_matrix_elements(None, &params, setup.layout().first_msg_len)
                .unwrap();
        let pad = setup.pad_setup();
        assert_eq!(
            pad.expanded().shared_matrix().num_field_elements(),
            required
        );
        assert!(required >= (params.rank_p + 2) * n_z);
        let weights = [Ext2::<Prime64Offset59>::zero(); 64];
        let point = vec![Ext2::<Prime64Offset59>::zero(); sigma.projection_plan().nu_z() as usize];
        assert!(pad.eval_l_transpose_mle_le(1, &weights, 0, &point).is_ok());
        assert!(pad.eval_l_transpose_mle_le(2, &weights, 0, &point).is_err());
        assert!(pad
            .eval_l_transpose_mle_le(0, &weights, usize::MAX, &point)
            .is_err());
        assert!(pad
            .eval_l_transpose_mle_le(0, &weights, 1, &point[..8])
            .is_err());
    }

    #[test]
    fn q128_pad_setup_checks_capacity_and_preserves_operand_order() {
        type F = Prime128Offset6A23801F;
        let mut layout = PadLayout::new(4, 0).unwrap();
        layout.operand_pads = vec![PadIndex(3), PadIndex(1)];
        let params =
            PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 256, 3, &layout).unwrap();
        let required = params.required_matrix_elements().unwrap();
        let build = |len| {
            let expanded = AkitaExpandedSetup::<F>::derive_stream([23; 32].into(), len).unwrap();
            PadCommitmentSetup::<F>::from_expanded(
                Arc::new(expanded),
                params,
                layout.operand_pads.clone(),
            )
        };
        assert!(matches!(
            build(required - 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        let pad = build(required).unwrap();
        assert_eq!(
            pad.pad_location(PadIndex(3)),
            Some(PadSlotLocation::ConstOp { op_index: 0 })
        );
        assert_eq!(
            pad.pad_location(PadIndex(2)),
            Some(PadSlotLocation::Regular { regular_slot: 1 })
        );
        pad.validate_layout(&layout).unwrap();
        layout.operand_pads.reverse();
        assert!(pad.validate_layout(&layout).is_err());
    }

    #[test]
    fn invalid_pad_counts_and_indices_fail_before_stream_derivation() {
        let mut layout = PadLayout::new(2, 0).unwrap();
        let params = |layout: &PadLayout| {
            PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 256, 3, layout)
        };
        let mut changed = params(&layout).unwrap();
        changed.total_cols += 1;
        assert!(changed.required_matrix_elements().is_err());
        layout.operand_pads = vec![PadIndex(1), PadIndex(1)];
        assert!(params(&layout).is_err());
        layout.operand_pads = vec![PadIndex(2)];
        assert!(params(&layout).is_err());
        layout.operand_pads.clear();
        layout.num_pads = usize::MAX;
        assert!(params(&layout).is_err());
    }

    #[test]
    fn setup_rejects_a_completion_z_width_below_the_response_bound() {
        use akita_config::CommitmentConfig;

        // A completion PCS that only reports its z width.
        struct Width(u32);
        impl CompletionZWidth for Width {
            fn completion_z_width(&self) -> Option<u32> {
                Some(self.0)
            }
        }
        type Setup = AkitaZkSetup<Q128Profile, Width>;
        let params = |num_pads| {
            let layout = PadLayout::new(num_pads, 0).unwrap();
            let params =
                PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, 256, 6, &layout).unwrap();
            (layout, params)
        };
        let build = |num_pads, width| {
            let (layout, params) = params(num_pads);
            Setup::new_verifier_only([29; 32].into(), params, &layout, None, Width(width))
        };
        // This response bound needs 20 signed bits. The setup rejects a
        // `CompletionZ19` verifier before it derives any matrix.
        let beta = Setup::preflight(&params(32_768).1, None)
            .unwrap()
            .2
            .z_linf_bound();
        assert!((1 << 18..1 << 19).contains(&beta));
        let z19 = crate::CompletionZ19::decomposition().log_commit_bound;
        assert!(matches!(
            build(32_768, z19),
            Err(AkitaError::InvalidSetup(reason)) if reason.contains("does not cover")
        ));
        // A small layout accepts its narrowest width and rejects one bit less.
        let beta = build(1, 64).unwrap().sigma_params().z_linf_bound();
        let narrowest = u32::BITS - beta.leading_zeros() + 1;
        assert!(build(1, narrowest).is_ok());
        assert!(matches!(
            build(1, narrowest - 1),
            Err(AkitaError::InvalidSetup(_))
        ));
    }
}
