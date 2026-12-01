use super::OpeningClaims;
use akita_error::AkitaError;
use akita_params::{FoldSchedule, GrindingPlan};

impl<E: Clone, C> OpeningClaims<'_, E, C> {
    /// Extension seam: select root query geometry while retaining the ordinary suffix cursor.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    ///
    /// A binary root replaces the ordinary root queries. Its ring-switch
    /// challenge is priced for the mixed root's degree.
    ///
    /// A row selects a binary root's setup transition by its first
    /// successor's setup prefix, and the same ordinary rows serve every kind
    /// of root. A row without that prefix is therefore audited here as the
    /// direct setup row of this root, against the live span of the witness
    /// plan of these claims. Prover and verifier both select the root's plan
    /// here, before either binds the instance descriptor or draws a
    /// challenge, so a row that fails the audit reaches neither transcript.
    /// The plan itself does not depend on the transition.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] naming the failed condition for a
    /// binary root's row without a setup prefix that is not its direct setup
    /// row, and the binary root's own plan errors.
    pub fn root_grinding_plan(
        &self,
        ordinary: GrindingPlan,
        schedule: &FoldSchedule,
    ) -> Result<GrindingPlan, AkitaError> {
        #[cfg(feature = "binary")]
        if let Some(super::GroupClaimKind::Binary {
            manifest, prime, ..
        }) = self.groups().first().map(|group| group.kind())
        {
            let next = schedule.recursive_folds.first().ok_or_else(|| {
                AkitaError::InvalidSetup("binary root requires an ordinary successor".into())
            })?;
            if next.predecessor_setup_contribution_mode()
                == akita_params::SetupContributionMode::Direct
            {
                // A mixed root's ordinary source is the second group of the
                // row's root, as at the root's prover and verifier entries.
                let ordinary_profile = if self.groups().len() > 1 {
                    let groups = schedule.root.params.groups();
                    let group = groups.get(1).ok_or_else(|| {
                        AkitaError::InvalidSetup("mixed binary root row has one group".into())
                    })?;
                    Some(group.profile)
                } else {
                    None
                };
                crate::binary::audit_binary_root_direct_setup_row(
                    schedule,
                    manifest,
                    prime.planes().len(),
                    ordinary_profile,
                )?;
            }
            let domain_len = akita_params::witness_commitment_domain_len(
                schedule.root.output_witness_len,
                next.params.d_a(),
            )?;
            return crate::binary::binary_root_grinding_plan(
                &ordinary,
                manifest.field_profile(),
                &[akita_error::checked::product([
                    manifest.descriptor().index_map().columns(),
                    manifest.descriptor().polynomials().len(),
                ])
                .ok_or(AkitaError::InvalidProof)?],
                domain_len,
                crate::binary::MIXED_ROOT_MAX_NATIVE_DEGREE,
            );
        }
        let _ = schedule;
        Ok(ordinary)
    }
}
