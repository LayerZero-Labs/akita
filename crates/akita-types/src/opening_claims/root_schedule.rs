use super::OpeningClaims;
use akita_error::AkitaError;
use akita_params::{FoldSchedule, GrindingPlan};

impl<E: Clone, C> OpeningClaims<'_, E, C> {
    /// Extension seam: select root query geometry while retaining the ordinary suffix cursor.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    ///
    /// A binary root replaces the ordinary root queries. Its ring-switch
    /// challenge is priced for the mixed root's degree unless the claims hold
    /// a single P64 binary group, whose rows have a smaller degree there.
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
        if ordinary.root_row_batching() != akita_params::RootRowBatching::Independent
            && self
                .groups()
                .iter()
                .any(|group| !matches!(group.kind(), super::GroupClaimKind::Ordinary))
        {
            return Err(AkitaError::InvalidSetup(
                "configured root row requires ordinary claims in every group".into(),
            ));
        }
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
            return crate::binary::root_grinding_plan_for_degree(
                &ordinary,
                manifest.field_profile(),
                &[akita_error::checked::product([
                    manifest.descriptor().index_map().columns(),
                    manifest.descriptor().polynomials().len(),
                ])
                .ok_or(AkitaError::InvalidProof)?],
                domain_len,
                root_ring_switch_degree(manifest.field_profile(), self.groups().len()),
            );
        }
        let _ = schedule;
        Ok(ordinary)
    }
}

/// Largest degree in the ring-switch challenge of any row of the binary root
/// that claims of `groups` groups open under `field`.
///
/// The verifier compiles a root with no ordinary profile exactly when the
/// claims hold one group, and the rows of such a root are bounded by the
/// scalar ring for the P64 profile only. Every other root keeps the mixed
/// root's degree.
#[cfg(feature = "binary")]
fn root_ring_switch_degree(
    field: akita_params::binary_setup::BinaryFieldProfile,
    groups: usize,
) -> usize {
    if groups == 1 && field == akita_params::binary_setup::BinaryFieldProfile::P64 {
        crate::binary::PURE_P64_ROOT_MAX_NATIVE_DEGREE
    } else {
        crate::binary::MIXED_ROOT_MAX_NATIVE_DEGREE
    }
}

#[cfg(all(test, feature = "binary"))]
mod tests {
    use super::root_ring_switch_degree;
    use akita_params::binary_setup::BinaryFieldProfile;
    use akita_params::{GrindingPlan, GrindingSite};

    /// Loss, proof-of-work bits and nonce bits at the ring-switch challenge of
    /// the root that claims of `groups` groups open.
    fn ring_switch_charge(field: BinaryFieldProfile, groups: usize) -> (u64, u8, u8) {
        let ordinary = GrindingPlan::new(Vec::new(), field.challenge_order().unwrap()).unwrap();
        let plan = crate::binary::root_grinding_plan_for_degree(
            &ordinary,
            field,
            &[2],
            1 << 17,
            root_ring_switch_degree(field, groups),
        )
        .unwrap();
        let run = plan
            .runs()
            .iter()
            .find(|run| matches!(run.site(), GrindingSite::RingSwitchAlpha { level: 0 }))
            .unwrap();
        (run.loss_factor(), run.grind_bits(), run.nonce_bits())
    }

    #[test]
    fn only_a_single_p64_group_is_priced_below_the_mixed_degree() {
        assert_eq!(ring_switch_charge(BinaryFieldProfile::P64, 1), (161, 8, 15));
        for (field, groups) in [
            (BinaryFieldProfile::P64, 2),
            (BinaryFieldProfile::P128, 1),
            (BinaryFieldProfile::P128, 2),
        ] {
            assert_eq!(ring_switch_charge(field, groups), (648, 10, 17));
        }
    }
}
