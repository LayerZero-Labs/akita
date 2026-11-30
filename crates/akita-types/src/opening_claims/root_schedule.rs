use super::OpeningClaims;
use akita_error::AkitaError;
use akita_params::{FoldSchedule, GrindingPlan};

impl<E: Clone, C> OpeningClaims<'_, E, C> {
    /// Extension seam: select root query geometry while retaining the ordinary suffix cursor.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    pub fn root_grinding_plan(
        &self,
        ordinary: GrindingPlan,
        schedule: &FoldSchedule,
    ) -> Result<GrindingPlan, AkitaError> {
        #[cfg(feature = "binary")]
        if let Some(super::GroupClaimKind::Binary { manifest, .. }) =
            self.groups().first().map(|group| group.kind())
        {
            let next = schedule.recursive_folds.first().ok_or_else(|| {
                AkitaError::InvalidSetup("binary root requires an ordinary successor".into())
            })?;
            let domain_len = akita_params::witness_commitment_domain_len(
                schedule.root.output_witness_len,
                next.params.d_a(),
            )?;
            let coordinates = |manifest: &crate::binary::BinaryCommittedGroupManifest| {
                akita_error::checked::product([
                    manifest.descriptor().index_map().columns(),
                    manifest.descriptor().polynomials().len(),
                ])
                .ok_or(AkitaError::InvalidProof)
            };
            // A grouped root (every group binary) draws every slot's column
            // tape behind one work gate priced at their total.
            if self.groups().len() >= 2
                && self
                    .groups()
                    .iter()
                    .all(|group| matches!(group.kind(), super::GroupClaimKind::Binary { .. }))
            {
                let fold_coordinates = self
                    .groups()
                    .iter()
                    .map(|group| match group.kind() {
                        super::GroupClaimKind::Binary { manifest, .. } => coordinates(manifest),
                        super::GroupClaimKind::Ordinary => Err(AkitaError::InvalidProof),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                // New grouped rows derive every site at 129 bits and are
                // certified at 128; singleton rows keep their pinned plans.
                return crate::binary::binary_root_grinding_plan(
                    &ordinary,
                    manifest.field_profile(),
                    &fold_coordinates,
                    domain_len,
                    648,
                )?
                .at_target_bits(crate::binary::GROUPED_ROOT_TARGET_BITS);
            }
            return crate::binary::binary_root_grinding_plan(
                &ordinary,
                manifest.field_profile(),
                &[coordinates(manifest)?],
                domain_len,
                crate::binary::MIXED_ROOT_MAX_NATIVE_DEGREE,
            );
        }
        let _ = schedule;
        Ok(ordinary)
    }
}
