//! Claim52 is a bit-MLE H128 terminal, not a legacy whole-word H128 claim.

use super::{project_carrier_partials, SelectedSetupMaterial};
use akita_algebra::binary::{
    field_switch::{transparent_weight, SwitchField, SwitchPartials},
    BinaryField128 as H, BinaryField162 as B,
};
use akita_error::AkitaError;
use akita_params::selected_magnetar::SelectedCopy;

/// Complete fixed metadata supplied from the authenticated selected-catalog terminal roster.
/// Field identity is H128 in the Rust type; copy identity is a separate required input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarrierClaimMetadata {
    pub claim_id: u32,
    pub consumer: u32,
    pub consumption_role: u32,
    pub length: u64,
    pub polynomial: [u8; 32],
}

/// Authenticated Mosaic-to-PCS terminal, required before Carrier493.
///
/// The upper adapter must additionally bind the actual retained source, full
/// root commitment and enclosing context. Metadata IDs alone do not do that.
#[derive(Clone, Debug)]
pub struct SelectedCarrierClaim {
    material: SelectedSetupMaterial,
    copy: SelectedCopy,
    point: [H; 29],
    value: H,
}

/// Mandatory source-evaluation obligation returned by the carrier switch.
/// The owning q28/root opening must authenticate this whole value even when
/// the transparent multiplier is zero. It is not a verified PCS result.
#[derive(Clone, Debug)]
pub struct SelectedCarrierTerminalClaim {
    host_claim: SelectedCarrierClaim,
    point: [B; 22],
    value: B,
}
impl SelectedCarrierTerminalClaim {
    pub fn host_claim(&self) -> &SelectedCarrierClaim {
        &self.host_claim
    }
    pub const fn point(&self) -> &[B; 22] {
        &self.point
    }
    pub const fn value(&self) -> B {
        self.value
    }
    /// Canonical low8 column/high14 row tensors for the same whole-carrier obligation.
    pub fn equality_weights(&self) -> Result<(Vec<B>, Vec<B>), AkitaError> {
        let bytes = self.point.map(|x| x.to_bytes());
        Ok((
            super::terminal::tensor(&bytes[8..])?,
            super::terminal::tensor(&bytes[..8])?,
        ))
    }
}
impl SelectedCarrierClaim {
    pub fn new(
        material: SelectedSetupMaterial,
        copy: SelectedCopy,
        metadata: CarrierClaimMetadata,
        point: &[H],
        value: H,
    ) -> Result<Self, AkitaError> {
        if metadata.claim_id != 52
            || metadata.consumer != 1
            || metadata.consumption_role != 493
            || metadata.length != (1 << 29)
            || metadata.polynomial != [0x1d; 32]
        {
            return Err(AkitaError::InvalidInput(
                "selected Claim52 metadata mismatch".into(),
            ));
        }
        Ok(Self {
            material,
            copy,
            point: point.try_into().map_err(|_| {
                AkitaError::InvalidInput("Claim52 requires29 H128 coordinates".into())
            })?,
            value,
        })
    }
    pub fn material(&self) -> &SelectedSetupMaterial {
        &self.material
    }
    pub const fn copy(&self) -> SelectedCopy {
        self.copy
    }
    pub const fn point(&self) -> &[H; 29] {
        &self.point
    }
    pub const fn value(&self) -> H {
        self.value
    }
    pub fn carrier_point(&self) -> &[H] {
        &self.point[7..]
    }

    /// Check sum_k theta_k L(q_k) == inherited g at s[7..], where
    /// L(q)=sum_b bit_b(q)*eq_H(s[..7],b) for the selected bit claim.
    /// Mosaic already absorbed g under493; this arithmetic check emits no record.
    pub fn check_partials(&self, partials: &SwitchPartials<H>) -> Result<(), AkitaError> {
        let mut weights = [H::ZERO; 128];
        <H as SwitchField>::equality_weights(&self.point[..7], &mut weights);
        let actual = project_carrier_partials(partials, &weights);
        if actual != self.value {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
    /// Complete the switch equation and retain its still-mandatory source claim.
    pub fn terminal(
        &self,
        lambda: &[B; 7],
        point: &[B],
        product: B,
        value: B,
    ) -> Result<SelectedCarrierTerminalClaim, AkitaError> {
        let point: [B; 22] = point.try_into().map_err(|_| AkitaError::InvalidProof)?;
        if product != value * transparent_weight::<H>(self.carrier_point(), &point, lambda)? {
            return Err(AkitaError::InvalidProof);
        }
        Ok(SelectedCarrierTerminalClaim {
            host_claim: self.clone(),
            point,
            value,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::selected_magnetar::{
        SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
    };
    use std::sync::OnceLock;
    fn material() -> SelectedSetupMaterial {
        static MATERIAL: OnceLock<SelectedSetupMaterial> = OnceLock::new();
        MATERIAL
            .get_or_init(|| {
                SelectedSetupMaterial::new(
                    SelectedSetupContext::new(
                        SELECTED_SETUP_SUITE,
                        NORMATIVE_DESCRIPTOR_BYTES,
                        [0; 32],
                    )
                    .unwrap()
                    .register()
                    .unwrap(),
                )
            })
            .clone()
    }
    fn metadata() -> CarrierClaimMetadata {
        CarrierClaimMetadata {
            claim_id: 52,
            consumer: 1,
            consumption_role: 493,
            length: 1 << 29,
            polynomial: [0x1d; 32],
        }
    }
    #[test]
    fn claim52_projects_polynomial_basis_rows_without_transposing_the_matrix() {
        let point = [H::ZERO; 29];
        let mut values = vec![0u128; 128];
        values[0] = 2; // q0=X: L at low7s=0 takes its constant bit, hence0.
        let partials = SwitchPartials::<H>::try_from_values(values.clone()).unwrap();
        let claim = SelectedCarrierClaim::new(
            material(),
            SelectedCopy::Protected,
            metadata(),
            &point,
            H::ZERO,
        )
        .unwrap();
        claim.check_partials(&partials).unwrap();
        let direct_dot = SelectedCarrierClaim::new(
            material(),
            SelectedCopy::Protected,
            metadata(),
            &point,
            H::embed_source(2),
        )
        .unwrap();
        assert!(direct_dot.check_partials(&partials).is_err());
        values[3] = 1; // L(q3)=1 contributes theta3=X^3, not row0's X.
        let partials = SwitchPartials::<H>::try_from_values(values).unwrap();
        let claim = SelectedCarrierClaim::new(
            material(),
            SelectedCopy::Second,
            metadata(),
            &point,
            H::embed_source(8),
        )
        .unwrap();
        claim.check_partials(&partials).unwrap();
        assert!(direct_dot.check_partials(&partials).is_err());
        let mut non_boolean = point;
        non_boolean[0] = H::embed_source(2);
        // L(X)=2, L(1)=3; theta0*2 + theta3*3 = 2 xor24 =26.
        let claim = SelectedCarrierClaim::new(
            material(),
            SelectedCopy::Protected,
            metadata(),
            &non_boolean,
            H::embed_source(26),
        )
        .unwrap();
        claim.check_partials(&partials).unwrap();
        assert_eq!(claim.carrier_point().len(), 22);
    }
    #[test]
    fn claim52_low_bit_projection_retains_high_polynomial_basis_bits() {
        let point: [H; 29] = std::array::from_fn(|i| {
            if i < 7 && (85 >> i) & 1 == 1 {
                H::ONE
            } else {
                H::ZERO
            }
        });
        let mut values = vec![0u128; 128];
        values[0] = 1u128 << 85;
        let partials = SwitchPartials::<H>::try_from_values(values).unwrap();
        let claim = SelectedCarrierClaim::new(
            material(),
            SelectedCopy::Protected,
            metadata(),
            &point,
            H::ONE,
        )
        .unwrap();
        claim.check_partials(&partials).unwrap();
    }
    #[test]
    fn claim52_rejects_each_wrong_roster_axis_and_point_shape() {
        let good = metadata();
        for changed in [
            CarrierClaimMetadata {
                claim_id: 51,
                ..good
            },
            CarrierClaimMetadata {
                consumer: 0,
                ..good
            },
            CarrierClaimMetadata {
                consumption_role: 494,
                ..good
            },
            CarrierClaimMetadata {
                length: 1 << 22,
                ..good
            },
            CarrierClaimMetadata {
                polynomial: [0; 32],
                ..good
            },
        ] {
            assert!(SelectedCarrierClaim::new(
                material(),
                SelectedCopy::Second,
                changed,
                &[H::ZERO; 29],
                H::ZERO
            )
            .is_err());
        }
        for count in [0, 22, 28, 30] {
            assert!(SelectedCarrierClaim::new(
                material(),
                SelectedCopy::Protected,
                good,
                &vec![H::ZERO; count],
                H::ZERO
            )
            .is_err());
        }
    }
}
