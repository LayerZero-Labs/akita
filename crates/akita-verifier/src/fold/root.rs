use super::FoldVerifyOutput;
use akita_error::AkitaError;
use akita_params::{
    BasisMode, CommittedGroupParams, FoldParams, OpeningClaimsLayout, TerminalFoldParams,
};
use akita_serialization::AkitaSerialize;
use akita_transcript::ChallengeCodec;
use akita_types::CommittedGroup;
use akita_types::{AkitaVerifierSetup, FpExtEncoding, OpeningClaims};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};

/// Extension seam: dispatch a root by its declared group relation kind, then
/// hand the root output and the transcript to `continuation`.
/// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_root_then<F, E, R>(
    setup: &AkitaVerifierSetup<F>,
    grinding: &mut akita_types::VerifierGrinding<'_, '_>,
    claims: &OpeningClaims<'_, E, &CommittedGroup<F>>,
    opening_batch: &OpeningClaimsLayout,
    basis: BasisMode,
    root_lp: &CommittedGroupParams,
    next_fold_params: Option<&FoldParams>,
    terminal: &TerminalFoldParams,
    setup_policy: &mut crate::SetupPolicy<'_, '_, E>,
    continuation: impl FnOnce(
        &mut akita_types::VerifierGrinding<'_, '_>,
        &mut crate::SetupPolicy<'_, '_, E>,
        FoldVerifyOutput<F, E>,
    ) -> Result<R, AkitaError>,
) -> Result<R, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring,
    E: FpExtEncoding<F>
        + ExtField<F>
        + Ring
        + AkitaSerialize
        + MulBaseUnreduced<F>
        + ChallengeCodec,
{
    #[cfg(feature = "labinius-trinomial")]
    if claims.num_groups() >= 2
        && claims.groups().iter().all(|group| {
            matches!(
                group.kind(),
                akita_types::opening_claims::GroupClaimKind::Binary { .. }
            )
        })
    {
        if basis != BasisMode::Lagrange {
            return Err(AkitaError::InvalidProof);
        }
        let _ = root_lp;
        return super::grouped_binary_root::verify_root_then(
            setup,
            grinding,
            claims,
            opening_batch,
            next_fold_params,
            setup_policy,
            continuation,
        );
    }
    match claims.groups().first().map(|group| group.kind()) {
        #[cfg(feature = "labinius-trinomial")]
        Some(akita_types::opening_claims::GroupClaimKind::Binary { .. }) => {
            if basis != BasisMode::Lagrange {
                return Err(AkitaError::InvalidProof);
            }
            super::binary_root::verify_root_then(
                setup,
                grinding,
                claims,
                opening_batch,
                root_lp,
                next_fold_params,
                setup_policy,
                continuation,
            )
        }
        Some(akita_types::opening_claims::GroupClaimKind::Ordinary) | None => {
            let output = super::ordinary_root::verify_root(
                setup,
                grinding,
                claims,
                opening_batch,
                basis,
                root_lp,
                next_fold_params,
                terminal,
                setup_policy,
            )?;
            continuation(grinding, setup_policy, output)
        }
        // A dependency may expose another kind without enabling this crate's handler.
        #[allow(unreachable_patterns)]
        _ => Err(AkitaError::InvalidInput(
            "root group kind is not enabled in this protocol engine".into(),
        )),
    }
}
