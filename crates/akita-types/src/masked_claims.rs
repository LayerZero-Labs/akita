//! The masked statement claims of a zero-knowledge opening, bound into the
//! transcript once per role before the masked prefix runs (spec A11.1).

use crate::{FoldSite, MaskedOpeningClaims};
use akita_error::AkitaError;
use akita_transcript::{public_extensions, PadSlots, ProofChannel};
use jolt_field::{CanonicalEncoding, ExtField, Field};
#[cfg(feature = "prover")]
use jolt_zk::masking::CommittedPads;
use jolt_zk::masking::{AffineRow, CommittedPadsView, PadIndex};

/// The masked statement claims of a zero-knowledge opening, in group order,
/// after the transcript bound them under [`FoldSite::MaskedClaims`]. Each
/// claim is the affine form `m̂ − p` of one masked evaluation `m̂` and its pad
/// `p`.
///
/// Both masked prefix entry points take this value, and only
/// [`bind_masked_claims`] (verifier) and [`mask_and_bind_claims`] (prover)
/// build it, so neither prefix can run before its claims are bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundMaskedClaims<E> {
    openings: MaskedOpeningClaims<E>,
}

impl<E> BoundMaskedClaims<E> {
    /// The claims, one affine form per evaluation.
    #[must_use]
    pub fn openings(&self) -> &MaskedOpeningClaims<E> {
        &self.openings
    }

    /// The claims, one affine form per evaluation.
    #[must_use]
    pub fn into_openings(self) -> MaskedOpeningClaims<E> {
        self.openings
    }
}

/// Binds `masked`, the masked evaluations that sit at `slots`, and returns
/// their claims.
fn bind<F, E, S>(
    state: &mut S,
    slots: PadSlots,
    masked: &[E],
) -> Result<BoundMaskedClaims<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    public_extensions::<F, E, _>(state, FoldSite::MaskedClaims.id()?, masked)?;
    let openings = masked
        .iter()
        .zip(slots.start..)
        .map(|(&value, pad)| AffineRow::masked(value, PadIndex(pad)))
        .collect();
    Ok(BoundMaskedClaims { openings })
}

/// The verifier's statement binding: takes one pad per masked evaluation from
/// `pads` and binds `masked_evaluations` into `state`.
///
/// Call it right after `pads` received the pad commitment
/// (`CommittedPadsView::receive`), on the same transcript.
///
/// # Errors
///
/// [`AkitaError::InvalidSetup`] if `pads` has too few pads left, and the
/// channel's error.
pub fn bind_masked_claims<F, E, C, S>(
    state: &mut S,
    pads: &mut CommittedPadsView<C>,
    masked_evaluations: &[E],
) -> Result<BoundMaskedClaims<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    let slots = pads
        .take(masked_evaluations.len())
        .map_err(crate::zk::zk_error)?;
    bind::<F, E, S>(state, slots, masked_evaluations)
}

/// The prover's statement binding: masks `evaluations` with the next pads of
/// `pads`, binds the masked values into `state`, and returns the claims with
/// the masked values to send to the verifier.
///
/// Call it right after `pads` absorbed the pad commitment
/// (`CommittedPads::commit`), on the same transcript.
///
/// # Errors
///
/// [`AkitaError::InvalidSetup`] if `pads` has too few pads left, and the
/// channel's error.
#[cfg(feature = "prover")]
pub fn mask_and_bind_claims<F, E, O, S>(
    state: &mut S,
    pads: &mut CommittedPads<E, O>,
    evaluations: &[E],
) -> Result<(BoundMaskedClaims<E>, Vec<E>), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    let (slots, masked) = pads.mask(evaluations).map_err(crate::zk::zk_error)?;
    let claims = bind::<F, E, S>(state, slots, &masked)?;
    Ok((claims, masked))
}
