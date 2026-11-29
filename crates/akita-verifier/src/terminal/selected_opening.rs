//! Public selected opening boundary; no new transcript or generic profile.
use super::*;
use crate::terminal::selected_cache::{PreparedSelectedVerifier, SelectedVerifierCache};
use akita_params::transcript_grinding::selected::SelectedBackendSite;
use akita_params::GrindingSite;
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{
    SelectedBackendWire, SelectedCarrierClaim, SelectedOpeningProof, SelectedSetupMaterial,
    SelectedSumcheck, SelectedSumcheckPhase,
};
use jolt_field::Prime128Offset275 as P;

pub(super) fn scalar<C: BorrowedPcsChannel>(
    wire: &mut SelectedBackendWire<'_, C>,
    site: GrindingSite,
) -> Result<P, AkitaError> {
    let values = wire.field_challenge(SelectedBackendSite::Ordinary(site), 1)?;
    match values.as_slice() {
        [x] => Ok(*x),
        _ => wire.guard(Err(AkitaError::InvalidProof)),
    }
}
pub(super) fn rounds<C: BorrowedPcsChannel>(
    wire: &mut SelectedBackendWire<'_, C>,
    phase: SelectedSumcheckPhase,
    claim: P,
    shape: akita_sumcheck::SumcheckShape,
) -> Result<akita_sumcheck::SumcheckRoundResult<P>, AkitaError> {
    let mut channel = SelectedSumcheck::new(wire, phase, shape, claim)?;
    let replay = akita_sumcheck::verify_sumcheck_rounds_core(&mut channel, 0, claim, shape)?;
    channel.finish()?;
    Ok(replay)
}
impl<Cfg: akita_config::CommitmentConfig> crate::AkitaVerifier<Cfg> {
    /// Verify one actual fixed selected opening inside the caller's live copy.
    /// The concrete upper adapter pairs the borrowed views with its actual selected-catalog
    /// context/cursor. Only the copy driver absorbs exactly `final_response` and ends copy.
    ///
    /// Compatibility entry. A malformed or foreign full context is rejected
    /// before any setup materialization; afterwards the material-owned
    /// preparation is derived once and reused by later calls on this owner.
    pub fn verify_selected_opening<C: BorrowedPcsChannel>(
        material: &SelectedSetupMaterial,
        claim: &SelectedCarrierClaim,
        proof: &SelectedOpeningProof,
        channel: &mut C,
        final_response: &[u8],
    ) -> Result<(), AkitaError> {
        Self::require_selected_entry(material, claim, final_response)?;
        let cache = SelectedVerifierCache::prepare(material, channel)?;
        Self::verify_selected_bound(&cache, material, claim, proof, channel, final_response)
    }

    /// Verify one selected opening with a reusable [`PreparedSelectedVerifier`].
    ///
    /// Identical checks and transcript behavior to
    /// [`Self::verify_selected_opening`] for `prepared.material()`. The claim
    /// must carry that exact material owner, and this opening's full suite,
    /// descriptor, Header, root and setupB are bound and compared afresh. The
    /// handle carries no per-opening state, so a failure here never affects a
    /// later opening with the same handle.
    pub fn verify_selected_opening_prepared<C: BorrowedPcsChannel>(
        prepared: &PreparedSelectedVerifier,
        claim: &SelectedCarrierClaim,
        proof: &SelectedOpeningProof,
        channel: &mut C,
        final_response: &[u8],
    ) -> Result<(), AkitaError> {
        let material = prepared.material();
        Self::require_selected_entry(material, claim, final_response)?;
        let cache = SelectedVerifierCache::open(prepared, channel)?;
        Self::verify_selected_bound(&cache, material, claim, proof, channel, final_response)
    }

    /// Exact claim owner and final-response extent, before any context use.
    fn require_selected_entry(
        material: &SelectedSetupMaterial,
        claim: &SelectedCarrierClaim,
        final_response: &[u8],
    ) -> Result<(), AkitaError> {
        if !material.same_material(claim.material())
            || !(131072..=139264).contains(&final_response.len())
        {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }

    /// The one shared replay after this opening's context has been bound.
    fn verify_selected_bound<C: BorrowedPcsChannel>(
        cache: &SelectedVerifierCache,
        material: &SelectedSetupMaterial,
        claim: &SelectedCarrierClaim,
        proof: &SelectedOpeningProof,
        channel: &mut C,
        final_response: &[u8],
    ) -> Result<(), AkitaError> {
        let carrier = proof.carrier()?;
        let terminal = Self::verify_selected_carrier(claim, &carrier, channel)?;
        cache.require(material, channel)?;
        let backend = proof.backend()?;
        let mut wire = SelectedBackendWire::verifier(material, &backend, channel)?;
        let result = (|| {
            let root = super::selected_root::verify(material, &terminal, &mut wire)?;
            let state = super::selected_suffix::verify(cache, material, root, &mut wire)?;
            let params = akita_params::layout::selected_terminal::terminal_parameters()?;
            let prepared = akita_types::prepare_opening_point::<P, P, 64>(
                &state.point,
                BasisMode::Lagrange,
                params.blocks.positions_per_block,
                params.blocks.live_blocks,
                6,
            )?;
            let mut e = vec![P::from_u64(0); 384];
            wire.fields(&mut e)?;
            let mut challenges = wire.ordinary_fold(7)?;
            if challenges.len() != 1 {
                return Err(AkitaError::InvalidProof);
            }
            let mut response = Vec::new();
            wire.terminal_response(&mut response)?;
            if response != final_response {
                return Err(AkitaError::InvalidProof);
            }
            cache.require(material, wire.channel()?)?;
            crate::terminal::direct::verify_selected_terminal(
                &cache.terminal,
                &challenges.remove(0),
                &prepared,
                &params,
                &RingVec::from_coeffs(e),
                &state.t,
                &response,
                state.opening,
            )?;
            Ok(())
        })();
        wire.guard(result)?;
        wire.finish()?;
        Ok(())
    }
}
