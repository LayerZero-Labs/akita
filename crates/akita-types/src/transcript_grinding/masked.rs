//! The masked channels Akita's grinding replay runs over at the levels up to a
//! zero-knowledge cut.
//!
//! A masked channel wraps a clear channel and `jolt-zk`'s pads. Its private
//! messages ([`PrivateProofChannel`]) go out as `m̂ = m + p`, at the clear
//! message's position and in its encoding; its public absorbs, challenges,
//! proof-of-work nonces, and fold-response counters pass through. A plain
//! [`ProofChannel::exchange`] is refused, so a private value cannot leave a
//! masked level in the clear; messages public in both modes use
//! [`PrivateProofChannel::exchange_public`].

#[cfg(feature = "prover")]
use super::ProverGrindingChannel;
use super::VerifierGrindingChannel;
use akita_error::AkitaError;
#[cfg(feature = "prover")]
use akita_transcript::ProverChannel;
use akita_transcript::{
    exchange_extension_group, ChallengeCodec, Encoding, FromNarg, PadSlots, PrivateProofChannel,
    ProofChannel, ProtocolContextRecord, ProtocolSiteId, VerifierChannel,
};
use jolt_field::{CanonicalEncoding, ExtField, Field};
#[cfg(feature = "prover")]
use jolt_zk::masking::CommittedPads;
use jolt_zk::masking::CommittedPadsView;

fn clear_message_refused() -> AkitaError {
    AkitaError::UnsupportedSchedule(
        "a clear message was sent on a masked channel; private messages go out masked".into(),
    )
}

/// The prover's masked channel over the clear channel `state`, masking with
/// `pads`.
#[cfg(feature = "prover")]
pub struct MaskedProverChannel<'a, F, O> {
    state: &'a mut ProverChannel,
    pads: &'a mut CommittedPads<F, O>,
}

#[cfg(feature = "prover")]
impl<'a, F, O> MaskedProverChannel<'a, F, O> {
    /// Wrap `state` and `pads` as a masked prover channel.
    pub fn new(state: &'a mut ProverChannel, pads: &'a mut CommittedPads<F, O>) -> Self {
        Self { state, pads }
    }
}

#[cfg(feature = "prover")]
impl<F, O> ProofChannel for MaskedProverChannel<'_, F, O> {
    fn context(&mut self, record: ProtocolContextRecord) {
        self.state.context(record);
    }

    fn public(&mut self, bytes: &[u8]) {
        self.state.public(bytes);
    }

    fn exchange<T: Encoding + FromNarg + Copy>(&mut self, _: &mut [T]) -> Result<(), AkitaError> {
        Err(clear_message_refused())
    }

    fn challenges<E: ChallengeCodec>(&mut self, len: usize) -> Result<Vec<E>, AkitaError> {
        self.state.challenges(len)
    }

    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        self.state.challenge_message(len, decode)
    }

    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        self.state.guard(result)
    }
}

#[cfg(feature = "prover")]
impl<F, P, O> PrivateProofChannel<F> for MaskedProverChannel<'_, P, O>
where
    F: Field + CanonicalEncoding + 'static,
    P: ExtField<F>,
{
    fn exchange_private_extension_group<E: ExtField<F>>(
        &mut self,
        site: ProtocolSiteId,
        values: &mut [E],
    ) -> Result<PadSlots, AkitaError> {
        // One pad masks the whole claim, including every extension coordinate.
        if E::DEGREE != P::DEGREE {
            return Err(AkitaError::InvalidSetup(
                "masked message and pad degrees differ".into(),
            ));
        }
        // Check the base pad range before masking, so an error leaves the
        // pad cursor where it was.
        let next = self.pads.mask(&[]).map_err(crate::zk::zk_error)?.0.start;
        if next
            .checked_add(values.len())
            .is_none_or(|end| end > self.pads.layout().auxiliary.start)
        {
            return Err(AkitaError::InvalidSetup(
                "masked prover channel exceeded its base pad range".into(),
            ));
        }
        let mut messages = crate::zk::Secret::new(Vec::<P>::with_capacity(values.len()), true);
        for &value in values.iter() {
            messages.push(P::from_base_fn(|i| value.base_coefficient(i)));
        }
        let (slots, masked) = self.pads.mask(&messages).map_err(crate::zk::zk_error)?;
        drop(messages);
        let mut masked = masked
            .into_iter()
            .map(|value| E::from_base_fn(|i| value.base_coefficient(i)))
            .collect::<Vec<_>>();
        exchange_extension_group::<F, E, _>(self.state, site, &mut masked)?;
        #[cfg(feature = "logging-transcript")]
        akita_transcript::mark_masked(slots.start, slots.len);
        Ok(slots)
    }

    fn exchange_public<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> Result<(), AkitaError> {
        self.state.exchange(messages)
    }

    fn is_masked(&self) -> bool {
        true
    }
}

#[cfg(feature = "prover")]
impl<F, O> ProverGrindingChannel for MaskedProverChannel<'_, F, O> {
    fn clear_state(&mut self) -> &mut ProverChannel {
        self.state
    }

    fn clear_state_ref(&self) -> &ProverChannel {
        self.state
    }
}

/// The verifier's masked channel over the clear channel `state`: it reads `m̂`
/// in place of each private value and records the pads it took in `view`.
pub struct MaskedVerifierChannel<'a, 'proof, C> {
    state: &'a mut VerifierChannel<'proof>,
    view: &'a mut CommittedPadsView<C>,
}

impl<'a, 'proof, C> MaskedVerifierChannel<'a, 'proof, C> {
    /// Wrap `state` and `view` as a masked verifier channel.
    pub fn new(state: &'a mut VerifierChannel<'proof>, view: &'a mut CommittedPadsView<C>) -> Self {
        Self { state, view }
    }
}

impl<C> ProofChannel for MaskedVerifierChannel<'_, '_, C> {
    fn context(&mut self, record: ProtocolContextRecord) {
        self.state.context(record);
    }

    fn public(&mut self, bytes: &[u8]) {
        self.state.public(bytes);
    }

    fn exchange<T: Encoding + FromNarg + Copy>(&mut self, _: &mut [T]) -> Result<(), AkitaError> {
        let error = clear_message_refused();
        self.state.guard(Err(error))
    }

    fn challenges<E: ChallengeCodec>(&mut self, len: usize) -> Result<Vec<E>, AkitaError> {
        self.state.challenges(len)
    }

    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        self.state.challenge_message(len, decode)
    }

    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        self.state.guard(result)
    }
}

impl<F: Field + CanonicalEncoding, C> PrivateProofChannel<F> for MaskedVerifierChannel<'_, '_, C> {
    fn exchange_private_extension_group<E: ExtField<F>>(
        &mut self,
        site: ProtocolSiteId,
        values: &mut [E],
    ) -> Result<PadSlots, AkitaError> {
        exchange_extension_group::<F, E, _>(self.state, site, values)?;
        let slots = self.view.take(values.len());
        self.state.guard(slots.map_err(crate::zk::zk_error))
    }

    fn exchange_public<T: Encoding + FromNarg + Copy>(
        &mut self,
        messages: &mut [T],
    ) -> Result<(), AkitaError> {
        self.state.exchange(messages)
    }

    fn is_masked(&self) -> bool {
        true
    }
}

impl<'proof, C> VerifierGrindingChannel<'proof> for MaskedVerifierChannel<'_, 'proof, C> {
    fn clear_state(&mut self) -> &mut VerifierChannel<'proof> {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_transcript::{new_verifier_channel, FieldAtom};
    use jolt_field::{Prime128Offset6A23801F as F, Zero};

    #[cfg(feature = "prover")]
    #[test]
    fn masked_extension_message_consumes_one_extension_pad() {
        use jolt_field::{Ext2, Prime64Offset59 as Base, Ring};
        use jolt_zk::masking::PadLayout;
        type E = Ext2<Base>;
        let value = E::new(Base::from_u64(3), Base::from_u64(19));
        let pad = E::new(Base::from_u64(17), Base::from_u64(23));
        let layout = PadLayout::new(1, 0).unwrap();
        let mut state = akita_transcript::new_prover_channel(b"masked-q64-ext2");
        let mut pads = CommittedPads::uncommitted(layout, vec![pad]).unwrap();
        let site = ProtocolSiteId::default();
        let slots = PrivateProofChannel::<Base>::exchange_private_extension_group(
            &mut MaskedProverChannel::new(&mut state, &mut pads),
            site,
            &mut [value],
        )
        .unwrap();
        assert_eq!((slots.start, slots.len), (0, 1));
        pads.finish().unwrap();
        let mut replay = new_verifier_channel(b"masked-q64-ext2", state.narg_string());
        let mut received = [E::zero()];
        akita_transcript::exchange_extension_group::<Base, E, _>(&mut replay, site, &mut received)
            .unwrap();
        assert_eq!(received, [value + pad]);
    }

    /// A clear `exchange` on a masked channel would send a private value
    /// unmasked; both roles refuse it before any byte moves.
    #[test]
    fn masked_verifier_channel_refuses_a_clear_message() {
        let proof = [0u8; 64];
        let mut state = new_verifier_channel(b"masked-refusal", &proof);
        let mut view = CommittedPadsView::counting();
        let mut channel = MaskedVerifierChannel::new(&mut state, &mut view);
        let error = channel
            .exchange(&mut [FieldAtom::new(F::zero())])
            .unwrap_err();
        assert!(
            matches!(error, AkitaError::UnsupportedSchedule(_)),
            "{error}"
        );
        assert_eq!(view.used(), 0);
    }

    #[cfg(feature = "prover")]
    #[test]
    fn masked_prover_channel_refuses_a_clear_message() {
        use akita_transcript::new_prover_channel;
        use jolt_field::One;
        use jolt_zk::masking::PadLayout;

        let mut state = new_prover_channel(b"masked-refusal");
        let mut pads =
            CommittedPads::uncommitted(PadLayout::new(1, 0).unwrap(), vec![F::one()]).unwrap();
        let mut channel = MaskedProverChannel::new(&mut state, &mut pads);
        let error = channel
            .exchange(&mut [FieldAtom::new(F::one())])
            .unwrap_err();
        assert!(
            matches!(error, AkitaError::UnsupportedSchedule(_)),
            "{error}"
        );
        // The same value goes out through the private exchange, masked.
        let slots = PrivateProofChannel::<F>::exchange_private_extension_group(
            &mut channel,
            ProtocolSiteId::default(),
            &mut [F::one()],
        )
        .unwrap();
        assert_eq!((slots.start, slots.len), (0, 1));
        pads.finish().unwrap();
        assert!(!state.narg_string().is_empty());
    }

    /// A message that would reach the auxiliary pads fails before it takes
    /// a pad or sends a byte.
    #[cfg(feature = "prover")]
    #[test]
    fn masked_prover_channel_rejects_a_message_past_the_base_pads() {
        use akita_transcript::new_prover_channel;
        use jolt_field::One;
        use jolt_zk::masking::PadLayout;

        let mut state = new_prover_channel(b"masked-base-range");
        let mut pads =
            CommittedPads::uncommitted(PadLayout::new(1, 1).unwrap(), vec![F::one(); 2]).unwrap();
        let error = PrivateProofChannel::<F>::exchange_private_extension_group(
            &mut MaskedProverChannel::new(&mut state, &mut pads),
            ProtocolSiteId::default(),
            &mut [F::one(), F::one()],
        )
        .unwrap_err();
        assert!(matches!(error, AkitaError::InvalidSetup(_)), "{error}");
        assert_eq!(pads.mask(&[]).unwrap().0.start, 0);
        assert!(state.narg_string().is_empty());
    }
}
