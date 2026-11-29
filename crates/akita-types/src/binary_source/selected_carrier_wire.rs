//! Canonical selected Carrier493..515 wire. It borrows the existing cursor.

use super::selected_wire_buffer::SelectedWireBuffer as Wire;
use super::{SelectedCarrierClaim, SelectedContextSnapshot};
use akita_algebra::binary::BinaryField162 as B;
use akita_error::AkitaError;
use akita_transcript::full_prefix::BorrowedPcsChannel;

/// 2048 partial bytes,23 mandatory nonces,22 quadratic bodies and one terminal.
pub const SELECTED_CARRIER_PROOF_BYTES: usize = 2048 + 23 * 8 + 22 * 42 + 21;

/// The field-switch segment only; the root must authenticate its returned source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedCarrierProof(Vec<u8>);
impl SelectedCarrierProof {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AkitaError> {
        if bytes.len() != SELECTED_CARRIER_PROOF_BYTES {
            return Err(AkitaError::InvalidProof);
        }
        Ok(Self(bytes.to_vec()))
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// Typed, statically borrowed Carrier wire; no reset/clone/final-copy API.
/// Every constructor requires the cap-bearing inherited Claim52 even at zero reads.
pub struct SelectedCarrierChannel<'a, C> {
    channel: &'a mut C,
    claim: &'a SelectedCarrierClaim,
    context: SelectedContextSnapshot,
    wire: Wire<'a>,
    step: usize,
    failed: bool,
}

impl<'a, C: BorrowedPcsChannel> SelectedCarrierChannel<'a, C> {
    pub fn prover(claim: &'a SelectedCarrierClaim, channel: &'a mut C) -> Result<Self, AkitaError> {
        Self::new(claim, channel, Wire::prover())
    }
    pub fn verifier(
        claim: &'a SelectedCarrierClaim,
        proof: &'a SelectedCarrierProof,
        channel: &'a mut C,
    ) -> Result<Self, AkitaError> {
        Self::new(claim, channel, Wire::verifier(proof.as_bytes())?)
    }
    fn new(
        claim: &'a SelectedCarrierClaim,
        channel: &'a mut C,
        wire: Wire<'a>,
    ) -> Result<Self, AkitaError> {
        if channel.copy_id() != claim.copy() as u8 || channel.next_role()? != 493 {
            return Err(AkitaError::InvalidInput(
                "Carrier context/copy/order mismatch".into(),
            ));
        }
        // Keep the actual completed registration alive for the complete borrow.
        let context = claim.material().bind_context(channel)?;
        Ok(Self {
            channel,
            claim,
            context,
            wire,
            step: 0,
            failed: false,
        })
    }
    /// Retain semantic failures as well as malformed wire failures.
    pub fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn require(&self, step: usize) -> Result<(), AkitaError> {
        if self.failed || self.step != step || self.channel.copy_id() != self.claim.copy() as u8 {
            return Err(AkitaError::InvalidProof);
        }
        self.context.require_same(self.channel)?;
        Ok(())
    }
    fn exchange(&mut self, role: u32, bytes: &mut [u8]) -> Result<(), AkitaError> {
        if self.channel.next_role()? != role {
            return Err(AkitaError::InvalidProof);
        }
        self.wire.data(bytes)?;
        self.channel.absorb(role, bytes)
    }
    fn query(&mut self, role: u32, count: usize) -> Result<Vec<B>, AkitaError> {
        if self.channel.next_role()? != role {
            return Err(AkitaError::InvalidProof);
        }
        let nonce = self.wire.nonce_input()?;
        if nonce.is_some_and(|n| n != 0) {
            return Err(AkitaError::InvalidProof);
        }
        let (actual_nonce, values) = self.channel.carrier_b162(role, count, nonce)?;
        if actual_nonce != 0 || values.len() != count {
            return Err(AkitaError::InvalidProof);
        }
        self.wire.nonce_output(actual_nonce)?;
        values
            .into_iter()
            .map(|bytes| B::from_bytes(&bytes).ok_or(AkitaError::InvalidProof))
            .collect()
    }
    /// ONE full2048-byte partials P before the joint row selector; never g again.
    pub fn partials(&mut self, values: &mut [u128; 128]) -> Result<(), AkitaError> {
        let result = (|| {
            self.require(0)?;
            let mut bytes = [0u8; 2048];
            for (value, slot) in values.iter().zip(bytes.chunks_exact_mut(16)) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            self.exchange(493, &mut bytes)?;
            for (value, slot) in values.iter_mut().zip(bytes.chunks_exact(16)) {
                *value =
                    u128::from_le_bytes(slot.try_into().map_err(|_| AkitaError::InvalidProof)?);
            }
            self.step = 1;
            Ok(())
        })();
        self.guard(result)
    }
    /// ONE seven-coordinate answer. There are no scalar retries or leftover components.
    pub fn row_selector(&mut self) -> Result<[B; 7], AkitaError> {
        let result = (|| {
            self.require(1)?;
            let values = self.query(493, 7)?;
            self.step = 2;
            values.try_into().map_err(|_| AkitaError::InvalidProof)
        })();
        self.guard(result)
    }
    pub fn round(&mut self, round: usize, coefficients: &mut [B; 2]) -> Result<B, AkitaError> {
        let result = (|| {
            if round >= 22 {
                return Err(AkitaError::InvalidProof);
            }
            self.require(2 + round)?;
            let role = 494 + u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?;
            let mut bytes = [0u8; 42];
            bytes[..21].copy_from_slice(&coefficients[0].to_bytes());
            bytes[21..].copy_from_slice(&coefficients[1].to_bytes());
            self.exchange(role, &mut bytes)?;
            coefficients[0] = B::from_bytes(&bytes[..21]).ok_or(AkitaError::InvalidProof)?;
            coefficients[1] = B::from_bytes(&bytes[21..]).ok_or(AkitaError::InvalidProof)?;
            let values = self.query(role, 1)?;
            let challenge = values.first().copied().ok_or(AkitaError::InvalidProof)?;
            self.step += 1;
            Ok(challenge)
        })();
        self.guard(result)
    }
    /// Mandatory whole-carrier value P under516, including when public weight is zero.
    pub fn terminal(&mut self, value: &mut B) -> Result<(), AkitaError> {
        let result = (|| {
            self.require(24)?;
            let mut bytes = value.to_bytes();
            self.exchange(516, &mut bytes)?;
            *value = B::from_bytes(&bytes).ok_or(AkitaError::InvalidProof)?;
            self.step = 25;
            Ok(())
        })();
        self.guard(result)
    }
    pub fn finish(self) -> Result<SelectedCarrierProof, AkitaError> {
        self.require(25)?;
        if self.channel.next_role()? != 516 {
            return Err(AkitaError::InvalidProof);
        }
        SelectedCarrierProof::from_bytes(&self.wire.finish()?)
    }
}
