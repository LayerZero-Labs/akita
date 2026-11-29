//! Complete selected wire storage. Construction conveys no verification status.
use super::{SelectedBackendProof, SelectedCarrierProof, SELECTED_CARRIER_PROOF_BYTES};
use akita_error::AkitaError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedOpeningProof(Vec<u8>);
impl SelectedOpeningProof {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AkitaError> {
        if bytes.len() <= SELECTED_CARRIER_PROOF_BYTES || bytes.len() > 1 << 24 {
            return Err(AkitaError::InvalidProof);
        }
        Ok(Self(bytes.to_vec()))
    }
    pub fn from_segments(
        carrier: SelectedCarrierProof,
        backend: SelectedBackendProof,
    ) -> Result<Self, AkitaError> {
        let mut bytes = carrier.as_bytes().to_vec();
        bytes.extend_from_slice(backend.as_bytes());
        Self::from_bytes(&bytes)
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    pub fn carrier(&self) -> Result<SelectedCarrierProof, AkitaError> {
        SelectedCarrierProof::from_bytes(&self.0[..SELECTED_CARRIER_PROOF_BYTES])
    }
    pub fn backend(&self) -> Result<SelectedBackendProof, AkitaError> {
        SelectedBackendProof::from_bytes(&self.0[SELECTED_CARRIER_PROOF_BYTES..])
    }
}

/// The complete proof plus the exact final response that the copy driver alone absorbs.
/// The lower PCS channel cannot end or duplicate the enclosing copy.
pub struct SelectedOpeningOutput {
    pub proof: SelectedOpeningProof,
    pub final_response: Vec<u8>,
}
