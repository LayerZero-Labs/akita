//! One bounded byte cursor for selected proof segments. This is wire storage,
//! never another transcript/decoder or a verification-admission capability.
use akita_error::AkitaError;
const LIMIT: usize = 1 << 24;
pub(super) enum SelectedWireBuffer<'a> {
    Prover(Vec<u8>),
    Verifier { proof: &'a [u8], cursor: usize },
}
impl<'a> SelectedWireBuffer<'a> {
    pub(super) fn prover() -> Self {
        Self::Prover(Vec::new())
    }
    pub(super) fn verifier(proof: &'a [u8]) -> Result<Self, AkitaError> {
        if proof.len() > LIMIT {
            return Err(AkitaError::InvalidProof);
        }
        Ok(Self::Verifier { proof, cursor: 0 })
    }
    pub(super) fn data(&mut self, bytes: &mut [u8]) -> Result<(), AkitaError> {
        match self {
            Self::Prover(proof) => {
                let end = proof
                    .len()
                    .checked_add(bytes.len())
                    .filter(|n| *n <= LIMIT)
                    .ok_or(AkitaError::InvalidProof)?;
                proof
                    .try_reserve_exact(end - proof.len())
                    .map_err(|_| AkitaError::InvalidProof)?;
                proof.extend_from_slice(bytes);
            }
            Self::Verifier { proof, cursor } => {
                let end = cursor
                    .checked_add(bytes.len())
                    .ok_or(AkitaError::InvalidProof)?;
                bytes.copy_from_slice(proof.get(*cursor..end).ok_or(AkitaError::InvalidProof)?);
                *cursor = end;
            }
        }
        Ok(())
    }
    pub(super) fn nonce_input(&mut self) -> Result<Option<u64>, AkitaError> {
        if matches!(self, Self::Prover(_)) {
            return Ok(None);
        }
        let mut bytes = [0u8; 8];
        self.data(&mut bytes)?;
        Ok(Some(u64::from_le_bytes(bytes)))
    }
    pub(super) fn nonce_output(&mut self, nonce: u64) -> Result<(), AkitaError> {
        if matches!(self, Self::Prover(_)) {
            self.data(&mut nonce.to_le_bytes())?;
        }
        Ok(())
    }
    pub(super) fn finish(self) -> Result<Vec<u8>, AkitaError> {
        match self {
            Self::Prover(proof) => Ok(proof),
            Self::Verifier { proof, cursor } if cursor == proof.len() => Ok(proof.to_vec()),
            _ => Err(AkitaError::InvalidProof),
        }
    }
}
