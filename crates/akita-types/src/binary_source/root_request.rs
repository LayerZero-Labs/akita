//! Backend-private source handles paired with the public root witness contract.

use super::{BinaryCommittedGroupManifest, BinaryRootWitnessPlan, BinaryTerminalClaim};
use akita_params::GroupCommitPhaseParams;

/// Typed request consumed only by an explicitly selected binary root backend.
/// The ordinary handle, when present, supplies a full commitment preimage to the
/// same outgoing witness. The profile-bound plan includes coefficient quotients
/// for P64; neither J rows nor y messages are witness-request fields.
/// It does not introduce another opening or transcript.
pub struct BinaryRootWitnessRequest<H> {
    pub manifest: BinaryCommittedGroupManifest,
    pub claim: Option<BinaryTerminalClaim>,
    pub prime: super::PrimePlaneManifest,
    pub plan: BinaryRootWitnessPlan,
    pub ordinary: Option<(GroupCommitPhaseParams, H)>,
}

/// One owner's padded carriers in the backend's kernel order, shared with the
/// commitment instead of copied: kernel column `c` is the contiguous run of
/// logical carriers `r * columns + c` over every row `r`. A backend may answer
/// [`BinaryFieldSwitchSourceRequest`] with this or with a logical-order
/// `Vec<u128>`.
#[derive(Clone, Debug)]
pub struct BinaryKernelCarriers {
    storage: std::sync::Arc<Vec<u128>>,
    start: usize,
    len: usize,
    columns: usize,
}

impl BinaryKernelCarriers {
    /// View `storage[start..start + len]` as `len / columns` rows of
    /// `columns` kernel columns. `columns` and `len` are powers of two.
    pub fn new(
        storage: std::sync::Arc<Vec<u128>>,
        start: usize,
        len: usize,
        columns: usize,
    ) -> Result<Self, akita_error::AkitaError> {
        let end = start.checked_add(len);
        if !columns.is_power_of_two()
            || !len.is_power_of_two()
            || columns > len
            || end.is_none_or(|end| end > storage.len())
        {
            return Err(akita_error::AkitaError::InvalidInput(
                "kernel carrier view out of range".into(),
            ));
        }
        Ok(Self {
            storage,
            start,
            len,
            columns,
        })
    }

    /// The owner's carriers in kernel order.
    pub fn carriers(&self) -> &[u128] {
        &self.storage[self.start..self.start + self.len]
    }

    /// Kernel columns, the low logical index bits.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Copy into logical order: entry `r * columns + c` is kernel `c * rows + r`.
    pub fn to_logical(&self) -> Vec<u128> {
        let kernel = self.carriers();
        let rows = self.len / self.columns;
        let mut logical = vec![0u128; self.len];
        for (column, run) in kernel.chunks_exact(rows).enumerate() {
            for (row, &value) in run.iter().enumerate() {
                logical[row * self.columns + column] = value;
            }
        }
        logical
    }
}

/// Request canonical padded carrier words for the field-switch prover.
/// The backend validates the source owner and the complete commitment manifest.
pub struct BinaryFieldSwitchSourceRequest {
    pub manifest: BinaryCommittedGroupManifest,
    pub polynomial: [u8; 32],
}

/// Request private exact integer residuals after the outgoing witness commitment.
/// The caller supplies the accepted response challenges from the same transcript.
/// The backend replays the fixed response from its authenticated source handle;
/// projection rows never enter response selection or nonce grinding.
pub struct BinaryProjectionRequest {
    pub challenges: akita_challenges::Challenges,
}

/// Private result of a [`BinaryProjectionRequest`].
///
/// `matrix` is the source handle's A, shared rather than copied, so the
/// prover compiles the relation without deriving A again. Typed-prefix
/// preparation derives A itself, and Stage 3 reads the committed prefix table.
/// `prepared_a`, when present, is the same A with its adjoint transforms.
pub struct BinaryProjectionWitness {
    pub residuals: Vec<[i128; 648]>,
    pub matrix: std::sync::Arc<Vec<Vec<[i128; 648]>>>,
    pub prepared_a: Option<std::sync::Arc<super::PreparedBinaryA>>,
    /// Expanded B/D setup tables the backend holds for this setup, if any.
    pub digit_setup: Vec<std::sync::Arc<super::BinaryDigitSetupColumns>>,
}

/// One slot of a grouped root (`grouped_root.rs`): its word claim's terminal
/// and its singleton plan rebased into the common outgoing witness. The
/// backend answers with the slot's D payload and private preparation.
pub struct GroupedSlotWitnessRequest {
    pub manifest: BinaryCommittedGroupManifest,
    pub claim: BinaryTerminalClaim,
    pub plan: BinaryRootWitnessPlan,
}
