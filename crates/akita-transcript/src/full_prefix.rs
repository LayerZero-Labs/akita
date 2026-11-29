//! Borrowed enclosing-channel boundary for the selected PCS.
//!
//! The caller owns the one full-prefix prefix/cursor. This module creates no transcript,
//! setup namespace, gate, copy boundary or final-response ceremony.

use akita_error::{checked, AkitaError};
use jolt_field::{CanonicalEncoding, Prime128Offset275};
pub use jolt_transcript::full_prefix::ChallengeTape;

/// One complete backend physical answer, matched by the enclosing catalog owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendQuery {
    pub copy: u8,
    pub role: u32,
    pub raw_bytes: u64,
    pub grind_bits: u8,
}

/// A restricted borrow of the enclosing prover/verifier cursor.
///
/// No implementation may create a replacement prefix or split a compound Q.
/// The upper bridge checks this request against its actual selected-catalog role metadata.
/// Errors returned by a codec must poison that cursor and abort the operation.
/// `nonce=None` requests prover search; `Some` replays the exact verifier nonce.
/// This is a trusted adapter contract: its views must borrow the SAME
/// SharedContext paired with the enclosing CopyChannel. An arbitrary
/// implementation's reported bytes do not independently prove its prefix.
pub trait BorrowedPcsChannel {
    fn copy_id(&self) -> u8;
    fn suite(&self) -> &[u8];
    fn header(&self) -> &[u8];
    fn root_commitment(&self) -> &[u8];
    fn next_role(&self) -> Result<u32, AkitaError>;
    fn absorb(&mut self, role: u32, payload: &[u8]) -> Result<(), AkitaError>;
    fn backend<R>(
        &mut self,
        query: BackendQuery,
        nonce: Option<u64>,
        decode: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<(u64, R), AkitaError>;

    /// The existing frontend codec owns Carrier493's joint seven-coordinate
    /// B162 answer and Carrier494..515's scalar answers. The bridge returns
    /// its canonical 21-byte values, without resqueezing a reconstructed tape.
    fn carrier_b162(
        &mut self,
        role: u32,
        count: usize,
        nonce: Option<u64>,
    ) -> Result<(u64, Vec<[u8; 21]>), AkitaError>;
}

/// Selected field-message length: a separate fixed256-candidate pool per coordinate.
pub fn p128_message_bytes(count: usize) -> Result<usize, AkitaError> {
    checked::product([count, 256, 16])
        .filter(|&bytes| count != 0 && bytes <= (1 << 24))
        .ok_or_else(|| AkitaError::InvalidInput("invalid selected P128 message length".into()))
}

/// Decode the first canonical P128 value from EACH fixed4096-byte coordinate pool.
/// No reduction, masking, cross-coordinate refill, second Q or retry is allowed.
/// All256 candidates (including the nuisance tail) belong to that coordinate.
pub fn decode_p128(
    count: usize,
    mut read: impl FnMut(&mut [u8]) -> Result<(), AkitaError>,
) -> Result<Vec<Prime128Offset275>, AkitaError> {
    p128_message_bytes(count)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| AkitaError::InvalidProof)?;
    for _ in 0..count {
        let mut pool = [0u8; 4096];
        read(&mut pool)?;
        let mut accepted = None;
        for bytes in pool.chunks_exact(16) {
            let bytes = <[u8; 16]>::try_from(bytes).map_err(|_| AkitaError::InvalidProof)?;
            if let Some(value) = Prime128Offset275::from_u128_checked(u128::from_le_bytes(bytes)) {
                accepted = Some(value);
                break;
            }
        }
        values.push(accepted.ok_or(AkitaError::InvalidProof)?);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_pools_keep_coordinate_offsets_and_accept_attempt256() {
        let mut coordinate = 0;
        let result = decode_p128(2, |pool| {
            pool.fill(255);
            let accepted = if coordinate == 0 { 7u128 } else { 8u128 };
            pool[4080..].copy_from_slice(&accepted.to_le_bytes());
            coordinate += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(coordinate, 2);
        assert_eq!(result[0].to_u128_checked(), Some(7));
        assert_eq!(result[1].to_u128_checked(), Some(8));
    }

    #[test]
    fn canonical_pool_exhaustion_and_bad_counts_fail_without_refill() {
        let mut calls = 0;
        assert!(decode_p128(1, |pool| {
            calls += 1;
            pool.fill(255);
            Ok(())
        })
        .is_err());
        assert_eq!(calls, 1);
        for count in [0, 4097, usize::MAX] {
            assert!(decode_p128(count, |_| {
                calls += 1;
                Ok(())
            })
            .is_err());
        }
        assert_eq!(calls, 1);
        assert!(decode_p128(1, |_| Err(AkitaError::InvalidProof)).is_err());
    }
}
