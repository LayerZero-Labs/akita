//! The fixed binary root family selected by an ordinary group draw.

use super::{BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing};
use crate::SparseChallenge;
use akita_error::AkitaError;

pub(crate) const IDENTITY: &[u8] = b"\x01akita/binary-root/phi243/bounded46/direct-tape-v1";
pub(crate) const WEIGHT: usize = 46;

pub(crate) fn profile() -> Result<BinaryChallengeProfile, AkitaError> {
    BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, WEIGHT)
}

pub(crate) fn validate(degree: usize, required_bits: u32) -> Result<(), &'static str> {
    if degree != BinaryScalarRing::Cyclotomic243.degree() {
        return Err("binary root challenges require the degree-162 Phi243 scalar ring");
    }
    if !profile().is_ok_and(|profile| profile.meets_budget(1, required_bits)) {
        return Err("binary root family has insufficient per-draw entropy");
    }
    Ok(())
}

pub(crate) fn entropy_bits(degree: usize) -> f64 {
    if degree != BinaryScalarRing::Cyclotomic243.degree() {
        return f64::NEG_INFINITY;
    }
    profile().map_or(f64::NEG_INFINITY, |profile| {
        profile
            .cardinality()
            .to_bytes_be()
            .iter()
            .fold(0.0f64, |n, byte| n * 256.0 + f64::from(*byte))
            .log2()
    })
}

/// Byte length of the direct tape that `count` root column challenges
/// decode from: `18 * (4 * count + 1024)`.
pub(crate) fn tape_len(count: usize) -> Result<usize, AkitaError> {
    BinaryChallengeSampler::direct_tape_len(count).map_err(|_| {
        AkitaError::InvalidSetup("binary root challenge count has no direct tape".into())
    })
}

/// Decode `count` root column challenges from one direct transcript tape.
///
/// The tape is the squeezed transcript message itself, never a seed: each
/// accepted 137-bit slot rank is one challenge coordinate. Returns `None`
/// when the tape has fewer than `count` accepted ranks.
pub(crate) fn decode(
    tape: &[u8],
    count: usize,
) -> Result<Option<Vec<SparseChallenge>>, AkitaError> {
    let Some(binary) = BinaryChallengeSampler::new(profile()?).decode_direct_tape(tape, count)?
    else {
        return Ok(None);
    };
    let mut sampled = Vec::new();
    sampled
        .try_reserve_exact(count)
        .map_err(|_| AkitaError::InvalidInput("binary challenge allocation failed".into()))?;
    for challenge in binary {
        let mut positions = crate::SparseChallengePositions::new();
        let mut coeffs = crate::SparseChallengeCoefficients::new();
        positions
            .try_reserve_exact(challenge.weight())
            .map_err(|_| {
                AkitaError::InvalidInput("binary challenge positions allocation failed".into())
            })?;
        coeffs.try_reserve_exact(challenge.weight()).map_err(|_| {
            AkitaError::InvalidInput("binary challenge coefficients allocation failed".into())
        })?;
        for term in challenge.terms() {
            positions.push(u32::from(term.position));
            coeffs.push(term.coefficient);
        }
        sampled.push(SparseChallenge { positions, coeffs });
    }
    Ok(Some(sampled))
}

#[cfg(test)]
mod tests;
