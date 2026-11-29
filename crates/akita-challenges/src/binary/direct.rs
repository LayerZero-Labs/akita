//! Selected direct raw-tape codecs. These never expand a challenge seed.

use akita_error::{checked, AkitaError};
use num_bigint::BigUint;

use super::combinatorics::Rank192;
use super::{root_family, BinaryChallenge, BinaryChallengeSampler};
use jolt_field::solinas::parallel::*;

const SLOT_BYTES: usize = 18;
const MAX_TAPE_BYTES: usize = 1 << 24;
const PROJECTION_Q: u32 = 268_433_353;
const PROJECTION_THRESHOLD: u32 = 4_294_933_648;
const PROJECTION_COORDINATES: usize = 27_216;

impl BinaryChallengeSampler {
    /// Size of the selected full-ball pool: `18 * (4 * count + 1024)`.
    ///
    /// Zero counts, arithmetic overflow and tapes above the per-message cap
    /// are rejected before allocation. The selected root uses `count = 256`.
    pub fn direct_tape_len(count: usize) -> Result<usize, AkitaError> {
        checked::mul_add(4, count, 1024)
            .and_then(|slots| slots.checked_mul(SLOT_BYTES))
            .filter(|&bytes| count != 0 && bytes <= MAX_TAPE_BYTES)
            .ok_or_else(|| AkitaError::InvalidInput("invalid direct binary pool size".into()))
    }

    /// Decode the first `count` accepted 137-bit ranks from 18-byte slots.
    ///
    /// Only the degree-162, bounded-weight-46 profile is supported. Each
    /// accepted rank selects its weight interval, then its colex subset;
    /// signs use the existing support-indexed `Shake256V1` rule. Upper seven
    /// slot bits, rejected slots and the unused pool tail are nuisance.
    /// An exhausted pool returns `None`; malformed lengths return an error.
    /// There is no seed expansion, operator filter or retry past the pool.
    pub fn decode_direct_tape(
        &self,
        message: &[u8],
        count: usize,
    ) -> Result<Option<Vec<BinaryChallenge>>, AkitaError> {
        if self.profile() != &root_family::profile()? {
            return Err(AkitaError::InvalidInput(
                "direct binary tape requires the selected bounded46 profile".into(),
            ));
        }
        if message.len() != Self::direct_tape_len(count)? {
            return Err(AkitaError::InvalidInput(
                "direct binary tape has the wrong length".into(),
            ));
        }
        let profile = self.profile();
        let counts = profile.scalar_ring().counts();
        // A slot is accepted when its masked 137-bit little-endian rank is
        // below the family size; compare the bytes from the top, which is the
        // integer comparison without building the integer.
        let mut cardinality = [0u8; SLOT_BYTES];
        let size = profile.cardinality().to_bytes_le();
        if size.len() > SLOT_BYTES {
            return Err(AkitaError::InvalidInput(
                "direct binary family exceeds the slot width".into(),
            ));
        }
        cardinality
            .get_mut(..size.len())
            .ok_or(AkitaError::InvalidProof)?
            .copy_from_slice(&size);
        let masked = |slot: &[u8]| {
            let mut bytes = [0u8; SLOT_BYTES];
            bytes.copy_from_slice(slot);
            if let Some(high) = bytes.last_mut() {
                *high &= 1;
            }
            bytes
        };
        let mut accepted = Vec::new();
        accepted
            .try_reserve_exact(count)
            .map_err(|_| AkitaError::InvalidInput("direct binary allocation failed".into()))?;
        for slot in message.chunks_exact(SLOT_BYTES) {
            let bytes = masked(slot);
            if bytes.iter().rev().lt(cardinality.iter().rev()) {
                accepted.push(bytes);
                if accepted.len() == count {
                    break;
                }
            }
        }
        // Each accepted rank decodes independently: its weight interval, its
        // colex subset and its support-indexed signs. Decoding every accepted
        // slot before the exhaustion check keeps the serial decoder's error
        // order; the outputs keep the slot order.
        let decode = |bytes: &[u8; SLOT_BYTES]| {
            let rank = BigUint::from_bytes_le(bytes);
            let weight = counts.weight_for_ball_rank(&rank, profile.weight_cap());
            let local_rank = if weight == 0 {
                rank
            } else {
                rank - counts.ball(weight - 1)
            };
            let support = counts.unrank_colex(local_rank, weight)?;
            let (mut sign_input, mut sign_bytes) = (Vec::new(), Vec::new());
            Ok::<_, AkitaError>(BinaryChallenge::from_support(
                profile,
                &support,
                &mut sign_input,
                &mut sign_bytes,
            ))
        };
        let decoded: Vec<Result<BinaryChallenge, AkitaError>> = match counts.fixed() {
            // Fixed-width ranks: the same arithmetic without big integers, and
            // one set of support and sign buffers per worker.
            Some(tables) => {
                type Buffers = (Vec<u16>, Vec<u8>, Vec<u8>);
                let decode_fixed = |(support, sign_input, sign_bytes): &mut Buffers,
                                    bytes: &[u8; SLOT_BYTES]| {
                    let rank = Rank192::from_le_bytes(bytes).ok_or(AkitaError::InvalidProof)?;
                    let weight = tables.weight_for_ball_rank(rank, profile.weight_cap());
                    let local_rank = tables
                        .shell_rank(rank, weight)
                        .ok_or(AkitaError::InvalidProof)?;
                    support.resize(weight, 0);
                    let support = tables.unrank_colex(local_rank, weight, support)?;
                    Ok(BinaryChallenge::from_support(
                        profile, support, sign_input, sign_bytes,
                    ))
                };
                #[cfg(feature = "parallel")]
                {
                    accepted
                        .par_iter()
                        .map_init(|| (Vec::new(), Vec::new(), Vec::new()), decode_fixed)
                        .collect()
                }
                #[cfg(not(feature = "parallel"))]
                {
                    let mut buffers = (Vec::new(), Vec::new(), Vec::new());
                    accepted
                        .iter()
                        .map(|bytes| decode_fixed(&mut buffers, bytes))
                        .collect()
                }
            }
            None => cfg_iter!(accepted).map(decode).collect(),
        };
        let mut output = Vec::new();
        output
            .try_reserve_exact(count)
            .map_err(|_| AkitaError::InvalidInput("direct binary allocation failed".into()))?;
        for challenge in decoded {
            output.push(challenge?);
        }
        Ok((output.len() == count).then_some(output))
    }

    /// Exact bytes in the one global seven-row selected projection pool.
    pub const PROJECTION_TAPE_BYTES: usize = 109_888 * 4;

    /// Decode seven row-major rows of 3,888 q28 coordinates from one pool.
    ///
    /// Read LE32 slots, accept `x < 16*q`, and emit the first 27,216 `x % q`
    /// values. Every residue has exactly 16 accepted preimages. No row resets
    /// the pool cursor. Rejected words and the unused tail are retained
    /// nuisance; exhaustion returns `None` and never draws another tape.
    pub fn decode_projection_tape(message: &[u8]) -> Result<Option<Vec<u32>>, AkitaError> {
        if message.len() != Self::PROJECTION_TAPE_BYTES {
            return Err(AkitaError::InvalidInput(
                "selected projection tape has the wrong length".into(),
            ));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(PROJECTION_COORDINATES)
            .map_err(|_| {
                AkitaError::InvalidInput("selected projection allocation failed".into())
            })?;
        for slot in message.chunks_exact(4) {
            let bytes = <[u8; 4]>::try_from(slot).map_err(|_| {
                AkitaError::InvalidInput("selected projection slot has the wrong length".into())
            })?;
            let value = u32::from_le_bytes(bytes);
            if value < PROJECTION_THRESHOLD {
                output.push(value % PROJECTION_Q);
                if output.len() == PROJECTION_COORDINATES {
                    return Ok(Some(output));
                }
            }
        }
        Ok(None)
    }
}
