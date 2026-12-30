//! Prover-side hiding randomness for schedules with randomness columns.
//!
//! Clear schedules declare zero randomness columns and never draw coins, so
//! their commitments and proofs stay deterministic and byte-identical. Every
//! buffer that holds sampled bytes or digits is wrapped in `Zeroizing`, so it
//! is wiped on drop.
//!
//! Private coins come from `jolt_transcript::OwnedCoins` / `ProverCoins`
//! (backed by a zeroizing SHAKE128 sponge). A commitment reused across proofs
//! (trusted advice, a committed program) may be made by a party other than the
//! prover: [`HidingRandomness`] carries its B randomness out of the committing
//! process, and [`CpuBackend::recommit_hiding`](crate::CpuBackend::recommit_hiding)
//! replays it under an equality check to rebuild the same commitment.

use akita_error::AkitaError;
use jolt_transcript::{OwnedCoins, ProverCoins};
use rand_core::RngCore;
use std::sync::Mutex;
use zeroize::Zeroizing;

/// The B hiding randomness one commitment was made with, exported from its
/// [`CommitmentHandle`](crate::CommitmentHandle) by
/// [`hiding_randomness`](crate::CommitmentHandle::hiding_randomness).
///
/// Whoever holds it and the committed source can rebuild the commitment's
/// opening handle, or check the commitment, with
/// [`CpuBackend::recommit_hiding`](crate::CpuBackend::recommit_hiding). It is
/// as secret as the source: the digits are wiped on drop and never printed.
///
/// WARNING: committing other data under the same randomness would publish
/// the commitment to the difference of the two messages. Each call to
/// `recommit_hiding` therefore clones these digits into a fresh per-call
/// single-draw replay source, draws them once for that call, and returns a
/// handle only when the rebuilt commitment matches the caller-supplied
/// `expected` commitment. That check prevents reusing randomness on a changed
/// source only when the caller supplies the authenticated original `expected`
/// commitment together with the original profile (`family`, `context`) and
/// backend setup.
pub struct HidingRandomness {
    digits: Zeroizing<Vec<i8>>,
}

impl HidingRandomness {
    const MAGIC: [u8; 4] = *b"AKHR";
    const VERSION: u8 = 1;
    const HEADER_BYTES: usize = Self::MAGIC.len() + 1 + size_of::<u64>();

    /// Wrap the randomness drawn for a hiding commitment. Clear commitments have none.
    pub(crate) fn from_digits(digits: &[i8]) -> Result<Self, AkitaError> {
        if digits.is_empty() {
            return Err(AkitaError::InvalidInput(
                "a clear commitment has no hiding randomness".into(),
            ));
        }
        Ok(Self {
            digits: Zeroizing::new(digits.to_vec()),
        })
    }

    /// The versioned wire form: `b"AKHR"`, version `1`, the coefficient
    /// count as a little-endian `u64`, then one two's-complement byte per
    /// coefficient.
    pub fn to_bytes(&self) -> Zeroizing<Vec<u8>> {
        let mut bytes = Zeroizing::new(Vec::with_capacity(Self::HEADER_BYTES + self.digits.len()));
        bytes.extend_from_slice(&Self::MAGIC);
        bytes.push(Self::VERSION);
        bytes.extend_from_slice(&(self.digits.len() as u64).to_le_bytes());
        bytes.extend(self.digits.iter().map(|&digit| digit.to_le_bytes()[0]));
        bytes
    }

    /// Decodes [`to_bytes`](Self::to_bytes)'s form.
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidInput`] for another magic or version, a count
    /// that disagrees with the payload length, or no coefficients. The
    /// digits' alphabet is checked against the commitment's profile when
    /// they are replayed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AkitaError> {
        let invalid = |reason: &str| {
            AkitaError::InvalidInput(format!("hiding randomness encoding: {reason}"))
        };
        let (magic, rest) = bytes
            .split_first_chunk::<4>()
            .ok_or_else(|| invalid("truncated header"))?;
        if *magic != Self::MAGIC {
            return Err(invalid("unknown magic"));
        }
        let (&version, rest) = rest
            .split_first()
            .ok_or_else(|| invalid("truncated header"))?;
        if version != Self::VERSION {
            return Err(invalid("unsupported version"));
        }
        let (count, payload) = rest
            .split_first_chunk::<8>()
            .ok_or_else(|| invalid("truncated header"))?;
        if u64::from_le_bytes(*count) != payload.len() as u64 {
            return Err(invalid("coefficient count disagrees with the payload"));
        }
        if payload.is_empty() {
            return Err(invalid("no coefficients"));
        }
        let mut digits = Zeroizing::new(Vec::new());
        digits
            .try_reserve_exact(payload.len())
            .map_err(|_| AkitaError::InvalidInput("hiding randomness allocation failed".into()))?;
        digits.extend(payload.iter().map(|&byte| i8::from_le_bytes([byte])));
        Ok(Self { digits })
    }
}

impl core::fmt::Debug for HidingRandomness {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HidingRandomness")
            .field("len", &self.digits.len())
            .finish_non_exhaustive()
    }
}

/// Draw `len` digits uniformly from the balanced alphabet
/// `[-2^(log_basis - 1), 2^(log_basis - 1) - 1]` using `coins`.
///
/// Each digit comes from one masked byte of private SHAKE128 output: no
/// rejection, no branch, and no lookup table, so running time and memory
/// addresses are independent of the sampled digits. Both the raw byte buffer
/// and the returned digit buffer are zeroed on drop.
///
/// When `len == 0`, returns an empty vector without drawing any coins.
pub(crate) fn sample_box_digits(
    coins: &mut ProverCoins<'_>,
    len: usize,
    log_basis: u32,
) -> Result<Zeroizing<Vec<i8>>, AkitaError> {
    if !(1..=8).contains(&log_basis) {
        return Err(AkitaError::InvalidInput(format!(
            "hiding randomness needs log_basis in 1..=8, got {log_basis}"
        )));
    }
    if len == 0 {
        return Ok(Zeroizing::new(Vec::new()));
    }
    let mask = ((1u16 << log_basis) - 1) as u8;
    let half = 1i16 << (log_basis - 1);
    let mut bytes = Zeroizing::new(vec![0u8; len]);
    coins.fill_bytes(bytes.as_mut_slice());
    Ok(Zeroizing::new(
        bytes
            .iter()
            .map(|&byte| (i16::from(byte & mask) - half) as i8)
            .collect(),
    ))
}

/// Where a backend draws hiding randomness from.
enum Draw {
    /// No source: drawing any randomness is an error.
    #[cfg(test)]
    None,
    /// Lazily OS-seeded private SHAKE128 sponge (`OwnedCoins::from_os_entropy`).
    /// Deferred until the first non-zero draw so clear schedules never touch OS
    /// entropy.
    Os(Option<OwnedCoins>),
    /// Caller-supplied private SHAKE128 sponge.
    Owned(OwnedCoins),
    /// Exported randomness, replayed once and in full; `None` once drawn.
    Replay(Option<Zeroizing<Vec<i8>>>),
}

/// The private coin source a backend draws hiding randomness from.
///
/// A backend owns one source; commitments and folds draw from it in the
/// order the protocol runs.
pub(crate) struct HidingCoins(Mutex<Draw>);

impl HidingCoins {
    /// Lazily initialized operating-system SHAKE128 private coins.
    pub(crate) fn os() -> Self {
        Self(Mutex::new(Draw::Os(None)))
    }

    /// No source: drawing any randomness is an error.
    #[cfg(test)]
    pub(crate) fn sourceless() -> Self {
        Self(Mutex::new(Draw::None))
    }

    /// A caller-provided private SHAKE128 coin stream.
    pub(crate) fn from_owned(coins: OwnedCoins) -> Self {
        Self(Mutex::new(Draw::Owned(coins)))
    }

    /// A fresh per-call replay source that clones `randomness` and yields it
    /// for at most one draw within a single `recommit_hiding` call.
    pub(crate) fn replay(randomness: &HidingRandomness) -> Self {
        Self(Mutex::new(Draw::Replay(Some(randomness.digits.clone()))))
    }

    /// Draw `len` digits uniformly from the balanced alphabet
    /// `[-2^(log_basis - 1), 2^(log_basis - 1) - 1]`; a replaying source
    /// returns its digits instead.
    ///
    /// When `len == 0`, returns immediately without touching the coin source
    /// or OS entropy.
    ///
    /// # Panics
    ///
    /// On the default OS-seeded source (`Draw::Os`), the first nonzero draw
    /// initializes [`OwnedCoins::from_os_entropy`] outside the internal lock,
    /// which panics if the operating system fails to supply entropy without
    /// poisoning the lock for later callers.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] on a sourceless executor,
    /// and [`AkitaError::InvalidInput`] for an unsupported alphabet, or for
    /// replayed randomness of another length or outside the alphabet, or drawn
    /// twice.
    pub(crate) fn sample(
        &self,
        len: usize,
        log_basis: u32,
    ) -> Result<Zeroizing<Vec<i8>>, AkitaError> {
        if len == 0 {
            return Ok(Zeroizing::new(Vec::new()));
        }
        {
            let mut draw = self
                .0
                .lock()
                .map_err(|_| AkitaError::Internal("hiding randomness source is poisoned".into()))?;
            match &mut *draw {
                #[cfg(test)]
                Draw::None => {
                    return Err(AkitaError::UnsupportedSchedule(
                        "schedule declares hiding randomness, but commitment executor has no coin source"
                            .into(),
                    ));
                }
                Draw::Os(Some(owned)) | Draw::Owned(owned) => {
                    let mut coins = owned.coins();
                    return sample_box_digits(&mut coins, len, log_basis);
                }
                Draw::Os(None) => {}
                Draw::Replay(digits) => {
                    return sample_replayed_digits(digits, len, log_basis);
                }
            }
        }
        // Initialize OS entropy outside the mutex so an upstream panic in
        // `OwnedCoins::from_os_entropy` does not poison the backend lock.
        let fresh = OwnedCoins::from_os_entropy();
        let mut draw = self
            .0
            .lock()
            .map_err(|_| AkitaError::Internal("hiding randomness source is poisoned".into()))?;
        match &mut *draw {
            Draw::Os(slot) => {
                let owned = slot.get_or_insert(fresh);
                let mut coins = owned.coins();
                sample_box_digits(&mut coins, len, log_basis)
            }
            _ => Err(AkitaError::Internal(
                "hiding randomness source changed kind during initialization".into(),
            )),
        }
    }

    /// Fails unless a replaying source was drawn, so replayed randomness
    /// never goes unused by a clear profile.
    pub(crate) fn ensure_replayed(&self) -> Result<(), AkitaError> {
        let draw = self
            .0
            .lock()
            .map_err(|_| AkitaError::Internal("hiding randomness source is poisoned".into()))?;
        match &*draw {
            Draw::Replay(Some(_)) => Err(AkitaError::InvalidInput(
                "the commitment's profile draws no hiding randomness".into(),
            )),
            #[cfg(test)]
            Draw::None => Ok(()),
            Draw::Os(_) | Draw::Owned(_) | Draw::Replay(None) => Ok(()),
        }
    }
}

fn sample_replayed_digits(
    slot: &mut Option<Zeroizing<Vec<i8>>>,
    len: usize,
    log_basis: u32,
) -> Result<Zeroizing<Vec<i8>>, AkitaError> {
    let digits = slot
        .take()
        .ok_or_else(|| AkitaError::InvalidInput("replayed hiding randomness drawn twice".into()))?;
    if digits.len() != len {
        return Err(AkitaError::InvalidInput(format!(
            "hiding randomness has {} coefficients; the commitment's profile draws {len}",
            digits.len()
        )));
    }
    if !(1..=8).contains(&log_basis) {
        return Err(AkitaError::InvalidInput(format!(
            "hiding randomness needs log_basis in 1..=8, got {log_basis}"
        )));
    }
    let half = 1i16 << (log_basis - 1);
    let (low, high) = digits
        .iter()
        .fold((i8::MAX, i8::MIN), |(low, high), &digit| {
            (low.min(digit), high.max(digit))
        });
    if i16::from(low) < -half || i16::from(high) >= half {
        return Err(AkitaError::InvalidInput(
            "hiding randomness lies outside the profile's digit alphabet".into(),
        ));
    }
    Ok(digits)
}

/// Deterministic private SHAKE128 coin stream for unit tests.
#[cfg(test)]
pub(crate) fn seeded_coins_for_test(seed: [u8; 32]) -> OwnedCoins {
    use jolt_transcript::{session_id, BytesMsg, ProverState, ProverTranscript, Shake128};
    let mut prover = ProverState::<Shake128>::new_with_seed(
        &session_id(),
        &BytesMsg(b"akita-cpu-backend/hiding-test".to_vec()),
        seed,
    );
    prover.coins().split()
}

#[cfg(test)]
#[path = "hiding_tests.rs"]
pub(crate) mod integration_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_cover_exactly_the_balanced_alphabet() {
        let coins = HidingCoins::from_owned(seeded_coins_for_test([7; 32]));
        let digits = coins.sample(4096, 3).unwrap();
        assert_eq!(digits.len(), 4096);
        assert!(digits.iter().all(|digit| (-4..=3).contains(digit)));
        assert!(digits.contains(&-4) && digits.contains(&3));
        assert!(coins.sample(0, 3).unwrap().is_empty());

        // OS-backed stream also covers the balanced alphabet and rejects out-of-range bases.
        let os_coins = HidingCoins::os();
        let os_digits = os_coins.sample(4096, 3).unwrap();
        assert_eq!(os_digits.len(), 4096);
        assert!(os_digits.iter().all(|digit| (-4..=3).contains(digit)));
        assert!(os_digits.contains(&-4) && os_digits.contains(&3));
        assert!(os_coins.sample(16, 0).is_err());
        assert!(os_coins.sample(16, 9).is_err());
    }

    #[test]
    fn zero_len_sample_does_not_advance_or_require_coins() {
        let sourceless = HidingCoins::sourceless();
        assert!(sourceless.sample(0, 3).unwrap().is_empty());
        assert!(sourceless.sample(1, 3).is_err());

        let a = HidingCoins::from_owned(seeded_coins_for_test([11; 32]));
        let b = HidingCoins::from_owned(seeded_coins_for_test([11; 32]));
        assert!(a.sample(0, 3).unwrap().is_empty());
        assert_eq!(a.sample(64, 3).unwrap(), b.sample(64, 3).unwrap());
    }

    #[test]
    fn hiding_randomness_roundtrip_and_rejects_malformed_encodings() {
        let coins = HidingCoins::from_owned(seeded_coins_for_test([42; 32]));
        let digits = coins.sample(128, 3).unwrap();
        let randomness = HidingRandomness::from_digits(&digits).unwrap();
        assert_eq!(
            format!("{randomness:?}"),
            "HidingRandomness { len: 128, .. }"
        );
        let bytes = randomness.to_bytes();
        let decoded = HidingRandomness::from_bytes(&bytes).unwrap();
        assert_eq!(*decoded.digits, *digits);

        // Empty digits rejected at construction and on wire.
        assert!(HidingRandomness::from_digits(&[]).is_err());
        let mut empty_wire = Vec::new();
        empty_wire.extend_from_slice(b"AKHR");
        empty_wire.push(1);
        empty_wire.extend_from_slice(&0u64.to_le_bytes());
        assert!(HidingRandomness::from_bytes(&empty_wire).is_err());

        // Bad magic rejected.
        let mut bad_magic = bytes.to_vec();
        bad_magic[0] = b'X';
        assert!(HidingRandomness::from_bytes(&bad_magic).is_err());

        // Bad version rejected.
        let mut bad_version = bytes.to_vec();
        bad_version[4] = 2;
        assert!(HidingRandomness::from_bytes(&bad_version).is_err());

        // Truncated header and payload rejected.
        assert!(HidingRandomness::from_bytes(&bytes[..3]).is_err());
        assert!(HidingRandomness::from_bytes(&bytes[..4]).is_err());
        assert!(HidingRandomness::from_bytes(&bytes[..10]).is_err());
        assert!(HidingRandomness::from_bytes(&bytes[..bytes.len() - 1]).is_err());

        // Trailing extra byte rejected.
        let mut extra = bytes.to_vec();
        extra.push(0);
        assert!(HidingRandomness::from_bytes(&extra).is_err());

        // Count mismatch rejected.
        let mut bad_count = bytes.to_vec();
        bad_count[5..13].copy_from_slice(&127u64.to_le_bytes());
        assert!(HidingRandomness::from_bytes(&bad_count).is_err());
    }

    #[test]
    fn replay_enforces_single_use_length_and_alphabet() {
        let randomness = HidingRandomness::from_digits(&[-4, 0, 3, -1]).unwrap();

        // Unused replay fails ensure_replayed.
        let unused = HidingCoins::replay(&randomness);
        assert!(unused.ensure_replayed().is_err());

        // Wrong length fails.
        let wrong_len = HidingCoins::replay(&randomness);
        assert!(wrong_len.sample(3, 3).is_err());
        assert!(wrong_len.sample(4, 3).is_err());

        // Out-of-alphabet digit (-4 outside log_basis=2 range [-2, 1]) fails.
        let bad_alpha = HidingCoins::replay(&randomness);
        assert!(bad_alpha.sample(4, 2).is_err());
        assert!(bad_alpha.sample(4, 3).is_err());

        // Exact replay succeeds once, then rejects a second draw.
        let replay = HidingCoins::replay(&randomness);
        assert_eq!(*replay.sample(4, 3).unwrap(), vec![-4, 0, 3, -1]);
        assert!(replay.ensure_replayed().is_ok());
        assert!(replay.sample(4, 3).is_err());
    }
}
