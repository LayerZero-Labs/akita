use crate::sources::packed_digits::PackedDigitsBacking;
use akita_error::AkitaError;

/// The host binds this round and every later one.
pub(super) const LAST_DEVICE_ROUND: usize = 11;
/// The host takes the table back once it has at most this many entries.
pub(super) const HOST_TAIL_ENTRIES: usize = 1 << 16;

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Device that serves a basis-8 direct range leaf over three-bit packed digits
/// from octet round 2 until the host takes its field table back.
///
/// The resident table is the live prefix of the folded range image, so a fold
/// of `n` entries leaves `n.div_ceil(2)` and reads a missing last entry as
/// zero. A round's sums are, for `k = 1..=4`, the sum over the round's pairs
/// `(left, right)` of the pair's equality weight times the `X^k` Taylor
/// coefficient of `Q(left + X (right - left))` divided by `binom(4, k)`. Pair
/// `j` has weight `eq_first[j % eq_first.len()] * eq_second[j / eq_first.len()]`.
///
/// `Ok(None)` declines for lack of capacity and leaves the device unchanged.
pub trait RangeDevice<E>: Send + Sync {
    /// Accumulate the octet-class histograms with the round-3 equality tables
    /// `e_first` and `e_second`, and return the quad-class weights of rounds 0
    /// and 1 blended at `tau3` and `tau2`. After `Ok(Some(_))`, the device holds
    /// everything rounds 2 and 3 need.
    fn init_resident_prefix(
        &mut self,
        e_first: &[E],
        e_second: &[E],
        tau3: E,
        tau2: E,
    ) -> Result<Option<Vec<E>>, AkitaError>;

    /// Round-2 sums over octet classes: class `c` pairs the quad values at
    /// `c % quad_values.len()` and `c / quad_values.len()`, weighted by the
    /// `tau3` blend of its octets' init weights.
    fn round2_from_quads(&mut self, quad_values: &[E]) -> Result<[E; 4], AkitaError>;

    /// Round-3 sums over the init tables with octet values folded at `r2`. The
    /// first sum is the weighted `Q(right) - Q(left)` instead.
    fn round3_from_quads(&mut self, quad_values: &[E], r2: E) -> Result<[E; 4], AkitaError>;

    /// Fold octet pairs at the round-3 `challenge` into a resident field table
    /// and return the sums of the round that follows.
    fn materialize_resident(
        &mut self,
        challenge: E,
        eq_first: &[E],
        eq_second: &[E],
    ) -> Result<Option<[E; 4]>, AkitaError>;

    /// Fold the resident table at `challenge` and return the sums of the round
    /// that follows.
    fn bind(
        &mut self,
        challenge: E,
        eq_first: &[E],
        eq_second: &[E],
    ) -> Result<Option<[E; 4]>, AkitaError>;

    /// Entries in the resident table.
    fn live_entries(&self) -> usize;

    /// Hand the resident table's `live_entries` values back to the host.
    fn into_values(self: Box<Self>) -> Result<Vec<E>, AkitaError>;
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Builds a [`RangeDevice`] for one basis-8 direct range leaf whose digits are
/// packed at three bits, given its live digit count, or returns `Ok(None)` to
/// leave the leaf on the host.
pub type RangeDeviceFactory<E> =
    fn(PackedDigitsBacking<'_>, usize) -> Result<Option<Box<dyn RangeDevice<E>>>, AkitaError>;
