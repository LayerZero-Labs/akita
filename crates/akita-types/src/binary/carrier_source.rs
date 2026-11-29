//! Compact binary carriers that the caller keeps and the prover reads by range.
use akita_error::AkitaError;

/// The compact carriers of a binary source, read by range and never retained.
///
/// Polynomial `p` has `carriers(p)` carriers in logical order, each packing
/// `128 / word_width` words low bit first. A source can hold its carriers in
/// memory or produce each range on demand, as long as every read of a range
/// returns the same carriers.
///
/// # Read pattern
///
/// A source that packs on demand must make exactly these reads cheap:
/// - **Short strided ranges, concurrently.** The prover lays the carriers out
///   in its kernel order (column-major in a `rows x columns` grid per
///   polynomial). Each worker task owns 8 adjacent columns of one polynomial
///   and reads, for every row `r`, the range of the (up to) 8 carriers
///   starting at `r * columns + first_column`: at 1024 columns, a window of 8
///   carriers out of every 1024. All workers read at once, from any
///   polynomial, so `read_carriers` must be callable from many threads.
/// - **Each carrier once per pass.** One pass reads every carrier of every
///   polynomial exactly once, and nothing past `carriers(p)`. The unused high
///   bits of each polynomial's last carrier are checked on that same read.
/// - **Two passes per proof.** The commitment
///   (`CpuBackend::commit_binary_carriers`) reads the whole source once, in
///   runs of 128 columns of one polynomial; the attachment before the opening
///   (`CpuBackend::attach_binary_carriers`) reads it once more, all at once.
///   The opening itself reads the attachment's copy, never the source.
pub trait BinaryCarrierSource: Sync {
    /// Number of polynomials (owners) of the source.
    fn polynomials(&self) -> usize;
    /// Number of carriers of `polynomial`.
    fn carriers(&self, polynomial: usize) -> usize;
    /// Write carriers `first..first + out.len()` of `polynomial` into `out`.
    fn read_carriers(
        &self,
        polynomial: usize,
        first: usize,
        out: &mut [u128],
    ) -> Result<(), AkitaError>;
}

/// In-memory carriers, one slice per polynomial (for example `[Vec<u128>]`).
impl<T: AsRef<[u128]> + Sync> BinaryCarrierSource for [T] {
    fn polynomials(&self) -> usize {
        self.len()
    }
    fn carriers(&self, polynomial: usize) -> usize {
        self.get(polynomial)
            .map_or(0, |carriers| carriers.as_ref().len())
    }
    fn read_carriers(
        &self,
        polynomial: usize,
        first: usize,
        out: &mut [u128],
    ) -> Result<(), AkitaError> {
        let range = first
            .checked_add(out.len())
            .and_then(|end| self.get(polynomial)?.as_ref().get(first..end))
            .ok_or_else(|| AkitaError::InvalidInput("binary carrier range out of bounds".into()))?;
        out.copy_from_slice(range);
        Ok(())
    }
}
