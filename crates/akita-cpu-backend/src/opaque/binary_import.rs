//! Explicit compact import; the signed index map remains the sole address authority.

use super::packed::pack_logical_words;
use super::MAX_BINARY_SOURCE_MATERIAL_BYTES;
use akita_error::{checked, AkitaError};
use akita_types::binary_source::{BinaryCarrierSource, BinarySourceDescriptor};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::{size_of, MaybeUninit};

/// Columns written by one task of [`kernel_order_carriers`]. Each task reads
/// this many adjacent logical carriers per row and writes as many sequential runs.
const KERNEL_ORDER_BLOCK_COLUMNS: usize = 8;

pub(super) enum BinarySourceInput {
    Logical(Vec<Vec<u128>>),
    Packed {
        logical_len: usize,
        carriers: Vec<Vec<u128>>,
    },
}

impl BinarySourceInput {
    /// Lay the source out as owner-major kernel-order carriers.
    pub(super) fn prepare(
        self,
        descriptor: &BinarySourceDescriptor,
    ) -> Result<KernelCarriers, AkitaError> {
        match self {
            Self::Logical(words) => pack_logical_words(descriptor, &words),
            Self::Packed {
                logical_len,
                carriers,
            } => {
                if logical_len != descriptor.index_map().logical_len() {
                    return Err(packed_mismatch());
                }
                packed_kernel_carriers(descriptor, carriers.as_slice())
            }
        }
    }
}

fn packed_mismatch() -> AkitaError {
    AkitaError::InvalidInput("packed binary carriers differ from their descriptor".into())
}

/// Owner-major kernel-order carriers of a compact source. Each polynomial
/// supplies exactly `ceil(logical_len / (128 / word_width))` carriers, with
/// zero unused high bits in its last carrier; padding carriers are zero.
pub(super) fn packed_kernel_carriers(
    descriptor: &BinarySourceDescriptor,
    source: &(impl BinaryCarrierSource + ?Sized),
) -> Result<KernelCarriers, AkitaError> {
    check_packed_counts(descriptor, source)?;
    kernel_order_carriers(descriptor, |owner, first, out| {
        source.read_carriers(owner, first, out)
    })
}

/// [`packed_kernel_carriers`] handed to `visit` one run of whole kernel
/// columns of one owner at a time, in kernel order, with the digest of all of
/// them. Only one run is resident: the source is never laid out whole in
/// kernel order.
///
/// This function owns the run width: `run_columns` clamped between one
/// task's block and one owner's columns, a power of two. `visit` takes each
/// run's width from its length (`padded_carriers / columns` carriers per
/// kernel column).
pub(super) fn packed_kernel_runs(
    descriptor: &BinarySourceDescriptor,
    source: &(impl BinaryCarrierSource + ?Sized),
    run_columns: usize,
    mut visit: impl FnMut(&[u128]) -> Result<(), AkitaError>,
) -> Result<u64, AkitaError> {
    check_packed_counts(descriptor, source)?;
    let tasks = KernelTasks::new(descriptor)?;
    let read = |owner, first, out: &mut [u128]| source.read_carriers(owner, first, out);
    // Runs are a power of two of whole tasks that divides one owner's columns.
    let run_columns = run_columns.clamp(tasks.block, tasks.columns);
    if !run_columns.is_power_of_two() {
        return Err(AkitaError::InvalidProof);
    }
    let run_tasks = run_columns / tasks.block;
    let run_len = checked::product([run_tasks, tasks.block_len]).ok_or(AkitaError::InvalidProof)?;
    let mut run = Vec::new();
    run.try_reserve_exact(run_len)
        .map_err(|_| AkitaError::InvalidProof)?;
    let mut digest = 0u64;
    for first_task in (0..tasks.count / tasks.block_len).step_by(run_tasks) {
        run.clear();
        let spare = run
            .spare_capacity_mut()
            .get_mut(..run_len)
            .ok_or(AkitaError::InvalidProof)?;
        digest = digest.wrapping_add(tasks.fill(&read, first_task, spare)?);
        // SAFETY: `fill` wrote every slot of the `run_tasks` whole tasks that
        // make up the first `run_len` slots, or returned an error above.
        unsafe { run.set_len(run_len) };
        visit(&run)?;
    }
    Ok(digest)
}

/// Check a compact source's shape against the descriptor: its polynomial
/// count, and [`live_carriers`] carriers in each. Its last carriers' unused
/// high bits are checked by [`KernelTasks::fill`] on the values it writes, so
/// no carrier is read twice.
fn check_packed_counts(
    descriptor: &BinarySourceDescriptor,
    source: &(impl BinaryCarrierSource + ?Sized),
) -> Result<(), AkitaError> {
    let count = live_carriers(descriptor)?;
    let polynomials = descriptor.polynomials().len();
    if source.polynomials() != polynomials
        || (0..polynomials).any(|polynomial| source.carriers(polynomial) != count)
    {
        return Err(packed_mismatch());
    }
    Ok(())
}

/// The carriers each polynomial supplies: `ceil(logical_len / (128 /
/// word_width))`. Every later carrier, to the padded count, is zero.
fn live_carriers(descriptor: &BinarySourceDescriptor) -> Result<usize, AkitaError> {
    let index = descriptor.index_map();
    checked::div_ceil(index.logical_len(), 128 / index.word_width())
        .ok_or(AkitaError::InvalidProof)
}

/// Owner-major kernel-order carriers and their digest.
pub(super) struct KernelCarriers {
    pub(super) carriers: Vec<u128>,
    /// The sum of [`carrier_digest`] over every kernel slot. It tells the
    /// committed carriers from different ones supplied again for the opening;
    /// it binds nothing (the commitment does).
    pub(super) digest: u64,
}

/// One kernel slot's term of [`KernelCarriers::digest`]: the sum of
/// [`half_digest`] of the carrier's low half at half address `2 * address`
/// and of its high half at `2 * address + 1`. Each half's term is a bijection
/// of that half, so a change confined to one half of one carrier changes the
/// digest, whatever the other half holds. Terms add, so the digest does not
/// depend on how the slots are split between tasks.
fn carrier_digest(address: usize, carrier: u128) -> u64 {
    let half = (address as u64).wrapping_mul(2);
    half_digest(half, carrier as u64).wrapping_add(half_digest(half | 1, (carrier >> 64) as u64))
}

/// Odd, so `half * DIGEST_HALF_KEY` is a bijection of the half address.
const DIGEST_HALF_KEY: u64 = 0x9e37_79b9_7f4a_7c15;

/// murmur3's 64-bit finalizer (`fmix64`) of `value` XOR the key of its half
/// address: a bijection of `value` for every address.
fn half_digest(half: u64, value: u64) -> u64 {
    let mut x = value ^ half.wrapping_mul(DIGEST_HALF_KEY);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Owner-major carriers in the published kernel order, within the private
/// material budget, and their digest.
///
/// `read(owner, first, out)` fills `out` with logical carriers
/// `first..first + out.len()` of `owner`. It is called once for each run of
/// up to [`KERNEL_ORDER_BLOCK_COLUMNS`] adjacent carriers below
/// [`live_carriers`], so every carrier is read exactly once; later carriers
/// are zero. Each owner's last live carrier must have zero unused high bits.
/// An owner's kernel address `j * rows + r` holds its carrier
/// `r * columns + j`, which is `BinaryIndexMap::kernel_carrier_index`.
pub(super) fn kernel_order_carriers(
    descriptor: &BinarySourceDescriptor,
    read: impl Fn(usize, usize, &mut [u128]) -> Result<(), AkitaError> + Sync,
) -> Result<KernelCarriers, AkitaError> {
    let tasks = KernelTasks::new(descriptor)?;
    let mut sources = Vec::new();
    sources
        .try_reserve_exact(tasks.count)
        .map_err(|_| AkitaError::InvalidProof)?;
    let spare = sources
        .spare_capacity_mut()
        .get_mut(..tasks.count)
        .ok_or(AkitaError::InvalidProof)?;
    let digest = tasks.fill(&read, 0, spare)?;
    // SAFETY: `fill` wrote every slot of the whole tasks that partition the
    // first `count` slots, or returned an error above, leaving it empty.
    unsafe { sources.set_len(tasks.count) };
    Ok(KernelCarriers {
        carriers: sources,
        digest,
    })
}

/// The kernel order split into tasks: each task owns a block of whole kernel
/// columns of one owner, reads one run of adjacent carriers per row, and is
/// the first to touch its output pages, so every slot is written exactly once,
/// no buffer is zero-filled serially, and the result does not depend on
/// scheduling.
struct KernelTasks {
    count: usize,
    carriers: usize,
    rows: usize,
    columns: usize,
    block: usize,
    block_len: usize,
    /// [`live_carriers`]: the carriers each owner supplies.
    live: usize,
    /// The bits of an owner's last live carrier above its last word, which
    /// must be zero (no bit when the last carrier is full).
    unused_high_bits: u128,
}

impl KernelTasks {
    fn new(descriptor: &BinarySourceDescriptor) -> Result<Self, AkitaError> {
        let count = kernel_carrier_count(descriptor)?;
        let index = descriptor.index_map();
        let columns = index.columns();
        let carriers = index.padded_carriers();
        let rows = checked::exact_div(carriers, columns).ok_or(AkitaError::InvalidProof)?;
        // Columns are a power of two, so the block width divides them and a
        // block of whole columns never straddles two owners.
        let block = columns.min(KERNEL_ORDER_BLOCK_COLUMNS);
        let block_len = checked::product([rows, block]).ok_or(AkitaError::InvalidProof)?;
        let live = live_carriers(descriptor)?;
        if !columns.is_power_of_two() || !count.is_multiple_of(block_len) || live > carriers {
            return Err(AkitaError::InvalidProof);
        }
        let tail_words = index.logical_len() % (128 / index.word_width());
        let unused_high_bits = match tail_words {
            0 => 0,
            words => u128::MAX << (words * index.word_width()),
        };
        Ok(Self {
            count,
            carriers,
            rows,
            columns,
            block,
            block_len,
            live,
            unused_high_bits,
        })
    }

    /// Write tasks `first_task..` into `out`, a whole number of tasks, and
    /// return the digest of their slots.
    fn fill(
        &self,
        read: &(impl Fn(usize, usize, &mut [u128]) -> Result<(), AkitaError> + Sync),
        first_task: usize,
        out: &mut [MaybeUninit<u128>],
    ) -> Result<u64, AkitaError> {
        let Self {
            carriers,
            rows,
            columns,
            block,
            block_len,
            live,
            unused_high_bits,
            ..
        } = *self;
        if !out.len().is_multiple_of(block_len) {
            return Err(AkitaError::InvalidProof);
        }
        let fill = |(task, kernel): (usize, &mut [MaybeUninit<u128>])| -> Result<u64, AkitaError> {
            let start =
                checked::product([first_task + task, block_len]).ok_or(AkitaError::InvalidProof)?;
            let owner = start / carriers;
            let first_column = start % carriers / rows;
            let mut run = [0u128; KERNEL_ORDER_BLOCK_COLUMNS];
            let run = &mut run[..block];
            let mut digest = 0u64;
            for row in 0..rows {
                let first =
                    checked::mul_add(row, columns, first_column).ok_or(AkitaError::InvalidProof)?;
                let read_len = live.saturating_sub(first).min(block);
                if read_len != 0 {
                    read(owner, first, &mut run[..read_len])?;
                    // The check reads the carrier this task writes, not
                    // another read of it.
                    if first + read_len == live && run[read_len - 1] & unused_high_bits != 0 {
                        return Err(AkitaError::InvalidInput(
                            "packed binary carrier has nonzero unused high bits".into(),
                        ));
                    }
                }
                run[read_len..].fill(0);
                for (offset, &value) in run.iter().enumerate() {
                    let slot = offset * rows + row;
                    kernel
                        .get_mut(slot)
                        .ok_or(AkitaError::InvalidProof)?
                        .write(value);
                    digest = digest.wrapping_add(carrier_digest(start + slot, value));
                }
            }
            Ok(digest)
        };
        #[cfg(feature = "parallel")]
        let digest = out
            .par_chunks_mut(block_len)
            .enumerate()
            .map(fill)
            .try_reduce(|| 0, |a, b| Ok(a.wrapping_add(b)))?;
        #[cfg(not(feature = "parallel"))]
        let digest = out
            .chunks_mut(block_len)
            .enumerate()
            .map(fill)
            .try_fold(0u64, |sum, task| task.map(|task| sum.wrapping_add(task)))?;
        Ok(digest)
    }
}

/// Rows read by one task of [`gather_logical_order`].
#[cfg(test)]
const LOGICAL_ORDER_BLOCK_ROWS: usize = 64;

/// Inverse of [`fill_kernel_order`] (the field switch now reads kernel order
/// in place; kept as the layout's test oracle): replace `logical` by one owner's
/// carriers in logical order. Each task owns a block of whole logical rows,
/// reads one contiguous run per kernel column, and is the first to touch its
/// output pages: the buffer is never zero-filled serially.
#[cfg(test)]
pub(super) fn gather_logical_order(
    index: &akita_types::binary_source::BinaryIndexMap,
    kernel: &[u128],
    logical: &mut Vec<u128>,
) -> Result<(), AkitaError> {
    let columns = index.columns();
    let carriers = index.padded_carriers();
    let rows = checked::exact_div(carriers, columns).ok_or(AkitaError::InvalidProof)?;
    if kernel.len() != carriers {
        return Err(AkitaError::InvalidProof);
    }
    logical.clear();
    logical
        .try_reserve_exact(carriers)
        .map_err(|_| AkitaError::InvalidInput("carrier allocation failed".into()))?;
    // Rows are a power of two, so the block height divides them.
    let block = rows.min(LOGICAL_ORDER_BLOCK_ROWS);
    let block_len = checked::product([block, columns]).ok_or(AkitaError::InvalidProof)?;
    let gather = |(task, out): (usize, &mut [MaybeUninit<u128>])| {
        let first_row = task * block;
        for (column, run) in kernel.chunks_exact(rows).enumerate() {
            for (offset, &value) in run[first_row..first_row + block].iter().enumerate() {
                out[offset * columns + column].write(value);
            }
        }
    };
    let spare = &mut logical.spare_capacity_mut()[..carriers];
    #[cfg(feature = "parallel")]
    spare.par_chunks_mut(block_len).enumerate().for_each(gather);
    #[cfg(not(feature = "parallel"))]
    spare.chunks_mut(block_len).enumerate().for_each(gather);
    // SAFETY: the blocks partition the first `carriers` slots, and each task
    // writes all `block * columns` slots of its block.
    unsafe { logical.set_len(carriers) };
    Ok(())
}

/// Owner-major kernel carrier count, checked against the private material
/// budget before any allocation.
pub(super) fn kernel_carrier_count(
    descriptor: &BinarySourceDescriptor,
) -> Result<usize, AkitaError> {
    let count = checked::product([
        descriptor.polynomials().len(),
        descriptor.index_map().padded_carriers(),
    ])
    .ok_or(AkitaError::InvalidProof)?;
    let bytes = checked::product([count, size_of::<u128>()]).ok_or(AkitaError::InvalidProof)?;
    if bytes > MAX_BINARY_SOURCE_MATERIAL_BYTES {
        return Err(AkitaError::InvalidInput(
            "binary source allocation exceeds its budget".into(),
        ));
    }
    Ok(count)
}

#[cfg(test)]
#[path = "binary_import_tests.rs"]
mod tests;
