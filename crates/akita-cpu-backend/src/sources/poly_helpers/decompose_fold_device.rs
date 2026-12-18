//! Extension seam: dense `Fp128` decompose-fold on external compute devices
//! (a16z/jolt#2604).

use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use jolt_field::Prime128Offset6A23801F;
use std::any::Any;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// A dense polynomial's decompose-fold request: the first `live_ring_elems`
/// rings of `coeffs`, decomposed into `num_digits` balanced base-`2^log_basis`
/// digits, folded block by block with `challenges` over each of
/// `chunk_ranges`.
pub struct DenseDecomposeFoldInput<'a> {
    pub coeffs: &'a [Prime128Offset6A23801F],
    /// A cell for a device view of `coeffs`, owned by them alone.
    pub device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub live_ring_elems: usize,
    pub ring_d: usize,
    pub positions_per_block: usize,
    pub num_digits: usize,
    pub log_basis: u32,
    pub challenges: &'a [SparseChallenge],
    pub chunk_ranges: &'a [Range<usize>],
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// Writes the centered witness of chunk `chunk_ranges[c]` into
/// `out_chunks[c]`: `positions_per_block * num_digits` rings of `ring_d`
/// coefficients, as the CPU fold computes them. `None` leaves the fold to the
/// CPU.
pub trait DecomposeFoldDevice: Debug + Send + Sync {
    /// # Safety
    ///
    /// A value the device stores in `input.device_cache` may view
    /// `input.coeffs`. The caller keeps those coefficients allocated and
    /// unchanged until that value is dropped.
    unsafe fn dense_fp128_decompose_fold(
        &self,
        input: &DenseDecomposeFoldInput<'_>,
        out_chunks: &mut [&mut [i32]],
    ) -> Option<Result<(), AkitaError>>;
}

/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// The process's dense decompose-fold device. While it is unset, every fold
/// runs on the CPU.
pub static DECOMPOSE_FOLD_DEVICE: OnceLock<Arc<dyn DecomposeFoldDevice>> = OnceLock::new();
