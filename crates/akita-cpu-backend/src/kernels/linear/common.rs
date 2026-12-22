use super::*;
use crate::validation::{is_i8_log_basis, validate_i8_input_log_basis};

#[inline]
pub(super) fn accumulate_pointwise_product_into<W: PrimeWidth, const K: usize, const D: usize>(
    acc: &mut CyclotomicCrtNtt<W, K, D>,
    lhs: &CyclotomicCrtNtt<W, K, D>,
    rhs: &CyclotomicCrtNtt<W, K, D>,
    params: &CrtNttParamSet<W, K, D>,
) {
    acc.add_assign_pointwise_mul(lhs, rhs, params);
}

#[inline]
pub(super) fn is_zero_plane<const D: usize>(plane: &[i8; D]) -> bool {
    plane.iter().all(|&d| d == 0)
}

/// Splits `columns` into runs of consecutive nonzero columns, each at most
/// `batch` wide, so one lazy pointwise dot covers each run.
#[inline]
pub(super) fn for_each_nonzero_column_run(
    columns: std::ops::Range<usize>,
    batch: usize,
    is_zero: impl Fn(usize) -> bool,
    mut run: impl FnMut(std::ops::Range<usize>),
) {
    let mut start = columns.start;
    for column in columns.clone() {
        if is_zero(column) {
            if start < column {
                run(start..column);
            }
            start = column + 1;
        } else if column + 1 - start == batch {
            run(start..column + 1);
            start = column + 1;
        }
    }
    if start < columns.end {
        run(start..columns.end);
    }
}

#[inline]
pub(super) fn is_zero_centered_row<const D: usize>(row: &[i32; D]) -> bool {
    row.iter().all(|&d| d == 0)
}

pub(super) fn quotient_from_cyclic_and_negacyclic<F: Field, const D: usize>(
    cyclic: &CyclotomicRing<F, D>,
    negacyclic: &CyclotomicRing<F, D>,
) -> CyclotomicRing<F, D> {
    let cyc = cyclic.coefficients();
    let neg = negacyclic.coefficients();
    CyclotomicRing::from_coefficients(from_fn(|k| (cyc[k] - neg[k]).half()))
}

pub(super) fn add_cyclic_product_into<F: Field, const D: usize>(
    acc: &mut CyclotomicRing<F, D>,
    lhs: &CyclotomicRing<F, D>,
    rhs: &CyclotomicRing<F, D>,
) {
    for (i, &a) in lhs.coefficients().iter().enumerate() {
        if a.is_zero() {
            continue;
        }
        for (j, &b) in rhs.coefficients().iter().enumerate() {
            if !b.is_zero() {
                acc.coefficients_mut()[(i + j) % D] += a * b;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) const TARGET_L2_CACHE_BYTES: usize = 4 * 1024 * 1024;
#[cfg(not(target_arch = "aarch64"))]
pub(super) const TARGET_L2_CACHE_BYTES: usize = 1024 * 1024;
pub(super) const CENTERED_LUT_MAX_ABS: u32 = (1 << 16) - 1;
// Row-count ceiling for the block-parallel matvec. Commitments up to `n_a == 7`
// still parallelize over blocks through the generic accumulator loop instead of
// falling back to the column-tiled path, which has too few tiles to scale at
// high nv. The paths produce identical ring output, so this is only a workload
// dispatch threshold.
pub(super) const DENSE_I8_BLOCK_PARALLEL_MAX_ROWS: usize = 7;
pub(super) const DENSE_I8_BLOCK_PARALLEL_MIN_BLOCKS: usize = 16;

#[inline]
pub(super) fn validate_i8_log_basis(log_basis: u32) -> Result<(), AkitaError> {
    validate_i8_input_log_basis(log_basis, "for i8 NTT kernels")
}

#[inline]
pub(super) fn balanced_digit_abs_bound(log_basis: u32) -> u64 {
    debug_assert!(is_i8_log_basis(log_basis));
    1u64 << (log_basis - 1)
}

#[inline]
pub(super) fn digit_rows_within_digit_bound<const D: usize>(
    rows: &[[i8; D]],
    len: usize,
    digit_bound: u64,
) -> bool {
    let bound = i16::try_from(digit_bound).unwrap_or(i16::MAX);
    // A branch-free min/max reduction vectorizes; a short-circuiting scan
    // tests one coefficient at a time.
    let (low, high) = rows[..len.min(rows.len())]
        .as_flattened()
        .iter()
        .fold((i8::MAX, i8::MIN), |(low, high), &coeff| {
            (low.min(coeff), high.max(coeff))
        });
    -bound <= i16::from(low) && i16::from(high) < bound
}

/// Largest coefficient magnitude in the first `len` rows.
#[inline]
pub(crate) fn centered_rows_abs_bound<const D: usize>(rows: &[[i32; D]], len: usize) -> u64 {
    u64::from(
        rows[..len.min(rows.len())]
            .as_flattened()
            .iter()
            .fold(0, |bound, &coeff| bound.max(coeff.unsigned_abs())),
    )
}

#[inline]
pub(super) fn validate_digit_rows_for_log_basis<const D: usize>(
    rows: &[[i8; D]],
    len: usize,
    log_basis: u32,
    context: &str,
) -> Result<(), AkitaError> {
    let bound = 1i16 << (log_basis - 1);
    if digit_rows_within_digit_bound(rows, len, bound as u64) {
        Ok(())
    } else {
        let offending = rows
            .iter()
            .take(len)
            .enumerate()
            .flat_map(|(row, coeffs)| {
                coeffs
                    .iter()
                    .enumerate()
                    .map(move |(col, &coeff)| (row, col, coeff))
            })
            .find(|&(_, _, coeff)| !(-bound..bound).contains(&i16::from(coeff)));
        Err(AkitaError::InvalidInput(format!(
            "predecomposed digit row contains a coefficient outside the balanced log_basis range {context}: log_basis={log_basis}, offending={offending:?}"
        )))
    }
}

/// Balanced-digit alphabet specification for a secret digit vector whose
/// leading `prefix_len` ring columns (message) and optional trailing columns
/// (hiding masks) may use different balanced bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SecretDigitSpanSpec {
    /// Number of leading ring columns governed by `prefix_log_basis`.
    /// Any remaining columns are governed by `suffix_log_basis`.
    pub(crate) prefix_len: usize,
    /// Balanced log-basis of the leading message columns.
    pub(crate) prefix_log_basis: u32,
    /// Balanced log-basis of the trailing hiding-mask columns.
    pub(crate) suffix_log_basis: u32,
}

impl SecretDigitSpanSpec {
    /// Uniform alphabet across every column of a secret digit vector.
    #[inline]
    pub(crate) const fn uniform(log_basis: u32) -> Self {
        Self {
            prefix_len: usize::MAX,
            prefix_log_basis: log_basis,
            suffix_log_basis: log_basis,
        }
    }

    /// Split alphabet: first `prefix_len` ring columns at `prefix_log_basis`,
    /// remaining columns at `suffix_log_basis`.
    #[inline]
    pub(crate) const fn split(
        prefix_len: usize,
        prefix_log_basis: u32,
        suffix_log_basis: u32,
    ) -> Self {
        Self {
            prefix_len,
            prefix_log_basis,
            suffix_log_basis,
        }
    }

    /// Public arithmetic basis covering both spans (`max(prefix, suffix)`).
    #[inline]
    pub(crate) const fn effective_log_basis(self) -> u32 {
        if self.prefix_log_basis >= self.suffix_log_basis {
            self.prefix_log_basis
        } else {
            self.suffix_log_basis
        }
    }
}

/// Validate secret digit rows across both spans without short-circuiting on
/// individual coefficients or reporting offending secret values or offsets.
#[inline]
pub(super) fn validate_secret_digit_rows_for_spans<const D: usize>(
    rows: &[[i8; D]],
    len: usize,
    spec: SecretDigitSpanSpec,
    context: &str,
) -> Result<(), AkitaError> {
    validate_i8_log_basis(spec.prefix_log_basis)?;
    validate_i8_log_basis(spec.suffix_log_basis)?;
    let active_len = len.min(rows.len());
    let split = spec.prefix_len.min(active_len);
    let prefix_ok = digit_rows_within_digit_bound(
        &rows[..split],
        split,
        balanced_digit_abs_bound(spec.prefix_log_basis),
    );
    let suffix_ok = digit_rows_within_digit_bound(
        &rows[split..active_len],
        active_len - split,
        balanced_digit_abs_bound(spec.suffix_log_basis),
    );
    if prefix_ok & suffix_ok {
        Ok(())
    } else {
        Err(AkitaError::InvalidInput(format!(
            "secret digit rows lie outside the configured balanced basis {context}"
        )))
    }
}

/// Drop-guard wrapping one CRT+NTT scratch slot that wipes on drop when
/// `wipe_on_drop` is set (zero wipe overhead on clear paths).
pub(super) struct WipingNtt<W: PrimeWidth, const K: usize, const D: usize> {
    value: CyclotomicCrtNtt<W, K, D>,
    wipe_on_drop: bool,
}

impl<W: PrimeWidth, const K: usize, const D: usize> WipingNtt<W, K, D> {
    #[inline]
    pub(super) fn zero(wipe_on_drop: bool) -> Self {
        Self {
            value: CyclotomicCrtNtt::zero(),
            wipe_on_drop,
        }
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> core::ops::Deref for WipingNtt<W, K, D> {
    type Target = CyclotomicCrtNtt<W, K, D>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> core::ops::DerefMut for WipingNtt<W, K, D> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> Drop for WipingNtt<W, K, D> {
    fn drop(&mut self) {
        if self.wipe_on_drop {
            self.value.wipe();
        }
    }
}

/// Drop-guard wrapping a vector of CRT+NTT scratch or accumulator slots that
/// wipes every element on drop when `wipe_on_drop` is set.
pub(super) struct WipingNttVec<W: PrimeWidth, const K: usize, const D: usize> {
    values: Vec<CyclotomicCrtNtt<W, K, D>>,
    wipe_on_drop: bool,
}

impl<W: PrimeWidth, const K: usize, const D: usize> WipingNttVec<W, K, D> {
    #[inline]
    pub(super) fn zeroed(len: usize, wipe_on_drop: bool) -> Self {
        Self {
            values: vec![CyclotomicCrtNtt::zero(); len],
            wipe_on_drop,
        }
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> core::ops::Deref for WipingNttVec<W, K, D> {
    type Target = [CyclotomicCrtNtt<W, K, D>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> core::ops::DerefMut for WipingNttVec<W, K, D> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}

impl<W: PrimeWidth, const K: usize, const D: usize> Drop for WipingNttVec<W, K, D> {
    fn drop(&mut self) {
        if self.wipe_on_drop {
            for value in &mut self.values {
                value.wipe();
            }
        }
    }
}

#[inline]
pub(super) fn aligned_i8_tile_width(
    raw_width: usize,
    inner_width: usize,
    num_digits: usize,
) -> usize {
    debug_assert!(inner_width > 0);
    debug_assert!(num_digits > 0);

    if inner_width <= num_digits {
        return inner_width;
    }

    let clamped = raw_width.min(inner_width).max(num_digits);
    ((clamped / num_digits).max(1)) * num_digits
}

#[inline]
pub(super) fn capacity_safe_i8_chunk_width(
    safe_width: usize,
    inner_width: usize,
    num_digits: usize,
) -> usize {
    debug_assert!(safe_width > 0);
    debug_assert!(inner_width > 0);
    debug_assert!(num_digits > 0);

    if safe_width < num_digits {
        safe_width.min(inner_width)
    } else {
        aligned_i8_tile_width(safe_width, inner_width, num_digits).min(safe_width)
    }
}

#[inline]
#[cfg(feature = "parallel")]
pub(super) fn add_ntt_into<W: PrimeWidth, const K: usize, const D: usize>(
    acc: &mut CyclotomicCrtNtt<W, K, D>,
    other: &CyclotomicCrtNtt<W, K, D>,
    params: &CrtNttParamSet<W, K, D>,
) {
    acc.add_assign_reduced(other, params);
}
