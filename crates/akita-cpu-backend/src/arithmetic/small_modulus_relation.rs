//! Exact integer rows of the inner relation of a small-modulus group.
//!
//! For a group whose inner commitment is `t = A' s mod q'`, the inner row of
//! the relation is, over the integers and before reduction by `X^D + 1`,
//!
//! ```text
//! sum_b c_b * t_{b,j}  -  sum_k A'_{jk} * z_k  =  q' * k_j  +  (X^D + 1) * r_j
//! ```
//!
//! with `k_j` of degree below `D`. This module computes both products
//! exactly, divides the reduced difference by `q'`, and decomposes `k_j` into
//! balanced digits. The challenge sum is schoolbook arithmetic in checked
//! machine integers. The matrix product is computed over the field by the
//! transform kernel and lifted to centered integers, which is exact because
//! every coefficient is bounded below half the field modulus; the schoolbook
//! matrix product is kept as the oracle of the tests.

use crate::kernels::linear::centered_product_rows_streamed;
use akita_algebra::CyclotomicRing;
use akita_challenges::Challenges;
use akita_error::AkitaError;
use akita_params::{FlatMatrix, IntegerQuotientRows};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};

/// Exclusive bound on every accumulated magnitude of the `i64` paths.
const I64_ACCUMULATION_BOUND: u128 = 1 << 62;

/// Balanced digits of the integer quotient of one inner row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntegerQuotientRow {
    group_index: usize,
    a_row: usize,
    digits: Vec<i8>,
}

impl IntegerQuotientRow {
    /// Digits of row `a_row` of group `group_index`, digit-major: digit plane
    /// `i` occupies `digits[i * D..(i + 1) * D]`.
    pub(crate) fn new(group_index: usize, a_row: usize, digits: Vec<i8>) -> Self {
        Self {
            group_index,
            a_row,
            digits,
        }
    }

    /// Group that owns the row.
    pub(crate) fn group_index(&self) -> usize {
        self.group_index
    }

    /// Index of the row among the group's inner rows.
    pub(crate) fn a_row(&self) -> usize {
        self.a_row
    }

    /// Digit-major balanced digits.
    pub(crate) fn digits(&self) -> &[i8] {
        &self.digits
    }
}

/// Integer rows of one small-modulus group.
pub(crate) struct SmallModulusRelationRows<F, const D: usize> {
    /// High half of each exact sparse challenge sum, embedded in the field.
    pub(crate) challenge_high: Vec<[F; D]>,
    /// For each inner row, the `D` high coefficients of the unreduced product
    /// `sum_k A'_{jk} * z_k`: its quotient by `X^D + 1`.
    pub(crate) a_quotients: Vec<Vec<i64>>,
    /// For each inner row, the digit-major balanced digits of `k_j`.
    pub(crate) quotient_digits: Vec<Vec<i8>>,
}

/// `P_j = sum_k A'_{jk} * z_k` in `Z[X]`, of degree below `2D`: one vector of
/// `2D` coefficients per matrix row.
///
/// `a_prime_centered` holds `rows * cols * D` coefficients in row-major order
/// and `z` holds `cols` rings. Columns of one row are accumulated in parallel.
///
/// No accumulation overflows: every partial sum of a coefficient is a sum of
/// at most `cols * D` terms, each of magnitude at most
/// `max|A'| * max|z|`, and the function refuses unless
/// `cols * D * max|A'| * max|z| < 2^62`.
///
/// # Errors
///
/// Returns an error when the shape disagrees with the inputs or the bound
/// above does not hold.
#[cfg(test)]
pub(crate) fn small_modulus_unreduced_rows<const D: usize>(
    a_prime_centered: &[i32],
    rows: usize,
    cols: usize,
    z: &[[i32; D]],
) -> Result<Vec<Vec<i64>>, AkitaError> {
    let expected = akita_error::checked::product([rows, cols, D]).ok_or_else(|| {
        AkitaError::Internal("small-modulus matrix coefficient count overflow".into())
    })?;
    if rows == 0 || cols == 0 || D == 0 || a_prime_centered.len() != expected || z.len() != cols {
        return Err(AkitaError::Internal(
            "small-modulus product shape disagrees with its inputs".into(),
        ));
    }
    let max_matrix = a_prime_centered
        .iter()
        .fold(0u32, |bound, value| bound.max(value.unsigned_abs()));
    let max_response = z
        .as_flattened()
        .iter()
        .fold(0u32, |bound, value| bound.max(value.unsigned_abs()));
    let bound = (cols as u128)
        .checked_mul(D as u128)
        .and_then(|terms| terms.checked_mul(u128::from(max_matrix)))
        .and_then(|bound| bound.checked_mul(u128::from(max_response)));
    if bound.is_none_or(|bound| bound >= I64_ACCUMULATION_BOUND) {
        return Err(AkitaError::InvalidSetup(
            "small-modulus product does not fit the 64-bit reference path".into(),
        ));
    }
    let row_len = cols * D;
    Ok(a_prime_centered
        .chunks_exact(row_len)
        .map(|matrix_row| {
            cfg_fold_reduce!(
                0..cols,
                || vec![0i64; 2 * D],
                |mut acc: Vec<i64>, column: usize| {
                    let entry = &matrix_row[column * D..(column + 1) * D];
                    let response = &z[column];
                    for (shift, &coefficient) in entry.iter().enumerate() {
                        if coefficient == 0 {
                            continue;
                        }
                        let coefficient = i64::from(coefficient);
                        for (destination, &value) in
                            acc[shift..shift + D].iter_mut().zip(response.iter())
                        {
                            *destination += coefficient * i64::from(value);
                        }
                    }
                    acc
                },
                |mut left: Vec<i64>, right: Vec<i64>| {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                    left
                }
            )
        })
        .collect())
}

/// Centered integer representative of a field element.
fn centered_integer<F: Field + CanonicalEncoding>(
    value: &F,
    modulus: u128,
) -> Result<i128, AkitaError> {
    let overflow = || AkitaError::Internal("field element does not fit a 127-bit integer".into());
    let canonical = value.to_u128_checked().ok_or_else(overflow)?;
    if canonical <= (modulus - 1) / 2 {
        i128::try_from(canonical).map_err(|_| overflow())
    } else {
        let magnitude = modulus.checked_sub(canonical).ok_or_else(overflow)?;
        i128::try_from(magnitude)
            .map(|magnitude| -magnitude)
            .map_err(|_| overflow())
    }
}

/// Both parts of `P_j = sum_k A'_{jk} * z_k` in `Z[X]`, split by `X^D + 1`.
pub(crate) struct SmallModulusProductRows {
    /// For each matrix row, the `D` coefficients of `P_j` reduced modulo
    /// `X^D + 1`: low half minus high half.
    pub(crate) reduced: Vec<Vec<i64>>,
    /// For each matrix row, the `D` coefficients of the quotient of `P_j` by
    /// `X^D + 1`: its high half.
    pub(crate) quotients: Vec<Vec<i64>>,
}

/// The integers `red(P_j)` and `quot(P_j)` of `P_j = sum_k A'_{jk} * z_k`,
/// computed over the field and lifted to centered representatives.
///
/// `a_prime_centered` holds `rows * cols * D` centered residues in row-major
/// order, `a_prime_field` the same integers as field elements in the same
/// order, and `z` holds `cols` rings.
///
/// Write `P_j = low_j + X^D * high_j`. Each coefficient of `low_j - high_j`
/// and of `high_j` is a signed sum of at most `cols * D` products of one
/// matrix coefficient and one response coefficient, so its magnitude is at
/// most `B = cols * D * max|A'| * max|z|`. The function refuses unless
/// `B < 2^62` and `B <= (p - 1) / 2` for the field modulus `p`. The kernel
/// returns both polynomials modulo `p`, and an integer of magnitude at most
/// `(p - 1) / 2` is the centered representative of its own residue, so the
/// lifted values are the integers themselves.
///
/// # Errors
///
/// Returns an error when the shape disagrees with the inputs, when either
/// bound above does not hold, when a lifted coefficient exceeds `B`, and the
/// errors of the transform kernel.
pub(crate) fn small_modulus_product_rows<F, const D: usize>(
    a_prime_centered: &[i32],
    a_prime_field: &FlatMatrix<F>,
    rows: usize,
    cols: usize,
    z: &[[i32; D]],
) -> Result<SmallModulusProductRows, AkitaError>
where
    F: Field + CanonicalEncoding,
{
    let expected = akita_error::checked::product([rows, cols, D]).ok_or_else(|| {
        AkitaError::Internal("small-modulus matrix coefficient count overflow".into())
    })?;
    if rows == 0
        || cols == 0
        || D == 0
        || a_prime_centered.len() != expected
        || a_prime_field.num_field_elements() != expected
        || z.len() != cols
    {
        return Err(AkitaError::Internal(
            "small-modulus product shape disagrees with its inputs".into(),
        ));
    }
    // One matrix entry is `D` residues; the entries are scanned in parallel.
    let max_matrix = cfg_fold_reduce!(
        0..rows * cols,
        || 0u32,
        |bound: u32, entry: usize| {
            a_prime_centered[entry * D..(entry + 1) * D]
                .iter()
                .fold(bound, |bound, value| bound.max(value.unsigned_abs()))
        },
        |left: u32, right: u32| left.max(right)
    );
    let max_response = z
        .as_flattened()
        .iter()
        .fold(0u32, |bound, value| bound.max(value.unsigned_abs()));
    let bound = (cols as u128)
        .checked_mul(D as u128)
        .and_then(|terms| terms.checked_mul(u128::from(max_matrix)))
        .and_then(|bound| bound.checked_mul(u128::from(max_response)))
        .filter(|bound| *bound < I64_ACCUMULATION_BOUND)
        .ok_or_else(|| {
            AkitaError::InvalidSetup("small-modulus product does not fit 64-bit integers".into())
        })?;
    let modulus: u128 = akita_params::field_modulus::<F>()?;
    if bound > modulus.saturating_sub(1) / 2 {
        return Err(AkitaError::InvalidSetup(
            "small-modulus product can wrap the field modulus".into(),
        ));
    }
    let view = a_prime_field.ring_view::<D>(rows, cols)?;
    let products = centered_product_rows_streamed::<F, D>(view.as_slice(), rows, z)?;
    if products.negacyclic.len() != rows || products.quotients.len() != rows {
        return Err(AkitaError::Internal(
            "small-modulus product kernel returned an unexpected row count".into(),
        ));
    }
    let lift = |ring: &CyclotomicRing<F, D>| -> Result<Vec<i64>, AkitaError> {
        ring.coefficients()
            .iter()
            .map(|coefficient| {
                let value = centered_integer(coefficient, modulus)?;
                if value.unsigned_abs() > bound {
                    return Err(AkitaError::Internal(
                        "small-modulus product coefficient exceeds its integer bound".into(),
                    ));
                }
                i64::try_from(value).map_err(|_| {
                    AkitaError::Internal(
                        "small-modulus product coefficient does not fit 64 bits".into(),
                    )
                })
            })
            .collect()
    };
    Ok(SmallModulusProductRows {
        reduced: products
            .negacyclic
            .iter()
            .map(&lift)
            .collect::<Result<_, _>>()?,
        quotients: products
            .quotients
            .iter()
            .map(&lift)
            .collect::<Result<_, _>>()?,
    })
}

/// `U_j = sum_b c_b * t_{b,j}` in `Z[X]`, of degree below `2D`: one vector of
/// `2D` coefficients per inner row.
///
/// `relation_rows` is block-major, `row_rank` rings per challenge, and each
/// coefficient is read as its centered integer representative. Every product
/// and sum either has a proved machine-word bound or is checked in `i128`.
///
/// # Errors
///
/// Returns an error when the row counts disagree with the challenges, when a
/// challenge position is outside the ring, or when an accumulation overflows.
pub(crate) fn sparse_challenge_unreduced_rows<F, const D: usize>(
    challenges: &Challenges,
    relation_rows: &[CyclotomicRing<F, D>],
    row_rank: usize,
) -> Result<Vec<Vec<i128>>, AkitaError>
where
    F: Field + CanonicalEncoding,
{
    let overflow =
        || AkitaError::Internal("exact inner-row accumulation overflows 127 bits".to_string());
    let expected = challenges
        .len()
        .checked_mul(row_rank)
        .ok_or_else(overflow)?;
    if row_rank == 0 || relation_rows.len() != expected {
        return Err(AkitaError::Internal(
            "exact inner-row accumulation row counts differ from the challenges".into(),
        ));
    }
    if challenges.as_slice().iter().any(|challenge| {
        challenge.positions.len() != challenge.coeffs.len()
            || challenge
                .positions
                .iter()
                .any(|&position| position as usize >= D)
    }) {
        return Err(AkitaError::InvalidInput(
            "relation sparse challenge positions exceed the ring or mismatch coefficients".into(),
        ));
    }
    let modulus: u128 = akita_params::field_modulus::<F>()?;
    if let Some(sums) = narrow_challenge_sums(challenges, relation_rows, row_rank, modulus) {
        return Ok(sums);
    }
    checked_challenge_sums(challenges, relation_rows, row_rank, modulus)
}

// The caller has validated row counts, positions and coefficient counts.
// Small-prime commitment rows fit signed 32 bits. Check this on the actual
// inputs, including imported rows, and leave larger values to the wide path.
fn narrow_challenge_sums<F: Field + CanonicalEncoding, const D: usize>(
    challenges: &Challenges,
    relation_rows: &[CyclotomicRing<F, D>],
    rank: usize,
    modulus: u128,
) -> Option<Vec<Vec<i128>>> {
    let mass: u128 = challenges
        .as_slice()
        .iter()
        .flat_map(|c| &c.coeffs)
        .map(|c| u128::from(c.unsigned_abs()))
        .sum();
    // Every term contributes at most once to a given output coefficient.
    // This bounds each partial sum, including every parallel merge.
    if mass > (i64::MAX as u128 >> 31) {
        return None;
    }
    let width = 2 * D;
    let sums = cfg_try_fold_reduce!(
        0..challenges.len(),
        || vec![0i64; rank * width],
        |mut acc: Vec<i64>, b: usize| {
            let challenge = &challenges.as_slice()[b];
            let mut lifted = [0i64; D];
            for (row, dst) in relation_rows[b * rank..(b + 1) * rank]
                .iter()
                .zip(acc.chunks_exact_mut(width))
            {
                for (out, c) in lifted.iter_mut().zip(row.coefficients()) {
                    *out = i64::from(i32::try_from(centered_integer(c, modulus).ok()?).ok()?);
                }
                for (&shift, &sign) in challenge.positions.iter().zip(&challenge.coeffs) {
                    let start = shift as usize;
                    let dest = &mut dst[start..start + D];
                    match sign {
                        1 => dest.iter_mut().zip(&lifted).for_each(|(a, x)| *a += x),
                        -1 => dest.iter_mut().zip(&lifted).for_each(|(a, x)| *a -= x),
                        _ => {
                            for (a, x) in dest.iter_mut().zip(&lifted) {
                                *a += i64::from(sign) * x;
                            }
                        }
                    }
                }
            }
            Some(acc)
        },
        |mut left: Vec<i64>, right: Vec<i64>| {
            for (a, b) in left.iter_mut().zip(right) {
                *a += b;
            }
            Some(left)
        }
    )?;
    Some(
        sums.chunks_exact(width)
            .map(|row| row.iter().copied().map(i128::from).collect())
            .collect(),
    )
}

fn checked_challenge_sums<F: Field + CanonicalEncoding, const D: usize>(
    challenges: &Challenges,
    relation_rows: &[CyclotomicRing<F, D>],
    row_rank: usize,
    modulus: u128,
) -> Result<Vec<Vec<i128>>, AkitaError> {
    let overflow =
        || AkitaError::Internal("exact inner-row accumulation overflows 127 bits".into());
    let challenge_slice = challenges.as_slice();
    let width = 2 * D;
    // Challenges are accumulated in parallel, and each task lifts the rings of
    // its own challenge to centered integers. Integer addition is associative,
    // so the result does not depend on the grouping; every product and partial
    // sum stays checked, and an overflow in any grouping is an error.
    let sums = cfg_fold_reduce!(
        0..challenge_slice.len(),
        || Ok::<Vec<i128>, AkitaError>(vec![0i128; row_rank * width]),
        |acc: Result<Vec<i128>, AkitaError>,
         challenge_index: usize|
         -> Result<Vec<i128>, AkitaError> {
            let mut acc = acc?;
            let challenge = &challenge_slice[challenge_index];
            // Ring `r` of challenge `b` is `relation_rows[b * row_rank + r]`.
            let start = challenge_index * row_rank;
            let block = &relation_rows[start..start + row_rank];
            let mut lifted = [0i128; D];
            for (accumulator, ring) in acc.chunks_exact_mut(width).zip(block) {
                for (slot, coefficient) in lifted.iter_mut().zip(ring.coefficients()) {
                    *slot = centered_integer(coefficient, modulus)?;
                }
                for (&position, &coefficient) in
                    challenge.positions.iter().zip(challenge.coeffs.iter())
                {
                    let position = position as usize;
                    let coefficient = i128::from(i64::from(coefficient));
                    for (destination, &value) in
                        accumulator[position..position + D].iter_mut().zip(&lifted)
                    {
                        let term = coefficient.checked_mul(value).ok_or_else(overflow)?;
                        *destination = destination.checked_add(term).ok_or_else(overflow)?;
                    }
                }
            }
            Ok(acc)
        },
        |left: Result<Vec<i128>, AkitaError>,
         right: Result<Vec<i128>, AkitaError>|
         -> Result<Vec<i128>, AkitaError> {
            let mut left = left?;
            for (left, right) in left.iter_mut().zip(right?) {
                *left = left.checked_add(right).ok_or_else(overflow)?;
            }
            Ok(left)
        }
    )?;
    Ok(sums.chunks_exact(width).map(<[i128]>::to_vec).collect())
}

/// Balanced digit planes of `values`; returns whether every value was
/// consumed by the planes.
fn decompose_centered_i64(
    values: &[i64],
    out: &mut [i8],
    log_basis: u32,
) -> Result<bool, AkitaError> {
    if log_basis == 0 || log_basis > 8 {
        return Err(AkitaError::InvalidSetup(
            "integer quotient digits require a basis of 1 to 8 bits".into(),
        ));
    }
    if values.is_empty() || !out.len().is_multiple_of(values.len()) {
        return Err(AkitaError::Internal(
            "integer quotient digit buffer disagrees with its row width".into(),
        ));
    }
    // With |value| <= 2^62 the first difference `carry - digit` stays inside
    // `i64`, and every later carry is smaller in magnitude than the one before.
    if values
        .iter()
        .any(|value| u128::from(value.unsigned_abs()) > I64_ACCUMULATION_BOUND)
    {
        return Err(AkitaError::Internal(
            "integer quotient coefficient exceeds the decomposition range".into(),
        ));
    }
    let half = 1i64 << (log_basis - 1);
    let basis = half << 1;
    let mask = basis - 1;
    let mut carry = values.to_vec();
    for plane in out.chunks_exact_mut(values.len()) {
        for (digit, carry) in plane.iter_mut().zip(&mut carry) {
            let low = *carry & mask;
            let balanced = if low >= half { low - basis } else { low };
            *carry = (*carry - balanced) >> log_basis;
            // `balanced` lies in [-2^7, 2^7) because `log_basis <= 8`.
            *digit = i8::try_from(balanced).map_err(|_| {
                AkitaError::Internal("balanced digit does not fit a signed byte".into())
            })?;
        }
    }
    Ok(carry.iter().all(|&carry| carry == 0))
}

/// Decompose centered integers into balanced digits of basis `2^log_basis`.
///
/// `out` holds `out.len() / values.len()` digit planes, least significant
/// first, plane `i` at `out[i * values.len()..]`. Each digit lies in
/// `[-2^(log_basis - 1), 2^(log_basis - 1))`.
///
/// # Errors
///
/// Returns an error for a basis outside `1..=8`, a buffer that is not a whole
/// number of planes, or a value the planes cannot represent; nothing is
/// truncated.
pub(crate) fn balanced_decompose_centered_i64_i8_into(
    values: &[i64],
    out: &mut [i8],
    log_basis: u32,
) -> Result<(), AkitaError> {
    if decompose_centered_i64(values, out, log_basis)? {
        Ok(())
    } else {
        Err(AkitaError::Internal(
            "integer quotient does not fit its digit depth".into(),
        ))
    }
}

/// Exact integer rows of one small-modulus group.
///
/// `a_prime_centered` is the `rows` by `cols` matrix of centered residues,
/// `a_prime_field` the same matrix as field elements,
/// `z` the aggregate fold response, `inner_rows` the block-major committed
/// inner images (`rows` rings per challenge). For every inner row `j` this
/// returns the quotient of `A' z` by `X^D + 1` and the digits, in basis
/// `2^log_basis_open` at depth `quotient.depth`, of
///
/// ```text
/// k_j = ( red(sum_b c_b t_{b,j}) - red(sum_k A'_{jk} z_k) ) / q'
/// ```
///
/// where `red` reduces modulo `X^D + 1`.
///
/// # Errors
///
/// Returns an error when the layout's numerator bound is not below `2^62`,
/// when the division by `q'` leaves a remainder on any coefficient, when a
/// quotient exceeds `quotient.admitted_abs` or its digit depth, and the
/// errors of the two product functions. A remainder is never dropped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn small_modulus_relation_rows<F, const D: usize>(
    quotient: &IntegerQuotientRows,
    a_prime_centered: &[i32],
    a_prime_field: &FlatMatrix<F>,
    rows: usize,
    cols: usize,
    z: &[[i32; D]],
    challenges: &Challenges,
    inner_rows: &[CyclotomicRing<F, D>],
    log_basis_open: u32,
) -> Result<SmallModulusRelationRows<F, D>, AkitaError>
where
    F: Field + CanonicalEncoding,
{
    if quotient.numerator_abs >= I64_ACCUMULATION_BOUND {
        return Err(AkitaError::InvalidSetup(
            "small-modulus numerator bound does not fit the 64-bit reference path".into(),
        ));
    }
    #[cfg(any(test, feature = "false-claim-test-seam"))]
    let lenient = commit_matrix_fault::lenient_quotient();
    #[cfg(not(any(test, feature = "false-claim-test-seam")))]
    let lenient = false;
    let depth = quotient.depth.get();
    let modulus = i128::from(u64::from(quotient.prime.modulus()));
    let products =
        small_modulus_product_rows::<F, D>(a_prime_centered, a_prime_field, rows, cols, z)?;
    let sums = sparse_challenge_unreduced_rows::<F, D>(challenges, inner_rows, rows)?;
    let digit_len = depth
        .checked_mul(D)
        .ok_or_else(|| AkitaError::Internal("integer quotient digit count overflow".into()))?;
    let overflow = || AkitaError::Internal("integer quotient numerator overflows".to_string());
    let mut challenge_high = Vec::with_capacity(rows);
    let mut a_quotients = Vec::with_capacity(rows);
    let mut quotient_digits = Vec::with_capacity(rows);
    let SmallModulusProductRows {
        reduced: reduced_products,
        quotients: product_quotients,
    } = products;
    for (row, ((reduced_product, product_quotient), sum)) in reduced_products
        .iter()
        .zip(product_quotients)
        .zip(&sums)
        .enumerate()
    {
        let (sum_low, sum_high) = sum.split_at(D);
        let mut values = vec![0i64; D];
        for (index, value) in values.iter_mut().enumerate() {
            // The reduced product is below 2^62 in magnitude; the challenge
            // sums and both subtractions are checked.
            let reduced_product = i128::from(reduced_product[index]);
            let numerator = sum_low[index]
                .checked_sub(sum_high[index])
                .and_then(|reduced_sum| reduced_sum.checked_sub(reduced_product))
                .ok_or_else(overflow)?;
            if numerator % modulus != 0 && !lenient {
                return Err(AkitaError::Internal(format!(
                    "inner row {row} coefficient {index} is not divisible by the commitment \
                     modulus"
                )));
            }
            let exact = numerator.div_euclid(modulus);
            if exact.unsigned_abs() > quotient.admitted_abs && !lenient {
                return Err(AkitaError::Internal(format!(
                    "integer quotient of inner row {row} coefficient {index} exceeds its \
                     admitted bound"
                )));
            }
            *value = match i64::try_from(exact) {
                Ok(exact) if exact.unsigned_abs() <= 1 << 62 => exact,
                _ if lenient => 0,
                _ => return Err(overflow()),
            };
        }
        let mut digits = vec![0i8; digit_len];
        if lenient {
            decompose_centered_i64(&values, &mut digits, log_basis_open)?;
        } else {
            balanced_decompose_centered_i64_i8_into(&values, &mut digits, log_basis_open)?;
        }
        challenge_high.push(std::array::from_fn(|i| F::from_i128(sum_high[i])));
        a_quotients.push(product_quotient);
        quotient_digits.push(digits);
    }
    Ok(SmallModulusRelationRows {
        challenge_high,
        a_quotients,
        quotient_digits,
    })
}

/// One prover fault in the digits of an integer quotient row, for tests that
/// show what a verifier or the witness store does with it.
///
/// The module is compiled for this crate's tests and under the
/// `false-claim-test-seam` feature; no other build contains it. The fault is
/// local to a thread: the witness builder writes the integer quotient rows on
/// the thread that calls the prover, so a fault set on that thread reaches
/// them and a witness built on another thread is unchanged. With no fault set
/// the builder writes the honest digits.
#[cfg(any(test, feature = "false-claim-test-seam"))]
pub(crate) mod quotient_digit_fault {
    use akita_error::AkitaError;
    use std::cell::Cell;

    /// One fault in the digits of an integer quotient row.
    ///
    /// `row` counts the integer quotient rows of one witness: the rows of the
    /// small-modulus groups in group order, and inside a group its inner rows
    /// in order. `digit` is the digit plane, least significant first, and
    /// `coefficient` the coefficient inside the plane.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum QuotientDigitFault {
        /// Raise digit `digit` by the basis and lower digit `digit + 1` by one:
        /// the recomposed quotient is unchanged and only the range is violated.
        OutOfRange {
            /// Integer quotient row of the witness.
            row: usize,
            /// Digit plane that is raised; the plane above it is lowered.
            digit: usize,
            /// Coefficient inside both planes.
            coefficient: usize,
        },
        /// Move digit `digit` by one inside the balanced range: only the row
        /// identity is violated.
        WithinRange {
            /// Integer quotient row of the witness.
            row: usize,
            /// Digit plane that is moved.
            digit: usize,
            /// Coefficient inside the plane.
            coefficient: usize,
        },
    }

    std::thread_local! {
        static FAULT: Cell<Option<QuotientDigitFault>> = const { Cell::new(None) };
        static TAKEN: Cell<Option<[i8; 2]>> = const { Cell::new(None) };
    }

    /// Set or remove the fault of this thread and forget the digit an earlier
    /// fault changed.
    pub(crate) fn set(fault: Option<QuotientDigitFault>) {
        FAULT.set(fault);
        TAKEN.set(None);
    }

    /// The honest and the written digit of the first row that took the fault
    /// of this thread.
    pub(crate) fn taken_digits() -> Option<[i8; 2]> {
        TAKEN.get()
    }

    /// Removes the fault when dropped, also when the caller unwinds.
    struct ClearOnDrop;

    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            set(None);
        }
    }

    /// Run `run` with `fault` applied to every witness this thread builds
    /// meanwhile, and remove the fault afterwards, also when `run` panics.
    ///
    /// Returns the value of `run` and, when a witness row took the fault, the
    /// honest digit and the digit written in its place, for the first row
    /// that took it; `None` when no row took it. `None` is also the answer
    /// when `run` has the proof made on another thread.
    pub fn with_false_quotient_digit<T>(
        fault: QuotientDigitFault,
        run: impl FnOnce() -> T,
    ) -> (T, Option<[i8; 2]>) {
        let _clear = ClearOnDrop;
        set(Some(fault));
        let value = run();
        let taken = taken_digits();
        (value, taken)
    }

    /// [`with_false_quotient_digit`] with the prover's own comparison of the
    /// relation sum-check's final claim passed on this thread meanwhile, so
    /// that the prover yields a proof of the false row for a verifier.
    pub fn with_false_quotient_digit_past_prover_check<T>(
        fault: QuotientDigitFault,
        run: impl FnOnce() -> T,
    ) -> (T, Option<[i8; 2]>) {
        let _passed = super::prover_final_claim_check::Passed::enter();
        with_false_quotient_digit(fault, run)
    }

    /// Apply the fault of this thread to digit-major `digits` of row
    /// `row_index`. Nothing is changed when no fault is set or the fault
    /// names another row.
    ///
    /// # Errors
    ///
    /// Returns an error when the fault names a digit outside the row, when the
    /// basis is not of 1 to 8 bits, or when the changed digit does not fit a
    /// signed byte. The digits are then unchanged.
    pub(crate) fn apply_digit_fault(
        row_index: usize,
        digits: &mut [i8],
        ring_dimension: usize,
        log_basis: u32,
    ) -> Result<(), AkitaError> {
        let Some(fault) = FAULT.get() else {
            return Ok(());
        };
        let (row, digit, coefficient, raise) = match fault {
            QuotientDigitFault::OutOfRange {
                row,
                digit,
                coefficient,
            } => (row, digit, coefficient, true),
            QuotientDigitFault::WithinRange {
                row,
                digit,
                coefficient,
            } => (row, digit, coefficient, false),
        };
        if row != row_index {
            return Ok(());
        }
        let outside = || {
            AkitaError::InvalidInput(
                "quotient digit fault names a digit outside its row or its signed byte".into(),
            )
        };
        if !(1..=8).contains(&log_basis) || coefficient >= ring_dimension {
            return Err(outside());
        }
        let basis = 1i16 << log_basis;
        let index = digit
            .checked_mul(ring_dimension)
            .and_then(|start| start.checked_add(coefficient))
            .ok_or_else(outside)?;
        let honest = digits.get(index).copied().ok_or_else(outside)?;
        let written = if raise {
            let above = index.checked_add(ring_dimension).ok_or_else(outside)?;
            let lowered = digits
                .get(above)
                .copied()
                .and_then(|value| value.checked_sub(1))
                .ok_or_else(outside)?;
            let raised = i8::try_from(i16::from(honest) + basis).map_err(|_| outside())?;
            digits[above] = lowered;
            raised
        } else if i16::from(honest) + 1 < basis / 2 {
            // Below the top of the balanced range, so one more is a digit.
            honest.checked_add(1).ok_or_else(outside)?
        } else {
            // At or above the top of the balanced range, which is not negative.
            honest.checked_sub(1).ok_or_else(outside)?
        };
        digits[index] = written;
        if TAKEN.get().is_none() {
            TAKEN.set(Some([honest, written]));
        }
        Ok(())
    }
}

/// The prover's own comparison of the relation sum-check's final claim with
/// its folded oracle, which a scope of this module passes.
///
/// A witness with a prover fault does not satisfy the relation, so that
/// comparison stops the prover before a proof exists. The fault scopes whose
/// names end in `past_prover_check` pass it on their thread, so that the
/// proof of the false claim reaches a verifier; every other scope leaves it
/// on. No verifier check reads this state.
///
/// The module is compiled for this crate's tests and under the
/// `false-claim-test-seam` feature; no other build contains it.
#[cfg(any(test, feature = "false-claim-test-seam"))]
pub(crate) mod prover_final_claim_check {
    use std::cell::Cell;

    std::thread_local! {
        static PASSED: Cell<bool> = const { Cell::new(false) };
    }

    /// Passes the comparison on this thread until dropped, also when the
    /// caller unwinds.
    pub(super) struct Passed(());

    impl Passed {
        pub(super) fn enter() -> Self {
            PASSED.set(true);
            Self(())
        }
    }

    impl Drop for Passed {
        fn drop(&mut self) {
            PASSED.set(false);
        }
    }

    /// Whether this thread passes the comparison.
    pub(crate) fn is_passed() -> bool {
        PASSED.get()
    }
}

/// A prover fault in the matrix a small-modulus group is committed under,
/// for tests that show what a verifier does with such a commitment.
///
/// The module is compiled for this crate's tests and under the
/// `false-claim-test-seam` feature; no other build contains it. The fault is
/// local to the calling thread. With no fault set the prover commits under
/// the matrix of its plan and refuses an inexact quotient.
#[cfg(any(test, feature = "false-claim-test-seam"))]
pub(crate) mod commit_matrix_fault {
    use crate::opaque::CommitInnerPlan;
    use akita_params::{InnerCommitModulus, SmallModulusMatrixKey};
    use akita_types::SmallModulusMatrix;
    use jolt_field::Field;
    use std::cell::{Cell, RefCell};
    use std::sync::Arc;

    std::thread_local! {
        static COMMIT_MODULUS: Cell<Option<InnerCommitModulus>> = const { Cell::new(None) };
        static LENIENT_QUOTIENT: Cell<bool> = const { Cell::new(false) };
        static SUBSTITUTED: Cell<bool> = const { Cell::new(false) };
        static FOREIGN_ENTRIES: RefCell<Option<(SmallModulusMatrixKey, Arc<[i32]>)>> =
            const { RefCell::new(None) };
    }

    /// Make signed-block commitments of small-modulus plans under `modulus`
    /// instead of the plan's own, and let the quotient builder continue past
    /// an inexact division. `None` restores the honest prover.
    pub(crate) fn commit_with_other_matrix(modulus: Option<InnerCommitModulus>) {
        COMMIT_MODULUS.set(modulus);
        LENIENT_QUOTIENT.set(modulus.is_some());
        SUBSTITUTED.set(false);
    }

    /// Restores the honest prover when dropped, also when the caller unwinds.
    struct ClearOnDrop;

    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            commit_with_other_matrix(None);
            FOREIGN_ENTRIES.set(None);
        }
    }

    /// Run `run` while this thread commits every small-modulus group under
    /// the matrix of `modulus` instead of the group's own, and restore the
    /// honest prover afterwards, also when `run` panics.
    ///
    /// The quotient builder of this thread continues past an inexact division
    /// meanwhile. The prover's own comparison of the final claim stays on.
    /// Returns the value of `run` and whether a commitment was made under
    /// the other matrix; `false` is also the answer when `run` has the
    /// commitment made on another thread.
    pub fn with_other_commit_matrix<T>(
        modulus: InnerCommitModulus,
        run: impl FnOnce() -> T,
    ) -> (T, bool) {
        let _clear = ClearOnDrop;
        commit_with_other_matrix(Some(modulus));
        let value = run();
        let substituted = SUBSTITUTED.get();
        (value, substituted)
    }

    /// [`with_other_commit_matrix`] with the prover's own comparison of the
    /// relation sum-check's final claim passed on this thread meanwhile, so
    /// that the prover yields a proof for a verifier.
    pub fn with_other_commit_matrix_past_prover_check<T>(
        modulus: InnerCommitModulus,
        run: impl FnOnce() -> T,
    ) -> (T, bool) {
        let _passed = super::prover_final_claim_check::Passed::enter();
        with_other_commit_matrix(modulus, run)
    }

    /// Run `run` while this thread commits the small-modulus group of the
    /// key of `matrix` under the entries of `matrix` instead of the entries
    /// its setup derives for that key, and restore the honest prover
    /// afterwards, also when `run` panics.
    ///
    /// Only the commitment reads the handed entries: the relation quotient
    /// and the relation weights of an opening made meanwhile read the matrix
    /// of the setup. The quotient builder of this thread continues past an
    /// inexact division meanwhile. The prover's own comparison of the final
    /// claim stays on. Returns the value of `run` and whether a commitment
    /// read the handed entries; `false` is also the answer when `run` has the
    /// commitment made on another thread.
    pub fn with_foreign_commit_matrix<F: Field, T>(
        matrix: &SmallModulusMatrix<F>,
        run: impl FnOnce() -> T,
    ) -> (T, bool) {
        let _clear = ClearOnDrop;
        FOREIGN_ENTRIES.set(Some((matrix.key(), Arc::from(matrix.centered()))));
        LENIENT_QUOTIENT.set(true);
        SUBSTITUTED.set(false);
        let value = run();
        let substituted = SUBSTITUTED.get();
        (value, substituted)
    }

    /// [`with_foreign_commit_matrix`] with the prover's own comparison of the
    /// relation sum-check's final claim passed on this thread meanwhile, so
    /// that the prover yields a proof for a verifier.
    pub fn with_foreign_commit_matrix_past_prover_check<F: Field, T>(
        matrix: &SmallModulusMatrix<F>,
        run: impl FnOnce() -> T,
    ) -> (T, bool) {
        let _passed = super::prover_final_claim_check::Passed::enter();
        with_foreign_commit_matrix(matrix, run)
    }

    /// The entries this thread commits the group of `key` under in place of
    /// the entries of its setup, if a scope handed any for that key.
    pub(crate) fn foreign_entries(key: &SmallModulusMatrixKey) -> Option<Arc<[i32]>> {
        let entries = FOREIGN_ENTRIES.with_borrow(|foreign| {
            foreign
                .as_ref()
                .filter(|(foreign_key, _)| foreign_key == key)
                .map(|(_, entries)| Arc::clone(entries))
        });
        if entries.is_some() {
            SUBSTITUTED.set(true);
        }
        entries
    }

    pub(crate) fn commit_plan(mut plan: CommitInnerPlan) -> CommitInnerPlan {
        if let (Some(modulus), InnerCommitModulus::SmallPrime(_)) =
            (COMMIT_MODULUS.get(), plan.inner_modulus)
        {
            plan.inner_modulus = modulus;
            SUBSTITUTED.set(true);
        }
        plan
    }

    pub(crate) fn lenient_quotient() -> bool {
        LENIENT_QUOTIENT.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recompose(digits: &[i8], width: usize, log_basis: u32) -> Vec<i64> {
        let mut values = vec![0i64; width];
        for plane in digits.chunks_exact(width).rev() {
            for (value, &digit) in values.iter_mut().zip(plane) {
                *value = (*value << log_basis) + i64::from(digit);
            }
        }
        values
    }

    #[test]
    fn i64_digits_recompose_and_refuse_overflow() {
        let values = [
            0i64,
            1,
            -1,
            2_453_682_440,
            -2_453_682_440,
            3_681_400_539,
            -4_908_534_052,
        ];
        let mut digits = vec![0i8; 11 * values.len()];
        balanced_decompose_centered_i64_i8_into(&values, &mut digits, 3).unwrap();
        assert!(digits.iter().all(|digit| (-4..4).contains(digit)));
        assert_eq!(recompose(&digits, values.len(), 3), values);

        // The positive reach of 11 balanced base-8 digits is 3,681,400,539.
        let mut short = vec![0i8; 11];
        assert!(balanced_decompose_centered_i64_i8_into(&[3_681_400_540], &mut short, 3).is_err());
        assert!(balanced_decompose_centered_i64_i8_into(&[-4_908_534_053], &mut short, 3).is_err());
        assert!(balanced_decompose_centered_i64_i8_into(&[1], &mut short, 0).is_err());
        assert!(balanced_decompose_centered_i64_i8_into(&[1], &mut short, 9).is_err());
    }

    #[test]
    fn unreduced_rows_match_direct_products() {
        const D: usize = 4;
        let (rows, cols) = (2usize, 3usize);
        let matrix: Vec<i32> = (0..rows * cols * D)
            .map(|index| (index as i32 * 37 % 23) - 11)
            .collect();
        let z: Vec<[i32; D]> = (0..cols)
            .map(|column| std::array::from_fn(|index| (column * D + index) as i32 * 5 - 17))
            .collect();
        let products = small_modulus_unreduced_rows::<D>(&matrix, rows, cols, &z).unwrap();
        assert_eq!(products.len(), rows);
        for (row, product) in products.iter().enumerate() {
            let mut expected = vec![0i64; 2 * D];
            for (column, response) in z.iter().enumerate() {
                for i in 0..D {
                    for j in 0..D {
                        expected[i + j] += i64::from(matrix[(row * cols + column) * D + i])
                            * i64::from(response[j]);
                    }
                }
            }
            assert_eq!(product, &expected);
        }
        assert!(small_modulus_unreduced_rows::<D>(&matrix, rows, cols, &z[..2]).is_err());
        let large = vec![i32::MAX; rows * cols * D];
        let wide = vec![[i32::MAX; D]; cols];
        assert!(small_modulus_unreduced_rows::<D>(&large, rows, cols, &wide).is_err());
    }

    #[test]
    fn narrow_challenge_sums_match_checked_random_and_wide_rows() {
        use akita_challenges::SparseChallenge;
        use jolt_field::{Prime64Offset59 as F, Ring};
        use rand::{rngs::StdRng, Rng, SeedableRng};

        const D: usize = 64;
        let modulus = akita_params::field_modulus::<F>().unwrap();
        let mut rng = StdRng::seed_from_u64(0x7610);
        for (count, rank) in [(1, 1), (69, 3), (117, 4)] {
            let challenges = Challenges::from_sparse(
                (0..count)
                    .map(|_| SparseChallenge {
                        positions: vec![0, rng.gen_range(1..63), 63].into(),
                        coeffs: vec![-1, rng.gen_range(-127..=127), 1].into(),
                    })
                    .collect(),
                count,
                1,
            )
            .unwrap();
            let mut rows: Vec<CyclotomicRing<F, D>> = (0..count * rank)
                .map(|_| {
                    CyclotomicRing::from_coefficients(std::array::from_fn(|_| {
                        F::from_i64(i64::from(rng.gen::<i32>()))
                    }))
                })
                .collect();
            for wide in [false, true] {
                if wide {
                    rows[0] = CyclotomicRing::from_coefficients([F::from_i64(1 << 40); D]);
                }
                let reference = checked_challenge_sums(&challenges, &rows, rank, modulus).unwrap();
                assert_eq!(
                    narrow_challenge_sums(&challenges, &rows, rank, modulus).is_some(),
                    !wide
                );
                assert_eq!(
                    sparse_challenge_unreduced_rows(&challenges, &rows, rank).unwrap(),
                    reference
                );
            }
        }
    }

    fn field_form<F: Field + CanonicalEncoding>(centered: &[i32]) -> FlatMatrix<F> {
        FlatMatrix::from_flat_data(
            centered
                .iter()
                .map(|&entry| F::from_i64(i64::from(entry)))
                .collect(),
        )
    }

    #[test]
    fn transform_product_rows_match_schoolbook_rows() {
        use jolt_field::Prime64Offset59;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        const D: usize = 64;
        const HALF: i32 = (8_404_993 - 1) / 2;
        let mut rng = StdRng::seed_from_u64(0x5eed);
        for (rows, cols, response_abs) in [
            (1usize, 1usize, 2_340i32),
            (2, 5, 2_340),
            (4, 9, 2_340),
            (3, 7, 40_000),
        ] {
            let mut matrix: Vec<i32> = (0..rows * cols * D)
                .map(|_| rng.gen_range(-HALF..=HALF))
                .collect();
            matrix[0] = HALF;
            matrix[D - 1] = -HALF;
            let mut z: Vec<[i32; D]> = (0..cols)
                .map(|_| std::array::from_fn(|_| rng.gen_range(-response_abs..=response_abs)))
                .collect();
            z[0][0] = response_abs;
            z[0][D - 1] = -response_abs;
            if cols > 2 {
                // A zero column is skipped by the kernel and must change nothing.
                z[1] = [0; D];
            }
            let field = field_form::<Prime64Offset59>(&matrix);

            let reference = small_modulus_unreduced_rows::<D>(&matrix, rows, cols, &z).unwrap();
            let fast =
                small_modulus_product_rows::<Prime64Offset59, D>(&matrix, &field, rows, cols, &z)
                    .unwrap();
            assert_eq!(fast.reduced.len(), rows);
            assert_eq!(fast.quotients.len(), rows);
            for (row, unreduced) in reference.iter().enumerate() {
                let (low, high) = unreduced.split_at(D);
                let reduced: Vec<i64> =
                    low.iter().zip(high).map(|(low, high)| low - high).collect();
                assert_eq!(
                    fast.reduced[row], reduced,
                    "rows={rows} cols={cols} row={row}"
                );
                assert_eq!(
                    fast.quotients[row], high,
                    "rows={rows} cols={cols} row={row}"
                );
            }
        }

        let matrix = vec![1i32; 2 * 3 * D];
        let field = field_form::<Prime64Offset59>(&matrix);
        let z = vec![[1i32; D]; 3];
        assert!(
            small_modulus_product_rows::<Prime64Offset59, D>(&matrix, &field, 2, 3, &z[..2])
                .is_err()
        );
        let short = field_form::<Prime64Offset59>(&matrix[..matrix.len() - 1]);
        assert!(
            small_modulus_product_rows::<Prime64Offset59, D>(&matrix, &short, 2, 3, &z).is_err()
        );
        let large = vec![i32::MAX; 2 * 3 * D];
        let large_field = field_form::<Prime64Offset59>(&large);
        let wide = vec![[i32::MAX; D]; 3];
        assert!(small_modulus_product_rows::<Prime64Offset59, D>(
            &large,
            &large_field,
            2,
            3,
            &wide
        )
        .is_err());
    }

    /// Clears the commitment hooks when dropped, so that a failed assertion
    /// leaves no hook set on a test thread that is used again.
    struct ClearHooks;

    impl Drop for ClearHooks {
        fn drop(&mut self) {
            commit_matrix_fault::commit_with_other_matrix(None);
        }
    }

    /// Removes the digit fault when dropped, so that a failed assertion
    /// leaves no fault set for the tests that run after it.
    struct ClearDigitFault;

    impl Drop for ClearDigitFault {
        fn drop(&mut self) {
            quotient_digit_fault::set(None);
        }
    }

    /// Checks the hook itself: the fault is stored, applied to the named row
    /// only, and removed. No commitment, witness or proof is built, so this
    /// says nothing about what a prover or a verifier does with the fault.
    #[test]
    fn hook_plumbing_only_not_a_proof_level_test_digit_fault_is_set_applied_and_cleared() {
        use super::quotient_digit_fault::{
            apply_digit_fault, set, taken_digits, QuotientDigitFault,
        };

        const D: usize = 4;
        const LOG_BASIS: u32 = 3;
        let _clear = ClearDigitFault;
        // Two digit planes of four coefficients, every digit in [-4, 4).
        let honest: Vec<i8> = vec![1, -2, 3, 0, 0, 1, -1, 2];

        let mut digits = honest.clone();
        apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("no fault is set");
        assert_eq!(digits, honest);
        assert_eq!(taken_digits(), None);

        set(Some(QuotientDigitFault::OutOfRange {
            row: 1,
            digit: 0,
            coefficient: 2,
        }));
        apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("the fault names another row");
        assert_eq!(digits, honest);
        assert_eq!(taken_digits(), None);
        apply_digit_fault(1, &mut digits, D, LOG_BASIS).expect("the raised digit fits a byte");
        assert_eq!(digits, [1, -2, 11, 0, 0, 1, -2, 2]);
        assert_eq!(taken_digits(), Some([3, 11]));
        assert!(!(-4..4).contains(&digits[2]));
        assert_eq!(
            recompose(&digits, D, LOG_BASIS),
            recompose(&honest, D, LOG_BASIS)
        );

        // A digit below the top of the range moves up by one.
        let mut digits = honest.clone();
        set(Some(QuotientDigitFault::WithinRange {
            row: 0,
            digit: 1,
            coefficient: 3,
        }));
        apply_digit_fault(1, &mut digits, D, LOG_BASIS).expect("the fault names another row");
        assert_eq!(digits, honest);
        apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("the moved digit is in the row");
        assert_eq!(digits, [1, -2, 3, 0, 0, 1, -1, 3]);
        assert_eq!(taken_digits(), Some([2, 3]));
        assert_ne!(
            recompose(&digits, D, LOG_BASIS),
            recompose(&honest, D, LOG_BASIS)
        );

        // A digit at the top of the range moves down by one.
        let mut digits = honest.clone();
        set(Some(QuotientDigitFault::WithinRange {
            row: 0,
            digit: 0,
            coefficient: 2,
        }));
        apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("the moved digit is in the row");
        assert_eq!(digits, [1, -2, 2, 0, 0, 1, -1, 2]);
        assert!(digits.iter().all(|digit| (-4..4).contains(digit)));

        // A fault that names a digit outside the row changes nothing.
        let mut digits = honest.clone();
        set(Some(QuotientDigitFault::OutOfRange {
            row: 0,
            digit: 1,
            coefficient: 0,
        }));
        assert!(matches!(
            apply_digit_fault(0, &mut digits, D, LOG_BASIS),
            Err(AkitaError::InvalidInput(_))
        ));
        assert_eq!(digits, honest);
        assert_eq!(taken_digits(), None);

        let mut digits = honest.clone();
        set(None);
        apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("no fault is set");
        apply_digit_fault(1, &mut digits, D, LOG_BASIS).expect("no fault is set");
        assert_eq!(digits, honest);
    }

    /// Checks the scoped entry itself, without a witness or a proof: the
    /// fault is set while the closure runs, the changed digit is returned,
    /// and nothing stays set afterwards, also when the closure panics.
    #[test]
    fn hook_plumbing_only_not_a_proof_level_test_scoped_digit_fault_is_returned_and_removed() {
        use super::quotient_digit_fault::{
            apply_digit_fault, with_false_quotient_digit, QuotientDigitFault,
        };

        const D: usize = 4;
        const LOG_BASIS: u32 = 3;
        let honest: Vec<i8> = vec![1, -2, 3, 0, 0, 1, -1, 2];
        let fault = QuotientDigitFault::WithinRange {
            row: 0,
            digit: 1,
            coefficient: 3,
        };

        let (digits, taken) = with_false_quotient_digit(fault, || {
            let mut digits = honest.clone();
            apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("the moved digit is in the row");
            digits
        });
        assert_eq!(digits, [1, -2, 3, 0, 0, 1, -1, 3]);
        assert_eq!(taken, Some([2, 3]));

        // A row the fault does not name takes nothing.
        let (digits, taken) = with_false_quotient_digit(fault, || {
            let mut digits = honest.clone();
            apply_digit_fault(1, &mut digits, D, LOG_BASIS).expect("the fault names another row");
            digits
        });
        assert_eq!(digits, honest);
        assert_eq!(taken, None);

        let unwound = std::panic::catch_unwind(|| {
            with_false_quotient_digit::<()>(fault, || panic!("the closure fails"))
        });
        assert!(unwound.is_err());

        let mut digits = honest.clone();
        apply_digit_fault(0, &mut digits, D, LOG_BASIS).expect("no fault is set");
        assert_eq!(digits, honest);
    }

    /// Checks the hook itself: the other modulus replaces the modulus of a
    /// small-modulus plan only, the quotient builder is told to continue, and
    /// both are restored. No commitment or proof is built, so this says
    /// nothing about what a prover or a verifier does with the other matrix.
    #[test]
    fn hook_plumbing_only_not_a_proof_level_test_commit_modulus_is_swapped_and_restored() {
        use crate::opaque::CommitInnerPlan;
        use akita_params::{InnerCommitModulus, SmallCommitPrime};

        let _clear = ClearHooks;
        let prime = SmallCommitPrime::try_new(12_289).expect("prime");
        let other = SmallCommitPrime::try_new(7_681).expect("second prime");
        let small = CommitInnerPlan {
            ring_dimension: 64,
            num_live_blocks: 1,
            n_a: 1,
            num_positions_per_block: 1,
            num_digits_inner: 1,
            log_basis_inner: 3,
            inner_modulus: InnerCommitModulus::SmallPrime(prime),
        };
        let field = CommitInnerPlan {
            inner_modulus: InnerCommitModulus::Field,
            ..small
        };

        assert!(!commit_matrix_fault::lenient_quotient());
        assert_eq!(commit_matrix_fault::commit_plan(small), small);
        assert_eq!(commit_matrix_fault::commit_plan(field), field);

        commit_matrix_fault::commit_with_other_matrix(Some(InnerCommitModulus::Field));
        assert!(commit_matrix_fault::lenient_quotient());
        assert_eq!(commit_matrix_fault::commit_plan(small), field);
        assert_eq!(commit_matrix_fault::commit_plan(field), field);

        commit_matrix_fault::commit_with_other_matrix(Some(InnerCommitModulus::SmallPrime(other)));
        assert!(commit_matrix_fault::lenient_quotient());
        assert_eq!(
            commit_matrix_fault::commit_plan(small).inner_modulus,
            InnerCommitModulus::SmallPrime(other)
        );
        assert_eq!(commit_matrix_fault::commit_plan(field), field);

        commit_matrix_fault::commit_with_other_matrix(None);
        assert!(!commit_matrix_fault::lenient_quotient());
        assert_eq!(commit_matrix_fault::commit_plan(small), small);
    }
}
