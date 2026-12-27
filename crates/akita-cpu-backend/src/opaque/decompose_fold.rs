//! CPU fold output retained for standalone kernels and backend implementations.

use std::borrow::Borrow;
use std::ops::Range;

use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_params::sis::{fold_witness_beta_inf, FoldChallengeNorms, FoldWitnessNorms};
use akita_params::PROVER_CAPACITY;
use jolt_field::solinas::parallel::*;

/// Prover-side output of the decompose + challenge-fold step.
///
/// This is a CPU kernel value, not a protocol-facing witness. Protocol code
/// transports the corresponding opaque accepted-fold handle instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecomposeFoldWitness {
    centered_coeffs_flat: Vec<i32>,
    centered_min: i32,
    centered_max: i32,
    ring_dim: usize,
}

impl DecomposeFoldWitness {
    pub fn from_centered_rows<const D: usize>(centered_coeffs: Vec<[i32; D]>) -> Self {
        let (centered_min, centered_max) = centered_coefficient_bounds(&centered_coeffs);
        Self {
            centered_coeffs_flat: centered_coeffs.into_flattened(),
            centered_min,
            centered_max,
            ring_dim: D,
        }
    }

    pub fn from_centered_flat<const D: usize>(
        centered_coeffs_flat: Vec<i32>,
    ) -> Result<Self, AkitaError> {
        if D == 0 {
            return Err(AkitaError::InvalidInput(
                "decompose fold witness ring dimension must be non-zero".into(),
            ));
        }
        let (centered_rows, remainder) = centered_coeffs_flat.as_chunks::<D>();
        if remainder.is_empty() {
            let (centered_min, centered_max) = centered_coefficient_bounds(centered_rows);
            return Ok(Self {
                centered_coeffs_flat,
                centered_min,
                centered_max,
                ring_dim: D,
            });
        }
        Err(AkitaError::InvalidSize {
            expected: D,
            actual: centered_coeffs_flat.len(),
        })
    }

    pub fn into_centered_coeffs_flat(self) -> Vec<i32> {
        self.centered_coeffs_flat
    }

    /// Number of folded witness rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.centered_coeffs_flat
            .len()
            .checked_div(self.ring_dim)
            .unwrap_or(0)
    }

    /// Check that the stored runtime ring dimension matches `D`.
    ///
    /// # Errors
    ///
    /// Returns an error when the ring dimensions or row counts disagree.
    pub fn ensure_ring_dim<const D: usize>(&self) -> Result<(), AkitaError> {
        if self.ring_dim != D {
            return Err(AkitaError::InvalidInput(format!(
                "decompose fold witness ring_d={} does not match requested D={D}",
                self.ring_dim
            )));
        }
        if D == 0 || !self.centered_coeffs_flat.len().is_multiple_of(D) {
            return Err(AkitaError::InvalidSize {
                expected: D,
                actual: self.centered_coeffs_flat.len(),
            });
        }
        Ok(())
    }

    pub fn centered_coeffs_flat(&self) -> &[i32] {
        &self.centered_coeffs_flat
    }

    #[cfg(test)]
    pub(crate) fn centered_coeffs_trusted<const D: usize>(&self) -> &[[i32; D]] {
        debug_assert_eq!(self.ring_dim, D);
        let (chunks, remainder) = self.centered_coeffs_flat.as_chunks::<D>();
        debug_assert!(remainder.is_empty());
        chunks
    }

    #[cfg(test)]
    pub(crate) fn centered_coeffs_owned<const D: usize>(&self) -> Vec<[i32; D]> {
        self.centered_coeffs_trusted::<D>().to_vec()
    }

    /// Infinity norm derived from the centered coefficient buffer.
    #[must_use]
    pub fn centered_inf_norm(&self) -> u32 {
        self.centered_min
            .unsigned_abs()
            .max(self.centered_max.unsigned_abs())
    }

    /// Signed extrema derived from the centered coefficient buffer.
    #[must_use]
    pub fn centered_signed_extrema(&self) -> (i32, i32) {
        (self.centered_min, self.centered_max)
    }
}

fn centered_coefficient_bounds<const D: usize>(rows: &[[i32; D]]) -> (i32, i32) {
    if rows.is_empty() || D == 0 {
        return (0, 0);
    }
    cfg_fold_reduce!(
        rows,
        || (i32::MAX, i32::MIN),
        |(mut min, mut max), row| {
            for &coefficient in row {
                min = min.min(coefficient);
                max = max.max(coefficient);
            }
            (min, max)
        },
        |(left_min, left_max), (right_min, right_max)| {
            (left_min.min(right_min), left_max.max(right_max))
        }
    )
}

/// A fold response before admission, in the narrowest cells that hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FoldResponse {
    Narrow(DecomposeFoldWitness),
    /// An exact response with a coefficient outside `i32`.
    Wide(WideFoldResponse),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WideFoldResponse {
    centered_coeffs_flat: Vec<i64>,
    centered_min: i64,
    centered_max: i64,
    ring_dim: usize,
}

impl FoldResponse {
    pub(crate) fn from_centered_rows<const D: usize>(rows: Vec<[i32; D]>) -> Self {
        Self::Narrow(DecomposeFoldWitness::from_centered_rows(rows))
    }

    /// Store exact coefficients in `i32` cells when every one fits.
    fn from_wide_flat<const D: usize>(centered_coeffs_flat: Vec<i64>) -> Result<Self, AkitaError> {
        if D == 0 || !centered_coeffs_flat.len().is_multiple_of(D) {
            return Err(AkitaError::InvalidSize {
                expected: D,
                actual: centered_coeffs_flat.len(),
            });
        }
        let (centered_min, centered_max) = if centered_coeffs_flat.is_empty() {
            (0, 0)
        } else {
            cfg_fold_reduce!(
                centered_coeffs_flat.as_slice(),
                || (i64::MAX, i64::MIN),
                |(min, max), &coefficient| (min.min(coefficient), max.max(coefficient)),
                |(left_min, left_max), (right_min, right_max)| {
                    (left_min.min(right_min), left_max.max(right_max))
                }
            )
        };
        if i32::try_from(centered_min).is_ok() && i32::try_from(centered_max).is_ok() {
            let narrow = centered_coeffs_flat
                .into_iter()
                .map(|coefficient| coefficient as i32)
                .collect();
            return DecomposeFoldWitness::from_centered_flat::<D>(narrow).map(Self::Narrow);
        }
        Ok(Self::Wide(WideFoldResponse {
            centered_coeffs_flat,
            centered_min,
            centered_max,
            ring_dim: D,
        }))
    }

    fn ensure_ring_dim<const D: usize>(&self) -> Result<(), AkitaError> {
        match self {
            Self::Narrow(witness) => witness.ensure_ring_dim::<D>(),
            Self::Wide(wide) if wide.ring_dim == D => Ok(()),
            Self::Wide(wide) => Err(AkitaError::InvalidInput(format!(
                "decompose fold witness ring_d={} does not match requested D={D}",
                wide.ring_dim
            ))),
        }
    }

    fn coefficient_count(&self) -> usize {
        match self {
            Self::Narrow(witness) => witness.centered_coeffs_flat().len(),
            Self::Wide(wide) => wide.centered_coeffs_flat.len(),
        }
    }

    #[cfg(test)]
    pub(crate) fn centered_coeffs_i64(&self) -> Vec<i64> {
        match self {
            Self::Narrow(witness) => witness
                .centered_coeffs_flat()
                .iter()
                .copied()
                .map(i64::from)
                .collect(),
            Self::Wide(wide) => wide.centered_coeffs_flat.clone(),
        }
    }

    /// Exact signed extrema of the coefficients.
    pub(crate) fn signed_extrema(&self) -> (i64, i64) {
        match self {
            Self::Narrow(witness) => {
                let (min, max) = witness.centered_signed_extrema();
                (i64::from(min), i64::from(max))
            }
            Self::Wide(wide) => (wide.centered_min, wide.centered_max),
        }
    }

    /// The response in the `i32` carrier of an accepted fold.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] for a wide response.
    pub(crate) fn into_narrow(self) -> Result<DecomposeFoldWitness, AkitaError> {
        match self {
            Self::Narrow(witness) => Ok(witness),
            Self::Wide(_) => Err(AkitaError::UnsupportedSchedule(
                "a fold response exceeds the i32 response carrier".into(),
            )),
        }
    }

    /// Coefficient-wise sum of equally shaped responses, exact in any width.
    ///
    /// The sum stays in `i32` cells while every partial sum fits and moves
    /// to `i64` cells at the first that does not.
    pub(crate) fn sum<const D: usize>(
        responses: impl IntoIterator<Item = Result<Self, AkitaError>>,
    ) -> Result<Self, AkitaError> {
        let mut responses = responses.into_iter();
        let first = responses.next().ok_or_else(empty_sum)??;
        Self::sum_onto::<D, _>(first, responses)
    }

    /// [`Self::sum`] of borrowed responses.
    pub(crate) fn sum_borrowed<'a, const D: usize>(
        responses: impl IntoIterator<Item = &'a Self>,
    ) -> Result<Self, AkitaError> {
        let mut responses = responses.into_iter();
        let first = responses.next().ok_or_else(empty_sum)?.clone();
        Self::sum_onto::<D, _>(first, responses.map(Ok))
    }

    /// Add `rest` onto `first`, reusing its cells.
    fn sum_onto<const D: usize, R: Borrow<Self>>(
        first: Self,
        rest: impl Iterator<Item = Result<R, AkitaError>>,
    ) -> Result<Self, AkitaError> {
        first.ensure_ring_dim::<D>()?;
        let mut rest = rest.peekable();
        if rest.peek().is_none() {
            return Ok(first);
        }
        let mut sum = match first {
            Self::Narrow(witness) => FoldResponseSum::Narrow(witness.into_centered_coeffs_flat()),
            Self::Wide(wide) => FoldResponseSum::Wide(wide.centered_coeffs_flat),
        };
        for response in rest {
            sum.add::<D>(response?.borrow())?;
        }
        sum.finish::<D>()
    }
}

fn empty_sum() -> AkitaError {
    AkitaError::InvalidInput("batched decompose_fold requires at least one witness".into())
}

/// Running [`FoldResponse::sum`] of at least two responses.
enum FoldResponseSum {
    Narrow(Vec<i32>),
    Wide(Vec<i64>),
}

impl FoldResponseSum {
    fn add<const D: usize>(&mut self, response: &FoldResponse) -> Result<(), AkitaError> {
        response.ensure_ring_dim::<D>()?;
        let len = match self {
            Self::Narrow(sum) => sum.len(),
            Self::Wide(sum) => sum.len(),
        };
        if response.coefficient_count() != len {
            return Err(AkitaError::InvalidInput(
                "decompose_fold witness length mismatch".into(),
            ));
        }
        match (&mut *self, response) {
            (Self::Narrow(sum), FoldResponse::Narrow(witness)) => {
                let addend = witness.centered_coeffs_flat();
                let Some(overflow) =
                    sum.iter_mut()
                        .zip(addend)
                        .position(|(dst, &src)| match dst.checked_add(src) {
                            Some(value) => {
                                *dst = value;
                                false
                            }
                            None => true,
                        })
                else {
                    return Ok(());
                };
                let mut wide: Vec<i64> = sum.iter().copied().map(i64::from).collect();
                for (dst, &src) in wide[overflow..].iter_mut().zip(&addend[overflow..]) {
                    *dst += i64::from(src);
                }
                *self = Self::Wide(wide);
                Ok(())
            }
            (Self::Narrow(sum), FoldResponse::Wide(wide)) => {
                let mut promoted: Vec<i64> = sum.iter().copied().map(i64::from).collect();
                add_wide(&mut promoted, wide.centered_coeffs_flat.iter().copied())?;
                *self = Self::Wide(promoted);
                Ok(())
            }
            (Self::Wide(sum), FoldResponse::Narrow(witness)) => add_wide(
                sum,
                witness
                    .centered_coeffs_flat()
                    .iter()
                    .copied()
                    .map(i64::from),
            ),
            (Self::Wide(sum), FoldResponse::Wide(wide)) => {
                add_wide(sum, wide.centered_coeffs_flat.iter().copied())
            }
        }
    }

    fn finish<const D: usize>(self) -> Result<FoldResponse, AkitaError> {
        match self {
            Self::Narrow(sum) => {
                DecomposeFoldWitness::from_centered_flat::<D>(sum).map(FoldResponse::Narrow)
            }
            Self::Wide(sum) => FoldResponse::from_wide_flat::<D>(sum),
        }
    }
}

fn add_wide(sum: &mut [i64], addend: impl Iterator<Item = i64>) -> Result<(), AkitaError> {
    for (dst, src) in sum.iter_mut().zip(addend) {
        *dst = dst.checked_add(src).ok_or_else(|| {
            AkitaError::InvalidInput("decompose_fold centered coefficient overflow".into())
        })?;
    }
    Ok(())
}

/// Block ranges over which a fold kernel's `i32` accumulators are exact.
///
/// The certificate bounds every value an `i32` cell holds, not only its final
/// sum, through a contract each `i32` fold path keeps: a cell receives each
/// product `c_j * s_k` of a challenge coefficient and a source coefficient
/// once, widened before the add (or as `|c_j|` adds of `±s_k`), or receives
/// once a narrower sum of distinct such products that is exact under its own
/// guard. No path adds to a cell a bias or a precomputed table entry that
/// sums several products. A cell folding `claims` sources, whose coefficients are
/// at most `source_coeff_abs` in absolute value, over a block range then
/// holds a signed sum of distinct products of that range, at most the sum of
/// their magnitudes, which `sis::fold_witness_beta_inf` bounds at the range's
/// block count, `claims`, the largest norms among the range's challenges and
/// the source's norms. The paths that keep it: `sparse_mul_acc_scalar` and
/// `sparse_mul_acc_i16_scalar` (`sources/poly_helpers/mod.rs`),
/// `kernels/decompose_fold_avx.rs`, `kernels/decompose_fold_neon.rs`,
/// `sources/poly_helpers/rotated_accum.rs`, the narrow `i16` tiles that
/// `flush_narrow_accumulator` adds into `i32` under `prepare_challenge`'s
/// guard (`decompose_fold_partitioned.rs`), and the one-hot `add_rotated`
/// (`sources/onehot/decompose_fold/rotations.rs`). So does
/// `sources/poly_helpers/wide_shifted_accum.rs`, which adds to a cell, once
/// per ring, a register sum of the ring's products with the `±1`/`±2` terms.
/// On AArch64, as on every target but x86-64, when a digit can be
/// `i16::MIN`, its `i16` plane stores each negated copy as `!x = -x - 1`, and
/// it adds a non-negative per-coefficient bias `corr[k] <= ‖c‖₁` to that
/// register sum before the accumulator update, which makes the sum exact
/// again. Every value the register sum takes, before and after the bias, is
/// at most `digit_abs_bound · ‖c‖₁` in magnitude, which
/// `WideShiftedChallenge::new` checks against `i32::MAX`. A kernel that
/// breaks the contract voids the certificate without failing any check. The
/// AVX2 and NEON kernels add with wrapping lane instructions in every build,
/// and the scalar paths wrap in release builds, so nothing else catches an
/// overflow.
///
/// A range whose bound is within the declared response carrier
/// ([`PROVER_CAPACITY`]'s `response_abs`, `i32::MAX`) runs whole in `i32`;
/// any other is cut into the fewest near-equal parts each within it, which
/// the kernel folds unchanged and [`Self::combine`] sums exactly.
/// `ProofAdmission::prepare_executor` admits a schedule only when one block
/// of each fold fits the carrier.
pub(crate) struct FoldAccumulatorRanges {
    parts: Vec<Range<usize>>,
    /// Number of consecutive entries of `parts` covering each requested range.
    parts_per_range: Vec<usize>,
}

impl FoldAccumulatorRanges {
    /// Certify `ranges`, or return `None` when each already fits whole.
    ///
    /// `challenge_norms` returns the norms of the challenges folding a block
    /// range, over every source.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::UnsupportedSchedule`] when a single block's bound
    /// exceeds the capacity, which
    /// `FoldSchedule::validate_fold_response_capacity` rules out for an
    /// admitted schedule and honest challenges, and the errors of
    /// `challenge_norms`.
    pub(crate) fn certify<const D: usize>(
        ranges: &[Range<usize>],
        claims: usize,
        source_coeff_abs: u64,
        challenge_norms: impl Fn(&Range<usize>) -> Result<FoldChallengeNorms, AkitaError>,
    ) -> Result<Option<Self>, AkitaError> {
        let source = u128::from(source_coeff_abs);
        let witness = FoldWitnessNorms::new(source, source.saturating_mul(D as u128));
        let bound = |blocks: usize, challenge: FoldChallengeNorms| {
            if blocks == 0 || claims == 0 || source == 0 || challenge.l1_norm == 0 {
                return Ok(0);
            }
            fold_witness_beta_inf(blocks, claims, challenge, witness)
        };
        // `Some` holds the challenge norms of a range whose whole bound
        // exceeds the capacity.
        let mut over_capacity = Vec::with_capacity(ranges.len());
        for range in ranges {
            let challenge = challenge_norms(range)?;
            over_capacity.push(
                (bound(range.len(), challenge)? > PROVER_CAPACITY.response_abs)
                    .then_some(challenge),
            );
        }
        if over_capacity.iter().all(Option::is_none) {
            return Ok(None);
        }
        let mut parts = Vec::new();
        let mut parts_per_range = Vec::with_capacity(ranges.len());
        for (range, norms) in ranges.iter().zip(over_capacity) {
            let Some(challenge) = norms else {
                parts.push(range.clone());
                parts_per_range.push(1);
                continue;
            };
            // `bound` is monotone in the block count and exceeds the capacity
            // at `range.len()`.
            let (mut fitting, mut over) = (0usize, range.len());
            while over - fitting > 1 {
                let mid = fitting + (over - fitting) / 2;
                if bound(mid, challenge)? <= PROVER_CAPACITY.response_abs {
                    fitting = mid;
                } else {
                    over = mid;
                }
            }
            if fitting == 0 {
                return Err(AkitaError::UnsupportedSchedule(
                    "one block's worst-case fold contribution exceeds the i32 accumulator".into(),
                ));
            }
            let count = range.len().div_ceil(fitting);
            let part_len = range.len().div_ceil(count);
            parts.extend((0..count).map(|part| {
                range.start + part * part_len..range.end.min(range.start + (part + 1) * part_len)
            }));
            parts_per_range.push(count);
        }
        Ok(Some(Self {
            parts,
            parts_per_range,
        }))
    }

    pub(crate) fn parts(&self) -> &[Range<usize>] {
        &self.parts
    }

    /// Sum the folds of [`Self::parts`] back into one response per requested
    /// range.
    pub(crate) fn combine<const D: usize>(
        &self,
        part_rows: Vec<Vec<[i32; D]>>,
    ) -> Result<Vec<FoldResponse>, AkitaError> {
        if part_rows.len() != self.parts.len() {
            return Err(AkitaError::InvalidSize {
                expected: self.parts.len(),
                actual: part_rows.len(),
            });
        }
        let mut part_rows = part_rows.into_iter();
        self.parts_per_range
            .iter()
            .map(|&count| {
                FoldResponse::sum::<D>(
                    part_rows
                        .by_ref()
                        .take(count)
                        .map(|rows| Ok(FoldResponse::from_centered_rows(rows))),
                )
            })
            .collect()
    }
}

/// Largest `||c||_inf` and largest `||c||_1` among `challenges`.
pub(crate) fn sparse_challenge_norms<'a>(
    challenges: impl IntoIterator<Item = &'a SparseChallenge>,
) -> FoldChallengeNorms {
    challenges.into_iter().fold(
        FoldChallengeNorms {
            infinity_norm: 0,
            l1_norm: 0,
        },
        |norms, challenge| {
            let (infinity_norm, l1_norm) =
                challenge
                    .coeffs
                    .iter()
                    .fold((0u128, 0u128), |(infinity_norm, l1_norm), &coeff| {
                        let magnitude = u128::from(coeff.unsigned_abs());
                        (infinity_norm.max(magnitude), l1_norm + magnitude)
                    });
            FoldChallengeNorms {
                infinity_norm: norms.infinity_norm.max(infinity_norm),
                l1_norm: norms.l1_norm.max(l1_norm),
            }
        },
    )
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test assertions")]
mod tests {
    use super::*;
    use crate::sources::block_digits::{CachedDigits, DigitShape};
    use crate::sources::poly_helpers::{element_partitioned_decompose_fold, SignedDigitBasis};

    const D: usize = 64;

    /// Every position, coefficient 127: one block of `-128` digits adds
    /// `-64 * 127 * 128` to the top coefficient of the response.
    fn heavy_challenge() -> SparseChallenge {
        SparseChallenge {
            positions: (0..D as u32).collect::<Vec<_>>().into(),
            coeffs: vec![127i8; D].into(),
        }
    }

    /// `sum_b c_b * s_b` in `Z[X]/(X^D + 1)`, in `i128`.
    fn exact_fold(planes: &[[i8; D]], challenges: &[SparseChallenge]) -> Vec<i128> {
        let mut response = vec![0i128; D];
        for (plane, challenge) in planes.iter().zip(challenges) {
            for (&position, &coeff) in challenge.positions.iter().zip(challenge.coeffs.iter()) {
                for (index, &digit) in plane.iter().enumerate() {
                    let product = i128::from(coeff) * i128::from(digit);
                    let shifted = index + position as usize;
                    if shifted < D {
                        response[shifted] += product;
                    } else {
                        response[shifted - D] -= product;
                    }
                }
            }
        }
        response
    }

    fn fold(planes: &[[i8; D]], challenges: &[SparseChallenge]) -> FoldResponse {
        let source = CachedDigits::new(planes, 1, SignedDigitBasis::new(8).unwrap()).unwrap();
        element_partitioned_decompose_fold::<_, D>(
            &source,
            challenges,
            std::slice::from_ref(&(0..challenges.len())),
            1,
            DigitShape {
                num_digits: 1,
                log_basis: 8,
            },
        )
        .unwrap()
        .pop()
        .unwrap()
    }

    fn coefficients(response: &FoldResponse) -> Vec<i128> {
        response
            .centered_coeffs_i64()
            .into_iter()
            .map(i128::from)
            .collect()
    }

    #[test]
    fn fold_past_i32_matches_exact_integers() {
        // 2100 * 64 * 127 * 128 exceeds 2^31.
        let blocks = 2100;
        let challenges = vec![heavy_challenge(); 2 * blocks];

        let negative = vec![[-128i8; D]; blocks];
        let response = fold(&negative, &challenges[..blocks]);
        let expected = exact_fold(&negative, &challenges[..blocks]);
        assert!(expected[D - 1] < i128::from(i32::MIN));
        assert!(matches!(response, FoldResponse::Wide(_)));
        assert_eq!(coefficients(&response), expected);

        // The running sum over blocks leaves i32 and the total returns to it.
        let mut cancelling = negative;
        cancelling.extend(vec![[127i8; D]; blocks]);
        let response = fold(&cancelling, &challenges);
        let expected = exact_fold(&cancelling, &challenges);
        assert!(matches!(response, FoldResponse::Narrow(_)));
        assert_eq!(coefficients(&response), expected);
    }

    #[test]
    fn widest_shipped_fold_runs_whole() {
        // 32768 * 2048 * 31 = 2_080_374_784 <= i32::MAX.
        let challenge = FoldChallengeNorms {
            infinity_norm: 1,
            l1_norm: 31,
        };
        let certify = |claims| {
            FoldAccumulatorRanges::certify::<D>(
                std::slice::from_ref(&(0..2048)),
                claims,
                32_768,
                |_| Ok(challenge),
            )
            .unwrap()
        };
        assert!(certify(1).is_none());

        let split = certify(3).unwrap();
        assert_eq!(split.parts(), &[0..683, 683..1366, 1366..2048]);
    }

    #[test]
    fn split_call_runs_empty_and_fitting_ranges_whole() {
        let challenge = FoldChallengeNorms {
            infinity_norm: 1,
            l1_norm: 31,
        };
        let split = FoldAccumulatorRanges::certify::<D>(
            &[0..0, 0..2048, 2048..2100, 2100..2100],
            3,
            32_768,
            |_| Ok(challenge),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            split.parts(),
            &[0..0, 0..683, 683..1366, 1366..2048, 2048..2100, 2100..2100]
        );

        let combined = split
            .combine::<D>((0..6).map(|part| vec![[1 << part; D]]).collect())
            .unwrap();
        let sums = combined
            .iter()
            .map(|response| coefficients(response)[0])
            .collect::<Vec<_>>();
        assert_eq!(sums, [1, 2 + 4 + 8, 16, 32]);
    }

    #[test]
    fn sum_widens_at_the_first_overflow_and_narrows_when_it_fits() {
        let response = |row: [i32; 4]| Ok(FoldResponse::from_centered_rows::<4>(vec![row]));
        let wide = FoldResponse::sum::<4>([
            response([1, i32::MAX, 5, -7]),
            response([2, 1, i32::MAX, 3]),
        ])
        .unwrap();
        assert_eq!(
            coefficients(&wide),
            [3i64, 1 << 31, (1 << 31) + 4, -4].map(i128::from)
        );
        assert_eq!(wide.signed_extrema(), (-4, (1 << 31) + 4));

        let narrow = FoldResponse::sum_borrowed::<4>(&[
            wide,
            FoldResponse::from_centered_rows::<4>(vec![[0, -1, -5, 0]]),
        ])
        .unwrap();
        assert_eq!(
            narrow.into_narrow().unwrap().centered_coeffs_flat(),
            &[3, i32::MAX, i32::MAX, -4]
        );
    }
}
