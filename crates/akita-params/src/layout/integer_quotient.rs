//! Integer quotient rows of a small-modulus group.
//!
//! For a group whose inner matrix `A'` is taken modulo a prime `q'`, an inner
//! relation row is the identity
//!
//! ```text
//! sum_b c_b * t_{b,j}  -  sum_k A'_{jk} * z_k  -  q' * k_j  =  (X^d + 1) * r_j
//! ```
//!
//! over the field, with `k_j` an integer polynomial carried in the witness as
//! balanced digits of the level's opening basis. This module computes, from
//! public layout quantities only, how many digits `k_j` needs and whether the
//! identity can wrap the field modulus. Both are decided here and nowhere
//! else: a layout whose quotient depth differs from the one computed here is
//! not canonical.

use core::num::NonZeroUsize;

use akita_error::AkitaError;

use crate::sis::{
    balanced_digit_interval_diameter, checked_balanced_digit_representable_bounds,
    role_a_collision_inf_norm_for_response_difference, small_modulus_outer_depth, SmallCommitPrime,
};
use crate::GroupOpenPhaseParams;

/// Largest digit count tried when searching the quotient depth.
///
/// Every admitted quotient is below `2^128`, and a basis with a positive
/// digit at least doubles its reach with each digit.
const MAX_QUOTIENT_DEPTH_SEARCH: usize = u128::BITS as usize;

fn overflow(what: &str) -> AkitaError {
    AkitaError::InvalidSetup(format!("integer quotient bound overflow: {what}"))
}

/// Public quantities that bound one inner relation row of a small-modulus
/// group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerQuotientBounds {
    /// Commitment modulus `q'` of the group's inner matrix.
    pub prime: SmallCommitPrime,
    /// Modulus `p` of the field the relation is stated over.
    pub field_modulus: u128,
    /// Inner ring dimension `d`.
    pub ring_dimension: usize,
    /// Inner matrix width `W`, in ring columns.
    pub inner_width: usize,
    /// Number of folded responses the inner rows act on.
    pub num_response_chunks: usize,
    /// Log2 of the level's opening basis.
    pub log_basis_open: u32,
    /// Digits of one folded response at the opening basis.
    pub num_digits_fold: usize,
    /// Log2 of the group's outer basis.
    pub log_basis_outer: u32,
    /// Digits of one inner image coefficient at the outer basis.
    pub num_digits_outer: usize,
    /// Worst-case L1 mass of one fold challenge.
    pub challenge_l1_mass: usize,
    /// Number of inner images summed by one row: polynomials times live
    /// blocks.
    pub num_commit_blocks: usize,
}

impl IntegerQuotientBounds {
    /// `N`: a bound on the absolute value of every coefficient of
    /// `sum_b c_b * t_{b,j} - sum_k A'_{jk} * z_k` reduced modulo `X^d + 1`.
    ///
    /// `N = W * d * h * chunks * Z + B * C * T`, with `h = (q' - 1) / 2` the
    /// largest centered residue, `Z` the absolute reach of a folded response
    /// and `T` the absolute reach of an inner image coefficient, both as the
    /// digit range check admits them.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when a quantity is zero, a basis
    /// is invalid, or a product or sum does not fit `u128`.
    pub fn numerator_abs(&self) -> Result<u128, AkitaError> {
        if self.ring_dimension == 0
            || self.inner_width == 0
            || self.num_response_chunks == 0
            || self.num_digits_fold == 0
            || self.num_digits_outer == 0
            || self.challenge_l1_mass == 0
            || self.num_commit_blocks == 0
        {
            return Err(AkitaError::InvalidSetup(
                "integer quotient bound requires nonzero dimensions, depths and challenge mass"
                    .into(),
            ));
        }
        let response_abs = digit_abs_reach(self.log_basis_open, self.num_digits_fold)?;
        let image_abs = digit_abs_reach(self.log_basis_outer, self.num_digits_outer)?;
        let matrix_term = [
            self.ring_dimension as u128,
            u128::from(self.prime.half()),
            self.num_response_chunks as u128,
            response_abs,
        ]
        .into_iter()
        .try_fold(self.inner_width as u128, u128::checked_mul)
        .ok_or_else(|| overflow("matrix term"))?;
        let image_term = (self.num_commit_blocks as u128)
            .checked_mul(self.challenge_l1_mass as u128)
            .and_then(|mass| mass.checked_mul(image_abs))
            .ok_or_else(|| overflow("image term"))?;
        matrix_term
            .checked_add(image_term)
            .ok_or_else(|| overflow("numerator"))
    }
}

/// Exact `(negative reach, positive reach)` of `num_digits` balanced digits.
fn digit_reaches(log_basis: u32, num_digits: usize) -> Result<(u128, u128), AkitaError> {
    if log_basis == 0 || log_basis >= u128::BITS || num_digits == 0 {
        return Err(AkitaError::InvalidSetup(
            "integer quotient bound requires a valid digit basis and depth".into(),
        ));
    }
    match checked_balanced_digit_representable_bounds(log_basis, num_digits) {
        (Some(negative), Some(positive)) => Ok((negative, positive)),
        _ => Err(overflow("digit reach")),
    }
}

fn digit_abs_reach(log_basis: u32, num_digits: usize) -> Result<u128, AkitaError> {
    digit_reaches(log_basis, num_digits).map(|(negative, _)| negative)
}

/// Depth and bounds of the integer quotient rows of one small-modulus group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerQuotientRows {
    /// Commitment modulus of the group.
    pub prime: SmallCommitPrime,
    /// Digits of one quotient coefficient at the level's opening basis.
    pub depth: NonZeroUsize,
    /// `K`: the largest absolute quotient the range check admits at `depth`.
    pub admitted_abs: u128,
    /// `N`: the bound of [`IntegerQuotientBounds::numerator_abs`].
    pub numerator_abs: u128,
}

impl IntegerQuotientRows {
    /// The largest absolute quotient admitted by `depth` digits of the
    /// opening basis, after checking that the row identity cannot wrap:
    /// `N + q' * K <= (p - 1) / 2`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the basis or depth is
    /// invalid, when a product overflows, or when the inequality is false.
    pub fn admitted_abs_without_wrap(
        prime: SmallCommitPrime,
        field_modulus: u128,
        numerator_abs: u128,
        log_basis_open: u32,
        depth: usize,
    ) -> Result<u128, AkitaError> {
        let admitted_abs = digit_abs_reach(log_basis_open, depth)?;
        let centered_limit = field_modulus
            .checked_sub(1)
            .map(|value| value / 2)
            .ok_or_else(|| AkitaError::InvalidSetup("field modulus must be nonzero".into()))?;
        let lifted = u128::from(prime.modulus())
            .checked_mul(admitted_abs)
            .and_then(|product| product.checked_add(numerator_abs))
            .ok_or_else(|| overflow("no-wrap sum"))?;
        if lifted > centered_limit {
            return Err(AkitaError::InvalidSetup(format!(
                "small-modulus inner row can wrap the field: bound {lifted} exceeds {centered_limit} at quotient depth {depth}"
            )));
        }
        Ok(admitted_abs)
    }

    /// Compute the quotient depth for explicit bounds and check the no-wrap
    /// condition at that depth.
    ///
    /// The depth is the least number of digits of the opening basis whose
    /// positive reach covers `floor(N / q')`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the bounds are malformed or
    /// overflow, when no depth covers the quotient, or when the row identity
    /// can wrap the field modulus.
    pub fn for_bounds(bounds: &IntegerQuotientBounds) -> Result<Self, AkitaError> {
        let numerator_abs = bounds.numerator_abs()?;
        let quotient_max = numerator_abs / u128::from(bounds.prime.modulus());
        let mut depth = None;
        for candidate in 1..=MAX_QUOTIENT_DEPTH_SEARCH {
            let (_, positive) = digit_reaches(bounds.log_basis_open, candidate)?;
            if positive >= quotient_max {
                depth = NonZeroUsize::new(candidate);
                break;
            }
        }
        let depth = depth.ok_or_else(|| {
            AkitaError::InvalidSetup(
                "no opening-basis depth covers the small-modulus integer quotient".into(),
            )
        })?;
        let admitted_abs = Self::admitted_abs_without_wrap(
            bounds.prime,
            bounds.field_modulus,
            numerator_abs,
            bounds.log_basis_open,
            depth.get(),
        )?;
        Ok(Self {
            prime: bounds.prime,
            depth,
            admitted_abs,
            numerator_abs,
        })
    }

    /// Check the coefficient bound of a small-modulus inner matrix against
    /// the collision of two accepted openings and against its prime.
    ///
    /// Two accepted openings of one commitment yield a vector in the kernel
    /// of the matrix modulo `q'` whose coefficients have absolute value at
    /// most `4 * mass * chunks * (b^depth - 1)`. The weak-binding bound is
    /// `2 * c * z`, with `c` the L1 mass of a difference of two fold
    /// challenges, at most `2 * mass`, and `z` the largest coefficient of a
    /// difference of two response sums: `b^depth - 1` is the diameter of one
    /// folded response as the digit range check admits it, and the shared
    /// rows act on the sum of `chunks` responses.
    /// The matrix is admitted for kernel vectors up to `coeff_linf_bound`,
    /// so the collision must not exceed it. A vector with a coefficient of
    /// absolute value above `(q' - 1) / 2` can vanish modulo `q'` without
    /// being short, so the bound must not exceed that value either.
    ///
    /// The collision is the quantity
    /// [`crate::sis::rounded_up_role_a_inf_norm`] prices, before its
    /// rounding to a table cell.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when a quantity is zero, when the
    /// collision does not fit `u128`, when it exceeds `coeff_linf_bound`, or
    /// when `coeff_linf_bound` exceeds `(q' - 1) / 2`.
    fn check_collision_bound(
        prime: SmallCommitPrime,
        coeff_linf_bound: u128,
        challenge_l1_mass: usize,
        num_response_chunks: usize,
        log_basis_open: u32,
        num_digits_fold: usize,
    ) -> Result<(), AkitaError> {
        if challenge_l1_mass == 0
            || num_response_chunks == 0
            || log_basis_open == 0
            || num_digits_fold == 0
        {
            return Err(AkitaError::InvalidSetup(
                "small-modulus collision bound requires nonzero mass, chunks, basis and depth"
                    .into(),
            ));
        }
        // The diameter saturates at `u128::MAX` when it does not fit, and the
        // checked products below then overflow, so a saturated value is
        // refused and never compared.
        let collision = balanced_digit_interval_diameter(log_basis_open, num_digits_fold)
            .checked_mul(num_response_chunks as u128)
            .and_then(|difference| {
                role_a_collision_inf_norm_for_response_difference(
                    challenge_l1_mass as u128,
                    difference,
                )
            })
            .ok_or_else(|| overflow("collision bound"))?;
        if collision > coeff_linf_bound {
            return Err(AkitaError::InvalidSetup(format!(
                "small-modulus inner matrix bound {coeff_linf_bound} is below the collision bound {collision} of two openings"
            )));
        }
        let half = u128::from(prime.half());
        if coeff_linf_bound > half {
            return Err(AkitaError::InvalidSetup(format!(
                "small-modulus inner matrix bound {coeff_linf_bound} exceeds the largest centered residue {half} of modulus {}",
                prime.modulus()
            )));
        }
        Ok(())
    }

    /// Refuse a small-modulus group whose opening basis is not its outer
    /// basis.
    ///
    /// The inner-image digits are range checked in the alphabet of the
    /// opening basis, and the bound `T` of the no-wrap check takes them in
    /// the alphabet of the outer basis; the second contains the first only
    /// when the opening basis is not the larger. The outer depth is the least
    /// depth at which digits of the outer basis reach every centered residue
    /// of the prime; digits of a smaller alphabet do not reach all of them at
    /// that depth, so the opening basis must not be the smaller either.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the two bases differ.
    fn check_image_bases(log_basis_open: u32, log_basis_outer: u32) -> Result<(), AkitaError> {
        if log_basis_open > log_basis_outer {
            return Err(AkitaError::InvalidSetup(format!(
                "small-modulus group has opening basis 2^{log_basis_open} above its outer basis 2^{log_basis_outer}"
            )));
        }
        if log_basis_open < log_basis_outer {
            return Err(AkitaError::InvalidSetup(format!(
                "small-modulus group has opening basis 2^{log_basis_open} below its outer basis 2^{log_basis_outer}"
            )));
        }
        Ok(())
    }

    /// Integer quotient rows of one group consumed by a fold.
    ///
    /// `num_polynomials` is the number of polynomials the group opens and
    /// `num_response_chunks` the number of folded responses of the consuming
    /// level. Returns `None` for a group whose inner matrix is over the field.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] for a small-modulus group that is
    /// a setup prefix, whose prime has no transform at the inner ring
    /// dimension, whose outer depth is not the depth of
    /// [`small_modulus_outer_depth`], whose opening basis differs from its
    /// outer basis, whose inner rows can wrap the field modulus, whose
    /// matrix bound is below the collision bound of two openings, or whose
    /// matrix bound exceeds the largest centered residue of its prime.
    pub fn for_group(
        params: &GroupOpenPhaseParams,
        num_polynomials: usize,
        num_response_chunks: usize,
    ) -> Result<Option<Self>, AkitaError> {
        let matrix = params.inner_commit_matrix_params();
        let Some(prime) = matrix.commit_modulus().small_prime() else {
            return Ok(None);
        };
        if params.setup_natural_len.is_some() {
            return Err(AkitaError::InvalidSetup(
                "a setup prefix cannot use a small-modulus inner matrix".into(),
            ));
        }
        let ring_dimension = matrix.ring_dimension();
        if !prime.supports_ring_dimension(ring_dimension) {
            return Err(AkitaError::InvalidSetup(format!(
                "small commitment modulus {} has no transform at ring dimension {ring_dimension}",
                prime.modulus()
            )));
        }
        let outer_depth = small_modulus_outer_depth(prime, params.log_basis_outer());
        if outer_depth == 0 || params.num_digits_outer() != outer_depth {
            return Err(AkitaError::InvalidSetup(format!(
                "small-modulus outer digit depth {} is not the depth {outer_depth} of its modulus and basis",
                params.num_digits_outer()
            )));
        }
        Self::check_image_bases(params.log_basis_open(), params.log_basis_outer())?;
        let num_commit_blocks = num_polynomials
            .checked_mul(params.num_live_blocks())
            .ok_or_else(|| overflow("commit block count"))?;
        let rows = Self::for_bounds(&IntegerQuotientBounds {
            prime,
            field_modulus: matrix.sis_modulus_profile().modulus(),
            ring_dimension,
            inner_width: params.a_col_len(),
            num_response_chunks,
            log_basis_open: params.log_basis_open(),
            num_digits_fold: params.num_digits_fold(),
            log_basis_outer: params.log_basis_outer(),
            num_digits_outer: params.num_digits_outer(),
            challenge_l1_mass: params.challenge_l1_mass(),
            num_commit_blocks,
        })?;
        let coeff_linf_bound = matrix.coeff_linf_bound().ok_or_else(|| {
            AkitaError::InvalidSetup("small-modulus inner matrix has no coefficient bound".into())
        })?;
        Self::check_collision_bound(
            prime,
            coeff_linf_bound,
            params.challenge_l1_mass(),
            num_response_chunks,
            params.log_basis_open(),
            params.num_digits_fold(),
        )?;
        Ok(Some(rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sis::compute_num_digits_field_width;
    use crate::SisModulusProfileId;

    fn study_prime() -> SmallCommitPrime {
        SmallCommitPrime::try_new(8_404_993).expect("study prime")
    }

    /// Width 4,096 at degree 512, base 8, four fold digits, one response,
    /// 256 inner images and a challenge mass of 51, over the 64-bit field.
    fn study_bounds() -> IntegerQuotientBounds {
        let prime = study_prime();
        IntegerQuotientBounds {
            prime,
            field_modulus: SisModulusProfileId::Q64Offset59.modulus(),
            ring_dimension: 512,
            inner_width: 4_096,
            num_response_chunks: 1,
            log_basis_open: 3,
            num_digits_fold: 4,
            log_basis_outer: 3,
            num_digits_outer: small_modulus_outer_depth(prime, 3),
            challenge_l1_mass: 51,
            num_commit_blocks: 256,
        }
    }

    #[test]
    fn study_shape_has_the_computed_outer_and_quotient_depths() {
        let bounds = study_bounds();
        assert_eq!(bounds.num_digits_outer, 8);
        assert_eq!(
            bounds.numerator_abs().expect("numerator"),
            20_623_183_733_468_160
        );
        let rows = IntegerQuotientRows::for_bounds(&bounds).expect("admitted rows");
        assert_eq!(rows.prime, bounds.prime);
        assert_eq!(rows.depth.get(), 11);
        assert_eq!(rows.admitted_abs, 4_908_534_052);
        assert_eq!(rows.numerator_abs, 20_623_183_733_468_160);
        // The depth is minimal: one digit fewer cannot hold the quotient.
        let quotient_max = rows.numerator_abs / u128::from(bounds.prime.modulus());
        let (_, shorter) = digit_reaches(3, rows.depth.get() - 1).expect("reach");
        let (_, exact) = digit_reaches(3, rows.depth.get()).expect("reach");
        assert!(shorter < quotient_max && quotient_max <= exact);
        // The rank of the matrix does not enter the bound.
        let field_half = (bounds.field_modulus - 1) / 2;
        assert!(
            rows.numerator_abs + u128::from(bounds.prime.modulus()) * rows.admitted_abs
                <= field_half
        );
    }

    #[test]
    fn no_wrap_check_refuses_a_quotient_at_the_field_width_depth() {
        let bounds = study_bounds();
        let numerator_abs = bounds.numerator_abs().expect("numerator");
        let admitted = IntegerQuotientRows::for_bounds(&bounds).expect("admitted rows");
        IntegerQuotientRows::admitted_abs_without_wrap(
            bounds.prime,
            bounds.field_modulus,
            numerator_abs,
            bounds.log_basis_open,
            admitted.depth.get(),
        )
        .expect("the computed depth does not wrap");
        let field_width_depth = compute_num_digits_field_width(
            SisModulusProfileId::Q64Offset59.field_bits(),
            bounds.log_basis_open,
        );
        assert!(field_width_depth > admitted.depth.get());
        let error = IntegerQuotientRows::admitted_abs_without_wrap(
            bounds.prime,
            bounds.field_modulus,
            numerator_abs,
            bounds.log_basis_open,
            field_width_depth,
        )
        .expect_err("a quotient at the field-width depth can wrap");
        assert!(error.to_string().contains("can wrap the field"), "{error}");
    }

    #[test]
    fn no_wrap_check_refuses_a_field_too_small_for_the_row() {
        let mut bounds = study_bounds();
        bounds.field_modulus = SisModulusProfileId::Q32Offset99.modulus();
        assert!(IntegerQuotientRows::for_bounds(&bounds).is_err());
    }

    #[test]
    fn bounds_refuse_zero_quantities_invalid_bases_and_overflow() {
        let valid = study_bounds();
        let mutations: [fn(&mut IntegerQuotientBounds); 12] = [
            |b| b.ring_dimension = 0,
            |b| b.inner_width = 0,
            |b| b.num_response_chunks = 0,
            |b| b.num_digits_fold = 0,
            |b| b.num_digits_outer = 0,
            |b| b.challenge_l1_mass = 0,
            |b| b.num_commit_blocks = 0,
            |b| b.log_basis_open = 0,
            |b| b.log_basis_outer = 0,
            |b| b.log_basis_open = 128,
            |b| b.inner_width = usize::MAX,
            |b| b.num_digits_fold = 64,
        ];
        for mutate in mutations {
            let mut bounds = valid;
            mutate(&mut bounds);
            assert!(
                IntegerQuotientRows::for_bounds(&bounds).is_err(),
                "{bounds:?}"
            );
        }
        // Base 2 has no positive digit, so no depth covers a nonzero quotient.
        let mut base_two = valid;
        base_two.log_basis_open = 1;
        assert!(IntegerQuotientRows::for_bounds(&base_two).is_err());
    }

    #[test]
    fn image_bases_are_admitted_only_when_the_opening_basis_equals_the_outer_basis() {
        for log_basis in [1u32, 3, 8] {
            IntegerQuotientRows::check_image_bases(log_basis, log_basis).expect("equal bases");
        }
        let above = IntegerQuotientRows::check_image_bases(4, 3)
            .expect_err("an opening basis above the outer basis");
        assert!(
            above
                .to_string()
                .contains("opening basis 2^4 above its outer basis 2^3"),
            "{above}"
        );
        let below = IntegerQuotientRows::check_image_bases(3, 4)
            .expect_err("an opening basis below the outer basis");
        assert!(
            below
                .to_string()
                .contains("opening basis 2^3 below its outer basis 2^4"),
            "{below}"
        );
    }

    #[test]
    fn collision_bound_admits_equality_with_the_matrix_bound() {
        let prime = study_prime();
        // 4 * 51 * (8^4 - 1) and 4 * 31 * (8^4 - 1), one response each.
        IntegerQuotientRows::check_collision_bound(prime, 835_380, 51, 1, 3, 4)
            .expect("collision equal to the bound at mass 51");
        IntegerQuotientRows::check_collision_bound(prime, 507_780, 31, 1, 3, 4)
            .expect("collision equal to the bound at mass 31");
        // A bound above the collision and up to the largest centered residue.
        IntegerQuotientRows::check_collision_bound(prime, 835_380, 31, 1, 3, 4)
            .expect("collision below the bound");
        IntegerQuotientRows::check_collision_bound(prime, u128::from(prime.half()), 51, 1, 3, 4)
            .expect("bound equal to the largest centered residue");
    }

    #[test]
    fn collision_bound_refuses_a_matrix_bound_below_the_collision() {
        let prime = study_prime();
        let refused = [
            (
                "one below at mass 51",
                835_379u128,
                51usize,
                1usize,
                3u32,
                4usize,
            ),
            ("one below at mass 31", 507_779, 31, 1, 3, 4),
            ("two responses", 835_380, 51, 2, 3, 4),
            ("one more fold digit", 835_380, 51, 1, 3, 5),
            ("a larger basis", 835_380, 51, 1, 4, 4),
        ];
        for (label, bound, mass, chunks, log_basis, depth) in refused {
            let error = IntegerQuotientRows::check_collision_bound(
                prime, bound, mass, chunks, log_basis, depth,
            )
            .expect_err(label);
            assert!(
                error.to_string().contains("below the collision bound"),
                "{label}: {error}"
            );
        }
    }

    #[test]
    fn collision_bound_refuses_a_matrix_bound_above_the_centered_residue() {
        let prime = study_prime();
        let above = u128::from(prime.half()) + 1;
        let error = IntegerQuotientRows::check_collision_bound(prime, above, 51, 1, 3, 4)
            .expect_err("bound above the largest centered residue");
        assert!(
            error.to_string().contains("largest centered residue"),
            "{error}"
        );
    }

    #[test]
    fn collision_bound_refuses_zero_quantities_and_overflow() {
        let prime = study_prime();
        // The bound is the largest one the prime admits, so each refusal below
        // comes from the collision and not from the bound.
        let bound = u128::from(prime.half());
        for (mass, chunks, log_basis, depth, expected) in [
            (0usize, 1usize, 3u32, 4usize, "requires nonzero"),
            (51, 0, 3, 4, "requires nonzero"),
            (51, 1, 0, 4, "requires nonzero"),
            (51, 1, 3, 0, "requires nonzero"),
            // A diameter of 2^192 - 1 does not fit `u128`.
            (51, 1, 3, 64, "overflow"),
            // A diameter of 2^126 - 1 times the largest chunk count.
            (51, usize::MAX, 3, 42, "overflow"),
            // 4 * 51 * (2^126 - 1) does not fit `u128`.
            (51, 1, 3, 42, "overflow"),
        ] {
            let error = IntegerQuotientRows::check_collision_bound(
                prime, bound, mass, chunks, log_basis, depth,
            )
            .expect_err("a zero quantity or an overflow");
            assert!(
                error.to_string().contains(expected),
                "mass={mass} chunks={chunks} log_basis={log_basis} depth={depth}: {error}"
            );
        }
    }

    #[test]
    fn more_responses_or_images_never_shorten_the_quotient() {
        let base = IntegerQuotientRows::for_bounds(&study_bounds()).expect("rows");
        let mut chunked = study_bounds();
        chunked.num_response_chunks = 8;
        let chunked = IntegerQuotientRows::for_bounds(&chunked).expect("chunked rows");
        assert!(chunked.numerator_abs > base.numerator_abs);
        assert!(chunked.depth >= base.depth);
    }
}
