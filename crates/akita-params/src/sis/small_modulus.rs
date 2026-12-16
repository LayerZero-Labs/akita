//! Inner commitment matrices taken modulo a small prime.
//!
//! A group may commit its source with an inner matrix whose entries and image
//! are residues modulo a prime far below the field modulus. This module owns
//! the prime, the rank cells that admit such a matrix, the outer digit depth
//! of its image, and the key that names the matrix in a setup.
//!
//! The relation rows of such a group stay identities over the field; the
//! integer quotient that makes them so is described by
//! [`crate::layout::integer_quotient::IntegerQuotientRows`].

use akita_error::AkitaError;

use super::decomposition_digits::balanced_digit_max;

/// Prime modulus of a small-modulus inner commitment matrix.
///
/// A value built by [`Self::try_new`] is an odd prime below
/// `2^`[`Self::MAX_BITS`]. Deserialization goes through [`Self::try_new`], so
/// a deserialized value satisfies the same checks, and
/// [`crate::InnerCommitMatrixParams::validate`] repeats them.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(try_from = "SerializedSmallCommitPrime")]
pub struct SmallCommitPrime {
    modulus: u32,
}

/// Serialized form of a [`SmallCommitPrime`], before its checks.
///
/// It has the name and the one field of the checked type, so both have the
/// same serialized form.
#[derive(serde::Deserialize)]
#[serde(rename = "SmallCommitPrime")]
struct SerializedSmallCommitPrime {
    modulus: u32,
}

impl TryFrom<SerializedSmallCommitPrime> for SmallCommitPrime {
    type Error = AkitaError;

    fn try_from(serialized: SerializedSmallCommitPrime) -> Result<Self, Self::Error> {
        Self::try_new(serialized.modulus)
    }
}

impl SmallCommitPrime {
    /// Exclusive bit bound on the modulus: the lazy reduction of the one-limb
    /// commitment kernel is stated for primes below `2^30`.
    pub const MAX_BITS: u32 = 30;

    /// Check and wrap a commitment modulus.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `modulus` is even, below 3,
    /// at least `2^30`, or composite.
    pub fn try_new(modulus: u32) -> Result<Self, AkitaError> {
        if modulus < 3 || modulus.is_multiple_of(2) || modulus >= (1u32 << Self::MAX_BITS) {
            return Err(AkitaError::InvalidSetup(format!(
                "small commitment modulus {modulus} must be an odd prime below 2^{}",
                Self::MAX_BITS
            )));
        }
        // Trial division by odd numbers up to the square root, below 2^15.
        let value = u64::from(modulus);
        let mut factor = 3u64;
        while factor * factor <= value {
            if value.is_multiple_of(factor) {
                return Err(AkitaError::InvalidSetup(format!(
                    "small commitment modulus {modulus} is not prime"
                )));
            }
            factor += 2;
        }
        Ok(Self { modulus })
    }

    /// The modulus `q'`.
    #[must_use]
    pub const fn modulus(self) -> u32 {
        self.modulus
    }

    /// Largest centered residue, `(q' - 1) / 2`.
    #[must_use]
    pub const fn half(self) -> u32 {
        (self.modulus - 1) / 2
    }

    /// Bit length of the modulus.
    #[must_use]
    pub const fn bits(self) -> u32 {
        u32::BITS - self.modulus.leading_zeros()
    }

    /// Whether a one-limb negacyclic transform of degree `ring_dimension`
    /// exists modulo this prime: the degree is a power of two and
    /// `2 * ring_dimension` divides `q' - 1`.
    #[must_use]
    pub fn supports_ring_dimension(self, ring_dimension: usize) -> bool {
        if !ring_dimension.is_power_of_two() {
            return false;
        }
        u64::try_from(ring_dimension)
            .ok()
            .and_then(|degree| degree.checked_mul(2))
            .is_some_and(|order| u64::from(self.modulus - 1).is_multiple_of(order))
    }
}

/// Modulus of a group's inner commitment matrix.
///
/// Prover and verifier branch on this value only; they never match on the
/// security route that carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InnerCommitModulus {
    /// The inner matrix is a view of the shared setup matrix over the field.
    Field,
    /// The inner matrix has its own residues modulo a small prime.
    SmallPrime(SmallCommitPrime),
}

impl InnerCommitModulus {
    /// The small prime, or `None` for a field group.
    #[must_use]
    pub const fn small_prime(self) -> Option<SmallCommitPrime> {
        match self {
            Self::Field => None,
            Self::SmallPrime(prime) => Some(prime),
        }
    }
}

/// Identity of one small-modulus inner matrix inside a setup.
///
/// Two groups with equal keys use the same matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SmallModulusMatrixKey {
    /// Commitment modulus of the matrix.
    pub prime: SmallCommitPrime,
    /// Ring dimension of the matrix entries.
    pub ring_dimension: usize,
    /// Module rows (the inner output rank).
    pub rows: usize,
    /// Module columns (the inner input width).
    pub cols: usize,
}

impl SmallModulusMatrixKey {
    /// Key of the matrix with `rows` by `cols` ring entries of dimension
    /// `ring_dimension` modulo `prime`.
    ///
    /// For a group, `rows` is the inner output rank and `cols` the inner
    /// input width, that is positions per block times inner digits.
    #[must_use]
    pub const fn new(
        prime: SmallCommitPrime,
        ring_dimension: usize,
        rows: usize,
        cols: usize,
    ) -> Self {
        Self {
            prime,
            ring_dimension,
            rows,
            cols,
        }
    }
}

/// One admitted instance: a modulus, a ring dimension, an exact input width,
/// a cap on the coefficient bound, and the least rank.
struct SmallModulusRankCell {
    modulus: u32,
    ring_dimension: u32,
    coeff_linf_bound: u128,
    input_width: u64,
    min_rank: usize,
}

/// Rank cells of small-modulus inner matrices.
///
/// A cell is one admitted shape: a modulus, a ring dimension, an input width,
/// a cap on the coefficient bound, and the least rank admitted at that shape.
/// A rank at or above the least rank is admitted; nothing is inferred from one
/// cell about another width, ring dimension or modulus.
/// The two original cells are at modulus 8,404,993, ring dimension 512 and
/// least rank 4: width 1,024 with bound cap 507,780, and width 4,096 with
/// bound cap 835,380. At degree 1024 the minimum rank is 2 for widths 512
/// and 2048, each with cap 507,780. No other shapes are admitted.
/// The two cells at degree 1024 have the scalar dimensions of the original
/// cells (rank times degree 2,048) and have NOT been reviewed by the owner of
/// this list for attacks that use the ring structure at rank 2; no estimate
/// was run for them.
/// This list is not a generated table and has no table digest.
const SMALL_MODULUS_RANK_CELLS: &[SmallModulusRankCell] = &[
    // Not reviewed by the owner of this list.
    SmallModulusRankCell {
        modulus: 8_404_993,
        ring_dimension: 1024,
        coeff_linf_bound: 507_780,
        input_width: 512,
        min_rank: 2,
    },
    // Not reviewed by the owner of this list.
    SmallModulusRankCell {
        modulus: 8_404_993,
        ring_dimension: 1024,
        coeff_linf_bound: 507_780,
        input_width: 2_048,
        min_rank: 2,
    },
    SmallModulusRankCell {
        modulus: 8_404_993,
        ring_dimension: 512,
        coeff_linf_bound: 507_780,
        input_width: 1_024,
        min_rank: 4,
    },
    SmallModulusRankCell {
        modulus: 8_404_993,
        ring_dimension: 512,
        coeff_linf_bound: 835_380,
        input_width: 4_096,
        min_rank: 4,
    },
];

/// Least admitted rank of a small-modulus inner matrix, or `None` when no
/// cell admits the shape.
///
/// A cell admits a shape when the modulus, the ring dimension and the input
/// width equal the cell's, and the coefficient bound is positive and at most
/// the cell's cap. A shape outside the listed cells is not admitted: the
/// answer is `None`, also for a listed width with a bound above that width's
/// cap, for a width between or beside the listed ones, and for another ring
/// dimension or modulus.
///
/// The width is matched exactly; only the bound has a range. A kernel vector
/// within a smaller bound is one within the cell's bound for the same
/// matrix, so the cell's estimate covers every bound up to its cap.
///
/// Each key has its own matrix, read from its own stream: the matrix of one
/// width is not a part of the matrix of another.
#[must_use]
pub fn small_modulus_min_rank(
    prime: SmallCommitPrime,
    ring_dimension: u32,
    coeff_linf_bound: u128,
    input_width: u64,
) -> Option<usize> {
    small_modulus_admitted_cell(prime, ring_dimension, coeff_linf_bound, input_width)
        .map(|cell| cell.min_rank)
}

/// Least rank, bound cap and width of the cell that admits a small-modulus
/// shape.
///
/// The modulus, the ring dimension and the input width of the cell are those
/// of the shape it admits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmallModulusAdmittedCell {
    /// Least rank the cell admits.
    pub min_rank: usize,
    /// Largest coefficient bound the cell admits.
    pub coeff_linf_bound_cap: u128,
    /// The one input width the cell admits.
    pub input_width: u64,
}

/// The cell that admits a small-modulus shape, or `None` when no cell does.
///
/// The admission rule is the one stated on [`small_modulus_min_rank`], which
/// returns the least rank of this cell. A shape outside the listed cells is
/// not admitted: the answer is `None`, never an error.
#[must_use]
pub fn small_modulus_admitted_cell(
    prime: SmallCommitPrime,
    ring_dimension: u32,
    coeff_linf_bound: u128,
    input_width: u64,
) -> Option<SmallModulusAdmittedCell> {
    if input_width == 0 || coeff_linf_bound == 0 {
        return None;
    }
    SMALL_MODULUS_RANK_CELLS
        .iter()
        .find(|cell| {
            cell.modulus == prime.modulus()
                && cell.ring_dimension == ring_dimension
                && input_width == cell.input_width
                && coeff_linf_bound <= cell.coeff_linf_bound
        })
        .map(|cell| SmallModulusAdmittedCell {
            min_rank: cell.min_rank,
            coeff_linf_bound_cap: cell.coeff_linf_bound,
            input_width: cell.input_width,
        })
}

/// Largest digit count tried when searching a depth for a centered residue.
///
/// A residue is below `2^29` in absolute value and every basis with a
/// positive digit at least doubles its reach with each digit, so the search
/// ends well before this bound whenever a depth exists.
const MAX_OUTER_DEPTH_SEARCH: usize = SmallCommitPrime::MAX_BITS as usize;

/// Outer digit depth of a small-modulus image: the least number of balanced
/// base-`2^log_basis_outer` digits whose positive reach covers the largest
/// centered residue `(q' - 1) / 2`.
///
/// Returns `0` when no depth exists (a basis without a positive digit, that
/// is `log_basis_outer` of 0 or 1, or an invalid basis). A depth of zero is
/// refused by every profile validation.
#[must_use]
pub fn small_modulus_outer_depth(prime: SmallCommitPrime, log_basis_outer: u32) -> usize {
    if log_basis_outer >= u128::BITS {
        return 0;
    }
    let half = u128::from(prime.half());
    (1..=MAX_OUTER_DEPTH_SEARCH)
        .find(|&depth| balanced_digit_max(log_basis_outer, depth) >= half)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STUDY_PRIME: u32 = 8_404_993;

    #[test]
    fn prime_constructor_refuses_everything_but_odd_primes_below_the_bit_bound() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        assert_eq!(prime.modulus(), STUDY_PRIME);
        assert_eq!(prime.half(), 4_202_496);
        assert_eq!(prime.bits(), 24);
        for refused in [0u32, 1, 2, 4, 9, 8_404_995, 1 << 30, u32::MAX] {
            assert!(
                SmallCommitPrime::try_new(refused).is_err(),
                "{refused} must be refused"
            );
        }
        // An odd product of two odd factors near the square root.
        assert!(SmallCommitPrime::try_new(2_087 * 4_027).is_err());
        assert!(SmallCommitPrime::try_new(3).is_ok());
        assert!(SmallCommitPrime::try_new(12_289).is_ok());
        assert!(SmallCommitPrime::try_new(8_380_417).is_ok());
    }

    /// Deserialize a prime from the one field of its serialized form.
    fn deserialize_prime(modulus: u32) -> Result<SmallCommitPrime, serde::de::value::Error> {
        use serde::de::value::{Error as ValueError, MapDeserializer};
        use serde::Deserialize;

        let fields = [("modulus", modulus)];
        let deserializer = MapDeserializer::<_, ValueError>::new(fields.into_iter());
        SmallCommitPrime::deserialize(deserializer)
    }

    #[test]
    fn deserialization_refuses_a_zero_even_oversized_or_composite_modulus() {
        let prime = deserialize_prime(STUDY_PRIME).expect("study prime");
        assert_eq!(prime.modulus(), STUDY_PRIME);
        for refused in [0u32, 1, 2, 4, 9, 8_404_995, 1 << 30, u32::MAX] {
            assert!(
                deserialize_prime(refused).is_err(),
                "{refused} must be refused"
            );
        }
    }

    #[test]
    fn transform_condition_follows_the_two_adic_order() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        // q' - 1 = 2^14 * 513.
        assert_eq!((STUDY_PRIME - 1) % (1 << 14), 0);
        assert_ne!((STUDY_PRIME - 1) % (1 << 15), 0);
        for supported in [1usize, 2, 256, 512, 1 << 13] {
            assert!(prime.supports_ring_dimension(supported), "{supported}");
        }
        for unsupported in [0usize, 3, 384, 1 << 14, 1 << 20] {
            assert!(!prime.supports_ring_dimension(unsupported), "{unsupported}");
        }
        // 14,253,409 - 1 = 2^5 * 445,419: no transform of degree 512.
        let other = SmallCommitPrime::try_new(14_253_409).expect("second prime");
        assert!(other.supports_ring_dimension(16));
        assert!(!other.supports_ring_dimension(32));
        assert!(!other.supports_ring_dimension(512));
    }

    #[test]
    fn outer_depth_is_the_least_depth_whose_positive_reach_covers_the_residue() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        let depth = small_modulus_outer_depth(prime, 3);
        assert_eq!(depth, 8);
        assert!(balanced_digit_max(3, depth) >= u128::from(prime.half()));
        assert!(balanced_digit_max(3, depth - 1) < u128::from(prime.half()));
        // Minimality at every basis that has a positive digit.
        for log_basis in 2u32..=16 {
            let depth = small_modulus_outer_depth(prime, log_basis);
            assert!(depth >= 1, "log_basis={log_basis}");
            assert!(balanced_digit_max(log_basis, depth) >= u128::from(prime.half()));
            if depth > 1 {
                assert!(balanced_digit_max(log_basis, depth - 1) < u128::from(prime.half()));
            }
        }
        // No positive digit, or no basis at all: no depth.
        for log_basis in [0u32, 1, 128, u32::MAX] {
            assert_eq!(small_modulus_outer_depth(prime, log_basis), 0);
        }
    }

    #[test]
    fn small_modulus_degree_1024_boundary() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).unwrap();
        assert_eq!(SMALL_MODULUS_RANK_CELLS.len(), 4);
        for width in [512, 2048] {
            assert_eq!(small_modulus_min_rank(prime, 2048, 1, width), None);
            let rank = |bound| small_modulus_min_rank(prime, 1024, bound, width);
            assert_eq!(rank(0), None);
            assert_eq!(rank(1), Some(2));
            assert_eq!(rank(507_780), Some(2));
            assert_eq!(rank(507_781), None);
            let key = study_key(1024, 507_780);
            let cols = usize::try_from(width).unwrap();
            assert!(forged(key, cols, prime, 1).validate().is_err());
            assert!(forged(key, cols, prime, 2).validate().is_ok());
        }
        assert_eq!(small_modulus_min_rank(prime, 1024, 1, 1024), None);
        assert_eq!(small_modulus_min_rank(prime, 1024, 1, 1025), None);
    }

    #[test]
    fn degree_512_rank_cells_admit_exactly_the_two_listed_shapes() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        // Each listed width, at its bound cap and at the least positive bound.
        assert_eq!(small_modulus_min_rank(prime, 512, 507_780, 1_024), Some(4));
        assert_eq!(small_modulus_min_rank(prime, 512, 1, 1_024), Some(4));
        assert_eq!(small_modulus_min_rank(prime, 512, 835_380, 4_096), Some(4));
        assert_eq!(small_modulus_min_rank(prime, 512, 1, 4_096), Some(4));
        // A bound above the cap of its width; the cap of the width 4,096 does
        // not extend to the width 1,024.
        assert_eq!(small_modulus_min_rank(prime, 512, 507_781, 1_024), None);
        assert_eq!(small_modulus_min_rank(prime, 512, 835_380, 1_024), None);
        assert_eq!(small_modulus_min_rank(prime, 512, 835_381, 4_096), None);
        // Every width other than the two listed ones.
        for width in [1u64, 1_023, 1_025, 2_048, 4_095, 4_097] {
            assert_eq!(
                small_modulus_min_rank(prime, 512, 1, width),
                None,
                "width {width}"
            );
        }
        // Another ring dimension at an admitted width and bound.
        for ring_dimension in [256u32, 1_024] {
            assert_eq!(
                small_modulus_min_rank(prime, ring_dimension, 507_780, 1_024),
                None,
                "ring dimension {ring_dimension}"
            );
            assert_eq!(
                small_modulus_min_rank(prime, ring_dimension, 835_380, 4_096),
                None,
                "ring dimension {ring_dimension}"
            );
        }
        // A zero bound and a zero width.
        assert_eq!(small_modulus_min_rank(prime, 512, 0, 1_024), None);
        assert_eq!(small_modulus_min_rank(prime, 512, 0, 4_096), None);
        assert_eq!(small_modulus_min_rank(prime, 512, 1, 0), None);
        // A prime without a cell has no admitted rank at either shape.
        let other = SmallCommitPrime::try_new(14_253_409).expect("second prime");
        assert_eq!(small_modulus_min_rank(other, 512, 507_780, 1_024), None);
        assert_eq!(small_modulus_min_rank(other, 512, 835_380, 4_096), None);
    }

    #[test]
    fn admitted_cell_reports_its_rank_bound_cap_and_width_for_a_shape_inside_it() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        let narrow = SmallModulusAdmittedCell {
            min_rank: 4,
            coeff_linf_bound_cap: 507_780,
            input_width: 1_024,
        };
        let wide = SmallModulusAdmittedCell {
            min_rank: 4,
            coeff_linf_bound_cap: 835_380,
            input_width: 4_096,
        };
        // The bound cap is the cell's, not the shape's.
        assert_eq!(
            small_modulus_admitted_cell(prime, 512, 400_000, 1_024),
            Some(narrow)
        );
        assert_eq!(
            small_modulus_admitted_cell(prime, 512, 507_780, 4_096),
            Some(wide)
        );
        assert_eq!(
            small_modulus_admitted_cell(prime, 512, 835_380, 4_096),
            Some(wide)
        );
        // A shape outside the listed cells has no cell.
        assert_eq!(
            small_modulus_admitted_cell(prime, 512, 835_380, 1_024),
            None
        );
        assert_eq!(
            small_modulus_admitted_cell(prime, 512, 835_381, 4_096),
            None
        );
        assert_eq!(
            small_modulus_admitted_cell(prime, 512, 835_380, 2_048),
            None
        );
        assert_eq!(small_modulus_admitted_cell(prime, 512, 835_380, 0), None);
    }

    use crate::descriptor_bytes::{push_u128, push_usize, sis_modulus_profile_tag};
    use crate::sis::{
        InnerCommitMatrixParams, InnerCommitSecurityRoute, SisMatrixRole, SisModulusProfileId,
        SisTableDigest, SisTableKey, DEFAULT_SIS_SECURITY_POLICY,
    };

    fn study_key(ring_dimension: u32, coeff_linf_bound: u128) -> SisTableKey {
        SisTableKey {
            policy: DEFAULT_SIS_SECURITY_POLICY,
            table_digest: SisTableDigest::CURRENT,
            modulus_profile: SisModulusProfileId::Q64Offset59,
            role: SisMatrixRole::Inner,
            ring_dimension,
            coeff_linf_bound,
        }
    }

    fn forged(
        key: SisTableKey,
        input_width: usize,
        prime: SmallCommitPrime,
        output_rank: usize,
    ) -> InnerCommitMatrixParams {
        InnerCommitMatrixParams {
            output_rank,
            input_width,
            security_route: InnerCommitSecurityRoute::LinfSmallModulus { key, prime },
        }
    }

    #[test]
    fn route_is_refused_unless_an_admitted_cell_covers_rank_prime_and_shape() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        let key = study_key(512, 835_380);
        let admitted = InnerCommitMatrixParams::try_new_small_modulus(key, 4_096, prime, 4);
        let matrix = admitted.expect("admitted cell");
        matrix.validate().expect("admitted cell validates");
        assert_eq!(
            matrix.commit_modulus(),
            InnerCommitModulus::SmallPrime(prime)
        );
        assert_eq!(matrix.sis_table_key(), Some(key));
        assert_eq!(matrix.coeff_linf_bound(), Some(835_380));
        assert_eq!(
            matrix.sis_modulus_profile(),
            SisModulusProfileId::Q64Offset59
        );
        assert_eq!(matrix.ring_dimension(), 512);
        InnerCommitMatrixParams::try_new_small_modulus(key, 4_096, prime, 5)
            .expect("a rank above the cell's");
        // A change of width keeps the route only at a listed width whose
        // bound cap covers the key's bound.
        let no_cell = "no admitted small-modulus cell";
        for width in [1_024usize, 2_048, 8_192] {
            let error = matrix
                .try_with_input_width(width)
                .expect_err("no cell at this width and bound");
            assert!(error.to_string().contains(no_cell), "{width}: {error}");
        }
        let narrow_key = study_key(512, 507_780);
        let narrow = InnerCommitMatrixParams::try_new_small_modulus(narrow_key, 4_096, prime, 4)
            .expect("the wider cell covers the smaller bound")
            .try_with_input_width(1_024)
            .expect("the narrower cell covers its own bound cap");
        assert_eq!(narrow.input_width(), 1_024);
        narrow.validate().expect("narrower cell validates");
        assert!(narrow.try_with_input_width(2_048).is_err());
        InnerCommitMatrixParams::try_new_small_modulus(narrow_key, 1_024, prime, 4)
            .expect("the narrower cell at its bound cap");
        assert!(InnerCommitMatrixParams::try_new_small_modulus(key, 1_024, prime, 4).is_err());

        // Refused by the constructor and by `validate` of a value assembled
        // without it.
        let second = SmallCommitPrime::try_new(14_253_409).expect("second prime");
        let unlisted = SmallCommitPrime::try_new(8_380_417).expect("unlisted prime");
        let mut outer_key = key;
        outer_key.role = SisMatrixRole::Outer;
        let refused = [
            ("rank below the cell", key, 4_096usize, prime, 3usize),
            ("zero rank", key, 4_096, prime, 0),
            ("zero width", key, 0, prime, 4),
            ("wider than the cell", key, 4_097, prime, 4),
            (
                "another ring dimension",
                study_key(256, 835_380),
                4_096,
                prime,
                4,
            ),
            ("another bound", study_key(512, 1_670_760), 4_096, prime, 4),
            ("no transform at the dimension", key, 4_096, second, 3),
            ("a prime without a cell", key, 4_096, unlisted, 8),
            ("a key of another role", outer_key, 4_096, prime, 4),
        ];
        for (label, key, width, prime, rank) in refused {
            assert!(
                InnerCommitMatrixParams::try_new_small_modulus(key, width, prime, rank).is_err(),
                "{label}"
            );
            assert!(
                forged(key, width, prime, rank).validate().is_err(),
                "{label}"
            );
        }
        // A deserialized prime is checked again by `validate`.
        let composite = SmallCommitPrime { modulus: 8_404_995 };
        assert!(forged(key, 4_096, composite, 4).validate().is_err());
    }

    /// Assert that `matrix` fails validation with a message that contains
    /// `expected`.
    fn assert_refused(matrix: InnerCommitMatrixParams, expected: &str) {
        let error = matrix.validate().expect_err(expected);
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }

    #[test]
    fn route_validation_names_the_check_that_refuses_each_forged_matrix() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        let key = study_key(512, 835_380);
        forged(key, 4_096, prime, 4).validate().expect("admitted");

        let shape = "requires an Inner key and nonzero rank and width";
        let mut outer_key = key;
        outer_key.role = SisMatrixRole::Outer;
        assert_refused(forged(key, 4_096, prime, 0), shape);
        assert_refused(forged(key, 0, prime, 4), shape);
        assert_refused(forged(outer_key, 4_096, prime, 4), shape);

        // A prime that did not pass the constructor: zero, and an odd
        // multiple of 5.
        let zero = SmallCommitPrime { modulus: 0 };
        assert_refused(forged(key, 4_096, zero, 4), "must be an odd prime");
        let composite = SmallCommitPrime { modulus: 8_404_995 };
        assert_refused(forged(key, 4_096, composite, 4), "is not prime");

        // 14,253,409 - 1 is not divisible by 1,024.
        let second = SmallCommitPrime::try_new(14_253_409).expect("second prime");
        let no_transform = "has no transform at ring dimension 512";
        assert_refused(forged(key, 4_096, second, 3), no_transform);

        // 8,380,417 - 1 = 2^13 * 1,023 has the transform and no cell; the
        // admitted prime has no cell at a width above 4,096.
        let unlisted = SmallCommitPrime::try_new(8_380_417).expect("unlisted prime");
        let no_cell = "no admitted small-modulus cell";
        assert_refused(forged(key, 4_096, unlisted, 8), no_cell);
        assert_refused(forged(key, 4_097, prime, 4), no_cell);

        let below = "is below the admitted rank 4";
        assert_refused(forged(key, 4_096, prime, 3), below);
    }

    #[test]
    fn descriptor_keeps_the_field_route_bytes_and_binds_the_modulus() {
        let prime = SmallCommitPrime::try_new(STUDY_PRIME).expect("study prime");
        let key = study_key(512, 835_380);
        let field = InnerCommitMatrixParams::new_unchecked(
            key.policy,
            key.table_digest,
            key.modulus_profile,
            2,
            4_096,
            key.coeff_linf_bound,
            512,
        );
        assert_eq!(field.commit_modulus(), InnerCommitModulus::Field);
        let mut field_bytes = Vec::new();
        field.append_descriptor_bytes(&mut field_bytes);
        let mut expected = vec![
            sis_modulus_profile_tag(key.modulus_profile),
            key.policy.tag(),
            SisMatrixRole::Inner.tag(),
        ];
        expected.extend_from_slice(&key.table_digest.0);
        expected.extend_from_slice(&512u32.to_le_bytes());
        push_usize(&mut expected, 2);
        push_usize(&mut expected, 4_096);
        push_u128(&mut expected, key.coeff_linf_bound);
        assert_eq!(field_bytes, expected, "field route bytes must not move");

        let mut small_bytes = Vec::new();
        forged(key, 4_096, prime, 4).append_descriptor_bytes(&mut small_bytes);
        assert_eq!(small_bytes[..3], field_bytes[..3]);
        let tag = b"akita-small-modulus-route-v1";
        assert_eq!(&small_bytes[3..3 + tag.len()], tag);
        assert_eq!(
            small_bytes[small_bytes.len() - 4..],
            STUDY_PRIME.to_le_bytes()
        );
        let other = SmallCommitPrime::try_new(8_380_417).expect("other prime");
        let mut other_bytes = Vec::new();
        forged(key, 4_096, other, 4).append_descriptor_bytes(&mut other_bytes);
        assert_eq!(small_bytes.len(), other_bytes.len());
        assert_ne!(small_bytes, other_bytes);
    }
}
