//! Canonical SIS-occurrence derivation for expanded schedules.

use super::FoldSchedule;
use crate::sis::small_modulus::small_modulus_admitted_cell;
use crate::sis::{
    InnerCommitMatrixParams, InnerCommitSecurityRoute, SisMatrixRole, SisModulusProfileId,
    SmallCommitPrime,
};
use crate::{CompressionChainPlan, CompressionMapPlan, GroupOpenPhaseParams};
use akita_error::AkitaError;

/// Collision bound attached to one scheduled SIS occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleSisBound {
    /// Coefficient-`L∞` collision bound.
    Linf(u128),
    /// Squared `L2` bound on the complete scalar collision vector.
    L2Squared(u128),
}

/// Protocol role of one SIS occurrence selected or derived by a schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleSisRole {
    /// Inner commitment matrix A.
    Inner,
    /// Outer commitment matrix B.
    Outer,
    /// Shared opening matrix D.
    Open,
    /// Rank-one compressed-commitment map.
    Compression,
}

impl From<SisMatrixRole> for ScheduleSisRole {
    fn from(role: SisMatrixRole) -> Self {
        match role {
            SisMatrixRole::Inner => Self::Inner,
            SisMatrixRole::Outer => Self::Outer,
            SisMatrixRole::Open => Self::Open,
        }
    }
}

/// Exact inert parameters of one SIS matrix occurrence in an expanded schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleSisOccurrence {
    /// Stable human-readable location within the schedule.
    pub location: String,
    /// Protocol matrix role.
    pub role: ScheduleSisRole,
    /// Module output rank.
    pub output_rank: usize,
    /// Module input width.
    pub input_width: usize,
    /// Ring dimension.
    pub ring_dimension: usize,
    /// Exact modulus profile.
    pub modulus_profile: SisModulusProfileId,
    /// Collision bound selected by the schedule's audited security route.
    pub bound: ScheduleSisBound,
}

/// Exact parameters of one inner matrix taken modulo a small prime, with the
/// rank cell that admits it.
///
/// The SIS instance of such a matrix is over the prime, not over a modulus
/// profile of the field, so it is reported here and never as a
/// [`ScheduleSisOccurrence`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleSmallModulusOccurrence {
    /// Stable human-readable location within the schedule.
    pub location: String,
    /// Commitment modulus of the matrix.
    pub prime: SmallCommitPrime,
    /// Ring dimension.
    pub ring_dimension: usize,
    /// Module output rank.
    pub output_rank: usize,
    /// Module input width.
    pub input_width: usize,
    /// Coefficient-`L∞` collision bound stored in the matrix's table key.
    pub coeff_linf_bound: u128,
    /// Least rank of the cell that admits the matrix.
    pub cell_min_rank: usize,
    /// Largest coefficient bound of that cell.
    pub cell_coeff_linf_bound_cap: u128,
    /// The one input width of that cell; it equals the matrix's width.
    pub cell_input_width: u64,
}

impl FoldSchedule {
    /// Derive every direct commitment and compression SIS occurrence selected
    /// by this schedule.
    ///
    /// This is the canonical occurrence topology shared by offline security
    /// diagnostics. It validates the complete schedule before returning any
    /// descriptors, so an occurrence report can never authenticate an
    /// inadmissible schedule shape.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError`] when the schedule is structurally invalid, a
    /// compressed payload cannot derive its canonical chain, or an inner
    /// matrix is taken modulo a small prime. An occurrence names a modulus
    /// profile of the field and cannot describe such a matrix, so the whole
    /// report is refused and no caller prices that matrix at the field's
    /// modulus. [`Self::small_modulus_sis_occurrences`] reports such matrices.
    pub fn sis_occurrences(&self) -> Result<Vec<ScheduleSisOccurrence>, AkitaError> {
        self.occurrences(SmallModulusInner::Refuse)
    }

    /// Derive the occurrence of every inner matrix of this schedule that is
    /// taken modulo a small prime, with the rank cell that admits it.
    ///
    /// The complete schedule is validated first. A validated schedule has
    /// such a matrix only in a group of its root fold, so the root's groups
    /// are the whole report: its precommitted groups in order, then its final
    /// group. A schedule without such a matrix yields an empty list.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError`] when the schedule is structurally invalid.
    pub fn small_modulus_sis_occurrences(
        &self,
    ) -> Result<Vec<ScheduleSmallModulusOccurrence>, AkitaError> {
        self.validate_structure()?;
        let params = &self.root.params;
        let mut occurrences = Vec::new();
        for (index, group) in params.preceding_group_iter().enumerate() {
            occurrences.extend(small_modulus_inner_occurrence(
                format!("root fold precommitted group {index} A"),
                &group.profile.inner.matrix,
            )?);
        }
        occurrences.extend(small_modulus_inner_occurrence(
            "root fold final group A".to_string(),
            &params.own_group().profile.inner.matrix,
        )?);
        Ok(occurrences)
    }

    /// The occurrences of every matrix of this schedule that lies over the
    /// field, in the order of [`Self::sis_occurrences`].
    ///
    /// An inner matrix taken modulo a small prime has no entry in the result:
    /// the list is not a complete account of the schedule's SIS instances and
    /// must not be used to estimate or audit its security. It is for sizing
    /// the shared setup only and is not visible outside this crate. The B matrix
    /// and the compression maps of a small-modulus group, and the shared D
    /// matrix, are over the field and are reported.
    ///
    /// # Errors
    ///
    /// As [`Self::sis_occurrences`], except that a small-modulus inner matrix
    /// of a nonterminal fold is omitted and not refused.
    pub(crate) fn field_sis_occurrences(&self) -> Result<Vec<ScheduleSisOccurrence>, AkitaError> {
        self.occurrences(SmallModulusInner::Omit)
    }

    fn occurrences(
        &self,
        small_modulus: SmallModulusInner,
    ) -> Result<Vec<ScheduleSisOccurrence>, AkitaError> {
        self.validate_structure()?;
        let mut occurrences = Vec::new();

        append_nonterminal_occurrences(
            "root fold",
            &self.root.params,
            small_modulus,
            &mut occurrences,
        )?;
        for (index, fold) in self.recursive_folds.iter().enumerate() {
            append_nonterminal_occurrences(
                &format!("recursive fold {index}"),
                &fold.params,
                small_modulus,
                &mut occurrences,
            )?;
        }
        // The terminal matrix is never taken modulo a small prime, so it is
        // refused here under either treatment.
        occurrences.extend(inner_occurrence(
            "terminal fold A".to_string(),
            &self.terminal.inner.matrix,
            SmallModulusInner::Refuse,
        )?);
        Ok(occurrences)
    }
}

/// Treatment of an inner matrix taken modulo a small prime, which no
/// occurrence can describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SmallModulusInner {
    /// Refuse the schedule.
    Refuse,
    /// Report no occurrence for that matrix.
    Omit,
}

fn append_nonterminal_occurrences(
    location: &str,
    params: &crate::CommittedGroupParams,
    small_modulus: SmallModulusInner,
    occurrences: &mut Vec<ScheduleSisOccurrence>,
) -> Result<(), AkitaError> {
    for (index, group) in params.preceding_group_iter().enumerate() {
        let group_location = if group.setup_natural_len.is_some() {
            format!("{location} setup prefix")
        } else {
            format!("{location} precommitted group {index}")
        };
        append_group_occurrences(&group_location, group, small_modulus, occurrences)?;
    }
    append_group_occurrences(
        &format!("{location} final group"),
        params.own_group(),
        small_modulus,
        occurrences,
    )?;
    occurrences.push(open_occurrence(
        format!("{location} shared D"),
        &params.open_matrix,
    ));

    if !params.payload_mode.is_compressed() {
        return Ok(());
    }

    append_group_compression_occurrences(
        &format!("{location} final group B"),
        params.own_group(),
        occurrences,
    )?;
    for (index, group) in params.preceding_group_iter().enumerate() {
        let group_location = if group.setup_natural_len.is_some() {
            format!("{location} setup prefix B")
        } else {
            format!("{location} precommitted group {index} B")
        };
        append_group_compression_occurrences(&group_location, group, occurrences)?;
    }
    append_compression_chain_occurrences(
        &format!("{location} shared D"),
        &params.opening_compression_plan()?,
        occurrences,
    );
    Ok(())
}

fn append_group_occurrences(
    location: &str,
    group: &GroupOpenPhaseParams,
    small_modulus: SmallModulusInner,
    occurrences: &mut Vec<ScheduleSisOccurrence>,
) -> Result<(), AkitaError> {
    occurrences.extend(inner_occurrence(
        format!("{location} A"),
        &group.profile.inner.matrix,
        small_modulus,
    )?);
    occurrences.push(outer_occurrence(
        format!("{location} B"),
        &group.profile.outer.matrix,
    ));
    Ok(())
}

fn append_group_compression_occurrences(
    location: &str,
    group: &GroupOpenPhaseParams,
    occurrences: &mut Vec<ScheduleSisOccurrence>,
) -> Result<(), AkitaError> {
    append_compression_chain_occurrences(
        location,
        &group.profile.outer_compression_plan()?,
        occurrences,
    );
    Ok(())
}

fn append_compression_chain_occurrences(
    location: &str,
    plan: &CompressionChainPlan,
    occurrences: &mut Vec<ScheduleSisOccurrence>,
) {
    occurrences.extend(plan.maps().iter().enumerate().map(|(index, map)| {
        compression_occurrence(format!("{location} compression map {index}"), *map)
    }));
}

/// Occurrence of one A matrix over the field, or `None` for a matrix taken
/// modulo a small prime under [`SmallModulusInner::Omit`].
///
/// An occurrence names a modulus profile of the field, which cannot describe
/// a matrix taken modulo a small prime, so no occurrence is ever built for
/// one.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] for a matrix taken modulo a small
/// prime under [`SmallModulusInner::Refuse`].
fn inner_occurrence(
    location: String,
    matrix: &InnerCommitMatrixParams,
    small_modulus: SmallModulusInner,
) -> Result<Option<ScheduleSisOccurrence>, AkitaError> {
    let (modulus_profile, bound) = match matrix.security_route() {
        InnerCommitSecurityRoute::Linf(key) => (
            key.modulus_profile,
            ScheduleSisBound::Linf(key.coeff_linf_bound),
        ),
        InnerCommitSecurityRoute::L2 { table_key, .. } => (
            table_key.modulus_profile,
            ScheduleSisBound::L2Squared(table_key.collision_l2_sq),
        ),
        InnerCommitSecurityRoute::LinfSmallModulus { prime, .. } => {
            return match small_modulus {
                SmallModulusInner::Refuse => Err(AkitaError::InvalidSetup(format!(
                    "{location}: a matrix modulo {} has no SIS occurrence over a field profile",
                    prime.modulus()
                ))),
                SmallModulusInner::Omit => Ok(None),
            };
        }
    };
    Ok(Some(ScheduleSisOccurrence {
        location,
        role: ScheduleSisRole::Inner,
        output_rank: matrix.output_rank(),
        input_width: matrix.input_width(),
        ring_dimension: matrix.ring_dimension(),
        modulus_profile,
        bound,
    }))
}

/// Occurrence of one A matrix taken modulo a small prime, or `None` for a
/// matrix over the field.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when no rank cell admits the matrix.
/// A matrix of a validated schedule always has one.
fn small_modulus_inner_occurrence(
    location: String,
    matrix: &InnerCommitMatrixParams,
) -> Result<Option<ScheduleSmallModulusOccurrence>, AkitaError> {
    let InnerCommitSecurityRoute::LinfSmallModulus { key, prime } = matrix.security_route() else {
        return Ok(None);
    };
    let input_width = u64::try_from(matrix.input_width())
        .map_err(|_| AkitaError::InvalidSetup("A matrix input width exceeds u64".into()))?;
    let admitted =
        small_modulus_admitted_cell(prime, key.ring_dimension, key.coeff_linf_bound, input_width);
    let cell = admitted.ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "{location}: no admitted small-modulus cell for modulus={}",
            prime.modulus()
        ))
    })?;
    Ok(Some(ScheduleSmallModulusOccurrence {
        location,
        prime,
        ring_dimension: matrix.ring_dimension(),
        output_rank: matrix.output_rank(),
        input_width: matrix.input_width(),
        coeff_linf_bound: key.coeff_linf_bound,
        cell_min_rank: cell.min_rank,
        cell_coeff_linf_bound_cap: cell.coeff_linf_bound_cap,
        cell_input_width: cell.input_width,
    }))
}

fn outer_occurrence(
    location: String,
    matrix: &crate::OuterCommitMatrixParams,
) -> ScheduleSisOccurrence {
    ScheduleSisOccurrence {
        location,
        role: ScheduleSisRole::Outer,
        output_rank: matrix.output_rank(),
        input_width: matrix.input_width(),
        ring_dimension: matrix.ring_dimension(),
        modulus_profile: matrix.sis_modulus_profile(),
        bound: ScheduleSisBound::Linf(matrix.coeff_linf_bound()),
    }
}

fn open_occurrence(
    location: String,
    matrix: &crate::OpenCommitMatrixParams,
) -> ScheduleSisOccurrence {
    ScheduleSisOccurrence {
        location,
        role: ScheduleSisRole::Open,
        output_rank: matrix.output_rank(),
        input_width: matrix.input_width(),
        ring_dimension: matrix.ring_dimension(),
        modulus_profile: matrix.sis_modulus_profile(),
        bound: ScheduleSisBound::Linf(matrix.coeff_linf_bound()),
    }
}

fn compression_occurrence(location: String, map: CompressionMapPlan) -> ScheduleSisOccurrence {
    ScheduleSisOccurrence {
        location,
        role: ScheduleSisRole::Compression,
        output_rank: map.output_rank(),
        input_width: map.input_width(),
        ring_dimension: map.ring_dimension(),
        modulus_profile: map.modulus_profile(),
        bound: ScheduleSisBound::Linf(crate::sis::compression::COMPRESSION_SIS_COEFF_LINF_BOUND),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sis::{
        sis_l2_table_key_for_collision_sq, SisL2TableDigest, SisTableDigest, SisTableKey,
    };
    use crate::{PhysicalL2NormProofShape, DEFAULT_SIS_SECURITY_POLICY};

    #[test]
    fn inner_occurrence_preserves_the_euclidean_route() {
        let table_key = sis_l2_table_key_for_collision_sq(
            DEFAULT_SIS_SECURITY_POLICY,
            SisL2TableDigest::CURRENT,
            SisModulusProfileId::Q128Offset6A23801F,
            64,
            1u128 << 50,
        )
        .expect("generated L2 key");
        let matrix = InnerCommitMatrixParams::try_new_l2_with_min_rank(
            table_key,
            21,
            1u128 << 30,
            PhysicalL2NormProofShape::Direct {
                physical_response_len: 21 * 64,
            },
        )
        .expect("audited L2 matrix");

        for small_modulus in [SmallModulusInner::Refuse, SmallModulusInner::Omit] {
            let occurrence = inner_occurrence("test A".to_string(), &matrix, small_modulus)
                .expect("field matrix occurrence")
                .expect("a field matrix is reported under either treatment");
            assert_eq!(occurrence.role, ScheduleSisRole::Inner);
            assert_eq!(occurrence.bound, ScheduleSisBound::L2Squared(1u128 << 50));
            assert_eq!(occurrence.output_rank, matrix.output_rank());
            assert_eq!(occurrence.input_width, 21);
            assert_eq!(occurrence.ring_dimension, 64);
        }
    }

    #[test]
    fn small_modulus_inner_matrix_is_refused_or_omitted_and_never_reported() {
        // Built field by field: the route's admission is not what is tested.
        let matrix = InnerCommitMatrixParams {
            output_rank: 4,
            input_width: 4_096,
            security_route: InnerCommitSecurityRoute::LinfSmallModulus {
                key: SisTableKey {
                    policy: DEFAULT_SIS_SECURITY_POLICY,
                    table_digest: SisTableDigest::CURRENT,
                    modulus_profile: SisModulusProfileId::Q64Offset59,
                    role: SisMatrixRole::Inner,
                    ring_dimension: 512,
                    coeff_linf_bound: 835_380,
                },
                prime: SmallCommitPrime::try_new(8_404_993).expect("prime"),
            },
        };

        let error = inner_occurrence("test A".to_string(), &matrix, SmallModulusInner::Refuse)
            .expect_err("no occurrence describes a small-modulus matrix");
        assert!(
            error
                .to_string()
                .contains("a matrix modulo 8404993 has no SIS occurrence over a field profile"),
            "{error}"
        );
        assert_eq!(
            inner_occurrence("test A".to_string(), &matrix, SmallModulusInner::Omit)
                .expect("omitted, not refused"),
            None
        );
    }

    #[test]
    fn small_modulus_occurrence_carries_the_matrix_shape_and_its_cell() {
        let prime = SmallCommitPrime::try_new(8_404_993).expect("prime");
        let key = SisTableKey {
            policy: DEFAULT_SIS_SECURITY_POLICY,
            table_digest: SisTableDigest::CURRENT,
            modulus_profile: SisModulusProfileId::Q64Offset59,
            role: SisMatrixRole::Inner,
            ring_dimension: 512,
            coeff_linf_bound: 400_000,
        };
        // A rank above the cell's and a bound below the cell's cap: the
        // report keeps the matrix's own values beside the cell's.
        let matrix = InnerCommitMatrixParams {
            output_rank: 5,
            input_width: 1_024,
            security_route: InnerCommitSecurityRoute::LinfSmallModulus { key, prime },
        };
        let occurrence = small_modulus_inner_occurrence("test A".to_string(), &matrix)
            .expect("an admitted cell")
            .expect("a small-modulus matrix is reported");
        assert_eq!(
            occurrence,
            ScheduleSmallModulusOccurrence {
                location: "test A".to_string(),
                prime,
                ring_dimension: 512,
                output_rank: 5,
                input_width: 1_024,
                coeff_linf_bound: 400_000,
                cell_min_rank: 4,
                cell_coeff_linf_bound_cap: 507_780,
                cell_input_width: 1_024,
            }
        );

        // A shape outside the listed cells is refused, not reported without a
        // cell: a width no cell lists at this degree, and the width 1,024 at a
        // bound above its cap.
        let between = InnerCommitMatrixParams {
            input_width: 2_048,
            ..matrix
        };
        let above_cap = InnerCommitMatrixParams {
            security_route: InnerCommitSecurityRoute::LinfSmallModulus {
                key: SisTableKey {
                    coeff_linf_bound: 835_380,
                    ..key
                },
                prime,
            },
            ..matrix
        };
        for refused in [between, above_cap] {
            let error = small_modulus_inner_occurrence("test A".to_string(), &refused)
                .expect_err("no cell admits the shape");
            assert!(
                error
                    .to_string()
                    .contains("test A: no admitted small-modulus cell for modulus=8404993"),
                "{error}"
            );
        }
    }

    #[test]
    fn small_modulus_occurrence_is_absent_for_a_matrix_over_the_field() {
        let matrix = InnerCommitMatrixParams::new_unchecked(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            SisModulusProfileId::Q64Offset59,
            4,
            4_096,
            835_380,
            512,
        );
        assert_eq!(
            small_modulus_inner_occurrence("test A".to_string(), &matrix)
                .expect("a field matrix is not refused"),
            None
        );
    }
}
