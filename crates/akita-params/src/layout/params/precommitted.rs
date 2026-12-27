use std::sync::Mutex;

#[cfg(feature = "projected-l2")]
use akita_challenges::FoldChallengeSymmetry;
use akita_challenges::{FoldChallengeDistribution, FoldChallengeDrawDomain, FoldChallengeFamily};
use akita_error::AkitaError;

use crate::descriptor_bytes::push_usize;
use crate::schedule::GroupCommitPhaseParams;
use crate::sis::{
    balanced_digit_representable_bounds, num_digits_open, rounded_up_collision_bound,
    rounded_up_role_a_inf_norm, small_modulus_outer_depth, InnerCommitMatrixParams,
    InnerCommitModulus, InnerCommitSecurityRoute, SisL2TableDigest, SisMatrixRole,
    SisModulusProfileId, SisSecurityPolicyId, SisTableDigest,
};
use crate::{
    ChallengeFilter, CommitmentRingDims, DecompositionParams, FoldChallengeRule, SegmentBound,
};

/// Schedule-selected procedure for opening one committed group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum OpeningMethod {
    /// Open full A-ring partials with evaluation-trace weights.
    EvaluationTrace,
    /// Pack coefficients over the selected challenge subring.
    SubringCoefficientPacking {
        /// Dimension of the sparse fold-challenge subring.
        challenge_subring_dimension: usize,
    },
}

impl OpeningMethod {
    /// Whether this method uses extension-opening reduction for the field tower.
    #[must_use]
    pub const fn requires_extension_opening_reduction(self, extension_degree: usize) -> bool {
        matches!(self, Self::EvaluationTrace) && extension_degree > 1
    }

    pub(crate) fn append_descriptor_bytes(self, bytes: &mut Vec<u8>) {
        match self {
            Self::EvaluationTrace => bytes.push(0),
            Self::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => {
                bytes.push(1);
                push_usize(bytes, challenge_subring_dimension);
            }
        }
    }

    /// Physical base-field coefficient width opened by this method.
    pub fn physical_coefficient_width(
        self,
        extension_degree: usize,
        inner_ring_dimension: usize,
    ) -> Result<usize, AkitaError> {
        match self {
            Self::EvaluationTrace => Ok(inner_ring_dimension),
            Self::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => Ok(crate::SubringCoefficientPackingGeometry::try_new(
                extension_degree,
                inner_ring_dimension,
                challenge_subring_dimension,
            )?
            .partial_base_field_width()),
        }
    }
}

/// Ring-column width of one group's decomposed opening segment in the shared
/// D matrix.
///
/// EvaluationTrace decomposes a full A-ring partial. Coefficient packing
/// decomposes its `k * s` physical base-field coordinates instead. This is the
/// canonical sizing authority used by planners, artifact validation, and
/// authenticated schedule replay.
pub fn opening_d_segment_width(
    opening_method: OpeningMethod,
    extension_degree: usize,
    inner_ring_dimension: usize,
    opening_ring_dimension: usize,
    num_digits_open: usize,
    num_live_blocks: usize,
    num_claims: usize,
) -> Result<usize, AkitaError> {
    if opening_ring_dimension == 0 {
        return Err(AkitaError::InvalidSetup(
            "group D opening dimension must be nonzero".into(),
        ));
    }
    let physical_width =
        opening_method.physical_coefficient_width(extension_degree, inner_ring_dimension)?;
    let role_subcolumns = physical_width
        .checked_div(opening_ring_dimension)
        .filter(|_| physical_width.is_multiple_of(opening_ring_dimension))
        .ok_or_else(|| {
            AkitaError::InvalidSetup(
                "group opening width does not decompose into D-native subcolumns".into(),
            )
        })?;
    num_digits_open
        .checked_mul(num_live_blocks)
        .and_then(|width| width.checked_mul(num_claims))
        .and_then(|width| width.checked_mul(role_subcolumns))
        .ok_or_else(|| AkitaError::InvalidSetup("group D segment width overflow".into()))
}

/// Opening policy selected by the fold that consumes a committed group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GroupOpeningPlan {
    /// Procedure used to reduce and open the group's coefficients.
    pub opening_method: OpeningMethod,
    /// Sparse fold-challenge family certified for this group's A ring or subring.
    /// Extension seam: challenge selection for binary source groups
    /// tracked by <https://github.com/LayerZero-Labs/akita/issues/285>.
    pub fold_challenge_config: FoldChallengeDistribution,
    /// Opening basis used by the shared D matrix for fresh `e_hat` digits.
    pub log_basis_open: u32,
    /// Gadget decomposition depth for fresh `e_hat` values.
    pub num_digits_open: usize,
    /// Exact folded-witness digit depth selected by this schedule row.
    pub num_digits_fold: usize,
}

impl GroupOpeningPlan {
    /// Build the opening plan used by every schedule before subring packing.
    #[must_use]
    pub const fn evaluation_trace(
        fold_challenge_config: FoldChallengeDistribution,
        log_basis_open: u32,
        num_digits_open: usize,
        num_digits_fold: usize,
    ) -> Self {
        Self {
            opening_method: OpeningMethod::EvaluationTrace,
            fold_challenge_config,
            log_basis_open,
            num_digits_open,
            num_digits_fold,
        }
    }

    /// Canonical schedule descriptor for this consuming opening policy.
    #[must_use]
    pub fn canonical_descriptor_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.append_descriptor_bytes(&mut bytes);
        bytes
    }

    pub(crate) fn append_descriptor_bytes(self, bytes: &mut Vec<u8>) {
        self.opening_method.append_descriptor_bytes(bytes);
        crate::descriptor_bytes::push_u32(bytes, self.log_basis_open);
        super::append_schedule_sparse_challenge_descriptor_bytes(
            bytes,
            &self.fold_challenge_config,
        );
        push_usize(bytes, self.num_digits_open);
        push_usize(bytes, self.num_digits_fold);
    }
}

/// One commitment group taking part in one fold's opening batch.
///
/// Every group in a fold has this type: the final/new group, each precommitted
/// group, and the setup prefix. The fold owns the shared D matrix; a group owns
/// only its contribution of D digits, through `opening`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GroupOpenPhaseParams {
    /// Frozen commit-phase identity of this group.
    pub profile: GroupCommitPhaseParams,
    /// Opening policy owned by the fold that consumes this commitment.
    pub opening: GroupOpeningPlan,
    /// Active setup-weight support, in flat field coefficients.
    ///
    /// `Some` exactly when this group is the consuming fold's setup prefix.
    /// This is the sole record of that fact and the sole record of the length,
    /// so there is no second field to audit it against.
    pub setup_natural_len: Option<usize>,
}

/// Security and decomposition policy needed to admit a frozen precommit into
/// a grouped opening. Planner and runtime replay both use this exact context.
#[derive(Debug, Clone, Copy)]
pub struct PrecommittedGroupAdmissionPolicy {
    /// Field and signed-digit decomposition policy.
    pub decomposition: DecompositionParams,
    /// Bound policy used by the canonical SIS lookup.
    pub sis_security_policy: SisSecurityPolicyId,
    /// Digest binding the exact generated SIS table.
    pub sis_table_digest: SisTableDigest,
    /// Modulus family required for both frozen matrices.
    pub sis_modulus_profile: SisModulusProfileId,
    /// Number of equal-envelope folded responses retained by the consuming fold.
    /// This value prices the shared A rows and is owned by the consuming level;
    /// it is not copied into the frozen group's descriptor.
    pub num_response_chunks: usize,
}

impl GroupOpenPhaseParams {
    /// Registry identity for a prefix group; `None` for an ordinary group.
    ///
    /// `SetupPrefixSlotId` stays the runtime registry key. It is derived here
    /// rather than stored, which removes the third copy of a prefix's frozen
    /// commit-phase identity.
    #[must_use]
    pub fn slot_id(&self) -> Option<crate::SetupPrefixSlotId> {
        self.setup_natural_len
            .map(|natural_len| crate::SetupPrefixSlotId {
                natural_len,
                commitment_profile: self.profile,
            })
    }

    /// Full power-of-two flat coefficient length committed for this prefix.
    pub fn n_prefix(&self) -> Result<usize, AkitaError> {
        self.slot_id()
            .ok_or_else(|| AkitaError::InvalidSetup("group is not a setup prefix".to_string()))?
            .n_prefix()
    }

    /// Ring dimension used for the frozen setup-prefix commitment.
    #[must_use]
    pub fn d_setup(&self) -> usize {
        self.profile.inner.matrix.ring_dimension()
    }

    /// Canonical bytes for deterministic planner ordering and schedule identity.
    pub fn canonical_descriptor_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.append_descriptor_bytes(&mut bytes);
        bytes
    }

    /// Validate and materialize one ordinary frozen precommit at the
    /// batch-shared opening basis.
    pub fn admit(
        layout: GroupCommitPhaseParams,
        num_digits_fold: usize,
        policy: PrecommittedGroupAdmissionPolicy,
        opening_method: OpeningMethod,
        fold_challenge_config: FoldChallengeDistribution,
        log_basis_open: u32,
    ) -> Result<Self, AkitaError> {
        Self::admit_with_setup_natural_len(
            layout,
            None,
            num_digits_fold,
            policy,
            opening_method,
            fold_challenge_config,
            log_basis_open,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_with_setup_natural_len(
        layout: GroupCommitPhaseParams,
        setup_natural_len: Option<usize>,
        num_digits_fold: usize,
        policy: PrecommittedGroupAdmissionPolicy,
        opening_method: OpeningMethod,
        fold_challenge_config: FoldChallengeDistribution,
        log_basis_open: u32,
    ) -> Result<Self, AkitaError> {
        let commit_modulus = layout.inner.matrix.commit_modulus();
        if setup_natural_len.is_some() && commit_modulus.small_prime().is_some() {
            return Err(AkitaError::InvalidSetup(
                "a setup prefix cannot use a small-modulus inner matrix".into(),
            ));
        }
        if let Some(natural_len) = setup_natural_len {
            layout.validate(policy.decomposition.field_bits())?;
            layout.validate_setup_prefix_geometry(natural_len)?;
        } else {
            layout.validate_frozen_precommit(policy.decomposition.field_bits())?;
        }
        if layout.inner.matrix.sis_modulus_profile() != policy.sis_modulus_profile
            || layout.outer.matrix.sis_modulus_profile() != policy.sis_modulus_profile
        {
            return Err(AkitaError::InvalidSetup(
                "precommitted group modulus profile does not match admission policy".into(),
            ));
        }

        let outer_decomposition = DecompositionParams {
            log_basis: layout.outer.digits.log_basis,
            ..policy.decomposition
        };
        // The image of a field group is a field element; the image of a
        // small-modulus group is a centered residue of its prime, whose depth
        // follows from the prime and the frozen basis alone.
        let expected_outer_digits = match commit_modulus {
            InnerCommitModulus::Field => num_digits_open(outer_decomposition),
            InnerCommitModulus::SmallPrime(prime) => {
                small_modulus_outer_depth(prime, layout.outer.digits.log_basis)
            }
        };
        if expected_outer_digits != layout.outer.digits.num_digits {
            return Err(AkitaError::InvalidSetup(
                "precommitted outer digit depth does not match its frozen basis".into(),
            ));
        }
        let declared_b_bound = layout.outer.matrix.security_key().priced_bound();
        let frozen_b_bound = rounded_up_collision_bound(
            policy.sis_security_policy,
            policy.sis_table_digest,
            // A digit-range bound reads no Euclidean table.
            SisL2TableDigest::CURRENT,
            policy.sis_modulus_profile,
            SisMatrixRole::Outer,
            layout.outer.matrix.ring_dimension(),
            SegmentBound::DigitRange {
                log_basis: layout.outer.digits.log_basis,
            },
        )
        .ok_or_else(|| AkitaError::InvalidSetup("no precommitted B-role norm".into()))?;
        if !declared_b_bound.covers(frozen_b_bound) {
            return Err(AkitaError::InvalidSetup(
                "precommitted group B bound is below its frozen outer-basis requirement".into(),
            ));
        }
        if log_basis_open < layout.outer.digits.log_basis {
            return Err(AkitaError::InvalidSetup(
                "certified opening basis must dominate the precommitted outer basis".into(),
            ));
        }

        let opening_decomposition = DecompositionParams {
            log_basis: log_basis_open,
            ..policy.decomposition
        };
        let num_digits_open = num_digits_open(opening_decomposition);
        let required_a_bound = rounded_up_role_a_inf_norm(
            policy.sis_security_policy,
            policy.sis_table_digest,
            policy.sis_modulus_profile,
            layout.inner.matrix.ring_dimension(),
            log_basis_open,
            &fold_challenge_config,
            num_digits_fold,
            policy.num_response_chunks,
        )
        .ok_or_else(|| AkitaError::InvalidSetup("no precommitted A-role norm".into()))?;
        let declared_a_bound = layout.inner.matrix.coeff_linf_bound().ok_or_else(|| {
            AkitaError::InvalidSetup("precommitted A cannot use an L2 security route".into())
        })?;
        if required_a_bound > declared_a_bound {
            return Err(AkitaError::InvalidSetup(
                "precommitted A bound does not cover the certified opening basis".into(),
            ));
        }
        let required_b_bound = rounded_up_collision_bound(
            policy.sis_security_policy,
            policy.sis_table_digest,
            // A digit-range bound reads no Euclidean table.
            SisL2TableDigest::CURRENT,
            policy.sis_modulus_profile,
            SisMatrixRole::Outer,
            layout.outer.matrix.ring_dimension(),
            SegmentBound::DigitRange {
                log_basis: log_basis_open,
            },
        )
        .ok_or_else(|| AkitaError::InvalidSetup("no precommitted B-role norm".into()))?;
        if !declared_b_bound.covers(required_b_bound) {
            return Err(AkitaError::InvalidSetup(
                "precommitted B bound does not cover the certified opening basis".into(),
            ));
        }

        let params = Self {
            profile: layout,
            setup_natural_len,
            opening: GroupOpeningPlan {
                opening_method,
                fold_challenge_config,
                log_basis_open,
                num_digits_open,
                num_digits_fold,
            },
        };
        // For a small-modulus group: the prime has a transform at the inner
        // ring dimension, the outer depth is the depth of the prime, and the
        // inner rows cannot wrap the field at the computed quotient depth.
        // `None` for a field group.
        crate::IntegerQuotientRows::for_group(
            &params,
            params.profile.group.num_polynomials(),
            policy.num_response_chunks,
        )?;
        params.validate()?;
        Ok(params)
    }

    /// Worst-case L1 mass of this group's fold-round challenge.
    #[inline]
    #[must_use]
    pub fn challenge_l1_mass(&self) -> usize {
        self.opening.fold_challenge_config.l1_norm()
    }

    /// This group's A/B dimensions completed with the consuming level's shared
    /// D dimension.
    #[must_use]
    pub fn role_dims(&self, shared_opening_ring_dimension: usize) -> CommitmentRingDims {
        CommitmentRingDims {
            inner: self.profile.inner.matrix.ring_dimension(),
            outer: self.profile.outer.matrix.ring_dimension(),
            opening: shared_opening_ring_dimension,
        }
    }

    /// Validate role ownership and exact A/B widths for serialized group params.
    pub fn validate(&self) -> Result<(), AkitaError> {
        // Only complete values that passed every check enter this bounded cache.
        // Cache access failure repeats validation; it never grants admission.
        // The bound keeps arbitrary callers from growing the table.
        const MAX_VALIDATED: usize = 8;
        static VALIDATED: Mutex<[Option<GroupOpenPhaseParams>; MAX_VALIDATED]> =
            Mutex::new([None; MAX_VALIDATED]);
        if VALIDATED
            .try_lock()
            .ok()
            .is_some_and(|entries| entries.iter().flatten().any(|entry| entry == self))
        {
            return Ok(());
        }
        let field_bits = self.profile.inner.matrix.sis_modulus_profile().field_bits();
        self.profile.validate(field_bits)?;
        if let Some(natural_len) = self.setup_natural_len {
            self.profile.validate_setup_prefix_geometry(natural_len)?;
            if self
                .profile
                .inner
                .matrix
                .commit_modulus()
                .small_prime()
                .is_some()
            {
                return Err(AkitaError::InvalidSetup(
                    "a setup prefix cannot use a small-modulus inner matrix".into(),
                ));
            }
        }
        if self.opening.fold_challenge_config.weight() != 0 {
            let challenge_dimension = match self.opening.opening_method {
                OpeningMethod::EvaluationTrace => self.profile.inner.matrix.ring_dimension(),
                OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                } => challenge_subring_dimension,
            };
            self.opening
                .fold_challenge_config
                .validate_for_ring_dim(challenge_dimension)
                .map_err(|msg| AkitaError::InvalidSetup(msg.to_string()))?;
        }
        if self.opening.log_basis_open == 0
            || self.opening.num_digits_open == 0
            || self.opening.num_digits_fold == 0
        {
            return Err(AkitaError::InvalidSetup(
                "precommitted exact fold plan is missing or inconsistent".to_string(),
            ));
        }
        if self.opening.log_basis_open < self.profile.outer.digits.log_basis {
            return Err(AkitaError::InvalidSetup(
                "certified opening basis must dominate the precommitted outer basis".to_string(),
            ));
        }
        // A/B ring-dimension divisibility and exact physical widths (including
        // B randomness via `profile.derive_slice_geometry`) are already checked
        // by `self.profile.validate(field_bits)` above.
        if let Ok(mut entries) = VALIDATED.try_lock() {
            // A concurrent call may have stored an equal value since the lookup.
            if !entries.iter().flatten().any(|entry| entry == self) {
                if let Some(slot) = entries.iter_mut().find(|slot| slot.is_none()) {
                    *slot = Some(*self);
                }
            }
        }
        Ok(())
    }

    /// Width of this group's A matrix.
    #[inline]
    pub fn inner_width(&self) -> usize {
        self.profile.inner.matrix.input_width()
    }

    /// Width of this group's B matrix.
    #[inline]
    pub fn outer_width(&self) -> usize {
        self.profile.outer.matrix.input_width()
    }

    /// Width contribution to the consuming batch's shared D matrix
    /// (`w_hat_g` segment).
    ///
    /// Group metadata owns its A/B dimensions. The D role is batch-shared, so
    /// the caller supplies the consuming level's opening dimension.
    pub fn d_segment_width(
        &self,
        extension_degree: usize,
        opening_ring_dimension: usize,
    ) -> Result<usize, AkitaError> {
        opening_d_segment_width(
            self.opening.opening_method,
            extension_degree,
            self.profile.inner.matrix.ring_dimension(),
            opening_ring_dimension,
            self.opening.num_digits_open,
            self.profile.blocks.live_blocks,
            self.profile.group.num_polynomials(),
        )
    }

    pub(crate) fn append_descriptor_bytes(&self, bytes: &mut Vec<u8>) {
        self.profile.append_descriptor_bytes(bytes);
        self.opening.append_descriptor_bytes(bytes);
    }
}

impl GroupOpenPhaseParams {
    /// Logical B output rows after un-slicing the physical matrix.
    ///
    /// Mirrors the trait's default body.
    pub fn logical_b_rows_len(&self) -> Result<usize, AkitaError> {
        self.outer_slice_count()
            .logical_output_rows(self.b_rows_len())
    }
}

/// Commitment geometry and opening policy carried by one group.
///
/// These were the 22 methods of the deleted `LevelParamsLike` trait, which
/// existed only to let a caller treat a fold's final group and a precommitted
/// group uniformly without knowing which it held. Both are the same
/// type.
impl GroupOpenPhaseParams {
    #[inline]
    #[must_use]
    pub fn opening_method(&self) -> OpeningMethod {
        self.opening.opening_method
    }

    #[inline]
    #[must_use]
    pub fn inner_commit_matrix_params(&self) -> &InnerCommitMatrixParams {
        &self.profile.inner.matrix
    }

    /// Fold-challenge family this group draws under its opening method and
    /// certified A-security route. `rule` is the opening level's
    /// [`crate::CommittedGroupParams::fold_challenge_rule`].
    ///
    /// Transcript pricing and both fold draws read this one value, so the
    /// challenge set the proof of work is priced against is the set drawn.
    ///
    /// Extension seam: projected L2 norm check (#538). On a projected-L2
    /// level both branches draw under the level's [`ChallengeFilter`]. An
    /// evaluation-trace group of any other level keeps the selective-L2
    /// rule: it filters exactly when its A route is L2 and its family has a
    /// selective-L2 certificate row. A packed group whose A route is L2 needs
    /// `projected-l2`, without which a projected-L2 level's is unsupported and
    /// any other is invalid; off a projected-L2 level it draws its subring's
    /// certified filter whenever the table has one.
    /// `validate_level_opening_execution` refuses such a packed group off a
    /// projected-L2 level in every build, `projected-l2` included.
    ///
    /// A filtered draw of a projected-L2 level, on either branch, and a
    /// filtered packed draw are symmetrized by signed automorphisms
    /// (`FoldChallengeSymmetry::SignedAutomorphism`) for the norm check's
    /// response mean; a filtered evaluation-trace draw of any other level is
    /// not.
    pub fn fold_challenge_family(
        &self,
        rule: FoldChallengeRule,
    ) -> Result<FoldChallengeFamily, AkitaError> {
        let matrix = self.inner_commit_matrix_params();
        let d_a = matrix.ring_dimension();
        let config = self.fold_challenge_config();
        match self.opening_method() {
            OpeningMethod::EvaluationTrace => {
                let rejection = match rule {
                    FoldChallengeRule::ProjectedL2(filter) => filter.rejection(&config, d_a)?,
                    FoldChallengeRule::SelectiveL2 => {
                        matches!(matrix.security_route(), InnerCommitSecurityRoute::L2 { .. })
                            .then(|| config.operator_norm_rejection(d_a))
                            .flatten()
                    }
                };
                let family = FoldChallengeFamily::new(
                    FoldChallengeDrawDomain::EvaluationTrace,
                    d_a,
                    config,
                    rejection,
                )?;
                #[cfg(feature = "projected-l2")]
                if matches!(rule, FoldChallengeRule::ProjectedL2(_)) && family.rejection().is_some()
                {
                    return family.with_symmetry(FoldChallengeSymmetry::SignedAutomorphism);
                }
                Ok(family)
            }
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => {
                let rejection = match matrix.security_route() {
                    InnerCommitSecurityRoute::Linf(_)
                    | InnerCommitSecurityRoute::LinfSmallModulus { .. } => match rule {
                        FoldChallengeRule::ProjectedL2(ChallengeFilter::Certified) => {
                            return Err(AkitaError::InvalidSetup(
                                "a certified challenge filter on a packed group whose A route \
                                 is L-infinity"
                                    .into(),
                            ));
                        }
                        FoldChallengeRule::ProjectedL2(ChallengeFilter::Unfiltered)
                        | FoldChallengeRule::SelectiveL2 => None,
                    },
                    #[cfg(feature = "projected-l2")]
                    InnerCommitSecurityRoute::L2 { .. } => match rule {
                        FoldChallengeRule::ProjectedL2(filter) => {
                            filter.rejection(&config, challenge_subring_dimension)?
                        }
                        FoldChallengeRule::SelectiveL2 => {
                            config.projected_l2_operator_norm_rejection(challenge_subring_dimension)
                        }
                    },
                    #[cfg(not(feature = "projected-l2"))]
                    InnerCommitSecurityRoute::L2 { .. } => {
                        return Err(match rule {
                            FoldChallengeRule::ProjectedL2(_) => AkitaError::UnsupportedSchedule(
                                "projected L2 norm check requires the projected-l2 feature".into(),
                            ),
                            FoldChallengeRule::SelectiveL2 => AkitaError::InvalidSetup(
                                "coefficient packing requires an L-infinity A security route"
                                    .into(),
                            ),
                        });
                    }
                };
                let family = FoldChallengeFamily::new(
                    FoldChallengeDrawDomain::SubringCoefficientPacking {
                        challenge_subring_dimension,
                    },
                    challenge_subring_dimension,
                    config,
                    rejection,
                )?;
                #[cfg(feature = "projected-l2")]
                if family.rejection().is_some() {
                    return family.with_symmetry(FoldChallengeSymmetry::SignedAutomorphism);
                }
                Ok(family)
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn a_rows_len(&self) -> usize {
        self.profile.inner.matrix.output_rank()
    }

    #[inline]
    #[must_use]
    pub fn a_col_len(&self) -> usize {
        self.profile.inner.matrix.input_width()
    }

    #[inline]
    #[must_use]
    pub fn b_rows_len(&self) -> usize {
        self.profile.outer.matrix.output_rank()
    }

    #[inline]
    #[must_use]
    pub fn outer_slice_count(&self) -> crate::CommitmentSliceCount {
        self.profile.outer_slice_count
    }

    #[inline]
    #[must_use]
    pub fn b_col_len(&self) -> usize {
        self.profile.outer.matrix.input_width()
    }

    #[inline]
    #[must_use]
    pub fn num_live_ring_elements_per_claim(&self) -> usize {
        self.profile.blocks.live_ring_elements_per_claim
    }

    #[inline]
    #[must_use]
    pub fn num_positions_per_block(&self) -> usize {
        self.profile.blocks.positions_per_block
    }

    #[inline]
    #[must_use]
    pub fn num_live_blocks(&self) -> usize {
        self.profile.blocks.live_blocks
    }

    #[inline]
    #[must_use]
    pub fn fold_challenge_config(&self) -> FoldChallengeDistribution {
        self.opening.fold_challenge_config
    }

    #[inline]
    #[must_use]
    pub fn position_index_bits(&self) -> usize {
        self.profile.blocks().position_index_bits()
    }

    #[inline]
    #[must_use]
    pub fn block_index_bits(&self) -> usize {
        self.profile.blocks().block_index_bits()
    }

    #[inline]
    #[must_use]
    pub fn num_digits_inner(&self) -> usize {
        self.profile.inner.digits.num_digits
    }

    #[inline]
    #[must_use]
    pub fn num_digits_outer(&self) -> usize {
        self.profile.outer.digits.num_digits
    }

    #[inline]
    #[must_use]
    pub fn num_digits_open(&self) -> usize {
        self.opening.num_digits_open
    }

    #[inline]
    #[must_use]
    pub fn num_digits_fold(&self) -> usize {
        self.opening.num_digits_fold
    }

    #[inline]
    #[must_use]
    pub fn log_basis_outer(&self) -> u32 {
        self.profile.outer.digits.log_basis
    }

    #[inline]
    #[must_use]
    pub fn log_basis_inner(&self) -> u32 {
        self.profile.inner.digits.log_basis
    }

    #[inline]
    #[must_use]
    pub fn log_basis_open(&self) -> u32 {
        self.opening.log_basis_open
    }

    /// Largest negative magnitude and largest positive value of a fold
    /// response coefficient that the fold acceptance check admits: the
    /// balanced range of [`Self::num_digits_fold`] digits of the opening
    /// basis.
    #[must_use]
    pub fn fold_acceptance_digit_bounds(&self) -> (u128, u128) {
        balanced_digit_representable_bounds(self.log_basis_open(), self.num_digits_fold())
    }
}
