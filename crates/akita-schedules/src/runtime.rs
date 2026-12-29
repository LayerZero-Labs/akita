//! Planner-free runtime schedule expansion support.

use akita_error::AkitaError;
use akita_params::{
    CheckedFoldLevel, ChunkedWitnessCfg, CommittedGroupParams, DecompositionParams, FoldParams,
    FoldSchedule, FoldScheduleEstimate, FoldSuccessor, OpeningClaimsLayout, PlannedFoldSchedule,
    PolynomialGroupLayout, RingRole, SisModulusProfileId, SisSecurityPolicyId, TerminalFoldParams,
    TerminalResponseShape, WitnessLayout, MAX_I16_LOG_BASIS, MAX_I8_LOG_BASIS,
};
use std::sync::Arc;

/// Quantities materialized and checked by the current bounded planner cost model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannerCostModelId {
    /// Message payload, additive nonce maxima, and setup-envelope accounting.
    NoncePayloadAndSetupEnvelopeV2,
}

/// Offline response-energy model used to admit selective L2 candidates. The
/// value also decides whether a source moment may lower the fold digit count
/// of a recursive level on the Linf route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectiveL2ResponseModelId {
    /// Do not derive modeled L2 caps.
    Disabled,
    /// Typed Z/E/T/R/compression moment propagation with extension tensor
    /// packing and a Markov-backed grinding cap.
    TypedProtocolMomentsV1,
    /// `TypedProtocolMomentsV1` with one use of the source moment removed: on
    /// the Linf route, the source group of a recursive level takes the fold
    /// digit count of the universal fold policy
    /// (`BalancedSignedDigitFoldPolicy::universal`) and never a lower count
    /// from the source moment.
    ///
    /// Source moments are still propagated, and they still size the
    /// following. The Euclidean inner matrix of every selective L2 candidate
    /// is derived from the energy cap of the moment and from a fold digit
    /// count that the moment may lower. The Linf cap of a direct terminal
    /// response is the smaller of the cap of the moment, when it gives one,
    /// and the certified cap, and a terminal L2 inner matrix is derived from
    /// the energy cap of the moment. A schedule planned under this value
    /// therefore still depends on the moment model. A setup-prefix group
    /// keeps the cap of its own uniform-field moment and the root is sized
    /// without a modeled cap, both independently of this value.
    ///
    /// The set of selective L2 candidates can differ from that under
    /// `TypedProtocolMomentsV1`. The candidates are seeded by the splits of
    /// the Linf candidates of the search, which here have the universal
    /// count, and an unguided search keeps one only when its inner rank is
    /// below that of the Linf core sized with the moment, which here need not
    /// be an offered Linf candidate.
    TypedProtocolMomentsUniversalLinfFoldDigitsV1,
}

impl SelectiveL2ResponseModelId {
    /// Stable identity tag.
    pub const fn tag(self) -> u32 {
        match self {
            Self::Disabled => 0,
            Self::TypedProtocolMomentsV1 => 1,
            Self::TypedProtocolMomentsUniversalLinfFoldDigitsV1 => 2,
        }
    }

    /// Stable identity name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::TypedProtocolMomentsV1 => "TypedProtocolMomentsV1",
            Self::TypedProtocolMomentsUniversalLinfFoldDigitsV1 => {
                "TypedProtocolMomentsUniversalLinfFoldDigitsV1"
            }
        }
    }

    /// Whether source moments are propagated and selective L2 candidates
    /// are derived from them.
    pub(crate) const fn propagates_source_moments(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::TypedProtocolMomentsV1 => true,
            Self::TypedProtocolMomentsUniversalLinfFoldDigitsV1 => true,
        }
    }

    /// Whether a source moment may lower the fold digit count of the source
    /// group of a recursive level on the Linf route below the count of the
    /// universal fold policy.
    pub(crate) const fn models_recursive_linf_fold_digits(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::TypedProtocolMomentsV1 => true,
            Self::TypedProtocolMomentsUniversalLinfFoldDigitsV1 => false,
        }
    }
}

impl PlannerCostModelId {
    /// Stable identity tag.
    pub const fn tag(self) -> u32 {
        match self {
            Self::NoncePayloadAndSetupEnvelopeV2 => 2,
        }
    }

    /// Stable identity name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::NoncePayloadAndSetupEnvelopeV2 => "NativeNoncePayloadAndSetupEnvelopeV2",
        }
    }
}

/// Deterministic schedule-selection policy bound into trusted catalog artifacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionPolicyId {
    /// Pick first direct setup, exact additive cost, proof bytes, total setup,
    /// root output witness, then descriptor.
    MinFirstDirectSetupThenExactProofAndWorkV5,
    /// Pick power-of-two setup-envelope capacity, first direct setup, exact
    /// additive cost, proof bytes, first direct output witness, then descriptor.
    MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6,
}

impl SelectionPolicyId {
    /// Canonical selection objective for one schedule policy shape.
    pub fn for_policy(recursive_setup_planning: bool) -> Self {
        if recursive_setup_planning {
            Self::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
        } else {
            Self::MinFirstDirectSetupThenExactProofAndWorkV5
        }
    }

    /// Stable identity tag.
    pub const fn tag(self) -> u32 {
        match self {
            Self::MinFirstDirectSetupThenExactProofAndWorkV5 => 14,
            Self::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6 => 15,
            // Tags 1 and 2 belong to the descriptor-only predecessors. Tag 3
            // belonged to the retired setup-envelope-first policy. Tags 4--6
            // selected proof bytes; tags 7--9 used rounded work cost,
            // and tags 10--12 did not price direct verifier setup scans.
            // Tag 13 belonged to the retired proof-and-work-first objective.
            // Never reuse an objective tag: trusted catalog admission depends on it.
        }
    }

    /// Stable identity name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::MinFirstDirectSetupThenExactProofAndWorkV5 => {
                "MinFirstDirectSetupThenExactProofAndWorkV5"
            }
            Self::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6 => {
                "MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6"
            }
        }
    }
}

/// Catalog-bound recursive split traversal policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecursiveSplitSearchPolicy {
    /// Traverse every feasible recursive witness split.
    Exhaustive,
    /// Search the two extremes and a fixed radius-two balance window for
    /// states above twelve reduced variables.
    BoundedBalancedExtremesV1,
}

impl RecursiveSplitSearchPolicy {
    pub const fn tag(self) -> u32 {
        match self {
            Self::Exhaustive => 1,
            Self::BoundedBalancedExtremesV1 => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Exhaustive => "Exhaustive",
            Self::BoundedBalancedExtremesV1 => "BoundedBalancedExtremesV1",
        }
    }
}

/// Catalog-bound search policy for recursive setup-offload edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecursiveSetupSearchPolicy {
    /// Consider an offloaded child at every admissible producer level.
    Exhaustive,
    /// Consider offloaded children produced by the root or its direct child.
    ///
    /// This bounds production catalog generation without changing direct-edge
    /// traversal. It is an explicit search-domain choice, not a dominance
    /// claim about deeper offload points.
    RootAndFirstChildV1,
}

impl RecursiveSetupSearchPolicy {
    pub const fn tag(self) -> u32 {
        match self {
            Self::Exhaustive => 1,
            Self::RootAndFirstChildV1 => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Exhaustive => "Exhaustive",
            Self::RootAndFirstChildV1 => "RootAndFirstChildV1",
        }
    }

    /// Whether search admits an offloaded edge produced at `level`.
    pub const fn admits_offloaded_edge_at(self, level: usize) -> bool {
        match self {
            Self::Exhaustive => true,
            Self::RootAndFirstChildV1 => level <= 1,
        }
    }
}

/// Catalog-bound ring-dimension schedule policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingDimensionSchedule {
    /// Search exact A/B/D tuples over this bounded prefix.
    pub num_search_levels: usize,
    /// Later folds choose a monotone sequence from this equal-role domain;
    /// B and D may instead keep a narrow dimension of their own domain
    /// ([`akita_params::sis::is_narrow_outer_opening_dimension`]).
    pub suffix_dimensions: &'static [usize],
    pub potential_a_dimensions: &'static [usize],
    pub potential_b_dimensions: &'static [usize],
    pub potential_d_dimensions: &'static [usize],
}

impl RingDimensionSchedule {
    /// Extension seam: projected L2 norm check (#538).
    ///
    /// The SIS table that prices every key of a schedule over these domains.
    /// A policy must carry it (`validate_policy`).
    #[must_use]
    pub fn sis_table_digest(&self) -> akita_params::SisTableDigest {
        akita_params::SisTableDigest::for_outer_opening_dimensions(
            self.potential_b_dimensions
                .iter()
                .chain(self.potential_d_dimensions)
                .copied(),
        )
    }
}

/// Number of leading fold levels covered by the audited adaptive search.
pub const ADAPTIVE_SEARCH_LEVELS: usize = 2;

/// Runtime schedule validation policy.
///
/// The compatibility name stays `PlannerPolicy` during the migration because
/// trusted catalog identities already embed these fields. Runtime code must
/// only use this as validation policy; search remains in `akita-planner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannerPolicy {
    pub cost_model: PlannerCostModelId,
    pub selective_l2_response_model: SelectiveL2ResponseModelId,
    pub selection_policy: SelectionPolicyId,
    pub recursive_split_search_policy: RecursiveSplitSearchPolicy,
    pub recursive_setup_search_policy: RecursiveSetupSearchPolicy,
    /// Optional host admission budget for materialized setup field elements.
    /// `None` leaves the deterministic public stream uncapped by protocol policy.
    pub setup_field_budget: Option<usize>,
    pub min_offloaded_witness_contraction: usize,
    /// Bounded adaptive ring-dimension search and suffix domains.
    pub ring_dimension_schedule: RingDimensionSchedule,
    pub decomposition: DecompositionParams,
    pub sis_modulus_profile: SisModulusProfileId,
    pub sis_security_policy: SisSecurityPolicyId,
    pub sis_table_digest: akita_params::SisTableDigest,
    pub sis_l2_table_digest: akita_params::SisL2TableDigest,
    pub claim_ext_degree: usize,
    pub chal_ext_degree: usize,
    /// Inclusive A/source decomposition basis domain at every level.
    pub inner_basis_range: (u32, u32),
    /// Inclusive B/D opening and folded-response basis domain.
    pub opening_basis_range: (u32, u32),
    pub witness_chunk: ChunkedWitnessCfg,
    pub recursive_setup_planning: bool,
    /// Extension seam: projected L2 norm check (#538). How the planner encodes
    /// the direct terminal response; schedule validation recomputes the
    /// encoding it fixes.
    pub terminal_response_policy: akita_params::TerminalResponsePolicyId,
    /// Extension seam: projected L2 norm check (#538). Where the planner
    /// places a projected-L2 level; `None` places none.
    pub projected_l2: Option<akita_params::ProjectedL2Placement>,
}

impl PlannerPolicy {
    /// Number of physical witness chunks active at one fold level.
    pub const fn chunks_at_level(&self, fold_level: usize) -> usize {
        if self.witness_chunk.uses_multi_chunk()
            && fold_level < self.witness_chunk.num_activated_levels
        {
            self.witness_chunk.num_chunks
        } else {
            1
        }
    }

    /// Canonical geometry stored in the row at this fold level.
    pub const fn witness_chunk_at_level(&self, fold_level: usize) -> ChunkedWitnessCfg {
        if self.chunks_at_level(fold_level) > 1 {
            self.witness_chunk
        } else {
            ChunkedWitnessCfg::default_non_chunked()
        }
    }

    /// Whether this family opts into the typed suffix response model.
    pub fn selective_l2_response_model_enabled(&self) -> bool {
        self.selective_l2_response_model.propagates_source_moments()
    }

    /// Whether the typed response model may lower the fold digit count of
    /// the source group of a recursive level on the Linf route. When false,
    /// that count is the count of the universal fold policy.
    pub fn models_recursive_linf_fold_digits(&self) -> bool {
        self.selective_l2_response_model
            .models_recursive_linf_fold_digits()
    }

    /// Validate extension-field geometry and return the challenge-field width.
    ///
    /// The checked conversion and multiplication keep malformed custom policy
    /// values from truncating or overflowing in verifier-reachable pricing.
    pub fn challenge_field_bits(&self) -> Result<u32, AkitaError> {
        for (name, degree) in [
            ("claim extension degree", self.claim_ext_degree),
            ("challenge extension degree", self.chal_ext_degree),
        ] {
            if degree == 0 || !degree.is_power_of_two() {
                return Err(AkitaError::InvalidSetup(format!(
                    "{name} must be a nonzero power of two, got {degree}"
                )));
            }
        }
        let challenge_degree = u32::try_from(self.chal_ext_degree).map_err(|_| {
            AkitaError::InvalidSetup(format!(
                "challenge extension degree {} exceeds u32",
                self.chal_ext_degree
            ))
        })?;
        self.decomposition
            .field_bits()
            .checked_mul(challenge_degree)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("challenge field bit width overflow".to_string())
            })
    }

    /// Exact challenge-field order used by transcript grinding plans.
    pub fn transcript_grinding_order(
        &self,
    ) -> Result<akita_params::ChallengeFieldOrder, AkitaError> {
        akita_params::ChallengeFieldOrder::from_field(
            self.decomposition.field_bits(),
            self.chal_ext_degree,
            self.sis_modulus_profile.modulus(),
        )
    }
}

/// Suffix-DP depth cap shared by planner search and runtime policy validation.
pub const MAX_RECURSION_DEPTH: usize = 12;
/// Validate runtime policy values used by schedule expansion and validation.
pub fn validate_policy(policy: &PlannerPolicy) -> Result<(), AkitaError> {
    policy.challenge_field_bits()?;
    // The same check descriptor deserialization applies, so a policy reaching the
    // planner or the runtime row audit cannot carry a basis or committed-source
    // bound the digit math is unable to represent. Defense in depth: a schedule
    // resolved from an in-process policy never passes through `SetupSection`.
    policy.decomposition.validate()?;
    if !akita_params::sis::SUPPORTED_SIS_SECURITY_POLICIES.contains(&policy.sis_security_policy) {
        return Err(AkitaError::InvalidSetup(format!(
            "unsupported SIS security policy {:?}",
            policy.sis_security_policy
        )));
    }
    validate_ring_dimension_schedule(policy)?;
    policy.terminal_response_policy.validate()?;
    if let Some(placement) = policy.projected_l2 {
        placement.validate(policy.sis_modulus_profile, policy.sis_table_digest)?;
    }
    let expected_selection_policy = SelectionPolicyId::for_policy(policy.recursive_setup_planning);
    if policy.selection_policy != expected_selection_policy {
        return Err(AkitaError::InvalidSetup(
            "schedule selection policy disagrees with the schedule mode".to_string(),
        ));
    }
    if policy.setup_field_budget == Some(0) {
        return Err(AkitaError::InvalidSetup(
            "explicit setup field budget must be positive".to_string(),
        ));
    }
    if policy.min_offloaded_witness_contraction == 0 {
        return Err(AkitaError::InvalidSetup(
            "minimum offloaded witness contraction must be positive".to_string(),
        ));
    }
    if policy.selective_l2_response_model_enabled()
        && policy.sis_l2_table_digest != akita_params::SisL2TableDigest::CURRENT
    {
        return Err(AkitaError::InvalidSetup(
            "selective L2 planning requires the current audited Euclidean table".into(),
        ));
    }
    for (label, (min, max), supported_max) in [
        ("opening", policy.opening_basis_range, MAX_I8_LOG_BASIS),
        ("inner", policy.inner_basis_range, MAX_I16_LOG_BASIS),
    ] {
        if min == 0 || min > max || max > supported_max {
            return Err(AkitaError::InvalidSetup(format!(
                "{label} basis range [{min}, {max}] is outside 1..={supported_max}"
            )));
        }
    }
    policy.witness_chunk.validate()?;
    if policy.witness_chunk.num_activated_levels > MAX_RECURSION_DEPTH {
        return Err(AkitaError::InvalidSetup(format!(
            "num_activated_levels={} exceeds the schedule recursion cap {MAX_RECURSION_DEPTH}",
            policy.witness_chunk.num_activated_levels
        )));
    }
    Ok(())
}

fn validate_ring_dimension_schedule(policy: &PlannerPolicy) -> Result<(), AkitaError> {
    let RingDimensionSchedule {
        num_search_levels,
        suffix_dimensions,
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
    } = policy.ring_dimension_schedule;
    if num_search_levels != ADAPTIVE_SEARCH_LEVELS {
        return Err(AkitaError::InvalidSetup(format!(
            "adaptive search currently requires exactly {ADAPTIVE_SEARCH_LEVELS} levels, got {num_search_levels}"
        )));
    }
    validate_dimension_list(policy, RingRole::Inner, suffix_dimensions)?;
    for (role, dimensions) in [
        (RingRole::Inner, potential_a_dimensions),
        (RingRole::Outer, potential_b_dimensions),
        (RingRole::Opening, potential_d_dimensions),
    ] {
        validate_dimension_list(policy, role, dimensions)?;
        for &suffix_dimension in suffix_dimensions {
            if !dimensions.contains(&suffix_dimension) {
                return Err(AkitaError::InvalidSetup(format!(
                    "adaptive {} domain must contain suffix D{suffix_dimension}",
                    role_name(role)
                )));
            }
        }
        let minimum_suffix_dimension = suffix_dimensions[0];
        // Extension seam: projected L2 norm check (#538). Narrow B and D
        // dimensions sit below the suffix domain.
        if dimensions.iter().any(|&d| {
            d < minimum_suffix_dimension
                && (role == RingRole::Inner
                    || !akita_params::sis::is_narrow_outer_opening_dimension(d))
        }) {
            return Err(AkitaError::InvalidSetup(format!(
                "adaptive {} dimensions must be at least minimum suffix D{minimum_suffix_dimension}",
                role_name(role)
            )));
        }
    }
    if policy.sis_table_digest != policy.ring_dimension_schedule.sis_table_digest() {
        return Err(AkitaError::InvalidSetup(
            "SIS table digest does not match the outer and opening ring dimension domains".into(),
        ));
    }
    Ok(())
}

fn role_name(role: RingRole) -> &'static str {
    match role {
        RingRole::Inner => "A",
        RingRole::Outer => "B",
        RingRole::Opening => "D",
    }
}

fn sis_role(role: RingRole) -> akita_params::SisMatrixRole {
    match role {
        RingRole::Inner => akita_params::SisMatrixRole::Inner,
        RingRole::Outer => akita_params::SisMatrixRole::Outer,
        RingRole::Opening => akita_params::SisMatrixRole::Open,
    }
}

fn validate_scheduled_dimension(
    policy: &PlannerPolicy,
    role: RingRole,
    dimension: usize,
) -> Result<(), AkitaError> {
    let tier = akita_params::protocol_dispatch_tier_for_sis_profile(policy.sis_modulus_profile);
    if !akita_params::dispatch::role_dim_supported_for_tier(tier, role, dimension) {
        return Err(AkitaError::InvalidSetup(format!(
            "scheduled {} dimension D{dimension} is unsupported by the {:?} protocol dispatch",
            role_name(role),
            policy.sis_modulus_profile
        )));
    }
    let dimension_u32 = u32::try_from(dimension).map_err(|_| {
        AkitaError::InvalidSetup(format!(
            "scheduled {} dimension D{dimension} exceeds u32",
            role_name(role)
        ))
    })?;
    if !akita_params::sis::sis_role_dimension_supported(
        sis_role(role),
        policy.sis_modulus_profile,
        dimension_u32,
    ) {
        return Err(AkitaError::InvalidSetup(format!(
            "scheduled {} dimension D{dimension} has no SIS security-table coverage for {:?}",
            role_name(role),
            policy.sis_modulus_profile
        )));
    }
    if role == RingRole::Inner && !akita_params::SUPPORTED_CHALLENGE_RING_DIMS.contains(&dimension)
    {
        return Err(AkitaError::InvalidSetup(format!(
            "scheduled A dimension D{dimension} has no production fold-challenge configuration"
        )));
    }
    Ok(())
}

fn validate_dimension_list(
    policy: &PlannerPolicy,
    role: RingRole,
    dimensions: &[usize],
) -> Result<(), AkitaError> {
    if dimensions.is_empty() {
        return Err(AkitaError::InvalidSetup(format!(
            "adaptive {} domain must be nonempty",
            role_name(role)
        )));
    }
    for (index, &dimension) in dimensions.iter().enumerate() {
        validate_scheduled_dimension(policy, role, dimension)?;
        if index > 0 && dimensions[index - 1] >= dimension {
            return Err(AkitaError::InvalidSetup(format!(
                "adaptive {} domain must be strictly sorted and duplicate-free",
                role_name(role)
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
/// One fully priced non-terminal fold awaiting schedule materialization.
pub struct CandidateFoldStep {
    pub params: Arc<CommittedGroupParams>,
    pub input_witness_len: usize,
    pub output_witness_len: usize,
    pub estimated_direct_payload_bytes: usize,
    pub estimated_stage3_payload_bytes: usize,
}

#[derive(Clone, Debug)]
/// Fully priced terminal response awaiting schedule materialization.
pub struct CandidateTerminalResponse {
    pub params: akita_params::TerminalFoldParams,
    /// [`akita_params::FoldChallengeCost::terminal`] of `params`, priced once
    /// for every planner edge that ends in this terminal.
    pub fold_cost: akita_params::FoldChallengeCost,
    pub input_witness_len: usize,
    pub estimated_direct_payload_bytes: usize,
    pub response_shape: TerminalResponseShape,
    pub estimated_payload_bytes: usize,
}

/// Cached planner costs checked against the materialized schedule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateMaterializationCost {
    pub proof_bytes: usize,
    pub grinding: akita_params::TranscriptGrindingCost,
    pub num_setup_field_elements: usize,
    pub first_direct_setup_field_len: Option<usize>,
}

/// Exact Stage-3 payload induced when `successor` consumes a setup prefix.
pub fn stage3_payload_bytes_for_successor(
    policy: &PlannerPolicy,
    successor: FoldSuccessor<'_>,
) -> Result<usize, AkitaError> {
    let Some(prefix) = (match successor {
        FoldSuccessor::Recursive(params) => params.setup_prefix(),
        FoldSuccessor::Terminal(_) => None,
    }) else {
        return Ok(usize::default());
    };
    let n_prefix = prefix.n_prefix()?;
    if prefix.d_setup() == 0 || !n_prefix.is_multiple_of(prefix.d_setup()) {
        return Err(AkitaError::InvalidSetup(
            "setup-prefix field length does not align with its ring dimension".to_string(),
        ));
    }
    let challenge_field_bits = policy.challenge_field_bits()?;
    Ok(akita_params::proof_size::stage3_setup_product_bytes(
        challenge_field_bits,
        prefix.d_setup(),
        n_prefix / prefix.d_setup(),
    ))
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NonterminalLevelPayloadBytes {
    pub direct: usize,
    pub stage3: usize,
    pub relation_geometry: akita_params::RelationAddressGeometry,
}

/// The relation geometry at which [`nonterminal_level_payload_bytes`]
/// derives the proof shape of the fold `params` before `successor`.
#[doc(hidden)]
pub fn nonterminal_level_relation_geometry(
    policy: &PlannerPolicy,
    params: &CommittedGroupParams,
    opening_layout: &OpeningClaimsLayout,
    successor: FoldSuccessor<'_>,
    output_witness_len: usize,
) -> Result<akita_params::RelationAddressGeometry, AkitaError> {
    params.relation_address_geometry(
        opening_layout,
        policy.claim_ext_degree,
        successor.ring_dimension(),
        output_witness_len,
    )
}

/// The payload of the fold `params`, checked as a level under
/// `opening_layout` ([`CheckedFoldLevel::new`]) as `checked_level`, before
/// `successor`.
#[doc(hidden)]
pub fn nonterminal_level_payload_bytes(
    policy: &PlannerPolicy,
    params: &CommittedGroupParams,
    checked_level: &CheckedFoldLevel,
    opening_layout: &OpeningClaimsLayout,
    successor: FoldSuccessor<'_>,
    output_witness_len: usize,
) -> Result<NonterminalLevelPayloadBytes, AkitaError> {
    let challenge_field_bits = policy.challenge_field_bits()?;
    let next_outer_payload = match successor {
        FoldSuccessor::Recursive(params) => Some(params),
        FoldSuccessor::Terminal(_) => None,
    };
    let relation_geometry = nonterminal_level_relation_geometry(
        policy,
        params,
        opening_layout,
        successor,
        output_witness_len,
    )?;
    let direct = checked_level
        .proof_shape(relation_geometry, next_outer_payload)?
        .encoded_len(policy.decomposition.field_bits(), challenge_field_bits)?;
    let eor = if matches!(
        params.opening_method(),
        akita_params::OpeningMethod::EvaluationTrace
    ) {
        let opening_shape = opening_layout.aggregate_polynomial_group_layout()?;
        akita_params::extension_opening_reduction_level_bytes(
            challenge_field_bits,
            policy.claim_ext_degree,
            opening_shape,
        )?
    } else {
        0
    };
    let direct = direct
        .checked_add(eor)
        .ok_or_else(|| AkitaError::InvalidSetup("level proof payload size overflow".into()))?;
    Ok(NonterminalLevelPayloadBytes {
        direct,
        stage3: stage3_payload_bytes_for_successor(policy, successor)?,
        relation_geometry,
    })
}

/// Payload of a schedule's nonterminal folds, as [`walk_nonterminal_levels`]
/// prices them.
pub(crate) struct NonterminalWalk {
    /// Direct and Stage 3 payload bytes of every nonterminal fold.
    pub(crate) payload_bytes: usize,
    /// Relation-point rounds of the last nonterminal fold, which the terminal
    /// fold opens.
    pub(crate) last_rounds: usize,
    /// Extension seam: projected L2 norm check (#538). `E_w` of the last
    /// nonterminal fold at the opening layout of this walk
    /// ([`ProjectedWitnessEnergies::witness`](akita_params::ProjectedWitnessEnergies::witness)),
    /// when it is a projected-L2 level.
    pub(crate) last_witness_energy: Option<u128>,
    /// Extension seam: projected L2 norm check (#538). `E_h` of each
    /// nonterminal fold, the root first, at the opening layout of this walk
    /// ([`ProjectedWitnessEnergies::honest`](akita_params::ProjectedWitnessEnergies::honest)),
    /// for each projected-L2 level.
    pub(crate) honest_witness_energies: Vec<Option<u128>>,
}

/// Derive and price every nonterminal fold of `schedule` in order, from the
/// root's opening layout `root_layout`. Each fold's shape reads its
/// schedule predecessor ([`FoldSchedule::fold_predecessor`]) and successor, so
/// runtime sizing and trusted admission derive the same shapes.
pub(crate) fn walk_nonterminal_levels(
    schedule: &FoldSchedule,
    policy: &PlannerPolicy,
    root_layout: OpeningClaimsLayout,
) -> Result<NonterminalWalk, AkitaError> {
    let mut payload_bytes = 0usize;
    let mut opening_layout = root_layout;
    let mut last_rounds = None;
    let mut last_witness_energy = None;
    let mut honest_witness_energies = Vec::with_capacity(schedule.recursive_folds.len() + 1);
    for level in 0..=schedule.recursive_folds.len() {
        let (params, output_witness_len) = match level.checked_sub(1) {
            None => (&schedule.root.params, schedule.root.output_witness_len),
            Some(index) => {
                let fold = schedule.recursive_folds.get(index).ok_or_else(|| {
                    AkitaError::InvalidSetup("recursive fold index is out of range".into())
                })?;
                (&fold.params, fold.output_witness_len)
            }
        };
        if let Some(rounds) = last_rounds {
            opening_layout =
                params.opening_layout_for_final_group(PolynomialGroupLayout::singleton(rounds))?;
        }
        let successor = schedule.recursive_folds.get(level).map_or_else(
            || FoldSuccessor::Terminal(&schedule.terminal),
            |fold| FoldSuccessor::Recursive(&fold.params),
        );
        let checked_level = CheckedFoldLevel::new(
            params,
            &opening_layout,
            policy.claim_ext_degree,
            schedule.fold_predecessor(level)?,
        )?;
        let payload = nonterminal_level_payload_bytes(
            policy,
            params,
            &checked_level,
            &opening_layout,
            successor,
            output_witness_len,
        )?;
        let energies = checked_level.projected_witness_energies();
        if level == schedule.recursive_folds.len() {
            last_witness_energy = energies.map(|energies| energies.witness);
        }
        honest_witness_energies.push(energies.map(|energies| energies.honest));
        last_rounds = Some(payload.relation_geometry.relation_point_variable_count());
        payload_bytes = payload_bytes
            .checked_add(payload.direct)
            .and_then(|value| value.checked_add(payload.stage3))
            .ok_or_else(|| AkitaError::InvalidSetup("proof payload size overflow".into()))?;
    }
    Ok(NonterminalWalk {
        payload_bytes,
        last_rounds: last_rounds.ok_or_else(|| {
            AkitaError::InvalidSetup(
                "terminal proof is missing predecessor relation geometry".into(),
            )
        })?,
        last_witness_energy,
        honest_witness_energies,
    })
}

struct ExpandedScheduleProofComponents {
    fixed_bytes: usize,
    terminal_planner_bytes: usize,
    terminal_max_bytes: usize,
    nonce_max_bytes: usize,
}

fn expanded_schedule_proof_components(
    key: &akita_params::ScheduleLookupKey,
    schedule: &FoldSchedule,
    policy: &PlannerPolicy,
) -> Result<ExpandedScheduleProofComponents, AkitaError> {
    let field_bits = policy.decomposition.field_bits();
    key.validate(field_bits)?;
    schedule.validate_structure()?;
    let walk = walk_nonterminal_levels(schedule, policy, key.opening_layout()?)?;
    let terminal_eor = akita_params::extension_opening_reduction_level_bytes(
        policy.challenge_field_bits()?,
        policy.claim_ext_degree,
        PolynomialGroupLayout::singleton(walk.last_rounds),
    )?;
    let terminal_planner_bytes = akita_params::terminal_response_planner_bytes(
        field_bits,
        &schedule.terminal.response_shape,
        schedule.terminal.response_l2_sq_cap(),
    )?;
    let terminal_max_bytes =
        akita_params::terminal_response_max_bytes(field_bits, &schedule.terminal.response_shape)?;
    let grinding_plan = akita_params::derive_transcript_grinding_plan_from_public_shape(
        schedule,
        &key.opening_layout()?,
        policy.transcript_grinding_order()?,
        policy.claim_ext_degree,
        None,
    )?;
    let fixed_bytes = walk
        .payload_bytes
        .checked_add(terminal_eor)
        .ok_or_else(|| AkitaError::InvalidSetup("proof payload size overflow".into()))?;
    Ok(ExpandedScheduleProofComponents {
        fixed_bytes,
        terminal_planner_bytes,
        terminal_max_bytes,
        nonce_max_bytes: grinding_plan.nonce_max_bytes(),
    })
}

/// Recompute the native schedule-selection estimate for one expanded schedule.
///
/// The objective uses additive per-message canonical nonce maxima and the
/// planner's terminal-response estimate. It is not a parser bound.
pub fn expanded_schedule_proof_estimate_bytes(
    key: &akita_params::ScheduleLookupKey,
    schedule: &FoldSchedule,
    policy: &PlannerPolicy,
) -> Result<usize, AkitaError> {
    let components = expanded_schedule_proof_components(key, schedule, policy)?;
    components
        .fixed_bytes
        .checked_add(components.terminal_planner_bytes)
        .and_then(|value| value.checked_add(components.nonce_max_bytes))
        .ok_or_else(|| AkitaError::InvalidSetup("proof payload size overflow".into()))
}

/// Conservative byte bound for the canonical Spongefish proof stream.
///
/// Unlike the schedule-selection estimate, this uses every inline nonce's
/// maximum canonical LEB128 width and the scheduled terminal response cap.
pub fn expanded_schedule_proof_bound(
    key: &akita_params::ScheduleLookupKey,
    schedule: &FoldSchedule,
    policy: &PlannerPolicy,
) -> Result<usize, AkitaError> {
    let components = expanded_schedule_proof_components(key, schedule, policy)?;
    components
        .fixed_bytes
        .checked_add(components.terminal_max_bytes)
        .and_then(|value| value.checked_add(components.nonce_max_bytes))
        .ok_or_else(|| AkitaError::InvalidSetup("native proof byte bound overflow".into()))
}

/// Materialize and validate the schedule shared by offline search and generated replay.
///
/// `cached.num_setup_field_elements` is the exact shared flat setup capacity.
pub fn materialize_candidate_schedule(
    cached: CandidateMaterializationCost,
    policy: &PlannerPolicy,
    root_layout: &OpeningClaimsLayout,
    root_accumulated_setup_prefix_len: usize,
    folds: Vec<CandidateFoldStep>,
    terminal_response: CandidateTerminalResponse,
) -> Result<PlannedFoldSchedule, AkitaError> {
    let CandidateMaterializationCost {
        proof_bytes: cached_total,
        grinding: cached_grinding_cost,
        num_setup_field_elements: cached_num_setup_field_elements,
        first_direct_setup_field_len: cached_first_direct_setup_field_len,
    } = cached;
    let (root, recursive_folds) = folds.split_first().ok_or_else(|| {
        AkitaError::UnsupportedSchedule(
            "a fold schedule requires root and terminal folds".to_string(),
        )
    })?;
    let mut schedule = FoldSchedule {
        root_accumulated_setup_prefix_len,
        root: FoldParams {
            params: (*root.params).clone(),
            input_witness_len: root.input_witness_len,
            output_witness_len: root.output_witness_len,
        },
        recursive_folds: recursive_folds
            .iter()
            .map(|fold| FoldParams {
                params: (*fold.params).clone(),
                input_witness_len: fold.input_witness_len,
                output_witness_len: fold.output_witness_len,
            })
            .collect(),
        terminal: TerminalFoldParams {
            response_shape: terminal_response.response_shape.clone(),
            input_witness_len: terminal_response.input_witness_len,
            ..terminal_response.params.clone()
        },
    };
    // Extension seam: projected L2 norm check (#538). The terminal's cell
    // width depends on the witness bound of the fold before it, so it is
    // fixed here rather than with the rest of the terminal shape.
    schedule.fix_terminal_coeff_width(policy.terminal_response_policy, policy.claim_ext_degree)?;
    // Extension seam: projected L2 norm check (#538). The planner admits a
    // projected-L2 level and the fold that reads its witness one at a time
    // (`ProverCapacity::admit_fold`, `ProverCapacity::admit_witness_reader`);
    // the whole schedule is admitted here once it is assembled.
    if schedule.has_projected_l2_level() {
        schedule.validate_fold_response_capacity(
            policy.claim_ext_degree,
            &akita_params::PROVER_CAPACITY,
        )?;
    }
    crate::resolve::validate_canonical_transition_lengths(
        root_layout,
        &schedule,
        policy,
        &crate::resolve::OrdinaryRootTransition,
    )?;
    let mut estimate = FoldScheduleEstimate {
        nonce_max_bytes: 0,
        estimated_root_direct_payload_bytes: root.estimated_direct_payload_bytes,
        estimated_root_stage3_payload_bytes: root.estimated_stage3_payload_bytes,
        estimated_recursive_direct_payload_bytes: recursive_folds
            .iter()
            .map(|fold| fold.estimated_direct_payload_bytes)
            .collect(),
        estimated_recursive_stage3_payload_bytes: recursive_folds
            .iter()
            .map(|fold| fold.estimated_stage3_payload_bytes)
            .collect(),
        estimated_terminal_direct_payload_bytes: terminal_response
            .estimated_direct_payload_bytes
            .checked_add(terminal_response.estimated_payload_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("terminal estimate overflow".to_string()))?,
        estimated_terminal_response_payload_bytes: terminal_response.estimated_payload_bytes,
        estimated_num_setup_field_elements: cached_num_setup_field_elements,
        first_direct_setup_field_len: None,
        selected_offload_edges: 0,
    };
    let grinding_plan = akita_params::derive_transcript_grinding_plan_from_public_shape(
        &schedule,
        root_layout,
        policy.transcript_grinding_order()?,
        policy.claim_ext_degree,
        None,
    )?;
    if grinding_plan.total_nonce_bits() != cached_grinding_cost.total_nonce_bits
        || grinding_plan.nonce_max_bytes() != cached_grinding_cost.nonce_max_bytes
        || grinding_plan.expanded_query_count() != cached_grinding_cost.expanded_query_count
    {
        return Err(AkitaError::InvalidSetup(format!(
            "cached grinding cost ({} nonce bits, {} native bytes, {} queries) disagrees with materialized plan ({} nonce bits, {} native bytes, {} queries)",
            cached_grinding_cost.total_nonce_bits,
            cached_grinding_cost.nonce_max_bytes,
            cached_grinding_cost.expanded_query_count,
            grinding_plan.total_nonce_bits(),
            grinding_plan.nonce_max_bytes(),
            grinding_plan.expanded_query_count(),
        )));
    }
    estimate.nonce_max_bytes = grinding_plan.nonce_max_bytes();
    let recomputed = estimate.estimated_proof_payload_bytes()?;
    if recomputed != cached_total {
        return Err(AkitaError::InvalidSetup(format!(
            "cached schedule cost {cached_total} disagrees with materialized estimate {recomputed}"
        )));
    }
    let first_direct_setup_field_len =
        first_direct_setup_field_len_for_schedule(&schedule, root_layout)?;
    if let Some(cached) = cached_first_direct_setup_field_len {
        if first_direct_setup_field_len != cached {
            return Err(AkitaError::InvalidSetup(format!(
                "cached first direct setup length {cached} disagrees with materialized length {first_direct_setup_field_len}"
            )));
        }
    }
    let recomputed_num_setup_field_elements =
        akita_params::setup_matrix_capacity_for_schedule(&schedule)?.num_field_elements;
    if recomputed_num_setup_field_elements != cached_num_setup_field_elements {
        return Err(AkitaError::InvalidSetup(format!(
            "cached setup capacity {cached_num_setup_field_elements} field elements disagrees with materialized capacity {recomputed_num_setup_field_elements}"
        )));
    }
    estimate.selected_offload_edges = schedule
        .recursive_folds
        .iter()
        .filter(|fold| fold.params.setup_prefix().is_some())
        .count();
    estimate.first_direct_setup_field_len = Some(first_direct_setup_field_len);
    Ok(PlannedFoldSchedule { schedule, estimate })
}

/// Natural active setup length at the first direct edge in a materialized schedule.
pub fn first_direct_setup_field_len_for_schedule(
    schedule: &FoldSchedule,
    root_layout: &OpeningClaimsLayout,
) -> Result<usize, AkitaError> {
    schedule.validate_structure()?;

    for (successor_index, successor) in schedule.recursive_folds.iter().enumerate() {
        if successor.params.setup_prefix().is_some() {
            continue;
        }
        return if successor_index == 0 {
            akita_params::active_setup_field_len(&schedule.root.params, root_layout)
        } else {
            active_setup_field_len_for_recursive_producer(
                &schedule.recursive_folds[successor_index - 1],
            )
        };
    }

    schedule.recursive_folds.last().map_or_else(
        || akita_params::active_setup_field_len(&schedule.root.params, root_layout),
        active_setup_field_len_for_recursive_producer,
    )
}

/// Padded active setup capacity at the first direct edge.
pub fn first_direct_setup_capacity_for_schedule(
    schedule: &FoldSchedule,
    root_layout: &OpeningClaimsLayout,
) -> Result<usize, AkitaError> {
    Ok(akita_params::padded_setup_prefix_len(
        first_direct_setup_field_len_for_schedule(schedule, root_layout)?,
    ))
}

fn active_setup_field_len_for_recursive_producer(
    producer: &FoldParams,
) -> Result<usize, AkitaError> {
    let incoming_prefix_len = producer
        .params
        .setup_prefix()
        .map(|prefix| prefix.setup_natural_len.expect("setup prefix group"));
    let layout =
        akita_params::suffix_opening_layout(producer.input_witness_len, incoming_prefix_len)?;
    akita_params::active_setup_field_len(&producer.params, &layout)
}

/// Derive the canonical next-witness field length for a scalar planner level.
pub fn planned_next_witness_len(
    field_bits: u32,
    extension_degree: usize,
    params: &CommittedGroupParams,
    final_num_polys: usize,
    num_chunks: usize,
) -> Result<Option<usize>, AkitaError> {
    if !params.precommitted_groups().is_empty() {
        return Err(AkitaError::InvalidSetup(
            "multi-group root witness sizing must use CommittedGroupParams::output_witness_len"
                .to_string(),
        ));
    }
    let opening_batch =
        params.opening_layout_for_final_group(PolynomialGroupLayout::new(0, final_num_polys))?;
    let quotient_plan = akita_params::RelationQuotientPlan::for_field_bits(params, field_bits)?;
    if !params.compression_sources_supported()? {
        return Ok(None);
    }
    if params.setup_prefix().is_none() {
        return Ok(Some(WitnessLayout::scalar_live_coeff_len(
            params,
            &opening_batch,
            extension_degree,
            num_chunks,
            quotient_plan,
        )?));
    }
    let relation_geometry =
        akita_params::RelationWitnessGeometry::for_level(params, &opening_batch, extension_degree)?;
    Ok(Some(
        WitnessLayout::new(
            params,
            &opening_batch,
            &relation_geometry,
            num_chunks,
            quotient_plan,
        )?
        .live_coeff_len(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::DEFAULT_SIS_SECURITY_POLICY;

    const A_DIMENSIONS_WITHOUT_GLOBAL_CARRIER: &[usize] = &[64, 512];
    const SUFFIX_DIMENSIONS: &[usize] = &[64];

    fn adaptive_policy() -> PlannerPolicy {
        PlannerPolicy {
            cost_model: PlannerCostModelId::NoncePayloadAndSetupEnvelopeV2,
            selective_l2_response_model: SelectiveL2ResponseModelId::TypedProtocolMomentsV1,
            selection_policy: SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
            recursive_split_search_policy: crate::RecursiveSplitSearchPolicy::Exhaustive,
            recursive_setup_search_policy: crate::RecursiveSetupSearchPolicy::Exhaustive,
            setup_field_budget: None,
            min_offloaded_witness_contraction: 3,
            ring_dimension_schedule: RingDimensionSchedule {
                num_search_levels: 2,
                suffix_dimensions: &[64],
                potential_a_dimensions: A_DIMENSIONS_WITHOUT_GLOBAL_CARRIER,
                potential_b_dimensions: SUFFIX_DIMENSIONS,
                potential_d_dimensions: SUFFIX_DIMENSIONS,
            },
            decomposition: DecompositionParams {
                log_basis: 3,
                log_commit_bound: 1,
                log_open_bound: Some(128),
            },
            sis_modulus_profile: SisModulusProfileId::Q128Offset6A23801F,
            sis_security_policy: DEFAULT_SIS_SECURITY_POLICY,
            sis_table_digest: akita_params::SisTableDigest::CURRENT,
            sis_l2_table_digest: akita_params::SisL2TableDigest::CURRENT,
            claim_ext_degree: 1,
            chal_ext_degree: 1,
            inner_basis_range: (3, 16),
            opening_basis_range: (3, 6),
            witness_chunk: ChunkedWitnessCfg::default(),
            recursive_setup_planning: false,
            terminal_response_policy: akita_params::TerminalResponsePolicyId::I16CellsScaleRiceV1,
            projected_l2: None,
        }
    }

    #[test]
    fn recursive_setup_search_policy_has_stable_domain_semantics() {
        assert_eq!(RecursiveSetupSearchPolicy::Exhaustive.tag(), 1);
        assert_eq!(RecursiveSetupSearchPolicy::RootAndFirstChildV1.tag(), 2);
        assert!(RecursiveSetupSearchPolicy::Exhaustive.admits_offloaded_edge_at(12));
        assert!(RecursiveSetupSearchPolicy::RootAndFirstChildV1.admits_offloaded_edge_at(0));
        assert!(RecursiveSetupSearchPolicy::RootAndFirstChildV1.admits_offloaded_edge_at(1));
        assert!(!RecursiveSetupSearchPolicy::RootAndFirstChildV1.admits_offloaded_edge_at(2));
    }

    #[test]
    fn response_model_identities_have_distinct_tags_and_stable_semantics() {
        let disabled = SelectiveL2ResponseModelId::Disabled;
        let typed = SelectiveL2ResponseModelId::TypedProtocolMomentsV1;
        let universal_digits =
            SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1;
        assert_eq!(disabled.tag(), 0);
        assert_eq!(typed.tag(), 1);
        assert_eq!(universal_digits.tag(), 2);
        assert_ne!(universal_digits.name(), typed.name());
        assert_ne!(universal_digits.name(), disabled.name());

        assert!(!disabled.propagates_source_moments());
        assert!(typed.propagates_source_moments());
        assert!(universal_digits.propagates_source_moments());
        assert!(!disabled.models_recursive_linf_fold_digits());
        assert!(typed.models_recursive_linf_fold_digits());
        assert!(!universal_digits.models_recursive_linf_fold_digits());

        for (model, enabled, models_fold_digits) in [
            (disabled, false, false),
            (typed, true, true),
            (universal_digits, true, false),
        ] {
            let policy = PlannerPolicy {
                selective_l2_response_model: model,
                ..adaptive_policy()
            };
            assert_eq!(policy.selective_l2_response_model_enabled(), enabled);
            assert_eq!(
                policy.models_recursive_linf_fold_digits(),
                models_fold_digits
            );
        }
    }

    #[test]
    fn universal_linf_fold_digit_model_requires_current_l2_table_identity() {
        let mut policy = PlannerPolicy {
            selective_l2_response_model:
                SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1,
            ..adaptive_policy()
        };
        validate_policy(&policy).expect("current L2 table identity");
        policy.sis_l2_table_digest = akita_params::SisL2TableDigest([0; 32]);
        let error = validate_policy(&policy).expect_err("stale L2 table identity");
        assert!(error
            .to_string()
            .contains("selective L2 planning requires the current audited Euclidean table"));
    }

    #[test]
    fn recursive_and_direct_policies_use_distinct_setup_objectives() {
        assert_eq!(
            SelectionPolicyId::for_policy(false),
            SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5
        );
        assert_eq!(
            SelectionPolicyId::for_policy(true),
            SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6
        );
    }

    #[test]
    fn setup_objective_admission_matches_recursive_setup_planning() {
        for recursive_setup_planning in [false, true] {
            let mut policy = PlannerPolicy {
                recursive_setup_planning,
                selection_policy: SelectionPolicyId::for_policy(recursive_setup_planning),
                ..adaptive_policy()
            };
            validate_policy(&policy).expect("matching setup objective");
            policy.selection_policy = SelectionPolicyId::for_policy(!recursive_setup_planning);
            assert!(matches!(
                validate_policy(&policy),
                Err(AkitaError::InvalidSetup(_))
            ));
        }
    }

    #[test]
    fn adaptive_dimensions_are_validated_from_their_role_domains() {
        validate_policy(&adaptive_policy())
            .expect("individually supported D512 A must validate from the adaptive domain");
    }

    #[test]
    fn typed_response_model_requires_current_l2_table_identity() {
        let mut policy = adaptive_policy();
        policy.sis_l2_table_digest = akita_params::SisL2TableDigest([0; 32]);
        let error = validate_policy(&policy).expect_err("stale L2 table identity");
        assert!(error
            .to_string()
            .contains("selective L2 planning requires the current audited Euclidean table"));
    }

    #[test]
    fn adaptive_dimensions_still_require_role_specific_dispatch_support() {
        const UNSUPPORTED_B_DIMENSIONS: &[usize] = &[64, 512];
        let mut policy = adaptive_policy();
        policy.ring_dimension_schedule = RingDimensionSchedule {
            num_search_levels: 2,
            suffix_dimensions: &[64],
            potential_a_dimensions: A_DIMENSIONS_WITHOUT_GLOBAL_CARRIER,
            potential_b_dimensions: UNSUPPORTED_B_DIMENSIONS,
            potential_d_dimensions: SUFFIX_DIMENSIONS,
        };

        let error = validate_policy(&policy).expect_err("fp128 B has no D512 dispatch");
        assert!(error.to_string().contains("scheduled B dimension D512"));
    }

    #[test]
    fn narrow_outer_opening_dimensions_need_projected_l2_and_their_sis_table() {
        const NARROW_B_D_DIMENSIONS: &[usize] = &[32, 64];
        let mut policy = adaptive_policy();
        policy.ring_dimension_schedule.potential_b_dimensions = NARROW_B_D_DIMENSIONS;
        policy.ring_dimension_schedule.potential_d_dimensions = NARROW_B_D_DIMENSIONS;
        let ring32_table = akita_params::SisTableDigest::for_outer_opening_dimensions([32usize]);
        if akita_params::SUPPORTED_COMMITMENT_RING_DIMS.contains(&32) {
            let error = validate_policy(&policy).expect_err("D32 needs the ring-32 table");
            assert!(error
                .to_string()
                .contains("SIS table digest does not match"));
            policy.sis_table_digest = ring32_table;
            validate_policy(&policy).expect("projected-l2 admits B/D D32");
            policy.ring_dimension_schedule.potential_a_dimensions = &[32, 64];
            assert!(validate_policy(&policy).is_err());
        } else {
            assert_eq!(ring32_table, akita_params::SisTableDigest::CURRENT);
            let error = validate_policy(&policy).expect_err("D32 needs projected-l2");
            assert!(error
                .to_string()
                .contains("scheduled B dimension D32 is unsupported"));
        }
    }

    #[test]
    fn adaptive_depth_is_limited_to_the_audited_l0_l1_cutover() {
        for num_search_levels in [1, 3] {
            let mut policy = adaptive_policy();
            policy.ring_dimension_schedule = RingDimensionSchedule {
                num_search_levels,
                suffix_dimensions: &[64],
                potential_a_dimensions: A_DIMENSIONS_WITHOUT_GLOBAL_CARRIER,
                potential_b_dimensions: SUFFIX_DIMENSIONS,
                potential_d_dimensions: SUFFIX_DIMENSIONS,
            };

            let error = validate_policy(&policy).expect_err("unsupported adaptive depth");
            assert!(error
                .to_string()
                .contains("adaptive search currently requires exactly 2 levels"));
        }
    }
}
