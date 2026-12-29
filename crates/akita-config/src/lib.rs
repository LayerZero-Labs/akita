//! [`CommitmentConfig`] — the single `<Cfg>` parameter used by
//! `akita-prover`, `akita-verifier`, `akita-pcs`, and `akita-setup`.
//!
//! Schedule rows are supplied through an owned [`TrustedScheduleCatalog`].
//! Runtime resolution is strict: missing catalog rows reject instead of invoking
//! planner search.

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;
use akita_params::{ChunkedWitnessCfg, DecompositionParams, SisModulusProfileId};
#[cfg(test)]
use akita_params::{OpeningClaimsLayout, PolynomialGroupLayout, ScheduleLookupKey};
use akita_schedules::PlannerPolicy;
use akita_serialization::{AkitaSerialize, Valid};
use akita_transcript::ChallengeCodec;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::Arc;

/// Bind a separately named catalog family to the base cryptographic policy.
/// Geometry is supplied by the catalog's caller, independently of this type.
///
/// The long form also names the family's ring-dimension schedule, selection
/// objective, terminal response policy and projected-L2 placement; the short
/// form forwards all four from the base.
macro_rules! impl_catalog_family {
    ($cfg:ty, $base:ty, $family:literal) => {
        impl_catalog_family!(
            $cfg,
            $base,
            $family,
            ring_dimension_schedule = <$base as $crate::CommitmentConfig>::RING_DIMENSION_SCHEDULE,
            selection_policy = <$base as $crate::CommitmentConfig>::selection_policy(),
            terminal_response_policy =
                <$base as $crate::CommitmentConfig>::terminal_response_policy(),
            projected_l2_placement = <$base as $crate::CommitmentConfig>::projected_l2_placement(),
        );
    };
    (
        $cfg:ty,
        $base:ty,
        $family:literal,
        ring_dimension_schedule = $ring_dimension_schedule:expr,
        selection_policy = $selection_policy:expr,
        terminal_response_policy = $terminal_response_policy:expr,
        projected_l2_placement = $projected_l2_placement:expr $(,)?
    ) => {
        impl $crate::CommitmentConfig for $cfg {
            type Field = <$base as $crate::CommitmentConfig>::Field;
            type ExtField = <$base as $crate::CommitmentConfig>::ExtField;
            fn schedule_family_name() -> &'static str {
                $family
            }
            const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
                $ring_dimension_schedule;
            const ROOT_ROW_BATCHING: $crate::RootRowBatching =
                <$base as $crate::CommitmentConfig>::ROOT_ROW_BATCHING;
            const EXT_DEGREE: usize = <$base as $crate::CommitmentConfig>::EXT_DEGREE;
            const IS_ZK: bool = <$base as $crate::CommitmentConfig>::IS_ZK;
            const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> =
                <$base as $crate::CommitmentConfig>::ZK_SCHEDULE_FAMILY_NAME;
            fn decomposition() -> akita_params::DecompositionParams {
                <$base as $crate::CommitmentConfig>::decomposition()
            }
            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::FoldChallengeDistribution, akita_error::AkitaError> {
                <$base as $crate::CommitmentConfig>::ring_challenge_config(d)
            }
            fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
                <$base as $crate::CommitmentConfig>::sis_modulus_profile()
            }
            fn opening_basis_range() -> (u32, u32) {
                <$base as $crate::CommitmentConfig>::opening_basis_range()
            }
            fn inner_basis_range() -> (u32, u32) {
                <$base as $crate::CommitmentConfig>::inner_basis_range()
            }
            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                <$base as $crate::CommitmentConfig>::committed_source_class()
            }
            fn recursive_setup_planning() -> bool {
                <$base as $crate::CommitmentConfig>::recursive_setup_planning()
            }
            fn selection_policy() -> akita_schedules::SelectionPolicyId {
                $selection_policy
            }
            fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
                <$base as $crate::CommitmentConfig>::selective_l2_response_model()
            }
            fn terminal_response_policy() -> akita_params::TerminalResponsePolicyId {
                $terminal_response_policy
            }
            fn projected_l2_placement() -> Option<akita_params::ProjectedL2Placement> {
                $projected_l2_placement
            }
        }
    };
}

pub mod proof_optimized;
pub mod recursive_commitment;
#[cfg(test)]
mod runtime_chunking_tests;
#[cfg(test)]
mod schedule_artifact_tests;
mod setup_prefix_slots;
mod setup_requirements;
pub use setup_prefix_slots::required_setup_prefix_slot_ids_for_schedule;
pub use setup_requirements::{
    validate_setup_capacity_metadata, SetupRequirements, VerifierSetupCapacities,
};
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod transcript_binding;
mod transcript_grinding_plan;
pub use akita_params::RootRowBatching;
pub use akita_schedules::ResolvedScheduleRow;
pub use akita_schedules::RingDimensionSchedule;
pub use akita_schedules::{
    ValidatedScheduleCatalog, MAX_TRUSTED_SCHEDULE_ARTIFACT_BYTES,
    MAX_TRUSTED_SCHEDULE_ARTIFACT_ROW_BYTES,
};
pub use proof_optimized::{ensure_prover_schedule_fits_setup, verifier_schedule_fits_setup};
pub use recursive_commitment::RecursiveCommitmentConfig;
pub use transcript_binding::transcript_instance_descriptor;
pub use transcript_grinding_plan::derive_transcript_grinding_plan;

/// Derive the schedule policy from fixed cryptographic policy and runtime chunking.
///
/// `Cfg` owns the field, dimensions, decomposition, security and challenge policy.
/// Chunking is supplied by the application. Planner entry points and catalog
/// admission validate the resulting policy before consuming it.
pub fn policy_of<Cfg: CommitmentConfig>(chunking: ChunkedWitnessCfg) -> PlannerPolicy {
    let recursive_setup_planning = Cfg::recursive_setup_planning();
    PlannerPolicy {
        cost_model: akita_schedules::PlannerCostModelId::NoncePayloadAndSetupEnvelopeV2,
        selective_l2_response_model: Cfg::selective_l2_response_model(),
        selection_policy: Cfg::selection_policy(),
        recursive_split_search_policy:
            akita_schedules::RecursiveSplitSearchPolicy::BoundedBalancedExtremesV1,
        recursive_setup_search_policy: if recursive_setup_planning {
            akita_schedules::RecursiveSetupSearchPolicy::RootAndFirstChildV1
        } else {
            akita_schedules::RecursiveSetupSearchPolicy::Exhaustive
        },
        setup_field_budget: None,
        min_offloaded_witness_contraction: 3,
        ring_dimension_schedule: Cfg::RING_DIMENSION_SCHEDULE,
        decomposition: Cfg::decomposition(),
        sis_modulus_profile: Cfg::sis_modulus_profile(),
        sis_security_policy: akita_params::DEFAULT_SIS_SECURITY_POLICY,
        sis_table_digest: Cfg::RING_DIMENSION_SCHEDULE.sis_table_digest(),
        sis_l2_table_digest: akita_params::SisL2TableDigest::CURRENT,
        claim_ext_degree: Cfg::EXT_DEGREE,
        chal_ext_degree: Cfg::EXT_DEGREE,
        inner_basis_range: Cfg::inner_basis_range(),
        opening_basis_range: Cfg::opening_basis_range(),
        witness_chunk: chunking,
        recursive_setup_planning,
        terminal_response_policy: Cfg::terminal_response_policy(),
        projected_l2: Cfg::projected_l2_placement(),
    }
}

/// A validated catalog bound to a concrete [`CommitmentConfig`] and chunking policy.
///
/// The underlying catalog remains ordinary caller-owned data. This handle is
/// the capability passed across setup, prover, and verifier crate boundaries so
/// those consumers cannot accidentally pair rows with another configuration.
pub struct TrustedScheduleCatalog<Cfg: CommitmentConfig> {
    catalog: Arc<ValidatedScheduleCatalog>,
    _cfg: PhantomData<fn() -> Cfg>,
}

impl<Cfg: CommitmentConfig> Clone for TrustedScheduleCatalog<Cfg> {
    fn clone(&self) -> Self {
        Self {
            catalog: Arc::clone(&self.catalog),
            _cfg: PhantomData,
        }
    }
}

impl<Cfg: CommitmentConfig> std::fmt::Debug for TrustedScheduleCatalog<Cfg> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TrustedScheduleCatalog")
            .field("catalog", &self.catalog)
            .field("config", &std::any::type_name::<Cfg>())
            .finish()
    }
}

impl<Cfg: CommitmentConfig> TrustedScheduleCatalog<Cfg> {
    /// Bind a catalog to `Cfg` and an explicit runtime chunking policy.
    ///
    /// `chunking` must come from trusted caller configuration, independently of
    /// the catalog being admitted; do not derive it from `catalog.policy()`.
    ///
    /// # Errors
    ///
    /// Rejects invalid chunking, mismatched policy identity, or invalid rows.
    pub fn new(
        catalog: ValidatedScheduleCatalog,
        chunking: ChunkedWitnessCfg,
    ) -> Result<Self, AkitaError> {
        validate_config_policy::<Cfg>(chunking)?;
        let policy = policy_of::<Cfg>(chunking);
        catalog.validate_binding(
            Cfg::schedule_family_name(),
            &policy,
            Cfg::ring_challenge_config,
        )?;
        Self::from_validated(catalog)
    }

    /// Decode a catalog using caller-selected chunking from trusted preprocessing.
    ///
    /// Chunking is an expected policy, not an instruction supplied by a proof.
    /// Artifact identity and every row are checked against the complete policy.
    ///
    /// # Errors
    ///
    /// Rejects invalid chunking, malformed artifacts, or any policy/row mismatch.
    pub fn from_artifact_bytes(
        bytes: &[u8],
        chunking: ChunkedWitnessCfg,
    ) -> Result<Self, AkitaError> {
        validate_config_policy::<Cfg>(chunking)?;
        let policy = policy_of::<Cfg>(chunking);
        let catalog = ValidatedScheduleCatalog::from_artifact_bytes(
            bytes,
            Cfg::schedule_family_name(),
            &policy,
            Cfg::ring_challenge_config,
        )?;
        Self::from_validated(catalog)
    }

    /// Load a selected-row verifier view (see
    /// [`ValidatedScheduleCatalog::to_verifier_view`]) from the application's
    /// trusted setup path and bind it to this config and caller-selected
    /// chunking, as for [`Self::from_artifact_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the config policy is invalid,
    /// the view is rejected by [`ValidatedScheduleCatalog::from_verifier_view`],
    /// or a projected-L2 root's acceptance cap is below the honest one for
    /// `Cfg`'s committed source
    /// ([`ValidatedScheduleCatalog::validate_source_contract`]), and
    /// [`AkitaError::UnsupportedSchedule`] when the policy names a terminal
    /// response policy this build does not admit
    /// ([`TerminalResponsePolicyId::validate`](akita_params::TerminalResponsePolicyId::validate)).
    pub fn from_verifier_view(
        bytes: &[u8],
        chunking: ChunkedWitnessCfg,
    ) -> Result<Self, AkitaError> {
        validate_config_policy::<Cfg>(chunking)?;
        let policy = policy_of::<Cfg>(chunking);
        let catalog = ValidatedScheduleCatalog::from_verifier_view(
            bytes,
            Cfg::schedule_family_name(),
            &policy,
            Cfg::ring_challenge_config,
        )?;
        Self::from_validated(catalog)
    }

    /// The config-free validated catalog used for row lookup and artifact I/O.
    #[must_use]
    pub fn catalog(&self) -> &ValidatedScheduleCatalog {
        &self.catalog
    }

    /// Rows whose complete opening key fits a setup's public polynomial capacity.
    ///
    /// Setup sizing prices exactly these rows. The verifier admits the subset
    /// whose direct matrix uses its setup holds; see [`Self::verifier_admits`].
    ///
    /// # Errors
    ///
    /// Returns an error for a selected-row verifier view, which cannot size a
    /// setup, or when a row's polynomial count overflows.
    pub fn rows_within_setup_capacity(
        &self,
        max_num_vars: usize,
        max_num_batched_polys: usize,
    ) -> Result<Vec<&ResolvedScheduleRow>, AkitaError> {
        self.catalog.validate_complete()?;
        let mut rows = Vec::new();
        for row in self.rows() {
            if row_fits_setup_capacity(row, max_num_vars, max_num_batched_polys)? {
                rows.push(row);
            }
        }
        Ok(rows)
    }

    /// Whether a verifier holding `setup` can check proofs for `row`.
    ///
    /// A row is admitted when its opening key fits the setup descriptor's
    /// polynomial capacity and the setup holds what a verifier reads for the
    /// row's schedule: the shared matrix uses, resident where a streaming
    /// setup does not serve them, and the matrix of every small-modulus group
    /// (see [`verifier_schedule_fits_setup`]). For a fully materialized setup
    /// these are exactly the rows whose proofs can pass the verifier's setup
    /// checks. On a streaming setup the reads of a setup-prefix opening are
    /// not counted.
    ///
    /// # Errors
    ///
    /// Returns an error when sizing an in-capacity row overflows.
    pub fn verifier_admits(
        setup: &akita_types::AkitaExpandedSetup<Cfg::Field>,
        row: &ResolvedScheduleRow,
        mode: akita_params::SetupMode,
    ) -> Result<bool, AkitaError> {
        let descriptor = setup.descriptor();
        Ok(row_fits_setup_capacity(
            row,
            descriptor.max_num_vars,
            descriptor.max_num_batched_polys,
        )? && verifier_schedule_fits_setup(
            setup,
            row.schedule(),
            &row.profiles().opening_layout()?,
            mode,
        )?)
    }

    /// Rows [`Self::verifier_admits`] accepts for `setup`, in catalog digest order.
    ///
    /// # Errors
    ///
    /// Returns an error when sizing an in-capacity row overflows.
    pub fn verifier_admitted_rows(
        &self,
        setup: &akita_types::AkitaExpandedSetup<Cfg::Field>,
        mode: akita_params::SetupMode,
    ) -> Result<Vec<&ResolvedScheduleRow>, AkitaError> {
        let mut rows = Vec::new();
        for row in self.rows() {
            if Self::verifier_admits(setup, row, mode)? {
                rows.push(row);
            }
        }
        Ok(rows)
    }

    /// Binds `catalog` to `Cfg` once its projected-L2 roots carry the honest
    /// acceptance cap of `Cfg`'s committed source
    /// ([`ValidatedScheduleCatalog::validate_source_contract`]).
    fn from_validated(catalog: ValidatedScheduleCatalog) -> Result<Self, AkitaError> {
        catalog.validate_source_contract(Cfg::committed_source_contract()?)?;
        Ok(Self {
            catalog: Arc::new(catalog),
            _cfg: PhantomData,
        })
    }
}

fn row_fits_setup_capacity(
    row: &ResolvedScheduleRow,
    max_num_vars: usize,
    max_num_batched_polys: usize,
) -> Result<bool, AkitaError> {
    akita_params::ScheduleLookupKey {
        root_accumulated_setup_prefix_len: 0,
        final_group: row.profiles().final_group.group,
        precommitteds: row.profiles().precommitteds.clone(),
    }
    .fits_setup_capacity(max_num_vars, max_num_batched_polys)
}

impl<Cfg: CommitmentConfig> Deref for TrustedScheduleCatalog<Cfg> {
    type Target = ValidatedScheduleCatalog;

    fn deref(&self) -> &Self::Target {
        self.catalog()
    }
}

/// Validate a config's schedule policy and concrete extension-field tower.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when the policy domains, declared
/// extension degree, or concrete field tower disagree, and
/// [`AkitaError::UnsupportedSchedule`] when the policy names a terminal
/// response policy this build does not admit
/// ([`TerminalResponsePolicyId::validate`](akita_params::TerminalResponsePolicyId::validate)).
pub fn validate_config_policy<Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
) -> Result<(), AkitaError> {
    let policy = policy_of::<Cfg>(chunking);
    Cfg::validate_sis_modulus_profile()?;
    akita_schedules::validate_policy(&policy)?;
    let actual_degree = <Cfg::ExtField as ExtField<Cfg::Field>>::DEGREE;
    if Cfg::EXT_DEGREE != actual_degree
        || policy.claim_ext_degree != actual_degree
        || policy.chal_ext_degree != actual_degree
    {
        return Err(AkitaError::InvalidSetup(format!(
            "config extension degree does not match concrete field tower degree {actual_degree}"
        )));
    }
    if !matches!(actual_degree, 1 | 2 | 4 | 8) {
        return Err(AkitaError::InvalidSetup(format!(
            "unsupported extension-field degree {actual_degree}"
        )));
    }
    Ok(())
}

/// Root group's source-specific policy for offline schedule generation.
pub fn honest_fold_policy_of<Cfg: CommitmentConfig>() -> akita_params::sis::HonestFoldPolicySpec {
    Cfg::committed_source_class()
        .honest_fold_policy(<Cfg::Field as CanonicalEncoding>::MODULUS_BITS)
}

/// Return the config-owned chunk size for a unit-one-hot committed source.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] when `Cfg` does not declare a unit-one-hot source.
pub fn unit_onehot_source_chunk_size<Cfg: CommitmentConfig>() -> Result<usize, AkitaError> {
    match Cfg::committed_source_class() {
        akita_params::sis::CommittedSourceClass::UnitOneHot { source_chunk_size } => {
            Ok(source_chunk_size)
        }
        source_class => Err(AkitaError::InvalidSetup(format!(
            "unit-one-hot fixture requires a unit-one-hot committed source, got {source_class:?}"
        ))),
    }
}

/// Commitment-config trait for the ring-native commitment core (§4.1–§4.2).
///
/// Two field roles, both extending `Field`:
/// - `Field` — base ring / SIS scalar.
/// - `ExtField` — public opening points, claimed evaluations, proof scalars,
///   and Fiat-Shamir challenges.
///
/// The degree-one specialization `Field = ExtField` is the production fp128
/// path. For fp32/fp64 presets, extension-opening reduction still aligns the
/// extension opening with base-field committed witnesses internally.
pub trait CommitmentConfig: Clone + Send + Sync + 'static {
    /// Base field used by ring commitments, setup matrices, and SIS bounds.
    ///
    /// Fiat-Shamir draws over it use Jolt's challenge codec for the field.
    type Field: CanonicalEncoding + Field + ChallengeCodec + Valid + AkitaSerialize;

    /// Field used by public openings and all proof scalars.
    type ExtField: ExtField<Self::Field> + MulBaseUnreduced<Self::Field> + Valid + ChallengeCodec;

    /// Extension degree `K = [ExtField : Field]`.
    ///
    /// This is the `K` consumed by [`field_reduction::psi_embed`] and
    /// [`field_reduction::embed_subfield`] in `akita-types`, and the `K` that
    /// validates `SubfieldParams<D, K>`. Default body delegates to
    /// `<ExtField as ExtField<Field>>::DEGREE`; presets should not
    /// override unless they have a reason to disagree with that.
    ///
    /// [`field_reduction::psi_embed`]: akita_types::field_reduction::psi_embed
    /// [`field_reduction::embed_subfield`]: akita_types::field_reduction::embed_subfield
    const EXT_DEGREE: usize = <Self::ExtField as ExtField<Self::Field>>::DEGREE;

    /// Coefficients at the ordinary root evaluation batch. Both roles bind
    /// this choice in the grinding plan. Catalogs can serve either choice.
    /// Adapters should forward the base configuration's selection.
    const ROOT_ROW_BATCHING: RootRowBatching = RootRowBatching::Independent;

    /// Bounded adaptive ring-dimension search and suffix domains.
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule;

    /// Gadget base + coefficient bounds.
    fn decomposition() -> DecompositionParams;

    /// Short ring challenge family for ring dimension `d`.
    ///
    /// This is the short ring element `c(X)` that folds the committed witness
    /// (the weak-binding challenge). It is sampled before the stage-1 sumcheck,
    /// so it is not itself a sumcheck-stage challenge. "Short" means bounded
    /// norm, not sparse: larger protocol degrees use sparse fixed-weight families.
    ///
    /// # Errors
    ///
    /// `InvalidSetup` if `d` is not supported.
    fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError>;

    /// Exact SIS modulus profile used by security-floor lookups.
    fn sis_modulus_profile() -> SisModulusProfileId;

    /// Prove that the concrete base field has exactly the modulus named by
    /// the SIS profile. Runtime callers use this before table lookup so a
    /// synthetic or miswired field cannot silently inherit a nearby profile.
    fn validate_sis_modulus_profile() -> Result<(), AkitaError> {
        let modulus = (-Self::Field::from_u64(1))
            .to_u128_checked()
            .ok_or_else(|| {
                AkitaError::InvalidSetup("SIS field modulus does not fit in u128".to_string())
            })?
            .checked_add(1)
            .ok_or_else(|| AkitaError::InvalidSetup("SIS field modulus overflow".to_string()))?;
        if Self::sis_modulus_profile().matches_modulus(modulus) {
            Ok(())
        } else {
            Err(AkitaError::InvalidSetup(format!(
                "SIS modulus profile {:?} does not match field modulus {modulus}",
                Self::sis_modulus_profile()
            )))
        }
    }

    /// Inclusive `(min, max)` B/D opening and folded-response basis range.
    #[doc(hidden)]
    fn opening_basis_range() -> (u32, u32);

    /// Inclusive `(min, max)` A/source decomposition basis range.
    #[doc(hidden)]
    fn inner_basis_range() -> (u32, u32) {
        Self::opening_basis_range()
    }

    /// Declared committed-source class: the canonical source representation.
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass;

    /// This config's validated producer contract: declared class plus bound.
    fn committed_source_contract() -> Result<akita_params::sis::CommittedSourceContract, AkitaError>
    {
        akita_params::sis::CommittedSourceContract::try_new(
            Self::committed_source_class(),
            Self::decomposition(),
        )
    }

    /// Whether schedule planning may emit recursive setup-contribution edges.
    ///
    /// Ordinary configs are direct-only. Config adapters that opt into recursive
    /// setup offloading override this and use a separate external family artifact.
    fn recursive_setup_planning() -> bool {
        false
    }

    /// Catalog-bound schedule selection objective.
    ///
    /// Direct presets minimize first-direct setup capacity before proof and work,
    /// across the adaptive dimension domain. Recursive setup presets
    /// first minimize the padded total setup envelope. The policy is part of
    /// catalog identity.
    fn selection_policy() -> akita_schedules::SelectionPolicyId {
        akita_schedules::SelectionPolicyId::for_policy(Self::recursive_setup_planning())
    }

    /// Catalog-bound response model.
    ///
    /// The model decides whether source moments are propagated and selective
    /// L2 candidates derived from them, and whether a source moment may lower
    /// the fold digit count of a recursive level on the Linf route below the
    /// count of the universal fold policy. Under every model that propagates
    /// source moments, the selective L2 candidates and the cap of the direct
    /// terminal response depend on them.
    ///
    /// The model is part of catalog identity: a catalog planned under one
    /// model does not bind to a config that declares another. A config adapter
    /// should forward the model of its base config, because the default
    /// returns `TypedProtocolMomentsV1` whatever the base declares.
    fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
        akita_schedules::SelectiveL2ResponseModelId::TypedProtocolMomentsV1
    }

    /// Catalog-bound terminal response policy.
    ///
    /// Extension seam: projected L2 norm check (#538). Every configuration on
    /// `main` keeps the default, `I16CellsScaleRiceV1`. A config adapter
    /// should forward the policy of its base config.
    fn terminal_response_policy() -> akita_params::TerminalResponsePolicyId {
        akita_params::TerminalResponsePolicyId::I16CellsScaleRiceV1
    }

    /// Extension seam: projected L2 norm check (#538). Where the planner
    /// places a projected-L2 level. Every preset keeps the default, none. A
    /// config adapter should forward the placement of its base config.
    fn projected_l2_placement() -> Option<akita_params::ProjectedL2Placement> {
        None
    }

    /// Stable trusted schedule family identity for external artifact loading.
    fn schedule_family_name() -> &'static str;

    /// Whether this configuration proves in zero knowledge. It is bound into
    /// every proof's descriptor (`SetupSection::protocol_features`).
    ///
    /// Extension seam: zero knowledge (akita#120). It is `false` for every configuration
    /// on `main`.
    const IS_ZK: bool = false;

    /// The family of this configuration's zero-knowledge schedules, if it has
    /// one.
    ///
    /// Extension seam: zero knowledge (akita#120). It is `None` for every configuration on
    /// `main`, which ships no zero-knowledge schedule artifacts.
    const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_schedules::SelectiveL2ResponseModelId;
    use jolt_field::{FpExt4, Prime32Offset99};

    type Base = Prime32Offset99;
    type BaseExt = FpExt4<Base>;

    #[derive(Clone)]
    struct SingleExtensionConfig;

    #[derive(Clone)]
    struct WrongDeclaredExtensionDegree;

    impl CommitmentConfig for SingleExtensionConfig {
        type Field = Base;
        type ExtField = BaseExt;

        fn schedule_family_name() -> &'static str {
            "test_single_extension"
        }

        const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
            num_search_levels: 2,
            suffix_dimensions: &[64],
            potential_a_dimensions: &[64],
            potential_b_dimensions: &[64],
            potential_d_dimensions: &[64],
        };

        fn decomposition() -> DecompositionParams {
            DecompositionParams {
                log_basis: 3,
                log_commit_bound: 8,
                log_open_bound: Some(8),
            }
        }

        fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
            if d != 64 {
                return Err(AkitaError::InvalidSetup(format!(
                    "unsupported D={d} for SingleExtensionConfig (expected 64)"
                )));
            }
            Ok(FoldChallengeDistribution::pm1_only(1))
        }

        fn sis_modulus_profile() -> SisModulusProfileId {
            SisModulusProfileId::Q32Offset99
        }

        fn opening_basis_range() -> (u32, u32) {
            (3, 3)
        }

        fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
            akita_params::sis::CommittedSourceClass::BalancedSignedDigit
        }
    }

    impl CommitmentConfig for WrongDeclaredExtensionDegree {
        type Field = crate::proof_optimized::fp32::Field;
        type ExtField = crate::proof_optimized::fp32::ExtensionField;

        fn schedule_family_name() -> &'static str {
            "test_wrong_declared_extension_degree"
        }

        const EXT_DEGREE: usize = 2;
        const RING_DIMENSION_SCHEDULE: RingDimensionSchedule =
            SingleExtensionConfig::RING_DIMENSION_SCHEDULE;

        fn decomposition() -> DecompositionParams {
            SingleExtensionConfig::decomposition()
        }

        fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
            SingleExtensionConfig::ring_challenge_config(d)
        }

        fn sis_modulus_profile() -> SisModulusProfileId {
            SingleExtensionConfig::sis_modulus_profile()
        }

        fn opening_basis_range() -> (u32, u32) {
            SingleExtensionConfig::opening_basis_range()
        }

        fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
            SingleExtensionConfig::committed_source_class()
        }
    }

    /// `SingleExtensionConfig` with another response model and family name.
    #[derive(Clone)]
    struct UniversalLinfFoldDigitsConfig;

    impl CommitmentConfig for UniversalLinfFoldDigitsConfig {
        type Field = Base;
        type ExtField = BaseExt;

        fn schedule_family_name() -> &'static str {
            "test_universal_linf_fold_digits"
        }

        const RING_DIMENSION_SCHEDULE: RingDimensionSchedule =
            SingleExtensionConfig::RING_DIMENSION_SCHEDULE;

        fn decomposition() -> DecompositionParams {
            SingleExtensionConfig::decomposition()
        }

        fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
            SingleExtensionConfig::ring_challenge_config(d)
        }

        fn sis_modulus_profile() -> SisModulusProfileId {
            SingleExtensionConfig::sis_modulus_profile()
        }

        fn opening_basis_range() -> (u32, u32) {
            SingleExtensionConfig::opening_basis_range()
        }

        fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
            SingleExtensionConfig::committed_source_class()
        }

        fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
            SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1
        }
    }

    impl crate::recursive_commitment::RecursiveScheduleConfig for UniversalLinfFoldDigitsConfig {
        const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str =
            "test_universal_linf_fold_digits_recursive";
    }

    #[test]
    fn config_response_model_selects_the_policy_response_model_and_digest() {
        let chunking = akita_params::ChunkedWitnessCfg::default_non_chunked();
        let default_policy = policy_of::<SingleExtensionConfig>(chunking);
        let overriding_policy = policy_of::<UniversalLinfFoldDigitsConfig>(chunking);
        let adapted_policy =
            policy_of::<RecursiveCommitmentConfig<UniversalLinfFoldDigitsConfig>>(chunking);

        assert_eq!(
            default_policy.selective_l2_response_model,
            SelectiveL2ResponseModelId::TypedProtocolMomentsV1
        );
        assert_eq!(
            overriding_policy.selective_l2_response_model,
            SelectiveL2ResponseModelId::TypedProtocolMomentsUniversalLinfFoldDigitsV1
        );
        assert_eq!(
            adapted_policy.selective_l2_response_model,
            overriding_policy.selective_l2_response_model,
            "a config adapter must forward the response model of its base config"
        );
        assert_ne!(
            akita_schedules::policy_digest(&default_policy),
            akita_schedules::policy_digest(&overriding_policy),
            "the response model must separate two otherwise identical policies"
        );
    }

    #[test]
    fn ext_degree_default_matches_ext_field_degree() {
        assert_eq!(
            SingleExtensionConfig::EXT_DEGREE,
            <BaseExt as ExtField<Base>>::DEGREE
        );
        assert_eq!(SingleExtensionConfig::EXT_DEGREE, 4);
    }

    #[test]
    fn config_policy_rejects_a_declared_degree_that_disagrees_with_the_tower() {
        let error = validate_config_policy::<WrongDeclaredExtensionDegree>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect_err("declared extension degree must match the concrete tower");
        assert!(error
            .to_string()
            .contains("does not match concrete field tower degree 4"));
    }
}

#[cfg(test)]
mod sis_schedule_width_audit {
    use akita_params::sis::{min_secure_l2_rank, min_secure_rank, InnerCommitSecurityRoute};

    pub(super) fn assert_schedule_stays_within_audited_sis_widths(
        schedule: &akita_params::FoldSchedule,
        num_vars: usize,
    ) {
        for (level_idx, lp) in std::iter::once(&schedule.root.params)
            .chain(schedule.recursive_folds.iter().map(|step| &step.params))
            .enumerate()
        {
            let d = u32::try_from(lp.d_a()).expect("ring dimension fits in u32");

            let width = u64::try_from(lp.inner_width()).expect("inner width should fit in u64");
            let a_rank = match lp.inner().matrix.security_route() {
                InnerCommitSecurityRoute::Linf(key) => min_secure_rank(key, width),
                InnerCommitSecurityRoute::L2 { table_key, .. } => {
                    min_secure_l2_rank(table_key, width)
                }
                InnerCommitSecurityRoute::LinfSmallModulus { key, prime } => {
                    akita_params::sis::small_modulus_min_rank(
                        prime,
                        d,
                        key.coeff_linf_bound,
                        width,
                    )
                }
            }
            .unwrap_or_else(|| {
                panic!(
                    "missing audited A-row SIS width for D={d}, num_vars={num_vars}, level={level_idx}, lb={}, width={}",
                    lp.inner().digits.log_basis,
                    lp.inner_width()
                )
            });
            assert!(
                a_rank <= lp.inner().matrix.output_rank(),
                "A-row SIS audit failed for D={d}, num_vars={num_vars}, level={level_idx}, lb={}, width={}, required_rank={a_rank}, actual_rank={}",
                lp.inner().digits.log_basis,
                lp.inner_width(),
                lp.inner().matrix.output_rank(),
            );

            let b_rank = min_secure_rank(
                lp.outer().matrix.sis_table_key().unwrap(),
                u64::try_from(lp.outer_width()).expect("outer width should fit in u64"),
            )
            .unwrap_or_else(|| {
                panic!(
                    "missing audited B-row SIS width for D={d}, num_vars={num_vars}, level={level_idx}, lb={}, width={}",
                    lp.outer().digits.log_basis,
                    lp.outer_width()
                )
            });
            assert!(
                b_rank <= lp.outer().matrix.output_rank(),
                "B-row SIS audit failed for D={d}, num_vars={num_vars}, level={level_idx}, lb={}, width={}, required_rank={b_rank}, actual_rank={}",
                lp.outer().digits.log_basis,
                lp.outer_width(),
                lp.outer().matrix.output_rank(),
            );

            let d_rank = min_secure_rank(
                lp.open().matrix.sis_table_key().unwrap(),
                u64::try_from(lp.d_matrix_width()).expect("d-matrix width should fit in u64"),
            )
            .unwrap_or_else(|| {
                panic!(
                    "missing audited D-row SIS width for D={d}, num_vars={num_vars}, level={level_idx}, lb={}, width={}",
                    lp.open().digits.log_basis,
                    lp.d_matrix_width()
                )
            });
            assert!(
                d_rank <= lp.open().matrix.output_rank(),
                "D-row SIS audit failed for D={d}, num_vars={num_vars}, level={level_idx}, lb={}, width={}, required_rank={d_rank}, actual_rank={}",
                lp.open().digits.log_basis,
                lp.d_matrix_width(),
                lp.open().matrix.output_rank(),
            );
        }
    }
}

#[cfg(test)]
mod fp128_policy_tests {
    use super::proof_optimized::fp128;
    use super::schedule_artifact_tests::mutated_row_admission_error;
    use super::sis_schedule_width_audit::assert_schedule_stays_within_audited_sis_widths;
    use super::*;

    fn assert_cfg_schedule_stays_within_audited_sis_widths<Cfg: CommitmentConfig>(
        num_vars_values: &[usize],
    ) {
        let catalog = crate::test_support::workspace_schedule_catalog::<Cfg>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("workspace schedule catalog");
        let catalog_max = catalog
            .rows()
            .map(|row| row.profiles().final_group.group.num_vars())
            .max()
            .expect("nonempty workspace schedule catalog");
        assert!(
            num_vars_values.contains(&catalog_max),
            "SIS-width spot checks must include catalog maximum nv={catalog_max}"
        );
        for &num_vars in num_vars_values {
            let group = match crate::honest_fold_policy_of::<Cfg>() {
                akita_params::sis::HonestFoldPolicySpec::BalancedSignedDigit(_) => {
                    PolynomialGroupLayout::singleton(num_vars)
                }
                akita_params::sis::HonestFoldPolicySpec::UnitOneHot(_) => {
                    PolynomialGroupLayout::new(num_vars, 1)
                }
            };
            let schedule = catalog
                .resolve_key(&ScheduleLookupKey::single(group))
                .unwrap()
                .schedule()
                .clone();
            assert_schedule_stays_within_audited_sis_widths(&schedule, num_vars);
        }
    }

    /// Spot-check keys aligned with `specs/archive/2026-Q2/sis-euclidean-estimator.md` plus each catalog maximum.
    const CI_DENSE_SIS_WIDTH_NUM_VARS: &[usize] = &[14, 16, 28, 30, 32];
    const CI_ONEHOT_SIS_WIDTH_NUM_VARS: &[usize] = &[14, 16, 28, 30, 44, 50];

    #[test]
    fn current_dense_schedule_stays_within_audited_sis_widths() {
        assert_cfg_schedule_stays_within_audited_sis_widths::<fp128::Dense>(
            CI_DENSE_SIS_WIDTH_NUM_VARS,
        );
    }

    #[test]
    fn current_onehot_schedule_stays_within_audited_sis_widths() {
        assert_cfg_schedule_stays_within_audited_sis_widths::<fp128::OneHot>(
            CI_ONEHOT_SIS_WIDTH_NUM_VARS,
        );
    }

    #[test]
    fn fp128_generated_singleton_plans_resolve() {
        let dense_catalog = crate::test_support::workspace_schedule_catalog::<fp128::Dense>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("dense schedule catalog");
        let onehot_catalog = crate::test_support::workspace_schedule_catalog::<fp128::OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("one-hot schedule catalog");
        let dense_key = PolynomialGroupLayout::singleton(32);
        let onehot_key = PolynomialGroupLayout::new(32, 1);

        let dense = dense_catalog
            .resolve_key(&ScheduleLookupKey::single(dense_key))
            .expect("adaptive dense schedule")
            .schedule()
            .clone();
        let onehot = onehot_catalog
            .resolve_key(&ScheduleLookupKey::single(onehot_key))
            .expect("adaptive onehot schedule")
            .schedule()
            .clone();

        assert_eq!(dense.root.input_witness_len, 1usize << 32);
        assert_eq!(onehot.root.input_witness_len, 1usize << 32);
    }

    #[test]
    fn fp128_adaptive_onehot_supports_batched_keys() {
        let catalog = crate::test_support::workspace_schedule_catalog::<fp128::OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("one-hot schedule catalog");
        let key = PolynomialGroupLayout::new(30, 4);

        let schedule = catalog
            .resolve_key(&ScheduleLookupKey::single(key))
            .expect("adaptive batched onehot schedule")
            .schedule()
            .clone();

        assert_eq!(schedule.root.input_witness_len, 1usize << 30);
    }

    #[test]
    fn row_admission_rederives_root_and_terminal_transitions() {
        let catalog = crate::test_support::workspace_schedule_catalog::<fp128::OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("one-hot schedule catalog");
        let opening_batch = OpeningClaimsLayout::new(14, 1).expect("opening layout");
        let row = catalog
            .resolve_key(&ScheduleLookupKey::single(
                opening_batch.root_final_group_layout().expect("root group"),
            ))
            .expect("generated row");

        let root_input_error = mutated_row_admission_error::<fp128::OneHot>(
            row,
            |schedule| {
                schedule.root.input_witness_len /= 2;
            },
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        assert!(!root_input_error.to_string().is_empty());
        let transition_error = mutated_row_admission_error::<fp128::OneHot>(
            row,
            |schedule| {
                let alignment = schedule.root.params.d_a().max(schedule.terminal.d_a());
                schedule.root.output_witness_len -= alignment;
                if let Some(next) = schedule.recursive_folds.first_mut() {
                    next.input_witness_len -= alignment;
                } else {
                    schedule.terminal.input_witness_len -= alignment;
                }
            },
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        assert!(
            transition_error.to_string().contains("canonical"),
            "unexpected transition error: {transition_error}"
        );
    }

    #[test]
    fn row_admission_rederives_recursive_transitions() {
        let catalog = crate::test_support::workspace_schedule_catalog::<fp128::OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("one-hot schedule catalog");
        let row = (14..=50)
            .find_map(|num_vars| {
                let layout = OpeningClaimsLayout::new(num_vars, 1).ok()?;
                let row = catalog
                    .resolve_key(&ScheduleLookupKey::single(
                        layout.root_final_group_layout().ok()?,
                    ))
                    .ok()?;
                (!row.schedule().recursive_folds.is_empty()).then_some(row)
            })
            .expect("recursive generated row");
        let error = mutated_row_admission_error::<fp128::OneHot>(
            row,
            |schedule| {
                let alignment = schedule.recursive_folds[0].params.d_a().max(
                    if schedule.recursive_folds.len() > 1 {
                        schedule.recursive_folds[1].params.d_a()
                    } else {
                        schedule.terminal.d_a()
                    },
                );
                schedule.recursive_folds[0].output_witness_len -= alignment;
                if schedule.recursive_folds.len() > 1 {
                    schedule.recursive_folds[1].input_witness_len -= alignment;
                } else {
                    schedule.terminal.input_witness_len -= alignment;
                }
            },
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        assert!(
            error.to_string().contains("canonical"),
            "unexpected recursive transition error: {error}"
        );
    }

    #[test]
    fn row_admission_rejects_overpadded_setup_prefix() {
        type RecursiveOneHot = crate::RecursiveCommitmentConfig<fp128::OneHot>;
        let catalog = crate::test_support::workspace_schedule_catalog::<RecursiveOneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("recursive one-hot schedule catalog");

        let row = (14..=50)
            .find_map(|num_vars| {
                let layout = OpeningClaimsLayout::new(num_vars, 1).ok()?;
                let row = catalog
                    .resolve_key(&ScheduleLookupKey::single(
                        layout.root_final_group_layout().ok()?,
                    ))
                    .ok()?;
                row.schedule()
                    .recursive_folds
                    .iter()
                    .any(|fold| fold.params.setup_prefix().is_some())
                    .then_some(row)
            })
            .expect("generated row with a setup prefix");
        let error = mutated_row_admission_error::<RecursiveOneHot>(
            row,
            |schedule| {
                let step = schedule
                    .recursive_folds
                    .iter_mut()
                    .find(|fold| fold.params.setup_prefix().is_some())
                    .expect("recursive setup-prefix fold");
                let mut prefix = *step.params.setup_prefix().expect("setup-prefix group");
                prefix.profile.group = PolynomialGroupLayout::new(
                    prefix.profile.group.num_vars() + 1,
                    prefix.profile.group.num_polynomials(),
                );
                step.params
                    .set_setup_prefix(Some(prefix))
                    .expect("valid prefix topology");
            },
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        assert!(
            error.to_string().contains("setup-prefix geometry"),
            "unexpected setup-prefix error: {error}"
        );
    }

    #[test]
    fn row_admission_rejects_setup_prefix_that_omits_real_tail_rings() {
        type RecursiveOneHot = crate::RecursiveCommitmentConfig<fp128::OneHot>;
        let catalog = crate::test_support::workspace_schedule_catalog::<RecursiveOneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("recursive one-hot schedule catalog");

        let row = (14..=50)
            .find_map(|num_vars| {
                let layout = OpeningClaimsLayout::new(num_vars, 1).ok()?;
                let row = catalog
                    .resolve_key(&ScheduleLookupKey::single(
                        layout.root_final_group_layout().ok()?,
                    ))
                    .ok()?;
                row.schedule()
                    .recursive_folds
                    .iter()
                    .any(|fold| fold.params.setup_prefix().is_some())
                    .then_some(row)
            })
            .expect("generated row with a setup prefix");
        let error = mutated_row_admission_error::<RecursiveOneHot>(
            row,
            |schedule| {
                let step = schedule
                    .recursive_folds
                    .iter_mut()
                    .find(|fold| fold.params.setup_prefix().is_some())
                    .expect("recursive setup-prefix fold");
                let mut prefix = *step.params.setup_prefix().expect("setup-prefix group");
                let blocks = prefix.profile.blocks;
                let omitted_tail_rings = blocks.live_ring_elements_per_claim - 1;
                prefix.profile.blocks = akita_params::BlockGeometry::new(
                    omitted_tail_rings,
                    blocks.positions_per_block,
                    omitted_tail_rings.div_ceil(blocks.positions_per_block),
                );
                step.params
                    .set_setup_prefix(Some(prefix))
                    .expect("valid prefix topology");
            },
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        );
        assert!(
            error.to_string().contains("must commit all"),
            "unexpected setup-prefix error: {error}"
        );
    }
}

#[cfg(test)]
mod independent_commitment_tests {
    use super::proof_optimized::fp128;
    use super::*;

    #[test]
    fn independent_profile_comes_from_the_scalar_row() {
        let catalog = crate::test_support::workspace_schedule_catalog::<fp128::OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("one-hot schedule catalog");
        let group = PolynomialGroupLayout::new(16, 1);
        group.validate().expect("group layout");
        let scalar_row = catalog
            .resolve_key(&ScheduleLookupKey::single(group))
            .expect("generated scalar row");
        let profile = scalar_row.profiles().final_group;
        assert_eq!(profile, scalar_row.profiles().final_group);
        assert_eq!(profile.inner.matrix.ring_dimension(), 256);
        assert_eq!(profile.outer.matrix.ring_dimension(), 64);
        assert_eq!(profile.inner.digits.log_basis, 3);
        assert_eq!(profile.outer.digits.log_basis, 3);
    }
}
