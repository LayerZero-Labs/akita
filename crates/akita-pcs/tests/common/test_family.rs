//! One shape for a test config that varies a preset's policy.

use akita_config::{CommitmentConfig, RingDimensionSchedule, RootRowBatching};
use akita_error::AkitaError;
use akita_params::{
    DecompositionParams, ProjectedL2Placement, SisModulusProfileId, TerminalResponsePolicyId,
};
use std::fmt::Debug;
use std::marker::PhantomData;

/// The policy items a [`TestFamily`] takes from `Self` rather than from
/// [`Self::Base`], and its family name.
pub(crate) trait FamilySpec: Clone + Copy + Debug + Default + Send + Sync + 'static {
    type Base: CommitmentConfig;
    const FAMILY: &'static str;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule =
        <Self::Base as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

    fn terminal_response_policy() -> TerminalResponsePolicyId {
        <Self::Base as CommitmentConfig>::terminal_response_policy()
    }

    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        <Self::Base as CommitmentConfig>::projected_l2_placement()
    }
}

/// `S::Base` under the ring-dimension schedule, terminal response policy,
/// projected-L2 placement and family name of `S`. Every other
/// `CommitmentConfig` item forwards to `S::Base`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TestFamily<S>(PhantomData<S>);

impl<S: FamilySpec> CommitmentConfig for TestFamily<S> {
    type Field = <S::Base as CommitmentConfig>::Field;
    type ExtField = <S::Base as CommitmentConfig>::ExtField;

    const EXT_DEGREE: usize = S::Base::EXT_DEGREE;
    const ROOT_ROW_BATCHING: RootRowBatching = S::Base::ROOT_ROW_BATCHING;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = S::RING_DIMENSION_SCHEDULE;
    const IS_ZK: bool = S::Base::IS_ZK;
    const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> = S::Base::ZK_SCHEDULE_FAMILY_NAME;

    fn decomposition() -> DecompositionParams {
        S::Base::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        S::Base::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        S::Base::sis_modulus_profile()
    }
    fn validate_sis_modulus_profile() -> Result<(), AkitaError> {
        S::Base::validate_sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        S::Base::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        S::Base::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        S::Base::committed_source_class()
    }
    fn committed_source_contract() -> Result<akita_params::sis::CommittedSourceContract, AkitaError>
    {
        S::Base::committed_source_contract()
    }
    fn recursive_setup_planning() -> bool {
        S::Base::recursive_setup_planning()
    }
    fn selection_policy() -> akita_schedules::SelectionPolicyId {
        S::Base::selection_policy()
    }
    fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
        S::Base::selective_l2_response_model()
    }
    fn terminal_response_policy() -> TerminalResponsePolicyId {
        S::terminal_response_policy()
    }
    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        S::projected_l2_placement()
    }
    fn schedule_family_name() -> &'static str {
        S::FAMILY
    }
}
