//! Recursive setup-offloading config adapter.

use crate::CommitmentConfig;
use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;
use akita_params::{DecompositionParams, SisModulusProfileId};
use std::marker::PhantomData;

/// Config adapter that enables recursion-aware setup offloading schedules.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecursiveCommitmentConfig<Cfg>(PhantomData<Cfg>);

/// A direct config with a separately generated recursive schedule family.
pub trait RecursiveScheduleConfig: CommitmentConfig {
    /// Stable family identity for the recursive companion artifact.
    const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str;
}

impl<Cfg: RecursiveScheduleConfig> CommitmentConfig for RecursiveCommitmentConfig<Cfg> {
    type Field = Cfg::Field;
    type ExtField = Cfg::ExtField;

    const ROOT_ROW_BATCHING: crate::RootRowBatching = Cfg::ROOT_ROW_BATCHING;
    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
        Cfg::RING_DIMENSION_SCHEDULE;

    fn schedule_family_name() -> &'static str {
        Cfg::RECURSIVE_SCHEDULE_FAMILY_NAME
    }
    fn decomposition() -> DecompositionParams {
        Cfg::decomposition()
    }

    fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        Cfg::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        Cfg::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        Cfg::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        Cfg::inner_basis_range()
    }

    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        Cfg::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        true
    }

    fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
        Cfg::selective_l2_response_model()
    }

    fn terminal_response_policy() -> akita_params::TerminalResponsePolicyId {
        Cfg::terminal_response_policy()
    }

    fn projected_l2_placement() -> Option<akita_params::ProjectedL2Placement> {
        Cfg::projected_l2_placement()
    }

    const IS_ZK: bool = Cfg::IS_ZK;

    const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> = Cfg::ZK_SCHEDULE_FAMILY_NAME;
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::sis::CommittedSourceClass;
    use akita_params::DecompositionParams;
    use akita_schedules::RingDimensionSchedule;
    use jolt_field::Prime32Offset99;

    #[derive(Clone, Copy, Debug)]
    struct ZkInnerConfig;

    impl CommitmentConfig for ZkInnerConfig {
        type Field = Prime32Offset99;
        type ExtField = Prime32Offset99;

        const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
            num_search_levels: 1,
            suffix_dimensions: &[64],
            potential_a_dimensions: &[64],
            potential_b_dimensions: &[64],
            potential_d_dimensions: &[64],
        };
        const IS_ZK: bool = true;
        const ZK_SCHEDULE_FAMILY_NAME: Option<&'static str> = Some("test_zk_family");

        fn schedule_family_name() -> &'static str {
            "test_clear_family"
        }

        fn decomposition() -> DecompositionParams {
            DecompositionParams {
                log_basis: 3,
                log_commit_bound: 8,
                log_open_bound: Some(8),
            }
        }

        fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
            if d != 64 {
                return Err(AkitaError::InvalidSetup(format!("unexpected D={d}")));
            }
            Ok(FoldChallengeDistribution::pm1_only(1))
        }

        fn sis_modulus_profile() -> SisModulusProfileId {
            SisModulusProfileId::Q32Offset99
        }

        fn opening_basis_range() -> (u32, u32) {
            (3, 3)
        }

        fn committed_source_class() -> CommittedSourceClass {
            CommittedSourceClass::BalancedSignedDigit
        }
    }

    impl RecursiveScheduleConfig for ZkInnerConfig {
        const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str = "test_recursive_family";
    }

    #[test]
    fn recursive_adapter_preserves_zk_mode_and_family() {
        type Wrapped = RecursiveCommitmentConfig<ZkInnerConfig>;
        const { assert!(Wrapped::IS_ZK) };
        const { assert!(Wrapped::ZK_SCHEDULE_FAMILY_NAME.is_some()) };
        assert_eq!(Wrapped::ZK_SCHEDULE_FAMILY_NAME, Some("test_zk_family"));
        assert_eq!(Wrapped::schedule_family_name(), "test_recursive_family");
        assert!(Wrapped::recursive_setup_planning());
        assert!(
            crate::policy_of::<Wrapped>(akita_params::ChunkedWitnessCfg::default_non_chunked())
                .recursive_setup_planning
        );
    }
}
