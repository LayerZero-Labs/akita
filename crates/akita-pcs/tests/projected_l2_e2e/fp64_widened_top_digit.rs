//! A dense fp64 schedule planned with its fold-2 level projected-L2 at opening
//! radix `2^4`, the level's opening digits `ê` then shifted at their
//! canonical depth: 16 digits span the 64-bit field, so the shift's top digit
//! leaves the balanced range by one, `[−9, 8]`, which the prover's digit
//! kernels read at the bound `[−10, 10)`. The schedule passes the audit, and
//! the opening proves, verifies, rejects a wrong claim and keeps its bytes.

use super::fp64_tensor::{prove_verify_and_keep_bytes, E, F};
use super::{CHUNKING, NV};
use akita_config::proof_optimized::fp64;
use akita_config::{
    policy_of, validate_config_policy, CommitmentConfig, TrustedScheduleCatalog,
    ValidatedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::{
    CommittedGroupBatchProfile, GadgetDigits, GroupCommitPhaseParams, PolynomialGroupLayout,
    ProjectedCells, ProjectedL2Levels, ProjectedL2Placement, ProjectedResponseDigits,
    ScheduleLookupKey,
};
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};

const FOLD_LEVEL: usize = 2;

const PLACEMENT: ProjectedL2Placement = ProjectedL2Placement {
    levels: ProjectedL2Levels::At {
        fold_level: FOLD_LEVEL,
        response_digits: ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
    },
    outer_opening_ring_dims: &[64],
    opening_basis_range: (4, 4),
};

/// Commitment digest, proof length and proof digest of the opening below.
/// To regenerate, copy the `actual` line from the failure message.
const GOLDEN: &str = "fp64_dense_widened_top_digit final=16:1 commitments=0a2ab7c484edb18500d88e33dce8e13e791779ac6c71cf929dc364efa008a273 proof_len=67437 proof=28a7b4b855033aa562f13df0a2da9418dfd0ddf1157e16ba6b59b838fc3a840e";

/// Every parameter of the dense fp64 preset, with [`PLACEMENT`].
#[derive(Clone, Copy, Debug, Default)]
struct Fp64DenseWidenedTopDigit;

impl CommitmentConfig for Fp64DenseWidenedTopDigit {
    type Field = F;
    type ExtField = E;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        <fp64::Dense as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> akita_params::DecompositionParams {
        fp64::Dense::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp64::Dense::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        fp64::Dense::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        fp64::Dense::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp64::Dense::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        fp64::Dense::committed_source_class()
    }
    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        Some(PLACEMENT)
    }
    fn schedule_family_name() -> &'static str {
        "test_fp64_dense_widened_top_digit_projected_l2"
    }
}

/// Plans the schedule with its projected-L2 level required, shifts the
/// level's opening digits at their canonical depth, 16 of radix `2^4`, and
/// returns the trusted catalog holding it, through the audit.
fn planned_catalog() -> TrustedScheduleCatalog<Fp64DenseWidenedTopDigit> {
    type Cfg = Fp64DenseWidenedTopDigit;
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
    let policy = policy_of::<Cfg>(CHUNKING);
    let mut schedule = akita_planner::find_schedule_with_required_projected_l2_level(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy,
        Cfg::ring_challenge_config,
        ProjectedL2Suffix::Searched,
        TestRelationModeFilter::All,
    )
    .unwrap()
    .schedule;
    let level = &mut schedule.recursive_folds[FOLD_LEVEL - 1].params;
    let digits = level.open().digits;
    assert_eq!(digits, GadgetDigits::new(4, 16));
    let modulus = level.inner().matrix.sis_modulus_profile().modulus();
    let stored = level.projected_l2.as_mut().unwrap();
    if !stored.shifts.opening {
        // D is priced at the opening digits' segment bound, which the shift
        // lowers, so the planned D still covers it.
        assert!(stored
            .shift_field_segment(ProjectedCells::Opening, digits, modulus)
            .unwrap());
    }
    assert_eq!(
        level.shifted_digit_bound(ProjectedCells::Opening).unwrap(),
        Some(10)
    );
    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &schedule.root.params,
        )
        .unwrap(),
        precommitteds: key.precommitteds.clone(),
    };
    let validated = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, CHUNKING).unwrap()
}

#[test]
fn an_fp64_level_shifting_its_opening_with_a_widened_top_digit_proves_verifies_and_keeps_its_bytes()
{
    prove_verify_and_keep_bytes(
        planned_catalog(),
        NV,
        "fp64_dense_widened_top_digit",
        GOLDEN,
    );
}
