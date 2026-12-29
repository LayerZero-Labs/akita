//! The fp128 schedules a projected-L2 level at every fold reaches, replayed
//! level by level through the planner: dense at `2^26` and one-hot at `2^30`,
//! with B and D at ring dimension 32 and the terminal reading the last
//! level's witness. Each plans, passes the trusted-catalog audit, proves at
//! its byte model, verifies and keeps its bytes. At these sizes each takes
//! up to a minute on four cores, so the tests are ignored by default.

use super::*;
use akita_config::RingDimensionSchedule;
use akita_params::{CommitmentPayloadMode, CommitmentRingDims};
use akita_planner::{
    find_schedule_replaying, ProjectedL2Replay, ReplayLevel, ReplayOpening, ReplayRoot,
};
use ChallengeFilter::{Certified, Unfiltered};
use CommitmentPayloadMode::{Compressed, Raw};
use ProjectedResponseDigits::Direct;
use ReplayOpening::{CoefficientPacking as Packed, EvaluationTrace as Trace};

/// Declares a config with every parameter of `$preset` but its B and D
/// domains, which take ring dimension 32, its terminal policy, `I32`, and a
/// projected-L2 placement at every fold, opening at radices `2^3` to `2^8`.
macro_rules! every_level_config {
    ($(#[$doc:meta])* $config:ident, $preset:ty, $family:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        struct $config;

        impl CommitmentConfig for $config {
            type Field = <$preset as CommitmentConfig>::Field;
            type ExtField = <$preset as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = RingDimensionSchedule {
                potential_b_dimensions: &[32, 64, 128],
                potential_d_dimensions: &[32, 64, 128],
                ..<$preset as CommitmentConfig>::RING_DIMENSION_SCHEDULE
            };
            const ROOT_ROW_BATCHING: akita_config::RootRowBatching =
                <$preset as CommitmentConfig>::ROOT_ROW_BATCHING;

            fn decomposition() -> akita_params::DecompositionParams {
                <$preset>::decomposition()
            }
            fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
                <$preset>::ring_challenge_config(d)
            }
            fn sis_modulus_profile() -> SisModulusProfileId {
                <$preset>::sis_modulus_profile()
            }
            fn opening_basis_range() -> (u32, u32) {
                <$preset>::opening_basis_range()
            }
            fn inner_basis_range() -> (u32, u32) {
                <$preset>::inner_basis_range()
            }
            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                <$preset>::committed_source_class()
            }
            fn recursive_setup_planning() -> bool {
                <$preset>::recursive_setup_planning()
            }
            fn selection_policy() -> akita_schedules::SelectionPolicyId {
                <$preset>::selection_policy()
            }
            fn selective_l2_response_model() -> akita_schedules::SelectiveL2ResponseModelId {
                <$preset>::selective_l2_response_model()
            }
            fn terminal_response_policy() -> TerminalResponsePolicyId {
                TerminalResponsePolicyId::I32CellsSearchedRiceV1
            }
            fn projected_l2_placement() -> Option<ProjectedL2Placement> {
                Some(ProjectedL2Placement {
                    levels: ProjectedL2Levels::Every,
                    outer_opening_ring_dims: &[32],
                    opening_basis_range: (3, 8),
                })
            }
            fn schedule_family_name() -> &'static str {
                $family
            }
        }
    };
}

every_level_config!(
    /// The dense fp128 preset with a projected-L2 level at every fold.
    Fp128DenseEveryLevel,
    fp128::Dense,
    "test_fp128_dense_every_level_projected_l2"
);
every_level_config!(
    /// The one-hot fp128 preset with a projected-L2 level at every fold.
    Fp128OneHotEveryLevel,
    fp128::OneHot,
    "test_fp128_onehot_every_level_projected_l2"
);

/// `d_A = d_A`, `d_B = d_D = 32`.
const fn rings(d_a: usize) -> CommitmentRingDims {
    CommitmentRingDims {
        inner: d_a,
        outer: 32,
        opening: 32,
    }
}

/// One replayed level: its opening radix, response digits, ring dimension
/// of A, positions per block, opening, filter and payload.
const fn level(
    log_basis_open: u32,
    response_digits: ProjectedResponseDigits,
    d_a: usize,
    positions_per_block: usize,
    opening: ReplayOpening,
    challenge_filter: ChallengeFilter,
    payload_mode: CommitmentPayloadMode,
) -> ReplayLevel {
    ReplayLevel {
        log_basis_open,
        log_basis_inner: None,
        response_digits,
        dimensions: rings(d_a),
        positions_per_block: Some(positions_per_block),
        opening,
        challenge_filter,
        payload_mode,
    }
}

const fn digit_norm(fold_digits: usize, log_basis: u32) -> ProjectedResponseDigits {
    ProjectedResponseDigits::DigitNorm {
        fold_digits,
        log_basis,
    }
}

/// The dense schedule at `2^26`: a packed root of four response digits, a
/// packed fold 1, two evaluation-trace folds, a `Direct` fold 4 opened at
/// `2^8`, and a fold 5 that lengthens the witness before the terminal.
const DENSE_LEVELS: [ReplayLevel; 6] = [
    ReplayLevel {
        log_basis_inner: Some(16),
        ..level(
            5,
            digit_norm(4, 6),
            128,
            2048,
            Packed(128),
            Certified,
            Compressed,
        )
    },
    level(
        5,
        digit_norm(2, 6),
        64,
        4096,
        Packed(64),
        Unfiltered,
        Compressed,
    ),
    level(5, digit_norm(2, 5), 64, 1024, Trace, Certified, Compressed),
    level(5, digit_norm(2, 5), 64, 512, Trace, Certified, Compressed),
    level(8, Direct, 64, 512, Trace, Certified, Raw),
    level(4, digit_norm(2, 6), 64, 256, Trace, Certified, Raw),
];

/// The one-hot schedule at `2^30`: a packed `Direct` root, a packed fold 1,
/// two evaluation-trace folds and a `Direct` fold 4 opened at `2^8`, whose
/// witness the terminal reads.
const ONE_HOT_LEVELS: [ReplayLevel; 5] = [
    level(4, Direct, 128, 32768, Packed(128), Certified, Compressed),
    level(
        5,
        digit_norm(2, 5),
        128,
        2048,
        Packed(128),
        Unfiltered,
        Compressed,
    ),
    level(5, digit_norm(2, 5), 128, 512, Trace, Certified, Compressed),
    level(4, digit_norm(2, 5), 64, 512, Trace, Certified, Compressed),
    level(8, Direct, 64, 512, Trace, Certified, Raw),
];

/// The golden line of the replayed dense schedule.
const GOLDEN_DENSE: &str = "fp128_dense_every_level final=26:1 commitments=93217c234b2ce8f1ecbf2b20600401a8ca378014833838e89b48f62db21fbdb7 proof_len=59103 proof=df78cc5dbe6f802353668dc885d07432b2630a0b39cc19bdc8b03445e5de9087";

/// The golden line of the replayed one-hot schedule.
const GOLDEN_ONE_HOT: &str = "fp128_onehot_every_level final=30:1 commitments=ac9cdf80a38e8ea3247db86ebe58fe0791f8281ffcc9dd7fc2f6b16dbbd2cfc2 proof_len=57626 proof=36a87cc3aded839be82e33ad7ed81b35d8d3a8107fe6ae46a67356914a23e57a";

/// Plans the single-group schedule of `Cfg` at `num_vars` replaying
/// `levels`, its terminal at `d_A = 64`, checks that every fold is a
/// projected-L2 level and that the schedule's byte model is
/// `expected_bytes`, and returns the trusted catalog holding it, loaded
/// through the audit.
fn replayed_catalog<Cfg: CommitmentConfig>(
    num_vars: usize,
    levels: &[ReplayLevel],
    expected_bytes: usize,
) -> TrustedScheduleCatalog<Cfg> {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
    let policy = policy_of::<Cfg>(CHUNKING);
    let replay = ProjectedL2Replay {
        root: ReplayRoot::Replayed,
        levels,
        terminal_ring_dimension: Some(64),
    };
    let (planned, _) = find_schedule_replaying(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &policy,
        Cfg::ring_challenge_config,
        &replay,
    )
    .unwrap();
    let schedule = planned.schedule;
    assert_eq!(schedule.recursive_folds.len() + 1, levels.len());
    assert!(std::iter::once(&schedule.root)
        .chain(&schedule.recursive_folds)
        .all(|fold| fold.params.projected_l2.is_some()));
    assert_eq!(
        planned.estimate.estimated_proof_payload_bytes().unwrap(),
        expected_bytes
    );
    planned_trusted_catalog(&key, schedule, &policy, CHUNKING)
}

/// The replayed dense schedule at `2^26`, modelled at 61,619 bytes, proves at
/// its byte model, verifies and keeps its bytes.
#[test]
#[ignore = "proves a 2^26 witness"]
fn the_dense_every_level_schedule_proves_and_verifies() {
    common::run_on_large_stack(|| {
        const NUM_VARS: usize = 26;
        let catalog = replayed_catalog::<Fp128DenseEveryLevel>(NUM_VARS, &DENSE_LEVELS, 61_619);
        let fixture = Fixture::with_num_vars(catalog, NUM_VARS);
        let (commitment, proof) = fixture.prove_and_verify(
            |data| {
                fixture.scheme.batched_prove(
                    &fixture.setup,
                    data,
                    &fixture.backend,
                    SESSION,
                    BasisMode::Lagrange,
                )
            },
            |_| Vec::new(),
        );
        let layout = PolynomialGroupLayout::singleton(NUM_VARS);
        assert_golden(
            &golden_line("fp128_dense_every_level", layout, &commitment, &proof),
            GOLDEN_DENSE,
        );
    });
}

/// The replayed one-hot schedule at `2^30`, modelled at 59,574 bytes, proves
/// at its byte model, verifies and keeps its bytes.
#[test]
#[ignore = "proves a 2^30 witness"]
fn the_one_hot_every_level_schedule_proves_and_verifies() {
    common::run_on_large_stack(|| {
        const NUM_VARS: usize = 30;
        let catalog = replayed_catalog::<Fp128OneHotEveryLevel>(NUM_VARS, &ONE_HOT_LEVELS, 59_574);
        let line = prove_and_verify_one_hot(
            catalog,
            "fp128_onehot_every_level",
            PolynomialGroupLayout::singleton(NUM_VARS),
        );
        assert_golden(&line, GOLDEN_ONE_HOT);
    });
}
