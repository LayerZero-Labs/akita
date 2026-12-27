//! Planned dense and one-hot schedules whose root is the projected-L2 level,
//! its cells bounded by the committed source, prove and verify with the
//! cheapest suffix after it, each pinned by a golden line. A commitment whose
//! profile names another Euclidean key than its trusted row's is refused.

use super::{
    assert_golden, common, golden_line, planned_trusted_catalog, prove_and_verify_one_hot, Fixture,
    CHUNKING, NV, SESSION,
};
use akita_config::{
    policy_of, proof_optimized::fp128, validate_config_policy, CommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::sis::SisKey;
use akita_params::{
    BasisMode, CommitmentPayloadMode, OuterCommitMatrixParams, PolynomialGroupLayout,
    ProjectedL2Levels, ProjectedL2Placement, ProjectedResponseDigits, ScheduleLookupKey,
    SisL2TableKey, SisModulusProfileId, TerminalResponsePolicyId,
};
use akita_planner::{ProjectedL2Suffix, TestRelationModeFilter};
use akita_types::CommittedGroup;
use akita_verifier::SetupPolicy;

/// Commitment digest, proof length and proof digest of the fixture opening on
/// the planned dense schedule whose root is projected.
const GOLDEN_ROOT: &str = "fp128_dense_projected_root final=16:1 commitments=b46c37dc0764b2b157dd77b88135a0999e082433bb9d62d4f4d3fb928bc1ac02 proof_len=68689 proof=392c9953c2cf37867bb6f59ece8070b65bb81d0cf7eba6869d75f93cb39657e0";

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the planned schedule whose root is projected.
const GOLDEN_ONE_HOT_ROOT: &str = "fp128_onehot_projected_root final=16:1 commitments=7e76605468fd5d61c8181d425a2c7e26637a1a0cfa82c9a12373527b741177a8 proof_len=64977 proof=dd748fb7d1c11f35ca92ea1ab61f50d228a2714f0d282a606f555d51fab9c031";

/// A config with every parameter of the fp128 preset `$preset` but its ring
/// dimension schedule `$rings` and the projected-L2 placement `$placement`.
macro_rules! projected_root_config {
    ($(#[$doc:meta])* $config:ident, $preset:ty, $family:literal, $rings:expr, $placement:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        struct $config;

        impl CommitmentConfig for $config {
            type Field = <$preset as CommitmentConfig>::Field;
            type ExtField = <$preset as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule = $rings;

            fn decomposition() -> akita_params::DecompositionParams {
                <$preset>::decomposition()
            }
            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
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
            fn terminal_response_policy() -> TerminalResponsePolicyId {
                <$preset>::terminal_response_policy()
            }
            fn projected_l2_placement() -> Option<ProjectedL2Placement> {
                Some($placement)
            }
            fn schedule_family_name() -> &'static str {
                $family
            }
        }
    };
}

projected_root_config!(
    /// The dense fp128 preset with a projected-L2 root on the digit-norm
    /// route, four response digits of radix `2^6`.
    Fp128DenseProjectedRoot,
    fp128::Dense,
    "test_fp128_dense_projected_l2_root",
    fp128::Dense::RING_DIMENSION_SCHEDULE,
    ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: 0,
            response_digits: ProjectedResponseDigits::DigitNorm {
                fold_digits: 4,
                log_basis: 6,
            },
        },
        outer_opening_ring_dims: &[64, 128],
        opening_basis_range: <fp128::Dense as CommitmentConfig>::opening_basis_range(),
    }
);
projected_root_config!(
    /// The one-hot fp128 preset with a `Direct` projected-L2 root, whose B
    /// and D the planner also searches at ring dimension 32.
    Fp128OneHotProjectedRoot,
    fp128::OneHot,
    "test_fp128_onehot_projected_l2_root",
    akita_config::RingDimensionSchedule {
        potential_b_dimensions: &[32, 64, 128],
        potential_d_dimensions: &[32, 64, 128],
        ..fp128::OneHot::RING_DIMENSION_SCHEDULE
    },
    ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: 0,
            response_digits: ProjectedResponseDigits::Direct,
        },
        outer_opening_ring_dims: &[32],
        opening_basis_range: <fp128::OneHot as CommitmentConfig>::opening_basis_range(),
    }
);

/// Plans the single-group schedule of `Cfg` for `layout` with its
/// projected-L2 root required and the cheapest suffix after it, checks that
/// the root, and only the root, is projected, with the placement's response
/// digits and a compressed payload, and returns the trusted catalog holding
/// the schedule.
fn projected_root_catalog<Cfg: CommitmentConfig>(
    layout: PolynomialGroupLayout,
) -> TrustedScheduleCatalog<Cfg> {
    validate_config_policy::<Cfg>(CHUNKING).unwrap();
    let key = ScheduleLookupKey::single(layout);
    let policy = policy_of::<Cfg>(CHUNKING);
    let schedule = akita_planner::find_schedule_with_required_projected_l2_level(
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
    let root = &schedule.root.params;
    assert!(root.projected_l2.is_some());
    let Some(ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            response_digits, ..
        },
        ..
    }) = policy.projected_l2
    else {
        panic!("a projected root config places one level");
    };
    assert_eq!(root.num_digits_fold(), response_digits.fold_digits());
    assert_eq!(root.payload_mode, CommitmentPayloadMode::Compressed);
    assert!(schedule
        .recursive_folds
        .iter()
        .all(|fold| fold.params.projected_l2.is_none()));
    planned_trusted_catalog(&key, schedule, &policy, CHUNKING)
}

/// The planner's dense schedule with a projected-L2 root, its committed
/// source's packed coefficients bounding the root's cells, and the cheapest
/// suffix after it.
#[test]
fn a_planned_projected_root_proves_verifies_and_keeps_its_bytes() {
    common::run_on_large_stack(|| {
        let fixture = Fixture::<Fp128DenseProjectedRoot>::new(projected_root_catalog(
            PolynomialGroupLayout::singleton(NV),
        ));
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
        let layout = PolynomialGroupLayout::singleton(NV);
        let actual = golden_line("fp128_dense_projected_root", layout, &commitment, &proof);
        assert_golden(&actual, GOLDEN_ROOT);
    });
}

/// A projected root's commitment whose B matrix names another Euclidean
/// collision bucket than the trusted row's, at the same rank, is refused
/// against the row before a proof byte is read.
#[test]
fn a_projected_root_commitment_on_another_euclidean_key_is_refused() {
    common::run_on_large_stack(|| {
        let fixture = Fixture::<Fp128DenseProjectedRoot>::new(projected_root_catalog(
            PolynomialGroupLayout::singleton(NV),
        ));
        let (commitment, point, opening, prover_data) = fixture.commit();
        let mut profile = *commitment.profile();
        let SisKey::L2(key) = profile.outer.matrix.security_key() else {
            panic!("a projected root's B is priced on the Euclidean table");
        };
        let (width, rank) = (
            profile.outer.matrix.input_width(),
            profile.outer.matrix.output_rank(),
        );
        profile.outer.matrix = (1..=84)
            .map(|exponent| SisL2TableKey {
                collision_l2_sq: 1u128 << exponent,
                ..key
            })
            .filter(|other| *other != key)
            .filter_map(|other| {
                OuterCommitMatrixParams::try_new_l2_with_min_rank(other, width).ok()
            })
            .find(|matrix| matrix.output_rank() == rank)
            .expect("another collision bucket at B's rank");
        let tampered = CommittedGroup::new(profile, commitment.commitment().clone()).unwrap();
        let error = fixture
            .verify(
                &[],
                prover_data.selection(),
                (&tampered, &point, opening),
                SetupPolicy::Check(None),
            )
            .unwrap_err();
        assert!(
            matches!(&error, AkitaError::InvalidInput(message)
                if message.contains("do not match the selected schedule row")),
            "{error:?}"
        );
    });
}

/// The planner's one-hot schedule with a `Direct` projected-L2 root, its
/// committed source's one-hot cells bounding the root's, and the cheapest
/// suffix after it.
#[test]
fn a_planned_projected_one_hot_root_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let layout = PolynomialGroupLayout::singleton(NV);
        let catalog = projected_root_catalog::<Fp128OneHotProjectedRoot>(layout);
        let actual = prove_and_verify_one_hot(catalog, "fp128_onehot_projected_root", layout);
        assert_golden(&actual, GOLDEN_ONE_HOT_ROOT);
    });
}
