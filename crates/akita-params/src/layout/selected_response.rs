//! Fixed mixed-root geometry from the frozen selected bundle. These constants
//! implement that geometry and do not admit another profile or smaller shape.

pub const ROOT_RESPONSE_RADIX: u32 = 16;
pub const ROOT_RESPONSE_DIGITS: usize = 4;
pub const ROOT_RESPONSE_INTERVAL: (i32, i32) = (-34_952, 30_583);
pub const ROOT_HONEST_RESPONSE_ABS_BOUND: u32 = 23_552;
pub const ROOT_IMAGE_RADIX: u32 = 8;
pub const ROOT_IMAGE_DIGITS: usize = 10;
pub const ROOT_IMAGE_WINDOW: (i32, i32) = (-613_566_756, 460_175_067);
pub const ROOT_SEGMENT_CELLS: [usize; 5] = [16_777_216, 15_728_640, 65_536, 2_304, 1_536];
pub const ROOT_PHYSICAL_CELLS: usize = 32_575_232;
pub const ROOT_DOMAIN_CELLS: usize = 33_554_432;
pub const TYPED_PREFIX_NATURAL_CELLS: usize = 37_291_008;
pub const TYPED_PREFIX_DOMAIN_CELLS: usize = 67_108_864;
pub const ROOT_RESIDUAL_BOUND: u128 = 18_676_911_441_073_729_536;
pub const ROOT_PROJECTION_BOUND: u128 = 19_492_511_106_907_214_763_728_671_604_736;
pub const ROOT_PROJECTION_BYTES: usize = 14;
pub const ROOT_PROJECTION_COUNT: usize = 7;

/// Exact first ordinary receiver profile, projected from the frozen bundle.
/// This reuses audited matrix constructors; it is not a schedule search/fallback.
pub fn typed_prefix_commitment_profile(
) -> Result<crate::GroupCommitPhaseParams, akita_error::AkitaError> {
    use crate::sis::{SisModulusProfileId, SisSecurityPolicyId, SisTableDigest};
    use crate::{
        BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
        InnerCommitMatrixParams, OuterCommitMatrixParams, PolynomialGroupLayout, RoleParams,
    };
    let policy = SisSecurityPolicyId::Quantum169BitADPS16;
    let digest = SisTableDigest::CURRENT;
    let modulus = SisModulusProfileId::Q128Offset275;
    let profile = GroupCommitPhaseParams {
        version: GroupCommitPhaseParams::VERSION,
        group: PolynomialGroupLayout::new(26, 1),
        blocks: BlockGeometry::new(262_144, 1024, 256),
        outer_slice_count: CommitmentSliceCount::ONE,
        inner: RoleParams::new(
            GadgetDigits::new(11, 12),
            InnerCommitMatrixParams::try_new(
                policy,
                digest,
                modulus,
                7,
                12_288,
                2_080_374_660,
                256,
            )?,
        ),
        outer: RoleParams::new(
            GadgetDigits::new(6, 22),
            OuterCommitMatrixParams::try_new(policy, digest, modulus, 4, 157_696, 63, 64)?,
        ),
    };
    profile.validate_frozen_precommit(128)?;
    Ok(profile)
}

// Derived only from ordinary_recursive_folds in the immutable PCS bundle.
// These are concrete runtime parameters, not a second lookup/admission catalog.
struct FrozenFold {
    input: usize,
    output: usize,
    vars: usize,
    elements: usize,
    positions: usize,
    blocks: usize,
    degree: usize,
    log_basis: u32,
    digits: usize,
    rank: usize,
    width: usize,
    bound: u128,
    b_width: usize,
    d_width: usize,
}
const ORDINARY_FOLDS: [FrozenFold; 6] = [
    FrozenFold {
        input: 32575232,
        output: 27728896,
        vars: 25,
        elements: 127247,
        positions: 2048,
        blocks: 63,
        degree: 256,
        log_basis: 4,
        digits: 1,
        rank: 7,
        width: 2048,
        bound: 32505732,
        b_width: 38808,
        d_width: 14036,
    },
    FrozenFold {
        input: 27728896,
        output: 3065344,
        vars: 25,
        elements: 433264,
        positions: 8192,
        blocks: 53,
        degree: 64,
        log_basis: 6,
        digits: 1,
        rank: 19,
        width: 8192,
        bound: 53477172,
        b_width: 22154,
        d_width: 1166,
    },
    FrozenFold {
        input: 3065344,
        output: 1001472,
        vars: 22,
        elements: 47896,
        positions: 2048,
        blocks: 24,
        degree: 64,
        log_basis: 6,
        digits: 1,
        rank: 17,
        width: 2048,
        bound: 53477172,
        b_width: 8976,
        d_width: 528,
    },
    FrozenFold {
        input: 1001472,
        output: 595968,
        vars: 20,
        elements: 15648,
        positions: 2048,
        blocks: 8,
        degree: 64,
        log_basis: 6,
        digits: 1,
        rank: 17,
        width: 2048,
        bound: 53477172,
        b_width: 2992,
        d_width: 176,
    },
    FrozenFold {
        input: 595968,
        output: 450048,
        vars: 20,
        elements: 9312,
        positions: 1024,
        blocks: 10,
        degree: 64,
        log_basis: 6,
        digits: 1,
        rank: 17,
        width: 1024,
        bound: 53477172,
        b_width: 3740,
        d_width: 220,
    },
    FrozenFold {
        input: 450048,
        output: 374016,
        vars: 19,
        elements: 7032,
        positions: 1024,
        blocks: 7,
        degree: 64,
        log_basis: 6,
        digits: 1,
        rank: 17,
        width: 1024,
        bound: 53477172,
        b_width: 2618,
        d_width: 154,
    },
];
/// Exact selected ordinary receiver. No schedule search or alternate profile.
pub fn ordinary_fold_parameters(
    level: usize,
) -> Result<crate::FoldParams, akita_error::AkitaError> {
    use crate::sis::{SisModulusProfileId, SisSecurityPolicyId, SisTableDigest};
    use crate::{
        BlockGeometry, ChunkedWitnessCfg, CommitmentPayloadMode, CommitmentSliceCount,
        CommittedGroupParams, CommittedSourceEncoding, FoldParams, GadgetDigits,
        GroupCommitPhaseParams, GroupOpenPhaseParams, GroupOpeningPlan, InnerCommitMatrixParams,
        OpenCommitMatrixParams, OpeningMethod, OuterCommitMatrixParams, PolynomialGroupLayout,
        RingRelationMode, RoleParams,
    };
    use akita_challenges::{FoldChallengeDistribution, SparseChallengeConfig};
    let r = ORDINARY_FOLDS
        .get(level)
        .ok_or_else(|| akita_error::AkitaError::InvalidSetup("selected fold outside0..6".into()))?;
    let policy = SisSecurityPolicyId::Quantum169BitADPS16;
    let digest = SisTableDigest::CURRENT;
    let modulus = SisModulusProfileId::Q128Offset275;
    let profile = GroupCommitPhaseParams {
        version: GroupCommitPhaseParams::VERSION,
        group: PolynomialGroupLayout::new(r.vars, 1),
        blocks: BlockGeometry::new(r.elements, r.positions, r.blocks),
        outer_slice_count: CommitmentSliceCount::ONE,
        inner: RoleParams::new(
            GadgetDigits::new(r.log_basis, r.digits),
            InnerCommitMatrixParams::try_new(
                policy, digest, modulus, r.rank, r.width, r.bound, r.degree,
            )?,
        ),
        outer: RoleParams::new(
            GadgetDigits::new(6, 22),
            OuterCommitMatrixParams::try_new(policy, digest, modulus, 3, r.b_width, 63, 64)?,
        ),
    };
    profile.validate_frozen_precommit(128)?;
    let config = if level == 0 {
        FoldChallengeDistribution::pm1_only(31)
    } else {
        SparseChallengeConfig {
            count_pm1: 31,
            count_pm2: 10,
        }
        .into()
    };
    let method = if level == 0 {
        OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: 128,
        }
    } else {
        OpeningMethod::EvaluationTrace
    };
    let opening = GroupOpeningPlan {
        opening_method: method,
        fold_challenge_config: config,
        log_basis_open: 6,
        num_digits_open: 22,
        num_digits_fold: 3,
    };
    let mut groups = Vec::new();
    if level == 0 {
        groups.push(GroupOpenPhaseParams {
            profile: typed_prefix_commitment_profile()?,
            opening: GroupOpeningPlan {
                num_digits_fold: 4,
                ..opening
            },
            setup_natural_len: Some(TYPED_PREFIX_NATURAL_CELLS),
        });
    }
    groups.push(GroupOpenPhaseParams {
        profile,
        opening,
        setup_natural_len: None,
    });
    let params = CommittedGroupParams::try_new(
        groups,
        OpenCommitMatrixParams::try_new(policy, digest, modulus, 3, r.d_width, 63, 64)?,
        CommitmentPayloadMode::Raw,
        if level == 0 {
            RingRelationMode::QuotientLift
        } else {
            RingRelationMode::ReducedEvaluation
        },
        CommittedSourceEncoding::CanonicalCoefficientTable,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    Ok(FoldParams {
        params,
        input_witness_len: r.input,
        output_witness_len: r.output,
    })
}

/// Actual ordinary continuation after the selected native root. Resource0 is
/// wire receiver1; resource6 is terminal7. The first Raw receiver opens the
/// typed prefix as group0 and the root witness as group1.
///
/// This is a resource plan, not a legacy compressed-root schedule: it must not
/// pass through `FoldSchedule::validate_structure` or legacy proof admission.
/// Constructing it grants neither a proof lease nor setup/source admission.
pub fn continuation_resource_plan(
) -> Result<(crate::FoldSchedule, crate::OpeningClaimsLayout), akita_error::AkitaError> {
    let plan = crate::FoldSchedule {
        root_accumulated_setup_prefix_len: TYPED_PREFIX_DOMAIN_CELLS,
        root: ordinary_fold_parameters(0)?,
        recursive_folds: (1..6)
            .map(ordinary_fold_parameters)
            .collect::<Result<_, _>>()?,
        terminal: super::selected_terminal::terminal_parameters()?,
    };
    let layout = crate::OpeningClaimsLayout::from_groups(vec![
        crate::PolynomialGroupLayout::new(26, 1),
        crate::PolynomialGroupLayout::new(25, 1),
    ])?;
    Ok((plan, layout))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_root_constants_match_frozen_bundle_and_exact_integer_bounds() {
        let geometric = |radix: u128, digits: u32| (0..digits).map(|i| radix.pow(i)).sum::<u128>();
        assert_eq!(
            8 * geometric(16, 4),
            ROOT_RESPONSE_INTERVAL.0.unsigned_abs() as u128
        );
        assert_eq!(7 * geometric(16, 4), ROOT_RESPONSE_INTERVAL.1 as u128);
        assert_eq!(
            4 * geometric(8, 10),
            ROOT_IMAGE_WINDOW.0.unsigned_abs() as u128
        );
        let residual = 972u128 * 4096 * 134_216_676 * 34_952 + 256 * 92 * 613_566_756;
        assert_eq!(residual, ROOT_RESIDUAL_BOUND);
        assert_eq!(268_433_352 * 6 * 648 * residual, ROOT_PROJECTION_BOUND);
        const {
            assert!(ROOT_PROJECTION_BOUND < (1u128 << 111));
            assert!(2 * ROOT_PROJECTION_BOUND < u128::MAX - 274);
        }
        assert_eq!(
            ROOT_SEGMENT_CELLS.iter().sum::<usize>(),
            ROOT_PHYSICAL_CELLS
        );
    }

    #[test]
    fn selected_continuation_is_actual_raw_resource_plan_without_legacy_admission() {
        let (plan, layout) = continuation_resource_plan().unwrap();
        assert_eq!(plan.root_accumulated_setup_prefix_len, 1 << 26);
        assert_eq!(
            layout.groups(),
            &[
                crate::PolynomialGroupLayout::new(26, 1),
                crate::PolynomialGroupLayout::new(25, 1),
            ]
        );
        let folds = std::iter::once(&plan.root).chain(plan.recursive_folds.iter());
        let expected = [
            (32_575_232, 27_728_896, 256),
            (27_728_896, 3_065_344, 64),
            (3_065_344, 1_001_472, 64),
            (1_001_472, 595_968, 64),
            (595_968, 450_048, 64),
            (450_048, 374_016, 64),
        ];
        for (fold, (input, output, degree)) in folds.zip(expected) {
            assert_eq!(
                (fold.input_witness_len, fold.output_witness_len),
                (input, output)
            );
            assert_eq!(fold.params.d_a(), degree);
            assert_eq!(fold.params.payload_mode, crate::CommitmentPayloadMode::Raw);
        }
        let mut counts = vec![layout.num_groups()];
        counts.extend(plan.recursive_folds.iter().map(|f| f.params.groups().len()));
        counts.push(1);
        assert_eq!(counts, [2, 1, 1, 1, 1, 1, 1]);
        assert_eq!(plan.terminal.input_witness_len, 374_016);
        assert!(plan.validate_structure().is_err());
    }
}
