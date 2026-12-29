//! Shifts on coefficient-packed and reduced projected-L2 levels prove and
//! verify. The checked-in dense nv16 schedule with every recursive fold
//! projected and an `I32` terminal reading the last shifts `ẑ` and `ê` and
//! flips the compression digits of its packed, quotient-lift fold 1, and
//! shifts `ẑ`, `ê` and `t̂` and flips those of its reduced fold 2. The planned
//! dense schedule with a projected root shifts the root's `ẑ` and `ẑ`, `ê`
//! and `t̂` of its packed one-chunk fold 1, every recursive fold projected.
//! The checked-in dense nv14 schedule shifts `ê` and `t̂` of its fold 2 at
//! radix `2^4` under carry planes, which the audit admits only on a shifted
//! segment that needs one.

use super::*;
use akita_params::{
    shifted_field_segment_digits, CommitmentPayloadMode, FoldParams, GadgetDigits, TerminalSource,
};

/// Commitment digest, proof length and proof digest of the fixture opening on
/// the checked-in dense schedule with its packed fold 1 and reduced fold 2
/// shifted.
const GOLDEN_PACKED_AND_REDUCED_SHIFTED: &str = "fp128_dense_packed_and_reduced_shifted final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=77143 proof=18b4e54879dd1a760dc2bfeef37c9cfff9492374b5b5c69e485730b9bd452e8e";

/// Commitment digest, proof length and proof digest of the fixture opening on
/// the planned dense schedule with its projected root and packed fold 1
/// shifted.
const GOLDEN_ROOT_AND_PACKED_SHIFTED: &str = "fp128_dense_root_and_packed_shifted final=16:1 commitments=8ae7cc1af24acebcb8a098af80382b2afa9d4ccbde5f7f6651798b2d3c36aa20 proof_len=82444 proof=624beb1d83a738e0371df9dcf4a54acec89e0a5a74a92da5d1de8f677da08734";

/// Commitment digest, proof length and proof digest of the opening on the
/// checked-in dense nv14 schedule with its fold-2 `ê` and `t̂` shifted under
/// carry planes.
const GOLDEN_CARRY_PLANES: &str = "fp128_dense_carry_plane_shifted final=14:1 commitments=b3e0fc77831d6a452d6c63605fbbc53dc7c56ade0cace3422179b790aa9e2c3f proof_len=83232 proof=ffab469b2ad58b5f25cfb7d100ff8597a6ab577945f83ec4989c64a7a9a34e96";

/// The checked-in dense schedule whose fold 2 opens and commits its inner
/// image at radix `2^4` on 32 digits, the canonical depth of a 128-bit field.
const CARRY_PLANE_LAYOUT: PolynomialGroupLayout = PolynomialGroupLayout::singleton(14);

dense_projected_config!(
    /// The dense fp128 preset with a projected-L2 root on the digit-norm
    /// route, four response digits of radix `2^6`, under the `I32` terminal
    /// policy that a terminal reading a projected-L2 witness needs.
    Fp128DenseProjectedRootI32Terminal,
    "test_fp128_dense_projected_l2_root_i32_terminal",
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
    },
    TerminalResponsePolicyId::I32CellsSearchedRiceV1
);

/// What a projected-L2 level shifts and flips.
#[derive(Clone, Copy, Default)]
struct Shifts {
    response: bool,
    opening: bool,
    inner_image: bool,
    flip: bool,
}

impl Shifts {
    const ALL: Self = Self {
        response: true,
        opening: true,
        inner_image: true,
        flip: true,
    };

    /// Gives each field segment of `lp` that `self` shifts the depth its
    /// shift stores ([`shifted_field_segment_digits`]): one more digit, a
    /// carry plane, where the canonical depth leaves no room above the field.
    /// A segment with no stored depth, as at radix `2`, keeps its own for the
    /// audit to refuse. B's and D's widths follow when their keys are priced.
    fn deepen(self, lp: &mut CommittedGroupParams) {
        let modulus = lp.inner().matrix.sis_modulus_profile().modulus();
        if self.opening {
            if let Some(digits) = shifted_field_segment_digits(lp.open().digits, modulus) {
                lp.own_group_mut().opening.num_digits_open = digits.num_digits;
            }
        }
        if self.inner_image {
            if let Some(digits) = shifted_field_segment_digits(lp.outer().digits, modulus) {
                lp.own_group_mut().profile.outer.digits = digits;
            }
        }
    }

    /// Shifts the stored form of the projected-L2 level `lp` as `self` says.
    fn apply(self, lp: &mut CommittedGroupParams) {
        let response = lp.projected_response_digits().unwrap();
        let (opening, inner_image) = (lp.open().digits, lp.outer().digits);
        let modulus = lp.inner().matrix.sis_modulus_profile().modulus();
        let stored = lp.projected_l2.as_mut().unwrap();
        if self.response {
            assert!(stored.shift_response(response).unwrap());
        }
        if self.opening {
            assert!(stored
                .shift_field_segment(ProjectedCells::Opening, opening, modulus)
                .unwrap());
        }
        if self.inner_image {
            assert!(stored
                .shift_field_segment(ProjectedCells::InnerImage, inner_image, modulus)
                .unwrap());
        }
        stored.shifts.compression_flip = self.flip;
    }
}

/// Shifts the projected-L2 level `lp` as `shifts` says and prices its keys
/// under the shifted form ([`price_projected_keys`]). A's rank sizes `t̂`, so
/// when it moves, the stored form is rebuilt at the level's acceptance cap,
/// response radix and filter ([`attach_stored_form`]) and shifted again.
fn shift_level(lp: &mut CommittedGroupParams, policy: &PlannerPolicy, shifts: Shifts) {
    let planned = lp.projected_l2.clone().unwrap();
    loop {
        let rank = lp.inner().matrix.output_rank();
        shifts.apply(lp);
        price_projected_keys(lp, policy);
        if lp.inner().matrix.output_rank() == rank {
            return;
        }
        attach_stored_form(
            lp,
            policy,
            planned.response_acceptance_cap,
            planned.response_log_basis,
            planned.challenge_filter,
        );
    }
}

/// Makes each recursive fold of `schedule` a projected-L2 level at its
/// opening radix ([`project_fold`]), its response planes raised to a power of
/// two, drawing the production family at its packing subring, or at `d_A` for
/// an evaluation-trace fold, unfiltered; shifts the fold at index `i` as
/// `shifts[i]` says, at the depths its shifts store ([`Shifts::deepen`]), the
/// rest not at all ([`shift_level`]); and re-prices the terminal to read the
/// last, drawing the production family at 64 unfiltered
/// ([`reprice_terminal`]).
fn project_and_shift_every_recursive_fold(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    shifts: &[Shifts],
) {
    for fold in 0..schedule.recursive_folds.len() {
        let lp = &schedule.recursive_folds[fold].params;
        let ring_dimension = match lp.opening_method() {
            OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
            OpeningMethod::EvaluationTrace => lp.d_a(),
        };
        let draw = (
            FoldChallengeDistribution::production_for_ring_dim(ring_dimension).unwrap(),
            ChallengeFilter::Unfiltered,
        );
        let log_basis = lp.open().digits.log_basis;
        let fold_shifts = shifts.get(fold).copied().unwrap_or_default();
        let lp = &mut schedule.recursive_folds[fold].params;
        // A projected level's response planes are a power of two in number.
        let planes = lp.num_digits_fold().next_power_of_two();
        lp.own_group_mut().opening.num_digits_fold = planes;
        fold_shifts.deepen(lp);
        project_fold(schedule, policy, fold, log_basis, draw);
        shift_level(
            &mut schedule.recursive_folds[fold].params,
            policy,
            fold_shifts,
        );
        carry_output(schedule, policy, fold);
    }
    schedule.terminal.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
    reprice_terminal(schedule, policy);
}

/// A recursive fold's opening method, relation mode, chunk count and payload.
fn fold_shape(
    fold: &FoldParams,
) -> (
    OpeningMethod,
    RingRelationMode,
    usize,
    CommitmentPayloadMode,
) {
    let lp = &fold.params;
    (
        lp.opening_method(),
        lp.ring_relation_mode,
        lp.witness_chunk.num_chunks,
        lp.payload_mode,
    )
}

/// Proves and verifies the opening of one dense polynomial of `layout` under
/// `catalog`, matching the schedule's byte model and rejecting a wrong
/// claim, and returns its golden line labelled `label`.
fn prove_dense<Cfg: CommitmentConfig<Field = F, ExtField = E>>(
    catalog: TrustedScheduleCatalog<Cfg>,
    layout: PolynomialGroupLayout,
    label: &str,
) -> String {
    let fixture = Fixture::<Cfg>::with_num_vars(catalog, layout.num_vars());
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
    golden_line(label, layout, &commitment, &proof)
}

/// The checked-in dense nv16 schedule packs fold 1 at `s = 128` under quotient
/// lift and reduces fold 2, both compressed on one chunk. With every recursive
/// fold projected, fold 1 shifts `ẑ` and `ê` and flips its compression digits,
/// and fold 2, after a projected predecessor, also shifts `t̂`.
#[test]
fn shifted_packed_and_reduced_folds_prove_and_verify() {
    common::run_on_large_stack(|| {
        let layout = PolynomialGroupLayout::singleton(NV);
        let catalog = edited_catalog::<fp128::Dense, Fp128DenseProjectedI32Terminal>(
            CHUNKING,
            layout,
            |schedule, policy| {
                let compressed_one_chunk =
                    |method, mode| (method, mode, 1, CommitmentPayloadMode::Compressed);
                assert_eq!(
                    schedule.recursive_folds[..2]
                        .iter()
                        .map(fold_shape)
                        .collect::<Vec<_>>(),
                    [
                        compressed_one_chunk(
                            OpeningMethod::SubringCoefficientPacking {
                                challenge_subring_dimension: 128,
                            },
                            RingRelationMode::QuotientLift,
                        ),
                        compressed_one_chunk(
                            OpeningMethod::EvaluationTrace,
                            RingRelationMode::ReducedEvaluation,
                        ),
                    ]
                );
                let fold_one = Shifts {
                    inner_image: false,
                    ..Shifts::ALL
                };
                project_and_shift_every_recursive_fold(schedule, policy, &[fold_one, Shifts::ALL]);
            },
        );
        let schedule = catalog
            .resolve_key(&ScheduleLookupKey::single(layout))
            .unwrap()
            .schedule()
            .clone();
        assert_eq!(schedule.terminal_source(), TerminalSource::ProjectedL2);
        let actual = prove_dense(catalog, layout, "fp128_dense_packed_and_reduced_shifted");
        assert_golden(&actual, GOLDEN_PACKED_AND_REDUCED_SHIFTED);
    });
}

/// The planner's dense schedule with a projected root packs its fold 1 on one
/// chunk. The root shifts `ẑ`; with every recursive fold projected, fold 1
/// shifts `ẑ`, `ê` and `t̂`, whose `T_T` the root's shift message carries.
#[test]
fn a_shifted_projected_root_and_packed_fold_one_prove_and_verify() {
    common::run_on_large_stack(|| {
        type Cfg = Fp128DenseProjectedRootI32Terminal;
        validate_config_policy::<Cfg>(CHUNKING).unwrap();
        let layout = PolynomialGroupLayout::singleton(NV);
        let key = ScheduleLookupKey::single(layout);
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
        assert!(schedule.root.params.projected_l2.is_some());
        let (method, _, num_chunks, _) = fold_shape(&schedule.recursive_folds[0]);
        assert!(
            matches!(method, OpeningMethod::SubringCoefficientPacking { .. }) && num_chunks == 1,
            "{method:?} on {num_chunks} chunks"
        );
        let root = &mut schedule.root.params;
        let rank = root.inner().matrix.output_rank();
        Shifts {
            response: true,
            ..Shifts::default()
        }
        .apply(root);
        // The shift moves the root's `cap_Z2`; A re-priced there keeps its
        // rank, so the root's geometry and output stand.
        price_projected_a(root, &policy);
        assert_eq!(root.inner().matrix.output_rank(), rank);
        let fold_one = Shifts {
            flip: false,
            ..Shifts::ALL
        };
        project_and_shift_every_recursive_fold(&mut schedule, &policy, &[fold_one]);
        let catalog = planned_trusted_catalog::<Cfg>(&key, schedule, &policy, CHUNKING);
        let actual = prove_dense(catalog, layout, "fp128_dense_root_and_packed_shifted");
        assert_golden(&actual, GOLDEN_ROOT_AND_PACKED_SHIFTED);
    });
}

/// The checked-in dense nv14 schedule with every recursive fold projected,
/// its fold 2 shifting `ê` and `t̂` after a projected fold 1 ([`Shifts`]).
fn carry_plane_edit(schedule: &mut FoldSchedule, policy: &PlannerPolicy) {
    let segments = Shifts {
        opening: true,
        inner_image: true,
        ..Shifts::default()
    };
    project_and_shift_every_recursive_fold(schedule, policy, &[Shifts::default(), segments]);
}

/// The checked-in dense nv14 schedule reduces fold 2 at radix `2^4` on 32
/// digits, where a top-carry shift leaves the balanced range: the decomposition
/// centers at `7·(2^128 − 1)/15`, past the top digit's reach `7·16^31`. With
/// every recursive fold projected, fold 2 shifts `ê` and `t̂` under carry
/// planes, 33 digits each, which widen B and D and the next witness.
#[test]
fn carry_plane_segments_prove_and_verify() {
    common::run_on_large_stack(|| {
        let canonical = GadgetDigits::new(4, 32);
        let carry = GadgetDigits::new(4, 33);
        let catalog = edited_catalog::<fp128::Dense, Fp128DenseProjectedI32Terminal>(
            CHUNKING,
            CARRY_PLANE_LAYOUT,
            |schedule, policy| {
                let fold_two = &schedule.recursive_folds[1].params;
                assert_eq!(
                    (fold_two.open().digits, fold_two.outer().digits),
                    (canonical, canonical)
                );
                carry_plane_edit(schedule, policy);
                let fold_two = &schedule.recursive_folds[1].params;
                assert_eq!(
                    (fold_two.open().digits, fold_two.outer().digits),
                    (carry, carry)
                );
            },
        );
        let actual = prove_dense(
            catalog,
            CARRY_PLANE_LAYOUT,
            "fp128_dense_carry_plane_shifted",
        );
        assert_golden(&actual, GOLDEN_CARRY_PLANES);
    });
}

/// The audit admits a carry plane only on a shifted segment whose canonical
/// depth needs one: the carry-plane schedule with its fold-2 `ê` shift dropped
/// stores `ê` past the field decomposition, and that fold with `ê` shifted at
/// the canonical depth stores one digit too few. A shifted binary `t̂`, whose
/// balanced digits `{−1, 0}` hold no shift, has no stored depth at all.
#[test]
fn the_audit_admits_a_carry_plane_only_where_a_shift_needs_it() {
    common::run_on_large_stack(|| {
        let refusal = |edit: fn(&mut FoldSchedule, &PlannerPolicy)| {
            audited_edit::<fp128::Dense, Fp128DenseProjectedI32Terminal>(
                CHUNKING,
                CARRY_PLANE_LAYOUT,
                edit,
            )
            .unwrap_err()
            .to_string()
        };
        let unshifted = refusal(|schedule, policy| {
            carry_plane_edit(schedule, policy);
            let stored = schedule.recursive_folds[1].params.projected_l2.as_mut();
            stored.unwrap().shifts.opening = false;
        });
        assert!(
            unshifted.contains("outside the field decomposition"),
            "{unshifted}"
        );
        let shallow = refusal(|schedule, policy| {
            project_and_shift_every_recursive_fold(schedule, policy, &[]);
            let stored = schedule.recursive_folds[1].params.projected_l2.as_mut();
            stored.unwrap().shifts.opening = true;
        });
        assert!(shallow.contains("noncanonical"), "{shallow}");
        let binary = refusal(|schedule, policy| {
            let profile = &mut schedule.recursive_folds[1].params.own_group_mut().profile;
            profile.outer.digits = GadgetDigits::new(1, 128);
            carry_plane_edit(schedule, policy);
        });
        assert!(binary.contains("no balanced stored depth"), "{binary}");
    });
}
