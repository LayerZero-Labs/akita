//! W2R3's checked-in nv16 schedule with every recursive fold made
//! projected-L2, each after the first reading its predecessor's projected
//! witness at that witness's honest energy, and an `I32` terminal reading the
//! last, proves and verifies; with its last fold below its honest acceptance
//! cap, the audit refuses it.

use super::*;
use akita_params::{CommitmentPayloadMode, FoldParams, TerminalSource, WitnessCoeffBound};

/// Commitment digest, proof length and proof digest of the one-hot opening on
/// the two-chunk checked-in schedule with every recursive fold projected.
const GOLDEN_W2R3_EVERY_RECURSIVE_FOLD: &str = "fp128_onehot_w2r3_every_recursive_fold_projected final=16:1 commitments=a5ad8d85c307bb34b43589b417fa33d48ad48d220f8befff3471889f46647b9e proof_len=80530 proof=c4cbbefc3fe3e6b366a99025c956f7ae6ce21d623199eb824d94bdd83c6d38af";

/// A recursive fold of a checked-in schedule, by its opening method, chunk
/// count and payload mode, and the draw it makes as a projected-L2 level.
#[derive(Clone, Copy)]
struct ProjectedFold {
    opening_method: OpeningMethod,
    num_chunks: usize,
    payload_mode: CommitmentPayloadMode,
    draw: Draw,
}

/// The checked-in `Base` catalog's schedule for a group of `layout`, whose
/// recursive folds have the shapes of `folds`, as a `Cfg` catalog with each
/// fold made a projected-L2 level at its opening radix under its draw
/// ([`project_fold`]), each but the first reading its predecessor's projected
/// witness, and the terminal re-priced to read the last drawing the production
/// family unfiltered ([`project_every_recursive_fold`]).
fn every_recursive_fold_catalog<Base: CommitmentConfig, Cfg: CommitmentConfig>(
    chunking: ChunkedWitnessCfg,
    layout: PolynomialGroupLayout,
    folds: &[ProjectedFold],
) -> TrustedScheduleCatalog<Cfg> {
    edited_catalog::<Base, Cfg>(chunking, layout, |schedule, policy| {
        project_every_recursive_fold(schedule, policy, folds);
    })
}

/// Makes each recursive fold of `schedule`, of the shape of its entry in
/// `folds`, a projected-L2 level at its opening radix under that entry's draw
/// ([`project_fold`]), and re-prices the terminal to read the last, drawing
/// the production family at 64 unfiltered ([`reprice_terminal`]).
fn project_every_recursive_fold(
    schedule: &mut FoldSchedule,
    policy: &PlannerPolicy,
    folds: &[ProjectedFold],
) {
    let shape = |fold: &FoldParams| {
        (
            fold.params.opening_method(),
            fold.params.witness_chunk.num_chunks,
            fold.params.payload_mode,
        )
    };
    assert_eq!(
        schedule
            .recursive_folds
            .iter()
            .map(shape)
            .collect::<Vec<_>>(),
        folds
            .iter()
            .map(|fold| (fold.opening_method, fold.num_chunks, fold.payload_mode))
            .collect::<Vec<_>>()
    );
    for (index, fold) in folds.iter().enumerate() {
        let log_basis = schedule.recursive_folds[index]
            .params
            .open()
            .digits
            .log_basis;
        project_fold(schedule, policy, index, log_basis, fold.draw);
    }
    schedule.terminal.fold_challenge_config =
        FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
    reprice_terminal(schedule, policy);
}

/// The recursive folds of W2R3's checked-in nv16 schedule, each drawing the
/// production family at 64 unfiltered: packed folds 1 and 2 at `s = 64` on
/// two chunks, compressed then raw, then two evaluation-trace folds.
fn every_recursive_fold_shapes() -> [ProjectedFold; 4] {
    let draw = (
        FoldChallengeDistribution::production_for_ring_dim(64).unwrap(),
        ChallengeFilter::Unfiltered,
    );
    let packed = |payload_mode| ProjectedFold {
        opening_method: OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: 64,
        },
        num_chunks: 2,
        payload_mode,
        draw,
    };
    let evaluation_trace = ProjectedFold {
        opening_method: OpeningMethod::EvaluationTrace,
        num_chunks: 1,
        payload_mode: CommitmentPayloadMode::Raw,
        draw,
    };
    [
        packed(CommitmentPayloadMode::Compressed),
        packed(CommitmentPayloadMode::Raw),
        evaluation_trace,
        evaluation_trace,
    ]
}

/// The two-chunk one-hot checked-in schedule with every recursive fold a
/// projected-L2 level drawing the production family at 64 unfiltered:
/// packed folds 1 and 2 at `s = 64` on two chunks, compressed then raw, then
/// two evaluation-trace folds, where the certified `(31, 11)` shell leaves A's
/// rank unchanged at a larger acceptance cap. Each fold after the first
/// commits its predecessor's witness at that witness's honest energy, under a
/// `Closed` bound, and the terminal reads the last.
#[test]
fn every_recursive_fold_of_a_packed_schedule_projected_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let chunking = MultiChunkProfileId::W2R3.cfg();
        let layout = PolynomialGroupLayout::singleton(16);
        let folds = every_recursive_fold_shapes();
        let catalog = every_recursive_fold_catalog::<W2R3, Fp128OneHotW2R3ProjectedI32Terminal>(
            chunking, layout, &folds,
        );
        let schedule = catalog
            .resolve_key(&ScheduleLookupKey::single(layout))
            .unwrap()
            .schedule()
            .clone();
        assert_eq!(schedule.recursive_folds.len(), folds.len());
        for (fold, expected) in schedule.recursive_folds.iter().zip(&folds) {
            assert_eq!(
                (
                    fold.params.fold_challenge_config(),
                    fold.params
                        .projected_l2
                        .as_ref()
                        .map(|stored| stored.challenge_filter)
                ),
                (expected.draw.0, Some(expected.draw.1))
            );
        }
        for level in 1..=folds.len() {
            assert!(matches!(
                schedule.witness_coeff_abs(level).unwrap(),
                WitnessCoeffBound::Closed(_)
            ));
        }
        assert_eq!(schedule.terminal_source(), TerminalSource::ProjectedL2);
        let actual = prove_and_verify_one_hot(
            catalog,
            "fp128_onehot_w2r3_every_recursive_fold_projected",
            layout,
        );
        assert_golden(&actual, GOLDEN_W2R3_EVERY_RECURSIVE_FOLD);
    });
}

/// The every-level row of
/// [`every_recursive_fold_of_a_packed_schedule_projected_proves_and_verifies`]
/// with its last fold, which reads a projected-L2 witness, priced at half the
/// energy of its honest source: the level is consistent at that cap, and the
/// audit refuses it as below the honest prover's.
#[test]
fn the_audit_refuses_a_projected_fold_below_its_honest_acceptance_cap() {
    common::run_on_large_stack(|| {
        let chunking = MultiChunkProfileId::W2R3.cfg();
        let layout = PolynomialGroupLayout::singleton(16);
        let policy = policy_of::<Fp128OneHotW2R3ProjectedI32Terminal>(chunking);
        let catalog =
            akita_config::test_support::workspace_schedule_catalog::<W2R3>(chunking).unwrap();
        let row = catalog
            .resolve_key(&ScheduleLookupKey::single(layout))
            .unwrap();
        let (profiles, mut schedule) = (row.profiles().clone(), row.schedule().clone());
        let folds = every_recursive_fold_shapes();
        project_every_recursive_fold(&mut schedule, &policy, &folds);
        let last = folds.len() - 1;
        let source = honest_source(&schedule, &policy, last);
        assert!(matches!(source, HonestSource::ProjectedL2 { .. }));
        let lp = &mut schedule.recursive_folds[last].params;
        let energy = lp.honest_source_energy(source).unwrap().unwrap() / 2;
        let log_basis = lp.open().digits.log_basis;
        *lp = projected_draw(lp, &policy, energy, log_basis, folds[last].draw);
        carry_output(&mut schedule, &policy, last);
        reprice_terminal(&mut schedule, &policy);
        let error = ValidatedScheduleCatalog::try_new(
            Fp128OneHotW2R3ProjectedI32Terminal::schedule_family_name(),
            [(profiles, schedule)],
            &policy,
            Fp128OneHotW2R3ProjectedI32Terminal::ring_challenge_config,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("falls below the honest prover's"),
            "{error}"
        );
    });
}
