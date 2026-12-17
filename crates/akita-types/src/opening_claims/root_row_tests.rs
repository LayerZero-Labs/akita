use super::*;
use crate::{GrindingReplay, ProverGrinding, VerifierGrinding};
use akita_params::{ChallengeFieldOrder, GrindingPlan, GrindingRun};
use akita_transcript::{ext_challenge, new_prover_channel, new_verifier_channel};
use jolt_field::{Ext2, One, Prime64Offset59};

type Base = Prime64Offset59;
type Ext = Ext2<Base>;
const ROOT: GrindingSite = GrindingSite::EvaluationBatch { level: 0 };
const SUFFIX: GrindingSite = GrindingSite::EvaluationBatch { level: 1 };
const REDUCTION: GrindingSite = GrindingSite::ExtensionOpeningClaimBatch { level: 0 };
const POWERS: RootRowBatching = RootRowBatching::TwoSingletonPowers;

fn pair() -> OpeningClaimsLayout {
    OpeningClaimsLayout::from_groups(vec![
        PolynomialGroupLayout::singleton(10),
        PolynomialGroupLayout::singleton(8),
    ])
    .unwrap()
}

fn plan(sites: &[GrindingSite]) -> GrindingPlan {
    let order = ChallengeFieldOrder::from_field(64, 2, u128::from(u64::MAX - 58)).unwrap();
    let runs = sites
        .iter()
        .map(|&site| GrindingRun::proof_of_work(site, 2, order).unwrap())
        .collect();
    GrindingPlan::new(runs, order).unwrap()
}

#[test]
fn root_row_plan_binds_the_choice_without_changing_work() {
    let independent = plan(&[ROOT]);
    let powers = independent
        .clone()
        .with_root_row_batching(POWERS, &pair())
        .unwrap();
    assert_eq!(powers.runs(), independent.runs());
    assert_eq!(powers.total_nonce_bits(), independent.total_nonce_bits());
    let old = independent.canonical_bytes().unwrap();
    let new = powers.canonical_bytes().unwrap();
    assert_eq!(
        old.strip_prefix(b"akita/grinding-plan/v1").unwrap(),
        new.strip_prefix(b"akita/grinding-plan/root-row-powers/v1")
            .unwrap()
    );
    assert_ne!(independent.digest().unwrap(), powers.digest().unwrap());
    if matches!(
        jolt_transcript::DIGEST_HASH,
        jolt_transcript::DigestHash::Sha3_256
    ) {
        assert_eq!(
            powers.digest().unwrap(),
            [
                145, 219, 189, 20, 213, 178, 67, 4, 88, 249, 211, 111, 83, 245, 26, 57, 6, 47, 221,
                41, 89, 78, 72, 253, 233, 71, 46, 117, 52, 78, 133, 164,
            ]
        );
    }
}

#[test]
fn root_row_both_roles_match_the_draw_and_continuation_at_each_site() {
    let layout = pair();
    for mode in [RootRowBatching::Independent, POWERS] {
        let sites = [REDUCTION, ROOT, SUFFIX];
        let plan = plan(&sites).with_root_row_batching(mode, &layout).unwrap();
        let mut reference = new_prover_channel(b"row-replay");
        let mut oracle = ProverGrinding::new(&mut reference, &plan);
        let mut expected = Vec::new();
        for site in sites {
            let row = if site == ROOT && mode == POWERS {
                vec![
                    Ext::one(),
                    oracle.grinded_ext_challenge::<Ext>(site).unwrap(),
                ]
            } else {
                oracle.grinded_ext_challenges::<Ext>(site, 2).unwrap()
            };
            let next = ext_challenge::<Ext, _>(oracle.state_mut(), Default::default()).unwrap();
            expected.push((site, row, next));
        }
        oracle.finish().unwrap();

        let mut state = new_prover_channel(b"row-replay");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        for (site, row, next) in &expected {
            let actual = row_coefficients::<Base, Ext, _>(&layout, *site, &mut prover).unwrap();
            assert_eq!(&actual, row);
            assert_eq!(
                ext_challenge::<Ext, _>(prover.state_mut(), Default::default()).unwrap(),
                *next
            );
        }
        prover.finish().unwrap();
        assert_eq!(state.narg_string(), reference.narg_string());

        let mut state = new_verifier_channel(b"row-replay", state.narg_string());
        let mut verifier = VerifierGrinding::new(&mut state, &plan);
        for (site, row, next) in expected {
            let actual = row_coefficients::<Base, Ext, _>(&layout, site, &mut verifier).unwrap();
            assert_eq!(actual, row);
            assert_eq!(
                ext_challenge::<Ext, _>(verifier.state_mut(), Default::default()).unwrap(),
                next
            );
        }
        verifier.finish().unwrap().check_eof(state).unwrap();
    }
}

#[test]
fn root_row_powers_require_the_exact_layout_and_work() {
    let valid = pair();
    for sites in [&[][..], &[SUFFIX], &[REDUCTION], &[ROOT, ROOT]] {
        assert!(plan(sites).with_root_row_batching(POWERS, &valid).is_err());
    }
    let selected = plan(&[ROOT])
        .with_root_row_batching(POWERS, &valid)
        .unwrap();
    let order = selected.challenge_order();
    let changed = GrindingRun::proof_of_work(ROOT, 1, order).unwrap();
    assert!(GrindingPlan::new(vec![changed], order)
        .unwrap()
        .with_root_row_batching(POWERS, &valid)
        .is_err());
    for counts in [&[1][..], &[2], &[1, 2], &[2, 1], &[1, 1, 1]] {
        let layout = OpeningClaimsLayout::from_group_sizes(10, counts).unwrap();
        assert!(plan(&[ROOT])
            .with_root_row_batching(POWERS, &layout)
            .is_err());
        // A direct replay must check before taking the singleton shortcut.
        let mut state = new_prover_channel(b"bad-row");
        let mut prover = ProverGrinding::new(&mut state, &selected);
        assert!(row_coefficients::<Base, Ext, _>(&layout, ROOT, &mut prover).is_err());
        assert!(prover.finish().is_err());
        assert!(state.narg_string().is_empty());

        let mut state = new_verifier_channel(b"bad-row", &[]);
        let mut verifier = VerifierGrinding::new(&mut state, &selected);
        assert!(matches!(
            row_coefficients::<Base, Ext, _>(&layout, ROOT, &mut verifier),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(verifier.finish().is_err());
    }
    let mut state = new_verifier_channel(b"missing-root-work", &[]);
    let mut verifier = VerifierGrinding::new(&mut state, &selected);
    assert!(row_coefficients::<Base, Ext, _>(&valid, ROOT, &mut verifier).is_err());
    assert!(verifier.finish().is_err());
}

#[test]
fn default_keeps_singletons_and_independent_rows_for_excluded_shapes() {
    let order = plan(&[]).challenge_order();
    for counts in [&[1][..], &[2], &[1, 2], &[2, 1], &[1, 1, 1]] {
        let layout = OpeningClaimsLayout::from_group_sizes(10, counts).unwrap();
        let count = layout.num_total_polynomials();
        let runs = if count == 1 {
            Vec::new()
        } else {
            vec![GrindingRun::proof_of_work(ROOT, u64::try_from(count).unwrap(), order).unwrap()]
        };
        let plan = GrindingPlan::new(runs, order).unwrap();
        let mut reference = new_prover_channel(b"ordinary-row");
        let mut oracle = ProverGrinding::new(&mut reference, &plan);
        let expected = if count == 1 {
            vec![Ext::one()]
        } else {
            oracle.grinded_ext_challenges::<Ext>(ROOT, count).unwrap()
        };
        oracle.finish().unwrap();
        let mut state = new_prover_channel(b"ordinary-row");
        let mut prover = ProverGrinding::new(&mut state, &plan);
        assert_eq!(
            row_coefficients::<Base, Ext, _>(&layout, ROOT, &mut prover).unwrap(),
            expected
        );
        prover.finish().unwrap();
        assert_eq!(state.narg_string(), reference.narg_string());
        assert_eq!(
            ext_challenge::<Ext, _>(&mut state, Default::default()).unwrap(),
            ext_challenge::<Ext, _>(&mut reference, Default::default()).unwrap(),
        );
    }
}

#[cfg(feature = "binary")]
#[test]
fn binary_root_cannot_drop_a_selected_row() {
    use akita_params::binary_setup::BinaryFieldProfile;
    let plain = plan(&[ROOT]);
    let selected = plain
        .clone()
        .with_root_row_batching(POWERS, &pair())
        .unwrap();
    let replace = |plan| {
        crate::binary::binary_root_grinding_plan(plan, BinaryFieldProfile::P64, &[2], 1 << 17, 648)
    };
    assert!(replace(&plain).is_ok());
    assert!(replace(&selected).is_err());
}
