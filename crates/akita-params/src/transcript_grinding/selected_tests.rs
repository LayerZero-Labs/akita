use super::*;
use num_bigint::BigUint;
use sha3::{Digest, Sha3_256};

const REFERENCE_TRACE_SHA3: &str =
    "4814fe80ec50ad72b561b5dfae638b034b6bf30e724dd3fad6d20c755480c7fd";
fn request(copy: u8, index: u16) -> PricingRequest<'static> {
    let row = &physical_roles()[usize::from(index)];
    PricingRequest {
        copy,
        physical_index: index,
        global_role: BACKEND_ROLE_BASE + u32::from(index),
        site: row.site(),
        owner: row.owner(),
        debit: row.debit(),
        grind_bits: if copy == 2 { 0 } else { row.protected_bits() },
        components: row.components(),
        work_nonce: 0,
    }
}
fn reference_bits(loss: u64, order: ExactOrder) -> Option<u8> {
    let target = BigUint::from(loss) << 130usize;
    let denominator: BigUint = order.decimal().parse().unwrap();
    (0..=57).find(|&bits| target <= (&denominator << usize::from(bits)))
}
#[test]
fn selected_exact_integer_oracle_covers_every_row_and_power_boundary() {
    for row in physical_roles() {
        assert_eq!(
            row.debit().grind_bits().unwrap(),
            reference_bits(row.debit.numerator, row.debit.order).unwrap()
        );
    }
    for order in [
        ExactOrder::P128,
        ExactOrder::Ordinary128,
        ExactOrder::Ordinary129,
        ExactOrder::BinaryBall162Weight46,
        ExactOrder::Q28Power7,
    ] {
        for exponent in 0..=63 {
            let middle = 1u64 << exponent;
            for value in [middle.saturating_sub(1), middle, middle.saturating_add(1)] {
                if value == 0 {
                    continue;
                }
                let actual = ExactDebit::new(value, order).unwrap().grind_bits();
                match reference_bits(value, order) {
                    Some(expected) => assert_eq!(actual.unwrap(), expected),
                    None => assert!(actual.is_err()),
                }
            }
        }
    }
    // P is below2^128: replacing its exact order by a nominal width underprices every power boundary.
    assert_eq!(
        ExactDebit::new(1, ExactOrder::P128)
            .unwrap()
            .grind_bits()
            .unwrap(),
        3
    );
    assert_eq!(
        ExactDebit::new(1, ExactOrder::Ordinary128)
            .unwrap()
            .grind_bits()
            .unwrap(),
        2
    );
    assert_eq!(
        ExactDebit::new(1, ExactOrder::Q28Power7)
            .unwrap()
            .grind_bits()
            .unwrap(),
        0
    );
}
#[test]
fn selected_scalar_vector_and_compound_debits_have_no_zero_or_missing_fallback() {
    assert_eq!(ExactDebit::powers_batch(2).unwrap().numerator(), 1);
    assert_eq!(ExactDebit::independent_batch(2).unwrap().numerator(), 2);
    assert_eq!(
        ExactDebit::powers_batch(2).unwrap().grind_bits().unwrap(),
        3
    );
    assert_eq!(
        ExactDebit::independent_batch(2)
            .unwrap()
            .grind_bits()
            .unwrap(),
        4
    );
    for count in [0, 1] {
        assert!(ExactDebit::powers_batch(count).is_err());
    }
    assert!(ExactDebit::polynomial(0).is_err());
    assert!(ExactDebit::independent_batch(0).is_err());
    assert!(ExactDebit::compound(&[], ExactOrder::P128).is_err());
    assert!(ExactDebit::compound(&[1, 0], ExactOrder::P128).is_err());
    assert!(ExactDebit::compound(&[u64::MAX, 1], ExactOrder::P128).is_err());
    let joint = ExactDebit::compound(&[256, 63], ExactOrder::Ordinary129).unwrap();
    assert_eq!(joint.numerator(), 319);
    assert_eq!(joint.grind_bits().unwrap(), 10);
    let row = &physical_roles()[58];
    assert_eq!(row.debit(), joint);
    assert_eq!(row.components(), &[256, 63]);
    // One compound answer pays one1024-query gate, never a per-group gate or another Q.
    assert_eq!(1u64 << row.protected_bits(), 1024);
}
#[test]
fn selected_catalog_trace_and_checkpoint_splice_match_frozen_reference() {
    let actual = Sha3_256::digest(pricing_trace().as_bytes())
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<String>();
    assert_eq!(actual, REFERENCE_TRACE_SHA3);
    let mut count = [0; 7];
    let mut tail = [0; 7];
    let mut field_loss = 0;
    let mut fused = 0;
    for row in physical_roles() {
        if row.debit.order == ExactOrder::P128 {
            field_loss += row.debit.numerator;
        }
        match row.owner {
            CheckpointOwner::Producer(cp) => count[usize::from(cp)] += 1,
            CheckpointOwner::TailAuthenticator(cp) => {
                tail[usize::from(cp)] += 1;
                assert_eq!(
                    row.site,
                    SelectedBackendSite::Ordinary(GrindingSite::FoldChallengeWork {
                        level: u32::from(cp) + 1
                    })
                );
            }
            CheckpointOwner::ApplicationTail => assert_eq!(
                row.site,
                SelectedBackendSite::Ordinary(GrindingSite::FoldChallengeWork { level: 0 })
            ),
        }
        if let SelectedBackendSite::NativeFusedRangeRelationSumcheckRound { round } = row.site {
            assert_eq!(round, fused);
            fused += 1;
            assert_eq!(row.debit, ExactDebit::polynomial(19).unwrap());
        }
    }
    assert_eq!(count, [57, 106, 94, 86, 86, 82, 82]);
    assert_eq!(tail, [1; 7]);
    assert_eq!(fused, 25);
    assert_eq!(field_loss, 4571);
    for (cp, expected) in [1216, 950, 515, 481, 481, 464, 464].into_iter().enumerate() {
        assert_eq!(
            checkpoint_field_debit(cp as u8).unwrap().numerator(),
            expected
        );
    }
    assert!(checkpoint_field_debit(7).is_err());
    let first = SelectedPricingPlan::new(1).unwrap().summary();
    assert_eq!(first.physical_roles, 601);
    assert_eq!(first.expected_gate_queries, 27357);
    assert_eq!(first.mandatory_nonce_bytes, 4808);
    assert_eq!(
        first.histogram,
        [1, 0, 1, 13, 277, 265, 2, 33, 1, 5, 1, 1, 1]
    );
    let second = SelectedPricingPlan::new(2).unwrap().summary();
    assert_eq!(second.expected_gate_queries, 601);
    assert_eq!(second.mandatory_nonce_bytes, 4808);
    assert_eq!(second.histogram[0], 601);
}
#[test]
fn selected_role_admission_rejects_wrong_owner_debit_copy_site_and_gate() {
    for copy in [1, 2] {
        let plan = SelectedPricingPlan::new(copy).unwrap();
        for index in 0..601 {
            let valid = request(copy, index);
            assert_eq!(plan.admit(valid).unwrap().physical_index(), index);
            let mut wrong = valid;
            wrong.copy = 3;
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            wrong.copy = if copy == 1 { 2 } else { 1 };
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            wrong.global_role += 1;
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            wrong.grind_bits += 1;
            assert!(plan.admit(wrong).is_err());
            if valid.grind_bits > 0 {
                wrong = valid;
                wrong.grind_bits -= 1;
                assert!(plan.admit(wrong).is_err());
            }
            wrong = valid;
            wrong.owner = if valid.owner == CheckpointOwner::Producer(0) {
                CheckpointOwner::Producer(1)
            } else {
                CheckpointOwner::Producer(0)
            };
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            wrong.site = SelectedBackendSite::Ordinary(GrindingSite::FoldResponse { level: 0 });
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            wrong.debit = ExactDebit::new(valid.debit.numerator + 1, valid.debit.order).unwrap();
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            wrong.debit.order = if valid.debit.order == ExactOrder::P128 {
                ExactOrder::Ordinary128
            } else {
                ExactOrder::P128
            };
            assert!(plan.admit(wrong).is_err());
            wrong = valid;
            if valid.grind_bits == 0 {
                wrong.work_nonce = 1;
            } else {
                wrong.work_nonce = 1u64 << (valid.grind_bits + 16);
            }
            assert!(plan.admit(wrong).is_err());
            if valid.grind_bits > 0 {
                wrong.work_nonce -= 1;
                assert!(plan.admit(wrong).is_ok());
            }
        }
        assert!(plan.role(601).is_err());
        assert!(plan.grind_bits(601).is_err());
    }
    for copy in [0, 3, 255] {
        assert!(SelectedPricingPlan::new(copy).is_err());
    }
    let plan = SelectedPricingPlan::new(1).unwrap();
    let mut joint = request(1, 58);
    for components in [
        &[][..],
        &[319][..],
        &[63, 256][..],
        &[256, 0][..],
        &[256, 63, 1][..],
    ] {
        joint.components = components;
        assert!(plan.admit(joint).is_err());
    }
    let mut root = request(1, 0);
    root.owner = CheckpointOwner::Producer(0);
    assert!(plan.admit(root).is_err());
    let mut successor = request(1, 58);
    successor.owner = CheckpointOwner::Producer(1);
    assert!(plan.admit(successor).is_err());
}
