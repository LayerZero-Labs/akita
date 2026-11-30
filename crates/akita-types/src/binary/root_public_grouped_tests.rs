//! T1: a grouped slot's relation is the singleton relation moved to the
//! slot's base in the common witness ([`BinaryRootPublic::grouped_slot`]),
//! and the grouped relation is the sum of its slots' relations
//! ([`NativeRootWeights::merge`]): no row reads two slots.

use super::*;
use crate::binary::root_weight_fixtures::{RootWeightScenario, Shape};
use crate::binary::{BinaryAOperand, RootLaneLayout};
use jolt_field::Zero;

type Fx = crate::binary::RootFixtureField;

fn at(table: &[Fx], cell: usize) -> Fx {
    table.get(cell).copied().unwrap_or_else(Fx::zero)
}

fn scenario(carriers: usize, columns: usize, seed: u64) -> RootWeightScenario {
    RootWeightScenario::new(
        Shape {
            word_width: 1,
            carriers,
            columns,
            owners: 1,
            prime_planes: 0,
            extra_rings: 0,
            mixed: false,
            layout: RootLaneLayout::PaddedStride,
        },
        seed,
    )
}

/// The slot's relation weights (with A, as the prover compiles them; without
/// A, as the verifier) at the scenario's inputs.
fn dense(
    public: &BinaryRootPublic,
    s: &RootWeightScenario,
    with_a: bool,
) -> (
    Vec<crate::binary::RootFixtureField>,
    crate::binary::RootFixtureField,
) {
    let (weights, negative) = public
        .relation::<crate::binary::RootFixtureField, crate::binary::RootFixtureField>(
            &s.challenges,
            s.alpha,
            &s.batches,
            &s.rho,
            &s.projected,
            &s.commitment,
            &s.d_payload,
            None,
            with_a.then(|| BinaryAOperand::new::<crate::binary::RootFixtureField>(&s.matrix)),
        )
        .unwrap();
    assert!(negative.is_empty());
    (weights.materialize().unwrap(), weights.claim())
}

#[test]
fn a_grouped_slots_relation_is_the_singletons_moved_to_its_base() {
    for (carriers, columns, seed) in [(1usize << 12, 32usize, 11u64), (1 << 10, 32, 12)] {
        let s = scenario(carriers, columns, seed);
        let claim = s.public.claim.clone();
        for with_a in [false, true] {
            let (single, single_claim) = dense(&s.public, &s, with_a);
            for base in [0usize, 1024, 5 * 1024] {
                let logical_len = base + s.logical_len;
                let grouped = BinaryRootPublic::grouped_slot(
                    &s.manifest,
                    &claim,
                    &s.public.setup,
                    logical_len,
                    64,
                    base,
                )
                .unwrap();
                assert_eq!(grouped.batch_count(), s.public.batch_count());
                let (moved, moved_claim) = dense(&grouped, &s, with_a);
                assert_eq!(moved_claim, single_claim, "base {base}");
                for (cell, &weight) in moved.iter().enumerate() {
                    let expected = cell
                        .checked_sub(base)
                        .and_then(|local| single.get(local).copied())
                        .unwrap_or_else(crate::binary::RootFixtureField::zero);
                    assert_eq!(weight, expected, "base {base}, cell {cell}, A {with_a}");
                }
                // Every weight of the singleton lands inside the grouped domain.
                assert!(single
                    .iter()
                    .skip(moved.len().saturating_sub(base))
                    .all(|w| w.is_zero()));
            }
        }
    }
}

#[test]
fn the_grouped_relation_is_the_sum_of_its_slots() {
    let (a, b) = (scenario(1 << 12, 32, 21), scenario(1 << 10, 32, 22));
    let base_b = (a.logical_len).div_ceil(1024) * 1024;
    let logical_len = base_b + b.logical_len;
    let slot = |s: &RootWeightScenario, base| {
        BinaryRootPublic::grouped_slot(
            &s.manifest,
            &s.public.claim,
            &s.public.setup,
            logical_len,
            64,
            base,
        )
        .unwrap()
    };
    let (slot_a, slot_b) = (slot(&a, 0), slot(&b, base_b));
    assert_eq!(
        slot_a.plan().repacking().domain_len(),
        slot_b.plan().repacking().domain_len()
    );
    let parts = [(&slot_a, &a), (&slot_b, &b)]
        .into_iter()
        .map(|(public, s)| {
            public
                .relation::<crate::binary::RootFixtureField, crate::binary::RootFixtureField>(
                    &s.challenges,
                    s.alpha,
                    &s.batches,
                    &s.rho,
                    &s.projected,
                    &s.commitment,
                    &s.d_payload,
                    None,
                    None,
                )
                .unwrap()
                .0
        })
        .collect::<Vec<_>>();
    let dense = parts
        .iter()
        .map(|p| p.materialize().unwrap())
        .collect::<Vec<_>>();
    let claim = parts
        .iter()
        .map(|p| p.claim())
        .fold(crate::binary::RootFixtureField::zero(), |x, y| x + y);
    let table = slot_a.plan().repacking().domain_len();
    let merged =
        NativeRootWeights::merge(table, parts, crate::binary::RootFixtureField::zero()).unwrap();
    assert_eq!(merged.claim(), claim);
    let merged = merged.materialize().unwrap();
    for (cell, value) in merged[..table].iter().enumerate() {
        let sum = at(&dense[0], cell) + at(&dense[1], cell);
        assert_eq!(*value, sum, "cell {cell}");
    }
    // No cell carries weight from both slots: slot A's map ends before slot B's base.
    for cell in 0..table {
        let both = !at(&dense[0], cell).is_zero() && !at(&dense[1], cell).is_zero();
        assert!(!both, "cell {cell} is read by two slots");
    }
}
