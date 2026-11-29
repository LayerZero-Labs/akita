//! A grouped root's slot weights laid out on the envelope prefix
//! ([`BinaryTypedPrefix::grouped_translation`]), against an independent dense
//! oracle built from the envelope's own copy map.

use super::*;
use crate::binary_source::{
    binary_ordinary_profile_fixture, grouped_envelope_prefix, BinaryIndexMap,
    BinarySourceDescriptor, GroupedRootLayout, GROUPED_ENVELOPE_POLYNOMIAL_ID,
    GROUPED_ROOT_MAX_SLOTS,
};
use akita_algebra::offset_eq::eq_eval_at_index;
use akita_params::binary_setup::BinaryFieldProfile;
use jolt_field::{Prime128Offset275 as F, Ring, Zero};
use rand::{rngs::StdRng, Rng, SeedableRng};

const DESTINATION: usize = 64;

fn random(rng: &mut StdRng) -> F {
    F::from_u64(rng.gen()) * F::from_u64(u64::MAX) + F::from_u64(rng.gen())
}

/// One P128 word source of `carriers` carriers over `columns` columns.
fn manifest(carriers: usize, columns: usize, id: u8, group: u64) -> BinaryCommittedGroupManifest {
    let index = BinaryIndexMap::new(128, carriers, carriers, columns).unwrap();
    let profiles = BinaryCommittedGroupManifest::profiles_for_field(
        &index,
        1,
        group,
        BinaryFieldProfile::P128,
    )
    .unwrap();
    let descriptor = BinarySourceDescriptor::new(index, vec![[id; 32]], profiles).unwrap();
    BinaryCommittedGroupManifest::with_field_profile(
        descriptor,
        group,
        &binary_ordinary_profile_fixture(BinaryFieldProfile::P128),
        BinaryFieldProfile::P128,
    )
    .unwrap()
}

/// Envelope first (4 ring rows, 64 columns), then two dominated slots (2 rows
/// and 4 rows of 32 columns). At least 32 columns, as slot-c-v1 admits: the U
/// lanes then fill whole D periods.
fn slots() -> Vec<BinaryCommittedGroupManifest> {
    vec![
        manifest(1024, 64, 29, 0),
        manifest(256, 32, 30, 0),
        manifest(512, 32, 31, 0),
    ]
}

fn expand(blocks: &TypedPrefixWeights<F>) -> Vec<F> {
    let mut dense = vec![F::zero(); blocks.domain_len()];
    for (live, &block) in blocks.blocks().iter().enumerate() {
        for (scale, row) in blocks.block_terms(live).unwrap() {
            for (slot, &value) in row.iter().enumerate() {
                dense[block * SLOTS + slot] += scale * value;
            }
        }
    }
    dense
}

fn evaluate_dense(dense: &[F], point: &[F]) -> F {
    dense
        .iter()
        .enumerate()
        .fold(F::zero(), |sum, (cell, &weight)| {
            if weight.is_zero() {
                sum
            } else {
                sum + weight * eq_eval_at_index(point, cell)
            }
        })
}

struct Slot {
    local: BinaryTypedPrefix,
    plan: BinaryRootWitnessPlan,
    manifest: BinaryCommittedGroupManifest,
    rho: Vec<[F; 648]>,
    batches: [Vec<F>; 2],
}

/// The slot's weight on the envelope, from the envelope's copy map alone: the
/// A rectangle at the shared A cells, and at every envelope copy of period
/// `q`, column `j` the slot's own digit address of that copy (none past the
/// slot's lanes), at the slot's translated segment start.
fn oracle(
    envelope: &BinaryTypedPrefix,
    slot: &Slot,
    a: &BinaryAProduct<F>,
    root_point: &[F],
    alpha: F,
) -> Vec<F> {
    let mut weight = vec![F::zero(); envelope.domain_len];
    for (index, coefficient) in a.factor_terms().unwrap() {
        for (row, &value) in index.iter().take(slot.local.a.rows).enumerate() {
            for (c, &coefficient) in coefficient.iter().enumerate() {
                weight[row * envelope.a.row_stride + c] += value * coefficient;
            }
        }
    }
    // The slot's B and D lanes start where its rebased plan puts them.
    let starts = std::iter::once(1)
        .chain(slot.plan.opening_segments())
        .map(|segment| slot.plan.repacking().segment_range(segment).unwrap().start)
        .collect::<Vec<_>>();
    let kernel = ResidueKernelPoint::new(alpha, SLOTS).unwrap();
    for cell in (0..envelope.natural_len).step_by(SLOTS) {
        let Some((segment, row, q, j)) = envelope.locate(cell).unwrap() else {
            continue;
        };
        let index = envelope
            .segments
            .iter()
            .position(|s| *s == segment)
            .unwrap();
        let own = &slot.local.segments[index];
        let mut eq = [F::zero(); SLOTS];
        let mut any = false;
        for (t, value) in eq.iter_mut().enumerate() {
            if let Some(address) = own.address(own.lanes.start(), q, j, t) {
                let address = starts[index] + address - own.lanes.start();
                *value = eq_eval_at_index(root_point, address);
                any = true;
            }
        }
        if !any {
            continue;
        }
        kernel
            .field_kernel_into(&eq, &mut weight[cell..cell + SLOTS])
            .unwrap();
        for value in &mut weight[cell..cell + SLOTS] {
            *value *= slot.batches[segment.role][row];
        }
    }
    weight
}

fn fixture(rng: &mut StdRng) -> (BinaryTypedPrefix, Vec<Slot>, Vec<F>, F, usize) {
    let manifests = slots();
    let refs = manifests.iter().collect::<Vec<_>>();
    let layout = GroupedRootLayout::new(&refs, DESTINATION).unwrap();
    assert_eq!(layout.envelope(), 0);
    let domain = layout.live_end().next_power_of_two();
    let envelope = BinaryTypedPrefix::new(&manifests[0], true, 0, DESTINATION).unwrap();
    let root_point = (0..domain.trailing_zeros())
        .map(|_| random(rng))
        .collect::<Vec<_>>();
    let slots = manifests
        .iter()
        .zip(layout.bases())
        .map(|(manifest, &base)| {
            let plan = BinaryRootWitnessPlan::for_profile(
                manifest.descriptor(),
                manifest.a_rank(),
                DESTINATION,
                BinaryFieldProfile::P128,
                true,
                0,
            )
            .unwrap()
            .rebased(base, domain)
            .unwrap();
            let local = BinaryTypedPrefix::new(manifest, true, 0, DESTINATION).unwrap();
            let rho = (0..manifest.a_rank())
                .map(|_| core::array::from_fn(|_| random(rng)))
                .collect();
            let batches = local
                .rows
                .map(|rows| (0..rows).map(|_| random(rng)).collect());
            Slot {
                local,
                plan,
                manifest: manifest.clone(),
                rho,
                batches,
            }
        })
        .collect::<Vec<_>>();
    (envelope, slots, root_point, random(rng), domain)
}

#[test]
fn grouped_slot_weights_on_the_envelope_match_the_dense_oracle() {
    let mut rng = StdRng::seed_from_u64(0x6a1b_0001);
    let (envelope, slots, root_point, alpha, _) = fixture(&mut rng);
    let prefix_len = envelope.domain_len;
    let stage3_point = (0..prefix_len.trailing_zeros())
        .map(|_| random(&mut rng))
        .collect::<Vec<_>>();
    let mut parts = Vec::new();
    let mut total = vec![F::zero(); prefix_len];
    for slot in &slots {
        let translation = slot
            .local
            .grouped_translation(&slot.manifest, &slot.plan, &envelope)
            .unwrap();
        let a = BinaryAProduct::translated(
            &slot.plan,
            &slot.rho,
            &root_point,
            prefix_len,
            translation.response_start(),
        )
        .unwrap();
        let batches = [slot.batches[0].as_slice(), slot.batches[1].as_slice()];
        let blocks = translation
            .prover_weight_blocks(&a, &root_point, alpha, batches, prefix_len)
            .unwrap();
        let dense = expand(&blocks);
        let reference = oracle(&envelope, slot, &a, &root_point, alpha);
        assert_eq!(
            dense, reference,
            "slot weight differs from the envelope oracle"
        );
        // The verifier's factored weight is the MLE of the same table.
        let verifier = a.evaluate(&stage3_point).unwrap()
            + translation
                .digit_weight(&stage3_point, &root_point, alpha, batches)
                .unwrap();
        assert_eq!(verifier, evaluate_dense(&reference, &stage3_point));
        for (sum, value) in total.iter_mut().zip(&reference) {
            *sum += *value;
        }
        parts.push(blocks);
    }
    assert_eq!(expand(&TypedPrefixWeights::sum(parts).unwrap()), total);
}

/// A slot weighs nothing outside its own rows and periods; a weight placed
/// there (an adversarial prover's Stage 3 table) no longer equals the
/// verifier's factored evaluation.
#[test]
fn weights_outside_a_slots_sub_range_are_zero_and_rejected() {
    let mut rng = StdRng::seed_from_u64(0x6a1b_0002);
    let (envelope, slots, root_point, alpha, _) = fixture(&mut rng);
    let prefix_len = envelope.domain_len;
    let stage3_point = (0..prefix_len.trailing_zeros())
        .map(|_| random(&mut rng))
        .collect::<Vec<_>>();
    for slot in slots.iter().skip(1) {
        let translation = slot
            .local
            .grouped_translation(&slot.manifest, &slot.plan, &envelope)
            .unwrap();
        let a = BinaryAProduct::translated(
            &slot.plan,
            &slot.rho,
            &root_point,
            prefix_len,
            translation.response_start(),
        )
        .unwrap();
        let batches = [slot.batches[0].as_slice(), slot.batches[1].as_slice()];
        let dense = expand(
            &translation
                .prover_weight_blocks(&a, &root_point, alpha, batches, prefix_len)
                .unwrap(),
        );
        // Every envelope copy past the slot's periods, and every A row past
        // the slot's rows, has zero weight.
        let mut outside = Vec::new();
        for cell in (0..envelope.natural_len).step_by(SLOTS) {
            if let Some((segment, _, q, _)) = envelope.locate(cell).unwrap() {
                let index = envelope
                    .segments
                    .iter()
                    .position(|s| *s == segment)
                    .unwrap();
                if q >= slot.local.segments[index].periods {
                    outside.push(cell);
                }
            }
        }
        for row in slot.local.a.rows..envelope.a.rows {
            outside.push(row * envelope.a.row_stride);
        }
        assert!(
            !outside.is_empty(),
            "the envelope must extend past the slot"
        );
        for &cell in &outside {
            assert!(
                dense[cell..cell + SLOTS].iter().all(Zero::is_zero),
                "cell {cell}"
            );
        }
        let verifier = a.evaluate(&stage3_point).unwrap()
            + translation
                .digit_weight(&stage3_point, &root_point, alpha, batches)
                .unwrap();
        assert_eq!(verifier, evaluate_dense(&dense, &stage3_point));
        // One unit of weight at any outside cell moves the table's MLE by
        // eq(point, cell), which a random point leaves nonzero.
        for &cell in &outside {
            let forged = verifier + eq_eval_at_index(&stage3_point, cell);
            assert_ne!(
                verifier, forged,
                "an out-of-range weight at {cell} went unnoticed"
            );
        }
    }
}

#[test]
fn an_envelope_must_dominate_and_share_the_setup_labels() {
    let manifests = slots();
    let envelope = BinaryTypedPrefix::new(&manifests[0], true, 0, DESTINATION).unwrap();
    let small = BinaryTypedPrefix::new(&manifests[1], true, 0, DESTINATION).unwrap();
    assert!(small.check_envelope(&envelope).is_ok());
    assert!(envelope.check_envelope(&envelope).is_ok());
    // Fewer rows and fewer periods: no envelope of the larger slot.
    assert!(envelope.check_envelope(&small).is_err());
    // Another setup group has other setup streams.
    let other_group = manifest(256, 32, 30, 1);
    let other = BinaryTypedPrefix::new(&other_group, true, 0, DESTINATION).unwrap();
    assert!(other.check_envelope(&envelope).is_err());
    // The layout refuses slots no slot dominates, repeated ids, and other groups.
    let wide = manifest(256, 64, 30, 0);
    let tall = manifest(512, 32, 31, 0);
    assert!(GroupedRootLayout::new(&[&wide, &tall], DESTINATION).is_err());
    let twin = manifest(256, 32, 29, 0);
    assert!(GroupedRootLayout::new(&[&manifests[0], &twin], DESTINATION).is_err());
    assert!(GroupedRootLayout::new(&[&manifests[0], &other_group], DESTINATION).is_err());
    assert!(GroupedRootLayout::new(&[&manifests[0]], DESTINATION).is_err());
}

#[test]
fn grouped_layout_places_slots_on_1024_boundaries_in_order() {
    let manifests = slots();
    let refs = manifests.iter().collect::<Vec<_>>();
    let layout = GroupedRootLayout::new(&refs, DESTINATION).unwrap();
    let mut end = 0;
    for (manifest, &base) in manifests.iter().zip(layout.bases()) {
        assert_eq!(base % 1024, 0);
        assert!(base >= end);
        let plan = BinaryRootWitnessPlan::for_profile(
            manifest.descriptor(),
            manifest.a_rank(),
            DESTINATION,
            BinaryFieldProfile::P128,
            true,
            0,
        )
        .unwrap();
        assert!(base - end < 1024);
        end = base + plan.repacking().live_len();
    }
    assert_eq!(layout.live_end(), end);
}

/// The envelope prefix depends on the envelope's size only: other ids, another
/// order (the envelope another role) and a tie give one role-free manifest
/// and one typed prefix, which is not the prefix bound to any slot's manifest.
#[test]
fn the_envelope_manifest_is_role_free() {
    let first = [manifest(1024, 64, 29, 0), manifest(256, 32, 30, 0)];
    let reordered = [manifest(256, 32, 41, 0), manifest(1024, 64, 42, 0)];
    let tie = [manifest(1024, 64, 50, 0), manifest(1024, 64, 51, 0)];
    let envelope = |slots: &[BinaryCommittedGroupManifest]| {
        let refs = slots.iter().collect::<Vec<_>>();
        let layout = GroupedRootLayout::new(&refs, DESTINATION).unwrap();
        let prefix = grouped_envelope_prefix(&refs, DESTINATION).unwrap();
        (layout.envelope_manifest().clone(), prefix)
    };
    let (manifest_a, prefix_a) = envelope(&first);
    for slots in [&reordered[..], &tie[..]] {
        let (other_manifest, other_prefix) = envelope(slots);
        assert_eq!(other_manifest, manifest_a);
        assert_eq!(other_prefix, prefix_a);
    }
    assert_eq!(
        manifest_a.descriptor().polynomials(),
        &[GROUPED_ENVELOPE_POLYNOMIAL_ID]
    );
    assert_eq!(
        manifest_a.descriptor().index_map(),
        first[0].descriptor().index_map()
    );
    assert_eq!(manifest_a.setup_group(), 0);
    for slot in first.iter().chain(&reordered).chain(&tie) {
        assert_ne!(manifest_a.canonical_bytes(), slot.canonical_bytes());
        let bound = BinaryTypedPrefix::new(slot, true, 0, DESTINATION).unwrap();
        assert_ne!(bound, prefix_a);
    }
}

/// Admission boundaries of the grouped layout: two to eight slots, one P128
/// polynomial of setup group zero per slot, distinct ids.
#[test]
fn the_grouped_layout_admits_two_to_eight_slots() {
    let small = (0..9u8)
        .map(|id| manifest(256, 32, 100 + id, 0))
        .collect::<Vec<_>>();
    let refs = small.iter().collect::<Vec<_>>();
    assert!(GroupedRootLayout::new(&refs[..1], DESTINATION).is_err());
    for count in 2..=8 {
        let layout = GroupedRootLayout::new(&refs[..count], DESTINATION).unwrap();
        assert_eq!(layout.bases().len(), count);
        assert_eq!(layout.envelope(), 0);
    }
    assert!(GroupedRootLayout::new(&refs, DESTINATION).is_err());
    assert_eq!(GROUPED_ROOT_MAX_SLOTS, 8);
}

/// T3, the sub-matrix property (H1, H2): the A, B and D setup labels of slots
/// of different sizes are equal (no width, size, column count or id enters a
/// label), and A derived at a smaller slot's width is the column prefix of A
/// at the envelope's width, row by row.
#[test]
fn a_smaller_slots_setup_is_a_column_prefix_of_the_envelopes() {
    let small = manifest(1 << 14, 32, 40, 0);
    let large = manifest(1 << 18, 256, 41, 0);
    assert_eq!(small.a_label(), large.a_label());
    assert_eq!(small.b_label(), large.b_label());
    assert_eq!(small.d_label(true, 0).unwrap(), large.d_label(true, 0).unwrap());
    let ring_rows = |m: &BinaryCommittedGroupManifest| m.descriptor().index_map().a_block_rows();
    let (narrow, wide) = (ring_rows(&small), ring_rows(&large));
    assert_eq!((narrow, wide), (128, 256));
    let seed = [7u8; 32];
    let label = large.a_label();
    let a_narrow = akita_params::binary_setup::derive_centered_q_matrix(&seed, label, narrow).unwrap();
    let a_wide = akita_params::binary_setup::derive_centered_q_matrix(&seed, label, wide).unwrap();
    let degree = label.degree as usize;
    for row in 0..label.rank as usize {
        assert_eq!(
            a_narrow[row * narrow * degree..(row + 1) * narrow * degree],
            a_wide[row * wide * degree..(row * wide + narrow) * degree],
            "A row {row}"
        );
    }
}
