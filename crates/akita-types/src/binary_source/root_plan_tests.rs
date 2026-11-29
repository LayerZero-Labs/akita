use super::*;
use crate::binary_source::root_public::reference::residual_envelope;
use crate::binary_source::{
    BinaryCommitmentProfiles, BinaryIndexMap, RootLaneLayout, BINARY_PARITY_CARRY_DIGITS,
    BINARY_VALUE_CARRY_DIGITS, BINARY_WIDE_VALUE_CARRY_DIGITS, CANONICAL_IMAGE_WINDOW,
};
use akita_challenges::{Challenges, SparseChallenge};
use jolt_field::{One, Prime128Offset275, Ring, Zero};

type F = Prime128Offset275;

fn descriptor() -> BinarySourceDescriptor {
    BinarySourceDescriptor::new(
        BinaryIndexMap::new(128, 8, 8, 2).unwrap(),
        vec![[1; 32]],
        BinaryCommitmentProfiles {
            a: [2; 32],
            b: [3; 32],
        },
    )
    .unwrap()
}

#[test]
fn five_segments_share_addresses_when_scheduled_domain_grows() {
    let descriptor = descriptor();
    let plan =
        BinaryRootWitnessPlan::for_profile(&descriptor, 2, 256, BinaryFieldProfile::P128, true, 0)
            .unwrap();
    let index = descriptor.index_map();
    let rows = index.padded_carriers() / index.columns() / 4;
    assert_eq!(
        plan.repacking()
            .segments()
            .iter()
            .map(|shape| (shape.elements, shape.digits))
            .collect::<Vec<_>>(),
        vec![
            (descriptor.polynomials().len() * rows, 4),
            (
                descriptor.polynomials().len() * index.columns() * plan.rank(),
                8
            ),
            (descriptor.polynomials().len() * index.columns(), 1),
            (descriptor.polynomials().len(), BINARY_PARITY_CARRY_DIGITS),
            (descriptor.polynomials().len(), BINARY_VALUE_CARRY_DIGITS),
        ]
    );
    let live = plan
        .repacking()
        .segments()
        .iter()
        .map(|shape| shape.elements * shape.digits * shape.geometry.physical_coefficient_width())
        .sum::<usize>();
    assert_eq!(plan.repacking().domain_len(), live.next_power_of_two());
    let larger = plan.clone().with_domain_len(131072).unwrap();
    for segment in 0..5 {
        assert_eq!(
            plan.repacking().segment_range(segment).unwrap(),
            larger.repacking().segment_range(segment).unwrap()
        );
    }
    assert!(larger.repacking().is_padding_address(131071).unwrap());
    assert!(plan.clone().with_domain_len(32768).is_err());
    assert!(plan.with_domain_len(65537).is_err());
    assert!(BinaryRootWitnessPlan::for_profile(
        &descriptor,
        0,
        256,
        BinaryFieldProfile::P128,
        true,
        0
    )
    .is_err());
}

/// The descriptor's interleaved layout reaches the plan: the five word
/// segments hold their natural cells only, start on their run width, and
/// keep their addresses when the scheduled domain grows.
#[test]
fn interleaved_five_segments_hold_natural_cells_only() {
    let descriptor = descriptor().with_root_lane_layout(RootLaneLayout::InterleavedRuns);
    let plan =
        BinaryRootWitnessPlan::for_profile(&descriptor, 2, 256, BinaryFieldProfile::P128, true, 0)
            .unwrap();
    let repacking = plan.repacking();
    assert_eq!(repacking.layout(), RootLaneLayout::InterleavedRuns);
    let mut end = 0;
    let mut natural = 0;
    for (segment, shape) in repacking.segments().iter().enumerate() {
        let range = repacking.segment_range(segment).unwrap();
        let run = repacking.run_lanes(segment).unwrap();
        let cells = shape.elements * shape.digits * shape.geometry.polynomial_modulus_dimension();
        assert_eq!(run, 1 << (shape.elements * shape.digits).trailing_zeros());
        assert!(range.start >= end && range.start.is_multiple_of(run));
        assert_eq!(range.len(), cells);
        end = range.end;
        natural += cells;
    }
    assert_eq!(
        (0..5)
            .map(|segment| repacking.segment_range(segment).unwrap())
            .collect::<Vec<_>>(),
        vec![
            0..2592,
            2592..23328,
            23328..23652,
            23652..25110,
            25110..26082
        ]
    );
    assert_eq!(natural, 26082);
    assert_eq!(repacking.natural_end().unwrap(), 26082);
    assert_eq!(repacking.live_len(), 26112);
    assert_eq!(repacking.domain_len(), 32768);
    let larger = plan.clone().with_domain_len(65536).unwrap();
    assert_eq!(larger.repacking().layout(), RootLaneLayout::InterleavedRuns);
    for segment in 0..5 {
        assert_eq!(
            repacking.segment_range(segment).unwrap(),
            larger.repacking().segment_range(segment).unwrap()
        );
    }
    assert!(larger.repacking().is_padding_address(65535).unwrap());
    assert!(plan.clone().with_domain_len(16384).is_err());
    assert!(plan.with_domain_len(32769).is_err());
}

#[test]
fn direct_weights_join_a_and_terminal_carries_but_not_extended_padding() {
    let descriptor = descriptor();
    let plan =
        BinaryRootWitnessPlan::for_profile(&descriptor, 2, 256, BinaryFieldProfile::P128, true, 0)
            .unwrap()
            .with_domain_len(131072)
            .unwrap();
    let claim = BinaryTerminalClaim::new(
        &descriptor,
        [1; 32],
        vec![[0; 21]; 2],
        vec![[0; 21]],
        [0; 21],
    )
    .unwrap();
    let challenges = Challenges::from_sparse(
        vec![
            SparseChallenge {
                positions: Default::default(),
                coeffs: Default::default()
            };
            2
        ],
        2,
        1,
    )
    .unwrap();
    let matrix = vec![vec![[0i128; 648]]; 2];
    let weights = plan
        .relation_weights(
            Some(&claim),
            Some(BinaryAOperand::new::<F>(&matrix)),
            &challenges,
            F::from_u64(17),
            &[[F::one(); 648]; 2],
            [F::from_u64(19), F::from_u64(23)],
        )
        .unwrap();
    let table = vec![F::zero(); plan.repacking().domain_len()];
    weights.check_table(&table).unwrap();
    for address in [
        plan.repacking().coefficient_address(2, 0, 0, 0).unwrap(),
        plan.repacking().coefficient_address(3, 0, 0, 0).unwrap(),
        plan.repacking().coefficient_address(4, 0, 0, 0).unwrap(),
    ] {
        let mut altered = table.clone();
        altered[address] = F::one();
        assert!(weights.check_table(&altered).is_err());
    }
    // No root row reads the enlarged domain's padding.
    assert!(plan.repacking().is_padding_address(131071).unwrap());
    let mut altered = table.clone();
    altered[131071] = F::one();
    weights.check_table(&altered).unwrap();
    let mut invalid_matrix = matrix.clone();
    invalid_matrix[0][0][0] = i128::from(CANONICAL_IMAGE_WINDOW.1) + 1;
    assert!(binary_direct_a_weights(
        &plan,
        Some(BinaryAOperand::new::<F>(&invalid_matrix)),
        &challenges,
        &[[F::one(); 648]; 2],
    )
    .is_err());
}

#[test]
fn p64_quotient_bounds_derive_minimal_depth_and_full_accepted_lift() {
    use crate::binary_source::{BinaryQuotientBounds, BINARY_SOURCE_Q};
    use akita_params::binary_setup::{BinaryFieldProfile, BINARY_SETUP_P64};
    let reach = |digits: usize, digit: u128| {
        (0..digits)
            .map(|i| digit * 8u128.pow(i as u32))
            .sum::<u128>()
    };
    for (m, c) in [(1, 2), (8192, 256)] {
        let l = residual_envelope(m, c);
        let h = l / u128::from(BINARY_SOURCE_Q);
        let depth = (1..).find(|&d| reach(d, 3) >= h).unwrap();
        let bound = reach(depth, 4);
        let lift = l + u128::from(BINARY_SOURCE_Q) * bound;
        let bounds = BinaryQuotientBounds::new(m, c).unwrap();
        assert_eq!(bounds.residual_bound, l);
        assert_eq!(bounds.quotient_floor, h);
        assert_eq!(bounds.digits, depth);
        assert_eq!(bounds.positive_reach, reach(depth, 3));
        assert_eq!(bounds.quotient_bound, bound);
        assert_eq!(bounds.no_wrap_bound, lift);
        assert!(lift < u128::from(BINARY_SETUP_P64));
        assert!(reach(depth - 1, 3) < h);
        assert!(reach(depth, 3) >= h);
        // Owner count does not enter the coefficientwise lift or the y cap.
        for owners in [1, 2, 4096] {
            let selected =
                BinaryResidualBounds::for_profile(m, c, 3, owners, BinaryFieldProfile::P64, 12)
                    .unwrap();
            assert_eq!(selected.quotient(), Some(&bounds));
            assert_eq!(selected.projection_count(), 0);
            assert!(crate::binary_source::encode_binary_projection(0, &selected).is_err());
            assert!(crate::binary_source::decode_binary_projection(&[0; 12], &selected).is_err());
        }
    }
    for log_m in 0..=13 {
        for log_c in 0..=8 {
            let (m, c) = (1 << log_m, 1 << log_c);
            BinaryEvaluationBounds::new(4 * m, c, u128::from(BINARY_SETUP_P64)).unwrap();
            BinaryQuotientBounds::new(m, c).unwrap();
        }
    }
    for (m, c) in [
        (0, 2),
        (1, 0),
        (usize::MAX, 2),
        (1, usize::MAX),
        (1 << 30, 256),
    ] {
        assert!(BinaryQuotientBounds::new(m, c).is_err());
    }
}

fn descriptor_geometry(m: usize, columns: usize, owners: usize) -> BinarySourceDescriptor {
    BinarySourceDescriptor::new(
        BinaryIndexMap::new(128, 8, 4 * m * columns, columns).unwrap(),
        (0..owners)
            .map(|owner| {
                let mut id = [0; 32];
                id[..8].copy_from_slice(&(owner as u64).to_le_bytes());
                id
            })
            .collect(),
        BinaryCommitmentProfiles {
            a: [2; 32],
            b: [3; 32],
        },
    )
    .unwrap()
}

#[test]
fn p64_quotients_are_last_and_preserve_existing_natural_addresses() {
    use akita_params::binary_setup::BinaryFieldProfile;
    for (m, columns) in [(1, 2), (8192, 256)] {
        let required =
            residual_envelope(m, columns) / u128::from(crate::binary_source::BINARY_SOURCE_Q);
        let depth = (1..)
            .find(|&d| (0..d).map(|i| 3 * 8u128.pow(i)).sum::<u128>() >= required)
            .unwrap() as usize;
        for owners in [1, 2, 4096] {
            let descriptor = descriptor_geometry(m, columns, owners);
            for (word, planes) in [(true, 0), (false, 2), (true, 2)] {
                let plan = BinaryRootWitnessPlan::for_profile(
                    &descriptor,
                    3,
                    256,
                    BinaryFieldProfile::P64,
                    word,
                    planes,
                )
                .unwrap();
                let segment = plan.quotient_segment().unwrap();
                assert_eq!(segment, if word { 5 } else { 2 } + usize::from(planes > 0));
                let shape = plan.repacking().segments()[segment];
                assert_eq!((shape.elements, shape.digits), (3 * owners, depth));
                assert_eq!(shape.geometry.polynomial_modulus_dimension(), 648);
                assert_eq!(shape.geometry.physical_coefficient_width(), 1024);
                let range = plan.repacking().segment_range(segment).unwrap();
                if word && planes == 0 {
                    let response = m * 4 * 1024;
                    let image = columns * 3 * 8 * 1024;
                    let word = columns * 256;
                    let carries = (BINARY_PARITY_CARRY_DIGITS + BINARY_VALUE_CARRY_DIGITS) * 256;
                    assert_eq!(range.start, (response + image + word + carries) * owners);
                }
                assert_eq!(range.len(), 3 * owners * depth * 1024);
                assert_eq!(plan.coefficient_batch_count().unwrap(), 1944 * owners);
                assert_eq!(plan.projection_bounds().projection_count(), 0);
                assert!(!plan.opening_segments().contains(&segment));
                for owner in [0, owners - 1] {
                    for row in 0..3 {
                        for digit in [0, depth - 1] {
                            for coefficient in [0, 647] {
                                let element = owner * 3 + row;
                                let address = plan
                                    .repacking()
                                    .coefficient_address(segment, element, digit, coefficient)
                                    .unwrap();
                                assert_eq!(
                                    address,
                                    range.start + (element * depth + digit) * 1024 + coefficient
                                );
                                assert!(!plan.repacking().is_padding_address(address).unwrap());
                            }
                        }
                    }
                }
                assert!(plan
                    .repacking()
                    .coefficient_address(segment, 3 * owners, 0, 0)
                    .is_err());
                assert!(plan
                    .repacking()
                    .coefficient_address(segment, 0, depth, 0)
                    .is_err());
                assert!(plan
                    .repacking()
                    .coefficient_address(segment, 0, 0, 648)
                    .is_err());
            }
        }
    }
    let legacy = BinaryRootWitnessPlan::for_profile(
        &descriptor(),
        3,
        256,
        BinaryFieldProfile::P128,
        true,
        0,
    )
    .unwrap();
    assert_eq!(legacy.field_profile(), BinaryFieldProfile::P128);
    assert_eq!(legacy.quotient_segment(), None);
    assert_eq!(
        legacy.projection_bounds().projection_count(),
        crate::binary_source::BINARY_PROJECTION_COUNT
    );
    assert_eq!(
        legacy.coefficient_batch_count().unwrap(),
        crate::binary_source::BINARY_PROJECTION_COUNT
    );
    let mut offset = 0;
    for (segment, shape) in legacy.repacking().segments().iter().enumerate() {
        let length = shape.elements * shape.digits * shape.geometry.physical_coefficient_width();
        assert_eq!(
            legacy.repacking().segment_range(segment).unwrap(),
            offset..offset + length
        );
        offset += length;
    }
    assert_eq!(legacy.repacking().domain_len(), offset.next_power_of_two());
    let residual = residual_envelope(1, 2);
    assert_eq!(legacy.projection_bounds().residual_bound(), residual);
    assert_eq!(
        legacy.projection_bounds().projection_bound(),
        u128::from(crate::binary_source::BINARY_SOURCE_Q - 1)
            * (legacy.rank() * 648) as u128
            * residual
    );
}

#[test]
fn p64_public_batch_layout_has_coefficients_and_no_projection_messages() {
    use crate::binary_source::{
        BinaryCommittedGroupManifest, BinaryRootPublic, OrdinaryNativeRootPlan, PrimeGroupClaim,
        PrimePlaneClaim, PrimePlaneManifest,
    };
    use crate::AkitaSetupDescriptor;
    use akita_params::binary_setup::BinaryFieldProfile;
    use jolt_field::{Ext2, Prime64Offset59};
    type E = Ext2<Prime64Offset59>;
    let setup = AkitaSetupDescriptor {
        max_num_vars: 0,
        max_num_batched_polys: 0,
        num_field_elements: crate::MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS,
        setup_seed: [41; 32].into(),
    };
    for field_profile in [BinaryFieldProfile::P128, BinaryFieldProfile::P64] {
        let carrier = crate::binary_source::binary_ordinary_profile_fixture(field_profile);
        let ordinary_carrier = carrier;
        let index = BinaryIndexMap::new(128, 8, 8, 2).unwrap();
        let profiles =
            BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, field_profile).unwrap();
        let descriptor = BinarySourceDescriptor::new(index, vec![[1; 32]], profiles).unwrap();
        let manifest = BinaryCommittedGroupManifest::with_field_profile(
            descriptor.clone(),
            0,
            &carrier,
            field_profile,
        )
        .unwrap();
        let encoded = manifest.canonical_bytes();
        let decoded = BinaryCommittedGroupManifest::from_bytes(&encoded).unwrap();
        assert_eq!(decoded.field_profile(), field_profile);
        let mut wrong_version = encoded;
        let version = b"AkitaBinaryCommitment".len();
        wrong_version[version] = if field_profile == BinaryFieldProfile::P64 {
            1
        } else {
            2
        };
        assert!(BinaryCommittedGroupManifest::from_bytes(&wrong_version).is_err());
        for (word, planes, mixed) in [(true, 0, false), (false, 1, false), (true, 1, true)] {
            let planes = planes * field_profile.extension_degree();
            let zero = if field_profile == BinaryFieldProfile::P64 {
                crate::binary_source::PrimeClaimValue::from([0, 0])
            } else {
                0.into()
            };
            let claim = word.then(|| {
                BinaryTerminalClaim::new(
                    &descriptor,
                    [1; 32],
                    vec![[0; 21]; 2],
                    vec![[0; 21]],
                    [0; 21],
                )
                .unwrap()
            });
            let prime = PrimePlaneManifest::with_field_profile(
                &descriptor,
                (planes > 0).then(|| PrimeGroupClaim {
                    point: vec![zero; 11],
                    evaluations: vec![PrimePlaneClaim {
                        polynomial: 0,
                        value: zero,
                    }],
                }),
                field_profile,
            )
            .unwrap();
            let public = BinaryRootPublic::new(
                &manifest,
                claim.as_ref(),
                &prime,
                &setup,
                1 << 22,
                256,
                mixed.then_some(ordinary_carrier),
            )
            .unwrap();
            let plan = public.plan();
            let coefficient_count = if field_profile == BinaryFieldProfile::P64 {
                1944
            } else {
                7
            };
            let ordinary = mixed.then(|| {
                OrdinaryNativeRootPlan::new(
                    ordinary_carrier,
                    if word { 5 } else { 2 } + usize::from(planes > 0),
                )
                .unwrap()
            });
            let other = 2 * usize::from(word)
                + manifest.b_rows()
                + manifest.d_label(word, planes).unwrap().rank as usize
                + 2 * prime.claim().map_or(0, |claim| claim.evaluations.len())
                + ordinary
                    .as_ref()
                    .map_or(0, OrdinaryNativeRootPlan::linear_batch_count)
                + ordinary
                    .as_ref()
                    .map(|ordinary| {
                        ordinary
                            .negative_binary_addresses(plan.repacking())
                            .unwrap()
                            .len()
                    })
                    .unwrap_or(0);
            assert_eq!(public.batch_count(), coefficient_count + other);
            let batches = vec![E::one(); public.batch_count()];
            let [b, d] = public.authentication_batches(&batches).unwrap();
            assert_eq!(b.len(), manifest.b_rows());
            assert_eq!(
                d.len(),
                manifest.d_label(word, planes).unwrap().rank as usize
            );
            if field_profile == BinaryFieldProfile::P64 {
                let segment = plan.quotient_segment().unwrap();
                assert_eq!(
                    segment,
                    if word { 5 } else { 2 }
                        + usize::from(planes > 0)
                        + ordinary
                            .as_ref()
                            .map_or(0, |ordinary| ordinary.segments().len())
                );
                assert!(!plan.opening_segments().contains(&segment));
                if let Some(ordinary) = ordinary {
                    let range = plan.repacking().segment_range(segment - 1).unwrap();
                    assert_eq!(
                        plan.repacking().segment_range(segment).unwrap().start,
                        range.end
                    );
                    assert_eq!(
                        plan.repacking().segments()[segment - 1],
                        *ordinary.segments().last().unwrap()
                    );
                }
                if word && planes == 0 && !mixed {
                    let challenges = Challenges::from_sparse(
                        vec![
                            SparseChallenge {
                                positions: Default::default(),
                                coeffs: Default::default()
                            };
                            2
                        ],
                        2,
                        1,
                    )
                    .unwrap();
                    let alpha = E::new(Prime64Offset59::from_u64(3), Prime64Offset59::from_u64(5));
                    let mut batches = vec![E::zero(); public.batch_count()];
                    for (index, batch) in batches.iter_mut().take(1944).enumerate() {
                        *batch = E::new(
                            Prime64Offset59::from_u64(index as u64 + 1),
                            Prime64Offset59::from_u64(index as u64 + 7),
                        );
                    }
                    let b = vec![E::zero(); manifest.payload_coefficients().unwrap()];
                    let d =
                        vec![E::zero(); manifest.d_label(word, planes).unwrap().rank as usize * 64];
                    let (weights, negative) = public
                        .relation(&challenges, alpha, &batches, &[], &[], &b, &d, None, None)
                        .unwrap();
                    assert!(negative.is_empty());
                    assert_eq!(weights.claim(), E::zero());
                    let rho = batches[..1944]
                        .chunks_exact(648)
                        .map(|row| row.try_into().unwrap())
                        .collect::<Vec<[E; 648]>>();
                    let direct = binary_direct_a_weights(plan, None, &challenges, &rho).unwrap();
                    assert_eq!(
                        weights.materialize().unwrap(),
                        direct.materialize().unwrap()
                    );
                    assert!(public
                        .relation(&challenges, alpha, &batches, &rho, &[], &b, &d, None, None)
                        .is_err());
                    assert!(public
                        .relation(
                            &challenges,
                            alpha,
                            &batches,
                            &[],
                            &[0; 7],
                            &b,
                            &d,
                            None,
                            None
                        )
                        .is_err());
                }
                assert!(BinaryFieldProfile::P64
                    .admit_root(field_profile.modulus(), 2)
                    .is_err());
            } else {
                assert_eq!(plan.quotient_segment(), None);
            }
        }
    }
}

#[test]
fn wide_column_roots_take_the_seven_digit_value_carry_segment() {
    // C = 256 keeps the six-digit value carry and hence its addresses; the
    // wide-column rows C = 512 and 1024 lay out a seven-digit carry instead.
    for (m, columns, value) in [
        (8, 256, BINARY_VALUE_CARRY_DIGITS),
        (8, 512, BINARY_WIDE_VALUE_CARRY_DIGITS),
        (8, 1024, BINARY_WIDE_VALUE_CARRY_DIGITS),
    ] {
        let descriptor = descriptor_geometry(m, columns, 1);
        let plan = BinaryRootWitnessPlan::for_profile(
            &descriptor,
            3,
            256,
            BinaryFieldProfile::P128,
            true,
            0,
        )
        .unwrap();
        let shapes = plan
            .repacking()
            .segments()
            .iter()
            .map(|shape| (shape.elements, shape.digits))
            .collect::<Vec<_>>();
        assert_eq!(
            shapes,
            vec![
                (m, 4),
                (columns * 3, 8),
                (columns, 1),
                (1, BINARY_PARITY_CARRY_DIGITS),
                (1, value),
            ]
        );
    }
}

/// Synthetic large lengths: roots of `2^29..2^32` carriers lay out their
/// witness, projections and typed A prefix with `usize` arithmetic only (the
/// carrier count itself exceeds `u32` at `2^32`), allocating nothing.
#[test]
fn block_rows_plan_their_witness_up_to_four_billion_carriers() {
    for (log, blocks, parity) in [(29, 2, 11), (30, 4, 11), (31, 8, 11), (32, 16, 12)] {
        let carriers = 1usize << log;
        let index = BinaryIndexMap::new(128, carriers, carriers, 1024).unwrap();
        assert_eq!(index.a_blocks(), blocks);
        let m = index.ring_rows();
        let descriptor = BinarySourceDescriptor::new(
            index,
            vec![[1; 32]],
            BinaryCommitmentProfiles {
                a: [2; 32],
                b: [3; 32],
            },
        )
        .unwrap();
        let plan = BinaryRootWitnessPlan::for_profile(
            &descriptor,
            3,
            64,
            BinaryFieldProfile::P128,
            true,
            0,
        )
        .unwrap();
        let shapes = plan
            .repacking()
            .segments()
            .iter()
            .map(|shape| (shape.elements, shape.digits))
            .collect::<Vec<_>>();
        assert_eq!(
            shapes,
            vec![
                (m, 4),
                (blocks * 1024 * 3, 8),
                (1024, 1),
                (1, parity),
                (1, BINARY_WIDE_VALUE_CARRY_DIGITS),
            ]
        );
        let bounds = plan.projection_bounds();
        assert_eq!(bounds.residual_rows(), 3 * blocks);
        assert_eq!(bounds.projection_bytes(), 13);
        // Response cells alone reach 2^(log - 12 + 12) = 2^log at 4096 cells
        // per ring row; the domain holds them past u32.
        let response = plan.repacking().segment_range(0).unwrap();
        assert!(response.len() >= m * 4 * 1024);
        assert!(plan.repacking().domain_len() >= 1usize << log);
        if log == 32 {
            assert!(plan.repacking().domain_len() > u32::MAX as usize);
        }
        let prefix =
            crate::binary_source::BinaryAPrefixLen::new(descriptor.index_map(), 3).unwrap();
        assert_eq!(prefix.rows, 65_536);
        assert_eq!(prefix.natural_len, 65_536 * 4096);
    }
}

/// Above `2^26` carriers only the identity with security evidence has a root
/// plan: one P128 polynomial with a word claim, no prime planes and no
/// ordinary group, on `wide-c-v1` columns with padded-stride lanes. Every
/// other identity of `2^27..2^32` fails closed; the same identities keep
/// their plans at `2^26`. Synthetic lengths, nothing is allocated.
#[test]
fn large_roots_admit_only_the_evidenced_identity() {
    use crate::binary_source::{
        binary_ordinary_profile_fixture, BinaryQuotientBounds, OrdinaryNativeRootPlan,
    };
    let descriptor = |log: usize, columns: usize, owners: usize, lanes: RootLaneLayout| {
        let carriers = 1usize << log;
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(128, carriers, carriers, columns).unwrap(),
            (0..owners).map(|owner| [owner as u8 + 1; 32]).collect(),
            BinaryCommitmentProfiles {
                a: [2; 32],
                b: [3; 32],
            },
        )
        .unwrap()
        .with_root_lane_layout(lanes)
    };
    let plan = |descriptor: &BinarySourceDescriptor, field, word, planes| {
        BinaryRootWitnessPlan::for_profile(descriptor, 3, 64, field, word, planes)
    };
    let (p128, p64) = (BinaryFieldProfile::P128, BinaryFieldProfile::P64);
    let (padded, interleaved) = (
        RootLaneLayout::PaddedStride,
        RootLaneLayout::InterleavedRuns,
    );
    let ordinary = |plan: BinaryRootWitnessPlan| {
        let first = plan
            .quotient_segment()
            .unwrap_or(plan.repacking().segments().len());
        let ordinary =
            OrdinaryNativeRootPlan::new(binary_ordinary_profile_fixture(p128), first).unwrap();
        plan.with_ordinary(&ordinary)
    };
    for log in [27, 28, 29, 32] {
        let evidenced = descriptor(log, 1024, 1, padded);
        assert!(plan(&evidenced, p128, true, 0).is_ok(), "2^{log}");
        // binary-and-prime-claims, prime claims only, and the
        // -plus-ordinary shape's ordinary group.
        assert!(plan(&evidenced, p128, true, 1).is_err(), "2^{log}");
        assert!(plan(&evidenced, p128, false, 1).is_err(), "2^{log}");
        assert!(ordinary(plan(&evidenced, p128, true, 0).unwrap()).is_err());
        // wide-c-dense-v1 lanes, two polynomials, the P64 field.
        assert!(plan(&descriptor(log, 1024, 1, interleaved), p128, true, 0).is_err());
        assert!(plan(&descriptor(log, 1024, 2, padded), p128, true, 0).is_err());
        // The P64 quotient lift itself holds there: the rejection is the
        // identity's.
        let a_block_rows = (1usize << (log - 12)).min(65_536);
        assert!(BinaryQuotientBounds::new(a_block_rows, 1024).is_ok());
        assert!(plan(&evidenced, p64, true, 0).is_err(), "2^{log}");
    }
    // c512 at 2^27 (m = 65536) passes the geometry arithmetic but has no evidence.
    assert!(plan(&descriptor(27, 512, 1, padded), p128, true, 0).is_err());
    // 2^26: every identity above still plans.
    let wide = descriptor(26, 1024, 1, padded);
    assert!(plan(&wide, p128, true, 1).is_ok());
    assert!(plan(&wide, p128, false, 1).is_ok());
    assert!(ordinary(plan(&wide, p128, true, 0).unwrap()).is_ok());
    assert!(plan(&descriptor(26, 1024, 1, interleaved), p128, true, 0).is_ok());
    assert!(plan(&descriptor(26, 1024, 2, padded), p128, true, 0).is_ok());
    assert!(plan(&wide, p64, true, 0).is_ok());
    assert!(plan(&descriptor(26, 512, 1, padded), p128, true, 0).is_ok());
    // Evidenced narrower blocks, also at or below 2^26, admit the evidenced
    // identity only: two polynomials, prime planes, the ordinary group,
    // interleaved lanes and P64 fail closed there too.
    let blocks = |log: usize, rows: usize, owners: usize, lanes: RootLaneLayout| {
        let carriers = 1usize << log;
        BinarySourceDescriptor::new(
            BinaryIndexMap::new(128, carriers, carriers, 1024)
                .unwrap()
                .with_a_block_rows(rows)
                .unwrap(),
            (0..owners).map(|owner| [owner as u8 + 1; 32]).collect(),
            BinaryCommitmentProfiles {
                a: [2; 32],
                b: [3; 32],
            },
        )
        .unwrap()
        .with_root_lane_layout(lanes)
    };
    for (log, rows) in [
        (26, 8192),
        (27, 16_384),
        (28, 32_768),
        (28, 16_384),
        (30, 32_768),
    ] {
        let evidenced = blocks(log, rows, 1, padded);
        assert!(evidenced.index_map().a_blocks() > 1);
        assert!(plan(&evidenced, p128, true, 0).is_ok(), "2^{log} {rows}");
        assert!(plan(&evidenced, p128, true, 1).is_err(), "2^{log} {rows}");
        assert!(plan(&evidenced, p128, false, 1).is_err(), "2^{log} {rows}");
        assert!(ordinary(plan(&evidenced, p128, true, 0).unwrap()).is_err());
        assert!(plan(&blocks(log, rows, 1, interleaved), p128, true, 0).is_err());
        assert!(plan(&blocks(log, rows, 2, padded), p128, true, 0).is_err());
        assert!(plan(&evidenced, p64, true, 0).is_err(), "2^{log} {rows}");
    }
}

/// The review's admission counterexamples fail closed before any plan
/// exists: 2^29 with 256-row blocks (root B 127,401,984 wide, 165.6 bits)
/// and 2^26 with eight polynomials and 256-row blocks (B 497,664 * 256 wide)
/// have no descriptor; eight polynomials with one block per column at 2^26
/// exceed the twelve-byte projection envelope (five polynomials), and a B
/// wider than the certified rank-two width has no commitment manifest.
#[test]
fn unevidenced_block_widths_and_wide_b_fail_closed() {
    let profiles = || BinaryCommitmentProfiles {
        a: [2; 32],
        b: [3; 32],
    };
    let ids = |owners: usize| {
        (0..owners)
            .map(|owner| {
                let mut id = [0; 32];
                id[..8].copy_from_slice(&(owner as u64).to_le_bytes());
                id
            })
            .collect::<Vec<_>>()
    };
    let index = |log: usize, columns: usize| {
        let carriers = 1usize << log;
        BinaryIndexMap::new(128, carriers, carriers, columns).unwrap()
    };
    assert!(index(29, 1024).with_a_block_rows(256).is_err());
    assert!(index(26, 1024).with_a_block_rows(256).is_err());
    let plan = |descriptor: &BinarySourceDescriptor| {
        BinaryRootWitnessPlan::for_profile(descriptor, 3, 64, BinaryFieldProfile::P128, true, 0)
    };
    let five = BinarySourceDescriptor::new(index(26, 1024), ids(5), profiles()).unwrap();
    assert!(plan(&five).is_ok());
    assert_eq!(
        plan(&five).unwrap().projection_bounds().projection_bytes(),
        12
    );
    let six = BinarySourceDescriptor::new(index(26, 1024), ids(6), profiles()).unwrap();
    assert!(plan(&six).is_err());
    let eight = BinarySourceDescriptor::new(index(26, 1024), ids(8), profiles()).unwrap();
    assert!(plan(&eight).is_err());
    // B binds 243 C P G digits: 426 polynomials at C = 1024 are the most the
    // rank-two P128 width holds; 427 have no manifest, whatever their plan.
    for (owners, admitted) in [(426usize, true), (427, false)] {
        let descriptor =
            BinarySourceDescriptor::new(index(20, 1024), ids(owners), profiles()).unwrap();
        let b = crate::binary_source::BinaryCommittedGroupManifest::profiles_for_field(
            descriptor.index_map(),
            owners,
            0,
            BinaryFieldProfile::P128,
        );
        assert_eq!(b.is_ok(), admitted, "{owners}");
    }
    assert_eq!(243 * 1024 * 426, 106_002_432);
    const { assert!(243 * 1024 * 427 > akita_params::binary_setup::P128_DIGIT_COMMITMENT_MAX_WIDTH) };
}
