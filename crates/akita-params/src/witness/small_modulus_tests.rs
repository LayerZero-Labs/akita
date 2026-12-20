//! Witness layouts with and without small-modulus groups.
//!
//! Two kinds of test live here.
//!
//! The forced-layout tests build one level whose only group commits modulo a
//! small prime and check the integer quotient rows of its witness.
//!
//! The pin test fixes the descriptor bytes and the witness layout of levels
//! that have no small-modulus group. Its fixtures and its fingerprint use only
//! items that do not depend on the small-modulus types, so the recorded values
//! are known answers of the field route: [`pin_fixtures`],
//! [`layout_fingerprint`], [`descriptor_fingerprint`] and [`fnv1a64`] produce
//! one [`RecordedPin`] literal for each fixture, stored in [`RECORDED_PINS`].
//! While a fixture has no recorded pin the pin test fails and prints the
//! literal it computed, so that an unrecorded pin is never read as a passing
//! check.

use super::*;
use crate::descriptor_bytes::push_usize;
use crate::sis::{
    compute_num_digits_field_width, small_modulus_outer_depth, InnerCommitModulus,
    InnerCommitSecurityRoute, SisMatrixRole, SisTableDigest, SisTableKey, SmallCommitPrime,
    DEFAULT_SIS_SECURITY_POLICY,
};
use crate::{
    CommitmentPayloadMode, InnerCommitMatrixParams, RingRelationMode, SisModulusProfileId,
};
use akita_challenges::FoldChallengeDistribution;

const LOG_BASIS: u32 = 3;
const FOLD_DIGITS: usize = 4;
const FIELD: SisModulusProfileId = SisModulusProfileId::Q64Offset59;

fn test_prime() -> SmallCommitPrime {
    SmallCommitPrime::try_new(8_404_993).expect("test prime")
}

/// One level with a single group at the 64-bit field: `n_a` inner rows, one
/// inner digit, base 8 everywhere and four fold digits. With `small` the
/// group's inner matrix is given the small-modulus route directly, without
/// the rank cell, so the layout can be exercised at any shape.
fn forced_level(
    ring_dimension: usize,
    n_a: usize,
    positions_per_block: usize,
    live_ring_elements: usize,
    outer_depth: usize,
    small: bool,
) -> CommittedGroupParams {
    let open_depth = compute_num_digits_field_width(FIELD.field_bits(), LOG_BASIS);
    let mut lp = CommittedGroupParams::params_only(
        FIELD,
        ring_dimension,
        LOG_BASIS,
        n_a,
        4,
        2,
        FoldChallengeDistribution::pm1_only(3),
    )
    .with_decomp(
        positions_per_block,
        live_ring_elements,
        1,
        outer_depth,
        open_depth,
    )
    .expect("forced level params");
    lp.own_group_mut().opening.num_digits_fold = FOLD_DIGITS;
    if small {
        let inner = lp.inner().matrix;
        lp.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams {
            output_rank: inner.output_rank(),
            input_width: inner.input_width(),
            security_route: InnerCommitSecurityRoute::LinfSmallModulus {
                key: SisTableKey {
                    policy: DEFAULT_SIS_SECURITY_POLICY,
                    table_digest: SisTableDigest::CURRENT,
                    modulus_profile: FIELD,
                    role: SisMatrixRole::Inner,
                    ring_dimension: u32::try_from(ring_dimension).expect("test ring dimension"),
                    coeff_linf_bound: 835_380,
                },
                prime: test_prime(),
            },
        };
    }
    lp
}

fn level_layout(
    lp: &CommittedGroupParams,
    num_chunks: usize,
) -> Result<(RelationWitnessGeometry, RelationQuotientPlan, WitnessLayout), AkitaError> {
    let opening_batch = OpeningClaimsLayout::new(0, 1)?;
    let geometry = RelationWitnessGeometry::for_level(lp, &opening_batch, 1)?;
    let plan = RelationQuotientPlan::for_field_bits(lp, FIELD.field_bits())?;
    let layout = WitnessLayout::new(lp, &opening_batch, &geometry, num_chunks, plan)?;
    Ok((geometry, plan, layout))
}

/// Width 4,096 at degree 512 and rank 4 with 256 live blocks, a shape of an
/// admitted cell.
fn test_level(small: bool) -> CommittedGroupParams {
    let outer_depth = small_modulus_outer_depth(test_prime(), LOG_BASIS);
    let mut lp = forced_level(512, 4, 4_096, 256 * 4_096, outer_depth, small);
    lp.payload_mode = CommitmentPayloadMode::Raw;
    lp
}

#[test]
fn forced_one_group_layout_has_the_outer_depth_quotient_depth_and_rows() {
    let small = test_level(true);
    let field = test_level(false);
    assert_eq!(
        small.inner().matrix.commit_modulus(),
        InnerCommitModulus::SmallPrime(test_prime())
    );
    assert_eq!(
        field.inner().matrix.commit_modulus(),
        InnerCommitModulus::Field
    );
    assert_eq!(small.outer().digits.num_digits, 8);
    assert_eq!(small.inner().matrix.input_width(), 4_096);

    let (geometry, plan, layout) = level_layout(&small, 1).expect("small-modulus layout");
    let (field_geometry, _, field_layout) = level_layout(&field, 1).expect("field layout");

    let rows = geometry.rhs_layout().groups[0]
        .integer_quotient
        .expect("integer quotient rows of the small-modulus group");
    assert_eq!(rows.prime, test_prime());
    assert_eq!(rows.depth.get(), 11);
    assert!(field_geometry.rhs_layout().groups[0]
        .integer_quotient
        .is_none());
    assert!(field_layout.integer_quotient_rows().is_empty());

    // The T block of the one unit: blocks * rank * outer depth * degree.
    let unit = layout.unit(0, 0).expect("unit");
    assert_eq!(unit.t_range().len(), 256 * 4 * 8 * 512);
    assert_eq!(unit.t_range().len(), 4_194_304);

    // One integer quotient row for each A row, after every ordinary quotient
    // row, each of depth * degree cells.
    let k_rows = layout.integer_quotient_rows();
    assert_eq!(k_rows.len(), 4);
    let mut cursor = layout.r_rows().last().expect("quotient rows").range().end;
    for (a_row, row) in k_rows.iter().enumerate() {
        assert_eq!(row.group_index(), 0);
        assert_eq!(row.a_row(), a_row);
        // Relation rows: the consistency row, then the A rows.
        assert_eq!(row.relation_row(), 1 + a_row);
        assert_eq!(row.prime(), test_prime());
        assert_eq!(row.depth().get(), 11);
        assert_eq!(row.ring_dimension(), 512);
        assert_eq!(row.range().start, cursor);
        assert_eq!(row.range().len(), 11 * 512);
        cursor = row.range().end;
    }
    assert_eq!(cursor, layout.live_coeff_len());
    assert_eq!(layout.tail_range().end, cursor);
    let k_cells: usize = k_rows.iter().map(|row| row.range().len()).sum();
    assert_eq!(k_cells, 22_528);
    assert_eq!(
        layout.live_coeff_len(),
        field_layout.live_coeff_len() + k_cells
    );
    // The ordinary quotient rows did not move.
    assert_eq!(layout.r_rows(), field_layout.r_rows());
    assert_eq!(layout.units(), field_layout.units());

    // Digit-major addresses.
    assert_eq!(
        layout.k_coefficient_index(0, 2, 3, 5).expect("k address"),
        k_rows[2].range().start + 3 * 512 + 5
    );
    assert_eq!(
        layout
            .k_coefficient_index(0, 3, 10, 511)
            .expect("k address"),
        layout.live_coeff_len() - 1
    );
    assert!(layout.k_coefficient_index(0, 0, 11, 0).is_err());
    assert!(layout.k_coefficient_index(0, 0, 0, 512).is_err());
    assert!(layout.k_coefficient_index(0, 4, 0, 0).is_err());
    assert!(layout.k_coefficient_index(1, 0, 0, 0).is_err());
    assert!(field_layout.k_coefficient_index(0, 0, 0, 0).is_err());

    layout
        .validate_internal_ranges()
        .expect("exact live partition");
    layout
        .validate_tail(&small, geometry.rhs_layout(), plan)
        .expect("canonical tail");
    // A layout of the field level is not canonical for the small-modulus one.
    assert!(field_layout
        .validate_tail(&small, geometry.rhs_layout(), plan)
        .is_err());
}

#[test]
fn compressed_layout_places_integer_quotients_before_every_compression_span() {
    let outer_depth = small_modulus_outer_depth(test_prime(), LOG_BASIS);
    let small = forced_level(128, 2, 4, 8, outer_depth, true);
    assert_eq!(small.payload_mode, CommitmentPayloadMode::Compressed);
    let (geometry, plan, layout) = level_layout(&small, 1).expect("compressed layout");
    let rows = geometry.rhs_layout().groups[0]
        .integer_quotient
        .expect("integer quotient rows");
    let k_rows = layout.integer_quotient_rows();
    assert_eq!(k_rows.len(), 2);
    let first_f = layout.compression_layers()[0].f_spans()[0].1.range().start;
    for row in k_rows {
        assert_eq!(row.range().len(), rows.depth.get() * 128);
        assert!(row.range().end <= first_f);
    }
    for interval in layout.negative_binary_support_intervals() {
        for row in k_rows {
            assert!(row.range().end <= interval.start || interval.end <= row.range().start);
        }
    }
    let prefix: usize = layout
        .r_rows()
        .iter()
        .map(WitnessQuotientRowLayout::range)
        .chain(k_rows.iter().map(WitnessIntegerQuotientRowLayout::range))
        .filter(|range| range.end <= first_f)
        .map(|range| range.len())
        .sum();
    let block = geometry
        .rhs_layout()
        .relation_coefficient_block_len()
        .unwrap();
    let mut expected = WitnessTailShape::from_len(prefix);
    expected.push_align(block).unwrap();
    for layer in layout.compression_layers() {
        let f = &layer.f_spans()[0].1;
        let alignment = f
            .map()
            .ring_dimension()
            .max(layer.h_span().map().ring_dimension());
        let end = layout.r_rows()[layer.h_quotient_row().unwrap()].range().end;
        expected
            .push_step(alignment, end - f.range().start)
            .unwrap();
    }
    expected.push_align(block).unwrap();
    assert_eq!(layout.chunk_shape().expect("shape").tail, expected);
    layout
        .validate_internal_ranges()
        .expect("exact live partition");
    layout
        .validate_tail(&small, geometry.rhs_layout(), plan)
        .expect("canonical tail");
    // The measuring pass and the materializing pass agree.
    let opening_batch = OpeningClaimsLayout::new(0, 1).expect("opening batch");
    assert_eq!(
        WitnessLayout::scalar_live_coeff_len(&small, &opening_batch, 1, 1, plan)
            .expect("measured length"),
        layout.live_coeff_len()
    );
    let field = forced_level(128, 2, 4, 8, outer_depth, false);
    let (_, _, field_layout) = level_layout(&field, 1).expect("field layout");
    assert!(layout.live_coeff_len() > field_layout.live_coeff_len());
}

#[test]
fn small_modulus_layout_refuses_a_wrong_outer_depth_mode_or_chunk_count() {
    let outer_depth = small_modulus_outer_depth(test_prime(), LOG_BASIS);
    // The field-width outer depth is not the depth of the prime.
    let field_width = compute_num_digits_field_width(FIELD.field_bits(), LOG_BASIS);
    assert_ne!(field_width, outer_depth);
    let wrong_depth = forced_level(128, 2, 4, 8, field_width, true);
    let error = level_layout(&wrong_depth, 1).expect_err("outer depth of the field");
    assert!(error.to_string().contains("outer digit depth"), "{error}");
    // The same level over the field is laid out.
    level_layout(&forced_level(128, 2, 4, 8, field_width, false), 1).expect("field level");

    // A reduced-evaluation relation has no place for the quotient rows.
    let mut reduced = forced_level(128, 2, 4, 8, outer_depth, true);
    reduced.ring_relation_mode = RingRelationMode::ReducedEvaluation;
    let opening_batch = OpeningClaimsLayout::new(0, 1).expect("opening batch");
    let geometry =
        RelationWitnessGeometry::for_level(&reduced, &opening_batch, 1).expect("geometry");
    assert!(WitnessLayout::new(
        &reduced,
        &opening_batch,
        &geometry,
        1,
        RelationQuotientPlan::ReducedEvaluation,
    )
    .is_err());

    // The quotient depth is computed for the level's own chunk count.
    let small = forced_level(128, 2, 4, 8, outer_depth, true);
    let error = level_layout(&small, 2).expect_err("another chunk count");
    assert!(error.to_string().contains("chunk count"), "{error}");
    let plan = RelationQuotientPlan::for_field_bits(&small, FIELD.field_bits()).expect("plan");
    assert!(WitnessLayout::scalar_live_coeff_len(&small, &opening_batch, 1, 2, plan).is_err());

    // A prime without a transform at the ring dimension: 14,253,409 - 1 is
    // divisible by 32 and not by 64.
    let mut no_transform = forced_level(128, 2, 4, 8, outer_depth, true);
    let inner = no_transform.inner().matrix;
    let key = inner.sis_table_key().expect("small-modulus table key");
    no_transform.own_group_mut().profile.inner.matrix = InnerCommitMatrixParams {
        output_rank: inner.output_rank(),
        input_width: inner.input_width(),
        security_route: InnerCommitSecurityRoute::LinfSmallModulus {
            key,
            prime: SmallCommitPrime::try_new(14_253_409).expect("second prime"),
        },
    };
    let error = level_layout(&no_transform, 1).expect_err("no transform at degree 128");
    assert!(error.to_string().contains("no transform"), "{error}");
}

/// 64-bit FNV-1a, written out so that the pin test needs no hashing crate.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn push_range(bytes: &mut Vec<u8>, range: Range<usize>) {
    push_usize(bytes, range.start);
    push_usize(bytes, range.end);
}

/// Every range of a witness layout, in a fixed order, through accessors only.
fn layout_fingerprint(layout: &WitnessLayout) -> Vec<u8> {
    let mut bytes = Vec::new();
    push_usize(&mut bytes, layout.units().len());
    for unit in layout.units() {
        push_usize(&mut bytes, unit.group_index());
        push_usize(&mut bytes, unit.chunk_index());
        push_usize(&mut bytes, unit.global_block_start());
        push_usize(&mut bytes, unit.num_live_blocks());
        push_range(&mut bytes, unit.z_range());
        push_range(&mut bytes, unit.e_range());
        push_range(&mut bytes, unit.t_range());
    }
    push_usize(&mut bytes, layout.quotient_depth().unwrap_or(0));
    push_usize(&mut bytes, layout.r_rows().len());
    for row in layout.r_rows() {
        push_usize(&mut bytes, row.geometry().physical_coefficient_width());
        push_range(&mut bytes, row.range());
    }
    push_usize(&mut bytes, layout.compression_layers().len());
    for layer in layout.compression_layers() {
        push_usize(&mut bytes, layer.map_index());
        for (group_index, span) in layer.f_spans() {
            push_usize(&mut bytes, *group_index);
            push_range(&mut bytes, span.range());
        }
        push_range(&mut bytes, layer.h_span().range());
        for &(group_index, row) in layer.f_quotient_rows().into_iter().flatten() {
            push_usize(&mut bytes, group_index);
            push_usize(&mut bytes, row);
        }
        push_usize(&mut bytes, layer.h_quotient_row().unwrap_or(usize::MAX));
    }
    push_usize(&mut bytes, layout.compression_alignment_ranges().len());
    for range in layout.compression_alignment_ranges() {
        push_range(&mut bytes, range.clone());
    }
    push_range(&mut bytes, layout.tail_range());
    push_usize(&mut bytes, layout.live_coeff_len());
    bytes
}

/// Canonical descriptor bytes of every group of a level, in group order.
fn descriptor_fingerprint(lp: &CommittedGroupParams) -> Vec<u8> {
    let mut bytes = Vec::new();
    for group in lp.groups() {
        let descriptor = group.canonical_descriptor_bytes();
        push_usize(&mut bytes, descriptor.len());
        bytes.extend_from_slice(&descriptor);
    }
    bytes
}

struct PinFixture {
    name: &'static str,
    params: CommittedGroupParams,
    opening_batch: OpeningClaimsLayout,
    num_chunks: usize,
    plan: RelationQuotientPlan,
}

/// Levels without any small-modulus group: one group at the 32-bit field in
/// two chunks, one group at the 64-bit field with a raw and with a compressed
/// payload, and two and three groups of mixed ring dimensions.
fn pin_fixtures() -> Vec<PinFixture> {
    let mut fixtures = Vec::new();

    let mut chunked = CommittedGroupParams::params_only(
        SisModulusProfileId::Q32Offset99,
        128,
        2,
        1,
        1,
        1,
        FoldChallengeDistribution::pm1_only(1),
    )
    .with_decomp(4, 25, 1, 2, 2)
    .expect("chunked params");
    chunked.own_group_mut().opening.num_digits_fold = 3;
    fixtures.push(PinFixture {
        name: "q32-one-group-two-chunks-compressed",
        params: chunked,
        opening_batch: OpeningClaimsLayout::new(0, 2).expect("opening batch"),
        num_chunks: 2,
        plan: RelationQuotientPlan::quotient_lift(2).expect("plan"),
    });

    for (name, payload_mode) in [
        ("q64-one-group-raw", CommitmentPayloadMode::Raw),
        (
            "q64-one-group-compressed",
            CommitmentPayloadMode::Compressed,
        ),
    ] {
        let open_depth =
            compute_num_digits_field_width(SisModulusProfileId::Q64Offset59.field_bits(), 3);
        let mut params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q64Offset59,
            128,
            3,
            2,
            4,
            2,
            FoldChallengeDistribution::pm1_only(3),
        )
        .with_decomp(4, 8, 1, open_depth, open_depth)
        .expect("64-bit params");
        params.own_group_mut().opening.num_digits_fold = 4;
        params.payload_mode = payload_mode;
        let plan = RelationQuotientPlan::for_field_bits(
            &params,
            SisModulusProfileId::Q64Offset59.field_bits(),
        )
        .expect("plan");
        fixtures.push(PinFixture {
            name,
            params,
            opening_batch: OpeningClaimsLayout::new(0, 1).expect("opening batch"),
            num_chunks: 1,
            plan,
        });
    }

    for (name, group_count) in [("q128-two-groups-raw", 2), ("q128-three-groups-raw", 3)] {
        let (mut params, opening_batch) = crate::test_fixtures::address_oracle_fixture(group_count);
        params.payload_mode = CommitmentPayloadMode::Raw;
        let plan = RelationQuotientPlan::for_field_bits(
            &params,
            SisModulusProfileId::Q128Offset6A23801F.field_bits(),
        )
        .expect("plan");
        fixtures.push(PinFixture {
            name,
            params,
            opening_batch,
            num_chunks: 1,
            plan,
        });
    }
    fixtures
}

/// Lengths and FNV-1a digests of one fixture's descriptor and layout bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecordedPin {
    name: &'static str,
    descriptor_len: usize,
    descriptor_fnv: u64,
    layout_len: usize,
    layout_fnv: u64,
}

/// Pins recorded at the revision before the small-modulus types existed.
///
/// Empty until recorded; see the module comment. The pin test fails while a
/// fixture is missing here.
const RECORDED_PINS: &[RecordedPin] = &[
    RecordedPin {
        name: "q32-one-group-two-chunks-compressed",
        descriptor_len: 254,
        descriptor_fnv: 17580494860326141087,
        layout_len: 560,
        layout_fnv: 8884918177238567942,
    },
    RecordedPin {
        name: "q64-one-group-raw",
        descriptor_len: 254,
        descriptor_fnv: 381629656567701775,
        layout_len: 360,
        layout_fnv: 12908372897766746024,
    },
    RecordedPin {
        name: "q64-one-group-compressed",
        descriptor_len: 254,
        descriptor_fnv: 381629656567701775,
        layout_len: 600,
        layout_fnv: 9414460666737666934,
    },
    RecordedPin {
        name: "q128-two-groups-raw",
        descriptor_len: 508,
        descriptor_fnv: 7227940642820726675,
        layout_len: 584,
        layout_fnv: 9242342336560881571,
    },
    RecordedPin {
        name: "q128-three-groups-raw",
        descriptor_len: 762,
        descriptor_fnv: 12541414697414212380,
        layout_len: 808,
        layout_fnv: 9812108674364621870,
    },
];

fn computed_pin(fixture: &PinFixture) -> RecordedPin {
    let geometry = RelationWitnessGeometry::for_level(&fixture.params, &fixture.opening_batch, 1)
        .expect("relation geometry");
    let layout = WitnessLayout::new(
        &fixture.params,
        &fixture.opening_batch,
        &geometry,
        fixture.num_chunks,
        fixture.plan,
    )
    .expect("witness layout");
    let descriptor = descriptor_fingerprint(&fixture.params);
    let layout_bytes = layout_fingerprint(&layout);
    RecordedPin {
        name: fixture.name,
        descriptor_len: descriptor.len(),
        descriptor_fnv: fnv1a64(&descriptor),
        layout_len: layout_bytes.len(),
        layout_fnv: fnv1a64(&layout_bytes),
    }
}

#[test]
fn layouts_without_small_modulus_groups_carry_no_integer_quotient() {
    for fixture in pin_fixtures() {
        for group in fixture.params.groups() {
            assert_eq!(
                group.profile.inner.matrix.commit_modulus(),
                InnerCommitModulus::Field,
                "{}",
                fixture.name
            );
            assert!(group.profile.small_modulus_matrix_key().is_none());
        }
        let geometry =
            RelationWitnessGeometry::for_level(&fixture.params, &fixture.opening_batch, 1)
                .expect("relation geometry");
        assert!(geometry
            .rhs_layout()
            .groups
            .iter()
            .all(|group| group.integer_quotient.is_none()));
        let layout = WitnessLayout::new(
            &fixture.params,
            &fixture.opening_batch,
            &geometry,
            fixture.num_chunks,
            fixture.plan,
        )
        .expect("witness layout");
        assert!(
            layout.integer_quotient_rows().is_empty(),
            "{}",
            fixture.name
        );
        layout
            .validate_internal_ranges()
            .expect("exact live partition");
    }
}

#[test]
fn layouts_without_small_modulus_groups_match_their_recorded_pins() {
    let mut failures = Vec::new();
    for fixture in pin_fixtures() {
        let computed = computed_pin(&fixture);
        match RECORDED_PINS.iter().find(|pin| pin.name == computed.name) {
            Some(recorded) if *recorded == computed => {}
            Some(recorded) => failures.push(format!(
                "pin differs for {}: recorded {recorded:?}, computed {computed:?}",
                computed.name
            )),
            None => failures.push(format!("pin not recorded: {computed:?},")),
        }
    }
    assert!(
        failures.is_empty(),
        "descriptor and layout pins:\n{}",
        failures.join("\n")
    );
}
