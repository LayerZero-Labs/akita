use super::{
    ChallengeFilter, ProjectedCells, ProjectedL2Params, ProjectedLayout, ProjectedPart,
    ProjectedPiece, ProjectedShifts,
};
use crate::test_fixtures::ProjectedL2Fixture;

#[test]
fn a_stored_form_appends_its_frozen_descriptor_to_the_level_descriptor() {
    let piece = |cells, start, end, cap| ProjectedPiece {
        cells,
        start,
        end,
        part: 0,
        cap,
    };
    let mut form = ProjectedL2Params {
        response_acceptance_cap: 1 << 30,
        response_log_basis: 6,
        parts: vec![ProjectedPart {
            honest_abort_bits: 40,
        }],
        pieces: vec![
            piece(ProjectedCells::Response, 0, 64, 1 << 30),
            piece(ProjectedCells::ResponsePlane { plane: 1 }, 0, 128, 1 << 20),
            piece(ProjectedCells::Opening, 0, 32, 5),
            piece(ProjectedCells::InnerImage, 8, 16, 7),
        ],
        challenge_filter: ChallengeFilter::Unfiltered,
        shifts: ProjectedShifts::default(),
        layout: Default::default(),
    };
    let fixture = ProjectedL2Fixture::new(1);
    let plain = fixture.lp.canonical_descriptor_bytes();
    let shifted = ProjectedShifts {
        response: true,
        ..ProjectedShifts::default()
    };
    let flipped = ProjectedShifts {
        compression_flip: true,
        ..ProjectedShifts::default()
    };
    let none = ProjectedShifts::default();
    let both = ProjectedShifts {
        response: true,
        compression_flip: true,
        ..ProjectedShifts::default()
    };
    let (four_group, four_layer, twelve_group) = (
        ProjectedLayout::FourGroup,
        ProjectedLayout::FourLayer,
        ProjectedLayout::TwelveGroup,
    );
    for (filter, shifts, layout, tail) in [
        (ChallengeFilter::Unfiltered, none, four_group, "00"),
        (ChallengeFilter::Certified, none, four_group, "01"),
        (ChallengeFilter::Unfiltered, shifted, four_group, "0201"),
        (ChallengeFilter::Certified, shifted, four_group, "0301"),
        (ChallengeFilter::Unfiltered, flipped, four_group, "0202"),
        (ChallengeFilter::Certified, both, four_group, "0303"),
        (ChallengeFilter::Unfiltered, none, four_layer, "040001"),
        (ChallengeFilter::Unfiltered, none, twelve_group, "040002"),
        (ChallengeFilter::Certified, shifted, twelve_group, "050102"),
        (ChallengeFilter::Certified, both, four_layer, "050301"),
    ] {
        form.challenge_filter = filter;
        form.shifts = shifts;
        form.layout = layout;
        let mut lp = fixture.lp.clone();
        lp.projected_l2 = Some(form.clone());
        let bytes = lp.canonical_descriptor_bytes();
        let suffix = bytes.strip_prefix(plain.as_slice()).unwrap();
        let hex = suffix
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(hex, format!("{FROZEN_FORM_DESCRIPTOR}{tail}"));
    }
}

/// `b"akita-projected-l2-v1"`, then `Z_acc`, the response radix, the parts
/// and the pieces in little-endian fixed width, each piece its cell tag
/// (and plane), span, part and cap, before the filter byte, which a
/// shifted form raises by two and follows with its shift flags, and a form
/// of a layout other than the four-group one raises by four and follows
/// with its shift flags and layout byte.
const FROZEN_FORM_DESCRIPTOR: &str = "616b6974612d70726f6a65637465642d6c322d7631\
    00000040000000000000000000000000\
    06000000\
    0100000000000000\
    28000000\
    0400000000000000\
    00\
    0000000000000000\
    4000000000000000\
    00000000\
    00000040000000000000000000000000\
    0101000000\
    0000000000000000\
    8000000000000000\
    00000000\
    00001000000000000000000000000000\
    02\
    0000000000000000\
    2000000000000000\
    00000000\
    05000000000000000000000000000000\
    03\
    0800000000000000\
    1000000000000000\
    00000000\
    07000000000000000000000000000000";

#[cfg(not(feature = "projected-l2"))]
#[test]
fn without_the_feature_a_projected_level_has_no_shape() {
    use crate::test_fixtures::projected_l2_relation_geometry;
    use crate::{FoldPredecessor, FoldProofShape};
    use akita_error::AkitaError;

    let fixture = ProjectedL2Fixture::new(1);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(fixture.stored());
    let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
    let Err(AkitaError::UnsupportedSchedule(message)) = FoldProofShape::derive(
        &lp,
        &fixture.opening,
        1,
        geometry,
        FoldPredecessor::Root,
        None,
    ) else {
        panic!("a projected level derived a shape without the feature");
    };
    assert!(
        message.contains("requires the projected-l2 feature"),
        "{message}"
    );
}
