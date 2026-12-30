use super::{
    ChallengeFilter, ProjectedCells, ProjectedL2Params, ProjectedPart, ProjectedPiece,
    ProjectedShifts,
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
    for (filter, shifts, tail) in [
        (
            ChallengeFilter::Unfiltered,
            ProjectedShifts::default(),
            "00",
        ),
        (ChallengeFilter::Certified, ProjectedShifts::default(), "01"),
        (ChallengeFilter::Unfiltered, shifted, "0201"),
        (ChallengeFilter::Certified, shifted, "0301"),
        (ChallengeFilter::Unfiltered, flipped, "0202"),
        (
            ChallengeFilter::Certified,
            ProjectedShifts {
                response: true,
                compression_flip: true,
                ..ProjectedShifts::default()
            },
            "0303",
        ),
    ] {
        form.challenge_filter = filter;
        form.shifts = shifts;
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
/// shifted form raises by two and follows with its shift flags.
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

/// A stored form names no projection layout: the text form has no `layout`
/// field, and the binary form's tail has no state past the shifted one.
#[test]
fn a_form_naming_a_projection_layout_is_refused() {
    let stored = ProjectedL2Fixture::new(1).stored();
    let text = serde_json::to_string(&stored).unwrap();
    let laid = format!("{},\"layout\":\"TwelveGroup\"}}", &text[..text.len() - 1]);
    assert!(serde_json::from_str::<ProjectedL2Params>(&laid)
        .unwrap_err()
        .to_string()
        .contains("unknown field `layout`"));

    let mut binary = postcard::to_allocvec(&stored).unwrap();
    assert_eq!(binary.last(), Some(&0));
    *binary.last_mut().unwrap() = 3;
    binary.extend([0, 0, 2]);
    assert!(postcard::from_bytes::<ProjectedL2Params>(&binary).is_err());
}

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
