//! A level's stored projection layout: its encodings, its domain range and
//! the topologies its parts plan on.

use super::*;
use akita_projection::{ProjectionLayout, Q128_MODULUS};

const LAYOUTS: [ProjectedLayout; 3] = [
    ProjectedLayout::FourGroup,
    ProjectedLayout::FourLayer,
    ProjectedLayout::TwelveGroup,
];

#[test]
fn each_layout_plans_its_parts_on_its_own_topologies() {
    let fixture = Fixture::new(1);
    let mut message_bytes = Vec::new();
    for layout in LAYOUTS {
        let stored = ProjectedL2Params {
            layout,
            ..fixture.stored()
        };
        let shape = fixture.derive(stored).unwrap();
        let projected = shape.projected_l2().unwrap();
        assert_eq!(projected.layout(), layout);
        assert_eq!(projected.modulus(), Q128_MODULUS);
        let plan = projected.projection_plan(0).unwrap();
        let expected = match layout {
            ProjectedLayout::FourGroup => ProjectionLayout::FourGroup,
            ProjectedLayout::FourLayer => ProjectionLayout::FourLayer,
            ProjectedLayout::TwelveGroup => ProjectionLayout::TwelveGroup,
        };
        assert_eq!(plan.layout(), expected);
        assert_eq!(projected.parts()[0].outputs(), plan.num_outputs());
        message_bytes.push(projected.message_bytes());
    }
    // The twelve-group image has 168 coordinates, the four-group ones 160.
    assert!(message_bytes[2] > message_bytes[0]);
}

#[test]
fn each_layout_admits_its_own_domains_and_topologies() {
    check_domain(ProjectedLayout::FourLayer, 34, 0).unwrap();
    for (layout, vars) in [
        (ProjectedLayout::FourGroup, 31),
        (ProjectedLayout::TwelveGroup, 31),
        (ProjectedLayout::FourLayer, 35),
        (ProjectedLayout::FourLayer, 9),
    ] {
        let error = check_domain(layout, vars, 0).unwrap_err();
        assert!(
            matches!(&error, AkitaError::UnsupportedSchedule(message) if message.contains("is outside")),
            "{error:?}"
        );
    }

    let plan = |layout| {
        ProjectionPlan::select_with_layout(layout, Q128_MODULUS, 20, 1 << 40, 1 << 10, 40).unwrap()
    };
    for (stored, projection) in [
        (ProjectedLayout::FourGroup, ProjectionLayout::FourGroup),
        (ProjectedLayout::FourLayer, ProjectionLayout::FourLayer),
        (ProjectedLayout::TwelveGroup, ProjectionLayout::TwelveGroup),
    ] {
        for other in [
            ProjectionLayout::FourGroup,
            ProjectionLayout::FourLayer,
            ProjectionLayout::TwelveGroup,
        ] {
            assert_eq!(
                check_topology(stored, &plan(other)).is_ok(),
                other == projection,
                "{stored:?} on a {other:?} plan"
            );
        }
    }
}

#[test]
fn a_layout_round_trips_in_text_and_binary() {
    let fixture = Fixture::new(1);
    let default = fixture.stored();
    let default_binary = postcard::to_allocvec(&default).unwrap();
    let mut stored = default.clone();
    stored.layout = ProjectedLayout::TwelveGroup;
    let text = serde_json::to_string(&stored).unwrap();
    assert!(text.ends_with(",\"layout\":\"TwelveGroup\"}"), "{text}");
    assert_eq!(
        serde_json::from_str::<ProjectedL2Params>(&text).unwrap(),
        stored
    );
    assert!(!serde_json::to_string(&default).unwrap().contains("layout"));

    let binary = postcard::to_allocvec(&stored).unwrap();
    assert_eq!(
        postcard::from_bytes::<ProjectedL2Params>(&binary).unwrap(),
        stored
    );
    // The form tail's fourth state, the unfiltered filter, no shift flags and
    // the layout, in place of the unfiltered tail.
    assert_eq!(&default_binary[default_binary.len() - 1..], &[0]);
    assert_eq!(binary.len(), default_binary.len() + 3);
    assert_eq!(&binary[default_binary.len() - 1..], &[3, 0, 0, 2]);
    // A laid tail of the default layout encodes no form.
    let mut laid_default = binary.clone();
    *laid_default.last_mut().unwrap() = 0;
    assert!(postcard::from_bytes::<ProjectedL2Params>(&laid_default).is_err());
}
