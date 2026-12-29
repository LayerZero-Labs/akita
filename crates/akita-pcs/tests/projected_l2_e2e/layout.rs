//! A planned projected-L2 level whose parts plan in the twelve-group
//! projection layout proves, verifies and keeps its bytes.

use super::*;

/// The golden line of the planned [`Fp128DenseProjected`] schedule with its
/// level in the twelve-group layout.
const GOLDEN_TWELVE_GROUP: &str = "fp128_dense_projected_twelve_group final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=71065 proof=f4a6723fecfb5dd1ad1dcad9f2356a8fb1c827df89c1f1b88a76d68a94362be0";

/// The level's stored form names the twelve-group layout, so each part's
/// image has `12 × 14 = 168` coordinates, which the byte model prices. The
/// proof verifies and a wrong claim is rejected.
#[test]
fn a_projected_level_in_the_twelve_group_layout_proves_verifies_and_keeps_its_bytes() {
    assert_keeps_its_bytes::<Fp128DenseProjected>(
        ProjectedL2Suffix::Searched,
        LevelEdit::TwelveGroup,
        GOLDEN_TWELVE_GROUP,
        |_| Vec::new(),
    );
}
