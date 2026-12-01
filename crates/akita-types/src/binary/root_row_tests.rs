//! The roots the direct setup row audit admits, before any row geometry.
use super::{audit_binary_root_direct_setup_row, DIRECT_SETUP_SCOPE};
use crate::binary::{binary_ordinary_profile_fixture, binary_word_manifest_fixture};
use akita_error::AkitaError;
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::schedule::{FoldParams, FoldSchedule, TerminalFoldParams};
use akita_params::test_fixtures::committed_params;
use akita_params::SetupContributionMode;

/// A row whose first successor has no setup prefix. Its lengths are those of
/// no binary root, so the row audit refuses it for every root that reaches
/// the row audit.
fn direct_row() -> FoldSchedule {
    let fold = FoldParams {
        params: committed_params(64),
        input_witness_len: 64,
        output_witness_len: 64,
    };
    let schedule = FoldSchedule {
        root_accumulated_setup_prefix_len: 0,
        root: fold.clone(),
        recursive_folds: vec![fold],
        terminal: TerminalFoldParams::from_expanded_group(committed_params(64)),
    };
    assert_eq!(
        schedule.recursive_folds[0].predecessor_setup_contribution_mode(),
        SetupContributionMode::Direct
    );
    schedule
}

/// The audit's error for the fixture root of `field` with `prime_planes`
/// prime planes and, when `ordinary`, the fixture's ordinary source.
fn refusal(field: BinaryFieldProfile, prime_planes: usize, ordinary: bool) -> String {
    let manifest = binary_word_manifest_fixture(field, 1);
    let ordinary = ordinary.then(|| binary_ordinary_profile_fixture(field));
    let error =
        audit_binary_root_direct_setup_row(&direct_row(), &manifest, prime_planes, ordinary)
            .unwrap_err();
    assert!(matches!(error, AkitaError::InvalidSetup(_)), "{error}");
    error.to_string()
}

#[test]
fn direct_setup_row_under_a_128_bit_root_is_refused_by_the_audit() {
    for prime_planes in [0, 1] {
        let refused = refusal(BinaryFieldProfile::P128, prime_planes, false);
        assert!(refused.contains(DIRECT_SETUP_SCOPE), "{refused}");
        assert!(
            refused.contains("field profile is not the 64-bit profile"),
            "{refused}"
        );
    }
}

#[test]
fn direct_setup_row_under_a_root_with_an_ordinary_source_is_refused_by_the_audit() {
    for prime_planes in [0, 2] {
        let refused = refusal(BinaryFieldProfile::P64, prime_planes, true);
        assert!(refused.contains(DIRECT_SETUP_SCOPE), "{refused}");
        assert!(refused.contains("root has an ordinary source"), "{refused}");
    }
}

/// The control of the two refusals above: the same row under the admitted
/// kind of root passes the scope test and is refused by the row audit, for
/// its lengths.
#[test]
fn direct_setup_row_under_a_64_bit_root_without_an_ordinary_source_reaches_the_row_audit() {
    for prime_planes in [0, 2] {
        let refused = refusal(BinaryFieldProfile::P64, prime_planes, false);
        assert!(!refused.contains(DIRECT_SETUP_SCOPE), "{refused}");
        assert!(refused.contains("trusted geometry"), "{refused}");
    }
}
