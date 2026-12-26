use super::{ProjectedL2Placement, ProjectedResponseDigits};
use crate::{SisModulusProfileId, SisTableDigest};

#[test]
fn a_placement_offers_only_ascending_rings_the_dispatch_and_table_admit() {
    let placement = |outer_opening_ring_dims| ProjectedL2Placement {
        fold_level: 2,
        response_digits: ProjectedResponseDigits::DigitNorm {
            fold_digits: 2,
            log_basis: 8,
        },
        outer_opening_ring_dims,
    };
    let profile = SisModulusProfileId::Q128Offset6A23801F;
    let narrow = SisTableDigest::RING32_OUTER_OPENING;
    assert!(placement(&[32, 64, 128, 256])
        .validate(profile, narrow)
        .is_ok());
    assert!(placement(&[64, 128, 256])
        .validate(profile, SisTableDigest::CURRENT)
        .is_ok());
    assert!(placement(&[32, 64])
        .validate(profile, SisTableDigest::CURRENT)
        .is_err());
    for rings in [&[][..], &[64, 32], &[64, 64], &[16, 64]] {
        assert!(
            placement(rings).validate(profile, narrow).is_err(),
            "{rings:?} is accepted"
        );
    }
}
