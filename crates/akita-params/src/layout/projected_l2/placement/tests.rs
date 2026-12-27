use super::{ProjectedL2Levels, ProjectedL2Placement, ProjectedResponseDigits};
use crate::{SisModulusProfileId, SisTableDigest};
#[cfg(not(feature = "projected-l2"))]
use akita_error::AkitaError;

fn placement(outer_opening_ring_dims: &'static [usize]) -> ProjectedL2Placement {
    ProjectedL2Placement {
        levels: ProjectedL2Levels::At {
            fold_level: 2,
            response_digits: ProjectedResponseDigits::DigitNorm {
                fold_digits: 2,
                log_basis: 8,
            },
        },
        outer_opening_ring_dims,
        opening_basis_range: (3, 6),
    }
}

#[cfg(feature = "projected-l2")]
#[test]
fn a_placement_offers_only_ascending_rings_the_dispatch_and_table_admit() {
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

#[cfg(not(feature = "projected-l2"))]
#[test]
fn a_build_without_the_feature_refuses_a_valid_placement_as_unsupported() {
    let error = placement(&[64, 128, 256])
        .validate(
            SisModulusProfileId::Q128Offset6A23801F,
            SisTableDigest::CURRENT,
        )
        .unwrap_err();
    assert!(
        matches!(&error, AkitaError::UnsupportedSchedule(message) if message.contains("projected-l2 feature")),
        "{error:?}"
    );
}

#[test]
fn full_search_offers_the_direct_route_and_every_split_within_the_cell_and_carrier_widths() {
    let largest_radix_per_fold_digits = [(2, 16), (4, 10), (8, 4), (16, 2), (32, 1)];
    let expected: Vec<_> = std::iter::once(ProjectedResponseDigits::Direct)
        .chain(
            largest_radix_per_fold_digits
                .into_iter()
                .flat_map(|(fold_digits, largest)| {
                    (1..=largest).map(move |log_basis| ProjectedResponseDigits::DigitNorm {
                        fold_digits,
                        log_basis,
                    })
                }),
        )
        .collect();
    assert_eq!(
        ProjectedResponseDigits::full_search().collect::<Vec<_>>(),
        expected
    );
}
