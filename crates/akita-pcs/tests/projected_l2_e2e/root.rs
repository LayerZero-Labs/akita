//! A commitment to the planned dense schedule whose root is the projected-L2
//! level, its profile naming another Euclidean key than its trusted row's, is
//! refused.

use super::*;
use akita_params::sis::SisKey;
use akita_params::{OuterCommitMatrixParams, SisL2TableKey};

/// The dense fp128 preset with a projected-L2 root on the digit-norm route,
/// four response digits of radix `2^6`.
#[derive(Clone, Copy, Debug, Default)]
struct Root;

impl FamilySpec for Root {
    type Base = fp128::Dense;
    const FAMILY: &'static str = "test_fp128_dense_projected_l2_root";

    fn projected_l2_placement() -> Option<ProjectedL2Placement> {
        Some(ProjectedL2Placement {
            levels: ProjectedL2Levels::At {
                fold_level: 0,
                response_digits: ProjectedResponseDigits::DigitNorm {
                    fold_digits: 4,
                    log_basis: 6,
                },
            },
            outer_opening_ring_dims: &[64, 128],
            opening_basis_range: <fp128::Dense as CommitmentConfig>::opening_basis_range(),
        })
    }
}

/// A projected root's commitment whose B matrix names another Euclidean
/// collision bucket than the trusted row's, at the same rank, is refused
/// against the row before a proof byte is read.
#[test]
fn a_projected_root_commitment_on_another_euclidean_key_is_refused() {
    common::run_on_large_stack(|| {
        let catalog =
            required_level_catalog::<TestFamily<Root>>(PolynomialGroupLayout::singleton(NV));
        let fixture = Fixture::new(catalog, NV);
        let (commitment, point, opening, prover_data) = fixture.commit();
        let mut profile = *commitment.profile();
        let SisKey::L2(key) = profile.outer.matrix.security_key() else {
            panic!("a projected root's B is priced on the Euclidean table");
        };
        let (width, rank) = (
            profile.outer.matrix.input_width(),
            profile.outer.matrix.output_rank(),
        );
        profile.outer.matrix = (1..=84)
            .map(|exponent| SisL2TableKey {
                collision_l2_sq: 1u128 << exponent,
                ..key
            })
            .filter(|other| *other != key)
            .filter_map(|other| {
                OuterCommitMatrixParams::try_new_l2_with_min_rank(other, width).ok()
            })
            .find(|matrix| matrix.output_rank() == rank)
            .expect("another collision bucket at B's rank");
        let tampered = CommittedGroup::new(profile, commitment.commitment().clone()).unwrap();
        let error = fixture
            .verify(
                &[],
                prover_data.selection(),
                (&tampered, &point, opening),
                SetupPolicy::Check(None),
            )
            .unwrap_err();
        assert!(
            matches!(&error, AkitaError::InvalidInput(message)
                if message.contains("do not match the selected schedule row")),
            "{error:?}"
        );
    });
}
