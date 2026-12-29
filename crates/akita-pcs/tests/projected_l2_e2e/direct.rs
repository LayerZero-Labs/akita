//! A dense schedule with a `Direct` level at fold 2 proves and verifies
//! through the fold that reads that level's witness.

use super::*;

dense_projected_config!(
    /// The dense fp128 preset with a `Direct` level at fold 2, whose response
    /// cells hold whole response coefficients.
    Fp128DenseDirect,
    "test_fp128_dense_direct_projected_l2",
    ProjectedL2Placement {
        fold_level: 2,
        response_digits: ProjectedResponseDigits::Direct,
        ..PLACEMENT
    },
    fp128::Dense::terminal_response_policy()
);

/// The golden line of the planned [`Fp128DenseDirect`] schedule.
const GOLDEN_DIRECT: &str = "fp128_dense_direct_projected final=16:1 commitments=e35f20c835b4dae33abd63ee14faa7657994115e78cb698da1635a57a4a96290 proof_len=70660 proof=0ebf098f7296d8e85c97d75eb6575c47c33e9acf0c7dd4e5ed1a30d68616ca14";

/// The fold after a `Direct` level reads response cells that hold whole
/// response coefficients, so the response model sizes its fold digits from
/// their full deviation, three of radix `2^5`: its fold attempts accept, and
/// the proof verifies.
#[test]
fn a_fold_reading_a_direct_projected_witness_proves_verifies_and_keeps_its_bytes() {
    common::run_on_large_stack(|| {
        let fixture = Fixture::<Fp128DenseDirect>::new(planned_catalog(
            ProjectedL2Suffix::Searched,
            LevelEdit::Nothing,
        ));
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
        let row = fixture.scheme.schedules().resolve_key(&key).unwrap();
        let successor = &row.schedule().recursive_folds[2].params;
        assert_eq!(
            (
                successor.open().digits.log_basis,
                successor.num_digits_fold()
            ),
            (5, 3)
        );
        let (commitment, proof) = fixture.prove_and_verify(
            |data| {
                fixture.scheme.batched_prove(
                    &fixture.setup,
                    data,
                    &fixture.backend,
                    SESSION,
                    BasisMode::Lagrange,
                )
            },
            |_| Vec::new(),
        );
        assert_golden(
            &golden_line(
                "fp128_dense_direct_projected",
                PolynomialGroupLayout::singleton(NV),
                &commitment,
                &proof,
            ),
            GOLDEN_DIRECT,
        );
    });
}
