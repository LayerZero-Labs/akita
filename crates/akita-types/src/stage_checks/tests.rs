//! The stage-1 leaf and stage-2 oracle checks in the clear domain: honest
//! values pass, a shifted claim or input fails.

use super::{check_range_leaf, check_stage2_oracle, RangeLeaf, Stage2OracleWeights};
use akita_error::AkitaError;
use akita_params::DigitRangePlan;
use jolt_field::{One, Prime128Offset6A23801F, Ring};
use jolt_transcript::{ClaimMismatch, ClearDomain};

type F = Prime128Offset6A23801F;

#[test]
fn range_leaf_check_accepts_honest_values_and_rejects_shifted_ones() {
    for basis in [4, 8, 16, 32, 64] {
        let plan = DigitRangePlan::new(basis).unwrap();
        let leaf_coeffs = plan.leaf_coeffs::<F>();
        let batching_weights = (1..=leaf_coeffs.len() as u64)
            .map(|index| F::from_u64(0x9e37_79b9 * index))
            .collect::<Vec<_>>();
        let coefficients = plan
            .batch_leaf_polynomials(&batching_weights, &leaf_coeffs)
            .unwrap();
        let leaf = RangeLeaf::new(plan, &coefficients).unwrap();
        let range_image = F::from_u64(0x1234_5678_9abc_def1);
        let claim = plan.evaluate_leaf_polynomial(&coefficients, range_image);

        assert_eq!(
            check_range_leaf(&mut ClearDomain, &leaf, range_image, claim),
            Ok(()),
            "basis {basis}"
        );
        assert_eq!(
            check_range_leaf(&mut ClearDomain, &leaf, range_image, claim + F::one()),
            Err(ClaimMismatch),
            "basis {basis}"
        );
        assert_eq!(
            check_range_leaf(&mut ClearDomain, &leaf, range_image + F::one(), claim),
            Err(ClaimMismatch),
            "basis {basis}"
        );
    }
}

#[test]
fn range_leaf_rejects_coefficients_above_the_plan_degree() {
    let plan = DigitRangePlan::new(4).unwrap();
    let coefficients = vec![F::one(); plan.leaf_degree() + 2];
    assert!(matches!(
        RangeLeaf::new(plan, &coefficients),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn stage2_oracle_check_accepts_honest_values_and_rejects_a_shifted_claim() {
    let weights = Stage2OracleWeights {
        binary: F::from_u64(0x0bad_cafe_f00d),
        linear: F::from_u64(0x00de_ad00_beef),
    };
    let witness_eval = F::from_u64(0x7777_1111_3333);
    // The oracle term by term: B·w(w+1) collects the virtual and binary
    // terms, R·w the linear ones.
    let claim =
        weights.binary * witness_eval * (witness_eval + F::one()) + weights.linear * witness_eval;
    assert_eq!(
        check_stage2_oracle(&mut ClearDomain, &weights, witness_eval, claim),
        Ok(())
    );
    assert_eq!(
        check_stage2_oracle(&mut ClearDomain, &weights, witness_eval, claim + F::one()),
        Err(ClaimMismatch)
    );
}

fn masked_test_pads(count: usize) -> Vec<F> {
    (0..count)
        .map(|index| F::from_u64(0x9e37_79b9_7f4a_7c15 ^ (index as u64 * 0x1000_0001)))
        .collect()
}

fn masked_row(value: F, pads: &[F], pad: usize) -> jolt_zk::masking::AffineRow<F> {
    jolt_zk::masking::AffineRow::masked(value + pads[pad], jolt_zk::masking::PadIndex(pad))
}

/// Runs the stage-1 leaf check over decoded `(range_image, claim)` in the
/// prover's value domain, then over the masked messages in the rows domain
/// with the auxiliary values the prover computed. Returns whether the
/// prover's own check passed and whether every row holds.
fn leaf_rows(leaf: &RangeLeaf<F>, range_image: F, claim: F) -> (bool, bool) {
    use jolt_zk::masking::{PadLayout, ResidualRelation, RowsDomain, ValuesDomain};

    let mut values = ValuesDomain::default();
    let prover_check = check_range_leaf(&mut values, leaf, range_image, claim).is_ok();
    let layout = PadLayout::new(2, values.auxiliary.len()).unwrap();
    let pads = masked_test_pads(layout.num_pads);
    let masked_auxiliary = values
        .auxiliary
        .iter()
        .zip(&pads[2..])
        .map(|(value, pad)| *value + *pad)
        .collect::<Vec<_>>();
    let mut relation = ResidualRelation::new(layout, 0);
    let mut rows = RowsDomain::new(
        &mut relation,
        &masked_auxiliary,
        akita_transcript::PadSlots {
            start: 2,
            len: masked_auxiliary.len(),
        },
    )
    .unwrap();
    check_range_leaf(
        &mut rows,
        leaf,
        masked_row(range_image, &pads, 0),
        masked_row(claim, &pads, 1),
    )
    .unwrap();
    rows.finish().unwrap();
    assert_eq!((relation.affine.len(), relation.products.len()), (0, 2));
    (
        prover_check,
        relation.first_violation(&pads, &[]).unwrap().is_none(),
    )
}

#[test]
fn range_leaf_rows_hold_on_honest_values_and_break_on_a_shifted_claim() {
    use jolt_zk::masking::{OperandShapeDomain, PadIndex};

    let plan = DigitRangePlan::new(8).unwrap();
    let coefficients = plan
        .batch_leaf_polynomials(&[F::one()], &plan.leaf_coeffs::<F>())
        .unwrap();
    let leaf = RangeLeaf::new(plan, &coefficients).unwrap();
    let range_image = F::from_u64(0x1234_5678_9abc_def1);
    let claim = plan.evaluate_leaf_polynomial(&coefficients, range_image);

    assert_eq!(leaf_rows(&leaf, range_image, claim), (true, true));
    assert_eq!(
        leaf_rows(&leaf, range_image, claim + F::one()),
        (false, false)
    );
    assert_eq!(
        leaf_rows(&leaf, range_image + F::one(), claim),
        (false, false)
    );

    let mut shape = OperandShapeDomain::new(2);
    check_range_leaf(&mut shape, &leaf, Some(PadIndex(0)), Some(PadIndex(1))).unwrap();
    let layout = shape.layout().unwrap();
    assert_eq!(layout.auxiliary, 2..3);
    assert_eq!(layout.operand_pads, [PadIndex(0), PadIndex(2)]);
}

fn oracle_rows(weights: &Stage2OracleWeights<F>, witness_eval: F, claim: F) -> bool {
    use jolt_zk::masking::{PadLayout, ResidualRelation, RowsDomain};

    let layout = PadLayout::new(2, 0).unwrap();
    let pads = masked_test_pads(layout.num_pads);
    let mut relation = ResidualRelation::new(layout, 0);
    let mut rows = RowsDomain::new(
        &mut relation,
        &[],
        akita_transcript::PadSlots { start: 2, len: 0 },
    )
    .unwrap();
    check_stage2_oracle(
        &mut rows,
        weights,
        masked_row(witness_eval, &pads, 0),
        masked_row(claim, &pads, 1),
    )
    .unwrap();
    rows.finish().unwrap();
    assert_eq!((relation.affine.len(), relation.products.len()), (0, 1));
    relation.first_violation(&pads, &[]).unwrap().is_none()
}

#[test]
fn stage2_oracle_rows_hold_on_honest_values_and_break_on_a_shifted_claim() {
    use jolt_zk::masking::{OperandShapeDomain, PadIndex};

    let weights = Stage2OracleWeights {
        binary: F::from_u64(0x0bad_cafe_f00d),
        linear: F::from_u64(0x00de_ad00_beef),
    };
    let witness_eval = F::from_u64(0x7777_1111_3333);
    let claim =
        weights.binary * witness_eval * (witness_eval + F::one()) + weights.linear * witness_eval;
    assert!(oracle_rows(&weights, witness_eval, claim));
    assert!(!oracle_rows(&weights, witness_eval, claim + F::one()));

    let mut shape = OperandShapeDomain::new(2);
    check_stage2_oracle(&mut shape, &weights, Some(PadIndex(0)), Some(PadIndex(1))).unwrap();
    let layout = shape.layout().unwrap();
    assert!(layout.auxiliary.is_empty());
    assert_eq!(layout.operand_pads, [PadIndex(0)]);
}
