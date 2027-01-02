use std::panic::{catch_unwind, AssertUnwindSafe};

use akita_config::proof_optimized::fp32;
use akita_error::AkitaError;
use akita_params::{BasisMode, OpeningMethod, RingRelationMode};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};

use super::small_field_drivers::SingleGroupRoundtrip;

type Config = fp32::Dense;
fn verify(
    roundtrip: &SingleGroupRoundtrip<Config>,
    proof: &[u8],
    label: &[u8],
) -> Result<(), AkitaError> {
    let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
        roundtrip.point.clone(),
        vec![roundtrip.expected],
        &roundtrip.commitment,
    )?])?;
    roundtrip
        .scheme
        .verifier(roundtrip.verifier_setup.clone())
        .and_then(|verifier| {
            verifier.batched_verify(
                proof,
                label,
                GroupBatchStatement::new(roundtrip.selection, claims)?,
                BasisMode::Lagrange,
                akita_verifier::SetupPolicy::Check(None),
            )
        })
}

pub(super) fn assert_fp32_dense(
    catalog_proof: &SingleGroupRoundtrip<Config>,
    poly: &akita_cpu_backend::DensePoly<fp32::Field>,
    label: &[u8],
    what: &str,
) {
    // The catalog can choose packing at every fold. Exercise the same
    // witness with a reduced trace at the former catalog dimension as well.
    let nv = catalog_proof.point.len();
    let catalog = crate::common::forced_catalog::<Config>(
        nv,
        akita_planner::TestRelationModeFilter::ForceFold {
            level: 3,
            route: akita_challenges::PackingChallengeRoute::L2,
            opening_method: OpeningMethod::EvaluationTrace,
            ring_relation_mode: RingRelationMode::ReducedEvaluation,
            d_a: 128,
        },
    );
    let trace = super::small_field_drivers::single_group_roundtrip(
        akita_pcs::AkitaCommitmentScheme::new(catalog),
        nv,
        poly,
        catalog_proof.point.clone(),
        catalog_proof.expected,
        label,
        what,
    );
    let row = trace
        .scheme
        .schedules()
        .resolve_selection(trace.selection)
        .expect("the selected fp32 dense schedule must resolve");
    let (_, _) = row
        .schedule()
        .recursive_folds
        .iter()
        .enumerate()
        .find(|(_, step)| {
            step.params.ring_relation_mode == RingRelationMode::ReducedEvaluation
                && step.params.opening_method() == OpeningMethod::EvaluationTrace
        })
        .expect("fp32 dense nv=20 must contain a reduced EvaluationTrace fold");
    for roundtrip in [catalog_proof, &trace] {
        // At a singleton root the batch coefficient is one. The first wire
        // atoms are the six collapse elements, then the collapse work nonce.
        let message_bytes = 6 * 16;
        let mut changed = roundtrip.proof.clone();
        changed[0] ^= 1;
        let mut bad_work = roundtrip.proof.clone();
        bad_work[message_bytes..message_bytes + 2].copy_from_slice(&[0x80, 0]);
        for (reason, proof) in [
            ("changed collapse element", changed.as_slice()),
            ("truncated collapse", &roundtrip.proof[..message_bytes - 1]),
            ("noncanonical collapse nonce", bad_work.as_slice()),
        ] {
            assert!(verify(roundtrip, proof, label).is_err(), "{what}: {reason}");
        }

        let truncated = &roundtrip.proof[..roundtrip.proof.len() - 1];
        let outcome = catch_unwind(AssertUnwindSafe(|| verify(roundtrip, truncated, label)));
        assert!(
            matches!(outcome, Ok(Err(_))),
            "{what}: truncating a reduced-fold stream must reject without panicking"
        );

        for offset in [roundtrip.proof.len() / 3, roundtrip.proof.len() * 2 / 3] {
            let mut tampered = roundtrip.proof.clone();
            tampered[offset] ^= 1;
            let outcome = catch_unwind(AssertUnwindSafe(|| verify(roundtrip, &tampered, label)));
            assert!(
                matches!(outcome, Ok(Err(_))),
                "{what}: tampered reduced-fold stream must reject without panicking"
            );
        }
    }
}
