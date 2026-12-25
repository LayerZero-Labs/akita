//! One grinding plan for a native coefficient root and its ordinary suffix.

use akita_error::AkitaError;
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::{
    multilinear_point_loss_factor, polynomial_identity_loss_factor, powers_batch_loss_factor,
    DigitRangePlan, GrindingPlan, GrindingRun, GrindingSite, SumcheckProtocol,
};

mod multigroup;
pub use multigroup::{BinaryColumnGroupPlan, BinaryColumnPlan};

/// Replace the ordinary root queries while preserving every ordinary suffix query.
///
/// This is an experimental execution plan, not catalog or security admission.
/// It is selected explicitly by a native root, never by feature enablement.
/// The resulting single cursor covers response rejection, both root sumchecks,
/// the root Stage 3, and all subsequent folds. Every proof-of-work run is
/// priced against the root profile's exact challenge order, which the ordinary
/// suffix plan must share.
///
/// The ring-switch challenge is priced for `maximum_native_degree`, which must
/// be at least [`MIXED_ROOT_MAX_NATIVE_DEGREE`](super::MIXED_ROOT_MAX_NATIVE_DEGREE):
/// a caller's root may evaluate a residual of the `X^648` trinomial there.
///
/// The prover, the verifier and the `binary_full_size` example plan a root
/// through `OpeningClaims::root_grinding_plan`, which does not call this
/// function; in this repository only the tests of this module call it.
pub fn binary_root_grinding_plan(
    ordinary: &GrindingPlan,
    field: BinaryFieldProfile,
    fold_coordinates: &[usize],
    domain_len: usize,
    maximum_native_degree: usize,
) -> Result<GrindingPlan, AkitaError> {
    if maximum_native_degree < super::MIXED_ROOT_MAX_NATIVE_DEGREE {
        return Err(AkitaError::InvalidSetup(
            "invalid native root grinding geometry".into(),
        ));
    }
    root_grinding_plan_for_degree(
        ordinary,
        field,
        fold_coordinates,
        domain_len,
        maximum_native_degree,
    )
}

/// [`binary_root_grinding_plan`] with the ring-switch challenge priced for
/// rows of degree at most `ring_switch_degree` in it.
///
/// A degree below the mixed root's is sound only for a root whose every row
/// has that degree, so the opening claims choose it from the root they open
/// and no public entry accepts one.
pub(crate) fn root_grinding_plan_for_degree(
    ordinary: &GrindingPlan,
    field: BinaryFieldProfile,
    fold_coordinates: &[usize],
    domain_len: usize,
    ring_switch_degree: usize,
) -> Result<GrindingPlan, AkitaError> {
    if ordinary.root_row_batching() != akita_params::RootRowBatching::Independent {
        return Err(AkitaError::InvalidSetup(
            "binary roots have no ordinary root evaluation batch".into(),
        ));
    }
    if fold_coordinates.is_empty() || fold_coordinates.contains(&0) || !domain_len.is_power_of_two()
    {
        return Err(AkitaError::InvalidSetup(
            "invalid native root grinding geometry".into(),
        ));
    }
    let order = field.challenge_order()?;
    if ordinary.challenge_order() != order {
        return Err(AkitaError::InvalidSetup(
            "ordinary suffix grinding plan uses another challenge order".into(),
        ));
    }
    let rounds = domain_len.trailing_zeros() as usize;
    let challenges = fold_coordinates
        .iter()
        .try_fold(0u64, |sum, &count| {
            sum.checked_add(u64::try_from(count).ok()?)
        })
        .ok_or(AkitaError::InvalidProof)?;
    let mut runs = vec![
        GrindingRun::fold_response(0),
        GrindingRun::fold_challenge_work(
            0,
            challenges,
            super::root_transcript::binary_root_family()?.set_bits(),
        )?,
    ];
    for (group, &count) in fold_coordinates.iter().enumerate() {
        runs.push(GrindingRun::fold_challenge_group(
            0,
            u32::try_from(group).map_err(|_| AkitaError::InvalidProof)?,
            u64::try_from(count).map_err(|_| AkitaError::InvalidProof)?,
        )?);
    }
    for (site, loss) in [
        (
            GrindingSite::RingSwitchAlpha { level: 0 },
            polynomial_identity_loss_factor(ring_switch_degree)?,
        ),
        (
            GrindingSite::Tau0Point { level: 0 },
            multilinear_point_loss_factor(rounds)?,
        ),
        // Independent row coefficients: projections, parity/value, B/D,
        // ordinary rows, negative bits and prime planes. No padding row is
        // batched. Loss 1 rests on the checkpoint's candidate-comparison
        // premise (specs/binary-checkpoint.md, section 8): two differing
        // candidates under one checkpoint input yield a collision, so the
        // residual vector is fixed before these draws. A coordinate-wise tree
        // extractor would price the vector at its length instead; see
        // specs/binary-zero-padding.md, section 3.5.
        (GrindingSite::Tau1Point { level: 0 }, 1),
    ] {
        runs.push(GrindingRun::proof_of_work(site, loss, order)?);
    }
    for (stage, shape) in DigitRangePlan::new(1 << super::BINARY_ROOT_LOG_DIGIT_BOUND)?
        .stage_shapes(rounds)
        .into_iter()
        .enumerate()
    {
        let stage = u32::try_from(stage).map_err(|_| AkitaError::InvalidProof)?;
        let degree = shape
            .sumcheck_proof
            .1
            .checked_add(1)
            .ok_or(AkitaError::InvalidProof)?;
        for round in 0..shape.sumcheck_proof.0 {
            runs.push(GrindingRun::proof_of_work(
                GrindingSite::SumcheckRound {
                    protocol: SumcheckProtocol::Stage1,
                    level: 0,
                    stage,
                    round: u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?,
                },
                polynomial_identity_loss_factor(degree)?,
                order,
            )?);
        }
        if shape.child_claims > 0 {
            runs.push(GrindingRun::proof_of_work(
                GrindingSite::Stage1InterstageBatch { level: 0, stage },
                powers_batch_loss_factor(shape.child_claims)?,
                order,
            )?);
        }
    }
    runs.push(GrindingRun::proof_of_work(
        GrindingSite::Stage2Batch { level: 0 },
        1,
        order,
    )?);
    for round in 0..rounds {
        runs.push(GrindingRun::proof_of_work(
            GrindingSite::SumcheckRound {
                protocol: SumcheckProtocol::Stage2,
                level: 0,
                stage: 0,
                round: u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?,
            },
            polynomial_identity_loss_factor(3)?,
            order,
        )?);
    }
    runs.extend(ordinary.runs().iter().copied().filter(|run| {
        run.site().level() != 0
            || matches!(
                run.site(),
                GrindingSite::SumcheckRound {
                    protocol: SumcheckProtocol::Stage3,
                    ..
                }
            )
    }));
    GrindingPlan::new(runs, order)
}

#[cfg(test)]
mod tests;
