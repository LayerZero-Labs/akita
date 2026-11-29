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
/// the root Stage 3, and all subsequent folds.
pub fn binary_root_grinding_plan(
    ordinary: &GrindingPlan,
    fold_coordinates: &[usize],
    domain_len: usize,
    maximum_native_degree: usize,
) -> Result<GrindingPlan, AkitaError> {
    if fold_coordinates.is_empty()
        || fold_coordinates.contains(&0)
        || !domain_len.is_power_of_two()
        || maximum_native_degree < 648
    {
        return Err(AkitaError::InvalidSetup(
            "invalid native root grinding geometry".into(),
        ));
    }
    // P128 stays selected until the quotient compiler, E64 adjoints and full
    // security ledger land. The paired profile owns the exact challenge order.
    let order = BinaryFieldProfile::P128.challenge_order()?;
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
            polynomial_identity_loss_factor(maximum_native_degree)?,
        ),
        (
            GrindingSite::Tau0Point { level: 0 },
            multilinear_point_loss_factor(rounds)?,
        ),
        // Independent row coefficients: projections, parity/value, B/D,
        // ordinary rows, negative bits and prime planes. No padding row is
        // batched. Loss 1 rests on the checkpoint's candidate-comparison
        // premise (specs/binary-source-checkpoint.md, section 8): two differing
        // candidates under one checkpoint input yield a collision, so the
        // residual vector is fixed before these draws. A coordinate-wise tree
        // extractor would price the vector at its length instead; see
        // specs/binary-source-zero-padding.md, section 3.5.
        (GrindingSite::Tau1Point { level: 0 }, 1),
    ] {
        runs.push(GrindingRun::proof_of_work(site, loss, order)?);
    }
    for (stage, shape) in DigitRangePlan::new(8)?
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

/// Frozen selected pricing uses fused root rounds and fixed64-bit work nonces.
/// This does not select a PCS implementation or alter the legacy native-root plan.
pub fn selected_binary_root_pricing(
    copy: u8,
) -> Result<akita_params::transcript_grinding::selected::SelectedPricingPlan, AkitaError> {
    akita_params::transcript_grinding::selected::SelectedPricingPlan::new(copy)
}

/// Ordered consumer of the selected backend pricing declarations.
/// This covers only backend role ordering, pricing and nonce bounds; the actual
/// proof transcript and gate verification remain the selected PCS caller's job.
pub struct SelectedPricingCursor {
    plan: akita_params::transcript_grinding::selected::SelectedPricingPlan,
    next: u16,
}
impl SelectedPricingCursor {
    pub fn new(copy: u8) -> Result<Self, AkitaError> {
        Ok(Self {
            plan: selected_binary_root_pricing(copy)?,
            next: 0,
        })
    }
    pub const fn next_physical_index(&self) -> u16 {
        self.next
    }
    /// Validate before advancing. Failed declarations leave the cursor unchanged.
    pub fn accept(
        &mut self,
        request: akita_params::transcript_grinding::selected::PricingRequest<'_>,
    ) -> Result<akita_params::transcript_grinding::selected::AdmittedPricing, AkitaError> {
        if request.physical_index != self.next {
            return Err(AkitaError::InvalidProof);
        }
        let admitted = self.plan.admit(request)?;
        self.next = self.next.checked_add(1).ok_or(AkitaError::InvalidProof)?;
        Ok(admitted)
    }
    /// Consuming this cursor does not accept a proof; it asserts complete pricing coverage.
    pub fn finish(self) -> Result<(), AkitaError> {
        if usize::from(self.next)
            != akita_params::transcript_grinding::selected::PHYSICAL_ROLE_COUNT
        {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
}
#[cfg(test)]
#[path = "selected_pricing_tests.rs"]
mod selected_pricing_tests;
