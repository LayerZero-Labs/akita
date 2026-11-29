//! Native mixed degree18 relation and mandatory admitted typed-prefix endpoint.
use super::selected::{rounds, scalar};
use super::*;
use akita_params::transcript_grinding::selected::SelectedBackendSite;
use akita_params::{GrindingSite, SumcheckProtocol};
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{
    BinaryProjectionRows, BinaryResidualBounds, SelectedCarrierTerminalClaim, SelectedRootLayout,
};
use akita_types::binary_source::{
    SelectedBackendWire, SelectedSetupMaterial, SelectedSumcheckPhase,
};
use jolt_field::Prime128Offset275 as P;

pub(super) struct RootEndpoints {
    pub(super) points: [Vec<P>; 2],
    pub(super) evaluations: [P; 2],
    pub(super) witness: RingVec<P>,
}
pub(super) fn verify<C: BorrowedPcsChannel>(
    material: &SelectedSetupMaterial,
    terminal: &SelectedCarrierTerminalClaim,
    wire: &mut SelectedBackendWire<'_, C>,
) -> Result<RootEndpoints, AkitaError> {
    let layout = SelectedRootLayout::new(material.clone())?;
    let mut d = [P::from_u64(0); 128];
    wire.fields(&mut d)?;
    let challenges = wire.binary_fold()?;
    let mut witness = vec![P::from_u64(0); 192];
    wire.fields(&mut witness)?;
    let projections = BinaryProjectionRows::selected_q28(&wire.projection_rows()?)?;
    BinaryResidualBounds::selected_q28()?;
    let mut y = [0i128; 7];
    wire.projection_values(&mut y)?;
    let alpha = scalar(wire, GrindingSite::RingSwitchAlpha { level: 0 })?;
    let tau0 = wire.field_challenge(
        SelectedBackendSite::Ordinary(GrindingSite::Tau0Point { level: 0 }),
        25,
    )?;
    let batches: [P; 13] = wire
        .field_challenge(
            SelectedBackendSite::Ordinary(GrindingSite::Tau1Point { level: 0 }),
            13,
        )?
        .try_into()
        .map_err(|_| AkitaError::InvalidProof)?;
    let gamma = scalar(wire, GrindingSite::Stage2Batch { level: 0 })?;
    let root_bytes = wire.channel()?.root_commitment();
    let mut commitment = [P::from_u64(0); 128];
    for (value, bytes) in commitment.iter_mut().zip(root_bytes.chunks_exact(16)) {
        *value = P::from_u128(u128::from_le_bytes(
            bytes.try_into().map_err(|_| AkitaError::InvalidProof)?,
        ));
    }
    let relation = layout.relation(
        terminal,
        &challenges,
        alpha,
        &batches,
        &projections,
        &y,
        &commitment,
        &d,
        None,
    )?;
    let replay = rounds(
        wire,
        SelectedSumcheckPhase::NativeRoot,
        relation.claim(),
        akita_sumcheck::SumcheckShape::new(25, 18)?,
    )?;
    let mut evaluation = [P::from_u64(0)];
    wire.fields(&mut evaluation)?;
    let mut setup_claim = [P::from_u64(0)];
    wire.fields(&mut setup_claim)?;
    let product = layout.a_product(
        &projections.batch(
            &batches[..7]
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?,
        )?,
        &replay.challenges,
    )?;
    let typed = layout.typed_prefix()?;
    let prefix = rounds(
        wire,
        SelectedSumcheckPhase::Ordinary {
            protocol: SumcheckProtocol::Stage3,
            level: 0,
            stage: 0,
        },
        setup_claim[0],
        akita_sumcheck::SumcheckShape::new(26, 2)?,
    )?;
    let mut prefix_evaluation = [P::from_u64(0)];
    wire.fields(&mut prefix_evaluation)?;
    let weight = product.evaluate(&prefix.challenges)?
        + typed.digit_weight(
            &prefix.challenges,
            &replay.challenges,
            alpha,
            [&batches[9..11], &batches[11..13]],
        )?;
    let prefix = crate::stages::stage3::complete_setup_product(
        setup_claim[0],
        prefix,
        prefix_evaluation[0],
        weight,
    )?;
    let expected = akita_types::native_root_relation::selected_root_integrand(
        evaluation[0],
        relation.evaluate(&replay.challenges)? + setup_claim[0],
        P::from_u64(0),
        akita_algebra::eq_poly::EqPolynomial::mle(&tau0, &replay.challenges)?,
        *replay.challenges.last().ok_or(AkitaError::InvalidProof)?,
        gamma,
    );
    if replay.output_claim != expected {
        return Err(AkitaError::InvalidProof);
    }
    // Never drop the prefix obligation, even if its terminal weight was0.
    Ok(RootEndpoints {
        points: [prefix.challenges, replay.challenges],
        evaluations: [prefix.setup_prefix_eval, evaluation[0]],
        witness: RingVec::from_coeffs(witness),
    })
}
