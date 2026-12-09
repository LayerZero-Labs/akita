use super::*;
use akita_config::CommitmentConfig;
use akita_params::BasisMode;
use akita_transcript::{new_verifier_channel, ProtocolSiteId, VerifierChannel};
use akita_types::{GroupBatchStatement, MaskedOpeningClaims};
use akita_verifier::AkitaVerifier;
use jolt_zk::masking::{AffineRow, PadIndex, ResidualRows};

/// Verify a standalone Akita ZK polynomial opening end-to-end:
///
/// Replays `receive_pad_commitment` -> masked claims -> `verify_masked_prefix`
/// -> masked auxiliary -> `check_eof` on the prefix NARG -> lowers the exact
/// [`ResidualRelation`] -> verifies the Whiteout Σ-protocol + two-group clear
/// completion on the same live [`akita_transcript::VerifierChannel`].
#[allow(clippy::too_many_arguments)]
pub fn verify_standalone_zk_opening<Cfg, Pcs>(
    domain: &[u8],
    verifier: &AkitaVerifier<Cfg>,
    statement: GroupBatchStatement<'_, AkitaZkField, AkitaZkField>,
    num_polys: usize,
    pad_layout: &PadLayout,
    akita_zk_setup: &AkitaZkSetup<AkitaZkField, Pcs>,
    proof: &StandaloneZkOpeningProof<AkitaZkField, Pcs::Commitment, Pcs::OpeningProof>,
    basis: BasisMode,
) -> Result<(), ZkError>
where
    Cfg: CommitmentConfig<Field = AkitaZkField, ExtField = AkitaZkField>,
    Pcs: CompletionPcsVerifier<AkitaZkField>,
{
    let mut v_tr = new_verifier_channel(domain, &proof.masked_prefix_narg);
    let (relation, residual_cm) = replay_standalone_prefix(
        verifier,
        statement,
        num_polys,
        pad_layout,
        akita_zk_setup,
        &proof.prefix(),
        basis,
        &mut v_tr,
    )?;
    AkitaZkVerifierBackend::<Pcs>::verify_residual_inner(
        akita_zk_setup,
        &relation,
        pad_layout,
        &proof.pad_commitment,
        &residual_cm,
        &proof.akita_zk_proof,
        &mut v_tr,
    )?;

    v_tr.check_eof().map_err(|_| ZkError::TranscriptRejected)
}

/// Replay the masked clear prefix and lower its rows into the exact tail statement.
#[allow(clippy::too_many_arguments)]
pub fn replay_standalone_prefix<Cfg, Pcs>(
    verifier: &AkitaVerifier<Cfg>,
    statement: GroupBatchStatement<'_, AkitaZkField, AkitaZkField>,
    num_polys: usize,
    pad_layout: &PadLayout,
    akita_zk_setup: &AkitaZkSetup<AkitaZkField, Pcs>,
    prefix: &StandaloneZkPrefix<'_, AkitaZkField>,
    basis: BasisMode,
    transcript: &mut VerifierChannel<'_>,
) -> Result<
    (
        ResidualRelation<AkitaZkField>,
        AkitaZkResidualCommitment<AkitaZkField>,
    ),
    ZkError,
>
where
    Cfg: CommitmentConfig<Field = AkitaZkField, ExtField = AkitaZkField>,
{
    let anchor_setup = akita_zk_setup
        .anchor_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "standalone ZK opening requires an Akita residual anchor setup",
        })?;
    if anchor_setup.expanded().descriptor().setup_seed
        != verifier.setup().expanded().descriptor().setup_seed
    {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail and masked prefix use different public setup seeds",
        });
    }
    let compressor = anchor_setup.u_a_compression();
    if prefix.masked_evals.len() != num_polys {
        return Err(ZkError::InvalidLayout {
            reason: "masked evaluation count differs from num_polys",
        });
    }

    let pad_timer = telemetry::VerifyTimer::start(|t| &mut t.pad_check);
    let mut pads_view = receive_pad_commitment(
        akita_zk_setup.pad_setup(),
        pad_layout,
        prefix.pad_commitment.clone(),
        transcript,
    )?;
    drop(pad_timer);
    let claim_slots = pads_view.take(num_polys)?;
    let masked_openings: MaskedOpeningClaims<AkitaZkField> = prefix
        .masked_evals
        .iter()
        .enumerate()
        .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
        .collect();
    akita_transcript::public_extensions::<AkitaZkField, AkitaZkField, _>(
        transcript,
        ProtocolSiteId::default(),
        prefix.masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let prefix_timer = telemetry::VerifyTimer::start(|t| &mut t.masked_prefix);
    let verified_prefix = verifier
        .verify_masked_prefix(
            transcript,
            &mut pads_view,
            statement,
            masked_openings,
            compressor,
            basis,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    drop(prefix_timer);

    let aux_slots = pads_view.take(prefix.masked_auxiliary.len())?;
    akita_transcript::public_extensions::<AkitaZkField, AkitaZkField, _>(
        transcript,
        ProtocolSiteId::default(),
        prefix.masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    pads_view.finish()?;

    let mut relation = ResidualRelation::new(pad_layout.clone(), 1);
    verified_prefix
        .rows(prefix.masked_auxiliary, aux_slots)
        .append_rows(&mut relation)?;
    let residual_cm = residual_commitment_from_claim(verified_prefix.residual_claim());

    Ok((relation, residual_cm))
}
