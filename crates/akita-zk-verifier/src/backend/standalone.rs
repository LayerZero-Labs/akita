use super::*;
use akita_config::CommitmentConfig;
use akita_params::BasisMode;
use akita_transcript::{new_verifier_channel, ProtocolSiteId, VerifierChannel};
use akita_types::{GroupBatchStatement, MaskedOpeningClaims, Stage2OracleWeights};
use akita_verifier::AkitaVerifier;
use jolt_zk::masking::{AffineRow, PadIndex, ResidualRows};

/// Verify a standalone Akita ZK polynomial opening.
///
/// Replay the masked prefix, check that it consumed every pad, and verify
/// the residual proof and two-group opening on the same transcript. Reject
/// any unread prefix bytes before returning success.
///
/// The caller supplies a decoded proof. Before decoding untrusted input,
/// bound the encoded size and collection lengths using the trusted setup
/// and statement. The schedule manifest limit does not apply to proofs.
#[allow(clippy::too_many_arguments)]
pub fn verify_standalone_zk_opening<
    Cfg,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    domain: &[u8],
    verifier: &AkitaVerifier<Cfg>,
    statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
    num_polys: usize,
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    proof: &StandaloneZkOpeningProof<Cfg::Field, Pcs::Commitment, Pcs::OpeningProof, Cfg::ExtField>,
    basis: BasisMode,
) -> Result<(), ZkError>
where
    Cfg: CommitmentConfig,
    Cfg::Field: jolt_field::PseudoMersenne + spongefish::Encoding,
    Cfg::ExtField: akita_types::FpExtEncoding<Cfg::Field>
        + akita_serialization::AkitaSerialize
        + spongefish::Encoding
        + akita_zk_common::pad_commit::MatrixWeight<Cfg::Field>
        + 'static,
    Pcs: CompletionPcsVerifier<Cfg::Field, Cfg::ExtField>,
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
    VerifierBackend::verify_residual_inner(
        akita_zk_setup,
        &relation,
        pad_layout,
        &proof.pad_commitment.payload,
        Some(&residual_cm),
        &proof.akita_zk_proof,
        &mut v_tr,
    )?;

    v_tr.check_eof().map_err(|_| ZkError::TranscriptRejected)
}

type ResidualStatement<F, E> = (ResidualRelation<E>, ResidualCommitment<F, E>);

/// Replay the masked clear prefix and lower its rows into the exact tail statement.
#[allow(clippy::too_many_arguments)]
pub fn replay_standalone_prefix<
    Cfg,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    verifier: &AkitaVerifier<Cfg>,
    statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
    num_polys: usize,
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    prefix: &StandaloneZkPrefix<'_, Cfg::Field, Cfg::ExtField>,
    basis: BasisMode,
    transcript: &mut VerifierChannel<'_>,
) -> Result<ResidualStatement<Cfg::Field, Cfg::ExtField>, ZkError>
where
    Cfg: CommitmentConfig,
    Cfg::Field: jolt_field::PseudoMersenne + spongefish::Encoding,
    Cfg::ExtField: akita_types::FpExtEncoding<Cfg::Field>
        + akita_serialization::AkitaSerialize
        + spongefish::Encoding
        + akita_zk_common::pad_commit::MatrixWeight<Cfg::Field>
        + 'static,
{
    lower_proved_standalone_prefix(
        verifier,
        statement,
        num_polys,
        pad_layout,
        akita_zk_setup,
        prefix,
        basis,
        transcript,
        &[],
    )
}

/// Lower the local prover's prefix using its folded Stage 2 oracle weights.
#[allow(clippy::too_many_arguments)]
pub fn lower_proved_standalone_prefix<
    Cfg,
    Pcs,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    verifier: &AkitaVerifier<Cfg>,
    statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
    num_polys: usize,
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    prefix: &StandaloneZkPrefix<'_, Cfg::Field, Cfg::ExtField>,
    basis: BasisMode,
    transcript: &mut VerifierChannel<'_>,
    proved_stage2: &[Stage2OracleWeights<Cfg::ExtField>],
) -> Result<ResidualStatement<Cfg::Field, Cfg::ExtField>, ZkError>
where
    Cfg: CommitmentConfig,
    Cfg::Field: jolt_field::PseudoMersenne + spongefish::Encoding,
    Cfg::ExtField: akita_types::FpExtEncoding<Cfg::Field>
        + akita_serialization::AkitaSerialize
        + spongefish::Encoding
        + akita_zk_common::pad_commit::MatrixWeight<Cfg::Field>
        + 'static,
{
    let residual_setup = akita_zk_setup
        .residual_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "standalone ZK opening requires an Akita residual commitment setup",
        })?;
    if residual_setup.expanded().descriptor().setup_seed
        != verifier.setup().expanded().descriptor().setup_seed
    {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail and masked prefix use different public setup seeds",
        });
    }
    let compressor = residual_setup.u_res_compression();
    if prefix.masked_evals.len() != num_polys {
        return Err(ZkError::InvalidLayout {
            reason: "masked evaluation count differs from num_polys",
        });
    }

    // The pad view takes ownership. Bound the copy before cloning the payload.
    if prefix.pad_commitment.payload.len() != D2 {
        return Err(ZkError::InvalidLayout {
            reason: "compressed pad commitment payload length mismatch",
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
    let masked_openings: MaskedOpeningClaims<Cfg::ExtField> = prefix
        .masked_evals
        .iter()
        .enumerate()
        .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
        .collect();
    akita_transcript::public_extensions::<Cfg::Field, Cfg::ExtField, _>(
        transcript,
        ProtocolSiteId::default(),
        prefix.masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let prefix_timer = telemetry::VerifyTimer::start(|t| &mut t.masked_prefix);
    let verified_prefix = verifier
        .lower_proved_masked_prefix(
            transcript,
            &mut pads_view,
            statement,
            masked_openings,
            compressor,
            basis,
            proved_stage2,
        )
        .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    drop(prefix_timer);
    if verified_prefix.residual_claim().cut_level() != residual_setup.geometry().cut_level {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail cut differs from the masked prefix cut",
        });
    }

    let aux_slots = pads_view.take(prefix.masked_auxiliary.len())?;
    akita_transcript::public_extensions::<Cfg::Field, Cfg::ExtField, _>(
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
