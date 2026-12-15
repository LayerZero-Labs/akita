use super::*;
use crate::{commit_pads, PreparedCompression};
use akita_config::CommitmentConfig;
use akita_params::BasisMode;
use akita_prover::{
    prove_masked_prefix, CommitmentHandleMetadata, FoldResponseError, ProverBackend,
    ResidualExportKernel, SelectedProverOpeningData, SetupPrefixProverRegistry,
};
use akita_serialization::AkitaSerialize;
use akita_transcript::{new_prover_channel, ProtocolSiteId};
use akita_types::{AkitaSetupDescriptor, AkitaSetupSeed, MaskedOpeningClaims};
use jolt_field::{
    AdditiveGroup, ExtField, Fold, MulBaseUnreduced, PseudoMersenne, Ring, Unreduced,
};
use jolt_zk::masking::{AffineRow, PadIndex};

/// Per-stage prover timings for [`prove_standalone_zk_opening`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StandaloneZkOpeningTimingsNs {
    /// Statistically hiding pad sampling, commitment, and 2-level compression.
    pub pad_commit_ns: u64,
    /// Masked Akita prefix (`0..=cut_level`).
    pub masked_prefix_ns: u64,
    /// Whiteout Σ-protocol + completion breakdown.
    pub akita_zk: AkitaZkProveTimingsNs,
}

/// Prove a standalone Akita ZK polynomial opening end-to-end:
///
/// 1. Commit one-time pads via [`commit_pads`].
/// 2. Mask the opening evaluation claims and absorb them into the transcript.
/// 3. Run [`prove_masked_prefix`] through cut level `k` using the residual setup's
///    certified 2-level binary compressor for `cm(u_res)`.
/// 4. Mask the auxiliary values, absorb them, finish the pad cursor, build the
///    lowered [`ResidualRelation`], and run [`prove_with_timings`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_standalone_zk_opening<
    Cfg,
    B,
    Pcs,
    R,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    domain: &[u8],
    expanded_descriptor: &AkitaSetupDescriptor,
    schedules: &akita_config::TrustedScheduleCatalog<Cfg>,
    verifier_seed: &AkitaSetupSeed,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, Cfg::ExtField, B::CommitmentHandle, Cfg::Field>,
    evaluations: &[Cfg::ExtField],
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    basis: BasisMode,
    rng: &mut R,
    lower_prefix: impl FnOnce(
        &StandaloneZkPrefix<'_, Cfg::Field, Cfg::ExtField>,
        &[akita_types::Stage2OracleWeights<Cfg::ExtField>],
    ) -> Result<
        (
            ResidualRelation<Cfg::ExtField>,
            ResidualCommitment<Cfg::Field, Cfg::ExtField>,
        ),
        ZkError,
    >,
) -> Result<
    (
        StandaloneZkOpeningProof<Cfg::Field, Pcs::Commitment, Pcs::OpeningProof, Cfg::ExtField>,
        StandaloneZkOpeningTimingsNs,
    ),
    ZkError,
>
where
    Cfg: CommitmentConfig,
    Cfg::Field: CanonicalEncoding
        + AkitaSerialize
        + Unreduced
        + PseudoMersenne
        + Ring
        + spongefish::Encoding
        + 'static,
    Cfg::ExtField: akita_types::FpExtEncoding<Cfg::Field>
        + ExtField<Cfg::Field>
        + Unreduced
        + Fold
        + MulBaseUnreduced<Cfg::Field>
        + AkitaSerialize
        + spongefish::Encoding
        + akita_zk_common::pad_commit::MatrixWeight<Cfg::Field>
        + 'static,
    <Cfg::Field as Unreduced>::Wide: From<Cfg::Field> + AdditiveGroup,
    B: ProverBackend<Cfg::Field, Cfg::ExtField>
        + ResidualExportKernel<Cfg::Field, Cfg::ExtField>
        + 'static,
    B::CommitmentHandle: CommitmentHandleMetadata,
    Pcs: CompletionPcsProver<Cfg::Field, Cfg::ExtField>,
    R: RngCore + CryptoRng,
{
    use std::time::Instant;

    let residual_setup = akita_zk_setup
        .residual_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "standalone ZK opening requires an Akita residual commitment setup",
        })?;
    if residual_setup.expanded().descriptor().setup_seed != expanded_descriptor.setup_seed
        || residual_setup.expanded().descriptor().setup_seed != *verifier_seed
    {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail and masked prefix use different public setup seeds",
        });
    }
    prepare_prover(akita_zk_setup);
    let compressor = PreparedCompression(residual_setup.u_res_compression());
    let mut timings = StandaloneZkOpeningTimingsNs::default();

    // 1. Commit pads on the shared transcript.
    let mut p_tr = new_prover_channel(domain);
    let t0 = Instant::now();
    let (mut pads, pad_commitment) =
        commit_pads(akita_zk_setup.pad_setup(), pad_layout, &mut p_tr, rng)?;
    timings.pad_commit_ns = t0.elapsed().as_nanos() as u64;

    // 2. Mask polynomial evaluations and bind on the same transcript.
    let (claim_slots, masked_evals) = pads.mask(evaluations)?;
    let masked_openings: MaskedOpeningClaims<Cfg::ExtField> = masked_evals
        .iter()
        .enumerate()
        .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
        .collect();
    akita_transcript::public_extensions::<Cfg::Field, Cfg::ExtField, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    // 3. Run masked Akita prefix through cut level k.
    let t1 = Instant::now();
    let (residual_opening, auxiliary) = prove_masked_prefix::<Cfg, _, _>(
        expanded_descriptor,
        schedules,
        backend,
        prefixes,
        opening,
        &masked_openings,
        &mut pads,
        &mut p_tr,
        &compressor,
        basis,
    )
    .map_err(|err| match err {
        FoldResponseError::FoldOverflow { level } => ZkError::FoldOverflow { level },
        FoldResponseError::Akita(e) => ZkError::Whiteout(Box::new(e)),
    })?;
    timings.masked_prefix_ns = t1.elapsed().as_nanos() as u64;

    // 4. Mask auxiliary values, absorb them, and snapshot prefix NARG bytes.
    let (_, masked_auxiliary) = pads.mask(&auxiliary)?;
    akita_transcript::public_extensions::<Cfg::Field, Cfg::ExtField, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_prefix_narg = p_tr.narg_string().to_vec();

    let prefix = StandaloneZkPrefix {
        pad_commitment: &pad_commitment,
        masked_evals: &masked_evals,
        masked_prefix_narg: &masked_prefix_narg,
        masked_auxiliary: &masked_auxiliary,
    };
    let (relation, lowered_commitment) = lower_prefix(
        &prefix,
        residual_opening
            .stage2_oracle_weights
            .as_deref()
            .unwrap_or_default(),
    )?;
    let residual_cm = residual_commitment_from_opening(&residual_opening);
    if residual_cm != lowered_commitment {
        return Err(ZkError::InvalidRelation {
            reason: "prover commitment differs from the lowered cut commitment",
        });
    }
    let residual_wit = ResidualWitness::from_residual_opening(residual_opening);

    // 5. Run Whiteout Σ-protocol + two-group completion on the SAME live transcript `p_tr`!
    let (akita_zk_proof, zk_timings) = prove_with_timings(
        akita_zk_setup,
        &relation,
        pads,
        Some(&residual_cm),
        Some(&residual_wit),
        &mut p_tr,
        rng,
    )?;
    timings.akita_zk = zk_timings;

    Ok((
        StandaloneZkOpeningProof {
            pad_commitment,
            masked_evals,
            masked_prefix_narg,
            masked_auxiliary,
            akita_zk_proof,
        },
        timings,
    ))
}

/// Prove a standalone Akita ZK polynomial opening end-to-end under candidate C1
/// (`SigmaSamplerMode::TransportMod5`), delegating the tail to [`prove_transport_with_timings`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_standalone_zk_transport_opening<
    Cfg,
    B,
    Pcs,
    R,
    const D: usize,
    const D1: usize,
    const D2: usize,
    const N: usize,
    const S: usize,
>(
    domain: &[u8],
    expanded_descriptor: &AkitaSetupDescriptor,
    schedules: &akita_config::TrustedScheduleCatalog<Cfg>,
    verifier_seed: &AkitaSetupSeed,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, Cfg::ExtField, B::CommitmentHandle, Cfg::Field>,
    evaluations: &[Cfg::ExtField],
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    basis: BasisMode,
    rng: &mut R,
    lower_prefix: impl FnOnce(
        &StandaloneZkPrefix<'_, Cfg::Field, Cfg::ExtField>,
        &[akita_types::Stage2OracleWeights<Cfg::ExtField>],
    ) -> Result<
        (
            ResidualRelation<Cfg::ExtField>,
            ResidualCommitment<Cfg::Field, Cfg::ExtField>,
        ),
        ZkError,
    >,
) -> Result<
    (
        StandaloneZkTransportOpeningProof<
            Cfg::Field,
            Pcs::Commitment,
            Pcs::OpeningProof,
            Cfg::ExtField,
        >,
        StandaloneZkOpeningTimingsNs,
    ),
    ZkError,
>
where
    Cfg: CommitmentConfig,
    Cfg::Field: CanonicalEncoding
        + AkitaSerialize
        + Unreduced
        + PseudoMersenne
        + Ring
        + spongefish::Encoding
        + 'static,
    Cfg::ExtField: akita_types::FpExtEncoding<Cfg::Field>
        + ExtField<Cfg::Field>
        + Unreduced
        + Fold
        + MulBaseUnreduced<Cfg::Field>
        + AkitaSerialize
        + spongefish::Encoding
        + akita_zk_common::pad_commit::MatrixWeight<Cfg::Field>
        + 'static,
    <Cfg::Field as Unreduced>::Wide: From<Cfg::Field> + AdditiveGroup,
    B: ProverBackend<Cfg::Field, Cfg::ExtField>
        + ResidualExportKernel<Cfg::Field, Cfg::ExtField>
        + 'static,
    B::CommitmentHandle: CommitmentHandleMetadata,
    Pcs: CompletionPcsProver<Cfg::Field, Cfg::ExtField>,
    R: RngCore + CryptoRng,
{
    use std::time::Instant;

    if akita_zk_setup.sigma_params().transport_params().is_none() {
        return Err(ZkError::InvalidLayout {
            reason: "standalone transport opening requires TransportMod5 setup",
        });
    }
    let residual_setup = akita_zk_setup
        .residual_setup()
        .ok_or(ZkError::InvalidRelation {
            reason: "standalone ZK opening requires an Akita residual commitment setup",
        })?;
    if residual_setup.expanded().descriptor().setup_seed != expanded_descriptor.setup_seed
        || residual_setup.expanded().descriptor().setup_seed != *verifier_seed
    {
        return Err(ZkError::InvalidRelation {
            reason: "Akita ZK tail and masked prefix use different public setup seeds",
        });
    }
    prepare_prover(akita_zk_setup);
    let compressor = PreparedCompression(residual_setup.u_res_compression());
    let mut timings = StandaloneZkOpeningTimingsNs::default();

    let mut p_tr = new_prover_channel(domain);
    let t0 = Instant::now();
    let (mut pads, pad_commitment) =
        commit_pads(akita_zk_setup.pad_setup(), pad_layout, &mut p_tr, rng)?;
    timings.pad_commit_ns = t0.elapsed().as_nanos() as u64;

    let (claim_slots, masked_evals) = pads.mask(evaluations)?;
    let masked_openings: MaskedOpeningClaims<Cfg::ExtField> = masked_evals
        .iter()
        .enumerate()
        .map(|(i, &m)| AffineRow::masked(m, PadIndex(claim_slots.start + i)))
        .collect();
    akita_transcript::public_extensions::<Cfg::Field, Cfg::ExtField, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_evals,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;

    let t1 = Instant::now();
    let (residual_opening, auxiliary) = prove_masked_prefix::<Cfg, _, _>(
        expanded_descriptor,
        schedules,
        backend,
        prefixes,
        opening,
        &masked_openings,
        &mut pads,
        &mut p_tr,
        &compressor,
        basis,
    )
    .map_err(|err| match err {
        FoldResponseError::FoldOverflow { level } => ZkError::FoldOverflow { level },
        FoldResponseError::Akita(e) => ZkError::Whiteout(Box::new(e)),
    })?;
    timings.masked_prefix_ns = t1.elapsed().as_nanos() as u64;

    let (_, masked_auxiliary) = pads.mask(&auxiliary)?;
    akita_transcript::public_extensions::<Cfg::Field, Cfg::ExtField, _>(
        &mut p_tr,
        ProtocolSiteId::default(),
        &masked_auxiliary,
    )
    .map_err(|e| ZkError::Whiteout(Box::new(e)))?;
    let masked_prefix_narg = p_tr.narg_string().to_vec();

    let prefix = StandaloneZkPrefix {
        pad_commitment: &pad_commitment,
        masked_evals: &masked_evals,
        masked_prefix_narg: &masked_prefix_narg,
        masked_auxiliary: &masked_auxiliary,
    };
    let (relation, lowered_commitment) = lower_prefix(
        &prefix,
        residual_opening
            .stage2_oracle_weights
            .as_deref()
            .unwrap_or_default(),
    )?;
    let residual_cm = residual_commitment_from_opening(&residual_opening);
    if residual_cm != lowered_commitment {
        return Err(ZkError::InvalidRelation {
            reason: "prover commitment differs from the lowered cut commitment",
        });
    }
    let residual_wit = ResidualWitness::from_residual_opening(residual_opening);

    let (akita_zk_proof, zk_timings) = prove_transport_with_timings(
        akita_zk_setup,
        &relation,
        pads,
        Some(&residual_cm),
        Some(&residual_wit),
        &mut p_tr,
        rng,
    )?;
    timings.akita_zk = zk_timings;

    Ok((
        StandaloneZkTransportOpeningProof {
            pad_commitment,
            masked_evals,
            masked_prefix_narg,
            masked_auxiliary,
            akita_zk_proof,
        },
        timings,
    ))
}
