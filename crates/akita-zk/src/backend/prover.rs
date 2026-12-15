use super::*;
use crate::{CompletionPcsProver, PadOpening};
use akita_config::CommitmentConfig;
use akita_params::BasisMode;
use akita_prover::{
    CommitmentHandleMetadata, ProverBackend, ResidualExportKernel, SelectedProverOpeningData,
    SetupPrefixProverRegistry,
};
use akita_serialization::AkitaSerialize;
use akita_types::{AkitaSetupDescriptor, GroupBatchStatement};
use akita_verifier::AkitaVerifier;
use jolt_field::{
    AdditiveGroup, CanonicalEncoding, ExtField, Fold, MulBaseUnreduced, PseudoMersenne, Ring,
    Unreduced,
};
use jolt_transcript::ProverTranscript;
use jolt_zk::masking::{CommittedPads, CommittedPadsWith, ZkBackendProver};
use rand_core::{CryptoRng, RngCore};

#[cfg(feature = "prover")]
impl<
        F,
        E,
        Pcs,
        const D: usize,
        const D1: usize,
        const D2: usize,
        const N: usize,
        const S: usize,
    > ZkBackendProver<E> for AkitaZkBackendImpl<ProfileSetup<F, E, Pcs, D, D1, D2, N, S>>
where
    F: jolt_field::Field + jolt_field::CanonicalEncoding + spongefish::Encoding,
    E: akita_zk_common::pad_commit::MatrixWeight<F>
        + jolt_field::ExtField<F>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + spongefish::Encoding
        + jolt_transcript::ChallengeCodec
        + 'static,
    Pcs: CompletionPcsProver<F, E>,
{
    type PadOpening = PadOpening<F, E>;
    type Witness = Option<ResidualWitness<F>>;

    fn commit_pads<T: Transcript, R: RngCore + CryptoRng>(
        setup: &Self::Setup,
        layout: &PadLayout,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<CommittedPadsWith<E, Self>, ZkError>
    where
        Self: Sized,
    {
        akita_zk_prover::commit_pads(setup.pad_setup(), layout, transcript, rng)
    }

    fn prove<T: FieldTranscript<E> + ProverTranscript, R: RngCore + CryptoRng>(
        setup: &Self::Setup,
        relation: &ResidualRelation<E>,
        pads: CommittedPads<E, Self::PadOpening>,
        residual: &Self::ResidualCommitment,
        witness: &Self::Witness,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<Self::Proof, ZkError> {
        akita_zk_prover::prove_with_timings(
            setup,
            relation,
            pads,
            residual.as_ref(),
            witness.as_ref(),
            transcript,
            rng,
        )
        .map(|(proof, _)| proof)
    }
}

/// Prove a standalone Akita ZK opening against the supplied clear verifier.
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
    verifier: &AkitaVerifier<Cfg>,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, Cfg::ExtField, B::CommitmentHandle, Cfg::Field>,
    statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
    evaluations: &[Cfg::ExtField],
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    basis: BasisMode,
    rng: &mut R,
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
    akita_zk_prover::prove_standalone_zk_opening::<Cfg, B, Pcs, R, D, D1, D2, N, S>(
        domain,
        expanded_descriptor,
        schedules,
        &verifier.setup().expanded().descriptor().setup_seed,
        backend,
        prefixes,
        opening,
        evaluations,
        pad_layout,
        akita_zk_setup,
        basis,
        rng,
        |prefix, proved_stage2| {
            let mut tr = akita_transcript::new_verifier_channel(domain, prefix.masked_prefix_narg);
            let result = akita_zk_verifier::lower_proved_standalone_prefix(
                verifier,
                statement,
                evaluations.len(),
                pad_layout,
                akita_zk_setup,
                prefix,
                basis,
                &mut tr,
                proved_stage2,
            )?;
            tr.check_eof().map_err(|_| ZkError::TranscriptRejected)?;
            Ok(result)
        },
    )
}

/// Prove a standalone Akita ZK opening under candidate C1 (`SigmaSamplerMode::TransportMod5`)
/// against the supplied clear verifier.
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
    verifier: &AkitaVerifier<Cfg>,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, Cfg::ExtField, B::CommitmentHandle, Cfg::Field>,
    statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
    evaluations: &[Cfg::ExtField],
    pad_layout: &PadLayout,
    akita_zk_setup: &ProfileSetup<Cfg::Field, Cfg::ExtField, Pcs, D, D1, D2, N, S>,
    basis: BasisMode,
    rng: &mut R,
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
    akita_zk_prover::prove_standalone_zk_transport_opening::<Cfg, B, Pcs, R, D, D1, D2, N, S>(
        domain,
        expanded_descriptor,
        schedules,
        &verifier.setup().expanded().descriptor().setup_seed,
        backend,
        prefixes,
        opening,
        evaluations,
        pad_layout,
        akita_zk_setup,
        basis,
        rng,
        |prefix, proved_stage2| {
            let mut tr = akita_transcript::new_verifier_channel(domain, prefix.masked_prefix_narg);
            let result = akita_zk_verifier::lower_proved_standalone_prefix(
                verifier,
                statement,
                evaluations.len(),
                pad_layout,
                akita_zk_setup,
                prefix,
                basis,
                &mut tr,
                proved_stage2,
            )?;
            tr.check_eof().map_err(|_| ZkError::TranscriptRejected)?;
            Ok(result)
        },
    )
}
