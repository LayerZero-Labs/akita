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
impl<Pcs> ZkBackendProver<AkitaZkField> for AkitaZkBackend<Pcs>
where
    Pcs: CompletionPcsProver<AkitaZkField>,
{
    type PadOpening = PadOpening<AkitaZkField>;
    type Witness = AkitaZkResidualWitness<AkitaZkField>;

    fn commit_pads<T: Transcript, R: RngCore + CryptoRng>(
        setup: &Self::Setup,
        layout: &PadLayout,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<CommittedPadsWith<AkitaZkField, Self>, ZkError>
    where
        Self: Sized,
    {
        akita_zk_prover::commit_pads(setup.pad_setup(), layout, transcript, rng)
    }

    fn prove<T: FieldTranscript<AkitaZkField> + ProverTranscript, R: RngCore + CryptoRng>(
        setup: &Self::Setup,
        relation: &ResidualRelation<AkitaZkField>,
        pads: CommittedPads<AkitaZkField, Self::PadOpening>,
        residual: &Self::ResidualCommitment,
        witness: &Self::Witness,
        transcript: &mut T,
        rng: &mut R,
    ) -> Result<Self::Proof, ZkError> {
        akita_zk_prover::prove_with_timings(
            setup, relation, pads, residual, witness, transcript, rng,
        )
        .map(|(proof, _)| proof)
    }
}

/// Prove a standalone Akita ZK opening against the supplied clear verifier.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_standalone_zk_opening<Cfg, B, Pcs, R>(
    domain: &[u8],
    expanded_descriptor: &AkitaSetupDescriptor,
    schedules: &akita_config::TrustedScheduleCatalog<Cfg>,
    verifier: &AkitaVerifier<Cfg>,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<AkitaZkField, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, AkitaZkField, B::CommitmentHandle, AkitaZkField>,
    statement: GroupBatchStatement<'_, AkitaZkField, AkitaZkField>,
    evaluations: &[AkitaZkField],
    pad_layout: &PadLayout,
    akita_zk_setup: &AkitaZkSetup<AkitaZkField, Pcs>,
    basis: BasisMode,
    rng: &mut R,
) -> Result<
    (
        StandaloneZkOpeningProof<AkitaZkField, Pcs::Commitment, Pcs::OpeningProof>,
        StandaloneZkOpeningTimingsNs,
    ),
    ZkError,
>
where
    Cfg: CommitmentConfig<Field = AkitaZkField, ExtField = AkitaZkField>,
    AkitaZkField: CanonicalEncoding
        + AkitaSerialize
        + Unreduced
        + PseudoMersenne
        + Ring
        + ExtField<AkitaZkField>
        + Fold
        + MulBaseUnreduced<AkitaZkField>
        + 'static,
    <AkitaZkField as Unreduced>::Wide: From<AkitaZkField> + AdditiveGroup,
    B: ProverBackend<AkitaZkField, AkitaZkField>
        + ResidualExportKernel<AkitaZkField, AkitaZkField>
        + 'static,
    B::CommitmentHandle: CommitmentHandleMetadata,
    Pcs: CompletionPcsProver<AkitaZkField>,
    R: RngCore + CryptoRng,
{
    akita_zk_prover::prove_standalone_zk_opening::<Cfg, B, Pcs, R>(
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
        |prefix| {
            let mut tr = akita_transcript::new_verifier_channel(domain, prefix.masked_prefix_narg);
            let result = akita_zk_verifier::replay_standalone_prefix(
                verifier,
                statement,
                evaluations.len(),
                pad_layout,
                akita_zk_setup,
                prefix,
                basis,
                &mut tr,
            )?;
            tr.check_eof().map_err(|_| ZkError::TranscriptRejected)?;
            Ok(result)
        },
    )
}
