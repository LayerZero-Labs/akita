//! Commitments of carriers the caller keeps, and the release of the setup caches.
//!
//! [`CpuBackend::commit_binary_carriers`] reads a [`BinaryCarrierSource`] one
//! run of kernel columns at a time and keeps neither its carriers nor A; the
//! opening reads the same source again through
//! [`CpuBackend::attach_binary_carriers`]. Between the two, the commitment
//! holds only its image hint and the carriers' digest. Proof bytes are those
//! of the owned path ([`CpuBackend::import_packed_binary_source`] and
//! [`CpuBackend::commit`]).

use super::*;
use akita_types::binary_source::BinaryCarrierSource;

impl<F, E> CpuBackend<F, E>
where
    F: Field + CanonicalEncoding + Valid + AkitaSerialize + 'static,
    E: Field + 'static,
{
    /// Commit the compact carriers of `source` under the checks and with the
    /// commitment of [`Self::import_packed_binary_source`] followed by
    /// [`Self::commit`], without retaining them.
    ///
    /// The carriers are read in runs of whole kernel columns
    /// (`packed::image_hint_streamed`), so this call never holds them whole in
    /// kernel order. A and the B digit table stay in the backend's caches until
    /// [`Self::release_binary_setup_caches`]. The handle cannot open until
    /// [`Self::attach_binary_carriers`] supplies the same carriers again.
    pub fn commit_binary_carriers<Cfg>(
        &self,
        _family: &TrustedScheduleCatalog<Cfg>,
        manifest: BinaryCommittedGroupManifest,
        carrier_profile: akita_params::GroupCommitPhaseParams,
        source: &(impl BinaryCarrierSource + ?Sized),
        context: crate::commitment::GroupContext<'_>,
    ) -> Result<CommitOutput<F, E>, AkitaError>
    where
        Cfg: CommitmentConfig<Field = F, ExtField = E>,
    {
        let setup_seed = self.admit_binary(&manifest, &carrier_profile)?;
        let span = tracing::info_span!("binary_commit_a_matrix").entered();
        let public_a = self.binary_public_a.get_or_derive(&setup_seed, &manifest)?;
        drop(span);
        let span = tracing::info_span!("binary_commit_image_hint").entered();
        let (images, digest) =
            image_hint_streamed(manifest.descriptor(), &public_a.prepared, source)?;
        drop(span);
        let storage = Arc::new(BinarySourceStorage::new(
            manifest,
            carrier_profile,
            setup_seed,
            None,
            digest,
            images,
        )?);
        commit_binary_storage::<Cfg, F, E>(
            self,
            &storage,
            storage.metadata()?,
            storage.clone(),
            context,
        )
    }

    /// The handle of a [`Self::commit_binary_carriers`] commitment with its
    /// carriers read again from `source`, ready to open.
    ///
    /// `source` must hold the committed carriers: their digest is checked.
    /// A and the B digit table come from the backend's caches and are derived
    /// again if they were released. The returned handle owns the kernel-order
    /// carriers until it and its clones are dropped, so the caller may drop
    /// `source` as soon as this returns.
    ///
    /// A detached handle (the commit's) may be attached more than once; each
    /// attachment lays the carriers out again and owns its copy, like a clone
    /// of an owned handle. An attached handle cannot be attached again.
    pub fn attach_binary_carriers(
        &self,
        handle: &CommitmentHandle<F, E>,
        source: &(impl BinaryCarrierSource + ?Sized),
    ) -> Result<CommitmentHandle<F, E>, AkitaError> {
        let committed = &handle.committed;
        let binary = self.detached_binary(handle)?;
        let _span = tracing::info_span!("binary_attach_carriers").entered();
        let kernel = import::packed_kernel_carriers(binary.manifest.descriptor(), source)?;
        if kernel.digest != binary.carrier_digest {
            return Err(AkitaError::InvalidInput(
                "attached binary carriers differ from the committed carriers".into(),
            ));
        }
        let public_a = self.attachment_setup(binary)?;
        let storage = BinarySourceStorage {
            carriers: Some(BinaryCarriers {
                sources: Arc::new(kernel.carriers),
                public_a,
            }),
            accepted: Arc::default(),
            ..binary.clone()
        };
        Ok(CommitmentHandle {
            owner: handle.owner,
            committed: Arc::new(CommittedSource {
                source: Arc::new(storage),
                metadata: committed.metadata,
                commitment_id: committed.commitment_id,
                parameters: committed.parameters,
                producer_contract: committed.producer_contract,
                public: committed.public.clone(),
                retained: None,
            }),
        })
    }

    /// Derive into this backend's caches the public setup that
    /// [`Self::attach_binary_carriers`] and the opening of `handle` take from
    /// them: A (centered, limb-prepared and its adjoint) and the expanded B
    /// digit table.
    ///
    /// A prover that released the caches after its commit
    /// ([`Self::release_binary_setup_caches`]) calls it on a worker while it
    /// proves its own statement, so the attachment and the opening find the
    /// setup instead of deriving it on the critical path. It reads no carrier
    /// and changes no byte: the setup is a public function of the seed, and
    /// the attachment derives again whatever a later release dropped.
    pub fn prepare_binary_attachment(
        &self,
        handle: &CommitmentHandle<F, E>,
    ) -> Result<(), AkitaError> {
        let binary = self.detached_binary(handle)?;
        let _span = tracing::info_span!("binary_prepare_attachment").entered();
        self.attachment_setup(binary)?.prepared_adjoint()?;
        Ok(())
    }

    /// The binary storage of `handle`, a commitment of borrowed carriers by
    /// this backend that has no carriers attached yet.
    fn detached_binary<'a>(
        &self,
        handle: &'a CommitmentHandle<F, E>,
    ) -> Result<&'a BinarySourceStorage, AkitaError> {
        handle
            .committed
            .source
            .binary_source()
            .filter(|binary| binary.carriers.is_none() && handle.owner == self.owner_id())
            .ok_or_else(|| {
                AkitaError::InvalidInput(
                    "attachment requires this backend's commitment of borrowed carriers".into(),
                )
            })
    }

    /// A of `binary`'s commitment, and its B digit table, from the caches or
    /// derived again.
    fn attachment_setup(
        &self,
        binary: &BinarySourceStorage,
    ) -> Result<Arc<BinaryPublicA>, AkitaError> {
        let public_a = self
            .binary_public_a
            .get_or_derive(&binary.setup_seed, &binary.manifest)?;
        // The opening authenticates B with the table the commit expanded.
        self.binary_digit_setup.table(
            &binary.setup_seed,
            binary.manifest.b_label(),
            binary.image_digits.len(),
        )?;
        Ok(public_a)
    }

    /// Drop the setup this backend keeps for later commitments and openings:
    /// the public A (centered, limb-prepared and adjoint) and the expanded B/D
    /// digit tables.
    ///
    /// A prover that runs one proof calls it after the commit, so neither is
    /// resident while the caller proves its own statement; the next commit or
    /// attachment derives them again. Proof bytes do not change. A handle that
    /// holds carriers (an import, or an attachment) keeps its own A until it
    /// is dropped.
    pub fn release_binary_setup_caches(&self) -> Result<(), AkitaError> {
        self.binary_public_a.clear()?;
        self.binary_digit_setup.clear()
    }
}
