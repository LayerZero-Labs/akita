use super::*;

/// Prover-side polynomial commitment scheme interface for Whiteout's clear
/// two-group completion.
pub trait CompletionPcsProver<F: Field, E: Field = F>: CompletionPcsVerifier<F, E> {
    /// Prover-side private opening hint for `(cm_z, cm_aux)`.
    type OpeningHint;

    /// Commit Group 0 `Z` (`2^{nu_z}`) and Group 1 `Aux` (`2^{nu_aux}`).
    fn commit_completion_groups(
        &self,
        z: Vec<i32>,
        aux: Vec<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError>;

    /// Prove ONE unified clear opening for `(Z(r_z) = v_z, Aux(r_aux) = v_aux)`
    /// under `session_tag`.
    #[allow(clippy::too_many_arguments)]
    fn prove_opening(
        &self,
        commitment: &Self::Commitment,
        hint: Self::OpeningHint,
        r_z: &[E],
        v_z: E,
        r_aux: &[E],
        v_aux: E,
        session_tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError>;
}

/// Real clear Akita multi-group prover + verifier implementing both
/// [`CompletionPcsVerifier`] and [`CompletionPcsProver`] directly on top of
/// [`akita_prover::batched_prove`] and the supplied completion verifier.
///
/// Generic over any [`akita_prover::ProverBackend`] `B` and a group-commitment
/// callback `CommitFn` so the prover remains decoupled from concrete CPU
/// or GPU backend crates.
pub struct AkitaCompletionProver<'a, Cfg, B, CommitFn, V>
where
    Cfg: CommitmentConfig,
    B: akita_prover::ProverBackend<Cfg::Field, Cfg::ExtField>,
{
    verifier: V,
    expanded_descriptor: akita_types::AkitaSetupDescriptor,
    schedules: akita_config::TrustedScheduleCatalog<Cfg>,
    backend: &'a B,
    prefixes: &'a akita_prover::SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    commit_fn: CommitFn,
}

impl<'a, Cfg, B, CommitFn, V> AkitaCompletionProver<'a, Cfg, B, CommitFn, V>
where
    Cfg: CommitmentConfig,
    B: akita_prover::ProverBackend<Cfg::Field, Cfg::ExtField>,
{
    /// Construct a real clear Akita completion prover/verifier pair.
    pub fn new(
        verifier: V,
        expanded_descriptor: akita_types::AkitaSetupDescriptor,
        schedules: akita_config::TrustedScheduleCatalog<Cfg>,
        backend: &'a B,
        prefixes: &'a akita_prover::SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
        commit_fn: CommitFn,
    ) -> Self {
        Self {
            verifier,
            expanded_descriptor,
            schedules,
            backend,
            prefixes,
            commit_fn,
        }
    }

    /// Borrow the verifier half.
    #[inline]
    #[must_use]
    pub fn as_verifier(&self) -> &V {
        &self.verifier
    }
}

impl<F, E, Cfg, B, CommitFn, V> CompletionPcsVerifier<F, E>
    for AkitaCompletionProver<'_, Cfg, B, CommitFn, V>
where
    Cfg: CommitmentConfig<Field = F, ExtField = E>,
    F: Field
        + CanonicalEncoding
        + AkitaSerialize
        + AkitaDeserialize<Context = ()>
        + PseudoMersenne
        + Ring
        + Valid,
    E: FpExtEncoding<F> + ExtField<F> + AkitaSerialize + Valid,
    V: CompletionPcsVerifier<
        F,
        E,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    >,
    B: akita_prover::ProverBackend<F, E>,
{
    type Commitment = AkitaCompletionCommitment;
    type OpeningProof = AkitaCompletionProof;

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        self.verifier.absorb_commitment(commitment, transcript)
    }

    fn prepare_opening<'b, T: Transcript>(
        &'b self,
        commitment: &'b Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        transcript: &mut T,
    ) -> Result<
        impl FnOnce(
                &FusedSumcheckVerification<E>,
                &Self::OpeningProof,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'b,
        AkitaError,
    > {
        self.verifier
            .prepare_opening(commitment, nu_z, nu_aux, transcript)
    }

    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        r_z: &[E],
        v_z: E,
        r_aux: &[E],
        v_aux: E,
        proof: &Self::OpeningProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        self.verifier.verify_opening(
            commitment,
            nu_z,
            nu_aux,
            r_z,
            v_z,
            r_aux,
            v_aux,
            proof,
            session_tag,
        )
    }
}

/// Private opening hints returned by [`AkitaCompletionProver::commit_completion_groups`].
pub struct AkitaCompletionHint<F: Field, H> {
    /// Group 0 (`Z`) committed group.
    pub cm_z: CommittedGroup<F>,
    /// Group 0 private handle.
    pub handle_z: H,
    /// Group 1 (`Aux`) committed group.
    pub cm_aux: CommittedGroup<F>,
    /// Group 1 private handle.
    pub handle_aux: H,
}

impl<F, E, Cfg, B, CommitFn, V> CompletionPcsProver<F, E>
    for AkitaCompletionProver<'_, Cfg, B, CommitFn, V>
where
    Cfg: CommitmentConfig<Field = F, ExtField = E>,
    F: Field
        + CanonicalEncoding
        + AkitaSerialize
        + AkitaDeserialize<Context = ()>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + PseudoMersenne
        + Ring
        + Valid,
    E: jolt_field::Fold
        + jolt_field::MulBaseUnreduced<F>
        + FpExtEncoding<F>
        + ExtField<F>
        + AkitaSerialize
        + Valid
        + 'static,
    <F as jolt_field::Unreduced>::Wide: From<F> + jolt_field::AdditiveGroup,
    V: CompletionPcsVerifier<
        F,
        E,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    >,
    B: akita_prover::ProverBackend<F, E> + 'static,
    B::CommitmentHandle: akita_prover::CommitmentHandleMetadata + 'static,
    CommitFn: Fn(
        Vec<i32>,
        Vec<i8>,
        usize,
        usize,
    ) -> Result<AkitaCompletionHint<F, B::CommitmentHandle>, AkitaError>,
{
    type OpeningHint = AkitaCompletionHint<F, B::CommitmentHandle>;

    fn commit_completion_groups(
        &self,
        z: Vec<i32>,
        aux: Vec<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        let hint = (self.commit_fn)(z, aux, nu_z, nu_aux)?;
        let commitment = AkitaCompletionCommitment::from_groups(&hint.cm_z, &hint.cm_aux)?;
        Ok((commitment, hint))
    }

    fn prove_opening(
        &self,
        _commitment: &Self::Commitment,
        hint: Self::OpeningHint,
        r_z: &[E],
        v_z: E,
        r_aux: &[E],
        v_aux: E,
        session_tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError> {
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(r_z.to_vec(), vec![v_z], hint.cm_z)?,
            PolynomialGroupClaims::new(r_aux.to_vec(), vec![v_aux], hint.cm_aux)?,
        ])?;
        let opening = akita_prover::SelectedProverOpeningData::from_committed_claims::<Cfg>(
            claims,
            vec![hint.handle_z, hint.handle_aux],
            &self.schedules,
        )?;
        let resolved = self.schedules.resolve_selection(opening.selection())?;
        let mut registry = akita_prover::BackendRegistry::<Cfg>::new()?;
        let backend_id = registry.register(self.backend, self.prefixes)?;
        let mut route =
            akita_prover::FixedFoldRoute::new(vec![
                backend_id;
                resolved.schedule().num_fold_levels()
            ]);
        let proof_bytes = akita_prover::batched_prove(
            &self.expanded_descriptor,
            &self.schedules,
            &registry,
            opening,
            session_tag,
            BasisMode::Lagrange,
            &mut route,
        )?;
        Ok(AkitaCompletionProof { proof_bytes })
    }
}
