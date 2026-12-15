use super::*;
use akita_prover::backend::SetupBatchBackend;
use akita_types::{
    setup_claims::{SetupBatchMemory, SetupBatchStatement, SetupPolynomialId},
    AkitaExpandedSetup,
};
use alloc::sync::Arc;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use zeroize::{Zeroize, Zeroizing};

/// Signed witness coordinates shared with an opening backend.
#[derive(Clone)]
pub struct SharedCompletionCoordinates<T: Zeroize>(Arc<Zeroizing<Vec<T>>>);

impl<T: Zeroize> SharedCompletionCoordinates<T> {
    /// Transfer shared ownership to a backend that retains the source.
    pub fn into_shared(self) -> Arc<Zeroizing<Vec<T>>> {
        self.0
    }
}

impl<T: Zeroize> From<Zeroizing<Vec<T>>> for SharedCompletionCoordinates<T> {
    fn from(values: Zeroizing<Vec<T>>) -> Self {
        Self(Arc::new(values))
    }
}

impl<T: Zeroize> From<Vec<T>> for SharedCompletionCoordinates<T> {
    fn from(values: Vec<T>) -> Self {
        Self::from(Zeroizing::new(values))
    }
}

impl<T: Zeroize + Clone> From<SharedCompletionCoordinates<T>> for Vec<T> {
    fn from(values: SharedCompletionCoordinates<T>) -> Self {
        match Arc::try_unwrap(values.0) {
            Ok(mut values) => core::mem::take(&mut *values),
            Err(values) => values.to_vec(),
        }
    }
}

impl<T: Zeroize> Deref for SharedCompletionCoordinates<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.0.as_slice()
    }
}

impl<T: Zeroize + Clone> DerefMut for SharedCompletionCoordinates<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }
}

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

    /// Commit the groups, sharing storage when supported by the backend.
    fn commit_shared_completion_groups(
        &self,
        z: SharedCompletionCoordinates<i32>,
        aux: SharedCompletionCoordinates<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.commit_completion_groups(z.into(), aux.into(), nu_z, nu_aux)
    }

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
        tail: Option<TailSetupQueries<E>>,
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
pub struct AkitaCompletionProver<'a, Cfg, B, CommitFn, V, Z = Vec<i32>, A = Vec<i8>>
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
    coordinates: PhantomData<fn(Z, A)>,
}

impl<'a, Cfg, B, CommitFn, V, Z, A> AkitaCompletionProver<'a, Cfg, B, CommitFn, V, Z, A>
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
    ) -> Self
    where
        CommitFn: Fn(
            Z,
            A,
            usize,
            usize,
        )
            -> Result<AkitaCompletionHint<Cfg::Field, B::CommitmentHandle>, AkitaError>,
    {
        Self {
            verifier,
            expanded_descriptor,
            schedules,
            backend,
            prefixes,
            commit_fn,
            coordinates: PhantomData,
        }
    }

    /// Borrow the verifier half.
    #[inline]
    #[must_use]
    pub fn as_verifier(&self) -> &V {
        &self.verifier
    }
}

impl<F, E, Cfg, B, CommitFn, V, Z, A> CompletionPcsVerifier<F, E>
    for AkitaCompletionProver<'_, Cfg, B, CommitFn, V, Z, A>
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

    fn tail_matrix_mode(&self) -> TailMatrixMode {
        self.verifier.tail_matrix_mode()
    }

    fn tail_polynomial(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<Option<SetupPolynomialId>, AkitaError> {
        self.verifier.tail_polynomial(setup)
    }

    fn tail_values(&self, proof: &Self::OpeningProof) -> Result<[E; 2], AkitaError> {
        self.verifier.tail_values(proof)
    }

    fn certified_response_box(&self, commitment: &Self::Commitment) -> Result<u128, AkitaError> {
        self.verifier.certified_response_box(commitment)
    }

    fn certified_setup_response_box(&self) -> Result<u128, AkitaError> {
        self.verifier.certified_setup_response_box()
    }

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
                Option<SetupBatchStatement<E>>,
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

impl<F, E, Cfg, B, CommitFn, V, Z, A> CompletionPcsProver<F, E>
    for AkitaCompletionProver<'_, Cfg, B, CommitFn, V, Z, A>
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
    B: akita_prover::ProverBackend<F, E> + SetupBatchBackend<F, E> + 'static,
    B::CommitmentHandle: akita_prover::CommitmentHandleMetadata + 'static,
    Z: From<SharedCompletionCoordinates<i32>>,
    A: From<SharedCompletionCoordinates<i8>>,
    CommitFn:
        Fn(Z, A, usize, usize) -> Result<AkitaCompletionHint<F, B::CommitmentHandle>, AkitaError>,
{
    type OpeningHint = AkitaCompletionHint<F, B::CommitmentHandle>;

    fn commit_completion_groups(
        &self,
        z: Vec<i32>,
        aux: Vec<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.commit_shared_completion_groups(z.into(), aux.into(), nu_z, nu_aux)
    }

    fn commit_shared_completion_groups(
        &self,
        z: SharedCompletionCoordinates<i32>,
        aux: SharedCompletionCoordinates<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        let hint = (self.commit_fn)(z.into(), aux.into(), nu_z, nu_aux)?;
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
        tail: Option<TailSetupQueries<E>>,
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
        let batch = tail
            .map(|queries| {
                let answer = |query| {
                    self.backend
                        .prepare_setup_query(
                            &queries.polynomial,
                            query,
                            queries.coefficient_len,
                            SetupBatchMemory::Regenerate,
                        )
                        .map(|(value, _)| value)
                };
                let [z, aux] = &queries.queries;
                let values = [answer(z)?, answer(aux)?];
                queries.into_batch(values)
            })
            .transpose()?;
        let opening = match &batch {
            Some(batch) => opening.with_setup_batch(0, batch, &self.schedules)?,
            None => opening,
        };
        let resolved = self.schedules.resolve_selection(opening.selection())?;
        match (self.verifier.tail_matrix_mode(), &batch) {
            (TailMatrixMode::Direct, None) => {}
            (mode @ TailMatrixMode::Offload { prefix_len, .. }, Some(batch))
                if prefix_len == batch.polynomial().field_len()
                    && mode == TailMatrixMode::offloaded(resolved)? => {}
            _ => {
                return Err(AkitaError::InvalidSetup(
                    "completion tail schedule mismatch".into(),
                ))
            }
        }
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
        if let Some(batch) = batch {
            let mut bytes = Vec::new();
            for claim in batch.claims() {
                for base in claim.value().to_base_vec() {
                    bytes.extend_from_slice(&base.to_bytes_le_vec());
                }
            }
            bytes.extend(proof_bytes);
            return Ok(AkitaCompletionProof { proof_bytes: bytes });
        }
        Ok(AkitaCompletionProof { proof_bytes })
    }
}
