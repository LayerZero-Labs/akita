use super::*;

/// Real clear Akita multi-group verifier implementing [`CompletionPcsVerifier`]
/// directly on top of [`AkitaVerifier`].
pub struct AkitaCompletionVerifier<Cfg: CommitmentConfig> {
    verifier: Arc<AkitaVerifier<Cfg>>,
}

impl<Cfg: CommitmentConfig> Clone for AkitaCompletionVerifier<Cfg> {
    fn clone(&self) -> Self {
        Self {
            verifier: Arc::clone(&self.verifier),
        }
    }
}

impl<Cfg: CommitmentConfig> AkitaCompletionVerifier<Cfg> {
    /// Wrap a prepared [`AkitaVerifier`] for clear two-group completion.
    #[must_use]
    pub fn new(verifier: Arc<AkitaVerifier<Cfg>>) -> Self {
        Self { verifier }
    }

    /// Borrow the underlying [`AkitaVerifier`].
    #[inline]
    #[must_use]
    pub fn verifier(&self) -> &AkitaVerifier<Cfg> {
        &self.verifier
    }

    #[allow(clippy::too_many_arguments)]
    #[tracing::instrument(skip_all, name = "completion_opening")]
    fn verify_groups<F, E>(
        &self,
        cm_z: &CommittedGroup<F>,
        cm_aux: &CommittedGroup<F>,
        r_z: &[E],
        v_z: E,
        r_aux: &[E],
        v_aux: E,
        proof: &AkitaCompletionProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError>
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
    {
        let profiles_span = tracing::info_span!("completion_resolve_profiles").entered();
        let batch_profiles =
            CommittedGroupBatchProfile::from_profiles(vec![*cm_z.profile(), *cm_aux.profile()])?;
        let selection = self
            .verifier
            .schedules()
            .resolve_profiles(&batch_profiles, 0)?
            .selection();
        drop(profiles_span);
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(r_z.to_vec(), vec![v_z], cm_z)?,
            PolynomialGroupClaims::new(r_aux.to_vec(), vec![v_aux], cm_aux)?,
        ])?;
        let statement = GroupBatchStatement::new(selection, claims)?;
        self.verifier.batched_verify(
            &proof.proof_bytes,
            session_tag,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )
    }
}

impl<F, E, Cfg> CompletionPcsVerifier<F, E> for AkitaCompletionVerifier<Cfg>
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
{
    type Commitment = AkitaCompletionCommitment;
    type OpeningProof = AkitaCompletionProof;

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        let (cm_z, cm_aux) =
            tracing::info_span!("completion_to_groups").in_scope(|| commitment.to_groups::<F>())?;
        transcript.append(cm_z.digest().as_bytes());
        transcript.append(cm_aux.digest().as_bytes());
        Ok(())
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
        if r_z.len() != nu_z || r_aux.len() != nu_aux {
            return Err(AkitaError::InvalidProof);
        }
        let (cm_z, cm_aux) =
            tracing::info_span!("completion_to_groups").in_scope(|| commitment.to_groups::<F>())?;
        self.verify_groups(&cm_z, &cm_aux, r_z, v_z, r_aux, v_aux, proof, session_tag)
    }

    fn prepare_opening<'a, T: Transcript>(
        &'a self,
        commitment: &'a Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        transcript: &mut T,
    ) -> Result<
        impl FnOnce(
                &FusedSumcheckVerification<E>,
                &Self::OpeningProof,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'a,
        AkitaError,
    > {
        let (cm_z, cm_aux) =
            tracing::info_span!("completion_to_groups").in_scope(|| commitment.to_groups::<F>())?;
        transcript.append(cm_z.digest().as_bytes());
        transcript.append(cm_aux.digest().as_bytes());
        Ok(
            move |claims: &FusedSumcheckVerification<E>,
                  proof: &Self::OpeningProof,
                  tag: &[u8; 32]| {
                if claims.r_z.len() != nu_z || claims.r_aux.len() != nu_aux {
                    return Err(AkitaError::InvalidProof);
                }
                self.verify_groups(
                    &cm_z,
                    &cm_aux,
                    &claims.r_z,
                    claims.v_z,
                    &claims.r_aux,
                    claims.v_aux,
                    proof,
                    tag,
                )
            },
        )
    }
}
