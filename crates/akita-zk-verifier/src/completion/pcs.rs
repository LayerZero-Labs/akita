use super::*;
use akita_params::OpeningScheduleSelection;
use akita_types::{
    setup_claims::{SetupBatchStatement, SetupPolynomialId},
    AkitaExpandedSetup,
};
use akita_verifier::SetupClaimAccumulator;

/// Real clear Akita multi-group verifier implementing [`CompletionPcsVerifier`]
/// directly on top of [`AkitaVerifier`].
///
/// It accepts only openings of its pinned `(z, aux)` row.
pub struct AkitaCompletionVerifier<Cfg: CommitmentConfig> {
    verifier: Arc<AkitaVerifier<Cfg>>,
    selection: OpeningScheduleSelection,
    z_width: u32,
    mode: TailMatrixMode,
}

impl<Cfg: CommitmentConfig> Clone for AkitaCompletionVerifier<Cfg> {
    fn clone(&self) -> Self {
        Self {
            verifier: Arc::clone(&self.verifier),
            selection: self.selection,
            z_width: self.z_width,
            mode: self.mode,
        }
    }
}

impl<Cfg: CommitmentConfig> AkitaCompletionVerifier<Cfg> {
    /// Pin the admitted `(z, aux)` completion row `selection` of a prepared
    /// [`AkitaVerifier`]. `z_width` is the signed bit width that the row's z
    /// group commits, for example 19 for a row planned with `CompletionZ19`.
    pub fn new(
        verifier: Arc<AkitaVerifier<Cfg>>,
        selection: OpeningScheduleSelection,
        z_width: u32,
    ) -> Result<Self, AkitaError> {
        if !verifier.admits(selection.row_digest) {
            return Err(AkitaError::InvalidSetup("unadmitted completion row".into()));
        }
        verifier.schedules().resolve_selection(selection)?;
        Ok(Self {
            verifier,
            selection,
            z_width,
            mode: TailMatrixMode::Direct,
        })
    }

    /// Let the pinned completion opening carry the tail. Its first successor
    /// opens the same prefix for the root's own setup term and both adjoints.
    pub fn with_tail_offload(mut self) -> Result<Self, AkitaError> {
        let row = self
            .verifier
            .schedules()
            .resolve_selection(self.selection)?;
        self.mode = TailMatrixMode::offloaded(row)?;
        Ok(self)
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
        batch: Option<SetupBatchStatement<E>>,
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
        let row = self
            .verifier
            .schedules()
            .resolve_selection(self.selection)?;
        if row.profiles() != &batch_profiles {
            return Err(AkitaError::InvalidProof);
        }
        let (proof_bytes, mut accumulator) = match (self.mode, batch) {
            (TailMatrixMode::Direct, None) => (proof.proof_bytes.as_slice(), None),
            (TailMatrixMode::Offload { prefix_len, .. }, Some(batch))
                if batch.polynomial().field_len() == prefix_len =>
            {
                let bytes = proof
                    .proof_bytes
                    .get(2 * E::DEGREE * F::NUM_BYTES..)
                    .ok_or(AkitaError::InvalidProof)?;
                (bytes, Some(SetupClaimAccumulator::from_batch(0, batch)))
            }
            _ => return Err(AkitaError::InvalidProof),
        };
        drop(profiles_span);
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(r_z.to_vec(), vec![v_z], cm_z)?,
            PolynomialGroupClaims::new(r_aux.to_vec(), vec![v_aux], cm_aux)?,
        ])?;
        let statement = GroupBatchStatement::new(self.selection, claims)?;
        self.verifier.batched_verify(
            proof_bytes,
            session_tag,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(accumulator.as_mut()),
        )
    }
}

impl<Cfg: CommitmentConfig> CompletionZWidth for AkitaCompletionVerifier<Cfg> {
    fn completion_z_width(&self) -> Option<u32> {
        Some(self.z_width)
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

    fn tail_matrix_mode(&self) -> TailMatrixMode {
        self.mode
    }

    fn tail_polynomial(
        &self,
        setup: &AkitaExpandedSetup<F>,
    ) -> Result<Option<SetupPolynomialId>, AkitaError> {
        let TailMatrixMode::Offload { prefix_len, .. } = self.mode else {
            return Ok(None);
        };
        let polynomial = SetupPolynomialId::new::<F, E>(setup, prefix_len)?;
        polynomial.validate::<F, E>(self.verifier.setup().expanded())?;
        Ok(Some(polynomial))
    }

    fn tail_values(&self, proof: &Self::OpeningProof) -> Result<[E; 2], AkitaError> {
        let mut bytes = proof.proof_bytes.as_slice();
        let mut read = || {
            let (value, rest) = bytes
                .split_at_checked(E::DEGREE * F::NUM_BYTES)
                .ok_or(AkitaError::InvalidProof)?;
            bytes = rest;
            let bases = value
                .chunks_exact(F::NUM_BYTES)
                .map(|chunk| F::from_bytes_le_checked(chunk).ok_or(AkitaError::InvalidProof))
                .collect::<Result<Vec<_>, _>>()?;
            Ok::<_, AkitaError>(E::from_base_slice(&bases))
        };
        Ok([read()?, read()?])
    }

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
        self.verify_groups(
            &cm_z,
            &cm_aux,
            r_z,
            v_z,
            r_aux,
            v_aux,
            proof,
            None,
            session_tag,
        )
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
                Option<SetupBatchStatement<E>>,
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
                  batch: Option<SetupBatchStatement<E>>,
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
                    batch,
                    tag,
                )
            },
        )
    }
}
