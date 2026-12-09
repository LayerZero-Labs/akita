use super::*;

use akita_config::proof_optimized::fp128::DenseBounded;

/// Clear completion preset for the signed 31-bit response polynomial.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionZ31;

/// Clear completion preset for the signed 30-bit response polynomial.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionZ30;

/// Clear completion preset for the auxiliary polynomial, jointly opened with Z.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionAux2;

macro_rules! completion_config {
    ($name:ident, $family:literal, $bound:literal) => {
        impl CommitmentConfig for $name {
            type Field = <DenseBounded as CommitmentConfig>::Field;
            type ExtField = <DenseBounded as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                DenseBounded::RING_DIMENSION_SCHEDULE;
            const IS_ZK: bool = false;

            fn schedule_family_name() -> &'static str {
                $family
            }

            fn decomposition() -> akita_params::DecompositionParams {
                akita_params::DecompositionParams {
                    log_commit_bound: $bound,
                    ..DenseBounded::decomposition()
                }
            }

            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
                DenseBounded::ring_challenge_config(d)
            }

            fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
                DenseBounded::sis_modulus_profile()
            }

            fn inner_basis_range() -> (u32, u32) {
                DenseBounded::inner_basis_range()
            }

            fn opening_basis_range() -> (u32, u32) {
                DenseBounded::opening_basis_range()
            }

            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                akita_params::sis::CommittedSourceClass::BalancedSignedDigit
            }
        }
    };
}

completion_config!(CompletionZ31, "fp128_zk_completion_z31", 31);
completion_config!(CompletionZ30, "fp128_zk_completion_z30", 30);
completion_config!(CompletionAux2, "fp128_zk_completion_aux2", 2);

impl CompletionZ30 {
    /// Whether the symmetric response box fits the declared commitment range.
    /// A false result requires the wider [`CompletionZ31`] catalog.
    #[must_use]
    pub fn covers_response_box(l_box: u32) -> bool {
        Self::committed_source_contract().is_ok_and(|contract| {
            contract
                .declared_bounds()
                .1
                .is_some_and(|max_positive| u128::from(l_box) <= max_positive)
        })
    }
}

/// Verifier-side polynomial commitment scheme interface for Whiteout's clear
/// two-group completion (`Group 0: Z` of `2^{nu_z}`, `Group 1: Aux` of `2^{nu_aux}`).
pub trait CompletionPcsVerifier<F: Field> {
    /// Serialized completion root commitments `(cm_z, cm_aux)`.
    type Commitment: Clone + Debug + PartialEq + Eq + Serialize + for<'de> Deserialize<'de>;
    /// Serialized unified opening proof for `(Z(r_z), Aux(r_aux))`.
    type OpeningProof: Clone + Debug + PartialEq + Eq + Serialize + for<'de> Deserialize<'de>;

    /// Validate and absorb `(cm_z, cm_aux)` into `transcript` **before** drawing `seed_Pi`.
    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError>;

    /// Absorb the commitment and retain any parsed state until the evaluation points are known.
    #[allow(clippy::type_complexity)]
    fn prepare_opening<'a, T: Transcript>(
        &'a self,
        commitment: &'a Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        transcript: &mut T,
    ) -> Result<
        impl FnOnce(
                &FusedSumcheckVerification<F>,
                &Self::OpeningProof,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'a,
        AkitaError,
    > {
        self.absorb_commitment(commitment, transcript)?;
        Ok(
            move |claims: &FusedSumcheckVerification<F>,
                  proof: &Self::OpeningProof,
                  tag: &[u8; 32]| {
                self.verify_opening(
                    commitment,
                    nu_z,
                    nu_aux,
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

    /// Verify the unified clear opening proof bound to `session_tag` (derived from `transcript`).
    #[allow(clippy::too_many_arguments)]
    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
        proof: &Self::OpeningProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError>;
}

/// Prover-side polynomial commitment scheme interface for Whiteout's clear
/// two-group completion.
#[cfg(feature = "prover")]
pub trait CompletionPcsProver<F: Field>: CompletionPcsVerifier<F> {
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
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
        session_tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError>;
}

/// Canonical serialized Akita commitments for Group 0 (`Z`) and Group 1 (`Aux`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaCompletionCommitment {
    /// Canonical `AkitaSerialize` bytes of Group 0's [`CommittedGroup`] (`Z`).
    pub cm_z_bytes: Vec<u8>,
    /// Canonical `AkitaSerialize` bytes of Group 1's [`CommittedGroup`] (`Aux`).
    pub cm_aux_bytes: Vec<u8>,
}

impl AkitaCompletionCommitment {
    /// Serialize `(cm_z, cm_aux)` into canonical wire bytes.
    pub fn from_groups<F>(
        cm_z: &CommittedGroup<F>,
        cm_aux: &CommittedGroup<F>,
    ) -> Result<Self, AkitaError>
    where
        F: Field + CanonicalEncoding + AkitaSerialize + Valid,
    {
        let mut cm_z_bytes = Vec::new();
        cm_z.serialize_with_mode(&mut cm_z_bytes, Compress::Yes)
            .map_err(|_| AkitaError::InvalidInput("failed to serialize cm_z".into()))?;
        let mut cm_aux_bytes = Vec::new();
        cm_aux
            .serialize_with_mode(&mut cm_aux_bytes, Compress::Yes)
            .map_err(|_| AkitaError::InvalidInput("failed to serialize cm_aux".into()))?;
        Ok(Self {
            cm_z_bytes,
            cm_aux_bytes,
        })
    }

    /// Deserialize and validate `(cm_z, cm_aux)`.
    pub fn to_groups<F>(&self) -> Result<(CommittedGroup<F>, CommittedGroup<F>), AkitaError>
    where
        F: Field + CanonicalEncoding + AkitaSerialize + AkitaDeserialize<Context = ()> + Valid,
    {
        let mut z_slice = self.cm_z_bytes.as_slice();
        let mut aux_slice = self.cm_aux_bytes.as_slice();
        let cm_z = CommittedGroup::<F>::deserialize_with_mode(
            &mut z_slice,
            Compress::Yes,
            Validate::Yes,
            &(),
        )
        .map_err(|_| AkitaError::InvalidProof)?;
        let cm_aux = CommittedGroup::<F>::deserialize_with_mode(
            &mut aux_slice,
            Compress::Yes,
            Validate::Yes,
            &(),
        )
        .map_err(|_| AkitaError::InvalidProof)?;
        if !z_slice.is_empty() || !aux_slice.is_empty() {
            return Err(AkitaError::InvalidProof);
        }
        Ok((cm_z, cm_aux))
    }
}

/// Serialized unified clear Akita multi-group opening proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaCompletionProof {
    /// Raw Akita Spongefish NARG proof bytes for the unified 2-group opening.
    pub proof_bytes: Vec<u8>,
}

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
    fn verify_groups<F>(
        &self,
        cm_z: &CommittedGroup<F>,
        cm_aux: &CommittedGroup<F>,
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
        proof: &AkitaCompletionProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError>
    where
        Cfg: CommitmentConfig<Field = F, ExtField = F>,
        F: Field
            + CanonicalEncoding
            + AkitaSerialize
            + AkitaDeserialize<Context = ()>
            + PseudoMersenne
            + Ring
            + Valid
            + FpExtEncoding<F>
            + ExtField<F>,
    {
        let batch_profiles =
            CommittedGroupBatchProfile::from_profiles(vec![*cm_z.profile(), *cm_aux.profile()])?;
        let selection = self
            .verifier
            .schedules()
            .resolve_profiles(&batch_profiles, 0)?
            .selection();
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

impl<F, Cfg> CompletionPcsVerifier<F> for AkitaCompletionVerifier<Cfg>
where
    Cfg: CommitmentConfig<Field = F, ExtField = F>,
    F: Field
        + CanonicalEncoding
        + AkitaSerialize
        + AkitaDeserialize<Context = ()>
        + PseudoMersenne
        + Ring
        + Valid
        + FpExtEncoding<F>
        + ExtField<F>,
{
    type Commitment = AkitaCompletionCommitment;
    type OpeningProof = AkitaCompletionProof;

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        let (cm_z, cm_aux) = commitment.to_groups::<F>()?;
        transcript.append(cm_z.digest().as_bytes());
        transcript.append(cm_aux.digest().as_bytes());
        Ok(())
    }

    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
        proof: &Self::OpeningProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        if r_z.len() != nu_z || r_aux.len() != nu_aux {
            return Err(AkitaError::InvalidProof);
        }
        let (cm_z, cm_aux) = commitment.to_groups::<F>()?;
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
                &FusedSumcheckVerification<F>,
                &Self::OpeningProof,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'a,
        AkitaError,
    > {
        let (cm_z, cm_aux) = commitment.to_groups::<F>()?;
        transcript.append(cm_z.digest().as_bytes());
        transcript.append(cm_aux.digest().as_bytes());
        Ok(
            move |claims: &FusedSumcheckVerification<F>,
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

/// Real clear Akita multi-group prover + verifier implementing both
/// [`CompletionPcsVerifier`] and [`CompletionPcsProver`] directly on top of
/// [`akita_prover::batched_prove`] and [`AkitaVerifier::batched_verify`].
///
/// Generic over any [`akita_prover::ProverBackend`] `B` and a group-commitment
/// callback `CommitFn` so `akita-whiteout` remains decoupled from concrete CPU
/// or GPU backend crates.
#[cfg(feature = "prover")]
pub struct AkitaCompletionProver<'a, Cfg, B, CommitFn>
where
    Cfg: CommitmentConfig,
    B: akita_prover::ProverBackend<Cfg::Field, Cfg::ExtField>,
{
    verifier: AkitaCompletionVerifier<Cfg>,
    expanded_descriptor: akita_types::AkitaSetupDescriptor,
    schedules: akita_config::TrustedScheduleCatalog<Cfg>,
    backend: &'a B,
    prefixes: &'a akita_prover::SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    commit_fn: CommitFn,
}

#[cfg(feature = "prover")]
impl<'a, Cfg, B, CommitFn> AkitaCompletionProver<'a, Cfg, B, CommitFn>
where
    Cfg: CommitmentConfig,
    B: akita_prover::ProverBackend<Cfg::Field, Cfg::ExtField>,
{
    /// Construct a real clear Akita completion prover/verifier pair.
    pub fn new(
        verifier: Arc<AkitaVerifier<Cfg>>,
        expanded_descriptor: akita_types::AkitaSetupDescriptor,
        schedules: akita_config::TrustedScheduleCatalog<Cfg>,
        backend: &'a B,
        prefixes: &'a akita_prover::SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
        commit_fn: CommitFn,
    ) -> Self {
        Self {
            verifier: AkitaCompletionVerifier::new(verifier),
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
    pub fn as_verifier(&self) -> &AkitaCompletionVerifier<Cfg> {
        &self.verifier
    }
}

#[cfg(feature = "prover")]
impl<F, Cfg, B, CommitFn> CompletionPcsVerifier<F> for AkitaCompletionProver<'_, Cfg, B, CommitFn>
where
    Cfg: CommitmentConfig<Field = F, ExtField = F>,
    F: Field
        + CanonicalEncoding
        + AkitaSerialize
        + AkitaDeserialize<Context = ()>
        + PseudoMersenne
        + Ring
        + Valid
        + FpExtEncoding<F>
        + ExtField<F>,
    B: akita_prover::ProverBackend<F, F>,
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
                &FusedSumcheckVerification<F>,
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
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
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
#[cfg(feature = "prover")]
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

#[cfg(feature = "prover")]
impl<F, Cfg, B, CommitFn> CompletionPcsProver<F> for AkitaCompletionProver<'_, Cfg, B, CommitFn>
where
    Cfg: CommitmentConfig<Field = F, ExtField = F>,
    F: Field
        + CanonicalEncoding
        + AkitaSerialize
        + AkitaDeserialize<Context = ()>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + jolt_field::MulBaseUnreduced<F>
        + PseudoMersenne
        + Ring
        + Valid
        + FpExtEncoding<F>
        + ExtField<F>
        + 'static,
    <F as jolt_field::Unreduced>::Wide: From<F> + jolt_field::AdditiveGroup,
    B: akita_prover::ProverBackend<F, F> + 'static,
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
        r_z: &[F],
        v_z: F,
        r_aux: &[F],
        v_aux: F,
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
