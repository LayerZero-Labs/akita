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
