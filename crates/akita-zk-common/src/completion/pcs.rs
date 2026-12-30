use super::TailMatrixMode;
use crate::sumcheck::FusedSumcheckVerification;
use akita_algebra::{CanonicalEncoding, Field};
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress, Valid, Validate};
use akita_types::{
    setup_claims::{SetupBatchStatement, SetupPolynomialId},
    AkitaExpandedSetup, CommittedGroup,
};
use alloc::vec::Vec;
use core::fmt::Debug;
use jolt_transcript::Transcript;
use serde::{Deserialize, Serialize};

use akita_config::proof_optimized::{fp128, fp64};

/// Clear completion preset for the auxiliary polynomial, jointly opened with Z.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionAux2;

macro_rules! completion_config {
    ($name:ident, $preset:ty, $family:literal, $bound:literal) => {
        impl akita_config::recursive_commitment::RecursiveScheduleConfig for $name {
            const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str = concat!($family, "_recursive");
        }

        impl CommitmentConfig for $name {
            type Field = <$preset as CommitmentConfig>::Field;
            type ExtField = <$preset as CommitmentConfig>::ExtField;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                <$preset>::RING_DIMENSION_SCHEDULE;
            const IS_ZK: bool = false;

            fn schedule_family_name() -> &'static str {
                $family
            }

            fn decomposition() -> akita_params::DecompositionParams {
                akita_params::DecompositionParams {
                    log_commit_bound: $bound,
                    ..<$preset>::decomposition()
                }
            }

            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
                <$preset>::ring_challenge_config(d)
            }

            fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
                <$preset>::sis_modulus_profile()
            }

            fn inner_basis_range() -> (u32, u32) {
                <$preset>::inner_basis_range()
            }

            fn opening_basis_range() -> (u32, u32) {
                <$preset>::opening_basis_range()
            }

            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                akita_params::sis::CommittedSourceClass::BalancedSignedDigit
            }
        }
    };
}

completion_config!(
    CompletionAux2,
    fp128::DenseBounded,
    "fp128_zk_completion_aux2",
    2
);

/// Q64 auxiliary commitment with a signed two-bit source.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionFp64Aux2;

completion_config!(
    CompletionFp64Aux2,
    fp64::DenseBounded,
    "fp64_zk_completion_aux2",
    2
);

macro_rules! response_presets {
    ($width:ident, $base:ty, $(($preset:ident, $family:literal, $bits:literal)),+ $(,)?) => {
        $(
            #[doc = concat!("Clear completion with a signed ", stringify!($bits), "-bit response.")]
            #[derive(Clone, Copy, Debug, Default)]
            pub struct $preset;

            completion_config!($preset, $base, $family, $bits);

            impl $preset {
                /// Whether both endpoints fit the declared signed source range.
                #[must_use]
                pub fn covers_response_box(l_box: u32) -> bool {
                    Self::committed_source_contract().is_ok_and(|contract| {
                        contract.declared_bounds().1.is_some_and(|max| u128::from(l_box) <= max)
                    })
                }
            }
        )+

        /// Signed width of the narrowest available Z preset for this field covering
        /// `[-l_box, l_box]`, or `None` if the box is too wide.
        #[must_use]
        pub fn $width(l_box: u32) -> Option<u32> {
            $(if $preset::covers_response_box(l_box) {
                return Some($bits);
            })+
            None
        }
    };
}

response_presets!(
    completion_fp64_z_width,
    fp64::DenseBounded,
    (CompletionFp64Z18, "fp64_zk_completion_z18", 18),
    (CompletionFp64Z19, "fp64_zk_completion_z19", 19),
    (CompletionFp64Z20, "fp64_zk_completion_z20", 20),
    (CompletionFp64Z26, "fp64_zk_completion_z26", 26),
);

response_presets!(
    completion_z_width,
    fp128::DenseBounded,
    (CompletionZ19, "fp128_zk_completion_z19", 19),
    (CompletionZ20, "fp128_zk_completion_z20", 20),
    (CompletionZ24, "fp128_zk_completion_z24", 24),
    (CompletionZ25, "fp128_zk_completion_z25", 25),
    (CompletionZ26, "fp128_zk_completion_z26", 26),
    (CompletionZ27, "fp128_zk_completion_z27", 27),
    (CompletionZ28, "fp128_zk_completion_z28", 28),
    (CompletionZ29, "fp128_zk_completion_z29", 29),
    (CompletionZ30, "fp128_zk_completion_z30", 30),
    (CompletionZ31, "fp128_zk_completion_z31", 31),
);

#[cfg(test)]
mod width_tests {
    #[test]
    fn q64_presets_cover_both_endpoints() {
        for (bits, next) in [(18, Some(19)), (19, Some(20)), (20, Some(26)), (26, None)] {
            let edge = 1 << (bits - 1);
            assert_eq!(super::completion_fp64_z_width(edge - 1), Some(bits));
            assert_eq!(super::completion_fp64_z_width(edge), next);
        }
    }

    #[test]
    fn symmetric_box_needs_the_positive_endpoint() {
        assert_eq!(super::completion_z_width(0), Some(19));
        assert_eq!(super::completion_z_width((1 << 18) - 1), Some(19));
        assert_eq!(super::completion_z_width(1 << 18), Some(20));
        assert_eq!(super::completion_z_width((1 << 19) - 1), Some(20));
        assert_eq!(super::completion_z_width(1 << 19), Some(24));
        for bits in 24..=31 {
            let edge = 1 << (bits - 1);
            assert_eq!(super::completion_z_width(edge - 1), Some(bits));
            assert_eq!(
                super::completion_z_width(edge),
                (bits < 31).then_some(bits + 1)
            );
        }
    }

    /// Each box maps to the narrowest width, and that width names the
    /// preset whose committed bound it is, so callers can resolve the
    /// width to a catalog.
    #[test]
    fn each_selected_width_names_the_preset_with_that_bound() {
        use akita_config::CommitmentConfig;
        macro_rules! check {
            ($width:path, $($preset:ident = $bits:literal),+ $(,)?) => {{
                let mut lower = 0;
                $(
                    assert_eq!(super::$preset::decomposition().log_commit_bound, $bits);
                    let edge = 1 << ($bits - 1);
                    for bound in [lower, edge - 1] {
                        assert_eq!($width(bound), Some($bits));
                    }
                    lower = edge;
                )+
                assert_eq!($width(lower), None);
            }};
        }
        check!(
            super::completion_z_width,
            CompletionZ19 = 19,
            CompletionZ20 = 20,
            CompletionZ24 = 24,
            CompletionZ25 = 25,
            CompletionZ26 = 26,
            CompletionZ27 = 27,
            CompletionZ28 = 28,
            CompletionZ29 = 29,
            CompletionZ30 = 30,
            CompletionZ31 = 31,
        );
        check!(
            super::completion_fp64_z_width,
            CompletionFp64Z18 = 18,
            CompletionFp64Z19 = 19,
            CompletionFp64Z20 = 20,
            CompletionFp64Z26 = 26,
        );
    }
}

/// Reports the signed bit width of the `z` group that a completion PCS commits.
///
/// Spec A14 step 1 commits `z` directly, so [`crate::ProfileSetup`] rejects a
/// completion PCS whose width does not cover the response bound
/// `SigmaParams::z_linf_bound`.
pub trait CompletionZWidth {
    /// Signed bit width of the pinned `z` row. Only `()` returns `None`: a
    /// setup over `()` sizes the completion groups and cannot prove or verify.
    fn completion_z_width(&self) -> Option<u32>;
}

impl CompletionZWidth for () {
    fn completion_z_width(&self) -> Option<u32> {
        None
    }
}

/// Verifier-side polynomial commitment scheme interface for Whiteout's clear
/// two-group completion (`Group 0: Z` of `2^{nu_z}`, `Group 1: Aux` of `2^{nu_aux}`).
pub trait CompletionPcsVerifier<F: Field, E: Field = F>: CompletionZWidth {
    /// Serialized completion root commitments `(cm_z, cm_aux)`.
    type Commitment: Clone + Debug + PartialEq + Eq + Serialize + for<'de> Deserialize<'de>;
    /// Serialized unified opening proof for `(Z(r_z), Aux(r_aux))`.
    type OpeningProof: Clone + Debug + PartialEq + Eq + Serialize + for<'de> Deserialize<'de>;

    /// How the completion checks the tail's setup-matrix terms. With
    /// [`TailMatrixMode::Direct`] the verifier evaluates them from the setup
    /// matrices. With [`TailMatrixMode::Offload`] the completion opening
    /// proves them as claims on the setup prefix.
    fn tail_matrix_mode(&self) -> TailMatrixMode {
        TailMatrixMode::Direct
    }

    /// Name the trusted completion prefix in the public tail's setup stream.
    fn tail_polynomial(
        &self,
        _setup: &AkitaExpandedSetup<F>,
    ) -> Result<Option<SetupPolynomialId>, AkitaError> {
        Ok(None)
    }

    /// Decode only the two candidate answers. Acceptance still requires Stage 3.
    fn tail_values(&self, _proof: &Self::OpeningProof) -> Result<[E; 2], AkitaError> {
        Err(AkitaError::InvalidProof)
    }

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
                &FusedSumcheckVerification<E>,
                &Self::OpeningProof,
                Option<SetupBatchStatement<E>>,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'a,
        AkitaError,
    > {
        self.absorb_commitment(commitment, transcript)?;
        Ok(
            move |claims: &FusedSumcheckVerification<E>,
                  proof: &Self::OpeningProof,
                  batch: Option<SetupBatchStatement<E>>,
                  tag: &[u8; 32]| {
                if batch.is_some() {
                    return Err(AkitaError::InvalidProof);
                }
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
        r_z: &[E],
        v_z: E,
        r_aux: &[E],
        v_aux: E,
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
    /// Akita Spongefish NARG bytes. Only an offloaded schedule prepends
    /// two canonical claim-field elements (Z and Aux), with no query bytes.
    pub proof_bytes: Vec<u8>,
}
