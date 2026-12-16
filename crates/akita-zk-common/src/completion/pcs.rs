use super::*;
use akita_types::{
    setup_claims::{SetupBatchStatement, SetupPolynomialId},
    AkitaExpandedSetup,
};

use akita_config::proof_optimized::{fp128, fp64};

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
    CompletionZ31,
    fp128::DenseBounded,
    "fp128_zk_completion_z31",
    31
);
completion_config!(
    CompletionZ30,
    fp128::DenseBounded,
    "fp128_zk_completion_z30",
    30
);
completion_config!(
    CompletionAux2,
    fp128::DenseBounded,
    "fp128_zk_completion_aux2",
    2
);

/// Q64 response commitment with a signed 26-bit source.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionFp64Z26;

/// Q64 auxiliary commitment with a signed two-bit source.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompletionFp64Aux2;

completion_config!(
    CompletionFp64Z26,
    fp64::DenseBounded,
    "fp64_zk_completion_z26",
    26
);
completion_config!(
    CompletionFp64Aux2,
    fp64::DenseBounded,
    "fp64_zk_completion_aux2",
    2
);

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

macro_rules! response_presets {
    ($(($preset:ident, $family:literal, $bits:literal)),+ $(,)?) => {
        $(
            #[doc = concat!("Fp128 completion with a signed ", stringify!($bits), "-bit response.")]
            #[derive(Clone, Copy, Debug, Default)]
            pub struct $preset;

            completion_config!($preset, fp128::DenseBounded, $family, $bits);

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

        /// Signed width of the narrowest available fp128 Z preset covering
        /// `[-l_box, l_box]`, or `None` if even CompletionZ31 is too narrow.
        #[must_use]
        pub fn completion_z_width(l_box: u32) -> Option<u32> {
            $(if $preset::covers_response_box(l_box) {
                return Some($bits);
            })+
            if CompletionZ30::covers_response_box(l_box) {
                return Some(30);
            }
            CompletionZ31::committed_source_contract().ok()?
                .declared_bounds().1.filter(|&max| u128::from(l_box) <= max).map(|_| 31)
        }
    };
}

response_presets!(
    (CompletionZ24, "fp128_zk_completion_z24", 24),
    (CompletionZ25, "fp128_zk_completion_z25", 25),
    (CompletionZ26, "fp128_zk_completion_z26", 26),
    (CompletionZ27, "fp128_zk_completion_z27", 27),
    (CompletionZ28, "fp128_zk_completion_z28", 28),
    (CompletionZ29, "fp128_zk_completion_z29", 29),
);

/// Macro defining transport response completion presets with
/// `inner_basis_range` pinned so the root digit box satisfies the admission condition
/// `3520 * balanced_digit_abs_max(log_basis, num_digits) <= sigma_binding_radius(7)`.
/// The cap is an additional, conservative filter on the catalog row, not a bound
/// on the extracted response (see `check_transport_z_schedule_binding`).
macro_rules! transport_response_presets {
    ($(($preset:ident, $family:literal, $bits:literal, $min_lb:literal, $max_lb:literal)),+ $(,)?) => {
        $(
            #[doc = concat!(
                "S1-certified fp128 transport completion with a signed ",
                stringify!($bits),
                "-bit response and inner log-basis pinned to ",
                stringify!($min_lb),
                "..=",
                stringify!($max_lb),
                "."
            )]
            #[derive(Clone, Copy, Debug, Default)]
            pub struct $preset;

            impl akita_config::recursive_commitment::RecursiveScheduleConfig for $preset {
                const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str = concat!($family, "_recursive");
            }

            impl CommitmentConfig for $preset {
                type Field = <fp128::DenseBounded as CommitmentConfig>::Field;
                type ExtField = <fp128::DenseBounded as CommitmentConfig>::ExtField;

                const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                    fp128::DenseBounded::RING_DIMENSION_SCHEDULE;
                const IS_ZK: bool = false;

                fn schedule_family_name() -> &'static str {
                    $family
                }

                fn decomposition() -> akita_params::DecompositionParams {
                    akita_params::DecompositionParams {
                        log_commit_bound: $bits,
                        ..fp128::DenseBounded::decomposition()
                    }
                }

                fn ring_challenge_config(
                    d: usize,
                ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
                    fp128::DenseBounded::ring_challenge_config(d)
                }

                fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
                    fp128::DenseBounded::sis_modulus_profile()
                }

                fn inner_basis_range() -> (u32, u32) {
                    ($min_lb, $max_lb)
                }

                fn opening_basis_range() -> (u32, u32) {
                    fp128::DenseBounded::opening_basis_range()
                }

                fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                    akita_params::sis::CommittedSourceClass::BalancedSignedDigit
                }
            }

            impl $preset {
                /// Whether both endpoints `[-l_box, l_box]` fit the declared signed source range.
                #[must_use]
                pub fn covers_response_box(l_box: u32) -> bool {
                    Self::committed_source_contract().is_ok_and(|contract| {
                        contract
                            .declared_bounds()
                            .1
                            .is_some_and(|max| u128::from(l_box) <= max)
                    })
                }
            }
        )+

        /// Signed width of the narrowest S1-certified transport Z preset covering
        /// `[-l_box, l_box]`, or `None` if `l_box` exceeds `CompletionZ23Transport`.
        #[must_use]
        pub fn transport_completion_z_width(l_box: u32) -> Option<u32> {
            $(if $preset::covers_response_box(l_box) {
                return Some($bits);
            })+
            None
        }
    };
}

transport_response_presets!(
    (
        CompletionZ20Transport,
        "fp128_zk_completion_z20_transport",
        20,
        6,
        8
    ),
    (
        CompletionZ21Transport,
        "fp128_zk_completion_z21_transport",
        21,
        8,
        8
    ),
    (
        CompletionZ23Transport,
        "fp128_zk_completion_z23_transport",
        23,
        8,
        8
    ),
);

/// Digit-box admission check: verify that a planned Z schedule's root
/// decomposition `(log_basis, num_digits)` keeps
/// `weak_opening_factor * B_cert <= sigma_binding_radius(D)`.
/// This is an additional, conservative condition on the selected catalog row.
/// It is not a bound on the extracted response and not a step of the soundness
/// argument: the verifier enforces the exact Euclidean bound on the response,
/// and tail-matrix binding at that radius is certified at setup against the
/// Euclidean table (`backend/setup.rs`).
pub fn check_transport_z_schedule_binding(
    config: &akita_params::zk::AkitaZkConfig,
    inner_log_basis: u32,
    inner_num_digits: usize,
) -> Result<(), AkitaError> {
    let cert_box = akita_params::sis::balanced_digit_abs_max(inner_log_basis, inner_num_digits);
    if !config.admits_certified_response_box(cert_box) {
        return Err(AkitaError::InvalidSetup(format!(
            "transport Z schedule (lb={inner_log_basis}, n={inner_num_digits}) certified box {cert_box} exceeds S1 limit {}",
            config.max_certified_response_box()
        )));
    }
    Ok(())
}

/// Largest certified response box a `TransportMod5` verifier accepts:
/// `floor(sigma_binding_radius(7) / 3520)`.
///
/// `SigmaParams` does not carry `response_digits`, so the verifier uses the
/// `D = 7` radius for every configuration. `sigma_binding_radius(8)` is
/// larger, so the cap is conservative for `D = 8` (review F19, finding F19-1).
pub fn transport_max_certified_response_box() -> Result<u128, AkitaError> {
    let mode = akita_params::zk::SigmaSamplerMode::TransportMod5;
    let radius = akita_params::sis::sigma_binding_radius(7).ok_or_else(|| {
        AkitaError::InvalidSetup("missing sigma binding radius for seven digits".into())
    })?;
    Ok(radius / u128::from(mode.weak_opening_factor()))
}

#[cfg(test)]
mod width_tests {
    #[test]
    fn symmetric_box_needs_the_positive_endpoint() {
        assert_eq!(super::completion_z_width(0), Some(24));
        for bits in 24..=31 {
            let edge = 1 << (bits - 1);
            assert_eq!(super::completion_z_width(edge - 1), Some(bits));
            assert_eq!(
                super::completion_z_width(edge),
                (bits < 31).then_some(bits + 1)
            );
        }
    }

    #[test]
    fn transport_presets_satisfy_s1_certified_box_across_entire_basis_range() {
        use akita_config::CommitmentConfig;
        use akita_params::sis::num_digits_for_bound;
        use akita_params::zk::{AkitaZkConfig, SigmaSamplerMode};

        let cfg = AkitaZkConfig::new_with_sampler(3, 7, 32, 256, SigmaSamplerMode::TransportMod5)
            .unwrap();
        assert_eq!(super::transport_completion_z_width(379_036), Some(20));
        assert_eq!(super::transport_completion_z_width(740_396), Some(21));
        assert_eq!(super::transport_completion_z_width(4_194_303), Some(23));
        assert_eq!(super::transport_completion_z_width(4_194_304), None);

        for (log_bound, (min_lb, max_lb)) in [
            (20u32, super::CompletionZ20Transport::inner_basis_range()),
            (21u32, super::CompletionZ21Transport::inner_basis_range()),
            (23u32, super::CompletionZ23Transport::inner_basis_range()),
        ] {
            for lb in min_lb..=max_lb {
                // Signature is (log_bound, field_bits, log_basis); F19 fixed the argument order.
                let n = num_digits_for_bound(log_bound, 128, lb);
                super::check_transport_z_schedule_binding(&cfg, lb, n)
                    .expect("pinned transport inner_basis_range must pass S1");
            }
        }
        // Z24 at lb=8 (n=4) and lb=4 (n=7) both fail S1.
        assert!(super::check_transport_z_schedule_binding(&cfg, 8, 4).is_err());
        assert!(super::check_transport_z_schedule_binding(&cfg, 4, 7).is_err());
    }
}

/// Verifier-side polynomial commitment scheme interface for Whiteout's clear
/// two-group completion (`Group 0: Z` of `2^{nu_z}`, `Group 1: Aux` of `2^{nu_aux}`).
pub trait CompletionPcsVerifier<F: Field, E: Field = F> {
    /// Serialized completion root commitments `(cm_z, cm_aux)`.
    type Commitment: Clone + Debug + PartialEq + Eq + Serialize + for<'de> Deserialize<'de>;
    /// Serialized unified opening proof for `(Z(r_z), Aux(r_aux))`.
    type OpeningProof: Clone + Debug + PartialEq + Eq + Serialize + for<'de> Deserialize<'de>;

    /// Trusted completion choice to bind when computing the Whiteout tail digest.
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

    /// Certified balanced-digit box `B_cert` of the committed response
    /// polynomial (Group 0, `Z`): `balanced_digit_abs_max` of the root inner
    /// decomposition named by the commitment's own profile.
    ///
    /// The value is only meaningful together with a successful opening
    /// verification, which matches that profile against a trusted schedule
    /// row. `SigmaSamplerMode::TransportMod5` verification requires it
    /// (review F19, finding F19-1) and the default fails closed, so a
    /// completion PCS that does not implement it cannot accept a transport proof.
    fn certified_response_box(&self, _commitment: &Self::Commitment) -> Result<u128, AkitaError> {
        Err(AkitaError::InvalidSetup(
            "completion PCS does not certify a response box".into(),
        ))
    }

    /// Maximum certified balanced-digit box `B_cert` across all Group 0 (`Z`)
    /// schedule rows admitted by this verifier at setup time.
    ///
    /// Enforced by [`crate::backend::ProfileSetup::new`] when
    /// `SigmaSamplerMode::TransportMod5` is active so a stock Z24..Z31 verifier
    /// fails closed at setup rather than waiting for verification. Defaults to
    /// failing closed.
    fn certified_setup_response_box(&self) -> Result<u128, AkitaError> {
        Err(AkitaError::InvalidSetup(
            "completion PCS does not certify a setup response box".into(),
        ))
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

/// Fail-closed placeholder implementation for `()`, used only by `Rej1` shape-only
/// setup construction (never admits a `TransportMod5` setup or verifies an opening).
impl<F: Field, E: Field> CompletionPcsVerifier<F, E> for () {
    type Commitment = ();
    type OpeningProof = ();

    fn absorb_commitment<T: Transcript>(
        &self,
        _commitment: &Self::Commitment,
        _transcript: &mut T,
    ) -> Result<(), AkitaError> {
        Err(AkitaError::InvalidSetup(
            "unit placeholder PCS cannot absorb commitments".into(),
        ))
    }

    fn verify_opening(
        &self,
        _commitment: &Self::Commitment,
        _nu_z: usize,
        _nu_aux: usize,
        _r_z: &[E],
        _v_z: E,
        _r_aux: &[E],
        _v_aux: E,
        _proof: &Self::OpeningProof,
        _session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        Err(AkitaError::InvalidSetup(
            "unit placeholder PCS cannot verify openings".into(),
        ))
    }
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
