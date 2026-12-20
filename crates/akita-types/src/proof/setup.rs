//! Shared setup data shapes for Akita prover and verifier APIs.

use super::setup_prefix::SetupPrefixVerifierRegistry;
use akita_error::AkitaError;
use akita_params::{FlatMatrix, SetupPrefixSlotId};
use akita_serialization::{
    AkitaDeserialize, AkitaSerialize, Compress, SerializationError, TrustedBytes, Valid, Validate,
};
#[allow(unused_imports)]
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use rand_core::{CryptoRng, RngCore};
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::{Shake128, Shake256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Arc;

mod keccak_simd;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub use keccak_simd::paired::PairedFieldPages;
mod range;
pub use range::{check_public_matrix_prefix, derive_public_matrix_range};
mod small_modulus;
pub use small_modulus::{small_modulus_field_element, SmallModulusMatrix};

/// Versioned derivation algorithm for the public field stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicMatrixDerivation {
    /// Fixed 4096-field-element SHAKE256 pages with exact field sampling.
    Shake256PagedV1,
    /// Fixed 4096-field-element SHAKE128 pages with exact field sampling.
    Shake128PagedV1,
}

impl PublicMatrixDerivation {
    fn field_domain(self) -> &'static [u8] {
        match self {
            Self::Shake256PagedV1 => b"akita/commitment/public-field-stream",
            Self::Shake128PagedV1 => b"akita/commitment/public-field-stream/shake128",
        }
    }

    fn field_tag(self) -> &'static [u8] {
        match self {
            Self::Shake256PagedV1 => b"shake256-paged-v1",
            Self::Shake128PagedV1 => b"shake128-paged-v1",
        }
    }

    pub(crate) fn residue_domain(self) -> &'static [u8] {
        match self {
            Self::Shake256PagedV1 => b"akita/commitment/small-modulus-residue-stream",
            Self::Shake128PagedV1 => {
                b"akita/commitment/small-modulus-residue-stream/wide-v1/shake128"
            }
        }
    }

    fn residue_tag(self) -> &'static [u8] {
        match self {
            Self::Shake256PagedV1 => b"shake256-paged-v2",
            Self::Shake128PagedV1 => b"shake128-paged-v2",
        }
    }

    pub(crate) fn wide(self) -> bool {
        matches!(self, Self::Shake128PagedV1)
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Shake256PagedV1 => 1,
            Self::Shake128PagedV1 => 2,
        }
    }

    fn from_tag(tag: u8) -> Result<Self, AkitaError> {
        match tag {
            1 => Ok(Self::Shake256PagedV1),
            2 => Ok(Self::Shake128PagedV1),
            _ => Err(AkitaError::InvalidSetup(format!(
                "unsupported public matrix derivation tag {tag}"
            ))),
        }
    }

    /// Number of field elements in one independently derived page.
    #[must_use]
    pub const fn page_field_elements(self) -> usize {
        4096
    }
}

/// Semantic identity of the infinite public field stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AkitaSetupSeed {
    /// Coefficient derivation algorithm.
    pub derivation: PublicMatrixDerivation,
    /// Public entropy absorbed by the derivation algorithm.
    pub seed: [u8; 32],
}

impl AkitaSetupSeed {
    /// Length of the canonical derivation tag and seed encoding.
    pub const CANONICAL_LEN: usize = 33;

    /// SHAKE128 field pages and wide rejection for small-prime matrices.
    #[must_use]
    pub const fn shake128_paged_v1(seed: [u8; 32]) -> Self {
        Self {
            derivation: PublicMatrixDerivation::Shake128PagedV1,
            seed,
        }
    }

    /// SHAKE256 field pages and masked rejection for small-prime matrices.
    #[must_use]
    pub const fn shake256_paged_v1(seed: [u8; 32]) -> Self {
        Self {
            derivation: PublicMatrixDerivation::Shake256PagedV1,
            seed,
        }
    }

    /// Canonical encoding: the derivation tag followed by the 32 seed bytes.
    /// Setup serialization and setup digests use these same bytes.
    #[must_use]
    pub fn to_canonical_bytes(&self) -> [u8; Self::CANONICAL_LEN] {
        let mut bytes = [self.derivation.tag(); Self::CANONICAL_LEN];
        for (byte, seed_byte) in bytes.iter_mut().skip(1).zip(self.seed) {
            *byte = seed_byte;
        }
        bytes
    }

    /// Decode a canonical seed, rejecting unknown derivation tags.
    pub fn from_canonical_bytes(bytes: &[u8; Self::CANONICAL_LEN]) -> Result<Self, AkitaError> {
        let [tag, seed @ ..] = *bytes;
        Ok(Self {
            derivation: PublicMatrixDerivation::from_tag(tag)?,
            seed,
        })
    }
}

impl From<[u8; 32]> for AkitaSetupSeed {
    fn from(seed: [u8; 32]) -> Self {
        Self::shake256_paged_v1(seed)
    }
}

/// Maximum setup matrix field elements accepted by self-describing copying
/// setup deserialization.
///
/// This cap protects generic verifier-facing setup decoding from allocating
/// directly from attacker-controlled seed metadata. It is not a protocol limit
/// on the deterministic public stream. Context-backed decoders should instead
/// enforce an expected shape and caller-supplied resource budget. In-place
/// views ([`AkitaExpandedSetup::borrow_trusted`]) allocate nothing and are
/// bounded by the caller-vouched bytes, so they do not apply it.
pub const MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS: usize = 1 << 26;

/// Seed-only stage for deterministic setup expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AkitaSetupDescriptor {
    /// Provisioning variable bound inherited from setup construction.
    pub max_num_vars: usize,
    /// Provisioning polynomial-count bound inherited from setup construction.
    pub max_num_batched_polys: usize,
    /// Number of materialized public-matrix field elements.
    pub num_field_elements: usize,
    /// Semantic identity of the infinite public field stream.
    pub setup_seed: AkitaSetupSeed,
}

/// Expanded setup stage containing materialized public matrices.
///
/// Base role matrices (A, B, D) are packed row/column prefix views of
/// `shared_matrix`.
///
/// For a streaming verifier setup constructed with
/// [`Self::from_trusted_seed_derived_prefix_streaming_unchecked`],
/// [`Self::shared_matrix`] holds only the materialized leading prefix while
/// [`Self::shared_matrix_capacity`] and `descriptor.num_field_elements` report
/// the full logical capacity served on demand during direct setup scans.
/// Prover backends refuse streaming setups; callers that check materialized
/// length via [`Self::shared_matrix`] also reject prefixes shorter than their
/// required extent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AkitaExpandedSetup<F: Field> {
    /// Setup seed and runtime layout metadata.
    pub descriptor: AkitaSetupDescriptor,
    /// Shared 1D flat backing vector.
    pub shared_matrix: FlatMatrix<F>,
    /// Public matrices of the small-modulus groups this setup serves, one a
    /// key. Each is a function of the setup seed and its key. They are not
    /// serialized: a loaded setup starts without them.
    ///
    /// An entry that was not derived from `descriptor.setup_seed` is inert:
    /// [`AkitaExpandedSetup::small_modulus_matrix`] never returns it.
    pub small_modulus_matrices: Vec<Arc<SmallModulusMatrix<F>>>,
    /// Total logical capacity of the shared setup stream when entries above
    /// `shared_matrix.num_field_elements()` are derived on the fly during the
    /// root direct scan instead of materialized in memory. `None` for ordinary
    /// fully materialized setups.
    streaming_shared_capacity: Option<usize>,
}

/// Verifier setup artifact derived from prover setup.
///
/// Semantic state is immutable so clones can safely share prepared matrix
/// caches. To replace a setup, construct a new value with [`Self::from_parts`].
///
/// ```compile_fail
/// use akita_types::AkitaVerifierSetup;
/// use jolt_field::Prime32Offset99;
/// fn replace(setup: &mut AkitaVerifierSetup<Prime32Offset99>,
///            other: AkitaVerifierSetup<Prime32Offset99>) {
///     setup.expanded = other.expanded;
/// }
/// ```
///
/// ```compile_fail
/// use akita_types::AkitaVerifierSetup;
/// use jolt_field::Prime32Offset99;
/// fn replace(setup: &mut AkitaVerifierSetup<Prime32Offset99>,
///            other: AkitaVerifierSetup<Prime32Offset99>) {
///     setup.prefix_slots = other.prefix_slots;
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AkitaVerifierSetup<F: Field> {
    /// Expanded matrix stage used for verification.
    expanded: Arc<AkitaExpandedSetup<F>>,
    /// Public setup-prefix commitment metadata for setup-claim offloading.
    prefix_slots: SetupPrefixVerifierRegistry<F>,
    /// Trusted installation identities for separately scoped prefix streams.
    prefix_contexts: BTreeMap<SetupPrefixSlotId, Vec<u8>>,
}

impl<F: Field> AkitaVerifierSetup<F> {
    /// Borrow the immutable expanded matrix stage.
    pub fn expanded(&self) -> &Arc<AkitaExpandedSetup<F>> {
        &self.expanded
    }

    /// Borrow the public setup-prefix commitment metadata.
    pub fn prefix_slots(&self) -> &SetupPrefixVerifierRegistry<F> {
        &self.prefix_slots
    }

    /// Extension seam: preserve a trusted prefix's transient stream identity.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    ///
    /// Installation has the same trust boundary as [`Self::from_parts`]: the
    /// caller authenticates both the prefix commitment and its context. Context
    /// bytes must be nonempty and at most 256 KiB, and the slot must exist.
    /// Contexts survive cloning. A setup carrying a context cannot be serialized;
    /// prepare its scoped prefixes again after loading the ordinary setup.
    pub fn with_prefix_context(
        mut self,
        id: SetupPrefixSlotId,
        context: Vec<u8>,
    ) -> Result<Self, AkitaError> {
        if self.prefix_slots.get(&id).is_none()
            || context.is_empty()
            || context.len() > (1 << 18)
            || self.prefix_contexts.contains_key(&id)
        {
            return Err(AkitaError::InvalidInput(
                "prefix context requires an existing unscoped slot and 1..=262144 bytes".into(),
            ));
        }
        self.prefix_contexts.insert(id, context);
        Ok(self)
    }

    /// Extension seam: refuse an encoding that would drop scoped prefix identities.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    ///
    /// Every encoder of this setup calls this before writing, including one
    /// that writes the matrix and prefix registry as separate fields.
    pub fn ensure_no_prefix_contexts(&self) -> Result<(), SerializationError> {
        if self.prefix_contexts.is_empty() {
            return Ok(());
        }
        Err(SerializationError::InvalidData(
            "verifier setup has transient prefix contexts; prepare scoped prefixes again after loading the ordinary setup".into(),
        ))
    }

    /// Extension seam: inspect the trusted identity installed for a scoped prefix.
    /// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
    pub fn prefix_context(&self, id: &SetupPrefixSlotId) -> Option<&[u8]> {
        self.prefix_contexts.get(id).map(Vec::as_slice)
    }

    /// Construct verifier setup state from expanded setup and structurally checked prefix metadata.
    ///
    /// This constructor binds the registry to the public matrix identity. It
    /// does not prove that each stored prefix commitment was derived from that
    /// matrix. Callers loading external registries must establish that
    /// provenance at their setup-installation boundary.
    ///
    /// # Errors
    ///
    /// Returns an error if the registry names another setup seed than the
    /// expanded setup, or if the expanded setup holds a small-modulus matrix
    /// that records another setup seed than the expanded setup's.
    pub fn from_parts(
        expanded: Arc<AkitaExpandedSetup<F>>,
        prefix_slots: SetupPrefixVerifierRegistry<F>,
    ) -> Result<Self, AkitaError> {
        if prefix_slots.setup_seed() != &expanded.descriptor.setup_seed {
            return Err(AkitaError::InvalidSetup(
                "setup-prefix registry belongs to a different public matrix".to_string(),
            ));
        }
        if expanded
            .small_modulus_matrices
            .iter()
            .any(|matrix| matrix.seed() != &expanded.descriptor.setup_seed)
        {
            return Err(AkitaError::InvalidSetup(
                "setup small-modulus matrix belongs to a different setup seed".to_string(),
            ));
        }
        Ok(Self {
            expanded,
            prefix_slots,
            prefix_contexts: BTreeMap::new(),
        })
    }
}

impl<F: Field> AkitaExpandedSetup<F> {
    /// Build an expanded setup from a trusted matrix the caller has already
    /// derived from `descriptor.setup_seed`.
    ///
    /// This constructor deliberately does not rederive or validate the matrix. Use
    /// [`Self::from_verified_parts`] for untrusted serialized setup bytes.
    #[must_use]
    pub fn from_trusted_seed_derived_parts_unchecked(
        descriptor: AkitaSetupDescriptor,
        shared_matrix: FlatMatrix<F>,
    ) -> Self {
        Self {
            descriptor,
            shared_matrix,
            small_modulus_matrices: Vec::new(),
            streaming_shared_capacity: None,
        }
    }

    /// Build a verifier-side expanded setup that materializes only a trusted
    /// seed-derived prefix of `shared_matrix` (`1..=descriptor.num_field_elements`)
    /// and derives any upper tail on demand during direct setup scans.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] if the prefix is empty or longer
    /// than `descriptor.num_field_elements`.
    pub fn from_trusted_seed_derived_prefix_streaming_unchecked(
        descriptor: AkitaSetupDescriptor,
        shared_matrix_prefix: FlatMatrix<F>,
    ) -> Result<Self, AkitaError> {
        let prefix_len = shared_matrix_prefix.num_field_elements();
        if prefix_len == 0 || prefix_len > descriptor.num_field_elements {
            return Err(AkitaError::InvalidSetup(
                "streaming setup shared prefix must be nonempty and fit within descriptor capacity"
                    .into(),
            ));
        }
        Ok(Self {
            streaming_shared_capacity: Some(descriptor.num_field_elements),
            descriptor,
            shared_matrix: shared_matrix_prefix,
            small_modulus_matrices: Vec::new(),
        })
    }

    /// Setup seed and runtime layout metadata.
    #[must_use]
    pub fn descriptor(&self) -> &AkitaSetupDescriptor {
        &self.descriptor
    }

    /// Shared coefficient-form matrix backing all setup roles (or its
    /// materialized prefix for a streaming verifier setup).
    #[must_use]
    pub fn shared_matrix(&self) -> &FlatMatrix<F> {
        &self.shared_matrix
    }

    /// Total base-field capacity served by this setup's shared matrix,
    /// including any streaming tail above [`Self::shared_matrix`].
    #[must_use]
    pub fn shared_matrix_capacity(&self) -> usize {
        self.streaming_shared_capacity
            .unwrap_or_else(|| self.shared_matrix.num_field_elements())
    }

    /// Whether entries above [`Self::shared_matrix`] up to
    /// [`Self::shared_matrix_capacity`] are derived on the fly during scans.
    #[must_use]
    pub fn is_streaming_shared(&self) -> bool {
        self.streaming_shared_capacity.is_some()
    }
}

impl<F> AkitaExpandedSetup<F>
where
    F: Field + CanonicalEncoding,
{
    /// Materialize exactly `num_field_elements` from the public stream without
    /// provisioning a PCS schedule. The descriptor uses zero variables and one
    /// polynomial; consumers supply their own matrix geometry.
    ///
    /// Returns an error for an empty stream, an unsupported field modulus, or
    /// an allocation failure.
    pub fn derive_stream(
        seed: AkitaSetupSeed,
        num_field_elements: usize,
    ) -> Result<Self, AkitaError> {
        if num_field_elements == 0 {
            return Err(AkitaError::InvalidSetup(
                "setup stream must contain at least one field element".into(),
            ));
        }
        akita_params::field_modulus_be_bytes::<F>()?;
        let mut data = Vec::new();
        data.try_reserve_exact(num_field_elements)
            .map_err(|error| {
                AkitaError::InvalidSetup(format!(
                    "cannot allocate {num_field_elements} field elements: {error}"
                ))
            })?;
        data.resize(num_field_elements, F::zero());
        derive_public_matrix_range(0, &mut data, &seed)?;
        Ok(Self::from_trusted_seed_derived_parts_unchecked(
            AkitaSetupDescriptor {
                max_num_vars: 0,
                max_num_batched_polys: 1,
                num_field_elements,
                setup_seed: seed,
            },
            FlatMatrix::from_flat_data(data),
        ))
    }
}

impl<F> AkitaExpandedSetup<F>
where
    F: Field + CanonicalEncoding + Valid,
{
    /// Build an expanded setup from untrusted parts and verify the materialized
    /// matrix against the public seed.
    ///
    /// # Errors
    ///
    /// Returns a serialization error if the seed/matrix shape is malformed or
    /// the matrix was not deterministically derived from the seed.
    pub fn from_verified_parts(
        descriptor: AkitaSetupDescriptor,
        shared_matrix: FlatMatrix<F>,
    ) -> Result<Self, SerializationError> {
        let out = Self {
            descriptor,
            shared_matrix,
            small_modulus_matrices: Vec::new(),
            streaming_shared_capacity: None,
        };
        out.check()?;
        Ok(out)
    }
}

impl<F: Field + CanonicalEncoding> AkitaExpandedSetup<F> {
    /// Replace this setup's small-modulus matrices by the matrices of `keys`,
    /// each derived here from the setup seed.
    ///
    /// Matrices the setup already holds are discarded, not reused, so the
    /// result never carries a matrix that this call did not derive. Repeated
    /// keys are derived once.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see
    /// [`SmallModulusMatrix::derive`].
    pub fn with_small_modulus_matrices(
        mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<Self, AkitaError> {
        self.set_small_modulus_matrices(keys)?;
        Ok(self)
    }

    /// In-place form of [`Self::with_small_modulus_matrices`]. On an error
    /// the matrices the setup held are kept.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see
    /// [`SmallModulusMatrix::derive`].
    pub fn set_small_modulus_matrices(
        &mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<(), AkitaError> {
        let mut matrices: Vec<Arc<SmallModulusMatrix<F>>> = Vec::new();
        for key in keys {
            if matrices.iter().any(|matrix| matrix.key() == *key) {
                continue;
            }
            matrices.push(Arc::new(SmallModulusMatrix::derive(
                &self.descriptor.setup_seed,
                *key,
            )?));
        }
        self.small_modulus_matrices = matrices;
        Ok(())
    }

    /// Replace this setup's small-modulus matrices for verification only.
    /// This stores just the centered words and
    /// leaves the field buffer empty. Repeated keys are derived once.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see
    /// [`SmallModulusMatrix::derive_centered_only`].
    pub fn with_centered_small_modulus_matrices(
        mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<Self, AkitaError> {
        self.set_centered_small_modulus_matrices(keys)?;
        Ok(self)
    }

    /// In-place form of [`Self::with_centered_small_modulus_matrices`]. On an
    /// error the matrices the setup held are kept.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see
    /// [`SmallModulusMatrix::derive_centered_only`].
    pub fn set_centered_small_modulus_matrices(
        &mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<(), AkitaError> {
        let mut matrices: Vec<Arc<SmallModulusMatrix<F>>> = Vec::new();
        for key in keys {
            if matrices.iter().any(|matrix| matrix.key() == *key) {
                continue;
            }
            matrices.push(Arc::new(SmallModulusMatrix::derive_centered_only(
                &self.descriptor.setup_seed,
                *key,
            )?));
        }
        self.small_modulus_matrices = matrices;
        Ok(())
    }

    /// Replace this setup's small-modulus matrices by zero-allocation streaming
    /// descriptors for `keys`, deriving pages on the fly during verification.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see [`SmallModulusMatrix::deferred`].
    pub fn with_streaming_small_modulus_matrices(
        mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<Self, AkitaError> {
        self.set_streaming_small_modulus_matrices(keys)?;
        Ok(self)
    }

    /// In-place form of [`Self::with_streaming_small_modulus_matrices`].
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see [`SmallModulusMatrix::deferred`].
    pub fn set_streaming_small_modulus_matrices(
        &mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<(), AkitaError> {
        let mut matrices: Vec<Arc<SmallModulusMatrix<F>>> = Vec::new();
        for key in keys {
            if matrices.iter().any(|matrix| matrix.key() == *key) {
                continue;
            }
            matrices.push(Arc::new(SmallModulusMatrix::deferred(
                &self.descriptor.setup_seed,
                *key,
            )?));
        }
        self.small_modulus_matrices = matrices;
        Ok(())
    }
}

impl<F: Field> AkitaExpandedSetup<F> {
    /// The matrix of `key` derived from this setup's seed, if this setup
    /// holds it.
    ///
    /// A held matrix is returned only if it has the key `key` and records
    /// `descriptor.setup_seed` under the library's domain label (see
    /// [`SmallModulusMatrix::is_derived_from`]). A matrix of the same key
    /// that records another seed or another label is passed over, so the
    /// result is `None` when the setup holds no other matrix of that key.
    ///
    /// Nothing is derived here: a prover or verifier whose layout names a key
    /// the setup lacks must refuse the layout.
    #[must_use]
    pub fn small_modulus_matrix(
        &self,
        key: &akita_params::sis::SmallModulusMatrixKey,
    ) -> Option<&SmallModulusMatrix<F>> {
        self.small_modulus_matrices
            .iter()
            .map(Arc::as_ref)
            .find(|matrix| {
                matrix.key() == *key && matrix.is_derived_from(&self.descriptor.setup_seed)
            })
    }
}

impl<F: Field + CanonicalEncoding> AkitaVerifierSetup<F> {
    /// Give this verifier setup the small-modulus matrices of `keys`, each
    /// derived here from the setup seed.
    ///
    /// Any matrix inherited from the setup this one was built from is
    /// discarded first. The expanded stage is copied when it is shared.
    ///
    /// Keeps both centered and field entries so callers that also hand
    /// [`Self::expanded`] to a prover backend keep working; verify-only
    /// callers can use [`Self::with_centered_small_modulus_matrices`].
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see
    /// [`SmallModulusMatrix::derive`].
    pub fn with_small_modulus_matrices(
        mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<Self, AkitaError> {
        let expanded = Arc::try_unwrap(self.expanded).unwrap_or_else(|shared| (*shared).clone());
        self.expanded = Arc::new(expanded.with_small_modulus_matrices(keys)?);
        Ok(self)
    }

    /// Give this verifier setup compact small-modulus matrices of `keys`.
    /// Only centered words are stored. The scan
    /// lifts them to field elements on demand.
    ///
    /// Any matrix inherited from the setup this one was built from is
    /// discarded first. The expanded stage is copied when it is shared.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see
    /// [`SmallModulusMatrix::derive_centered_only`].
    pub fn with_centered_small_modulus_matrices(
        mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<Self, AkitaError> {
        let expanded = Arc::try_unwrap(self.expanded).unwrap_or_else(|shared| (*shared).clone());
        self.expanded = Arc::new(expanded.with_centered_small_modulus_matrices(keys)?);
        Ok(self)
    }

    /// Give this verifier setup zero-allocation streaming small-modulus
    /// descriptors for `keys` so the root scan derives each page batch on the
    /// fly and discards it after consumption.
    ///
    /// # Errors
    ///
    /// Returns an error if a key is malformed; see [`SmallModulusMatrix::deferred`].
    pub fn with_streaming_small_modulus_matrices(
        mut self,
        keys: &[akita_params::sis::SmallModulusMatrixKey],
    ) -> Result<Self, AkitaError> {
        let expanded = Arc::try_unwrap(self.expanded).unwrap_or_else(|shared| (*shared).clone());
        self.expanded = Arc::new(expanded.with_streaming_small_modulus_matrices(keys)?);
        Ok(self)
    }
}

/// Fixed public seed for deterministic, reproducible setup.
#[must_use]
pub fn sample_akita_setup_seed() -> AkitaSetupSeed {
    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
    AkitaSetupSeed::shake256_paged_v1(seed)
}

/// Preferred SHAKE page-batch width on the current CPU (`8` for AVX-512F,
/// `4` for AVX2, `3` for AArch64 `sha3`, `1` otherwise).
#[must_use]
pub fn setup_simd_batch_width() -> usize {
    keccak_simd::simd_batch_width()
}

fn public_matrix_prefix_bytes(id: &AkitaSetupSeed, modulus_be: &[u8; 32]) -> Vec<u8> {
    let page_size = id.derivation.page_field_elements();
    let mut prefix = Vec::with_capacity(288);
    keccak_simd::push_len_prefixed(&mut prefix, b"domain", id.derivation.field_domain());
    let derivation_tag = id.derivation.field_tag();
    keccak_simd::push_len_prefixed(&mut prefix, b"derivation", derivation_tag);
    keccak_simd::push_len_prefixed(
        &mut prefix,
        b"page_field_elements",
        &(page_size as u64).to_le_bytes(),
    );
    keccak_simd::push_len_prefixed(&mut prefix, b"seed", &id.seed);
    keccak_simd::push_len_prefixed(&mut prefix, b"field", modulus_be);
    keccak_simd::push_page_prefix(&mut prefix);
    prefix
}

/// Derive consecutive public field-stream pages starting at `start_page` into
/// `out`, using the active SIMD Keccak backend when `out` spans multiple pages.
pub fn derive_public_matrix_pages_into<F: Field + CanonicalEncoding>(
    start_page: usize,
    id: &AkitaSetupSeed,
    out: &mut [F],
) {
    if out.is_empty() {
        return;
    }
    let page_size = id.derivation.page_field_elements();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(paired) = PairedFieldPages::<F>::new(id) {
        for (i, chunk) in out.chunks_mut(2 * page_size).enumerate() {
            paired.fill_pair(start_page + 2 * i, chunk);
        }
        return;
    }
    let batch_width = keccak_simd::simd_batch_width();
    if batch_width > 1 && out.len() > page_size {
        let modulus_be = field_modulus_bytes::<F>();
        let leading_zero_bytes = modulus_be.iter().take_while(|&&b| b == 0).count();
        let canonical_bytes = (32 - leading_zero_bytes).max(4);
        let prefix = public_matrix_prefix_bytes(id, &modulus_be);

        for (batch_idx, chunk) in out.chunks_mut(batch_width * page_size).enumerate() {
            let page_base = start_page + batch_idx * batch_width;
            if !keccak_simd::try_fill_field_pages(
                id.derivation,
                &prefix,
                page_size,
                canonical_bytes,
                page_base,
                chunk,
            ) {
                for (local_page, coeffs) in chunk.chunks_mut(page_size).enumerate() {
                    range::fill_page(id, page_base + local_page, 0, coeffs);
                }
            }
        }
    } else {
        for (local_page, coeffs) in out.chunks_mut(page_size).enumerate() {
            range::fill_page(id, start_page + local_page, 0, coeffs);
        }
    }
}

/// Derive an exact flat prefix of public field elements from a seed.
///
/// The coefficient stream uses the page size owned by the selected derivation
/// policy.
/// Ring dimensions are not absorbed into the XOF and do not affect this
/// derivation. Consumers reshape the returned field prefix into role-specific
/// ring-matrix views. Equal field-length requests therefore derive identical
/// coefficient prefixes for every schedule.
///
/// Each page owns one SHAKE stream and repeated [`Field::random`]
/// calls consume that stream sequentially. Pages may be derived in parallel,
/// while concatenation in page-index order preserves deterministic prefix
/// semantics.
#[tracing::instrument(skip_all, name = "derive_public_matrix_prefix")]
#[must_use]
pub fn derive_public_matrix_prefix<F: Field + CanonicalEncoding>(
    num_field_elements: usize,
    id: &AkitaSetupSeed,
) -> FlatMatrix<F> {
    let mut data = vec![F::zero(); num_field_elements];
    let page_size = id.derivation.page_field_elements();
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(paired) = PairedFieldPages::<F>::new(id) {
        cfg_chunks_mut!(data, 2 * page_size)
            .enumerate()
            .for_each(|(i, chunk)| paired.fill_pair(2 * i, chunk));
        return FlatMatrix::from_flat_data(data);
    }
    let batch_width = keccak_simd::simd_batch_width();
    if batch_width > 1 && num_field_elements > page_size {
        let modulus_be = field_modulus_bytes::<F>();
        let leading_zero_bytes = modulus_be.iter().take_while(|&&b| b == 0).count();
        let canonical_bytes = (32 - leading_zero_bytes).max(4);
        let prefix = public_matrix_prefix_bytes(id, &modulus_be);

        cfg_chunks_mut!(data, batch_width * page_size)
            .enumerate()
            .for_each(|(batch_index, chunk)| {
                let start_page = batch_index * batch_width;
                if !keccak_simd::try_fill_field_pages(
                    id.derivation,
                    &prefix,
                    page_size,
                    canonical_bytes,
                    start_page,
                    chunk,
                ) {
                    for (local_page, coeffs) in chunk.chunks_mut(page_size).enumerate() {
                        range::fill_page(id, start_page + local_page, 0, coeffs);
                    }
                }
            });
    } else {
        cfg_chunks_mut!(data, page_size)
            .enumerate()
            .for_each(|(page_index, coeffs)| {
                range::fill_page(id, page_index, 0, coeffs);
            });
    }

    FlatMatrix::from_flat_data(data)
}

/// Check that a materialized public matrix has exactly the shape declared by
/// `descriptor`.
///
/// # Errors
///
/// Returns an error if either side is structurally malformed or if the matrix
/// field-element count differs from the descriptor.
pub fn validate_public_matrix_shape_matches_seed<F: Field + Valid>(
    shared_matrix: &FlatMatrix<F>,
    descriptor: &AkitaSetupDescriptor,
) -> Result<(), SerializationError> {
    descriptor.check()?;
    shared_matrix.check()?;
    if shared_matrix.num_field_elements() != descriptor.num_field_elements {
        return Err(SerializationError::InvalidData(
            "setup shared_matrix field count does not match setup descriptor".to_string(),
        ));
    }
    Ok(())
}

/// Check that a materialized public matrix is exactly the deterministic matrix
/// derived from `seed`.
///
/// # Errors
///
/// Returns an error if the matrix shape is malformed or if any coefficient
/// differs from the seed-derived public matrix.
pub fn validate_public_matrix_matches_seed<F: Field + CanonicalEncoding + Valid>(
    shared_matrix: &FlatMatrix<F>,
    descriptor: &AkitaSetupDescriptor,
) -> Result<(), SerializationError> {
    validate_public_matrix_shape_matches_seed(shared_matrix, descriptor)?;
    check_public_matrix_prefix(shared_matrix.as_field_slice(), &descriptor.setup_seed).map_err(
        |_| {
            SerializationError::InvalidData(
                "setup shared_matrix does not match public matrix seed".to_string(),
            )
        },
    )
}

/// The page index follows the framed prefix in both streams.
enum SetupSeedXofReader {
    Shake256(<Shake256 as ExtendableOutput>::Reader),
    Shake128(<Shake128 as ExtendableOutput>::Reader),
}

impl SetupSeedXofReader {
    fn new(derivation: PublicMatrixDerivation, prefix: &[u8], page: usize) -> Self {
        fn page_reader<X: Default + Update + ExtendableOutput>(
            prefix: &[u8],
            page: usize,
        ) -> X::Reader {
            let mut xof = X::default();
            xof.update(prefix);
            xof.update(&(page as u64).to_le_bytes());
            xof.finalize_xof()
        }
        match derivation {
            PublicMatrixDerivation::Shake256PagedV1 => {
                Self::Shake256(page_reader::<Shake256>(prefix, page))
            }
            PublicMatrixDerivation::Shake128PagedV1 => {
                Self::Shake128(page_reader::<Shake128>(prefix, page))
            }
        }
    }

    fn read(&mut self, dest: &mut [u8]) {
        match self {
            Self::Shake256(reader) => XofReader::read(reader, dest),
            Self::Shake128(reader) => XofReader::read(reader, dest),
        }
    }
}

struct SetupSeedPageXof {
    reader: SetupSeedXofReader,
}

impl SetupSeedPageXof {
    fn new<F: Field + CanonicalEncoding>(id: &AkitaSetupSeed, page_index: usize) -> Self {
        let prefix = public_matrix_prefix_bytes(id, &field_modulus_bytes::<F>());
        Self {
            reader: SetupSeedXofReader::new(id.derivation, &prefix, page_index),
        }
    }
}

fn field_modulus_bytes<F: Field + CanonicalEncoding>() -> [u8; 32] {
    akita_params::field_modulus_be_bytes::<F>()
        .expect("setup fields must have a modulus of at most 256 bits")
}

impl RngCore for SetupSeedPageXof {
    fn next_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.fill_bytes(&mut buf);
        u32::from_le_bytes(buf)
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.reader.read(dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand_core::Error> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for SetupSeedPageXof {}

impl Valid for PublicMatrixDerivation {
    fn check(&self) -> Result<(), SerializationError> {
        Ok(())
    }
}

impl AkitaSerialize for PublicMatrixDerivation {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.tag().serialize_with_mode(&mut writer, compress)
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        1u8.serialized_size(compress)
    }
}

impl AkitaDeserialize for PublicMatrixDerivation {
    type Context = ();

    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        _ctx: &(),
    ) -> Result<Self, SerializationError> {
        let tag = u8::deserialize_with_mode(&mut reader, compress, validate, &())?;
        Self::from_tag(tag).map_err(|_| {
            SerializationError::InvalidData(format!(
                "unsupported public matrix derivation tag {tag}"
            ))
        })
    }
}

impl Valid for AkitaSetupSeed {
    fn check(&self) -> Result<(), SerializationError> {
        self.derivation.check()
    }
}

impl AkitaSerialize for AkitaSetupSeed {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        _compress: Compress,
    ) -> Result<(), SerializationError> {
        writer.write_all(&self.to_canonical_bytes())?;
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.derivation.serialized_size(compress) + self.seed.len()
    }
}

impl AkitaDeserialize for AkitaSetupSeed {
    type Context = ();

    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        _ctx: &(),
    ) -> Result<Self, SerializationError> {
        let derivation =
            PublicMatrixDerivation::deserialize_with_mode(&mut reader, compress, validate, &())?;
        let mut seed = [0u8; 32];
        reader.read_exact(&mut seed)?;
        let out = Self { derivation, seed };
        if matches!(validate, Validate::Yes) {
            out.check()?;
        }
        Ok(out)
    }
}

impl Valid for AkitaSetupDescriptor {
    fn check(&self) -> Result<(), SerializationError> {
        if self.max_num_batched_polys == 0 {
            return Err(SerializationError::InvalidData(
                "setup descriptor max_num_batched_polys must be at least 1".to_string(),
            ));
        }
        if self.num_field_elements == 0 {
            return Err(SerializationError::InvalidData(
                "setup descriptor num_field_elements must be non-zero".to_string(),
            ));
        }
        self.setup_seed.check()?;
        Ok(())
    }
}

impl AkitaSerialize for AkitaSetupDescriptor {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.max_num_vars
            .serialize_with_mode(&mut writer, compress)?;
        self.max_num_batched_polys
            .serialize_with_mode(&mut writer, compress)?;
        self.num_field_elements
            .serialize_with_mode(&mut writer, compress)?;
        self.setup_seed.serialize_with_mode(&mut writer, compress)?;
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.max_num_vars.serialized_size(compress)
            + self.max_num_batched_polys.serialized_size(compress)
            + self.num_field_elements.serialized_size(compress)
            + self.setup_seed.serialized_size(compress)
    }
}

impl AkitaDeserialize for AkitaSetupDescriptor {
    type Context = ();
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        _ctx: &(),
    ) -> Result<Self, SerializationError> {
        let max_num_vars = usize::deserialize_with_mode(&mut reader, compress, validate, &())?;
        let max_num_batched_polys =
            usize::deserialize_with_mode(&mut reader, compress, validate, &())?;
        let num_field_elements =
            usize::deserialize_with_mode(&mut reader, compress, validate, &())?;
        let setup_seed =
            AkitaSetupSeed::deserialize_with_mode(&mut reader, compress, validate, &())?;
        let out = Self {
            max_num_vars,
            max_num_batched_polys,
            num_field_elements,
            setup_seed,
        };
        if matches!(validate, Validate::Yes) {
            out.check()?;
        }
        Ok(out)
    }
}

impl<F: Field + CanonicalEncoding + Valid> Valid for AkitaExpandedSetup<F> {
    fn check(&self) -> Result<(), SerializationError> {
        self.descriptor.check()?;
        self.shared_matrix.check()?;
        if let Some(capacity) = self.streaming_shared_capacity {
            if capacity != self.descriptor.num_field_elements
                || self.shared_matrix.num_field_elements() > capacity
            {
                return Err(SerializationError::InvalidData(
                    "streaming setup shared_matrix prefix exceeds setup descriptor capacity"
                        .to_string(),
                ));
            }
            let prefix_descriptor = AkitaSetupDescriptor {
                num_field_elements: self.shared_matrix.num_field_elements(),
                ..self.descriptor.clone()
            };
            validate_public_matrix_matches_seed(&self.shared_matrix, &prefix_descriptor)?;
        } else {
            validate_public_matrix_matches_seed(&self.shared_matrix, &self.descriptor)?;
        }
        for matrix in &self.small_modulus_matrices {
            let derived = matrix
                .matches_seed(&self.descriptor.setup_seed)
                .map_err(|err| SerializationError::InvalidData(err.to_string()))?;
            if !derived {
                return Err(SerializationError::InvalidData(
                    "setup small-modulus matrix does not match public matrix seed".to_string(),
                ));
            }
        }
        Ok(())
    }
}

impl<F: Field + AkitaSerialize> AkitaSerialize for AkitaExpandedSetup<F> {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        if self.streaming_shared_capacity.is_some() {
            return Err(SerializationError::InvalidData(
                "streaming verifier setup cannot be serialized".to_string(),
            ));
        }
        self.descriptor.serialize_with_mode(&mut writer, compress)?;
        self.shared_matrix
            .serialize_with_mode(&mut writer, compress)?;
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.descriptor.serialized_size(compress) + self.shared_matrix.serialized_size(compress)
    }
}

impl<F: Field + CanonicalEncoding + Valid + AkitaDeserialize<Context = ()>> AkitaDeserialize
    for AkitaExpandedSetup<F>
{
    type Context = ();
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        _ctx: &(),
    ) -> Result<Self, SerializationError> {
        let descriptor =
            AkitaSetupDescriptor::deserialize_with_mode(&mut reader, compress, validate, &())?;
        descriptor.check()?;
        let shared_matrix = FlatMatrix::deserialize_with_expected_shape(
            &mut reader,
            compress,
            validate,
            descriptor.num_field_elements,
            MAX_GENERIC_SETUP_DECODE_FIELD_ELEMENTS,
        )?;
        if matches!(validate, Validate::Yes) {
            Self::from_verified_parts(descriptor, shared_matrix)
        } else {
            Ok(Self::from_trusted_seed_derived_parts_unchecked(
                descriptor,
                shared_matrix,
            ))
        }
    }
}

impl<F: Field + CanonicalEncoding + Valid + AkitaDeserialize<Context = ()> + 'static>
    AkitaExpandedSetup<F>
{
    /// View a trusted, uncompressed serialized setup in place (see
    /// [`FlatMatrix::borrow_trusted_with_expected_shape`]), returning it with
    /// the unread remainder of `bytes`. The descriptor is validated; the
    /// matrix is taken as seed-derived without re-deriving it. No size cap
    /// applies: the view allocates nothing, and the declared matrix must lie
    /// within `bytes`, whose extent the caller vouches for.
    ///
    /// # Errors
    ///
    /// Returns an error if the descriptor is malformed or the matrix cannot be
    /// viewed in place.
    pub fn borrow_trusted(bytes: TrustedBytes) -> Result<(Self, TrustedBytes), SerializationError> {
        let mut reader = bytes.bytes();
        let descriptor = AkitaSetupDescriptor::deserialize_with_mode(
            &mut reader,
            Compress::No,
            Validate::Yes,
            &(),
        )?;
        let matrix = bytes
            .skip(bytes.bytes().len() - reader.len())
            .ok_or_else(|| SerializationError::InvalidData("setup descriptor overran".into()))?;
        let (shared_matrix, rest) = FlatMatrix::borrow_trusted_with_expected_shape(
            matrix,
            descriptor.num_field_elements,
            descriptor.num_field_elements,
        )?;
        Ok((
            Self::from_trusted_seed_derived_parts_unchecked(descriptor, shared_matrix),
            rest,
        ))
    }

    /// Offset of the first matrix coefficient in an uncompressed serialized
    /// setup: the position [`Self::borrow_trusted`] needs aligned to `F`.
    ///
    /// # Errors
    ///
    /// Returns an error if the descriptor header is malformed.
    pub fn coefficient_offset(bytes: &[u8]) -> Result<usize, SerializationError> {
        let mut reader = bytes;
        AkitaSetupDescriptor::deserialize_with_mode(&mut reader, Compress::No, Validate::Yes, &())?;
        let count_header = 0usize.serialized_size(Compress::No);
        Ok(bytes.len() - reader.len() + count_header)
    }
}

impl<F: Field + CanonicalEncoding + Valid + AkitaDeserialize<Context = ()> + 'static>
    AkitaVerifierSetup<F>
{
    /// View a trusted, uncompressed serialized verifier setup in place: the
    /// public matrix is used where it lies in `bytes` instead of copied, and
    /// is taken as seed-derived without re-deriving it, so the caller must
    /// vouch for the bytes (the [`TrustedBytes`] token). The descriptor and
    /// prefix registry are validated.
    ///
    /// # Errors
    ///
    /// Returns an error if the setup is malformed or the matrix cannot be
    /// viewed in place.
    pub fn borrow_trusted(bytes: TrustedBytes) -> Result<Self, SerializationError> {
        let (expanded, rest) = AkitaExpandedSetup::borrow_trusted(bytes)?;
        let prefix_slots =
            SetupPrefixVerifierRegistry::deserialize_uncompressed_exact(rest.bytes(), &())?;
        Self::from_parts(Arc::new(expanded), prefix_slots)
            .map_err(|err| SerializationError::InvalidData(err.to_string()))
    }
}

impl<F: Field + CanonicalEncoding + Valid> Valid for AkitaVerifierSetup<F> {
    fn check(&self) -> Result<(), SerializationError> {
        self.expanded.check()?;
        if self.prefix_slots.setup_seed() != &self.expanded.descriptor.setup_seed {
            return Err(SerializationError::InvalidData(
                "setup-prefix registry belongs to a different public matrix".to_string(),
            ));
        }
        self.prefix_slots.check()
    }
}

impl<F: Field + AkitaSerialize> AkitaSerialize for AkitaVerifierSetup<F> {
    fn serialize_with_mode<W: Write>(
        &self,
        writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.ensure_no_prefix_contexts()?;
        let mut writer = writer;
        self.expanded.serialize_with_mode(&mut writer, compress)?;
        self.prefix_slots.serialize_with_mode(writer, compress)
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.expanded.serialized_size(compress) + self.prefix_slots.serialized_size(compress)
    }
}

impl<F: Field + CanonicalEncoding + Valid + AkitaDeserialize<Context = ()>> AkitaDeserialize
    for AkitaVerifierSetup<F>
{
    type Context = ();
    fn deserialize_with_mode<R: Read>(
        reader: R,
        compress: Compress,
        validate: Validate,
        _ctx: &(),
    ) -> Result<Self, SerializationError> {
        let mut reader = reader;
        let expanded = Arc::new(AkitaExpandedSetup::deserialize_with_mode(
            &mut reader,
            compress,
            validate,
            &(),
        )?);
        let prefix_slots =
            SetupPrefixVerifierRegistry::deserialize_with_mode(reader, compress, validate, &())?;
        Self::from_parts(expanded, prefix_slots)
            .map_err(|err| SerializationError::InvalidData(err.to_string()))
    }
}

#[cfg(test)]
mod tests;
