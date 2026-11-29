//! Common selected setup ownership. Arithmetic caches retain this exact owner.

use crate::{prepare_joined_exact_ntt_cache, AkitaExpandedSetup, AkitaSetupDescriptor};
use akita_error::AkitaError;
use akita_params::selected_magnetar::{
    AdmittedMatrix, MatrixAdmissionRequest, MatrixPosition, RegisteredSelectedSetup, SelectedCopy,
    SelectedSetupRegistry, MATRIX_SPECS, NORMATIVE_DESCRIPTOR_BYTES,
    ORDINARY_SHARED_PREFIX_COEFFICIENTS, SELECTED_SETUP_SUITE, SELECTED_SOURCE_GEOMETRY,
};
use akita_params::FlatMatrix;
use akita_transcript::full_prefix::BorrowedPcsChannel;
use jolt_field::Prime128Offset275 as P;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Fixed selected terminal `A` geometry: 17 rows of 1024 degree-64 rings.
const TERMINAL_RING_DIMENSION: usize = 64;
const TERMINAL_ROWS: usize = 17;
const TERMINAL_WIDTH: usize = 1024;
/// Exact signed-i16 right-hand-side bound the terminal cache supports. The
/// selected wire separately enforces its own abs32767 response cap.
const TERMINAL_RHS_ABS_BOUND: u64 = 1 << 15;

/// Process-local, completed-success-only slot owned by one material.
///
/// Initialization is serialized, so concurrent first users run it once. Only
/// a completed `Ok` value is ever published. A failing or panicking
/// initializer leaves the slot empty and a later caller retries from scratch.
/// Nothing is serialized, loaded, keyed by digest or shared across owners.
struct SuccessOnly<T> {
    value: OnceLock<Arc<T>>,
    init: Mutex<()>,
}

impl<T> SuccessOnly<T> {
    const fn new() -> Self {
        Self {
            value: OnceLock::new(),
            init: Mutex::new(()),
        }
    }

    /// The published value, without initializing or blocking.
    fn get(&self) -> Option<&Arc<T>> {
        self.value.get()
    }

    /// Return the published value, or run `init` exactly once among the
    /// concurrent callers that find the slot empty.
    fn get_or_try_init(
        &self,
        init: impl FnOnce() -> Result<T, AkitaError>,
    ) -> Result<Arc<T>, AkitaError> {
        if let Some(value) = self.value.get() {
            return Ok(Arc::clone(value));
        }
        // Poisoning only records an earlier panicking initializer. That
        // initializer never reached publication below, so retrying is sound.
        let _serial = self.init.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(value) = self.value.get() {
            return Ok(Arc::clone(value));
        }
        let value = Arc::new(init()?);
        // Only this serialized path publishes, so the slot is still empty.
        Ok(Arc::clone(self.value.get_or_init(|| value)))
    }
}

struct Material {
    registration: RegisteredSelectedSetup,
    // Derived immutable arithmetic storage. Neither value refers back to this
    // owner, so dropping the last material/handle frees them (no cycle).
    ordinary_setup: SuccessOnly<AkitaExpandedSetup<P>>,
    terminal_ntt: SuccessOnly<crate::PreparedNttCache<TERMINAL_RING_DIMENSION>>,
}

/// An immutable, successful full-namespace setup registration shared by both copies.
///
/// This is not a serialized verification key or a security admission flag.
/// Selected arithmetic/cache constructors must derive their actual coefficients
/// through its admitted readers and privately retain this owner. An unrelated
/// legacy cache does not acquire provenance by matching a seed or digest.
#[derive(Clone)]
pub struct SelectedSetupMaterial(Arc<Material>);

/// Full immutable context bytes captured from the same enclosing borrowed cursor.
/// This structural binding does not prove setupB's derivation or source admission;
/// selected cache/source installation must check those actual associations.
#[derive(Clone)]
pub struct SelectedContextSnapshot {
    material: SelectedSetupMaterial,
    copy: u8,
    header: Arc<[u8]>,
    root: [u8; 2048],
}
impl SelectedContextSnapshot {
    pub fn material(&self) -> &SelectedSetupMaterial {
        &self.material
    }
    pub fn header(&self) -> &[u8] {
        &self.header
    }
    pub const fn root_commitment(&self) -> &[u8; 2048] {
        &self.root
    }
    pub fn setup_commitment(&self) -> &[u8] {
        &self.header[self.header.len() - 4096..]
    }
    pub fn require_same(&self, channel: &impl BorrowedPcsChannel) -> Result<(), AkitaError> {
        if channel.copy_id() != self.copy
            || channel.suite() != SELECTED_SETUP_SUITE
            || channel.header() != self.header.as_ref()
            || channel.root_commitment() != self.root
        {
            return Err(AkitaError::InvalidInput(
                "selected enclosing context changed".into(),
            ));
        }
        Ok(())
    }
}

impl core::fmt::Debug for SelectedSetupMaterial {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // Lock-free observations: never wait on an in-progress preparation.
        formatter
            .debug_struct("SelectedSetupMaterial")
            .field("registration", &self.0.registration.summary())
            .field(
                "prepared_ordinary_field_elements",
                &self.prepared_ordinary_field_elements(),
            )
            .field(
                "prepared_terminal_cache_bytes",
                &self.prepared_terminal_cache_bytes(),
            )
            .finish_non_exhaustive()
    }
}

impl SelectedSetupMaterial {
    /// Retain the successful nonforgeable registration before any selected use.
    ///
    /// Every owner starts unprepared. Derived setup/terminal storage is built
    /// lazily from this owner's own admitted readers and is never shared with
    /// another owner, even one holding a clone of the same registration.
    pub fn new(registration: RegisteredSelectedSetup) -> Self {
        Self(Arc::new(Material {
            registration,
            ordinary_setup: SuccessOnly::new(),
            terminal_ntt: SuccessOnly::new(),
        }))
    }

    /// The exact completed scan required even when an operation reads no setup.
    pub fn registration(&self) -> &RegisteredSelectedSetup {
        &self.0.registration
    }

    /// Check a cache's actual private owner association, not a setup identifier.
    ///
    /// Only constructors that derive the cache from this material may use this
    /// check. It cannot establish provenance for an independently supplied cache.
    pub fn same_material(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Compare full suite and normative D bytes before capturing the full Header/root.
    pub fn bind_context(
        &self,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<SelectedContextSnapshot, AkitaError> {
        let bad = || AkitaError::InvalidInput("selected full context binding mismatch".into());
        let header = channel.header();
        if !matches!(channel.copy_id(), 1 | 2)
            || channel.suite() != SELECTED_SETUP_SUITE
            || header.len() > (1 << 20)
        {
            return Err(bad());
        }
        let d_len = u64::from_le_bytes(
            header
                .get(..8)
                .ok_or_else(bad)?
                .try_into()
                .map_err(|_| bad())?,
        );
        if d_len != NORMATIVE_DESCRIPTOR_BYTES.len() as u64 {
            return Err(bad());
        }
        let d_end =
            akita_error::checked::sum([8, NORMATIVE_DESCRIPTOR_BYTES.len()]).ok_or_else(bad)?;
        if header.get(8..d_end) != Some(NORMATIVE_DESCRIPTOR_BYTES) {
            return Err(bad());
        }
        let map_offset = akita_error::checked::sum([d_end, 65536, 128, 8]).ok_or_else(bad)?;
        let map_start = map_offset.checked_add(8).ok_or_else(bad)?;
        let count = u64::from_le_bytes(
            header
                .get(map_offset..map_start)
                .ok_or_else(bad)?
                .try_into()
                .map_err(|_| bad())?,
        );
        let count = usize::try_from(count).map_err(|_| bad())?;
        if count > 1024 {
            return Err(bad());
        }
        let map_bytes = akita_error::checked::product([count, 16]).ok_or_else(bad)?;
        let b_offset = map_start.checked_add(map_bytes).ok_or_else(bad)?;
        if b_offset.checked_add(4096) != Some(header.len()) {
            return Err(bad());
        }
        let mut previous = None;
        for pair in header
            .get(map_start..b_offset)
            .ok_or_else(bad)?
            .chunks_exact(16)
        {
            let address = u64::from_le_bytes(pair[..8].try_into().map_err(|_| bad())?);
            let value = u64::from_le_bytes(pair[8..16].try_into().map_err(|_| bad())?);
            if address % 8 != 0
                || value == 0
                || (0x1000..0x1100).contains(&address)
                || previous.is_some_and(|old| address <= old)
            {
                return Err(bad());
            }
            previous = Some(address);
        }
        let root: [u8; 2048] = channel.root_commitment().try_into().map_err(|_| bad())?;
        for bytes in root
            .chunks_exact(16)
            .chain(header[b_offset..].chunks_exact(16))
        {
            if u128::from_le_bytes(bytes.try_into().map_err(|_| bad())?) >= u128::MAX - 274 {
                return Err(bad());
            }
        }
        Ok(SelectedContextSnapshot {
            material: self.clone(),
            copy: channel.copy_id(),
            header: Arc::from(header),
            root,
        })
    }

    /// Materialize an admitted ordinary view pagewise, using the same capped
    /// decoder/common prefix as registration. Shape/copy never seeds another key.
    pub fn ordinary_coefficients(
        &self,
        position: MatrixPosition,
    ) -> Result<Vec<jolt_field::Prime128Offset275>, AkitaError> {
        use jolt_field::Ring;
        let matrix = self.matrix(SelectedCopy::Protected, position)?;
        let count =
            usize::try_from(matrix.coefficient_count()?).map_err(|_| AkitaError::InvalidProof)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| AkitaError::InvalidProof)?;
        for start in (0..count).step_by(4096) {
            let end = count.min(start + 4096);
            values.extend(
                matrix
                    .ordinary_range(start as u64, end - start)?
                    .into_iter()
                    .map(jolt_field::Prime128Offset275::from_u128),
            );
        }
        Ok(values)
    }

    /// The shared ordinary setup prefix, prepared at most once per owner.
    ///
    /// Derived only through this owner's admitted `SetupPrefixB` reader (the
    /// same capped decoder as registration). The coefficient vector is moved,
    /// never cloned. The legacy-shaped descriptor/seed label is arithmetic
    /// storage only: no selected byte is derived from it and it admits nothing.
    pub fn selected_ordinary_setup(&self) -> Result<Arc<AkitaExpandedSetup<P>>, AkitaError> {
        self.0
            .ordinary_setup
            .get_or_try_init(|| self.build_ordinary_setup())
    }

    /// The fixed selected terminal `A` cache: 17x1024 rings at degree 64,
    /// exact for the full signed-i16 interval. Prepared at most once per owner
    /// from [`Self::selected_ordinary_setup`]; no cache bytes are accepted.
    pub fn selected_terminal_ntt_cache(
        &self,
    ) -> Result<Arc<crate::PreparedNttCache<TERMINAL_RING_DIMENSION>>, AkitaError> {
        // Lock order is terminal then ordinary; the ordinary initializer never
        // touches the terminal slot.
        self.0.terminal_ntt.get_or_try_init(|| {
            let setup = self.selected_ordinary_setup()?;
            Self::build_terminal_ntt_cache(&setup)
        })
    }

    /// Observation only (lock-free, never initializes): field elements
    /// retained by this owner's completed ordinary setup, if any. Not a
    /// verification result, admission flag or loadable state.
    pub fn prepared_ordinary_field_elements(&self) -> Option<usize> {
        self.0
            .ordinary_setup
            .get()
            .map(|setup| setup.shared_matrix().num_field_elements())
    }

    /// Observation only (lock-free, never initializes): bytes retained by
    /// this owner's completed terminal `A` NTT cache, if any.
    pub fn prepared_terminal_cache_bytes(&self) -> Option<usize> {
        self.0.terminal_ntt.get().map(|cache| cache.cache_bytes())
    }

    fn build_ordinary_setup(&self) -> Result<AkitaExpandedSetup<P>, AkitaError> {
        let _span = tracing::info_span!("selected_ordinary_setup_prepare").entered();
        let coefficients = self.ordinary_coefficients(MatrixPosition::SetupPrefixB)?;
        if u64::try_from(coefficients.len()).ok() != Some(ORDINARY_SHARED_PREFIX_COEFFICIENTS) {
            return Err(AkitaError::InvalidSetup("selected ordinary extent".into()));
        }
        let num_field_elements = coefficients.len();
        tracing::debug!(
            num_field_elements,
            retained_bytes = num_field_elements.saturating_mul(core::mem::size_of::<P>()),
            "selected ordinary setup prepared"
        );
        Ok(AkitaExpandedSetup {
            descriptor: AkitaSetupDescriptor {
                max_num_vars: 26,
                max_num_batched_polys: 2,
                num_field_elements,
                setup_seed: [0; 32].into(),
            },
            shared_matrix: FlatMatrix::from_flat_data(coefficients),
        })
    }

    fn build_terminal_ntt_cache(
        setup: &AkitaExpandedSetup<P>,
    ) -> Result<crate::PreparedNttCache<TERMINAL_RING_DIMENSION>, AkitaError> {
        let _span = tracing::info_span!("selected_terminal_ntt_prepare").entered();
        let cache = prepare_joined_exact_ntt_cache(
            setup
                .shared_matrix()
                .ring_view::<TERMINAL_RING_DIMENSION>(TERMINAL_ROWS, TERMINAL_WIDTH)?,
            TERMINAL_WIDTH,
            TERMINAL_RHS_ABS_BOUND,
        )?;
        tracing::debug!(
            cache_bytes = cache.cache_bytes(),
            "selected terminal ntt cache prepared"
        );
        Ok(cache)
    }

    /// Admit one frozen occurrence under the explicit copy roster.
    pub fn matrix(
        &self,
        copy: SelectedCopy,
        position: MatrixPosition,
    ) -> Result<AdmittedMatrix, AkitaError> {
        let spec = MATRIX_SPECS
            .iter()
            .find(|spec| spec.position == position)
            .ok_or_else(|| AkitaError::InvalidSetup("unknown selected matrix occurrence".into()))?;
        let registry = SelectedSetupRegistry::new(
            copy as u8,
            SELECTED_SOURCE_GEOMETRY,
            self.0.registration.clone(),
        )?;
        registry.admit(
            position,
            MatrixAdmissionRequest {
                copy,
                position,
                shape: spec.shape,
            },
        )
    }
}

#[cfg(test)]
#[path = "selected_setup_reuse_tests.rs"]
mod reuse_tests;
