//! Selected verifier preparation, constructed only from its retained admitted
//! material, and the per-opening full-context binding layered on top of it.
use crate::prepared_cache::TerminalNttCache;
use akita_error::AkitaError;
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::{
    binary_source::{SelectedContextSnapshot, SelectedSetupMaterial},
    AkitaVerifierSetup, SetupPrefixVerifierRegistry,
};
use jolt_field::Prime128Offset275 as P;
use std::sync::Arc;

/// Fixed Suite/fullD/seed0 setupB, independently CPU-derived and tested.
const SELECTED_SETUP_B: &[u8] = include_bytes!(
    "../../../../specs/magnetar-selected/transcript-vectors/selected-actual-setup-b-v1.bin"
);
/// Field elements in the shared ordinary prefix (largest ordinary view).
const SELECTED_ORDINARY_FIELD_ELEMENTS: usize = 40_370_176;

/// Immutable, material-derived arithmetic shared by every opening.
///
/// Holds no context, transcript, challenge or verification state.
pub(crate) struct SelectedPreparation {
    material: SelectedSetupMaterial,
    pub(crate) setup: AkitaVerifierSetup<P>,
    pub(crate) terminal: TerminalNttCache,
}

/// Reusable, opaque selected verifier preparation.
///
/// Built only from a [`SelectedSetupMaterial`], whose own admitted readers
/// derive the shared ordinary setup and the fixed terminal `A` NTT cache once
/// per material owner. No matrix, cache bytes or serialized state is accepted,
/// and nothing is keyed by seed or digest.
///
/// The handle stores only that immutable arithmetic plus its material owner.
/// One handle (or any clone) may serve both copies and any number of
/// sequential or concurrent openings. Every opening still compares the full
/// suite, normative descriptor, Header, root, setupB and the exact material
/// owner, and a failed opening leaves the handle unchanged.
#[derive(Clone)]
pub struct PreparedSelectedVerifier(Arc<SelectedPreparation>);

impl core::fmt::Debug for PreparedSelectedVerifier {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("PreparedSelectedVerifier")
            .field("material", &self.0.material)
            .field("terminal", &self.0.terminal)
            .finish_non_exhaustive()
    }
}

impl PreparedSelectedVerifier {
    /// Prepare (or reuse) the material-owned setup and terminal cache.
    ///
    /// The first call for a material owner materializes its ordinary prefix
    /// and terminal cache; later calls, from any clone of that owner, share
    /// the same allocations. Each allocation is published only after successful
    /// construction; failure leaves completed allocations reusable and may
    /// be retried.
    pub fn prepare(material: &SelectedSetupMaterial) -> Result<Self, AkitaError> {
        let expanded = material.selected_ordinary_setup()?;
        if expanded.shared_matrix().num_field_elements() != SELECTED_ORDINARY_FIELD_ELEMENTS {
            return Err(AkitaError::InvalidSetup("selected ordinary extent".into()));
        }
        // Arithmetic storage only: no selected byte is derived from this legacy
        // registry/seed label. The actual full namespace1 owner stays retained.
        let setup = AkitaVerifierSetup::from_parts(
            expanded,
            SetupPrefixVerifierRegistry::new([0; 32].into()),
        )?;
        let terminal = TerminalNttCache::from_selected_material(material)?;
        tracing::debug!(
            terminal_cache_bytes = terminal.cache_bytes(),
            "selected verifier preparation ready"
        );
        Ok(Self(Arc::new(SelectedPreparation {
            material: material.clone(),
            setup,
            terminal,
        })))
    }

    /// The exact material owner this preparation was derived from.
    pub fn material(&self) -> &SelectedSetupMaterial {
        &self.0.material
    }

    /// Whether both handles use the same material owner and the very same
    /// shared setup and terminal allocations (pointer identity, not equality).
    pub fn shares_preparation_with(&self, other: &Self) -> bool {
        let same_terminal = match (self.0.terminal.get::<64>(), other.0.terminal.get::<64>()) {
            (Ok(mine), Ok(theirs)) => core::ptr::eq(mine, theirs),
            _ => false,
        };
        self.0.material.same_material(&other.0.material)
            && Arc::ptr_eq(self.0.setup.expanded(), other.0.setup.expanded())
            && same_terminal
    }

    /// Observation only: bytes retained by the shared terminal `A` cache.
    pub fn terminal_cache_bytes(&self) -> usize {
        self.0.terminal.cache_bytes()
    }
}

/// One opening's binding of a shared preparation to its full enclosing context.
///
/// Per-opening only: the context snapshot is never stored in the preparation.
pub(crate) struct SelectedVerifierCache {
    prepared: PreparedSelectedVerifier,
    context: SelectedContextSnapshot,
}

/// Read access to the shared immutable setup/terminal arithmetic.
impl core::ops::Deref for SelectedVerifierCache {
    type Target = SelectedPreparation;

    fn deref(&self) -> &SelectedPreparation {
        &self.prepared.0
    }
}

impl SelectedVerifierCache {
    /// Compatibility entry: reject the full trusted context bytes before
    /// materializing any ordinary/cache data, then derive or reuse the
    /// material-owned preparation.
    pub(crate) fn prepare(
        material: &SelectedSetupMaterial,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<Self, AkitaError> {
        let context = bind_selected_context(material, channel)?;
        let prepared = PreparedSelectedVerifier::prepare(material)?;
        Self::bound(prepared, material, context, channel)
    }

    /// Prepared entry: bind this opening's full context to an existing,
    /// material-derived preparation. Nothing is materialized here.
    pub(crate) fn open(
        prepared: &PreparedSelectedVerifier,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<Self, AkitaError> {
        let material = prepared.material();
        let context = bind_selected_context(material, channel)?;
        Self::bound(prepared.clone(), material, context, channel)
    }

    fn bound(
        prepared: PreparedSelectedVerifier,
        material: &SelectedSetupMaterial,
        context: SelectedContextSnapshot,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<Self, AkitaError> {
        let cache = Self { prepared, context };
        cache.require(material, channel)?;
        Ok(cache)
    }

    pub(crate) fn require(
        &self,
        material: &SelectedSetupMaterial,
        channel: &impl BorrowedPcsChannel,
    ) -> Result<(), AkitaError> {
        let owner = self.prepared.material();
        if !owner.same_material(material) || !owner.same_material(self.context.material()) {
            return Err(AkitaError::InvalidProof);
        }
        self.context.require_same(channel)
    }
}

/// Full suite/D/Header/root binding plus the fixed actual setupB, checked
/// before any setup materialization or proof parsing.
fn bind_selected_context(
    material: &SelectedSetupMaterial,
    channel: &impl BorrowedPcsChannel,
) -> Result<SelectedContextSnapshot, AkitaError> {
    let context = material.bind_context(channel)?;
    if context.setup_commitment() != SELECTED_SETUP_B {
        return Err(AkitaError::InvalidInput(
            "selected trusted setupB mismatch".into(),
        ));
    }
    Ok(context)
}
