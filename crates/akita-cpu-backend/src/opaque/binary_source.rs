//! Canonical CPU ownership and commitment for explicitly selected binary sources.

use super::owned::{CommitOutput, CommitmentHandle, CommittedSource, PrivateSource, SourceHandle};
use super::owned_kind::SourceGroupKind;
use super::*;
use akita_algebra::ring::trinomial::image::Q24Image;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::checked;
use akita_serialization::{AkitaSerialize, Valid};
use akita_types::binary_source::{
    binary_root_matrix, BinaryCommittedGroupManifest, BINARY_SOURCE_Q,
};
use akita_types::{Commitment, CommittedGroup, RingVec};
use std::sync::Arc;

mod borrowed;
mod digit_commitment;
mod packed;
mod projection;
mod selected;
mod selected_continuation;
mod selected_lifetime;
mod selected_resource0;
mod selected_root_segment;
mod selected_root_source;
use digit_commitment::{digit_commitment, digit_commitment_expanded};
use packed::{fold_packed, image_hint_prepared, image_hint_streamed, prepare_public_a};
pub(super) use selected_continuation::SelectedContinuation;

#[path = "binary_import.rs"]
mod import;
use import::BinarySourceInput;

const SOURCE_RING_DEGREE: usize = 648;
/// One fixed cap on the source material of an import, sized to one u128 per
/// padded carrier of the largest admitted root (`BINARY_ROOT_LOG_CARRIERS`,
/// 64 GiB at `2^32`). It does not scale with the source: it is checked before
/// allocation, and every source still allocates exactly its own carriers. It
/// is computed in u128 and saturates on a narrower `usize` (32-bit targets).
const MAX_BINARY_SOURCE_MATERIAL_BYTES: usize = {
    let bytes =
        (size_of::<u128>() as u128) << akita_types::binary_source::BINARY_ROOT_LOG_CARRIERS.1;
    if bytes > usize::MAX as u128 {
        usize::MAX
    } else {
        bytes as usize
    }
};

/// Public A of one binary manifest, centered and in limb-prepared commitment form.
///
/// Both are functions of the setup seed, the manifest's A stream label and
/// the matrix width only, which together determine `binary_root_matrix`.
pub(super) struct BinaryPublicA {
    seed: [u8; 32],
    label: akita_params::binary_setup::SetupStreamLabel,
    rows: usize,
    matrix: Arc<Vec<Vec<[i128; SOURCE_RING_DEGREE]>>>,
    prepared: Arc<akita_labinius_prover::PreparedLimbCommitMatrix>,
    /// Limb transforms for the root's DirectA adjoint, prepared on first use.
    adjoint: std::sync::OnceLock<Arc<akita_types::binary_source::PreparedBinaryA>>,
}

impl BinaryPublicA {
    /// The adjoint transforms of this A, prepared by the first opening that
    /// needs them and shared by every later one.
    pub(super) fn prepared_adjoint(
        &self,
    ) -> Result<Arc<akita_types::binary_source::PreparedBinaryA>, AkitaError> {
        if let Some(prepared) = self.adjoint.get() {
            return Ok(prepared.clone());
        }
        let _span = tracing::info_span!("binary_public_a_adjoint_prepare").entered();
        let prepared = Arc::new(akita_types::binary_source::PreparedBinaryA::new(
            self.matrix.clone(),
        )?);
        Ok(self.adjoint.get_or_init(|| prepared).clone())
    }
}

/// The most recently derived public A, reused by later commitments under the
/// same seed, label and width. A different A replaces it, so at most one
/// public matrix is retained beyond the sources that share it.
#[derive(Default)]
pub(super) struct BinaryPublicACache(std::sync::Mutex<Option<Arc<BinaryPublicA>>>);

impl BinaryPublicACache {
    fn get_or_derive(
        &self,
        seed: &[u8; 32],
        manifest: &BinaryCommittedGroupManifest,
    ) -> Result<Arc<BinaryPublicA>, AkitaError> {
        // A's width is one A block of ring rows.
        let rows = manifest.descriptor().index_map().a_block_rows();
        let label = manifest.a_label();
        let poisoned = || AkitaError::Internal("binary public A cache poisoned".into());
        if let Some(hit) = self.0.lock().map_err(|_| poisoned())?.as_ref().filter(|a| {
            a.seed == *seed
                && a.label == label
                && a.rows == rows
                && a.matrix.len() == manifest.a_rank()
        }) {
            manifest.validate()?;
            return Ok(hit.clone());
        }
        // Derive outside the lock; a concurrent miss derives the same value.
        let matrix = binary_root_matrix(seed, manifest)?;
        let prepared = prepare_public_a(manifest.a_rank(), rows, &matrix)?;
        let public = Arc::new(BinaryPublicA {
            seed: *seed,
            label,
            rows,
            matrix: Arc::new(matrix),
            prepared: Arc::new(prepared),
            adjoint: std::sync::OnceLock::new(),
        });
        *self.0.lock().map_err(|_| poisoned())? = Some(public.clone());
        Ok(public)
    }

    fn clear(&self) -> Result<(), AkitaError> {
        *self
            .0
            .lock()
            .map_err(|_| AkitaError::Internal("binary public A cache poisoned".into()))? = None;
        Ok(())
    }
}

#[cfg(test)]
#[path = "binary_public_a_tests.rs"]
mod public_a_tests;

/// Expanded rank-two B/D setup tables, reused by every commitment payload and
/// root opening under the same seed and labels. The most recent four are kept.
#[derive(Default)]
pub(super) struct BinaryDigitSetupCache(
    std::sync::Mutex<Vec<Arc<akita_types::binary_source::BinaryDigitSetupColumns>>>,
);

impl BinaryDigitSetupCache {
    const TABLES: usize = 4;

    fn get_or_derive(
        &self,
        seed: &[u8; 32],
        label: akita_params::binary_setup::SetupStreamLabel,
        columns: usize,
    ) -> Result<Arc<akita_types::binary_source::BinaryDigitSetupColumns>, AkitaError> {
        let poisoned = || AkitaError::Internal("binary digit setup cache poisoned".into());
        if let Some(hit) = self
            .0
            .lock()
            .map_err(|_| poisoned())?
            .iter()
            .find(|table| table.covers(seed, label, columns))
        {
            return Ok(hit.clone());
        }
        // Derive outside the lock; a concurrent miss derives the same value.
        let table = Arc::new(akita_types::binary_source::BinaryDigitSetupColumns::derive(
            seed, label, columns,
        )?);
        let mut tables = self.0.lock().map_err(|_| poisoned())?;
        tables.retain(|old| !(old.covers(seed, label, 0)));
        tables.push(table.clone());
        if tables.len() > Self::TABLES {
            tables.remove(0);
        }
        Ok(table)
    }

    /// The expanded table that commits `digits` digits under `label`: rank
    /// two only, other ranks take the canonical derivation.
    fn table(
        &self,
        seed: &[u8; 32],
        label: akita_params::binary_setup::SetupStreamLabel,
        digits: usize,
    ) -> Result<Option<Arc<akita_types::binary_source::BinaryDigitSetupColumns>>, AkitaError> {
        if label.rank != 2 || digits == 0 {
            return Ok(None);
        }
        let columns = digits.div_ceil(akita_types::binary_source::BINARY_DIGIT_COMMITMENT_DEGREE);
        self.get_or_derive(seed, label, columns).map(Some)
    }

    /// The commitment payload of `digits` under `label`. Rank-two tables are
    /// expanded once; other ranks take the canonical derivation.
    fn commitment<F: Field>(
        &self,
        seed: &[u8; 32],
        label: akita_params::binary_setup::SetupStreamLabel,
        digits: &[i8],
    ) -> Result<Vec<F>, AkitaError> {
        match self.table(seed, label, digits.len())? {
            Some(table) => digit_commitment_expanded::<F>(&table, digits),
            None => digit_commitment::<F>(seed, label, digits),
        }
    }

    fn clear(&self) -> Result<(), AkitaError> {
        self.0
            .lock()
            .map_err(|_| AkitaError::Internal("binary digit setup cache poisoned".into()))?
            .clear();
        Ok(())
    }

    pub(super) fn tables(
        &self,
    ) -> Result<Vec<Arc<akita_types::binary_source::BinaryDigitSetupColumns>>, AkitaError> {
        Ok(self
            .0
            .lock()
            .map_err(|_| AkitaError::Internal("binary digit setup cache poisoned".into()))?
            .clone())
    }
}

/// Accepted fold challenges, response and the P64 residual used to produce K.
struct AcceptedResponse {
    challenges: akita_challenges::Challenges,
    response: Vec<[i128; SOURCE_RING_DEGREE]>,
    residuals: Option<Vec<[i128; SOURCE_RING_DEGREE]>>,
}

/// Immutable private source and q24 image hint. Neither table is a public payload.
///
/// `accepted` is a private cache, not source material: the root build leaves
/// its response there and relation preparation takes it back when challenges
/// agree. P64 also caches the exact residual fixed before the outgoing
/// commitment. Both are functions of the private source and accepted fold.
#[derive(Clone)]
pub(super) struct BinarySourceStorage {
    manifest: BinaryCommittedGroupManifest,
    carrier_profile: akita_params::GroupCommitPhaseParams,
    setup_seed: [u8; 32],
    /// Present from import through the opening. A commitment of borrowed
    /// carriers ([`CpuBackend::commit_binary_carriers`]) holds neither the
    /// carriers nor A between its commit and
    /// [`CpuBackend::attach_binary_carriers`].
    carriers: Option<BinaryCarriers>,
    /// `KernelCarriers::digest` of the committed carriers.
    carrier_digest: u64,
    images: Arc<Vec<[Q24Image; SOURCE_RING_DEGREE]>>,
    image_digits: Arc<Vec<i8>>,
    accepted: Arc<std::sync::Mutex<Option<AcceptedResponse>>>,
}

/// Kernel-order carriers and the public A they are committed under.
#[derive(Clone)]
struct BinaryCarriers {
    sources: Arc<Vec<u128>>,
    public_a: Arc<BinaryPublicA>,
}

impl BinarySourceStorage {
    fn new(
        manifest: BinaryCommittedGroupManifest,
        carrier_profile: akita_params::GroupCommitPhaseParams,
        setup_seed: [u8; 32],
        carriers: Option<BinaryCarriers>,
        carrier_digest: u64,
        images: Vec<[Q24Image; SOURCE_RING_DEGREE]>,
    ) -> Result<Self, AkitaError> {
        let _span = tracing::info_span!("binary_commit_image_digits").entered();
        let image_digits = crate::binary_root::BinaryRootRelation::image_digits(&images)?;
        Ok(Self {
            manifest,
            carrier_profile,
            setup_seed,
            carriers,
            carrier_digest,
            images: Arc::new(images),
            image_digits: Arc::new(image_digits),
            accepted: Arc::default(),
        })
    }

    fn attached(&self) -> Result<&BinaryCarriers, AkitaError> {
        self.carriers.as_ref().ok_or_else(|| {
            AkitaError::InvalidInput("binary carriers are not attached to their commitment".into())
        })
    }

    fn metadata(&self) -> Result<SourceMetadata, AkitaError> {
        SourceMetadata::try_new(
            self.carrier_profile.group.num_polynomials(),
            self.carrier_profile.group.num_vars(),
        )
    }
}

impl<F, E> CpuBackend<F, E>
where
    F: Field + CanonicalEncoding + 'static,
    E: Field + 'static,
{
    /// Import logical words using the descriptor's published signed packing map.
    ///
    /// Each inner vector supplies one polynomial's logical words. The explicit
    /// experimental manifest freezes the real q24 A and ordinary B setup; the
    /// carrier profile selects the ordinary suffix and makes no security claim
    /// about this binary group.
    pub fn import_binary_source(
        &self,
        manifest: BinaryCommittedGroupManifest,
        carrier_profile: akita_params::GroupCommitPhaseParams,
        words: Vec<Vec<u128>>,
    ) -> Result<SourceHandle<F, E>, AkitaError> {
        self.import_binary_material(manifest, carrier_profile, BinarySourceInput::Logical(words))
    }

    /// Import compact low-bit-first carriers under the exact source descriptor.
    ///
    /// Each polynomial supplies `ceil(logical_len / (128 / word_width))` u128
    /// carriers, with zero unused high bits in its last carrier. Committed
    /// padding carriers and coordinates 128..161 are constructed as zeros.
    /// The logical length is checked against the manifest before allocation.
    /// Carriers are stored in the packed kernel order, never as expanded rings.
    pub fn import_packed_binary_source(
        &self,
        manifest: BinaryCommittedGroupManifest,
        carrier_profile: akita_params::GroupCommitPhaseParams,
        logical_len: usize,
        carriers: Vec<Vec<u128>>,
    ) -> Result<SourceHandle<F, E>, AkitaError> {
        self.import_binary_material(
            manifest,
            carrier_profile,
            BinarySourceInput::Packed {
                logical_len,
                carriers,
            },
        )
    }

    fn import_binary_material(
        &self,
        manifest: BinaryCommittedGroupManifest,
        carrier_profile: akita_params::GroupCommitPhaseParams,
        input: BinarySourceInput,
    ) -> Result<SourceHandle<F, E>, AkitaError> {
        let setup_seed = self.admit_binary(&manifest, &carrier_profile)?;
        let span = tracing::info_span!("binary_commit_pack_words").entered();
        let kernel = input.prepare(manifest.descriptor())?;
        drop(span);
        let span = tracing::info_span!("binary_commit_a_matrix").entered();
        let public_a = self.binary_public_a.get_or_derive(&setup_seed, &manifest)?;
        drop(span);
        let span = tracing::info_span!("binary_commit_image_hint").entered();
        let images =
            image_hint_prepared(manifest.descriptor(), &public_a.prepared, &kernel.carriers)?;
        drop(span);
        let storage = BinarySourceStorage::new(
            manifest,
            carrier_profile,
            setup_seed,
            Some(BinaryCarriers {
                sources: Arc::new(kernel.carriers),
                public_a,
            }),
            kernel.digest,
            images,
        )?;
        Ok(SourceHandle {
            owner: self.owner_id(),
            metadata: storage.metadata()?,
            storage: Arc::new(storage),
        })
    }

    /// Admit `manifest` under `carrier_profile`; the setup seed it commits under.
    fn admit_binary(
        &self,
        manifest: &BinaryCommittedGroupManifest,
        carrier_profile: &akita_params::GroupCommitPhaseParams,
    ) -> Result<[u8; 32], AkitaError> {
        manifest.validate_carrier(carrier_profile)?;
        if akita_params::field_modulus::<F>()? != manifest.field_profile().modulus()
            || carrier_profile.group.num_polynomials() != manifest.descriptor().polynomials().len()
        {
            return Err(AkitaError::InvalidInput(
                "binary source requires the proof prime and its exact carrier polynomial count"
                    .into(),
            ));
        }
        Ok(self.prepared()?.expanded.descriptor.setup_seed.seed)
    }
}

pub(super) fn commit_binary_source<Cfg, F, E>(
    backend: &CpuBackend<F, E>,
    _family: &TrustedScheduleCatalog<Cfg>,
    source: &SourceHandle<F, E>,
    context: crate::commitment::GroupContext<'_>,
) -> Result<CommitOutput<F, E>, AkitaError>
where
    Cfg: CommitmentConfig<Field = F, ExtField = E>,
    F: Field + CanonicalEncoding + Valid + AkitaSerialize,
    E: Field,
{
    let binary = source.storage.binary_source().ok_or_else(|| {
        AkitaError::InvalidInput("binary source kind has no binary storage".into())
    })?;
    commit_binary_storage::<Cfg, F, E>(
        backend,
        binary,
        source.metadata,
        source.storage.clone(),
        context,
    )
}

/// Commit admitted binary storage under its explicit ordered context. The
/// private handle retains `retained`: `binary` itself, or `binary` without
/// its carriers.
fn commit_binary_storage<Cfg, F, E>(
    backend: &CpuBackend<F, E>,
    binary: &BinarySourceStorage,
    metadata: SourceMetadata,
    retained: Arc<dyn PrivateSource<F, E>>,
    context: crate::commitment::GroupContext<'_>,
) -> Result<CommitOutput<F, E>, AkitaError>
where
    Cfg: CommitmentConfig<Field = F, ExtField = E>,
    F: Field + CanonicalEncoding + Valid + AkitaSerialize,
    E: Field,
{
    let profile = context.explicit_profile().ok_or_else(|| {
        AkitaError::InvalidInput("binary commitment requires an explicit suffix carrier".into())
    })?;
    if profile != &binary.carrier_profile
        || u64::try_from(context.group_index()).map_err(|_| AkitaError::InvalidProof)?
            != binary.manifest.setup_group()
    {
        return Err(AkitaError::InvalidInput(
            "binary source manifest differs from its explicit ordered commitment context".into(),
        ));
    }
    binary.manifest.validate_carrier(profile)?;
    let span = tracing::info_span!("binary_commit_b_payload").entered();
    let public = Commitment::new(RingVec::from_coeffs(
        backend.binary_digit_setup.commitment::<F>(
            &binary.setup_seed,
            binary.manifest.b_label(),
            &binary.image_digits,
        )?,
    ));
    drop(span);
    let committed_group =
        CommittedGroup::new_binary(*profile, public.clone(), binary.manifest.clone())?;
    let private_handle = CommitmentHandle {
        owner: backend.owner_id(),
        committed: Arc::new(CommittedSource {
            source: retained,
            metadata,
            commitment_id: backend.owner().next_operation_id()?,
            parameters: *profile,
            producer_contract: Cfg::committed_source_contract()?,
            public,
            retained: None,
        }),
    };
    Ok(CommitOutput {
        committed_group,
        private_handle,
    })
}

impl<F: Field + CanonicalEncoding, E: Field> PrivateSource<F, E> for BinarySourceStorage {
    fn group_kind(&self) -> SourceGroupKind {
        SourceGroupKind::Binary
    }
    fn binary_source(&self) -> Option<&BinarySourceStorage> {
        Some(self)
    }
    fn commitment_sources(&self) -> Vec<&dyn crate::commitment::CommitmentSource<F>> {
        Vec::new()
    }
    fn dense_polynomials(&self) -> Result<Vec<crate::DensePoly<F>>, AkitaError> {
        Err(ordinary_operation())
    }
    #[cfg(feature = "response-model-diagnostics")]
    fn source_l2_sq(&self) -> Option<u128> {
        None
    }
    fn opening(
        &self,
        _: &CpuBackend<F, E>,
        _: &OperationBinding,
        _: &ValidatedRecursiveGroupOpeningPlan<'_, E>,
        _: crate::opaque::openings::PreparedOpeningSource<F, E>,
    ) -> Result<PreparedGroupOpening<E, CpuPreparedOpeningHandle<F, E>>, AkitaError> {
        Err(ordinary_operation())
    }
    fn probe(
        &self,
        _: &CpuBackend<F, E>,
        _: &ValidatedFoldProbePlan<'_>,
    ) -> Result<FoldProbeOutcome<super::CpuAcceptedFoldHandle<F>>, AkitaError> {
        Err(ordinary_operation())
    }
    fn extension(
        &self,
        _: &CpuBackend<F, E>,
        _: usize,
        _: &[E],
    ) -> Result<super::source::PreparedExtensionOpeningGroup<E>, AkitaError> {
        Err(ordinary_operation())
    }
    fn begin_eor(
        &self,
        _: &CpuBackend<F, E>,
        _: usize,
        _: &[E],
        _: &[E],
        _: &[E],
        _: Vec<E>,
        _: E,
    ) -> Result<Box<dyn crate::opaque::eor::ExtensionOpeningSession<E>>, AkitaError> {
        Err(ordinary_operation())
    }
}

fn ordinary_operation() -> AkitaError {
    AkitaError::InvalidInput("binary source requires its selected native root protocol".into())
}

/// Private state fixed by the order-three U commitment before fold grinding.
struct BinaryRootPreparation {
    binding: OperationBinding,
    source: BinarySourceStorage,
    claim: Option<akita_types::binary_source::BinaryTerminalClaim>,
    prime_digits: Vec<i8>,
    plan: akita_types::binary_source::BinaryRootWitnessPlan,
    partials: Vec<i8>,
    ordinary_segments: Vec<Vec<i8>>,
}

pub(super) fn prepare_root_group<F, E>(
    backend: &CpuBackend<F, E>,
    session: &CpuProofSessionHandle,
    context: &ProofContext,
    handle: &CommitmentHandle<F, E>,
    request: &dyn std::any::Any,
) -> Result<(Vec<F>, Box<dyn std::any::Any + Send + Sync>), AkitaError>
where
    F: Field + CanonicalEncoding + 'static,
    E: Field + 'static,
{
    let binding = backend.binding(session, context)?;
    if let Some(request) =
        request.downcast_ref::<akita_types::binary_source::BinaryFieldSwitchSourceRequest>()
    {
        return field_switch_source(backend, &binding, context, handle, request);
    }
    if let Some(request) =
        request.downcast_ref::<akita_types::binary_source::BinaryProjectionRequest>()
    {
        return projection::prepare(backend, &binding, context, handle, request);
    }
    if let Some(request) =
        request.downcast_ref::<akita_types::binary_source::GroupedSlotWitnessRequest>()
    {
        return prepare_grouped_slot(backend, binding, context, handle, request);
    }
    let request = request
        .downcast_ref::<akita_types::binary_source::BinaryRootWitnessRequest<CommitmentHandle<F, E>>>()
        .ok_or_else(|| AkitaError::InvalidInput("native root request family mismatch".into()))?;
    let manifest = &request.manifest;
    let claim = &request.claim;
    let plan = &request.plan;
    let source = handle.committed.source.binary_source().ok_or_else(|| {
        AkitaError::InvalidInput("native root handle has no binary source".into())
    })?;
    let carriers = source.attached()?;
    let (schedule, root_layout) = binding.scope_lease().proof_plan()?;
    let destination_ring = schedule
        .recursive_folds
        .first()
        .map_or(schedule.terminal.d_a(), |fold| fold.params.d_a());
    let domain_len = akita_params::witness_commitment_domain_len(
        schedule.root.output_witness_len,
        destination_ring,
    )?;
    manifest.validate_carrier(&handle.committed.parameters)?;
    if let Some(claim) = claim {
        claim.validate(manifest.descriptor())?;
    }
    if handle.owner != backend.owner_id()
        || context.fold_level() != 0
        || context
            .group_index()
            .and_then(|group| u64::try_from(group).ok())
            != Some(manifest.setup_group())
        || manifest != &source.manifest
        || handle.committed.parameters != source.carrier_profile
        || schedule.root.params.group_params(&root_layout, 0)?.profile != source.carrier_profile
        || handle.committed.retained.is_some()
        || plan.descriptor() != manifest.descriptor()
        || plan.rank() != manifest.a_rank()
        || plan.field_profile() != manifest.field_profile()
        || plan.repacking().destination_ring_dimension() != destination_ring
        || plan.repacking().domain_len() != domain_len
    {
        return Err(AkitaError::InvalidInput(
            "native root request differs from its admitted commitment".into(),
        ));
    }
    let mut expected_plan = akita_types::binary_source::BinaryRootWitnessPlan::for_profile(
        manifest.descriptor(),
        manifest.a_rank(),
        destination_ring,
        manifest.field_profile(),
        claim.is_some(),
        request.prime.planes().len(),
    )?;
    let ordinary_segments = if let Some((profile, ordinary_handle)) = &request.ordinary {
        if root_layout.num_groups() != 2
            || schedule.root.params.group_params(&root_layout, 1)?.profile != *profile
        {
            return Err(AkitaError::InvalidInput(
                "ordinary preimage differs from its admitted ordered group".into(),
            ));
        }
        let ordinary_plan = akita_types::binary_source::OrdinaryNativeRootPlan::new(
            *profile,
            expected_plan
                .quotient_segment()
                .unwrap_or(expected_plan.repacking().segments().len()),
        )?;
        expected_plan = expected_plan.with_ordinary(&ordinary_plan)?;
        let ordinary_context = context.for_group(1);
        backend.validate_context(session, &ordinary_context)?;
        let segments = backend.ordinary_root_preimage(ordinary_handle, &ordinary_plan)?;
        binding
            .scope_lease()
            .admit_commitment(&ordinary_context, ordinary_handle.committed.commitment_id)?;
        segments
    } else {
        if root_layout.num_groups() != 1 {
            return Err(AkitaError::InvalidInput(
                "native root request omits an admitted ordinary group".into(),
            ));
        }
        Vec::new()
    };
    expected_plan = expected_plan.with_domain_len(domain_len)?;
    if expected_plan.repacking() != plan.repacking() {
        return Err(AkitaError::InvalidInput(
            "native root request has a different coefficient map".into(),
        ));
    }
    let span = tracing::info_span!("binary_root_row_partials").entered();
    let partials = claim
        .as_ref()
        .map(|claim| {
            crate::binary_root::evaluation::packed_row_partials(
                manifest.descriptor(),
                claim,
                &carriers.sources,
            )
        })
        .transpose()?
        .unwrap_or_default();
    drop(span);
    let span = tracing::info_span!("binary_root_prime_digits").entered();
    let prime_digits = if request.prime.planes().is_empty() {
        Vec::new()
    } else {
        crate::binary_root::prime::packed_prime_plane_digits::<F>(
            manifest.descriptor(),
            &request.prime,
            &carriers.sources,
        )?
    };
    drop(span);
    let span = tracing::info_span!("binary_root_d_payload").entered();
    let mut d_digits = partials.clone();
    d_digits
        .try_reserve_exact(prime_digits.len())
        .map_err(|_| AkitaError::InvalidProof)?;
    d_digits.extend_from_slice(&prime_digits);
    let payload = backend.binary_digit_setup.commitment::<F>(
        &source.setup_seed,
        manifest.d_label(claim.is_some(), request.prime.planes().len())?,
        &d_digits,
    )?;
    drop(span);
    binding
        .scope_lease()
        .admit_commitment(context, handle.committed.commitment_id)?;
    Ok((
        payload,
        Box::new(BinaryRootPreparation {
            binding,
            source: source.clone(),
            claim: claim.clone(),
            prime_digits,
            plan: plan.clone(),
            partials,
            ordinary_segments,
        }),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_root_group<F, E>(
    backend: &CpuBackend<F, E>,
    session: &CpuProofSessionHandle,
    context: &ProofContext,
    preparation: &dyn std::any::Any,
    challenges: &akita_challenges::Challenges,
    logical_len: usize,
    destination_ring_dimension: usize,
) -> Result<Option<CpuWitnessHandle>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    let binding = backend.binding(session, context)?;
    let preparation = preparation
        .downcast_ref::<BinaryRootPreparation>()
        .ok_or_else(|| {
            AkitaError::InvalidInput("native root preparation family mismatch".into())
        })?;
    backend.validate_binding(&preparation.binding)?;
    preparation.binding.validate_lineage(&binding)?;
    let (schedule, _) = binding.scope_lease().proof_plan()?;
    if context.fold_level() != 0
        || context.group_index().is_some()
        || logical_len != schedule.root.output_witness_len
        || destination_ring_dimension != preparation.plan.repacking().destination_ring_dimension()
    {
        return Err(AkitaError::InvalidInput(
            "native root build differs from its admitted successor".into(),
        ));
    }
    let source = &preparation.source;
    let carriers = source.attached()?;
    let span = tracing::info_span!("binary_root_probe_response").entered();
    let Some(response) = fold_packed(
        source.manifest.descriptor(),
        &carriers.sources,
        challenges,
        akita_challenges::FoldChallengeDistribution::BinaryRoot,
    )?
    else {
        return Ok(None);
    };
    drop(span);
    let span = tracing::info_span!("binary_root_response_digits").entered();
    let response_digits = crate::binary_root::BinaryRootRelation::response_digits(&response)?;
    drop(span);
    let span = tracing::info_span!("binary_root_evaluation_witness").entered();
    let evaluation = preparation
        .claim
        .as_ref()
        .map(|claim| {
            crate::binary_root::BinaryEvaluationWitness::build(
                source.manifest.descriptor(),
                claim,
                &preparation.partials,
                &response,
                challenges,
                source.manifest.field_profile().modulus(),
            )
        })
        .transpose()?;
    drop(span);
    // P64 fixes K before committing the outgoing witness. Retain exactly the
    // residual used here for the later relation preparation; P128 keeps its
    // existing response-only cache and computes residuals after J is drawn.
    let residuals = preparation
        .plan
        .projection_bounds()
        .quotient()
        .map(|_| {
            crate::binary_root::BinaryRootRelation::remainders(
                source.manifest.descriptor(),
                &carriers.public_a.matrix,
                &response,
                &source.images,
                challenges,
                akita_challenges::FoldChallengeDistribution::BinaryRoot,
            )
        })
        .transpose()?;
    let quotient_digits = residuals
        .as_ref()
        .zip(preparation.plan.projection_bounds().quotient())
        .map(|(residuals, bounds)| {
            crate::binary_root::BinaryRootRelation::quotient_digits(residuals, bounds)
        })
        .transpose()?;
    *source
        .accepted
        .lock()
        .map_err(|_| AkitaError::Internal("binary accepted response cache poisoned".into()))? =
        Some(AcceptedResponse {
            challenges: challenges.clone(),
            response,
            residuals,
        });
    let span = tracing::info_span!("binary_root_repack").entered();
    let mut natural: Vec<&[i8]> = vec![&response_digits, &source.image_digits];
    if let Some(evaluation) = &evaluation {
        natural.extend([
            preparation.partials.as_slice(),
            evaluation.parity_digits.as_slice(),
            evaluation.value_digits.as_slice(),
        ]);
    }
    if preparation.plan.prime_segment().is_some() {
        natural.push(&preparation.prime_digits);
    }
    natural.extend(preparation.ordinary_segments.iter().map(Vec::as_slice));
    natural.extend(quotient_digits.as_deref());
    let mut digits = preparation.plan.repacking().repack(&natural)?;
    let tail = digits.get(logical_len..).ok_or(AkitaError::InvalidProof)?;
    let nonzero = |chunk: &[i8]| chunk.iter().any(|&digit| digit != 0);
    #[cfg(feature = "parallel")]
    let live_tail = {
        use rayon::prelude::*;
        tail.par_chunks(1 << 16).any(nonzero)
    };
    #[cfg(not(feature = "parallel"))]
    let live_tail = nonzero(tail);
    if logical_len > digits.len() || live_tail {
        return Err(AkitaError::InvalidInput(
            "native root segments exceed the admitted live witness".into(),
        ));
    }
    digits.truncate(logical_len);
    drop(span);
    let _span = tracing::info_span!("binary_root_import_witness").entered();
    super::binary_root_sessions::import_root_witness(
        backend,
        session,
        context,
        digits,
        destination_ring_dimension,
    )
    .map(Some)
}

/// The opening group of a binary root request: the context's group, whose
/// setup group is its own index or, when the root opens several groups, zero
/// (the slots of a grouped root share the registered setup).
pub(super) fn binary_root_group(
    context: &ProofContext,
    root_layout: &akita_params::OpeningClaimsLayout,
    setup_group: u64,
) -> Option<usize> {
    let group = context.group_index()?;
    let own = u64::try_from(group).ok()? == setup_group;
    (own || (root_layout.num_groups() > 1 && setup_group == 0)).then_some(group)
}

/// A grouped root slot's U view and D payload (order 3), before the shared
/// column challenges: the singleton's preparation of a word-only slot, with the
/// slot's rebased plan.
fn prepare_grouped_slot<F, E>(
    backend: &CpuBackend<F, E>,
    binding: OperationBinding,
    context: &ProofContext,
    handle: &CommitmentHandle<F, E>,
    request: &akita_types::binary_source::GroupedSlotWitnessRequest,
) -> Result<(Vec<F>, Box<dyn std::any::Any + Send + Sync>), AkitaError>
where
    F: Field + CanonicalEncoding + 'static,
    E: Field + 'static,
{
    let manifest = &request.manifest;
    let source = handle.committed.source.binary_source().ok_or_else(|| {
        AkitaError::InvalidInput("grouped slot handle has no binary source".into())
    })?;
    let carriers = source.attached()?;
    let (schedule, root_layout) = binding.scope_lease().proof_plan()?;
    let destination_ring = schedule
        .recursive_folds
        .first()
        .map_or(schedule.terminal.d_a(), |fold| fold.params.d_a());
    let domain_len = akita_params::witness_commitment_domain_len(
        schedule.root.output_witness_len,
        destination_ring,
    )?;
    manifest.validate_carrier(&handle.committed.parameters)?;
    request.claim.validate(manifest.descriptor())?;
    let group = binary_root_group(context, &root_layout, manifest.setup_group());
    let expected = akita_types::binary_source::BinaryRootWitnessPlan::for_profile(
        manifest.descriptor(),
        manifest.a_rank(),
        destination_ring,
        manifest.field_profile(),
        true,
        0,
    )?
    .rebased(request.plan.repacking().base(), domain_len)?;
    if handle.owner != backend.owner_id()
        || context.fold_level() != 0
        || group.is_none()
        || root_layout.num_groups() < 2
        || manifest != &source.manifest
        || handle.committed.parameters != source.carrier_profile
        || schedule
            .root
            .params
            .group_params(&root_layout, group.unwrap_or(0))?
            .profile
            != source.carrier_profile
        || handle.committed.retained.is_some()
        || expected.repacking() != request.plan.repacking()
        || request.plan.descriptor() != manifest.descriptor()
    {
        return Err(AkitaError::InvalidInput(
            "grouped slot request differs from its admitted commitment".into(),
        ));
    }
    let span = tracing::info_span!("binary_root_row_partials").entered();
    let partials = crate::binary_root::evaluation::packed_row_partials(
        manifest.descriptor(),
        &request.claim,
        &carriers.sources,
    )?;
    drop(span);
    let span = tracing::info_span!("binary_root_d_payload").entered();
    let payload = backend.binary_digit_setup.commitment::<F>(
        &source.setup_seed,
        manifest.d_label(true, 0)?,
        &partials,
    )?;
    drop(span);
    binding
        .scope_lease()
        .admit_commitment(context, handle.committed.commitment_id)?;
    Ok((
        payload,
        Box::new(BinaryRootPreparation {
            binding,
            source: source.clone(),
            claim: Some(request.claim.clone()),
            prime_digits: Vec::new(),
            plan: request.plan.clone(),
            partials,
            ordinary_segments: Vec::new(),
        }),
    ))
}

/// Every slot's response at its challenges, written into one outgoing table;
/// `None` when a response leaves its interval.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_grouped_root<F, E>(
    backend: &CpuBackend<F, E>,
    session: &CpuProofSessionHandle,
    context: &ProofContext,
    preparations: &[&(dyn std::any::Any + Send + Sync)],
    challenges: &[akita_challenges::Challenges],
    logical_len: usize,
    destination_ring_dimension: usize,
) -> Result<Option<CpuWitnessHandle>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: Field,
{
    let binding = backend.binding(session, context)?;
    let (schedule, root_layout) = binding.scope_lease().proof_plan()?;
    let domain_len =
        akita_params::witness_commitment_domain_len(logical_len, destination_ring_dimension)?;
    if context.fold_level() != 0
        || context.group_index().is_some()
        || logical_len != schedule.root.output_witness_len
        || preparations.len() < 2
        || preparations.len() != challenges.len()
        || preparations.len() != root_layout.num_groups()
    {
        return Err(AkitaError::InvalidInput(
            "grouped root build differs from its admitted successor".into(),
        ));
    }
    let mut table = Vec::new();
    table
        .try_reserve_exact(domain_len)
        .map_err(|_| AkitaError::InvalidInput("grouped root witness allocation failed".into()))?;
    table.resize(domain_len, 0i8);
    for (preparation, challenges) in preparations.iter().zip(challenges) {
        let preparation = preparation
            .downcast_ref::<BinaryRootPreparation>()
            .ok_or_else(|| AkitaError::InvalidInput("grouped root preparation mismatch".into()))?;
        backend.validate_binding(&preparation.binding)?;
        preparation.binding.validate_lineage(&binding)?;
        let claim = preparation.claim.as_ref().ok_or(AkitaError::InvalidProof)?;
        if preparation.plan.repacking().domain_len() != domain_len
            || preparation.plan.repacking().destination_ring_dimension()
                != destination_ring_dimension
        {
            return Err(AkitaError::InvalidInput(
                "grouped slot plan differs from the common witness".into(),
            ));
        }
        let source = &preparation.source;
        let carriers = source.attached()?;
        let span = tracing::info_span!("binary_root_probe_response").entered();
        let Some(response) = fold_packed(
            source.manifest.descriptor(),
            &carriers.sources,
            challenges,
            akita_challenges::FoldChallengeDistribution::BinaryRoot,
        )?
        else {
            return Ok(None);
        };
        drop(span);
        let response_digits = crate::binary_root::BinaryRootRelation::response_digits(&response)?;
        let evaluation = crate::binary_root::BinaryEvaluationWitness::build(
            source.manifest.descriptor(),
            claim,
            &preparation.partials,
            &response,
            challenges,
            source.manifest.field_profile().modulus(),
        )?;
        *source
            .accepted
            .lock()
            .map_err(|_| AkitaError::Internal("binary accepted response cache poisoned".into()))? =
            Some(AcceptedResponse {
                challenges: challenges.clone(),
                response,
                residuals: None,
            });
        let span = tracing::info_span!("binary_root_repack").entered();
        let natural: [&[i8]; 5] = [
            &response_digits,
            &source.image_digits,
            preparation.partials.as_slice(),
            evaluation.parity_digits.as_slice(),
            evaluation.value_digits.as_slice(),
        ];
        preparation
            .plan
            .repacking()
            .repack_into(&natural, &mut table)?;
        drop(span);
    }
    if table.get(logical_len..).is_none_or(|tail| tail.iter().any(|&digit| digit != 0)) {
        return Err(AkitaError::InvalidInput(
            "grouped root segments exceed the admitted live witness".into(),
        ));
    }
    table.truncate(logical_len);
    let _span = tracing::info_span!("binary_root_import_witness").entered();
    super::binary_root_sessions::import_root_witness(
        backend,
        session,
        context,
        table,
        destination_ring_dimension,
    )
    .map(Some)
}

/// Extract the authenticated owner's carriers in canonical low-column-bit order.
fn field_switch_source<F, E>(
    backend: &CpuBackend<F, E>,
    binding: &OperationBinding,
    context: &ProofContext,
    handle: &CommitmentHandle<F, E>,
    request: &akita_types::binary_source::BinaryFieldSwitchSourceRequest,
) -> Result<(Vec<F>, Box<dyn std::any::Any + Send + Sync>), AkitaError>
where
    F: Field + CanonicalEncoding + 'static,
    E: Field + 'static,
{
    let source = handle.committed.source.binary_source().ok_or_else(|| {
        AkitaError::InvalidInput("field switch requires a binary source handle".into())
    })?;
    request
        .manifest
        .validate_carrier(&handle.committed.parameters)?;
    let (schedule, root_layout) = binding.scope_lease().proof_plan()?;
    let group = binary_root_group(context, &root_layout, request.manifest.setup_group());
    if handle.owner != backend.owner_id()
        || context.fold_level() != 0
        || group.is_none()
        || request.manifest != source.manifest
        || schedule
            .root
            .params
            .group_params(&root_layout, group.unwrap_or(0))?
            .profile
            != source.carrier_profile
        || handle.committed.parameters != source.carrier_profile
        || handle.committed.retained.is_some()
    {
        return Err(AkitaError::InvalidInput(
            "field-switch source owner mismatch".into(),
        ));
    }
    let _span = tracing::info_span!("binary_field_switch_source").entered();
    let descriptor = request.manifest.descriptor();
    let owner = descriptor
        .polynomials()
        .iter()
        .position(|id| id == &request.polynomial)
        .ok_or_else(|| AkitaError::InvalidInput("unknown binary polynomial".into()))?;
    let index = descriptor.index_map();
    let owner_start =
        checked::product([owner, index.padded_carriers()]).ok_or(AkitaError::InvalidProof)?;
    // The owner's kernel-order run, shared with the commitment: the prover
    // reads it in place instead of a logical-order copy.
    let carriers = akita_types::binary_source::BinaryKernelCarriers::new(
        source.attached()?.sources.clone(),
        owner_start,
        index.padded_carriers(),
        index.columns(),
    )?;
    binding
        .scope_lease()
        .admit_commitment(context, handle.committed.commitment_id)?;
    Ok((Vec::new(), Box::new(carriers)))
}
