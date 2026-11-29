//! A grouped P128 root: several separately committed binary sources, each with
//! one word claim, opened by one root (`specs/binary-source-grouped-p128.md`).
//!
//! Each slot keeps its singleton root's frontend: field switch, D payload,
//! column challenges, response and seven projections. Its coefficient map is
//! the singleton's, moved up the common outgoing witness
//! ([`BinaryRootWitnessPlan::rebased`]); the slots share that witness, one
//! independent row batch, Stage 1, Stage 2 and one Stage 3 over the typed
//! prefix of the slot whose geometry dominates every other (the envelope,
//! [`BinaryTypedPrefix::check_envelope`]).

use core::ops::Range;

use akita_error::{checked, AkitaError};
use akita_params::binary_setup::BinaryFieldProfile;
use akita_transcript::{ProofChannel, ProtocolSiteId, SITE_FAMILY_ROOT_STATEMENT};
use jolt_field::{CanonicalEncoding, ExtField, Field};

use super::{
    BinaryAOperand, BinaryAProduct, BinaryCommittedGroupManifest, BinaryRootPublic,
    BinaryRootWitnessPlan, BinaryTerminalClaim, BinaryTypedPrefix, BinaryWordClaim,
    TypedPrefixWeights,
};
use crate::native_root_relation::NativeRootWeights;
use crate::root_repacking::REBASE_ALIGNMENT;
use crate::AkitaSetupDescriptor;

/// Largest number of slots one grouped root opens.
pub const GROUPED_ROOT_MAX_SLOTS: usize = 8;

/// Per-query target a grouped row's grinding plan is derived at (it is
/// certified at 128 bits; singleton rows keep their pinned 128-bit plans).
pub const GROUPED_ROOT_TARGET_BITS: u16 = 129;

/// Statement version absorbed before the slots' records.
pub const GROUPED_ROOT_VERSION: &[u8] = b"akita/binary-source/grouped-root/p128/v1";

/// Polynomial identifier of the role-free envelope manifest
/// ([`GroupedRootLayout::envelope_manifest`]): no slot's id, so the envelope
/// prefix's identity does not depend on which slot (role) is the envelope.
pub const GROUPED_ENVELOPE_POLYNOMIAL_ID: [u8; 32] = *b"akita/grouped-root/envelope/v1\0\0";

/// Carrier digest of the role-free envelope manifest: it names a setup prefix,
/// not a committed source, so it carries no slot's carrier profile.
pub const GROUPED_ENVELOPE_CARRIER: [u8; 32] = *b"akita/grouped-root/no-carrier/v1";

/// Placement of every slot's coefficient map in the common outgoing witness:
/// slot by slot, each at the first multiple of 1024 after the previous one's
/// live cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupedRootLayout {
    bases: Vec<usize>,
    live_end: usize,
    envelope: usize,
    envelope_manifest: BinaryCommittedGroupManifest,
}

impl GroupedRootLayout {
    /// Check the slots and place them. Every slot is a word-only P128 source
    /// of one polynomial with its own polynomial identifier, and one slot's
    /// geometry (A block rows, columns, A blocks) dominates every other.
    pub fn new(
        manifests: &[&BinaryCommittedGroupManifest],
        destination_ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        if !(2..=GROUPED_ROOT_MAX_SLOTS).contains(&manifests.len()) {
            return Err(AkitaError::InvalidInput(
                "a grouped root opens two to eight slots".into(),
            ));
        }
        let mut bases = Vec::with_capacity(manifests.len());
        let mut end = 0usize;
        for (index, manifest) in manifests.iter().enumerate() {
            manifest.validate()?;
            let descriptor = manifest.descriptor();
            if manifest.field_profile() != BinaryFieldProfile::P128
                || descriptor.polynomials().len() != 1
                || manifest.setup_group() != 0
                || manifests[..index]
                    .iter()
                    .any(|other| other.descriptor().polynomials() == descriptor.polynomials())
            {
                return Err(AkitaError::InvalidInput(
                    "a grouped slot is one P128 polynomial of setup group zero with its own id"
                        .into(),
                ));
            }
            let plan = slot_plan(manifest, destination_ring_dimension)?;
            let base = checked::align_up(end, REBASE_ALIGNMENT).ok_or(AkitaError::InvalidProof)?;
            end = checked::sum([base, plan.repacking().live_len()])
                .ok_or(AkitaError::InvalidProof)?;
            bases.push(base);
        }
        let geometry = |manifest: &BinaryCommittedGroupManifest| {
            let index = manifest.descriptor().index_map();
            (index.a_block_rows(), index.columns(), index.a_blocks())
        };
        let envelope = (0..manifests.len())
            .find(|&candidate| {
                let (rows, columns, blocks) = geometry(manifests[candidate]);
                manifests.iter().all(|other| {
                    let (other_rows, other_columns, other_blocks) = geometry(other);
                    other_rows <= rows && other_columns <= columns && other_blocks <= blocks
                })
            })
            .ok_or_else(|| {
                AkitaError::InvalidInput("no grouped slot's geometry dominates the others".into())
            })?;
        // Slots of equal geometry give equal role-free manifests: no tie rule
        // is needed.
        let envelope_manifest = manifests[envelope]
            .role_free(GROUPED_ENVELOPE_POLYNOMIAL_ID, GROUPED_ENVELOPE_CARRIER)?;
        Ok(Self {
            bases,
            live_end: end,
            envelope,
            envelope_manifest,
        })
    }

    /// First address of every slot's coefficient map, in slot order.
    pub fn bases(&self) -> &[usize] {
        &self.bases
    }

    /// Cells through the last slot's live cells: the least outgoing witness.
    pub fn live_end(&self) -> usize {
        self.live_end
    }

    /// A slot whose geometry dominates every other (the first such slot).
    pub fn envelope(&self) -> usize {
        self.envelope
    }

    /// The envelope's geometry (index map, lanes, setup group, field) under a
    /// role-free polynomial id and carrier digest: the manifest of the typed
    /// prefix that holds every slot's setup, and of its identity. It depends
    /// on the envelope's size only, never on its role or carrier.
    pub fn envelope_manifest(&self) -> &BinaryCommittedGroupManifest {
        &self.envelope_manifest
    }
}

/// A slot's singleton plan at address zero (word claim, no prime plane).
fn slot_plan(
    manifest: &BinaryCommittedGroupManifest,
    destination_ring_dimension: usize,
) -> Result<BinaryRootWitnessPlan, AkitaError> {
    BinaryRootWitnessPlan::for_profile(
        manifest.descriptor(),
        manifest.a_rank(),
        destination_ring_dimension,
        manifest.field_profile(),
        true,
        0,
    )
}

/// The role-free envelope's typed prefix: the one Stage 3 table of a grouped root.
pub fn grouped_envelope_prefix(
    manifests: &[&BinaryCommittedGroupManifest],
    destination_ring_dimension: usize,
) -> Result<BinaryTypedPrefix, AkitaError> {
    let layout = GroupedRootLayout::new(manifests, destination_ring_dimension)?;
    BinaryTypedPrefix::new(
        layout.envelope_manifest(),
        true,
        0,
        destination_ring_dimension,
    )
}

/// Bind a grouped root's statement at order 0: the version, the slot count,
/// then every slot's manifest, word claim and commitment rows, in slot order,
/// each record carrying its slot index.
pub fn grouped_root_statement<F, E, S>(
    state: &mut S,
    slots: &[(&BinaryCommittedGroupManifest, &BinaryWordClaim, &[F])],
) -> Result<(), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    S: ProofChannel,
{
    if !(2..=GROUPED_ROOT_MAX_SLOTS).contains(&slots.len()) {
        return Err(AkitaError::InvalidInput(
            "a grouped root opens two to eight slots".into(),
        ));
    }
    let mut header = GROUPED_ROOT_VERSION.to_vec();
    header.extend_from_slice(&(slots.len() as u64).to_le_bytes());
    akita_transcript::public_bytes(
        state,
        ProtocolSiteId {
            family: SITE_FAMILY_ROOT_STATEMENT,
            stage: GROUPED_STATEMENT_STAGE,
            ..ProtocolSiteId::default()
        },
        &header,
    )?;
    for (group, (manifest, claim, commitment)) in slots.iter().enumerate() {
        manifest.validate()?;
        manifest
            .field_profile()
            .admit_root(akita_params::field_modulus::<F>()?, E::DEGREE)?;
        if commitment.len() != manifest.payload_coefficients()? {
            return Err(AkitaError::InvalidInput(
                "grouped slot payload shape mismatch".into(),
            ));
        }
        claim.validate(manifest.descriptor())?;
        let group = u32::try_from(group).map_err(|_| AkitaError::InvalidProof)?;
        for (stage, bytes) in [
            (3, manifest.canonical_bytes()),
            (4, claim.canonical_bytes()),
        ] {
            akita_transcript::public_bytes(
                state,
                ProtocolSiteId {
                    family: SITE_FAMILY_ROOT_STATEMENT,
                    stage,
                    group,
                    ..ProtocolSiteId::default()
                },
                &bytes,
            )?;
        }
        let lifted = commitment
            .iter()
            .copied()
            .map(E::lift_base)
            .collect::<Vec<_>>();
        akita_transcript::public_extensions::<F, E, _>(
            state,
            crate::FoldSite::RootCommitment {
                group: group as usize,
                ring_dimension: manifest.b_ring_dimension(),
            }
            .id()?,
            &lifted,
        )?;
    }
    Ok(())
}

/// Statement stage of the grouped header (the singleton uses 3 to 7).
const GROUPED_STATEMENT_STAGE: u32 = 16;

/// The public inputs of one slot's relation rows.
pub struct GroupedSlotRelation<'a, E: Field> {
    pub challenges: &'a akita_challenges::Challenges,
    pub rho: &'a [[E; 648]],
    pub projected_values: &'a [i128],
    /// The slot's B commitment payload, lifted.
    pub commitment: &'a [E],
    /// The slot's D payload, lifted.
    pub d_payload: &'a [E],
    /// The prover's A; the verifier passes `None`.
    pub matrix: Option<BinaryAOperand<'a, E>>,
}

/// The public root of a grouped opening: one [`BinaryRootPublic`] per slot,
/// each over its rebased coefficient map, and their batch ranges in slot order.
#[derive(Clone, Debug)]
pub struct GroupedRootPublic {
    layout: GroupedRootLayout,
    manifests: Vec<BinaryCommittedGroupManifest>,
    slots: Vec<BinaryRootPublic>,
    batches: Vec<Range<usize>>,
    destination_ring_dimension: usize,
}

impl GroupedRootPublic {
    /// Every slot's public root after its field switch (`terminals` in slot
    /// order), in a common outgoing witness of `logical_len` cells.
    pub fn new(
        manifests: &[&BinaryCommittedGroupManifest],
        terminals: &[BinaryTerminalClaim],
        setup: &AkitaSetupDescriptor,
        logical_len: usize,
        destination_ring_dimension: usize,
    ) -> Result<Self, AkitaError> {
        let layout = GroupedRootLayout::new(manifests, destination_ring_dimension)?;
        if terminals.len() != manifests.len() || layout.live_end() > logical_len {
            return Err(AkitaError::InvalidInput(
                "grouped root terminals or outgoing witness do not match its slots".into(),
            ));
        }
        let mut slots = Vec::with_capacity(manifests.len());
        let mut batches = Vec::with_capacity(manifests.len());
        let mut start = 0usize;
        for ((manifest, terminal), &base) in manifests.iter().zip(terminals).zip(layout.bases()) {
            let slot = BinaryRootPublic::grouped_slot(
                manifest,
                terminal,
                setup,
                logical_len,
                destination_ring_dimension,
                base,
            )?;
            let range =
                checked::range(start, slot.batch_count()).ok_or(AkitaError::InvalidProof)?;
            start = range.end;
            batches.push(range);
            slots.push(slot);
        }
        Ok(Self {
            layout,
            manifests: manifests
                .iter()
                .map(|manifest| (*manifest).clone())
                .collect(),
            slots,
            batches,
            destination_ring_dimension,
        })
    }

    /// Let slot `slot` read B and D setup columns from expanded tables
    /// ([`BinaryRootPublic::with_digit_setup`]); the weights are unchanged.
    pub fn with_slot_digit_setup(
        mut self,
        slot: usize,
        tables: Vec<std::sync::Arc<super::BinaryDigitSetupColumns>>,
    ) -> Self {
        if let Some(public) = self.slots.get_mut(slot) {
            *public = public.clone().with_digit_setup(tables);
        }
        self
    }

    pub fn layout(&self) -> &GroupedRootLayout {
        &self.layout
    }

    pub fn slots(&self) -> &[BinaryRootPublic] {
        &self.slots
    }

    /// Independent row coefficients of every slot, in slot order.
    pub fn batch_count(&self) -> usize {
        self.batches.last().map_or(0, |range| range.end)
    }

    /// Slot `slot`'s range of the common batch.
    pub fn slot_batches<'b, E>(
        &self,
        slot: usize,
        batches: &'b [E],
    ) -> Result<&'b [E], AkitaError> {
        if batches.len() != self.batch_count() {
            return Err(AkitaError::InvalidProof);
        }
        let range = self.batches.get(slot).ok_or(AkitaError::InvalidProof)?;
        batches.get(range.clone()).ok_or(AkitaError::InvalidProof)
    }

    /// The common outgoing domain.
    pub fn domain_len(&self) -> Result<usize, AkitaError> {
        Ok(self
            .slots
            .first()
            .ok_or(AkitaError::InvalidProof)?
            .plan()
            .repacking()
            .domain_len())
    }

    /// The relation of every slot on the common witness, and the negative-bit
    /// terms (none: no slot has an ordinary group). Each slot reads its own
    /// batch range; no row reads two slots.
    pub fn relation<F: Field, E: ExtField<F>>(
        &self,
        inputs: Vec<GroupedSlotRelation<'_, E>>,
        alpha: E,
        batches: &[E],
    ) -> Result<(NativeRootWeights<E>, Vec<(usize, E)>), AkitaError> {
        if inputs.len() != self.slots.len() {
            return Err(AkitaError::InvalidProof);
        }
        let mut parts = Vec::with_capacity(inputs.len());
        let mut negative = Vec::new();
        for (index, (slot, input)) in self.slots.iter().zip(inputs).enumerate() {
            let (weights, bits) = slot.relation::<F, E>(
                input.challenges,
                alpha,
                self.slot_batches(index, batches)?,
                input.rho,
                input.projected_values,
                input.commitment,
                input.d_payload,
                None,
                input.matrix,
            )?;
            negative.extend(bits);
            parts.push(weights);
        }
        Ok((
            NativeRootWeights::merge(self.domain_len()?, parts, E::zero())?,
            negative,
        ))
    }

    /// The relation's claim without the column challenges (as
    /// [`BinaryRootPublic::relation_claim`]), summed over the slots.
    pub fn relation_claim<F: Field, E: ExtField<F>>(
        &self,
        alpha: E,
        batches: &[E],
        inputs: &[(&[[E; 648]], &[i128], &[E], &[E])],
    ) -> Result<Option<E>, AkitaError> {
        if inputs.len() != self.slots.len() {
            return Err(AkitaError::InvalidProof);
        }
        let mut total = E::zero();
        for (index, (slot, (rho, projected, commitment, d_payload))) in
            self.slots.iter().zip(inputs).enumerate()
        {
            let Some(claim) = slot.relation_claim::<F, E>(
                alpha,
                self.slot_batches(index, batches)?,
                rho,
                projected,
                commitment,
                d_payload,
            )?
            else {
                return Ok(None);
            };
            total += claim;
        }
        Ok(Some(total))
    }

    /// Every slot's local typed prefix, in slot order (each the singleton's).
    pub fn local_prefixes(&self) -> Result<Vec<BinaryTypedPrefix>, AkitaError> {
        self.manifests
            .iter()
            .map(|manifest| {
                BinaryTypedPrefix::new(manifest, true, 0, self.destination_ring_dimension)
            })
            .collect()
    }

    /// The Stage 3 weight at `stage3_point`: every slot's A product and B/D
    /// digit weight laid out on the envelope prefix (verifier side).
    pub fn stage3_weight<E: Field>(
        &self,
        envelope: &BinaryTypedPrefix,
        stage3_point: &[E],
        root_point: &[E],
        alpha: E,
        batches: &[E],
        rho: &[&[[E; 648]]],
    ) -> Result<E, AkitaError> {
        let locals = self.local_prefixes()?;
        let prefix_len = checked::pow2(stage3_point.len()).ok_or(AkitaError::InvalidProof)?;
        let mut total = E::zero();
        for (index, ((slot, local), manifest)) in self
            .slots
            .iter()
            .zip(&locals)
            .zip(&self.manifests)
            .enumerate()
        {
            let translation = local.grouped_translation(manifest, slot.plan(), envelope)?;
            let rho = *rho.get(index).ok_or(AkitaError::InvalidProof)?;
            let a = BinaryAProduct::translated(
                slot.plan(),
                rho,
                root_point,
                prefix_len,
                translation.response_start(),
            )?;
            let authentication = slot.authentication_batches(self.slot_batches(index, batches)?)?;
            total += a.evaluate(stage3_point)?
                + translation.digit_weight(stage3_point, root_point, alpha, authentication)?;
        }
        Ok(total)
    }

    /// The Stage 3 weight blocks of every slot on the envelope prefix, summed
    /// (prover side, [`TypedPrefixWeights::sum`]).
    pub fn stage3_blocks<E: Field>(
        &self,
        envelope: &BinaryTypedPrefix,
        prefix_len: usize,
        root_point: &[E],
        alpha: E,
        batches: &[E],
        rho: &[&[[E; 648]]],
    ) -> Result<TypedPrefixWeights<E>, AkitaError> {
        let locals = self.local_prefixes()?;
        let mut parts = Vec::with_capacity(self.slots.len());
        for (index, ((slot, local), manifest)) in self
            .slots
            .iter()
            .zip(&locals)
            .zip(&self.manifests)
            .enumerate()
        {
            let translation = local.grouped_translation(manifest, slot.plan(), envelope)?;
            let rho = *rho.get(index).ok_or(AkitaError::InvalidProof)?;
            let a = BinaryAProduct::translated(
                slot.plan(),
                rho,
                root_point,
                prefix_len,
                translation.response_start(),
            )?;
            let authentication = slot.authentication_batches(self.slot_batches(index, batches)?)?;
            parts.push(translation.prover_weight_blocks(
                &a,
                root_point,
                alpha,
                authentication,
                prefix_len,
            )?);
        }
        TypedPrefixWeights::sum(parts)
    }
}
