//! Session construction, canonical Akita proof atoms and diagnostic site records.

use akita_error::{narrowing::usize_to_u64, AkitaError};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use jolt_transcript::{
    protocol_tag, BytesMsg, ChallengeCodec, DigestHash, DigestHasher, Shake128, DIGEST_HASH,
    TAG_BYTES,
};
use sha3::Digest;
#[cfg(feature = "prover")]
use spongefish::ProverState;
use spongefish::{
    Encoding, FromNarg, NargReader, SessionId, Transcript, VerificationError, VerifierState,
};
use std::marker::PhantomData;
#[cfg(feature = "prover")]
use std::sync::LazyLock;

use crate::{ProverChannel, VerifierChannel};

mod channel;
mod digest;
mod nonce;
mod private;
mod site;
pub use channel::ProofChannel;
pub use digest::{field_digest, receive_field_digest, send_field_digest, FIELD_DIGEST_BYTES};
pub use nonce::{nonce_encoded_len, nonce_max_bytes, receive_nonce, send_nonce, NonceAtom};
pub use private::{
    exchange_extension_group, exchange_public_extension_group, extension_slots, public_extensions,
    receive_field_group, send_field_group, PrivateProofChannel,
};

/// Proof channel and proof-stream format version, named by [`PROTOCOL_TAG`].
///
/// Version 8 fixes:
///
/// - **The challenge codec.** Jolt's pooled rejection codec, within total
///   variation `2^-161` of uniform per message; pools of 4-byte fields round
///   their candidate count up to even.
/// - **The proof-of-work layout.** The least nonce below `2^(bits + 7)`, sent
///   as canonical LEB128 and absorbed as one `u64` little-endian word, then
///   [`GRINDING_CHECK_BYTES`](crate::GRINDING_CHECK_BYTES) check bytes. The
///   fold-response nonce is sent and absorbed the same way.
/// - **The absorb layout.** Positional and word aligned. No message carries
///   a label; its place in the schedule identifies it. Every absorb and every
///   squeeze covers whole 8-byte words. A message whose length bound data
///   fixes is absorbed as its wire bytes, zero-padded to a word; a length
///   only the prover knows is absorbed as one `u64` word before the bytes.
/// - **The sparse-message codec.** One fold-challenge message per commitment
///   group, squeezed directly after the fold's proof of work with nothing
///   absorbed in between. Its length is the candidate bits rounded up to
///   whole words, and candidate `c` occupies bits `[c·K, (c + 1)·K)` of the
///   message read as little-endian `u64` words.
///
/// The fold draw absorbs no payload, so these values are bound only by this
/// version and change it when they change: the `OperatorNormRejection`
/// constants, the pool rates that set a sparse message's length, and the
/// meaning of the coefficient-packing draw domain.
pub const PROTOCOL_VERSION: u32 = 8;

/// Akita protocol tag, absorbed first in every Akita sub-transcript: the
/// protocol name, [`PROTOCOL_VERSION`] and the digest hash
/// ([`jolt_transcript::DIGEST_HASH`]), zero-padded to 32 bytes:
/// `akita-pcs/transcript/v8/sha3`, or `akita-pcs/transcript/v8/keccak` under
/// `keccak256-digests`.
///
/// Akita absorbs it whether it runs in its own session or inside a caller's.
/// Naming the digest hash keeps a proof made under one selection from
/// verifying under the other. The tag does not name the sponge: a different
/// sponge is a different hash function and already changes every output.
pub const PROTOCOL_TAG: [u8; TAG_BYTES] = protocol_tag(match DIGEST_HASH {
    DigestHash::Sha3_256 => b"akita-pcs/transcript/v8/sha3".as_slice(),
    DigestHash::Keccak256 => b"akita-pcs/transcript/v8/keccak".as_slice(),
});

/// Spongefish session tag of a standalone Akita proof.
pub const STANDALONE_SESSION_TAG: [u8; TAG_BYTES] =
    protocol_tag(b"akita-pcs/standalone-session/v8");

/// Domain tag hashed ahead of a root commitment's canonical bytes.
pub const COMMITMENT_DIGEST_TAG: [u8; TAG_BYTES] = protocol_tag(b"akita-pcs/commitment-digest/v8");

/// Byte length of a root-commitment digest.
pub const COMMITMENT_DIGEST_LEN: usize = 32;

/// Domain tag stored in every diagnostic context record.
pub const CONTEXT_DOMAIN: [u8; 32] = *b"akita-pcs/native-context/v8\0\0\0\0\0";

/// Bytes in one transcript word. Every absorb and every squeeze covers whole
/// words, so a sponge over `u64` lanes reproduces the byte sponge exactly.
const WORD_BYTES: usize = 8;

/// Stable family identifier for standard and batched sumcheck sites.
pub const SITE_FAMILY_SUMCHECK: u32 = 1;
/// Stable family identifier for extension-opening reduction messages.
pub const SITE_FAMILY_EXTENSION_OPENING_REDUCTION: u32 = 2;
/// Stable family identifier for stage-2 terminal claims.
pub const SITE_FAMILY_STAGE2: u32 = 3;
/// Stable family identifier for stage-1 late oracle claims.
pub const SITE_FAMILY_STAGE1: u32 = 4;
/// Stable family identifier for physical-L2 proof values.
pub const SITE_FAMILY_PHYSICAL_L2: u32 = 5;
/// Stable family identifier for recursive setup-product stage 3.
pub const SITE_FAMILY_STAGE3: u32 = 6;
/// Stable family identifier for fold-challenge draws.
pub const SITE_FAMILY_FOLD_CHALLENGE: u32 = 7;
/// Stable family identifier for ring-relation opening payloads.
pub const SITE_FAMILY_OPENING_PAYLOAD: u32 = 8;
/// Stable family identifier for derived fold-opening values.
pub const SITE_FAMILY_FOLD_BINDING: u32 = 9;
/// Stable family identifier for the successor witness binding.
pub const SITE_FAMILY_NEXT_WITNESS: u32 = 10;
/// Stable family identifier for root public commitments and opening points.
pub const SITE_FAMILY_ROOT_STATEMENT: u32 = 11;
/// Stable family identifier for terminal response messages.
pub const SITE_FAMILY_TERMINAL: u32 = 12;
/// Stable family identifier for the protocol tag and descriptor.
pub const SITE_FAMILY_INSTANCE: u32 = 13;
/// Projected-L2 norm-check messages (#538). Family 14 belongs to the
/// zero-knowledge proof stream (`specs/projected-l2-norm-check.md`, Protocol:
/// messages and transcript order).
pub const SITE_FAMILY_PROJECTED_L2: u32 = 15;

/// Proof-stream operation kind recorded by diagnostic context metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ProtocolMessageKind {
    /// A public or derived value supplied outside the argument string.
    PublicValue = 1,
    /// A bounded variable payload's length atom.
    ProofLength = 2,
    /// One or more canonical proof atoms.
    ProofAtoms = 3,
    /// A verifier challenge group.
    Challenge = 4,
    /// A proof-of-work nonce.
    GrindingNonce = 5,
    /// The check bytes squeezed by a proof-of-work step.
    GrindingCheck = 6,
    /// A fold-response search nonce atom.
    FoldResponseNonce = 7,
}

/// Canonical 32-byte identity of one protocol site.
///
/// Unused coordinates are zero. Callers derive every coordinate from validated
/// public schedule state; proof input never selects a site.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProtocolSiteId {
    /// Protocol family, such as sumcheck or folding.
    pub family: u32,
    /// Invocation within the enclosing public schedule.
    pub invocation: u32,
    /// Recursive fold level.
    pub level: u32,
    /// Stage within a level.
    pub stage: u32,
    /// Round within a stage.
    pub round: u32,
    /// Commitment group within a round.
    pub group: u32,
    /// Element index within a challenge group.
    pub limb: u32,
    /// Family-specific public discriminator, such as grinding widths.
    pub detail: u32,
}

impl ProtocolSiteId {
    /// Encode this site identity as eight little-endian `u32` words.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 32] {
        let words = [
            self.family,
            self.invocation,
            self.level,
            self.stage,
            self.round,
            self.group,
            self.limb,
            self.detail,
        ];
        let mut encoded = [0u8; 32];
        let mut index = 0;
        while index < 32 {
            encoded[index] = words[index / 4].to_le_bytes()[index % 4];
            index += 1;
        }
        encoded
    }
}

/// Fixed-width diagnostic record identifying logical message and challenge groups.
///
/// Records are never absorbed. They describe the proof stream for logging and
/// structural tests only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProtocolContextRecord {
    /// Fixed domain for all Akita context records.
    pub domain: [u8; 32],
    /// Context-record format version.
    pub version: u32,
    /// Canonical protocol-site identity.
    pub site_id: [u8; 32],
    /// Message or challenge kind.
    pub kind: u32,
    /// Number of fixed-width atoms in the group.
    pub atom_count: u64,
    /// Total canonical encoded bytes in the group.
    pub encoded_bytes: u64,
    /// Number of challenge bytes squeezed after the record.
    pub challenge_bytes: u64,
}

impl ProtocolContextRecord {
    /// Construct a versioned context record.
    #[must_use]
    pub const fn new(
        site_id: [u8; 32],
        kind: u32,
        atom_count: u64,
        encoded_bytes: u64,
        challenge_bytes: u64,
    ) -> Self {
        Self {
            domain: CONTEXT_DOMAIN,
            version: PROTOCOL_VERSION,
            site_id,
            kind,
            atom_count,
            encoded_bytes,
            challenge_bytes,
        }
    }
}

fn standalone_session_id() -> SessionId {
    spongefish::derive_session_id::<Shake128>(&STANDALONE_SESSION_TAG)
}

/// Construct a standalone prover channel bound to [`STANDALONE_SESSION_TAG`]
/// and the caller's length-prefixed `session` bytes.
///
/// The channel carries no Akita statement yet; the proof entry absorbs it with
/// [`bind_instance`], as it does on a caller's channel.
#[cfg(feature = "prover")]
#[must_use]
pub fn new_prover_channel(session: &[u8]) -> ProverChannel {
    ProverState::new(&standalone_session_id(), &BytesMsg(session.to_vec()))
}

/// Construct a standalone verifier channel over one proof byte string.
#[must_use]
pub fn new_verifier_channel<'proof>(
    session: &[u8],
    proof: &'proof [u8],
) -> VerifierChannel<'proof> {
    VerifierState::new(&standalone_session_id(), &BytesMsg(session.to_vec()), proof)
}

/// Absorb the Akita protocol tag, then the canonical descriptor as a
/// [`BytesMsg`]: its `u64` little-endian length word, the bytes, then zero
/// padding to a word.
///
/// Every Akita proof entry calls this first, on its own channel or on a
/// caller's, so both modes bind the same statement before any challenge.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidInput`] when the record size overflows; a
/// verifier transcript is then rejected.
pub fn bind_instance<S: ProofChannel>(state: &mut S, descriptor: &[u8]) -> Result<(), AkitaError> {
    let mut bytes = PROTOCOL_TAG.to_vec();
    bytes.extend_from_slice(BytesMsg(descriptor.to_vec()).encode().as_ref());
    let site = ProtocolSiteId {
        family: SITE_FAMILY_INSTANCE,
        ..ProtocolSiteId::default()
    };
    public_bytes(state, site, &bytes)
}

/// 32-byte digest of one root commitment's canonical bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CommitmentDigest([u8; COMMITMENT_DIGEST_LEN]);

impl CommitmentDigest {
    /// Hash canonical commitment bytes.
    ///
    /// The digest is [`jolt_transcript::DIGEST_HASH`] of
    /// [`COMMITMENT_DIGEST_TAG`] followed by `bytes`. Callers pass the one
    /// canonical encoding of the commitment they then use.
    #[must_use]
    pub fn of_canonical_bytes(bytes: &[u8]) -> Self {
        let digest = DigestHasher::new()
            .chain_update(COMMITMENT_DIGEST_TAG)
            .chain_update(bytes)
            .finalize();
        let mut out = [0u8; COMMITMENT_DIGEST_LEN];
        out.copy_from_slice(&digest);
        Self(out)
    }

    /// Borrow the digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; COMMITMENT_DIGEST_LEN] {
        &self.0
    }
}

/// Permanently reject a verifier transcript after a semantic protocol failure.
///
/// Every later read fails and `check_eof` fails, even if the caller drops the
/// returned error.
pub fn reject(state: &mut VerifierChannel<'_>) -> AkitaError {
    let _ = Transcript::check(state, || false);
    AkitaError::InvalidProof
}

/// Return [`AkitaError::InvalidProof`] if `state` has already been rejected,
/// without consuming any proof bytes.
pub fn check_channel(state: &mut VerifierChannel<'_>) -> Result<(), AkitaError> {
    Transcript::check(state, || true).map_err(invalid_proof)
}

const fn invalid_proof(_: VerificationError) -> AkitaError {
    AkitaError::InvalidProof
}

/// A fixed-width, canonical field atom for proof transport.
///
/// Runtime proof shapes are enforced by schedule-derived receive loops in the
/// protocol crates; this decoder only accepts canonical representatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldAtom<F: CanonicalEncoding>(F);

impl<F: CanonicalEncoding> FieldAtom<F> {
    /// Wrap one field element for proof transport.
    #[must_use]
    pub const fn new(value: F) -> Self {
        Self(value)
    }

    /// Return the wrapped field element.
    #[must_use]
    pub const fn into_inner(self) -> F {
        self.0
    }
}

impl<F: CanonicalEncoding> Encoding for FieldAtom<F> {
    fn encode(&self) -> impl AsRef<[u8]> {
        AtomBytes::with_len(F::NUM_BYTES, |out| self.0.to_bytes_le(out))
    }
}

/// Encoded bytes of one proof atom, inline when they fit in 64 bytes.
///
/// Public atoms and received groups requiring padding are encoded before
/// absorption. Writing a short encoding inline avoids a heap allocation.
enum AtomBytes {
    Inline { bytes: InlineAtomBytes, len: usize },
    Heap(Vec<u8>),
}

#[repr(C, align(8))]
struct InlineAtomBytes([u8; 64]);

impl AtomBytes {
    fn with_len(len: usize, fill: impl FnOnce(&mut [u8])) -> Self {
        let mut bytes = InlineAtomBytes([0; 64]);
        if let Some(out) = bytes.0.get_mut(..len) {
            fill(out);
            Self::Inline { bytes, len }
        } else {
            let mut out = vec![0; len];
            fill(&mut out);
            Self::Heap(out)
        }
    }
}

impl AsRef<[u8]> for AtomBytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            // `with_len` builds `Inline` only when `len` fits the buffer.
            Self::Inline { bytes, len } => bytes.0.get(..*len).unwrap_or_default(),
            Self::Heap(bytes) => bytes,
        }
    }
}

impl<F: CanonicalEncoding> FromNarg for FieldAtom<F> {
    fn from_narg(reader: &mut NargReader<'_>) -> Result<Self, VerificationError> {
        let encoded = reader.take(F::NUM_BYTES)?;
        F::from_bytes_le_checked(encoded)
            .map(Self)
            .ok_or(VerificationError)
    }
}

/// Canonical extension-field proof atom: its base coordinates in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtensionAtom<F, E> {
    value: E,
    _base: PhantomData<F>,
}

impl<F, E> ExtensionAtom<F, E> {
    /// Wrap one extension element for proof transport.
    #[must_use]
    pub const fn new(value: E) -> Self {
        Self {
            value,
            _base: PhantomData,
        }
    }

    /// Return the wrapped extension element.
    #[must_use]
    pub fn into_inner(self) -> E {
        self.value
    }
}

impl<F, E> Encoding for ExtensionAtom<F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
{
    fn encode(&self) -> impl AsRef<[u8]> {
        let coefficients = self.value.to_base_vec();
        AtomBytes::with_len(coefficients.len() * F::NUM_BYTES, |out| {
            for (coefficient, chunk) in coefficients.iter().zip(out.chunks_exact_mut(F::NUM_BYTES))
            {
                coefficient.to_bytes_le(chunk);
            }
        })
    }
}

impl<F, E> FromNarg for ExtensionAtom<F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
{
    fn from_narg(reader: &mut NargReader<'_>) -> Result<Self, VerificationError> {
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(E::DEGREE)
            .map_err(|_| VerificationError)?;
        for _ in 0..E::DEGREE {
            coefficients.push(reader.read::<FieldAtom<F>>()?.into_inner());
        }
        Ok(Self::new(E::from_base_slice(&coefficients)))
    }
}

/// Absorbed form of a message whose length bound data fixes: its wire bytes,
/// then zero padding to the next word.
fn word_padded(bytes: &[u8]) -> Vec<u8> {
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(WORD_BYTES), 0);
    padded
}

/// Absorbed form of a length only the prover knows: one `u64` little-endian
/// word.
fn length_word(len: u32) -> [u8; WORD_BYTES] {
    u64::from(len).to_le_bytes()
}

/// Concatenated wire encodings of `atoms`.
fn encode_atoms<T: Encoding>(atoms: impl IntoIterator<Item = T>) -> Vec<u8> {
    let mut wire = Vec::new();
    for atom in atoms {
        wire.extend_from_slice(atom.encode().as_ref());
    }
    wire
}

/// Emit `wire` as one proof message, absorbed zero-padded to a word. An empty
/// message makes no absorb call, so it leaves the sponge as it was even right
/// after a squeeze.
fn send_padded(state: &mut ProverChannel, wire: &[u8]) {
    if wire.is_empty() {
        return;
    }
    state.prover_message_with(wire, word_padded, |wire, out| out.extend_from_slice(wire));
}

/// Emit `atoms` as one proof message, absorbed zero-padded to a word.
fn send_atoms<T: Encoding>(state: &mut ProverChannel, atoms: impl IntoIterator<Item = T>) {
    send_padded(state, &encode_atoms(atoms));
}

/// Receive `count` canonical atoms sent by [`send_atoms`], rejecting a
/// noncanonical one. The count must come from bound data. An empty group
/// makes no absorb call.
///
/// `canonical_byte_len` may be supplied only for fixed-width atoms whose
/// accepted wire bytes equal their encoding; only its word alignment is
/// read. Word-aligned groups can then absorb the consumed bytes directly.
/// Other atoms retain their encoder. The equality rests on two trait laws:
/// a checked decode ([`CanonicalEncoding::from_bytes_le_checked`]) accepts
/// only the bytes its value encodes to, and an extension element's base
/// coordinates round-trip through `from_base_slice` and `to_base_vec`.
fn receive_atoms<T: Encoding + FromNarg + Copy>(
    state: &mut VerifierChannel<'_>,
    count: usize,
    canonical_byte_len: Option<usize>,
) -> Result<Vec<T>, AkitaError> {
    let mut atoms = Vec::new();
    if atoms.try_reserve_exact(count).is_err() {
        return Err(reject(state));
    }
    if count == 0 {
        return Ok(atoms);
    }
    let decode = move |reader: &mut NargReader<'_>| {
        for _ in 0..count {
            atoms.push(T::from_narg(reader)?);
        }
        Ok(atoms)
    };
    if canonical_byte_len.is_some_and(|len| len.is_multiple_of(WORD_BYTES)) {
        state.prover_message_as(decode).map_err(invalid_proof)
    } else {
        state
            .prover_message_with(decode, |atoms| {
                word_padded(&encode_atoms(atoms.iter().copied()))
            })
            .map_err(invalid_proof)
    }
}

fn group_record(
    site: ProtocolSiteId,
    kind: ProtocolMessageKind,
    atom_count: Option<usize>,
    atom_bytes: usize,
) -> Result<ProtocolContextRecord, AkitaError> {
    let overflow = || AkitaError::InvalidInput("proof group record size overflows usize".into());
    let atom_count = atom_count.ok_or_else(overflow)?;
    let encoded_bytes = atom_count.checked_mul(atom_bytes).ok_or_else(overflow)?;
    Ok(ProtocolContextRecord::new(
        site.to_bytes(),
        kind as u32,
        usize_to_u64(atom_count, "proof group atom count")?,
        usize_to_u64(encoded_bytes, "proof group encoded byte count")?,
        0,
    ))
}

/// Emit a byte sequence as one proof message.
///
/// # Contract
///
/// The bytes are zero-padded to a word and their length is not absorbed, so
/// `b"abc"` and `b"abc\0"` leave the same sponge state. Callers must take the
/// length from data bound earlier, such as the schedule. A caller message of
/// variable length should use a length-prefixed encoding such as
/// `jolt_transcript::BytesMsg` instead.
pub fn send_byte_group(
    state: &mut ProverChannel,
    site: ProtocolSiteId,
    bytes: &[u8],
) -> Result<(), AkitaError> {
    prover_context(
        state,
        group_record(site, ProtocolMessageKind::ProofAtoms, Some(bytes.len()), 1)?,
    );
    send_padded(state, bytes);
    Ok(())
}

/// Receive a proof message of exactly `len` bytes sent by [`send_byte_group`].
/// An empty group makes no absorb call, like [`send_byte_group`].
///
/// # Contract
///
/// The bytes are zero-padded to a word and their length is not absorbed, so
/// `b"abc"` and `b"abc\0"` leave the same sponge state. Callers must take the
/// length from data bound earlier, such as the schedule. A caller message of
/// variable length should use a length-prefixed encoding such as
/// `jolt_transcript::BytesMsg` instead.
pub fn receive_byte_group(
    state: &mut VerifierChannel<'_>,
    site: ProtocolSiteId,
    len: usize,
) -> Result<Vec<u8>, AkitaError> {
    let record = group_record(site, ProtocolMessageKind::ProofAtoms, Some(len), 1);
    let record = state.guard(record)?;
    verifier_context(state, record);
    if len == 0 {
        return Ok(Vec::new());
    }
    state
        .prover_message_with(
            |reader| reader.take(len).map(<[u8]>::to_vec),
            |bytes| word_padded(bytes),
        )
        .map_err(invalid_proof)
}

/// Length-atom record and payload site of one bounded byte payload at `site`.
fn bounded_bytes_sites(site: ProtocolSiteId) -> (ProtocolContextRecord, ProtocolSiteId) {
    let length_site = ProtocolSiteId { stage: 0, ..site };
    let length_record = ProtocolContextRecord::new(
        length_site.to_bytes(),
        ProtocolMessageKind::ProofLength as u32,
        1,
        4,
        0,
    );
    (length_record, ProtocolSiteId { stage: 1, ..site })
}

/// Emit a bounded variable byte payload: a `u32` length on the wire, absorbed
/// as one `u64` word, then the payload as one byte group.
pub fn send_bounded_bytes(
    state: &mut ProverChannel,
    site: ProtocolSiteId,
    bytes: &[u8],
    max_len: usize,
) -> Result<(), AkitaError> {
    if bytes.len() > max_len {
        return Err(AkitaError::InvalidInput(
            "bounded proof payload length exceeds its scheduled maximum".into(),
        ));
    }
    let len = u32::try_from(bytes.len()).map_err(|_| {
        AkitaError::InvalidInput("bounded proof payload length does not fit u32".into())
    })?;
    let (length_record, payload_site) = bounded_bytes_sites(site);
    prover_context(state, length_record);
    state.prover_message_with(
        &len,
        |len| length_word(*len),
        |len, out| out.extend_from_slice(&len.to_le_bytes()),
    );
    send_byte_group(state, payload_site, bytes)
}

/// Receive a bounded variable byte payload, validating its length atom
/// before allocating its body.
pub fn receive_bounded_bytes(
    state: &mut VerifierChannel<'_>,
    site: ProtocolSiteId,
    max_len: usize,
) -> Result<Vec<u8>, AkitaError> {
    let (length_record, payload_site) = bounded_bytes_sites(site);
    verifier_context(state, length_record);
    let len = state
        .prover_message_with(u32::from_narg, |len| length_word(*len))
        .map_err(invalid_proof)?;
    match usize::try_from(len) {
        Ok(len) if len <= max_len => receive_byte_group(state, payload_site, len),
        _ => Err(reject(state)),
    }
}

/// Absorb one public byte string and record its diagnostic site.
///
/// # Contract
///
/// The bytes are zero-padded to a word and their length is not absorbed, so
/// `b"abc"` and `b"abc\0"` leave the same sponge state. Callers must take the
/// length from data bound earlier, such as the schedule. A caller message of
/// variable length should use a length-prefixed encoding such as
/// `jolt_transcript::BytesMsg` instead.
pub fn public_bytes<S: ProofChannel>(
    state: &mut S,
    site: ProtocolSiteId,
    bytes: &[u8],
) -> Result<(), AkitaError> {
    let record = group_record(site, ProtocolMessageKind::PublicValue, Some(bytes.len()), 1);
    let record = state.guard(record)?;
    state.context(record);
    state.public(bytes);
    Ok(())
}

/// Absorb a fixed-count group of public base-field values.
pub fn public_fields<F, S>(
    state: &mut S,
    site: ProtocolSiteId,
    values: &[F],
) -> Result<(), AkitaError>
where
    F: CanonicalEncoding,
    S: ProofChannel,
{
    let record = group_record(
        site,
        ProtocolMessageKind::PublicValue,
        Some(values.len()),
        F::NUM_BYTES,
    );
    let record = state.guard(record)?;
    state.context(record);
    state.public(&encode_atoms(
        values.iter().map(|&value| FieldAtom::new(value)),
    ));
    Ok(())
}

/// Draw one challenge message of `count` field elements at `site`.
///
/// The whole message shares one bias budget: Jolt's codec for `E` squeezes a
/// fixed number of bytes for `count` and returns a joint draw within total
/// variation `2^-161` of uniform.
///
/// # Errors
///
/// Returns [`AkitaError::InvalidSetup`] on the prover, or
/// [`AkitaError::InvalidProof`] on the verifier, when the codec does not
/// support `count` or its rejection pool is exhausted.
pub fn ext_challenges<E, S>(
    state: &mut S,
    site: ProtocolSiteId,
    count: usize,
) -> Result<Vec<E>, AkitaError>
where
    E: ChallengeCodec,
    S: ProofChannel,
{
    let challenge_bytes = E::challenge_bytes(count).unwrap_or(0);
    let challenge_bytes = usize_to_u64(challenge_bytes, "challenge message byte count");
    let challenge_bytes = state.guard(challenge_bytes)?;
    state.context(ProtocolContextRecord::new(
        site.to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        challenge_bytes,
    ));
    state.challenges(count)
}

/// Draw one field element as its own challenge message at `site`.
///
/// # Errors
///
/// As for [`ext_challenges`].
pub fn ext_challenge<E, S>(state: &mut S, site: ProtocolSiteId) -> Result<E, AkitaError>
where
    E: ChallengeCodec,
    S: ProofChannel,
{
    let value = ext_challenges(state, site, 1)?
        .pop()
        .ok_or_else(|| AkitaError::Internal("challenge codec returned no element".into()));
    state.guard(value)
}

/// Record prover-side protocol metadata when transcript diagnostics are enabled.
#[inline(always)]
pub fn prover_context(state: &mut ProverChannel, record: ProtocolContextRecord) {
    #[cfg(feature = "logging-transcript")]
    {
        crate::logging::record_context(record);
        crate::logging::record_proof_boundary(record, state.narg_string().len());
    }
    #[cfg(not(feature = "logging-transcript"))]
    let _ = (state, record);
}

/// Close the final diagnostic proof range at the authoritative argument end.
#[cfg(feature = "logging-transcript")]
pub fn finish_proof_ranges(state: &ProverChannel) {
    crate::logging::finish_proof_ranges(state.narg_string().len());
}

/// Record verifier-side protocol metadata when transcript diagnostics are enabled.
#[inline(always)]
pub fn verifier_context(_state: &mut VerifierChannel<'_>, record: ProtocolContextRecord) {
    #[cfg(feature = "logging-transcript")]
    crate::logging::record_context(record);
    #[cfg(not(feature = "logging-transcript"))]
    let _ = record;
}

/// A prover state detached from the live channel: a copy of its public
/// sponge, an argument string of its own, and a fixed private seed, because
/// nothing run on it draws private randomness. Work run on it cannot mutate
/// the live argument string or the prover's private randomness; a
/// [`TranscriptSegment`] carries the messages it accepted to the live
/// channel. With `logging-transcript`, the diagnostic records made on it reach
/// the thread's log only when a segment of it is adopted, at the live
/// argument's offsets.
#[cfg(feature = "prover")]
pub struct DetachedChannel {
    state: ProverChannel,
    #[cfg(feature = "logging-transcript")]
    log_depth: usize,
}

/// Messages run on a [`DetachedChannel`], to carry to the live channel: a
/// fingerprint of the sponge before them, the sponge after them, and the
/// argument bytes they wrote.
#[cfg(feature = "prover")]
pub struct TranscriptSegment {
    start: [u8; 32],
    sponge: crate::TranscriptSponge,
    argument: Vec<u8>,
    #[cfg(feature = "logging-transcript")]
    log: DetachedLog,
}

/// The diagnostic records of a segment, made on the detached channel at
/// `depth` from its argument offset `argument_start` on.
#[cfg(all(feature = "prover", feature = "logging-transcript"))]
struct DetachedLog {
    depth: usize,
    argument_start: usize,
    calls: Vec<crate::logging::LogCall>,
}

/// A point of a [`DetachedChannel`] that a [`TranscriptSegment`] starts from.
#[cfg(feature = "prover")]
#[derive(Clone, Copy)]
pub struct DetachedCheckpoint {
    start: [u8; 32],
    argument_len: usize,
    #[cfg(feature = "logging-transcript")]
    log_len: usize,
}

/// 32 bytes squeezed from a copy of `sponge`: equal sponges give equal
/// fingerprints, and different ones differ except with probability `2^-256`.
#[cfg(feature = "prover")]
fn sponge_fingerprint(sponge: &crate::TranscriptSponge) -> [u8; 32] {
    use spongefish::DuplexSpongeInterface;
    sponge.clone().squeeze_array()
}

#[cfg(feature = "prover")]
impl DetachedChannel {
    /// Copy the public state of `live`.
    #[must_use]
    pub fn new(live: &ProverChannel) -> Self {
        static DETACHED_SESSION: LazyLock<SessionId> = LazyLock::new(standalone_session_id);
        let mut state =
            ProverChannel::new_with_seed(&DETACHED_SESSION, &BytesMsg(Vec::new()), [0; 32]);
        state.duplex_sponge_state = live.duplex_sponge_state.clone();
        Self {
            state,
            #[cfg(feature = "logging-transcript")]
            log_depth: crate::logging::push_detached_frame(),
        }
    }

    /// The detached state, on which work runs as on the live channel.
    pub fn state_mut(&mut self) -> &mut ProverChannel {
        &mut self.state
    }

    /// The current point, from which [`Self::segment_since`] collects.
    #[must_use]
    pub fn checkpoint(&self) -> DetachedCheckpoint {
        DetachedCheckpoint {
            start: sponge_fingerprint(&self.state.duplex_sponge_state),
            argument_len: self.state.narg_string().len(),
            #[cfg(feature = "logging-transcript")]
            log_len: crate::logging::detached_len(self.log_depth),
        }
    }

    /// The messages run since `checkpoint`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::Internal`] when `checkpoint` lies past the
    /// argument string.
    pub fn segment_since(
        &self,
        checkpoint: DetachedCheckpoint,
    ) -> Result<TranscriptSegment, AkitaError> {
        let argument = self
            .state
            .narg_string()
            .get(checkpoint.argument_len..)
            .ok_or_else(|| {
                AkitaError::Internal("detached checkpoint lies past its argument".into())
            })?;
        Ok(TranscriptSegment {
            start: checkpoint.start,
            sponge: self.state.duplex_sponge_state.clone(),
            argument: argument.to_vec(),
            #[cfg(feature = "logging-transcript")]
            log: DetachedLog {
                depth: self.log_depth,
                argument_start: checkpoint.argument_len,
                calls: crate::logging::detached_since(self.log_depth, checkpoint.log_len),
            },
        })
    }
}

#[cfg(all(feature = "prover", feature = "logging-transcript"))]
impl Drop for DetachedChannel {
    fn drop(&mut self) {
        crate::logging::pop_detached_frame(self.log_depth);
    }
}

#[cfg(feature = "prover")]
impl TranscriptSegment {
    /// Carry the segment to `live`, whose sponge must be the one the segment
    /// started from: write its argument bytes without absorbing them, then
    /// take its sponge, which absorbed them.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::Internal`], leaving the channel unchanged, when
    /// the live sponge differs from the segment's start, so a detached run
    /// that diverged from the channel fails loudly instead of producing an
    /// invalid proof.
    pub fn adopt(self, live: &mut ProverChannel) -> Result<(), AkitaError> {
        if sponge_fingerprint(&live.duplex_sponge_state) != self.start {
            return Err(AkitaError::Internal(
                "live transcript diverged from its detached run".into(),
            ));
        }
        #[cfg(feature = "logging-transcript")]
        crate::logging::adopt_detached(
            self.log.depth,
            self.log.calls,
            self.log.argument_start,
            live.narg_string().len(),
        );
        // Spongefish has no call that writes proof bytes without absorbing,
        // so this makes one empty absorb on the live sponge. It cannot reach
        // the transcript: the next line replaces that sponge with the
        // segment's.
        live.prover_message_with(
            &self.argument,
            |_| [0u8; 0],
            |argument, out| out.extend_from_slice(argument),
        );
        live.duplex_sponge_state = self.sponge;
        Ok(())
    }
}

/// A prover-side copy of the public sponge for previewing a fold-response
/// candidate: the nonce, the fold's proof of work, then one challenge message
/// per commitment group.
///
/// Jolt's `verifier_message_oracle` evaluates only "absorb a candidate, then
/// squeeze", so it cannot express the work between the nonce and the
/// messages. The preview instead runs the same calls on a
/// [`DetachedChannel`]. The accepted candidate's proof of work is carried to
/// the live channel as a [`FoldWork`], so the live prover does not search
/// again.
#[cfg(feature = "prover")]
pub struct FoldPreview {
    state: DetachedChannel,
    counter: u32,
    work: Option<FoldWork>,
}

/// The fold's proof of work as found on a [`FoldPreview`].
#[cfg(feature = "prover")]
pub struct FoldWork {
    counter: u32,
    segment: TranscriptSegment,
}

#[cfg(feature = "prover")]
impl FoldWork {
    /// The fold-response nonce this work follows.
    #[must_use]
    pub const fn nonce(&self) -> u32 {
        self.counter
    }

    /// Carry the work to the live channel, which has just sent the same
    /// fold-response nonce: its sponge must be the one the preview ground
    /// from, which already holds the nonce word.
    ///
    /// # Errors
    ///
    /// As [`TranscriptSegment::adopt`].
    pub fn commit(self, state: &mut ProverChannel) -> Result<(), AkitaError> {
        self.segment.adopt(state)
    }
}

#[cfg(feature = "prover")]
fn grind_fold_work(state: &mut ProverChannel, bits: u32) -> Result<(), AkitaError> {
    use jolt_transcript::ProverTranscript;
    let failed = || AkitaError::InvalidSetup("fold preview proof of work failed".into());

    #[cfg(feature = "parallel")]
    if (8..=25).contains(&bits) && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;

        // Jolt snapshots the public sponge once. Each trial clones that
        // snapshot and absorbs just its eight-byte little-endian nonce word.
        let oracle = state.verifier_message_oracle();
        let accepts = |bytes: [u8; 8]| u64::from_le_bytes(bytes).trailing_zeros() >= bits;
        let limit = 1u64 << (bits + u32::from(crate::GRINDING_NONCE_SLACK_BITS));
        let mut base = 0;
        const BLOCK: u64 = 32;
        while base < limit {
            let jobs = rayon::current_num_threads().min(((limit - base) / BLOCK) as usize);
            let least = (0..jobs)
                .into_par_iter()
                .map(|i| {
                    let start = base + i as u64 * BLOCK;
                    (start..start + BLOCK).find(|n| {
                        let mut bytes = [0; 8];
                        oracle(&n.to_le_bytes(), &mut bytes);
                        accepts(bytes)
                    })
                })
                .find_first(Option::is_some)
                .flatten();
            if let Some(nonce) = least {
                // At up to 25 bits the complete search fits the existing u32
                // canonical LEB128 transport. Replay the check on this state.
                send_nonce(state, u32::try_from(nonce).map_err(|_| failed())?);
                return state
                    .verifier_message_as(8, |bytes| <[u8; 8]>::try_from(bytes).is_ok_and(accepts))
                    .then_some(())
                    .ok_or_else(failed);
            }
            base += jobs as u64 * BLOCK;
        }
        return Err(failed());
    }
    state.grind(bits).map_err(|_| failed())
}

#[cfg(feature = "prover")]
impl FoldPreview {
    /// Copy the public state and absorb one candidate counter's word, as the
    /// live channel will when it sends the counter.
    #[must_use]
    pub fn new(state: &ProverChannel, counter: u32) -> Self {
        let mut preview = Self::detached(state, counter);
        preview
            .state
            .state_mut()
            .public_message_as(&NonceAtom::new(counter), |atom| atom.word());
        preview
    }

    /// Copy the public state for a one-shot fold response, which sends no
    /// nonce: its counter is 0 and nothing is absorbed before the proof of
    /// work.
    ///
    /// Extension seam: zero knowledge (akita#120). Only a run with `nonce_bits = 0`
    /// previews this way, and `main` schedules none.
    #[must_use]
    pub fn one_shot(state: &ProverChannel) -> Self {
        Self::detached(state, 0)
    }

    fn detached(state: &ProverChannel, counter: u32) -> Self {
        Self {
            state: DetachedChannel::new(state),
            counter,
            work: None,
        }
    }

    /// Bind the least valid work nonce and its check on the detached state.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when `bits` exceeds
    /// [`MAX_GRINDING_BITS`](crate::MAX_GRINDING_BITS) or the search finds no
    /// nonce (probability at most `e^-128` for an ideal sponge).
    pub fn grind(&mut self, bits: u32) -> Result<(), AkitaError> {
        if self.work.is_some() {
            return Err(AkitaError::Internal(
                "fold preview ran its proof of work twice".into(),
            ));
        }
        let start = self.state.checkpoint();
        grind_fold_work(self.state.state_mut(), bits)?;
        self.work = Some(FoldWork {
            counter: self.counter,
            segment: self.state.segment_since(start)?,
        });
        Ok(())
    }

    /// Take the proof of work found by [`grind`](Self::grind), for
    /// [`FoldWork::commit`] on the live channel.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::Internal`] when `grind` has not run or the work
    /// was already taken.
    pub fn take_work(&mut self) -> Result<FoldWork, AkitaError> {
        self.work
            .take()
            .ok_or_else(|| AkitaError::Internal("fold preview has no proof of work".into()))
    }

    /// Squeeze a challenge message of `len` bytes, continuing the squeeze run,
    /// and decode it.
    ///
    /// # Errors
    ///
    /// Returns the error of `decode`.
    pub fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        self.state.state_mut().verifier_message_as(len, decode)
    }
}

#[cfg(test)]
mod atom_encoding_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod canonical_receive_tests;

mod indexed {
    // Detached, prefix-bound work and atomic replay of indexed nonce messages.

    use crate::{NonceAtom, ProofChannel, ProverChannel, VerifierChannel};
    use akita_error::{checked, AkitaError};
    use jolt_transcript::Transcript as _;
    #[cfg(feature = "prover")]
    use spongefish::NargReader;
    use spongefish::{FromNarg, VerificationError};

    /// Immutable 256-bit binding of a caller-selected transcript prefix.
    ///
    /// This digest representation needs the separate prefix-hash charge of the
    /// selected protocol. Capturing it squeezes the live transcript once. Local
    /// work subsequently uses this binding, never the changing live cursor.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct IndexedTranscriptPrefix([u8; 32]);

    impl IndexedTranscriptPrefix {
        /// Capture the current prefix. The caller enforces its message barrier.
        pub fn capture(state: &mut impl ProofChannel) -> Result<Self, AkitaError> {
            state.challenge_message(32, |bytes| {
                bytes
                    .try_into()
                    .map(Self)
                    .map_err(|_| AkitaError::InvalidProof)
            })
        }

        /// The immutable prefix binding used in every coordinate address.
        pub const fn binding(&self) -> &[u8; 32] {
            &self.0
        }

        fn local_session_id(
            domain: &[u8],
            level: u64,
            group: u64,
        ) -> Result<spongefish::SessionId, AkitaError> {
            if domain.len() > 128 {
                return Err(AkitaError::InvalidInput(
                    "indexed domain exceeds its bound".into(),
                ));
            }
            let mut address = Vec::new();
            address.extend_from_slice(&(domain.len() as u64).to_le_bytes());
            address.extend_from_slice(domain);
            address.extend_from_slice(&level.to_le_bytes());
            address.extend_from_slice(&group.to_le_bytes());
            Ok(spongefish::derive_session_id::<jolt_transcript::Shake128>(
                &address,
            ))
        }

        /// Check one local work nonce and derive its binding from the checked state.
        /// Nonces are bounded to u32 here; protocols needing wider work use their
        /// own transport. A zero-bit site requires omission of the nonce.
        pub fn work_binding(
            &self,
            domain: &[u8],
            level: u64,
            group: u64,
            response_nonce: u32,
            bits: u8,
            work_nonce: Option<u32>,
        ) -> Result<[u8; 32], AkitaError> {
            if bits > 25 {
                return Err(AkitaError::InvalidInput(
                    "indexed work exceeds u32 nonce width".into(),
                ));
            }
            let session = Self::local_session_id(domain, level, group)?;
            let mut state = VerifierChannel::new(&session, &self.0, &[]);
            state.public(&NonceAtom::new(response_nonce).word());
            state
                .check_public_grind(u32::from(bits), work_nonce.map(u64::from))
                .map_err(|_| AkitaError::InvalidProof)?;
            state.challenge_message(32, |bytes| {
                bytes.try_into().map_err(|_| AkitaError::InvalidProof)
            })
        }

        /// Search this prefix-local site's work, using the standard work engine.
        #[cfg(feature = "prover")]
        pub fn search_work(
            &self,
            domain: &[u8],
            level: u64,
            group: u64,
            response_nonce: u32,
            bits: u8,
        ) -> Result<(Option<u32>, [u8; 32]), AkitaError> {
            use crate::ProverTranscript;
            if bits > 25 {
                return Err(AkitaError::InvalidInput(
                    "indexed work exceeds u32 nonce width".into(),
                ));
            }
            // The namespace is deterministic and Pi is the instance, so this
            // local channel remains an addressable part of one transcript.
            // Private coins are unused by the public work and challenge draws.
            let session = Self::local_session_id(domain, level, group)?;
            let mut state = ProverChannel::new_with_seed(&session, &self.0, [0; 32]);
            state.public(&NonceAtom::new(response_nonce).word());
            state
                .grind(u32::from(bits))
                .map_err(|_| AkitaError::InvalidInput("indexed work search exhausted".into()))?;
            let nonce = if bits == 0 {
                None
            } else {
                let mut reader = NargReader::new(state.narg_string());
                let nonce =
                    NonceAtom::from_narg(&mut reader).map_err(|_| AkitaError::InvalidProof)?;
                if !reader.is_empty() {
                    return Err(AkitaError::InvalidProof);
                }
                Some(nonce.into_inner())
            };
            let binding = self.work_binding(domain, level, group, response_nonce, bits, nonce)?;
            Ok((nonce, binding))
        }
    }

    fn nonce_widths(widths: &[u8]) -> Result<(), AkitaError> {
        if widths.is_empty()
            || widths.len() > 128
            || widths.iter().any(|bits| !(1..=32).contains(bits))
        {
            return Err(AkitaError::InvalidInput(
                "invalid indexed nonce widths".into(),
            ));
        }
        Ok(())
    }

    fn padded_binding(mut binding: Vec<u8>) -> Result<Vec<u8>, AkitaError> {
        if binding.len() > (1 << 25) {
            return Err(AkitaError::InvalidInput(
                "indexed binding exceeds its bound".into(),
            ));
        }
        let len = checked::align_up(binding.len(), 8).ok_or(AkitaError::InvalidProof)?;
        binding
            .try_reserve_exact(len - binding.len())
            .map_err(|_| AkitaError::InvalidProof)?;
        binding.resize(len, 0);
        Ok(binding)
    }

    /// Send canonical nonces as one message, absorbing their complete protocol
    /// derivation only after every indexed result has been accepted. `binding`
    /// includes the nonce words and derived supports in the protocol's order.
    pub fn send_indexed_nonces(
        state: &mut ProverChannel,
        nonces: &[u32],
        widths: &[u8],
        binding: Vec<u8>,
    ) -> Result<(), AkitaError> {
        nonce_widths(widths)?;
        if nonces.len() != widths.len()
            || nonces
                .iter()
                .zip(widths)
                .any(|(&value, &bits)| bits < 32 && value >= (1u32 << bits))
        {
            return Err(AkitaError::InvalidInput(
                "indexed nonce exceeds its width".into(),
            ));
        }
        let binding = padded_binding(binding)?;
        state.prover_message_with(
            &nonces,
            |_| binding,
            |values, out| {
                for &value in *values {
                    out.extend_from_slice(NonceAtom::new(value).wire().as_ref());
                }
            },
        );
        Ok(())
    }

    /// Read all canonical nonces, then validate every local result before absorbing
    /// the returned derivation. Any decoding/admission failure poisons the channel.
    pub fn receive_indexed_nonces<T>(
        state: &mut VerifierChannel<'_>,
        widths: &[u8],
        validate: impl FnOnce(&[u32]) -> Result<(T, Vec<u8>), AkitaError>,
    ) -> Result<T, AkitaError> {
        let valid = nonce_widths(widths);
        state.guard(valid)?;
        let (result, _) = state
            .prover_message_with(
                |reader| {
                    let mut nonces = Vec::new();
                    nonces
                        .try_reserve_exact(widths.len())
                        .map_err(|_| VerificationError)?;
                    for &bits in widths {
                        let value = NonceAtom::from_narg(reader)?.into_inner();
                        if bits < 32 && value >= (1u32 << bits) {
                            return Err(VerificationError);
                        }
                        nonces.push(value);
                    }
                    let (result, binding) = validate(&nonces).map_err(|_| VerificationError)?;
                    let binding = padded_binding(binding).map_err(|_| VerificationError)?;
                    Ok((result, binding))
                },
                |(_, binding)| binding.clone(),
            )
            .map_err(|_| AkitaError::InvalidProof)?;
        Ok(result)
    }
}
pub use indexed::{receive_indexed_nonces, send_indexed_nonces, IndexedTranscriptPrefix};
