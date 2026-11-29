//! Selected backend wire on one borrowed enclosing channel. The immutable the physical pricing
//! pricing rows remain the role authority; the application adapter pair this port with the same
//! authenticated SharedContext/CopyChannel. No prefix, catalog or gate is minted.
use super::selected_wire_buffer::SelectedWireBuffer;
use super::{SelectedContextSnapshot, SelectedSetupMaterial};
use akita_error::{checked, AkitaError};
use akita_params::transcript_grinding::selected::{
    ExactOrder, PhysicalRole, PricingRequest, SelectedBackendSite, SelectedPricingPlan,
    BACKEND_ROLE_BASE, PHYSICAL_ROLE_COUNT,
};
use akita_transcript::full_prefix::{
    decode_p128, p128_message_bytes, BackendQuery, BorrowedPcsChannel, ChallengeTape,
};
use jolt_field::{CanonicalBytes, Prime128Offset275 as P, Ring};

/// Only the backend segment; a complete selected proof also authenticates the
/// Carrier source endpoint and returns its separately checked final response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedBackendProof(Vec<u8>);
impl SelectedBackendProof {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AkitaError> {
        if bytes.len() > 1 << 24 {
            return Err(AkitaError::InvalidProof);
        }
        Ok(Self(bytes.to_vec()))
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

pub struct SelectedBackendWire<'a, C> {
    channel: &'a mut C,
    context: SelectedContextSnapshot,
    pricing: SelectedPricingPlan,
    index: u16,
    wire: SelectedWireBuffer<'a>,
    failed: bool,
    response_done: bool,
}
impl<'a, C: BorrowedPcsChannel> SelectedBackendWire<'a, C> {
    pub fn prover(
        material: &SelectedSetupMaterial,
        channel: &'a mut C,
    ) -> Result<Self, AkitaError> {
        Self::new(material, channel, SelectedWireBuffer::prover())
    }
    pub fn verifier(
        material: &SelectedSetupMaterial,
        proof: &'a SelectedBackendProof,
        channel: &'a mut C,
    ) -> Result<Self, AkitaError> {
        Self::new(
            material,
            channel,
            SelectedWireBuffer::verifier(proof.as_bytes())?,
        )
    }
    fn new(
        material: &SelectedSetupMaterial,
        channel: &'a mut C,
        wire: SelectedWireBuffer<'a>,
    ) -> Result<Self, AkitaError> {
        if channel.next_role()? != BACKEND_ROLE_BASE {
            return Err(AkitaError::InvalidInput(
                "selected backend start role".into(),
            ));
        }
        let context = material.bind_context(channel)?;
        let pricing = SelectedPricingPlan::new(channel.copy_id())?;
        Ok(Self {
            channel,
            context,
            pricing,
            index: 0,
            wire,
            failed: false,
            response_done: false,
        })
    }
    pub fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// Read-only access to this SAME borrowed enclosing context/cursor. It
    /// conveys no transcript-cloning or reset authority; the concrete upper
    /// adapter remains responsible for pairing its real context and prefix.
    pub fn channel(&self) -> Result<&C, AkitaError> {
        if self.failed {
            return Err(AkitaError::InvalidProof);
        }
        self.context.require_same(self.channel)?;
        Ok(self.channel)
    }
    /// Check the same immutable context, live cursor and physical site before
    /// a phase emits P data or performs a metadata-only/singleton operation.
    pub fn require_site(&mut self, site: SelectedBackendSite) -> Result<(), AkitaError> {
        let result = self.current().and_then(|row| {
            if row.site() == site {
                Ok(())
            } else {
                Err(AkitaError::InvalidProof)
            }
        });
        self.guard(result)
    }
    fn current(&self) -> Result<&'static PhysicalRole, AkitaError> {
        if self.failed {
            return Err(AkitaError::InvalidProof);
        }
        self.context.require_same(self.channel)?;
        let row = self.pricing.role(self.index)?;
        if self.channel.next_role()? != BACKEND_ROLE_BASE + u32::from(self.index) {
            return Err(AkitaError::InvalidProof);
        }
        Ok(row)
    }
    /// A complete P message under the NEXT role. Canonical field callers use
    /// fields(); opaque messages retain their own exact codec/shape checks.
    pub fn message(&mut self, bytes: &mut [u8]) -> Result<(), AkitaError> {
        let result = (|| {
            self.current()?;
            self.wire.data(bytes)?;
            self.channel
                .absorb(BACKEND_ROLE_BASE + u32::from(self.index), bytes)
        })();
        self.guard(result)
    }
    pub fn fields(&mut self, values: &mut [P]) -> Result<(), AkitaError> {
        let result = (|| {
            self.current()?;
            let size = checked::product([values.len(), 16])
                .filter(|n| *n <= 1 << 24)
                .ok_or(AkitaError::InvalidProof)?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|_| AkitaError::InvalidProof)?;
            bytes.resize(size, 0);
            for (value, slot) in values.iter().zip(bytes.chunks_exact_mut(16)) {
                value.to_bytes_le(slot);
            }
            self.wire.data(&mut bytes)?;
            for (value, slot) in values.iter_mut().zip(bytes.chunks_exact(16)) {
                let raw =
                    u128::from_le_bytes(slot.try_into().map_err(|_| AkitaError::InvalidProof)?);
                if raw >= u128::MAX - 274 {
                    return Err(AkitaError::InvalidProof);
                }
                *value = P::from_u128(raw);
            }
            self.channel
                .absorb(BACKEND_ROLE_BASE + u32::from(self.index), &bytes)
        })();
        self.guard(result)
    }
    /// All seven exact signed projections precede alpha. The canonical decoder
    /// rejects negative zero, nonmultiples of q28 and values beyond U_J.
    pub fn projection_values(&mut self, values: &mut [i128; 7]) -> Result<(), AkitaError> {
        let result = (|| {
            if self.current()?.site()
                != SelectedBackendSite::Ordinary(akita_params::GrindingSite::RingSwitchAlpha {
                    level: 0,
                })
            {
                return Err(AkitaError::InvalidProof);
            }
            let mut bytes = [0; 98];
            for (&value, slot) in values.iter().zip(bytes.chunks_exact_mut(14)) {
                slot.copy_from_slice(&super::encode_selected_projection(value)?);
            }
            self.message(&mut bytes)?;
            for (value, slot) in values.iter_mut().zip(bytes.chunks_exact(14)) {
                *value = super::decode_selected_projection(slot)?;
            }
            Ok(())
        })();
        self.guard(result)
    }
    fn query<R>(
        &mut self,
        site: SelectedBackendSite,
        raw_bytes: usize,
        decode: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        let result = (|| {
            let row = *self.current()?;
            if row.site() != site {
                return Err(AkitaError::InvalidProof);
            }
            let bits = self.pricing.grind_bits(self.index)?;
            let nonce = self.wire.nonce_input()?;
            if let Some(nonce) = nonce {
                self.admit(row, bits, nonce)?;
            }
            let (actual, value) = self.channel.backend(
                BackendQuery {
                    copy: self.pricing.copy(),
                    role: BACKEND_ROLE_BASE + u32::from(self.index),
                    raw_bytes: raw_bytes as u64,
                    grind_bits: bits,
                },
                nonce,
                |tape| {
                    let value = decode(tape)?;
                    if tape.remaining() != 0 {
                        return Err(AkitaError::InvalidProof);
                    }
                    Ok(value)
                },
            )?;
            if nonce.is_some_and(|n| n != actual) {
                return Err(AkitaError::InvalidProof);
            }
            self.admit(row, bits, actual)?;
            self.wire.nonce_output(actual)?;
            self.index = self.index.checked_add(1).ok_or(AkitaError::InvalidProof)?;
            Ok(value)
        })();
        self.guard(result)
    }
    fn admit(&self, row: PhysicalRole, bits: u8, nonce: u64) -> Result<(), AkitaError> {
        self.pricing
            .admit(PricingRequest {
                copy: self.pricing.copy(),
                physical_index: self.index,
                global_role: BACKEND_ROLE_BASE + u32::from(self.index),
                site: row.site(),
                owner: row.owner(),
                debit: row.debit(),
                grind_bits: bits,
                components: row.components(),
                work_nonce: nonce,
            })
            .map(|_| ())
    }
    /// Decode the entire fixed 256-candidate pool for EVERY coordinate. The
    /// enclosing concrete adapter additionally checks selected-catalog exact dimensions.
    pub fn field_challenge(
        &mut self,
        site: SelectedBackendSite,
        count: usize,
    ) -> Result<Vec<P>, AkitaError> {
        let result = (|| {
            if self.current()?.debit().order() != ExactOrder::P128 {
                return Err(AkitaError::InvalidProof);
            }
            let size = p128_message_bytes(count)?;
            self.query(site, size, |tape| {
                decode_p128(count, |out| {
                    tape.read(out).map_err(|_| AkitaError::InvalidProof)
                })
            })
        })();
        self.guard(result)
    }
    pub fn binary_fold(&mut self) -> Result<akita_challenges::Challenges, AkitaError> {
        use akita_challenges::{
            BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing, Challenges,
            SparseChallenge,
        };
        let sampler = BinaryChallengeSampler::new(BinaryChallengeProfile::bounded_weight(
            BinaryScalarRing::Cyclotomic243,
            46,
        )?);
        self.query(
            SelectedBackendSite::Ordinary(akita_params::GrindingSite::FoldChallengeWork {
                level: 0,
            }),
            36_864,
            |tape| {
                let mut raw = vec![0; 36_864];
                tape.read(&mut raw).map_err(|_| AkitaError::InvalidProof)?;
                let binary = sampler
                    .decode_direct_tape(&raw, 256)?
                    .ok_or(AkitaError::InvalidProof)?;
                Challenges::from_sparse(
                    binary
                        .iter()
                        .map(|c| SparseChallenge {
                            positions: c.terms().iter().map(|t| u32::from(t.position)).collect(),
                            coeffs: c.terms().iter().map(|t| t.coefficient).collect(),
                        })
                        .collect(),
                    256,
                    1,
                )
            },
        )
    }
    pub fn projection_rows(&mut self) -> Result<Vec<u32>, AkitaError> {
        use akita_challenges::BinaryChallengeSampler;
        self.query(
            SelectedBackendSite::BinaryProjectionRows,
            BinaryChallengeSampler::PROJECTION_TAPE_BYTES,
            |tape| {
                let mut raw = vec![0; BinaryChallengeSampler::PROJECTION_TAPE_BYTES];
                tape.read(&mut raw).map_err(|_| AkitaError::InvalidProof)?;
                BinaryChallengeSampler::decode_projection_tape(&raw)?
                    .ok_or(AkitaError::InvalidProof)
            },
        )
    }
    /// One physical compound answer. Group offsets are aligned exactly once;
    /// neither the 256 setup coordinates nor63 ordinary coordinates gets a nonce.
    pub fn ordinary_fold(
        &mut self,
        level: u32,
    ) -> Result<Vec<akita_challenges::Challenges>, AkitaError> {
        use akita_challenges::{Challenges, SparseChallengeStream};
        let result = (|| {
            let row = *self.current()?;
            let ring = if row.debit().order() == ExactOrder::Ordinary129 {
                128
            } else if row.debit().order() == ExactOrder::Ordinary128 {
                64
            } else {
                return Err(AkitaError::InvalidProof);
            };
            let streams = row
                .components()
                .iter()
                .map(|&n| SparseChallengeStream::selected_ordinary(ring, usize::from(n)))
                .collect::<Result<Vec<_>, _>>()?;
            if streams.is_empty() {
                return Err(AkitaError::InvalidProof);
            }
            let size = checked::sum(streams.iter().map(SparseChallengeStream::message_len))
                .ok_or(AkitaError::InvalidProof)?;
            self.query(
                SelectedBackendSite::Ordinary(akita_params::GrindingSite::FoldChallengeWork {
                    level,
                }),
                size,
                |tape| {
                    let mut groups = Vec::new();
                    for (stream, &count) in streams.iter().zip(row.components()) {
                        let mut bytes = vec![0; stream.message_len()];
                        tape.read(&mut bytes)
                            .map_err(|_| AkitaError::InvalidProof)?;
                        let values = stream.decode(&bytes)?.ok_or(AkitaError::InvalidProof)?;
                        groups.push(Challenges::from_sparse(values, usize::from(count), 1)?);
                    }
                    Ok(groups)
                },
            )
        })();
        self.guard(result)
    }
    /// Append/read the final bounded Rice payload without absorbing it. The
    /// enclosing the copy driver copy alone absorbs these returned bytes and ends the copy.
    /// No query or nonce is acquired after the601st backend answer.
    pub fn terminal_response(&mut self, bytes: &mut Vec<u8>) -> Result<(), AkitaError> {
        let result = (|| {
            if self.failed || self.response_done || usize::from(self.index) != PHYSICAL_ROLE_COUNT {
                return Err(AkitaError::InvalidProof);
            }
            self.context.require_same(self.channel)?;
            if self.channel.next_role()? != BACKEND_ROLE_BASE + u32::from(self.index) {
                return Err(AkitaError::InvalidProof);
            }
            let mut length = u32::try_from(bytes.len())
                .map_err(|_| AkitaError::InvalidProof)?
                .to_le_bytes();
            self.wire.data(&mut length)?;
            let length = usize::try_from(u32::from_le_bytes(length))
                .map_err(|_| AkitaError::InvalidProof)?;
            if !(131_072..=139_264).contains(&length) {
                return Err(AkitaError::InvalidProof);
            }
            bytes.resize(length, 0);
            self.wire.data(bytes)?;
            self.response_done = true;
            Ok(())
        })();
        self.guard(result)
    }
    pub fn physical_index(&self) -> u16 {
        self.index
    }
    /// Caller still checks the full terminal equations and returns final Z to
    /// the copy driver; only the copy driver absorbs that final response and ends the complete copy.
    pub fn finish(self) -> Result<SelectedBackendProof, AkitaError> {
        if self.failed || !self.response_done || usize::from(self.index) != PHYSICAL_ROLE_COUNT {
            return Err(AkitaError::InvalidProof);
        }
        self.context.require_same(self.channel)?;
        Ok(SelectedBackendProof(self.wire.finish()?))
    }
}

#[path = "selected_sumcheck.rs"]
mod selected_sumcheck;
pub use selected_sumcheck::{SelectedSumcheck, SelectedSumcheckPhase};
