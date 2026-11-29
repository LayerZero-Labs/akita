//! Test adapter borrowing ONE prefix; it cannot initialize or reset that prefix.
use super::fixture::Fixture;
use akita_algebra::binary::BinaryField128 as H;
use akita_error::AkitaError;
use akita_params::selected_magnetar::{SelectedCopy, SELECTED_SETUP_SUITE};
use akita_transcript::full_prefix::{BackendQuery, BorrowedPcsChannel, ChallengeTape};
use akita_types::binary_source::{CarrierClaimMetadata, SelectedCarrierClaim};
use jolt_transcript::{
    full_prefix::{FullPrefix, FullPrefixError, QueryShape},
    grind_bits::work_v1::WorkPolicyV1,
};

fn bad() -> AkitaError {
    AkitaError::InvalidProof
}
fn h(bytes: &[u8]) -> H {
    H::from_words([
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
    ])
}

/// Consume the exact physical frontend shapes with deliberately synthetic P
/// payloads. Only Mosaic's29 plain-H128 outputs form the honest sparse G claim.
/// No claim is made that the preceding application constraints were proved.
pub(super) fn frontend(
    prefix: &mut FullPrefix,
    fixture: &Fixture,
    copy: u8,
    byte: u8,
    nonces: Option<&[u64]>,
) -> Result<(SelectedCarrierClaim, Vec<u64>), AkitaError> {
    let table: serde_json::Value =
        serde_json::from_str(include_str!("frontend-shapes.json")).unwrap();
    let mut point = Vec::new();
    let rows = table["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 493);
    if nonces.is_some_and(|n| n.len() != rows.len()) {
        return Err(bad());
    }
    let mut actual_nonces = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let role = row[0].as_u64().unwrap() as u32;
        assert_eq!(role as usize, index);
        let raw = row[3].as_u64().unwrap();
        let bits = if copy == 1 {
            row[4].as_u64().unwrap() as u32
        } else {
            0
        };
        let cap = if copy == 1 {
            row[5].as_u64().unwrap()
        } else {
            1
        };
        let mut message = role.to_le_bytes().to_vec();
        message.push(if role == 0 { byte } else { 0 });
        prefix.absorb_message(role, &message).map_err(|_| bad())?;
        let shape = QueryShape::new(
            u64::from(copy),
            raw,
            WorkPolicyV1::new(bits).map_err(|_| bad())?,
        )
        .map_err(|_| bad())?;
        let mut tape = match nonces {
            Some(nonces) => {
                let nonce = nonces[index];
                if nonce >= cap {
                    return Err(bad());
                }
                prefix.challenge(role, shape, &nonce.to_le_bytes())
            }
            None => prefix.search(role, shape, u128::from(cap)),
        }
        .map_err(|_| bad())?;
        actual_nonces.push(tape.nonce());
        let mut values = vec![0; raw as usize];
        tape.read(&mut values).map_err(|_| bad())?;
        if (464..=492).contains(&role) {
            if row[1] != "H128" || values.len() != 16 {
                return Err(bad());
            }
            point.push(h(&values));
        }
    }
    if point.len() != 29 {
        return Err(bad());
    }
    let value = point.iter().enumerate().fold(H::ONE, |product, (i, &r)| {
        product * if i == 0 { r } else { H::ONE + r }
    });
    let words = value.to_words();
    let g: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
    prefix.absorb_message(493, &g).map_err(|_| bad())?; // exactly once, before Carrier q.
    let claim = SelectedCarrierClaim::new(
        fixture.material.clone(),
        match copy {
            1 => SelectedCopy::Protected,
            2 => SelectedCopy::Second,
            _ => return Err(bad()),
        },
        CarrierClaimMetadata {
            claim_id: 52,
            consumer: 1,
            consumption_role: 493,
            length: 1 << 29,
            polynomial: [0x1d; 32],
        },
        &point,
        value,
    )?;
    Ok((claim, actual_nonces))
}

pub(super) struct Channel<'a> {
    pub(super) prefix: &'a mut FullPrefix,
    fixture: &'a Fixture,
    copy: u8,
    policy_copy: u8,
    next: u32,
    failed: bool,
    gate_rejected: bool,
    backend_invocations: usize,
    pub(super) queries: Vec<(BackendQuery, u64)>,
    pub(super) first_carrier: Vec<[u8; 21]>,
    pub(super) first_backend: Option<[u8; 32]>,
}
impl<'a> Channel<'a> {
    pub(super) fn new(prefix: &'a mut FullPrefix, fixture: &'a Fixture, copy: u8) -> Self {
        Self {
            prefix,
            fixture,
            copy,
            policy_copy: copy,
            next: 493,
            failed: false,
            gate_rejected: false,
            backend_invocations: 0,
            queries: Vec::new(),
            first_carrier: Vec::new(),
            first_backend: None,
        }
    }
    pub(super) fn swap_profiles(&mut self) {
        self.policy_copy = 3 - self.copy;
    }
    pub(super) fn progress(&self) -> Progress {
        Progress {
            copy: self.copy,
            role: self.next,
            backend_queries: self.queries.len(),
            backend_invocations: self.backend_invocations,
            first_carrier_values: self.first_carrier.len(),
            gate_rejected: self.gate_rejected,
        }
    }
    fn require(&self, role: u32) -> Result<(), AkitaError> {
        if self.failed || self.next != role {
            Err(bad())
        } else {
            Ok(())
        }
    }
    fn tape(
        &mut self,
        role: u32,
        raw: u64,
        bits: u8,
        cap: u64,
        nonce: Option<u64>,
    ) -> Result<ChallengeTape, AkitaError> {
        self.require(role)?;
        if nonce.is_some_and(|n| n >= cap) {
            self.failed = true;
            return Err(bad());
        }
        let shape = QueryShape::new(
            u64::from(self.copy),
            raw,
            WorkPolicyV1::new(u32::from(bits)).map_err(|_| bad())?,
        )
        .map_err(|_| bad())?;
        match nonce {
            Some(n) => self.prefix.challenge(role, shape, &n.to_le_bytes()),
            None => self.prefix.search(role, shape, u128::from(cap)),
        }
        .map_err(|error| {
            self.failed = true;
            self.gate_rejected = matches!(error, FullPrefixError::GateRejected);
            bad()
        })
    }
}
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Progress {
    pub(super) copy: u8,
    pub(super) role: u32,
    pub(super) backend_queries: usize,
    pub(super) backend_invocations: usize,
    pub(super) first_carrier_values: usize,
    pub(super) gate_rejected: bool,
}
impl BorrowedPcsChannel for Channel<'_> {
    fn copy_id(&self) -> u8 {
        self.copy
    }
    fn suite(&self) -> &[u8] {
        SELECTED_SETUP_SUITE
    }
    fn header(&self) -> &[u8] {
        &self.fixture.header
    }
    fn root_commitment(&self) -> &[u8] {
        &self.fixture.root
    }
    fn next_role(&self) -> Result<u32, AkitaError> {
        if self.failed {
            Err(bad())
        } else {
            Ok(self.next)
        }
    }
    fn absorb(&mut self, role: u32, payload: &[u8]) -> Result<(), AkitaError> {
        self.require(role)?;
        self.prefix.absorb_message(role, payload).map_err(|_| bad())
    }
    fn backend<R>(
        &mut self,
        query: BackendQuery,
        nonce: Option<u64>,
        decode: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<(u64, R), AkitaError> {
        self.backend_invocations += 1;
        self.require(query.role)?;
        let rows: serde_json::Value = serde_json::from_str(include_str!(
            "../selected_q28_route/t22-physical-shapes.json"
        ))
        .unwrap();
        let index = query.role.checked_sub(516).ok_or_else(bad)? as usize;
        let row = rows["roles"]
            .as_array()
            .unwrap()
            .get(index)
            .ok_or_else(bad)?;
        let bits = if self.policy_copy == 1 {
            row[4].as_u64().unwrap() as u8
        } else {
            0
        };
        let cap = if self.policy_copy == 1 {
            row[5].as_u64().unwrap()
        } else {
            1
        };
        if query.copy != self.copy
            || query.raw_bytes != row[3].as_u64().unwrap()
            || query.grind_bits != bits
        {
            self.failed = true;
            return Err(bad());
        }
        let mut tape = self.tape(query.role, query.raw_bytes, bits, cap, nonce)?;
        let nonce = tape.nonce();
        if index == 0 {
            let mut peek = tape.clone();
            let mut raw = [0; 32];
            peek.read(&mut raw).map_err(|_| bad())?;
            self.first_backend = Some(raw);
        }
        let value = decode(&mut tape);
        if value.is_err() || tape.remaining() != 0 {
            self.failed = true;
            return Err(bad());
        }
        self.next += 1;
        self.queries.push((query, nonce));
        Ok((nonce, value?))
    }
    fn carrier_b162(
        &mut self,
        role: u32,
        count: usize,
        nonce: Option<u64>,
    ) -> Result<(u64, Vec<[u8; 21]>), AkitaError> {
        if !(493..=515).contains(&role)
            || count != if role == 493 { 7 } else { 1 }
            || nonce.is_some_and(|n| n != 0)
        {
            self.failed = true;
            return Err(bad());
        }
        let mut tape = self.tape(role, (count * 21) as u64, 0, 1, Some(0))?;
        let mut values = vec![[0; 21]; count];
        for value in &mut values {
            tape.read(value).map_err(|_| bad())?;
            value[20] &= 3;
        }
        if tape.remaining() != 0 {
            self.failed = true;
            return Err(bad());
        }
        if role == 493 {
            self.first_carrier = values.clone();
        }
        self.next += 1;
        Ok((0, values))
    }
}
