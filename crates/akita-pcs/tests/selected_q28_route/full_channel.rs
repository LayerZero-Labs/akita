//! Real full-prefix transcript fixture over the selected fixed public geometry. The
//! production application adapter additionally pairs its SharedContext/CopyChannel.
use akita_error::AkitaError;
use akita_params::selected_magnetar::SELECTED_SETUP_SUITE;
use akita_transcript::full_prefix::{BackendQuery, BorrowedPcsChannel, ChallengeTape};
use jolt_transcript::{
    full_prefix::{FullPrefix, QueryShape, TranscriptLimits},
    grind_bits::work_v1::WorkPolicyV1,
};

pub(super) struct FullOpeningChannel {
    copy: u8,
    next: u32,
    header: Vec<u8>,
    root: [u8; 2048],
    prefix: FullPrefix,
    pub(super) queries: Vec<BackendQuery>,
    pub(super) nonces: Vec<u64>,
    pub(super) timing_ms: Vec<(u32, u64)>,
    started: std::time::Instant,
    pub(super) messages: Vec<(u32, usize)>,
    failed: bool,
    queries_started: usize,
}
impl FullOpeningChannel {
    pub(super) fn new(copy: u8, root: [u8; 2048], setup_b: &[u8; 4096]) -> Self {
        let mut header = include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
        )
        .to_vec();
        let end = header.len();
        header[end - 4096..].copy_from_slice(setup_b);
        Self::from_header(copy, root, header)
    }
    pub(super) fn from_header(copy: u8, root: [u8; 2048], header: Vec<u8>) -> Self {
        let mut prefix = FullPrefix::new(
            SELECTED_SETUP_SUITE,
            &header,
            &root,
            TranscriptLimits {
                max_payload_bytes: 1 << 20,
                max_input_bytes: 1 << 24,
                max_raw_tape_bytes: 1 << 24,
            },
        )
        .unwrap();
        prefix.absorb_message(493, &[0; 16]).unwrap();
        Self {
            copy,
            next: 493,
            header,
            root,
            prefix,
            queries: Vec::new(),
            nonces: Vec::new(),
            timing_ms: Vec::new(),
            started: std::time::Instant::now(),
            messages: vec![(493, 16)],
            failed: false,
            queries_started: 0,
        }
    }
    fn require(&self, role: u32) -> Result<(), AkitaError> {
        if self.failed || self.next != role {
            Err(AkitaError::InvalidProof)
        } else {
            Ok(())
        }
    }
    fn tape(
        &mut self,
        role: u32,
        bytes: u64,
        bits: u8,
        nonce: Option<u64>,
        nonce_limit: u64,
    ) -> Result<ChallengeTape, AkitaError> {
        self.require(role)?;
        let shape = QueryShape::new(
            u64::from(self.copy),
            bytes,
            WorkPolicyV1::new(u32::from(bits)).map_err(|_| AkitaError::InvalidProof)?,
        )
        .map_err(|_| AkitaError::InvalidProof)?;
        self.queries_started += 1;
        let result = match nonce {
            Some(n) => self.prefix.challenge(role, shape, &n.to_le_bytes()),
            None => self.prefix.search(role, shape, u128::from(nonce_limit)),
        }
        .map_err(|_| AkitaError::InvalidProof);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
impl BorrowedPcsChannel for FullOpeningChannel {
    fn copy_id(&self) -> u8 {
        self.copy
    }
    fn suite(&self) -> &[u8] {
        SELECTED_SETUP_SUITE
    }
    fn header(&self) -> &[u8] {
        &self.header
    }
    fn root_commitment(&self) -> &[u8] {
        &self.root
    }
    fn next_role(&self) -> Result<u32, AkitaError> {
        if self.failed {
            Err(AkitaError::InvalidProof)
        } else {
            Ok(self.next)
        }
    }
    fn absorb(&mut self, role: u32, payload: &[u8]) -> Result<(), AkitaError> {
        self.require(role)?;
        self.prefix
            .absorb_message(role, payload)
            .map_err(|_| AkitaError::InvalidProof)?;
        self.messages.push((role, payload.len()));
        Ok(())
    }
    fn backend<R>(
        &mut self,
        query: BackendQuery,
        nonce: Option<u64>,
        decode: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<(u64, R), AkitaError> {
        self.require(query.role)?;
        let shape = match super::physical_shapes::require_query(self.copy, query, nonce) {
            Ok(shape) => shape,
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        };
        let mut tape = self.tape(
            query.role,
            query.raw_bytes,
            query.grind_bits,
            nonce,
            shape.nonce_limit(self.copy)?,
        )?;
        let nonce = tape.nonce();
        let result = decode(&mut tape);
        if result.is_err() || tape.remaining() != 0 {
            self.failed = true;
            return Err(AkitaError::InvalidProof);
        }
        self.next += 1;
        self.queries.push(query);
        self.nonces.push(nonce);
        self.timing_ms.push((
            query.role,
            self.started
                .elapsed()
                .as_millis()
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?,
        ));
        Ok((nonce, result?))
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
            return Err(AkitaError::InvalidProof);
        }
        let mut tape = self.tape(role, (count * 21) as u64, 0, Some(0), 1)?;
        let mut values = vec![[0; 21]; count];
        for value in &mut values {
            tape.read(value).map_err(|_| AkitaError::InvalidProof)?;
            value[20] &= 3;
        }
        if tape.remaining() != 0 {
            self.failed = true;
            return Err(AkitaError::InvalidProof);
        }
        self.next += 1;
        Ok((0, values))
    }
}

#[test]
fn role573_old8192_gate_and_cap_fail_before_any_channel_query() {
    for copy in [1, 2] {
        let shape = &super::physical_shapes::shapes()[57];
        let valid = BackendQuery {
            copy,
            role: 573,
            raw_bytes: 4096,
            grind_bits: shape.bits(copy).unwrap(),
        };
        for (query, nonce) in [
            (
                BackendQuery {
                    raw_bytes: 8192,
                    ..valid
                },
                None,
            ),
            (
                BackendQuery {
                    grind_bits: valid.grind_bits ^ 1,
                    ..valid
                },
                None,
            ),
            (valid, Some(shape.nonce_limit(copy).unwrap())),
        ] {
            let mut channel = FullOpeningChannel::new(copy, [0; 2048], &[0; 4096]);
            // Focused pre-query rejection only: no invented preceding proof.
            channel.next = 573;
            assert!(channel.backend(query, nonce, |_| Ok(())).is_err());
            assert_eq!(channel.queries_started, 0);
            assert!(channel.queries.is_empty() && channel.nonces.is_empty());
            assert!(channel.failed);
        }
    }
}
