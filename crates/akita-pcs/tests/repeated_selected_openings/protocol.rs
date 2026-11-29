//! Test-owned outer framing. The application messages are synthetic; every
//! selected opening and its complete final response are real native PCS data.
use super::{
    channel::{frontend, Channel, Progress},
    fixture::Fixture,
};
use akita_config::proof_optimized::fp128::OneHot;
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{SelectedOpeningProof, SELECTED_CARRIER_PROOF_BYTES};
use akita_verifier::AkitaVerifier;
use jolt_transcript::{
    full_prefix::{FullPrefix, QueryShape},
    grind_bits::work_v1::WorkPolicyV1,
};

pub(super) const FINAL_RESPONSE_ROLE: u32 = 0xffff_fffe; // The copy driver's Z1/Z2 ordinary P record.
                                                         // Backend sends128 canonical P128 D values before its first serialized nonce.
pub(super) const BACKEND_NONCE0: usize = SELECTED_CARRIER_PROOF_BYTES + 128 * 16;
#[derive(Clone)]
pub(super) struct Opening {
    pub(super) copy: u8,
    pub(super) frontend_nonces: Vec<u64>,
    pub(super) proof: SelectedOpeningProof,
    pub(super) response: Vec<u8>,
    pub(super) first_backend_nonce: u64,
}
#[derive(Clone)]
pub(super) struct Pair {
    pub(super) header: Vec<u8>,
    pub(super) root: [u8; 2048],
    pub(super) openings: Vec<Opening>,
    pub(super) first_carrier: Vec<Vec<[u8; 21]>>,
    pub(super) first_backend: Vec<[u8; 32]>,
    pub(super) boundaries: Vec<(u64, u64)>,
}
#[derive(Clone, Copy)]
pub(super) enum Mode {
    Normal,
    RestartSecond,
    RestartPcsSecond,
    OmitFirstResponse,
    AlterFirstResponse,
    SwapProfiles,
}
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Failure {
    Framing { copy: Option<u8> },
    Frontend { copy: u8 },
    Native(Progress),
}
pub(super) struct VerifiedTrace {
    pub(super) first_carrier: Vec<Vec<[u8; 21]>>,
    pub(super) first_backend: Vec<[u8; 32]>,
}

pub(super) fn prove(fixture: &Fixture) -> Pair {
    let source_owner = std::ptr::from_ref(&fixture.source);
    let setup_owner = std::ptr::from_ref(&fixture.setup);
    let mut prefix = fixture.prefix(); // The ONLY positive-path initialization.
    let mut pair = Pair {
        header: fixture.header.clone(),
        root: fixture.root,
        openings: Vec::new(),
        first_carrier: Vec::new(),
        first_backend: Vec::new(),
        boundaries: Vec::new(),
    };
    for copy in [1, 2] {
        let started = std::time::Instant::now();
        let (claim, frontend_nonces) = frontend(&mut prefix, fixture, copy, 0, None).unwrap();
        let mut channel = Channel::new(&mut prefix, fixture, copy);
        let output = fixture
            .setup
            .prove_opening(&fixture.source, &claim, &mut channel)
            .unwrap();
        if channel.next_role().unwrap() != 1117 || channel.queries.len() != 601 {
            panic!("unconsumed selected opening");
        }
        if copy == 2 {
            assert!(channel.queries.iter().all(|(_, n)| *n == 0));
        }
        pair.first_carrier.push(channel.first_carrier.clone());
        pair.first_backend.push(channel.first_backend.unwrap());
        let first_backend_nonce = channel.queries[0].1;
        assert_eq!(
            &output.proof.as_bytes()[BACKEND_NONCE0..BACKEND_NONCE0 + 8],
            first_backend_nonce.to_le_bytes()
        );
        drop(channel);
        let before = prefix.next_sequence();
        prefix
            .absorb_message(FINAL_RESPONSE_ROLE, &output.final_response)
            .unwrap();
        pair.boundaries.push((before, prefix.next_sequence()));
        println!("repeated-openings-copy{copy}-proof-ms:{};proof-bytes:{};response-bytes:{};Z-sequence:{before};next-sequence:{}", started.elapsed().as_millis(), output.proof.as_bytes().len(), output.final_response.len(), prefix.next_sequence());
        pair.openings.push(Opening {
            copy,
            frontend_nonces,
            proof: output.proof,
            response: output.final_response,
            first_backend_nonce,
        });
        assert_eq!(source_owner, std::ptr::from_ref(&fixture.source));
        assert_eq!(setup_owner, std::ptr::from_ref(&fixture.setup));
        assert!(fixture.material.same_material(fixture.source.material()));
        assert!(fixture.material.same_material(fixture.setup.material()));
        assert_eq!(fixture.source.commitment_bytes(), fixture.root);
    }
    assert_ne!(pair.first_carrier[0], pair.first_carrier[1]);
    assert_ne!(pair.first_backend[0], pair.first_backend[1]);
    assert!(pair.boundaries.iter().all(|(a, b)| b == &(a + 1)));
    pair
}

pub(super) fn verify(
    fixture: &Fixture,
    pair: &Pair,
    byte: u8,
    mode: Mode,
) -> Result<VerifiedTrace, Failure> {
    if pair.header != fixture.header || pair.root != fixture.root || pair.openings.len() != 2 {
        return Err(Failure::Framing { copy: None });
    }
    let mut prefix = fixture.prefix(); // One verifier prefix for both copies.
    let mut consumed = 0;
    let mut trace = VerifiedTrace {
        first_carrier: Vec::new(),
        first_backend: Vec::new(),
    };
    for (index, opening) in pair.openings.iter().enumerate() {
        let copy = (index + 1) as u8;
        if opening.copy != copy {
            return Err(Failure::Framing { copy: Some(copy) });
        }
        if copy == 2 && matches!(mode, Mode::RestartSecond) {
            prefix = fixture.prefix();
        }
        let (claim, _) = frontend(
            &mut prefix,
            fixture,
            copy,
            byte,
            Some(&opening.frontend_nonces),
        )
        .map_err(|_| Failure::Frontend { copy })?;
        if copy == 2 && matches!(mode, Mode::RestartPcsSecond) {
            // Preserve the honest point/g. Even restoring g cannot replace the
            // lost enclosing history with an independently initialized PCS.
            prefix = fixture.prefix();
            let g: Vec<u8> = claim
                .value()
                .to_words()
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect();
            prefix
                .absorb_message(493, &g)
                .map_err(|_| Failure::Framing { copy: Some(copy) })?;
        }
        let mut channel = Channel::new(&mut prefix, fixture, copy);
        if matches!(mode, Mode::SwapProfiles) {
            channel.swap_profiles();
        }
        AkitaVerifier::<OneHot>::verify_selected_opening(
            &fixture.material,
            &claim,
            &opening.proof,
            &mut channel,
            &opening.response,
        )
        .map_err(|_| Failure::Native(channel.progress()))?;
        if channel
            .next_role()
            .map_err(|_| Failure::Native(channel.progress()))?
            != 1117
            || channel.queries.len() != 601
        {
            return Err(Failure::Framing { copy: Some(copy) });
        }
        trace.first_carrier.push(channel.first_carrier.clone());
        trace.first_backend.push(
            channel
                .first_backend
                .ok_or(Failure::Framing { copy: Some(copy) })?,
        );
        drop(channel);
        consumed += 1; // Only after actual native terminal/EOF verification.
        if copy == 1 && matches!(mode, Mode::OmitFirstResponse) {
            continue;
        }
        let mut response = opening.response.clone();
        if copy == 1 && matches!(mode, Mode::AlterFirstResponse) {
            response[0] ^= 1;
        }
        prefix
            .absorb_message(FINAL_RESPONSE_ROLE, &response)
            .map_err(|_| Failure::Framing { copy: Some(copy) })?;
    }
    if consumed != 2 {
        return Err(Failure::Framing { copy: None });
    }
    Ok(trace)
}

pub(super) fn first_query_probe(fixture: &Fixture, pair: &Pair, byte: u8) -> Vec<[u8; 21]> {
    let mut prefix = fixture.prefix();
    let _claim = frontend(&mut prefix, fixture, 1, byte, None).unwrap();
    // Sensitivity probe only: these q bytes are not claimed valid for altered s.
    prefix
        .absorb_message(493, &pair.openings[0].proof.as_bytes()[..2048])
        .unwrap();
    let shape = QueryShape::new(1, 147, WorkPolicyV1::new(0).unwrap()).unwrap();
    let mut tape = prefix.challenge(493, shape, &0u64.to_le_bytes()).unwrap();
    let mut values = vec![[0; 21]; 7];
    for value in &mut values {
        tape.read(value).unwrap();
        value[20] &= 3;
    }
    values
}

pub(super) fn known_bad_protected_gate(fixture: &Fixture, pair: &Pair) -> u64 {
    known_bad_gate_for_opening(fixture, &pair.openings[0])
}

pub(super) fn known_bad_gate_for_opening(fixture: &Fixture, opening: &Opening) -> u64 {
    assert_eq!(opening.copy, 1);
    let mut prefix: FullPrefix = fixture.prefix();
    let (claim, _) = frontend(&mut prefix, fixture, 1, 0, Some(&opening.frontend_nonces)).unwrap();
    let mut channel = Channel::new(&mut prefix, fixture, 1);
    AkitaVerifier::<OneHot>::verify_selected_carrier(
        &claim,
        &opening.proof.carrier().unwrap(),
        &mut channel,
    )
    .unwrap();
    assert_eq!(channel.next_role().unwrap(), 516);
    channel
        .absorb(
            516,
            &opening.proof.as_bytes()[SELECTED_CARRIER_PROOF_BYTES..BACKEND_NONCE0],
        )
        .unwrap();
    drop(channel);
    let shape = QueryShape::new(1, 36864, WorkPolicyV1::new(2).unwrap()).unwrap();
    let mut honest = prefix.clone();
    assert_eq!(
        honest
            .challenge(516, shape, &opening.first_backend_nonce.to_le_bytes())
            .unwrap()
            .nonce(),
        opening.first_backend_nonce
    );
    for nonce in 0..262144u64 {
        let mut probe = prefix.clone(); // Adversarial gate probe, never the positive cursor.
        if matches!(
            probe.challenge(516, shape, &nonce.to_le_bytes()),
            Err(jolt_transcript::full_prefix::FullPrefixError::GateRejected)
        ) {
            return nonce;
        }
    }
    panic!("fixed fixture had no failing protected nonce");
}

pub(super) fn changed_nonce(opening: &mut Opening, nonce: u64) {
    let mut bytes = opening.proof.as_bytes().to_vec();
    assert_eq!(
        bytes[BACKEND_NONCE0..BACKEND_NONCE0 + 8],
        opening.first_backend_nonce.to_le_bytes()
    );
    bytes[BACKEND_NONCE0..BACKEND_NONCE0 + 8].copy_from_slice(&nonce.to_le_bytes());
    opening.proof = SelectedOpeningProof::from_bytes(&bytes).unwrap();
}
