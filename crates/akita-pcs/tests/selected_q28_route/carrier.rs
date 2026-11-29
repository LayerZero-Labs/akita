//! Real CPU source/Carrier primitive over the one shared full-prefix prefix. The
//! fixture's canonical setupB is not a selected verifier-cache installation;
//! complete setupB/native-root/suffix admission remains a separate gate.
use akita_algebra::binary::{BinaryField128 as H, BinaryField162 as B};
use akita_config::proof_optimized::fp128::OneHot;
use akita_cpu_backend::native_root::CpuSelectedSource;
use akita_error::AkitaError;
use akita_params::selected_magnetar::{
    SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
};
use akita_transcript::full_prefix::{BackendQuery, BorrowedPcsChannel, ChallengeTape};
use akita_types::binary_source::{
    CarrierClaimMetadata, SelectedCarrierClaim, SelectedCarrierProof, SelectedSetupMaterial,
    SELECTED_CARRIER_PROOF_BYTES,
};
use jolt_transcript::{
    full_prefix::{FullPrefix, QueryShape, TranscriptLimits},
    grind_bits::work_v1::WorkPolicyV1,
};
use std::sync::OnceLock;

pub(super) fn material() -> SelectedSetupMaterial {
    static MATERIAL: OnceLock<SelectedSetupMaterial> = OnceLock::new();
    MATERIAL
        .get_or_init(|| {
            SelectedSetupMaterial::new(
                SelectedSetupContext::new(
                    SELECTED_SETUP_SUITE,
                    NORMATIVE_DESCRIPTOR_BYTES,
                    [0; 32],
                )
                .unwrap()
                .register()
                .unwrap(),
            )
        })
        .clone()
}

pub(super) fn source() -> &'static CpuSelectedSource {
    static SOURCE: OnceLock<CpuSelectedSource> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let mut carriers = vec![0u128; 1 << 22];
        carriers[0] = 2; // q0=X at the Boolean carrier point: nonsymmetric E*x.
        CpuSelectedSource::commit(material(), carriers).unwrap()
    })
}

pub(super) fn carrier_claim(copy: SelectedCopy) -> SelectedCarrierClaim {
    SelectedCarrierClaim::new(
        material(),
        copy,
        CarrierClaimMetadata {
            claim_id: 52,
            consumer: 1,
            consumption_role: 493,
            length: 1 << 29,
            polynomial: [0x1d; 32],
        },
        &[H::ZERO; 29],
        H::ZERO,
    )
    .unwrap()
}

pub(super) struct CarrierComponentChannel {
    copy: u8,
    pub(super) next: u32,
    suite: Vec<u8>,
    header: Vec<u8>,
    root: [u8; 2048],
    prefix: FullPrefix,
    events: Vec<(u8, u32, usize)>,
}
impl CarrierComponentChannel {
    pub(super) fn new(copy: u8, root: [u8; 2048], alter_header: bool) -> Self {
        let mut header = include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
        )
        .to_vec();
        if alter_header {
            header[8 + NORMATIVE_DESCRIPTOR_BYTES.len()] ^= 1;
        }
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
        // Mosaic's inherited g, already absorbed after Q492. Carrier MUST NOT repeat it.
        prefix.absorb_message(493, &[0; 16]).unwrap();
        Self {
            copy,
            next: 493,
            suite: SELECTED_SETUP_SUITE.to_vec(),
            header,
            root,
            prefix,
            events: vec![(0x10, 493, 16)],
        }
    }
    pub(super) fn root_c0(&mut self) -> akita_challenges::Challenges {
        use akita_challenges::{
            BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing, Challenges,
            SparseChallenge,
        };
        assert_eq!(self.next, 516);
        let shape = QueryShape::new(
            u64::from(self.copy),
            36_864,
            WorkPolicyV1::new(if self.copy == 1 { 2 } else { 0 }).unwrap(),
        )
        .unwrap();
        let mut tape = self
            .prefix
            .search(516, shape, if self.copy == 1 { 1 << 18 } else { 1 })
            .unwrap();
        let mut raw = vec![0; 36_864];
        tape.read(&mut raw).unwrap();
        assert_eq!(tape.remaining(), 0);
        let sampler = BinaryChallengeSampler::new(
            BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap(),
        );
        let binary = sampler.decode_direct_tape(&raw, 256).unwrap().unwrap();
        self.events.push((0xff, 516, 256));
        self.next = 517;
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
        .unwrap()
    }
}
impl BorrowedPcsChannel for CarrierComponentChannel {
    fn copy_id(&self) -> u8 {
        self.copy
    }
    fn suite(&self) -> &[u8] {
        &self.suite
    }
    fn header(&self) -> &[u8] {
        &self.header
    }
    fn root_commitment(&self) -> &[u8] {
        &self.root
    }
    fn next_role(&self) -> Result<u32, AkitaError> {
        Ok(self.next)
    }
    fn absorb(&mut self, role: u32, payload: &[u8]) -> Result<(), AkitaError> {
        if role != self.next {
            return Err(AkitaError::InvalidProof);
        }
        self.prefix
            .absorb_message(role, payload)
            .map_err(|_| AkitaError::InvalidProof)?;
        self.events.push((0x10, role, payload.len()));
        Ok(())
    }
    fn backend<R>(
        &mut self,
        _: BackendQuery,
        _: Option<u64>,
        _: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<(u64, R), AkitaError> {
        // Deliberately cannot stand in for a complete selected PCS provider.
        Err(AkitaError::InvalidInput(
            "Carrier-only fixture has no backend continuation".into(),
        ))
    }
    fn carrier_b162(
        &mut self,
        role: u32,
        count: usize,
        nonce: Option<u64>,
    ) -> Result<(u64, Vec<[u8; 21]>), AkitaError> {
        if role != self.next
            || !(493..=515).contains(&role)
            || count != if role == 493 { 7 } else { 1 }
            || nonce.is_some_and(|n| n != 0)
        {
            return Err(AkitaError::InvalidProof);
        }
        let shape = QueryShape::new(
            u64::from(self.copy),
            (21 * count) as u64,
            WorkPolicyV1::new(0).unwrap(),
        )
        .unwrap();
        let mut tape = self
            .prefix
            .challenge(role, shape, &0u64.to_le_bytes())
            .map_err(|_| AkitaError::InvalidProof)?;
        let mut values = vec![[0u8; 21]; count];
        for value in &mut values {
            tape.read(value).map_err(|_| AkitaError::InvalidProof)?;
            value[20] &= 3;
        }
        if tape.remaining() != 0 {
            return Err(AkitaError::InvalidProof);
        }
        self.events.push((0xff, role, count));
        self.next += 1;
        Ok((0, values))
    }
}

#[test]
fn public_cpu_carrier_component_preserves_basis_rows_and_exact_joint_wire() {
    let source = source();
    let claim = carrier_claim(SelectedCopy::Protected);
    let root = source.commitment_bytes();
    let mut prover = CarrierComponentChannel::new(1, root, false);
    let (proof, terminal) = source.prove_carrier(&claim, &mut prover).unwrap();
    assert_eq!(proof.as_bytes().len(), SELECTED_CARRIER_PROOF_BYTES);
    assert_eq!(
        u128::from_le_bytes(proof.as_bytes()[..16].try_into().unwrap()),
        2
    );
    assert!(proof.as_bytes()[16..2048].iter().all(|&b| b == 0));
    assert_eq!(prover.events[1], (0x10, 493, 2048));
    assert_eq!(prover.events[2], (0xff, 493, 7));
    assert_eq!(
        prover
            .events
            .iter()
            .filter(|&&e| e == (0x10, 493, 16))
            .count(),
        1
    );
    assert_eq!(prover.events.iter().filter(|e| e.0 == 0xff).count(), 23);
    assert_eq!(prover.next, 516);
    let expected = terminal
        .point()
        .iter()
        .fold(B::ONE, |acc, &r| acc * (B::ONE + r))
        * B::from_bytes(&{
            let mut value = [0u8; 21];
            value[0] = 2;
            value
        })
        .unwrap();
    assert_eq!(terminal.value(), expected);
    let mut verifier = CarrierComponentChannel::new(1, root, false);
    let verified = akita_verifier::AkitaVerifier::<OneHot>::verify_selected_carrier(
        &claim,
        &proof,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(verified.value(), terminal.value());
    assert_eq!(verified.point(), terminal.point());
    assert_eq!(prover.events, verifier.events);
    println!(
        "carrier-component-root-hex:{}",
        root.iter().map(|x| format!("{x:02x}")).collect::<String>()
    );
    println!(
        "carrier-component-proof-hex:{}",
        proof
            .as_bytes()
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    );
}

#[test]
fn public_carrier_component_rejects_mutations_and_context_source_substitution() {
    let source = source();
    let claim = carrier_claim(SelectedCopy::Protected);
    let root = source.commitment_bytes();
    let (proof, _) = source
        .prove_carrier(&claim, &mut CarrierComponentChannel::new(1, root, false))
        .unwrap();
    for (offset, mask) in [
        (0, 1),
        (2048, 1),
        (2056 + 20, 128),
        (SELECTED_CARRIER_PROOF_BYTES - 1, 128),
    ] {
        let mut bytes = proof.as_bytes().to_vec();
        bytes[offset] ^= mask;
        let changed = SelectedCarrierProof::from_bytes(&bytes).unwrap();
        assert!(
            akita_verifier::AkitaVerifier::<OneHot>::verify_selected_carrier(
                &claim,
                &changed,
                &mut CarrierComponentChannel::new(1, root, false)
            )
            .is_err()
        );
    }
    for len in [
        0,
        SELECTED_CARRIER_PROOF_BYTES - 1,
        SELECTED_CARRIER_PROOF_BYTES + 1,
    ] {
        assert!(SelectedCarrierProof::from_bytes(&vec![0; len]).is_err());
    }
    assert!(
        akita_verifier::AkitaVerifier::<OneHot>::verify_selected_carrier(
            &claim,
            &proof,
            &mut CarrierComponentChannel::new(1, root, true)
        )
        .is_err()
    );
    let second = carrier_claim(SelectedCopy::Second);
    assert!(
        akita_verifier::AkitaVerifier::<OneHot>::verify_selected_carrier(
            &second,
            &proof,
            &mut CarrierComponentChannel::new(2, root, false)
        )
        .is_err()
    );
    let mut changed_root = root;
    changed_root[0] ^= 1;
    let mut channel = CarrierComponentChannel::new(1, changed_root, false);
    assert!(source.prove_carrier(&claim, &mut channel).is_err());
    assert_eq!(channel.events.len(), 1); // only Mosaic's inherited g, no Carrier P/Q
}

#[test]
fn actual_trusted_statement_headers_check_full_u64_map_and_boundaries() {
    // Generated by the actual cross-repository TrustedStatement/SharedContext;
    // provenance and the standalone consumer source accompany these bytes.
    let headers: [&[u8]; 3] = [
        include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
        ),
        include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-1.bin"
        ),
        include_bytes!(
            "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-2.bin"
        ),
    ];
    let material = material();
    let root = [0; 2048]; // parser association only, not a selected root proof
    let map_count = 8 + NORMATIVE_DESCRIPTOR_BYTES.len() + 65536 + 128 + 8;
    let map_start = map_count + 8;
    for (header, count) in headers.into_iter().zip([0, 1, 1024]) {
        assert_eq!(
            u64::from_le_bytes(header[map_count..map_start].try_into().unwrap()),
            count
        );
        let channel = CarrierComponentChannel::from_header(1, root, header.to_vec());
        let snapshot = material.bind_context(&channel).unwrap();
        assert_eq!(snapshot.header(), header);
        assert_eq!(snapshot.setup_commitment().len(), 4096);
        snapshot.require_same(&channel).unwrap();
        let mut changed = CarrierComponentChannel::from_header(1, root, header.to_vec());
        changed.header[8 + NORMATIVE_DESCRIPTOR_BYTES.len()] ^= 1;
        assert!(snapshot.require_same(&changed).is_err());
    }
    assert_eq!(
        u64::from_le_bytes(headers[1][map_start..map_start + 8].try_into().unwrap()),
        0xfedcba9876543210
    );
    assert_eq!(
        u64::from_le_bytes(
            headers[1][map_start + 8..map_start + 16]
                .try_into()
                .unwrap()
        ),
        0x8877665544332211
    );
    let check = |bytes: Vec<u8>| {
        material
            .bind_context(&CarrierComponentChannel::from_header(1, root, bytes))
            .is_ok()
    };
    for address in [0, 0xff8, 0x1100, u64::MAX - 7] {
        let mut header = headers[1].to_vec();
        header[map_start..map_start + 8].copy_from_slice(&address.to_le_bytes());
        assert!(check(header));
    }
    for address in [1u64, 0xff9, 0x1000, 0x1078, 0x1080, 0x10f8, u64::MAX] {
        let mut header = headers[1].to_vec();
        header[map_start..map_start + 8].copy_from_slice(&address.to_le_bytes());
        assert!(!check(header));
    }
    let mut zero = headers[1].to_vec();
    zero[map_start + 8..map_start + 16].fill(0);
    assert!(!check(zero));
    for width in [0, 9, 15, 17, 24] {
        let mut malformed = headers[1][..map_start].to_vec();
        malformed.resize(map_start + width, 1);
        malformed.extend_from_slice(&headers[1][map_start + 16..]);
        assert!(!check(malformed));
    }
    let mut extra = headers[2].to_vec();
    extra[map_count..map_start].copy_from_slice(&1025u64.to_le_bytes());
    extra.splice(map_start..map_start, [0u8; 16]);
    assert!(!check(extra));
    for address in [0x1100u64, 0x1100 - 8] {
        let mut duplicate_or_reversed = headers[2].to_vec();
        duplicate_or_reversed[map_start + 16..map_start + 24]
            .copy_from_slice(&address.to_le_bytes());
        assert!(!check(duplicate_or_reversed));
    }
}

#[test]
fn public_cpu_carrier_uses_actual_derived_setup_b_as_a_separate_input_vector() {
    let source = source();
    let claim = carrier_claim(SelectedCopy::Protected);
    let root = source.commitment_bytes();
    let mut header = include_bytes!(
        "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
    )
    .to_vec();
    let len = header.len();
    header[len - 4096..].copy_from_slice(include_bytes!(
        "../../../../specs/magnetar-selected/transcript-vectors/selected-actual-setup-b-v1.bin"
    ));
    let mut prover = CarrierComponentChannel::from_header(1, root, header.clone());
    let (proof, terminal) = source.prove_carrier(&claim, &mut prover).unwrap();
    let replay = akita_verifier::AkitaVerifier::<OneHot>::verify_selected_carrier(
        &claim,
        &proof,
        &mut CarrierComponentChannel::from_header(1, root, header),
    )
    .unwrap();
    assert_eq!(replay.point(), terminal.point());
    assert_eq!(replay.value(), terminal.value());
    println!(
        "carrier-actual-setup-root-hex:{}",
        root.iter().map(|x| format!("{x:02x}")).collect::<String>()
    );
    println!(
        "carrier-actual-setup-proof-hex:{}",
        proof
            .as_bytes()
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    );
}
