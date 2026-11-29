//! Owner, preparation-sharing and per-opening binding checks for the reusable
//! selected verifier handle.
//!
//! This crate has no CPU prover or transcript dev-dependency, so a probe
//! channel stands in for the enclosing cursor and records whether replay ever
//! reached the transcript. Actual copy1/copy2 proofs, prepared/fresh
//! acceptance equality and proof mutations through the prepared path are
//! exercised in akita-pcs `tests/selected_q28_route/full_opening.rs`.
#![cfg(feature = "labinius-trinomial")]
#![allow(missing_docs)]

use akita_algebra::binary::BinaryField128 as H;
use akita_config::proof_optimized::fp128::OneHot;
use akita_error::AkitaError;
use akita_params::selected_magnetar::{
    SelectedCopy, SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
};
use akita_transcript::full_prefix::{BackendQuery, BorrowedPcsChannel, ChallengeTape};
use akita_types::binary_source::{
    CarrierClaimMetadata, SelectedCarrierClaim, SelectedOpeningProof, SelectedSetupMaterial,
    SELECTED_CARRIER_PROOF_BYTES,
};
use akita_verifier::{AkitaVerifier, PreparedSelectedVerifier};
use std::sync::OnceLock;

const HEADER: &[u8] = include_bytes!(
    "../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
);
const SETUP_B: &[u8] = include_bytes!(
    "../../../specs/magnetar-selected/transcript-vectors/selected-actual-setup-b-v1.bin"
);
const ORDINARY_FIELD_ELEMENTS: usize = 40_370_176;

/// One completed full registration for this test binary.
fn material() -> SelectedSetupMaterial {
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

/// A distinct owner of the very same completed registration and metadata.
fn foreign_owner() -> SelectedSetupMaterial {
    SelectedSetupMaterial::new(material().registration().clone())
}

fn claim(material: SelectedSetupMaterial, copy: u8) -> SelectedCarrierClaim {
    SelectedCarrierClaim::new(
        material,
        if copy == 1 {
            SelectedCopy::Protected
        } else {
            SelectedCopy::Second
        },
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

fn proof() -> SelectedOpeningProof {
    SelectedOpeningProof::from_bytes(&vec![0; SELECTED_CARRIER_PROOF_BYTES + 64]).unwrap()
}

fn response() -> Vec<u8> {
    vec![0; 131072]
}

/// Enclosing-cursor probe. Every transcript operation is counted and fails,
/// so `transcript_uses == 0` means the opening was rejected before replay.
struct ProbeChannel {
    copy: u8,
    suite: Vec<u8>,
    header: Vec<u8>,
    root: Vec<u8>,
    transcript_uses: usize,
}

impl ProbeChannel {
    /// The fixture Header carrying the actual selected setupB, zero root.
    fn trusted(copy: u8) -> Self {
        let mut header = HEADER.to_vec();
        let len = header.len();
        header[len - 4096..].copy_from_slice(SETUP_B);
        Self {
            copy,
            suite: SELECTED_SETUP_SUITE.to_vec(),
            header,
            root: vec![0; 2048],
            transcript_uses: 0,
        }
    }
}

impl BorrowedPcsChannel for ProbeChannel {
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
        Ok(493)
    }
    fn absorb(&mut self, _role: u32, _payload: &[u8]) -> Result<(), AkitaError> {
        self.transcript_uses += 1;
        Err(AkitaError::InvalidProof)
    }
    fn backend<R>(
        &mut self,
        _query: BackendQuery,
        _nonce: Option<u64>,
        _decode: impl FnOnce(&mut ChallengeTape) -> Result<R, AkitaError>,
    ) -> Result<(u64, R), AkitaError> {
        self.transcript_uses += 1;
        Err(AkitaError::InvalidProof)
    }
    fn carrier_b162(
        &mut self,
        _role: u32,
        _count: usize,
        _nonce: Option<u64>,
    ) -> Result<(u64, Vec<[u8; 21]>), AkitaError> {
        self.transcript_uses += 1;
        Err(AkitaError::InvalidProof)
    }
}

/// Full-context mutations that structural binding or the setupB check must
/// reject before any setup materialization or transcript use.
fn rejected_contexts(copy: u8) -> Vec<(&'static str, ProbeChannel)> {
    let mutate = |change: fn(&mut ProbeChannel)| {
        let mut channel = ProbeChannel::trusted(copy);
        change(&mut channel);
        channel
    };
    vec![
        ("copy0", mutate(|c| c.copy = 0)),
        ("copy3", mutate(|c| c.copy = 3)),
        ("suite", mutate(|c| c.suite[0] ^= 1)),
        ("descriptor-length", mutate(|c| c.header[0] ^= 1)),
        ("descriptor-byte", mutate(|c| c.header[8] ^= 1)),
        (
            "setupB",
            mutate(|c| {
                let len = c.header.len();
                c.header[len - 4096] ^= 1;
            }),
        ),
        (
            "header-truncated",
            mutate(|c| {
                let len = c.header.len();
                c.header.truncate(len - 1);
            }),
        ),
        ("header-extended", mutate(|c| c.header.push(0))),
        ("root-noncanonical", mutate(|c| c.root[..16].fill(0xff))),
        ("root-length", mutate(|c| c.root.push(0))),
    ]
}

fn verify_prepared(
    prepared: &PreparedSelectedVerifier,
    claim: &SelectedCarrierClaim,
    channel: &mut ProbeChannel,
    response: &[u8],
) -> Result<(), AkitaError> {
    AkitaVerifier::<OneHot>::verify_selected_opening_prepared(
        prepared,
        claim,
        &proof(),
        channel,
        response,
    )
}

#[test]
fn prepared_handle_is_send_sync_clone_and_opaque_debug() {
    fn shared<T: Send + Sync + Clone + core::fmt::Debug + 'static>() {}
    shared::<PreparedSelectedVerifier>();
}

#[test]
fn preparation_is_derived_once_per_material_owner_and_shared_by_clones() {
    let material = material();
    let first = PreparedSelectedVerifier::prepare(&material).unwrap();
    let again = PreparedSelectedVerifier::prepare(&material.clone()).unwrap();
    let cloned = first.clone();
    assert!(first.material().same_material(&material));
    assert!(first.shares_preparation_with(&again));
    assert!(first.shares_preparation_with(&cloned));
    assert!(first.terminal_cache_bytes() > 0);
    assert_eq!(
        material.prepared_ordinary_field_elements(),
        Some(ORDINARY_FIELD_ELEMENTS)
    );
    assert_eq!(
        material.prepared_terminal_cache_bytes(),
        Some(first.terminal_cache_bytes())
    );
    // Concurrent preparation from owner clones reuses the one derivation.
    let concurrent: Vec<PreparedSelectedVerifier> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let owner = material.clone();
                scope.spawn(move || PreparedSelectedVerifier::prepare(&owner).unwrap())
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    });
    assert!(concurrent
        .iter()
        .all(|handle| handle.shares_preparation_with(&first)));
    // Matching registration/metadata does not confer preparation: there is no
    // global, seed- or digest-keyed cache across owners.
    let foreign = foreign_owner();
    assert!(!foreign.same_material(&material));
    assert_eq!(foreign.prepared_ordinary_field_elements(), None);
    assert_eq!(foreign.prepared_terminal_cache_bytes(), None);
    println!(
        "selected-prepared-verifier ordinary-field-elements:{ORDINARY_FIELD_ELEMENTS}; terminal-cache-bytes:{}",
        first.terminal_cache_bytes()
    );
}

#[test]
fn prepared_entry_requires_the_exact_claim_owner_and_response_extent() {
    let prepared = PreparedSelectedVerifier::prepare(&material()).unwrap();
    let foreign = foreign_owner();
    for copy in [1, 2] {
        let mut channel = ProbeChannel::trusted(copy);
        assert!(verify_prepared(
            &prepared,
            &claim(foreign.clone(), copy),
            &mut channel,
            &response()
        )
        .is_err());
        assert_eq!(channel.transcript_uses, 0, "foreign owner copy{copy}");
        for len in [0, 131071, 139265] {
            let mut channel = ProbeChannel::trusted(copy);
            assert!(verify_prepared(
                &prepared,
                &claim(material(), copy),
                &mut channel,
                &vec![0; len]
            )
            .is_err());
            assert_eq!(channel.transcript_uses, 0, "response {len} copy{copy}");
        }
    }
    assert_eq!(foreign.prepared_ordinary_field_elements(), None);
}

#[test]
fn one_prepared_handle_binds_every_opening_context_afresh() {
    let prepared = PreparedSelectedVerifier::prepare(&material()).unwrap();
    for copy in [1u8, 2] {
        let opening_claim = claim(material(), copy);
        let claim = &opening_claim;
        // The trusted full context binds; replay proceeds to the transcript.
        let mut channel = ProbeChannel::trusted(copy);
        assert!(verify_prepared(&prepared, claim, &mut channel, &response()).is_err());
        assert!(channel.transcript_uses > 0, "trusted context copy{copy}");
        // Root and unparsed Header bytes are per-opening data captured by
        // that opening's snapshot, never pinned in the shared preparation.
        let mut other_root = ProbeChannel::trusted(copy);
        other_root.root[0] ^= 1;
        let mut other_header = ProbeChannel::trusted(copy);
        other_header.header[8 + NORMATIVE_DESCRIPTOR_BYTES.len()] ^= 1;
        for (name, mut channel) in [("root", other_root), ("header-body", other_header)] {
            assert!(verify_prepared(&prepared, claim, &mut channel, &response()).is_err());
            assert!(channel.transcript_uses > 0, "{name} copy{copy}");
        }
        // A claim for the other copy never reaches the transcript.
        let mut wrong_copy = ProbeChannel::trusted(if copy == 1 { 2 } else { 1 });
        assert!(verify_prepared(&prepared, claim, &mut wrong_copy, &response()).is_err());
        assert_eq!(wrong_copy.transcript_uses, 0, "wrong copy copy{copy}");
        for (name, mut channel) in rejected_contexts(copy) {
            assert!(verify_prepared(&prepared, claim, &mut channel, &response()).is_err());
            assert_eq!(channel.transcript_uses, 0, "{name} copy{copy}");
        }
    }
    // Failed openings leave the immutable handle exactly as it was, and it
    // still binds a later trusted opening.
    let fresh = PreparedSelectedVerifier::prepare(&material()).unwrap();
    assert!(prepared.shares_preparation_with(&fresh));
    let later_claim = claim(material(), 1);
    let mut channel = ProbeChannel::trusted(1);
    assert!(verify_prepared(&prepared, &later_claim, &mut channel, &response()).is_err());
    assert!(channel.transcript_uses > 0);
}

#[test]
fn compatibility_entry_rejects_malformed_context_before_materializing() {
    // An unprepared owner: any materialization would become observable.
    let owner = foreign_owner();
    for copy in [1, 2] {
        let owner_claim = claim(owner.clone(), copy);
        for (name, mut channel) in rejected_contexts(copy) {
            assert!(AkitaVerifier::<OneHot>::verify_selected_opening(
                &owner,
                &owner_claim,
                &proof(),
                &mut channel,
                &response()
            )
            .is_err());
            assert_eq!(channel.transcript_uses, 0, "{name} copy{copy}");
        }
        // A claim from another owner is rejected before context binding.
        let other_claim = claim(material(), copy);
        let mut channel = ProbeChannel::trusted(copy);
        assert!(AkitaVerifier::<OneHot>::verify_selected_opening(
            &owner,
            &other_claim,
            &proof(),
            &mut channel,
            &response()
        )
        .is_err());
        assert_eq!(channel.transcript_uses, 0, "owner mismatch copy{copy}");
    }
    assert_eq!(owner.prepared_ordinary_field_elements(), None);
    assert_eq!(owner.prepared_terminal_cache_bytes(), None);
}

#[test]
fn compatibility_entry_reuses_the_material_owned_preparation() {
    let material = material();
    for copy in [1, 2] {
        let mut channel = ProbeChannel::trusted(copy);
        assert!(AkitaVerifier::<OneHot>::verify_selected_opening(
            &material,
            &claim(material.clone(), copy),
            &proof(),
            &mut channel,
            &response()
        )
        .is_err());
        assert!(channel.transcript_uses > 0, "copy{copy}");
    }
    let prepared = PreparedSelectedVerifier::prepare(&material).unwrap();
    let again = PreparedSelectedVerifier::prepare(&material).unwrap();
    assert!(prepared.shares_preparation_with(&again));
    assert_eq!(
        material.prepared_terminal_cache_bytes(),
        Some(prepared.terminal_cache_bytes())
    );
}
