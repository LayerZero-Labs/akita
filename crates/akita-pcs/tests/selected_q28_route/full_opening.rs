//! Actual fixed-shape PCS opening over a test-owned full-prefix prefix. These fixtures
//! do not certify a VM execution or the future concrete the application adapter context adapter.
//!
//! One material-derived `PreparedSelectedVerifier` serves both actual copies.
//! Every accepted opening is checked by the compatibility entry and by the
//! prepared entry on independent fresh channels, and every mutation is
//! rejected by both.
use super::{carrier, full_channel::FullOpeningChannel};
use akita_config::proof_optimized::fp128::OneHot;
use akita_cpu_backend::native_root::CpuSelectedSetup;
use akita_params::selected_magnetar::SelectedCopy;
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{
    CarrierClaimMetadata, SelectedCarrierClaim, SelectedOpeningOutput, SelectedOpeningProof,
    SelectedSetupMaterial, SELECTED_CARRIER_PROOF_BYTES,
};
use akita_verifier::{AkitaVerifier, PreparedSelectedVerifier};

/// Accept one actual opening through the reusable prepared handle on a fresh
/// channel, and require its exact query/nonce/message trace to equal the
/// producer's. Returns that verifier channel for further observation.
fn accept_prepared(
    prepared: &PreparedSelectedVerifier,
    claim: &SelectedCarrierClaim,
    output: &SelectedOpeningOutput,
    producer: &FullOpeningChannel,
    copy: u8,
    root: [u8; 2048],
    setup_b: &[u8; 4096],
) -> FullOpeningChannel {
    let mut verifier = FullOpeningChannel::new(copy, root, setup_b);
    AkitaVerifier::<OneHot>::verify_selected_opening_prepared(
        prepared,
        claim,
        &output.proof,
        &mut verifier,
        &output.final_response,
    )
    .unwrap_or_else(|error| panic!("prepared selected verifier copy{copy}: {error:?}"));
    assert_eq!(verifier.next_role().unwrap(), 1117);
    assert_eq!(producer.queries, verifier.queries);
    assert_eq!(producer.nonces, verifier.nonces);
    assert_eq!(producer.messages, verifier.messages);
    verifier
}

fn frozen_trace(channel: &FullOpeningChannel, copy: u8) {
    let shapes = super::physical_shapes::shapes();
    assert_eq!(channel.queries.len(), shapes.len());
    assert_eq!(channel.nonces.len(), shapes.len());
    for ((query, &nonce), shape) in channel.queries.iter().zip(&channel.nonces).zip(shapes) {
        let admitted = super::physical_shapes::require_query(copy, *query, Some(nonce))
            .unwrap_or_else(|error| panic!("independent selected-catalog shape {}: {error:?}", shape.site));
        assert_eq!(admitted.role, shape.role);
        if shape.codec == "P128" {
            assert_eq!(query.raw_bytes, 4096 * shape.dimension as u64);
        }
    }
    let snapshot: serde_json::Value =
        serde_json::from_str(include_str!("t22-physical-shapes.json")).unwrap();
    println!(
        "selected-catalog-artifact-sha256:{}; source-commit:{}; catalog-id:{}",
        snapshot["provenance"]["artifact_sha256"].as_str().unwrap(),
        snapshot["provenance"]["source_commit"].as_str().unwrap(),
        snapshot["provenance"]["catalog_id_sha256"]
            .as_str()
            .unwrap()
    );
    if copy == 2 {
        assert!(channel.nonces.iter().all(|&nonce| nonce == 0));
    }
}

#[allow(clippy::too_many_arguments)]
fn reject_reused_proof(
    setup: &CpuSelectedSetup,
    prepared: &PreparedSelectedVerifier,
    claim: &SelectedCarrierClaim,
    proof: &SelectedOpeningProof,
    response: &[u8],
    copy: u8,
    root: [u8; 2048],
    messages: &[(u32, usize)],
) {
    let cases = std::cell::Cell::new(0usize);
    // Each case is rejected by the compatibility entry (`material`, `claim`)
    // and by the shared prepared handle (`prepared_claim`), each on its own
    // fresh channel from `channel`.
    let check = |bytes: &[u8],
                 response: &[u8],
                 channel: &dyn Fn() -> FullOpeningChannel,
                 material: &SelectedSetupMaterial,
                 claim: &SelectedCarrierClaim,
                 prepared_claim: &SelectedCarrierClaim| {
        let changed = SelectedOpeningProof::from_bytes(bytes).unwrap();
        assert!(AkitaVerifier::<OneHot>::verify_selected_opening(
            material,
            claim,
            &changed,
            &mut channel(),
            response
        )
        .is_err());
        assert!(AkitaVerifier::<OneHot>::verify_selected_opening_prepared(
            prepared,
            prepared_claim,
            &changed,
            &mut channel(),
            response
        )
        .is_err());
        cases.set(cases.get() + 1);
    };
    let reject = |bytes: &[u8], response: &[u8], channel: &dyn Fn() -> FullOpeningChannel| {
        check(bytes, response, channel, setup.material(), claim, claim)
    };
    let fresh = || FullOpeningChannel::new(copy, root, setup.setup_commitment_bytes());
    // Carrier partial, mandatory zero frontend nonce, and backend C0 nonce.
    for offset in [0, 2048, SELECTED_CARRIER_PROOF_BYTES + 2048 + 7] {
        let mut bytes = proof.as_bytes().to_vec();
        bytes[offset] ^= 128;
        reject(&bytes, response, &fresh);
    }
    let mut trailing = proof.as_bytes().to_vec();
    trailing.push(0);
    reject(&trailing, response, &fresh);
    reject(
        &proof.as_bytes()[..proof.as_bytes().len() - 1],
        response,
        &fresh,
    );
    let mut wrong_response = response.to_vec();
    wrong_response[0] ^= 1;
    reject(proof.as_bytes(), &wrong_response, &fresh);
    // Match the externally returned response to the tampered wire, so this
    // negative reaches canonical Rice/ring equations rather than only equality.
    let mut wrong_wire = proof.as_bytes().to_vec();
    let z_start = wrong_wire.len() - response.len();
    wrong_wire[z_start] ^= 1;
    reject(&wrong_wire, &wrong_response, &fresh);
    // Locate messages from the instrumented P trace, not a second production
    // decoder: every physical role contributes exactly one serialized8B nonce.
    assert_eq!(messages[0], (493, 16)); // inherited Mosaic g is outside this proof
    let mut role = 493;
    let mut cursor = 0usize;
    let mut located = Vec::new();
    for &(next, len) in &messages[1..] {
        assert!(next >= role);
        cursor += (next - role) as usize * 8;
        role = next;
        located.push((next, cursor, len));
        cursor += len;
    }
    assert_eq!(
        cursor + (1117 - role) as usize * 8 + 4 + response.len(),
        proof.as_bytes().len()
    );
    let root_endpoints = located
        .iter()
        .filter(|&&(r, _, n)| r == 547 && n == 16)
        .collect::<Vec<_>>();
    assert_eq!(root_endpoints.len(), 2); // w endpoint, then Stage3 setup claim
    let prefix = located
        .iter()
        .find(|&&(r, _, n)| r == 573 && n == 16)
        .unwrap();
    let ordinary = located
        .iter()
        .find(|&&(r, _, n)| r == 1116 && n == 16)
        .unwrap();
    let t = located.iter().find(|&&(_, _, n)| n == 6528 * 16).unwrap();
    let e = located.iter().find(|&&(_, _, n)| n == 384 * 16).unwrap();
    for offset in [
        root_endpoints[0].1,
        root_endpoints[1].1,
        prefix.1,
        ordinary.1,
        t.1 + t.2 - 16,
        e.1 + e.2 - 16,
    ] {
        let mut changed = proof.as_bytes().to_vec();
        changed[offset] ^= 1;
        reject(&changed, response, &fresh);
    }
    // A distinct owner of the same registration, with matching Claim52
    // metadata/point/value, is foreign: the compatibility entry rejects it as
    // the verifier material and the prepared handle rejects it as the claim.
    let other_material = SelectedSetupMaterial::new(setup.material().registration().clone());
    let foreign_claim = SelectedCarrierClaim::new(
        other_material.clone(),
        claim.copy(),
        CarrierClaimMetadata {
            claim_id: 52,
            consumer: 1,
            consumption_role: 493,
            length: 1 << 29,
            polynomial: [0x1d; 32],
        },
        claim.point(),
        claim.value(),
    )
    .unwrap();
    check(
        proof.as_bytes(),
        response,
        &fresh,
        &other_material,
        claim,
        &foreign_claim,
    );
    // Rejection derived nothing for the foreign owner (no shared/global cache).
    assert_eq!(other_material.prepared_ordinary_field_elements(), None);
    assert_eq!(other_material.prepared_terminal_cache_bytes(), None);
    let wrong_copy = if copy == 1 { 2 } else { 1 };
    let other_claim = carrier::carrier_claim(if wrong_copy == 1 {
        SelectedCopy::Protected
    } else {
        SelectedCopy::Second
    });
    check(
        proof.as_bytes(),
        response,
        &|| FullOpeningChannel::new(wrong_copy, root, setup.setup_commitment_bytes()),
        setup.material(),
        &other_claim,
        &other_claim,
    );
    // Construct each prefix from its actual changed full Header/root. A lying
    // port that reports bytes different from its real prefix is outside this
    // trusted lower-adapter contract; the application adapter must separately enforce pairing.
    let header = fresh().header().to_vec();
    for offset in [
        8 + akita_params::selected_magnetar::NORMATIVE_DESCRIPTOR_BYTES.len(),
        header.len() - 1,
    ] {
        let mut changed = header.clone();
        changed[offset] ^= 1;
        reject(proof.as_bytes(), response, &|| {
            FullOpeningChannel::from_header(copy, root, changed.clone())
        });
    }
    let mut other_root = root;
    other_root[0] ^= 1;
    reject(proof.as_bytes(), response, &|| {
        FullOpeningChannel::new(copy, other_root, setup.setup_commitment_bytes())
    });
    assert_eq!(cases.get(), 18);
    println!("selected-copy{copy}-replay-negative-cases:{}", cases.get());
    // Terminal-tail malformation with a matching external response: the last
    // z byte (canonical Rice data/zero padding), and a z payload one byte short
    // (wire/Rice EOF). Both entries must reject each.
    let mut tail_wire = proof.as_bytes().to_vec();
    let last = tail_wire.len() - 1;
    tail_wire[last] ^= 0x80;
    let mut tail_response = response.to_vec();
    let last = tail_response.len() - 1;
    tail_response[last] ^= 0x80;
    reject(&tail_wire, &tail_response, &fresh);
    reject(
        &proof.as_bytes()[..proof.as_bytes().len() - 1],
        &response[..response.len() - 1],
        &fresh,
    );
    assert_eq!(cases.get(), 20);
    println!(
        "selected-copy{copy}-prepared-and-fresh-negative-cases:{}",
        cases.get()
    );
}

#[test]
fn actual_public_selected_cpu_opening_executes_all_601_backend_roles() {
    let source = carrier::source();
    let setup = CpuSelectedSetup::prepare(carrier::material()).unwrap();
    // One reusable verifier preparation for both copies, derived only from
    // the same actual material owner; it holds no context or challenge state.
    let prepared = PreparedSelectedVerifier::prepare(setup.material()).unwrap();
    assert!(prepared.material().same_material(setup.material()));
    println!(
        "selected-prepared-verifier-terminal-cache-bytes:{}; ordinary-field-elements:{:?}",
        prepared.terminal_cache_bytes(),
        setup.material().prepared_ordinary_field_elements()
    );
    let mut accepted = Vec::new();
    // Reuse the actual immutable source/hints/common setup; each opening has
    // its own actual RAII lifetime. Valid copy IDs are Protected1 and Second2.
    for (copy, kind) in [(1, SelectedCopy::Protected), (2, SelectedCopy::Second)] {
        let claim = carrier::carrier_claim(kind);
        let mut channel = FullOpeningChannel::new(
            copy,
            source.commitment_bytes(),
            setup.setup_commitment_bytes(),
        );
        let output = setup.prove_opening(source, &claim, &mut channel).unwrap_or_else(|error| {
            panic!("actual selected producer copy{copy} failed at role {:?} after {} backend queries: {error:?}", channel.next_role(), channel.queries.len())
        });
        assert_eq!(channel.next_role().unwrap(), 1117);
        let mut verifier = FullOpeningChannel::new(
            copy,
            source.commitment_bytes(),
            setup.setup_commitment_bytes(),
        );
        AkitaVerifier::<OneHot>::verify_selected_opening(
            setup.material(),
            &claim,
            &output.proof,
            &mut verifier,
            &output.final_response,
        )
        .unwrap();
        assert_eq!(verifier.next_role().unwrap(), 1117);
        assert_eq!(channel.queries, verifier.queries);
        assert_eq!(channel.nonces, verifier.nonces);
        assert_eq!(channel.messages, verifier.messages);
        // The compatibility entry reused the very same material-owned
        // preparation as the shared handle.
        assert!(prepared.shares_preparation_with(
            &PreparedSelectedVerifier::prepare(setup.material()).unwrap()
        ));
        let prepared_verifier = accept_prepared(
            &prepared,
            &claim,
            &output,
            &channel,
            copy,
            source.commitment_bytes(),
            setup.setup_commitment_bytes(),
        );
        frozen_trace(&channel, copy);
        frozen_trace(&verifier, copy);
        frozen_trace(&prepared_verifier, copy);
        assert!((131072..=139264).contains(&output.final_response.len()));
        println!(
            "selected-full-opening-copy{copy}-bytes:{}; final-response:{}",
            output.proof.as_bytes().len(),
            output.final_response.len()
        );
        println!(
            "selected-full-query-copy{copy}-timing-ms:{}",
            serde_json::to_string(&channel.timing_ms).unwrap()
        );
        // Optional local vector output for the final private evidence packet.
        // This path is test output only, never a setup/proof input or selector.
        if let Some(directory) = std::env::var_os("AKITA_SELECTED_VECTOR_DIR") {
            let directory = std::path::PathBuf::from(directory);
            std::fs::create_dir_all(&directory).unwrap();
            for (suffix, bytes) in [
                ("proof", output.proof.as_bytes()),
                ("response", output.final_response.as_slice()),
                ("header", channel.header()),
                ("root", channel.root_commitment()),
            ] {
                std::fs::write(directory.join(format!("copy{copy}.{suffix}.bin")), bytes).unwrap();
            }
        }
        // All corruptions reuse this produced proof; no negative reproves.
        reject_reused_proof(
            &setup,
            &prepared,
            &claim,
            &output.proof,
            &output.final_response,
            copy,
            source.commitment_bytes(),
            &channel.messages,
        );
        // Aborted/failed openings above leave the shared handle unchanged:
        // the same actual opening is accepted again with the same trace.
        accept_prepared(
            &prepared,
            &claim,
            &output,
            &channel,
            copy,
            source.commitment_bytes(),
            setup.setup_commitment_bytes(),
        );
        accepted.push((copy, claim, output, channel));
    }
    // After both copies and all negatives, the one handle still accepts each
    // copy in reverse order with its own exact trace: no challenge-dependent
    // state is carried from one opening (or copy) into the next.
    for (copy, claim, output, producer) in accepted.iter().rev() {
        accept_prepared(
            &prepared,
            claim,
            output,
            producer,
            *copy,
            source.commitment_bytes(),
            setup.setup_commitment_bytes(),
        );
    }
    assert!(prepared
        .shares_preparation_with(&PreparedSelectedVerifier::prepare(setup.material()).unwrap()));
}
