mod channel;
mod fixture;
mod protocol;

use akita_types::binary_source::SelectedOpeningProof;
use fixture::Fixture;
use protocol::{Failure, Mode, Pair};

fn native(copy: u8, role: u32, queries: usize, carrier: usize, gate: bool) -> Failure {
    Failure::Native(channel::Progress {
        copy,
        role,
        backend_queries: queries,
        backend_invocations: queries + usize::from(gate),
        first_carrier_values: carrier,
        gate_rejected: gate,
    })
}

#[test]
fn real_retained_source_opens_twice_on_one_prefix_and_rejects_replay_attacks() {
    let fixture = Fixture::new();
    let pair = protocol::prove(&fixture);
    let started = std::time::Instant::now();
    let trace = protocol::verify(&fixture, &pair, 0, Mode::Normal).unwrap();
    assert_eq!(trace.first_carrier, pair.first_carrier);
    assert_eq!(trace.first_backend, pair.first_backend);
    println!(
        "repeated-openings-honest-two-copy-verifier-ms:{}",
        started.elapsed().as_millis()
    );
    let original = protocol::first_query_probe(&fixture, &pair, 0);
    assert_eq!(original, pair.first_carrier[0]);
    assert_ne!(original, protocol::first_query_probe(&fixture, &pair, 1));
    let mut attacks = 0;
    let mut reject = |name: &str, changed: &Pair, byte, mode, expected| {
        let failure = protocol::verify(&fixture, changed, byte, mode)
            .err()
            .expect(name);
        assert_eq!(failure, expected, "wrong rejection stage for {name}");
        attacks += 1;
        println!("repeated-openings-rejected:{name};failure={failure:?}");
    };
    // Valid new frontend nonces rule out early work-gate rejection. Native
    // partials must reject the changed claim before drawing Carrier lambda.
    let mut changed_frontend = pair.clone();
    let mut changed_prefix = fixture.prefix();
    let (_, new_nonces) = channel::frontend(&mut changed_prefix, &fixture, 1, 1, None).unwrap();
    changed_frontend.openings[0].frontend_nonces = new_nonces;
    reject(
        "frontend-byte",
        &changed_frontend,
        1,
        Mode::Normal,
        native(1, 493, 0, 0, false),
    );
    // Honest Claim52 passes, all7 lambda components are drawn from the reset
    // prefix, and native Carrier rejects at its terminal before backend work.
    reject(
        "PCS-only-copy2-prefix-restart-with-honest-claim",
        &pair,
        0,
        Mode::RestartPcsSecond,
        native(2, 516, 0, 7, false),
    );
    reject(
        "whole-copy2-prefix-reset",
        &pair,
        0,
        Mode::RestartSecond,
        native(2, 493, 0, 0, false),
    );
    reject(
        "missing-Z1",
        &pair,
        0,
        Mode::OmitFirstResponse,
        native(2, 493, 0, 0, false),
    );
    reject(
        "changed-Z1",
        &pair,
        0,
        Mode::AlterFirstResponse,
        native(2, 493, 0, 0, false),
    );
    let mut swapped_profile_failure = native(1, 516, 0, 7, false);
    if let Failure::Native(progress) = &mut swapped_profile_failure {
        progress.backend_invocations = 1;
    }
    reject(
        "swapped-gate-profiles",
        &pair,
        0,
        Mode::SwapProfiles,
        swapped_profile_failure,
    );
    let mut changed = pair.clone();
    protocol::changed_nonce(
        &mut changed.openings[0],
        protocol::known_bad_protected_gate(&fixture, &pair),
    );
    reject(
        "copy1-failing-required-gate",
        &changed,
        0,
        Mode::Normal,
        native(1, 516, 0, 7, true),
    );
    let mut changed = pair.clone();
    protocol::changed_nonce(&mut changed.openings[1], 1);
    reject(
        "copy2-nonzero-nonce",
        &changed,
        0,
        Mode::Normal,
        native(2, 516, 0, 7, false),
    );
    let mut changed = pair.clone();
    changed.openings[0].copy = 2;
    reject(
        "mismatched-copy-ID-test-framing",
        &changed,
        0,
        Mode::Normal,
        Failure::Framing { copy: Some(1) },
    );
    let mut changed = pair.clone();
    // Preserve honest labels/frontend nonces: native receives the wrong proof,
    // rather than our test-owned framing rejecting a swapped record label.
    let (first, second) = changed.openings.split_at_mut(1);
    std::mem::swap(&mut first[0].proof, &mut second[0].proof);
    std::mem::swap(&mut first[0].response, &mut second[0].response);
    reject(
        "swapped-proofs-and-responses",
        &changed,
        0,
        Mode::Normal,
        native(1, 493, 0, 0, false),
    );
    let mut changed = pair.clone();
    changed.openings[1].proof = pair.openings[0].proof.clone();
    changed.openings[1].response = pair.openings[0].response.clone();
    reject(
        "reused-copy1-proof-and-response",
        &changed,
        0,
        Mode::Normal,
        native(2, 493, 0, 0, false),
    );
    let mut changed = pair.clone();
    changed.openings.pop();
    reject(
        "unconsumed-second-copy-opening-test-framing",
        &changed,
        0,
        Mode::Normal,
        Failure::Framing { copy: None },
    );
    let mut changed = pair.clone();
    changed.openings.push(pair.openings[0].clone());
    reject(
        "duplicate-opening-test-framing",
        &changed,
        0,
        Mode::Normal,
        Failure::Framing { copy: None },
    );
    let mut changed = pair.clone();
    changed.header[8] ^= 1;
    reject(
        "wrong-full-manifest-Header-test-framing",
        &changed,
        0,
        Mode::Normal,
        Failure::Framing { copy: None },
    );
    let mut changed = pair.clone();
    changed.root[0] ^= 1;
    reject(
        "wrong-retained-commitment-test-framing",
        &changed,
        0,
        Mode::Normal,
        Failure::Framing { copy: None },
    );
    let mut changed = pair.clone();
    let mut bytes = changed.openings[1].proof.as_bytes().to_vec();
    bytes.pop();
    changed.openings[1].proof = SelectedOpeningProof::from_bytes(&bytes).unwrap();
    reject(
        "missing-terminal-response-byte",
        &changed,
        0,
        Mode::Normal,
        native(2, 1117, 601, 7, false),
    );
    let mut changed = pair.clone();
    let mut bytes = changed.openings[1].proof.as_bytes().to_vec();
    bytes.push(0);
    changed.openings[1].proof = SelectedOpeningProof::from_bytes(&bytes).unwrap();
    reject(
        "trailing-byte-after-native-EOF",
        &changed,
        0,
        Mode::Normal,
        native(2, 1117, 601, 7, false),
    );
    // Half-proof truncation is incomplete native input, not terminal-only
    // coverage. Require actual backend progress in copy2 before the error.
    let mut changed = pair.clone();
    let bytes = changed.openings[1].proof.as_bytes();
    changed.openings[1].proof =
        SelectedOpeningProof::from_bytes(&bytes[..bytes.len() / 2]).unwrap();
    let failure = protocol::verify(&fixture, &changed, 0, Mode::Normal)
        .err()
        .unwrap();
    let Failure::Native(progress) = &failure else {
        panic!("wrong truncation stage: {failure:?}")
    };
    assert_eq!(progress.copy, 2);
    assert!((1..601).contains(&progress.backend_queries));
    assert_eq!(progress.role, 516 + progress.backend_queries as u32);
    assert_eq!(progress.first_carrier_values, 7);
    assert!(!progress.gate_rejected);
    attacks += 1;
    println!("repeated-openings-rejected:incomplete-native-proof;failure={failure:?}");
    assert_eq!(attacks, 18);
    let backend_roles = pair.first_backend.len() * 601;
    let physical_roles = pair.openings.len() * (493 + 23 + 601);
    println!("repeated-openings-summary:actual-openings={};actual-honest-verifications={};backend-roles={backend_roles};physical-roles={physical_roles};rejected-attacks={attacks};same-source-hints-setup-root=true;continuous-prefix=true;fake-application=true;VM-admission=false", pair.openings.len(), trace.first_backend.len());
}

#[test]
fn frontend_work_replay_and_actual_carrier_preflight() {
    use akita_config::proof_optimized::fp128::OneHot;
    use akita_verifier::AkitaVerifier;
    let fixture = Fixture::new();
    for copy in [1, 2] {
        // Standalone frontend/Carrier preflight, not repeated PCS evidence.
        let mut prefix = fixture.prefix();
        let (claim, nonces) = channel::frontend(&mut prefix, &fixture, copy, 0, None).unwrap();
        assert_eq!(nonces.len(), 493);
        if copy == 2 {
            assert!(nonces.iter().all(|n| *n == 0));
        }
        let mut producer = channel::Channel::new(&mut prefix, &fixture, copy);
        let (proof, terminal) = fixture.source.prove_carrier(&claim, &mut producer).unwrap();
        let mut prefix = fixture.prefix();
        let (claim, replayed) =
            channel::frontend(&mut prefix, &fixture, copy, 0, Some(&nonces)).unwrap();
        assert_eq!(nonces, replayed);
        let mut receiver = channel::Channel::new(&mut prefix, &fixture, copy);
        let verified =
            AkitaVerifier::<OneHot>::verify_selected_carrier(&claim, &proof, &mut receiver)
                .unwrap();
        assert_eq!(terminal.point(), verified.point());
        assert_eq!(terminal.value(), verified.value());
        drop(receiver);
        // Negative-only first-backend fixture: the Carrier is real, but D is
        // synthetic and the proof deliberately ends immediately after nonce0.
        // This cheaply checks byte placement and actual native gate/admission
        // failures; only the other test proves complete selected openings.
        let d = [0u8; 128 * 16];
        prefix.absorb_message(516, &d).unwrap();
        let shape = jolt_transcript::full_prefix::QueryShape::new(
            u64::from(copy),
            36864,
            jolt_transcript::grind_bits::work_v1::WorkPolicyV1::new(if copy == 1 { 2 } else { 0 })
                .unwrap(),
        )
        .unwrap();
        let cap = if copy == 1 { 262144 } else { 1 };
        let nonce = prefix.search(516, shape, cap).unwrap().nonce();
        let mut bytes = proof.as_bytes().to_vec();
        bytes.extend_from_slice(&d);
        bytes.extend_from_slice(&nonce.to_le_bytes());
        let mut opening = protocol::Opening {
            copy,
            frontend_nonces: nonces.clone(),
            proof: SelectedOpeningProof::from_bytes(&bytes).unwrap(),
            response: vec![0; 131072],
            first_backend_nonce: nonce,
        };
        let changed_nonce = if copy == 1 {
            protocol::known_bad_gate_for_opening(&fixture, &opening)
        } else {
            1
        };
        protocol::changed_nonce(&mut opening, changed_nonce);
        assert_eq!(
            &opening.proof.as_bytes()[..protocol::BACKEND_NONCE0],
            &bytes[..protocol::BACKEND_NONCE0]
        );
        let mut native_prefix = fixture.prefix();
        let (claim, _) =
            channel::frontend(&mut native_prefix, &fixture, copy, 0, Some(&nonces)).unwrap();
        let mut native_channel = channel::Channel::new(&mut native_prefix, &fixture, copy);
        assert!(AkitaVerifier::<OneHot>::verify_selected_opening(
            &fixture.material,
            &claim,
            &opening.proof,
            &mut native_channel,
            &opening.response,
        )
        .is_err());
        assert_eq!(
            Failure::Native(native_channel.progress()),
            native(copy, 516, 0, 7, copy == 1)
        );
        println!("repeated-openings-preflight-negative:copy{copy};actual-native-first-backend-admission;nonce-offset:{};synthetic-D=true;full-openings=0;progress={:?}", protocol::BACKEND_NONCE0, native_channel.progress());
        let mut incomplete = nonces.clone();
        incomplete.pop();
        let mut prefix = fixture.prefix();
        assert!(channel::frontend(&mut prefix, &fixture, copy, 0, Some(&incomplete)).is_err());
    }
    println!("repeated-openings-preflight:frontend493-and-native-Carrier23-per-copy;full-native-openings=0;not-continuity-evidence");
}
