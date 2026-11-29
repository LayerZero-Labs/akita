//! Projection wire mutations and the two transcript fixation boundaries.
use super::*;
use akita_transcript::{ext_challenge, ProofChannel, ProtocolSiteId};
use akita_types::binary::{
    binary_projection_values, decode_binary_projection, BinaryProjectionRows, BinaryResidualBounds,
    BINARY_SOURCE_Q,
};

/// Byte range of the root D payload, which follows the field switch.
pub(super) fn d_payload(ranges: &[akita_transcript::ProofMessageRange]) -> std::ops::Range<usize> {
    let site = akita_types::FoldSite::OpeningPayload {
        level: 0,
        ring_dimension: 64,
    }
    .id()
    .unwrap()
    .to_bytes();
    let range = ranges
        .iter()
        .find(|range| range.context.site_id == site)
        .unwrap();
    range.start..range.start + range.len
}

/// Mutate every projection message of `proof` in place. `bounds` are the
/// root plan's projection bounds (A block width, columns and A owners of the
/// fixture), which fix the message width and the out-of-bounds value.
pub(super) fn mutate_values(
    proof: &[u8],
    successor_coefficients: usize,
    d_payload: std::ops::Range<usize>,
    bounds: &BinaryResidualBounds,
    rejects: impl Fn(&[u8]),
) {
    // The response nonce and scheduled outgoing payload follow the D payload.
    let nonce_start = d_payload.end;
    let nonce_len = proof[nonce_start..]
        .iter()
        .position(|byte| byte & 0x80 == 0)
        .unwrap()
        + 1;
    let outgoing = nonce_start + nonce_len;
    let start = outgoing + successor_coefficients * 16;
    let width = bounds.projection_bytes();
    let signed_bytes = |value: i128| {
        let mut bytes = value.unsigned_abs().to_le_bytes()[..width].to_vec();
        if value < 0 {
            bytes[width - 1] |= 0x80;
        }
        bytes
    };
    for row in 0..7 {
        let range = start + row * width..start + (row + 1) * width;
        let value = decode_binary_projection(&proof[range.clone()], bounds).unwrap();
        assert_ne!(
            value, 0,
            "sign-flip coverage needs a nonzero fixture output"
        );
        for (mutation, bytes) in [
            ("plus one", signed_bytes(value + 1)),
            ("plus q", signed_bytes(value + i128::from(BINARY_SOURCE_Q))),
            ("sign flip", signed_bytes(-value)),
            (
                "out of bounds",
                signed_bytes(
                    ((bounds.projection_bound() / u128::from(BINARY_SOURCE_Q) + 1)
                        * u128::from(BINARY_SOURCE_Q)) as i128,
                ),
            ),
            (
                "negative zero",
                signed_bytes(0)
                    .into_iter()
                    .enumerate()
                    .map(|(i, x)| if i == width - 1 { 0x80 } else { x })
                    .collect(),
            ),
        ] {
            if mutation == "plus q" || mutation == "sign flip" {
                assert!(
                    decode_binary_projection(&bytes, bounds).is_ok(),
                    "this mutation must pass wire validation and test authentication"
                );
            }
            let mut altered = proof.to_vec();
            altered[range.clone()].copy_from_slice(&bytes);
            eprintln!("projection row {row}: {mutation}");
            rejects(&altered);
        }
        let mut truncated = proof.to_vec();
        truncated.remove(range.start);
        rejects(&truncated);
        let mut extra = proof.to_vec();
        extra.insert(range.end, 0);
        rejects(&extra);
        rejects(&proof[..range.end - 1]);
    }
    // The outgoing commitment and accepted response nonce also precede mu.
    for offset in [nonce_start, outgoing, start - 1] {
        let mut altered = proof.to_vec();
        altered[offset] ^= 1;
        rejects(&altered);
    }
}

const MU_SITE: ProtocolSiteId = ProtocolSiteId {
    family: 0x4d55_5445,
    invocation: 0,
    level: 0,
    stage: 0,
    round: 0,
    group: 0,
    limb: 0,
    detail: 0,
};

#[test]
fn projection_challenges_bind_commitment_and_every_output() {
    let bounds = BinaryResidualBounds::new(1, 2, 3, 1, u128::MAX - 274).unwrap();
    let run = |commitment: u8, values: [i128; 7]| {
        let mut prover = new_prover_channel(b"binary-projection-fixation");
        // Stand in for the outgoing commitment atom; test the production sampler
        // and value exchanger, on both channel roles, at this exact boundary.
        prover.exchange(&mut [commitment; 16]).unwrap();
        let rows = BinaryProjectionRows::draw(&mut prover, &bounds).unwrap();
        binary_projection_values(&mut prover, &bounds, &values).unwrap();
        let mu: [F; 7] = std::array::from_fn(|_| ext_challenge(&mut prover, MU_SITE).unwrap());
        let proof = prover.narg_string();
        let mut verifier = new_verifier_channel(b"binary-projection-fixation", proof);
        let mut atom = [0; 16];
        verifier.exchange(&mut atom).unwrap();
        assert_eq!(atom, [commitment; 16]);
        assert_eq!(
            BinaryProjectionRows::draw(&mut verifier, &bounds).unwrap(),
            rows
        );
        assert_eq!(
            binary_projection_values(&mut verifier, &bounds, &[0; 7]).unwrap(),
            values
        );
        let replayed: [F; 7] =
            std::array::from_fn(|_| ext_challenge(&mut verifier, MU_SITE).unwrap());
        assert_eq!(mu, replayed);
        verifier.check_eof().unwrap();
        (rows, mu)
    };
    let baseline = run(0, [0; 7]);
    assert_ne!(baseline.0, run(1, [0; 7]).0);
    for index in 0..7 {
        let mut values = [0; 7];
        values[index] = i128::from(BINARY_SOURCE_Q);
        let changed = run(0, values);
        assert_eq!(baseline.0, changed.0, "outputs must not select J");
        assert_ne!(baseline.1, changed.1, "each y must bind every output batch");
        for (a, b) in baseline.1.iter().zip(changed.1) {
            assert_ne!(*a, b);
        }
    }
}

/// The thirteen-byte projection wire of the block rows (`G = 2..16` A blocks of
/// 65536 rows at C = 1024, one polynomial: `2^29..2^32` carriers), through the
/// production row sampler and value exchanger on both channel roles. A real
/// proof needs a column of more than 65536 ring rows (2^29 carriers, the
/// full-size evidence); this isolates the wire at that geometry: the honest
/// values round-trip in 91 bytes, and twelve-byte, fourteen-byte, sign-flipped
/// and out-of-bounds messages are rejected or change the replayed values.
#[test]
fn thirteen_byte_projection_wire_round_trips_and_rejects_mutations() {
    use akita_types::binary::binary_projection_max_bytes;
    let p = u128::MAX - 274;
    for blocks in [2usize, 16] {
        let bounds = BinaryResidualBounds::with_max_projection_bytes(
            65_536,
            1024,
            3,
            blocks,
            p,
            binary_projection_max_bytes(65_536 * blocks),
        )
        .unwrap();
        assert_eq!(bounds.projection_bytes(), 13);
        assert!(BinaryResidualBounds::new(65_536, 1024, 3, blocks, p).is_err());
        let q = i128::from(BINARY_SOURCE_Q);
        let max = (bounds.projection_bound() / q as u128) as i128 * q;
        let values = [max, -max, q, -q, 0, 7 * q, -(max - q)];
        let mut prover = new_prover_channel(b"binary-projection-thirteen");
        prover.exchange(&mut [5u8; 16]).unwrap();
        let rows = BinaryProjectionRows::draw(&mut prover, &bounds).unwrap();
        binary_projection_values(&mut prover, &bounds, &values).unwrap();
        let proof = prover.narg_string().to_vec();
        assert_eq!(proof.len(), 16 + 7 * 13);
        let replay = |bytes: &[u8]| {
            let mut verifier = new_verifier_channel(b"binary-projection-thirteen", bytes);
            let mut atom = [0u8; 16];
            verifier.exchange(&mut atom)?;
            assert_eq!(
                BinaryProjectionRows::draw(&mut verifier, &bounds)?,
                rows,
                "J is drawn before any y"
            );
            let received = binary_projection_values(&mut verifier, &bounds, &[0; 7])?;
            verifier.check_eof().map_err(|_| AkitaError::InvalidProof)?;
            Ok::<_, AkitaError>(received)
        };
        assert_eq!(replay(&proof).unwrap(), values);
        // Twelve-byte framing: every later message shifts and the stream
        // ends early.
        let mut short = proof.clone();
        short.remove(16 + 12);
        assert!(replay(&short).is_err());
        let mut long = proof.clone();
        long.insert(16 + 13, 0);
        assert!(replay(&long).is_err());
        // Out of bounds and negative zero in the first message.
        let mut out = proof.clone();
        let beyond = (bounds.projection_bound() / q as u128 + 1) * q as u128;
        out[16..29].copy_from_slice(&beyond.to_le_bytes()[..13]);
        assert!(replay(&out).is_err());
        let mut negative_zero = proof.clone();
        negative_zero[16..29].fill(0);
        negative_zero[28] = 0x80;
        assert!(replay(&negative_zero).is_err());
        // A sign flip passes the wire and changes the reading the
        // projection identity then checks.
        let mut flipped = proof.clone();
        flipped[28] ^= 0x80;
        let changed = replay(&flipped).unwrap();
        assert_eq!(changed[0], -values[0]);
    }
}

/// Observe the contexts emitted by each complete driver, including the shared
/// exchanger that sends/reads all seven projection values before it returns.
pub(super) fn assert_driver_order(role: &str) {
    use akita_transcript::{ProtocolMessageKind, TranscriptEvent, SITE_FAMILY_ROOT_STATEMENT};
    let events = akita_transcript::thread_events();
    let position = |site: ProtocolSiteId, kind: ProtocolMessageKind| {
        let positions = events
            .iter()
            .enumerate()
            .filter_map(|(i, event)| {
                let TranscriptEvent::Context(record) = event;
                (record.site_id == site.to_bytes() && record.kind == kind as u32).then_some(i)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            positions.len(),
            1,
            "{role}: expected exactly one {site:?} context"
        );
        positions[0]
    };
    let outgoing = position(
        akita_types::FoldSite::NextWitnessPayload { level: 0 }
            .id()
            .unwrap(),
        ProtocolMessageKind::ProofAtoms,
    );
    let rows = position(
        ProtocolSiteId {
            family: SITE_FAMILY_ROOT_STATEMENT,
            stage: 5,
            ..ProtocolSiteId::default()
        },
        ProtocolMessageKind::PublicValue,
    );
    let values = position(
        ProtocolSiteId {
            family: SITE_FAMILY_ROOT_STATEMENT,
            stage: 6,
            ..ProtocolSiteId::default()
        },
        ProtocolMessageKind::PublicValue,
    );
    // Mixed roots can split their coefficients across several Tau1 messages.
    let batches = events
        .iter()
        .position(|event| {
            let TranscriptEvent::Context(record) = event;
            record.site_id
                == akita_params::GrindingSite::Tau1Point { level: 0 }
                    .site_id(0)
                    .to_bytes()
                && record.kind == ProtocolMessageKind::Challenge as u32
        })
        .expect("driver must draw Tau1 batching coefficients");
    assert!(
        outgoing < rows && rows < values && values < batches,
        "{role}: projection fixation order must be outgoing payload, J, all y, Tau1"
    );
}

/// Only the scheduled Tau1 site is consumed at this isolated order-seven
/// boundary. Complete PCS admission remains gated until the typed prefix.
struct BatchReplay<S> {
    state: S,
    queries: usize,
    poisoned: bool,
}
impl<S: ProofChannel> akita_types::GrindingReplay for BatchReplay<S> {
    type State = S;
    fn state_mut(&mut self) -> &mut S {
        &mut self.state
    }
    fn poison(&mut self) {
        self.poisoned = true;
    }
    fn grind_query(&mut self, site: akita_params::GrindingSite) -> Result<(), AkitaError> {
        assert_eq!(site, akita_params::GrindingSite::Tau1Point { level: 0 });
        self.queries += 1;
        Ok(())
    }
}

#[test]
fn p64_dense_batches_replay_both_coordinates_after_the_outgoing_commitment() {
    use akita_params::binary_setup::BinaryFieldProfile;
    use akita_types::binary::{binary_root_p64_batch_challenges, BinaryRootWitnessPlan};
    use jolt_field::{Ext2, ExtField, Prime64Offset59};
    type Base = Prime64Offset59;
    type Extension = Ext2<Base>;
    let index = BinaryIndexMap::new(128, 8, 8, 2).unwrap();
    let profiles =
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, BinaryFieldProfile::P64)
            .unwrap();
    let descriptor = BinarySourceDescriptor::new(index, vec![[1; 32]], profiles).unwrap();
    let plan =
        BinaryRootWitnessPlan::for_profile(&descriptor, 3, 64, BinaryFieldProfile::P64, 0).unwrap();
    // Fixture: two word rows, rank-two B and rank-one word-only D.
    let count = plan.coefficient_batch_count().unwrap() + 2 + 2 + 1;
    let run = |commitment: u8| {
        let mut prover = BatchReplay {
            state: new_prover_channel(b"binary-p64-batch-fixation"),
            queries: 0,
            poisoned: false,
        };
        prover.state.exchange(&mut [commitment; 16]).unwrap();
        let batch =
            binary_root_p64_batch_challenges::<Base, Extension, _>(&mut prover, count).unwrap();
        assert_eq!(batch.len(), count);
        assert_eq!(prover.queries, 1);
        assert!(!prover.poisoned);
        let proof = prover.state.narg_string();
        // No J rows or y messages: the isolated boundary sends only the
        // order-five commitment stand-in and draws its independent weights.
        assert_eq!(proof.len(), 16);
        let mut verifier = BatchReplay {
            state: new_verifier_channel(b"binary-p64-batch-fixation", proof),
            queries: 0,
            poisoned: false,
        };
        let mut received = [0; 16];
        verifier.state.exchange(&mut received).unwrap();
        assert_eq!(received, [commitment; 16]);
        assert_eq!(
            binary_root_p64_batch_challenges::<Base, Extension, _>(&mut verifier, count).unwrap(),
            batch
        );
        verifier.state.check_eof().unwrap();
        assert_eq!(verifier.queries, 1);
        assert!(!verifier.poisoned);
        assert!(batch
            .iter()
            .all(|value| value.base_coefficient(1) != Base::zero()));
        batch
    };
    let baseline = run(0);
    let changed = run(1);
    assert!(baseline.iter().zip(changed).all(|(a, b)| *a != b));
}
