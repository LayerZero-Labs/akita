#![cfg(feature = "labinius-challenges")]
#![allow(missing_docs)]

use akita_challenges::{
    BinaryChallenge, BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing,
    SparseChallenge, SparseChallengeStream,
};
use num_bigint::BigUint;
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake256;

const CARDINALITY: &str = "107268495235892251993000716928106195079952";
const Q: u32 = 268_433_353;
const THRESHOLD: u32 = 16 * Q;

fn sampler() -> BinaryChallengeSampler {
    BinaryChallengeSampler::new(
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap(),
    )
}

fn cardinality() -> BigUint {
    CARDINALITY.parse().unwrap()
}

fn xof(input: &[u8], len: usize) -> Vec<u8> {
    let mut hash = Shake256::default();
    hash.update(input);
    let mut bytes = vec![0; len];
    hash.finalize_xof().read(&mut bytes);
    bytes
}

fn digest(bytes: &[u8]) -> String {
    xof(bytes, 32).iter().map(|b| format!("{b:02x}")).collect()
}

fn put_rank(message: &mut [u8], slot: usize, rank: &BigUint) {
    let raw = rank.to_bytes_le();
    let out = &mut message[slot * 18..(slot + 1) * 18];
    out.fill(0);
    out[..raw.len()].copy_from_slice(&raw);
}

fn binary_bytes(challenges: &[BinaryChallenge]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for challenge in challenges {
        bytes.extend_from_slice(&(challenge.weight() as u16).to_le_bytes());
        for term in challenge.terms() {
            bytes.extend_from_slice(&term.position.to_le_bytes());
            bytes.push(term.coefficient as u8);
        }
    }
    bytes
}

fn ordinary_bytes(challenges: &[SparseChallenge]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for challenge in challenges {
        bytes.extend_from_slice(&(challenge.positions.len() as u16).to_le_bytes());
        for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
            bytes.extend_from_slice(&position.to_le_bytes());
            bytes.push(coefficient as u8);
        }
    }
    bytes
}

#[test]
fn selected_codec_constants_match_the_frozen_vendored_bundle() {
    let profile: serde_json::Value = serde_json::from_str(include_str!(
        "../../../specs/magnetar-selected/profile-pcs.json"
    ))
    .unwrap();
    let binary = &profile["root"]["challenge_codec"];
    assert_eq!(binary["support_size"], CARDINALITY);
    assert_eq!(binary["slot_bytes"], 18);
    assert_eq!(binary["rank_bits"], 137);
    assert_eq!(binary["mask_upper_bits"], 7);
    assert_eq!(binary["pool_slots"], 2048);
    assert_eq!(BinaryChallengeSampler::direct_tape_len(256).unwrap(), 36864);
    assert_eq!(binary["raw_pool_bytes"], 36864);
    let projection = &profile["root"]["projection_codec"];
    assert_eq!(projection["coordinates"], 27216);
    assert_eq!(projection["pool_slots"], 109888);
    assert_eq!(projection["threshold"], THRESHOLD);
    assert_eq!(
        projection["raw_pool_bytes"],
        BinaryChallengeSampler::PROJECTION_TAPE_BYTES
    );
    assert_eq!(profile["first_joint_fold"]["total_coordinates"], 319);
    assert_eq!(profile["first_joint_fold"]["compound_raw_bytes"], 5144);
    assert_eq!(sampler().profile().cardinality(), &cardinality());
}

#[test]
fn full_binary_pool_matches_independent_python_vector() {
    let raw = xof(b"magnetar/T46/direct-vector/v1", 36864);
    let challenges = sampler().decode_direct_tape(&raw, 256).unwrap().unwrap();
    assert_eq!(challenges.len(), 256);
    assert_eq!(
        digest(&binary_bytes(&challenges)),
        "1f6ba943902f811b1a92d2bfc6ead6d6e03f21cdc829358215623ddc5070702f"
    );
    for challenge in challenges {
        challenge.validate(sampler().profile()).unwrap();
    }
}

#[test]
fn binary_shell_boundaries_and_rank_above_u128_are_exact() {
    let ranks = [
        BigUint::from(0u8),
        1u8.into(),
        162u16.into(),
        163u16.into(),
        BigUint::from(1u8) << 128,
        cardinality() - BigUint::from(1u8),
    ];
    let mut raw = vec![255; BinaryChallengeSampler::direct_tape_len(ranks.len()).unwrap()];
    for (i, rank) in ranks.iter().enumerate() {
        put_rank(&mut raw, i, rank);
    }
    let actual = sampler()
        .decode_direct_tape(&raw, ranks.len())
        .unwrap()
        .unwrap();
    assert!(actual[0].terms().is_empty());
    for (i, expected) in [
        (1, vec![(0, -1)]),
        (2, vec![(161, -1)]),
        (3, vec![(0, 1), (1, -1)]),
    ] {
        assert_eq!(
            actual[i]
                .terms()
                .iter()
                .map(|t| (t.position, t.coefficient))
                .collect::<Vec<_>>(),
            expected
        );
    }
    assert_eq!(actual[4].weight(), 41);
    assert_eq!(
        actual[5]
            .terms()
            .iter()
            .map(|t| t.position)
            .collect::<Vec<_>>(),
        (116..162).collect::<Vec<_>>()
    );
    // Independent inverse: summing binomial coefficients of the output set
    // recovers the complete input rank, including its bit above u128.
    let choose = |n: usize, k: usize| {
        if k > n {
            return BigUint::from(0u8);
        }
        let mut value = BigUint::from(1u8);
        for j in 0..k {
            value *= n - j;
            value /= j + 1;
        }
        value
    };
    for (challenge, rank) in actual.iter().zip(ranks) {
        let preceding: BigUint = (0..challenge.weight()).map(|w| choose(162, w)).sum();
        let local: BigUint = challenge
            .terms()
            .iter()
            .enumerate()
            .map(|(i, t)| choose(usize::from(t.position), i + 1))
            .sum();
        assert_eq!(preceding + local, rank);
    }
}

#[test]
fn binary_retains_rejections_alignment_tail_and_other_accepted_coordinates() {
    let mut raw = vec![255; BinaryChallengeSampler::direct_tape_len(4).unwrap()];
    for (slot, rank) in [(1, 0u16), (4, 1), (7, 163), (9, 162)] {
        put_rank(&mut raw, slot, &BigUint::from(rank));
    }
    let expected = sampler().decode_direct_tape(&raw, 4).unwrap().unwrap();
    let mut nuisance = raw.clone();
    put_rank(&mut nuisance, 0, &cardinality()); // still rejected, exactly at M
    for slot in [1, 4, 7, 9] {
        nuisance[slot * 18 + 17] |= 0xfe;
    }
    nuisance[10 * 18..].fill(0); // includes additional accepted slots after W
    assert_eq!(
        sampler().decode_direct_tape(&nuisance, 4).unwrap().unwrap(),
        expected
    );
    put_rank(&mut nuisance, 7, &BigUint::from(2u8));
    let changed = sampler().decode_direct_tape(&nuisance, 4).unwrap().unwrap();
    for i in [0, 1, 3] {
        assert_eq!(changed[i], expected[i]);
    }
    assert_ne!(changed[2], expected[2]);
    assert_eq!(raw[0], 255); // input is never overwritten by decoding
}

#[test]
fn binary_exhaustion_and_malformed_inputs_fail_closed() {
    let len = BinaryChallengeSampler::direct_tape_len(256).unwrap();
    assert!(sampler()
        .decode_direct_tape(&vec![255; len], 256)
        .unwrap()
        .is_none());
    let mut almost = vec![255; len];
    for i in 0..255 {
        put_rank(&mut almost, i, &BigUint::from(0u8));
    }
    assert!(sampler()
        .decode_direct_tape(&almost, 256)
        .unwrap()
        .is_none());
    for wrong in [0, 32, len - 1, len + 1] {
        assert!(sampler().decode_direct_tape(&vec![0; wrong], 256).is_err());
    }
    assert!(BinaryChallengeSampler::direct_tape_len(0).is_err());
    assert!(BinaryChallengeSampler::direct_tape_len(usize::MAX).is_err());
    assert!(BinaryChallengeSampler::direct_tape_len(1 << 20).is_err());
    let wrong_profile = BinaryChallengeSampler::new(
        BinaryChallengeProfile::fixed_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap(),
    );
    assert!(wrong_profile
        .decode_direct_tape(&vec![0; len], 256)
        .is_err());
    let wrong_cap = BinaryChallengeSampler::new(
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 45).unwrap(),
    );
    assert!(wrong_cap.decode_direct_tape(&vec![0; len], 256).is_err());
}

#[test]
fn projection_global_seven_row_pool_matches_independent_python_vector() {
    let raw = xof(
        b"magnetar/T46/projection-vector/v1",
        BinaryChallengeSampler::PROJECTION_TAPE_BYTES,
    );
    let actual = BinaryChallengeSampler::decode_projection_tape(&raw)
        .unwrap()
        .unwrap();
    assert_eq!(actual.len(), 7 * 3888);
    let bytes = actual
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(
        digest(&bytes),
        "944e1a16870ada15329bfb03648432957b33838c12f2d198f1afe7be44e7d405"
    );
}

#[test]
fn projection_uses_one_cursor_across_rows_and_retains_conditional_preimages() {
    let len = BinaryChallengeSampler::PROJECTION_TAPE_BYTES;
    let mut raw = vec![255; len];
    let mut coordinate = 0u32;
    let mut accepted_slots = Vec::new();
    for (i, slot) in raw.chunks_exact_mut(4).enumerate() {
        if i % 17 == 0 {
            continue;
        }
        slot.copy_from_slice(&(coordinate + (coordinate % 16) * Q).to_le_bytes());
        accepted_slots.push(i);
        coordinate += 1;
        if coordinate == 27216 {
            break;
        }
    }
    let expected = (0..27216).collect::<Vec<u32>>();
    assert_eq!(
        BinaryChallengeSampler::decode_projection_tape(&raw)
            .unwrap()
            .unwrap(),
        expected
    );
    // An inverse conditional kernel uses PRIVATE helper coins to choose one
    // of 16 preimages. Those choices do not add Fiat-Shamir entropy or debit.
    for lift in 0..16 {
        let mut changed = raw.clone();
        let slot = accepted_slots[3888]; // first coordinate in row two
        changed[slot * 4..slot * 4 + 4].copy_from_slice(&(3888 + lift * Q).to_le_bytes());
        changed[..4].copy_from_slice(&THRESHOLD.to_le_bytes()); // stays rejected
        let tail = (accepted_slots.last().unwrap() + 1) * 4;
        changed[tail..].fill(0);
        assert_eq!(
            BinaryChallengeSampler::decode_projection_tape(&changed)
                .unwrap()
                .unwrap(),
            expected
        );
    }
    // A coordinate refresh retains the already fixed quotient u. Use u=1
    // across the row boundary so reduction alone cannot hide dropping it.
    let slot = accepted_slots[3889];
    let original = u32::from_le_bytes(raw[slot * 4..slot * 4 + 4].try_into().unwrap());
    let quotient = original / Q;
    assert_eq!(quotient, 1);
    let replacement = 42 + quotient * Q;
    assert_eq!(replacement / Q, quotient);
    raw[slot * 4..slot * 4 + 4].copy_from_slice(&replacement.to_le_bytes());
    let changed = BinaryChallengeSampler::decode_projection_tape(&raw)
        .unwrap()
        .unwrap();
    for (i, &value) in changed.iter().enumerate() {
        assert_eq!(value, if i == 3889 { 42 } else { i as u32 });
    }
}

#[test]
fn projection_threshold_exhaustion_and_wrong_width_are_rejected() {
    let len = BinaryChallengeSampler::PROJECTION_TAPE_BYTES;
    assert!(
        BinaryChallengeSampler::decode_projection_tape(&vec![255; len])
            .unwrap()
            .is_none()
    );
    let mut raw = vec![0; len];
    for (slot, value) in
        raw.chunks_exact_mut(4)
            .zip([THRESHOLD, u32::MAX, THRESHOLD - 1, Q, 15 * Q])
    {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    let actual = BinaryChallengeSampler::decode_projection_tape(&raw)
        .unwrap()
        .unwrap();
    assert_eq!(&actual[..4], &[Q - 1, 0, 0, 0]);
    raw.fill(255);
    raw[..27215 * 4].fill(0);
    assert!(BinaryChallengeSampler::decode_projection_tape(&raw)
        .unwrap()
        .is_none());
    for wrong in [3, 109888 * 3, len - 1, len + 4] {
        assert!(BinaryChallengeSampler::decode_projection_tape(&vec![0; wrong]).is_err());
    }
}

#[test]
fn ordinary_dyadic_codecs_match_independent_python_vectors_without_filtering() {
    for (d, count, width, hash) in [
        (
            64,
            63,
            128,
            "531652f3d0fbaecfdea6b6c8ce6193a2f1b4a7864ec72acda2ac44d8d60bfcc0",
        ),
        (
            128,
            319,
            129,
            "09e77d068ff042843b1eff269cb37c14bd6ff5280b71889be5e560924dc61385",
        ),
    ] {
        let stream = SparseChallengeStream::selected_ordinary(d, count).unwrap();
        assert_eq!(stream.candidate_bits(), width);
        assert_eq!(stream.set_bits(), width as u32);
        assert_eq!(stream.candidates(), count);
        let raw = (0..stream.message_len())
            .map(|i| (i * 73 + 19) as u8)
            .collect::<Vec<_>>();
        let decoded = stream.decode(&raw).unwrap().unwrap();
        assert_eq!(decoded.len(), count);
        assert_eq!(digest(&ordinary_bytes(&decoded)), hash);
        assert!(stream
            .decode(&vec![255; stream.message_len()])
            .unwrap()
            .is_some());
    }
}

#[test]
fn first_joint_fold_keeps_319_coordinates_and_last_word_nuisance() {
    let joint = SparseChallengeStream::selected_ordinary(128, 319).unwrap();
    let setup = SparseChallengeStream::selected_ordinary(128, 256).unwrap();
    let ordinary = SparseChallengeStream::selected_ordinary(128, 63).unwrap();
    assert_eq!(
        (
            joint.message_len(),
            setup.message_len(),
            ordinary.message_len()
        ),
        (5144, 4128, 1016)
    );
    let mut raw = (0..5144).map(|i| (i * 73 + 19) as u8).collect::<Vec<_>>();
    let expected = joint.decode(&raw).unwrap().unwrap();
    assert_eq!(
        setup.decode(&raw[..4128]).unwrap().unwrap(),
        expected[..256]
    );
    assert_eq!(
        ordinary.decode(&raw[4128..]).unwrap().unwrap(),
        expected[256..]
    );
    raw[5143] ^= 0x80; // 319*129 = 41151, leaving one unused bit
    assert_eq!(joint.decode(&raw).unwrap().unwrap(), expected);
    // Refresh the sign bit of coordinate 256, holding its 318 peers fixed.
    raw[4128] ^= 1;
    let changed = joint.decode(&raw).unwrap().unwrap();
    for i in 0..319 {
        if i == 256 {
            assert_ne!(changed[i], expected[i]);
        } else {
            assert_eq!(changed[i], expected[i]);
        }
    }
}

#[test]
fn selected_ordinary_rejects_unsupported_shapes_counts_and_lengths() {
    for d in [0, 32, 162, 2048, usize::MAX] {
        assert!(SparseChallengeStream::selected_ordinary(d, 1).is_err());
    }
    assert!(SparseChallengeStream::selected_ordinary(64, 0).is_err());
    assert!(SparseChallengeStream::selected_ordinary(128, usize::MAX).is_err());
    let stream = SparseChallengeStream::selected_ordinary(128, 319).unwrap();
    for wrong in [32, 319 * 16, 5143, 5145] {
        assert!(stream.decode(&vec![0; wrong]).is_err());
    }
}
