#![cfg(feature = "binary")]
#![allow(missing_docs)]

use akita_challenges::{
    BinaryChallenge, BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing,
};
use num_bigint::BigUint;
use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake256;

const CARDINALITY: &str = "107268495235892251993000716928106195079952";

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

/// Pinned full-pool vector. The decoder first reproduced an independently
/// (Python) derived hash for an earlier input label; this neutral-label hash
/// was then derived with the same decoder (`specs/binary-direct-tape-vNext.md`).
#[test]
fn full_binary_pool_matches_pinned_vector() {
    let raw = xof(b"binary-source/direct-vector/v1", 36864);
    let challenges = sampler().decode_direct_tape(&raw, 256).unwrap().unwrap();
    assert_eq!(challenges.len(), 256);
    assert_eq!(
        digest(&binary_bytes(&challenges)),
        "f8fba71f32914a81c85d52eb49de242c8613443ed2846672fabaf72af093af1d"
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
