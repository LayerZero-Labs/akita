use super::*;
use crate::{FoldChallengeDistribution, FoldChallengeDrawDomain, FoldChallengeFamily, FoldDraw};

/// Serves a fixed byte pattern, or a constant byte, as each squeezed message.
#[derive(Default)]
struct Draw {
    message_lens: Vec<usize>,
    fill: Option<u8>,
}

fn tape(len: usize) -> Vec<u8> {
    (0..len).map(|i| (73 * i + 19) as u8).collect()
}

impl FoldDraw for Draw {
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError> {
        self.message_lens.push(len);
        match self.fill {
            Some(byte) => decode(&vec![byte; len]),
            None => decode(&tape(len)),
        }
    }
}

fn root_family(ring_d: usize) -> Result<FoldChallengeFamily, AkitaError> {
    FoldChallengeFamily::new(
        FoldChallengeDrawDomain::EvaluationTrace,
        ring_d,
        FoldChallengeDistribution::BinaryRoot,
        None,
    )
}

#[test]
fn entropy_and_prime_unit_condition_are_exact() {
    let p = u128::MAX - 274;
    let order = |base: u128| {
        let mut power = 1;
        (1..=162)
            .find(|_| {
                power = power * (base % 243) % 243;
                power == 1
            })
            .unwrap()
    };
    assert_eq!(order(p), 6);
    assert_eq!(order(2), 162);
    let bits = usize::BITS - (6 * WEIGHT).leading_zeros();
    assert_eq!(bits, 9);
    let left = u32::try_from(order(p)).unwrap() * p.ilog2();
    let right = u32::try_from(BinaryScalarRing::Cyclotomic243.degree() / 2).unwrap() * bits;
    assert_eq!(left, 762);
    assert_eq!(right, 729);
    assert!(left >= right);
    let mut choose = num_bigint::BigUint::from(1u8);
    let mut support_count = choose.clone();
    for i in 1..=WEIGHT {
        choose = choose * (163 - i) / i;
        support_count += &choose;
    }
    assert_eq!(&support_count, profile().unwrap().cardinality());
    assert_eq!(
        profile().unwrap().cardinality().to_string(),
        "107268495235892251993000716928106195079952"
    );
    assert!((entropy_bits(162) - 136.3002783090589).abs() < 1e-11);
    assert!(validate(162, 136).is_ok());
    assert!(validate(162, 137).is_err());
}

#[test]
fn ordinary_group_root_selects_binary_family_and_direct_tape_columns() {
    let family = root_family(162).unwrap();
    assert_eq!(family.distribution(), FoldChallengeDistribution::BinaryRoot);
    // 18 * (4 * 8 + 1024) bytes for eight columns; the selected W = 256
    // root squeezes 36864.
    assert_eq!(family.message_len(8).unwrap(), 19_008);
    assert_eq!(family.message_len(256).unwrap(), 36_864);
    assert_eq!(family.set_bits(), 136);
    let mut draw = Draw::default();
    let challenges = draw.draw_fold_challenges(&family, 8, 1).unwrap().unwrap();
    assert_eq!(draw.message_lens, vec![19_008]);
    let reference = BinaryChallengeSampler::new(profile().unwrap())
        .decode_direct_tape(&tape(19_008), 8)
        .unwrap()
        .unwrap();
    for (actual, expected) in challenges.as_slice().iter().zip(reference) {
        assert_eq!(actual.positions.len(), expected.weight());
        for ((position, coefficient), term) in actual
            .positions
            .iter()
            .zip(&actual.coeffs)
            .zip(expected.terms())
        {
            assert_eq!(*position, u32::from(term.position));
            assert_eq!(*coefficient, term.coefficient);
        }
    }
    let again = Draw::default()
        .draw_fold_challenges(&family, 8, 1)
        .unwrap()
        .unwrap();
    assert_eq!(challenges, again);
    assert!(root_family(486).is_err());
    assert!(FoldChallengeFamily::new(
        FoldChallengeDrawDomain::EvaluationTrace,
        162,
        FoldChallengeDistribution::BinaryRoot,
        Some(crate::OperatorNormRejection::D64_SELECTIVE_L2),
    )
    .is_err());
    assert!(family.stream(8).is_err());
}

#[test]
fn root_draw_returns_none_on_an_exhausted_tape_and_rejects_bad_counts() {
    let family = root_family(162).unwrap();
    // Every 18-byte slot of 0xff is the rank 2^137 - 1, above the family
    // size, so no coordinate is accepted. A prover moves to its next nonce.
    let mut exhausted = Draw {
        fill: Some(0xff),
        ..Draw::default()
    };
    assert!(exhausted
        .draw_fold_challenges(&family, 256, 1)
        .unwrap()
        .is_none());
    assert_eq!(exhausted.message_lens, vec![36_864]);
    // Counts without a direct tape fail before anything is squeezed.
    let mut draw = Draw::default();
    assert!(family.message_len(0).is_err());
    assert!(family.message_len(1 << 20).is_err());
    assert!(draw.draw_fold_challenges(&family, 1 << 20, 1).is_err());
    assert!(draw.message_lens.is_empty());
    // The decoder rejects a tape of the wrong length.
    assert!(decode(&tape(36_863), 256).is_err());
    assert!(decode(&tape(36_864), 256).unwrap().is_some());
}

#[test]
fn distinct_supports_have_distinct_binary_images_including_zero() {
    let profile = profile().unwrap();
    let mut seen = std::collections::HashSet::new();
    let mut sign_input = Vec::new();
    let mut signs = Vec::new();
    // Degree < 162 representatives are already reduced modulo Phi243, so
    // their support bitsets are exactly their images in B. Enumerate all
    // supports in twelve coordinates, including zero, and every basis vector.
    let supports = (0..4096u16)
        .map(|mask| {
            (0..12)
                .filter(|i| mask & (1 << i) != 0)
                .collect::<Vec<u16>>()
        })
        .chain((12..162).map(|i| vec![i]));
    for support in supports {
        let challenge =
            crate::BinaryChallenge::from_support(&profile, &support, &mut sign_input, &mut signs);
        let image = challenge.canonical_support_encoding(&profile).unwrap();
        assert!(seen.insert(image.clone()));
        assert_eq!(image.iter().all(|byte| *byte == 0), support.is_empty());
        let replay =
            crate::BinaryChallenge::from_support(&profile, &support, &mut sign_input, &mut signs);
        assert_eq!(challenge, replay);
    }
    assert_eq!(seen.len(), 4096 + 150);
}

#[test]
fn binary_family_replays_on_the_callers_live_session() {
    use crate::{ProverFoldDraw, VerifierFoldDraw};
    use akita_transcript::{new_prover_channel, new_verifier_channel};
    let family = root_family(162).unwrap();
    let mut prover = new_prover_channel(b"root-family/session");
    let expected = ProverFoldDraw::new(&mut prover, 0, 3)
        .draw_fold_challenges(&family, 8, 1)
        .unwrap();
    let proof = prover.narg_string().to_vec();
    assert!(proof.is_empty(), "challenge tapes are squeezed, never sent");
    let mut verifier = new_verifier_channel(b"root-family/session", &proof);
    let actual = VerifierFoldDraw::new(&mut verifier, 0, 3)
        .draw_fold_challenges(&family, 8, 1)
        .unwrap();
    assert!(expected.is_some());
    assert_eq!(expected, actual);
    verifier.check_eof().unwrap();
}

#[test]
fn binary_family_encoding_is_explicit_and_roundtrips() {
    let binary = FoldChallengeDistribution::BinaryRoot;
    let encoded = postcard::to_allocvec(&binary).unwrap();
    assert_eq!(
        postcard::from_bytes::<FoldChallengeDistribution>(&encoded).unwrap(),
        binary
    );
    let json = serde_json::to_string(&binary).unwrap();
    assert_eq!(json, r#"{"count_pm1":4294967295,"count_pm2":1}"#);
    assert_eq!(
        serde_json::from_str::<FoldChallengeDistribution>(&json).unwrap(),
        binary
    );
    let alias = FoldChallengeDistribution::SignedSparse(crate::SparseChallengeConfig {
        count_pm1: u32::MAX as usize,
        count_pm2: 1,
    });
    assert!(postcard::to_allocvec(&alias).is_err());
    assert_eq!(binary.ordering_descriptor_bytes(), IDENTITY);
}
