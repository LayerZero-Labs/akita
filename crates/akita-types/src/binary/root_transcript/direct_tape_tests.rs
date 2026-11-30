//! The root column challenges are the direct tape squeezed right after the
//! response nonce and its proof of work, decoded by `decode_direct_tape`.

use super::*;
use crate::{ProverGrinding, VerifierGrinding};
use akita_challenges::{
    BinaryChallengeProfile, BinaryChallengeSampler, BinaryScalarRing, PreviewFoldDraw,
    ProverFoldDraw, VerifierFoldDraw,
};
use akita_params::{binary_setup::BinaryFieldProfile, GrindingPlan, GrindingRun};
use akita_transcript::{new_prover_channel, new_verifier_channel, ProverChannel};

const SESSION: &[u8] = b"binary-root-direct-tape";
const COLUMNS: usize = 256;
const TAPE_BYTES: usize = 36_864;
const NONCE: u32 = 5;
const SITE: GrindingSite = GrindingSite::FoldResponse { level: 0 };

fn plan() -> GrindingPlan {
    GrindingPlan::new(
        vec![
            GrindingRun::fold_response(0),
            GrindingRun::fold_challenge_work(
                0,
                COLUMNS as u64,
                binary_root_family().unwrap().set_bits(),
            )
            .unwrap(),
            GrindingRun::fold_challenge_group(0, 0, COLUMNS as u64).unwrap(),
        ],
        BinaryFieldProfile::P128.challenge_order().unwrap(),
    )
    .unwrap()
}

/// Everything the transcript holds before the response nonce.
fn statement(state: &mut impl ProofChannel) {
    state.public(b"order-zero statement, field switch and D payload");
}

/// Commit the response nonce on a fresh prover transcript.
fn committed_prover(plan: &GrindingPlan, run: impl FnOnce(&mut ProverGrinding<'_>)) -> Vec<u8> {
    let mut state = new_prover_channel(SESSION);
    statement(&mut state);
    let mut grinding = ProverGrinding::new(&mut state, plan);
    let mut preview = grinding.preview_fold_response(SITE, NONCE).unwrap();
    let work = preview.take_work().unwrap();
    grinding.commit_fold_response(SITE, work).unwrap();
    run(&mut grinding);
    proof_bytes(state)
}

fn proof_bytes(state: ProverChannel) -> Vec<u8> {
    state.narg_string().to_vec()
}

fn squeeze(state: &mut impl ProofChannel, len: usize) -> Vec<u8> {
    state
        .challenge_message(len, |bytes| Ok(bytes.to_vec()))
        .unwrap()
}

/// Independent reference: the public direct-tape codec on raw tape bytes.
fn decoded(tape: &[u8]) -> Vec<(Vec<u32>, Vec<i8>)> {
    decoded_at(tape, COLUMNS)
}

fn decoded_at(tape: &[u8], columns: usize) -> Vec<(Vec<u32>, Vec<i8>)> {
    let profile =
        BinaryChallengeProfile::bounded_weight(BinaryScalarRing::Cyclotomic243, 46).unwrap();
    BinaryChallengeSampler::new(profile)
        .decode_direct_tape(tape, columns)
        .unwrap()
        .expect("the honest tape has enough accepted ranks")
        .iter()
        .map(|challenge| {
            challenge
                .terms()
                .iter()
                .map(|term| (u32::from(term.position), term.coefficient))
                .unzip()
        })
        .collect()
}

fn terms(challenges: &Challenges) -> Vec<(Vec<u32>, Vec<i8>)> {
    challenges
        .as_slice()
        .iter()
        .map(|challenge| (challenge.positions.to_vec(), challenge.coeffs.to_vec()))
        .collect()
}

#[test]
fn root_challenges_decode_the_direct_tape_at_the_fold_challenge_address() {
    assert_eq!(
        BinaryChallengeSampler::direct_tape_len(COLUMNS).unwrap(),
        TAPE_BYTES
    );
    assert_eq!(
        binary_root_family().unwrap().message_len(COLUMNS).unwrap(),
        TAPE_BYTES
    );
    let plan = plan();

    // Reference: squeeze the raw tape on an identical transcript right after
    // the nonce and its proof of work, then the next 32 bytes.
    let mut tape = Vec::new();
    let mut after_reference = Vec::new();
    let reference_proof = committed_prover(&plan, |grinding| {
        tape = squeeze(grinding.state_mut(), TAPE_BYTES);
        after_reference = squeeze(grinding.state_mut(), 32);
    });
    assert_eq!(tape.len(), TAPE_BYTES);
    let expected = decoded(&tape);
    assert_eq!(expected.len(), COLUMNS);

    // The prover's preview of the accepted nonce and its live draw.
    let mut state = new_prover_channel(SESSION);
    statement(&mut state);
    let mut grinding = ProverGrinding::new(&mut state, &plan);
    let mut preview = grinding.preview_fold_response(SITE, NONCE).unwrap();
    let work = preview.take_work().unwrap();
    let previewed = binary_root_challenges(&mut PreviewFoldDraw::new(&mut preview), COLUMNS, 1)
        .unwrap()
        .unwrap();
    grinding.commit_fold_response(SITE, work).unwrap();
    let drawn = binary_root_challenges(
        &mut ProverFoldDraw::new(grinding.state_mut(), 0, 0),
        COLUMNS,
        1,
    )
    .unwrap()
    .unwrap();
    let after_draw = squeeze(grinding.state_mut(), 32);
    assert_eq!(terms(&drawn), expected);
    assert_eq!(previewed, drawn);
    // The draw consumed exactly the tape and absorbed nothing.
    assert_eq!(after_draw, after_reference);
    let proof = proof_bytes(state);
    assert_eq!(proof, reference_proof, "the tape adds no proof bytes");

    // The verifier squeezes the same tape at the same address.
    let mut verifier = new_verifier_channel(SESSION, &proof);
    statement(&mut verifier);
    let mut replay = VerifierGrinding::new(&mut verifier, &plan);
    assert_eq!(replay.read_fold_response(SITE).unwrap(), NONCE);
    let replayed = binary_root_challenges(
        &mut VerifierFoldDraw::new(replay.state_mut(), 0, 0),
        COLUMNS,
        1,
    )
    .unwrap()
    .unwrap();
    assert_eq!(terms(&replayed), expected);
    replay.record_fold_challenges(0, 0, COLUMNS).unwrap();
    replay.finish().unwrap().check_eof(verifier).unwrap();
}

#[test]
fn another_response_nonce_draws_another_tape() {
    let plan = plan();
    let tape = |nonce| {
        let mut state = new_prover_channel(SESSION);
        statement(&mut state);
        let grinding = ProverGrinding::new(&mut state, &plan);
        let mut preview = grinding.preview_fold_response(SITE, nonce).unwrap();
        let mut bytes = Vec::new();
        let challenges = binary_root_challenges(
            &mut CaptureDraw {
                inner: PreviewFoldDraw::new(&mut preview),
                tape: &mut bytes,
            },
            COLUMNS,
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(terms(&challenges), decoded(&bytes));
        bytes
    };
    let first = tape(NONCE);
    let second = tape(NONCE + 1);
    assert_eq!(first.len(), TAPE_BYTES);
    assert_ne!(first, second);
    assert_ne!(decoded(&first), decoded(&second));
}

struct CaptureDraw<'a, D> {
    inner: D,
    tape: &'a mut Vec<u8>,
}

impl<D: FoldDraw> FoldDraw for CaptureDraw<'_, D> {
    fn draw_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
    ) -> Result<Option<T>, AkitaError> {
        let tape = &mut *self.tape;
        self.inner.draw_message(len, |bytes| {
            tape.extend_from_slice(bytes);
            decode(bytes)
        })
    }
}

/// A grouped root's tapes (`grouped_binary_root`): slot after slot at the
/// root fold address with nothing absorbed between them, together exactly the
/// bytes of one squeeze of their summed length, and each decoded on its own
/// by the public codec at its slot's column count.
#[test]
fn grouped_tapes_are_one_squeeze_run_split_per_slot() {
    let columns = [256usize, 512, 256];
    let family = binary_root_family().unwrap();
    let lens = columns
        .iter()
        .map(|&c| family.message_len(c).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(lens, vec![TAPE_BYTES, 55_296, TAPE_BYTES]);

    let mut joined = new_prover_channel(SESSION);
    statement(&mut joined);
    let one = squeeze(&mut joined, lens.iter().sum());
    let after_one = squeeze(&mut joined, 32);

    let mut state = new_prover_channel(SESSION);
    statement(&mut state);
    let mut tapes = Vec::new();
    for (group, &c) in columns.iter().enumerate() {
        let mut bytes = Vec::new();
        let challenges = binary_root_challenges(
            &mut CaptureDraw {
                inner: ProverFoldDraw::new(&mut state, 0, group as u32),
                tape: &mut bytes,
            },
            c,
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(bytes.len(), lens[group]);
        assert_eq!(terms(&challenges), decoded_at(&bytes, c));
        tapes.extend(bytes);
    }
    let after = squeeze(&mut state, 32);
    assert_eq!(tapes, one, "the tapes are one squeeze run, split per slot");
    assert_eq!(
        after, after_one,
        "nothing is absorbed between or after the tapes"
    );
    assert_eq!(proof_bytes(state), proof_bytes(joined));
}
