use super::*;
use crate::eor_sites::masked_tests::{MaskedMockChannel, MaskedMockReplay};
use crate::{ProverGrinding, VerifierGrinding};
use akita_params::test_fixtures::{projected_l2_relation_geometry, ProjectedL2Fixture};
use akita_params::{
    ChallengeFieldOrder, FoldPredecessor, FoldProofShape, GrindingPlan, ProjectedCells,
    ProjectedL2Params, ProjectedPiece,
};
use akita_transcript::{new_prover_channel, new_verifier_channel};
use jolt_field::{CanonicalBytes, Prime32Offset99};

type F = Prime32Offset99;

fn derive(fixture: &ProjectedL2Fixture, stored: ProjectedL2Params) -> ProjectedL2Shape {
    derive_between(fixture, stored, FoldPredecessor::Root, None)
}

fn derive_between(
    fixture: &ProjectedL2Fixture,
    stored: ProjectedL2Params,
    predecessor: FoldPredecessor,
    next: Option<&akita_params::CommittedGroupParams>,
) -> ProjectedL2Shape {
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(stored);
    let geometry = projected_l2_relation_geometry(&lp, &fixture.opening);
    FoldProofShape::derive(&lp, &fixture.opening, 1, geometry, predecessor, next)
        .unwrap()
        .projected_l2()
        .unwrap()
        .clone()
}

fn route_a_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    derive(&fixture, fixture.stored())
}

/// The direct route with the response split between two parts, each piece
/// capped at the acceptance cap.
fn split_response_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let half = fixture.response_len / 2;
    let mut stored = fixture.stored();
    stored.parts.push(ProjectedL2Fixture::PART);
    stored.pieces[0].end = half;
    stored.pieces.push(ProjectedPiece {
        start: half,
        part: 1,
        ..stored.pieces[0]
    });
    stored.pieces[3].end = fixture.response_len;
    derive(&fixture, stored)
}

/// The digit-norm route at two fold digits with the top plane split in two
/// pieces, each capped at the whole plane's cap.
fn split_top_plane_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(2).with_a_cap(CAP_Z2);
    let mut stored = fixture.stored();
    let half = fixture.response_len / 2;
    let plane = |plane, start, end, cap| ProjectedPiece {
        start,
        end,
        part: 0,
        cells: ProjectedCells::ResponsePlane { plane },
        cap,
    };
    stored.pieces[0] = plane(0, 0, fixture.response_len, LOW_PLANE_CAP);
    stored.pieces.push(plane(1, 0, half, TOP_PLANE_CAP));
    stored
        .pieces
        .push(plane(1, half, fixture.response_len, TOP_PLANE_CAP));
    let shape = derive(&fixture, stored);
    assert_eq!(shape.cap_z2(), CAP_Z2);
    shape
}

// At two fold digits of radix 8, computed independently: each plane has 512
// cells, `M = 8` and `H_low = 4`; a lower plane caps at `512·4²`, the top plane
// at `⌈((√2^30 + √512·4)/8)²⌉`, and `cap_Z2 = (⌈√8,192⌉ + 8·⌈√16,870,026⌉)²`.
const LOW_PLANE_CAP: u128 = 8_192;
const TOP_PLANE_CAP: u128 = 16_870_026;
const CAP_Z2: u128 = 32_955 * 32_955;

/// Where the square sums start in an encoded message.
fn square_sums_offset(shape: &ProjectedL2Shape) -> usize {
    shape
        .parts()
        .iter()
        .map(|part| part.packed_image_bytes())
        .sum()
}

fn message(shape: &ProjectedL2Shape) -> ProjectedL2Message {
    ProjectedL2Message {
        images: shape
            .parts()
            .iter()
            .map(|part| {
                ProjectionImage::new((0..part.outputs() as i64).map(|i| i % 3 - 1).collect())
            })
            .collect(),
        square_sums: shape.square_sets().iter().map(|set| set.cap()).collect(),
        linear_sums: Vec::new(),
    }
}

fn plan() -> GrindingPlan {
    GrindingPlan::new(
        Vec::new(),
        ChallengeFieldOrder::from_full_capacity(128).unwrap(),
    )
    .unwrap()
}

#[test]
fn message_round_trips_at_the_shape_length() {
    let shape = route_a_shape();
    let sent = message(&shape);
    assert_eq!(
        sent.encode(&shape, None).unwrap().len(),
        shape.message_bytes()
    );
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_message::<F, _>(&mut prover, 3, &shape, None, Some(&sent)).unwrap(),
        sent
    );
    prover.finish().unwrap();
    let proof = state.narg_string().to_vec();

    let mut state = new_verifier_channel(b"projected-l2", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_message::<F, _>(&mut verifier, 3, &shape, None, None).unwrap(),
        sent
    );
    verifier.finish().unwrap().check_eof(state).unwrap();
}

#[test]
fn a_square_sum_above_its_cap_is_rejected() {
    let shape = route_a_shape();
    let mut sent = message(&shape);
    let mut bytes = sent.encode(&shape, None).unwrap();
    let width = shape.square_sets().last().unwrap().square_sum_bytes();
    let len = bytes.len();
    bytes[len - width..].fill(u8::MAX);
    assert!(matches!(
        ProjectedL2Message::decode(&shape, &bytes, None),
        Err(AkitaError::InvalidProof)
    ));
    *sent.square_sums.last_mut().unwrap() += 1;
    assert!(matches!(
        sent.encode(&shape, None),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn a_masked_channel_is_refused_before_any_transcript_activity() {
    let shape = route_a_shape();
    let mut replay = MaskedMockReplay {
        channel: MaskedMockChannel { touched: false },
        grinding_touched: false,
    };
    assert!(matches!(
        projected_l2_message::<F, _>(&mut replay, 3, &shape, None, None),
        Err(AkitaError::InvalidInput(message)) if message.contains("clear channel")
    ));
    assert!(!replay.channel.touched);
    assert!(!replay.grinding_touched);
}

/// Accept `sent` with the square sum of set `set` at zero, then reject it at
/// `sum`, which fits the set's own cap: the encoder with
/// [`AkitaError::InvalidInput`], the decoder with [`AkitaError::InvalidProof`].
fn assert_only_the_response_norm_rejects(shape: &ProjectedL2Shape, set: usize, sum: u128) {
    let mut sent = message(shape);
    sent.square_sums[set] = 0;
    let mut bytes = sent.encode(shape, None).unwrap();
    assert_eq!(
        ProjectedL2Message::decode(shape, &bytes, None).unwrap(),
        sent
    );
    assert!(sum <= shape.square_sets()[set].cap());
    let offset = square_sums_offset(shape)
        + shape.square_sets()[..set]
            .iter()
            .map(|set| set.square_sum_bytes())
            .sum::<usize>();
    let width = shape.square_sets()[set].square_sum_bytes();
    bytes[offset..offset + width].copy_from_slice(&sum.to_le_bytes()[..width]);
    assert!(matches!(
        ProjectedL2Message::decode(shape, &bytes, None),
        Err(AkitaError::InvalidProof)
    ));
    sent.square_sums[set] = sum;
    assert!(matches!(
        sent.encode(shape, None),
        Err(AkitaError::InvalidInput(message)) if message.contains("response-norm check")
    ));
}

#[test]
fn response_square_sums_that_each_fit_but_exceed_cap_z2_together_are_rejected() {
    // The direct route's response pieces are the first and last square sets.
    assert_only_the_response_norm_rejects(&split_response_shape(), 0, 1);

    // Both halves of a split top plane at the plane's cap give
    // `⌈√33,740,052⌉ = 5,809` and `91 + 8·5,809 = 46,563 > √cap_Z2 = 32,955`.
    let shape = split_top_plane_shape();
    let top = shape
        .square_sets()
        .iter()
        .position(|set| set.cells() == ProjectedCells::ResponsePlane { plane: 1 })
        .unwrap();
    assert_only_the_response_norm_rejects(&shape, top, TOP_PLANE_CAP);
}

/// The digit-norm route at two fold digits with a shifted response
/// ([`ProjectedL2Fixture::stored_shifted_planes`]).
fn shifted_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::with_form(4, 2, ProjectedL2Fixture::stored_shifted_planes);
    derive(&fixture, fixture.lp.projected_l2.clone().unwrap())
}

/// A shifted message whose planes sit at their caps with zero mean, which
/// the shifted response-norm check admits at `T = 0`.
fn shifted_message(shape: &ProjectedL2Shape) -> ProjectedL2Message {
    let mut sent = message(shape);
    for (sum, set) in sent.square_sums.iter_mut().zip(shape.square_sets()) {
        if !matches!(set.cells(), ProjectedCells::ResponsePlane { .. }) {
            *sum = 0;
        }
    }
    sent.linear_sums = vec![0; 2];
    sent
}

/// The verifier's received shifts and, when they passed, its message.
type ShiftedExchange = (
    Result<ProjectedL2Shifts<F>, AkitaError>,
    Option<Result<ProjectedL2Message, AkitaError>>,
);

/// Exchange `shifts` and `sent` as the prover, then replay both as the
/// verifier from the proof bytes after `tamper`.
fn exchange_shifts(
    shape: &ProjectedL2Shape,
    shifts: ProjectedL2Shifts<F>,
    sent: &ProjectedL2Message,
    tamper: impl FnOnce(&mut Vec<u8>),
) -> ShiftedExchange {
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_shifts::<F, _>(&mut prover, 3, shape, Some(&shifts)).unwrap(),
        shifts
    );
    projected_l2_message::<F, _>(&mut prover, 3, shape, shifts.response, Some(sent)).unwrap();
    prover.finish().unwrap();
    let mut proof = state.narg_string().to_vec();
    tamper(&mut proof);

    let mut state = new_verifier_channel(b"projected-l2", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    let received = projected_l2_shifts::<F, _>(&mut verifier, 3, shape, None);
    let message = received
        .as_ref()
        .ok()
        .map(|shifts| projected_l2_message::<F, _>(&mut verifier, 3, shape, shifts.response, None));
    (received, message)
}

fn exchange_shifted(
    shape: &ProjectedL2Shape,
    shift: i128,
    sent: &ProjectedL2Message,
    tamper: impl FnOnce(&mut Vec<u8>),
) -> ShiftedExchange {
    let shifts = ProjectedL2Shifts {
        response: Some(shift),
        ..ProjectedL2Shifts::default()
    };
    exchange_shifts(shape, shifts, sent, tamper)
}

fn response_shift(shift: i128) -> ProjectedL2Shifts<F> {
    ProjectedL2Shifts {
        response: Some(shift),
        ..ProjectedL2Shifts::default()
    }
}

#[test]
fn a_shifted_level_exchanges_its_shift_then_its_linear_sums() {
    let shape = shifted_shape();
    let sent = shifted_message(&shape);
    let shift_bytes = shape.shift_message_bytes(F::NUM_BYTES);
    assert_eq!(shift_bytes, 2);
    let mut bytes = sent.encode(&shape, Some(0)).unwrap();
    assert_eq!(bytes.len(), shape.message_bytes());
    // The linear sums close the message at 2 and 3 bytes.
    assert_eq!(bytes.split_off(bytes.len() - 5), vec![0; 5]);

    let (shift, message) = exchange_shifted(&shape, -3, &shifted_message(&shape), |_| {});
    assert_eq!(shift.unwrap(), response_shift(-3));
    // At `T = −3` the planes at their caps leave `Δ = 3·512`, which the
    // shifted check still admits.
    assert_eq!(message.unwrap().unwrap(), sent);
}

#[test]
fn a_shift_above_t_max_is_rejected() {
    let shape = shifted_shape();
    let bound = shape.response_shift().unwrap().bound() as i128;
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        projected_l2_shifts::<F, _>(&mut prover, 3, &shape, Some(&response_shift(bound + 1))),
        Err(AkitaError::InvalidInput(_))
    ));

    // `T_max + 1` in the proof, whose first two bytes are the shift message.
    let (shift, message) = exchange_shifted(&shape, 0, &shifted_message(&shape), |proof| {
        let raised = (bound + 1).to_le_bytes();
        proof[..2].copy_from_slice(&raised[..2]);
    });
    assert!(matches!(shift, Err(AkitaError::InvalidProof)), "{shift:?}");
    assert!(message.is_none());

    // `−T_max` passes the shift check, but with every plane at its cap it
    // leaves `Δ = T_max·512`, which fails the shifted response-norm check.
    let (shift, message) = exchange_shifted(&shape, 0, &shifted_message(&shape), |proof| {
        proof[..2].copy_from_slice(&(-bound).to_le_bytes()[..2]);
    });
    assert_eq!(shift.unwrap(), response_shift(-bound));
    assert!(matches!(message, Some(Err(AkitaError::InvalidProof))));
}

#[test]
fn a_linear_sum_outside_its_square_sum_is_rejected() {
    let shape = shifted_shape();
    let mut sent = shifted_message(&shape);
    sent.linear_sums[0] = 1_201;
    assert!(matches!(
        sent.encode(&shape, Some(0)),
        Err(AkitaError::InvalidInput(_))
    ));
    let sent = shifted_message(&shape);
    // `L_0 = 1,201` in the proof, where `1,201² > 512·2,816`.
    let (shift, message) = exchange_shifted(&shape, 0, &sent, |proof| {
        let at = proof.len() - 5;
        proof[at..at + 2].copy_from_slice(&1_201i16.to_le_bytes());
    });
    assert_eq!(shift.unwrap(), response_shift(0));
    assert!(matches!(message, Some(Err(AkitaError::InvalidProof))));

    // Every sum at zero, then `L_0 = 1` in the proof: within the shape's
    // static bound, but `1 > 512·S_0 = 0`.
    let mut empty = shifted_message(&shape);
    empty.square_sums.iter_mut().for_each(|sum| *sum = 0);
    let (shift, message) = exchange_shifted(&shape, 0, &empty, |proof| {
        let at = proof.len() - 5;
        proof[at..at + 2].copy_from_slice(&1i16.to_le_bytes());
    });
    assert_eq!(shift.unwrap(), response_shift(0));
    assert!(matches!(message, Some(Err(AkitaError::InvalidProof))));
}

#[test]
fn an_unshifted_level_exchanges_no_shift() {
    let shape = route_a_shape();
    assert_eq!(shape.shift_message_bytes(F::NUM_BYTES), 0);
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_shifts::<F, _>(&mut prover, 3, &shape, None).unwrap(),
        ProjectedL2Shifts::default()
    );
    assert!(matches!(
        projected_l2_shifts::<F, _>(&mut prover, 3, &shape, Some(&response_shift(0))),
        Err(AkitaError::InvalidInput(_))
    ));
    prover.finish().unwrap();
    assert!(state.narg_string().is_empty());
}

/// [`shifted_shape`] with a flip bit.
fn flipped_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::with_form(4, 2, ProjectedL2Fixture::stored_shifted_planes);
    let mut stored = fixture.lp.projected_l2.clone().unwrap();
    stored.shifts.compression_flip = true;
    derive(&fixture, stored)
}

#[test]
fn a_flip_bit_follows_the_response_shift_as_one_byte() {
    let shape = flipped_shape();
    assert_eq!(shape.shift_message_bytes(F::NUM_BYTES), 3);
    let sent = shifted_message(&shape);
    for flip in [false, true] {
        let shifts = ProjectedL2Shifts {
            response: Some(-3),
            compression_flip: Some(flip),
            ..ProjectedL2Shifts::default()
        };
        let (received, message) = exchange_shifts(&shape, shifts, &sent, |proof| {
            assert_eq!(proof[2], u8::from(flip));
        });
        assert_eq!(received.unwrap(), shifts);
        assert_eq!(message.unwrap().unwrap(), sent);
    }
    let missing = response_shift(0);
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        projected_l2_shifts::<F, _>(&mut prover, 3, &shape, Some(&missing)),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn a_flip_byte_other_than_zero_or_one_is_rejected() {
    let shape = flipped_shape();
    let shifts = ProjectedL2Shifts {
        response: Some(0),
        compression_flip: Some(true),
        ..ProjectedL2Shifts::default()
    };
    let (received, message) = exchange_shifts(&shape, shifts, &shifted_message(&shape), |proof| {
        proof[2] = 2
    });
    assert!(
        matches!(received, Err(AkitaError::InvalidProof)),
        "{received:?}"
    );
    assert!(message.is_none());
}

/// [`shifted_shape`] before a successor that shifts its inner-image digits.
fn carrying_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::with_form(4, 2, ProjectedL2Fixture::stored_shifted_planes);
    let stored = fixture.lp.projected_l2.clone().unwrap();
    let mut successor = fixture.lp.clone();
    let mut successor_form = stored.clone();
    assert!(successor_form
        .shift_field_segment(
            ProjectedCells::InnerImage,
            fixture.lp.outer().digits,
            ProjectedL2Fixture::SEGMENT_MODULUS,
        )
        .unwrap());
    successor.projected_l2 = Some(successor_form);
    derive_between(&fixture, stored, FoldPredecessor::Root, Some(&successor))
}

#[test]
fn a_successor_inner_image_shift_follows_the_response_shift_as_one_field_element() {
    let shape = carrying_shape();
    assert_eq!(shape.shift_message_bytes(F::NUM_BYTES), 2 + F::NUM_BYTES);
    let sent = shifted_message(&shape);
    let shifts = ProjectedL2Shifts {
        response: Some(-3),
        successor_inner_image: Some(F::from_u128_checked(0x0102_0304).unwrap()),
        compression_flip: None,
    };
    let (received, message) = exchange_shifts(&shape, shifts, &sent, |proof| {
        assert_eq!(proof[2..6], [4, 3, 2, 1]);
    });
    assert_eq!(received.unwrap(), shifts);
    assert_eq!(message.unwrap().unwrap(), sent);

    // `2^32 − 1`, above the modulus `2^32 − 99`.
    let (received, message) = exchange_shifts(&shape, shifts, &sent, |proof| {
        proof[2..6].copy_from_slice(&[0xff; 4]);
    });
    assert!(
        matches!(received, Err(AkitaError::InvalidProof)),
        "{received:?}"
    );
    assert!(message.is_none());
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        projected_l2_shifts::<F, _>(&mut prover, 3, &shape, Some(&response_shift(0))),
        Err(AkitaError::InvalidInput(_))
    ));
}

/// The route-(a) level after a level of witness bound 4, its opening digits
/// shifted.
fn opening_shifted_shape() -> ProjectedL2Shape {
    let fixture = ProjectedL2Fixture::new(1);
    let mut stored = fixture.stored();
    assert!(stored
        .shift_field_segment(
            ProjectedCells::Opening,
            fixture.lp.open().digits,
            ProjectedL2Fixture::SEGMENT_MODULUS,
        )
        .unwrap());
    derive_between(
        &fixture,
        stored,
        FoldPredecessor::Level(akita_params::WitnessCoeffBound::Closed(4)),
        None,
    )
}

/// Exchange `shift` as the opening shift of `shape` as the prover, then
/// replay it as the verifier from the proof bytes after `tamper`.
fn exchange_opening_shift(
    shape: &ProjectedL2Shape,
    shift: Option<F>,
    tamper: impl FnOnce(&mut Vec<u8>),
) -> Result<Option<F>, AkitaError> {
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert_eq!(
        projected_l2_opening_shift::<F, _>(&mut prover, 3, shifts(shape), shift).unwrap(),
        shift
    );
    prover.finish().unwrap();
    let mut proof = state.narg_string().to_vec();
    tamper(&mut proof);
    let mut state = new_verifier_channel(b"projected-l2", &proof);
    let mut verifier = VerifierGrinding::new(&mut state, &plan);
    projected_l2_opening_shift::<F, _>(&mut verifier, 3, shifts(shape), None)
}

fn shifts(shape: &ProjectedL2Shape) -> bool {
    shape.opening_shift().is_some()
}

#[test]
fn a_level_that_shifts_its_opening_digits_exchanges_one_canonical_element() {
    let shape = opening_shifted_shape();
    let shift = F::from_u128_checked(0x0a0b_0c0d).unwrap();
    let received = exchange_opening_shift(&shape, Some(shift), |proof| {
        assert_eq!(*proof, [0x0d, 0x0c, 0x0b, 0x0a]);
    });
    assert_eq!(received.unwrap(), Some(shift));
    let received = exchange_opening_shift(&shape, Some(shift), |proof| {
        proof.copy_from_slice(&[0xff; 4]);
    });
    assert!(
        matches!(received, Err(AkitaError::InvalidProof)),
        "{received:?}"
    );

    let plain = route_a_shape();
    assert_eq!(
        exchange_opening_shift(&plain, None, |proof| assert!(proof.is_empty())).unwrap(),
        None
    );
    let plan = plan();
    let mut state = new_prover_channel(b"projected-l2");
    let mut prover = ProverGrinding::new(&mut state, &plan);
    assert!(matches!(
        projected_l2_opening_shift::<F, _>(&mut prover, 3, shifts(&plain), Some(shift)),
        Err(AkitaError::InvalidInput(_))
    ));
}
