use super::*;

/// A level over two blocks folded in two witness chunks, at `fold_digits`
/// fold digits and `open_digits` opening digits, with the stored form of
/// whole chunk segments at [`RESPONSE_CAP`]
/// ([`ProjectedL2Params::whole_segments`]) and A at its derived cap.
fn two_chunk_fixture(fold_digits: usize, open_digits: usize) -> Fixture {
    let whole = |lp: &CommittedGroupParams, opening: &OpeningClaimsLayout| {
        ProjectedL2Params::whole_segments(
            lp,
            opening,
            1,
            RESPONSE_CAP,
            Fixture::RESPONSE_LOG_BASIS,
            ChallengeFilter::Unfiltered,
            PART.honest_abort_bits,
        )
        .unwrap()
        .unwrap()
    };
    let mut fixture = Fixture::with_form(2, fold_digits, |fixture| {
        whole(&fixture.lp, &fixture.opening)
    });
    let group = fixture.lp.own_group();
    fixture.lp = fixture
        .lp
        .with_decomp(
            group.num_positions_per_block(),
            group.num_live_ring_elements_per_claim(),
            group.num_digits_inner(),
            group.num_digits_outer(),
            open_digits,
        )
        .unwrap();
    fixture.lp.witness_chunk = ChunkedWitnessCfg {
        num_chunks: 2,
        num_activated_levels: 1,
    };
    fixture.lp.projected_l2 = Some(whole(&fixture.lp, &fixture.opening));
    let cap = fixture.lp.projected_response_cap().unwrap().unwrap();
    fixture.with_a_cap(cap)
}

/// `⌈(√(2·2^30) + 2)²⌉`, of `2,147,669,015.80…`: the direct route's
/// `cap_Z2` over two chunks.
const TWO_CHUNK_DIRECT_CAP_Z2: u128 = 2_147_669_016;
/// `⌈(√(2·2^30) + 2·(√256·8 + 9))²⌉`, of `2,172,953,564.61…`: the
/// digit-norm route's `cap_Z2` over two chunks of 256 cells per plane, at two
/// fold digits of radix 8, where `B(M − 1)/(B − 1) = 8` and `Σ_k B^k = 9`.
const TWO_CHUNK_DIGIT_NORMS_CEIL: u128 = 2_172_953_565;
/// The digit-norm route's `cap_Z2` over those two chunks, its square
/// expanded with each cross term rounded up:
/// `2^31 + 65,536 + 324 + ⌈√2^49⌉ + ⌈√(81·2^35)⌉ + √(9²·2^20)
/// = 2^31 + 65,536 + 324 + 23,726,567 + 1,668,275 + 9,216`.
const TWO_CHUNK_DIGIT_NORMS_CAP_Z2: u128 = 2_172_953_566;

#[test]
fn a_two_chunk_level_caps_its_response_at_the_chunked_cap() {
    let direct = two_chunk_fixture(1, 2);
    let shape = direct.derive_level(&direct.lp).unwrap();
    let projected = shape.projected_l2().unwrap();
    assert_eq!(projected.cap_z2(), TWO_CHUNK_DIRECT_CAP_Z2);
    let chunks = projected
        .square_sets()
        .iter()
        .map(|set| set.chunk)
        .collect::<Vec<_>>();
    assert_eq!(chunks, [0, 0, 0, 1, 1, 1]);

    let planes = two_chunk_fixture(2, 1);
    let shape = planes.derive_level(&planes.lp).unwrap();
    let projected = shape.projected_l2().unwrap();
    assert!(
        (TWO_CHUNK_DIGIT_NORMS_CEIL..=TWO_CHUNK_DIGIT_NORMS_CEIL + 2).contains(&projected.cap_z2()),
        "{}",
        projected.cap_z2()
    );
    assert_eq!(projected.cap_z2(), TWO_CHUNK_DIGIT_NORMS_CAP_Z2);
    // Chunk 1's response starts off the plane stride `2·64`, and its top
    // plane caps at `⌈((√2^30 + √256·4)/8)²⌉ = 4104²`, from the whole `Z_acc`.
    let top = &projected.square_sets()[5];
    assert_eq!(
        (top.cells(), top.chunk),
        (ProjectedCells::ResponsePlane { plane: 1 }, 1)
    );
    assert_ne!(top.span().start % (2 * RING), 0);
    assert_eq!(top.cap(), 4104 * 4104);
}

/// `E_w` of a two-chunk level whose successor blocks hold 1,024 coefficients:
/// each chunk's `I_Z` cap `2^30` and its `ê` and `t̂` envelopes `128·16`,
/// plus `X² = 408²` for each of the `41,792 − 2·512` other live cells (each
/// chunk's 512 alignment cells and the 39,744-cell tail after the chunks),
/// where `X = 2·51·4`, two blocks at `‖c‖₁ = 51` over radix-8 digits, is the
/// root's response bound, below `⌊√Z_acc⌋`:
/// `2·2^30 + 4·2,048 + 166,464·40,768`. The tensor doubling applies later,
/// to the source a successor reads.
const TWO_CHUNK_WITNESS_ENERGY: u128 = 8_933_896_192;

#[test]
fn a_two_chunk_level_bounds_its_witness_energy_over_every_chunk() {
    let mut fixture = two_chunk_fixture(1, 2);
    fixture.lp.successor_block_len = Some(1024);
    assert_eq!(
        CheckedFoldLevel::new(&fixture.lp, &fixture.opening, 1, FoldPredecessor::Root)
            .unwrap()
            .projected_witness_energies()
            .map(|energies| energies.witness),
        Some(TWO_CHUNK_WITNESS_ENERGY)
    );
}

/// `E_h` of the level of [`TWO_CHUNK_WITNESS_ENERGY`]: the same caps, then
/// `4² = 16`, the balanced bound of the level's radix-8 witness digits, for
/// each of its 15,136 relation-quotient digits, one for each of its 24,576
/// compression digits and nothing for its 1,056 alignment cells, the 40,768
/// cells outside its square sets:
/// `2·2^30 + 4·2,048 + 16·15,136 + 24,576`.
const TWO_CHUNK_HONEST_WITNESS_ENERGY: u128 = 2_147_758_592;

#[test]
fn a_two_chunk_level_bounds_its_honest_witness_energy_at_its_digit_radix() {
    let mut fixture = two_chunk_fixture(1, 2);
    fixture.lp.successor_block_len = Some(1024);
    assert_eq!(
        CheckedFoldLevel::new(&fixture.lp, &fixture.opening, 1, FoldPredecessor::Root)
            .unwrap()
            .projected_witness_energies()
            .map(|energies| energies.honest),
        Some(TWO_CHUNK_HONEST_WITNESS_ENERGY)
    );
}

/// Under a flip bit the honest prover of the level of
/// [`TWO_CHUNK_HONEST_WITNESS_ENERGY`] commits at most half of its 24,576
/// compression digits as `−1`, so `E_h` counts 12,288 of them; `E_w`, which
/// bounds every cell outside the square sets by the witness bound, is
/// unchanged.
#[test]
fn a_flip_bit_halves_the_honest_energy_of_the_compression_digits() {
    let mut fixture = two_chunk_fixture(1, 2);
    fixture.lp.successor_block_len = Some(1024);
    fixture
        .lp
        .projected_l2
        .as_mut()
        .unwrap()
        .shifts
        .compression_flip = true;
    let energies = CheckedFoldLevel::new(&fixture.lp, &fixture.opening, 1, FoldPredecessor::Root)
        .unwrap()
        .projected_witness_energies()
        .unwrap();
    assert_eq!(energies.honest, TWO_CHUNK_HONEST_WITNESS_ENERGY - 12_288);
    assert_eq!(energies.witness, TWO_CHUNK_WITNESS_ENERGY);
}

/// A projected-L2 fold has no digit range, so it carries a source energy
/// that the same fold's digit range cannot.
#[test]
fn only_a_digit_range_fold_has_a_response_floor() {
    let mut lp = two_chunk_fixture(1, 2).lp;
    let energy = 1 << 100;
    assert!(lp.carries_projected_source_response(energy).unwrap());
    lp.projected_l2 = None;
    assert!(!lp.carries_projected_source_response(energy).unwrap());
}

/// Acceptance at `Σ_i ‖z^{(i)}‖² ≤ Z_acc` implies the verifier's response
/// checks on two chunks of 256 coefficients, under both routes: responses
/// whose chunk energies sum to `Z_acc` exactly, split evenly where the
/// Cauchy–Schwarz step over the chunks is tight, keep every response square
/// set within its cap and pass the response-norm check. At two digits every
/// low digit is `−4`, the lower plane's cap exactly.
#[test]
fn an_accepted_two_chunk_response_passes_the_response_norm_check() {
    let direct = two_chunk_fixture(1, 2);
    let planes = two_chunk_fixture(2, 1);
    let worst = [vec![1_204; 151], vec![1_260; 104], vec![12_364]].concat();
    let negated = worst.iter().map(|c| -c).collect::<Vec<_>>();
    let levels = [
        (
            &direct,
            1,
            vec![
                [vec![1 << 15], vec![]],
                [vec![1 << 14; 2], vec![-(1 << 14); 2]],
            ],
        ),
        (&planes, 2, vec![[worst, negated]]),
    ];
    for (fixture, digits, responses) in levels {
        let shape = fixture.derive_level(&fixture.lp).unwrap();
        let shape = shape.projected_l2().unwrap();
        assert_eq!(shape.square_sets()[0].span().len(), 256 * digits);
        for [mut first, mut second] in responses {
            first.resize(256, 0);
            second.resize(256, 0);
            assert_eq!(
                first
                    .iter()
                    .chain(&second)
                    .map(|c| (c * c) as u128)
                    .sum::<u128>(),
                RESPONSE_CAP
            );
            let sums = response_square_sums(shape, digits, &[&first, &second]);
            for (set, &sum) in shape.square_sets().iter().zip(&sums) {
                assert!(
                    sum <= set.cap(),
                    "{:?}: {sum} above {}",
                    set.cells(),
                    set.cap()
                );
            }
            shape.check_response_norm(&sums, None).unwrap();
        }
    }
}

#[test]
fn a_two_chunk_response_norm_bounds_the_sum_of_chunk_roots() {
    let fixture = two_chunk_fixture(1, 2);
    let shape = fixture.derive_level(&fixture.lp).unwrap();
    let shape = shape.projected_l2().unwrap();
    let chunk_sums = |sum| {
        shape
            .square_sets()
            .iter()
            .map(|set| {
                if set.cells() == ProjectedCells::Response {
                    sum
                } else {
                    0
                }
            })
            .collect::<Vec<_>>()
    };
    // `(2·⌈√2^29⌉)² = 46,342²`.
    shape
        .check_response_norm(&chunk_sums(1 << 29), None)
        .unwrap();
    // Each chunk at its piece cap `Z_acc`: the sum `2·Z_acc` is within
    // `cap_Z2`, the bound `(2·√Z_acc)² = 4·Z_acc` is not.
    assert!(2 * RESPONSE_CAP <= shape.cap_z2());
    assert!(matches!(
        shape.check_response_norm(&chunk_sums(RESPONSE_CAP), None),
        Err(AkitaError::InvalidProof)
    ));
}

#[test]
fn rejects_a_piece_across_two_chunks() {
    let fixture = two_chunk_fixture(1, 2);
    let mut stored = fixture.lp.projected_l2.clone().unwrap();
    let second = stored.pieces.remove(5);
    assert_eq!(second.cells, ProjectedCells::Opening);
    stored.pieces[2].end = second.end;
    stored.pieces[2].cap += second.cap;
    assert_rejects(
        fixture.derive(stored),
        "does not lie in one chunk's segment",
    );
}

#[test]
fn refuses_a_shifted_segment_on_two_chunks() {
    let fixture = two_chunk_fixture(2, 1);
    let none = ProjectedShifts::default();
    for (shifts, segment) in [
        (
            ProjectedShifts {
                response: true,
                ..none
            },
            "response",
        ),
        (
            ProjectedShifts {
                opening: true,
                ..none
            },
            "opening segment",
        ),
        (
            ProjectedShifts {
                inner_image: true,
                ..none
            },
            "inner-image segment",
        ),
    ] {
        let mut stored = fixture.lp.projected_l2.clone().unwrap();
        stored.shifts = shifts;
        assert_rejects(
            fixture.derive(stored),
            &format!("a shifted {segment} on several witness chunks"),
        );
    }
}
