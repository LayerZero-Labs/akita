use akita_challenges::FoldChallengeDistribution;

use super::*;
use crate::shifted_field_segment_digit_bound;
use crate::test_fixtures::{sample_level_params, ProjectedL2Fixture};
use crate::{
    FoldParams, PolynomialGroupLayout, ProjectedCellBounds, ProjectedPiece, SisModulusProfileId,
    TerminalFoldParams, TerminalSource, TERMINAL_I32_CELL_LIMIT,
};

const I32_CAPACITY: u128 = i32::MAX as u128;

/// The widest shipped root: 16-bit inner digits, 2048 live blocks, one
/// polynomial, challenge L1 norm 31.
fn widest_shipped_root() -> CommittedGroupParams {
    let mut params = sample_level_params();
    let own = params.own_group_mut();
    own.profile.inner.digits.log_basis = 16;
    own.profile.blocks.live_blocks = 2048;
    own.profile.group = PolynomialGroupLayout::new(20, 1);
    own.opening.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
    params
}

fn own_worst_response(params: &CommittedGroupParams, predecessor: Option<u64>) -> u128 {
    let own = params.own_group();
    let source_abs = params.own_source_abs(predecessor).unwrap();
    group_response_abs(own, own.num_live_blocks(), source_abs).unwrap()
}

/// `cap_term = ⌈t·κ₂²·E_s⌉` at `t = 40/39`: the production family at 64
/// has `κ₂² = 71`, and the tensor subfield projection of a degree-2
/// extension doubles the witness energy.
#[test]
fn a_terminal_reading_a_projected_l2_witness_caps_its_response_at_the_attempt_mean() {
    let production = FoldChallengeDistribution::production_for_ring_dim(64).unwrap();
    let terminal = TerminalFoldParams::from_expanded_group(CommittedGroupParams::params_only(
        SisModulusProfileId::Q128Offset6A23801F,
        64,
        3,
        2,
        2,
        2,
        production,
    ));
    assert_eq!(terminal.projected_acceptance_cap(1, 39).unwrap(), 40 * 71);
    assert_eq!(
        terminal.projected_acceptance_cap(2, 39).unwrap(),
        2 * 40 * 71
    );
    assert_eq!(terminal.projected_acceptance_cap(1, 40).unwrap(), 2913);
}

/// `E_w = 2^24` gives `cap = ⌈(40/39)·71·2^24⌉ = 1,221,725,473`, whose
/// `⌊√cap⌋ = 34,953` is past `i16::MAX`.
#[test]
fn an_i16_terminal_refuses_a_projected_l2_witness_whose_responses_leave_its_cells() {
    let terminal = TerminalFoldParams::from_expanded_group(
        ProjectedL2Fixture::new(1).with_a_cap(1_221_725_473).lp,
    );
    let width = |source, witness_abs| {
        terminal.coeff_width(
            TerminalResponsePolicyId::I16CellsScaleRiceV1,
            source,
            1,
            witness_abs,
        )
    };
    let (wide, narrow) = (1 << 12, 1);
    assert!(terminal.response_beta_inf(1, wide).unwrap() > 32_767);
    assert!(terminal.response_beta_inf(1, narrow).unwrap() <= 32_767);
    assert!(matches!(
        width(TerminalSource::ProjectedL2, wide),
        Err(AkitaError::UnsupportedSchedule(_))
    ));
    assert_eq!(
        width(TerminalSource::DigitRange, wide).unwrap(),
        TerminalCoeffWidth::I16
    );
    assert_eq!(
        width(TerminalSource::ProjectedL2, narrow).unwrap(),
        TerminalCoeffWidth::I16
    );
    // The refusal needs both `⌊√cap⌋` and `β_∞` strictly past `i16::MAX`.
    for (cap, witness_abs, refused) in [
        (32_767 * 32_767, wide, false),
        (1 << 30, wide, true),
        (u128::from(u64::MAX) + 1, 1 << 26, true),
    ] {
        let terminal =
            TerminalFoldParams::from_expanded_group(ProjectedL2Fixture::new(1).with_a_cap(cap).lp);
        assert!(terminal.response_beta_inf(1, witness_abs).unwrap() > 32_767);
        let width = terminal.coeff_width(
            TerminalResponsePolicyId::I16CellsScaleRiceV1,
            TerminalSource::ProjectedL2,
            1,
            witness_abs,
        );
        if refused {
            assert!(matches!(width, Err(AkitaError::UnsupportedSchedule(_))));
        } else {
            assert_eq!(width.unwrap(), TerminalCoeffWidth::I16);
        }
    }
}

/// `⌊√cap⌋` and `β_∞` both past the `I32` cell limit, so `X_term` is too; a
/// build without the `projected-l2` feature refuses the policy itself.
#[test]
fn an_i32_terminal_refuses_a_projected_l2_witness_whose_responses_leave_its_cells() {
    let past_limit = TERMINAL_I32_CELL_LIMIT + 1;
    let terminal = TerminalFoldParams::from_expanded_group(
        ProjectedL2Fixture::new(1)
            .with_a_cap(past_limit * past_limit)
            .lp,
    );
    let witness_abs = 1 << 30;
    assert!(terminal.response_beta_inf(1, witness_abs).unwrap() > TERMINAL_I32_CELL_LIMIT);
    let width = terminal.coeff_width(
        TerminalResponsePolicyId::I32CellsSearchedRiceV1,
        TerminalSource::ProjectedL2,
        1,
        witness_abs,
    );
    assert!(matches!(width, Err(AkitaError::UnsupportedSchedule(_))));
}

#[test]
fn root_response_is_digit_bound_times_blocks_polynomials_and_challenge_l1() {
    let mut params = widest_shipped_root();
    assert_eq!(own_worst_response(&params, None), 32_768 * 2048 * 31);

    params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
    assert_eq!(own_worst_response(&params, None), 32_768 * 2048 * 31 * 3);
}

fn source_contract(class: CommittedSourceClass) -> CommittedSourceContract {
    CommittedSourceContract::try_new(
        class,
        crate::DecompositionParams {
            log_basis: 3,
            log_commit_bound: 1,
            log_open_bound: Some(128),
        },
    )
    .unwrap()
}

#[test]
fn honest_source_energy_needs_a_signed_digit_kernel_for_the_inner_basis() {
    let root = HonestSource::Root(source_contract(CommittedSourceClass::BalancedSignedDigit));
    let mut params = sample_level_params();
    params.own_group_mut().profile.inner.digits.log_basis = 16;
    assert!(params.honest_source_energy(root).is_ok());
    params.own_group_mut().profile.inner.digits.log_basis = 17;
    assert!(matches!(
        params.honest_source_energy(root),
        Err(AkitaError::InvalidSetup(_))
    ));
}

/// A one-hot root commits one hot cell per source chunk: `3·2^10/16`.
#[test]
fn a_one_hot_root_source_holds_one_unit_per_source_chunk() {
    let mut params = sample_level_params().with_decomp(4, 3, 1, 2, 2).unwrap();
    params.own_group_mut().profile.group = PolynomialGroupLayout::new(10, 3);
    let one_hot = source_contract(CommittedSourceClass::UnitOneHot {
        source_chunk_size: 16,
    });
    assert_eq!(
        params
            .honest_source_energy(HonestSource::Root(one_hot))
            .unwrap(),
        Some(192)
    );
}

/// A fold reading a projected-L2 witness commits its honest energy, doubled
/// under the tensor subfield projection, whatever its own block count.
#[test]
fn a_projected_source_carries_its_predecessor_honest_energy() {
    let source = HonestSource::ProjectedL2 {
        honest_witness_energy: 1_000_003,
    };
    let mut params = sample_level_params();
    params.source_encoding = CommittedSourceEncoding::CanonicalCoefficientTable;
    assert_eq!(
        params.honest_source_energy(source).unwrap(),
        Some(1_000_003)
    );
    params.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: 2,
    };
    assert_eq!(
        params.honest_source_energy(source).unwrap(),
        Some(2_000_006)
    );
}

#[test]
fn recursive_response_reads_the_predecessor_witness_bound() {
    let mut params = widest_shipped_root();
    assert_eq!(own_worst_response(&params, Some(32)), 32 * 2048 * 31);
    params.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: 2,
    };
    assert_eq!(own_worst_response(&params, Some(32)), 2 * 32 * 2048 * 31);
}

fn projected(fold_digits: usize) -> (ProjectedL2Fixture, CommittedGroupParams) {
    let fixture = ProjectedL2Fixture::new(fold_digits);
    let mut lp = fixture.lp.clone();
    lp.projected_l2 = Some(fixture.stored());
    (fixture, lp)
}

#[test]
fn projected_response_cells_are_capped_by_the_acceptance_cap() {
    let (_, mut lp) = projected(1);
    // One live block and one polynomial, challenge L1 norm 31 + 2·10, and
    // at the root inner digits of radix 8, at most 4; opening and
    // inner-image digits of radix 8 are at most 4 too.
    assert_eq!(
        lp.projected_cell_bounds(None).unwrap(),
        Some(ProjectedCellBounds {
            response: 51 * 4,
            response_digit: 51 * 4,
            pieces: vec![51 * 4, 4, 4],
            parts: vec![51 * 4],
        })
    );
    let recursive = lp.projected_cell_bounds(Some(3)).unwrap().unwrap();
    assert_eq!(recursive.response, 51 * 3);
    // The acceptance cap 2^30 bounds every response cell by 2^15.
    let capped = lp.projected_cell_bounds(Some(1 << 14)).unwrap().unwrap();
    assert_eq!(capped.parts, vec![1 << 15]);
    lp.projected_l2 = None;
    assert_eq!(lp.projected_cell_bounds(None).unwrap(), None);
}

/// A two-digit projected fold whose pieces cover its planes 0 and 1.
fn projected_planes() -> CommittedGroupParams {
    let (fixture, mut lp) = projected(2);
    let stored = lp.projected_l2.as_mut().unwrap();
    stored.parts.push(ProjectedL2Fixture::PART);
    stored.pieces[0].cells = ProjectedCells::ResponsePlane { plane: 1 };
    stored.pieces[0].part = 1;
    stored.pieces.push(ProjectedPiece {
        cells: ProjectedCells::ResponsePlane { plane: 0 },
        start: 0,
        end: fixture.response_len,
        part: 0,
        cap: 1,
    });
    lp
}

#[test]
fn projected_digit_planes_bound_the_top_plane_by_the_response() {
    let lp = projected_planes();
    // Radix 8: a low digit is at most 4, `H_low = 4`, and the top digit
    // of a response of size at most 51·4 is at most ⌊(51·4 + 4)/8⌋.
    let bounds = lp.projected_cell_bounds(None).unwrap().unwrap();
    assert_eq!(bounds.parts, vec![4, (51 * 4 + 4) / 8]);
    // Under the acceptance cap 2^30 the response is at most 2^15.
    let capped = lp.projected_cell_bounds(Some(1 << 14)).unwrap().unwrap();
    assert_eq!(capped.parts, vec![4, (32_768 + 4) / 8]);
}

#[test]
fn a_projected_level_accepts_within_its_acceptance_cap_not_a_digit_range() {
    let (_, lp) = projected(1);
    // One balanced radix-8 digit reaches at most 4; the projected level's
    // response reaches `min(β_∞, 2^15)`: 51·4 at the root, 2^15 under a
    // predecessor bound of 2^14.
    assert_eq!(lp.accepted_fold_response_abs(None).unwrap(), 51 * 4);
    assert_eq!(
        lp.accepted_fold_response_abs(Some(1 << 14)).unwrap(),
        1 << 15
    );
}

#[test]
fn a_chunked_projected_level_bounds_the_sum_of_its_chunk_responses() {
    let (_, mut lp) = projected(1);
    lp.projected_l2.as_mut().unwrap().response_acceptance_cap = 1 << 61;
    // `β_∞ = 51·2^26` is above `2^31`, so the acceptance cap binds.
    let predecessor = Some(1 << 26);
    // One chunk's response is at most `⌊√2^61⌋`, within `i32`.
    let one_chunk = lp.accepted_fold_response_abs(predecessor).unwrap();
    assert_eq!(one_chunk, 1_518_500_249);
    assert!(one_chunk <= PROVER_CAPACITY.response_abs);
    // The sum of two chunk responses reaches `⌊√2^62⌋ = 2^31`, past it.
    lp.witness_chunk.num_chunks = 2;
    let two_chunks = lp.accepted_fold_response_abs(predecessor).unwrap();
    assert_eq!(two_chunks, 1 << 31);
    assert!(two_chunks > PROVER_CAPACITY.response_abs);
}

#[test]
fn a_projected_producer_bounds_its_witness_by_its_response_digits() {
    let mut lp = projected_planes();
    // Radix 8 at two digits: at the root the response is at most 51·4,
    // whose top digit is at most ⌊(51·4 + 4)/8⌋ = 26.
    assert_eq!(
        lp.witness_coeff_abs(None).unwrap(),
        WitnessCoeffBound::Closed(26)
    );
    // Under a predecessor bound of 2^14 the acceptance cap 2^30 bounds
    // the response by 2^15, whose top digit is at most
    // ⌊(2^15 + 4)/8⌋ = 4,096.
    assert_eq!(
        lp.witness_coeff_abs(Some(1 << 14)).unwrap(),
        WitnessCoeffBound::Closed(4_096)
    );
    // Radix 2^16: the top digit is at most ⌊(2^15 + 2^15)/2^16⌋ = 1 and
    // a lower digit reaches 2^15.
    lp.projected_l2.as_mut().unwrap().response_log_basis = 16;
    assert_eq!(
        lp.witness_coeff_abs(Some(1 << 14)).unwrap(),
        WitnessCoeffBound::Closed(1 << 15)
    );
    lp.projected_l2 = None;
    assert_eq!(
        lp.witness_coeff_abs(Some(1 << 14)).unwrap(),
        WitnessCoeffBound::HalfOpen(4)
    );
}

#[test]
fn a_witness_bound_keeps_its_producer_convention() {
    let half_open = WitnessCoeffBound::HalfOpen(128);
    assert!(half_open.admits(128, 127) && !half_open.admits(0, 128));
    assert!(half_open.fits_packed() && !WitnessCoeffBound::HalfOpen(129).fits_packed());
    let closed = WitnessCoeffBound::Closed(127);
    assert!(closed.admits(127, 127) && !closed.admits(128, 0));
    assert!(closed.fits_packed() && !WitnessCoeffBound::Closed(128).fits_packed());
    // `i16` holds `[-2^15, 2^15)`: the CPU backend's builder takes the
    // same bounds (`a_bound_beyond_16_bit_cells_has_no_store`).
    let cell_abs = PROVER_CAPACITY.cell_abs;
    assert!(WitnessCoeffBound::HalfOpen(32_768).fits_cells(cell_abs));
    assert!(!WitnessCoeffBound::HalfOpen(32_769).fits_cells(cell_abs));
    assert!(WitnessCoeffBound::Closed(32_767).fits_cells(cell_abs));
    assert!(!WitnessCoeffBound::Closed(32_768).fits_cells(cell_abs));
}

/// A recursive witness's commitment at one inner digit, as the audit
/// plans it.
fn one_inner_digit(inner: &mut InnerRoleParams, positions_per_block: usize) {
    inner.digits.num_digits = 1;
    inner.matrix.input_width = positions_per_block;
}

fn schedule(root: CommittedGroupParams, recursive: Vec<CommittedGroupParams>) -> FoldSchedule {
    let fold = |params| FoldParams {
        params,
        input_witness_len: 0,
        output_witness_len: 0,
    };
    let recursive_fold = |mut params: CommittedGroupParams| {
        let positions = params.blocks().positions_per_block;
        one_inner_digit(&mut params.own_group_mut().profile.inner, positions);
        fold(params)
    };
    let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
    one_inner_digit(&mut terminal.inner, terminal.blocks.positions_per_block);
    FoldSchedule {
        root_accumulated_setup_prefix_len: 0,
        root: fold(root),
        recursive_folds: recursive.into_iter().map(recursive_fold).collect(),
        terminal,
    }
}

#[test]
fn a_schedule_reads_each_witness_bound_at_its_predecessor_bound() {
    let (_, projected) = projected(1);
    let root = sample_level_params();
    let schedule = schedule(root.clone(), vec![projected.clone(), projected]);
    // The root's balanced radix-8 digits reach 4, a projected fold's
    // single digit the response bound 51·|s|∞: 51·4, then 51·51·4.
    assert_eq!(
        schedule.witness_coeff_abs(0).unwrap(),
        WitnessCoeffBound::HalfOpen(4)
    );
    assert_eq!(
        schedule.witness_coeff_abs(1).unwrap(),
        WitnessCoeffBound::Closed(51 * 4)
    );
    assert_eq!(
        schedule.witness_coeff_abs(2).unwrap(),
        WitnessCoeffBound::Closed(51 * 51 * 4)
    );
    assert!(matches!(
        schedule.fold_predecessor(2).unwrap(),
        FoldPredecessor::Level(WitnessCoeffBound::Closed(204))
    ));
    assert!(matches!(
        schedule.fold_predecessor(3).unwrap(),
        FoldPredecessor::Level(WitnessCoeffBound::Closed(10_404))
    ));
    assert!(schedule.witness_coeff_abs(3).is_err());
    assert!(matches!(
        schedule.fold_predecessor(4),
        Err(AkitaError::InvalidSetup(message)) if message.contains("past the terminal fold")
    ));
}

fn admit(schedule: &FoldSchedule, extension_degree: usize) -> Result<(), AkitaError> {
    schedule.validate_fold_response_capacity(extension_degree, &PROVER_CAPACITY)
}

#[test]
fn the_prover_admission_bounds_witness_cells_by_the_widest_store() {
    let (_, projected) = projected(1);
    // Witness bounds 51·4, then 51·51·4 = 10,404, within `i16`. Fold 1
    // commits fold 0's cells, and the terminal fold 1's, past an inner
    // basis of radix 8, which the CPU backend does exactly
    // (`a_16_bit_witness_commits_and_opens_as_its_field_values`). A third
    // projected fold reaches the acceptance cap's 2^15, which `i16`'s
    // `[-2^15, 2^15)` cannot hold under a closed bound.
    admit(
        &schedule(sample_level_params(), vec![projected.clone(); 2]),
        1,
    )
    .unwrap();
    let refused = admit(&schedule(sample_level_params(), vec![projected; 3]), 1);
    assert!(matches!(
        refused,
        Err(AkitaError::UnsupportedSchedule(message))
            if message.starts_with("recursive fold 2: a witness cell can reach 32768 ")
    ));
    // Two response digits of radix 2^12: a low digit reaches 2^11, an
    // `i16` cell (`response_planes_balance_below_the_top_and_recompose`).
    // At radix 2^16 it reaches 2^15.
    let mut planes = projected_planes();
    planes.projected_l2.as_mut().unwrap().response_log_basis = 12;
    admit(&schedule(sample_level_params(), vec![planes.clone()]), 1).unwrap();
    planes.projected_l2.as_mut().unwrap().response_log_basis = 16;
    assert!(matches!(
        admit(&schedule(sample_level_params(), vec![planes]), 1),
        Err(AkitaError::UnsupportedSchedule(message))
            if message.starts_with("recursive fold 0: a witness cell can reach 32768 ")
    ));
}

#[test]
fn the_prover_admission_refuses_an_exact_commit_product_just_past_its_capacity() {
    // Eight 9-bit limbs under the two Q32 primes multiply a Q64 matrix of
    // ring dimension 32 exactly by values up to 2^15 while
    // `2·w·32·2^8·2^15 < p1·p2`, up to this width.
    const LIMIT: usize = 2_147_237_898;
    let (_, projected) = projected(1);
    // The terminal commits the 204-bound witness either as it is, at one
    // inner digit of radix 8, or at a radix-2^16 basis.
    for digits in [
        GadgetDigits {
            log_basis: 3,
            num_digits: 1,
        },
        GadgetDigits {
            log_basis: 16,
            num_digits: 2,
        },
    ] {
        let at_width = |width| {
            let mut wide = schedule(sample_level_params(), vec![projected.clone()]);
            let matrix = wide.terminal.inner.matrix;
            let key = matrix.sis_table_key().unwrap();
            wide.terminal.inner.digits = digits;
            wide.terminal.inner.matrix = InnerCommitMatrixParams::new_unchecked(
                key.policy,
                key.table_digest,
                SisModulusProfileId::Q64Offset59,
                matrix.output_rank(),
                width,
                key.coeff_linf_bound,
                32,
            );
            admit(&wide, 1)
        };
        at_width(LIMIT).unwrap();
        assert!(matches!(
            at_width(LIMIT + 1),
            Err(AkitaError::UnsupportedSchedule(message))
                if message.starts_with("terminal fold: its inner commitment multiplies values \
                    up to 32768 exactly at width 2147237899 and ring dimension 32")
        ));
    }
}

fn open_at(level: &CommittedGroupParams, log_basis: u32) -> FoldSchedule {
    let mut wide = level.clone();
    wide.own_group_mut().opening.log_basis_open = log_basis;
    schedule(sample_level_params(), vec![wide])
}

fn refusal(capacity: &ProverCapacity, schedule: &FoldSchedule) -> String {
    match schedule.validate_fold_response_capacity(1, capacity) {
        Err(AkitaError::UnsupportedSchedule(message)) => message,
        other => panic!("{other:?}"),
    }
}

/// A projected-L2 level under a reduced-evaluation relation opens on 16-bit
/// digit planes up to the widest cell store: balanced digits of radix 2^15
/// reach `-2^14`, and of radix 2^16 `i16::MIN`, whose closed bound `2^15`
/// no `i16` cell holds.
#[test]
fn a_reduced_evaluation_projected_level_opens_on_16_bit_digit_planes() {
    let (_, mut projected) = projected(1);
    projected.ring_relation_mode = RingRelationMode::ReducedEvaluation;
    for log_basis in [8, 9, 15] {
        admit(&open_at(&projected, log_basis), 1).unwrap();
    }
    assert!(refusal(&PROVER_CAPACITY, &open_at(&projected, 16))
        .starts_with("recursive fold 0: a witness cell can reach 32768 "));
}

/// Opening digits past radix 2^8 need a projected-L2 level under a
/// reduced-evaluation relation, its opening unshifted and D's exact product
/// within capacity. A digit-range level's prover reads packed cells only,
/// and a backend without that limit still decomposes its digits into 8-bit
/// planes.
#[test]
fn sixteen_bit_opening_digits_need_an_unshifted_reduced_evaluation_projected_level() {
    let (_, mut projected) = projected(1);
    assert!(refusal(&PROVER_CAPACITY, &open_at(&projected, 10))
        .ends_with("of radix 2^10 leave the prover backend's 8-bit digit planes under a quotient-lift relation"));
    projected.ring_relation_mode = RingRelationMode::ReducedEvaluation;
    let mut shifted = projected.clone();
    shifted.projected_l2.as_mut().unwrap().shifts.opening = true;
    assert!(refusal(&PROVER_CAPACITY, &open_at(&shifted, 10)).ends_with(" shifted"));
    let narrow = ProverCapacity {
        exact_product_fits: |product| {
            product.rhs_abs_bound != 1 << 9 && (PROVER_CAPACITY.exact_product_fits)(product)
        },
        ..PROVER_CAPACITY
    };
    open_at(&projected, 9)
        .validate_fold_response_capacity(1, &narrow)
        .unwrap();
    assert!(
        refusal(&narrow, &open_at(&projected, 10)).contains("past the exact-product capacity of D")
    );
    let digit_range = sample_level_params();
    assert!(refusal(&PROVER_CAPACITY, &open_at(&digit_range, 9)).contains("DigitRange reads"));
    let wide_digit_range = ProverCapacity {
        packed_only_consumers: &[],
        ..PROVER_CAPACITY
    };
    assert!(
        refusal(&wide_digit_range, &open_at(&digit_range, 9)).ends_with("on a digit-range level")
    );
}

/// A shifted opening segment at its canonical depth is admitted where the
/// bound its shift keeps every digit within fits the backend's 8-bit digit
/// planes: at radix `2^4`, whose top digit widens to `[−9, 9]`, it does; at
/// radix `2^8`, whose top digit can reach `±129`, it does not. Both radices
/// divide the field width, so both top digits widen.
#[test]
fn a_shifted_segment_is_admitted_while_its_widened_top_digit_fits_8_bit_planes() {
    let (_, projected) = projected(1);
    let modulus = projected.inner().matrix.sis_modulus_profile().modulus();
    let field_bits = u128::BITS - (modulus - 1).leading_zeros();
    let shifted_at = |log_basis: u32| {
        let mut level = projected.clone();
        let opening = &mut level.own_group_mut().opening;
        opening.log_basis_open = log_basis;
        opening.num_digits_open = field_bits.div_ceil(log_basis) as usize;
        level.projected_l2.as_mut().unwrap().shifts.opening = true;
        schedule(sample_level_params(), vec![level])
    };
    let leaves_planes = "can leave the 8-bit digit planes of the prover backend's digit kernels";
    for (log_basis, bound) in [(4, 10), (8, 130)] {
        let digits = GadgetDigits::new(log_basis, field_bits.div_ceil(log_basis) as usize);
        assert_eq!(
            shifted_field_segment_digit_bound(digits, modulus),
            Some(bound)
        );
    }
    match shifted_at(4).validate_fold_response_capacity(1, &PROVER_CAPACITY) {
        Err(AkitaError::UnsupportedSchedule(message)) => {
            assert!(!message.contains(leaves_planes), "{message}");
        }
        other => other.unwrap(),
    }
    assert!(refusal(&PROVER_CAPACITY, &shifted_at(8)).ends_with(leaves_planes));
}

#[test]
fn several_inner_digits_represent_every_witness_cell() {
    let (_, projected) = projected(1);
    let mut wide = schedule(sample_level_params(), vec![projected]);
    assert_eq!(wide.terminal.inner.digits.log_basis, 3);
    // Two balanced digits of radix 8 reach -36..=27; the witness reaches 204.
    wide.terminal.inner.digits.num_digits = 2;
    assert!(matches!(
        admit(&wide, 1),
        Err(AkitaError::UnsupportedSchedule(message))
            if message == "terminal fold: its 2 inner digits of radix 2^3 leave witness \
                cells up to 204 unrepresented"
    ));
    wide.terminal.inner.digits.num_digits = 3;
    admit(&wide, 1).unwrap();
}

#[test]
fn tensor_projection_checks_expanded_balanced_digit_reach() {
    let (_, projected) = projected(1);
    let mut wide = schedule(sample_level_params(), vec![projected]);
    assert_eq!(wide.terminal.inner.digits.log_basis, 3);
    // Three balanced radix-8 digits reach -292..=219; Closed(204) expands to 408.
    wide.terminal.inner.digits.num_digits = 3;
    admit(&wide, 1).unwrap();
    assert!(matches!(
        admit(&wide, 2),
        Err(AkitaError::UnsupportedSchedule(m))
            if m == "terminal fold: its 3 inner digits of radix 2^3 leave witness cells up to \
                408 unrepresented"
    ));
    let mut recursive = sample_level_params();
    recursive.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: 2,
    };
    recursive.own_group_mut().profile.inner.digits = GadgetDigits::new(3, 3);
    assert!(matches!(
        PROVER_CAPACITY.admit_witness_reader(
            0,
            WitnessCoeffBound::Closed(204),
            FoldSuccessor::Recursive(&recursive),
            2,
        ),
        Err(AkitaError::UnsupportedSchedule(m))
            if m == "recursive fold 0: its 3 inner digits of radix 2^3 leave witness cells up \
                to 408 unrepresented"
    ));
    wide.terminal.inner.digits.num_digits = 4;
    admit(&wide, 2).unwrap();
}

#[test]
fn tensor_projection_checks_expanded_store_and_exact_product_bounds() {
    use WitnessCoeffBound::{Closed, HalfOpen};
    let mut recursive = sample_level_params();
    assert_eq!(recursive.d_a(), 64);
    let positions = recursive.blocks().positions_per_block;
    one_inner_digit(&mut recursive.own_group_mut().profile.inner, positions);
    recursive.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: 2,
    };
    let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
    one_inner_digit(&mut terminal.inner, terminal.blocks.positions_per_block);

    let check = |b, s, k| PROVER_CAPACITY.admit_witness_reader(0, b, s, k);
    let (rec, term) = (
        FoldSuccessor::Recursive(&recursive),
        FoldSuccessor::Terminal(&terminal),
    );
    // Closed(20_000) fits i16 before projection, but expands to Closed(40_000).
    check(Closed(20_000), term, 1).unwrap();
    assert!(matches!(
        check(Closed(20_000), rec, 2),
        Err(AkitaError::UnsupportedSchedule(m))
            if m.starts_with("recursive fold 0: a committed source cell can reach 40000 ")
    ));
    assert!(matches!(
        check(Closed(20_000), term, 2),
        Err(AkitaError::UnsupportedSchedule(m))
            if m.starts_with("terminal fold: a committed source cell can reach 40000 ")
    ));
    // Closed vs HalfOpen store boundaries under doubling into [-32_768, 32_768).
    for (bound, ok) in [
        (Closed(16_383), true),
        (Closed(16_384), false),
        (HalfOpen(16_384), true),
        (HalfOpen(16_385), false),
    ] {
        assert_eq!(check(bound, rec, 2).is_ok(), ok, "{bound:?}");
    }

    // Closed(100) fits packed before projection, then expands to Closed(200)
    // and enters the raw 16-bit exact product at one inner digit.
    const LIMIT: usize = 2_147_237_898;
    let matrix = terminal.inner.matrix;
    let key = matrix.sis_table_key().unwrap();
    let at_width = |width| {
        let mut t = terminal.clone();
        t.inner.digits = GadgetDigits::new(3, 1);
        t.inner.matrix = InnerCommitMatrixParams::new_unchecked(
            key.policy,
            key.table_digest,
            SisModulusProfileId::Q64Offset59,
            matrix.output_rank(),
            width,
            key.coeff_linf_bound,
            32,
        );
        t
    };
    let (at_limit, over) = (at_width(LIMIT), at_width(LIMIT + 1));
    check(Closed(100), FoldSuccessor::Terminal(&over), 1).unwrap();
    check(Closed(100), FoldSuccessor::Terminal(&at_limit), 2).unwrap();
    assert!(matches!(
        check(Closed(100), FoldSuccessor::Terminal(&over), 2),
        Err(AkitaError::UnsupportedSchedule(m))
            if m.starts_with(
                "terminal fold: its inner commitment multiplies values up to 32768 exactly"
            )
    ));
}

#[test]
fn a_wide_witness_reaches_no_reader_without_a_wide_kernel() {
    assert_eq!(
        PROVER_CAPACITY.packed_only_consumers,
        &[WitnessConsumer::DigitRange]
    );
    let (_, projected) = projected(1);
    let all_packed_only = ProverCapacity {
        packed_only_consumers: &[
            WitnessConsumer::DigitRange,
            WitnessConsumer::TensorPacking,
            WitnessConsumer::CoefficientPacking,
        ],
        ..PROVER_CAPACITY
    };
    let refused_by =
        |capacity: &ProverCapacity, schedule: &FoldSchedule, extension_degree| match schedule
            .validate_fold_response_capacity(extension_degree, capacity)
        {
            Err(AkitaError::UnsupportedSchedule(message)) => capacity
                .packed_only_consumers
                .iter()
                .copied()
                .find(|consumer| message.contains(&format!("{consumer:?} reads")))
                .unwrap_or_else(|| panic!("{message}")),
            other => panic!("{other:?}"),
        };
    // The first projected fold's 204-bound witness is wide; its
    // successor's own group reads it.
    let mut packing = projected.clone();
    packing.own_group_mut().opening.opening_method =
        crate::OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: 8,
        };
    let packing_schedule = schedule(sample_level_params(), vec![projected.clone(), packing]);
    admit(&packing_schedule, 1).unwrap();
    assert_eq!(
        refused_by(&all_packed_only, &packing_schedule, 1),
        WitnessConsumer::CoefficientPacking
    );
    let mut tensor = projected.clone();
    tensor.source_encoding = CommittedSourceEncoding::TensorSubfieldProjection {
        extension_degree: 2,
    };
    let tensor_schedule = schedule(sample_level_params(), vec![projected.clone(), tensor]);
    admit(&tensor_schedule, 1).unwrap();
    assert_eq!(
        refused_by(&all_packed_only, &tensor_schedule, 1),
        WitnessConsumer::TensorPacking
    );
    // The terminal reads its producer through the projection over an
    // extension field.
    let last = schedule(sample_level_params(), vec![projected.clone()]);
    admit(&last, 1).unwrap();
    admit(&last, 2).unwrap();
    assert_eq!(
        refused_by(&all_packed_only, &last, 2),
        WitnessConsumer::TensorPacking
    );
    // A digit-range witness past the packed range reaches its Stage 1.
    let mut wide_digits = sample_level_params();
    wide_digits.own_group_mut().opening.log_basis_open = 9;
    assert_eq!(
        refused_by(
            &PROVER_CAPACITY,
            &schedule(sample_level_params(), vec![wide_digits]),
            1
        ),
        WitnessConsumer::DigitRange
    );
}

#[test]
fn accepted_response_is_capped_by_the_acceptance_range() {
    let mut params = widest_shipped_root();
    params.own_group_mut().profile.group = PolynomialGroupLayout::new(20, 3);
    assert!(own_worst_response(&params, None) > I32_CAPACITY);

    // Three balanced base-2^8 digits reach at most 128 * (1 + 2^8 + 2^16).
    let opening = &mut params.own_group_mut().opening;
    opening.log_basis_open = 8;
    opening.num_digits_fold = 3;
    let accepted = params.accepted_fold_response_abs(None).unwrap();
    assert_eq!(accepted, 128 * (1 + 256 + 65_536));

    params.witness_chunk.num_chunks = 8;
    assert_eq!(
        params.accepted_fold_response_abs(None).unwrap(),
        8 * accepted
    );

    params.own_group_mut().opening.num_digits_fold = 5;
    assert_eq!(
        params.accepted_fold_response_abs(None).unwrap(),
        own_worst_response(&params, None)
    );
}

#[test]
fn terminal_beta_inf_folds_the_producer_witness_bound_over_the_live_blocks() {
    let producer = sample_level_params();
    let source = u128::from(producer.witness_coeff_abs(None).unwrap().abs());
    let mut terminal = TerminalFoldParams::from_expanded_group(sample_level_params());
    terminal.blocks.live_blocks = 6;
    terminal.fold_challenge_config = FoldChallengeDistribution::pm1_only(31);
    assert!(31 < terminal.d_a());
    let schedule = FoldSchedule {
        root_accumulated_setup_prefix_len: 0,
        root: FoldParams {
            params: producer,
            input_witness_len: 0,
            output_witness_len: 0,
        },
        recursive_folds: Vec::new(),
        terminal,
    };
    assert_eq!(
        schedule.terminal_response_beta_inf(1).unwrap(),
        6 * 31 * source
    );
    assert_eq!(
        schedule.terminal_response_beta_inf(2).unwrap(),
        6 * 31 * 2 * source
    );
    assert_eq!(
        schedule
            .terminal_coeff_width(TerminalResponsePolicyId::I32CellsSearchedRiceV1, 1)
            .unwrap(),
        TerminalCoeffWidth::I16
    );
}
