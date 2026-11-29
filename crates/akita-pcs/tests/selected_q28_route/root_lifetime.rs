//! Actual public CPU ownership component. This is not a full601-role proof.
use super::carrier::{carrier_claim, material, source, CarrierComponentChannel};
use akita_params::selected_magnetar::SelectedCopy;
use akita_transcript::full_prefix::BorrowedPcsChannel;
#[test]
fn actual_cpu_root_d_commitment_fold_and_mandatory_terminal_carries_agree() {
    use jolt_field::{Prime128Offset275 as P, Ring};
    let source = source();
    let claim = carrier_claim(SelectedCopy::Protected);
    let setup = akita_cpu_backend::native_root::CpuSelectedSetup::prepare(material()).unwrap();
    let mut header = include_bytes!(
        "../../../../specs/magnetar-selected/transcript-vectors/trusted-headers/header-0.bin"
    )
    .to_vec();
    let end = header.len();
    header[end - 4096..].copy_from_slice(setup.setup_commitment_bytes());
    let mut channel = CarrierComponentChannel::from_header(1, source.commitment_bytes(), header);
    let mut proof_scope = setup.begin_opening(source, &channel).unwrap();
    let (_, terminal) = source.prove_carrier(&claim, &mut channel).unwrap();
    let preparation = proof_scope
        .prepare_selected_root(&terminal, &channel)
        .unwrap();
    channel
        .absorb(516, &preparation.opening_payload_bytes().unwrap())
        .unwrap();
    let challenges = channel.root_c0();
    let mut relation = preparation.fold(&challenges, &channel).unwrap();
    assert_eq!(relation.witness_digits().unwrap().len(), 32_575_232);
    let residuals = relation.residuals().unwrap();
    assert_eq!(residuals.len(), 6);
    assert!(residuals.iter().flatten().all(|v| v % 268_433_353 == 0));
    let projection_pool = (0..7 * 6 * 648)
        .map(|i| (i * 17 + 11) as u32)
        .collect::<Vec<_>>();
    let projections =
        akita_types::binary_source::BinaryProjectionRows::selected_q28(&projection_pool).unwrap();
    let bounds = akita_types::binary_source::BinaryResidualBounds::selected_q28().unwrap();
    let y = projections.project(&residuals, &bounds).unwrap();
    for (projection, &value) in projection_pool.chunks_exact(6 * 648).zip(&y) {
        let reference =
            projection
                .iter()
                .zip(residuals.iter().flatten())
                .fold(0i128, |sum, (&a, &b)| {
                    sum.checked_add(i128::from(a).checked_mul(b).unwrap())
                        .unwrap()
                });
        assert_eq!(value, reference);
    }
    println!(
        "selected-root-c0-json:{}",
        serde_json::to_string(
            &challenges
                .as_slice()
                .iter()
                .map(|c| (c.positions.to_vec(), c.coeffs.to_vec()))
                .collect::<Vec<_>>()
        )
        .unwrap()
    );
    println!(
        "selected-root-residual-json:{}",
        serde_json::to_string(&residuals.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap()
    );
    let mut table: Vec<_> = relation
        .witness_digits()
        .unwrap()
        .iter()
        .map(|&x| P::from_i64(i64::from(x)))
        .collect();
    table.resize(1 << 25, P::from_u64(0));
    let weights = relation
        .layout()
        .unwrap()
        .terminal_weights(
            &terminal,
            &challenges,
            P::from_u64(11),
            [P::from_u64(13), P::from_u64(17)],
        )
        .unwrap();
    weights.check_table(&table).unwrap();
    let matrix = relation.centered_matrix().unwrap();
    let opening = preparation
        .opening_payload_bytes()
        .unwrap()
        .chunks_exact(16)
        .map(|v| P::from_u128(u128::from_le_bytes(v.try_into().unwrap())))
        .collect::<Vec<_>>();
    let commitment = source
        .commitment_bytes()
        .chunks_exact(16)
        .map(|v| P::from_u128(u128::from_le_bytes(v.try_into().unwrap())))
        .collect::<Vec<_>>();
    let batches = core::array::from_fn(|i| P::from_u64(i as u64 + 19));
    let linear = relation
        .layout()
        .unwrap()
        .relation(
            &terminal,
            &challenges,
            P::from_u64(11),
            &batches,
            &projections,
            &y,
            commitment.as_slice().try_into().unwrap(),
            opening.as_slice().try_into().unwrap(),
            Some(akita_types::binary_source::BinaryAOperand::with_bound::<P>(
                &matrix,
                akita_algebra::ring::trinomial::q28::CENTERED_BOUND as u128,
            )),
        )
        .unwrap();
    linear.check_table(&table).unwrap();
    for segment in [3, 4] {
        let address = relation
            .layout()
            .unwrap()
            .repacking()
            .coefficient_address(segment, 0, 0, 0)
            .unwrap();
        let old = table[address];
        table[address] = old + P::from_u64(1);
        assert!(weights.check_table(&table).is_err());
        table[address] = old;
    }
    let mut changed = CarrierComponentChannel::new(1, source.commitment_bytes(), true);
    changed.next = 517;
    assert!(preparation.fold(&challenges, &changed).is_err());

    let root = proof_scope.commit_root(&mut relation, &channel).unwrap();
    assert_eq!(root.commitment_fields().unwrap().len(), 192);
    assert!(relation.witness_digits().is_err());
    assert!(proof_scope.commit_root(&mut relation, &channel).is_err());
    channel.next = 522; // component-only lifecycle fixture: no query/proof claim
    let mut root_session = proof_scope
        .begin_root_sumcheck(
            akita_types::native_root_relation::NativeRootWeights::new(
                1 << 25,
                Vec::new(),
                P::from_u64(0),
            )
            .unwrap(),
            Vec::new(),
            vec![P::from_u64(0); 25],
            P::from_u64(0),
            &channel,
        )
        .unwrap();
    channel.next = 547;
    let mut prefix_session = proof_scope
        .begin_prefix_product(
            relation.layout().unwrap(),
            &vec![[P::from_u64(0); 648]; 6],
            &[P::from_u64(0); 25],
            P::from_u64(0),
            [[P::from_u64(0); 2]; 2],
            &channel,
        )
        .unwrap();
    drop(proof_scope);
    use akita_types::native_root_relation::SelectedRootSession;
    use akita_types::native_root_relation::SumcheckKernel;
    assert!(preparation.opening_payload_bytes().is_err());
    assert!(relation.residuals().is_err());
    assert!(relation.centered_matrix().is_err());
    assert!(relation.witness_digits().is_err());
    assert!(root_session.round_polynomial(0, P::from_u64(0)).is_err());
    assert!(root_session.bind_challenge(0, P::from_u64(0)).is_err());
    assert!(root_session.finish().is_err());
    assert!(root_session.witness_evaluation().is_err());
    assert!(prefix_session.round_polynomial(0, P::from_u64(0)).is_err());
    assert!(prefix_session.bind_challenge(0, P::from_u64(0)).is_err());
    assert!(prefix_session.finish().is_err());
    assert!(prefix_session.setup_prefix_evaluation().is_err());
}
