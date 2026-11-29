use super::*;
use akita_params::selected_magnetar::{
    SelectedSetupContext, NORMATIVE_DESCRIPTOR_BYTES, SELECTED_SETUP_SUITE,
};
use std::sync::OnceLock;

include!("selected_reference.rs");

fn material() -> SelectedSetupMaterial {
    static MATERIAL: OnceLock<SelectedSetupMaterial> = OnceLock::new();
    MATERIAL
        .get_or_init(|| {
            SelectedSetupMaterial::new(
                SelectedSetupContext::new(
                    SELECTED_SETUP_SUITE,
                    NORMATIVE_DESCRIPTOR_BYTES,
                    [0; 32],
                )
                .unwrap()
                .register()
                .unwrap(),
            )
        })
        .clone()
}
fn kernel(witness: Vec<i8>) -> SelectedRootKernel {
    SelectedRootKernel::new(
        material(),
        witness,
        NativeRootWeights::new(
            4,
            [2, 3, 5, 7]
                .into_iter()
                .enumerate()
                .map(|(i, x)| (i, P::from_u64(x)))
                .collect(),
            -P::from_u64(2),
        )
        .unwrap(),
        vec![(2, P::from_u64(17)), (3, P::from_u64(19))],
        vec![P::from_u64(2), P::from_u64(3)],
        P::from_u64(11),
    )
    .unwrap()
}

#[test]
fn selected_root_matches_independent_integer_polynomials_and_endpoint() {
    let mut session = kernel(vec![-8, 7, 0, -1]);
    let owner = session.material().clone();
    assert!(owner.same_material(session.material()));
    assert!(session.witness_evaluation().is_err());
    let mut claim = session.input_claim();
    for (round, challenge) in [5, 7].into_iter().enumerate() {
        let polynomial = session.round_polynomial(round, claim).unwrap();
        assert_eq!(
            polynomial.coefficients(),
            ROUND_COEFFICIENTS[round].map(P::from_u128).as_slice()
        );
        assert_eq!(
            polynomial.evaluate(P::zero()) + polynomial.evaluate(P::one()),
            claim
        );
        let challenge = P::from_u64(challenge);
        claim = polynomial.evaluate(challenge);
        session.bind_challenge(round, challenge).unwrap();
    }
    session.finish().unwrap();
    assert_eq!(claim, P::from_u128(OUTPUT_CLAIM));
    assert_eq!(
        session.witness_evaluation().unwrap(),
        P::from_u128(WITNESS_ENDPOINT)
    );
    assert_eq!(session.input_claim(), -P::from_u64(2));
}

#[test]
fn selected_root_rejects_bad_progress_and_invalid_digits_do_not_prove() {
    let mut session = kernel(vec![-8, 7, 0, -1]);
    assert!(session.finish().is_err());
    assert!(session.bind_challenge(0, P::one()).is_err());
    assert!(session.round_polynomial(1, session.input_claim()).is_err());
    assert!(session.round_polynomial(0, P::zero()).is_err());
    let claim = session.input_claim();
    session.round_polynomial(0, claim).unwrap();
    assert!(session.round_polynomial(0, claim).is_err());
    session.bind_challenge(0, P::one()).unwrap();
    assert!(session.bind_challenge(0, P::one()).is_err());
    assert!(session.witness_evaluation().is_err());
    for witness in [
        vec![-9, 7, 0, -1],
        vec![-8, 8, 0, -1],
        vec![-8, 7, -5, -1],
        vec![-8, 7, 4, -1],
    ] {
        let mut invalid = SelectedRootKernel::new(
            material(),
            witness,
            NativeRootWeights::new(4, Vec::new(), P::zero()).unwrap(),
            Vec::new(),
            vec![P::from_u64(2), P::from_u64(3)],
            P::from_u64(11),
        )
        .unwrap();
        let claim = invalid.input_claim();
        // Round0 checks both actual endpoints rather than manufacturing one
        // from a false incoming claim. This remains a prover rejection.
        assert!(invalid.round_polynomial(0, claim).is_err());
    }
}

#[test]
fn zero_extension_keeps_the_full_frozen_root_domain_and_capability() {
    let owner = material();
    let mut session = SelectedRootKernel::new(
        owner.clone(),
        Vec::new(),
        NativeRootWeights::new(1 << 25, Vec::new(), P::zero()).unwrap(),
        Vec::new(),
        vec![P::from_u64(3); 25],
        P::from_u64(11),
    )
    .unwrap();
    assert_eq!(session.num_rounds(), 25);
    assert_eq!(session.degree_bound(), 18);
    for round in 0..25 {
        let polynomial = session.round_polynomial(round, P::zero()).unwrap();
        assert!(polynomial.coefficients().iter().all(|v| v.is_zero()));
        session.bind_challenge(round, P::from_u64(7)).unwrap();
    }
    session.finish().unwrap();
    assert_eq!(session.witness_evaluation().unwrap(), P::zero());
    assert!(owner.same_material(session.material()));
    let separate_owner = SelectedSetupMaterial::new(owner.registration().clone());
    assert!(!separate_owner.same_material(session.material()));
}

/// Plain small-domain enumeration using only the unchanged mathematical
/// integrand. This is an arithmetic oracle, not an authenticated PCS session.
fn enumerated_round(
    witness: &[P],
    linear: &[P],
    negative: &[P],
    tau: &[P],
    prefix: P,
    batch: P,
) -> [P; 19] {
    use akita_types::native_root_relation::selected_root_integrand;
    std::array::from_fn(|integer| {
        let x = P::from_u64(integer as u64);
        let mut total = P::zero();
        for pair in 0..witness.len() / 2 {
            let left = 2 * pair;
            let affine = |values: &[P]| (P::one() - x) * values[left] + x * values[left + 1];
            let tail = tau[1..].iter().enumerate().fold(P::one(), |v, (bit, &r)| {
                v * if pair >> bit & 1 == 0 {
                    P::one() - r
                } else {
                    r
                }
            });
            let eq = prefix * tail * ((P::one() - tau[0]) * (P::one() - x) + tau[0] * x);
            let other = if witness.len() == 2 {
                x
            } else if pair >= witness.len() / 4 {
                P::one()
            } else {
                P::zero()
            };
            total += selected_root_integrand(
                affine(witness),
                affine(linear),
                affine(negative),
                eq,
                other,
                batch,
            );
        }
        total
    })
}
fn oracle_bind(values: &mut Vec<P>, challenge: P) {
    *values = values
        .chunks_exact(2)
        .map(|v| (P::one() - challenge) * v[0] + challenge * v[1])
        .collect();
}

#[test]
fn optimized_rounds_match_independent_full_domain_enumeration() {
    use akita_types::native_root_relation::selected_root_integrand;
    for case in 0usize..24 {
        let rounds = 1 + case % 7;
        let size = 1usize << rounds;
        let live = if case % 3 == 0 {
            size.saturating_sub(3)
        } else {
            size
        };
        let digits = (0..live)
            .map(|i| {
                if i < size / 2 {
                    ((11 * i + case) % 16) as i8 - 8
                } else {
                    ((5 * i + case) % 8) as i8 - 4
                }
            })
            .collect::<Vec<_>>();
        let mut witness = (0..size)
            .map(|i| P::from_i64(i64::from(digits.get(i).copied().unwrap_or(0))))
            .collect::<Vec<_>>();
        let mut linear = (0..size)
            .map(|i| P::from_u64((17 * i + 3) as u64))
            .collect::<Vec<_>>();
        let mut negative = (0..size)
            .map(|i| P::from_i64((i % 5) as i64 - 2))
            .collect::<Vec<_>>();
        let tau = (0..rounds)
            .map(|i| P::from_u64(((case + i) % 5) as u64))
            .collect::<Vec<_>>();
        let batch = if case % 4 == 0 {
            P::zero()
        } else {
            P::from_u64((case + 7) as u64)
        };
        let initial = enumerated_round(&witness, &linear, &negative, &tau, P::one(), batch);
        let claim = initial[0] + initial[1];
        let mut session = SelectedRootKernel::new(
            material(),
            digits,
            NativeRootWeights::new(size, linear.iter().copied().enumerate().collect(), claim)
                .unwrap(),
            negative.iter().copied().enumerate().collect(),
            tau.clone(),
            batch,
        )
        .unwrap();
        let mut prefix = P::one();
        let mut last = P::zero();
        for round in 0..rounds {
            // Post-bind field values are deliberately unrestricted. Supply
            // their TRUE enumerated claim; no honest-digit assumption enters.
            if round == 1 && case % 2 == 0 {
                for (i, w) in witness.iter_mut().enumerate() {
                    *w = P::from_u128(u128::MAX - (431 + 97 * i + case) as u128);
                }
                session.witness = Witness::Bound(witness.clone());
            }
            let expected =
                enumerated_round(&witness, &linear, &negative, &tau[round..], prefix, batch);
            let true_claim = expected[0] + expected[1];
            session.claim = true_claim;
            let actual = session.round_polynomial(round, true_claim).unwrap();
            assert_eq!(actual.coefficients().len(), 19);
            assert_eq!(
                actual.coefficients(),
                UnivariatePoly::from_evals(&expected).coefficients(),
                "case{case} round{round}"
            );
            for (i, &value) in expected.iter().enumerate() {
                assert_eq!(actual.evaluate(P::from_u64(i as u64)), value);
            }
            last = match (case + round) % 5 {
                0 => P::zero(),
                1 => P::one(),
                2 => -P::one(),
                _ => P::from_u128(u128::MAX - 911),
            };
            session.bind_challenge(round, last).unwrap();
            assert_eq!(
                session.claim,
                UnivariatePoly::from_evals(&expected).evaluate(last)
            );
            oracle_bind(&mut witness, last);
            oracle_bind(&mut linear, last);
            oracle_bind(&mut negative, last);
            for (i, &value) in witness.iter().enumerate() {
                assert_eq!(session.witness.get(i), value);
            }
            if linear.len() > 1 {
                for left in (0..linear.len()).step_by(2) {
                    assert_eq!(
                        session.linear.pair(left).unwrap(),
                        (linear[left], linear[left + 1])
                    );
                    assert_eq!(
                        session.negative_binary.pair(left).unwrap(),
                        (negative[left], negative[left + 1])
                    );
                }
            }
            prefix *= (P::one() - tau[round]) * (P::one() - last) + tau[round] * last;
        }
        session.finish().unwrap();
        assert_eq!(session.witness_evaluation().unwrap(), witness[0]);
        assert_eq!(
            session.claim,
            selected_root_integrand(witness[0], linear[0], negative[0], prefix, last, batch)
        );
    }
}

#[test]
fn class_fallback_and_zero_factors_keep_the_actual_relation() {
    for digits in [
        vec![i8::MIN, 7, 0, -1],
        vec![-8, i8::MAX, 4, -5],
        vec![0, 0, 0, 0],
    ] {
        for batch in [P::zero(), P::one(), P::from_u64(29)] {
            let size = 4;
            let witness = digits
                .iter()
                .map(|&v| P::from_i64(i64::from(v)))
                .collect::<Vec<_>>();
            let linear = vec![P::from_u64(3); size];
            let negative = vec![P::from_u64(5); size];
            let tau = vec![P::zero(), P::one()];
            let expected = enumerated_round(&witness, &linear, &negative, &tau, P::one(), batch);
            let claim = expected[0] + expected[1];
            let mut session = SelectedRootKernel::new(
                material(),
                digits.clone(),
                NativeRootWeights::new(size, linear.iter().copied().enumerate().collect(), claim)
                    .unwrap(),
                negative.iter().copied().enumerate().collect(),
                tau,
                batch,
            )
            .unwrap();
            let actual = session.round_polynomial(0, claim).unwrap();
            assert_eq!(
                actual.coefficients(),
                UnivariatePoly::from_evals(&expected).coefficients()
            );
        }
    }
}

#[test]
#[cfg(feature = "parallel")]
fn selected_root_messages_are_identical_at_one_two_and_max_workers() {
    let max = std::thread::available_parallelism().map_or(1, usize::from);
    eprintln!("selected-root-thread-determinism:workers=1,2,{max};all19coefficients-and-terminal");
    let run = |threads, fallback| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let size = 1usize << 12;
                let mut digits = (0..size - 3)
                    .map(|i| {
                        if i < size / 2 {
                            (i % 16) as i8 - 8
                        } else {
                            (i % 8) as i8 - 4
                        }
                    })
                    .collect::<Vec<_>>();
                if fallback {
                    digits[37] = i8::MIN;
                }
                let witness = (0..size)
                    .map(|i| P::from_i64(i64::from(digits.get(i).copied().unwrap_or(0))))
                    .collect::<Vec<_>>();
                let linear = (0..size)
                    .map(|i| P::from_u64((3 * i + 17) as u64))
                    .collect::<Vec<_>>();
                let negative = (0..size)
                    .map(|i| {
                        if fallback {
                            P::from_i64((i % 5) as i64 - 2)
                        } else {
                            P::zero()
                        }
                    })
                    .collect::<Vec<_>>();
                let tau = vec![P::from_u64(3); 12];
                let batch = P::from_u64(17);
                let expected =
                    enumerated_round(&witness, &linear, &negative, &tau, P::one(), batch);
                let claim = expected[0] + expected[1];
                let mut kernel = SelectedRootKernel::new(
                    material(),
                    digits,
                    NativeRootWeights::new(size, linear.into_iter().enumerate().collect(), claim)
                        .unwrap(),
                    negative.into_iter().enumerate().collect(),
                    tau,
                    batch,
                )
                .unwrap();
                let mut output = Vec::new();
                for round in 0..12 {
                    let polynomial = kernel.round_polynomial(round, kernel.claim).unwrap();
                    output.push(polynomial.coefficients().to_vec());
                    kernel
                        .bind_challenge(round, P::from_u64((round + 2) as u64))
                        .unwrap();
                }
                kernel.finish().unwrap();
                (output, kernel.witness_evaluation().unwrap())
            })
    };
    // The fallback case uses its true arithmetic sum as hint. It tests exact
    // field reduction across workers, and does not admit invalid PCS digits.
    for fallback in [false, true] {
        let reference = run(1, fallback);
        assert_eq!(run(2, fallback), reference);
        assert_eq!(run(max, fallback), reference);
    }
}

#[test]
fn malformed_domains_and_false_initial_hints_fail_without_a_pending_message() {
    assert!(NativeRootWeights::<P>::new(3, Vec::new(), P::zero()).is_err());
    for (size, witness, point) in [
        (1, vec![0], Vec::new()),
        (1 << 26, Vec::new(), vec![P::one(); 26]),
        (4, vec![0; 5], vec![P::one(); 2]),
        (4, vec![0], vec![P::one()]),
    ] {
        assert!(SelectedRootKernel::new(
            material(),
            witness,
            NativeRootWeights::new(size, Vec::new(), P::zero()).unwrap(),
            Vec::new(),
            point,
            P::one(),
        )
        .is_err());
    }
    for witness in [Vec::new(), vec![-8, 7, 0, -1]] {
        let mut invalid = SelectedRootKernel::new(
            material(),
            witness,
            NativeRootWeights::new(4, Vec::new(), P::one()).unwrap(),
            Vec::new(),
            vec![P::zero(), P::one()],
            P::one(),
        )
        .unwrap();
        assert!(matches!(
            invalid.round_polynomial(0, P::one()),
            Err(AkitaError::InvalidProof)
        ));
        assert!(invalid.pending.is_none());
        assert_eq!(invalid.next_round, 0);
        assert!(invalid.bind_challenge(0, P::one()).is_err());
    }
}

#[test]
fn aborting_a_pending_kernel_does_not_retain_or_change_another_copy() {
    // Private arithmetic lifetime test. Actual authenticated lease rejection is
    // separately exercised by the unchanged selected_q28_route/root_lifetime.
    let mut first = kernel(vec![-8, 7, 0, -1]);
    let expected = first.round_polynomial(0, first.input_claim()).unwrap();
    drop(first);
    let mut second = kernel(vec![-8, 7, 0, -1]);
    let actual = second.round_polynomial(0, second.input_claim()).unwrap();
    assert_eq!(actual.coefficients(), expected.coefficients());
    second.bind_challenge(0, P::zero()).unwrap();
    second.round_polynomial(1, second.claim).unwrap();
    second.bind_challenge(1, P::one()).unwrap();
    second.finish().unwrap();
}

#[path = "selected/measurements.rs"]
mod measurements;

#[path = "selected/compact_tests.rs"]
mod compact_tests;
