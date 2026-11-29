//! Compact storage versus full logical-domain enumeration, not PCS admission.
use super::*;
use akita_types::native_root_relation::selected_root_integrand;

#[test]
fn short_prefixes_match_all_rounds_through_profile_to_dense_transition() {
    let rounds = 10;
    let size = 1usize << rounds;
    for (case, live) in [1, 5, 37, size / 2 + 1].into_iter().enumerate() {
        let mut digits = (0..live)
            .map(|i| {
                if i < size / 2 {
                    ((11 * i + case) % 16) as i8 - 8
                } else {
                    ((5 * i + case) % 8) as i8 - 4
                }
            })
            .collect::<Vec<_>>();
        if live > size / 2 {
            digits[size / 2 - 1] = 7;
            digits[size / 2] = 3;
        }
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
            .map(|i| {
                if case == 3 {
                    P::from_u64(3)
                } else {
                    P::from_u64(((i + case) % 7) as u64)
                }
            })
            .collect::<Vec<_>>();
        let batch = if case == 0 {
            P::zero()
        } else {
            P::from_u64(29)
        };
        let initial = enumerated_round(&witness, &linear, &negative, &tau, P::one(), batch);
        let claim = initial[0] + initial[1];
        let mut kernel = SelectedRootKernel::new(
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
            let expected =
                enumerated_round(&witness, &linear, &negative, &tau[round..], prefix, batch);
            assert_eq!(kernel.claim, expected[0] + expected[1]);
            let polynomial = kernel.round_polynomial(round, kernel.claim).unwrap();
            let reference = UnivariatePoly::from_evals(&expected);
            assert_eq!(polynomial.coefficients().len(), 19);
            assert_eq!(
                polynomial.coefficients(),
                reference.coefficients(),
                "live{live} round{round}"
            );
            for (node, &value) in expected.iter().enumerate() {
                assert_eq!(polynomial.evaluate(P::from_u64(node as u64)), value);
            }
            last = match case {
                0 if round == 0 => P::zero(),
                0 if round == 1 => P::one(),
                2 if round % 3 == 0 => -P::one(),
                2 => P::from_u128(u128::MAX - 911),
                _ => P::from_u64((round + 3) as u64),
            };
            kernel.bind_challenge(round, last).unwrap();
            assert_eq!(kernel.claim, reference.evaluate(last));
            oracle_bind(&mut witness, last);
            oracle_bind(&mut linear, last);
            oracle_bind(&mut negative, last);
            for (index, &value) in witness.iter().enumerate() {
                assert_eq!(kernel.witness.get(index), value);
            }
            if linear.len() > 1 {
                for left in (0..linear.len()).step_by(2) {
                    assert_eq!(
                        kernel.linear.pair(left).unwrap(),
                        (linear[left], linear[left + 1])
                    );
                    assert_eq!(
                        kernel.negative_binary.pair(left).unwrap(),
                        (negative[left], negative[left + 1])
                    );
                }
            }
            if round >= 7 {
                assert!(matches!(&kernel.linear, Weights::Dense(_)));
                assert!(matches!(&kernel.negative_binary, Weights::Dense(_)));
            }
            prefix *= (P::one() - tau[round]) * (P::one() - last) + tau[round] * last;
        }
        kernel.finish().unwrap();
        assert_eq!(kernel.witness_evaluation().unwrap(), witness[0]);
        assert_eq!(
            kernel.claim,
            selected_root_integrand(witness[0], linear[0], negative[0], prefix, last, batch)
        );
        eprintln!("selected-root-short-prefix:domain={size};live={live};rounds={rounds};all19-and-every-bind-terminal");
    }
}
