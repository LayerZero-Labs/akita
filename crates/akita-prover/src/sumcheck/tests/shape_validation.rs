use super::super::{
    prove_eq_factored_sumcheck, prove_sumcheck, EqFactoredSumcheckKernel, InfallibleSumcheck,
    SumcheckKernel, SumcheckProverChannel, SumcheckRole, SumcheckShape,
};
use super::fixtures::{
    fixture, ConstantRoundKernel, DenseInstance, TestProverChannel, TestVerifierChannel, F,
};
use akita_error::AkitaError;
use akita_transcript::{new_prover_channel, new_verifier_channel, ProtocolSiteId, ProverChannel};
use akita_types::sumcheck::verify_eq_factored_sumcheck_rounds;
use jolt_field::{CanonicalEncoding, ExtField, Field, One, Ring, Zero};
use jolt_poly::{OmittedConstantPoly, UnivariatePoly};

#[test]
fn sumcheck_rejects_round_polynomial_that_contradicts_the_claim() {
    let (evaluations, claim) = fixture();
    let mut instance = DenseInstance {
        evaluations,
        rounds: 4,
        claim: claim + F::one(),
    };
    let mut channel = TestProverChannel {
        state: new_prover_channel(b"native-sumcheck"),
        invocation: 7,
    };
    assert!(matches!(
        prove_sumcheck(
            &mut InfallibleSumcheck(&mut instance),
            &mut channel,
            SumcheckShape::new(4, 1).unwrap(),
            7,
        ),
        Err(AkitaError::InvalidInput(_))
    ));
}

#[test]
fn eq_factored_rejects_empty_equality_point() {
    let mut verifier = TestVerifierChannel {
        state: new_verifier_channel(b"native-eq-empty", &[]),
        invocation: 12,
    };
    assert!(matches!(
        verify_eq_factored_sumcheck_rounds::<F, F, _>(
            &[],
            F::zero(),
            SumcheckShape::new(0, 1).unwrap(),
            &mut verifier,
            12,
        ),
        Err(AkitaError::InvalidSize {
            expected: 1,
            actual: 0
        })
    ));
}

#[test]
fn provers_reject_over_width_trailing_zeros_as_internal() {
    // Degree 1 allows 1 compressed coefficient, so `[c0, c1, 0]` has physical
    // compressed width 2 > 1 and must fail with `Internal` even though the
    // trailing term is zero and the round sum holds.
    let c0 = F::from_u64(3);
    let c1 = F::from_u64(5);
    let mut over_width = ConstantRoundKernel {
        degree: 1,
        claim: c0 + c0 + c1,
        poly: UnivariatePoly::new(vec![c0, c1, F::zero()]),
    };
    let mut channel = TestProverChannel {
        state: new_prover_channel(b"over-width-zero"),
        invocation: 42,
    };
    assert!(matches!(
        prove_sumcheck(
            &mut InfallibleSumcheck(&mut over_width),
            &mut channel,
            SumcheckShape::new(1, 1).unwrap(),
            42,
        ),
        Err(AkitaError::Internal(_))
    ));

    // When both the round sum and physical width fail, round-sum mismatch keeps
    // its `InvalidInput` precedence.
    let mut bad_sum_and_width = ConstantRoundKernel {
        degree: 1,
        claim: F::from_u64(999),
        poly: UnivariatePoly::new(vec![c0, c1, F::from_u64(7)]),
    };
    let mut channel = TestProverChannel {
        state: new_prover_channel(b"bad-sum-and-width"),
        invocation: 43,
    };
    assert!(matches!(
        prove_sumcheck(
            &mut InfallibleSumcheck(&mut bad_sum_and_width),
            &mut channel,
            SumcheckShape::new(1, 1).unwrap(),
            43,
        ),
        Err(AkitaError::InvalidInput(_))
    ));

    // Eq-factored over-width with trailing zero also fails as `Internal`.
    struct OverWidthEq(F);
    impl EqFactoredSumcheckKernel<F> for OverWidthEq {
        fn num_rounds(&self) -> usize {
            1
        }
        fn degree_bound(&self) -> usize {
            1
        }
        fn input_claim(&self) -> F {
            F::from_u64(13)
        }
        fn current_tau(&self) -> F {
            self.0
        }
        fn round_polynomial(
            &mut self,
            _round: usize,
            _claim: F,
        ) -> Result<OmittedConstantPoly<F>, AkitaError> {
            Ok(OmittedConstantPoly::new(vec![F::from_u64(5), F::zero()]))
        }
        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }
    let tau = F::from_u64(7);
    let mut eq_kernel = OverWidthEq(tau);
    let mut channel = TestProverChannel {
        state: new_prover_channel(b"eq-over-width-zero"),
        invocation: 44,
    };
    assert!(matches!(
        prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut eq_kernel,
            &[tau],
            &mut channel,
            SumcheckShape::new(1, 1).unwrap(),
            44,
        ),
        Err(AkitaError::Internal(_))
    ));
}

#[test]
fn prover_rejects_oversized_and_mismatched_shapes_before_touching_channel() {
    use akita_types::{MAX_SUMCHECK_DEGREE, MAX_SUMCHECK_ROUNDS};

    struct PanicProverChannel;

    impl SumcheckProverChannel<F> for PanicProverChannel {
        fn state_mut(&mut self) -> &mut ProverChannel {
            panic!("channel state_mut must not be called on invalid shape")
        }

        fn sumcheck_site(&self, _: u32, _: u32, _: SumcheckRole) -> ProtocolSiteId {
            panic!("channel sumcheck_site must not be called on invalid shape")
        }

        fn round_challenge(&mut self, _: u32, _: u32) -> Result<F, AkitaError> {
            panic!("channel round_challenge must not be called on invalid shape")
        }

        fn bind_input_claim<Base>(&mut self, _: ProtocolSiteId, _: &F) -> Result<(), AkitaError>
        where
            Base: Field + CanonicalEncoding,
            F: ExtField<Base>,
        {
            panic!("channel bind_input_claim must not be called on invalid shape")
        }

        fn exchange_round_body<Base>(
            &mut self,
            _: ProtocolSiteId,
            _: &mut [F],
        ) -> Result<(), AkitaError>
        where
            Base: Field + CanonicalEncoding,
            F: ExtField<Base>,
        {
            panic!("channel exchange_round_body must not be called on invalid shape")
        }
    }

    struct DummyStdKernel {
        rounds: usize,
        degree: usize,
    }

    impl SumcheckKernel<F> for DummyStdKernel {
        fn num_rounds(&self) -> usize {
            self.rounds
        }

        fn degree_bound(&self) -> usize {
            self.degree
        }

        fn input_claim(&self) -> F {
            F::zero()
        }

        fn round_polynomial(&mut self, _: usize, _: F) -> Result<UnivariatePoly<F>, AkitaError> {
            panic!("round_polynomial must not be called on invalid shape")
        }

        fn bind_challenge(&mut self, _: usize, _: F) -> Result<(), AkitaError> {
            panic!("bind_challenge must not be called on invalid shape")
        }

        fn finish(&mut self) -> Result<(), AkitaError> {
            panic!("finish must not be called on invalid shape")
        }
    }

    struct DummyEqKernel {
        rounds: usize,
        degree: usize,
    }

    impl EqFactoredSumcheckKernel<F> for DummyEqKernel {
        fn num_rounds(&self) -> usize {
            self.rounds
        }

        fn degree_bound(&self) -> usize {
            self.degree
        }

        fn input_claim(&self) -> F {
            F::zero()
        }

        fn current_tau(&self) -> F {
            panic!("current_tau must not be called on invalid shape")
        }

        fn round_polynomial(
            &mut self,
            _: usize,
            _: F,
        ) -> Result<OmittedConstantPoly<F>, AkitaError> {
            panic!("round_polynomial must not be called on invalid shape")
        }

        fn bind_challenge(&mut self, _: usize, _: F) -> Result<(), AkitaError> {
            panic!("bind_challenge must not be called on invalid shape")
        }

        fn finish(&mut self) -> Result<(), AkitaError> {
            panic!("finish must not be called on invalid shape")
        }
    }

    // Oversized round counts and degree bounds (including Round 2 counterexample)
    // are rejected at the public shape constructor before any channel call.
    for (rounds, degree) in [
        (usize::MAX, 1),
        (MAX_SUMCHECK_ROUNDS + 1, 1),
        (1, (isize::MAX as usize) + 1),
        (1, MAX_SUMCHECK_DEGREE + 1),
    ] {
        assert!(matches!(
            SumcheckShape::new(rounds, degree),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    let mut channel = PanicProverChannel;
    let valid_shape = SumcheckShape::new(2, 1).unwrap();
    let equality = [F::from_u64(3), F::from_u64(5)];

    for (rounds, degree) in [
        (usize::MAX, 1),
        (MAX_SUMCHECK_ROUNDS + 1, 1),
        (1, (isize::MAX as usize) + 1),
        (1, MAX_SUMCHECK_DEGREE + 1),
        (3, 1),
        (2, 2),
    ] {
        let mut std_kernel = DummyStdKernel { rounds, degree };
        assert!(matches!(
            prove_sumcheck::<F, F, _, _>(&mut std_kernel, &mut channel, valid_shape, 0),
            Err(AkitaError::InvalidSetup(_))
        ));

        let mut eq_kernel = DummyEqKernel { rounds, degree };
        assert!(matches!(
            prove_eq_factored_sumcheck::<F, F, _, _>(
                &mut eq_kernel,
                &equality,
                &mut channel,
                valid_shape,
                0,
            ),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    // Eq-factored prover rejects mismatched or empty equality points before touching the channel.
    let mut mismatched_eq = DummyEqKernel {
        rounds: 2,
        degree: 1,
    };
    assert!(matches!(
        prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut mismatched_eq,
            &[F::zero()],
            &mut channel,
            valid_shape,
            0,
        ),
        Err(AkitaError::InvalidSetup(_))
    ));

    let mut empty_eq = DummyEqKernel {
        rounds: 0,
        degree: 1,
    };
    assert!(matches!(
        prove_eq_factored_sumcheck::<F, F, _, _>(
            &mut empty_eq,
            &[],
            &mut channel,
            SumcheckShape::new(0, 1).unwrap(),
            0,
        ),
        Err(AkitaError::InvalidSize {
            expected: 1,
            actual: 0
        })
    ));
}
