use super::super::{
    prove_eq_factored_sumcheck, prove_sumcheck, EqFactoredSumcheckInstanceProver,
    EqFactoredSumcheckKernel, InfallibleEqFactoredSumcheck, InfallibleSumcheck, SumcheckKernel,
    SumcheckProverChannel, SumcheckRole, SumcheckShape,
};
use super::fixtures::{
    ConstantRoundKernel, EditingChannel, OneRoundEq, TestProverChannel, TestVerifierChannel, F,
};
use akita_error::AkitaError;
use akita_transcript::{
    new_prover_channel, new_verifier_channel, ProtocolSiteId, ProverChannel, SITE_FAMILY_SUMCHECK,
};
use akita_types::sumcheck::{
    verify_eq_factored_sumcheck_rounds, verify_sumcheck, verify_sumcheck_rounds,
    SumcheckInstanceVerifier,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, Ring, Zero};
use jolt_poly::{eval_round_wire, OmittedConstantPoly, UnivariatePoly, WireFormat};

struct ZeroOracleVerifier {
    degree: usize,
}

impl SumcheckInstanceVerifier<F> for ZeroOracleVerifier {
    fn num_rounds(&self) -> usize {
        1
    }

    fn degree_bound(&self) -> usize {
        self.degree
    }

    fn input_claim(&self) -> F {
        F::zero()
    }

    fn expected_output_claim(&self, _challenges: &[F]) -> Result<F, AkitaError> {
        Ok(F::zero())
    }
}

#[test]
fn standard_prover_supports_univariate_poly_zero() {
    for degree in [1, 2] {
        let shape = SumcheckShape::new(1, degree).unwrap();

        let mut empty_kernel = ConstantRoundKernel {
            degree,
            claim: F::zero(),
            poly: UnivariatePoly::zero(),
        };
        let mut empty_channel = TestProverChannel {
            state: new_prover_channel(b"zero-round-poly"),
            invocation: 41,
        };
        let (empty_challenges, empty_claim) = prove_sumcheck(
            &mut InfallibleSumcheck(&mut empty_kernel),
            &mut empty_channel,
            shape,
            41,
        )
        .unwrap();
        let empty_proof = empty_channel.state.narg_string().to_vec();

        let mut explicit_kernel = ConstantRoundKernel {
            degree,
            claim: F::zero(),
            poly: UnivariatePoly::new(vec![F::zero()]),
        };
        let mut explicit_channel = TestProverChannel {
            state: new_prover_channel(b"zero-round-poly"),
            invocation: 41,
        };
        let (explicit_challenges, explicit_claim) = prove_sumcheck(
            &mut InfallibleSumcheck(&mut explicit_kernel),
            &mut explicit_channel,
            shape,
            41,
        )
        .unwrap();
        let explicit_proof = explicit_channel.state.narg_string().to_vec();

        assert_eq!(empty_proof, explicit_proof);
        assert_eq!(empty_challenges, explicit_challenges);
        assert_eq!(empty_claim, F::zero());
        assert_eq!(explicit_claim, F::zero());

        let verifier_instance = ZeroOracleVerifier { degree };
        let mut verifier = TestVerifierChannel {
            state: new_verifier_channel(b"zero-round-poly", &empty_proof),
            invocation: 41,
        };
        let replayed = verify_sumcheck(&verifier_instance, &mut verifier, shape, 41).unwrap();
        assert_eq!(replayed, empty_challenges);
        assert!(verifier.state.check_eof().is_ok());
    }
}

#[test]
fn prover_drivers_preserve_in_place_channel_edits() {
    // Standard: edited wire must govern the next claim and match verifier replay.
    let delta = F::from_u64(9);
    let c0 = F::from_u64(4);
    let c1 = F::from_u64(6);
    let input_claim = c0 + c0 + c1;
    let mut std_kernel = ConstantRoundKernel {
        degree: 1,
        claim: input_claim,
        poly: UnivariatePoly::new(vec![c0, c1]),
    };
    let mut editing = EditingChannel {
        state: new_prover_channel(b"editing-standard"),
        invocation: 50,
        delta,
    };
    let shape = SumcheckShape::new(1, 1).unwrap();
    let (prover_challenges, prover_output) = prove_sumcheck(
        &mut InfallibleSumcheck(&mut std_kernel),
        &mut editing,
        shape,
        50,
    )
    .unwrap();
    let proof = editing.state.narg_string().to_vec();
    let mut verifier = TestVerifierChannel {
        state: new_verifier_channel(b"editing-standard", &proof),
        invocation: 50,
    };
    let replay = verify_sumcheck_rounds::<F, F, _>(&mut verifier, 50, input_claim, shape).unwrap();
    assert_eq!(replay.challenges, prover_challenges);
    assert_eq!(replay.output_claim, prover_output);
    let unedited = eval_round_wire(
        WireFormat::Compressed,
        &[c0],
        input_claim,
        prover_challenges[0],
    );
    assert_ne!(prover_output, unedited);

    // Eq-factored: edited wire must govern the next claim and match verifier replay.
    let tau = F::from_u64(7);
    let coeffs = vec![F::from_u64(3), F::from_u64(5), F::from_u64(11)];
    let mut eq_instance = OneRoundEq::new(tau, coeffs.clone());
    let eq_claim = eq_instance.claim();
    let eq_shape = SumcheckShape::new(1, eq_instance.degree_bound()).unwrap();
    let mut editing_eq = EditingChannel {
        state: new_prover_channel(b"editing-eq"),
        invocation: 51,
        delta,
    };
    let (eq_challenges, eq_output) = prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut InfallibleEqFactoredSumcheck(&mut eq_instance),
        &[tau],
        &mut editing_eq,
        eq_shape,
        51,
    )
    .unwrap();
    let eq_proof = editing_eq.state.narg_string().to_vec();
    let mut eq_verifier = TestVerifierChannel {
        state: new_verifier_channel(b"editing-eq", &eq_proof),
        invocation: 51,
    };
    let eq_replay = verify_eq_factored_sumcheck_rounds::<F, F, _>(
        &[tau],
        eq_claim,
        eq_shape,
        &mut eq_verifier,
        51,
    )
    .unwrap();
    assert_eq!(eq_replay.challenges, eq_challenges);
    assert_eq!(eq_replay.output_claim, eq_output);
    let unedited_eq = eval_round_wire(
        WireFormat::EqFactored { tau },
        &coeffs[1..],
        eq_claim,
        eq_challenges[0],
    );
    assert_ne!(eq_output, unedited_eq);
}

#[test]
fn prover_drivers_reuse_kernel_wire_buffer_without_reallocation() {
    struct PointerSpyChannel {
        state: ProverChannel,
        seen_ptrs: Vec<usize>,
        seen_lens: Vec<usize>,
        challenges: Vec<F>,
    }

    impl SumcheckProverChannel<F> for PointerSpyChannel {
        fn state_mut(&mut self) -> &mut ProverChannel {
            &mut self.state
        }

        fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
            ProtocolSiteId {
                family: SITE_FAMILY_SUMCHECK,
                invocation,
                round,
                detail: role as u32,
                ..ProtocolSiteId::default()
            }
        }

        fn bind_input_claim<Base>(
            &mut self,
            _site: ProtocolSiteId,
            _claim: &F,
        ) -> Result<(), AkitaError>
        where
            Base: Field + CanonicalEncoding,
            F: ExtField<Base>,
        {
            Ok(())
        }

        fn exchange_round_body<Base>(
            &mut self,
            _site: ProtocolSiteId,
            coefficients: &mut [F],
        ) -> Result<(), AkitaError>
        where
            Base: Field + CanonicalEncoding,
            F: ExtField<Base>,
        {
            self.seen_ptrs.push(coefficients.as_ptr() as usize);
            self.seen_lens.push(coefficients.len());
            Ok(())
        }

        fn round_challenge(&mut self, _invocation: u32, round: u32) -> Result<F, AkitaError> {
            self.challenges
                .get(round as usize)
                .copied()
                .ok_or(AkitaError::InvalidProof)
        }
    }

    // Standard multi-round fixed-width kernel: `[c0, c1, c2]` -> compressed in place `[c0, c2]`.
    struct TrackingStdKernel {
        emitted_ptrs: Vec<usize>,
    }

    impl SumcheckKernel<F> for TrackingStdKernel {
        fn num_rounds(&self) -> usize {
            3
        }
        fn degree_bound(&self) -> usize {
            2
        }
        fn input_claim(&self) -> F {
            F::from_u64(19)
        }
        fn round_polynomial(
            &mut self,
            round: usize,
            claim: F,
        ) -> Result<UnivariatePoly<F>, AkitaError> {
            let c0 = F::from_u64(round as u64 + 2);
            let c2 = F::from_u64(round as u64 + 5);
            let c1 = claim - c0 - c0 - c2;
            let coeffs = vec![c0, c1, c2];
            self.emitted_ptrs.push(coeffs.as_ptr() as usize);
            Ok(UnivariatePoly::new(coeffs))
        }
        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

    let mut std_kernel = TrackingStdKernel {
        emitted_ptrs: Vec::new(),
    };
    let mut std_spy = PointerSpyChannel {
        state: new_prover_channel(b"ptr-spy-std"),
        seen_ptrs: Vec::new(),
        seen_lens: Vec::new(),
        challenges: vec![F::from_u64(3), F::from_u64(7), F::from_u64(11)],
    };
    prove_sumcheck(
        &mut std_kernel,
        &mut std_spy,
        SumcheckShape::new(3, 2).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(std_spy.seen_ptrs, std_kernel.emitted_ptrs);
    assert_eq!(std_spy.seen_lens, vec![2, 2, 2]);

    // Eq-factored multi-round fixed-width kernel: `[q1, q2]` consumed in place.
    struct TrackingEqKernel {
        equality: [F; 3],
        round: usize,
        emitted_ptrs: Vec<usize>,
    }

    impl EqFactoredSumcheckKernel<F> for TrackingEqKernel {
        fn num_rounds(&self) -> usize {
            3
        }
        fn degree_bound(&self) -> usize {
            2
        }
        fn input_claim(&self) -> F {
            F::from_u64(29)
        }
        fn current_tau(&self) -> F {
            self.equality[self.round]
        }
        fn round_polynomial(
            &mut self,
            round: usize,
            _claim: F,
        ) -> Result<OmittedConstantPoly<F>, AkitaError> {
            let coeffs = vec![F::from_u64(round as u64 + 3), F::from_u64(round as u64 + 7)];
            self.emitted_ptrs.push(coeffs.as_ptr() as usize);
            Ok(OmittedConstantPoly::new(coeffs))
        }
        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            self.round += 1;
            Ok(())
        }
        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

    let equality = [F::from_u64(2), F::from_u64(5), F::from_u64(13)];
    let mut eq_kernel = TrackingEqKernel {
        equality,
        round: 0,
        emitted_ptrs: Vec::new(),
    };
    let mut eq_spy = PointerSpyChannel {
        state: new_prover_channel(b"ptr-spy-eq"),
        seen_ptrs: Vec::new(),
        seen_lens: Vec::new(),
        challenges: vec![F::from_u64(3), F::from_u64(7), F::from_u64(11)],
    };
    prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut eq_kernel,
        &equality,
        &mut eq_spy,
        SumcheckShape::new(3, 2).unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(eq_spy.seen_ptrs, eq_kernel.emitted_ptrs);
    assert_eq!(eq_spy.seen_lens, vec![2, 2, 2]);
}

#[test]
fn prover_short_output_padding_preserves_in_place_channel_edits() {
    // Standard empty polynomial (`UnivariatePoly::zero()`, capacity 0 < degree 3)
    // exercises the reusable padding buffer and preserves channel edits.
    let delta = F::from_u64(13);
    let shape = SumcheckShape::new(1, 3).unwrap();
    let mut std_kernel = ConstantRoundKernel {
        degree: 3,
        claim: F::zero(),
        poly: UnivariatePoly::zero(),
    };
    let mut editing = EditingChannel {
        state: new_prover_channel(b"editing-short-std"),
        invocation: 60,
        delta,
    };
    let (std_challenges, std_output) = prove_sumcheck(
        &mut InfallibleSumcheck(&mut std_kernel),
        &mut editing,
        shape,
        60,
    )
    .unwrap();
    let std_proof = editing.state.narg_string().to_vec();
    let mut std_verifier = TestVerifierChannel {
        state: new_verifier_channel(b"editing-short-std", &std_proof),
        invocation: 60,
    };
    let std_replay =
        verify_sumcheck_rounds::<F, F, _>(&mut std_verifier, 60, F::zero(), shape).unwrap();
    assert_eq!(std_replay.challenges, std_challenges);
    assert_eq!(std_replay.output_claim, std_output);
    assert_ne!(std_output, F::zero());

    // Eq-factored empty polynomial (`OmittedConstantPoly::new(vec![])`, capacity 0 < degree 3)
    // exercises the reusable padding buffer and preserves channel edits.
    struct EmptyEqKernel {
        tau: F,
        claim: F,
    }

    impl EqFactoredSumcheckKernel<F> for EmptyEqKernel {
        fn num_rounds(&self) -> usize {
            1
        }
        fn degree_bound(&self) -> usize {
            3
        }
        fn input_claim(&self) -> F {
            self.claim
        }
        fn current_tau(&self) -> F {
            self.tau
        }
        fn round_polynomial(
            &mut self,
            _round: usize,
            _claim: F,
        ) -> Result<OmittedConstantPoly<F>, AkitaError> {
            Ok(OmittedConstantPoly::new(Vec::new()))
        }
        fn bind_challenge(&mut self, _round: usize, _challenge: F) -> Result<(), AkitaError> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), AkitaError> {
            Ok(())
        }
    }

    let tau = F::from_u64(5);
    let eq_claim = F::from_u64(17);
    let mut eq_kernel = EmptyEqKernel {
        tau,
        claim: eq_claim,
    };
    let mut editing_eq = EditingChannel {
        state: new_prover_channel(b"editing-short-eq"),
        invocation: 61,
        delta,
    };
    let (eq_challenges, eq_output) = prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut eq_kernel,
        &[tau],
        &mut editing_eq,
        shape,
        61,
    )
    .unwrap();
    let eq_proof = editing_eq.state.narg_string().to_vec();
    let mut eq_verifier = TestVerifierChannel {
        state: new_verifier_channel(b"editing-short-eq", &eq_proof),
        invocation: 61,
    };
    let eq_replay = verify_eq_factored_sumcheck_rounds::<F, F, _>(
        &[tau],
        eq_claim,
        shape,
        &mut eq_verifier,
        61,
    )
    .unwrap();
    assert_eq!(eq_replay.challenges, eq_challenges);
    assert_eq!(eq_replay.output_claim, eq_output);
    let unedited_eq = eval_round_wire(
        WireFormat::EqFactored { tau },
        &[F::zero(), F::zero(), F::zero()],
        eq_claim,
        eq_challenges[0],
    );
    assert_ne!(eq_output, unedited_eq);
}
