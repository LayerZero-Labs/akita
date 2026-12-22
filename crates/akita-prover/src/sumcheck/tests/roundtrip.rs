use super::super::{
    prove_eq_factored_sumcheck, prove_sumcheck, EqFactoredSumcheckInstanceProver,
    InfallibleEqFactoredSumcheck, InfallibleSumcheck, SumcheckProverChannel, SumcheckRole,
    SumcheckShape,
};
use super::fixtures::{
    fixture, DenseInstance, OneRoundEq, TestProverChannel, TestVerifierChannel, F,
};
use akita_algebra::{gruen_split_eq, GruenSplitEqPolynomial};
use akita_error::AkitaError;
use akita_transcript::{
    new_prover_channel, new_verifier_channel, send_field_group, ProtocolSiteId, ProverChannel,
    VerifierChannel, SITE_FAMILY_SUMCHECK,
};
use akita_types::sumcheck::{
    verify_eq_factored_sumcheck, verify_sumcheck, SumcheckVerifierChannel,
};
use jolt_field::{CanonicalBytes, Field, One, Ring, Zero};
use jolt_poly::OmittedConstantPoly;

struct FixedProverChannel {
    state: ProverChannel,
    challenges: Vec<F>,
}

impl SumcheckProverChannel<F> for FixedProverChannel {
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

    fn round_challenge(&mut self, _invocation: u32, round: u32) -> Result<F, AkitaError> {
        self.challenges
            .get(round as usize)
            .copied()
            .ok_or(AkitaError::InvalidProof)
    }
}

struct FixedVerifierChannel<'proof> {
    state: VerifierChannel<'proof>,
    challenges: Vec<F>,
}

impl<'proof> SumcheckVerifierChannel<'proof, F> for FixedVerifierChannel<'proof> {
    fn state_mut(&mut self) -> &mut VerifierChannel<'proof> {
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

    fn round_challenge(&mut self, _invocation: u32, round: u32) -> Result<F, AkitaError> {
        self.challenges
            .get(round as usize)
            .copied()
            .ok_or(AkitaError::InvalidProof)
    }
}

struct TwoRoundEq {
    equality: [F; 2],
    split: GruenSplitEqPolynomial<F>,
    coefficients: [F; 4],
    first_challenge: Option<F>,
}

impl TwoRoundEq {
    fn new(equality: [F; 2], coefficients: [F; 4]) -> Self {
        Self {
            equality,
            split: gruen_split_eq(&equality, None).unwrap(),
            coefficients,
            first_challenge: None,
        }
    }

    fn evaluate(&self, x: F, y: F) -> F {
        let [a, b, c, d] = self.coefficients;
        a + b * x + c * y + d * x * y
    }
}

impl EqFactoredSumcheckInstanceProver<F> for TwoRoundEq {
    fn num_rounds(&self) -> usize {
        2
    }

    fn degree_bound(&self) -> usize {
        1
    }

    fn input_claim(&self) -> F {
        self.evaluate(self.equality[0], self.equality[1])
    }

    fn current_tau(&self) -> F {
        self.split.round().unwrap().coordinate()
    }

    fn compute_round_eq_factored(&mut self, round: usize, _claim: F) -> OmittedConstantPoly<F> {
        let [a, b, c, d] = self.coefficients;
        let coefficients = if round == 0 {
            vec![a + c * self.equality[1], b + d * self.equality[1]]
        } else {
            let first = self.first_challenge.unwrap();
            vec![a + b * first, c + d * first]
        };
        OmittedConstantPoly::from_q_coefficients(coefficients)
    }

    fn ingest_challenge(&mut self, round: usize, challenge: F) {
        if round == 0 {
            self.first_challenge = Some(challenge);
        }
        self.split.round_mut().unwrap().bind(challenge);
    }
}

#[test]
fn sumcheck_roundtrip_consumes_the_argument() {
    let (evaluations, claim) = fixture();
    let mut prover_instance = DenseInstance {
        evaluations: evaluations.clone(),
        rounds: 4,
        claim,
    };
    let mut prover = TestProverChannel {
        state: new_prover_channel(b"native-sumcheck"),
        invocation: 7,
    };
    let shape = SumcheckShape::new(4, 1).unwrap();
    let (prover_point, _) = prove_sumcheck(
        &mut InfallibleSumcheck(&mut prover_instance),
        &mut prover,
        shape,
        7,
    )
    .unwrap();
    let proof = prover.state.narg_string().to_vec();

    let verifier_instance = DenseInstance {
        evaluations,
        rounds: 4,
        claim,
    };
    let mut verifier = TestVerifierChannel {
        state: new_verifier_channel(b"native-sumcheck", &proof),
        invocation: 7,
    };
    let verifier_point = verify_sumcheck(&verifier_instance, &mut verifier, shape, 7).unwrap();
    assert_eq!(verifier_point, prover_point);
    assert!(verifier.state.check_eof().is_ok());
}

#[test]
fn sumcheck_rejects_truncation() {
    let (evaluations, claim) = fixture();
    let mut prover_instance = DenseInstance {
        evaluations: evaluations.clone(),
        rounds: 4,
        claim,
    };
    let mut prover = TestProverChannel {
        state: new_prover_channel(b"native-sumcheck"),
        invocation: 7,
    };
    let shape = SumcheckShape::new(4, 1).unwrap();
    prove_sumcheck(
        &mut InfallibleSumcheck(&mut prover_instance),
        &mut prover,
        shape,
        7,
    )
    .unwrap();
    let proof = prover.state.narg_string();
    let verifier_instance = DenseInstance {
        evaluations,
        rounds: 4,
        claim,
    };

    let mut truncated = TestVerifierChannel {
        state: new_verifier_channel(b"native-sumcheck", &proof[..proof.len() - 1]),
        invocation: 7,
    };
    assert_eq!(
        verify_sumcheck(&verifier_instance, &mut truncated, shape, 7),
        Err(AkitaError::InvalidProof)
    );
}

#[test]
fn eq_factored_sumcheck_roundtrip() {
    let tau = F::from_u64(7);
    let coefficients = vec![F::from_u64(3), F::from_u64(5), F::from_u64(11)];
    let mut instance = OneRoundEq::new(tau, coefficients.clone());
    let claim = instance.claim();
    let degree = instance.degree_bound();
    let shape = SumcheckShape::new(1, degree).unwrap();
    let mut prover = TestProverChannel {
        state: new_prover_channel(b"native-eq-sumcheck"),
        invocation: 12,
    };
    let (prover_point, _) = prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut InfallibleEqFactoredSumcheck(&mut instance),
        &[tau],
        &mut prover,
        shape,
        12,
    )
    .unwrap();
    let proof = prover.state.narg_string().to_vec();

    let expected = OneRoundEq::new(tau, coefficients);
    let mut verifier = TestVerifierChannel {
        state: new_verifier_channel(b"native-eq-sumcheck", &proof),
        invocation: 12,
    };
    let verifier_point = verify_eq_factored_sumcheck::<F, F, _, _>(
        &[tau],
        claim,
        shape,
        &mut verifier,
        12,
        |point| Ok(expected.evaluate(point[0])),
    )
    .unwrap();
    assert_eq!(verifier_point, prover_point);
    assert!(verifier.state.check_eof().is_ok());
}

#[test]
fn eq_factored_rejects_old_wire_forgery_when_tau_is_zero() {
    let coefficients = vec![F::from_u64(3), F::from_u64(5), F::from_u64(7)];
    let instance = OneRoundEq::new(F::zero(), coefficients);
    let challenge = F::from_u64(11);
    let mut proof_state = new_prover_channel(b"native-eq-forgery");
    send_field_group(
        &mut proof_state,
        ProtocolSiteId::default(),
        &[instance.claim(), F::from_u64(101)],
    )
    .unwrap();
    let proof = proof_state.narg_string().to_vec();
    let mut verifier = FixedVerifierChannel {
        state: new_verifier_channel(b"native-eq-forgery", &proof),
        challenges: vec![challenge],
    };

    assert_eq!(
        verify_eq_factored_sumcheck::<F, F, _, _>(
            &[F::zero()],
            instance.claim(),
            SumcheckShape::new(1, instance.degree_bound()).unwrap(),
            &mut verifier,
            19,
            |_| Ok(instance.evaluate(challenge)),
        ),
        Err(AkitaError::InvalidProof)
    );
}

#[test]
fn eq_factored_rejects_late_tampering_after_vanished_factor() {
    let equality = [F::from_u64(2), F::from_u64(5)];
    let coefficients = [
        F::from_u64(3),
        F::from_u64(7),
        F::from_u64(11),
        F::from_u64(13),
    ];
    let point = [F::from_u64(3).inverse().unwrap(), F::from_u64(17)];
    let mut instance = TwoRoundEq::new(equality, coefficients);
    let input_claim = instance.input_claim();
    let mut prover = FixedProverChannel {
        state: new_prover_channel(b"native-eq-late"),
        challenges: point.to_vec(),
    };
    let shape = SumcheckShape::new(2, 1).unwrap();
    prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut InfallibleEqFactoredSumcheck(&mut instance),
        &equality,
        &mut prover,
        shape,
        23,
    )
    .unwrap();
    let honest = prover.state.narg_string().to_vec();
    let expected = TwoRoundEq::new(equality, coefficients).evaluate(point[0], point[1]);
    let verify = |proof: &[u8]| {
        let mut verifier = FixedVerifierChannel {
            state: new_verifier_channel(b"native-eq-late", proof),
            challenges: point.to_vec(),
        };
        verify_eq_factored_sumcheck::<F, F, _, _>(
            &equality,
            input_claim,
            shape,
            &mut verifier,
            23,
            |_| Ok(expected),
        )
    };
    assert_eq!(verify(&honest), Ok(point.to_vec()));

    let mut tampered = honest;
    let second = F::from_u64(11) + F::from_u64(13) * point[0] + F::one();
    tampered[F::NUM_BYTES..2 * F::NUM_BYTES].copy_from_slice(&second.to_bytes_le_vec());
    assert_eq!(verify(&tampered), Err(AkitaError::InvalidProof));
}

#[test]
fn arithmetic_cutover_preserves_proof_and_challenges() {
    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
    fn challenge_hex(point: &[F]) -> String {
        hex(&point
            .iter()
            .flat_map(|challenge| challenge.to_bytes_le_vec())
            .collect::<Vec<_>>())
    }

    // Pinned at protocol v8: a change here is a proof-format change.
    let (evaluations, claim) = fixture();
    let mut standard = DenseInstance {
        evaluations,
        rounds: 4,
        claim,
    };
    let mut prover = TestProverChannel {
        state: new_prover_channel(b"native-cutover/standard"),
        invocation: 3,
    };
    let (standard_point, _) = prove_sumcheck(
        &mut InfallibleSumcheck(&mut standard),
        &mut prover,
        SumcheckShape::new(4, 1).unwrap(),
        3,
    )
    .unwrap();
    let standard_proof = hex(prover.state.narg_string());
    let standard_point = challenge_hex(&standard_point);

    let equality = [F::from_u64(2), F::from_u64(5)];
    let mut normalized = TwoRoundEq::new(
        equality,
        [
            F::from_u64(3),
            F::from_u64(7),
            F::from_u64(11),
            F::from_u64(13),
        ],
    );
    let degree = normalized.degree_bound();
    let mut prover = TestProverChannel {
        state: new_prover_channel(b"native-cutover/normalized"),
        invocation: 5,
    };
    let (normalized_point, _) = prove_eq_factored_sumcheck::<F, F, _, _>(
        &mut InfallibleEqFactoredSumcheck(&mut normalized),
        &equality,
        &mut prover,
        SumcheckShape::new(2, degree).unwrap(),
        5,
    )
    .unwrap();
    let mut verifier = TestVerifierChannel {
        state: new_verifier_channel(b"native-cutover/normalized", prover.state.narg_string()),
        invocation: 5,
    };
    let replayed = verify_eq_factored_sumcheck::<F, F, _, _>(
        &normalized.equality,
        normalized.input_claim(),
        SumcheckShape::new(2, degree).unwrap(),
        &mut verifier,
        5,
        |point| Ok(normalized.evaluate(point[0], point[1])),
    )
    .unwrap();
    assert_eq!(replayed, normalized_point);
    assert!(verifier.state.check_eof().is_ok());
    let normalized_proof = hex(prover.state.narg_string());
    let normalized_point = challenge_hex(&normalized_point);

    let actual = [
        standard_proof,
        standard_point,
        normalized_proof,
        normalized_point,
    ];
    #[cfg(feature = "transcript-blake2b")]
    let expected = [
        "4000000000000000000000000000000058271aa3c7ded0b795de680c6b56d2778f77225a89bc93b8d32d7d3040fe8d58e550f95bd281ec3867cf53259e1effa4",
        "cf89c6e8b137f46da5371ac39a95f41db558256249d32a37a22f92aac23429472605ba6be3a828571f4e4583df072e3e789fef0048c9fd3479e2a6af4a611bd9",
        "4800000000000000000000000000000070b4a706598029c402d1eb04692622a2",
        "60483414b8932a4a3b86398a6a65519666422cfb23da5eef09ac6d992f183327",
    ];
    #[cfg(feature = "transcript-keccak")]
    let expected = [
        "40000000000000000000000000000000096a0cc300dbe13a0899338012f8b0ef6f9beda4064dd37b0bff01619a28180c65bc4ab0c6b6a36e2acb67a03dded02b",
        "ad19c330c076b80e42e60ca0043eecfbabd8d990e19798d7a10c3a4824eb0fc58afb74d710842e2ce9b2f91b7c327129e0aceef4d7b005b64854bcb8430399a5",
        "480000000000000000000000000000008af5f52a7d6f3650b0bb9943e43fe6f8",
        "4739ff166c922b06700ebda24c2c74ffeeb68350ad738eb3c1dd55dd8f980ee0",
    ];
    assert_eq!(actual, expected);
}
