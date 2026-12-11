#![allow(missing_docs)]

use akita_params::{ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite};
use akita_prover::sumcheck::{
    prove_sumcheck, InfallibleSumcheck, SumcheckInstanceProver, SumcheckShape,
};
use akita_transcript::new_prover_channel;
use akita_types::{GrindingSumcheckProver, ProverGrinding};
use jolt_field::{Prime128Offset275 as F, Ring};
use jolt_poly::OmittedConstantPoly;

#[test]
fn normalized_claim_advance_is_public() {
    let claim = F::from_u64(17);
    let tau = F::from_u64(5);
    let challenge = F::from_u64(11);
    let poly = OmittedConstantPoly::new(vec![F::from_u64(3), F::from_u64(7)]);
    let constant = claim - tau * F::from_u64(10);

    assert_eq!(
        poly.evaluate_from_claim(claim, tau, challenge),
        constant + F::from_u64(3) * challenge + F::from_u64(7) * challenge * challenge
    );
}

/// A dense multilinear table summed by a degree-1 sumcheck, binding its top
/// variable first.
struct DenseSum(Vec<F>);

impl DenseSum {
    fn bind(&mut self, challenge: F) {
        let half = self.0.len() / 2;
        let (low, high) = self.0.split_at(half);
        self.0 = low
            .iter()
            .zip(high)
            .map(|(&low, &high)| low + challenge * (high - low))
            .collect();
    }
}

impl SumcheckInstanceProver<F> for DenseSum {
    fn num_rounds(&self) -> usize {
        self.0.len().trailing_zeros() as usize
    }

    fn degree_bound(&self) -> usize {
        1
    }

    fn input_claim(&self) -> F {
        self.0.iter().copied().sum()
    }

    fn compute_round_univariate(
        &mut self,
        _round: usize,
        _previous_claim: F,
    ) -> jolt_poly::UnivariatePoly<F> {
        let half = self.0.len() / 2;
        let low: F = self.0[..half].iter().copied().sum();
        let high: F = self.0[half..].iter().copied().sum();
        jolt_poly::UnivariatePoly::new(vec![low, high - low])
    }

    fn ingest_challenge(&mut self, _round: usize, challenge: F) {
        self.bind(challenge);
    }
}

/// Over the clear transcript, a sumcheck proved through
/// [`GrindingSumcheckProver::new_public`] sends exactly the bytes it sends
/// through [`GrindingSumcheckProver::new`], so moving Stage 3 onto public
/// rounds leaves clear proofs unchanged.
#[test]
fn public_rounds_send_the_clear_bytes() {
    const ROUNDS: u32 = 3;
    let protocol = akita_params::SumcheckProtocol::Stage3;
    let order = ChallengeFieldOrder::from_full_capacity(128).unwrap();
    let plan = GrindingPlan::new(
        (0..ROUNDS)
            .map(|round| {
                GrindingRun::proof_of_work(
                    GrindingSite::SumcheckRound {
                        protocol,
                        level: 0,
                        stage: 0,
                        round,
                    },
                    2,
                    order,
                )
                .unwrap()
            })
            .collect(),
        order,
    )
    .unwrap();
    let table: Vec<F> = (0..1u64 << ROUNDS)
        .map(|value| F::from_u64(3 * value + 1))
        .collect();
    let shape = SumcheckShape::new(ROUNDS as usize, 1).unwrap();
    let prove = |public: bool| {
        let mut transcript = new_prover_channel(b"public-rounds");
        let mut grinding = ProverGrinding::new(&mut transcript, &plan);
        let mut member = DenseSum(table.clone());
        let mut channel = if public {
            GrindingSumcheckProver::<F, F>::new_public(&mut grinding, protocol, 0, 0)
        } else {
            GrindingSumcheckProver::<F, F>::new(&mut grinding, protocol, 0, 0)
        };
        let (challenges, _) = prove_sumcheck::<F, F, _, _>(
            &mut InfallibleSumcheck(&mut member),
            &mut channel,
            shape,
            0,
        )
        .unwrap();
        grinding.finish().unwrap();
        (transcript.narg_string().to_vec(), challenges)
    };
    let (clear, clear_challenges) = prove(false);
    let (public, public_challenges) = prove(true);
    assert!(!clear.is_empty());
    assert_eq!(public, clear);
    assert_eq!(public_challenges, clear_challenges);
}
