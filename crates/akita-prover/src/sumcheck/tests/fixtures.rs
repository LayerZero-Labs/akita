use super::super::{
    EqFactoredSumcheckInstanceProver, SumcheckInstanceProver, SumcheckProverChannel, SumcheckRole,
};
use akita_algebra::{gruen_split_eq, poly::multilinear_eval, GruenSplitEqPolynomial};
use akita_error::AkitaError;
use akita_transcript::{
    exchange_extension_group, ext_challenge, ProtocolSiteId, ProverChannel, VerifierChannel,
    SITE_FAMILY_SUMCHECK,
};
use akita_types::sumcheck::{SumcheckInstanceVerifier, SumcheckVerifierChannel};
use jolt_field::{CanonicalEncoding, ExtField, Field, One, Ring, Zero};
use jolt_poly::{OmittedConstantPoly, UnivariatePoly};

pub(super) use jolt_field::Prime128Offset275 as F;

pub(super) struct DenseInstance {
    pub(super) evaluations: Vec<F>,
    pub(super) rounds: usize,
    pub(super) claim: F,
}

impl SumcheckInstanceProver<F> for DenseInstance {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn degree_bound(&self) -> usize {
        1
    }

    fn input_claim(&self) -> F {
        self.claim
    }

    fn compute_round_univariate(&mut self, _round: usize, _claim: F) -> UnivariatePoly<F> {
        let half = self.evaluations.len() / 2;
        let (zero, one) = (0..half).fold((F::zero(), F::zero()), |(zero, one), index| {
            (
                zero + self.evaluations[2 * index],
                one + self.evaluations[2 * index + 1],
            )
        });
        UnivariatePoly::new(vec![zero, one - zero])
    }

    fn ingest_challenge(&mut self, _round: usize, challenge: F) {
        let half = self.evaluations.len() / 2;
        for index in 0..half {
            let zero = self.evaluations[2 * index];
            self.evaluations[index] = zero + challenge * (self.evaluations[2 * index + 1] - zero);
        }
        self.evaluations.truncate(half);
    }
}

impl SumcheckInstanceVerifier<F> for DenseInstance {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn degree_bound(&self) -> usize {
        1
    }

    fn input_claim(&self) -> F {
        self.claim
    }

    fn expected_output_claim(&self, challenges: &[F]) -> Result<F, AkitaError> {
        multilinear_eval(&self.evaluations, challenges)
    }
}

pub(super) struct OneRoundEq {
    tau: F,
    split: GruenSplitEqPolynomial<F>,
    coefficients: Vec<F>,
}

impl OneRoundEq {
    pub(super) fn new(tau: F, coefficients: Vec<F>) -> Self {
        Self {
            tau,
            split: gruen_split_eq(&[tau], None).unwrap(),
            coefficients,
        }
    }

    pub(super) fn evaluate(&self, point: F) -> F {
        UnivariatePoly::new(self.coefficients.clone()).evaluate(point)
    }

    pub(super) fn claim(&self) -> F {
        (F::one() - self.tau) * self.evaluate(F::zero()) + self.tau * self.evaluate(F::one())
    }
}

impl EqFactoredSumcheckInstanceProver<F> for OneRoundEq {
    fn num_rounds(&self) -> usize {
        1
    }

    fn degree_bound(&self) -> usize {
        self.coefficients.len() - 1
    }

    fn input_claim(&self) -> F {
        self.claim()
    }

    fn current_tau(&self) -> F {
        self.split.round().unwrap().coordinate()
    }

    fn compute_round_eq_factored(&mut self, _round: usize, _claim: F) -> OmittedConstantPoly<F> {
        OmittedConstantPoly::from_q_coefficients(self.coefficients.clone())
    }

    fn ingest_challenge(&mut self, _round: usize, challenge: F) {
        self.split.round_mut().unwrap().bind(challenge);
    }
}

pub(super) fn fixture() -> (Vec<F>, F) {
    let evaluations = (1..=16).map(F::from_u64).collect::<Vec<_>>();
    let claim = evaluations.iter().copied().fold(F::zero(), |a, b| a + b);
    (evaluations, claim)
}

pub(super) struct TestProverChannel {
    pub(super) state: ProverChannel,
    pub(super) invocation: u32,
}

impl SumcheckProverChannel<F> for TestProverChannel {
    fn state_mut(&mut self) -> &mut ProverChannel {
        &mut self.state
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            invocation: self.invocation,
            round,
            group: invocation,
            detail: role as u32,
            ..ProtocolSiteId::default()
        }
    }

    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<F, AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        ext_challenge::<F, _>(&mut self.state, site)
    }
}

pub(super) struct TestVerifierChannel<'proof> {
    pub(super) state: VerifierChannel<'proof>,
    pub(super) invocation: u32,
}

impl<'proof> SumcheckVerifierChannel<'proof, F> for TestVerifierChannel<'proof> {
    fn state_mut(&mut self) -> &mut VerifierChannel<'proof> {
        &mut self.state
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            invocation: self.invocation,
            round,
            group: invocation,
            detail: role as u32,
            ..ProtocolSiteId::default()
        }
    }

    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<F, AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        ext_challenge::<F, _>(&mut self.state, site)
    }
}

pub(super) struct EditingChannel {
    pub(super) state: ProverChannel,
    pub(super) invocation: u32,
    pub(super) delta: F,
}

impl SumcheckProverChannel<F> for EditingChannel {
    fn state_mut(&mut self) -> &mut ProverChannel {
        &mut self.state
    }

    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId {
        ProtocolSiteId {
            family: SITE_FAMILY_SUMCHECK,
            invocation: self.invocation,
            round,
            group: invocation,
            detail: role as u32,
            ..ProtocolSiteId::default()
        }
    }

    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<F, AkitaError> {
        let site = self.sumcheck_site(invocation, round, SumcheckRole::Challenge);
        ext_challenge::<F, _>(&mut self.state, site)
    }

    fn exchange_round_body<Base>(
        &mut self,
        site: ProtocolSiteId,
        coefficients: &mut [F],
    ) -> Result<(), AkitaError>
    where
        Base: Field + CanonicalEncoding,
        F: ExtField<Base>,
    {
        coefficients[0] += self.delta;
        exchange_extension_group::<Base, F, _>(&mut self.state, site, coefficients)
    }
}

pub(super) struct ConstantRoundKernel {
    pub(super) degree: usize,
    pub(super) claim: F,
    pub(super) poly: UnivariatePoly<F>,
}

impl SumcheckInstanceProver<F> for ConstantRoundKernel {
    fn num_rounds(&self) -> usize {
        1
    }

    fn degree_bound(&self) -> usize {
        self.degree
    }

    fn input_claim(&self) -> F {
        self.claim
    }

    fn compute_round_univariate(&mut self, _round: usize, _claim: F) -> UnivariatePoly<F> {
        self.poly.clone()
    }

    fn ingest_challenge(&mut self, _round: usize, _challenge: F) {}
}
