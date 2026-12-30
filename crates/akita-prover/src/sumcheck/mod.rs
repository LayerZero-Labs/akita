//! Prover-side sumcheck traits and Spongefish proof-stream drivers over Jolt's
//! shared polynomial wire primitives ([`jolt_poly::eval_round_wire`],
//! [`jolt_poly::WireFormat`], [`jolt_poly::UnivariatePoly`],
//! [`jolt_poly::OmittedConstantPoly`]) and Akita's checked [`SumcheckShape`].

use akita_error::AkitaError;
use akita_params::{SumcheckBuffers, SumcheckShape};
use akita_types::sumcheck::{SumcheckProverChannel, SumcheckRole};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use jolt_poly::{eval_round_wire, OmittedConstantPoly, UnivariatePoly, WireFormat};

/// Prover-side sumcheck instance interface.
///
/// This trait encapsulates the protocol-specific logic required to compute each
/// per-round univariate polynomial `g_j(X)` and to update (fold) internal state
/// after receiving the verifier challenge `r_j`.
pub trait SumcheckInstanceProver<E: Field>: Send + Sync {
    /// Number of rounds (i.e. number of variables bound by sumcheck).
    fn num_rounds(&self) -> usize;

    /// Maximum allowed degree for any round univariate polynomial.
    fn degree_bound(&self) -> usize;

    /// The initial claimed sum that this sumcheck instance is proving.
    fn input_claim(&self) -> E;

    /// Compute the prover message `g_round(X)` given the previous running claim.
    ///
    /// In standard sumcheck, `previous_claim` is the expected value of the
    /// remaining sum after binding previous challenges, and must satisfy:
    ///
    /// `g_round(0) + g_round(1) == previous_claim`.
    fn compute_round_univariate(&mut self, round: usize, previous_claim: E) -> UnivariatePoly<E>;

    /// Ingest the verifier challenge `r_round` to fold/bind the current variable.
    fn ingest_challenge(&mut self, round: usize, r_round: E);

    /// Optional end-of-protocol hook after the last challenge has been ingested.
    fn finalize(&mut self) {}
}

/// Fallible arithmetic boundary used by the canonical sumcheck driver.
///
/// Backends can reject stale sessions or invalid round progression without
/// manufacturing a polynomial or panicking. In-memory arithmetic instances
/// retain their infallible interface through [`InfallibleSumcheck`].
pub trait SumcheckKernel<E: Field> {
    fn num_rounds(&self) -> usize;
    fn degree_bound(&self) -> usize;
    fn input_claim(&self) -> E;
    fn round_polynomial(&mut self, round: usize, claim: E)
        -> Result<UnivariatePoly<E>, AkitaError>;
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError>;
    fn finish(&mut self) -> Result<(), AkitaError>;
}

/// Adapt an in-memory arithmetic instance to the fallible protocol driver.
pub struct InfallibleSumcheck<'a, P: ?Sized>(pub &'a mut P);

impl<E: Field, P: SumcheckInstanceProver<E> + ?Sized> SumcheckKernel<E>
    for InfallibleSumcheck<'_, P>
{
    fn num_rounds(&self) -> usize {
        SumcheckInstanceProver::num_rounds(self.0)
    }

    fn degree_bound(&self) -> usize {
        SumcheckInstanceProver::degree_bound(self.0)
    }

    fn input_claim(&self) -> E {
        SumcheckInstanceProver::input_claim(self.0)
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        Ok(self.0.compute_round_univariate(round, claim))
    }

    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        self.0.ingest_challenge(round, challenge);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        self.0.finalize();
        Ok(())
    }
}

/// Prover-side interface for normalized equality-factored sumchecks.
///
/// In round `j`, the normalized round polynomial is
/// `eq(tau_j, X) * q_j(X)`. The prover sends `q_j` with its constant term
/// omitted. Because `eq(tau_j, 0) + eq(tau_j, 1) = 1`, the verifier recovers
/// that term from the running claim using `tau_j`, without division. Any
/// equality factors from earlier rounds are deliberately absent from this
/// interface and from the normalized claim.
pub trait EqFactoredSumcheckInstanceProver<E: Field>: Send + Sync {
    /// Number of rounds (i.e. number of variables bound by sumcheck).
    fn num_rounds(&self) -> usize;

    /// Maximum allowed degree of the inner polynomial `q(X)` in each round.
    fn degree_bound(&self) -> usize;

    /// The initial unscaled sum claim proved by the instance.
    fn input_claim(&self) -> E;

    /// Equality point coordinate `tau` for the current round.
    fn current_tau(&self) -> E;

    /// Compute the eq-factored round message from the normalized running claim.
    fn compute_round_eq_factored(&mut self, round: usize, claim: E) -> OmittedConstantPoly<E>;

    /// Ingest the verifier challenge `r_round` to fold/bind the current variable.
    fn ingest_challenge(&mut self, round: usize, r_round: E);

    /// Optional end-of-protocol hook after the last challenge has been ingested.
    fn finalize(&mut self) {}
}

/// Fallible boundary for equality-factored sumcheck rounds supplied by a backend.
pub trait EqFactoredSumcheckKernel<E: Field> {
    fn num_rounds(&self) -> usize;
    fn degree_bound(&self) -> usize;
    fn input_claim(&self) -> E;
    fn current_tau(&self) -> E;
    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<OmittedConstantPoly<E>, AkitaError>;
    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError>;
    fn finish(&mut self) -> Result<(), AkitaError>;
}

/// Adapt an in-memory equality-factored instance to the fallible driver.
pub struct InfallibleEqFactoredSumcheck<'a, P: ?Sized>(pub &'a mut P);

impl<E: Field, P: EqFactoredSumcheckInstanceProver<E> + ?Sized> EqFactoredSumcheckKernel<E>
    for InfallibleEqFactoredSumcheck<'_, P>
{
    fn num_rounds(&self) -> usize {
        EqFactoredSumcheckInstanceProver::num_rounds(self.0)
    }

    fn degree_bound(&self) -> usize {
        EqFactoredSumcheckInstanceProver::degree_bound(self.0)
    }

    fn input_claim(&self) -> E {
        EqFactoredSumcheckInstanceProver::input_claim(self.0)
    }

    fn current_tau(&self) -> E {
        EqFactoredSumcheckInstanceProver::current_tau(self.0)
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        claim: E,
    ) -> Result<OmittedConstantPoly<E>, AkitaError> {
        Ok(EqFactoredSumcheckInstanceProver::compute_round_eq_factored(
            self.0, round, claim,
        ))
    }

    fn bind_challenge(&mut self, round: usize, challenge: E) -> Result<(), AkitaError> {
        EqFactoredSumcheckInstanceProver::ingest_challenge(self.0, round, challenge);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        EqFactoredSumcheckInstanceProver::finalize(self.0);
        Ok(())
    }
}

/// Zero-pad a compressed/omitted-constant round polynomial to `degree_bound`
/// without allocating inside the round loop: reuse `wire` in place when its
/// buffer already has capacity, or copy into the pre-reserved reusable
/// `padding_buf` when `wire` is short or empty.
fn pad_round_wire<'a, E: Field>(
    wire: &'a mut Vec<E>,
    padding_buf: &'a mut Vec<E>,
    degree_bound: usize,
) -> &'a mut [E] {
    if wire.capacity() >= degree_bound {
        wire.resize(degree_bound, E::zero());
        wire.as_mut_slice()
    } else {
        padding_buf.clear();
        padding_buf.extend_from_slice(wire);
        padding_buf.resize(degree_bound, E::zero());
        padding_buf.as_mut_slice()
    }
}

/// Prove one standard sumcheck directly into a Spongefish argument string.
///
/// `invocation` is the schedule-derived identity of this sumcheck within the
/// enclosing Akita proof. The channel owns grinding and challenge context.
///
/// A round polynomial with no coefficients (`UnivariatePoly::zero()`) is sent
/// as `degree_bound` zero coefficients, the same bytes as an explicit zero
/// polynomial of that width.
// Runs directly over `jolt_poly::eval_round_wire` so full-width kernel buffers
// are compressed and exchanged in place, short or empty kernel outputs reuse
// one pre-reserved padding buffer with zero per-round allocations, and channel
// edits to the exchanged slice govern the next claim. When Jolt adds an
// allocation-free owned-wire `prove_single_with` entry point, this driver can
// delegate to it directly.
pub fn prove_sumcheck<F, E, C, P>(
    prover: &mut P,
    channel: &mut C,
    shape: SumcheckShape,
    invocation: u32,
) -> Result<(Vec<E>, E), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckProverChannel<E>,
    P: SumcheckKernel<E> + ?Sized,
{
    shape.validate_instance(prover.num_rounds(), prover.degree_bound())?;
    let SumcheckBuffers {
        mut challenges,
        round_wire: mut padding_buf,
    } = shape.try_alloc_buffers::<F, E>()?;
    let num_rounds = shape.num_rounds();
    let degree_bound = shape.degree_bound();
    let mut claim = prover.input_claim();
    let claim_site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    channel.bind_input_claim::<F>(claim_site, &claim)?;

    for round in 0..num_rounds {
        let round_id = u32::try_from(round)
            .map_err(|_| AkitaError::Internal("sumcheck round index does not fit u32".into()))?;
        let poly = prover.round_polynomial(round, claim)?;
        if poly.evaluate(E::zero()) + poly.evaluate(E::one()) != claim {
            return Err(AkitaError::InvalidInput(
                "sumcheck round polynomial does not match its input claim".into(),
            ));
        }

        // Compress in place: drop c1 when present, allow `UnivariatePoly::zero()`
        // (empty coefficients -> `[0, ...]`), enforce the physical compressed
        // width bound, and zero-pad to the public `degree_bound` without
        // allocating inside the round loop.
        let mut wire = poly.into_coefficients();
        if wire.len() >= 2 {
            let _ = wire.remove(1);
        }
        if wire.len() > degree_bound {
            return Err(AkitaError::Internal(
                "sumcheck compressed coefficient count exceeds degree bound".into(),
            ));
        }
        let round_wire = pad_round_wire(&mut wire, &mut padding_buf, degree_bound);

        let body_site = channel.sumcheck_site(invocation, round_id, SumcheckRole::RoundBody);
        channel.exchange_round_body::<F>(body_site, round_wire)?;
        let challenge = channel.round_challenge(invocation, round_id)?;
        claim = eval_round_wire(WireFormat::Compressed, round_wire, claim, challenge);
        prover.bind_challenge(round, challenge)?;
        challenges.push(challenge);
    }

    prover.finish()?;
    Ok((challenges, claim))
}

/// Prove one equality-factored sumcheck into the argument stream.
///
/// Each round reads `tau` from [`EqFactoredSumcheckKernel::current_tau`] before
/// it asks the kernel for that round's polynomial.
// Consumes full-width `OmittedConstantPoly` buffers in place and stages short
// or empty outputs into one pre-reserved reusable padding buffer over
// `jolt_poly::eval_round_wire` with zero per-round allocations, while
// preserving any in-place edits made by `exchange_round_body`. When Jolt adds
// an allocation-free owned-wire `prove_single_with` entry point, this driver
// can delegate to it directly.
pub fn prove_eq_factored_sumcheck<F, E, C, P>(
    prover: &mut P,
    channel: &mut C,
    shape: SumcheckShape,
    invocation: u32,
) -> Result<(Vec<E>, E), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckProverChannel<E>,
    P: EqFactoredSumcheckKernel<E> + ?Sized,
{
    shape.validate_instance(prover.num_rounds(), prover.degree_bound())?;
    // Reject a zero-round shape, as the verifier does: the kernel has one
    // equality coordinate per round.
    shape.validate_eq_factored_len(prover.num_rounds())?;
    let SumcheckBuffers {
        mut challenges,
        round_wire: mut padding_buf,
    } = shape.try_alloc_buffers::<F, E>()?;
    let num_rounds = shape.num_rounds();
    let degree_bound = shape.degree_bound();
    let mut claim = prover.input_claim();
    let claim_site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    channel.bind_input_claim::<F>(claim_site, &claim)?;

    for round in 0..num_rounds {
        let round_id = u32::try_from(round).map_err(|_| {
            AkitaError::Internal("equality-factored sumcheck round index does not fit u32".into())
        })?;
        let tau = prover.current_tau();

        let mut wire = prover.round_polynomial(round, claim)?.into_coefficients();
        if wire.len() > degree_bound {
            return Err(AkitaError::Internal(
                "equality-factored sumcheck coefficient count exceeds the degree bound".into(),
            ));
        }
        let round_wire = pad_round_wire(&mut wire, &mut padding_buf, degree_bound);

        let body_site = channel.sumcheck_site(invocation, round_id, SumcheckRole::RoundBody);
        channel.exchange_round_body::<F>(body_site, round_wire)?;
        let challenge = channel.round_challenge(invocation, round_id)?;
        claim = eval_round_wire(WireFormat::EqFactored { tau }, round_wire, claim, challenge);
        challenges.push(challenge);
        prover.bind_challenge(round, challenge)?;
    }

    prover.finish()?;
    Ok((challenges, claim))
}

#[cfg(test)]
mod tests;
