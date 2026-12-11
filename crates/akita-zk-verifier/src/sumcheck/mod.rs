//! Verifier operations for Akita ZK sumcheck.

use akita_error::AkitaError;
use akita_params::SumcheckShape;
use akita_projection::eval_transpose_at_point;
use akita_types::sumcheck::verifier_sumcheck_error;
use akita_zk_common::sumcheck::*;
use alloc::{borrow::Cow, format, vec::Vec};
use jolt_field::Field;
use jolt_poly::{eval_round_wire, WireFormat};
use jolt_sumcheck::{
    single::{visit_single_rounds, RoundSpec, SingleReduction, VerifierRoundChannel},
    SumcheckError,
};
use jolt_transcript::{CheckedTranscript, FieldTranscript};
use spongefish::Encoding;
mod fused;
mod product;
pub use fused::verify_fused_sumcheck;
pub use product::verify_product_sumcheck;

struct WhiteoutRounds<'a, F, T, const WIDTH: usize> {
    transcript: &'a mut T,
    polynomials: &'a [[F; WIDTH]],
    nonces: &'a [Option<u64>],
    pow_bits: u32,
}

struct RoundError(AkitaError);

impl<F: Field> From<SumcheckError<F>> for RoundError {
    fn from(error: SumcheckError<F>) -> Self {
        Self(verifier_sumcheck_error(error))
    }
}

impl<F, T, const WIDTH: usize> VerifierRoundChannel<F> for WhiteoutRounds<'_, F, T, WIDTH>
where
    F: Field + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
{
    type Error = RoundError;
    type Slots = ();

    fn verify_round<R>(
        &mut self,
        round: usize,
        _spec: RoundSpec,
        visit: impl FnOnce(Cow<'_, [F]>, (), F) -> Result<R, RoundError>,
    ) -> Result<R, RoundError> {
        let coefficients = self
            .polynomials
            .get(round)
            .ok_or(RoundError(AkitaError::InvalidProof))?;
        let nonce = self
            .nonces
            .get(round)
            .ok_or(RoundError(AkitaError::InvalidProof))?;
        self.transcript.append_values(coefficients);
        self.transcript
            .check_public_grind(self.pow_bits, *nonce)
            .map_err(|_| RoundError(AkitaError::InvalidProof))?;
        let challenge = self
            .transcript
            .challenge()
            .map_err(|_| RoundError(AkitaError::InvalidProof))?;
        visit(Cow::Borrowed(coefficients), (), challenge)
    }
}

fn replay_whiteout_rounds<F, T, const WIDTH: usize>(
    transcript: &mut T,
    rounds: usize,
    mut claim: F,
    pow_bits: u32,
    polynomials: &[[F; WIDTH]],
    nonces: &[Option<u64>],
) -> Result<SingleReduction<F>, AkitaError>
where
    F: Field + Encoding,
    T: FieldTranscript<F> + CheckedTranscript,
{
    if polynomials.len() != rounds || nonces.len() != rounds {
        return Err(AkitaError::InvalidProof);
    }
    let shape = SumcheckShape::new(rounds, WIDTH)?;
    let mut challenges = Vec::new();
    challenges
        .try_reserve_exact(rounds)
        .map_err(|_| AkitaError::InvalidProof)?;

    transcript.append_values(&[claim]);
    let mut channel = WhiteoutRounds {
        transcript,
        polynomials,
        nonces,
        pow_bits,
    };
    visit_single_rounds(shape.as_jolt(), &mut channel, |_, wire, (), challenge| {
        claim = eval_round_wire(WireFormat::Compressed, &wire, claim, challenge);
        challenges.push(challenge);
        Ok(())
    })
    .map_err(|error| error.0)?;
    Ok(SingleReduction {
        challenges,
        output_claim: claim,
    })
}
