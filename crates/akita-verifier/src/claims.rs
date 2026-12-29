//! How a fold verifier holds the claims that depend on the witness.
//!
//! The clear verifier holds each claim as a field value and checks it on the
//! spot. The masked verifier of a zero-knowledge opening holds each claim as
//! an affine form over the pads, records the stage checks on them, and lowers
//! those checks into residual rows once the auxiliary block has arrived. Both
//! run the same fold verifier, written once over [`ClaimReplay`], and both
//! evaluate each check through the one formula in `akita-types`
//! (`check_range_leaf`, `check_stage2_oracle`).

use akita_error::AkitaError;
use akita_transcript::FIELD_DIGEST_BYTES;
use akita_transcript::{ChallengeCodec, PrivateProofChannel, ProtocolSiteId, VerifierChannel};
use akita_types::{
    check_range_leaf, check_stage2_oracle, FoldResponseReplay, GrindingReplay,
    GrindingSumcheckVerifier, RangeLeaf, Stage2OracleWeights, VerifierGrinding,
    VerifierGrindingChannel,
};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use jolt_transcript::{ClaimMismatch, ClearDomain};

/// How a single-instance sumcheck's rounds go on the wire: the two drivers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SumcheckFormat<E> {
    /// `[c0, c2, …, c_degree]` per round, the linear coefficient omitted.
    Compressed,
    /// `[q1, …, q_degree]` of `s(X) = eq(τ_i, X) · q(X)` per round, with
    /// `τ_i = equality_point[i]` (low to high); the running claim is the
    /// normalized `q(r_i)`.
    EqFactored { equality_point: Vec<E> },
}

/// One single-instance sumcheck's public shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SumcheckInstance<E> {
    /// The invocation's index among its protocol's sumchecks at one stage.
    pub(crate) invocation: u32,
    pub(crate) rounds: usize,
    pub(crate) degree: usize,
    pub(crate) format: SumcheckFormat<E>,
}

/// A fold verifier's replay: the grinding replay it reads the proof through,
/// and how it holds and checks the claims that depend on the witness.
pub(crate) trait ClaimReplay<F, E>:
    FoldResponseReplay<State: PrivateProofChannel<F>>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
{
    /// A witness-dependent claim: a field value in the clear verifier.
    type Claim: Clone + Send + Sync;

    /// The public constant `value`.
    fn constant(value: E) -> Self::Claim;

    /// `lhs + rhs`.
    fn add(lhs: &Self::Claim, rhs: &Self::Claim) -> Self::Claim;

    /// `value · scale` for a public `scale`.
    fn scale(value: &Self::Claim, scale: E) -> Self::Claim;

    /// A claim produced by a path only the clear verifier replays: Stage-1
    /// product stages, the physical ℓ2 norm, extension-field opening claims.
    ///
    /// # Errors
    ///
    /// A replay that does not support the path.
    fn clear_path(value: E) -> Result<Self::Claim, AkitaError>;

    /// The values of claims a clear-only path consumes: Stage-1 product
    /// stages, the physical ℓ2 norm, extension-field opening claims.
    ///
    /// # Errors
    ///
    /// As [`clear_path`](Self::clear_path).
    fn clear_values(claims: &[Self::Claim]) -> Result<&[E], AkitaError>;

    /// The coefficients fold `level` sends for its successor commitment, an
    /// image of `image_len` coefficients: the image itself, except at a
    /// zero-knowledge opening's cut, which sends `u_a` compressed.
    ///
    /// # Errors
    ///
    /// A masked replay returns [`AkitaError::InvalidSetup`] if the cut's image
    /// differs from the residual commitment's.
    fn successor_payload_len(&self, level: u32, image_len: usize) -> Result<usize, AkitaError>;

    /// Receives the digest of a terminal `t` state's last block
    /// ([`akita_transcript::receive_field_digest`]).
    ///
    /// # Errors
    ///
    /// The transcript's error.
    fn receive_field_digest(
        &mut self,
        site: ProtocolSiteId,
    ) -> Result<[u8; FIELD_DIGEST_BYTES], AkitaError>;

    /// Receives a schedule-fixed group of base-field proof atoms that is public
    /// in both modes ([`akita_transcript::receive_field_group`]).
    ///
    /// # Errors
    ///
    /// The transcript's error.
    fn receive_public_field_group(
        &mut self,
        site: ProtocolSiteId,
        value_count: usize,
    ) -> Result<Vec<F>, AkitaError>;

    /// Receives a schedule-fixed group of base-field proof atoms
    /// ([`akita_transcript::receive_field_group`]).
    ///
    /// # Errors
    ///
    /// The transcript's error.
    fn receive_field_group(
        &mut self,
        site: ProtocolSiteId,
        value_count: usize,
    ) -> Result<Vec<F>, AkitaError>;

    /// Binds a fold level's openings at its `Openings` site
    /// (`akita_types::bind_fold_openings`).
    ///
    /// # Errors
    ///
    /// The channel's error.
    fn bind_openings(
        &mut self,
        level: u32,
        prefix: Option<&E>,
        openings: &[Self::Claim],
    ) -> Result<(), AkitaError>;

    /// Replays one single-instance sumcheck of `protocol` from `input` and
    /// returns its challenges and running output claim.
    ///
    /// # Errors
    ///
    /// The sumcheck's or the channel's error.
    fn single_sumcheck(
        &mut self,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
        instance: SumcheckInstance<E>,
        input: Self::Claim,
    ) -> Result<(Vec<E>, Self::Claim), AkitaError>;

    /// Replays one sumcheck that is public in both modes (Stage 3):
    /// its rounds arrive clear and its claims are values.
    ///
    /// # Errors
    ///
    /// The sumcheck's or the channel's error.
    fn public_sumcheck(
        &mut self,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
        instance: SumcheckInstance<E>,
        input: E,
    ) -> Result<(Vec<E>, E), AkitaError>;

    /// Receives the Stage-1 range-image evaluation of `level`.
    ///
    /// # Errors
    ///
    /// The channel's error.
    fn range_image(&mut self, level: u32, stage: u32) -> Result<Self::Claim, AkitaError>;

    /// Receives the Stage-2 witness evaluation of `level`.
    ///
    /// # Errors
    ///
    /// The channel's error.
    fn witness_eval(&mut self, level: u32) -> Result<Self::Claim, AkitaError>;

    /// The check `lhs = rhs` between two claims the verifier derived from the
    /// same openings.
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidProof`] if they differ.
    fn check_equal(&mut self, lhs: &Self::Claim, rhs: &Self::Claim) -> Result<(), AkitaError>;

    /// The Stage-1 leaf check, [`check_range_leaf`].
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidProof`] if the check fails.
    fn check_range_leaf(
        &mut self,
        leaf: RangeLeaf<E>,
        range_image: Self::Claim,
        claim: Self::Claim,
    ) -> Result<(), AkitaError>;

    /// The local prover's folded Stage 2 weights for the next level, which only
    /// the prover-side `lower_proved_masked_prefix` supplies. `None` makes
    /// Stage 2 recompute the weights from the public setup.
    fn next_proved_stage2_weights(&mut self) -> Option<Stage2OracleWeights<E>> {
        None
    }

    /// The Stage-2 oracle check, [`check_stage2_oracle`].
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidProof`] if the check fails.
    fn check_stage2_oracle(
        &mut self,
        weights: Stage2OracleWeights<E>,
        witness_eval: Self::Claim,
        claim: Self::Claim,
    ) -> Result<(), AkitaError>;
}

/// The clear verifier: every claim is a value, checked when it is formed.
impl<'proof, F, E> ClaimReplay<F, E> for VerifierGrinding<'proof, '_, VerifierChannel<'proof>>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
{
    type Claim = E;

    fn constant(value: E) -> E {
        value
    }

    fn add(lhs: &E, rhs: &E) -> E {
        *lhs + *rhs
    }

    fn scale(value: &E, scale: E) -> E {
        *value * scale
    }

    fn clear_path(value: E) -> Result<E, AkitaError> {
        Ok(value)
    }

    fn clear_values(claims: &[E]) -> Result<&[E], AkitaError> {
        Ok(claims)
    }

    fn successor_payload_len(&self, _: u32, image_len: usize) -> Result<usize, AkitaError> {
        Ok(image_len)
    }

    fn receive_field_digest(
        &mut self,
        site: ProtocolSiteId,
    ) -> Result<[u8; FIELD_DIGEST_BYTES], AkitaError> {
        akita_transcript::receive_field_digest(self.state_mut(), site)
    }

    fn receive_public_field_group(
        &mut self,
        site: ProtocolSiteId,
        value_count: usize,
    ) -> Result<Vec<F>, AkitaError> {
        akita_transcript::receive_field_group(self.state_mut(), site, value_count)
    }

    fn receive_field_group(
        &mut self,
        site: ProtocolSiteId,
        value_count: usize,
    ) -> Result<Vec<F>, AkitaError> {
        akita_transcript::receive_field_group(self.state_mut(), site, value_count)
    }

    fn bind_openings(
        &mut self,
        level: u32,
        prefix: Option<&E>,
        openings: &[E],
    ) -> Result<(), AkitaError> {
        akita_types::bind_fold_openings::<F, E, _>(self, level, prefix, openings)
    }

    fn single_sumcheck(
        &mut self,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
        instance: SumcheckInstance<E>,
        input: E,
    ) -> Result<(Vec<E>, E), AkitaError> {
        clear_sumcheck::<F, E, _>(self, protocol, level, stage, instance, input)
    }

    fn public_sumcheck(
        &mut self,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
        instance: SumcheckInstance<E>,
        input: E,
    ) -> Result<(Vec<E>, E), AkitaError> {
        clear_sumcheck::<F, E, _>(self, protocol, level, stage, instance, input)
    }

    fn range_image(&mut self, level: u32, stage: u32) -> Result<E, AkitaError> {
        Ok(akita_types::stage1_range_image::<F, E, _>(self, level, stage, E::zero())?.0)
    }

    fn witness_eval(&mut self, level: u32) -> Result<E, AkitaError> {
        Ok(akita_types::stage2_w_eval::<F, E, _>(self, level, E::zero())?.0)
    }

    fn check_equal(&mut self, lhs: &E, rhs: &E) -> Result<(), AkitaError> {
        if lhs == rhs {
            Ok(())
        } else {
            Err(AkitaError::InvalidProof)
        }
    }

    fn check_range_leaf(
        &mut self,
        leaf: RangeLeaf<E>,
        range_image: E,
        claim: E,
    ) -> Result<(), AkitaError> {
        check_range_leaf(&mut ClearDomain, &leaf, range_image, claim)
            .map_err(|ClaimMismatch| AkitaError::InvalidProof)
    }

    fn check_stage2_oracle(
        &mut self,
        weights: Stage2OracleWeights<E>,
        witness_eval: E,
        claim: E,
    ) -> Result<(), AkitaError> {
        check_stage2_oracle(&mut ClearDomain, &weights, witness_eval, claim)
            .map_err(|ClaimMismatch| AkitaError::InvalidProof)
    }
}

/// Replays one sumcheck whose rounds arrive clear on `grinding`'s channel:
/// every sumcheck of the clear verifier, and the public ones of the masked
/// verifier.
pub(crate) fn clear_sumcheck<'proof, F, E, G>(
    grinding: &mut G,
    protocol: akita_params::SumcheckProtocol,
    level: u32,
    stage: u32,
    instance: SumcheckInstance<E>,
    input: E,
) -> Result<(Vec<E>, E), AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec,
    G: GrindingReplay<State: VerifierGrindingChannel<'proof>>,
{
    let shape = akita_params::SumcheckShape::new(instance.rounds, instance.degree)?;
    let mut channel = GrindingSumcheckVerifier::<F, E, _>::new(grinding, protocol, level, stage);
    let replay = match instance.format {
        SumcheckFormat::Compressed => akita_types::verify_sumcheck_rounds::<F, E, _>(
            &mut channel,
            instance.invocation,
            input,
            shape,
        )?,
        SumcheckFormat::EqFactored { equality_point } => {
            akita_types::verify_eq_factored_sumcheck_rounds::<F, E, _>(
                &equality_point,
                input,
                shape,
                &mut channel,
                instance.invocation,
            )?
        }
    };
    Ok((replay.challenges, replay.output_claim))
}

#[cfg(test)]
pub(crate) fn emit_zero_sumcheck_rounds<F, E, C>(
    channel: &mut C,
    input_claim: E,
    shape: akita_params::SumcheckShape,
    invocation: u32,
) -> Result<Vec<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: akita_types::SumcheckProverChannel<E>,
{
    let claim_site = channel.sumcheck_site(invocation, 0, akita_types::SumcheckRole::Claim);
    channel.bind_input_claim::<F>(claim_site, &input_claim)?;
    let mut challenges = Vec::with_capacity(shape.num_rounds());
    let mut zero_body = vec![E::zero(); shape.degree_bound()];
    for round in 0..shape.num_rounds() {
        let round_id = u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?;
        let body_site =
            channel.sumcheck_site(invocation, round_id, akita_types::SumcheckRole::RoundBody);
        zero_body.fill(E::zero());
        channel.exchange_round_body::<F>(body_site, &mut zero_body)?;
        challenges.push(channel.round_challenge(invocation, round_id)?);
    }
    Ok(challenges)
}
