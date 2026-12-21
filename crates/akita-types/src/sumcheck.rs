//! Akita sumcheck wire types, transcript channel traits, and verifier-side
//! proof-stream drivers backed by [`jolt_sumcheck::single::visit_single_rounds`]
//! and [`jolt_poly::eval_round_wire`].

use akita_error::AkitaError;
use akita_params::SumcheckBuffers;
pub use akita_params::{
    uniform_sumcheck_shape, EqFactoredSumcheckProofShape, SumcheckProofShape, SumcheckShape,
    MAX_SUMCHECK_DEGREE, MAX_SUMCHECK_ROUNDS,
};
use akita_serialization::{
    AkitaDeserialize, AkitaSerialize, Compress, SerializationError, Valid, Validate,
};
use akita_transcript::{
    exchange_extension_group, public_extensions, ProofChannel, ProtocolSiteId, ProverChannel,
    VerifierChannel,
};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use jolt_poly::{eval_round_wire, CompressedPoly, OmittedConstantPoly, WireFormat};
use jolt_sumcheck::single::{
    visit_single_rounds, RoundSpec, SingleReduction, VerifierRoundChannel,
};
use jolt_sumcheck::SumcheckError;
use std::borrow::Cow;
use std::io::{Read, Write};
use std::marker::PhantomData;
use std::slice;

/// Verifier output after round replay and before an oracle check.
pub type SumcheckRoundResult<E> = SingleReduction<E>;

/// Typed discriminator for sumcheck transcript sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SumcheckRole {
    /// Public input claim.
    Claim = 1,
    /// Proof-supplied compressed round polynomial.
    RoundBody = 3,
    /// Verifier challenge drawn after a round body.
    Challenge = 4,
}

/// Prover-side operations required by Akita's proof-stream sumcheck drivers.
pub trait SumcheckProverChannel<E> {
    /// Borrow the state for public and proof messages.
    fn state_mut(&mut self) -> &mut ProverChannel;

    /// Return the complete public identity for one sumcheck record.
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId;

    /// Apply scheduled work and draw the challenge for `round`.
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError>;

    /// A clear channel absorbs the input claim as a public value.
    ///
    /// Extension seam: zero knowledge (akita#120). A masked channel skips
    /// this step because the masked messages already bind the claim.
    fn bind_input_claim<F>(&mut self, site: ProtocolSiteId, claim: &E) -> Result<(), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
    {
        public_extensions::<F, E, _>(self.state_mut(), site, slice::from_ref(claim))
    }

    /// Sends one round's coefficients.
    ///
    /// Extension seam: zero knowledge (akita#120). A masked channel masks
    /// the coefficients before sending them.
    fn exchange_round_body<F>(
        &mut self,
        site: ProtocolSiteId,
        coefficients: &mut [E],
    ) -> Result<(), AkitaError>
    where
        F: Field + CanonicalEncoding,
        E: ExtField<F>,
    {
        exchange_extension_group::<F, E, _>(self.state_mut(), site, coefficients)
    }
}

/// Verifier-side operations required by Akita's proof-stream sumcheck drivers.
pub trait SumcheckVerifierChannel<'proof, E> {
    /// Borrow the state for public and proof messages.
    fn state_mut(&mut self) -> &mut VerifierChannel<'proof>;

    /// Return the complete public identity for one sumcheck record.
    fn sumcheck_site(&self, invocation: u32, round: u32, role: SumcheckRole) -> ProtocolSiteId;

    /// Verify scheduled work and draw the challenge for `round`.
    fn round_challenge(&mut self, invocation: u32, round: u32) -> Result<E, AkitaError>;
}

/// Verifier-side sumcheck instance interface.
///
/// Implementations provide the initial claim and the oracle evaluation at the
/// challenge point, enabling the verifier to perform the final consistency check.
pub trait SumcheckInstanceVerifier<E: Field>: Send + Sync {
    /// Number of rounds (i.e. number of variables bound by sumcheck).
    fn num_rounds(&self) -> usize;

    /// Maximum allowed degree for any round univariate polynomial.
    fn degree_bound(&self) -> usize;

    /// The initial claimed sum that this sumcheck instance is proving.
    fn input_claim(&self) -> E;

    /// Compute the expected final evaluation `f(r_0, ..., r_{n-1})` at the
    /// challenge point derived during the protocol.
    ///
    /// # Errors
    ///
    /// May return an error if internal evaluations fail (e.g., malformed
    /// evaluation tables from untrusted proof data).
    fn expected_output_claim(&self, challenges: &[E]) -> Result<E, AkitaError>;
}

/// Map a [`jolt_sumcheck::SumcheckError`] on the verifier path to Akita's
/// canonical [`AkitaError`] classification.
///
/// Shape and public-parameter errors before touching proof bytes map to
/// [`AkitaError::InvalidSetup`] (or [`AkitaError::InvalidSize`] for an empty
/// eq-factored equality point); all proof-reachable failures fail closed as
/// [`AkitaError::InvalidProof`].
pub fn verifier_sumcheck_error<E: Field>(err: SumcheckError<E>) -> AkitaError {
    match err {
        SumcheckError::EqFactoredZeroRounds => AkitaError::InvalidSize {
            expected: 1,
            actual: 0,
        },
        SumcheckError::ZeroDegreeBound
        | SumcheckError::ShapeOverflow { .. }
        | SumcheckError::DegreeOverflow { .. }
        | SumcheckError::RoundCountMismatch { .. }
        | SumcheckError::EqualityPointLengthMismatch { .. } => {
            AkitaError::InvalidSetup(err.to_string())
        }
        _ => AkitaError::InvalidProof,
    }
}

struct VerifierDriverError(AkitaError);

impl From<AkitaError> for VerifierDriverError {
    fn from(err: AkitaError) -> Self {
        Self(err)
    }
}

impl<E: Field> From<SumcheckError<E>> for VerifierDriverError {
    fn from(err: SumcheckError<E>) -> Self {
        Self(verifier_sumcheck_error(err))
    }
}

struct VerifierChannelAdapter<'a, 'proof, F, E, C> {
    channel: &'a mut C,
    invocation: u32,
    round_buf: Vec<E>,
    _proof: PhantomData<&'proof ()>,
    _fields: PhantomData<fn() -> (F, E)>,
}

impl<'proof, F, E, C> VerifierRoundChannel<E> for VerifierChannelAdapter<'_, 'proof, F, E, C>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    type Error = VerifierDriverError;
    type Slots = ();

    fn verify_round<R>(
        &mut self,
        round: usize,
        spec: RoundSpec,
        visit: impl FnOnce(Cow<'_, [E]>, (), E) -> Result<R, Self::Error>,
    ) -> Result<R, Self::Error> {
        let round_id = u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?;
        let body_site =
            self.channel
                .sumcheck_site(self.invocation, round_id, SumcheckRole::RoundBody);
        if spec.width > self.round_buf.capacity() {
            let err: Result<(), AkitaError> = Err(AkitaError::InvalidProof);
            self.channel.state_mut().guard(err)?;
        }
        self.round_buf.clear();
        self.round_buf.resize(spec.width, E::zero());
        exchange_extension_group::<F, E, _>(
            self.channel.state_mut(),
            body_site,
            &mut self.round_buf,
        )?;
        let challenge = self.channel.round_challenge(self.invocation, round_id)?;
        visit(Cow::Borrowed(&self.round_buf), (), challenge)
    }
}

enum ReplayFormat<'a, E> {
    Compressed,
    EqFactored { equality_point: &'a [E] },
}

fn replay_jolt_sumcheck_rounds<'proof, F, E, C>(
    channel: &mut C,
    invocation: u32,
    mut claim: E,
    shape: SumcheckShape,
    format: ReplayFormat<'_, E>,
) -> Result<SumcheckRoundResult<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    // Validate equality-point length and fallibly reserve both challenge and
    // round-wire storage before binding the claim or invoking any channel hook.
    if let ReplayFormat::EqFactored { equality_point } = format {
        shape.validate_eq_factored_len(equality_point.len())?;
    }
    let SumcheckBuffers {
        mut challenges,
        round_wire,
    } = shape.try_alloc_buffers::<F, E>()?;

    let claim_site = channel.sumcheck_site(invocation, 0, SumcheckRole::Claim);
    public_extensions::<F, E, _>(channel.state_mut(), claim_site, slice::from_ref(&claim))?;

    let mut adapter = VerifierChannelAdapter::<F, E, C> {
        channel,
        invocation,
        round_buf: round_wire,
        _proof: PhantomData,
        _fields: PhantomData,
    };
    visit_single_rounds(
        shape.as_jolt(),
        &mut adapter,
        |round, wire, (), challenge| {
            let wire_format = match format {
                ReplayFormat::Compressed => WireFormat::Compressed,
                ReplayFormat::EqFactored { equality_point } => {
                    let &tau = equality_point.get(round).ok_or_else(|| {
                        AkitaError::InvalidSetup(
                            "equality-factored sumcheck round exceeds equality point length".into(),
                        )
                    })?;
                    WireFormat::EqFactored { tau }
                }
            };
            claim = eval_round_wire(wire_format, &wire, claim, challenge);
            challenges.push(challenge);
            Ok(())
        },
    )
    .map_err(|err| err.0)?;

    Ok(SumcheckRoundResult {
        challenges,
        output_claim: claim,
    })
}

/// Verify one standard sumcheck by receiving its messages from Spongefish.
///
/// This function does not accept a structured proof. Counts are bounded by the
/// verifier's public sumcheck parameters before allocation.
pub fn verify_sumcheck<'proof, F, E, C, V>(
    verifier: &V,
    channel: &mut C,
    shape: SumcheckShape,
    invocation: u32,
) -> Result<Vec<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
    V: SumcheckInstanceVerifier<E> + ?Sized,
{
    shape.validate_instance(verifier.num_rounds(), verifier.degree_bound())?;
    let replay =
        verify_sumcheck_rounds::<F, E, C>(channel, invocation, verifier.input_claim(), shape)?;
    if replay.output_claim != verifier.expected_output_claim(&replay.challenges)? {
        return Err(AkitaError::InvalidProof);
    }
    Ok(replay.challenges)
}

/// Receive and replay standard sumcheck rounds before the terminal oracle check.
pub fn verify_sumcheck_rounds<'proof, F, E, C>(
    channel: &mut C,
    invocation: u32,
    claim: E,
    shape: SumcheckShape,
) -> Result<SumcheckRoundResult<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    replay_jolt_sumcheck_rounds::<F, E, C>(
        channel,
        invocation,
        claim,
        shape,
        ReplayFormat::Compressed,
    )
}

/// Verify one equality-factored sumcheck from the argument stream.
pub fn verify_eq_factored_sumcheck<'proof, F, E, C, O>(
    equality_point: &[E],
    input_claim: E,
    shape: SumcheckShape,
    channel: &mut C,
    invocation: u32,
    expected_output_claim: O,
) -> Result<Vec<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
    O: FnOnce(&[E]) -> Result<E, AkitaError>,
{
    let replay = verify_eq_factored_sumcheck_rounds::<F, E, C>(
        equality_point,
        input_claim,
        shape,
        channel,
        invocation,
    )?;
    if replay.output_claim != expected_output_claim(&replay.challenges)? {
        return Err(AkitaError::InvalidProof);
    }
    Ok(replay.challenges)
}

/// Replay equality-factored rounds before receiving and checking a late oracle claim.
pub fn verify_eq_factored_sumcheck_rounds<'proof, F, E, C>(
    equality_point: &[E],
    input_claim: E,
    shape: SumcheckShape,
    channel: &mut C,
    invocation: u32,
) -> Result<SumcheckRoundResult<E>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F>,
    C: SumcheckVerifierChannel<'proof, E>,
{
    replay_jolt_sumcheck_rounds::<F, E, C>(
        channel,
        invocation,
        input_claim,
        shape,
        ReplayFormat::EqFactored { equality_point },
    )
}

/// Sumcheck proof containing one compressed univariate polynomial per round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumcheckProof<E: Field> {
    /// One compressed univariate polynomial per sumcheck round.
    pub round_polys: Vec<CompressedPoly<E>>,
}

impl<E: Valid + Field> Valid for SumcheckProof<E> {
    fn check(&self) -> Result<(), SerializationError> {
        self.round_polys.check()
    }
}

impl<E: Field + AkitaSerialize> AkitaSerialize for SumcheckProof<E> {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        for poly in &self.round_polys {
            poly.serialize_with_mode(&mut writer, compress)?;
        }
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.round_polys
            .iter()
            .map(|p| p.serialized_size(compress))
            .sum()
    }
}

impl<E: Field + Valid + AkitaDeserialize<Context = ()>> AkitaDeserialize for SumcheckProof<E> {
    /// Per-round compact coefficient counts.
    type Context = SumcheckProofShape;
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        ctx: &SumcheckProofShape,
    ) -> Result<Self, SerializationError> {
        let mut round_polys = Vec::new();
        round_polys.try_reserve_exact(ctx.len()).map_err(|_| {
            SerializationError::InvalidData("sumcheck proof allocation failed".to_string())
        })?;
        for degree in ctx {
            round_polys.push(CompressedPoly::deserialize_with_mode(
                &mut reader,
                compress,
                validate,
                degree,
            )?);
        }
        let out = Self { round_polys };
        if matches!(validate, Validate::Yes) {
            out.check()?;
        }
        Ok(out)
    }
}

/// Eq-factored sumcheck proof containing one compressed inner polynomial per round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EqFactoredSumcheckProof<E: Field> {
    /// One eq-factored inner polynomial per sumcheck round.
    pub round_polys: Vec<OmittedConstantPoly<E>>,
}

impl<E: Valid + Field> Valid for EqFactoredSumcheckProof<E> {
    fn check(&self) -> Result<(), SerializationError> {
        self.round_polys.check()
    }
}

impl<E: Field + AkitaSerialize> AkitaSerialize for EqFactoredSumcheckProof<E> {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        for poly in &self.round_polys {
            poly.serialize_with_mode(&mut writer, compress)?;
        }
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.round_polys
            .iter()
            .map(|poly| poly.serialized_size(compress))
            .sum()
    }
}

impl<E: Field + Valid + AkitaDeserialize<Context = ()>> AkitaDeserialize
    for EqFactoredSumcheckProof<E>
{
    /// `(num_rounds, q_degree)` — number of round polynomials and the degree of `q`.
    type Context = EqFactoredSumcheckProofShape;
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
        ctx: &EqFactoredSumcheckProofShape,
    ) -> Result<Self, SerializationError> {
        let (num_rounds, degree) = *ctx;
        let mut round_polys = Vec::new();
        round_polys.try_reserve_exact(num_rounds).map_err(|_| {
            SerializationError::InvalidData(
                "eq-factored sumcheck proof allocation failed".to_string(),
            )
        })?;
        for _ in 0..num_rounds {
            round_polys.push(OmittedConstantPoly::deserialize_with_mode(
                &mut reader,
                compress,
                validate,
                &degree,
            )?);
        }
        let out = Self { round_polys };
        if matches!(validate, Validate::Yes) {
            out.check()?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_params::try_alloc_sumcheck_vec;
    use jolt_field::{Prime128Offset275 as F, Zero};

    struct PanicVerifierChannel;

    impl<'proof> SumcheckVerifierChannel<'proof, F> for PanicVerifierChannel {
        fn state_mut(&mut self) -> &mut VerifierChannel<'proof> {
            panic!("channel state_mut must not be called on invalid shape")
        }

        fn sumcheck_site(&self, _: u32, _: u32, _: SumcheckRole) -> ProtocolSiteId {
            panic!("channel sumcheck_site must not be called on invalid shape")
        }

        fn round_challenge(&mut self, _: u32, _: u32) -> Result<F, AkitaError> {
            panic!("channel round_challenge must not be called on invalid shape")
        }
    }

    struct DummyVerifier {
        rounds: usize,
        degree: usize,
    }

    impl SumcheckInstanceVerifier<F> for DummyVerifier {
        fn num_rounds(&self) -> usize {
            self.rounds
        }

        fn degree_bound(&self) -> usize {
            self.degree
        }

        fn input_claim(&self) -> F {
            F::zero()
        }

        fn expected_output_claim(&self, _: &[F]) -> Result<F, AkitaError> {
            panic!("expected_output_claim must not be called on invalid shape")
        }
    }

    #[test]
    fn sumcheck_shape_rejects_oversized_and_degenerate_shapes() {
        assert!(matches!(
            SumcheckShape::new(usize::MAX, 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        #[cfg(target_pointer_width = "64")]
        assert!(matches!(
            SumcheckShape::new((u32::MAX as usize) + 1, 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            SumcheckShape::new(MAX_SUMCHECK_ROUNDS + 1, 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            SumcheckShape::new(1, 0),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            SumcheckShape::new(1, MAX_SUMCHECK_DEGREE + 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            SumcheckShape::new(1, (isize::MAX as usize) + 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            SumcheckShape::new(1, usize::MAX),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            SumcheckShape::new(2, (usize::MAX / 2) + 1),
            Err(AkitaError::InvalidSetup(_))
        ));

        // Exact cap boundaries remain representable.
        assert!(SumcheckShape::new(MAX_SUMCHECK_ROUNDS, 1).is_ok());
        assert!(SumcheckShape::new(1, MAX_SUMCHECK_DEGREE).is_ok());

        // Fallible element buffer reservations reject byte-capacity overflows cleanly.
        assert!(matches!(
            try_alloc_sumcheck_vec::<F>(usize::MAX),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            try_alloc_sumcheck_vec::<F>((isize::MAX as usize) + 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            try_alloc_sumcheck_vec::<F>((isize::MAX as usize) / core::mem::size_of::<F>() + 1),
            Err(AkitaError::InvalidSetup(_))
        ));
        let buffers = SumcheckShape::new(2, 3)
            .unwrap()
            .try_alloc_buffers::<F, F>()
            .unwrap();
        assert_eq!(buffers.challenges.capacity(), 2);
        assert_eq!(buffers.round_wire.capacity(), 3);
    }

    #[test]
    fn oversized_or_mismatched_shape_fails_before_touching_channel() {
        let mut channel = PanicVerifierChannel;

        // Public shape constructor rejects oversized round counts and degree bounds
        // (including Round 1 and Round 2 counterexamples) before any channel exists.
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

        // Standard public verifier rejects oversized or mismatched instance dimensions
        // before touching the channel.
        let valid_shape = SumcheckShape::new(2, 1).unwrap();
        for (rounds, degree) in [
            (usize::MAX, 1),
            (MAX_SUMCHECK_ROUNDS + 1, 1),
            (1, (isize::MAX as usize) + 1),
            (1, MAX_SUMCHECK_DEGREE + 1),
            (3, 1),
            (2, 2),
        ] {
            let verifier = DummyVerifier { rounds, degree };
            assert!(matches!(
                verify_sumcheck(&verifier, &mut channel, valid_shape, 0),
                Err(AkitaError::InvalidSetup(_))
            ));
        }

        // Eq-factored public verifiers reject mismatched or empty equality points
        // before touching the channel.
        assert!(matches!(
            verify_eq_factored_sumcheck_rounds::<F, F, _>(
                &[F::zero()],
                F::zero(),
                valid_shape,
                &mut channel,
                0,
            ),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            verify_eq_factored_sumcheck::<F, F, _, _>(
                &[F::zero()],
                F::zero(),
                valid_shape,
                &mut channel,
                0,
                |_| panic!("oracle must not be called on invalid shape"),
            ),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            verify_eq_factored_sumcheck_rounds::<F, F, _>(
                &[],
                F::zero(),
                SumcheckShape::new(0, 1).unwrap(),
                &mut channel,
                0,
            ),
            Err(AkitaError::InvalidSize {
                expected: 1,
                actual: 0
            })
        ));
        assert!(matches!(
            verify_eq_factored_sumcheck::<F, F, _, _>(
                &[],
                F::zero(),
                SumcheckShape::new(0, 1).unwrap(),
                &mut channel,
                0,
                |_| panic!("oracle must not be called on empty equality point"),
            ),
            Err(AkitaError::InvalidSize {
                expected: 1,
                actual: 0
            })
        ));
    }
}
