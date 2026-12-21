//! The masked prefix of a zero-knowledge opening.
//!
//! Levels `0..=cut_level` run the ordinary fold verifier over a masked
//! channel. Every witness-dependent message arrives as `m̂ = m + p`, so the
//! replay holds each claim as an affine form over the pads and records the
//! two stage checks of each level ([`check_range_leaf`],
//! [`check_stage2_oracle`]) instead of evaluating them. The checks lower into
//! residual rows only once the auxiliary block has arrived, after the cut
//! (transcript order), and the same lowering serves the pad layout
//! ([`OperandShapeDomain`]) and the prover's auxiliary values
//! ([`ValuesDomain`]).

use crate::claims::{clear_sumcheck, ClaimReplay, SumcheckFormat, SumcheckInstance};
use akita_error::AkitaError;
use akita_transcript::{
    new_verifier_channel, ChallengeCodec, Encoding, FromNarg, PrivateProofChannel, ProofChannel,
    ProtocolContextRecord, ProtocolSiteId, VerifierChannel,
};
use akita_types::{
    check_range_leaf, check_stage2_oracle, grinding_sumcheck_body_site, FoldResponseReplay,
    GrindingReplay, RangeLeaf, Stage2OracleWeights, VerifierGrindingChannel, FIELD_DIGEST_BYTES,
};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use jolt_poly::{Point, HIGH_TO_LOW, LOW_TO_HIGH};
use jolt_sumcheck::{DegreeSchedule, MaskedRound, PadSlots};
use jolt_transcript::ClaimDomain;
use jolt_zk::masking::{
    sumcheck_rows, AffineRow, CommittedPadsView, OperandShapeDomain, PadIndex, PadLayout,
    ResidualRelation, ResidualRows, ResidualVar, RoundFormat, RowsDomain, ValuesDomain, ZkError,
};

/// Domain tag for [`CountingChannel`]'s internal sponge.
const COUNT_MASKED_PREFIX_DOMAIN: &[u8] = b"akita-masked-prefix-count";

/// Zero-buffer counting channel for [`crate::AkitaVerifier::count_masked_prefix`].
///
/// Squeezes public challenges from an internal empty-proof sponge and advances
/// `view` on every private exchange without allocating or reading any proof
/// byte buffer.
pub(crate) struct CountingChannel<'a> {
    sponge: VerifierChannel<'static>,
    view: &'a mut CommittedPadsView<()>,
}

impl<'a> CountingChannel<'a> {
    pub(crate) fn new(view: &'a mut CommittedPadsView<()>) -> Self {
        Self {
            sponge: new_verifier_channel(COUNT_MASKED_PREFIX_DOMAIN, &[]),
            view,
        }
    }
}

impl ProofChannel for CountingChannel<'_> {
    fn context(&mut self, _record: ProtocolContextRecord) {}

    fn public(&mut self, bytes: &[u8]) {
        self.sponge.public(bytes);
    }

    fn exchange<T: Encoding + FromNarg + Copy>(&mut self, _: &mut [T]) -> Result<(), AkitaError> {
        Err(AkitaError::UnsupportedSchedule(
            "a clear message was sent on a masked counting channel".into(),
        ))
    }

    fn challenges<E: ChallengeCodec>(&mut self, len: usize) -> Result<Vec<E>, AkitaError> {
        self.sponge.challenges(len)
    }

    fn challenge_message<T>(
        &mut self,
        len: usize,
        decode: impl FnOnce(&[u8]) -> Result<T, AkitaError>,
    ) -> Result<T, AkitaError> {
        self.sponge.challenge_message(len, decode)
    }

    fn guard<T>(&mut self, result: Result<T, AkitaError>) -> Result<T, AkitaError> {
        result
    }
}

impl<F: Field + CanonicalEncoding> PrivateProofChannel<F> for CountingChannel<'_> {
    fn exchange_private_extension_group<E: ExtField<F>>(
        &mut self,
        _site: ProtocolSiteId,
        values: &mut [E],
    ) -> Result<PadSlots, AkitaError> {
        values.fill(E::zero());
        self.view.take(values.len()).map_err(AkitaError::from)
    }

    fn exchange_public<T: Encoding + FromNarg + Copy>(
        &mut self,
        _messages: &mut [T],
    ) -> Result<(), AkitaError> {
        Ok(())
    }

    fn is_masked(&self) -> bool {
        true
    }
}

impl VerifierGrindingChannel<'static> for CountingChannel<'_> {
    fn clear_state(&mut self) -> &mut VerifierChannel<'static> {
        &mut self.sponge
    }
}

/// One stage check of a masked level, on claims held as affine forms over
/// the pads.
#[derive(Clone, Debug, PartialEq, Eq)]
enum MaskedCheck<F> {
    /// [`check_range_leaf`] on the range image and Stage 1's running claim.
    RangeLeaf {
        leaf: RangeLeaf<F>,
        range_image: AffineRow<F>,
        claim: AffineRow<F>,
    },
    /// [`check_stage2_oracle`] on the witness evaluation and Stage 2's
    /// running claim.
    Stage2Oracle {
        weights: Stage2OracleWeights<F>,
        witness_eval: AffineRow<F>,
        claim: AffineRow<F>,
    },
}

/// The fold verifier's replay at masked levels: a grinding replay over a
/// masked channel (the verifier's, or the counting view's), and the stage
/// checks recorded so far.
pub(crate) struct MaskedReplay<'g, G, F> {
    grinding: &'g mut G,
    checks: Vec<MaskedCheck<F>>,
    cut: CompressedCut,
    base_pads: usize,
    proved_stage2: core::slice::Iter<'g, Stage2OracleWeights<F>>,
}

impl<'g, G, F> MaskedReplay<'g, G, F> {
    pub(crate) fn new(
        grinding: &'g mut G,
        cut: CompressedCut,
        base_pads: usize,
        proved_stage2: &'g [Stage2OracleWeights<F>],
    ) -> Self {
        Self {
            grinding,
            checks: Vec::new(),
            cut,
            base_pads,
            proved_stage2: proved_stage2.iter(),
        }
    }

    pub(crate) fn into_checks(self) -> RecordedMaskedChecks<F> {
        RecordedMaskedChecks(self.checks)
    }
}

/// Recorded stage checks of a masked prefix replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RecordedMaskedChecks<F>(Vec<MaskedCheck<F>>);

/// The cut level's successor message: `u_a`, an image of `image_len`
/// coefficients, sent as its `payload_len`-coefficient compression.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompressedCut {
    pub(crate) level: u32,
    pub(crate) image_len: usize,
    pub(crate) payload_len: usize,
}

/// Ensure `slots` lies entirely within the prefix's base pad range `0..base_pads`.
fn check_base_slots(slots: PadSlots, base_pads: usize) -> Result<(), AkitaError> {
    if slots
        .start
        .checked_add(slots.len)
        .is_none_or(|end| end > base_pads)
    {
        return Err(AkitaError::InvalidSetup(
            "masked prefix exceeded its base pad range".into(),
        ));
    }
    Ok(())
}

/// The masked value received in `slots`: one value of the pad field, one pad,
/// strictly inside `0..base_pads`.
fn masked_claim<F: Field>(
    masked: F,
    slots: PadSlots,
    base_pads: usize,
) -> Result<AffineRow<F>, AkitaError> {
    if slots.len != 1 {
        return Err(AkitaError::InvalidSetup(
            "a masked claim takes exactly one pad".into(),
        ));
    }
    check_base_slots(slots, base_pads)?;
    Ok(AffineRow::masked(masked, PadIndex(slots.start)))
}

fn clear_only<T>() -> Result<T, AkitaError> {
    Err(AkitaError::UnsupportedSchedule(
        "a masked level runs only the base-field, basis-8, ℓ∞ stage checks".into(),
    ))
}

impl<G: GrindingReplay, F> GrindingReplay for MaskedReplay<'_, G, F> {
    type State = G::State;

    const COUNTS_ONLY: bool = G::COUNTS_ONLY;

    fn state_mut(&mut self) -> &mut G::State {
        self.grinding.state_mut()
    }

    fn poison(&mut self) {
        self.grinding.poison();
    }

    fn check_public(&mut self, holds: bool) -> Result<(), AkitaError> {
        self.grinding.check_public(holds)
    }

    fn grind_query(&mut self, site: akita_params::GrindingSite) -> Result<(), AkitaError> {
        self.grinding.grind_query(site)
    }
}

impl<G: FoldResponseReplay, F> FoldResponseReplay for MaskedReplay<'_, G, F> {
    fn read_fold_response(&mut self, site: akita_params::GrindingSite) -> Result<u32, AkitaError> {
        self.grinding.read_fold_response(site)
    }

    fn record_fold_challenges(
        &mut self,
        level: u32,
        group: u32,
        coordinate_count: usize,
    ) -> Result<(), AkitaError> {
        self.grinding
            .record_fold_challenges(level, group, coordinate_count)
    }
}

/// The masked replay: claims are affine forms over the pads, and the stage
/// checks are recorded for [`MaskedPrefix`]. Each claim consumes one pad in the claim field.
impl<'proof, F, E, G> ClaimReplay<F, E> for MaskedReplay<'_, G, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + ChallengeCodec + 'static,
    G: FoldResponseReplay<State: PrivateProofChannel<F> + VerifierGrindingChannel<'proof>>,
{
    type Claim = AffineRow<E>;

    fn constant(value: E) -> AffineRow<E> {
        AffineRow::constant(value)
    }

    fn add(lhs: &AffineRow<E>, rhs: &AffineRow<E>) -> AffineRow<E> {
        lhs.add_scaled(rhs, E::one())
    }

    fn scale(value: &AffineRow<E>, scale: E) -> AffineRow<E> {
        value.scale(scale)
    }

    fn clear_path(_: E) -> Result<AffineRow<E>, AkitaError> {
        clear_only()
    }

    fn clear_values(_: &[AffineRow<E>]) -> Result<&[E], AkitaError> {
        clear_only()
    }

    fn successor_payload_len(&self, level: u32, image_len: usize) -> Result<usize, AkitaError> {
        if level != self.cut.level {
            return Ok(image_len);
        }
        if image_len != self.cut.image_len {
            return Err(AkitaError::InvalidSetup(
                "the cut's successor image differs from the residual commitment".into(),
            ));
        }
        // Counting never uses the cut payload and must not allocate
        // proportionally to the codec's reported width.
        if G::COUNTS_ONLY {
            return Ok(0);
        }
        Ok(self.cut.payload_len)
    }

    fn receive_field_digest(
        &mut self,
        _: ProtocolSiteId,
    ) -> Result<[u8; FIELD_DIGEST_BYTES], AkitaError> {
        clear_only()
    }

    fn receive_public_field_group(
        &mut self,
        site: ProtocolSiteId,
        value_count: usize,
    ) -> Result<Vec<F>, AkitaError> {
        if G::COUNTS_ONLY {
            let mut values = Vec::new();
            values
                .try_reserve_exact(value_count)
                .map_err(|_| AkitaError::InvalidProof)?;
            values.resize(value_count, F::zero());
            return Ok(values);
        }
        akita_transcript::receive_field_group(
            self.grinding.state_mut().clear_state(),
            site,
            value_count,
        )
    }

    fn receive_field_group(&mut self, _: ProtocolSiteId, _: usize) -> Result<Vec<F>, AkitaError> {
        clear_only()
    }

    /// The openings bind nothing on a masked channel: the masked messages
    /// they derive from already do. The setup-prefix evaluation stays
    /// public.
    fn bind_openings(
        &mut self,
        level: u32,
        prefix: Option<&E>,
        _openings: &[AffineRow<E>],
    ) -> Result<(), AkitaError> {
        akita_types::bind_fold_openings::<F, E, _>(self.grinding, level, prefix, &[])
    }

    /// Receives the masked rounds and lowers them with `jolt-zk`'s
    /// `sumcheck_rows`: the omitted coefficient of each round is solved from
    /// the running claim, so the rounds add no row and the running claim is an
    /// affine form over the pads.
    fn single_sumcheck(
        &mut self,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
        instance: SumcheckInstance<E>,
        input: AffineRow<E>,
    ) -> Result<(Vec<E>, AffineRow<E>), AkitaError> {
        let mut rounds = Vec::with_capacity(instance.rounds);
        for round in 0..instance.rounds {
            let round_id = u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?;
            let mut wire = vec![E::zero(); instance.degree];
            let slots = self.grinding.state_mut().exchange_private_extension_group(
                grinding_sumcheck_body_site(protocol, level, stage, instance.invocation, round_id),
                &mut wire,
            )?;
            check_base_slots(slots, self.base_pads)?;
            let challenge = self.grinding.grinded_ext_challenge::<E>(
                akita_params::GrindingSite::SumcheckRound {
                    protocol,
                    level,
                    stage,
                    round: round_id,
                },
            )?;
            rounds.push(MaskedRound {
                wire,
                slots,
                challenge,
            });
        }
        let format = match instance.format {
            SumcheckFormat::Compressed => RoundFormat::Compressed,
            SumcheckFormat::EqFactored { equality_point } => RoundFormat::EqFactored {
                equality_point: Point::<LOW_TO_HIGH, E>::low_to_high(equality_point),
            },
        };
        let mut unused = ResidualRelation::new(PadLayout::new(self.base_pads, 0)?, 0);
        let output = sumcheck_rows(
            &mut unused,
            input,
            &rounds,
            &DegreeSchedule::uniform(instance.rounds, instance.degree),
            &format,
        )?;
        if unused.rows().next().is_some() {
            return Err(AkitaError::Internal(
                "a one-omitted round format lowered into a row".into(),
            ));
        }
        Ok((rounds.iter().map(|round| round.challenge).collect(), output))
    }

    fn public_sumcheck(
        &mut self,
        protocol: akita_params::SumcheckProtocol,
        level: u32,
        stage: u32,
        instance: SumcheckInstance<E>,
        input: E,
    ) -> Result<(Vec<E>, E), AkitaError> {
        if G::COUNTS_ONLY {
            let mut challenges = Vec::with_capacity(instance.rounds);
            for round in 0..instance.rounds {
                let round_id = u32::try_from(round).map_err(|_| AkitaError::InvalidProof)?;
                challenges.push(self.grinding.grinded_ext_challenge::<E>(
                    akita_params::GrindingSite::SumcheckRound {
                        protocol,
                        level,
                        stage,
                        round: round_id,
                    },
                )?);
            }
            return Ok((challenges, E::zero()));
        }
        clear_sumcheck::<F, E, _>(self.grinding, protocol, level, stage, instance, input)
    }

    fn range_image(&mut self, level: u32, stage: u32) -> Result<AffineRow<E>, AkitaError> {
        let (masked, slots) =
            akita_types::stage1_range_image::<F, E, _>(self.grinding, level, stage, E::zero())?;
        masked_claim(masked, slots, self.base_pads)
    }

    fn witness_eval(&mut self, level: u32) -> Result<AffineRow<E>, AkitaError> {
        let (masked, slots) =
            akita_types::stage2_w_eval::<F, E, _>(self.grinding, level, E::zero())?;
        masked_claim(masked, slots, self.base_pads)
    }

    /// Both claims are formed from the same openings with public
    /// coefficients, so the check is on those coefficients: it needs no row.
    fn check_equal(&mut self, lhs: &AffineRow<E>, rhs: &AffineRow<E>) -> Result<(), AkitaError> {
        let difference = lhs.add_scaled(rhs, -E::one());
        if difference.constant.is_zero()
            && difference
                .terms
                .iter()
                .all(|(_, coefficient)| coefficient.is_zero())
        {
            Ok(())
        } else {
            Err(AkitaError::InvalidProof)
        }
    }

    fn check_range_leaf(
        &mut self,
        leaf: RangeLeaf<E>,
        range_image: AffineRow<E>,
        claim: AffineRow<E>,
    ) -> Result<(), AkitaError> {
        self.checks.push(MaskedCheck::RangeLeaf {
            leaf,
            range_image,
            claim,
        });
        Ok(())
    }

    fn next_proved_stage2_weights(&mut self) -> Option<Stage2OracleWeights<E>> {
        self.proved_stage2.next().copied()
    }

    fn check_stage2_oracle(
        &mut self,
        weights: Stage2OracleWeights<E>,
        witness_eval: AffineRow<E>,
        claim: AffineRow<E>,
    ) -> Result<(), AkitaError> {
        self.checks.push(MaskedCheck::Stage2Oracle {
            weights,
            witness_eval,
            claim,
        });
        Ok(())
    }
}

/// The hand-off at the cut, as one value: the residual relation's
/// `Witness(0)` is the evaluation of the `w_k` that `commitment` (`cm(u_a)`,
/// as this verifier received it) commits to, at `point`, and the cut row
/// equates it with the cut level's masked Stage-2 witness evaluation. The
/// residual back end opens `commitment` at `point` and nothing else, so
/// neither can drift from the row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualClaim<F, B> {
    cut_level: u32,
    point: Point<HIGH_TO_LOW, F>,
    witness_eval: AffineRow<F>,
    commitment: Vec<B>,
}

impl<F: Field, B> ResidualClaim<F, B> {
    /// The residual relation variable this claim defines.
    pub const WITNESS: ResidualVar = ResidualVar::Witness(0);

    /// Build the claim of a replay that ended at `cut_level` with Stage-2
    /// challenges `challenges` (round order) on a `w_k` of `witness_len`
    /// digits, and received `commitment`.
    pub(crate) fn new(
        cut_level: u32,
        challenges: Vec<F>,
        witness_len: usize,
        witness_eval: AffineRow<F>,
        commitment: Vec<B>,
    ) -> Self {
        Self {
            cut_level,
            point: akita_types::residual_point(challenges, witness_len),
            witness_eval,
            commitment,
        }
    }

    /// The last masked level.
    pub fn cut_level(&self) -> u32 {
        self.cut_level
    }

    /// The evaluation point of `w_k`: `r₂` as `HIGH_TO_LOW`, padded with
    /// leading zeros to `w_k`'s variable count ([`akita_types::residual_point`]).
    pub fn point(&self) -> &Point<HIGH_TO_LOW, F> {
        &self.point
    }

    /// `cm(u_a)`, the compressed outer commitment to `w_k` this verifier
    /// received; the Σ-protocol's response proof opens it to `u_a`.
    pub fn commitment(&self) -> &[B] {
        &self.commitment
    }

    /// The cut level's masked witness evaluation.
    pub fn witness_eval(&self) -> &AffineRow<F> {
        &self.witness_eval
    }

    /// The cut row, `Witness(0) − w̃_k(r₂) = 0`.
    fn row(&self) -> AffineRow<F> {
        AffineRow::variable(Self::WITNESS).add_scaled(&self.witness_eval, -F::one())
    }
}

fn lower_checks<F: Field, D: ClaimDomain<F>>(
    checks: &[MaskedCheck<F>],
    domain: &mut D,
    mut lift: impl FnMut(&AffineRow<F>) -> Result<D::Value, D::Error>,
) -> Result<(), D::Error> {
    for check in checks {
        match check {
            MaskedCheck::RangeLeaf {
                leaf,
                range_image,
                claim,
            } => check_range_leaf(domain, leaf, lift(range_image)?, lift(claim)?)?,
            MaskedCheck::Stage2Oracle {
                weights,
                witness_eval,
                claim,
            } => check_stage2_oracle(domain, weights, lift(witness_eval)?, lift(claim)?)?,
        }
    }
    Ok(())
}

/// The pad-layout summary produced by [`crate::AkitaVerifier::count_masked_prefix`].
///
/// Exposes only the base pads consumed by the masked prefix and its
/// stage-check operand shape. It carries no residual claim, no decoded values,
/// and no residual rows, so a counting replay cannot be mistaken for a
/// verified opening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedPrefixLayout<F> {
    checks: Vec<MaskedCheck<F>>,
    prefix_pads: usize,
}

impl<F: Field> MaskedPrefixLayout<F> {
    pub(crate) fn new(checks: RecordedMaskedChecks<F>, prefix_pads: usize) -> Self {
        Self {
            checks: checks.0,
            prefix_pads,
        }
    }

    /// Number of base message pads consumed by the masked prefix itself.
    #[must_use]
    pub const fn prefix_pads(&self) -> usize {
        self.prefix_pads
    }

    /// Counts the auxiliary slots and records the product operands of the
    /// stage checks in the pad layout's shape routine.
    ///
    /// # Errors
    ///
    /// As [`OperandShapeDomain`].
    pub fn shape(&self, shape: &mut OperandShapeDomain) -> Result<(), ZkError> {
        lower_checks(&self.checks, shape, |form| {
            Ok(form.as_masked_operand().map(|operand| operand.pad))
        })
    }
}

/// The masked prefix of a zero-knowledge opening, after the replay of levels
/// `0..=cut_level`: the stage checks of every masked level, in transcript
/// order, and the [`ResidualClaim`] at the cut.
///
/// Each check lowers through the one formula in `akita-types`, in any
/// [`ClaimDomain`]: residual rows ([`rows`](Self::rows)), the pad layout's
/// auxiliary slots and operands ([`shape`](Self::shape)), or the prover's
/// auxiliary values ([`auxiliary_values`](Self::auxiliary_values)). Each
/// masked level lowers into three products and one auxiliary slot.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the masked prefix's stage checks hold only once its rows are checked"]
pub struct MaskedPrefix<F, B> {
    checks: Vec<MaskedCheck<F>>,
    claim: ResidualClaim<F, B>,
    layout: PadLayout,
    consumed_base_pads: usize,
}

impl<F: Field, B> MaskedPrefix<F, B> {
    pub(crate) fn new(
        checks: RecordedMaskedChecks<F>,
        claim: ResidualClaim<F, B>,
        layout: PadLayout,
        consumed_base_pads: usize,
    ) -> Self {
        Self {
            checks: checks.0,
            claim,
            layout,
            consumed_base_pads,
        }
    }

    /// The pad layout validated during prefix replay.
    #[must_use]
    pub fn layout(&self) -> &PadLayout {
        &self.layout
    }

    /// The pad cursor position immediately after prefix replay finished.
    #[must_use]
    pub const fn consumed_base_pads(&self) -> usize {
        self.consumed_base_pads
    }

    /// The hand-off at the cut.
    pub fn residual_claim(&self) -> &ResidualClaim<F, B> {
        &self.claim
    }

    /// Lowers every stage check, in transcript order, into `domain`, with
    /// each recorded claim mapped into the domain by `lift`.
    ///
    /// # Errors
    ///
    /// The domain's error.
    pub fn lower<D: ClaimDomain<F>>(
        &self,
        domain: &mut D,
        lift: impl FnMut(&AffineRow<F>) -> Result<D::Value, D::Error>,
    ) -> Result<(), D::Error> {
        lower_checks(&self.checks, domain, lift)
    }

    /// Counts the auxiliary slots and records the product operands of the
    /// stage checks in the pad layout's shape routine.
    ///
    /// # Errors
    ///
    /// As [`OperandShapeDomain`].
    pub fn shape(&self, shape: &mut OperandShapeDomain) -> Result<(), ZkError> {
        self.lower(shape, |form| {
            Ok(form.as_masked_operand().map(|operand| operand.pad))
        })
    }

    /// The auxiliary values of the stage checks, in slot order, under the
    /// committed `pads`. The prover sends them, masked, in the auxiliary
    /// block.
    ///
    /// # Errors
    ///
    /// [`ZkError`] if a claim names a pad outside `pads` or a decoded check
    /// fails.
    pub fn auxiliary_values(&self, pads: &[F]) -> Result<Vec<F>, ZkError> {
        let mut values = ValuesDomain::default();
        self.lower(&mut values, |form| form.evaluate(pads, &[]))?;
        Ok(values.auxiliary)
    }

    /// The residual rows over `masked_auxiliary`, the received auxiliary
    /// block of the masked prefix sitting at `auxiliary_slots` in the pad
    /// schedule.
    pub fn rows<'r>(
        &'r self,
        masked_auxiliary: &'r [F],
        auxiliary_slots: PadSlots,
    ) -> MaskedPrefixRows<'r, F, B> {
        MaskedPrefixRows {
            prefix: self,
            masked_auxiliary,
            auxiliary_slots,
        }
    }
}

/// [`MaskedPrefix`]'s rows over a received auxiliary block.
pub struct MaskedPrefixRows<'r, F, B> {
    prefix: &'r MaskedPrefix<F, B>,
    masked_auxiliary: &'r [F],
    auxiliary_slots: PadSlots,
}

impl<F: Field, B> ResidualRows<F> for MaskedPrefixRows<'_, F, B> {
    type Error = ZkError;

    /// Every stage check's rows, then the cut row
    /// `Witness(0) − w̃_k(r₂) = 0`, which hands the cut level's witness
    /// evaluation to the residual commitment's evaluation claim at `r₂`.
    fn append_rows(&self, relation: &mut ResidualRelation<F>) -> Result<(), ZkError> {
        if relation.layout != self.prefix.layout {
            return Err(ZkError::InvalidLayout {
                reason: "residual relation pad layout differs from the verified masked prefix",
            });
        }
        if self.auxiliary_slots.start < self.prefix.consumed_base_pads {
            return Err(ZkError::InvalidLayout {
                reason: "auxiliary pad slots overlap the verified masked prefix's base pads",
            });
        }
        let mut rows = RowsDomain::new(relation, self.masked_auxiliary, self.auxiliary_slots)?;
        self.prefix.lower(&mut rows, |form| Ok(form.clone()))?;
        rows.finish()?;
        relation.affine.push(self.prefix.claim.row());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{One, Prime128Offset6A23801F as F, Zero};

    #[test]
    fn residual_point_reverses_challenges_and_pads_the_high_bits() {
        let low = F::one();
        let high = low + low;
        let point = akita_types::residual_point(vec![low, high], 5);
        assert_eq!(point.as_slice(), &[F::zero(), high, low]);

        let widest = akita_types::residual_point(vec![low], usize::MAX);
        assert_eq!(widest.len(), usize::BITS as usize);
        assert_eq!(widest.as_slice().last(), Some(&low));
    }

    #[test]
    fn base_slot_checks_forbid_crossing_into_auxiliary_range() {
        assert!(masked_claim(F::one(), PadSlots { start: 3, len: 1 }, 4).is_ok());
        assert!(matches!(
            masked_claim(F::one(), PadSlots { start: 4, len: 1 }, 4),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            masked_claim(F::one(), PadSlots { start: 0, len: 2 }, 4),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(check_base_slots(PadSlots { start: 2, len: 2 }, 4).is_ok());
        assert!(matches!(
            check_base_slots(PadSlots { start: 3, len: 2 }, 4),
            Err(AkitaError::InvalidSetup(_))
        ));
        assert!(matches!(
            check_base_slots(
                PadSlots {
                    start: usize::MAX,
                    len: 1
                },
                usize::MAX
            ),
            Err(AkitaError::InvalidSetup(_))
        ));
    }

    /// Type-level isolation: `MaskedPrefixLayout` is distinct from `MaskedPrefix`
    /// and exposes only pad-layout shape, never a `ResidualClaim` or `ResidualRows`.
    #[test]
    fn counting_layout_is_distinct_from_verified_prefix() {
        assert_ne!(
            std::any::TypeId::of::<MaskedPrefixLayout<F>>(),
            std::any::TypeId::of::<MaskedPrefix<F, F>>()
        );
        let layout_summary = MaskedPrefixLayout::<F>::new(RecordedMaskedChecks(Vec::new()), 7);
        assert_eq!(layout_summary.prefix_pads(), 7);
        let mut shape = OperandShapeDomain::new(9);
        layout_summary.shape(&mut shape).unwrap();
        let pad_layout = shape.layout().unwrap();
        assert_eq!(pad_layout.num_pads, 9);
        assert_eq!(pad_layout.auxiliary, 9..9);
    }

    #[test]
    fn masked_prefix_rows_rejects_layout_or_cursor_mismatch() {
        let layout = PadLayout::new(4, 1).unwrap();
        let claim = ResidualClaim::new(
            1,
            vec![F::zero()],
            2,
            AffineRow::masked(F::one(), PadIndex(3)),
            vec![F::zero()],
        );
        let prefix = MaskedPrefix::new(RecordedMaskedChecks(Vec::new()), claim, layout.clone(), 4);

        let wrong_layout = PadLayout::new(5, 1).unwrap();
        let mut wrong_relation = ResidualRelation::new(wrong_layout, 1);
        assert!(matches!(
            prefix
                .rows(&[], PadSlots { start: 4, len: 0 })
                .append_rows(&mut wrong_relation),
            Err(ZkError::InvalidLayout { .. })
        ));

        let mut overlap_relation = ResidualRelation::new(layout, 1);
        assert!(matches!(
            prefix
                .rows(&[], PadSlots { start: 3, len: 0 })
                .append_rows(&mut overlap_relation),
            Err(ZkError::InvalidLayout { .. })
        ));
    }
}
