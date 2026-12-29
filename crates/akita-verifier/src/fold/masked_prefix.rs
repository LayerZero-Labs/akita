//! The zero-knowledge opening's verifier side up to the cut: the fold verifier
//! replayed over a masked channel through levels `0..=cut_level`, stopping
//! after the cut level's Stage 2.

use super::root::verify_root;
use super::suffix::{verify_suffix_level, SuffixVerifierState};
use super::verify::OpeningPlan;
use super::NextWitness;
use crate::masked::{
    CompressedCut, CountingChannel, MaskedPrefix, MaskedPrefixLayout, MaskedReplay,
    RecordedMaskedChecks, ResidualClaim,
};
use crate::AkitaVerifier;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::zk::{AdmittedZkSchedule, ResidualGeometry};
use akita_params::BasisMode;
use akita_serialization::{AkitaSerialize, Valid};
use akita_transcript::{PrivateProofChannel, VerifierChannel};
use akita_types::zk::ImageCompression;
use akita_types::{
    CommittedGroup, CountingGrinding, FoldResponseReplay, FpExtEncoding, GroupBatchStatement,
    MaskedOpeningClaims, MaskedVerifierChannel, OpeningClaims, Stage2OracleWeights,
    VerifierGrinding, VerifierGrindingChannel, MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, PseudoMersenne, Ring};
use jolt_zk::masking::{CommittedPadsView, ResidualVar};

/// Ensure every masked statement form references only pads strictly before the
/// entry cursor `entry_cursor` (never the next unconsumed pad, any later base
/// pad, any auxiliary pad, or a residual witness variable).
fn validate_statement_pads<F>(
    openings: &MaskedOpeningClaims<F>,
    entry_cursor: usize,
) -> Result<(), AkitaError> {
    for form in openings {
        if form.terms.iter().any(|(var, _)| match var {
            ResidualVar::Pad(pad) => pad.0 >= entry_cursor,
            ResidualVar::Witness(_) => true,
        }) {
            return Err(AkitaError::InvalidSetup(
                "masked statement claim references an unconsumed or invalid pad".into(),
            ));
        }
    }
    Ok(())
}

impl<Cfg> AkitaVerifier<Cfg>
where
    Cfg: CommitmentConfig,
    Cfg::Field: Field + CanonicalEncoding + AkitaSerialize + PseudoMersenne + Valid,
    Cfg::ExtField: FpExtEncoding<Cfg::Field> + ExtField<Cfg::Field> + Ring + AkitaSerialize + Valid,
{
    /// Replays levels `0..=cut_level` of a zero-knowledge opening over the
    /// masked channel of `pads` on `state`, and returns the masked prefix: its
    /// stage checks, to lower into residual rows once the auxiliary block has
    /// arrived, and the [`ResidualClaim`] at the cut.
    ///
    /// `statement` supplies the commitments, points, and schedule selection;
    /// its evaluations are not read. The claims are `openings`, affine forms
    /// over pads strictly before `pads.used()` in group order.
    ///
    /// Before calling this method, absorb the pad commitment and then the
    /// masked statement claims into `state`. Consume the statement pads from
    /// `pads` in the same order.
    ///
    /// A successful replay leaves the stage checks and the residual opening
    /// pending. The caller must verify both before accepting the opening.
    ///
    /// The cut level sends `u_a` as its compression under `compression`, the
    /// response proof's chain; the [`ResidualClaim`] holds that payload.
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidSetup`] or [`AkitaError::UnsupportedSchedule`] if
    /// the selected schedule is not an admitted zero-knowledge schedule
    /// (`ZkOpeningSchedule::admit`), if any statement claim references a pad at
    /// or beyond `pads.used()`, if any private exchange crosses into the
    /// auxiliary pad range, or if `compression` reports an oversized payload
    /// width; and the fold verifier's errors otherwise.
    #[tracing::instrument(skip_all, name = "AkitaVerifier::verify_masked_prefix")]
    pub fn verify_masked_prefix<C>(
        &self,
        state: &mut VerifierChannel<'_>,
        pads: &mut CommittedPadsView<C>,
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        openings: MaskedOpeningClaims<Cfg::ExtField>,
        compression: &dyn ImageCompression<Cfg::Field>,
        basis: BasisMode,
    ) -> Result<MaskedPrefix<Cfg::ExtField, Cfg::Field>, AkitaError> {
        self.replay_masked_prefix(state, pads, statement, openings, compression, basis, None)
    }

    /// Lowers the local prover's own masked prefix into the same checks as
    /// [`Self::verify_masked_prefix`], with the Stage 2 oracle weights the
    /// prover read from its folded tables in place of the setup scan.
    ///
    /// The weights are trusted, so only the prover that wrote the proof bytes
    /// in `state` may call this. A verifier of a received proof calls
    /// [`Self::verify_masked_prefix`], which recomputes them. Verifier builds
    /// do not have this method: it needs this crate's `prover` feature.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_masked_prefix`], and [`AkitaError::InvalidInput`] if
    /// `weights` does not hold one entry per prefix level.
    #[cfg(feature = "prover")]
    #[allow(clippy::too_many_arguments)]
    pub fn lower_proved_masked_prefix<C>(
        &self,
        state: &mut VerifierChannel<'_>,
        pads: &mut CommittedPadsView<C>,
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        openings: MaskedOpeningClaims<Cfg::ExtField>,
        compression: &dyn ImageCompression<Cfg::Field>,
        basis: BasisMode,
        weights: &akita_types::FoldedStage2Weights<Cfg::ExtField>,
    ) -> Result<MaskedPrefix<Cfg::ExtField, Cfg::Field>, AkitaError> {
        self.replay_masked_prefix(
            state,
            pads,
            statement,
            openings,
            compression,
            basis,
            Some(weights.levels()),
        )
    }

    /// The masked prefix replay behind both entry points. `proved_stage2` is
    /// `None` for a received proof, which recomputes the Stage 2 weights.
    #[allow(clippy::too_many_arguments)]
    #[tracing::instrument(skip_all, name = "masked_prefix")]
    fn replay_masked_prefix<C>(
        &self,
        state: &mut VerifierChannel<'_>,
        pads: &mut CommittedPadsView<C>,
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        openings: MaskedOpeningClaims<Cfg::ExtField>,
        compression: &dyn ImageCompression<Cfg::Field>,
        basis: BasisMode,
        proved_stage2: Option<&[Stage2OracleWeights<Cfg::ExtField>]>,
    ) -> Result<MaskedPrefix<Cfg::ExtField, Cfg::Field>, AkitaError> {
        let selection = statement.selection();
        let claims = statement.into_claims();
        let (opening, cut) =
            self.plan_masked_opening(selection, &claims, &openings, compression, basis)?;
        if proved_stage2.is_some_and(|weights| weights.len() != cut.level as usize + 1) {
            return Err(AkitaError::InvalidInput(
                "prover Stage 2 weight count differs from prefix levels".into(),
            ));
        }
        let layout = pads.layout().clone();
        let base_pads = layout.auxiliary.start;
        let entry_cursor = pads.used();
        if entry_cursor > base_pads {
            return Err(AkitaError::InvalidSetup(
                "pad cursor already crossed into the auxiliary pad range".into(),
            ));
        }
        validate_statement_pads(&openings, entry_cursor)?;
        let result = (|| {
            tracing::info_span!("verify_bind_instance")
                .in_scope(|| akita_transcript::bind_instance(state, &opening.descriptor_bytes))?;
            let (checks, claim) = {
                let mut channel = MaskedVerifierChannel::new(state, pads);
                let mut grinding = VerifierGrinding::new(&mut channel, &opening.grinding_plan);
                let replayed = self.replay_masked_levels(
                    &mut grinding,
                    &opening,
                    &claims,
                    openings,
                    basis,
                    cut,
                    base_pads,
                    proved_stage2.unwrap_or_default(),
                )?;
                grinding.finish_through(cut.level)?;
                replayed
            };
            let consumed_base_pads = pads.used();
            if consumed_base_pads > base_pads {
                return Err(AkitaError::InvalidSetup(
                    "masked prefix exceeded its base pad range".into(),
                ));
            }
            Ok(MaskedPrefix::new(checks, claim, layout, consumed_base_pads))
        })();
        if result.is_err() {
            let _ = akita_transcript::reject(state);
        }
        result
    }

    /// Derives the pad-layout contribution of levels `0..=cut_level` over
    /// `view`, a counting view of the pad schedule
    /// (`CommittedPadsView::counting`), without allocating or reading a
    /// synthetic proof byte stream.
    ///
    /// Returns a [`MaskedPrefixLayout`] that exposes only the prefix's pad
    /// count and [`MaskedPrefixLayout::shape`]; it carries no residual claim
    /// and cannot emit residual rows.
    ///
    /// # Errors
    ///
    /// As [`verify_masked_prefix`](Self::verify_masked_prefix), except that
    /// no proof bytes or proof-of-work nonces are read or verified.
    #[tracing::instrument(skip_all, name = "AkitaVerifier::count_masked_prefix")]
    pub fn count_masked_prefix(
        &self,
        view: &mut CommittedPadsView<()>,
        statement: GroupBatchStatement<'_, Cfg::ExtField, Cfg::Field>,
        openings: MaskedOpeningClaims<Cfg::ExtField>,
        compression: &dyn ImageCompression<Cfg::Field>,
        basis: BasisMode,
    ) -> Result<MaskedPrefixLayout<Cfg::ExtField>, AkitaError> {
        let selection = statement.selection();
        let claims = statement.into_claims();
        let (opening, cut) =
            self.plan_masked_opening(selection, &claims, &openings, compression, basis)?;
        let base_pads = view.layout().auxiliary.start;
        let start_pads = view.used();
        if start_pads > base_pads {
            return Err(AkitaError::InvalidSetup(
                "pad cursor already crossed into the auxiliary pad range".into(),
            ));
        }
        validate_statement_pads(&openings, start_pads)?;
        let checks = {
            let mut channel = CountingChannel::new(view);
            akita_transcript::bind_instance(&mut channel, &opening.descriptor_bytes)?;
            let mut grinding = CountingGrinding::new(&mut channel, &opening.grinding_plan);
            let (checks, _dummy_claim) = self.replay_masked_levels(
                &mut grinding,
                &opening,
                &claims,
                openings,
                basis,
                cut,
                base_pads,
                &[],
            )?;
            grinding.finish_through(cut.level)?;
            checks
        };
        let prefix_pads = view.used().checked_sub(start_pads).ok_or_else(|| {
            AkitaError::Internal("pad cursor moved backwards during counting".into())
        })?;
        Ok(MaskedPrefixLayout::new(checks, prefix_pads))
    }

    #[tracing::instrument(skip_all)]
    fn plan_masked_opening(
        &self,
        selection: akita_params::OpeningScheduleSelection,
        claims: &OpeningClaims<'_, Cfg::ExtField, &CommittedGroup<Cfg::Field>>,
        openings: &MaskedOpeningClaims<Cfg::ExtField>,
        compression: &dyn ImageCompression<Cfg::Field>,
        basis: BasisMode,
    ) -> Result<(OpeningPlan<'_>, CompressedCut), AkitaError> {
        let opening = self.plan_opening(selection, claims, basis, None)?;
        let admitted = AdmittedZkSchedule::new(
            opening.schedule,
            Cfg::committed_source_contract()?,
            Cfg::EXT_DEGREE,
        )?;
        if openings.len() != opening.opening_batch.num_total_polynomials() {
            return Err(AkitaError::InvalidInput(
                "masked statement claims differ from the opening layout".into(),
            ));
        }
        let image_len = ResidualGeometry::new(admitted)?.commitment_len()?;
        let payload_len = compression.payload_len(image_len)?;
        if payload_len > MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS {
            return Err(AkitaError::InvalidSetup(
                "compressed residual payload exceeds maximum commitment coefficient bound".into(),
            ));
        }
        let cut = CompressedCut {
            level: admitted.zk().cut_level(),
            image_len,
            payload_len,
        };
        Ok((opening, cut))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn replay_masked_levels<'proof, G>(
        &self,
        grinding: &mut G,
        opening: &OpeningPlan<'_>,
        claims: &OpeningClaims<'_, Cfg::ExtField, &CommittedGroup<Cfg::Field>>,
        openings: MaskedOpeningClaims<Cfg::ExtField>,
        basis: BasisMode,
        cut: CompressedCut,
        base_pads: usize,
        proved_stage2: &[Stage2OracleWeights<Cfg::ExtField>],
    ) -> Result<
        (
            RecordedMaskedChecks<Cfg::ExtField>,
            ResidualClaim<Cfg::ExtField, Cfg::Field>,
        ),
        AkitaError,
    >
    where
        G: FoldResponseReplay<
            State: PrivateProofChannel<Cfg::Field> + VerifierGrindingChannel<'proof>,
        >,
    {
        let setup = &self.setup;
        let schedule = opening.schedule;
        let raw_claims = opening.raw_claims(claims)?;
        let mut replay = MaskedReplay::new(grinding, cut, base_pads, proved_stage2);
        // A masked opening checks its setup contribution in full at every level.
        let mut setup_policy = crate::SetupPolicy::Check(None);
        let root_span = tracing::info_span!("masked_prefix_level", level = 0).entered();
        let root = verify_root::<Cfg::Field, Cfg::ExtField, _>(
            setup,
            &mut replay,
            &raw_claims,
            openings,
            &opening.opening_batch,
            basis,
            &schedule.root_fold().params,
            schedule.recursive_folds.first(),
            &schedule.terminal,
            &mut setup_policy,
        )?;
        drop(root_span);
        let mut state =
            SuffixVerifierState::from_root(root, schedule.root_fold().output_witness_len);
        for offset in 0..cut.level as usize {
            let _span = tracing::info_span!("masked_prefix_level", level = offset + 1).entered();
            state = verify_suffix_level(
                setup,
                &mut replay,
                schedule,
                offset,
                state,
                &mut setup_policy,
            )?;
        }
        // Admission puts a recursive fold after the cut, so its successor
        // message is the compressed u_a payload, never a terminal state.
        let NextWitness::OuterPayload(payload) = state.witness else {
            return Err(AkitaError::UnsupportedSchedule(
                "the zero-knowledge cut hands its witness to the terminal".into(),
            ));
        };
        let claim = ResidualClaim::new(
            cut.level,
            state.opening_point,
            state.witness_len,
            state.opening,
            payload.coeffs().to_vec(),
        );
        Ok((replay.into_checks(), claim))
    }
}
