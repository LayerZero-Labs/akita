//! The zero-knowledge opening's verifier side up to the cut: the fold verifier
//! replayed over a masked channel through levels `0..=cut_level`, stopping
//! after the cut level's Stage 2.

use super::root::verify_root;
use super::suffix::{verify_suffix_level, SuffixVerifierState};
use super::verify::OpeningPlan;
use super::NextWitness;
use crate::masked::{
    CompressedCut, MaskedPrefix, MaskedPrefixLayout, MaskedReplay, RecordedMaskedChecks,
    ResidualClaim,
};
use crate::AkitaVerifier;
use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::whiteout::{AdmittedZkSchedule, ResidualGeometry};
use akita_params::{BasisMode, OpeningClaimsLayout, SetupContributionMode, SETUP_SUMCHECK_DEGREE};
use akita_serialization::{AkitaSerialize, Valid};
use akita_transcript::{new_verifier_channel, PrivateProofChannel, VerifierChannel};
use akita_types::zk::ImageCompression;
use akita_types::{
    CommittedGroup, CountingGrinding, FoldResponseReplay, FpExtEncoding, GroupBatchStatement,
    MaskedOpeningClaims, MaskedVerifierChannel, OpeningClaims, VerifierGrinding,
    VerifierGrindingChannel,
};
use jolt_field::{CanonicalEncoding, ExtField, Field, PseudoMersenne, Ring};
use jolt_zk::masking::{CommittedPadsView, ResidualVar};

/// Domain tag for the internal zero-byte channel used by
/// [`AkitaVerifier::count_masked_prefix`].
const COUNT_MASKED_PREFIX_DOMAIN: &[u8] = b"akita-masked-prefix-count";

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
    /// over the pads in group order.
    ///
    /// WARNING: this replay binds neither the pad commitment nor the masked
    /// statement claims the forms are built from. The caller must absorb both
    /// into `state` before this call, with the pad commitment first. A caller
    /// that skips this leaves the claims unbound by the transcript.
    ///
    /// The cut level sends `u_a` as its compression under `compression`, the
    /// response proof's chain; the [`ResidualClaim`] holds that payload.
    ///
    /// # Errors
    ///
    /// [`AkitaError::InvalidSetup`] or [`AkitaError::UnsupportedSchedule`] if
    /// the selected schedule is not an admitted zero-knowledge schedule
    /// (`ZkOpeningSchedule::admit`) or if any private exchange crosses into the
    /// auxiliary pad range, and the fold verifier's errors otherwise.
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
        let selection = statement.selection();
        let claims = statement.into_claims();
        let (opening, cut) =
            self.plan_masked_opening(selection, &claims, &openings, compression, basis)?;
        let layout = pads.layout().clone();
        let base_pads = layout.auxiliary.start;
        if pads.used() > base_pads {
            return Err(AkitaError::InvalidSetup(
                "pad cursor already crossed into the auxiliary pad range".into(),
            ));
        }
        for form in &openings {
            if form.terms.iter().any(|(var, _)| match var {
                ResidualVar::Pad(pad) => pad.0 >= base_pads,
                ResidualVar::Witness(_) => true,
            }) {
                return Err(AkitaError::InvalidSetup(
                    "masked statement claim references a pad outside the base pad range".into(),
                ));
            }
        }
        let result = (|| {
            akita_transcript::bind_instance(state, &opening.descriptor_bytes)?;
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
    /// (`CommittedPadsView::counting`), using an internal schedule-sized
    /// zero-byte stream.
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
        let zero_bytes = vec![0u8; self.counting_buffer_len(&opening, cut)?];
        let mut state = new_verifier_channel(COUNT_MASKED_PREFIX_DOMAIN, &zero_bytes);
        let base_pads = view.layout().auxiliary.start;
        let start_pads = view.used();
        akita_transcript::bind_instance(&mut state, &opening.descriptor_bytes)?;
        let checks = {
            let mut channel = MaskedVerifierChannel::new(&mut state, view);
            let mut grinding = CountingGrinding::new(&mut channel, &opening.grinding_plan);
            let (checks, _dummy_claim) = self.replay_masked_levels(
                &mut grinding,
                &opening,
                &claims,
                openings,
                basis,
                cut,
                base_pads,
            )?;
            grinding.finish_through(cut.level)?;
            checks
        };
        let prefix_pads = view.used().checked_sub(start_pads).ok_or_else(|| {
            AkitaError::Internal("pad cursor moved backwards during counting".into())
        })?;
        Ok(MaskedPrefixLayout::new(checks, prefix_pads))
    }

    fn counting_buffer_len(
        &self,
        opening: &OpeningPlan<'_>,
        cut: CompressedCut,
    ) -> Result<usize, AkitaError> {
        let schedule = opening.schedule;
        let base_field_bits = Cfg::Field::MODULUS_BITS;
        let ext_degree = u32::try_from(<Cfg::ExtField as ExtField<Cfg::Field>>::DEGREE)
            .map_err(|_| AkitaError::InvalidSetup("extension degree overflow".into()))?;
        let challenge_field_bits = base_field_bits
            .checked_mul(ext_degree)
            .ok_or_else(|| AkitaError::InvalidSetup("challenge field width overflow".into()))?;
        let base_field_bytes = (base_field_bits as usize).div_ceil(8);
        let challenge_field_bytes = base_field_bytes
            .checked_mul(<Cfg::ExtField as ExtField<Cfg::Field>>::DEGREE)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("challenge field byte length overflow".into())
            })?;
        // A Stage-3 setup sumcheck has at most 64 rounds of degree
        // `SETUP_SUMCHECK_DEGREE` plus its two scalar claims.
        let stage3_max_bytes = (2usize + 64usize * SETUP_SUMCHECK_DEGREE)
            .checked_mul(challenge_field_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("stage-3 counting buffer overflow".into()))?;

        let mut total_bytes = 0usize;
        for level in 0..=cut.level as usize {
            let (lp, output_witness_len, opening_batch) = if level == 0 {
                (
                    &schedule.root.params,
                    schedule.root.output_witness_len,
                    opening.opening_batch.clone(),
                )
            } else {
                let fold = schedule
                    .recursive_folds
                    .get(level - 1)
                    .ok_or_else(|| AkitaError::InvalidSetup("missing recursive fold".into()))?;
                let batch = OpeningClaimsLayout::from_groups(
                    fold.params
                        .groups()
                        .iter()
                        .map(|group| group.profile.group)
                        .collect(),
                )?;
                (&fold.params, fold.output_witness_len, batch)
            };
            let next = schedule
                .recursive_folds
                .get(level)
                .ok_or_else(|| AkitaError::InvalidSetup("missing cut successor fold".into()))?;
            let relation_geometry = lp.relation_address_geometry(
                &opening_batch,
                <Cfg::ExtField as ExtField<Cfg::Field>>::DEGREE,
                next.params.d_a(),
                output_witness_len,
            )?;
            let level_layout = akita_params::nonterminal_level_layout(
                base_field_bits,
                challenge_field_bits,
                lp,
                relation_geometry,
                Some(&next.params),
            )?;
            let mut level_bytes = level_layout.clone().encoded_len()?;
            if level == cut.level as usize
                && cut.payload_len > level_layout.next_outer_payload_coeffs()
            {
                let extra_coeffs = cut.payload_len - level_layout.next_outer_payload_coeffs();
                let extra_bytes = extra_coeffs
                    .checked_mul(base_field_bytes)
                    .ok_or_else(|| AkitaError::InvalidSetup("cut payload byte overflow".into()))?;
                level_bytes = level_bytes
                    .checked_add(extra_bytes)
                    .ok_or_else(|| AkitaError::InvalidSetup("counting buffer overflow".into()))?;
            }
            if matches!(
                next.predecessor_setup_contribution_mode(),
                SetupContributionMode::Recursive
            ) {
                level_bytes = level_bytes
                    .checked_add(stage3_max_bytes)
                    .ok_or_else(|| AkitaError::InvalidSetup("counting buffer overflow".into()))?;
            }
            total_bytes = total_bytes
                .checked_add(level_bytes)
                .ok_or_else(|| AkitaError::InvalidSetup("counting buffer overflow".into()))?;
        }
        Ok(total_bytes)
    }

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
        let image_len =
            ResidualGeometry::new(admitted, Cfg::Field::MODULUS_BITS)?.commitment_len()?;
        let cut = CompressedCut {
            level: admitted.zk().cut_level(),
            image_len,
            payload_len: compression.payload_len(image_len)?,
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
        let mut replay = MaskedReplay::new(grinding, cut, base_pads);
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
