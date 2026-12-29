//! The zero-knowledge opening's prover side up to the cut.
//!
//! Levels `0..=cut_level` run the ordinary fold prover over Akita's masked
//! channel ([`MaskedProverChannel`]): every witness-dependent message goes out
//! as `m̂ = m + p` with the next committed pad. The caller binds the masked
//! statement claims first. The prefix does not absorb derived claims.
//! The opening stops after the cut level's
//! Stage 2 and hands back the [`ResidualOpening`] and Akita's auxiliary
//! values.

use super::fold::SuccessorPayload;
use super::*;
use crate::backend::{
    FoldExecutionRequirements, ProofScope, ResidualExportKernel, ResidualWitness,
};
use crate::SelectedProverOpeningData;
use akita_config::TrustedScheduleCatalog;
use akita_params::zk::{AdmittedZkSchedule, ResidualGeometry};
use akita_params::OpeningScheduleSelection;
use akita_transcript::{CommitmentDigest, ProverChannel};
use akita_types::zk::{ImageCompressor, Secret, Wipe};
use akita_types::{
    check_range_leaf, AkitaSetupDescriptor, BoundMaskedClaims, FoldedStage2Weights,
    MaskedProverChannel, ProverGrinding,
};
use jolt_field::AdditiveGroup;
use jolt_poly::{Point, HIGH_TO_LOW};
use jolt_zk::masking::{CommittedPads, ValuesDomain};
use std::borrow::Cow;
use zeroize::Zeroizing;

/// What the masked prefix hands the residual back end at the cut: the opening
/// of the residual commitment `u_res`, `[B | B′](t_hat_res, r_res) = u_res` with
/// `A·G⁻¹(w_k) = G·t_hat_res`, and the evaluation claim `w̃_k(point) = witness_eval`
/// that the residual relation's `Witness(0)` stands for. The digit orders are
/// [`ResidualWitness`]'s.
///
/// The digit alphabets come from the schedule's [`ResidualGeometry`], which
/// also places the public spans of `w_k` and the opening rows for the
/// Σ-protocol.
///
/// The fields are public because the residual back end takes this value
/// apart field by field. Every secret field holds a buffer that wipes on
/// drop, so a buffer moved out keeps wiping.
pub struct ResidualOpening<F, E: Copy> {
    /// The last masked level.
    pub cut_level: u32,
    /// The evaluation point ([`akita_types::residual_point`]).
    pub point: Point<HIGH_TO_LOW, E>,
    /// `w̃_k(point)`, the cut level's witness evaluation and the value of the
    /// residual relation's `Witness(0)`, as one secret value that wipes on
    /// drop.
    pub witness_eval: Secret<Vec<E>>,
    /// `u_res`, the raw outer commitment.
    pub residual_commitment: Vec<F>,
    /// `cm(u_res)`, the cut level's message for `u_res`.
    pub residual_payload: Vec<F>,
    /// The Stage 2 oracle weights from the folded tables, if the backend
    /// exports them. Only this prover may pass them to
    /// `AkitaVerifier::lower_proved_masked_prefix`.
    pub stage2_oracle_weights: Option<FoldedStage2Weights<E>>,
    /// The short signed witness returned by the same `compression.compress(u_res)`
    /// call that produced [`Self::residual_payload`].
    pub u_res_compression_witness: Zeroizing<Vec<i8>>,
    /// `w_k`'s digits.
    pub w_k: Zeroizing<Vec<i8>>,
    /// Base-two logarithm of `w_k`'s balanced digit alphabet: the cut level's
    /// open basis, which its range check proves.
    pub w_k_log_basis: u32,
    /// The inner digits `t_hat_res`.
    pub t_hat_res: Zeroizing<Vec<i8>>,
    /// Base-two logarithm of `t_hat_res`'s gadget basis.
    pub t_hat_log_basis: u32,
    /// The hiding randomness `r_res`.
    pub r_res: Zeroizing<Vec<i8>>,
    /// Base-two logarithm of `r_res`'s alphabet
    /// (`akita_params::zk::BLINDING_LOG_BASIS`).
    pub r_res_log_basis: u32,
}

/// Drop guard around `jolt_zk::masking::ValuesDomain` so accumulated secret
/// auxiliary values wipe on early error and unwind as well as normal drop.
/// [`Secret`] cannot hold the domain: its claim checks grow the values.
struct WipingValuesDomain<E: Copy> {
    inner: ValuesDomain<E>,
}

impl<E: Copy> WipingValuesDomain<E> {
    fn with_capacity(capacity: usize) -> Self
    where
        E: Default,
    {
        let mut inner = ValuesDomain::default();
        inner.auxiliary.reserve_exact(capacity);
        Self { inner }
    }

    fn into_secret(mut self) -> Secret<Vec<E>> {
        Secret::new(std::mem::take(&mut self.inner.auxiliary), true)
    }
}

impl<E: Copy> Drop for WipingValuesDomain<E> {
    fn drop(&mut self) {
        self.inner.auxiliary.wipe();
    }
}

/// Admit the opening before handing it to code that can change the transcript.
fn with_masked_opening<'a, E: Field, H: CommitmentHandleMetadata, F: Field, T, Err>(
    opening: SelectedProverOpeningData<'a, E, H, F>,
    prove: impl FnOnce(
        OpeningScheduleSelection,
        Vec<CommitmentDigest>,
        ProverOpeningData<'a, E, H, F>,
    ) -> Result<T, Err>,
) -> Result<T, Err>
where
    Err: From<AkitaError>,
{
    catch_prover_panic(move || {
        let has_setup_batch = opening.setup_batch.is_some();
        let (selection, digests, mut claims) = opening.into_low_level_parts();
        claims.opening_claims.protect();
        if has_setup_batch {
            return Err(AkitaError::InvalidInput(
                "masked openings do not support accumulated setup claims".into(),
            )
            .into());
        }
        prove(selection, digests, claims)
    })
}

/// The masked levels' successor payloads: `u` itself before the cut, and
/// `cm(u_res)` under `compression` at it.
struct CutPayload<'a, F: Field> {
    cut_level: u32,
    compression: &'a dyn ImageCompressor<F>,
    /// `(cm(u_res), witness)` from the exact cut-level `compress(u_res)` call.
    sent: Option<(Vec<F>, Zeroizing<Vec<i8>>)>,
}

impl<F: Field> SuccessorPayload<F> for CutPayload<'_, F> {
    fn payload<'a>(&mut self, level: u32, u: &'a [F]) -> Result<Cow<'a, [F]>, AkitaError> {
        if level != self.cut_level {
            return Ok(Cow::Borrowed(u));
        }
        let expected_payload_len = self.compression.payload_len(u.len())?;
        if expected_payload_len > akita_types::MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS {
            return Err(AkitaError::InvalidSetup(
                "compressed residual payload exceeds maximum commitment coefficient bound".into(),
            ));
        }
        let expected_witness_len = self.compression.witness_len(u.len())?;
        let compressed = self.compression.compress(u)?;
        let witness = Zeroizing::new(compressed.witness);
        if compressed.payload.len() != expected_payload_len {
            return Err(AkitaError::InvalidSize {
                expected: expected_payload_len,
                actual: compressed.payload.len(),
            });
        }
        if witness.len() != expected_witness_len {
            return Err(AkitaError::InvalidSize {
                expected: expected_witness_len,
                actual: witness.len(),
            });
        }
        self.sent = Some((compressed.payload.clone(), witness));
        Ok(Cow::Owned(compressed.payload))
    }
}

/// Proves levels `0..=cut_level` of a zero-knowledge opening on `backend`,
/// sending every witness-dependent message masked by `pads` on `state`, and
/// stops after the cut level's Stage 2.
///
/// `masked` holds the statement claims that [`akita_types::mask_and_bind_claims`]
/// bound into `state` right after `pads` absorbed the pad commitment; each
/// must decode under `pads` to the claim in `opening`. The result is the cut's [`ResidualOpening`] and Akita's auxiliary values in a
/// wiping [`Secret`], in slot order: the Stage-1 leaf check's one
/// auxiliary slot per masked level.
///
/// The cut level sends `u_res` as its compression under `compression`, the
/// response proof's chain.
///
/// # Errors
///
/// [`crate::FoldResponseError::FoldOverflow`] if a one-shot fold response
/// overflows, and [`crate::FoldResponseError::Akita`] carrying
/// [`AkitaError::InvalidSetup`] or [`AkitaError::UnsupportedSchedule`] if the
/// selected schedule is not an admitted zero-knowledge schedule,
/// [`AkitaError::InvalidInput`] if `opening` carries a nonempty setup batch
/// or `masked` does not decode to the claims,
/// [`AkitaError::Internal`] on a caught prover panic, and the fold prover's
/// errors otherwise.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn prove_masked_prefix<Cfg, B, O>(
    expanded: &AkitaSetupDescriptor,
    schedules: &TrustedScheduleCatalog<Cfg>,
    backend: &B,
    prefixes: &SetupPrefixProverRegistry<Cfg::Field, B::CommitmentHandle>,
    opening: SelectedProverOpeningData<'_, Cfg::ExtField, B::CommitmentHandle, Cfg::Field>,
    masked: &BoundMaskedClaims<Cfg::ExtField>,
    pads: &mut CommittedPads<Cfg::ExtField, O>,
    state: &mut ProverChannel,
    compression: &dyn ImageCompressor<Cfg::Field>,
    basis: BasisMode,
) -> Result<
    (
        ResidualOpening<Cfg::Field, Cfg::ExtField>,
        Secret<Vec<Cfg::ExtField>>,
    ),
    crate::FoldResponseError,
>
where
    Cfg: CommitmentConfig,
    Cfg::Field: CanonicalEncoding + AkitaSerialize + Unreduced + PseudoMersenne + Ring + 'static,
    <Cfg::Field as Unreduced>::Wide: From<Cfg::Field> + AdditiveGroup,
    Cfg::ExtField: FpExtEncoding<Cfg::Field>
        + ExtField<Cfg::Field>
        + Unreduced
        + Fold
        + Ring
        + MulBaseUnreduced<Cfg::Field>
        + AkitaSerialize
        + 'static,
    B: ProverBackend<Cfg::Field, Cfg::ExtField>
        + ResidualExportKernel<Cfg::Field, Cfg::ExtField>
        + 'static,
    B::CommitmentHandle: crate::CommitmentHandleMetadata,
{
    with_masked_opening(opening, move |selection, digests, claims| {
        let (resolved, grinding_plan, descriptor_bytes) = root::resolve_root_plan::<Cfg>(
            expanded,
            schedules,
            selection,
            claims.opening_layout(),
            basis,
            None,
        )?;
        let schedule = resolved.schedule();
        let layout = claims.opening_layout();
        let admitted =
            AdmittedZkSchedule::new(schedule, Cfg::committed_source_contract()?, Cfg::EXT_DEGREE)?;
        let cut_level = admitted.zk().cut_level();
        // The root sends its successor raw (`prove_root`), so u_res must come
        // from a recursive level.
        if cut_level == 0 {
            return Err(
                AkitaError::UnsupportedSchedule("a zero-knowledge cut at the root".into()).into(),
            );
        }
        let geometry = ResidualGeometry::new(admitted)?;
        let image_len = geometry.commitment_len()?;
        let expected_payload_len = compression.payload_len(image_len)?;
        if expected_payload_len > akita_types::MAX_UNTRUSTED_COMMITMENT_COEFFICIENTS {
            return Err(AkitaError::InvalidSetup(
                "compressed residual payload exceeds maximum commitment coefficient bound".into(),
            )
            .into());
        }
        let openings = masked.openings();
        let base_pads = pads.layout().auxiliary.start;
        let entry_cursor = pads.mask(&[])?.0.start;
        if entry_cursor > base_pads {
            return Err(AkitaError::InvalidSetup(
                "pad cursor already crossed into the auxiliary pad range".into(),
            )
            .into());
        }
        if openings.len() != layout.num_total_polynomials() {
            return Err(AkitaError::InvalidInput(
                "masked statement claims differ from the opening layout".into(),
            )
            .into());
        }
        for form in openings {
            if form.terms.iter().any(|(var, _)| match var {
                jolt_zk::masking::ResidualVar::Pad(pad) => pad.0 >= entry_cursor,
                jolt_zk::masking::ResidualVar::Witness(_) => true,
            }) {
                return Err(AkitaError::InvalidSetup(
                    "masked statement claim references an unconsumed or invalid pad".into(),
                )
                .into());
            }
        }
        let mut decoded = Secret::new(Vec::<Cfg::ExtField>::with_capacity(openings.len()), true);
        for form in openings {
            decoded.push(form.evaluate(pads.pads(), &[])?);
        }
        let matches_claims = decoded.len() == layout.num_total_polynomials()
            && decoded
                .iter()
                .zip(claims.opening_claims().flat_evaluations_iter())
                .all(|(lhs, rhs)| lhs == rhs);
        if !matches_claims {
            return Err(AkitaError::InvalidInput(
                "masked statement claims do not decode to the opening's claims".into(),
            )
            .into());
        }
        drop(decoded);

        let scope = ProofScope::admitted(
            backend,
            backend.prepare_executor(expanded, schedules, schedule, layout)?,
        );
        for level in 0..=cut_level as usize {
            backend.begin_fold(
                scope.session(),
                &FoldExecutionRequirements::new(schedule, layout, level)?,
            )?;
        }
        akita_transcript::bind_instance(state, &descriptor_bytes)?;
        let mut channel = MaskedProverChannel::new(state, pads);
        let mut grinding = ProverGrinding::new(&mut channel, &grinding_plan);
        let mut payload = CutPayload {
            cut_level,
            compression,
            sent: None,
        };
        // One backend proves every masked level, so a committed successor
        // stays where it is: no handoff.
        let mut level = root::prove_root_with::<Cfg, B, _>(
            expanded,
            prefixes,
            backend,
            claims.opening_claims(),
            &digests,
            layout,
            &claims.groups,
            schedule,
            scope.session(),
            &mut grinding,
            basis,
            None,
            |_, _, _, _, _| Ok(()),
            &mut payload,
        )?;
        drop(claims);
        let mut auxiliary = WipingValuesDomain::with_capacity(
            (cut_level as usize)
                .checked_add(1)
                .ok_or_else(|| AkitaError::InvalidSetup("cut level overflow".into()))?,
        );
        let mut oracle_weights = Vec::with_capacity(cut_level as usize + 1);
        for index in 0..cut_level as usize {
            oracle_weights.push(level.stage2_oracle_weights);
            level.lower_range_leaf(&mut auxiliary.inner)?;
            level = suffix::prove_recursive_level::<Cfg, B, _>(
                expanded,
                prefixes,
                backend,
                &mut grinding,
                level.next_state,
                schedule,
                scope.session(),
                index,
                None,
                |_, _, _, _, _| Ok(()),
                &mut payload,
            )?;
        }
        oracle_weights.push(level.stage2_oracle_weights);
        level.lower_range_leaf(&mut auxiliary.inner)?;
        grinding.finish_through(cut_level)?;
        if pads.mask(&[])?.0.start > base_pads {
            return Err(AkitaError::InvalidSetup(
                "masked prefix exceeded its base pad range".into(),
            )
            .into());
        }

        let SuffixProverState {
            public,
            witness_handle,
            commitment_material,
        } = level.next_state;
        let successor = schedule
            .recursive_folds
            .get(cut_level as usize)
            .ok_or_else(|| AkitaError::Internal("the cut has no successor level".into()))?;
        let ResidualWitness { w_k, t_hat, r_res } =
            backend.export_residual(&witness_handle, &commitment_material, &successor.params)?;
        backend.release_witness_handle(witness_handle)?;
        drop(commitment_material);
        scope.finish()?;
        let NextWitnessState::OuterPayload(residual_commitment) = public.binding else {
            return Err(AkitaError::Internal(
                "the cut level's successor is not a recursive commitment".into(),
            )
            .into());
        };
        let (residual_payload, u_res_compression_witness) = payload
            .sent
            .ok_or_else(|| AkitaError::Internal("the cut level sent no payload".into()))?;
        Ok((
            ResidualOpening {
                cut_level,
                point: akita_types::residual_point(public.sumcheck_challenges, w_k.len()),
                witness_eval: Secret::new(vec![public.opening], true),
                residual_commitment: residual_commitment.coeffs().to_vec(),
                residual_payload,
                stage2_oracle_weights: oracle_weights
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .map(FoldedStage2Weights::from_folded_tables),
                u_res_compression_witness,
                w_k,
                w_k_log_basis: geometry.witness_log_basis,
                t_hat_res: t_hat,
                t_hat_log_basis: geometry.profile.outer.digits.log_basis,
                r_res,
                r_res_log_basis: geometry.randomness_log_basis,
            },
            auxiliary.into_secret(),
        ))
    })
}

impl<F: Field, E: Field, M, W> ProveLevelOutput<F, E, M, W> {
    /// Runs this level's Stage-1 leaf check in `values`, which records its
    /// auxiliary value.
    fn lower_range_leaf(&self, values: &mut ValuesDomain<E>) -> Result<(), AkitaError> {
        let RangeLeafClaim {
            leaf,
            range_image,
            claim,
        } = self.range_leaf.as_ref().ok_or_else(|| {
            AkitaError::Internal("a masked level has no Stage-1 leaf check".into())
        })?;
        check_range_leaf(values, leaf, *range_image, *claim).map_err(akita_types::zk::zk_error)
    }
}

#[cfg(test)]
mod tests;
