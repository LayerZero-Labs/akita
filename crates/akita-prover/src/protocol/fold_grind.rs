//! Fold-l∞ Fiat–Shamir grind: preview off-sponge clones, commit the winning nonce.

#[cfg(feature = "response-model-diagnostics")]
use crate::backend::AcceptedFoldHandle;
use crate::backend::{
    FoldProbeDiagnostics, FoldProbeGeometry, FoldProbeOutcome, OpeningFoldProbe,
    ValidatedFoldAcceptancePlan, ValidatedFoldProbePlan, ValidatedTerminalFoldProbePlan,
};
use crate::FoldResponseError;
use akita_challenges::{FoldDraw, PreviewFoldDraw, ProverFoldDraw};
use akita_error::AkitaError;
use akita_params::FoldResponseSearch;
#[cfg(test)]
use akita_params::OpeningMethod;
use akita_params::{
    CommittedGroupParams, InnerCommitSecurityRoute, OpeningClaimsLayout, TerminalFoldParams,
    TerminalResponseShape, FOLD_RESPONSE_ATTEMPTS,
};
use akita_types::draw_group_fold_challenges;
use akita_types::GrindingReplay;
use akita_types::GroupFoldChallenges;
#[cfg(test)]
use akita_types::OpeningFamily;
use jolt_field::Unreduced;
use jolt_field::{CanonicalEncoding, Field, Ring};

#[cfg(feature = "response-model-diagnostics")]
#[inline]
fn response_model_diagnostics_enabled() -> bool {
    tracing::enabled!(
        target: "akita_prover::protocol::fold_response_model",
        tracing::Level::INFO
    )
}

pub(crate) struct FoldGrindGroup<'group, G: ?Sized> {
    pub(crate) group_index: usize,
    pub(crate) opening: &'group G,
    pub(crate) num_polynomials: usize,
    pub(crate) params: akita_params::GroupOpenPhaseParams,
}

impl<G: ?Sized> Copy for FoldGrindGroup<'_, G> {}

impl<G: ?Sized> Clone for FoldGrindGroup<'_, G> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) struct FoldProbeOutput<FoldHandle> {
    pub(crate) fold_handle: FoldHandle,
    pub(crate) challenges: GroupFoldChallenges,
    pub(crate) diagnostics: FoldProbeDiagnostics,
}

impl<FoldHandle> FoldProbeOutput<FoldHandle> {
    fn accepted(
        outcome: FoldProbeOutcome<FoldHandle>,
        challenges: GroupFoldChallenges,
    ) -> Option<Self> {
        match outcome {
            FoldProbeOutcome::Rejected => None,
            FoldProbeOutcome::Accepted {
                fold_handle,
                diagnostics,
            } => Some(Self {
                fold_handle,
                challenges,
                diagnostics,
            }),
        }
    }
}

pub(crate) struct TerminalFoldGrindOutput {
    pub(crate) encoded_payload: Vec<u8>,
}

/// Sample the flat scalar terminal fold against its capacity-based response
/// cap. The returned witness retains centered `z` coefficients only; terminal
/// `e` and `t` are never gadget decomposed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_terminal_fold_response<F, E, H, B, const D: usize>(
    backend: &B,
    grinding: &mut akita_types::ProverGrinding<'_>,
    level: u32,
    params: &TerminalFoldParams,
    witness: &H,
    shape: &TerminalResponseShape,
) -> Result<TerminalFoldGrindOutput, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring + Unreduced + 'static,
    <F as Unreduced>::Wide: From<F>,
    E: Field,
    H: crate::backend::RecursiveWitnessHandle,
    B: crate::backend::OpaqueTerminalFoldKernel<F, E, WitnessHandle = H>,
{
    let expected_group = shape
        .layout
        .groups
        .first()
        .ok_or_else(|| AkitaError::Internal("terminal response shape has no group".into()))?;
    if shape.layout.groups.len() != 1
        || expected_group.z_coords
            != params
                .inner_width()
                .checked_mul(params.d_a())
                .ok_or_else(|| AkitaError::Internal("terminal z width overflow".into()))?
    {
        return Err(AkitaError::Internal(
            "terminal response shape does not match terminal A width".into(),
        ));
    }
    let linf_cap = expected_group.z_linf_cap;
    params.validate_terminal_linf_cap(linf_cap)?;
    let response_l2_sq_cap = params.response_l2_sq_cap();
    let family = params.fold_challenge_family()?;
    let point_indices = [0usize];
    let site = akita_params::GrindingSite::FoldResponse { level };
    let (nonce, (work, fold_handle, challenges, encoding, diagnostics)) =
        first_jointly_accepted_nonce(FOLD_RESPONSE_ATTEMPTS, |nonce| {
            let mut preview_state = grinding.preview_fold_response(site, nonce)?;
            let work = preview_state.take_work()?;
            let mut preview = PreviewFoldDraw::new(&mut preview_state);
            let Some(challenges) =
                preview.draw_fold_challenges(&family, params.blocks.live_blocks, 1)?
            else {
                return Ok(None);
            };
            let selected = challenges.select_claims(&point_indices)?;
            let plan = ValidatedTerminalFoldProbePlan::new::<D>(
                &selected,
                params.blocks.positions_per_block,
                params.inner.digits.num_digits,
                params.inner.digits.log_basis,
                expected_group.z_coords,
                linf_cap,
                response_l2_sq_cap,
                expected_group.z_rice_low_bits,
                expected_group.z_payload_bytes,
            )?;
            match <B as crate::backend::OpaqueTerminalFoldKernel<F, E>>::probe_terminal_fold(
                backend, witness, &plan,
            )? {
                FoldProbeOutcome::Rejected => Ok(None),
                FoldProbeOutcome::Accepted {
                    fold_handle,
                    diagnostics,
                } => Ok(Some((
                    work,
                    fold_handle,
                    challenges,
                    crate::backend::ValidatedTerminalZEncodingPlan::from_probe(&plan),
                    diagnostics,
                ))),
            }
        })?;
    grinding.commit_fold_response(site, work)?;
    let mut live = ProverFoldDraw::new(grinding.state_mut(), level, 0);
    let live_challenges = live.draw_fold_challenges(&family, params.blocks.live_blocks, 1)?;
    if live_challenges.as_ref() != Some(&challenges) {
        return Err(AkitaError::Internal(
            "terminal grind preview did not match live transcript replay".into(),
        ));
    }
    grinding.record_fold_challenges(level, 0, params.blocks.live_blocks)?;
    #[cfg(not(feature = "response-model-diagnostics"))]
    let _ = (nonce, diagnostics);
    #[cfg(feature = "response-model-diagnostics")]
    if response_model_diagnostics_enabled() {
        let sparse = &params.fold_challenge_config;
        let source_l2_sq = diagnostics.source_l2_sq();
        let conditional_mean_l2_sq =
            source_l2_sq.and_then(|energy| energy.checked_mul(sparse.challenge_l2_sq_max()));
        tracing::info!(
            target: "akita_prover::protocol::fold_response_model",
            terminal = true,
            nonce,
            attempts = nonce + 1,
            ring_dimension = params.d_a(),
            num_live_blocks = params.blocks.live_blocks,
            num_positions_per_block = params.blocks.positions_per_block,
            response_coeffs = expected_group.z_coords,
            log_basis_inner = params.inner.digits.log_basis,
            num_digits_inner = params.inner.digits.num_digits,
            challenge_weight = sparse.weight(),
            challenge_l1 = sparse.l1_norm(),
            challenge_l2_sq = sparse.challenge_l2_sq_max(),
            challenge_linf = sparse.infinity_norm(),
            source_l2_sq = ?source_l2_sq,
            conditional_mean_l2_sq = ?conditional_mean_l2_sq,
            response_l2_sq = ?diagnostics.observed_l2_sq(),
            response_l2_sq_cap = ?response_l2_sq_cap,
            "terminal fold response model sample"
        );
    }
    let encoded_payload =
        <B as crate::backend::OpaqueTerminalFoldKernel<F, E>>::encode_terminal_fold(
            backend,
            fold_handle,
            &encoding,
        )?;
    Ok(TerminalFoldGrindOutput { encoded_payload })
}

struct PreparedFoldGrindGroup<'group, G: ?Sized> {
    input: FoldGrindGroup<'group, G>,
    acceptance: ValidatedFoldAcceptancePlan,
}

fn first_jointly_accepted_nonce<T>(
    max_grind_attempts: u32,
    mut probe: impl FnMut(u32) -> Result<Option<T>, AkitaError>,
) -> Result<(u32, T), AkitaError> {
    for nonce in 0..max_grind_attempts {
        if let Some(value) = probe(nonce)? {
            return Ok((nonce, value));
        }
    }
    Err(AkitaError::InvalidInput(format!(
        "fold grind exceeded {} joint attempts",
        max_grind_attempts
    )))
}

/// The accepted counter and probe output of one scheduled fold response.
///
/// A grinding search returns the first accepted counter. A one-shot response
/// probes counter 0 once, and a rejection there is
/// [`FoldResponseError::FoldOverflow`], never a retry at another counter.
fn accepted_fold_response<T>(
    search: FoldResponseSearch,
    level: u32,
    max_grind_attempts: u32,
    mut probe: impl FnMut(u32) -> Result<Option<T>, AkitaError>,
) -> Result<(u32, T), FoldResponseError> {
    match search {
        FoldResponseSearch::Grind => Ok(first_jointly_accepted_nonce(max_grind_attempts, probe)?),
        FoldResponseSearch::OneShot => probe(0)?
            .map(|value| (0, value))
            .ok_or(FoldResponseError::FoldOverflow { level }),
    }
}

fn fold_probe_plan<'a, F, G: ?Sized>(
    prepared_group: &PreparedFoldGrindGroup<'_, G>,
    challenges: &'a GroupFoldChallenges,
    chunk_ranges: Option<&'a [core::ops::Range<usize>]>,
) -> Result<ValidatedFoldProbePlan<'a>, AkitaError>
where
    F: Field + CanonicalEncoding + 'static,
{
    let group = &prepared_group.input;
    let geometry = chunk_ranges.map_or(FoldProbeGeometry::Sparse, |chunk_ranges| {
        FoldProbeGeometry::SparseChunked { chunk_ranges }
    });
    akita_params::dispatch_for_field!(
        ProtocolDispatchSlot::Role(RingRole::Inner),
        F,
        group.params.inner_commit_matrix_params().ring_dimension(),
        |D| {
            ValidatedFoldProbePlan::new::<D>(
                challenges.ambient_a(),
                group.num_polynomials,
                group.params.num_live_blocks(),
                geometry,
                group.params.num_positions_per_block(),
                group.params.num_digits_inner(),
                group.params.log_basis_inner(),
                group.params.opening_method(),
                prepared_group.acceptance,
            )
        }
    )
}

/// Probe every group at its native A dimension as one transcript transaction
/// for each candidate nonce.
#[allow(clippy::too_many_arguments)]
fn replay_multi_group_fold_decompose_witnesses<F, E, B, C>(
    opening_ctx: &crate::backend::OperationCtx<'_, F, B>,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    root_lp: &CommittedGroupParams,
    groups: &[PreparedFoldGrindGroup<'_, B::PreparedOpeningHandle>],
    max_grind_attempts: u32,
) -> Result<Vec<FoldProbeOutput<B::AcceptedFoldHandle>>, FoldResponseError>
where
    C: akita_types::ProverGrindingChannel,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring + Unreduced + 'static,
    <F as Unreduced>::Wide: From<F>,
    E: akita_types::FpExtEncoding<F>
        + jolt_field::ExtField<F>
        + akita_serialization::AkitaSerialize,
    B: crate::backend::OpaqueOpeningKernel<F, E>,
{
    if groups.is_empty() {
        return Err(AkitaError::Internal("fold grind batch has no groups".to_string()).into());
    }
    let site = akita_params::GrindingSite::FoldResponse { level };
    let search = grinding.fold_response_search(site)?;
    let (counter, (work, mut candidate_outputs)) =
        accepted_fold_response(search, level, max_grind_attempts, |counter| {
            let mut candidate_outputs = Vec::with_capacity(groups.len());
            let work = {
                let mut preview_state = grinding.preview_fold_response(site, counter)?;
                let work = preview_state.take_work()?;
                let mut preview = PreviewFoldDraw::new(&mut preview_state);
                let backend = opening_ctx.backend();
                let batched = backend.batches_fold_probes();
                let mut drawn = Vec::new();
                for prepared_group in groups {
                    let group = &prepared_group.input;
                    let Some(challenges) = draw_group_fold_challenges::<F, E, _>(
                        &mut preview,
                        &group.params,
                        group.num_polynomials,
                    )?
                    else {
                        return Ok(None);
                    };
                    let ranges = (root_lp.witness_chunk.num_chunks > 1)
                        .then(|| {
                            root_lp.witness_block_ranges(
                                group.group_index,
                                root_lp.witness_chunk.num_chunks,
                            )
                        })
                        .transpose()?;
                    // Every group's challenges come from the preview alone, so a
                    // batching backend probes the groups after drawing them all.
                    if batched {
                        drawn.push((prepared_group, challenges, ranges));
                        continue;
                    }
                    let context = opening_ctx.for_group(group.group_index);
                    let plan =
                        fold_probe_plan::<F, _>(prepared_group, &challenges, ranges.as_deref())?;
                    let outcome = backend.probe_opening_fold(
                        context.proof_context(),
                        group.opening,
                        &plan,
                    )?;
                    let Some(output) = FoldProbeOutput::accepted(outcome, challenges) else {
                        return Ok(None);
                    };
                    candidate_outputs.push(output);
                }
                if batched {
                    let probes = drawn
                        .iter()
                        .map(|(prepared_group, challenges, ranges)| {
                            Ok(OpeningFoldProbe {
                                context: opening_ctx
                                    .proof_context()
                                    .for_group(prepared_group.input.group_index),
                                opening: prepared_group.input.opening,
                                plan: fold_probe_plan::<F, _>(
                                    prepared_group,
                                    challenges,
                                    ranges.as_deref(),
                                )?,
                            })
                        })
                        .collect::<Result<Vec<_>, AkitaError>>()?;
                    let outcomes = backend.probe_opening_folds(&probes)?;
                    if outcomes.len() != drawn.len() {
                        return Err(AkitaError::Internal(
                            "batched fold probe returned the wrong outcome count".into(),
                        ));
                    }
                    for ((_, challenges, _), outcome) in drawn.into_iter().zip(outcomes) {
                        let Some(output) = FoldProbeOutput::accepted(outcome, challenges) else {
                            return Ok(None);
                        };
                        candidate_outputs.push(output);
                    }
                }
                work
            };
            Ok(Some((work, candidate_outputs)))
        })?;

    grinding.commit_fold_response(site, work)?;
    {
        let _span = tracing::info_span!("fold_grind_live_replay").entered();
        for (prepared_group, output) in groups.iter().zip(candidate_outputs.iter_mut()) {
            let group = &prepared_group.input;
            let challenges = {
                let group_index = u32::try_from(group.group_index)
                    .map_err(|_| AkitaError::Internal("fold group index exceeds u32".into()))?;
                let mut live =
                    ProverFoldDraw::new(grinding.state_mut().clear_state(), level, group_index);
                draw_group_fold_challenges::<F, E, _>(
                    &mut live,
                    &group.params,
                    group.num_polynomials,
                )?
            };
            if challenges.as_ref() != Some(&output.challenges) {
                return Err(AkitaError::Internal(
                    "fold grind preview did not match live transcript replay".to_string(),
                )
                .into());
            }
            let group_index = u32::try_from(group.group_index)
                .map_err(|_| AkitaError::Internal("fold group index exceeds u32".into()))?;
            let coordinate_count = group
                .params
                .num_live_blocks()
                .checked_mul(group.num_polynomials)
                .ok_or_else(|| AkitaError::Internal("fold coordinate count overflow".into()))?;
            grinding.record_fold_challenges(level, group_index, coordinate_count)?;
            tracing::info!(
                group_index = group.group_index,
                nonce = counter,
                attempts = counter + 1,
                response_l2_sq = ?output.diagnostics.observed_l2_sq(),
                response_l2_sq_cap = ?prepared_group.acceptance.response_l2_sq_cap(),
                "selected physical fold response"
            );
            #[cfg(feature = "response-model-diagnostics")]
            if response_model_diagnostics_enabled() {
                if let Some(response_l2_sq) = output.diagnostics.observed_l2_sq() {
                    let challenge_config = group.params.fold_challenge_config();
                    let source_l2_sq = output.diagnostics.source_l2_sq();
                    let conditional_mean_l2_sq = source_l2_sq.and_then(|energy| {
                        energy.checked_mul(challenge_config.challenge_l2_sq_max())
                    });
                    let metadata = output.fold_handle.metadata();
                    let response_coeffs = metadata
                        .response_coordinate_count()
                        .checked_mul(metadata.num_chunks())
                        .ok_or_else(|| {
                            AkitaError::Internal("fold diagnostic response size overflow".into())
                        })?;
                    tracing::info!(
                        target: "akita_prover::protocol::fold_response_model",
                        group_index = group.group_index,
                        nonce = counter,
                        attempts = counter + 1,
                        ring_dimension = metadata.ring_dimension(),
                        num_polynomials = group.num_polynomials,
                        num_live_blocks = group.params.num_live_blocks(),
                        num_positions_per_block = group.params.num_positions_per_block(),
                        num_chunks = metadata.num_chunks(),
                        response_coeffs,
                        log_basis_inner = group.params.log_basis_inner(),
                        num_digits_inner = group.params.num_digits_inner(),
                        log_basis_response = group.params.log_basis_open(),
                        num_digits_response = group.params.num_digits_fold(),
                        challenge_weight = challenge_config.weight(),
                        challenge_l1 = challenge_config.l1_norm(),
                        challenge_l2_sq = challenge_config.challenge_l2_sq_max(),
                        challenge_linf = challenge_config.infinity_norm(),
                        source_l2_sq = ?source_l2_sq,
                        conditional_mean_l2_sq = ?conditional_mean_l2_sq,
                        response_l2_sq,
                        response_l2_sq_cap = ?prepared_group.acceptance.response_l2_sq_cap(),
                        "fold response model sample"
                    );
                }
            }
        }
    }
    Ok(candidate_outputs)
}

/// Probe all root groups off-sponge and commit the first jointly accepted nonce.
///
/// Every preset probes `nonce = 0, 1, …` and commits the minimum accepting nonce.
/// When `tail_t_vectors` is set, the terminal response must fit the exact cap
/// and Golomb-Rice byte budget carried by its scheduled response shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_multi_group_fold_decompose_witnesses<F, E, B, C>(
    opening_ctx: &crate::backend::OperationCtx<'_, F, B>,
    grinding: &mut akita_types::ProverGrinding<'_, C>,
    level: u32,
    root_lp: &CommittedGroupParams,
    opening_batch: &OpeningClaimsLayout,
    groups: &[FoldGrindGroup<'_, B::PreparedOpeningHandle>],
    _tail_t_vectors: Option<usize>,
) -> Result<Vec<FoldProbeOutput<B::AcceptedFoldHandle>>, FoldResponseError>
where
    C: akita_types::ProverGrindingChannel,
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring + Unreduced + 'static,
    <F as Unreduced>::Wide: From<F>,
    E: akita_types::FpExtEncoding<F>
        + jolt_field::ExtField<F>
        + akita_serialization::AkitaSerialize,
    B: crate::backend::OpaqueOpeningKernel<F, E>,
{
    if groups.len() != opening_batch.num_groups() {
        return Err(AkitaError::Internal(
            "fold grind groups do not match the opening batch".to_string(),
        )
        .into());
    }
    let mut prepared_groups = Vec::with_capacity(groups.len());
    for (expected_group_index, group) in groups.iter().enumerate() {
        let expected_claims = opening_batch
            .group_layout(expected_group_index)?
            .num_polynomials();
        if group.group_index != expected_group_index
            || group.num_polynomials == 0
            || group.num_polynomials != expected_claims
        {
            return Err(AkitaError::Internal(
                "fold grind group descriptor is malformed".to_string(),
            )
            .into());
        }
        let delta_fold = group.params.num_digits_fold();
        let (digit_negative_abs_bound, digit_positive_bound) =
            akita_params::sis::balanced_digit_representable_bounds(
                group.params.log_basis_open(),
                delta_fold,
            );
        let response_l2_sq_cap = match group.params.inner_commit_matrix_params().security_route() {
            InnerCommitSecurityRoute::Linf(_) => None,
            InnerCommitSecurityRoute::L2 {
                response_l2_sq_cap, ..
            } => {
                if groups.len() != 1 || group.group_index != 0 {
                    return Err(AkitaError::InvalidSetup(
                        "L2 fold grinding requires one scalar group".into(),
                    )
                    .into());
                }
                Some(response_l2_sq_cap)
            }
        };
        prepared_groups.push(PreparedFoldGrindGroup {
            input: *group,
            acceptance: ValidatedFoldAcceptancePlan::new(
                digit_negative_abs_bound,
                digit_positive_bound,
                response_l2_sq_cap,
            ),
        });
    }
    replay_multi_group_fold_decompose_witnesses::<F, E, B, C>(
        opening_ctx,
        grinding,
        level,
        root_lp,
        &prepared_groups,
        FOLD_RESPONSE_ATTEMPTS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_challenges::SparseChallengeConfig;
    use akita_params::SisModulusProfileId;

    type F = jolt_field::Prime128Offset275;

    #[derive(Default)]
    struct FixedDraw {
        draws: usize,
    }

    impl FoldDraw for FixedDraw {
        fn draw_message<T>(
            &mut self,
            len: usize,
            decode: impl FnOnce(&[u8]) -> Result<Option<T>, AkitaError>,
        ) -> Result<Option<T>, AkitaError> {
            self.draws += 1;
            decode(&vec![11; len])
        }
    }

    #[test]
    fn packing_draw_has_one_subring_value_and_derived_a_view() {
        let mut params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q128Offset6A23801F,
            128,
            2,
            1,
            1,
            1,
            SparseChallengeConfig::production_for_ring_dim(128).unwrap(),
        )
        .with_decomp(4, 6, 2, 2, 2)
        .unwrap();
        params.own_group_mut().opening.opening_method = OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: 64,
        };
        params.own_group_mut().opening.fold_challenge_config =
            SparseChallengeConfig::production_for_ring_dim(64).unwrap();

        let mut draw = FixedDraw::default();
        let challenges = draw_group_fold_challenges::<F, F, _>(&mut draw, &params.final_group(), 2)
            .unwrap()
            .unwrap();
        assert_eq!(draw.draws, 1);
        let OpeningFamily::SubringCoefficientPacking(challenges) = challenges else {
            panic!("expected coefficient-packing challenges");
        };
        assert_eq!(challenges.geometry().subring_embedding_stride(), 2);
        assert_eq!(challenges.canonical().len(), 4);
        assert_eq!(challenges.ambient_a().len(), challenges.canonical().len());
        for (canonical, embedded) in challenges
            .canonical()
            .as_slice()
            .iter()
            .zip(challenges.ambient_a().as_slice())
        {
            assert_eq!(canonical.coeffs, embedded.coeffs);
            assert_eq!(canonical.positions.len(), embedded.positions.len());
            for (&subring_position, &ambient_position) in
                canonical.positions.iter().zip(&embedded.positions)
            {
                assert_eq!(ambient_position, 2 * subring_position);
            }
        }
    }

    #[test]
    fn packing_draw_rejects_unaudited_family_before_squeeze() {
        let mut params = CommittedGroupParams::params_only(
            SisModulusProfileId::Q128Offset6A23801F,
            128,
            2,
            1,
            1,
            1,
            SparseChallengeConfig::production_for_ring_dim(128).unwrap(),
        )
        .with_decomp(4, 6, 2, 2, 2)
        .unwrap();
        params.own_group_mut().opening.opening_method = OpeningMethod::SubringCoefficientPacking {
            challenge_subring_dimension: 64,
        };

        for config in [
            SparseChallengeConfig::pm1_only(0),
            SparseChallengeConfig::pm1_only(1),
        ] {
            params.own_group_mut().opening.fold_challenge_config = config;
            let mut draw = FixedDraw::default();
            assert!(
                draw_group_fold_challenges::<F, F, _>(&mut draw, &params.final_group(), 1).is_err()
            );
            assert_eq!(draw.draws, 0);
        }
    }

    #[test]
    fn one_shot_response_probes_counter_zero_once_and_overflows() {
        let mut probed = Vec::new();
        let rejected = accepted_fold_response(FoldResponseSearch::OneShot, 1, 4, |counter| {
            probed.push(counter);
            Ok((counter == 1).then_some(()))
        });
        assert_eq!(rejected, Err(FoldResponseError::FoldOverflow { level: 1 }));
        assert_eq!(probed, vec![0]);

        let mut probed = Vec::new();
        let accepted = accepted_fold_response(FoldResponseSearch::OneShot, 1, 4, |counter| {
            probed.push(counter);
            Ok(Some(counter))
        });
        assert_eq!(accepted, Ok((0, 0)));
        assert_eq!(probed, vec![0]);

        // The same probe under a grinding search retries and accepts counter 1.
        let grind = accepted_fold_response(FoldResponseSearch::Grind, 1, 4, |counter| {
            Ok((counter == 1).then_some(()))
        });
        assert_eq!(grind, Ok((1, ())));
    }

    #[test]
    fn joint_grind_skips_different_group_first_nonces() {
        let group_accepts = [[0, 2], [1, 2]];
        let mut probed = Vec::new();
        let (nonce, ()) = first_jointly_accepted_nonce(4, |nonce| {
            probed.push(nonce);
            Ok(group_accepts
                .iter()
                .all(|accepted| accepted.contains(&nonce))
                .then_some(()))
        })
        .unwrap();

        assert_eq!(nonce, 2);
        assert_eq!(probed, vec![0, 1, 2]);
    }
}
