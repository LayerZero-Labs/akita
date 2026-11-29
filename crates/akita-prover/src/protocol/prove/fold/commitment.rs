use super::FoldSuccessorParams;
use crate::backend::{ProverBackend, RecursiveWitnessHandle};
use crate::protocol::ring_switch::NextWitnessState;
use akita_error::AkitaError;
use akita_serialization::AkitaSerialize;
use akita_types::GrindingReplay;
use jolt_field::{CanonicalEncoding, Field};

pub(in crate::protocol::prove) struct CommittedNextWitness<F: Field, WitnessHandle, M> {
    pub(in crate::protocol::prove) committed_witness_len: usize,
    pub(in crate::protocol::prove) plan: crate::backend::ValidatedRecursiveWitnessCommitPlan,
    pub(in crate::protocol::prove) witness_handle: WitnessHandle,
    pub(in crate::protocol::prove) binding: NextWitnessState<F>,
    pub(in crate::protocol::prove) commitment_material_handle: M,
}

/// Extension seam: commit and transcript-bind the witness consumed by the successor.
/// Shared fold orchestration for <https://github.com/LayerZero-Labs/akita/issues/285>.
/// The logical witness is computed once and retained for ring switching.
#[allow(clippy::too_many_arguments)]
pub(in crate::protocol::prove) fn commit_next_witness<F, E, B>(
    backend: &B,
    grinding: &mut akita_types::ProverGrinding<'_>,
    level: u32,
    next_params: FoldSuccessorParams<'_>,
    expected_output_witness_len: usize,
    next_witness_binding: akita_params::NextWitnessBindingPolicy,
    witness_handle: B::WitnessHandle,
) -> Result<CommittedNextWitness<F, B::WitnessHandle, B::CommitmentMaterialHandle>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: Field,
    B: ProverBackend<F, E>,
{
    let committed = commit_next_witness_core::<F, E, B>(
        backend,
        level,
        next_params,
        expected_output_witness_len,
        next_witness_binding,
        witness_handle,
    )?;
    match &committed.binding {
        NextWitnessState::OuterPayload(public_commitment) => {
            akita_transcript::send_field_group(
                grinding.state_mut(),
                akita_types::FoldSite::NextWitnessPayload { level }.id()?,
                public_commitment.coeffs(),
            )?;
        }
        NextWitnessState::TerminalInnerState(message) => {
            let FoldSuccessorParams::Terminal(terminal) = next_params else {
                return Err(AkitaError::Internal(
                    "terminal inner state bound for a recursive successor".into(),
                ));
            };
            let (sent, last_block) = terminal.split_last_t_block(message.fields())?;
            akita_transcript::send_field_group(
                grinding.state_mut(),
                akita_types::FoldSite::NextWitnessInnerState { level }.id()?,
                sent,
            )?;
            akita_transcript::send_field_digest(
                grinding.state_mut(),
                akita_types::FoldSite::NextWitnessInnerStateDigest { level }.id()?,
                last_block,
            )?;
        }
    }
    Ok(committed)
}

/// Canonical commitment/phase checks without choosing a transcript framing.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(in crate::protocol::prove) fn commit_next_witness_core<F, E, B>(
    backend: &B,
    level: u32,
    next_params: FoldSuccessorParams<'_>,
    expected_output_witness_len: usize,
    next_witness_binding: akita_params::NextWitnessBindingPolicy,
    witness_handle: B::WitnessHandle,
) -> Result<CommittedNextWitness<F, B::WitnessHandle, B::CommitmentMaterialHandle>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize,
    E: Field,
    B: ProverBackend<F, E>,
{
    let next_opening_ring_dim = next_params.inner_ring_dimension();
    let committed_witness_len = akita_params::witness_commitment_domain_len(
        witness_handle.manifest().logical_len(),
        next_opening_ring_dim,
    )?;
    if witness_handle.manifest().logical_len() != expected_output_witness_len {
        return Err(AkitaError::Internal(format!(
            "scheduled fold level {level} produced unexpected next-w length: expected={expected_output_witness_len}, actual={}",
            witness_handle.manifest().logical_len()
        )));
    }
    let _span = tracing::info_span!("commit_w_level", level).entered();
    let (parameters, source_encoding) = match next_params {
        FoldSuccessorParams::Recursive(params) => (
            crate::backend::WitnessCommitmentParameters::Recursive(params.params.clone()),
            Some(params.params.source_encoding),
        ),
        FoldSuccessorParams::Terminal(params) => (
            crate::backend::WitnessCommitmentParameters::Terminal(params.clone()),
            None,
        ),
    };
    let commit_plan = crate::backend::ValidatedRecursiveWitnessCommitPlan::new(
        witness_handle.manifest().logical_len(),
        committed_witness_len,
        next_opening_ring_dim,
        parameters,
        source_encoding,
        next_witness_binding,
    );
    let commitment_output = backend.commit_witness(witness_handle, &commit_plan)?;
    let (message, witness_handle, commitment_material_handle) =
        commitment_output.into_commitment_parts();
    drop(_span);
    let binding = match (message, next_witness_binding) {
        (
            crate::backend::NextWitnessBindingMessage::OuterPayload(payload),
            akita_params::NextWitnessBindingPolicy::OuterPayload,
        ) => NextWitnessState::OuterPayload(payload),
        (
            crate::backend::NextWitnessBindingMessage::TerminalInnerState(message),
            akita_params::NextWitnessBindingPolicy::TerminalInnerState,
        ) => {
            if !matches!(next_params, FoldSuccessorParams::Terminal(_)) {
                return Err(AkitaError::Internal(
                    "terminal inner state bound for a recursive successor".into(),
                ));
            }
            NextWitnessState::TerminalInnerState(message)
        }
        _ => {
            return Err(AkitaError::Internal(
                "next witness binding message differs from scheduled binding policy".into(),
            ))
        }
    };
    Ok(CommittedNextWitness {
        plan: commit_plan,
        committed_witness_len,
        witness_handle,
        binding,
        commitment_material_handle,
    })
}
