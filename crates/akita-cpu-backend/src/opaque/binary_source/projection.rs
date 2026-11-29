//! Private exact residual replay after the outgoing witness is fixed.

use super::*;
use akita_types::binary_source::{BinaryProjectionRequest, BinaryProjectionWitness};

pub(super) fn prepare<F, E>(
    backend: &CpuBackend<F, E>,
    binding: &OperationBinding,
    context: &ProofContext,
    handle: &CommitmentHandle<F, E>,
    request: &BinaryProjectionRequest,
) -> Result<(Vec<F>, Box<dyn std::any::Any + Send + Sync>), AkitaError>
where
    F: Field + CanonicalEncoding + 'static,
    E: Field + 'static,
{
    let source = handle.committed.source.binary_source().ok_or_else(|| {
        AkitaError::InvalidInput("projection requires a binary source handle".into())
    })?;
    let carriers = source.attached()?;
    source
        .manifest
        .validate_carrier(&handle.committed.parameters)?;
    let (schedule, root_layout) = binding.scope_lease().proof_plan()?;
    let group = super::binary_root_group(context, &root_layout, source.manifest.setup_group());
    if handle.owner != backend.owner_id()
        || context.fold_level() != 0
        || group.is_none()
        || schedule
            .root
            .params
            .group_params(&root_layout, group.unwrap_or(0))?
            .profile
            != source.carrier_profile
        || handle.committed.parameters != source.carrier_profile
        || handle.committed.retained.is_some()
    {
        return Err(AkitaError::InvalidInput(
            "projection source owner mismatch".into(),
        ));
    }
    // Rebuild from authenticated private source material and the accepted fold.
    // No retained public residual or projected value is trusted by this boundary.
    // The root build's response for these exact challenges is the same fold,
    // so it is taken when present and recomputed otherwise.
    let family = akita_challenges::FoldChallengeDistribution::BinaryRoot;
    let accepted = source
        .accepted
        .lock()
        .ok()
        .and_then(|mut accepted| accepted.take())
        .filter(|accepted| accepted.challenges == request.challenges);
    let (response, cached_residuals) = match accepted {
        Some(accepted) => (accepted.response, accepted.residuals),
        None => (
            fold_packed(
                source.manifest.descriptor(),
                &carriers.sources,
                &request.challenges,
                family,
            )?
            .ok_or_else(|| {
                AkitaError::InvalidInput("accepted binary response exceeds its interval".into())
            })?,
            None,
        ),
    };
    let prepared_a = carriers.public_a.prepared_adjoint()?;
    let span = tracing::info_span!("binary_root_residual_rows").entered();
    let residuals = match cached_residuals {
        Some(residuals) => residuals,
        None => {
            // A's limb transforms are public and already held: the q24 domain
            // by the commitment's prepared matrix, the others by the adjoint.
            let commit = &carriers.public_a.prepared;
            let transforms = |prime: u32| {
                if prime == commit.domain().prime() {
                    Some(commit.matrix_ntt())
                } else {
                    prepared_a.transforms(prime)
                }
            };
            crate::binary_root::BinaryRootRelation::remainders_with(
                source.manifest.descriptor(),
                &carriers.public_a.matrix,
                &transforms,
                &response,
                &source.images,
                &request.challenges,
                family,
            )?
        }
    };
    drop(span);
    binding
        .scope_lease()
        .admit_commitment(context, handle.committed.commitment_id)?;
    Ok((
        Vec::new(),
        Box::new(BinaryProjectionWitness {
            residuals,
            matrix: Arc::clone(&carriers.public_a.matrix),
            prepared_a: Some(prepared_a),
            digit_setup: backend.binary_digit_setup.tables()?,
        }),
    ))
}
