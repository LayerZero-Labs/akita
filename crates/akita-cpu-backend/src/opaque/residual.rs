//! Exports the residual witness at a zero-knowledge opening's cut.

use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_error::AkitaError;
use akita_params::{dispatch_for_field, CommitmentSliceCount, CommittedGroupParams};
use akita_prover::backend::{ResidualExportKernel, ResidualWitness};
use jolt_field::{CanonicalEncoding, ExtField, Field};
use zeroize::Zeroizing;

#[cfg(test)]
mod tests;

impl<F, E> ResidualExportKernel<F, E> for crate::opaque::CpuBackend<F, E>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + 'static,
    E: ExtField<F> + 'static,
{
    fn export_residual(
        &self,
        witness: &Self::WitnessHandle,
        material: &Self::CommitmentMaterialHandle,
        params: &CommittedGroupParams,
    ) -> Result<ResidualWitness, AkitaError> {
        let binding = witness.operation_binding();
        self.validate_binding(&binding)?;
        self.validate_binding(&material.binding())?;
        material.validate_committed_witness(&binding)?;
        let level = binding.fold_level();
        let schedule = binding.scope_lease().fold_schedule()?;
        let successor = (level as usize)
            .checked_sub(1)
            .and_then(|index| schedule.recursive_folds.get(index));
        if witness.phase != crate::opaque::WitnessPhase::ReadyInput(level)
            || successor.is_none_or(|fold| &fold.params != params)
        {
            return Err(AkitaError::InvalidInput(
                "residual export requires the admitted recursive successor".into(),
            ));
        }
        let profile = &params.own_group().profile;
        let ring_dim = profile.inner.matrix.ring_dimension();
        let n_a = profile.inner.matrix.output_rank();
        let live_blocks = profile.blocks.live_blocks;
        if profile.outer_slice_count != CommitmentSliceCount::ONE
            || profile.outer.matrix.ring_dimension() != ring_dim
        {
            return Err(AkitaError::InvalidInput(
                "a residual commitment has one slice and d_A = d_B".into(),
            ));
        }
        let [rows] = material.inner_rows() else {
            return Err(AkitaError::InvalidInput(
                "a residual commitment commits one source".into(),
            ));
        };
        let randomness = material.outer_randomness();
        if rows.ring_dim() != ring_dim
            || rows.count() != live_blocks * n_a
            || randomness.len() != profile.randomness_columns * ring_dim
        {
            return Err(AkitaError::InvalidInput(
                "residual material differs from the cut successor's parameters".into(),
            ));
        }
        let num_digits = profile.outer.digits.num_digits;
        let log_basis = profile.outer.digits.log_basis;
        let t_hat = dispatch_for_field!(
            akita_params::ProtocolDispatchSlot::Role(akita_params::RingRole::Inner),
            F,
            ring_dim,
            |D| {
                let rings = rows.as_ring_slice::<D>().map_err(|_| {
                    AkitaError::Internal("residual inner rows are not whole rings".into())
                })?;
                let row_digits = num_digits.checked_mul(D).ok_or_else(|| {
                    AkitaError::InvalidSetup("residual digit width overflow".into())
                })?;
                let total_digits = rings.len().checked_mul(row_digits).ok_or_else(|| {
                    AkitaError::InvalidSetup("residual digit length overflow".into())
                })?;
                let mut t_hat = Zeroizing::new(vec![0i8; total_digits]);
                let decompose = BalancedDecomposePow2Params::<F>::new(num_digits, log_basis);
                for (ring, dst) in rings.iter().zip(t_hat.chunks_exact_mut(row_digits)) {
                    akita_algebra::balanced_decompose_coefficients_pow2_i8_secret_into(
                        ring.coefficients(),
                        dst,
                        &decompose,
                    );
                }
                Ok::<_, AkitaError>(t_hat)
            }
        )?;
        Ok(ResidualWitness {
            w_k: Zeroizing::new(witness.logical.digits().collect()),
            t_hat,
            r_a: Zeroizing::new(randomness.to_vec()),
        })
    }
}
