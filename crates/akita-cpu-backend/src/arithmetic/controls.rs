//! Application-facing cache controls and public resource diagnostics.
use super::{ComputeBackendSetup, CpuBackend, PreparedCrtNttProfile, PreparedNttCacheMetric};
use crate::opaque::NttExecutionRequirements;
use akita_error::AkitaError;
use akita_params::FoldSchedule;
use akita_types::{NttCacheKey, NttTransformDomain};

impl<F: jolt_field::Field + jolt_field::CanonicalEncoding, E> CpuBackend<F, E> {
    /// Prepare the CPU cache union for a complete commit-and-prove workload.
    pub fn prewarm(&self, schedule: &FoldSchedule) -> Result<(), AkitaError> {
        let prepared = self.prepared()?;
        let planned = NttExecutionRequirements::from_commit_and_prove_schedule(schedule)?;
        super::requirements::warm_joined_ntt_requirements(self, prepared, &planned)
    }

    /// Extension seam: external compute devices (a16z/jolt#2604).
    ///
    /// Build the shared-matrix NTT slot of `ring_d` and `domain` over the
    /// first `min(matrix_len / ring_d, max_ring_elements)` ring elements, the
    /// slot a later request for that prefix or a smaller one reads. An empty
    /// prefix builds nothing.
    pub fn prewarm_shared_ntt_prefix(
        &self,
        ring_d: usize,
        domain: NttTransformDomain,
        max_ring_elements: usize,
    ) -> Result<(), AkitaError> {
        let prepared = self.prepared()?;
        let num_ring_elements = prepared
            .expanded
            .shared_matrix()
            .num_field_elements()
            .checked_div(ring_d)
            .unwrap_or(0)
            .min(max_ring_elements);
        if num_ring_elements == 0 {
            return Ok(());
        }
        self.ensure_ntt_slot(
            prepared,
            NttCacheKey {
                ring_d,
                num_ring_elements,
                domain,
            },
        )
    }

    /// Initialized setup transforms for application profiling.
    pub fn shared_ntt_cache_metrics(&self) -> Result<Vec<PreparedNttCacheMetric>, AkitaError> {
        self.prepared()?.shared_ntt_cache_metrics()
    }

    /// Arithmetic capacity profile for an initialized ring degree.
    pub fn shared_ntt_profile(&self, ring_d: usize) -> Result<PreparedCrtNttProfile, AkitaError> {
        self.prepared()?.shared_ntt_profile(ring_d)
    }
}
