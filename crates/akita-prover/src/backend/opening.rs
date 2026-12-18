//! Native openings and aggregate extension-opening reduction.
use super::{
    FoldProbeOutcome, OpeningSource, PreparedGroupOpening, ProofContext, ProverHandleFamily,
};
use jolt_poly::UnivariatePoly;

use akita_error::AkitaError;
use akita_params::OpeningClaimsLayout;
use jolt_field::{CanonicalEncoding, Field};

pub struct EorGroupRequest<'a, E: Field, C, W> {
    pub source: OpeningSource<'a, C, W>,
    pub point: &'a [E],
    pub ring_dimension: usize,
}
pub struct PreparedEor<E: Field, H> {
    pub openings: Vec<E>,
    pub proof_partials: Vec<E>,
    pub handle: H,
}
/// One group's native opening preparation at the current fold level.
pub struct GroupOpeningRequest<'a, E: Field, C, W> {
    pub context: ProofContext,
    pub source: OpeningSource<'a, C, W>,
    pub plan: super::ValidatedRecursiveGroupOpeningPlan<'a, E>,
}
/// Extension seam: external compute devices (a16z/jolt#2604).
///
/// One group's fold probe within a fold-response candidate.
pub struct OpeningFoldProbe<'a, H> {
    pub context: ProofContext,
    pub opening: &'a H,
    pub plan: super::ValidatedFoldProbePlan<'a>,
}
pub trait OpaqueOpeningKernel<F: Field + CanonicalEncoding, E: Field>:
    ProverHandleFamily<F, E> + super::ProofScopeConsumer
{
    /// Prepare every group, returning results in request order regardless of execution order.
    fn prepare_openings(
        &self,
        session: &Self::ProofSessionHandle,
        requests: &[GroupOpeningRequest<'_, E, Self::CommitmentHandle, Self::WitnessHandle>],
    ) -> Result<Vec<PreparedGroupOpening<E, Self::PreparedOpeningHandle>>, AkitaError>;
    fn probe_opening_fold(
        &self,
        context: &ProofContext,
        opening: &Self::PreparedOpeningHandle,
        plan: &crate::backend::ValidatedFoldProbePlan<'_>,
    ) -> Result<FoldProbeOutcome<Self::AcceptedFoldHandle>, AkitaError>;
    /// Extension seam: external compute devices (a16z/jolt#2604).
    ///
    /// Whether the prover hands every group of a fold-response candidate to
    /// [`Self::probe_opening_folds`] at once. Otherwise it draws and probes
    /// the groups one at a time and stops at the first rejection.
    fn batches_fold_probes(&self) -> bool {
        false
    }
    /// Extension seam: external compute devices (a16z/jolt#2604).
    ///
    /// Probe every group of one fold-response candidate and return the
    /// outcomes in `probes` order. A backend may run the probes concurrently.
    fn probe_opening_folds(
        &self,
        probes: &[OpeningFoldProbe<'_, Self::PreparedOpeningHandle>],
    ) -> Result<Vec<FoldProbeOutcome<Self::AcceptedFoldHandle>>, AkitaError> {
        probes
            .iter()
            .map(|probe| self.probe_opening_fold(&probe.context, probe.opening, &probe.plan))
            .collect()
    }
}
pub trait OpaqueEorKernel<F: Field + CanonicalEncoding, E: Field>:
    ProverHandleFamily<F, E> + super::ProofScopeConsumer
{
    fn prepare_eor(
        &self,
        session: &Self::ProofSessionHandle,
        context: &ProofContext,
        layout: &OpeningClaimsLayout,
        groups: &[EorGroupRequest<'_, E, Self::CommitmentHandle, Self::WitnessHandle>],
    ) -> Result<PreparedEor<E, Self::EorPreparationHandle>, AkitaError>;
    fn begin_eor(
        &self,
        preparation: Self::EorPreparationHandle,
        eta: &[E],
        coefficients: &[E],
    ) -> Result<(E, Self::EorSessionHandle), AkitaError>;
    fn eor_round(
        &self,
        session: &mut Self::EorSessionHandle,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError>;
    fn bind_eor_round(
        &self,
        session: &mut Self::EorSessionHandle,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError>;
    fn finish_eor(&self, session: Self::EorSessionHandle) -> Result<Vec<E>, AkitaError>;
}
