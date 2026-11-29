//! Complete selected native-root/Stage3 segment on the one borrowed cursor.
//! The returned claims are mandatory obligations for the first Raw receiver.
use crate::native_root::CpuSelectedProof;
use akita_error::AkitaError;
use akita_params::transcript_grinding::selected::SelectedBackendSite;
use akita_params::{GrindingSite, SumcheckProtocol};
use akita_sumcheck::{prove_sumcheck_core, SumcheckKernel, SumcheckShape};
use akita_transcript::full_prefix::BorrowedPcsChannel;
use akita_types::binary_source::{
    BinaryProjectionRows, BinaryResidualBounds, SelectedBackendWire, SelectedCarrierTerminalClaim,
    SelectedSumcheck, SelectedSumcheckPhase,
};
use akita_types::native_root_relation::SelectedRootSession;
use jolt_field::Prime128Offset275 as P;

pub(super) struct SelectedRootEndpoints {
    pub(super) root_point: Vec<P>,
    pub(super) root_evaluation: P,
    pub(super) prefix_point: Vec<P>,
    pub(super) prefix_evaluation: P,
}

fn scalar<C: BorrowedPcsChannel>(
    wire: &mut SelectedBackendWire<'_, C>,
    site: GrindingSite,
) -> Result<P, AkitaError> {
    let values = wire.field_challenge(SelectedBackendSite::Ordinary(site), 1)?;
    match values.as_slice() {
        [value] => Ok(*value),
        _ => wire.guard(Err(AkitaError::InvalidProof)),
    }
}

impl CpuSelectedProof<'_> {
    pub(super) fn prove_native_root<C: BorrowedPcsChannel>(
        &mut self,
        terminal: &SelectedCarrierTerminalClaim,
        wire: &mut SelectedBackendWire<'_, C>,
    ) -> Result<SelectedRootEndpoints, AkitaError> {
        let result = (|| {
            self.validate_context(wire.channel()?)?;
            let preparation = self.prepare_selected_root(terminal, wire.channel()?)?;
            let mut d_bytes = preparation.opening_payload_bytes()?;
            wire.message(&mut d_bytes)?;
            let challenges = wire.binary_fold()?;
            let mut relation = preparation.fold(&challenges, wire.channel()?)?;
            let mut root_b = self
                .commit_root(&mut relation, wire.channel()?)?
                .commitment_fields()?
                .to_vec();
            if root_b.len() != 192 {
                return Err(AkitaError::InvalidProof);
            }
            wire.fields(&mut root_b)?;
            let projections = BinaryProjectionRows::selected_q28(&wire.projection_rows()?)?;
            let bounds = BinaryResidualBounds::selected_q28()?;
            let mut y = projections.project(&relation.residuals()?, &bounds)?;
            wire.projection_values(&mut y)?;
            let alpha = scalar(wire, GrindingSite::RingSwitchAlpha { level: 0 })?;
            let tau0 = wire.field_challenge(
                SelectedBackendSite::Ordinary(GrindingSite::Tau0Point { level: 0 }),
                25,
            )?;
            let batches: [P; 13] = wire
                .field_challenge(
                    SelectedBackendSite::Ordinary(GrindingSite::Tau1Point { level: 0 }),
                    13,
                )?
                .try_into()
                .map_err(|_| AkitaError::InvalidProof)?;
            let gamma = scalar(wire, GrindingSite::Stage2Batch { level: 0 })?;
            let d = preparation.d;
            let layout = relation.layout()?;
            // The prover relation reads the leased reduced A in bounded column
            // blocks; it compiles the same weights, claim and B/D families as
            // the materialized `centered_matrix` input without its 243 MiB.
            let reduced = relation.reduced_matrix()?;
            let linear =
                reduced.with_coefficients(layout.material(), wire.channel()?, |matrix| {
                    layout.relation_reduced_q28(
                        terminal,
                        &challenges,
                        alpha,
                        &batches,
                        &projections,
                        &y,
                        &self.source.commitment,
                        &d,
                        matrix,
                        |x: &P| jolt_field::CanonicalEncoding::to_u128_checked(x),
                    )
                })?;
            let initial = linear.claim();
            // This selected Raw root has no legacy negative-binary compression
            // segment. Its exact mixed range is enforced by the fused kernel.
            let mut root =
                self.begin_root_sumcheck(linear, Vec::new(), tau0, gamma, wire.channel()?)?;
            let shape = SumcheckShape::new(25, 18)?;
            let mut transport =
                SelectedSumcheck::new(wire, SelectedSumcheckPhase::NativeRoot, shape, initial)?;
            let (root_point, _) = prove_sumcheck_core(&mut root, &mut transport, shape, 0)?;
            transport.finish()?;
            let root_evaluation = root.witness_evaluation()?;
            let rho = projections.batch(
                &batches[..7]
                    .try_into()
                    .map_err(|_| AkitaError::InvalidProof)?,
            )?;
            let authentication = [[batches[9], batches[10]], [batches[11], batches[12]]];
            let mut prefix = self.begin_prefix_product(
                layout,
                &rho,
                &root_point,
                alpha,
                authentication,
                wire.channel()?,
            )?;
            let setup_claim = prefix.input_claim();
            wire.fields(&mut [root_evaluation])?;
            wire.fields(&mut [setup_claim])?;
            let shape = SumcheckShape::new(26, 2)?;
            let phase = SelectedSumcheckPhase::Ordinary {
                protocol: SumcheckProtocol::Stage3,
                level: 0,
                stage: 0,
            };
            let mut transport = SelectedSumcheck::new(wire, phase, shape, setup_claim)?;
            let (prefix_point, _) = prove_sumcheck_core(&mut prefix, &mut transport, shape, 0)?;
            transport.finish()?;
            let prefix_evaluation = prefix.setup_prefix_evaluation()?;
            // The obligation remains mandatory even if the Stage3 weight is0.
            wire.fields(&mut [prefix_evaluation])?;
            Ok(SelectedRootEndpoints {
                root_point,
                root_evaluation,
                prefix_point,
                prefix_evaluation,
            })
        })();
        wire.guard(result)
    }
}

impl crate::native_root::CpuSelectedSetup {
    /// Prove one actual selected opening inside the caller's already-active
    /// copy. The same owning legacy RAII scope covers root, prefix and every
    /// ordinary kernel. This call never creates or ends an enclosing prefix.
    pub fn prove_opening<C: BorrowedPcsChannel>(
        &self,
        source: &crate::native_root::CpuSelectedSource,
        claim: &akita_types::binary_source::SelectedCarrierClaim,
        channel: &mut C,
    ) -> Result<akita_types::binary_source::SelectedOpeningOutput, AkitaError> {
        let mut scope = self.begin_opening(source, channel)?;
        let (carrier, terminal) = source.prove_carrier(claim, channel)?;
        let mut wire = SelectedBackendWire::prover(&self.material, channel)?;
        let endpoints = scope.prove_native_root(&terminal, &mut wire)?;
        scope.validate_context(wire.channel()?)?;
        let root = scope.root.as_ref().ok_or(AkitaError::InvalidProof)?;
        root.binding.require_context(wire.channel()?)?;
        let mut response = akita_prover::RingRelationProver::prove_selected_suffix(
            &self.backend,
            &scope.session,
            &self.material,
            [&self.prefix.commitment_handle, &root.inner],
            [
                akita_types::Commitment::new(self.prefix.public.commitment.rows[0].clone()),
                root.inner.committed.public.clone(),
            ],
            [endpoints.prefix_point, endpoints.root_point],
            [endpoints.prefix_evaluation, endpoints.root_evaluation],
            &mut wire,
        )?;
        wire.terminal_response(&mut response)?;
        scope.validate_context(wire.channel()?)?;
        let backend = wire.finish()?;
        use akita_prover::backend::ProofScopeConsumer;
        for resource in 0..=6 {
            scope.session.scope_lease().require_prepared(resource)?;
        }
        self.backend.finish_scope(&scope.session)?;
        Ok(akita_types::binary_source::SelectedOpeningOutput {
            proof: akita_types::binary_source::SelectedOpeningProof::from_segments(
                carrier, backend,
            )?,
            final_response: response,
        })
    }
}
