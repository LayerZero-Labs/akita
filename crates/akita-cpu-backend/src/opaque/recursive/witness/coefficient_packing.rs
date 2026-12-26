use super::{RecursiveWitnessFlat, SuffixRingGeometry, SuffixWitnessBatchView};
use crate::arithmetic::coefficient_packing::FusedPackingWeights;
use crate::opaque::{
    CpuBackend, SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
    SubringCoefficientPackingPlan,
};
use crate::sources::dense::seam_packing_partials;
use crate::sources::witness_coeffs::{CoeffKernel, CoeffSlab};
use akita_error::AkitaError;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced};
use std::marker::PhantomData;

pub(crate) fn suffix_witness_coefficient_packing_partials<F, E, const D: usize>(
    witness: &RecursiveWitnessFlat,
    fused_weights: &FusedPackingWeights<'_, E>,
) -> Result<SubringCoefficientPackingPartials<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    let point = fused_weights.tables().point();
    let geometry = witness.ring_geometry::<D>()?;
    if geometry.live_ring_elems != point.num_live_positions() {
        return Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: geometry.live_ring_elems,
        });
    }
    // Extension seam: projected L2 norm check (#538). Packing has a path for
    // packed cells only, so a 16-bit store is refused here, and the prover
    // admission keeps one away (`WitnessConsumer::CoefficientPacking`). An
    // `I16` path dispatches over the store in place of `packed`.
    let coordinates = PackingPartials::<F, E, D> {
        geometry,
        fused_weights,
        _marker: PhantomData,
    }
    .run(witness.coeffs().packed()?.view())?;
    SubringCoefficientPackingPartials::new(point.geometry(), point.num_live_blocks(), coordinates)
}

/// Packing partials of one witness's live rings.
struct PackingPartials<'w, 't, F, E: Field, const D: usize> {
    geometry: SuffixRingGeometry,
    fused_weights: &'w FusedPackingWeights<'t, E>,
    _marker: PhantomData<F>,
}

impl<F, E, const D: usize> CoeffKernel for PackingPartials<'_, '_, F, E, D>
where
    F: Field,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    type Output = Result<Vec<F>, AkitaError>;

    fn run<S: CoeffSlab>(self, slab: S) -> Self::Output {
        seam_packing_partials::<F, E, _, D>(
            &slab.rings::<F, D>(self.geometry.live_ring_elems)?,
            self.geometry.live_coeff_len,
            self.geometry.num_vars(),
            self.fused_weights,
        )
    }
}

impl<F, E, const D: usize>
    SubringCoefficientPackingBatchKernel<SuffixWitnessBatchView<'_, F, D>, F, E, D>
    for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    fn coefficient_packing_partials_batch(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: SuffixWitnessBatchView<'_, F, D>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        let fused_weights = FusedPackingWeights::new(plan.tables)?;
        source
            .polys
            .iter()
            .map(|witness| {
                suffix_witness_coefficient_packing_partials::<F, E, D>(witness, &fused_weights)
            })
            .collect()
    }
}
