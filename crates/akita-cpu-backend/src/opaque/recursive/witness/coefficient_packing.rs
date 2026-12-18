use super::{RecursiveWitnessFlat, SuffixWitnessBatchView};
use crate::arithmetic::coefficient_packing::{
    coefficient_packing_partials_with_device, CoefficientPackingDevice, FusedPackingWeights,
    PackedDigitsPackingInput, COEFFICIENT_PACKING_DEVICE,
};
use crate::opaque::{
    CpuBackend, SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
    SubringCoefficientPackingPlan,
};
use crate::sources::block_digits::PackedDigits;
use crate::sources::dense::seam_packing_partials;
use akita_error::AkitaError;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced};

pub(crate) fn suffix_witness_coefficient_packing_partials<F, E, const D: usize>(
    witness: &RecursiveWitnessFlat,
    fused_weights: &FusedPackingWeights<'_, E>,
) -> Result<SubringCoefficientPackingPartials<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    let point = fused_weights.tables().point();
    let view = witness.view::<F, D>()?;
    if view.live_ring_elems != point.num_live_positions() {
        return Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: view.live_ring_elems,
        });
    }
    let coordinates = seam_packing_partials::<F, E, _, D>(
        &PackedDigits {
            digits: view.digits,
            num_rings: view.live_ring_elems,
        },
        view.live_coeff_len,
        view.num_vars(),
        fused_weights,
    )?;
    SubringCoefficientPackingPartials::new(point.geometry(), point.num_live_blocks(), coordinates)
}

/// Partials of every witness, each offered to `device` first when its digits
/// sit in page-aligned storage.
pub(crate) fn suffix_witness_coefficient_packing_partials_with_device<F, E, const D: usize>(
    device: &dyn CoefficientPackingDevice,
    witnesses: &[&RecursiveWitnessFlat],
    tables: &akita_types::SubringCoefficientPackingTables<E>,
) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    coefficient_packing_partials_with_device(
        tables,
        witnesses.iter().copied(),
        |device_tables, witness| {
            let view = witness.view::<F, D>().ok()?;
            let page_aligned = view.digits.page_aligned()?;
            let shape = device_tables.shape::<D>(view.num_vars(), view.live_coeff_len)?;
            if view.digits.start() != 0
                || view.live_coeff_len > view.digits.stored_len()
                || view.live_ring_elems != shape.num_live_positions
            {
                return None;
            }
            device.packed_digits_fp128_partials(&PackedDigitsPackingInput {
                page_aligned,
                bit_width: view.digits.bit_width(),
                shape,
            })
        },
        suffix_witness_coefficient_packing_partials::<F, E, D>,
    )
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
        if let Some(device) = COEFFICIENT_PACKING_DEVICE.get() {
            return suffix_witness_coefficient_packing_partials_with_device::<F, E, D>(
                device.as_ref(),
                &source.polys,
                plan.tables,
            );
        }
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
