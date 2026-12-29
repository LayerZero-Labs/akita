use super::{RecursiveWitnessFlat, SuffixRingGeometry, SuffixWitnessBatchView};
use crate::arithmetic::coefficient_packing::FusedPackingWeights;
use crate::opaque::{
    CpuBackend, SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
    SubringCoefficientPackingPlan,
};
use crate::sources::dense::seam_packing_partials;
use crate::sources::witness_coeffs::{CoeffKernel, CoeffView};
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
    let coordinates = witness.coeffs().dispatch(PackingPartials::<F, E, D> {
        geometry,
        fused_weights,
        _marker: PhantomData,
    })?;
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
    F: Field + CanonicalEncoding,
    E: ExtField<F> + akita_types::FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    type Output = Result<Vec<F>, AkitaError>;

    fn run<S: CoeffView>(self, view: S) -> Self::Output {
        seam_packing_partials::<F, E, _, D>(
            &view.rings::<F, D>(self.geometry.live_ring_elems)?,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arithmetic::coefficient_packing::try_i16_coefficient_packing_partials;
    use crate::arithmetic::coefficient_packing_fold::coefficient_packing_partials;
    use crate::sources::packed_digits::PackedSignedDigits;
    use crate::sources::witness_coeffs::I16CoeffView;
    use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
    use akita_types::{
        FpExtEncoding, PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables,
    };
    use jolt_field::{
        Ext2, FpExt4, Prime128Offset275, Prime128Offset6A23801F, Prime32Offset99, Prime64Offset59,
        Ring, Zero,
    };

    fn assert_views_match<F, E, const D: usize>(subring: usize, live_len: usize)
    where
        F: Field + CanonicalEncoding + Ring,
        E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F> + Ring,
    {
        let digits: Vec<i8> = (0..live_len)
            .map(|i| ((i * 53 + 17) % 256) as i16 as i8)
            .collect();
        let cells: Vec<i16> = digits.iter().copied().map(i16::from).collect();
        let packed = PackedSignedDigits::from_i8_digits_auto(digits.clone());
        let witness = RecursiveWitnessFlat::from_i8_digits(digits)
            .align_for_commitment_ring_dim(D)
            .unwrap();
        let geometry = witness.ring_geometry::<D>().unwrap();
        let packing_geometry =
            SubringCoefficientPackingGeometry::try_new(E::DEGREE, D, subring).unwrap();
        let point = (0..geometry.num_vars())
            .map(|i| E::from_base_fn(|c| F::from_u64((11 * i + 7 * c + 3) as u64)))
            .collect::<Vec<_>>();
        let tables = PreparedSubringCoefficientPackingPoint::new(
            packing_geometry,
            BasisMode::Lagrange,
            geometry.live_ring_elems,
            4,
            geometry.num_vars(),
            &point,
        )
        .and_then(SubringCoefficientPackingTables::new)
        .unwrap();
        let fused_weights = FusedPackingWeights::new(&tables).unwrap();

        let from_packed = PackingPartials::<F, E, D> {
            geometry,
            fused_weights: &fused_weights,
            _marker: PhantomData,
        }
        .run(packed.view())
        .unwrap();
        let from_i16 = PackingPartials::<F, E, D> {
            geometry,
            fused_weights: &fused_weights,
            _marker: PhantomData,
        }
        .run(I16CoeffView::from_slice(&cells))
        .unwrap();
        let mut narrow = cells.iter().copied().map(F::from_i16).collect::<Vec<_>>();
        narrow.resize(geometry.live_ring_elems * D, F::zero());
        let narrow_expected = coefficient_packing_partials::<F, E>(
            packing_geometry,
            geometry.live_ring_elems,
            4,
            &narrow,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap();
        assert_eq!(from_packed, narrow_expected);
        assert_eq!(from_i16, narrow_expected);

        let mut wide = vec![0i16; live_len];
        for (i, slot) in wide.iter_mut().enumerate() {
            *slot = match i {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -32_767,
                _ => ((i.wrapping_mul(0x9e37) % 65_536) as u16) as i16,
            };
        }
        let wide_witness = RecursiveWitnessFlat::from_i16_coeffs(wide.clone())
            .align_for_commitment_ring_dim(D)
            .unwrap();
        let got =
            suffix_witness_coefficient_packing_partials::<F, E, D>(&wide_witness, &fused_weights)
                .unwrap();
        let mut padded = wide.into_iter().map(F::from_i16).collect::<Vec<_>>();
        padded.resize(geometry.live_ring_elems * D, F::zero());
        let expected = coefficient_packing_partials::<F, E>(
            packing_geometry,
            geometry.live_ring_elems,
            4,
            &padded,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap();
        assert_eq!(got.coordinates(), expected);
    }

    #[test]
    fn coefficient_packing_i16_view_matches_packed_view() {
        for live_len in [6 * 256, 6 * 256 - 73] {
            assert_views_match::<Prime32Offset99, FpExt4<Prime32Offset99>, 256>(64, live_len);
        }
        for live_len in [6 * 128, 6 * 128 - 19] {
            assert_views_match::<Prime64Offset59, Ext2<Prime64Offset59>, 128>(64, live_len);
        }
        for live_len in [6 * 64, 6 * 64 - 11] {
            assert_views_match::<Prime128Offset6A23801F, Prime128Offset6A23801F, 64>(64, live_len);
            assert_views_match::<Prime128Offset275, Prime128Offset275, 64>(64, live_len);
        }
    }

    #[test]
    fn coefficient_packing_i16_stride8_crosses_chunk_reduction_boundary() {
        type F = Prime128Offset275;
        const D: usize = 512;
        const SUBRING: usize = 64;
        const LIVE_POSITIONS: usize = 8_193;
        const POSITIONS_PER_BLOCK: usize = 16_384;

        let packing_geometry = SubringCoefficientPackingGeometry::try_new(1, D, SUBRING).unwrap();
        assert_eq!(packing_geometry.subring_embedding_stride(), 8);

        let live_len = LIVE_POSITIONS * D - 17;
        let mut cells = vec![0i16; live_len];
        for (i, slot) in cells.iter_mut().enumerate() {
            *slot = match i {
                0 => i16::MIN,
                1 => i16::MAX,
                _ => ((i.wrapping_mul(0x9e37) ^ (i >> 5)) as u16) as i16,
            };
        }
        // Place extrema in the second chunk (position 8_192) so clearing `sums`
        // between chunks is tested on non-zero terms.
        cells[8_192 * D] = i16::MIN;
        cells[8_192 * D + 1] = i16::MAX;

        let witness = RecursiveWitnessFlat::from_i16_coeffs(cells.clone())
            .align_for_commitment_ring_dim(D)
            .unwrap();
        let geometry = witness.ring_geometry::<D>().unwrap();
        assert_eq!(geometry.live_ring_elems, LIVE_POSITIONS);

        let point = (0..geometry.num_vars())
            .map(|i| F::from_u64((19 * i + 5) as u64))
            .collect::<Vec<_>>();
        let tables = PreparedSubringCoefficientPackingPoint::new(
            packing_geometry,
            BasisMode::Lagrange,
            LIVE_POSITIONS,
            POSITIONS_PER_BLOCK,
            geometry.num_vars(),
            &point,
        )
        .and_then(SubringCoefficientPackingTables::new)
        .unwrap();
        assert_eq!(tables.point().num_live_blocks(), 1);
        let fused_weights = FusedPackingWeights::new(&tables).unwrap();

        let got = suffix_witness_coefficient_packing_partials::<F, F, D>(&witness, &fused_weights)
            .unwrap();
        let rings = I16CoeffView::from_slice(&cells)
            .rings::<F, D>(LIVE_POSITIONS)
            .unwrap();
        let fast = try_i16_coefficient_packing_partials::<F, F, _, D>(
            &rings,
            geometry.live_coeff_len,
            LIVE_POSITIONS * D,
            geometry.num_vars(),
            &fused_weights,
        )
        .expect("the 16-bit kernel admits this field pair")
        .unwrap();
        let mut padded = cells.iter().copied().map(F::from_i16).collect::<Vec<_>>();
        padded.resize(LIVE_POSITIONS * D, F::zero());
        let expected = coefficient_packing_partials::<F, F>(
            packing_geometry,
            LIVE_POSITIONS,
            POSITIONS_PER_BLOCK,
            &padded,
            tables.position_weights(),
            tables.packing_weights(),
        )
        .unwrap();
        assert_eq!(fast, expected);
        assert_eq!(got.coordinates(), expected);
    }

    #[test]
    fn coefficient_packing_i16_unsupported_field_pair_uses_fallback() {
        type F = Prime64Offset59;
        const D: usize = 64;
        const SUBRING: usize = 64;

        let packing_geometry = SubringCoefficientPackingGeometry::try_new(1, D, SUBRING).unwrap();
        for live_len in [6 * D, 6 * D - 13] {
            let mut cells = vec![0i16; live_len];
            for (i, slot) in cells.iter_mut().enumerate() {
                *slot = match i {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    _ => ((i.wrapping_mul(0x9e37) % 65_536) as u16) as i16,
                };
            }
            let witness = RecursiveWitnessFlat::from_i16_coeffs(cells.clone())
                .align_for_commitment_ring_dim(D)
                .unwrap();
            let geometry = witness.ring_geometry::<D>().unwrap();
            let point = (0..geometry.num_vars())
                .map(|i| F::from_u64((13 * i + 7) as u64))
                .collect::<Vec<_>>();
            let tables = PreparedSubringCoefficientPackingPoint::new(
                packing_geometry,
                BasisMode::Lagrange,
                geometry.live_ring_elems,
                4,
                geometry.num_vars(),
                &point,
            )
            .and_then(SubringCoefficientPackingTables::new)
            .unwrap();
            let fused_weights = FusedPackingWeights::new(&tables).unwrap();

            let rings = I16CoeffView::from_slice(&cells)
                .rings::<F, D>(geometry.live_ring_elems)
                .unwrap();
            assert!(try_i16_coefficient_packing_partials::<F, F, _, D>(
                &rings,
                geometry.live_coeff_len,
                geometry.live_ring_elems * D,
                geometry.num_vars(),
                &fused_weights,
            )
            .is_none());

            let got =
                suffix_witness_coefficient_packing_partials::<F, F, D>(&witness, &fused_weights)
                    .unwrap();
            let mut padded = cells.iter().copied().map(F::from_i16).collect::<Vec<_>>();
            padded.resize(geometry.live_ring_elems * D, F::zero());
            let expected = coefficient_packing_partials::<F, F>(
                packing_geometry,
                geometry.live_ring_elems,
                4,
                &padded,
                tables.position_weights(),
                tables.packing_weights(),
            )
            .unwrap();
            assert_eq!(got.coordinates(), expected);
        }
    }
}
