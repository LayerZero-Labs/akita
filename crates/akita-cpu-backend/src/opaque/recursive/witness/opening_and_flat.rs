use super::handles_and_relation::{OpaqueRecursiveWitness, OpaqueWitnessOpeningState};
use super::stage_sessions::{cpu_witness_eor_session_from_witnesses, CpuExtensionOpeningSession};
use crate::opaque::{CpuBackend, CpuFoldResponses, DecomposeFoldWitness, FoldResponse};
use crate::sources::block_digits::evaluate::{evaluate_and_fold_base, evaluate_and_fold_ring};
use crate::sources::block_digits::DigitShape;
use crate::sources::packed_digits::PackedSignedDigits;
use crate::sources::poly_helpers::element_partitioned_decompose_fold;
use crate::sources::witness_coeffs::{CoeffKernel, CoeffSlab, WitnessCoeffs};
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_error::{checked, AkitaError};
use akita_params::{WitnessCoeffBound, WitnessLayout};
#[cfg(test)]
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, ExtField, Field};
use std::marker::PhantomData;

impl<F, E> crate::opaque::consumer_kernels::CpuWitnessOpeningKernel<F, E>
    for crate::opaque::CpuBackend<F, E>
where
    F: Field + CanonicalEncoding + Send + Sync + 'static,
    E: ExtField<F>
        + jolt_field::Unreduced
        + jolt_field::Fold
        + jolt_field::MulBaseUnreduced<F>
        + Send
        + Sync
        + 'static,
{
    type WitnessOpeningHandle = crate::opaque::CpuWitnessOpeningHandle<E>;
    type WitnessEorSessionHandle = CpuExtensionOpeningSession<E>;
    fn prepare_witness_opening(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        witness_handle: &Self::WitnessHandle,
        plan: &crate::opaque::ValidatedWitnessOpeningPlan<'_, E>,
    ) -> Result<crate::opaque::PreparedWitnessOpening<E, Self::WitnessOpeningHandle>, AkitaError>
    {
        if witness_handle.logical.live_coeff_len() != plan.witness_len() {
            return Err(AkitaError::InvalidInput(
                "recursive witness opening plan disagrees with its witness length".into(),
            ));
        }
        let (partials, tensor_evals) = akita_params::dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Inner),
            F,
            plan.ring_dimension(),
            |D| {
                let view = witness_handle.logical.view::<F, D>()?;
                Ok::<_, AkitaError>((
                    view.tensor_extension_column_partials::<E>(plan.point())?,
                    view.tensor_packed_extension_evals::<E>()?,
                ))
            }
        )?;
        let opening = akita_types::derive_tensor_extension_opening_claim_from_partials::<F, E>(
            plan.point(),
            &partials,
        )?;
        Ok(crate::opaque::PreparedWitnessOpening::new(
            vec![opening],
            partials,
            OpaqueWitnessOpeningState {
                source_operation: witness_handle.binding.operation_id(),
                point: plan.point().to_vec(),
                tensor_evals,
                witness_len: witness_handle.logical.live_coeff_len(),
                ring_dimension: plan.ring_dimension(),
            },
        ))
    }

    fn begin_witness_eor(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        witness_handle: &Self::WitnessHandle,
        opening_handle: Self::WitnessOpeningHandle,
        plan: &crate::opaque::ValidatedWitnessEorPlan<'_, E>,
    ) -> Result<Self::WitnessEorSessionHandle, AkitaError> {
        if opening_handle.ring_dimension != plan.ring_dimension()
            || opening_handle.witness_len != witness_handle.logical.live_coeff_len()
            || opening_handle.source_operation != witness_handle.binding.operation_id()
        {
            return Err(AkitaError::InvalidInput(
                "recursive witness EOR plan disagrees with its opening geometry".into(),
            ));
        }
        let (split_bits, _) = akita_types::tensor_opening_split::<F, E>()?;
        if opening_handle.point.get(split_bits..) != Some(plan.tail_point()) {
            return Err(AkitaError::InvalidInput(
                "EOR point differs from the retained opening".into(),
            ));
        }
        let [coefficient] = plan.claim_coefficients() else {
            return Err(AkitaError::InvalidSize {
                expected: 1,
                actual: plan.claim_coefficients().len(),
            });
        };
        cpu_witness_eor_session_from_witnesses::<F, E>(
            vec![opening_handle.tensor_evals],
            core::slice::from_ref(coefficient),
            plan.tail_point(),
            plan.eta(),
            plan.extra_point().to_vec(),
            plan.input_claim(),
        )
    }
}

/// D-agnostic owner for the recursive witness vector `w`.
///
/// Extension seam: projected L2 norm check (#538). 16-bit witness cells store
/// their coefficients here as an I16 [`WitnessCoeffs`]. The stored coefficients
/// are private to this file. Outside it they are read only through
/// [`Self::coeffs`] or, under a ring dimension, through [`Self::view`], whose
/// kernels dispatch once per call over the store.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(unreachable_pub)]
pub(crate) struct RecursiveWitnessFlat {
    coeffs: WitnessCoeffs,
    pub(in crate::opaque) live_coeff_len: usize,
    pub(in crate::opaque) committed_coeff_len: Option<usize>,
    pub(in crate::opaque) commitment_ring_dim: Option<usize>,
}

impl RecursiveWitnessFlat {
    #[doc(hidden)]
    pub(crate) fn from_i8_digits(digits: Vec<i8>) -> Self {
        let live_coeff_len = digits.len();
        Self {
            coeffs: WitnessCoeffs::Packed(PackedSignedDigits::from_i8_digits_auto(digits)),
            live_coeff_len,
            committed_coeff_len: None,
            commitment_ring_dim: None,
        }
    }

    #[doc(hidden)]
    pub(crate) fn from_i16_cells(cells: Vec<i16>) -> Self {
        let live_coeff_len = cells.len();
        Self {
            coeffs: WitnessCoeffs::from_i16_cells(cells),
            live_coeff_len,
            committed_coeff_len: None,
            commitment_ring_dim: None,
        }
    }

    /// The witness `coeffs` a producer generated for `layout`, each
    /// coefficient within the producer's `bound`.
    pub(crate) fn from_witness_layout(
        coeffs: WitnessCoeffs,
        layout: &WitnessLayout,
        bound: WitnessCoeffBound,
    ) -> Result<Self, AkitaError> {
        let expected = layout.live_coeff_len();
        if coeffs.len() != expected {
            return Err(AkitaError::Internal(format!(
                "generated recursive witness length mismatch: expected {expected}, actual {}",
                coeffs.len(),
            )));
        }
        if !coeffs.extrema().fits(bound) {
            return Err(AkitaError::Internal(
                "recursive witness contains coefficients outside its declared bound".into(),
            ));
        }
        Ok(Self {
            coeffs,
            live_coeff_len: expected,
            committed_coeff_len: None,
            commitment_ring_dim: None,
        })
    }

    pub(crate) fn from_tensor_packed_digits(
        digits: PackedSignedDigits,
        live_coeff_len: usize,
    ) -> Result<Self, AkitaError> {
        if live_coeff_len > digits.len() {
            return Err(AkitaError::InvalidSize {
                expected: digits.len(),
                actual: live_coeff_len,
            });
        }
        Ok(Self {
            coeffs: WitnessCoeffs::Packed(digits),
            live_coeff_len,
            committed_coeff_len: None,
            commitment_ring_dim: None,
        })
    }

    pub(crate) fn align_for_commitment_ring_dim(
        mut self,
        ring_dim: usize,
    ) -> Result<Self, AkitaError> {
        if ring_dim == 0 || !ring_dim.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "recursive witness commitment ring dimension must be a power of two".into(),
            ));
        }
        let committed_len =
            akita_params::witness_commitment_domain_len(self.coeffs.len(), ring_dim)?;
        self.committed_coeff_len = Some(committed_len);
        self.commitment_ring_dim = Some(ring_dim);
        Ok(self)
    }

    #[cfg(test)]
    pub(crate) fn to_i8_digits(&self) -> Vec<i8> {
        self.coeffs
            .packed()
            .expect("test witnesses are packed")
            .decode()
    }

    pub(crate) fn coeffs(&self) -> &WitnessCoeffs {
        &self.coeffs
    }

    pub(crate) fn live_coeff_len(&self) -> usize {
        self.live_coeff_len
    }

    pub(crate) fn commitment_physical_len(&self) -> Result<usize, AkitaError> {
        match self.committed_coeff_len {
            Some(committed_len) => Ok(committed_len),
            None => self
                .coeffs
                .len()
                .max(1)
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    AkitaError::Internal(
                        "recursive witness commitment extent overflows usize".into(),
                    )
                }),
        }
    }

    #[cfg(test)]
    pub(crate) fn committed_coeff_len(&self) -> Result<usize, AkitaError> {
        self.committed_coeff_len.ok_or(AkitaError::InvalidProof)
    }

    /// Ring extents under ring dimension `D`, over the committed extent of an
    /// aligned witness and over the stored coefficients otherwise.
    pub(crate) fn ring_geometry<const D: usize>(&self) -> Result<SuffixRingGeometry, AkitaError> {
        SuffixRingGeometry::new::<D>(self.physical_len::<D>()?, self.live_coeff_len)
    }

    fn physical_len<const D: usize>(&self) -> Result<usize, AkitaError> {
        let physical_len = match (self.committed_coeff_len, self.commitment_ring_dim) {
            (Some(committed_len), Some(ring_dim)) if ring_dim == D => committed_len,
            (Some(_), Some(_)) => return Err(AkitaError::Internal(
                "aligned witness view ring dimension differs from its commitment ring dimension"
                    .into(),
            )),
            (None, None) => self.coeffs.len(),
            _ => {
                return Err(AkitaError::Internal(
                    "witness commitment extent and ring dimension are not both present".into(),
                ))
            }
        };
        if !physical_len.is_multiple_of(D) {
            return Err(AkitaError::InvalidSize {
                expected: D,
                actual: physical_len,
            });
        }
        if physical_len < self.coeffs.len() {
            return Err(AkitaError::InvalidSize {
                expected: self.coeffs.len(),
                actual: physical_len,
            });
        }
        Ok(physical_len)
    }

    #[doc(hidden)]
    #[allow(unreachable_pub)]
    pub(crate) fn view<F: Field, const D: usize>(
        &self,
    ) -> Result<SuffixWitnessView<'_, F, D>, AkitaError> {
        SuffixWitnessView::from_recursive_witness(
            &self.coeffs,
            self.physical_len::<D>()?,
            self.live_coeff_len,
        )
    }
}

/// Ring extents of a recursive witness under one ring dimension.
#[derive(Clone, Copy)]
pub(crate) struct SuffixRingGeometry {
    pub(super) live_coeff_len: usize,
    pub(super) live_ring_elems: usize,
    #[cfg(test)]
    pub(super) padded_ring_elems: usize,
    num_vars: usize,
}

impl SuffixRingGeometry {
    fn new<const D: usize>(physical_len: usize, live_coeff_len: usize) -> Result<Self, AkitaError> {
        if live_coeff_len > physical_len {
            return Err(AkitaError::InvalidSize {
                expected: physical_len,
                actual: live_coeff_len,
            });
        }

        let padded_ring_elems = (physical_len / D)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                AkitaError::Internal("recursive witness ring extent overflows usize".into())
            })?
            .max(1);
        let total = akita_error::checked::product([padded_ring_elems, D]).ok_or_else(|| {
            AkitaError::Internal("recursive witness ring elems times D overflow".into())
        })?;
        Ok(Self {
            live_coeff_len,
            live_ring_elems: live_coeff_len.div_ceil(D),
            #[cfg(test)]
            padded_ring_elems,
            num_vars: total.trailing_zeros() as usize,
        })
    }

    #[inline]
    pub(crate) fn num_vars(&self) -> usize {
        self.num_vars
    }
}

/// D-specific view over a recursive witness's coefficient store, zero-padded
/// to its physical extent.
#[derive(Clone, Copy)]
pub(crate) struct SuffixWitnessView<'a, F: Field, const D: usize> {
    pub(super) coeffs: &'a WitnessCoeffs,
    pub(super) physical_len: usize,
    pub(super) geometry: SuffixRingGeometry,
    pub(super) _marker: PhantomData<F>,
}

impl<'a, F: Field, const D: usize> SuffixWitnessView<'a, F, D> {
    fn from_recursive_witness(
        coeffs: &'a WitnessCoeffs,
        physical_len: usize,
        live_coeff_len: usize,
    ) -> Result<Self, AkitaError> {
        Ok(Self {
            coeffs,
            physical_len,
            geometry: SuffixRingGeometry::new::<D>(physical_len, live_coeff_len)?,
            _marker: PhantomData,
        })
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn block_elem(
        &self,
        block_idx: usize,
        col_idx: usize,
        num_positions_per_block: usize,
    ) -> Option<[i8; D]> {
        block_idx
            .checked_mul(num_positions_per_block)
            .and_then(|base| base.checked_add(col_idx))
            .and_then(|index| self.ring_elem(index))
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn ring_elem(&self, index: usize) -> Option<[i8; D]> {
        let digits = self
            .coeffs
            .packed()
            .expect("test witnesses are packed")
            .zero_padded(self.physical_len)
            .expect("the physical extent covers the stored digits");
        (index < self.geometry.padded_ring_elems)
            .then(|| digits.decode_array(index * D).ok())
            .flatten()
    }

    #[inline]
    pub(super) fn num_live_blocks(
        &self,
        num_positions_per_block: usize,
    ) -> Result<usize, AkitaError> {
        if num_positions_per_block == 0 || self.physical_len == 0 {
            return Err(AkitaError::InvalidInput(
                "recursive witness requires positive exact block geometry".into(),
            ));
        }
        Ok(self
            .geometry
            .live_ring_elems
            .div_ceil(num_positions_per_block))
    }

    #[inline]
    pub(crate) fn num_vars(&self) -> usize {
        self.geometry.num_vars()
    }
}

impl<'a, F, const D: usize> SuffixWitnessView<'a, F, D>
where
    F: Field + CanonicalEncoding,
{
    #[cfg(test)]
    pub(crate) fn fold_blocks(
        &self,
        scalars: &[F],
        num_positions_per_block: usize,
    ) -> Vec<CyclotomicRing<F, D>> {
        let num_live_blocks = self.num_live_blocks(num_positions_per_block).unwrap();
        cfg_into_iter!(0..num_live_blocks)
            .map(|block_idx| {
                let mut acc = [F::zero(); D];
                for (col_idx, &scalar) in scalars.iter().take(num_positions_per_block).enumerate() {
                    let Some(ring) = self.block_elem(block_idx, col_idx, num_positions_per_block)
                    else {
                        break;
                    };
                    for (coeff, &d) in acc.iter_mut().zip(ring.iter()) {
                        if d != 0 {
                            *coeff += scalar * F::from_i8(d);
                        }
                    }
                }
                CyclotomicRing::from_coefficients(acc)
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn fold_blocks_ring(
        &self,
        scalars: &[CyclotomicRing<F, D>],
        num_positions_per_block: usize,
    ) -> Vec<CyclotomicRing<F, D>> {
        let num_live_blocks = self.num_live_blocks(num_positions_per_block).unwrap();
        cfg_into_iter!(0..num_live_blocks)
            .map(|block_idx| {
                let mut acc = CyclotomicRing::<F, D>::zero();
                for (col_idx, scalar) in scalars.iter().take(num_positions_per_block).enumerate() {
                    let Some(digits) = self.block_elem(block_idx, col_idx, num_positions_per_block)
                    else {
                        break;
                    };
                    let ring = CyclotomicRing::<F, D>::from_coefficients(
                        digits.map(|digit| F::from_i8(digit)),
                    );
                    ring.mul_accumulate_sparse_rhs_into(scalar, &mut acc);
                }
                acc
            })
            .collect()
    }

    pub(crate) fn evaluate_and_fold(
        &self,
        live_block_weights: &[F],
        position_weights: &[F],
        num_positions_per_block: usize,
    ) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError> {
        self.coeffs.dispatch(BaseEvaluateAndFold::<F, D> {
            live_block_weights,
            position_weights,
            num_positions_per_block,
            num_live_blocks: self.num_live_blocks(num_positions_per_block)?,
            num_rings: self.physical_len / D,
        })
    }

    pub(crate) fn evaluate_and_fold_ring(
        &self,
        live_block_weights: &[CyclotomicRing<F, D>],
        position_weights: &[CyclotomicRing<F, D>],
        num_positions_per_block: usize,
    ) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError> {
        self.coeffs.dispatch(RingEvaluateAndFold {
            live_block_weights,
            position_weights,
            num_positions_per_block,
            num_live_blocks: self.num_live_blocks(num_positions_per_block)?,
            num_rings: self.physical_len / D,
        })
    }

    pub(crate) fn evaluate_and_fold_subfield(
        &self,
        multipliers: &akita_types::SubfieldMultiplierOpeningPoint<F>,
        num_positions_per_block: usize,
    ) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError> {
        let position_weights = multipliers.materialize_position_rings::<D>()?;
        let live_block_weights = multipliers.materialize_fold_rings::<D>()?;
        self.evaluate_and_fold_ring(
            &live_block_weights,
            &position_weights,
            num_positions_per_block,
        )
    }

    #[tracing::instrument(skip_all, name = "SuffixWitnessView::decompose_fold")]
    pub(crate) fn decompose_fold(
        &self,
        challenges: &[SparseChallenge],
        num_positions_per_block: usize,
        num_digits: usize,
        _log_basis: u32,
    ) -> Result<FoldResponse, AkitaError> {
        let num_live_blocks = self.num_live_blocks(num_positions_per_block)?;
        if challenges.len() != num_live_blocks {
            return Err(AkitaError::InvalidSize {
                expected: num_live_blocks,
                actual: challenges.len(),
            });
        }
        if num_digits != 1 {
            return Err(AkitaError::InvalidSetup(
                "recursive digit witness decomposition requires one tight digit".into(),
            ));
        }

        self.coeffs
            .dispatch(DecomposeFold::<D> {
                challenges,
                chunk_ranges: std::slice::from_ref(&(0..challenges.len())),
                num_positions_per_block,
                num_rings: self.geometry.live_ring_elems,
            })?
            .pop()
            .ok_or_else(|| AkitaError::Internal("witness fold omitted its output".into()))
    }

    #[tracing::instrument(skip_all, name = "SuffixWitnessView::decompose_fold_chunked")]
    pub(crate) fn decompose_fold_chunked(
        &self,
        challenges: &[SparseChallenge],
        chunk_ranges: &[std::ops::Range<usize>],
        num_positions_per_block: usize,
        num_digits: usize,
    ) -> Result<Vec<FoldResponse>, AkitaError> {
        let num_live_blocks = self.num_live_blocks(num_positions_per_block)?;
        if challenges.len() != num_live_blocks || num_digits != 1 {
            return Err(AkitaError::InvalidSetup(
                "recursive chunked fold plan disagrees with tight witness geometry".into(),
            ));
        }
        for range in chunk_ranges {
            checked::product([range.start, num_positions_per_block]).ok_or_else(|| {
                AkitaError::Internal("witness fold chunk ring start overflow".into())
            })?;
            checked::product([range.end, num_positions_per_block]).ok_or_else(|| {
                AkitaError::Internal("witness fold chunk ring end overflow".into())
            })?;
            challenges.get(range.clone()).ok_or_else(|| {
                AkitaError::Internal("witness fold chunk challenge range is out of bounds".into())
            })?;
        }
        self.coeffs.dispatch(DecomposeFold::<D> {
            challenges,
            chunk_ranges,
            num_positions_per_block,
            num_rings: self.geometry.live_ring_elems,
        })
    }
}

/// The base-weight evaluation and block fold of an opening, over the first
/// `num_rings` rings.
struct BaseEvaluateAndFold<'w, F, const D: usize> {
    live_block_weights: &'w [F],
    position_weights: &'w [F],
    num_positions_per_block: usize,
    num_live_blocks: usize,
    num_rings: usize,
}

impl<F: Field + CanonicalEncoding, const D: usize> CoeffKernel for BaseEvaluateAndFold<'_, F, D> {
    type Output = Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError>;

    fn run<S: CoeffSlab>(self, slab: S) -> Self::Output {
        evaluate_and_fold_base::<F, _, D>(
            &slab.rings::<F, D>(self.num_rings)?,
            self.live_block_weights,
            self.position_weights,
            self.num_positions_per_block,
            self.num_live_blocks,
        )
    }
}

/// [`BaseEvaluateAndFold`] with ring weights.
struct RingEvaluateAndFold<'w, F: Field, const D: usize> {
    live_block_weights: &'w [CyclotomicRing<F, D>],
    position_weights: &'w [CyclotomicRing<F, D>],
    num_positions_per_block: usize,
    num_live_blocks: usize,
    num_rings: usize,
}

impl<F: Field + CanonicalEncoding, const D: usize> CoeffKernel for RingEvaluateAndFold<'_, F, D> {
    type Output = Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError>;

    fn run<S: CoeffSlab>(self, slab: S) -> Self::Output {
        evaluate_and_fold_ring::<F, _, D>(
            &slab.rings::<F, D>(self.num_rings)?,
            self.live_block_weights,
            self.position_weights,
            self.num_positions_per_block,
            self.num_live_blocks,
        )
    }
}

/// The witness fold of the first `num_rings` rings, one response per chunk of
/// blocks.
struct DecomposeFold<'c, const D: usize> {
    challenges: &'c [SparseChallenge],
    chunk_ranges: &'c [std::ops::Range<usize>],
    num_positions_per_block: usize,
    num_rings: usize,
}

impl<const D: usize> CoeffKernel for DecomposeFold<'_, D> {
    type Output = Result<Vec<FoldResponse>, AkitaError>;

    fn run<S: CoeffSlab>(self, slab: S) -> Self::Output {
        element_partitioned_decompose_fold::<_, D>(
            &slab.block_digits::<D>(self.num_rings)?,
            self.challenges,
            self.chunk_ranges,
            self.num_positions_per_block,
            DigitShape {
                num_digits: 1,
                log_basis: 1,
            },
        )
    }
}

// ===========================================================================
// Source-typed prove views + CpuBackend kernels for [`RecursiveWitnessFlat`].
// ===========================================================================

use crate::opaque::{
    DecomposeFoldBatchPlan, DecomposeFoldPlan, OpeningFoldPlan, RootOpeningSource, RootPolyMeta,
    RootPolyShape,
};
use crate::opaque::{OpeningBatchKernel, OpeningFoldKernel, OpeningFoldOutput};

fn padded_ring_elems_for_live_len<const D: usize>(live_coeff_len: usize) -> usize {
    live_coeff_len.div_ceil(D).next_power_of_two().max(1)
}

/// Same-point batch view over several [`RecursiveWitnessFlat`] suffix witnesses.
#[derive(Clone)]
pub(crate) struct SuffixWitnessBatchView<'a, F: Field, const D: usize> {
    pub(super) polys: Vec<&'a RecursiveWitnessFlat>,
    pub(super) _marker: PhantomData<F>,
}

impl<F, const D: usize> RootPolyShape<F, D> for RecursiveWitnessFlat
where
    F: Field,
{
    fn num_ring_elems(&self) -> usize {
        padded_ring_elems_for_live_len::<D>(self.live_coeff_len)
    }

    fn num_live_ring_elems(&self) -> usize {
        self.live_coeff_len.div_ceil(D)
    }
}

/// D-free polynomial metadata for the recursive suffix witness (H2 boundary).
///
/// The recursive suffix witness is genuinely D-erased. It owns packed signed
/// digits and decodes D-sized rings only inside D-typed kernels. The D-free
/// `RootPolyMeta` is what the PCS-facing `ProverOpeningData::to_opening_shape`
/// requires, so it must expose `num_vars` without a const `D`.
///
/// `num_vars` is the witness's logical variable count `log2(coeff_count)`, where
/// `coeff_count` is the digit buffer length rounded up to the next power of two.
/// The suffix opening point is sized by the schedule's `recursive_opening_num_vars`,
/// and `to_opening_shape` validates the point length against this value. On uniform-D
/// presets this matches the former typed `RootPolyShape::<F, D>::num_vars` =
/// `log2(n_ring · D)` when the padded ring layout is a power of two. Per the cutover
/// mandate, `num_vars` here is derived from the witness's own logical length, never
/// from a const `D`.
///
impl<F> RootPolyMeta<F> for RecursiveWitnessFlat
where
    F: Field,
{
    fn num_vars(&self) -> usize {
        let coeff_count = self.live_coeff_len.next_power_of_two().max(1);
        coeff_count.trailing_zeros() as usize
    }

    #[cfg(feature = "response-model-diagnostics")]
    fn exact_integer_coeff_l2_sq(&self) -> Option<u128> {
        self.coeffs.dispatch(PrefixL2Sq(self.live_coeff_len))
    }
}

/// Exact squared L2 norm of the first `.0` coefficients.
#[cfg(feature = "response-model-diagnostics")]
struct PrefixL2Sq(usize);

#[cfg(feature = "response-model-diagnostics")]
impl CoeffKernel for PrefixL2Sq {
    type Output = Option<u128>;

    fn run<S: CoeffSlab>(self, slab: S) -> Option<u128> {
        (0..self.0).try_fold(0u128, |sum, index| {
            let coeff: i32 = slab.get(index)?.into();
            let magnitude = u128::from(coeff.unsigned_abs());
            magnitude
                .checked_mul(magnitude)
                .and_then(|square| sum.checked_add(square))
        })
    }
}

impl<F, const D: usize> RootOpeningSource<F, D> for RecursiveWitnessFlat
where
    F: Field,
{
    type OpeningView<'v>
        = SuffixWitnessView<'v, F, D>
    where
        Self: 'v;

    type OpeningBatchView<'v>
        = SuffixWitnessBatchView<'v, F, D>
    where
        Self: 'v;

    fn opening_view(&self) -> Result<Self::OpeningView<'_>, AkitaError> {
        self.view::<F, D>()
    }

    fn opening_batch<'v>(polys: &'v [&'v Self]) -> Result<Self::OpeningBatchView<'v>, AkitaError> {
        Ok(SuffixWitnessBatchView {
            polys: polys.to_vec(),
            _marker: PhantomData,
        })
    }
}

impl<F, const D: usize> RootPolyShape<F, D> for OpaqueRecursiveWitness
where
    F: Field,
{
    fn num_ring_elems(&self) -> usize {
        <RecursiveWitnessFlat as RootPolyShape<F, D>>::num_ring_elems(
            self.committed.as_ref().unwrap_or(&self.logical),
        )
    }

    fn num_live_ring_elems(&self) -> usize {
        <RecursiveWitnessFlat as RootPolyShape<F, D>>::num_live_ring_elems(
            self.committed.as_ref().unwrap_or(&self.logical),
        )
    }
}

impl<F> RootPolyMeta<F> for OpaqueRecursiveWitness
where
    F: Field,
{
    fn num_vars(&self) -> usize {
        <RecursiveWitnessFlat as RootPolyMeta<F>>::num_vars(
            self.committed.as_ref().unwrap_or(&self.logical),
        )
    }
}

impl<F, E, const D: usize> OpeningFoldKernel<SuffixWitnessView<'_, F, D>, F, D> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    fn evaluate_and_fold(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: SuffixWitnessView<'_, F, D>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> Result<OpeningFoldOutput<F, D>, AkitaError> {
        let num_positions_per_block = plan.num_positions_per_block();
        if num_positions_per_block == 0 {
            return Err(AkitaError::InvalidInput(
                "num_positions_per_block must be positive".to_string(),
            ));
        }
        let num_live_blocks = source.num_live_blocks(num_positions_per_block)?;
        plan.validate::<D>(num_live_blocks)?;
        let (eval, folded) = match plan {
            OpeningFoldPlan::Base {
                live_block_weights,
                position_weights,
                num_positions_per_block,
            } => source.evaluate_and_fold(
                live_block_weights,
                position_weights,
                num_positions_per_block,
            )?,
            OpeningFoldPlan::Subfield {
                multipliers,
                num_positions_per_block,
            } => source.evaluate_and_fold_subfield(multipliers, num_positions_per_block)?,
        };
        Ok(OpeningFoldOutput { eval, folded })
    }

    fn decompose_fold(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: SuffixWitnessView<'_, F, D>,
        plan: DecomposeFoldPlan<'_>,
    ) -> Result<DecomposeFoldWitness, AkitaError> {
        source
            .decompose_fold(
                plan.challenges,
                plan.num_positions_per_block,
                plan.num_digits,
                plan.log_basis,
            )?
            .into_narrow()
    }
}

impl<F, E, const D: usize> OpeningBatchKernel<SuffixWitnessBatchView<'_, F, D>, F, D>
    for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    fn evaluate_and_fold_batch(
        &self,
        prepared: Option<&Self::PreparedSetup>,
        source: SuffixWitnessBatchView<'_, F, D>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> Result<Vec<OpeningFoldOutput<F, D>>, AkitaError> {
        source
            .polys
            .iter()
            .map(|poly| {
                self.evaluate_and_fold(
                    prepared,
                    <RecursiveWitnessFlat as RootOpeningSource<F, D>>::opening_view(*poly)?,
                    plan,
                )
            })
            .collect()
    }

    fn decompose_fold_batch(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: SuffixWitnessBatchView<'_, F, D>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> Result<CpuFoldResponses, AkitaError> {
        let (num_positions_per_block, num_digits, log_basis) = plan.scalar_params();
        let challenges_per_poly = plan.validate_uniform_batch(source.polys.iter().map(|poly| {
            RootPolyShape::<F, D>::num_live_ring_elems(*poly).div_ceil(num_positions_per_block)
        }))?;
        match plan {
            DecomposeFoldBatchPlan::Sparse { challenges, .. } => {
                Ok(CpuFoldResponses::from_global(FoldResponse::sum::<D>(
                    source
                        .polys
                        .iter()
                        .zip(challenges.chunks_exact(challenges_per_poly))
                        .map(|(poly, poly_challenges)| {
                            <RecursiveWitnessFlat as RootOpeningSource<F, D>>::opening_view(poly)?
                                .decompose_fold(
                                    poly_challenges,
                                    num_positions_per_block,
                                    num_digits,
                                    log_basis,
                                )
                        }),
                )?))
            }
            DecomposeFoldBatchPlan::SparseChunked {
                challenges,
                chunk_ranges,
                ..
            } => {
                let mut by_chunk = (0..chunk_ranges.len())
                    .map(|_| Vec::with_capacity(source.polys.len()))
                    .collect::<Vec<_>>();
                for (poly, poly_challenges) in source
                    .polys
                    .iter()
                    .zip(challenges.as_slice().chunks_exact(challenges_per_poly))
                {
                    let view =
                        <RecursiveWitnessFlat as RootOpeningSource<F, D>>::opening_view(poly)?;
                    let chunks = view.decompose_fold_chunked(
                        poly_challenges,
                        chunk_ranges,
                        num_positions_per_block,
                        num_digits,
                    )?;
                    for (chunk, witness) in by_chunk.iter_mut().zip(chunks) {
                        chunk.push(Ok(witness));
                    }
                }
                CpuFoldResponses::from_chunks::<D>(
                    by_chunk
                        .into_iter()
                        .map(FoldResponse::sum::<D>)
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
        }
    }
}

#[cfg(test)]
mod shape_tests {
    use super::*;
    use jolt_field::Prime128Offset6A23801F;

    #[test]
    fn view_constructor_rejects_rounded_ring_extent_overflow() {
        let coeffs = WitnessCoeffs::default();
        let error = SuffixWitnessView::<Prime128Offset6A23801F, 1>::from_recursive_witness(
            &coeffs,
            usize::MAX,
            0,
        )
        .err()
        .unwrap();
        assert!(matches!(error, AkitaError::Internal(message)
            if message == "recursive witness ring extent overflows usize"));
    }

    #[test]
    fn view_constructor_rejects_ring_times_dimension_overflow() {
        let coeffs = WitnessCoeffs::default();
        let error = SuffixWitnessView::<Prime128Offset6A23801F, 2>::from_recursive_witness(
            &coeffs,
            usize::MAX - 1,
            0,
        )
        .err()
        .unwrap();
        assert!(matches!(error, AkitaError::Internal(message)
            if message == "recursive witness ring elems times D overflow"));
    }
}
