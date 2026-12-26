//! Tensor extension-opening inputs for compact recursive witnesses.

use super::SuffixWitnessView;
use crate::arithmetic::extension_opening_reduction::{
    tensor_column_partials_split_fold, TensorColumnSource,
};
use crate::sources::witness_coeffs::{CoeffKernel, CoeffSlab};
use akita_algebra::SplitEqEvals;
use akita_error::{checked, AkitaError};
use akita_types::tensor_opening_split;
#[cfg(feature = "parallel")]
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced};
use std::marker::PhantomData;

impl<F, const D: usize> SuffixWitnessView<'_, F, D>
where
    F: Field + CanonicalEncoding,
{
    pub(crate) fn tensor_packed_extension_evals<E>(&self) -> Result<Vec<E>, AkitaError>
    where
        E: ExtField<F>,
    {
        let (split_bits, width) = tensor_opening_split::<F, E>()?;
        let num_vars = self.num_vars();
        if split_bits > num_vars {
            return Err(AkitaError::InvalidInput(
                "extension-opening tensor split exceeds recursive witness arity".to_string(),
            ));
        }
        let table_len = checked::pow2(num_vars - split_bits).ok_or_else(|| {
            AkitaError::InvalidInput("recursive tensor table length overflow".to_string())
        })?;
        Ok(self.coeffs.dispatch(TensorPackedEvals {
            table_len,
            width,
            _marker: PhantomData::<(F, E)>,
        }))
    }

    pub(crate) fn tensor_extension_column_partials<E>(
        &self,
        logical_point: &[E],
    ) -> Result<Vec<E>, AkitaError>
    where
        E: MulBaseUnreduced<F>,
    {
        let (split_bits, width) = tensor_opening_split::<F, E>()?;
        let num_vars = self.num_vars();
        if logical_point.len() != num_vars {
            return Err(AkitaError::InvalidPointDimension {
                expected: num_vars,
                actual: logical_point.len(),
            });
        }
        if split_bits > num_vars {
            return Err(AkitaError::InvalidInput(
                "extension-opening tensor split exceeds recursive witness arity".to_string(),
            ));
        }
        let split = SplitEqEvals::new(&logical_point[split_bits..])?;
        Ok(self.coeffs.dispatch(TensorColumnPartials::<F, E> {
            split: &split,
            width,
            _marker: PhantomData,
        }))
    }
}

/// The base coefficients `width * tail..width * (tail + 1)` of every tail,
/// packed into one extension element each.
struct TensorPackedEvals<F, E> {
    table_len: usize,
    width: usize,
    _marker: PhantomData<(F, E)>,
}

impl<F: Field, E: ExtField<F>> CoeffKernel for TensorPackedEvals<F, E> {
    type Output = Vec<E>;

    fn run<S: CoeffSlab>(self, slab: S) -> Vec<E> {
        let width = self.width;
        let pack = |tail: usize| {
            E::from_base_fn(|column| {
                tail.checked_mul(width)
                    .and_then(|start| start.checked_add(column))
                    .and_then(|index| slab.get(index))
                    .map_or_else(F::zero, |cell| F::from_i16(cell.into()))
            })
        };
        #[cfg(feature = "parallel")]
        {
            const PARALLEL_PACK_THRESHOLD: usize = 1 << 14;
            if self.table_len >= PARALLEL_PACK_THRESHOLD {
                return (0..self.table_len).into_par_iter().map(pack).collect();
            }
        }
        (0..self.table_len).map(pack).collect()
    }
}

/// The tensor column partials of the coefficients at an equality split.
struct TensorColumnPartials<'s, F, E: Field> {
    split: &'s SplitEqEvals<E>,
    width: usize,
    _marker: PhantomData<F>,
}

impl<F: Field, E: MulBaseUnreduced<F>> CoeffKernel for TensorColumnPartials<'_, F, E> {
    type Output = Vec<E>;

    fn run<S: CoeffSlab>(self, slab: S) -> Vec<E> {
        tensor_column_partials_split_fold::<F, E, _>(
            self.split,
            self.width,
            &SuffixTensorColumns {
                slab,
                _marker: PhantomData,
            },
        )
    }
}

/// A slab's coefficients as tensor rows, zero past its length.
struct SuffixTensorColumns<S, F> {
    slab: S,
    _marker: PhantomData<F>,
}

struct SuffixTensorRow<S, F> {
    slab: S,
    start: usize,
    width: usize,
    offset: usize,
    _marker: PhantomData<F>,
}

impl<S: CoeffSlab, F: Field> Iterator for SuffixTensorRow<S, F> {
    type Item = F;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset == self.width {
            return None;
        }
        let index = self.start.checked_add(self.offset);
        self.offset += 1;
        Some(
            index
                .and_then(|index| self.slab.get(index))
                .map_or_else(F::zero, |cell| F::from_i16(cell.into())),
        )
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.width - self.offset;
        (remaining, Some(remaining))
    }
}

impl<S: CoeffSlab, F: Field> ExactSizeIterator for SuffixTensorRow<S, F> {}

impl<S: CoeffSlab, F: Field> TensorColumnSource<F> for SuffixTensorColumns<S, F> {
    type Row<'a>
        = SuffixTensorRow<S, F>
    where
        Self: 'a;

    #[inline]
    fn row(&self, tail: usize, width: usize) -> Self::Row<'_> {
        SuffixTensorRow {
            slab: self.slab,
            start: tail.saturating_mul(width),
            width,
            offset: 0,
            _marker: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque::RecursiveWitnessFlat;
    use jolt_field::{Prime128Offset6A23801F as F, Ring, Zero};

    #[test]
    fn suffix_tensor_inputs_match_padded_base_table_reference() {
        const D: usize = 16;
        type E = jolt_field::FpExt4<F>;

        let digits = (0..3 * D)
            .map(|index| (index % 7) as i8 - 3)
            .collect::<Vec<_>>();
        let witness = RecursiveWitnessFlat::from_i8_digits(digits.clone());
        let view = witness.view::<F, D>().expect("suffix view");
        let mut base_evals = digits.into_iter().map(F::from_i8).collect::<Vec<_>>();
        base_evals.resize(4 * D, F::zero());

        let packed = view
            .tensor_packed_extension_evals::<E>()
            .expect("direct packed suffix");
        let expected_packed =
            crate::arithmetic::extension_opening_reduction::tensor_packed_witness_evals::<F, E>(
                6,
                &base_evals,
            )
            .expect("reference packed suffix");
        assert_eq!(packed, expected_packed);

        let point = (0..6)
            .map(|index| {
                E::from_base_fn(|coordinate| F::from_u64((5 * index + coordinate + 2) as u64))
            })
            .collect::<Vec<_>>();
        let partials = view
            .tensor_extension_column_partials::<E>(&point)
            .expect("direct suffix partials");
        let expected_partials =
            crate::arithmetic::extension_opening_reduction::tensor_column_partials_from_base_evals::<F, E>(6, &base_evals, &point)
                .expect("reference suffix partials");
        assert_eq!(partials, expected_partials);
    }
}
