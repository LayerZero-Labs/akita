//! Shared field and base-profile NTT backings for one logical public matrix.

use core::ops::Range;
use std::sync::Arc;

use akita_algebra::{CanonicalEncoding, CyclotomicCrtNtt, CyclotomicRing, Field};
use akita_error::{checked, AkitaError};
use akita_params::{FlatMatrix, MatrixWindow, RingMatrixView};
use jolt_field::WithAccumulator;

use super::{prepare_ntt_cache, NttCacheMode, PreparedNttBaseView, PreparedNttCache};

/// Borrow only the selected entries after checking the entire backing extent.
fn window_rows<'a, const K: usize, const D: usize>(
    view: PreparedNttBaseView<'a, i32, K, D>,
    window: &MatrixWindow,
) -> Result<Vec<&'a [CyclotomicCrtNtt<i32, K, D>]>, AkitaError> {
    let requirement = window.prefix_requirement()?;
    if window.ring_d != D {
        return Err(AkitaError::InvalidSetup(
            "matrix window ring dimension mismatch".into(),
        ));
    }
    let prefix = view
        .negacyclic()
        .and_then(|rows| rows.get(..requirement.num_ring_elements))
        .ok_or_else(|| {
            AkitaError::InvalidSetup("matrix window exceeds negacyclic prefix".into())
        })?;
    window
        .rows
        .clone()
        .map(|row| {
            let start = checked::mul_add(row, window.stride, window.columns.start)
                .ok_or_else(|| AkitaError::InvalidSetup("matrix window offset overflow".into()))?;
            let range = checked::range(start, window.columns.len())
                .ok_or_else(|| AkitaError::InvalidSetup("matrix window extent overflow".into()))?;
            prefix
                .get(range)
                .ok_or_else(|| AkitaError::InvalidSetup("matrix window row is unavailable".into()))
        })
        .collect()
}

/// One logical public matrix over shared field and base-profile NTT prefixes.
///
/// The NTT rows are prepared directly from the immutable field prefix in
/// `F`. Every rectangle over these backings uses the same exact field modulus.
pub struct PreparedWindow<F: Field, const D: usize> {
    field: Arc<FlatMatrix<F>>,
    rows: Arc<PreparedNttCache<D>>,
    window: MatrixWindow,
}

impl<F: Field + CanonicalEncoding, const D: usize> PreparedWindow<F, D> {
    /// Prepare all complete rings in the field prefix and select a rectangle.
    ///
    /// Use `Negacyclic` or `BothTransforms` for the base-profile rows.
    /// Use [`Self::with_window`] to share the preparation with other rectangles.
    pub fn new(
        field: Arc<FlatMatrix<F>>,
        mode: NttCacheMode,
        window: MatrixWindow,
    ) -> Result<Arc<Self>, AkitaError> {
        validate_window::<D>(&field, &window)?;
        if !matches!(
            mode,
            NttCacheMode::Negacyclic | NttCacheMode::BothTransforms
        ) {
            return Err(AkitaError::InvalidSetup(
                "public windows require base-profile negacyclic rows".into(),
            ));
        }
        // Transforms follow the flat prefix. Each window supplies its own stride.
        let prefix = field.ring_view::<D>(field.num_field_elements() / D, 1)?;
        let rows = Arc::new(prepare_ntt_cache(prefix, mode)?);
        Ok(Arc::new(Self {
            field,
            rows,
            window,
        }))
    }

    /// Select a rectangle over the same field and NTT allocations.
    pub fn with_window(&self, window: MatrixWindow) -> Result<Arc<Self>, AkitaError> {
        validate_window::<D>(&self.field, &window)?;
        Ok(Arc::new(Self {
            field: Arc::clone(&self.field),
            rows: Arc::clone(&self.rows),
            window,
        }))
    }

    /// Rectangle selected from the shared prefix.
    pub fn window(&self) -> &MatrixWindow {
        &self.window
    }

    /// Shared NTT form, also available to prover kernels.
    pub fn rows(&self) -> &PreparedNttCache<D> {
        &self.rows
    }

    /// Borrow rows through `window.rows.end` at full stride in field form.
    pub fn field_view(&self) -> Result<RingMatrixView<'_, F, D>, AkitaError> {
        self.field
            .ring_view(self.window.rows.end, self.window.stride)
    }

    /// Public ring-weighted transposed product of the selected rectangle.
    ///
    /// The weights must use the field that supplied the prepared prefix.
    ///
    /// ```compile_fail
    /// use akita_algebra::CyclotomicRing;
    /// use akita_types::PreparedWindow;
    /// use jolt_field::{Prime128Offset275, Prime128Offset6A23801F};
    ///
    /// fn wrong_modulus(
    ///     matrix: &PreparedWindow<Prime128Offset6A23801F, 64>,
    ///     weights: &[CyclotomicRing<Prime128Offset275, 64>],
    /// ) {
    ///     matrix.transposed(weights).unwrap();
    /// }
    /// ```
    pub fn transposed(
        &self,
        weights: &[CyclotomicRing<F, D>],
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        macro_rules! dispatch {
            ($view:expr) => {
                if let Some(view) = $view {
                    let rows = window_rows(view, &self.window)?;
                    if weights.len() != rows.len() {
                        return Err(AkitaError::InvalidSize {
                            expected: rows.len(),
                            actual: weights.len(),
                        });
                    }
                    if rows.is_empty() {
                        return Ok(vec![CyclotomicRing::zero(); self.window.columns.len()]);
                    }
                    return CyclotomicCrtNtt::mat_vec_transposed(&rows, weights, view.params());
                }
            };
        }
        dispatch!(self.rows.q32_base());
        dispatch!(self.rows.q64_base());
        dispatch!(self.rows.q128_base());
        Err(AkitaError::InvalidSetup(
            "public windows require base-profile negacyclic rows".into(),
        ))
    }

    /// Public field-scaled sum of selected columns, one ring per selected row.
    pub fn combine_columns(&self, scales: &[F]) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError>
    where
        F: WithAccumulator,
    {
        self.field_view()?.combine_columns(&self.window, scales)
    }

    /// Combine a range relative to the selected columns, rather than the stride.
    pub fn combine_column_range(
        &self,
        columns: Range<usize>,
        scales: &[F],
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError>
    where
        F: WithAccumulator,
    {
        if columns.start > columns.end || columns.end > self.window.columns.len() {
            return Err(AkitaError::InvalidInput(
                "column range exceeds matrix window".into(),
            ));
        }
        let mut window = self.window.clone();
        window.columns =
            (self.window.columns.start + columns.start)..(self.window.columns.start + columns.end);
        self.field_view()?.combine_columns(&window, scales)
    }

    /// Same logical matrix: both shared allocations and the window match.
    pub fn same_matrix(a: &Arc<Self>, b: &Arc<Self>) -> bool {
        Arc::ptr_eq(&a.field, &b.field) && Arc::ptr_eq(&a.rows, &b.rows) && a.window == b.window
    }
}

fn validate_window<const D: usize>(
    field: &FlatMatrix<impl Field>,
    window: &MatrixWindow,
) -> Result<(), AkitaError> {
    let requirement = window.prefix_requirement()?;
    if window.ring_d != D || field.num_field_elements() < requirement.num_field_elements()? {
        return Err(AkitaError::InvalidSetup(
            "matrix window exceeds field prefix or has wrong dimension".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
