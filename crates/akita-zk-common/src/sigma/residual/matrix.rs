use super::*;
use crate::pad_commit::matrix::PreparedPrefix;

pub enum ResidualMatrixImpl<F: Field + CanonicalEncoding, const N: usize = 6> {
    D128(ResidualMatrixFixed<F, 128, N>),
    D256(ResidualMatrixFixed<F, 256, N>),
    D512(ResidualMatrixFixed<F, 512, N>),
}

pub struct ResidualMatrixFixed<F: Field + CanonicalEncoding, const D: usize, const N: usize = 6> {
    expanded: Arc<AkitaExpandedSetup<F>>,
    primes: [akita_algebra::ntt::NttPrime<i32>; N],
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    pub(crate) prefix: PreparedPrefix<D, N>,
}

impl<F: Field + CanonicalEncoding, const D: usize, const N: usize> ResidualMatrixFixed<F, D, N> {
    pub(super) fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        primes: [akita_algebra::ntt::NttPrime<i32>; N],
        a_shape: (usize, usize),
        b_shape: (usize, usize),
    ) -> Result<Self, AkitaError> {
        expanded
            .shared_matrix()
            .ring_view::<D>(a_shape.0, a_shape.1)?;
        expanded
            .shared_matrix()
            .ring_view::<D>(b_shape.0, b_shape.1)?;
        Ok(Self {
            expanded,
            primes,
            a_shape,
            b_shape,
            prefix: PreparedPrefix::new((a_shape.0 * a_shape.1).max(b_shape.0 * b_shape.1)),
        })
    }

    pub fn shape(&self, outer: bool) -> (usize, usize) {
        if outer {
            self.b_shape
        } else {
            self.a_shape
        }
    }

    fn rings(&self, rows: usize, cols: usize) -> Result<&[CyclotomicRing<F, D>], AkitaError> {
        Ok(self
            .expanded
            .shared_matrix()
            .ring_view::<D>(rows, cols)?
            .as_slice())
    }

    pub fn prepared(&self) -> Result<&PreparedMatrix<D, N>, AkitaError> {
        self.prefix.get(&self.expanded, self.primes)
    }

    pub(super) fn transpose(&self, outer: bool, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let (rows, cols) = self.shape(outer);
        let expected = rows * D;
        if weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: weights.len(),
            });
        }
        {
            let ntt = self.prepared()?;
            eval_ring_mat_transpose_ntt(&ntt.rings[..rows * cols], rows, cols, &ntt.params, weights)
        }
    }

    pub(super) fn transpose_inner_row_bases(&self, weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let (rows, cols) = self.a_shape;
        let width = rows * cols;
        let ntt = self.prepared()?;
        // Treat each entry as its own output column so the same input ring is
        // transformed once for every basis row.
        eval_ring_mat_transpose_ntt(&ntt.rings[..width], 1, width, &ntt.params, weights)
    }

    pub(super) fn transpose_mle<E: crate::pad_commit::MatrixWeight<F>>(
        &self,
        outer: bool,
        weights: &[E],
        offset: usize,
        point: &[E],
    ) -> Result<E, AkitaError> {
        let (rows, cols) = self.shape(outer);
        eval_ring_mat_transpose_mle_le(self.rings(rows, cols)?, rows, cols, weights, offset, point)
    }
}
