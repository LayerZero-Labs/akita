use super::*;

pub enum AnchorMatrixImpl<F: Field + CanonicalEncoding, const N: usize = 6> {
    D128(AnchorMatrixFixed<F, 128, N>),
    D256(AnchorMatrixFixed<F, 256, N>),
    D512(AnchorMatrixFixed<F, 512, N>),
}

pub struct AnchorMatrixFixed<F: Field + CanonicalEncoding, const D: usize, const N: usize = 6> {
    expanded: Arc<AkitaExpandedSetup<F>>,
    primes: [akita_algebra::ntt::NttPrime<i32>; N],
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    a_ntt: std::sync::OnceLock<PreparedMatrix<D, N>>,
    b_ntt: std::sync::OnceLock<PreparedMatrix<D, N>>,
}

impl<F: Field + CanonicalEncoding, const D: usize, const N: usize> AnchorMatrixFixed<F, D, N> {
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
            a_ntt: std::sync::OnceLock::new(),
            b_ntt: std::sync::OnceLock::new(),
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

    pub fn prepared(&self, outer: bool) -> &PreparedMatrix<D, N> {
        let (rows, cols) = self.shape(outer);
        let cache = if outer { &self.b_ntt } else { &self.a_ntt };
        cache.get_or_init(|| {
            PreparedMatrix::new(
                self.rings(rows, cols).expect("validated anchor view"),
                self.primes,
            )
        })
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
            let ntt = self.prepared(outer);
            eval_ring_mat_transpose_ntt(&ntt.rings, rows, cols, &ntt.params, weights)
        }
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
