use super::*;

pub(super) enum AnchorMatrixImpl<F: Field + CanonicalEncoding> {
    D128(AnchorMatrixFixed<F, 128>),
    D256(AnchorMatrixFixed<F, 256>),
    D512(AnchorMatrixFixed<F, 512>),
}

pub(super) struct AnchorMatrixFixed<F: Field + CanonicalEncoding, const D: usize> {
    expanded: Arc<AkitaExpandedSetup<F>>,
    a_shape: (usize, usize),
    b_shape: (usize, usize),
    #[cfg(feature = "prover")]
    a_ntt: std::sync::OnceLock<PreparedMatrix<D>>,
    #[cfg(feature = "prover")]
    b_ntt: std::sync::OnceLock<PreparedMatrix<D>>,
}

impl<F: Field + CanonicalEncoding, const D: usize> AnchorMatrixFixed<F, D> {
    pub(super) fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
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
            a_shape,
            b_shape,
            #[cfg(feature = "prover")]
            a_ntt: std::sync::OnceLock::new(),
            #[cfg(feature = "prover")]
            b_ntt: std::sync::OnceLock::new(),
        })
    }

    fn shape(&self, outer: bool) -> (usize, usize) {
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

    #[cfg(feature = "prover")]
    fn prepared(&self, outer: bool) -> &PreparedMatrix<D> {
        let (rows, cols) = self.shape(outer);
        let cache = if outer { &self.b_ntt } else { &self.a_ntt };
        cache.get_or_init(|| {
            PreparedMatrix::new(self.rings(rows, cols).expect("validated anchor view"))
        })
    }

    #[cfg(feature = "prover")]
    pub(super) fn prepare_prover(&self) {
        self.prepared(false);
        self.prepared(true);
    }

    #[cfg(feature = "prover")]
    pub(super) fn apply(&self, outer: bool, coords: &[i32]) -> Result<Vec<F>, AkitaError> {
        let (rows, cols) = self.shape(outer);
        let ntt = self.prepared(outer);
        crate::pad_commit::apply_ring_matrix(&ntt.rings, rows, cols, &ntt.params, coords)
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
        #[cfg(feature = "prover")]
        {
            let ntt = self.prepared(outer);
            Ok(eval_ring_mat_transpose_ntt(
                &ntt.rings,
                rows,
                cols,
                &ntt.params,
                weights,
            ))
        }
        #[cfg(not(feature = "prover"))]
        Ok(eval_ring_mat_transpose(
            self.rings(rows, cols)?,
            cols,
            weights,
        ))
    }

    pub(super) fn transpose_mle(
        &self,
        outer: bool,
        weights: &[F],
        offset: usize,
        point: &[F],
    ) -> Result<F, AkitaError> {
        let (rows, cols) = self.shape(outer);
        eval_ring_mat_transpose_mle_le(self.rings(rows, cols)?, rows, cols, weights, offset, point)
    }
}
