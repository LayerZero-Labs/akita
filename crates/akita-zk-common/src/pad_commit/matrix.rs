use super::*;

/// Dimension-dispatched storage for `A_p` (`rank_p × total_cols`) and
/// `A_{p,extra}` (`1 × salt_ring_cols`) in both ring and prepared CRT+NTT form.
pub enum PadMatrixImpl<F: Field + CanonicalEncoding> {
    D128(PadMatrixFixed<F, 128>),
    D256(PadMatrixFixed<F, 256>),
    D512(PadMatrixFixed<F, 512>),
}

type PadRingRows<'a, F, const D: usize> = (&'a [CyclotomicRing<F, D>], &'a [CyclotomicRing<F, D>]);

pub struct PadMatrixFixed<F: Field + CanonicalEncoding, const D: usize> {
    pub rank_p: usize,
    pub total_cols: usize,
    pub salt_cols: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    a_p_ntt: std::sync::OnceLock<PreparedMatrix<D>>,
    a_extra_ntt: std::sync::OnceLock<PreparedMatrix<D>>,
}

impl<F: Field + CanonicalEncoding, const D: usize> PadMatrixFixed<F, D> {
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        rank_p: usize,
        total_cols: usize,
        salt_cols: usize,
    ) -> Result<Self, AkitaError> {
        // A_p uses the first rank_p rows. The extra salt map L uses the next
        // row, with no second copy of the A_p map on another variable in a row.
        let rows = rank_p
            .checked_add(1)
            .ok_or_else(|| AkitaError::InvalidSetup("pad rank overflow".into()))?;
        expanded.shared_matrix().ring_view::<D>(rows, total_cols)?;
        if salt_cols > total_cols {
            return Err(AkitaError::InvalidSetup(
                "pad salt exceeds matrix width".into(),
            ));
        }
        Ok(Self {
            rank_p,
            total_cols,
            salt_cols,
            expanded,
            a_p_ntt: std::sync::OnceLock::new(),
            a_extra_ntt: std::sync::OnceLock::new(),
        })
    }

    fn rings(&self) -> Result<PadRingRows<'_, F, D>, AkitaError> {
        let view = self
            .expanded
            .shared_matrix()
            .ring_view::<D>(self.rank_p + 1, self.total_cols)?;
        let (main, extra) = view.as_slice().split_at(self.rank_p * self.total_cols);
        Ok((main, &extra[..self.salt_cols]))
    }

    pub fn a_p_ntt(&self) -> &PreparedMatrix<D> {
        self.a_p_ntt
            .get_or_init(|| PreparedMatrix::new(self.rings().expect("validated pad view").0))
    }

    pub fn a_extra_ntt(&self) -> &PreparedMatrix<D> {
        self.a_extra_ntt
            .get_or_init(|| PreparedMatrix::new(self.rings().expect("validated pad view").1))
    }

    pub fn eval_a_p_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let expected = self.rank_p * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        eval_ring_mat_transpose_ntt(
            &self.a_p_ntt().rings,
            self.rank_p,
            self.total_cols,
            &self.a_p_ntt().params,
            row_weights,
        )
    }

    pub fn eval_a_p_transpose_mle_le(
        &self,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        let expected = self.rank_p * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        let log_d = D.trailing_zeros() as usize;
        if offset.is_multiple_of(D) && r.len() >= log_d {
            eval_ring_mat_transpose_mle_le(
                self.rings()?.0,
                self.rank_p,
                self.total_cols,
                row_weights,
                offset,
                r,
            )
        } else {
            let dense = eval_ring_mat_transpose(self.rings()?.0, self.total_cols, row_weights);
            Ok(crate::completion::eval_segment_mle_le(offset, &dense, r))
        }
    }

    pub fn eval_l_transpose(
        &self,
        r64_weights: &[F; CHALLENGE_RING_DIM],
    ) -> Result<Vec<F>, AkitaError> {
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [F::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        eval_ring_mat_transpose_ntt(
            &self.a_extra_ntt().rings,
            1,
            self.salt_cols,
            &self.a_extra_ntt().params,
            &embedded,
        )
    }

    pub fn eval_l_transpose_mle_le(
        &self,
        r64_weights: &[F; CHALLENGE_RING_DIM],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [F::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        let log_d = D.trailing_zeros() as usize;
        if offset.is_multiple_of(D) && r.len() >= log_d {
            eval_ring_mat_transpose_mle_le(self.rings()?.1, 1, self.salt_cols, &embedded, offset, r)
        } else {
            let dense = eval_ring_mat_transpose(self.rings()?.1, self.salt_cols, &embedded);
            Ok(crate::completion::eval_segment_mle_le(offset, &dense, r))
        }
    }
}

pub struct PreparedMatrix<const D: usize> {
    pub rings: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    pub params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
}

impl<const D: usize> PreparedMatrix<D> {
    pub fn new<F: Field + CanonicalEncoding>(rings: &[CyclotomicRing<F, D>]) -> Self {
        let params = CrtNttParamSet::new(q128_primes());
        let prepare = |ring: &CyclotomicRing<F, D>| CyclotomicCrtNtt::from_ring(ring, &params);
        // This runs under OnceLock::get_or_init. Yielding to Rayon could
        // steal a task that needs the same cache and wait on this initializer.
        let rings = rings.iter().map(prepare).collect();
        Self { rings, params }
    }
}
