use super::*;

/// Dimension-dispatched storage for `A_p` (`rank_p × total_cols`) and
/// `A_{p,extra}` (`extra_rows × blinding_cols`) in both ring and prepared CRT+NTT form.
pub enum PadMatrixImpl<F: Field + CanonicalEncoding, const N: usize = Q128_NUM_PRIMES> {
    D128(PadMatrixFixed<F, 128, N>),
    D256(PadMatrixFixed<F, 256, N>),
    D512(PadMatrixFixed<F, 512, N>),
}

type PadRingRows<'a, F, const D: usize> = (&'a [CyclotomicRing<F, D>], &'a [CyclotomicRing<F, D>]);

pub struct PadMatrixFixed<
    F: Field + CanonicalEncoding,
    const D: usize,
    const N: usize = Q128_NUM_PRIMES,
> {
    pub rank_p: usize,
    pub total_cols: usize,
    pub blinding_cols: usize,
    pub extra_rows: usize,
    primes: [akita_algebra::ntt::NttPrime<i32>; N],
    expanded: Arc<AkitaExpandedSetup<F>>,
    pub(crate) prefix: PreparedPrefix<D, N>,
    a_extra_ntt: std::sync::OnceLock<PreparedMatrix<D, N>>,
}

impl<F: Field + CanonicalEncoding, const D: usize, const N: usize> PadMatrixFixed<F, D, N> {
    pub fn from_expanded(
        expanded: Arc<AkitaExpandedSetup<F>>,
        rank_p: usize,
        total_cols: usize,
        blinding_cols: usize,
        extra_rows: usize,
        primes: [akita_algebra::ntt::NttPrime<i32>; N],
    ) -> Result<Self, AkitaError> {
        // A_p uses the first rank_p rows. The blinding map L follows it
        // with one row per base coordinate of the claim field.
        let rows = rank_p
            .checked_add(extra_rows)
            .ok_or_else(|| AkitaError::InvalidSetup("pad rank overflow".into()))?;
        expanded.shared_matrix().ring_view::<D>(rows, total_cols)?;
        if blinding_cols > total_cols {
            return Err(AkitaError::InvalidSetup(
                "pad blinding exceeds matrix width".into(),
            ));
        }
        Ok(Self {
            rank_p,
            total_cols,
            blinding_cols,
            extra_rows,
            primes,
            expanded,
            prefix: PreparedPrefix::new(rank_p * total_cols),
            a_extra_ntt: std::sync::OnceLock::new(),
        })
    }

    fn rings(&self) -> Result<PadRingRows<'_, F, D>, AkitaError> {
        let view = self
            .expanded
            .shared_matrix()
            .ring_view::<D>(self.rank_p + self.extra_rows, self.total_cols)?;
        let (main, extra) = view.as_slice().split_at(self.rank_p * self.total_cols);
        Ok((main, &extra[..self.blinding_cols * self.extra_rows]))
    }

    pub fn a_p_ntt(&self) -> Result<&PreparedMatrix<D, N>, AkitaError> {
        self.prefix.get(&self.expanded, self.primes)
    }

    /// Prepare this shared prefix outside the cache initializer.
    pub fn prepare_prefix(&self) -> Result<(), AkitaError> {
        self.prefix.prepare(&self.expanded, self.primes)
    }

    pub fn a_extra_ntt(&self) -> Result<&PreparedMatrix<D, N>, AkitaError> {
        prepare_cached(&self.a_extra_ntt, || Ok(self.rings()?.1), self.primes)
    }

    pub fn eval_a_p_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let expected = self.rank_p * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        let a_p = self.a_p_ntt()?;
        eval_ring_mat_transpose_ntt(
            &a_p.rings[..self.rank_p * self.total_cols],
            self.rank_p,
            self.total_cols,
            &a_p.params,
            row_weights,
        )
    }

    pub fn eval_a_p_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        row_weights: &[W],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        let expected = self.rank_p * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        eval_pad_adjoint(
            self.rings()?.0,
            self.rank_p,
            self.total_cols,
            row_weights,
            offset,
            r,
        )
    }

    pub fn eval_l_transpose(
        &self,
        component: usize,
        r64_weights: &[F; CHALLENGE_RING_DIM],
    ) -> Result<Vec<F>, AkitaError> {
        if component >= self.extra_rows {
            return Err(AkitaError::InvalidInput("invalid pad blinding row".into()));
        }
        let row = component * self.blinding_cols..(component + 1) * self.blinding_cols;
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [F::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        let a_extra = self.a_extra_ntt()?;
        eval_ring_mat_transpose_ntt(
            &a_extra.rings[row],
            1,
            self.blinding_cols,
            &a_extra.params,
            &embedded,
        )
    }

    pub fn eval_l_transpose_mle_le<W: crate::pad_commit::MatrixWeight<F>>(
        &self,
        component: usize,
        r64_weights: &[W; CHALLENGE_RING_DIM],
        offset: usize,
        r: &[W],
    ) -> Result<W, AkitaError> {
        if component >= self.extra_rows {
            return Err(AkitaError::InvalidInput("invalid pad blinding row".into()));
        }
        let row = component * self.blinding_cols..(component + 1) * self.blinding_cols;
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [W::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        eval_pad_adjoint(
            &self.rings()?.1[row],
            1,
            self.blinding_cols,
            &embedded,
            offset,
            r,
        )
    }
}

// A residual with a different ring dimension can place a pad segment between
// ring boundaries. Check its full scalar span before taking the dense path.
fn eval_pad_adjoint<F: Field, W: MatrixWeight<F>, const D: usize>(
    rings: &[CyclotomicRing<F, D>],
    rows: usize,
    cols: usize,
    weights: &[W],
    offset: usize,
    point: &[W],
) -> Result<W, AkitaError> {
    if offset.is_multiple_of(D) {
        return eval_ring_mat_transpose_mle_le(rings, rows, cols, weights, offset, point);
    }
    let invalid = || AkitaError::InvalidInput("pad adjoint exceeds the evaluation domain".into());
    let end = akita_error::checked::mul_add(cols, D, offset).ok_or_else(invalid)?;
    if end > akita_error::checked::pow2(point.len()).ok_or_else(invalid)? {
        return Err(invalid());
    }
    let dense = eval_ring_mat_transpose(rings, cols, weights)?;
    crate::completion::eval_segment_mle_le(offset, &dense, point)
}

pub(crate) struct PreparedPrefix<const D: usize, const N: usize> {
    len: usize,
    cache: Arc<std::sync::OnceLock<PreparedMatrix<D, N>>>,
}

impl<const D: usize, const N: usize> PreparedPrefix<D, N> {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            len,
            cache: Arc::default(),
        }
    }

    pub(crate) fn share(&mut self, other: &mut Self) {
        if self.len < other.len {
            other.share(self);
        } else {
            other.len = self.len;
            other.cache = Arc::clone(&self.cache);
        }
    }

    fn rings<'a, F: Field + CanonicalEncoding>(
        &self,
        setup: &'a AkitaExpandedSetup<F>,
    ) -> Result<&'a [CyclotomicRing<F, D>], AkitaError> {
        Ok(setup
            .shared_matrix()
            .ring_view::<D>(1, self.len)?
            .as_slice())
    }

    pub(crate) fn get<F: Field + CanonicalEncoding>(
        &self,
        setup: &AkitaExpandedSetup<F>,
        primes: [akita_algebra::ntt::NttPrime<i32>; N],
    ) -> Result<&PreparedMatrix<D, N>, AkitaError> {
        prepare_cached(&self.cache, || self.rings(setup), primes)
    }

    pub(crate) fn prepare<F: Field + CanonicalEncoding>(
        &self,
        setup: &AkitaExpandedSetup<F>,
        primes: [akita_algebra::ntt::NttPrime<i32>; N],
    ) -> Result<(), AkitaError> {
        #[cfg(feature = "parallel")]
        if self.cache.get().is_none() {
            use rayon::prelude::*;

            let params = CrtNttParamSet::new(primes);
            let rings = self
                .rings(setup)?
                .par_iter()
                .map(|ring| CyclotomicCrtNtt::from_ring(ring, &params))
                .collect();
            let _ = self.cache.set(PreparedMatrix { rings, params });
        }
        #[cfg(not(feature = "parallel"))]
        self.get(setup, primes)?;
        Ok(())
    }
}

/// Prepare `rings` into `cache` once. The view is checked before the
/// initializer runs, so a setup error is returned instead of a panic.
pub(crate) fn prepare_cached<'a, 'r, F, const D: usize, const N: usize>(
    cache: &'a std::sync::OnceLock<PreparedMatrix<D, N>>,
    rings: impl FnOnce() -> Result<&'r [CyclotomicRing<F, D>], AkitaError>,
    primes: [akita_algebra::ntt::NttPrime<i32>; N],
) -> Result<&'a PreparedMatrix<D, N>, AkitaError>
where
    F: Field + CanonicalEncoding,
{
    if let Some(prepared) = cache.get() {
        return Ok(prepared);
    }
    let rings = rings()?;
    Ok(cache.get_or_init(|| PreparedMatrix::new(rings, primes)))
}

pub struct PreparedMatrix<const D: usize, const N: usize = Q128_NUM_PRIMES> {
    pub rings: Vec<CyclotomicCrtNtt<i32, N, D>>,
    pub params: CrtNttParamSet<i32, N, D>,
}

impl<const D: usize, const N: usize> PreparedMatrix<D, N> {
    pub fn new<F: Field + CanonicalEncoding>(
        rings: &[CyclotomicRing<F, D>],
        primes: [akita_algebra::ntt::NttPrime<i32>; N],
    ) -> Self {
        let params = CrtNttParamSet::new(primes);
        let prepare = |ring: &CyclotomicRing<F, D>| CyclotomicCrtNtt::from_ring(ring, &params);
        // This runs under OnceLock::get_or_init. Yielding to Rayon could
        // steal a task that needs the same cache and wait on this initializer.
        let rings = rings.iter().map(prepare).collect();
        Self { rings, params }
    }
}
