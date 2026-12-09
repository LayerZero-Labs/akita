use super::*;
#[cfg(all(feature = "parallel", feature = "prover"))]
use rayon::prelude::*;

/// Dimension-dispatched storage for `A_p` (`rank_p × total_cols`) and
/// `A_{p,extra}` (`1 × salt_ring_cols`) in both ring and prepared CRT+NTT form.
pub(super) enum PadMatrixImpl<F: Field + CanonicalEncoding> {
    D128(PadMatrixFixed<F, 128>),
    D256(PadMatrixFixed<F, 256>),
    D512(PadMatrixFixed<F, 512>),
}

type PadRingRows<'a, F, const D: usize> = (&'a [CyclotomicRing<F, D>], &'a [CyclotomicRing<F, D>]);

pub(super) struct PadMatrixFixed<F: Field + CanonicalEncoding, const D: usize> {
    rank_p: usize,
    total_cols: usize,
    salt_cols: usize,
    expanded: Arc<AkitaExpandedSetup<F>>,
    #[cfg(feature = "prover")]
    a_p_ntt: std::sync::OnceLock<PreparedMatrix<D>>,
    #[cfg(feature = "prover")]
    a_extra_ntt: std::sync::OnceLock<PreparedMatrix<D>>,
}

impl<F: Field + CanonicalEncoding, const D: usize> PadMatrixFixed<F, D> {
    pub(super) fn from_expanded(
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
            #[cfg(feature = "prover")]
            a_p_ntt: std::sync::OnceLock::new(),
            #[cfg(feature = "prover")]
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

    #[cfg(feature = "prover")]
    fn a_p_ntt(&self) -> &PreparedMatrix<D> {
        self.a_p_ntt
            .get_or_init(|| PreparedMatrix::new(self.rings().expect("validated pad view").0))
    }

    #[cfg(feature = "prover")]
    fn a_extra_ntt(&self) -> &PreparedMatrix<D> {
        self.a_extra_ntt
            .get_or_init(|| PreparedMatrix::new(self.rings().expect("validated pad view").1))
    }

    #[cfg(feature = "prover")]
    pub(super) fn prepare_prover(&self) {
        self.a_p_ntt();
        self.a_extra_ntt();
    }

    #[cfg(feature = "prover")]
    pub(super) fn apply_a_p_i8(&self, witness_digits: &[i8]) -> Result<Vec<F>, AkitaError> {
        apply_ring_matrix(
            &self.a_p_ntt().rings,
            self.rank_p,
            self.total_cols,
            &self.a_p_ntt().params,
            witness_digits,
        )
    }

    #[cfg(feature = "prover")]
    pub(super) fn apply_a_p_i32(&self, witness_coords: &[i32]) -> Result<Vec<F>, AkitaError> {
        apply_ring_matrix(
            &self.a_p_ntt().rings,
            self.rank_p,
            self.total_cols,
            &self.a_p_ntt().params,
            witness_coords,
        )
    }

    #[cfg(feature = "prover")]
    pub(super) fn apply_l_i32(
        &self,
        salt_coords: &[i32],
    ) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        self.apply_l(salt_coords)
    }

    #[cfg(feature = "prover")]
    pub(super) fn apply_l_i8(
        &self,
        salt_digits: &[i8],
    ) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        self.apply_l(salt_digits)
    }

    #[cfg(feature = "prover")]
    fn apply_l<T: CrtNttCoordinates>(
        &self,
        coords: &[T],
    ) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        let full = apply_ring_matrix::<F, _, D>(
            &self.a_extra_ntt().rings,
            1,
            self.salt_cols,
            &self.a_extra_ntt().params,
            coords,
        )?;
        #[cfg(feature = "prover")]
        let full = crate::secret::SecretFields::new(full);
        let stride = D / CHALLENGE_RING_DIM;
        Ok(core::array::from_fn(|t| full[t * stride]))
    }

    pub(super) fn eval_a_p_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        let expected = self.rank_p * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        #[cfg(feature = "prover")]
        return eval_ring_mat_transpose_ntt(
            &self.a_p_ntt().rings,
            self.rank_p,
            self.total_cols,
            &self.a_p_ntt().params,
            row_weights,
        );
        #[cfg(not(feature = "prover"))]
        Ok(eval_ring_mat_transpose(
            self.rings()?.0,
            self.total_cols,
            row_weights,
        ))
    }

    pub(super) fn eval_a_p_transpose_mle_le(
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

    pub(super) fn eval_l_transpose(
        &self,
        r64_weights: &[F; CHALLENGE_RING_DIM],
    ) -> Result<Vec<F>, AkitaError> {
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [F::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        #[cfg(feature = "prover")]
        return eval_ring_mat_transpose_ntt(
            &self.a_extra_ntt().rings,
            1,
            self.salt_cols,
            &self.a_extra_ntt().params,
            &embedded,
        );
        #[cfg(not(feature = "prover"))]
        Ok(eval_ring_mat_transpose(
            self.rings()?.1,
            self.salt_cols,
            &embedded,
        ))
    }

    pub(super) fn eval_l_transpose_mle_le(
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

#[cfg(feature = "prover")]
pub(crate) struct PreparedMatrix<const D: usize> {
    pub(crate) rings: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    pub(crate) params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
}

#[cfg(feature = "prover")]
impl<const D: usize> PreparedMatrix<D> {
    pub(crate) fn new<F: Field + CanonicalEncoding>(rings: &[CyclotomicRing<F, D>]) -> Self {
        let params = CrtNttParamSet::new(q128_primes());
        let prepare = |ring: &CyclotomicRing<F, D>| CyclotomicCrtNtt::from_ring(ring, &params);
        // This runs under OnceLock::get_or_init. Yielding to Rayon could
        // steal a task that needs the same cache and wait on this initializer.
        let rings = rings.iter().map(prepare).collect();
        Self { rings, params }
    }
}

#[cfg(feature = "prover")]
pub(crate) trait CrtNttCoordinates: Sync + Sized {
    fn assign<const D: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>,
        params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    );
}

#[cfg(feature = "prover")]
impl CrtNttCoordinates for i8 {
    fn assign<const D: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>,
        params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    ) {
        output.assign_i8_with_params(input, params);
    }
}

#[cfg(feature = "prover")]
impl CrtNttCoordinates for i32 {
    fn assign<const D: usize>(
        input: &[Self; D],
        output: &mut CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>,
        params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    ) {
        output.assign_centered_i32_ct(input, params);
    }
}

/// Multiply a row-major ring matrix by signed coordinates using constant-time
/// NTT transforms and centered reconstruction.
#[cfg(feature = "prover")]
pub(crate) fn apply_ring_matrix<
    F: Field + CanonicalEncoding,
    T: CrtNttCoordinates,
    const D: usize,
>(
    matrix: &[CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>],
    rows: usize,
    cols: usize,
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    coords: &[T],
) -> Result<Vec<F>, AkitaError> {
    let expected = cols * D;
    if coords.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: coords.len(),
        });
    }

    let accumulate = |start_col: usize, input: &[T]| {
        let mut accs = vec![CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero(); rows];
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
        for (col, chunk) in (start_col..).zip(input.chunks_exact(D)) {
            T::assign(
                chunk.try_into().expect("exact ring width"),
                &mut col_ntt,
                params,
            );
            for (row, acc) in accs.iter_mut().enumerate() {
                acc.add_assign_pointwise_mul(&matrix[row * cols + col], &col_ntt, params);
            }
        }
        col_ntt.wipe();
        accs
    };

    // Only dispatch secret work from the DIT-enabled secret pool. Shard bounds
    // depend on public matrix dimensions and the worker count.
    #[cfg(all(feature = "parallel", feature = "prover"))]
    let mut accs = if akita_constant_time::in_secret_pool() {
        let cols_per_shard = cols.div_ceil(rayon::current_num_threads()).max(16);
        if cols > cols_per_shard {
            coords
                .par_chunks(cols_per_shard * D)
                .enumerate()
                .map(|(shard, input)| accumulate(shard * cols_per_shard, input))
                .reduce_with(|mut lhs, mut rhs| {
                    for (dst, src) in lhs.iter_mut().zip(&mut rhs) {
                        dst.add_assign_reduced(src, params);
                        src.wipe();
                    }
                    lhs
                })
                .unwrap_or_else(|| accumulate(0, coords))
        } else {
            accumulate(0, coords)
        }
    } else {
        accumulate(0, coords)
    };
    #[cfg(not(all(feature = "parallel", feature = "prover")))]
    let mut accs = accumulate(0, coords);

    let mut out = Vec::with_capacity(rows * D);
    for acc in &mut accs {
        let ring = acc.to_ring_ct::<F>(params);
        out.extend_from_slice(ring.coefficients());
        acc.wipe();
    }
    Ok(out)
}
