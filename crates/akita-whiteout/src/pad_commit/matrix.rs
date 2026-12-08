use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Dimension-dispatched storage for `A_p` (`rank_p × total_cols`) and
/// `A_{p,extra}` (`1 × salt_ring_cols`) in both ring and prepared CRT+NTT form.
pub(super) enum PadMatrixImpl<F: Field + CanonicalEncoding> {
    D128(PadMatrixFixed<F, 128>),
    D256(PadMatrixFixed<F, 256>),
    D512(PadMatrixFixed<F, 512>),
}

pub(super) struct PadMatrixFixed<F: Field + CanonicalEncoding, const D: usize> {
    rank_p: usize,
    total_cols: usize,
    salt_cols: usize,
    /// Row-major `rank_p × total_cols` matrix `A_p` over `R_D`.
    a_p_rings: Vec<CyclotomicRing<F, D>>,
    /// Prepared CRT+NTT form of `A_p`.
    a_p_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    /// Extra independent row `A_{p,extra}` of length `salt_cols` over `R_D`.
    a_extra_rings: Vec<CyclotomicRing<F, D>>,
    /// Prepared CRT+NTT form of `A_{p,extra}`.
    a_extra_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    crt_params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
}

impl<F: Field + CanonicalEncoding, const D: usize> PadMatrixFixed<F, D> {
    pub(super) fn from_reader(
        reader: &mut impl XofReader,
        rank_p: usize,
        total_cols: usize,
        salt_cols: usize,
    ) -> Result<Self, AkitaError> {
        let a_p_flat = sample_uniform_fields_xof::<F>(reader, rank_p * total_cols * D)?;
        let a_extra_flat = sample_uniform_fields_xof::<F>(reader, salt_cols * D)?;
        let crt_params = CrtNttParamSet::<i32, Q128_NUM_PRIMES, D>::new(q128_primes());

        let a_p_rings: Vec<CyclotomicRing<F, D>> = a_p_flat
            .chunks_exact(D)
            .map(CyclotomicRing::from_slice)
            .collect();
        let a_p_ntt = prepare_ring_matrix(&a_p_rings, &crt_params);

        let a_extra_rings: Vec<CyclotomicRing<F, D>> = a_extra_flat
            .chunks_exact(D)
            .map(CyclotomicRing::from_slice)
            .collect();
        let a_extra_ntt = prepare_ring_matrix(&a_extra_rings, &crt_params);

        Ok(Self {
            rank_p,
            total_cols,
            salt_cols,
            a_p_rings,
            a_p_ntt,
            a_extra_rings,
            a_extra_ntt,
            crt_params,
        })
    }

    pub(super) fn apply_a_p_i8(&self, witness_digits: &[i8]) -> Result<Vec<F>, AkitaError> {
        apply_ring_matrix(
            &self.a_p_ntt,
            self.rank_p,
            self.total_cols,
            &self.crt_params,
            witness_digits,
        )
    }

    pub(super) fn apply_a_p_i32(&self, witness_coords: &[i32]) -> Result<Vec<F>, AkitaError> {
        apply_ring_matrix(
            &self.a_p_ntt,
            self.rank_p,
            self.total_cols,
            &self.crt_params,
            witness_coords,
        )
    }

    pub(super) fn apply_l_i32(
        &self,
        salt_coords: &[i32],
    ) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        self.apply_l(salt_coords)
    }

    pub(super) fn apply_l_i8(
        &self,
        salt_digits: &[i8],
    ) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        self.apply_l(salt_digits)
    }

    fn apply_l<T: Copy + Into<i32> + Sync>(
        &self,
        coords: &[T],
    ) -> Result<[F; CHALLENGE_RING_DIM], AkitaError> {
        let full = apply_ring_matrix::<F, _, D>(
            &self.a_extra_ntt,
            1,
            self.salt_cols,
            &self.crt_params,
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
        Ok(eval_ring_mat_transpose_ntt(
            &self.a_p_ntt,
            self.rank_p,
            self.total_cols,
            &self.crt_params,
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
                &self.a_p_rings,
                self.rank_p,
                self.total_cols,
                row_weights,
                offset,
                r,
            )
        } else {
            let dense = self.eval_a_p_transpose(row_weights)?;
            Ok(crate::completion::eval_segment_mle_le(offset, &dense, r))
        }
    }

    pub(super) fn eval_l_transpose(&self, r64_weights: &[F; CHALLENGE_RING_DIM]) -> Vec<F> {
        let stride = D / CHALLENGE_RING_DIM;
        let mut embedded = [F::zero(); D];
        for (t, &w) in r64_weights.iter().enumerate() {
            embedded[t * stride] = w;
        }
        eval_ring_mat_transpose_ntt(
            &self.a_extra_ntt,
            1,
            self.salt_cols,
            &self.crt_params,
            &embedded,
        )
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
            eval_ring_mat_transpose_mle_le(
                &self.a_extra_rings,
                1,
                self.salt_cols,
                &embedded,
                offset,
                r,
            )
        } else {
            let dense = self.eval_l_transpose(r64_weights);
            Ok(crate::completion::eval_segment_mle_le(offset, &dense, r))
        }
    }
}

/// Prepare each public matrix entry independently, preserving row-major order.
pub(crate) fn prepare_ring_matrix<F: Field + CanonicalEncoding, const D: usize>(
    rings: &[CyclotomicRing<F, D>],
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
) -> Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>> {
    let prepare = |ring: &CyclotomicRing<F, D>| CyclotomicCrtNtt::from_ring(ring, params);
    #[cfg(feature = "parallel")]
    if rings.len() >= 32 {
        return rings.par_iter().with_min_len(16).map(prepare).collect();
    }
    rings.iter().map(prepare).collect()
}

/// Multiply a row-major ring matrix by signed coordinates using constant-time
/// NTT transforms and centered reconstruction.
pub(crate) fn apply_ring_matrix<
    F: Field + CanonicalEncoding,
    T: Copy + Into<i32> + Sync,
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
            let mut coeffs = core::array::from_fn(|i| chunk[i].into());
            col_ntt.assign_centered_i32_ct(&coeffs, params);
            #[cfg(feature = "prover")]
            {
                use zeroize::Zeroize;
                coeffs.zeroize();
            }
            #[cfg(not(feature = "prover"))]
            let _ = &mut coeffs;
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
