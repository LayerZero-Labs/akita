use super::*;

/// Dimension-dispatched matrix storage for an Akita cut-level residual anchor.
pub(super) enum AnchorMatrixImpl<F: Field + CanonicalEncoding> {
    D128(AnchorMatrixFixed<F, 128>),
    D256(AnchorMatrixFixed<F, 256>),
    D512(AnchorMatrixFixed<F, 512>),
}

pub(super) struct AnchorMatrixFixed<F: Field + CanonicalEncoding, const D: usize> {
    pub(super) n_a: usize,
    pub(super) cols_a: usize,
    pub(super) n_b: usize,
    pub(super) cols_b: usize,
    pub(super) a_rings: Vec<CyclotomicRing<F, D>>,
    #[cfg(feature = "prover")]
    pub(super) a_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    pub(super) b_rings: Vec<CyclotomicRing<F, D>>,
    #[cfg(feature = "prover")]
    pub(super) b_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    #[cfg(feature = "prover")]
    pub(super) crt_params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
}

impl<F: Field + CanonicalEncoding, const D: usize> AnchorMatrixFixed<F, D> {
    pub(super) fn from_expanded(
        expanded: &AkitaExpandedSetup<F>,
        n_a: usize,
        cols_a: usize,
        n_b: usize,
        cols_b: usize,
    ) -> Result<Self, AkitaError> {
        let a_view = expanded.shared_matrix().ring_view::<D>(n_a, cols_a)?;
        let b_view = expanded.shared_matrix().ring_view::<D>(n_b, cols_b)?;
        let a_rings = a_view.as_slice().to_vec();
        let b_rings = b_view.as_slice().to_vec();
        #[cfg(feature = "prover")]
        let crt_params = CrtNttParamSet::<i32, Q128_NUM_PRIMES, D>::new(q128_primes());
        #[cfg(feature = "prover")]
        let a_ntt: Vec<_> = a_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &crt_params))
            .collect();
        #[cfg(feature = "prover")]
        let b_ntt: Vec<_> = b_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &crt_params))
            .collect();
        Ok(Self {
            n_a,
            cols_a,
            n_b,
            cols_b,
            a_rings,
            #[cfg(feature = "prover")]
            a_ntt,
            b_rings,
            #[cfg(feature = "prover")]
            b_ntt,
            #[cfg(feature = "prover")]
            crt_params,
        })
    }

    #[cfg(not(feature = "prover"))]
    pub(super) fn eval_mat_transpose(
        mat_rings: &[CyclotomicRing<F, D>],
        rows: usize,
        cols: usize,
        row_weights: &[F],
    ) -> Result<Vec<F>, AkitaError> {
        let expected = rows * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        let w_rings: Vec<CyclotomicRing<F, D>> = row_weights
            .chunks_exact(D)
            .map(CyclotomicRing::from_slice)
            .collect();
        let mut out = vec![F::zero(); cols * D];
        for col_idx in 0..cols {
            let mut sum = CyclotomicRing::<F, D>::zero();
            for (row_idx, w_ring) in w_rings.iter().enumerate() {
                sum += mat_rings[row_idx * cols + col_idx].sigma_m1() * *w_ring;
            }
            out[col_idx * D..(col_idx + 1) * D].copy_from_slice(sum.coefficients());
        }
        Ok(out)
    }

    #[cfg(feature = "prover")]
    pub(super) fn eval_mat_transpose_ntt(
        mat_ntt: &[CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>],
        rows: usize,
        cols: usize,
        crt_params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
        row_weights: &[F],
    ) -> Result<Vec<F>, AkitaError> {
        let expected = rows * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        Ok(eval_ring_mat_transpose_ntt(
            mat_ntt,
            rows,
            cols,
            crt_params,
            row_weights,
        ))
    }

    pub(super) fn eval_mat_transpose_mle_le(
        mat_rings: &[CyclotomicRing<F, D>],
        rows: usize,
        cols: usize,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        let expected = rows * D;
        if row_weights.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: row_weights.len(),
            });
        }
        Ok(eval_ring_mat_transpose_mle_le(
            mat_rings,
            rows,
            cols,
            row_weights,
            offset,
            r,
        ))
    }
}
