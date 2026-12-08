use super::*;
use akita_params::sis::{
    min_secure_rank, sis_table_key_for_linf_bound, SisMatrixRole, SisModulusProfileId,
    SisTableDigest, DEFAULT_SIS_SECURITY_POLICY,
};

const MAX_FIRST_MSG_V_LEN: usize = 1 << 16;

/// Domain tag for deterministic derivation of `A_D`.
const FIRST_MSG_MATRIX_DOMAIN_TAG: &[u8] = b"akita.whiteout.first_msg_matrix.v1";

/// Domain tag for deriving the 2-level compressor seed of `t_D`.
const FIRST_MSG_COMPRESS_DOMAIN_TAG: &[u8] = b"akita.whiteout.first_msg_compress.v1";

/// Sample `count` uniform field elements from a SHAKE256 XOF reader.
fn sample_uniform_fields_xof<F: Field + CanonicalEncoding>(
    reader: &mut impl XofReader,
    count: usize,
) -> Result<Vec<F>, AkitaError> {
    let modulus = (-F::one())
        .to_u128_checked()
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| AkitaError::InvalidSetup("field modulus exceeds u128".into()))?;
    let mut out = Vec::with_capacity(count);
    let mut buf = [0u8; 16];
    while out.len() < count {
        reader.read(&mut buf);
        let raw = u128::from_le_bytes(buf);
        if raw < modulus {
            out.push(F::from_u128_reduced(raw));
        }
    }
    Ok(out)
}
/// Binding commitment matrix `A_D` (`2 × w_D` over `R_128`) and its 2-level
/// negative-binary Ajtai compressor for `V = (f, E_0, E_1, h)`.
pub struct FirstMessageCommitSetup<F: Field + CanonicalEncoding> {
    /// Number of field elements in `V = (f, E_0, E_1, h)`.
    v_len: usize,
    /// Number of `R_128` columns of `A_D` (`== v_len` since `Bin(V)` has `128 * v_len` bits).
    num_cols: usize,
    /// Row-major `2 × num_cols` matrix `A_D` over `R_128`.
    a_d_rings: Vec<CyclotomicRing<F, FIRST_MSG_RING_DIM>>,
    /// Prepared CRT+NTT form of `A_D`.
    #[cfg(feature = "prover")]
    a_d_ntt: Vec<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, FIRST_MSG_RING_DIM>>,
    #[cfg(feature = "prover")]
    crt_params: CrtNttParamSet<i32, Q128_NUM_PRIMES, FIRST_MSG_RING_DIM>,
    /// 2-level binary compression chain compressing `t_D ∈ F^{256}` to 16 field elements.
    compression: TwoLevelBinaryCompression<F>,
}

impl<F: Field + CanonicalEncoding> FirstMessageCommitSetup<F> {
    /// Deterministically derive `A_D` and its 2-level binary compressor from
    /// `seed` and `v_len`.
    pub fn new(seed: [u8; 32], v_len: usize) -> Result<Self, AkitaError> {
        let profile = SisModulusProfileId::Q128Offset6A23801F;
        let key = sis_table_key_for_linf_bound(
            DEFAULT_SIS_SECURITY_POLICY,
            SisTableDigest::CURRENT,
            profile,
            SisMatrixRole::Open,
            FIRST_MSG_RING_DIM as u32,
            2,
        );
        if !(1..=MAX_FIRST_MSG_V_LEN).contains(&v_len)
            || (-F::one()).to_u128_checked() != Some(akita_projection::Q128_MODULUS - 1)
            || !key
                .and_then(|key| min_secure_rank(key, v_len as u64))
                .is_some_and(|rank| rank <= FIRST_MSG_RANK)
        {
            return Err(AkitaError::InvalidSetup(
                "first-message matrix dimensions fail the SIS certificate".into(),
            ));
        }
        let num_cols = v_len; // 128 * v_len bits / 128 = v_len columns of R_128.
        let mut hasher = Shake256::default();
        hasher.update(FIRST_MSG_MATRIX_DOMAIN_TAG);
        hasher.update(&seed);
        hasher.update(&(v_len as u64).to_le_bytes());
        let mut reader = hasher.finalize_xof();

        let flat = sample_uniform_fields_xof::<F>(
            &mut reader,
            FIRST_MSG_RANK * num_cols * FIRST_MSG_RING_DIM,
        )?;
        let a_d_rings: Vec<CyclotomicRing<F, FIRST_MSG_RING_DIM>> = flat
            .chunks_exact(FIRST_MSG_RING_DIM)
            .map(CyclotomicRing::from_slice)
            .collect();

        #[cfg(feature = "prover")]
        let crt_params =
            CrtNttParamSet::<i32, Q128_NUM_PRIMES, FIRST_MSG_RING_DIM>::new(q128_primes());
        #[cfg(feature = "prover")]
        let a_d_ntt: Vec<_> = a_d_rings
            .iter()
            .map(|r| CyclotomicCrtNtt::from_ring(r, &crt_params))
            .collect();

        let mut c_hasher = Shake256::default();
        c_hasher.update(FIRST_MSG_COMPRESS_DOMAIN_TAG);
        c_hasher.update(&seed);
        c_hasher.update(&(v_len as u64).to_le_bytes());
        let mut c_seed = [0u8; 32];
        c_hasher.finalize_xof().read(&mut c_seed);

        let compression = TwoLevelBinaryCompression::new(c_seed, FIRST_MSG_IMAGE_LEN)?;
        Ok(Self {
            v_len,
            num_cols,
            a_d_rings,
            #[cfg(feature = "prover")]
            a_d_ntt,
            #[cfg(feature = "prover")]
            crt_params,
            compression,
        })
    }

    /// Number of field elements in `V`.
    #[inline]
    #[must_use]
    pub const fn v_len(&self) -> usize {
        self.v_len
    }

    /// Length of `Bin(V)` in `{-1, 0}` digits (`128 * v_len`).
    #[inline]
    #[must_use]
    pub const fn bin_v_len(&self) -> usize {
        self.v_len * FIRST_MSG_RING_DIM
    }

    /// Underlying 2-level binary compressor for `t_D` (`256` field elements -> `16`).
    #[inline]
    #[must_use]
    pub fn compression(&self) -> &TwoLevelBinaryCompression<F> {
        &self.compression
    }

    /// Compute `t_D = A_D * bin_v` (length `256`) on `bin_v ∈ {-1, 0}^{128 * v_len}`.
    #[cfg(feature = "prover")]
    pub fn apply_a_d_i8(&self, bin_v: &[i8]) -> Result<Vec<F>, AkitaError> {
        let expected = self.bin_v_len();
        if bin_v.len() != expected {
            return Err(AkitaError::InvalidSize {
                expected,
                actual: bin_v.len(),
            });
        }
        let mut accs = vec![
            CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, FIRST_MSG_RING_DIM>::zero();
            FIRST_MSG_RANK
        ];
        let mut col_ntt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, FIRST_MSG_RING_DIM>::zero();
        for (col_idx, chunk) in bin_v.chunks_exact(FIRST_MSG_RING_DIM).enumerate() {
            let coeffs: [i32; FIRST_MSG_RING_DIM] = core::array::from_fn(|i| i32::from(chunk[i]));
            col_ntt.assign_centered_i32_ct(&coeffs, &self.crt_params);
            for (row_idx, acc) in accs.iter_mut().enumerate() {
                acc.add_assign_pointwise_mul(
                    &self.a_d_ntt[row_idx * self.num_cols + col_idx],
                    &col_ntt,
                    &self.crt_params,
                );
            }
        }
        let mut out = Vec::with_capacity(FIRST_MSG_IMAGE_LEN);
        for acc in &mut accs {
            let ring = acc.to_ring_ct::<F>(&self.crt_params);
            out.extend_from_slice(ring.coefficients());
            acc.wipe();
        }
        col_ntt.wipe();
        Ok(out)
    }

    /// Apply `A_D^T` to `row_weights` (length `256`), returning length `128 * v_len` weights.
    pub fn eval_a_d_transpose(&self, row_weights: &[F]) -> Result<Vec<F>, AkitaError> {
        if row_weights.len() != FIRST_MSG_IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: FIRST_MSG_IMAGE_LEN,
                actual: row_weights.len(),
            });
        }
        #[cfg(feature = "prover")]
        {
            Ok(eval_ring_mat_transpose_ntt(
                &self.a_d_ntt,
                FIRST_MSG_RANK,
                self.num_cols,
                &self.crt_params,
                row_weights,
            ))
        }
        #[cfg(not(feature = "prover"))]
        {
            let w_rings: Vec<CyclotomicRing<F, FIRST_MSG_RING_DIM>> = row_weights
                .chunks_exact(FIRST_MSG_RING_DIM)
                .map(CyclotomicRing::from_slice)
                .collect();
            let mut out = vec![F::zero(); self.bin_v_len()];
            for col_idx in 0..self.num_cols {
                let mut sum = CyclotomicRing::<F, FIRST_MSG_RING_DIM>::zero();
                for (row_idx, w_ring) in w_rings.iter().enumerate() {
                    sum += self.a_d_rings[row_idx * self.num_cols + col_idx].sigma_m1() * *w_ring;
                }
                out[col_idx * FIRST_MSG_RING_DIM..(col_idx + 1) * FIRST_MSG_RING_DIM]
                    .copy_from_slice(sum.coefficients());
            }
            Ok(out)
        }
    }

    /// Succinct verifier MLE evaluation of `A_D^T row_weights` placed at `offset`
    /// (`offset % 128 == 0`).
    pub(crate) fn eval_a_d_transpose_mle_le(
        &self,
        row_weights: &[F],
        offset: usize,
        r: &[F],
    ) -> Result<F, AkitaError> {
        if row_weights.len() != FIRST_MSG_IMAGE_LEN {
            return Err(AkitaError::InvalidSize {
                expected: FIRST_MSG_IMAGE_LEN,
                actual: row_weights.len(),
            });
        }
        eval_ring_mat_transpose_mle_le(
            &self.a_d_rings,
            FIRST_MSG_RANK,
            self.num_cols,
            row_weights,
            offset,
            r,
        )
    }
}
