use super::*;

/// satisfying `G_1 * Bin(values) == values` (exact match with [`TwoLevelBinaryCompression::apply_g1`]).
pub fn encode_negative_binary_bit_major<F: Field + CanonicalEncoding>(
    values: &[F],
) -> Result<Vec<i8>, AkitaError> {
    let field_bits = usize::try_from(F::MODULUS_BITS)
        .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
    let n = values.len();
    let total = n
        .checked_mul(field_bits)
        .ok_or_else(|| AkitaError::InvalidSetup("negative-binary length overflow".into()))?;
    let mut out = vec![0i8; total];
    for (idx, &val) in values.iter().enumerate() {
        // (-val) in [0, q-1] has unsigned bits b_k ∈ {0, 1}; setting d_k = -b_k ∈ {-1, 0}
        // gives sum_k 2^k d_k = -(-val) = val (mod q).
        let neg_raw = (-val)
            .to_u128_checked()
            .ok_or_else(|| AkitaError::InvalidSetup("field element exceeds u128".into()))?;
        for bit in 0..field_bits {
            out[bit * n + idx] = -(((neg_raw >> bit) & 1) as i8);
        }
    }
    Ok(out)
}

/// Multiply an `R_D` vector of `num_cols` columns (length `num_cols * ring_dim`,
/// where `ring_dim` is a multiple of 64) by a sparse `R_64` challenge `c(Y^{ring_dim/64})`
/// over `Z`, returning `Vec<i32>`.
#[cfg(feature = "prover")]
pub fn mul_r64_challenge_on_rd_i8(
    c_dense: &[i8; CHALLENGE_RING_DIM],
    ring_dim: usize,
    digits: &[i8],
) -> Vec<i32> {
    let mut out = vec![0; digits.len()];
    let taps = core::array::from_fn::<_, CHALLENGE_RING_DIM, _>(|k| (k as u8, c_dense[k]));
    mul_challenge_into(&taps, ring_dim, digits, &mut out);
    out
}

/// Taps may omit zero coefficients when the challenge is public.
#[cfg(feature = "prover")]
pub(super) fn mul_challenge_into(
    taps: &[(u8, i8)],
    ring_dim: usize,
    digits: &[i8],
    out: &mut [i32],
) {
    debug_assert_eq!(ring_dim % CHALLENGE_RING_DIM, 0);
    debug_assert_eq!(digits.len() % ring_dim, 0);
    debug_assert_eq!(digits.len(), out.len());
    let stride = ring_dim / CHALLENGE_RING_DIM;
    let apply = |(src, dst): (&[i8], &mut [i32])| {
        for &(pos, sign) in taps {
            let shift = usize::from(pos) * stride;
            let sign = i32::from(sign);
            // Split at the public wrap point for two contiguous vectorizable loops.
            let (head, tail) = src.split_at(ring_dim - shift);
            let (wrapped, straight) = dst.split_at_mut(shift);
            for (dest, &value) in straight.iter_mut().zip(head) {
                *dest += sign * i32::from(value);
            }
            for (dest, &value) in wrapped.iter_mut().zip(tail) {
                *dest -= sign * i32::from(value);
            }
        }
    };
    #[cfg(feature = "parallel")]
    if digits.len() >= 32 * ring_dim && akita_constant_time::in_secret_pool() {
        use rayon::prelude::*;
        digits
            .par_chunks_exact(ring_dim)
            .zip(out.par_chunks_exact_mut(ring_dim))
            .with_min_len(16)
            .for_each(apply);
        return;
    }
    digits
        .chunks_exact(ring_dim)
        .zip(out.chunks_exact_mut(ring_dim))
        .for_each(apply);
}

/// Convert a [`SparseChallenge`] in `R_64` into dense `[i8; 64]` coefficients.
#[must_use]
pub fn sparse_challenge_to_dense_r64(c: &SparseChallenge) -> [i8; CHALLENGE_RING_DIM] {
    let mut dense = [0i8; CHALLENGE_RING_DIM];
    for (&pos, &coeff) in c.positions.iter().zip(c.coeffs.iter()) {
        dense[pos as usize] = coeff;
    }
    dense
}

/// Convert a [`SparseChallenge`] in `R_64` into [`CyclotomicRing<F, 64>`].
#[must_use]
pub fn sparse_challenge_to_ring<F: Field>(
    c: &SparseChallenge,
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let dense = sparse_challenge_to_dense_r64(c);
    CyclotomicRing::from_coefficients(dense.map(|v| F::from_i64(i64::from(v))))
}

/// Multiply an `R_D` slice of field elements by `c(Y^{D/64})` in `R_D`.
#[must_use]
pub fn mul_r64_challenge_on_rd_field<F: Field>(
    c_dense: &[i8; CHALLENGE_RING_DIM],
    ring_dim: usize,
    elems: &[F],
) -> Vec<F> {
    debug_assert_eq!(ring_dim % CHALLENGE_RING_DIM, 0);
    debug_assert_eq!(elems.len() % ring_dim, 0);
    let stride = ring_dim / CHALLENGE_RING_DIM;
    let num_rings = elems.len() / ring_dim;
    let mut out = vec![F::zero(); elems.len()];
    for ring_idx in 0..num_rings {
        let src = &elems[ring_idx * ring_dim..(ring_idx + 1) * ring_dim];
        let dst = &mut out[ring_idx * ring_dim..(ring_idx + 1) * ring_dim];
        for (k, &ck) in c_dense.iter().enumerate() {
            if ck == 0 {
                continue;
            }
            let c_f = F::from_i64(i64::from(ck));
            let shift = k * stride;
            for (j, &s_val) in src.iter().enumerate() {
                let prod = c_f * s_val;
                let idx = j + shift;
                if idx < ring_dim {
                    dst[idx] += prod;
                } else {
                    dst[idx - ring_dim] -= prod;
                }
            }
        }
    }
    out
}

/// Apply the transpose of `M_c: v -> c(Y^{D/64}) * v` on `R_D` (equivalently
/// multiplying each `R_D` ring by `\sigma_{-1}(c)(Y^{D/64})`).
#[must_use]
pub fn mul_r64_challenge_transpose_on_rd_field<F: Field>(
    c_dense: &[i8; CHALLENGE_RING_DIM],
    ring_dim: usize,
    weights: &[F],
) -> Vec<F> {
    let mut c_conj = [0i8; CHALLENGE_RING_DIM];
    c_conj[0] = c_dense[0];
    for k in 1..CHALLENGE_RING_DIM {
        c_conj[k] = -c_dense[CHALLENGE_RING_DIM - k];
    }
    mul_r64_challenge_on_rd_field(&c_conj, ring_dim, weights)
}

/// Compute the `R_64` polynomial product `[a](X) * [b](X)` in `F[X]` (unreduced,
/// degree `<= 126`), accumulating into `unreduced_acc: &mut [F; 127]`.
#[cfg(feature = "prover")]
pub(super) fn add_unreduced_r64_poly_mul<F: Field>(
    scale: F,
    a: &[F; CHALLENGE_RING_DIM],
    b: &[F; CHALLENGE_RING_DIM],
    acc: &mut [F; 2 * CHALLENGE_RING_DIM - 1],
) {
    if scale.is_zero() {
        return;
    }
    for (i, &ai) in a.iter().enumerate() {
        let sai = scale * ai;
        for (j, &bj) in b.iter().enumerate() {
            acc[i + j] += sai * bj;
        }
    }
}

/// Evaluate a degree-`<N` polynomial `coeffs` at `alpha` via Horner's method.
#[must_use]
pub fn eval_poly_at<F: Field>(coeffs: &[F], alpha: F) -> F {
    let mut acc = F::zero();
    for &c in coeffs.iter().rev() {
        acc = acc * alpha + c;
    }
    acc
}

/// Build `[1, alpha, alpha^2, ..., alpha^{63}]` as a [`CyclotomicRing<F, 64>`].
#[must_use]
pub fn alpha_powers_r64<F: Field>(alpha: F) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let mut pows = [F::zero(); CHALLENGE_RING_DIM];
    let mut cur = F::one();
    for slot in &mut pows {
        *slot = cur;
        cur *= alpha;
    }
    CyclotomicRing::from_coefficients(pows)
}

/// Given an `R_64` multiplier `a` and evaluation point `alpha`, return the
/// 64 scalar weights `w` such that `[(a * u) mod (X^64 + 1)](alpha) == <w, u>`
/// for every `u ∈ R_64`.
///
/// Exact identity: `w = sigma_{-1}(a) * [1, alpha, ..., alpha^63]` in `R_64`.
#[must_use]
pub fn r64_eval_adjoint_weights<F: Field>(
    a: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    alpha_pows: CyclotomicRing<F, CHALLENGE_RING_DIM>,
) -> [F; CHALLENGE_RING_DIM] {
    *(a.sigma_m1() * alpha_pows).coefficients()
}

#[cfg(feature = "prover")]
pub(super) fn field_from_i32_ct<F: Field>(value: i32) -> F {
    let biased = (value as u32) ^ (1 << 31);
    F::from_u64(u64::from(biased)) - F::from_u64(1 << 31)
}
