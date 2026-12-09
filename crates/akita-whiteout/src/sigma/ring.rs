use super::*;

/// satisfying `G_1 * Bin(values) == values` (exact match with [`TwoLevelBinaryCompression::apply_g1`]).
pub fn encode_negative_binary_bit_major<F: Field + CanonicalEncoding>(
    values: &[F],
) -> Result<Vec<i8>, AkitaError> {
    #[cfg(feature = "prover")]
    let mut out = zeroize::Zeroizing::new(Vec::new());
    #[cfg(not(feature = "prover"))]
    let mut out = Vec::new();
    encode_negative_binary_bit_major_into(values, &mut out)?;
    #[cfg(feature = "prover")]
    let out = core::mem::take(&mut *out);
    Ok(out)
}

pub(super) fn encode_negative_binary_bit_major_into<F: Field + CanonicalEncoding>(
    values: &[F],
    out: &mut Vec<i8>,
) -> Result<(), AkitaError> {
    let field_bits = usize::try_from(F::MODULUS_BITS)
        .map_err(|_| AkitaError::InvalidSetup("field bit width overflow".into()))?;
    let n = values.len();
    let total = n
        .checked_mul(field_bits)
        .ok_or_else(|| AkitaError::InvalidSetup("negative-binary length overflow".into()))?;
    if field_bits > u128::BITS as usize {
        return Err(AkitaError::InvalidSetup(
            "field bit width exceeds u128".into(),
        ));
    }
    out.resize(total, 0);
    // Each worker owns a contiguous panel of output bit planes. Decode
    // canonical field values once for the workers to share.
    #[cfg(all(feature = "parallel", feature = "prover"))]
    if n >= 2048 && akita_constant_time::in_secret_pool() {
        use rayon::prelude::*;
        let mut words = zeroize::Zeroizing::new(vec![0u128; n]);
        words
            .par_iter_mut()
            .with_min_len(512)
            .zip(values)
            .try_for_each(|(word, &value)| {
                *word = (-value)
                    .to_u128_checked()
                    .ok_or_else(|| AkitaError::InvalidSetup("field element exceeds u128".into()))?;
                Ok::<_, AkitaError>(())
            })?;
        const PANEL_BITS: usize = 8;
        out.par_chunks_mut(PANEL_BITS * n)
            .enumerate()
            .for_each(|(panel, dst)| {
                for (bit, plane) in dst.chunks_exact_mut(n).enumerate() {
                    let shift = panel * PANEL_BITS + bit;
                    for (dst, &word) in plane.iter_mut().zip(words.iter()) {
                        *dst = -(((word >> shift) & 1) as i8);
                    }
                }
            });
        return Ok(());
    }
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
    Ok(())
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
    let positions = core::array::from_fn::<_, CHALLENGE_RING_DIM, _>(|k| k as u8);
    mul_challenge_into(&positions, c_dense, ring_dim, digits, &mut out);
    out
}

/// Tap positions determine slice boundaries and must be public. For an
/// unpublished challenge, use all positions in order, including zero taps.
#[cfg(feature = "prover")]
pub(super) fn mul_challenge_into(
    positions: &[u8],
    coefficients: &[i8],
    ring_dim: usize,
    digits: &[i8],
    out: &mut [i32],
) {
    debug_assert_eq!(ring_dim % CHALLENGE_RING_DIM, 0);
    debug_assert_eq!(digits.len() % ring_dim, 0);
    debug_assert_eq!(digits.len(), out.len());
    assert_eq!(positions.len(), coefficients.len());
    let mut seen = 0u64;
    for &pos in positions {
        assert!(usize::from(pos) < CHALLENGE_RING_DIM);
        let bit = 1u64 << pos;
        assert_eq!(seen & bit, 0, "challenge tap positions must be distinct");
        seen |= bit;
    }
    let stride = ring_dim / CHALLENGE_RING_DIM;
    let apply = |(src, dst): (&[i8], &mut [i32])| {
        for (&pos, &sign) in positions.iter().zip(coefficients) {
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

/// Fixed-size Karatsuba with an eight-coefficient schoolbook base case.
#[cfg(feature = "prover")]
fn multiply_polynomials<F: Field>(a: &[F], b: &[F], out: &mut [F], scratch: &mut [F]) {
    let n = a.len();
    if n <= 8 {
        out.fill(F::zero());
        for (i, &ai) in a.iter().enumerate() {
            for (dst, &bj) in out[i..].iter_mut().zip(b) {
                *dst = ai.mul_add(bj, *dst);
            }
        }
        return;
    }

    let half = n / 2;
    let (a0, a1) = a.split_at(half);
    let (b0, b1) = b.split_at(half);
    let (cross, rest) = scratch.split_at_mut(n);
    let (sums, next) = rest.split_at_mut(n);
    let (a_sum, b_sum) = sums.split_at_mut(half);
    let (lo, hi) = out.split_at_mut(n);
    multiply_polynomials(a0, b0, lo, next);
    multiply_polynomials(a1, b1, hi, next);
    for i in 0..half {
        a_sum[i] = a0[i] + a1[i];
        b_sum[i] = b0[i] + b1[i];
    }
    multiply_polynomials(a_sum, b_sum, cross, next);
    for i in 0..n {
        cross[i] -= lo[i] + hi[i];
    }
    for (dst, &v) in out[half..][..n].iter_mut().zip(cross.iter()) {
        *dst += v;
    }
}

#[cfg(feature = "prover")]
fn r64_polynomial_product<F: Field>(
    a: &[F; CHALLENGE_RING_DIM],
    b: &[F; CHALLENGE_RING_DIM],
) -> crate::secret::SecretFields<F, [F; 2 * CHALLENGE_RING_DIM]> {
    use crate::secret::SecretFields;
    let mut out = SecretFields::new([F::zero(); 2 * CHALLENGE_RING_DIM]);
    let mut scratch = SecretFields::new([F::zero(); 4 * CHALLENGE_RING_DIM]);
    multiply_polynomials(a, b, &mut out[..], &mut scratch[..]);
    out
}

#[cfg(feature = "prover")]
pub(super) fn mul_r64<F: Field>(
    a: CyclotomicRing<F, CHALLENGE_RING_DIM>,
    b: CyclotomicRing<F, CHALLENGE_RING_DIM>,
) -> CyclotomicRing<F, CHALLENGE_RING_DIM> {
    let out = r64_polynomial_product(a.coefficients(), b.coefficients());
    CyclotomicRing::from_coefficients(core::array::from_fn(|i| {
        out[i] - out[i + CHALLENGE_RING_DIM]
    }))
}

/// Accumulate the degree-at-most-126 product before reduction by X^64 + 1.
#[cfg(feature = "prover")]
pub(super) fn add_unreduced_r64_poly_mul<F: Field>(
    scale: F,
    a: &[F; CHALLENGE_RING_DIM],
    b: &[F; CHALLENGE_RING_DIM],
    acc: &mut [F; 2 * CHALLENGE_RING_DIM - 1],
) {
    let out = r64_polynomial_product(a, b);
    for (dst, &value) in acc.iter_mut().zip(out.iter()) {
        *dst = scale.mul_add(value, *dst);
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
