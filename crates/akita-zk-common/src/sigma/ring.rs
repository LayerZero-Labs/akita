use super::*;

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
