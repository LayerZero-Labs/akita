use super::*;

#[inline]
pub fn eval_deg2_compressed<F: Field>(claim: F, coeffs: [F; 2], r: F) -> F {
    let [c0, c2] = coeffs;
    let c1 = claim - c0 - c0 - c2;
    c0 + r * (c1 + r * c2)
}

/// Serialized proof of the degree-2 product sumcheck
/// `sum_{j=0}^{2^a - 1} mu_j (X_j * Y_j - Z_j) = C_prod`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSumcheckProof<F> {
    /// Compressed degree-2 round polynomials `[c0, c2]` (omitting `c1`), length `a`.
    pub round_polys: Vec<[F; 2]>,
    /// Per-round public PoW nonces (`None` when `pow_bits == 0`), length `a`.
    pub round_nonces: Vec<Option<u64>>,
    /// Terminal evaluation `u_eval = sum_j eq_LE(r_prod, j) * mu_j * X_j`.
    pub u_eval: F,
    /// Terminal evaluation `w_eval = sum_j eq_LE(r_prod, j) * Y_j`.
    pub w_eval: F,
    /// Terminal evaluation `v_eval = sum_j eq_LE(r_prod, j) * mu_j * Z_j`.
    pub v_eval: F,
}

/// Verified terminal claims returned by the prover and verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductSumcheckVerification<F> {
    /// Terminal challenge point `r_prod` in Akita little-endian bit order (length `a`).
    pub r_prod: Vec<F>,
    /// Claimed affine evaluation `sum_j eq_LE(r_prod, j) * mu_j * X_j`.
    pub u_eval: F,
    /// Claimed affine evaluation `sum_j eq_LE(r_prod, j) * Y_j`.
    pub w_eval: F,
    /// Claimed affine evaluation `sum_j eq_LE(r_prod, j) * mu_j * Z_j`.
    pub v_eval: F,
}
