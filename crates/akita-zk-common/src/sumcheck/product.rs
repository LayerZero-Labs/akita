use super::*;
use jolt_poly::{eval_round_wire, WireFormat};

#[inline]
pub fn eval_deg2_compressed<F: Field>(claim: F, coeffs: [F; 2], r: F) -> F {
    eval_round_wire(WireFormat::Compressed, &coeffs, claim, r)
}

/// Serialized proof of the degree-2 product sumcheck
/// `sum_{j=0}^{2^nu_prod - 1} mu_j * X_j * Y_j = v_prod`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductSumcheckProof<F> {
    /// Compressed degree-2 round polynomials `[c0, c2]` (omitting `c1`), length `nu_prod`.
    pub round_polys: Vec<[F; 2]>,
    /// Per-round public PoW nonces (`None` when `pow_bits == 0`), length `nu_prod`.
    pub round_nonces: Vec<Option<u64>>,
    /// Terminal evaluation `v_u = sum_j eq_LE(r_prod, j) * mu_j * X_j`.
    pub v_u: F,
    /// Terminal evaluation `v_w = sum_j eq_LE(r_prod, j) * Y_j`.
    pub v_w: F,
}

/// Verified terminal claims returned by the prover and verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductSumcheckVerification<F> {
    /// Terminal challenge point `r_prod` in Akita little-endian bit order (length `nu_prod`).
    pub r_prod: Vec<F>,
    /// Claimed evaluation `sum_j eq_LE(r_prod, j) * mu_j * X_j`.
    pub v_u: F,
    /// Claimed evaluation `sum_j eq_LE(r_prod, j) * Y_j`.
    pub v_w: F,
}
