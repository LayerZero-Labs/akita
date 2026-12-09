use super::*;

/// Interpolate degree-3 monomial coefficients `[c0, c2, c3]` (omitting `c1`)
/// from evaluations at 0, 1, 2, and 3.
#[inline]
fn interpolate_deg3_omitting_linear<F: Field>(
    [y0, y1, y2, y3]: [F; 4],
    [inv2, inv6]: [F; 2],
) -> [F; 3] {
    let d2 = y2 - y1 - y1 + y0;
    let three_y2 = y2 + y2 + y2;
    let three_y1 = y1 + y1 + y1;
    let d3 = y3 - three_y2 + three_y1 - y0;
    let c3 = d3 * inv6;
    let c2 = (d2 - d3) * inv2;
    [y0, c2, c3]
}

/// Evaluate the two quadratic Aux terms before multiplication by the
/// per-round equality factor.
#[inline(always)]
fn eval_aux_pair<F: Field>(aux0: F, aux1: F, laux0: F, laux1: F, e_base: F) -> ([F; 3], [F; 3]) {
    let aux2 = aux1 + aux1 - aux0;
    let laux2 = laux1 + laux1 - laux0;
    let lin = [laux0 * aux0, laux1 * aux1, laux2 * aux2];
    let bin = [aux0, aux1, aux2].map(|a| e_base * a * (a + F::one()));
    (lin, bin)
}

#[inline]
fn quadratic_at_0123<F: Field>([a, b, c]: [F; 3]) -> [F; 4] {
    [a, b, c, c + c + c - b - b - b + a]
}

/// Combine linear `[t0..t3]` and `tau_k`-unweighted binary `[t0..t3]` sums into total `[t0..t3]`.
#[inline]
fn combine_aux_sums_with_tau<F: Field>(lin: [F; 4], bin_unweighted: [F; 4], tau_k: F) -> [F; 4] {
    let one = F::one();
    let e0 = one - tau_k;
    let e1 = tau_k;
    let d_e = e1 - e0;
    let e2 = e1 + d_e;
    let e3 = e2 + d_e;
    [
        lin[0] + e0 * bin_unweighted[0],
        lin[1] + e1 * bin_unweighted[1],
        lin[2] + e2 * bin_unweighted[2],
        lin[3] + e3 * bin_unweighted[3],
    ]
}

mod prover;
pub use prover::prove_fused_sumcheck_with_weights;
mod round_zero;
pub use prover::prove_fused_sumcheck;
