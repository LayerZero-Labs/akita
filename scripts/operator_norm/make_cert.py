#!/usr/bin/env python3
"""Emit an accepted-support certificate for a signed-unit shell from its modular moments.

usage: make_cert.py D W DEGREE THRESHOLD LAMBDA_BITS DIRECTORY

Reads every DIRECTORY/moments_<prime>.txt (written by gen_moments.py), reconstructs the
moments M_0..M_DEGREE of X = |c(zeta)|^2 by CRT, builds a dual polynomial Q of that degree
for the tail X >= t and writes DIRECTORY/cert_d<D>_w<W>_gamma<THRESHOLD>.json in the schema
check_cert.py reads. Here t is the square of THRESHOLD - h / 2^48, the true-norm bound that
the runtime predicate provably contains.

Nothing here is trusted: check_cert.py proves every property of the emitted certificate
again in exact arithmetic. This script only has to find a good polynomial.

The dual polynomial. X lies in [0, B] with B = W^2. Any polynomial Q with Q >= 0 on [0, B]
and Q >= 1 on [t, B] gives Pr[X >= t] <= E[Q(X)], a linear function of the moments. For a
measure with these moments the least such bound of degree 2k is attained by a quadrature
with a node at t (Chebyshev, Markov, Stieltjes; Karlin and Studden for the interval): its
other k nodes x_1 < ... < x_k are the roots of the kernel polynomial
K(x) = v(x)^T H^{-1} v(t), where v(x) = (1, x, ..., x^k) and H is the Hankel matrix of the
moments, and Q is the Hermite interpolant

    Q(x_i) = 0, Q'(x_i) = 0 for x_i < t;   Q(t) = 1;   Q(x_i) = 1, Q'(x_i) = 0 for x_i > t.

That interpolant is a valid dual for ANY real nodes x_1 < ... < x_j < t < x_{j+1} < ... < x_k
with j >= 1, not only for the roots of K. Q' has degree at most 2k - 1 and vanishes at the
k nodes, between consecutive nodes below t (Rolle, j - 1 points), between t and x_{j+1}
(one point) and between consecutive nodes above t (k - j - 1 points): 2k - 1 distinct
points, so these are all its roots and each is simple. Q' has no root in (x_j, t), so Q
rises from 0 to 1 there, and since Q' changes sign at each root the nodes below t are local
minima with value 0 and the nodes above t are local minima with value 1. Hence Q >= 0
everywhere and Q >= 1 on [t, infinity). The variant with the extra simple conditions
Q(0) = 0 and Q(B) = 1 (degree 2k + 2, nodes from the kernel of the measure x (B - x) dmu)
gains two more Rolle points, in (0, x_1) and (x_k, B): Q' then has degree at most 2k + 1
and 2k + 1 distinct roots, and the same argument gives Q >= 0 on [0, t] and Q >= 1 on
[t, B]. (When no node lies above t, the point of (t, x_{j+1}) is absent in the first count
and is the point of (t, B) in the second; the totals are unchanged.)

So the nodes may be rounded: the roots of K are computed in floating point (mpmath), rounded
to multiples of 2^-64, and Q is then the exact rational interpolant at the rounded nodes.
Rounding costs optimality, never validity. Q is converted exactly to the shifted Chebyshev
basis, each coefficient is rounded to a multiple of 2^-256, and 2^-64 is added to the
constant term so that the checker's strict inequalities hold with room for that rounding.
"""
import json
import math
import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path

import mpmath

from dual_poly import (
    COEFFICIENT_BITS,
    SHIFT,
    chebyshev_coefficients,
    hermite_interpolant,
    interpolation_conditions,
    round_and_shift,
)

FIXED_POINT_Q = 48
ROOT_COORDINATE_ERROR_UNITS = 4
NODE_BITS = 64


def load_moment_numerators(directory, d, w, degree):
    """CRT over all but the smallest prime; the smallest only checks the result."""
    primes = sorted(
        (int(path.stem.removeprefix("moments_")) for path in directory.glob("moments_*.txt")),
        reverse=True,
    )
    residues = {}
    for prime in primes:
        lines = (directory / f"moments_{prime}.txt").read_text().splitlines()[1:]
        residues[prime] = {int(line.split()[0]): int(line.split()[1]) for line in lines}
    reconstruction, check_prime = primes[:-1], primes[-1]
    modulus = math.prod(reconstruction)
    support = comb(d, w)
    bound = support * (w * w) ** degree
    if modulus <= bound:
        raise SystemExit(f"{len(reconstruction)} reconstruction primes do not cover degree {degree}")
    numerators = []
    for m in range(degree + 1):
        value = 0
        for prime in reconstruction:
            cofactor = modulus // prime
            value += residues[prime][m] * cofactor * pow(cofactor, -1, prime)
        value %= modulus
        assert value <= support * (w * w) ** m, m
        assert value % check_prime == residues[check_prime][m], m
        numerators.append(value)
    return numerators, reconstruction, check_prime


def solve(matrix, rhs):
    """Exact Gaussian elimination for a positive definite rational matrix."""
    n = len(matrix)
    rows = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = rows[col][col]
        if pivot <= 0:
            raise ValueError("Hankel matrix is not positive definite")
        for row in range(col + 1, n):
            factor = rows[row][col] / pivot
            if factor:
                for j in range(col, n + 1):
                    rows[row][j] -= factor * rows[col][j]
    solution = [F(0)] * n
    for i in reversed(range(n)):
        tail = sum(rows[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = (rows[i][n] - tail) / rows[i][i]
    return solution


def real_roots(coefficients):
    """Floating-point roots of a rational polynomial. They only choose nodes."""
    mpmath.mp.dps = 60
    denominator = math.lcm(*(c.denominator for c in coefficients))
    integers = [int(c * denominator) for c in coefficients]
    roots = mpmath.polyroots(
        [mpmath.mpf(c) for c in reversed(integers)],
        maxsteps=4000,
        extraprec=max(400, 24 * len(integers)),
    )
    if any(abs(mpmath.im(root)) > mpmath.mpf(10) ** -30 for root in roots):
        raise ValueError("kernel polynomial has a non-real root")
    return sorted(mpmath.re(root) for root in roots)


def dual(moments, degree, t, B, endpoints):
    """The interpolant described in the module docstring, or None when a kernel root leaves
    (0, B) or none lies below t, in which case the other endpoint choice applies."""
    k = (degree - len(endpoints)) // 2
    weighted = moments[: degree + 1]
    if 0 in endpoints:
        weighted = weighted[1:]
    if B in endpoints:
        weighted = [B * weighted[i] - weighted[i + 1] for i in range(len(weighted) - 1)]
    hankel = [[weighted[i + j] for j in range(k + 1)] for i in range(k + 1)]
    roots = real_roots(solve(hankel, [t**i for i in range(k + 1)]))
    scale = 1 << NODE_BITS
    nodes = [F(int(mpmath.floor(root * scale + mpmath.mpf(1) / 2)), scale) for root in roots]
    distinct = len(nodes) == k and all(a < b for a, b in zip(nodes, nodes[1:]))
    if not distinct or not 0 < nodes[0] < t or not nodes[-1] < B or t in nodes:
        return None
    polynomial = hermite_interpolant(interpolation_conditions(nodes, t, B, endpoints))
    bound = sum(c * m for c, m in zip(polynomial, moments))
    return {"polynomial": polynomial, "bound": bound, "nodes": nodes, "endpoints": endpoints}


def chebyshev_expectations(moments, B, n):
    polys = [[F(1)], [F(0), F(1)]]
    for degree in range(2, n + 1):
        current = [F(0)] * (degree + 1)
        for i, coefficient in enumerate(polys[degree - 1]):
            current[i + 1] += 2 * coefficient
        for i, coefficient in enumerate(polys[degree - 2]):
            current[i] -= coefficient
        polys.append(current)
    ez = [
        sum(comb(k, j) * F(2, B) ** j * (-1) ** (k - j) * moments[j] for j in range(k + 1))
        for k in range(n + 1)
    ]
    return [sum(polys[j][k] * ez[k] for k in range(j + 1)) for j in range(n + 1)]


def main():
    if len(sys.argv) != 7:
        raise SystemExit(__doc__)
    d, w, degree, threshold, security_bits = (int(argument) for argument in sys.argv[1:6])
    directory = Path(sys.argv[6])
    if degree % 2:
        raise SystemExit("the dual degree must be even")
    B = w * w
    support = comb(d, w)
    nraw = support * 2**w
    nfreq = d // 2
    numerators, reconstruction, check_prime = load_moment_numerators(directory, d, w, degree)
    moments = [F(value, support) for value in numerators]

    scale = 1 << FIXED_POINT_Q
    r_error = w * ROOT_COORDINATE_ERROR_UNITS
    squared_error = 8 * r_error * r_error
    margin = math.isqrt(squared_error)
    if margin * margin <= squared_error:
        margin += 1
    true_norm_upper = F(threshold * scale - margin, scale)
    tail_start_sq = true_norm_upper * true_norm_upper

    candidates = [dual(moments, degree, tail_start_sq, B, endpoints) for endpoints in ((), (0, B))]
    candidates = [candidate for candidate in candidates if candidate is not None]
    if not candidates:
        raise SystemExit("no interpolant has its nodes inside (0, B)")
    best = min(candidates, key=lambda candidate: candidate["bound"])

    rounded = round_and_shift(chebyshev_coefficients(best["polynomial"], B))
    q = sum(r * e for r, e in zip(rounded, chebyshev_expectations(moments, B, degree)))
    p0 = 1 - nfreq * q
    cutoff = F(1, nfreq) * (1 - F(2**security_bits, nraw))
    fraction = lambda value: f"{value.numerator}/{value.denominator}"
    cert = {
        "description": (
            f"Exact accepted-support certificate for a true-operator-norm subset of the "
            f"d={d}, weight-{w} signed-unit challenge family that is contained in the "
            f"strict q={FIXED_POINT_Q} fixed-point predicate at runtime threshold {threshold}."
        ),
        "method": (
            f"degree-{degree} exact moment dual (Hermite interpolant at rounded quadrature "
            "nodes), exact Sturm positivity, union bound"
        ),
        "params": {
            "d": d,
            "a_mag1": w,
            "b_mag2": 0,
            "w_nonzero": w,
            "l1_norm": w,
            "l2_sq": w,
            "support_cap_B": B,
            "nominal_Gamma": threshold,
            "lambda_bits": security_bits,
            "num_distinct_freqs": nfreq,
        },
        "fixed_point_containment": {
            "fractional_bits": FIXED_POINT_Q,
            "root_coordinate_error_units": ROOT_COORDINATE_ERROR_UNITS,
            "runtime_strict_threshold": threshold,
            "rounding_margin_units": margin,
            "certified_true_norm_upper_bound": fraction(true_norm_upper),
            "certified_tail_start_sq": fraction(tail_start_sq),
        },
        "N_raw": str(nraw),
        f"moments_M0_to_M{degree}": {str(m): fraction(v) for m, v in enumerate(moments)},
        "dual_poly": {
            "basis": "shifted_Chebyshev",
            "def": "Q(x)=sum_j r_j * T_j(2x/B - 1)",
            "degree": degree,
            "interpolation": {
                "note": "informative: Q is the Hermite interpolant at these points, rounded",
                "simple_endpoint_conditions": [str(point) for point in best["endpoints"]],
                "double_nodes": [fraction(node) for node in best["nodes"]],
                "coefficient_rounding": f"2^-{COEFFICIENT_BITS}",
                "upward_shift": fraction(SHIFT),
            },
            f"coeffs_r0_to_r{degree}": {str(j): fraction(v) for j, v in enumerate(rounded)},
        },
        "claimed": {
            "q1_star": fraction(q),
            "p0": fraction(p0),
            "cutoff_q1_for_floor": fraction(cutoff),
        },
        "moment_generation": {
            "algorithm": (
                "exact truncated bivariate EGF over finite-field primitive 2d-th roots "
                "(d128/moments_mod.cpp), CRT plus one independent check prime"
            ),
            "reconstruction_primes": reconstruction,
            "independent_check_prime": check_prime,
            "a_priori_numerator_bound": f"C({d},{w})*{B}^m for moment m",
        },
    }
    out = directory / f"cert_d{d}_w{w}_gamma{threshold}.json"
    out.write_text(json.dumps(cert, indent=1) + "\n")
    accepted_bits = math.log2(nraw) + math.log2(p0) if p0 > 0 else float("-inf")
    print(f"{out.name}: q1={float(q):.12f} p0={float(p0):.12f} log2(N_raw*p0)={accepted_bits:.6f}")
    if F(nraw) * p0 < 2**security_bits:
        raise SystemExit(f"the certificate does not reach 2^{security_bits}")


if __name__ == "__main__":
    main()
