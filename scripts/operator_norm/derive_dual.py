#!/usr/bin/env python3
"""Rebuild a certificate's dual polynomial from its recorded nodes, in exact arithmetic.

usage: derive_dual.py CERT.json

check_cert.py does not need this: it proves Q > 0 on [0, B] and Q > 1 on the tail directly.
This script shows where the coefficients come from, with no floating point. make_cert.py used
floating point for one step only, to choose the nodes, and the certificate records them as
rationals in dual_poly.interpolation. From them this script recomputes, in rationals:

  1. the Hermite interpolant Q* with Q*(x) = 0, Q*'(x) = 0 at each node x < t, Q*(t) = 1,
     Q*(x) = 1, Q*'(x) = 0 at each node x > t, and Q*(0) = 0, Q*(B) = 1 if listed;
  2. its coefficients in the basis T_j(2x/B - 1), each rounded to the nearest multiple of
     2^-256, with 2^-64 added to the constant term;

and passes when these equal the certificate's coefficients. It also checks the hypotheses of
the argument in make_cert.py that makes Q* a valid dual for any nodes: they are strictly
increasing, at least one lies below t, none equals t, all lie in (0, B), and their conditions
number degree + 1. Then Q* >= 0 on [0, B] and Q* >= 1 on [t, B]; rounding moves Q by at most
(degree + 1) / 2^257 on [-1, 1], less than the added 2^-64, so the certificate's Q exceeds Q*
there. That is a second proof of the two inequalities check_cert.py proves by Sturm sequences.

Steps 1 and 2 use dual_poly.py, which also built the certificate. So that a fault in its
interpolation cannot reproduce itself, the unrounded Chebyshev coefficients of step 2 are evaluated here by the
three-term recurrence, without dual_poly.py, at every point the conditions above name: the
value and, at each node, the slope must be exactly those conditions. A polynomial of degree
at most `degree` meeting degree + 1 Hermite conditions at distinct points is unique, so this
pins it to Q* whatever produced it.
"""
import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path

from dual_poly import (
    COEFFICIENT_BITS,
    SHIFT,
    chebyshev_coefficients,
    hermite_interpolant,
    interpolation_conditions,
    round_and_shift,
)


def value_and_slope(coefficients, x, B):
    """S(x) and S'(x) for S(x) = sum_j c_j T_j(z), z = 2x/B - 1 = N/M. With a common
    denominator L, a_j = L c_j, U_j = M^j T_j(z) and V_j = M^(j-1) T'_j(z) are integers:
    U_{j+1} = 2N U_j - M^2 U_{j-1} from T_{j+1} = 2z T_j - T_{j-1}, and its derivative in z,
    V_{j+1} = 2U_j + 2N V_j - M^2 V_{j-1}. Then L M^n S(x) = sum_j a_j U_j M^(n-j) and
    L M^(n-1) dS/dz = sum_j a_j V_j M^(n-j)."""
    z = 2 * F(x) / B - 1
    N, M = z.numerator, z.denominator
    L = math.lcm(*(coefficient.denominator for coefficient in coefficients))
    n = len(coefficients) - 1
    u_j, u_next, v_j, v_next = 1, N, 0, 1
    value, slope = 0, 0
    for j, coefficient in enumerate(coefficients):
        if j > 0:
            u_j, u_next = u_next, 2 * N * u_next - M * M * u_j
            v_j, v_next = v_next, 2 * u_j + 2 * N * v_next - M * M * v_j
        scale = coefficient.numerator * (L // coefficient.denominator) * M ** (n - j)
        value += scale * u_j
        slope += scale * v_j
    return F(value, L * M**n), F(2 * slope, B * L * M ** max(n - 1, 0))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    cert = json.loads(Path(sys.argv[1]).read_text())
    B = cert["params"]["support_cap_B"]
    t = F(cert["fixed_point_containment"]["certified_tail_start_sq"])
    dual = cert["dual_poly"]
    degree = dual["degree"]
    if "interpolation" not in dual:
        raise SystemExit("the certificate records no interpolation nodes; check_cert.py checks "
                         "its dual directly")
    interpolation = dual["interpolation"]
    nodes = [F(node) for node in interpolation["double_nodes"]]
    endpoints = [int(point) for point in interpolation["simple_endpoint_conditions"]]
    claimed = [F(dual[f"coeffs_r0_to_r{degree}"][str(j)]) for j in range(degree + 1)]
    ok = True

    def check(name, condition):
        nonlocal ok
        ok &= condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}")

    check("nodes are strictly increasing, in (0, B), and t is not a node",
          all(a < b for a, b in zip(nodes, nodes[1:]))
          and 0 < nodes[0] and nodes[-1] < B and t not in nodes)
    check("at least one node lies below t", nodes[0] < t)
    check("simple endpoint conditions are a subset of {0, B}",
          len(set(endpoints)) == len(endpoints) and set(endpoints) <= {0, B})
    check("the conditions determine a polynomial of the certificate's degree",
          2 * len(nodes) + 1 + len(endpoints) == degree + 1)
    check("recorded rounding and shift are the ones applied here",
          interpolation["coefficient_rounding"] == f"2^-{COEFFICIENT_BITS}"
          and F(interpolation["upward_shift"]) == SHIFT)
    unrounded = chebyshev_coefficients(
        hermite_interpolant(interpolation_conditions(nodes, t, B, endpoints)), B
    )
    conditions = [(node, F(0) if node < t else F(1), True) for node in nodes]
    conditions += [(t, F(1), False)]
    conditions += [(F(0), F(0), False)] * (0 in endpoints)
    conditions += [(F(B), F(1), False)] * (B in endpoints)
    met = len(unrounded) <= degree + 1
    for point, target, flat in conditions:
        value, slope = value_and_slope(unrounded, point, B)
        met &= value == target and (not flat or slope == 0)
    check(f"the unrounded interpolant meets all {degree + 1} conditions exactly", ok and met)
    check(f"the {degree + 1} coefficients equal the rounded, shifted interpolant",
          ok and round_and_shift(unrounded) == claimed)
    print(f"RESULT: {'DERIVATION REPRODUCED' if ok else 'FAILURE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
