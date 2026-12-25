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
"""
import json
import sys
from fractions import Fraction as F
from pathlib import Path

from dual_poly import COEFFICIENT_BITS, SHIFT, dual_coefficients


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
    check(f"the {degree + 1} coefficients equal the rounded, shifted interpolant",
          ok and dual_coefficients(nodes, t, B, endpoints) == claimed)
    print(f"RESULT: {'DERIVATION REPRODUCED' if ok else 'FAILURE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
