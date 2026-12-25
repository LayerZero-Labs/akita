#!/usr/bin/env python3
"""Exact checker for accepted-support certificates of signed-unit fixed-weight shells.

usage: check_cert.py CERT.json

Statement. Let S be the set of c in Z[x]/(x^d + 1) with exactly w nonzero coefficients, each
+1 or -1, so that |S| = N_raw = C(d, w) 2^w, and let Gamma(c) be the largest |c(zeta)| over the
odd 2d-th roots of unity zeta. With the certificate's runtime threshold T, margin h and q
fractional bits, and tau = T - h / 2^q, ALL CHECKS PASS proves

    #{c in S : Gamma(c) < tau}  >=  N_raw * p0  >=  2^lambda_bits,

provided the files moments_<prime>.txt next to the certificate are outputs of
d128/moments_mod.cpp. Every step uses integer or rational arithmetic; only the printed
summaries are rounded. The runtime predicate accepts every c with Gamma(c) < tau when its root
table has error at most eps units and h^2 > 8 (w eps)^2; the Rust table checks both when it is
built (`strict_threshold_contains_shrunken_subset`), so the runtime accepted set is at least as
large.

Argument. Each step names the check line that supplies it.

 1. Moments. X = |c(zeta)|^2 at one primitive 2d-th root zeta, c uniform on S, and
    M_m = E[X^m]. Since 0 <= X <= ||c||_1^2 = B = w^2, C(d, w) M_m lies in [0, C(d, w) B^m];
    the listed values are integers in that range ("moment numerators"). They agree with the
    generator modulo every listed prime ("all moments match"), and the reconstruction primes
    are distinct primes whose product exceeds C(d, w) B^degree ("moduli", "reconstruction
    modulus"). By the Chinese remainder theorem the listed moments are the generator's.
    M0, M1 and M2 are also compared with closed forms.
 2. Every frequency has the law of X. For odd j, c -> c(x^j) permutes S (positions are
    permuted and some signs flipped) and maps |c(zeta)| to |c(zeta^j)|; the odd j reach every
    odd 2d-th root from any other. So each of the d/2 conjugacy-distinct frequencies X_k has
    the law of X. This step is mathematics; nothing is checked.
 3. Marginal tail. Q(x) = sum_j r_j T_j(2x/B - 1). If Q >= 0 on [0, B] and Q >= 1 on [t, B],
    with t = tau^2, then 1[X >= t] <= Q(X) on [0, B], so Pr[X >= t] <= E[Q(X)] = q, an exact
    linear combination of the moments ("claimed marginal tail bound"). Both inequalities are
    proved strictly in z = 2x/B - 1 by Sturm's theorem: Q is positive at both ends of [-1, 1]
    and has no root in between, and so is Q - 1 on [2t/B - 1, 1] ("Q>0", "Q-1>0").
 4. Union bound. Gamma(c) >= tau exactly when X_k >= t for some k < d/2, so
    Pr[Gamma(c) < tau] >= 1 - (d/2) q = p0 ("claimed acceptance floor").
 5. Count. #{c in S : Gamma(c) < tau} >= N_raw p0, and N_raw p0 >= 2^lambda_bits is an exact
    comparison ("accepted support is at least").

The margin h is recomputed as the least integer with h^2 > 8 (w eps)^2 under the table
contract q = 48, eps = 4 ("fixed-point margin"). The Hankel and localizing matrices are checked
positive definite only to catch a corrupted moment list; no step above uses them.

Relation to d128/check_cert.py. This is that checker with the ring dimension, weight, dual
degree, threshold and support floor read from the certificate instead of written into the
checker, and it accepts d128/cert_d128_w31_gamma13.json unchanged. It adds the checks that
make step 1 a proof (integrality, the numerator range, primality and the modulus bound) and
the closed form of M2; it computes the Sturm sequence over the integers, which gives the same
sequence up to positive factors; it does not offer the optional Bernstein replay.
"""
import json
import math
import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path


def chebyshev_monomials(n):
    polys = [[F(1)], [F(0), F(1)]]
    for degree in range(2, n + 1):
        current = [F(0)] * (degree + 1)
        for i, coefficient in enumerate(polys[degree - 1]):
            current[i + 1] += 2 * coefficient
        for i, coefficient in enumerate(polys[degree - 2]):
            current[i] -= coefficient
        polys.append(current)
    return polys


def trim(polynomial):
    while polynomial and polynomial[-1] == 0:
        polynomial.pop()
    return polynomial


def primitive_part(polynomial):
    """The coprime integer coefficients of a positive multiple of a rational polynomial."""
    denominator = math.lcm(*(F(coefficient).denominator for coefficient in polynomial))
    integers = [int(coefficient * denominator) for coefficient in polynomial]
    content = math.gcd(*integers)
    return [coefficient // content for coefficient in integers]


def scaled_remainder(dividend, divisor):
    """A positive integer multiple of `dividend mod divisor`, for integer polynomials."""
    remainder = dividend[:]
    lead = divisor[-1]
    while len(remainder) >= len(divisor):
        top = remainder[-1]
        common = math.gcd(top, lead)
        # scale * top == factor * lead with scale > 0, so the leading term cancels exactly.
        scale = abs(lead) // common
        factor = top // common if lead > 0 else -(top // common)
        shift = len(remainder) - len(divisor)
        remainder = [scale * coefficient for coefficient in remainder]
        for i, coefficient in enumerate(divisor):
            remainder[i + shift] -= factor * coefficient
        trim(remainder)
    return remainder


def sturm_sequence(polynomial):
    """The Sturm sequence of a rational polynomial, each member up to a positive factor."""
    derivative = [i * polynomial[i] for i in range(1, len(polynomial))]
    sequence = [primitive_part(trim(polynomial[:])), primitive_part(trim(derivative))]
    while True:
        remainder = scaled_remainder(sequence[-2], sequence[-1])
        if not remainder:
            return sequence
        sequence.append(primitive_part([-coefficient for coefficient in remainder]))


def evaluate(polynomial, point):
    value = F(0)
    for coefficient in reversed(polynomial):
        value = value * point + coefficient
    return value


def sign_variations(sequence, point):
    signs = []
    for polynomial in sequence:
        value = evaluate(polynomial, point)
        if value != 0:
            signs.append(value > 0)
    return sum(left != right for left, right in zip(signs, signs[1:]))


def strictly_positive_on_interval(polynomial, lo, hi):
    """Whether the polynomial is positive on [lo, hi]: positive at both ends and, by Sturm's
    theorem, without a root in (lo, hi]."""
    if evaluate(polynomial, lo) <= 0 or evaluate(polynomial, hi) <= 0:
        return False, None
    sequence = sturm_sequence(polynomial)
    root_count = sign_variations(sequence, lo) - sign_variations(sequence, hi)
    return root_count == 0, root_count


def positive_definite(matrix):
    work = [row[:] for row in matrix]
    pivots = []
    for k in range(len(work)):
        pivot = work[k][k]
        pivots.append(pivot)
        if pivot <= 0:
            return False, pivot
        for i in range(k + 1, len(work)):
            factor = work[i][k] / pivot
            for j in range(k, len(work)):
                work[i][j] -= factor * work[k][j]
    return True, min(pivots)


def is_prime(n):
    """Miller-Rabin with the first thirteen prime bases. By Sorenson and Webster, "Strong
    pseudoprimes to twelve prime bases", Math. Comp. 86 (2017), no composite below
    psi_13 = 3317044064679887385961981 passes them all, so below that bound the test is a
    proof; larger n are reported composite."""
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    if n < 2 or n >= 3317044064679887385961981:
        return False
    for p in bases:
        if n % p == 0:
            return n == p
    odd, twos = n - 1, 0
    while odd % 2 == 0:
        odd //= 2
        twos += 1
    for a in bases:
        x = pow(a, odd, n)
        if x in (1, n - 1):
            continue
        for _ in range(twos - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def log2_fraction(value):
    return math.log2(value.numerator) - math.log2(value.denominator)


def load_residues(path):
    return {
        int(line.split()[0]): int(line.split()[1])
        for line in path.read_text().splitlines()[1:]
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    cert_path = Path(sys.argv[1])
    cert = json.loads(cert_path.read_text())
    params = cert["params"]
    d = params["d"]
    w = params["w_nonzero"]
    B = params["support_cap_B"]
    nominal_gamma = params["nominal_Gamma"]
    nfreq = params["num_distinct_freqs"]
    security_bits = params["lambda_bits"]
    degree = cert["dual_poly"]["degree"]
    moments = {int(k): F(v) for k, v in cert[f"moments_M0_to_M{degree}"].items()}
    rational = {
        int(k): F(v) for k, v in cert["dual_poly"][f"coeffs_r0_to_r{degree}"].items()
    }
    ok = True

    def check(name, condition, detail=""):
        nonlocal ok
        ok &= condition
        print(f"[{'PASS' if condition else 'FAIL'}] {name}{': ' + detail if detail else ''}")

    check("signed-unit shell in a power-of-two ring",
          d >= 4 and d & (d - 1) == 0 and 2 <= w <= d
          and params["a_mag1"] == w and params["b_mag2"] == 0 and params["l1_norm"] == w)
    nraw = comb(d, w) * 2**w
    check("B=l1^2", B == w * w)
    check("d/2 conjugacy-distinct odd frequencies", nfreq == d // 2)
    check("raw support", str(nraw) == cert["N_raw"])
    check("even dual degree with every moment and coefficient present",
          degree >= 2 and degree % 2 == 0
          and sorted(moments) == sorted(rational) == list(range(degree + 1)))
    # E[X^2] over uniform positions and signs: the terms pair up as (i=j, k=l), (i=l, j=k)
    # and (i=k, j=l), and the last sums zeta^(2(i-j)) over i != j, which is -d.
    check("M0=1, M1=w and M2=2w^2-w-w(w-1)/(d-1)",
          moments[0] == 1 and moments[1] == w
          and moments[2] == 2 * w * w - w - F(w * (w - 1), d - 1))

    containment = cert["fixed_point_containment"]
    fixed_point_q = containment["fractional_bits"]
    eps = containment["root_coordinate_error_units"]
    runtime_threshold = containment["runtime_strict_threshold"]
    r_error = w * eps
    squared_error = 8 * r_error * r_error
    margin = math.isqrt(squared_error)
    if margin * margin <= squared_error:
        margin += 1
    scale = 1 << fixed_point_q
    true_norm_upper = F(runtime_threshold * scale - margin, scale)
    tail_start_sq = true_norm_upper * true_norm_upper
    check("runtime table contract uses q=48 and root error bound eps=4",
          fixed_point_q == 48 and eps == 4)
    check("runtime threshold matches the nominal dual threshold",
          isinstance(runtime_threshold, int) and 0 < runtime_threshold == nominal_gamma)
    check("fixed-point margin is the least strict integer upper bound",
          containment["rounding_margin_units"] == margin
          and margin * margin > squared_error
          and (margin - 1) * (margin - 1) <= squared_error,
          f"h={margin}, 8r^2={squared_error}")
    check("certified true-norm upper bound matches fixed-point containment",
          F(containment["certified_true_norm_upper_bound"]) == true_norm_upper,
          str(true_norm_upper))
    check("certified spectral tail start is the square of that bound",
          F(containment["certified_tail_start_sq"]) == tail_start_sq
          and 0 < tail_start_sq < B,
          str(tail_start_sq))

    support_count = comb(d, w)
    generation = cert["moment_generation"]
    reconstruction_primes = generation["reconstruction_primes"]
    primes = reconstruction_primes + [generation["independent_check_prime"]]
    numerators = [moments[m] * support_count for m in range(degree + 1)]
    integral = all(value.denominator == 1 for value in numerators)
    numerators = [value.numerator for value in numerators]
    check("moment numerators are integers within the a priori bound C(d,w)*B^m",
          integral and all(0 <= value <= support_count * B**m
                           for m, value in enumerate(numerators)))
    check("moduli are distinct primes congruent to 1 modulo 2d",
          len(set(primes)) == len(primes)
          and all(is_prime(prime) and prime % (2 * d) == 1 for prime in primes))
    modulus = math.prod(reconstruction_primes)
    bound = support_count * B**degree
    check("reconstruction modulus exceeds the a priori numerator bound", modulus > bound,
          f"{modulus.bit_length()} bits > {bound.bit_length()} bits")
    residue_checks = True
    for prime in primes:
        path = cert_path.parent / f"moments_{prime}.txt"
        if not path.exists():
            residue_checks = False
            break
        residues = load_residues(path)
        residue_checks &= all(
            m in residues and value % prime == residues[m] for m, value in enumerate(numerators)
        )
    check(f"all moments match the {len(primes)} modular generator outputs",
          integral and residue_checks)

    half = degree // 2
    matrices = [
        [[moments[i + j] for j in range(half + 1)] for i in range(half + 1)],
        [[moments[i + j + 1] for j in range(half)] for i in range(half)],
        [[B * moments[i + j] - moments[i + j + 1] for j in range(half)] for i in range(half)],
    ]
    for label, matrix in zip(["Hankel", "x localizer", "B-x localizer"], matrices):
        is_pd, minimum_pivot = positive_definite(matrix)
        check(f"moment admissibility {label}", is_pd,
              f"minimum LDL pivot 2^{log2_fraction(minimum_pivot):.1f}" if is_pd else "")

    chebyshev = chebyshev_monomials(degree)
    ez = [
        sum(comb(k, j) * F(2, B) ** j * (-1) ** (k - j) * moments[j] for j in range(k + 1))
        for k in range(degree + 1)
    ]
    expected_chebyshev = [
        sum(chebyshev[j][k] * ez[k] for k in range(len(chebyshev[j])))
        for j in range(degree + 1)
    ]
    q = sum(rational[j] * expected_chebyshev[j] for j in range(degree + 1))
    p0 = 1 - nfreq * q
    check("claimed marginal tail bound", q == F(cert["claimed"]["q1_star"]), f"q={float(q):.15f}")
    check("claimed acceptance floor", p0 == F(cert["claimed"]["p0"]), f"p0={float(p0):.15f}")

    z_coefficients = [F(0)] * (degree + 1)
    for j in range(degree + 1):
        for i, coefficient in enumerate(chebyshev[j]):
            z_coefficients[i] += rational[j] * coefficient
    positive, root_count = strictly_positive_on_interval(z_coefficients, F(-1), F(1))
    check("Q>0 exact Sturm certificate on [-1,1]", positive, f"roots={root_count}")
    z_minus_one = z_coefficients[:]
    z_minus_one[0] -= 1
    threshold_z = F(2, B) * tail_start_sq - 1
    positive, root_count = strictly_positive_on_interval(z_minus_one, threshold_z, F(1))
    check("Q-1>0 exact Sturm certificate on the tail", positive, f"roots={root_count}")

    cutoff = F(1, nfreq) * (1 - F(2**security_bits, nraw))
    check("q below exact support-floor cutoff", q < cutoff, f"{float(q):.9f} < {float(cutoff):.9f}")
    check(f"accepted support is at least 2^{security_bits}",
          p0 > 0 and F(nraw) * p0 >= 2**security_bits)
    print(f"RESULT: {'ALL CHECKS PASS' if ok else 'FAILURE'}")
    if p0 > 0:
        print(f"Pr[Gamma(c)<{true_norm_upper}] >= {float(p0):.12f}")
        print(f"log2(N_raw*p0) = {math.log2(nraw) + log2_fraction(p0):.12f}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
