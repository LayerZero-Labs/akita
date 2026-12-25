#!/usr/bin/env python3
"""Exact checker for the scalar Laplace constant of a fresh ternary core.

usage: scalar_bound.py [T_NUM/T_DEN K_NUM/K_DEN]     (default 25123/10000 681/1250)

Statement. For G ~ N(0, 1) and 0 < w <= 1 let

    h_t(w) = E |cos(sqrt(t w / 2) G)|^(2 / w).

ALL CHECKS PASS proves sup_{0 < w <= 1} h_t(w) <= K. With this constant, Aerie's Lemma A.2
(ePrint 2026/2501, stated for every t > 0) gives, for a fresh c-row core A with independent
entries of law (1/4, 1/2, 1/4) on {-1, 0, 1} and every nonzero real matrix X,

    Pr[ ||A X||^2 <= u ||X||^2 ]  <=  min(1, K^c e^(t u)),

which is the comparison law Z_c that topology_bound.py feeds into Whiteout's Lemma B.1.
Aerie's Lemma A.3 proves the case t = 3, K = 21/40 by the same method; this checker accepts
that pair too.

Argument. Put x = 1/w >= 1 and H(x) = h_t(1/x). Each step names the check that supplies it.

 1. Fourier series. |cos u|^(2x) = a0(x) (1 + 2 sum_{k>=1} r_k(x) cos(2 k u)) with
    r_k(x) = prod_{j=1..k} (x - j + 1)/(x + j), |r_k| <= 1, and E cos(2 k s G) = e^(-2 k^2 s^2).
    With s^2 = t / (2 x): H(x) = a0(x) (1 + 2 sum_k r_k(x) e^(-t k^2 / x)). This is Aerie's
    expansion with 3 replaced by t; the series is absolutely summable.
 2. Upper bound at a rational point a (`H_upper`). a0(y) = Gamma(y + 1/2) / (sqrt(pi)
    Gamma(y + 1)) satisfies a0(y) = a0(y + 1) (2y + 2)/(2y + 1), and log-convexity of Gamma
    gives a0(y) <= (pi y)^(-1/2). Shifting by SHIFT steps bounds a0(a). Terms with r_k <= 0
    are dropped, terms k < k0 use upper bounds on e^(-t k^2 / a), and the tail k >= k0 is at
    most 2 e^(-t k0^2 / a) / (1 - e^(-t k0 / a)), where k0 is the least integer with
    t k0^2 / a >= TAIL_EXPONENT.
 3. Monotone step. Substituting u = sqrt(t / (2x)) g gives H(x) = sqrt(x / (pi t))
    int |cos u|^(2x) e^(-x u^2 / t) du, whose integrand is nonincreasing in x, so
    H(x) <= sqrt(b / a) H(a) for 1 <= a <= x <= b. The checker covers [1, X_TAIL] by
    intervals [a, b] with (b / a) H_upper(a)^2 <= K^2 ("interval").
 4. Tail x >= X_TAIL. On |U| < pi/2 with U = sqrt(t / (2x)) G, log cos U <= -U^2 / 2, so
    |cos U|^(2x) <= e^(-t G^2 / 2), whose mean is (1 + t)^(-1/2); off it the integrand is at
    most 1, and Pr[|G| >= alpha] <= sqrt(2 / pi) e^(-alpha^2 / 2) / alpha with
    alpha = pi sqrt(x / (2t)). The bound decreases in x, so its value at X_TAIL suffices
    ("tail").

Every load-bearing value is an exact rational or a dyadic rational rounded in the safe
direction: pi is bounded below by a decimal fraction, e^x (x >= 0) below by a Taylor partial sum,
so e^-x above by its reciprocal, and square roots by integer square roots. Only the printed
summaries are rounded.
"""
import math
import sys
from fractions import Fraction as F

PRECISION = 192
PI_LOW = F(3141592653589793, 10**15)
SHIFT = 4096
TAIL_EXPONENT = 64
X_TAIL = F(4)
GRID = 1 << 24
MAX_INTERVALS = 1 << 16


class CertificateError(Exception):
    """A load-bearing inequality of the certificate failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CertificateError(message)


def round_up(x: F) -> F:
    return F(-((-x.numerator << PRECISION) // x.denominator), 1 << PRECISION)


def round_down(x: F) -> F:
    return F((x.numerator << PRECISION) // x.denominator, 1 << PRECISION)


def exp_lower(x: F) -> F:
    """A lower bound on e^x for x >= 0: a Taylor partial sum."""
    require(x >= 0, f"exp_lower needs x >= 0, got {float(x)}")
    total = term = F(1)
    k = 1
    while True:
        term = round_down(term * x / k)
        total += term
        if k > 2 * x + 8 and term < F(1, 1 << PRECISION):
            return total
        k += 1


def exp_neg_upper(x: F) -> F:
    return round_up(1 / exp_lower(x))


def sqrt_upper(v: F) -> F:
    scale = 1 << PRECISION
    r = F(math.isqrt(v.numerator * scale * scale // v.denominator) + 1, scale)
    require(r * r >= v, "sqrt_upper is below the square root")
    return r


def sqrt_lower(v: F) -> F:
    scale = 1 << PRECISION
    r = F(math.isqrt(v.numerator * scale * scale // v.denominator), scale)
    require(r * r <= v, "sqrt_lower is above the square root")
    return r


def a0_upper(y: F) -> F:
    """Upper bound on a0(y) = (1/pi) int_0^pi |cos u|^(2y) du for y >= 1."""
    product = F(1)
    for j in range(SHIFT):
        product = round_up(product * (2 * y + 2 * j + 2) / (2 * y + 2 * j + 1))
    return round_up(product * sqrt_upper(1 / (PI_LOW * (y + SHIFT))))


def H_upper(t: F, a: F) -> F:
    """Upper bound on H(a) = h_t(1/a) for rational a >= 1."""
    require(a >= 1, f"H_upper needs a >= 1, got {float(a)}")
    k0 = 1
    while t * k0 * k0 < TAIL_EXPONENT * a:
        k0 += 1
    series = F(0)
    ratio = F(1)
    for k in range(1, k0):
        ratio *= (a - k + 1) / (a + k)
        if ratio > 0:
            series += ratio * exp_neg_upper(t * k * k / a)
    tail = exp_neg_upper(t * k0 * k0 / a) / (1 - exp_neg_upper(t * k0 / a))
    return round_up(a0_upper(a) * (1 + 2 * round_up(series) + 2 * round_up(tail)))


def tail_bound(t: F) -> F:
    """Upper bound on sup_{x >= X_TAIL} H(x) (step 4)."""
    alpha = PI_LOW * sqrt_lower(X_TAIL / (2 * t))
    gaussian = sqrt_upper(1 / (1 + t))
    mills = sqrt_upper(2 / PI_LOW) * exp_neg_upper(alpha * alpha / 2) / alpha
    return round_up(gaussian + mills)


def certify(t: F, K: F) -> list[tuple[F, F, F]]:
    """Return the interval cover of step 3, or raise CertificateError if K is not certified."""
    tail = tail_bound(t)
    require(tail <= K, f"tail bound {float(tail):.6f} exceeds K")
    intervals = []
    a = F(1)
    while a < X_TAIL:
        require(len(intervals) < MAX_INTERVALS, f"more than {MAX_INTERVALS} intervals")
        h = H_upper(t, a)
        room = K * K / (h * h)
        require(room > 1, f"H({float(a):.6f}) <= {float(h):.8f} is not below K")
        b = min(X_TAIL, F(math.floor(a * room * GRID), GRID))
        require(b > a, f"no progress at {float(a):.6f}")
        require((b / a) * h * h <= K * K, f"interval [{float(a):.6f}, {float(b):.6f}] fails")
        intervals.append((a, b, h))
        a = b
    return intervals


def parse(text: str) -> F:
    num, _, den = text.partition("/")
    return F(int(num), int(den or 1))


def main() -> int:
    t, K = (parse(sys.argv[1]), parse(sys.argv[2])) if len(sys.argv) == 3 else (
        F(25123, 10000), F(681, 1250))
    try:
        intervals = certify(t, K)
    except CertificateError as error:
        print(f"CERTIFICATE FAILED: {error}", file=sys.stderr)
        return 1
    peak = max(h for _, _, h in intervals)
    print(f"t = {t}, K = {K}")
    print(f"interval: {len(intervals)} intervals cover [1, {X_TAIL}]; largest H upper bound "
          f"{float(peak):.8f} at the left end, closed form (1 + e^-t)/2 = "
          f"{(1 + math.exp(-float(t))) / 2:.8f}")
    print(f"tail: sup over x >= {X_TAIL} is at most {float(tail_bound(t)):.8f}")
    print(f"ALL CHECKS PASS: sup_(0 < w <= 1) h_t(w) <= {K}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
