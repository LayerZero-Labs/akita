#!/usr/bin/env python3
"""Exhaustive check of the stride gadget of Part 4 of
specs/tier1-proof-size-optimizations.md.

For every basis b in {4, 8, 16}, digit count d in {2, 3} and stride g in
[1, b^(d-1)], with weights (1, b, ..., b^(d-2), g) and every digit in
[-b/2, b/2 - 1], it checks that

  1. the set of representable values is exactly the interval
     [-(b/2) * (S + g), (b/2 - 1) * (S + g)], S = 1 + b + ... + b^(d-2);
  2. the diameter of that interval is (b^(d-1) - 1) + (b - 1) * g, which is
     b^d - 1 at g = b^(d-1);
  3. the decomposition procedure of the spec returns digits in range that
     recompose to the input, for every value of the interval;
  4. the stride chosen for a cap t is the smallest one whose positive reach
     is at least t;
  5. at g = b^(d-1) the decomposition is the balanced base-b decomposition
     by successive division, which is what `main` computes;
  6. the example of the spec (b = 4, two digits, stride 1): the digits of
     every value of the reach, and that the low digit takes every value of
     its range, where a window of g values would hold one;
  7. the correction step is needed: at b = 4, three digits, stride 15 and
     z = 6 the rounded quotient is 0 and leaves the remainder 6, above the
     positive reach 5 of the low digits; the correction gives the top digit
     1 and the remainder -9;
  8. the digit moments of a reduced stride, as the spec defines them: the
     rounded-normal mass of each value of the reach, normalized over the
     reach, and the second moment of each digit of the corrected
     decomposition by an exhaustive sum. The check is the identity
     sum_z p(z) z^2 = sum_{i,j} w_i w_j E[x_i x_j] for the weights w, on
     every (b, d, g) above and three standard deviations.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/stride_gadget_check.py
"""
import itertools
import math


def decompose(z, b, d, g):
    """Digits (low to high) of z under weights (1, b, ..., b^(d-2), g)."""
    half = b // 2
    series = (b ** (d - 1) - 1) // (b - 1)
    low_min, low_max = -half * series, (half - 1) * series
    # floor((z + floor(g / 2)) / g) is the nearest integer to z / g
    top = max(-half, min(half - 1, (z + g // 2) // g))
    rest = z - g * top
    if rest > low_max:
        top, rest = top + 1, rest - g
    elif rest < low_min:
        top, rest = top - 1, rest + g
    assert -half <= top < half and low_min <= rest <= low_max, (z, b, d, g)
    digits = []
    for _ in range(d - 1):
        digit = (rest + half) % b - half
        digits.append(digit)
        rest = (rest - digit) // b
    assert rest == 0
    return digits + [top]


def stride_for_cap(cap, b, d):
    half = b // 2
    series = (b ** (d - 1) - 1) // (b - 1)
    return min(b ** (d - 1), max(1, -(-cap // (half - 1)) - series))


def digit_moments(sigma, b, d, g):
    """(second moment of each digit, low to high; cross moments; second moment of z).

    The mass of the integer z is the rounded-normal mass
    Phi((z + 1/2) / sigma) - Phi((z - 1/2) / sigma), normalized over the reach.
    """
    half = b // 2
    series = (b ** (d - 1) - 1) // (b - 1)
    lo, hi = -half * (series + g), (half - 1) * (series + g)

    def cdf(x):
        return 0.5 * math.erfc(-x / (sigma * math.sqrt(2)))

    mass = {z: cdf(z + 0.5) - cdf(z - 0.5) for z in range(lo, hi + 1)}
    total = sum(mass.values())
    cross = [[0.0] * d for _ in range(d)]
    second = 0.0
    for z, weight in mass.items():
        p = weight / total
        digits = decompose(z, b, d, g)
        second += p * z * z
        for i in range(d):
            for j in range(d):
                cross[i][j] += p * digits[i] * digits[j]
    return [cross[i][i] for i in range(d)], cross, second


def main():
    cases = 0
    for b, d in itertools.product((4, 8, 16), (2, 3)):
        half = b // 2
        series = (b ** (d - 1) - 1) // (b - 1)
        digit_range = range(-half, half)
        low = {
            sum(x * b**i for i, x in enumerate(digits))
            for digits in itertools.product(digit_range, repeat=d - 1)
        }
        assert low == set(range(-half * series, (half - 1) * series + 1))
        for g in range(1, b ** (d - 1) + 1):
            lo, hi = -half * (series + g), (half - 1) * (series + g)
            reachable = {x + g * top for x in low for top in digit_range}
            assert reachable == set(range(lo, hi + 1)), (b, d, g)
            assert hi - lo == (b ** (d - 1) - 1) + (b - 1) * g
            weights = [b**i for i in range(d - 1)] + [g]
            for z in range(lo, hi + 1):
                digits = decompose(z, b, d, g)
                assert all(x in digit_range for x in digits)
                assert sum(x * w for x, w in zip(digits, weights)) == z
            cases += 1
        assert (b ** (d - 1) - 1) + (b - 1) * b ** (d - 1) == b**d - 1
        # at the ordinary stride the digits are those of successive division
        top = b ** (d - 1)
        for z in range(-half * (series + top), (half - 1) * (series + top) + 1):
            rest, balanced = z, []
            for _ in range(d):
                digit = (rest + half) % b - half
                balanced.append(digit)
                rest = (rest - digit) // b
            assert rest == 0 and decompose(z, b, d, top) == balanced, (z, b, d)
        # the chosen stride is the smallest whose positive reach covers the cap
        top_reach = (half - 1) * (series + b ** (d - 1))
        for cap in range(1, top_reach + 1):
            g = stride_for_cap(cap, b, d)
            assert (half - 1) * (series + g) >= cap
            assert g == 1 or (half - 1) * (series + g - 1) < cap
    # the example of the spec: digits low to high
    example = {z: decompose(z, 4, 2, 1) for z in range(-4, 3)}
    assert example == {
        -4: [-2, -2], -3: [-1, -2], -2: [0, -2], -1: [0, -1], 0: [0, 0], 1: [0, 1], 2: [1, 1],
    }
    assert {digits[0] for digits in example.values()} == {-2, -1, 0, 1}
    # the correction step: digits low to high are (-1, -2, 1), remainder -9
    b, d, g, z = 4, 3, 15, 6
    series = (b ** (d - 1) - 1) // (b - 1)
    assert series == 5 and (z + g // 2) // g == 0 and z > (b // 2 - 1) * series
    assert decompose(z, b, d, g) == [-1, -2, 1] and z - g * 1 == -9
    # digit moments of a reduced stride against the exhaustive second moment of z
    moments = 0
    for b, d in itertools.product((4, 8, 16), (2, 3)):
        for g in range(1, b ** (d - 1) + 1):
            weights = [b**i for i in range(d - 1)] + [g]
            for sigma in (0.75, 2.0, 9.0):
                per_digit, cross, second = digit_moments(sigma, b, d, g)
                recomposed = sum(weights[i] * weights[j] * cross[i][j] for i in range(d) for j in range(d))
                assert abs(recomposed - second) <= 1e-9 * max(1.0, second), (b, d, g, sigma)
                assert all(0 <= m <= (b // 2) ** 2 for m in per_digit)
                moments += 1
    print(f"{cases} (b, d, g) triples checked; {moments} digit-moment sums checked; all checks hold")


if __name__ == "__main__":
    main()
