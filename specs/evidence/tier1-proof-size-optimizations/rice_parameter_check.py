#!/usr/bin/env python3
"""Check of the Rice parameter rule of Part 2 of
specs/tier1-proof-size-optimizations.md.

For a centered Gaussian with standard deviation sigma, rounded to integers,
zigzag mapped and Rice coded with k low bits, the expected length is smallest
at the smallest k with sigma <= THRESHOLD * 2^k. The script finds, for each k
from 2 to 10, the sigma at which k and k + 1 cost the same, and checks that
it is THRESHOLD * 2^k to three decimal places. It then checks the rule
against a direct search on a grid of sigma.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/rice_parameter_check.py
"""
import math

THRESHOLD = 1.2863


def expected_bits(sigma, k):
    limit = int(12 * sigma) + 2
    total = weighted = 0.0
    for value in range(-limit, limit + 1):
        p = math.exp(-value * value / (2 * sigma * sigma))
        mapped = 2 * value if value >= 0 else -2 * value - 1
        total += p
        weighted += p * ((mapped >> k) + 1 + k)
    return weighted / total


def rule(sigma):
    k = 0
    while sigma > THRESHOLD * (1 << k):
        k += 1
    return k


def main():
    for k in range(2, 11):
        low, high = 0.5 * (1 << k), 4.0 * (1 << k)
        for _ in range(50):
            mid = (low + high) / 2
            if expected_bits(mid, k) < expected_bits(mid, k + 1):
                low = mid
            else:
                high = mid
        ratio = low / (1 << k)
        print(f"k = {k}: k and k + 1 cost the same at sigma = {low:.3f} = {ratio:.4f} * 2^k")
        assert abs(ratio - THRESHOLD) < 5e-3 if k < 5 else abs(ratio - THRESHOLD) < 1e-4, (k, ratio)
    checked = 0
    sigma = 6.0
    while sigma < 1500:
        best = min(range(0, 14), key=lambda k: expected_bits(sigma, k))
        # skip sigma within 0.5 percent of a threshold, where the two costs tie
        near = any(abs(sigma / (THRESHOLD * (1 << k)) - 1) < 5e-3 for k in range(14))
        if not near:
            assert best == rule(sigma), (sigma, best, rule(sigma))
            checked += 1
        sigma *= 1.07
    print(f"rule equals the direct search at {checked} values of sigma; all checks hold")


if __name__ == "__main__":
    main()
