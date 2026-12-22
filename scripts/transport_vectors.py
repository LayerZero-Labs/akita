#!/usr/bin/env python3
"""Regenerate the transport move and line-balance vectors with mpmath.

See scripts/transport_constants.py for the fixed-point transport constants.
"""

from pathlib import Path
from random import Random

from mpmath import mp

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "crates/akita-zk-prover/src/gaussian/transport/steps/vectors.txt"
)


def cases():
    # These cases include both integer and residue-lattice halfway points.
    for r in range(4):
        for sigma, gram, twice_peak in ((4, 0, 1), (16, 16, -3), (24172, 1001, 4 + 2 * r)):
            h = sigma**2 + 16 * gram
            for delta in (-1, 0, 1):
                yield sigma, h, delta - (twice_peak * h // 2), r
        yield 8, 128, 0, r
    rng = Random(0xBC71)
    for _ in range(32):
        sigma = rng.randrange(4, 2**20)
        h = sigma**2 + 16 * rng.randint(0, sigma**2 // 16)
        yield sigma, h, rng.randint(-16 * h, 16 * h), rng.randrange(4)


def vectors():
    # Evaluate the original, unscaled sums and subtract the two negative
    # tails even when large. For |n/h| <= 16 the largest term is <= exp(16).
    # All omitted terms are at least 177 from the peak.
    mp.dps = 130
    m = mp.mpf(1099739136083) / 2**40
    dummy_m = mp.mpf(1099511639543) / 2**40

    def sums(sigma, h, n, residue):
        def w(t):
            return mp.exp(-mp.mpf(h * t**2 + 2 * n * t) / (32 * sigma**2))

        omega = [w(4 * i + residue) for i in range(-48, 49)]
        return mp.fsum(omega), mp.fsum(omega[:48])

    theta = [sums(1, 1, 0, r)[0] for r in range(4)]
    for sigma, h, n, r in cases():
        a, a_neg = sums(sigma, h, n, 0)
        b, b_neg = sums(sigma, h, n, r)
        ratio = b / a
        minus = (b_neg - ratio * a_neg) / m
        keep = ratio / m
        dummy = theta[0] / (dummy_m * theta[r])

        # Normalize the continuous maximum to one on this toy line.
        def mass(t):
            return mp.exp(-mp.mpf((h * t + n) ** 2) / (32 * sigma**2 * h))

        values = minus, keep - minus, keep, dummy, mass(0), mass(4), mass(r) / m
        limbs = (f"{int(mp.nint(x * 2**192)):064x}" for x in values)
        yield " ".join([str(sigma), str(h), str(n), str(r), *limbs])


if __name__ == "__main__":
    OUTPUT.write_text("\n".join(vectors()) + "\n", encoding="ascii")
