#!/usr/bin/env python3
"""Numeric checks of the constants in Part 2 of
specs/tier1-proof-size-optimizations.md.

These are checks of arithmetic, not of the extraction argument. The script
checks

  1. the centering identity: for s vectors a_1..a_s, the mean over unordered
     pairs of ||a_j - a_k||^2 equals k_s * (mean ||a_j||^2 - ||mean a||^2),
     with k_s = 2 s / (s - 1);
  2. 2 * sqrt(k_4 * k_4) = 16 / 3;
  3. the triangle constant I_t = sqrt(27 (t - 1) / (2 (t - 2))) is at most
     4 t / (t - 1) for 4 <= t <= 1000, and I_4 = 4.5;
  4. three vectors of norm at most Z have squared pairwise distances that sum
     to at most 9 Z^2;
  5. sqrt(k_49) * (2 + sqrt(3)) <= 16 / 3;
  6. max(I_9, (18 / 8) * sqrt(3)) = 3.928 to three decimals, and its square
     is at most 1543 / 100;
  7. the three policy values order the bound: 1543/100 < 256/9 < 64, and
     the squared bound shrinks by 1.17 and 2.05 bits.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/extraction_constants_check.py
"""
import itertools
import math
import random


def k(s):
    return 2 * s / (s - 1)


def fold_nonce(set_bits, loss, security_bits=128, slack_bits=7):
    """Target, nonce width and largest LEB128 nonce length of a fold entry.

    The target is the least b with 2^set_bits * 2^b >= loss * 2^security_bits
    (`grind_bits_for_loss`), the nonce has b + 7 bits (`pow_nonce_bits`), and
    its LEB128 encoding has at most ceil(bits / 7) bytes (`nonce_max_bytes`).
    """
    target = 0
    while (1 << (set_bits + target)) < (loss << security_bits):
        target += 1
    nonce = target + slack_bits if target else 0
    return target, nonce, -(-nonce // 7)


def main():
    rng = random.Random(7)
    for s in (2, 3, 4, 9, 49):
        vectors = [[rng.gauss(0, 1) for _ in range(12)] for _ in range(s)]
        pairs = list(itertools.combinations(vectors, 2))
        lhs = sum(sum((x - y) ** 2 for x, y in zip(a, b)) for a, b in pairs) / len(pairs)
        mean_sq = sum(sum(x * x for x in a) for a in vectors) / s
        centroid = [sum(col) / s for col in zip(*vectors)]
        rhs = k(s) * (mean_sq - sum(x * x for x in centroid))
        assert abs(lhs - rhs) < 1e-9, s
    assert abs(2 * math.sqrt(k(4) * k(4)) - 16 / 3) < 1e-12
    triangle = lambda t: math.sqrt(27 * (t - 1) / (2 * (t - 2)))
    assert abs(triangle(4) - 4.5) < 1e-12
    assert all(triangle(t) <= 4 * t / (t - 1) for t in range(4, 1001))
    for _ in range(2000):
        vectors = []
        for _ in range(3):
            v = [rng.gauss(0, 1) for _ in range(6)]
            norm = math.sqrt(sum(x * x for x in v))
            scale = rng.random() ** 0.2 / norm
            vectors.append([x * scale for x in v])
        total = sum(sum((x - y) ** 2 for x, y in zip(a, b)) for a, b in itertools.combinations(vectors, 2))
        assert total <= 9 + 1e-9
    mantel = math.sqrt(k(49)) * (2 + math.sqrt(3))
    assert mantel <= 16 / 3
    three_slopes = max(triangle(9), 18 / 8 * math.sqrt(3))
    assert abs(three_slopes - 3.928) < 5e-4 and three_slopes**2 <= 1543 / 100
    assert 1543 / 100 < 256 / 9 < 64
    gains = [math.log2(64 / c) for c in (256 / 9, 1543 / 100)]
    assert abs(gains[0] - 1.17) < 5e-3 and abs(gains[1] - 2.05) < 5e-3
    print(f"k_4 = {k(4):.4f}, 2 sqrt(k_4 k_4) = {2 * math.sqrt(k(4) * k(4)):.4f}")
    print(f"I_4 = {triangle(4):.4f}, I_9 = {triangle(9):.4f}")
    print(f"sqrt(k_49) (2 + sqrt 3) = {mantel:.4f} <= 16/3 = {16 / 3:.4f}")
    print(f"max(I_9, (18/8) sqrt 3) = {three_slopes:.4f}, squared {three_slopes**2:.4f} <= 15.43")
    print(f"log2(64 / (256/9)) = {gains[0]:.3f}, log2(64 / 15.43) = {gains[1]:.3f}")
    # Part 2: the loss factor is F, or F * 2^(F + 1) under tag 2
    assert fold_nonce(128, 5) == (3, 10, 2) and fold_nonce(128, 5 * 2**6) == (9, 16, 3)
    assert fold_nonce(128, 8 * 2**9)[0] - fold_nonce(128, 8)[0] == 9
    print("fold entry, challenge set of 128 bits, F = 5: target, nonce bits, nonce bytes = "
          f"{fold_nonce(128, 5)} at loss F and {fold_nonce(128, 320)} at loss F * 2^(F + 1)")
    print("all checks hold")


if __name__ == "__main__":
    main()
