#!/usr/bin/env python3
"""Integer rules of the planner's response model that the spec relies on.

The script restates four integer formulas of
`crates/akita-planner/src/response_model.rs` and checks what
`specs/galois-collapsed-packing.md` says about them:

- `round_moment_up` keeps seven significant bits and rounds upward;
- `tensor_packed_moments` maps a logical energy `e` to
  `ceil(e (2k - 1) / k)`, a full-ring peak the same way, and a local peak
  `p` to `2 p` (to `p` at `k = 1`);
- `response_l2_sq_cap` freezes `ceil(M c 1_030_000 * 40 / (1_000_000 * 39))`
  for a modeled mean source energy `M` and a squared challenge mass `c`,
  which is `ceil(206 M c / 195)`.

It checks three statements.

Rounding order. `main` accumulates the logical components of a recursive
witness, applies the tensor transform, and rounds once. The spec keeps
rounded logical components in the search state, and an `EvaluationTrace`
consumer with `k > 1` applies the transform and rounds again. The two
orders differ: a logical energy of 129 at `k = 4` gives 226 on `main` and
228 under the spec. The spec's order is never below `main`'s, because both
maps are monotone and rounding does not decrease a value. At `k = 1`, and
for a local peak at every `k`, the two orders give the same value.

Recovering the modeled energy. The cap is the ceiling of `206 M c / 195`.
The value `195 cap / (206 c)` therefore lies between `M` and
`M + 195 / (206 c)`, an interval shorter than one, and
`M = floor(195 cap / (206 c))` exactly.

Envelope decision. The observation exceeds the 3 percent envelope when
`100 S > 103 M` for the observed source energy `S`. A ratio derived from
the cap without recovering `M` can decide the other way: `M = 133`,
`S = 137`, `c = 31`.

Run it from the repository root. Without an option it reads the constants
from the Rust file, fails if they differ from the ones used here, and
prints the report that `response-model-rules-72d0519a4.txt` holds. It
needs only the Python standard library.

    python3 specs/evidence/galois-collapsed-packing/response_model_rules.py
    python3 specs/evidence/galois-collapsed-packing/response_model_rules.py --self-test
"""

import argparse
import re
import sys
from fractions import Fraction
from pathlib import Path

SIGNIFICANT_BITS = 7
ENVELOPE_PPM = 1_030_000
PPM = 1_000_000
MEAN_MULTIPLIER = (40, 39)
SOURCE_FILE = "crates/akita-planner/src/response_model.rs"
SOURCE_CONSTANTS = (
    (r"const SOURCE_MODEL_ENVELOPE_PPM: u128 = ([0-9_]+);", ENVELOPE_PPM),
    (r"const PPM: u128 = ([0-9_]+);", PPM),
    (r"const RESPONSE_MEAN_MULTIPLIER_NUMERATOR: u128 = ([0-9_]+);", MEAN_MULTIPLIER[0]),
    (r"const RESPONSE_MEAN_MULTIPLIER_DENOMINATOR: u128 = ([0-9_]+);", MEAN_MULTIPLIER[1]),
    (r"let significant_bits = ([0-9]+)u32;", SIGNIFICANT_BITS),
)
# Squared challenge masses of the certified families: D64 production, D64
# L2, and D128.
CHALLENGE_MASSES = (71, 75, 31)
ENUMERATED_BITS = 18


def round_moment_up(value):
    if value == 0:
        return 0
    quantum = 1 << max(value.bit_length() - SIGNIFICANT_BITS, 0)
    return (value + quantum - 1) & ~(quantum - 1)


def tensor_energy(value, k):
    """The energy and the full-ring peak under `tensor_packed_moments`."""
    return (value * (2 * k - 1) + k - 1) // k


def tensor_local_peak(value, k):
    return value if k == 1 else 2 * value


def main_order(logical, k, transform=tensor_energy):
    """`main`: transform the accumulated value, then round."""
    return round_moment_up(transform(logical, k))


def spec_order(logical, k, transform=tensor_energy):
    """The spec: the state holds the rounded value; the consumer transforms
    it and rounds again."""
    return round_moment_up(transform(round_moment_up(logical), k))


def response_l2_sq_cap(energy, mass):
    scale = PPM * MEAN_MULTIPLIER[1]
    return (energy * mass * ENVELOPE_PPM * MEAN_MULTIPLIER[0] + scale - 1) // scale


def modeled_energy(cap, mass):
    """`M` from the frozen cap and the squared challenge mass."""
    return 195 * cap // (206 * mass)


def exceeds_envelope(observed, modeled):
    return 100 * observed > 103 * modeled


def largest_ratio(bits):
    """(ratio, logical energy, k) of the largest spec-to-main ratio over the
    logical energies below `2^bits` and `k` in {2, 4}. Fails if the spec's
    order is below `main`'s anywhere."""
    best = (Fraction(1), 1, 2)
    for k in (2, 4):
        for logical in range(1, 1 << bits):
            ours, theirs = spec_order(logical, k), main_order(logical, k)
            assert ours >= theirs, (logical, k)
            if Fraction(ours, theirs) > best[0]:
                best = (Fraction(ours, theirs), logical, k)
    return best


def check_source(root):
    text = (Path(root) / SOURCE_FILE).read_text()
    for pattern, expected in SOURCE_CONSTANTS:
        found = re.findall(pattern, text)
        if len(found) != 1 or int(found[0].replace("_", "")) != expected:
            raise SystemExit(f"{SOURCE_FILE}: expected one match of {pattern!r} with value {expected}")


def self_test():
    assert [round_moment_up(v) for v in (0, 1, 127, 128, 129, 130, 255, 257)] == [
        0, 1, 127, 128, 130, 130, 256, 260,
    ]
    # the values that `response_model_tests.rs` asserts
    assert (tensor_energy(400, 1), tensor_energy(100, 1), tensor_local_peak(100, 1)) == (400, 100, 100)
    assert (tensor_energy(400, 2), tensor_energy(100, 2), tensor_local_peak(100, 2)) == (600, 150, 200)
    assert (tensor_energy(400, 4), tensor_energy(100, 4), tensor_local_peak(100, 4)) == (700, 175, 200)
    assert (tensor_energy(400, 8), tensor_energy(100, 8), tensor_local_peak(100, 8)) == (750, 188, 200)

    # the rounding boundary
    assert (main_order(129, 4), spec_order(129, 4)) == (226, 228)
    # dropping the consumer's second rounding can fall below `main`
    assert tensor_energy(round_moment_up(100), 4) == 175 < main_order(100, 4) == 176
    for logical in range(1, 1 << 12):
        # k = 1: the transform is the identity and rounding is idempotent
        assert spec_order(logical, 1) == main_order(logical, 1) == round_moment_up(logical)
        for k in (2, 4):
            # the local peak doubles, which commutes with the rounding
            assert spec_order(logical, k, tensor_local_peak) == main_order(logical, k, tensor_local_peak)
            assert spec_order(logical, k) >= main_order(logical, k)
    ratio, logical, k = largest_ratio(12)
    assert ratio > 1 and spec_order(logical, k) * ratio.denominator == main_order(logical, k) * ratio.numerator

    # the cap and the exact recovery of the modeled energy
    assert response_l2_sq_cap(133, 31) == 4356
    for mass in CHALLENGE_MASSES:
        previous = 0
        for energy in [*range(1, 1 << 12), (1 << 100) + 12345, (1 << 120) - 1]:
            cap = response_l2_sq_cap(energy, mass)
            assert cap == -(-206 * energy * mass // 195)
            assert cap > previous or energy > 1 << 12
            previous = cap
            assert modeled_energy(cap, mass) == energy

    # the envelope decision, and a cap-derived ratio that decides otherwise
    assert exceeds_envelope(137, 133) and not exceeds_envelope(136, 133)
    assert not exceeds_envelope(103, 100) and exceeds_envelope(104, 100)
    derived = Fraction(137 * 31 * 206, 195 * response_l2_sq_cap(133, 31))
    assert derived < Fraction(103, 100) < Fraction(137, 133)
    print("self-test passed")


def report():
    ratio, logical, k = largest_ratio(ENUMERATED_BITS)
    for mass in CHALLENGE_MASSES:
        for energy in range(1, 1 << ENUMERATED_BITS):
            assert modeled_energy(response_l2_sq_cap(energy, mass), mass) == energy
    cap = response_l2_sq_cap(133, 31)
    derived = Fraction(137 * 31 * 206, 195 * cap)
    return [
        f"round_moment_up keeps {SIGNIFICANT_BITS} significant bits",
        "",
        "Rounding order, logical energy 129, k = 4",
        f"transform, then round (main)\t{main_order(129, 4)}",
        f"round, transform, round (the spec)\t{spec_order(129, 4)}",
        "",
        f"Logical energies 1 to 2^{ENUMERATED_BITS} - 1, k in 2, 4",
        "the spec's order is below main's\tnever",
        f"largest ratio of the spec's order to main's\t{ratio.numerator}/{ratio.denominator}"
        f" at logical energy {logical}, k = {k}",
        "",
        f"Modeled energy from the cap, M in 1 to 2^{ENUMERATED_BITS} - 1, c in "
        + ", ".join(str(mass) for mass in CHALLENGE_MASSES),
        "floor(195 cap / (206 c)) differs from M\tnever",
        "",
        "Envelope decision, M = 133, S = 137, c = 31",
        f"cap\t{cap}",
        f"100 S, 103 M\t{100 * 137}, {103 * 133}",
        f"S / M\t{137 / 133:.6f}",
        f"ratio derived from the cap without recovering M\t{float(derived):.6f}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="the repository root")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    check_source(args.root)
    print("\n".join(report()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
