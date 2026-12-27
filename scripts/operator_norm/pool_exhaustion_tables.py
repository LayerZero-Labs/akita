#!/usr/bin/env python3
"""Tables of the projected L2 norm check's pool-exhaustion limit.

usage: pool_exhaustion_tables.py [--check]

Writes, or with --check compares against the checked-in files:

- crates/akita-challenges/src/operator_norm/pool_exhaustion_table.rs: for every certified
  operator-norm family, the pool length B(W) that `SparseChallengeShell::stream` sizes for W
  challenges and an upper bound, in units of 2^-64 and rounded up, on the probability that one
  message of that pool is exhausted, for W = 1, 2, ... up to the largest W whose bound is at most
  the margin m(1);
- crates/akita-params/src/schedule/pool_exhaustion/attempt_margin_table.rs: for n_L = 1, ...,
  MAX_FOLD_LEVELS, a lower bound on the margin m(n_L), in units of 2^-64 and rounded down.

Exhaustion bound. A candidate is K = bitlen(N_raw) bits and is accepted when its rank is below
N_raw and the certified predicate accepts it, independently of every other candidate. The
certificate proves that the predicate accepts at least p0 N_raw shell elements, so a candidate
is accepted with probability at least p = p0 N_raw / 2^K, and a message exhausts its pool when
fewer than W of its B candidates are accepted: P[Bin(B, p_true) < W] <= P[Bin(B, p) < W],
because the lower tail decreases in the success probability. This script sums the B + 1 binomial
terms below W with the recurrence t_0 = (1 - p)^B, t_{i+1} = t_i (B - i) p / ((i + 1)(1 - p)) in
floating point with an integer mantissa of PRECISION bits, rounding every operation up, so every
computed term is at least the exact one. The terms are summed in fixed point at 2^-SUM_BITS,
each rounded up, and the sum is rounded up to 2^-64. Exact rational evaluation is impractical:
the rates' denominators have 470 to 1019 bits, and the tails reach integers of millions of bits.

Pool length. `pool_len` below mirrors `pool_len` in
crates/akita-challenges/src/sampler/stream.rs, with each family's sizing rates. The table
records each pool, the Rust lookup refuses an entry whose pool differs from the one the
sampler sizes, and a Rust test compares every entry.

Margin. With t = 40/39 and A = FOLD_RESPONSE_ATTEMPTS = 4096, a level needs per-attempt
success p_req(n) = 1 - (2^-128 / n)^(1/A), and m(n) = (1 - 1/t) - p_req(n) = q(n) - 39/40 with
q(n) = (2^-128 / n)^(1/A). The script takes the largest integer Y with
Y^A n <= 2^(A R - 128), so Y / 2^R <= q(n) exactly, and rounds Y / 2^R - 39/40 down to 2^-64.

The unit tests in scripts/tests/test_operator_norm_certificates.py run --check.
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CERTIFICATES = Path(__file__).resolve().parent
POOL_EXHAUSTION_TABLE = ROOT / "crates/akita-challenges/src/operator_norm/pool_exhaustion_table.rs"
MARGIN_TABLE = ROOT / "crates/akita-params/src/schedule/pool_exhaustion/attempt_margin_table.rs"

# Mirrors of the constants of crates/akita-challenges/src/sampler/stream.rs.
POOL_FAILURE_BITS = 161
POOL_CHERNOFF_SCALE = 224
MAX_POOL_CANDIDATES = 1 << 32

# `FOLD_RESPONSE_ATTEMPTS` and `MAX_FOLD_LEVELS` of akita-params; the generated margin table
# asserts both.
FOLD_RESPONSE_ATTEMPTS = 4096
MAX_FOLD_LEVELS = 16
# `t` of akita-params (`RESPONSE_MEAN_MULTIPLIER_*`); the generated margin table asserts it.
RESPONSE_MEAN_MULTIPLIER = Fraction(40, 39)
MARKOV_SUCCESS = 1 - 1 / RESPONSE_MEAN_MULTIPLIER
TRANSCRIPT_SECURITY_BITS = 128

PRECISION = 160
SUM_BITS = 256
MARGIN_BITS = 96
FIXED_POINT_BITS = 64

# Each certified family: Rust constant name, certificate file, and the sizing rates
# `PoolRates { accept: (u, v), fail_bits: (r_num, r_den) }` of its certificate row in
# crates/akita-challenges/src/operator_norm.rs and operator_norm/projected_l2.rs.
FAMILIES = [
    ("D64", "d64/cert_d64_a31_b11_gamma18.json", (3611, 10_000), (64, 100)),
    ("D128", "d128/cert_d128_w31_gamma13.json", (5999, 10_000), (132, 100)),
    ("D256", "d256/cert_d256_w23_gamma11.json", (2796, 10_000), (47, 100)),
    ("D512", "d512/cert_d512_w19_gamma11.json", (6252, 10_000), (141, 100)),
]


def pool_len(w, accept, fail_bits):
    """Least pool B >= w the sampler sizes for w challenges, or None past its cap."""
    u, v = accept
    r_num, r_den = fail_bits

    def chernoff(b):
        bu, wv = b * u, w * v
        if bu <= wv:
            return False
        gap = bu - wv
        return gap * gap >= POOL_CHERNOFF_SCALE * b * u * v

    half = POOL_CHERNOFF_SCALE // 2
    root = (w + half + math.isqrt((2 * w + half) * half)) * v // u
    least = max(root, w)
    while least > w and chernoff(least - 1):
        least -= 1
    while not chernoff(least):
        least += 1
    doubled = max(w, 1)
    while doubled < least:
        doubled *= 2
        if doubled > MAX_POOL_CANDIDATES:
            return None
    for length in range(w.bit_length(), (least - 1).bit_length() + 1):
        class_low = max(w, 1 << (length - 1))
        class_high = min((1 << length) - 1, least - 1)
        need = ((w - 1) * length + POOL_FAILURE_BITS) * r_den
        first = max(w - 1 + (need + r_num - 1) // r_num, class_low)
        if first <= class_high:
            return first
    return least


def normalize_up(mantissa, exponent):
    excess = mantissa.bit_length() - PRECISION
    if excess > 0:
        mantissa = -((-mantissa) >> excess)
        exponent += excess
    return mantissa, exponent


def mul_up(x, y):
    return normalize_up(x[0] * y[0], x[1] + y[1])


def ratio_up(num, den):
    """An upper bound on num / den as a mantissa and exponent."""
    shift = PRECISION + den.bit_length() - num.bit_length()
    return normalize_up(-((-num << shift) // den), -shift)


def pow_up(base, n):
    result = (1, 0)
    while n:
        if n & 1:
            result = mul_up(result, base)
        base = mul_up(base, base)
        n >>= 1
    return result


def scale_up(x, num, den):
    return normalize_up(-((-x[0] * num) // den), x[1])


def fixed_up(x, bits):
    mantissa, exponent = x
    shift = exponent + bits
    if shift >= 0:
        return mantissa << shift
    return -((-mantissa) >> -shift)


def exhaustion_bound(pool, count, rate):
    """Upper bound on P[Bin(pool, rate) < count], in units of 2^-64, rounded up."""
    failure = 1 - rate
    term = pow_up(ratio_up(failure.numerator, failure.denominator), pool)
    odds = ratio_up(rate.numerator * failure.denominator, failure.numerator * rate.denominator)
    total = 0
    for accepted in range(count):
        total += fixed_up(term, SUM_BITS)
        term = scale_up(mul_up(term, odds), pool - accepted, accepted + 1)
    shift = SUM_BITS - FIXED_POINT_BITS
    return -((-total) >> shift)


def certified_rate(path):
    certificate = json.loads((CERTIFICATES / path).read_text(encoding="utf-8"))
    raw = int(certificate["N_raw"])
    p0 = Fraction(certificate["claimed"]["p0"])
    return p0 * raw / (1 << raw.bit_length())


def margin_floor(levels):
    """A lower bound on m(levels) in units of 2^-64, rounded down."""
    attempts, bits = FOLD_RESPONSE_ATTEMPTS, MARGIN_BITS
    limit = 1 << (attempts * bits - TRANSCRIPT_SECURITY_BITS)
    low, high = 0, 1 << bits
    while high - low > 1:
        middle = (low + high) // 2
        if middle**attempts * levels <= limit:
            low = middle
        else:
            high = middle
    margin = Fraction(low, 1 << bits) - (1 - MARKOV_SUCCESS)
    return math.floor(margin * (1 << FIXED_POINT_BITS))


def family_rows(path, accept, fail_bits, ceiling):
    rate = certified_rate(path)
    rows, count = [], 1
    last_fit = 0
    while True:
        pool = pool_len(count, accept, fail_bits)
        if pool is None:
            break
        bound = exhaustion_bound(pool, count, rate)
        if bound > 1 << (FIXED_POINT_BITS - 1):
            break
        rows.append((pool, bound))
        if bound <= ceiling:
            last_fit = count
        count += 1
    return rows[:last_fit]


def render_pool_exhaustion_table(margins):
    lines = [
        "//! Generated by `scripts/operator_norm/pool_exhaustion_tables.py`; do not edit.",
        "",
        "use super::PoolExhaustionTable;",
    ]
    for name, path, accept, fail_bits in FAMILIES:
        rows = family_rows(path, accept, fail_bits, margins[0])
        lines += [
            "",
            f"/// `{path}`: `(B(W), bound)` for `W = 1..={len(rows)}`.",
            "#[rustfmt::skip]",
            f"pub(super) const {name}: PoolExhaustionTable = PoolExhaustionTable(&[",
        ]
        for start in range(0, len(rows), 4):
            chunk = rows[start : start + 4]
            lines.append("    " + " ".join(f"({pool}, {bound})," for pool, bound in chunk))
        lines.append("]);")
    return "\n".join(lines) + "\n"


def render_margin_table(margins):
    entries = "\n".join(f"    {margin}," for margin in margins)
    return (
        "//! Generated by `scripts/operator_norm/pool_exhaustion_tables.py`; do not edit.\n"
        "\n"
        "use crate::{\n"
        "    FOLD_RESPONSE_ATTEMPTS, MAX_FOLD_LEVELS, RESPONSE_MEAN_MULTIPLIER_DENOMINATOR,\n"
        "    RESPONSE_MEAN_MULTIPLIER_NUMERATOR,\n"
        "};\n"
        "\n"
        f"const _: () = assert!(FOLD_RESPONSE_ATTEMPTS == {FOLD_RESPONSE_ATTEMPTS});\n"
        "const _: () =\n"
        f"    assert!(RESPONSE_MEAN_MULTIPLIER_NUMERATOR == {RESPONSE_MEAN_MULTIPLIER.numerator}"
        f" && RESPONSE_MEAN_MULTIPLIER_DENOMINATOR == {RESPONSE_MEAN_MULTIPLIER.denominator});\n"
        "\n"
        "/// `m(n_L)` for `n_L = 1..=MAX_FOLD_LEVELS`, in units of `2^-64`, rounded down.\n"
        "pub(super) const ATTEMPT_MARGIN: [u64; MAX_FOLD_LEVELS] = [\n"
        f"{entries}\n"
        "];\n"
    )


def main(argv):
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__.splitlines()[2], file=sys.stderr)
        return 2
    margins = [margin_floor(levels) for levels in range(1, MAX_FOLD_LEVELS + 1)]
    outputs = {
        POOL_EXHAUSTION_TABLE: render_pool_exhaustion_table(margins),
        MARGIN_TABLE: render_margin_table(margins),
    }
    stale = []
    for path, text in outputs.items():
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(path.relative_to(ROOT))
        else:
            path.write_text(text, encoding="utf-8")
    for path in stale:
        print(f"{path} differs from the generator", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
