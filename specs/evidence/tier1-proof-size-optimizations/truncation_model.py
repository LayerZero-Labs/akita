#!/usr/bin/env python3
"""Arithmetic model of truncated terminal inner images.

The model follows the section "Part 1" of
specs/tier1-proof-size-optimizations.md. It does not model the matrix A or a
witness: it draws the inner images t_b at random (or sets them to zero) and
defines the left side of the terminal A check as sum_b c_b t_b mod q, which
is what an honest response satisfies. It then checks, for each parameter set:

  1. every residual r = t - v lies in [-Delta/2, Delta/2);
  2. the verifier's recovery of the last block from the carry reproduces the
     block the prover truncated, using only public values and the carry;
  3. a fold challenge with an odd number of odd coefficients is invertible
     modulo 2^w, and one with an even number is not;
  4. the squared norm of the residual e against the model mean
     blocks * ||c||^2 * rank * d * (Delta^2 + 2) / 12;
  5. the cost of the carry in bits per coefficient under a Rice code with the
     best parameter, with and without the wrap polynomial, that the carry of
     the scheduled variant stays within CARRY_CAP, and that with the wrap
     polynomial no second pair (carry, wrap) within the cap passes;
  6. how often the squared norm of the residual exceeds the cap of the spec,
     1 + 4 * sqrt(2 / (rank * d)) times the model mean, over 2,600 samples
     (the prover retries the terminal nonce in that case).

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/truncation_model.py
"""
import random

PROFILES = {
    # name: (field bits W, offset delta with q = 2^W - delta)
    "fp32": (32, 99),
    "fp64": (64, 59),
    "fp128": (128, 0x6A23801F),
}
# (profile, ring dimension, rank, blocks, count of +-1, count of +-2, dropped bits)
# bound on the magnitude of a carry coefficient that the verifier enforces
CARRY_CAP = 255
CASES = [
    ("fp32", 128, 8, 5, 31, 0, 9),
    ("fp32", 128, 7, 7, 31, 0, 7),
    ("fp64", 64, 8, 5, 31, 11, 7),
    ("fp64", 64, 8, 6, 31, 11, 7),
    ("fp128", 64, 4, 6, 31, 11, 8),
    ("fp128", 64, 4, 6, 31, 11, 31),
]


def negacyclic(a, b, modulus=None):
    """Product in Z[X]/(X^d + 1); `a` may be sparse (a dict index -> value)."""
    d = len(b)
    out = [0] * d
    items = a.items() if isinstance(a, dict) else ((i, x) for i, x in enumerate(a) if x)
    for i, x in items:
        for j, y in enumerate(b):
            k = i + j
            if k >= d:
                out[k - d] -= x * y
            else:
                out[k] += x * y
    return [v % modulus for v in out] if modulus else out


def challenge(rng, d, pm1, pm2):
    positions = rng.sample(range(d), pm1 + pm2)
    c = {p: rng.choice((1, -1)) for p in positions[:pm1]}
    c.update({p: rng.choice((2, -2)) for p in positions[pm1:]})
    return c


def inverse_mod_power_of_two(c, d, w):
    """Inverse of c in (Z / 2^w)[X]/(X^d + 1), or None if c is not a unit."""
    if sum(v & 1 for v in c.values()) % 2 == 0:
        return None
    dense = [0] * d
    for i, v in c.items():
        dense[i] = v
    # modulo 2 the ring is F_2[X]/(X + 1)^d, whose units have order dividing d,
    # so the inverse is c^(d - 1) = c * c^2 * c^4 * ... * c^(d / 2)
    inv = [1] + [0] * (d - 1)
    power = [v & 1 for v in dense]
    step = 1
    while step < d:
        inv = negacyclic(inv, power, 2)
        power = negacyclic(power, power, 2)
        step *= 2
    bits = 1
    while bits < w:
        bits = min(2 * bits, w)
        modulus = 1 << bits
        product = negacyclic(dense, inv, modulus)
        correction = [(-v) % modulus for v in product]
        correction[0] = (correction[0] + 2) % modulus
        inv = negacyclic(inv, correction, modulus)
    check = negacyclic(dense, inv, 1 << w)
    assert check == [1] + [0] * (d - 1)
    return inv


def center(value, modulus):
    value %= modulus
    return value - modulus if value > modulus // 2 else value


def rice_bits(values):
    """Mean bits per value under the best Rice parameter, zigzag mapped."""
    mapped = [2 * v if v >= 0 else -2 * v - 1 for v in values]
    return min(sum((u >> k) + 1 + k for u in mapped) / len(mapped) for k in range(40))


def run(name, d, rank, blocks, pm1, pm2, drop, rng, zero_images=False, dither=True):
    field_bits, offset = PROFILES[name]
    q = (1 << field_bits) - offset
    delta = 1 << drop
    w = field_bits - drop
    big_l = 1 << w
    cs = [challenge(rng, d, pm1, pm2) for _ in range(blocks)]
    rows = range(rank)
    t = [[[0 if zero_images else rng.randrange(q) for _ in range(d)] for _ in rows] for _ in range(blocks)]
    u = [[[rng.randrange(delta) if dither else 0 for _ in range(d)] for _ in rows] for _ in range(blocks)]
    # prover: g = floor(((t + u) mod q) / Delta), sent value v = Delta * g + Delta / 2 - u
    g = [[[((t[b][r][j] + u[b][r][j]) % q) // delta for j in range(d)] for r in rows] for b in range(blocks)]
    assert all(0 <= x < big_l for blk in g for row in blk for x in row)
    v = [[[delta * g[b][r][j] + delta // 2 - u[b][r][j] for j in range(d)] for r in rows] for b in range(blocks)]
    residual = [[[center(t[b][r][j] - v[b][r][j], q) for j in range(d)] for r in rows] for b in range(blocks)]
    assert all(-delta // 2 <= x < delta // 2 for blk in residual for row in blk for x in row)
    # the left side of the A check for an honest response
    left = [[0] * d for _ in rows]
    for b in range(blocks):
        for r in rows:
            product = negacyclic(cs[b], t[b][r], q)
            left[r] = [(x + y) % q for x, y in zip(left[r], product)]
    last = blocks - 1
    c_last = cs[last]
    inverse = inverse_mod_power_of_two(c_last, d, w)
    carries, wraps, plain_carries, e_sq = [], [], [], 0
    for r in rows:
        # verifier: Y from the sent blocks and the public part of the last block
        y = list(left[r])
        for b in range(last):
            product = negacyclic(cs[b], v[b][r], q)
            y = [(x - p) % q for x, p in zip(y, product)]
        centered_g = [x - big_l // 2 for x in g[last][r]]
        public_last = [big_l // 2 * delta + delta // 2 - x for x in u[last][r]]
        product = negacyclic(c_last, public_last, q)
        y = [center(x - p, q) for x, p in zip(y, product)]
        # prover: e = sum_b c_b r_b, the wrap polynomial, and the carry
        e = [0] * d
        for b in range(blocks):
            e = [x + p for x, p in zip(e, negacyclic(cs[b], residual[b][r]))]
        e_sq += sum(x * x for x in e)
        integer = [delta * x for x in negacyclic(c_last, centered_g)]
        wrap = [(a + ee - yy) // q for a, ee, yy in zip(integer, e, y)]
        assert all(a + ee == yy + q * ww for a, ee, yy, ww in zip(integer, e, y, wrap))
        cg = negacyclic(c_last, centered_g)
        # with the wrap polynomial: b = round((Y - wrap * offset) / Delta)
        predicted = [(yy - ww * offset + delta // 2) // delta for yy, ww in zip(y, wrap)]
        carry = [center(c - p, big_l) for c, p in zip(cg, predicted)]
        # without it: b = round(Y / Delta)
        predicted_plain = [(yy + delta // 2) // delta for yy in y]
        plain = [center(c - p, big_l) for c, p in zip(cg, predicted_plain)]
        # verifier: recover the last block from the carry
        for prediction, hint in ((predicted, carry), (predicted_plain, plain)):
            rhs = [(p + k) % big_l for p, k in zip(prediction, hint)]
            recovered = [center(x, big_l) for x in negacyclic(inverse, rhs, big_l)]
            recovered = [x if x < big_l // 2 else x - big_l for x in recovered]
            assert recovered == centered_g, (name, drop)
        if offset >= delta << 16:
            # a wrap value that is off by one moves the prediction by about
            # offset / Delta, so a carry within CARRY_CAP cannot compensate it:
            # the pair (carry, wrap) that passes is unique
            shifted = [(yy - (ww + 1) * offset + delta // 2) // delta for yy, ww in zip(y, wrap)]
            assert all(abs(a - b) > 2 * CARRY_CAP + 1 for a, b in zip(predicted, shifted))
        carries += carry
        wraps += wrap
        plain_carries += plain
    weight = pm1 + 4 * pm2
    model = blocks * weight * rank * d * (delta * delta + 2) / 12
    return {
        "residual_ratio": e_sq / model,
        "carry_bits_with_wrap": rice_bits(carries) + rice_bits(wraps),
        "carry_bits_plain": rice_bits(plain_carries),
        "max_wrap": max(abs(x) for x in wraps),
        "max_carry": max(abs(x) for x in carries),
        "max_carry_plain": max(abs(x) for x in plain_carries),
        "wrap_regime": offset >= delta << 16,
        "plain_regime": offset < delta,
    }


def residual_ratio_sample(d, rank, blocks, pm1, pm2, drop, rng):
    """Squared norm of e = sum_b c_b r_b over its model mean, r uniform."""
    delta = 1 << drop
    rows = [[0] * d for _ in range(rank)]
    for _ in range(blocks):
        c = list(challenge(rng, d, pm1, pm2).items())
        for row in rows:
            r = [rng.randrange(-delta // 2, delta // 2) for _ in range(d)]
            for position, sign in c:
                for j in range(d):
                    k = position + j
                    if k >= d:
                        row[k - d] -= sign * r[j]
                    else:
                        row[k] += sign * r[j]
    mean = blocks * (pm1 + 4 * pm2) * rank * d * (delta * delta + 2) / 12
    return sum(x * x for row in rows for x in row) / mean


def residual_distribution(rng):
    print("profile d rank blocks family drop samples | mean, standard deviation, 99th percentile, max | cap | above cap")
    for name, d, rank, blocks, pm1, pm2, drop, samples in [
        ("fp128", 64, 4, 6, 31, 11, 8, 1500),
        ("fp64", 64, 8, 6, 31, 11, 7, 800),
        ("fp32", 128, 8, 5, 31, 0, 9, 300),
    ]:
        ratios = sorted(residual_ratio_sample(d, rank, blocks, pm1, pm2, drop, rng) for _ in range(samples))
        mean = sum(ratios) / samples
        deviation = (sum((x - mean) ** 2 for x in ratios) / samples) ** 0.5
        cap = 1 + 4 * (2 / (rank * d)) ** 0.5
        above = sum(x > cap for x in ratios)
        print(
            f"{name} {d} {rank} {blocks} ({pm1},{pm2}) {drop} {samples} | {mean:.3f}, {deviation:.3f}, "
            f"{ratios[int(0.99 * samples)]:.3f}, {ratios[-1]:.3f} | {cap:.3f} | {above}"
        )
        # the prover retries the terminal nonce in this case; the rate must stay small
        assert above * 100 <= samples, (name, above)


def main():
    rng = random.Random(20261230)
    # unit test of the invertibility rule
    for d in (16, 64):
        odd = challenge(rng, d, 5, 2)
        assert inverse_mod_power_of_two(odd, d, 40) is not None
        even = challenge(rng, d, 6, 2)
        assert inverse_mod_power_of_two(even, d, 40) is None
    print("profile d rank blocks family drop | residual/model, min to max of 12 | carry bits: with wrap, without | max wrap | max carry: with wrap, without")
    for name, d, rank, blocks, pm1, pm2, drop in CASES:
        runs = [run(name, d, rank, blocks, pm1, pm2, drop, rng) for _ in range(12)]
        mean = lambda key: sum(r[key] for r in runs) / len(runs)
        ratios = [r["residual_ratio"] for r in runs]
        # the cap of the spec is 1 + 4 * sqrt(2 / (rank * d)) times the model mean
        assert max(ratios) < 1 + 4 * (2 / (rank * d)) ** 0.5, (name, drop, max(ratios))
        max_carry = max(r["max_carry"] for r in runs)
        max_plain = max(r["max_carry_plain"] for r in runs)
        # the carry of the variant that the spec schedules stays within the cap
        if runs[0]["wrap_regime"]:
            assert max_carry <= CARRY_CAP, (name, drop, max_carry)
        if runs[0]["plain_regime"]:
            assert max_plain <= CARRY_CAP, (name, drop, max_plain)
        print(
            f"{name} {d} {rank} {blocks} ({pm1},{pm2}) {drop} | {min(ratios):.3f} to {max(ratios):.3f} | "
            f"{mean('carry_bits_with_wrap'):.2f}, {mean('carry_bits_plain'):.2f} | "
            f"{max(r['max_wrap'] for r in runs)} | {max_carry}, {max_plain}"
        )
    # zero inner images: with the dither the residual matches the model; without
    # it every residual is -Delta/2 and the squared norm is several times larger
    with_dither = run("fp64", 64, 8, 5, 31, 11, 7, rng, zero_images=True)
    without = run("fp64", 64, 8, 5, 31, 11, 7, rng, zero_images=True, dither=False)
    print(f"zero images, fp64: residual/model with dither {with_dither['residual_ratio']:.3f}, "
          f"without {without['residual_ratio']:.3f}")
    assert 0.8 < with_dither["residual_ratio"] < 1.2 < without["residual_ratio"]
    residual_distribution(rng)
    print("all checks hold")


if __name__ == "__main__":
    main()
