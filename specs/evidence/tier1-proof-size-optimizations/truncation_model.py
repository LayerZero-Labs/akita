#!/usr/bin/env python3
"""Arithmetic model of truncated terminal inner images.

The model follows Part 5 of specs/tier1-proof-size-optimizations.md. It does
not model the matrix A or a witness. It draws the inner images t_b at random
and defines the left side of the terminal A check as sum_b c_b t_b mod q,
which is what an honest response satisfies.

As in the protocol, the inner images, the dither and therefore the block
residuals are fixed first. Each attempt then draws fresh fold challenges.
For each case and each attempt the script checks:

  1. every residual r = t - v lies in [-Delta/2, Delta/2), also for inner
     images in the top Delta values below q and for all-zero inner images;
  2. the identity Delta (c_last h) + f = Y + q Q over the integers;
  3. |Q| <= Q_cap, and the carry of each admissible variant is within its
     scheduled cap;
  4. the verifier's recovery of the last block from the carry reproduces the
     block the prover truncated;
  5. with the wrap, no second pair (carry, wrap) within the caps gives the
     same right-hand side;
  6. the carry payload, coded as one Rice vector with the scheduled
     parameter, fits its scheduled byte budget;
  7. the gate on the folded residual f: ||f||^2 <= R on the Euclidean route,
     |f| <= R_inf on the infinity route.

It reports the rate at which the gate of step 7 fails, the largest carry and
wrap, and the carry payload in bits per coefficient next to the planner's
estimate. It also checks the unit rule: a fold challenge is invertible
modulo 2^w exactly when it has an odd number of odd coefficients.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/truncation_model.py
"""
import math
import random

PROFILES = {
    # name: (W, theta) with q = 2^W - theta
    "fp32": (32, 99),
    "fp64": (64, 59),
    "fp128": (128, 0x6A23801F),
}
# (profile, d, rank, blocks, count of +-1, count of +-2, d_t, route, response cap S or None)
# The Euclidean cases are the choices of exact_pricing.py section 2 at the
# constants 64, 256/9 and 1543/100; S is the largest cap of the shape in the
# census. The last three cases exercise the carry-only variant on fp128 and
# the infinity route.
CASES = [
    ("fp128", 64, 4, 6, 31, 11, 8, "L2", 1668080247),
    ("fp128", 64, 4, 6, 31, 11, 10, "L2", 1668080247),
    ("fp128", 64, 4, 7, 31, 11, 9, "L2", 1866692136),
    ("fp32", 128, 8, 5, 31, 0, 9, "L2", 1135350370),
    ("fp32", 128, 7, 5, 31, 0, 8, "L2", 1135350370),
    ("fp32", 128, 7, 7, 31, 0, 7, "L2", 376929884),
    ("fp32", 128, 6, 7, 31, 0, 6, "L2", 376929884),
    ("fp64", 64, 8, 5, 31, 11, 8, "L2", 2417093711),
    ("fp64", 64, 8, 6, 31, 11, 9, "L2", 2613109367),
    ("fp128", 64, 4, 6, 31, 11, 24, "L2", 1668080247),
    ("fp128", 64, 5, 22, 31, 10, 4, "Linf", None),
    ("fp32", 128, 9, 58, 31, 0, 4, "Linf", None),
]
ATTEMPTS = 6  # full arithmetic attempts per case
GATE_SAMPLES = 400  # residual-only attempts per case for the gate rate


def isqrt_ceil(value):
    root = math.isqrt(value)
    return root if root * root == value else root + 1


def ceil_div(a, b):
    return -(-a // b)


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
    assert negacyclic(dense, inv, 1 << w) == [1] + [0] * (d - 1)
    return inv


def center(value, modulus):
    """Representative in (-modulus/2, modulus/2]."""
    value %= modulus
    return value - modulus if value > modulus // 2 else value


def zigzag(value):
    return 2 * value if value >= 0 else -2 * value - 1


def rice_parameter(variance):
    """Smallest k with sqrt(variance) <= 1.2863 * 2^k."""
    low_bits = 0
    while variance * 10**8 > 12863**2 * 4**low_bits:
        low_bits += 1
    return low_bits


def rice_bits(values, low_bits):
    return sum((zigzag(v) >> low_bits) + 1 + low_bits for v in values)


class Schedule:
    """The values that the spec derives from the terminal schedule."""

    def __init__(self, name, d, rank, blocks, pm1, pm2, drop, route, cap_s):
        self.width_bits, self.theta = PROFILES[name]
        self.q = (1 << self.width_bits) - self.theta
        self.delta = 1 << drop
        self.kept = self.width_bits - drop
        self.modulus = 1 << self.kept
        self.omega, self.kappa = pm1 + 2 * pm2, pm1 + 4 * pm2
        self.coefficients = rank * d
        self.route = route
        if route == "L2":
            mean = ceil_div(blocks * self.kappa * self.coefficients * (self.delta**2 + 2), 12)
            self.residual_cap = mean + ceil_div(4 * mean * isqrt_ceil(2 * self.coefficients), self.coefficients)
            self.joint_cap = cap_s + self.residual_cap
            self.f_max = isqrt_ceil(self.joint_cap)
        else:
            self.f_max = isqrt_ceil(3 * blocks * self.kappa * self.delta**2)
        self.q_cap = self.omega // 2 + 1
        # preconditions 1 and 2
        assert drop >= 1 and self.kept >= 16
        assert self.omega * (self.theta + blocks * self.delta) < self.q
        variance = ceil_div((blocks + 1) * self.kappa, 12) + 1
        base = rice_parameter(variance)
        self.variants = {}
        cap = ceil_div(self.theta * self.q_cap, self.delta) + ceil_div(self.f_max, self.delta) + 1
        if cap <= 2**15 - 2 and 2 * cap < self.modulus:
            low_bits = rice_parameter(variance + ceil_div(self.theta**2 * self.kappa, 12 * self.delta**2))
            self.variants["carry"] = self.variant(cap, low_bits, self.coefficients, cap, low_bits + 2)
        cap = ceil_div(self.f_max, self.delta) + 1
        if (self.theta >= self.delta << 16 and cap <= 2**15 - 2
                and 2 * self.q_cap * self.theta + self.delta * (2 * cap + 1) < self.q):
            self.variants["carry and wrap"] = self.variant(cap, base, 2 * self.coefficients, max(cap, self.q_cap), 2 * base + 3)
        assert self.variants, "no admissible carry variant"
        # the planner takes the variant with the smaller estimate
        self.scheduled = min(self.variants, key=lambda key: self.variants[key]["estimate_bytes"])

    def variant(self, cap, low_bits, count, largest, estimate_bits):
        max_quotient = zigzag(-largest) >> low_bits
        return {
            "cap": cap,
            "low_bits": low_bits,
            "budget_bytes": ceil_div(count * (max_quotient + 1 + low_bits), 8),
            "estimate_bytes": ceil_div(self.coefficients * estimate_bits, 8) + 4,
        }


def truncate(schedule, rng, blocks, rank, d, images):
    """Dither, sent top bits, sent values and residuals of every block."""
    delta, q = schedule.delta, schedule.q
    u = [[[rng.randrange(delta) for _ in range(d)] for _ in range(rank)] for _ in range(blocks)]
    g = [[[((images[b][i][j] + u[b][i][j]) % q) // delta for j in range(d)] for i in range(rank)] for b in range(blocks)]
    assert all(0 <= x < schedule.modulus for blk in g for row in blk for x in row)
    v = [[[delta * g[b][i][j] + delta // 2 - u[b][i][j] for j in range(d)] for i in range(rank)] for b in range(blocks)]
    r = [[[center(images[b][i][j] - v[b][i][j], q) for j in range(d)] for i in range(rank)] for b in range(blocks)]
    assert all(-delta // 2 <= x < delta // 2 for blk in r for row in blk for x in row)
    return u, g, v, r


def folded_residual(cs, r, rank, d):
    out = []
    for i in range(rank):
        row = [0] * d
        for c, block in zip(cs, r):
            row = [x + p for x, p in zip(row, negacyclic(c, block[i]))]
        out.append(row)
    return out


def gate_passes(schedule, f):
    if schedule.route == "L2":
        return sum(x * x for row in f for x in row) <= schedule.residual_cap
    return max(abs(x) for row in f for x in row) <= schedule.f_max


def attempt(schedule, rng, blocks, rank, d, pm1, pm2, images, u, g, v, r, stats):
    q, delta, big_m, theta = schedule.q, schedule.delta, schedule.modulus, schedule.theta
    cs = [challenge(rng, d, pm1, pm2) for _ in range(blocks)]
    last = blocks - 1
    inverse = inverse_mod_power_of_two(cs[last], d, schedule.kept)
    f = folded_residual(cs, r, rank, d)
    stats["gate_failures"] += not gate_passes(schedule, f)
    carries = {name: [] for name in schedule.variants}
    wraps = []
    for i in range(rank):
        left = [0] * d
        for b in range(blocks):
            left = [(x + p) % q for x, p in zip(left, negacyclic(cs[b], images[b][i], q))]
        y = list(left)
        for b in range(last):
            y = [(x - p) % q for x, p in zip(y, negacyclic(cs[b], v[b][i], q))]
        h = [x - big_m // 2 for x in g[last][i]]
        public_last = [delta * (big_m // 2) + delta // 2 - x for x in u[last][i]]
        y = [center(x - p, q) for x, p in zip(y, negacyclic(cs[last], public_last, q))]
        ch = negacyclic(cs[last], h)
        wrap = [(delta * a + ff - yy) // q for a, ff, yy in zip(ch, f[i], y)]
        assert all(delta * a + ff == yy + q * ww for a, ff, yy, ww in zip(ch, f[i], y, wrap))
        assert max(abs(x) for x in wrap) <= schedule.q_cap
        stats["max_wrap"] = max(stats["max_wrap"], max(abs(x) for x in wrap))
        wraps += wrap
        for name, variant in schedule.variants.items():
            if name == "carry":
                prediction = [(yy + delta // 2) // delta for yy in y]
            else:
                prediction = [(yy - theta * ww + delta // 2) // delta for yy, ww in zip(y, wrap)]
            carry = [center(a - p, big_m) for a, p in zip(ch, prediction)]
            assert max(abs(x) for x in carry) <= variant["cap"], (name, max(abs(x) for x in carry), variant["cap"])
            stats["max_carry", name] = max(stats.get(("max_carry", name), 0), max(abs(x) for x in carry))
            # verifier: h = c_last^{-1} (prediction + carry) mod 2^w, in [-M/2, M/2)
            rhs = [(p + k) % big_m for p, k in zip(prediction, carry)]
            recovered = negacyclic(inverse, rhs, big_m)
            recovered = [x - big_m if x >= big_m // 2 else x for x in recovered]
            assert recovered == h, name
            if name == "carry and wrap":
                # a different wrap moves the prediction by more than any carry can absorb
                for shift in (-1, 1):
                    moved = [(yy - theta * (ww + shift) + delta // 2) // delta for yy, ww in zip(y, wrap)]
                    assert all(2 * variant["cap"] < abs(a - b) < big_m - 2 * variant["cap"]
                               for a, b in zip(prediction, moved))
            carries[name] += carry
    for name, variant in schedule.variants.items():
        vector = carries[name] + (wraps if name == "carry and wrap" else [])
        payload = ceil_div(rice_bits(vector, variant["low_bits"]), 8)
        assert payload <= variant["budget_bytes"], (name, payload, variant["budget_bytes"])
        stats.setdefault(("payload", name), []).append(payload)


def run_case(case, rng):
    name, d, rank, blocks, pm1, pm2, drop, route, cap_s = case
    schedule = Schedule(*case)
    q = schedule.q
    images = [[[rng.randrange(q) for _ in range(d)] for _ in range(rank)] for _ in range(blocks)]
    # some coefficients in the top Delta values below q, where the residual is not uniform
    for j in range(min(d, 8)):
        images[0][0][j] = q - 1 - j % schedule.delta
    u, g, v, r = truncate(schedule, rng, blocks, rank, d, images)
    stats = {"gate_failures": 0, "max_wrap": 0}
    for _ in range(ATTEMPTS):
        attempt(schedule, rng, blocks, rank, d, pm1, pm2, images, u, g, v, r, stats)
    failures = stats["gate_failures"]
    for _ in range(GATE_SAMPLES):
        cs = [challenge(rng, d, pm1, pm2) for _ in range(blocks)]
        failures += not gate_passes(schedule, folded_residual(cs, r, rank, d))
    chosen = schedule.variants[schedule.scheduled]
    payloads = stats["payload", schedule.scheduled]
    mean_payload = sum(payloads) / len(payloads)
    others = "; ".join(
        f"{key}: cap {val['cap']}, max {stats['max_carry', key]}, "
        f"{8 * sum(stats['payload', key]) / len(stats['payload', key]) / schedule.coefficients:.2f} bits"
        for key, val in schedule.variants.items()
    )
    print(
        f"{name} d={d} rank={rank} blocks={blocks} ({pm1},{pm2}) d_t={drop} {route} | "
        f"gate failures {failures}/{ATTEMPTS + GATE_SAMPLES} | scheduled: {schedule.scheduled}, "
        f"Rice parameter {chosen['low_bits']}, payload mean {mean_payload:.0f} max {max(payloads)} bytes, "
        f"planner estimate {chosen['estimate_bytes'] - 4}, budget {chosen['budget_bytes']} | "
        f"max |Q| {stats['max_wrap']} of {schedule.q_cap} | {others}"
    )
    return failures, mean_payload, chosen["estimate_bytes"] - 4


def zero_images(rng):
    """All-zero inner images, and residuals at the edge of the range.

    With the dither, all-zero inner images have a folded residual at the model
    mean. Residuals of size Delta / 2 with independent signs, which only an
    input chosen against the matrix could have without the dither, give three
    times the mean and fail the gate.
    """
    case = ("fp64", 64, 8, 5, 31, 11, 8, "L2", 2417093711)
    name, d, rank, blocks, pm1, pm2, drop, route, cap_s = case
    schedule = Schedule(*case)
    images = [[[0] * d for _ in range(rank)] for _ in range(blocks)]
    _, _, _, r = truncate(schedule, rng, blocks, rank, d, images)
    cs = [challenge(rng, d, pm1, pm2) for _ in range(blocks)]
    with_dither = sum(x * x for row in folded_residual(cs, r, rank, d) for x in row)
    half = schedule.delta // 2
    edge = [[[rng.choice((-half, half - 1)) for _ in range(d)] for _ in range(rank)] for _ in range(blocks)]
    without = sum(x * x for row in folded_residual(cs, edge, rank, d) for x in row)
    mean = blocks * schedule.kappa * schedule.coefficients * (schedule.delta**2 + 2) / 12
    print(f"zero inner images, fp64: ||f||^2 over the model mean with the dither {with_dither / mean:.3f}, "
          f"with residuals at the edge of the range {without / mean:.3f}; cap over mean "
          f"{schedule.residual_cap / mean:.3f}")
    assert with_dither <= schedule.residual_cap < without


def main():
    rng = random.Random(20261230)
    for d in (16, 64):
        assert inverse_mod_power_of_two(challenge(rng, d, 5, 2), d, 40) is not None
        assert inverse_mod_power_of_two(challenge(rng, d, 6, 2), d, 40) is None
    total_failures = total_samples = 0
    for case in CASES:
        failures, payload, estimate = run_case(case, rng)
        total_failures += failures
        total_samples += ATTEMPTS + GATE_SAMPLES
        # the planner estimate is within 15% of the realized carry payload
        assert abs(payload - estimate) <= 0.15 * estimate, (case, payload, estimate)
    zero_images(rng)
    print(f"gate failures over all cases: {total_failures} of {total_samples}")
    assert total_failures * 1000 <= total_samples * 5
    print("all checks hold")


if __name__ == "__main__":
    main()
