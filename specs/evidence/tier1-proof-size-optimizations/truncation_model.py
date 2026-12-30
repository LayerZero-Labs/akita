#!/usr/bin/env python3
"""Arithmetic model of truncated terminal inner images.

The model follows Part 5 (specs/truncated-terminal-inner-images.md). It does
not model the matrix A. It is a model of the arithmetic and of the size of
the folded residual, not a measurement of proofs: the acceptance rule of the
spec asks for that measurement from the implementation.

It runs three kinds of trial for each case of CASES.

Full arithmetic trials (ARITHMETIC per case). The inner images t_b are drawn
uniformly, with some coefficients placed in the top Delta values below q, and
the left side of the terminal A check is defined as sum_b c_b t_b mod q,
which is what an honest response satisfies. As in the protocol the inner
images, the dither and therefore the block residuals are fixed first, and
each trial draws fresh fold challenges. Each trial checks:

  1. every residual r = t - v lies in [-Delta/2, Delta/2);
  2. the identity Delta (c_last h) + f = Y + q Q over the integers;
  3. |Q| <= Q_cap, and the carry of each admissible variant is within its
     scheduled cap, whether or not the residual gate passes;
  4. the verifier's recovery of the last block from the carry reproduces the
     block the prover truncated;
  5. with the wrap, for every wrap that differs from the true one by 1 up to
     2 Q_cap in either direction, no carry within the cap gives the same
     right-hand side;
  6. the carry payload fits the scheduled byte budget.

Residual trials (RESIDUAL per case, by route). Each trial draws fresh residuals,
uniform in [-Delta/2, Delta/2), and fresh challenges, and applies the gate on
the folded residual f: ||f||^2 <= R on the Euclidean route, |f| <= R_inf on
the infinity route. A uniform residual is the exact distribution for an inner
image coefficient t <= q - Delta under a uniform dither. The gate is the same
in the Recomputed and the Sent mode, so these trials cover both.

Response trials (RESPONSE per Euclidean case). A witness is drawn once, with
independent rounded Gaussian coefficients whose variance makes the mean of
||z||^2 equal to the planner's honest mean, S * 39 / (40 * 1.03). The
residuals are drawn once. Each trial draws fresh challenges and applies both
checks of the verifier, ||z||^2 <= S and ||f||^2 <= R. The witness
distribution is an assumption of the model.

Challenges. An infinity-route terminal draws from its production family
without a filter, and the model does the same. A Euclidean-route terminal
draws from the filtered family; the model accepts a draw when the largest
absolute value of the challenge over the primitive 2d-th roots of unity,
computed in floating point, is at most the certified threshold (18 at
dimension 64, 13 at dimension 128). It builds a pool of POOL accepted draws
per family and takes the challenges of the residual and response trials from
the pool with replacement. The fixed-point predicate and the candidate stream
of the real sampler are not modeled.

What the three populations are, and what they are not. None of them is a
population of proofs.

  - A residual trial samples the residuals directly, uniform and independent,
    with no inner image and no dither behind them. The RESIDUAL trials of a
    case are independent of each other.
  - The RESPONSE trials of a case share one witness and one set of
    residuals. They differ only in the challenges, as the attempts of one
    proof do. They are 300 attempts on one input, not 300 inputs.
  - The ARITHMETIC trials of a case share one set of inner images and one
    dither, and differ only in the challenges.
  - Every filtered challenge of every trial comes from one pool of POOL
    draws per family, accepted by a floating-point predicate.

The failure count over all cases is the sum of the residual trials: the
Euclidean cases and the infinity cases are printed apart. The experiment of
the spec's acceptance rule is a different one: one observation per
independently seeded real proof. This script does not run it.

The script also checks, without sampling:

  - the budget of each carry variant equals the encoded length of a vector
    with every entry at the positive cap of its segment, and a vector at the
    negative caps is no longer;
  - at t = q - 1 and Delta = 2 both dither values give the residual -1, and
    for every t above q - Delta the residual stays in range;
  - a fold challenge is invertible modulo 2^w exactly when it has an odd
    number of odd coefficients;
  - all-zero inner images have a folded residual at the model mean;
  - the gate's margin over the part of the folded residual that the
    residuals of one proof fix, which every attempt of that proof shares.

For each case it prints the trial counts, the gate failures with the
one-sided 95% Clopper-Pearson upper bound on the failure rate, the largest
carry and wrap, and the carry payload next to the planner's estimate.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/truncation_model.py
"""
import array
import cmath
import math
import operator
import random
import sys

PROFILES = {
    # name: (W, theta) with q = 2^W - theta
    "fp32": (32, 99),
    "fp64": (64, 59),
    "fp128": (128, 0x6A23801F),
}
# certified operator-norm threshold of the filtered family, by ring dimension
OPERATOR_BOUND = {64: 18, 128: 13}
# (profile, d, rank, blocks, count of +-1, count of +-2, d_t, route, response cap S or None, width m)
# The Euclidean cases are the choices of exact_pricing.py section 2 at the
# constants 64, 256/9 and 1543/100; S is the largest cap of the shape in the
# census. The last three cases exercise the carry-only variant on fp128 and
# the infinity route.
CASES = [
    ("fp128", 64, 4, 6, 31, 11, 8, "L2", 1668080247, 256),
    ("fp128", 64, 4, 6, 31, 11, 10, "L2", 1668080247, 256),
    ("fp128", 64, 4, 7, 31, 11, 9, "L2", 1866692136, 256),
    ("fp32", 128, 8, 5, 31, 0, 9, "L2", 1135350370, 128),
    ("fp32", 128, 7, 5, 31, 0, 8, "L2", 1135350370, 128),
    ("fp32", 128, 7, 7, 31, 0, 7, "L2", 376929884, 128),
    ("fp32", 128, 6, 7, 31, 0, 6, "L2", 376929884, 128),
    ("fp64", 64, 8, 5, 31, 11, 8, "L2", 2417093711, 256),
    ("fp64", 64, 8, 6, 31, 11, 9, "L2", 2613109367, 256),
    ("fp128", 64, 4, 6, 31, 11, 24, "L2", 1668080247, 256),
    ("fp128", 64, 5, 22, 31, 10, 4, "Linf", None, 512),
    ("fp32", 128, 9, 58, 31, 0, 4, "Linf", None, 64),
]
ARITHMETIC = 6  # full arithmetic trials per case
RESIDUAL = {"L2": 10000, "Linf": 3000}  # residual trials per case, by route
RESPONSE = 300  # response trials per Euclidean case
POOL = 1500  # accepted filtered challenges per family
TARGET = 1e-3  # failure rate that the 95% upper bound must not exceed


def isqrt_ceil(value):
    root = math.isqrt(value)
    return root if root * root == value else root + 1


def ceil_div(a, b):
    return -(-a // b)


def negacyclic(a, b, modulus=None):
    """Product in Z[X]/(X^d + 1) of two coefficient lists; `a` may be a dict index -> value.

    Both factors are packed into one integer each, with a slot wide enough
    for every coefficient of the product, and multiplied once.
    """
    d = len(b)
    if isinstance(a, dict):
        dense = [0] * d
        for i, x in a.items():
            dense[i] = x
        a = dense
    slot = max(map(abs, a)).bit_length() + max(map(abs, b)).bit_length() + d.bit_length() + 2
    packed_a = packed_b = bias = 0
    for x, y in zip(reversed(a), reversed(b)):
        packed_a = (packed_a << slot) + x
        packed_b = (packed_b << slot) + y
    half = 1 << (slot - 1)
    for _ in range(2 * d):
        bias = (bias << slot) + half
    product = packed_a * packed_b + bias
    mask = (1 << slot) - 1
    wide = [((product >> (slot * k)) & mask) for k in range(2 * d)]
    out = [wide[k] - wide[k + d] for k in range(d)]
    return [v % modulus for v in out] if modulus else out


def challenge(rng, d, pm1, pm2):
    positions = rng.sample(range(d), pm1 + pm2)
    c = {p: rng.choice((1, -1)) for p in positions[:pm1]}
    c.update({p: rng.choice((2, -2)) for p in positions[pm1:]})
    return c


def operator_norm(c, d, roots):
    """Largest |c(zeta)| over the primitive 2d-th roots of unity, in floating point."""
    return max(abs(sum(v * roots[(p * (2 * j + 1)) % (2 * d)] for p, v in c.items())) for j in range(d // 2))


class Family:
    """A challenge family and, for a filtered family, a pool of accepted draws."""

    cache = {}

    def __init__(self, rng, d, pm1, pm2, filtered):
        self.d, self.pm1, self.pm2, self.filtered = d, pm1, pm2, filtered
        self.pool = []
        self.candidates = 0
        if filtered:
            roots = [cmath.exp(1j * math.pi * k / d) for k in range(2 * d)]
            while len(self.pool) < POOL:
                c = challenge(rng, d, pm1, pm2)
                self.candidates += 1
                if operator_norm(c, d, roots) <= OPERATOR_BOUND[d]:
                    self.pool.append(c)

    @classmethod
    def get(cls, rng, d, pm1, pm2, filtered):
        key = (d, pm1, pm2, filtered)
        if key not in cls.cache:
            cls.cache[key] = cls(rng, d, pm1, pm2, filtered)
        return cls.cache[key]

    def draw(self, rng):
        return rng.choice(self.pool) if self.filtered else challenge(rng, self.d, self.pm1, self.pm2)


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


def upper_bound(failures, trials):
    """One-sided 95% Clopper-Pearson upper bound on a failure rate."""
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        tail = sum(math.comb(trials, i) * p**i * (1 - p) ** (trials - i) for i in range(failures + 1))
        low, high = (p, high) if tail > 0.05 else (low, p)
    return high


class Schedule:
    """The values that the spec derives from the terminal schedule."""

    def __init__(self, name, d, rank, blocks, pm1, pm2, drop, route, cap_s, width):
        self.width_bits, self.theta = PROFILES[name]
        self.q = (1 << self.width_bits) - self.theta
        self.delta = 1 << drop
        self.kept = self.width_bits - drop
        self.modulus = 1 << self.kept
        self.omega, self.kappa = pm1 + 2 * pm2, pm1 + 4 * pm2
        self.coefficients = rank * d
        self.route = route
        self.cap_s = cap_s
        if route == "L2":
            mean = ceil_div(blocks * self.kappa * self.coefficients * (self.delta**2 + 2), 12)
            self.residual_cap = mean + ceil_div(4 * mean * isqrt_ceil(2 * self.coefficients), self.coefficients)
            self.f_max = math.isqrt(self.residual_cap)
        else:
            self.f_max = isqrt_ceil(3 * blocks * self.kappa * (self.delta**2 + 2))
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
            self.variants["carry"] = self.variant(cap, low_bits, [(self.coefficients, cap)], low_bits + 2)
        cap = ceil_div(self.f_max, self.delta) + 1
        if (self.theta >= self.delta << 16 and cap <= 2**15 - 2 and 2 * cap < self.modulus
                and 2 * self.q_cap * self.theta + self.delta * (2 * cap + 1) < self.q):
            segments = [(self.coefficients, cap), (self.coefficients, self.q_cap)]
            self.variants["carry and wrap"] = self.variant(cap, base, segments, 2 * base + 3)
        assert self.variants, "no admissible carry variant"
        # the smaller estimate; a tie goes to carry only, which is first
        self.scheduled = min(self.variants, key=lambda key: self.variants[key]["estimate_bytes"])

    def variant(self, cap, low_bits, segments, estimate_bits):
        budget_bits = sum(count * (((2 * largest) >> low_bits) + 1 + low_bits) for count, largest in segments)
        # a vector at the positive caps has exactly the budget, one at the negative caps is no longer
        top = [largest for count, largest in segments for _ in range(count)]
        assert rice_bits(top, low_bits) == budget_bits
        assert rice_bits([-x for x in top], low_bits) <= budget_bits
        return {
            "cap": cap,
            "low_bits": low_bits,
            "budget_bytes": ceil_div(budget_bits, 8),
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
        return sum(sum(map(operator.mul, row, row)) for row in f) <= schedule.residual_cap
    return max(max(map(abs, row)) for row in f) <= schedule.f_max


def arithmetic_trial(schedule, rng, blocks, rank, d, family, images, u, g, v, r, stats):
    q, delta, big_m, theta = schedule.q, schedule.delta, schedule.modulus, schedule.theta
    cs = [challenge(rng, d, family.pm1, family.pm2) for _ in range(blocks)]
    last = blocks - 1
    inverse = inverse_mod_power_of_two(cs[last], d, schedule.kept)
    f = folded_residual(cs, r, rank, d)
    stats["f_max_seen"] = max(stats["f_max_seen"], max(abs(x) for row in f for x in row))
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
            # the cap holds for every f within f_max; these trials stay within it
            assert max(abs(x) for x in carry) <= variant["cap"], (name, max(abs(x) for x in carry), variant["cap"])
            stats["max_carry", name] = max(stats.get(("max_carry", name), 0), max(abs(x) for x in carry))
            # verifier: h = c_last^{-1} (prediction + carry) mod 2^w, in [-M/2, M/2)
            rhs = [(p + k) % big_m for p, k in zip(prediction, carry)]
            recovered = negacyclic(inverse, rhs, big_m)
            recovered = [x - big_m if x >= big_m // 2 else x for x in recovered]
            assert recovered == h, name
            if name == "carry and wrap":
                # another wrap within the cap moves the prediction by more than two carries can absorb
                for shift in range(1, 2 * schedule.q_cap + 1):
                    for sign in (-1, 1):
                        moved = [(yy - theta * (ww + sign * shift) + delta // 2) // delta for yy, ww in zip(y, wrap)]
                        assert all(2 * variant["cap"] < abs(a - b) < big_m - 2 * variant["cap"]
                                   for a, b in zip(prediction, moved))
                stats["wrap_shifts"] = 4 * schedule.q_cap
            carries[name] += carry
    assert stats["f_max_seen"] <= schedule.f_max
    for name, variant in schedule.variants.items():
        vector = carries[name] + (wraps if name == "carry and wrap" else [])
        payload = ceil_div(rice_bits(vector, variant["low_bits"]), 8)
        assert payload <= variant["budget_bytes"], (name, payload, variant["budget_bytes"])
        stats.setdefault(("payload", name), []).append(payload)


class Packed:
    """Packed products at ring dimension d for the sampled trials.

    A ring element is one integer with a slot of 32 or 64 bits per
    coefficient. `largest` bounds the absolute value of every coefficient of
    a sum of products that `fold` returns.
    """

    def __init__(self, d, largest):
        self.d = d
        self.slot = 32 if largest < 1 << 30 else 64
        assert largest < 1 << (self.slot - 2)
        self.code = "I" if self.slot == 32 else "Q"
        assert array.array(self.code).itemsize * 8 == self.slot
        self.ones = sum(1 << (self.slot * k) for k in range(d))
        self.bias = sum(1 << (self.slot * k + self.slot - 2) for k in range(2 * d))

    def challenge(self, c):
        return sum(v << (self.slot * p) for p, v in c.items())

    def uniform(self, rng, drop):
        """A ring element with independent uniform coefficients in [0, 2^drop)."""
        return rng.getrandbits(self.slot * self.d) & (((1 << drop) - 1) * self.ones)

    def element(self, values):
        words = array.array(self.code, values)
        if sys.byteorder == "big":
            words.byteswap()
        return int.from_bytes(words.tobytes(), "little")

    def fold(self, packed_challenges, rows, offset):
        """sum_b c_b * (rows[b] - offset), reduced modulo X^d + 1, for rows with entries in [0, 2 * offset)."""
        total = sum(map(operator.mul, packed_challenges, rows))
        total -= offset * sum(packed_challenges) * self.ones
        words = array.array(self.code)
        words.frombytes((total + self.bias).to_bytes(2 * self.d * self.slot // 8, "little"))
        if sys.byteorder == "big":
            words.byteswap()
        return list(map(operator.sub, words[: self.d], words[self.d :]))


def residual_trials(schedule, rng, blocks, rank, d, drop, family):
    """Fresh uniform residuals and fresh challenges; returns the gate failures."""
    half = schedule.delta // 2
    packed = Packed(d, blocks * schedule.omega * schedule.delta)
    failures = 0
    for _ in range(RESIDUAL[schedule.route]):
        cs = [packed.challenge(family.draw(rng)) for _ in range(blocks)]
        f = [packed.fold(cs, [packed.uniform(rng, drop) for _ in range(blocks)], half) for _ in range(rank)]
        failures += not gate_passes(schedule, f)
    return failures


def response_trials(schedule, rng, blocks, rank, d, drop, family, width):
    """A fixed witness and fixed residuals, fresh challenges: both checks of the verifier."""
    half = schedule.delta // 2
    sigma = math.sqrt(schedule.cap_s * 39 / (40 * 1.03) / (blocks * schedule.kappa * width * d))
    offset = 1 << 16
    for_z = Packed(d, 2 * blocks * schedule.omega * offset)
    for_f = Packed(d, blocks * schedule.omega * schedule.delta)
    witness = [[for_z.element(round(rng.gauss(0, sigma)) + offset for _ in range(d)) for _ in range(blocks)]
               for _ in range(width)]
    residuals = [[for_f.uniform(rng, drop) for _ in range(blocks)] for _ in range(rank)]
    z_failures = f_failures = both = 0
    for _ in range(RESPONSE):
        cs = [family.draw(rng) for _ in range(blocks)]
        packed_z = [for_z.challenge(c) for c in cs]
        packed_f = [for_f.challenge(c) for c in cs]
        energy = 0
        for row in witness:
            z = for_z.fold(packed_z, row, offset)
            energy += sum(map(operator.mul, z, z))
        f = [for_f.fold(packed_f, row, half) for row in residuals]
        z_bad, f_bad = energy > schedule.cap_s, not gate_passes(schedule, f)
        z_failures += z_bad
        f_failures += f_bad
        both += z_bad and f_bad
    return z_failures, f_failures, both


def run_case(case, rng):
    name, d, rank, blocks, pm1, pm2, drop, route, cap_s, width = case
    schedule = Schedule(*case)
    q = schedule.q
    family = Family.get(rng, d, pm1, pm2, route == "L2")
    images = [[[rng.randrange(q) for _ in range(d)] for _ in range(rank)] for _ in range(blocks)]
    # some coefficients in the top Delta values below q, where the residual is not uniform
    for j in range(min(d, 8)):
        images[0][0][j] = q - 1 - j % schedule.delta
    u, g, v, r = truncate(schedule, rng, blocks, rank, d, images)
    stats = {"max_wrap": 0, "f_max_seen": 0, "wrap_shifts": 0}
    for _ in range(ARITHMETIC):
        arithmetic_trial(schedule, rng, blocks, rank, d, family, images, u, g, v, r, stats)
    failures = residual_trials(schedule, rng, blocks, rank, d, drop, family)
    trials = RESIDUAL[route]
    bound = upper_bound(failures, trials)
    chosen = schedule.variants[schedule.scheduled]
    payloads = stats["payload", schedule.scheduled]
    mean_payload = sum(payloads) / len(payloads)
    others = "; ".join(
        f"{key}: cap {val['cap']}, max {stats['max_carry', key]}, "
        f"{8 * sum(stats['payload', key]) / len(stats['payload', key]) / schedule.coefficients:.2f} bits, "
        f"budget {val['budget_bytes']}"
        for key, val in schedule.variants.items()
    )
    print(f"{name} d={d} rank={rank} blocks={blocks} ({pm1},{pm2}) d_t={drop} {route}")
    print(f"   residual trials {trials}, {'filtered' if family.filtered else 'unfiltered'} challenges: "
          f"gate failures {failures}, 95% upper bound {bound:.2e}")
    if route == "L2":
        z_failures, f_failures, both = response_trials(schedule, rng, blocks, rank, d, drop, family, width)
        print(f"   response trials {RESPONSE}: ||z||^2 > S on {z_failures}, ||f||^2 > R on {f_failures}, both on {both}")
    print(f"   arithmetic trials {ARITHMETIC}: scheduled variant {schedule.scheduled}, Rice parameter "
          f"{chosen['low_bits']}, payload mean {mean_payload:.0f} max {max(payloads)} bytes, planner estimate "
          f"{chosen['estimate_bytes'] - 4}, budget {chosen['budget_bytes']}; max |Q| {stats['max_wrap']} of "
          f"{schedule.q_cap}; max |f| {stats['f_max_seen']} of {schedule.f_max}; "
          f"wrap differences checked {stats['wrap_shifts']}")
    print(f"   variants: {others}")
    return failures, trials, bound, mean_payload, chosen["estimate_bytes"] - 4


def fixed_residuals():
    """How far the gate is above the part of the folded residual that one proof fixes.

    The block residuals are fixed before the nonce search. Over the challenges
    of one attempt the mean of ||f||^2 is kappa * sum_b ||r_b||^2, a sum of
    B n d independent terms over the residuals. The function prints, for each
    Euclidean case, the gate's margin R - mean in standard deviations of that
    sum, and for each infinity case the relative standard deviation of the
    variance of one coefficient of f, kappa / d * sum_b ||r_b[i]||^2.
    """
    for name, d, rank, blocks, pm1, pm2, drop, route, cap_s, width in CASES:
        schedule = Schedule(name, d, rank, blocks, pm1, pm2, drop, route, cap_s, width)
        half = schedule.delta // 2
        # exact moments of a uniform integer in [-half, half): sums of r^2 and r^4 over the range
        sum2 = 2 * (half * (half + 1) * (2 * half + 1) // 6) - half**2
        sum4 = 2 * (half * (half + 1) * (2 * half + 1) * (3 * half * half + 3 * half - 1) // 30) - half**4
        m2, m4 = sum2 / schedule.delta, sum4 / schedule.delta
        assert 12 * sum2 == schedule.delta * (schedule.delta**2 + 2)
        spread = math.sqrt(m4 - m2 * m2) / m2  # relative standard deviation of one r^2
        if route == "L2":
            terms = blocks * schedule.coefficients
            mean = schedule.kappa * terms * m2
            margin = (schedule.residual_cap - mean) / (mean * spread / math.sqrt(terms))
            print(f"fixed residuals, {name} rank={rank} blocks={blocks} d_t={drop}: the gate is "
                  f"{margin:.1f} standard deviations of kappa * sum ||r_b||^2 above its mean")
            assert margin >= 10
        else:
            relative = spread / math.sqrt(blocks * d)
            print(f"fixed residuals, {name} rank={rank} blocks={blocks} d_t={drop}: the variance of a coefficient "
                  f"of f has relative standard deviation {relative:.4f} over the residuals")
            assert relative <= 0.05


def boundary_inputs():
    """Residuals of the inner images in the top Delta values below q."""
    for name, (width_bits, theta) in PROFILES.items():
        q = (1 << width_bits) - theta
        # Delta = 2: the dither does not move the residual of t = q - 1
        residuals = set()
        for u in (0, 1):
            g = ((q - 1 + u) % q) // 2
            residuals.add(center(q - 1 - (2 * g + 1 - u), q))
        assert residuals == {-1}, (name, residuals)
        for drop in (1, 2, 5, 8):
            delta = 1 << drop
            for t in range(q - delta + 1, q):
                seen = []
                for u in range(delta):
                    g = ((t + u) % q) // delta
                    seen.append(center(t - (delta * g + delta // 2 - u), q))
                assert all(-delta // 2 <= x < delta // 2 for x in seen)
                # the residual is not uniform here: some value repeats
                assert len(set(seen)) < delta
            # one below the top range: uniform
            t = q - delta
            seen = {center(t - (delta * (((t + u) % q) // delta) + delta // 2 - u), q) for u in range(delta)}
            assert seen == set(range(-delta // 2, delta // 2))
    print("boundary inputs: at t = q - 1 and Delta = 2 the residual is -1 for both dither values; for every t "
          "above q - Delta the residual stays in [-Delta/2, Delta/2) and is not uniform; at t = q - Delta it is uniform")


def zero_images(rng):
    """All-zero inner images, and residuals at the edge of the range.

    With the dither, all-zero inner images have a folded residual at the model
    mean. Residuals of size Delta / 2 with independent signs, which only an
    input chosen against the matrix could have without the dither, give three
    times the mean and fail the gate.
    """
    case = ("fp64", 64, 8, 5, 31, 11, 8, "L2", 2417093711, 256)
    name, d, rank, blocks, pm1, pm2, drop, route, cap_s, width = case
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
    total_failures = total_trials = 0
    by_route = {"L2": [0, 0], "Linf": [0, 0]}
    for case in CASES:
        failures, trials, bound, payload, estimate = run_case(case, rng)
        total_failures += failures
        total_trials += trials
        by_route[case[7]][0] += failures
        by_route[case[7]][1] += trials
        # the acceptance rule of the spec, applied to the residual trials of the model
        assert bound <= TARGET, (case, failures, bound)
        # the planner estimate is within 10% of the mean carry payload of the arithmetic trials
        assert abs(payload - estimate) <= 0.10 * estimate, (case, payload, estimate)
    for (d, pm1, pm2, filtered), family in sorted(Family.cache.items()):
        if filtered:
            print(f"filtered family ({pm1},{pm2}) at dimension {d}: {POOL} accepted of {family.candidates} candidates "
                  f"at threshold {OPERATOR_BOUND[d]} (floating point)")
    fixed_residuals()
    boundary_inputs()
    zero_images(rng)
    print(f"residual-gate failures over all cases: {total_failures} of {total_trials} residual trials "
          f"(Euclidean cases: {by_route['L2'][0]} of {by_route['L2'][1]}; "
          f"infinity cases: {by_route['Linf'][0]} of {by_route['Linf'][1]})")
    print("all checks hold")


if __name__ == "__main__":
    main()
