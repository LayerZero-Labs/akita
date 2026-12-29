#!/usr/bin/env python3
"""Exact projection soundness of every topology pinned in akita-projection.

usage: topology_bound.py [TOPOLOGIES_RS]
       (default crates/akita-projection/src/plan/topologies.rs)

Statement. For every `CertifiedTopology` constant in TOPOLOGIES_RS, with g groups, widths
c_1, ..., c_L, grid exponent e, `rho_lb_num` and honest tiers, put
rho = (1/1024)^L (33/32)^e and eps_F = 1 - prod_i (1 - 2^-c_i). ALL CHECKS PASS proves:

 1. rho_lb_num <= 2^64 rho ("rho_lb"), so the plan's Q_z = ceil((C_z + 1) 2^64 / rho_lb_num)
    is at least Whiteout's Q_z = (C_z + 1) / rho.
 2. mult_num >= 2^32 rho for every honest tier ("lift slack"). Since
    C_z = ceil(H_z mult_num / 2^32), every admitted plan then has Q_z > H_z, which the
    interval argument of the integer lift lemma in specs/projected-l2-norm-check.md needs.
 3. For at least one scalar (K, t) in SCALARS, with Z_c distributed as
    Pr[Z_c <= u] = min(1, K^c e^(t u)) and Z_{c_1}, ..., Z_{c_L} independent,

        (eps_F + Pr[Z_{c_1} ... Z_{c_L} < rho])^g  <=  2^-136  ("certified").

    Whiteout's Lemma B.1 (ePrint 2026/3534), whose proof bounds the strict event
    prod Z < eta, makes this a bound on the probability that a vector with squared norm at
    least (C_z + 1) / rho, fixed before the cores, passes every group's image check. Its
    premises are the comparison law, which scalar_bound.py proves for both scalars through
    Aerie's Lemma A.2, and the threshold and fan-in conditions (13)-(14), which
    `ProjectionPlan::certify` checks for every plan (its Lemma A and Lemma B steps).
 4. With FastBool's scalar (K = 681/1250, t = 25123/10000) and no collapse term, which is
    what FastBool's clipped-energy certifier computes, the largest exponent meeting 2^-136 is
    the pinned e ("reproduced"). This ties each row to FastBool's certificate; it is not a
    soundness claim.

Argument for item 3. Each step names the check that supplies it.

 1. Grid law. On the grid a r^j (a = 1/1024, r = 33/32) let cdf(j) be an upper bound on
    min(1, K^c e^(t a r^j)), rounded up to a multiple of 2^-192; e^x is bounded above by a
    degree-n Taylor sum with upward-rounded terms plus a geometric remainder, valid for
    x < n + 2, which `GridLaw.exp_upper` checks at every point it evaluates. Zhat_c = 0 with
    probability cdf(0) and a r^j with probability cdf(j + 1) - cdf(j). For
    a r^j <= u < a r^(j+1), Pr[Zhat_c <= u] = cdf(j + 1) >= Pr[Z_c <= u], and likewise below
    a, so Zhat_c is stochastically below Z_c.
 2. Product law. By quantile coupling Zhat_i <= Z_i, so Pr[prod Z < rho] <= Pr[prod Zhat < rho]
    = Pr[some Zhat_i = 0] + Pr[sum_i j_i < e], an exact integer N over den = 2^(192 L) (the
    convolution of the integer masses).
 3. Collapse term. E = ceil(den eps_F), so (N + E) / den bounds one group's acceptance.
 4. The inequality (N + E)^g 2^136 <= den^g is compared as integers.
"""
import math
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction as F
from pathlib import Path

SOUNDNESS_BITS = 136
GRID_MIN = F(1, 1024)
GRID_RATIO = F(33, 32)
MASS_BITS = 192
WORK_BITS = 160
AERIE_SCALAR = ("K = 21/40, t = 3", F(21, 40), F(3))
FASTBOOL_SCALAR = ("K = 681/1250, t = 25123/10000", F(681, 1250), F(25123, 10000))
SCALARS = (AERIE_SCALAR, FASTBOOL_SCALAR)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = REPO_ROOT / "crates" / "akita-projection" / "src" / "plan" / "topologies.rs"


class CertificateError(Exception):
    """A load-bearing inequality of the certificate failed, or the input is malformed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CertificateError(message)


@dataclass(frozen=True)
class TopologyRow:
    ident: str
    groups: int
    widths: tuple[int, ...]
    exponent: int
    rho_lb_num: int
    mult_nums: tuple[int, ...]


@dataclass
class TopologyResult:
    rho: F
    rho_lb_tight: bool
    lift_slack: F
    bits: dict[str, float] = field(default_factory=dict)
    certified: list[str] = field(default_factory=list)
    reproduces: bool = False

    @property
    def lift_slack_bits_floor(self) -> float:
        """log2 of the lift slack, rounded down to two decimals."""
        return math.floor(100 * math.log2(self.lift_slack)) / 100


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def convolve(polys: list[list[int]], bound_bits: int) -> list[int]:
    """Exact product of nonnegative integer polynomials by Kronecker substitution."""
    length = 1 + sum(len(p) - 1 for p in polys)
    slot = (bound_bits + length.bit_length() * len(polys) + 16) // 8 + 1
    acc = 1
    for p in polys:
        acc *= int.from_bytes(b"".join(v.to_bytes(slot, "little") for v in p), "little")
    raw = acc.to_bytes((length + 1) * slot, "little")
    require(int.from_bytes(raw[length * slot:], "little") == 0, "Kronecker slots overflow")
    return [int.from_bytes(raw[i * slot:(i + 1) * slot], "little") for i in range(length)]


class GridLaw:
    """Upward-rounded grid laws Zhat_c for one scalar and one Taylor degree."""

    def __init__(self, K: F, t: F, degree: int):
        self.K, self.t, self.degree = K, t, degree
        self.exp_cache: dict[int, int] = {}

    def covers(self, j: int) -> bool:
        return self.t * GRID_MIN * GRID_RATIO**j < self.degree + 2

    def exp_upper(self, j: int) -> int:
        """2^WORK_BITS e^(t a r^j), rounded up."""
        if j not in self.exp_cache:
            x = self.t * GRID_MIN * GRID_RATIO**j
            require(x < self.degree + 2, "grid point outside the Taylor bound")
            n, d = x.numerator, x.denominator
            term = total = 1 << WORK_BITS
            for k in range(1, self.degree + 1):
                term = ceil_div(term * n, d * k)
                total += term
            omitted = ceil_div(term * n, d * (self.degree + 1))
            remainder = ceil_div(omitted * d * (self.degree + 2), d * (self.degree + 2) - n)
            self.exp_cache[j] = total + remainder
        return self.exp_cache[j]

    def masses(self, width: int) -> tuple[int, list[int]]:
        """(zero mass, masses at a r^j) of Zhat_width, as integers over 2^MASS_BITS."""
        full = 1 << MASS_BITS
        p = self.K**width

        def cdf(j: int) -> int:
            scaled = p.numerator * self.exp_upper(j) << MASS_BITS
            return min(full, ceil_div(scaled, p.denominator << WORK_BITS))

        zero = previous = cdf(0)
        masses = []
        j = 0
        while previous < full:
            current = cdf(j + 1)
            masses.append(current - previous)
            previous = current
            j += 1
        require(zero + sum(masses) == full, "grid masses do not sum to one")
        return zero, masses


def degree_for(K: F, t: F, widths: tuple[int, ...]) -> int:
    """The least supported Taylor degree whose range covers the grid points the laws reach."""
    for degree in (128, 768, 1536):
        law = GridLaw(K, t, degree)
        u_full = max(c * math.log(float(1 / K)) for c in widths) / float(t)
        j_full = math.ceil(math.log(u_full / float(GRID_MIN)) / math.log(float(GRID_RATIO))) + 2
        if law.covers(j_full):
            return degree
    raise CertificateError("no supported Taylor degree covers the grid")


class TailNumerators:
    """N(e): numerator over den of Pr[prod Zhat < a^L r^e] for one scalar and topology."""

    def __init__(self, K: F, t: F, widths: tuple[int, ...]):
        law = GridLaw(K, t, degree_for(K, t, widths))
        laws = [law.masses(c) for c in sorted(widths)]
        full = 1 << MASS_BITS
        self.den = full ** len(widths)
        positive = math.prod(full - zero for zero, _ in laws)
        self.base = self.den - positive
        coefficients = convolve([m for _, m in laws], MASS_BITS * len(widths))
        require(sum(coefficients) == positive, "convolution lost mass")
        self.prefix = [0]
        for c in coefficients:
            self.prefix.append(self.prefix[-1] + c)

    def at(self, e: int) -> int:
        return self.base + self.prefix[min(e, len(self.prefix) - 1)]


def collapse_numerator(widths: tuple[int, ...], den: int) -> int:
    eps = 1 - math.prod(1 - F(1, 2**c) for c in widths)
    return ceil_div(den * eps.numerator, eps.denominator)


def holds(numerator: int, den: int, groups: int) -> bool:
    return numerator**groups << SOUNDNESS_BITS <= den**groups


def bits(numerator: int, den: int, groups: int) -> float:
    return groups * (math.log2(den) - math.log2(numerator))


def parse_topologies(plan_rs: Path) -> list[TopologyRow]:
    text = plan_rs.read_text()
    blocks = re.findall(
        r"const (TOPOLOGY_\w+): CertifiedTopology = CertifiedTopology \{(.*?)\n\};", text, re.S)
    require(bool(blocks), f"no CertifiedTopology constants in {plan_rs}")

    def search(pattern: str, body: str, what: str) -> str:
        match = re.search(pattern, body, re.S)
        require(match is not None, f"missing {what}")
        return match.group(1).strip()

    def scalar(body: str, name: str) -> int:
        return int(search(rf"\b{name}: ([^,\n]+),", body, name).replace("_", ""))

    def tiers(body: str) -> tuple[int, ...]:
        named = re.search(r"\bhonest_tiers: (\w+),", body)
        if named:
            body = search(rf"const {named.group(1)}: &\[HonestCapTier\] = &\[(.*?)\n\];",
                          text, f"tier table {named.group(1)}")
        values = tuple(int(v.replace("_", "")) for v in re.findall(r"\bmult_num: ([\d_]+),", body))
        require(bool(values), "missing honest tiers")
        return values

    rows = []
    for ident, body in blocks:
        layers = scalar(body, "num_layers")
        widths = search(r"\bwidths: \[([^\]]*)\]", body, f"widths of {ident}")
        rows.append(TopologyRow(
            ident=ident,
            groups=scalar(body, "groups"),
            widths=tuple(int(w) for w in widths.split(","))[:layers],
            exponent=scalar(body, "rho_grid_exponent"),
            rho_lb_num=scalar(body, "rho_lb_num"),
            mult_nums=tiers(body),
        ))
    return rows


def check(row: TopologyRow) -> TopologyResult:
    g, widths, e = row.groups, row.widths, row.exponent
    rho = GRID_MIN ** len(widths) * GRID_RATIO**e
    require(F(row.rho_lb_num, 1 << 64) <= rho, f"{row.ident}: rho_lb exceeds rho")
    slack = min(F(m, 1 << 32) / rho for m in row.mult_nums)
    require(slack >= 1, f"{row.ident}: an honest tier admits Q_z <= H_z")
    result = TopologyResult(
        rho=rho,
        rho_lb_tight=row.rho_lb_num == math.floor(rho * (1 << 64)),
        lift_slack=slack,
    )

    for name, K, t in SCALARS:
        tail = TailNumerators(K, t, widths)
        numerator = tail.at(e) + collapse_numerator(widths, tail.den)
        result.bits[name] = bits(numerator, tail.den, g)
        if holds(numerator, tail.den, g):
            result.certified.append(name)
        if (name, K, t) == FASTBOOL_SCALAR:
            largest = max(x for x in range(len(tail.prefix)) if holds(tail.at(x), tail.den, g))
            result.reproduces = largest == e
    require(bool(result.certified), f"{row.ident}: no scalar certifies 2^-{SOUNDNESS_BITS}")
    require(result.reproduces, f"{row.ident}: clipped-energy exponent is not the pin")
    return result


def main() -> int:
    plan_rs = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PLAN
    try:
        for row in parse_topologies(plan_rs):
            result = check(row)
            print(f"{row.ident}: {row.groups} x {row.widths}, e = {row.exponent}, "
                  f"rho = {float(result.rho):.6f}, rho_lb tight: {result.rho_lb_tight}, "
                  f"lift slack Q_z/H_z > 2^{result.lift_slack_bits_floor:.2f}")
            for name, value in result.bits.items():
                mark = "certified" if name in result.certified else "not certified"
                print(f"    {name}: {value:.3f} bits with the collapse term ({mark})")
            print(f"    FastBool's exponent reproduced: {result.reproduces}")
    except CertificateError as error:
        print(f"CERTIFICATE FAILED: {error}", file=sys.stderr)
        return 1
    print(f"ALL CHECKS PASS: every pinned topology meets 2^-{SOUNDNESS_BITS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
