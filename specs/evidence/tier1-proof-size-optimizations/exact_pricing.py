#!/usr/bin/env python3
"""Static pricing of the catalog's A matrices under the parts of
specs/tier1-proof-size-optimizations.md.

"Static" means that every schedule stays as it is on `main` (shapes, digits,
challenge families, witness lengths) and only the price of one A matrix
changes. The planner re-plans of `replan/` measure what happens when the
planner may also change the schedule.

Inputs, all in this folder:

  sizing-census-72d0519a4.tsv          one row per A matrix (sizing_census.py)
  exact-width-rows-72d0519a4.tsv       SIS estimator widths at bounds that are
                                       not table keys (exact_width_jobs.py and
                                       the estimator example in replan/)
  l2-eighth-octave-table-72d0519a4.tsv the Euclidean table on an eighth-octave
                                       ladder, ring dimensions 64 and 128

Sections printed:

  1  Euclidean-route matrices: how many get a lower rank, by extraction
     constant and by table ladder (Parts 1 and 2)
  2  Euclidean-route terminals: the best (rank, d_t, mode) of Part 5 and the
     bytes it saves, by extraction constant and ladder
  3  infinity-route terminals: the bytes Part 5 saves
  4  infinity-route matrices priced on the Euclidean table (Part 3)
  5  infinity-route matrices: exact bound against table key, and the stride
     gadget with an unrestricted stride (Parts 1 and 4)

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/exact_pricing.py
"""
import bisect
import collections
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = {"Q32Offset99": "q32", "Q64Offset59": "q64", "Q128Offset6A23801F": "q128"}
MODULUS = {"q32": (32, 99), "q64": (64, 59), "q128": (128, 0x6A23801F)}
OPERATOR_BOUND = {64: 18, 128: 13}
CONSTANTS = (("64", 64, 1), ("256/9", 256, 9), ("1543/100", 1543, 100))


def read_tsv(name):
    with open(os.path.join(HERE, name), newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


CENSUS = read_tsv("sizing-census-72d0519a4.tsv")
EXACT = collections.defaultdict(dict)  # (norm, profile, d, bound) -> {rank: max width}
for row in read_tsv("exact-width-rows-72d0519a4.tsv"):
    EXACT[(row["norm"], row["profile"], int(row["d"]), int(row["bound"]))][int(row["rank"])] = int(row["max_width"])
LADDER = collections.defaultdict(list)  # (profile, d) -> [(key, step in octave, widths)]
for row in read_tsv("l2-eighth-octave-table-72d0519a4.tsv"):
    LADDER[(row["profile"], int(row["d"]))].append(
        (int(row["collision_l2_sq"]), [int(x) for x in row["max_width_by_rank"].split(",")])
    )
for entries in LADDER.values():
    entries.sort()
    step = 0
    for index, (key, widths) in enumerate(entries):
        step = 0 if key & (key - 1) == 0 else step + 1
        entries[index] = (key, step, widths)


def isqrt_ceil(value):
    root = math.isqrt(value)
    return root if root * root == value else root + 1


def ceil_div(a, b):
    return -(-a // b)


def exact_min_rank(norm, profile, d, bound, width):
    """Smallest rank at the exact bound, or None where no row was generated."""
    rows = EXACT.get((norm, profile, d, bound))
    if not rows:
        return None
    ok = [rank for rank, supported in sorted(rows.items()) if supported >= width]
    return ok[0] if ok else max(rows) + 1


def ladder(profile, d, steps):
    """The Euclidean table with `steps` keys per octave (1, 2, 4 or 8)."""
    return [(key, widths) for key, step, widths in LADDER[(profile, d)] if step % (8 // steps) == 0]


def ladder_min_rank(profile, d, bound, width, steps):
    table = ladder(profile, d, steps)
    index = bisect.bisect_left([key for key, _ in table], bound)
    if index == len(table):
        return None
    for rank, supported in enumerate(table[index][1], 1):
        if supported >= width:
            return rank
    return None


def ladder_max_key(profile, d, rank, width, steps):
    """Largest ladder key at which `rank` supports `width`, or 0."""
    best = 0
    for key, widths in ladder(profile, d, steps):
        if rank <= len(widths) and widths[rank - 1] >= width:
            best = key
    return best


def challenge(row):
    pm1, pm2 = (int(x) for x in row["challenge"].split("+"))
    return pm1 + 2 * pm2, pm1 + 4 * pm2


def kind(row):
    return "terminal" if row["level"] == "T" else "fold"


def section_1():
    print("1  Euclidean-route matrices with a lower rank than on main (static)")
    print("   profile kind matrices | constant | exact bound | ladder 1, 2, 4, 8 keys per octave"
          " | at the exact bound, among matrices with at most 8 blocks")
    for profile in ("q128", "q32", "q64"):
        for which in ("fold", "terminal"):
            rows = [r for r in CENSUS if r["route"] == "L2" and PROFILE[r["profile"]] == profile and kind(r) == which]
            if not rows:
                continue
            for name, num, den in CONSTANTS:
                exact = narrow = 0
                by_ladder = dict.fromkeys((1, 2, 4, 8), 0)
                for r in rows:
                    d, rank, width = int(r["d"]), int(r["rank"]), int(r["width"])
                    bound = ceil_div(int(r["exact_bound"]) * num, 64 * den)
                    at_exact = exact_min_rank("l2", profile, d, bound, width)
                    assert at_exact is not None, (profile, d, bound)
                    exact += at_exact < rank
                    narrow += at_exact < rank and int(r["blocks"]) <= 8
                    for steps in by_ladder:
                        by_ladder[steps] += ladder_min_rank(profile, d, bound, width, steps) < rank
                print(f"   {profile} {which} {len(rows)} | {name} | {exact} | "
                      + ", ".join(str(by_ladder[s]) for s in (1, 2, 4, 8)) + f" | {narrow}")


def rice_parameter(variance):
    """Smallest k with sqrt(variance) <= 1.2863 * 2^k."""
    low_bits = 0
    while variance * 10**8 > 12863**2 * 4**low_bits:
        low_bits += 1
    return low_bits


def carry_bits(profile, drop, blocks, omega, kappa, f_max):
    """Planner estimate of carry bits per coefficient, or None if no variant is admissible."""
    width_bits, theta = MODULUS[profile]
    delta = 1 << drop
    q_cap = omega // 2 + 1
    variance = ceil_div((blocks + 1) * kappa, 12) + 1
    low_bits = rice_parameter(variance)
    options = []
    cap = ceil_div(theta * q_cap, delta) + ceil_div(f_max, delta) + 1
    if cap <= 2**15 - 2 and 2 * cap < 1 << (width_bits - drop):
        options.append(rice_parameter(variance + ceil_div(theta**2 * kappa, 12 * delta**2)) + 2)
    cap = ceil_div(f_max, delta) + 1
    if (theta >= delta << 16 and cap <= 2**15 - 2
            and 2 * q_cap * theta + delta * (2 * cap + 1) < (1 << width_bits) - theta):
        options.append(2 * low_bits + 3)
    return min(options) if options else None


def best_truncation(profile, d, rank, width, blocks, omega, kappa, cap_s, num, den, steps, ranks=None):
    """Best (bytes, rank, d_t, mode) over `ranks` (default: ranks near `rank`); bytes are t plus carry."""
    width_bits, theta = MODULUS[profile]
    gamma = OPERATOR_BOUND[d]
    best = None
    for candidate in ranks or range(max(1, rank - 3), rank + 4):
        # the rank must be secure without truncation at width m
        if num * gamma * gamma * cap_s > den * ladder_max_key(profile, d, candidate, width, steps):
            continue
        coefficients = candidate * d
        plain = (blocks - 1) * coefficients * width_bits // 8
        options = [(plain, candidate, 0, "Recomputed")]
        budget = ladder_max_key(profile, d, candidate, width + candidate, steps)
        for drop in range(1, width_bits - 15):
            delta = 1 << drop
            mean = ceil_div(blocks * kappa * coefficients * (delta * delta + 2), 12)
            residual = mean + ceil_div(4 * mean * isqrt_ceil(2 * coefficients), coefficients)
            joint = cap_s + residual
            if num * gamma * gamma * joint > den * budget:
                break
            if omega * (theta + blocks * delta) >= (1 << width_bits) - theta:
                break
            kept = width_bits - drop
            options.append((ceil_div(blocks * coefficients * kept, 8), candidate, drop, "Sent"))
            bits = carry_bits(profile, drop, blocks, omega, kappa, isqrt_ceil(joint))
            if bits is not None:
                carry = ceil_div(coefficients * bits, 8) + 4
                options.append((ceil_div((blocks - 1) * coefficients * kept, 8) + carry, candidate, drop, "Recomputed"))
        choice = min(options)
        if best is None or choice < best:
            best = choice
    return best


def section_2():
    print("2  Euclidean-route terminals: Part 5, best (rank, d_t, mode) and bytes saved (static)")
    groups = collections.OrderedDict()
    for r in CENSUS:
        if r["level"] != "T" or r["route"] != "L2":
            continue
        key = (PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"]), int(r["blocks"]), r["challenge"])
        groups.setdefault(key, []).append(r)
    for (profile, d, rank, width, blocks, family), rows in groups.items():
        omega, kappa = challenge(rows[0])
        cap_s = max(int(r["response_l2_sq_cap"]) for r in rows)
        t_bytes = int(rows[0]["t_bytes"])
        proofs = sorted(int(r["proof_bytes"]) for r in rows)
        print(f"   {profile} d={d} rank={rank} width={width} blocks={blocks} family={family} rows={len(rows)} "
              f"t_bytes={t_bytes} proof_bytes={proofs[0]}..{proofs[-1]}")
        for name, num, den in CONSTANTS:
            cells = []
            for steps in (1, 4, 8):
                total, new_rank, drop, mode = best_truncation(
                    profile, d, rank, width, blocks, omega, kappa, cap_s, num, den, steps)
                cells.append(f"ladder {steps}: rank {new_rank} d_t {drop} {mode} saves {t_bytes - total}")
            print(f"      C = {name}: " + " | ".join(cells))


def section_3():
    print("3  infinity-route terminals: Part 5 (static, at the terminal's rank)")
    print("   gate |f| <= R_inf; 'six sigma' is the rule of the spec, 'certain' the deterministic bound")
    groups = collections.OrderedDict()
    for r in CENSUS:
        if r["level"] != "T" or r["route"] != "Linf":
            continue
        key = (PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"]), int(r["blocks"]),
               r["challenge"], int(r["b"]), int(r["digits"]))
        groups.setdefault(key, []).append(r)
    for (profile, d, rank, width, blocks, family, basis, digits), rows in groups.items():
        omega, kappa = challenge(rows[0])
        exact = int(rows[0]["exact_bound"])
        fits = EXACT.get(("inf", profile, d, exact), {}).get(rank, 0) >= width + rank
        width_bits, _ = MODULUS[profile]
        results = []
        for name in ("six sigma", "certain"):
            best = (0, 0)
            for drop in range(1, width_bits - 15):
                delta = 1 << drop
                r_inf = isqrt_ceil(3 * blocks * kappa * delta * delta) if name == "six sigma" else blocks * omega * delta // 2
                if 8 * omega * r_inf > exact or not fits:
                    break
                bits = carry_bits(profile, drop, blocks, omega, kappa, r_inf)
                if bits is None:
                    continue
                saving = (blocks - 1) * rank * d * drop // 8 - (ceil_div(rank * d * bits, 8) + 4)
                best = max(best, (saving, drop))
            results.append(f"{name}: d_t {best[1]} saves {best[0]}")
        proofs = sorted(int(r["proof_bytes"]) for r in rows)
        print(f"   {profile} d={d} rank={rank} width={width} blocks={blocks} family={family} b={basis} digits={digits} "
              f"rows={len(rows)} t_bytes={rows[0]['t_bytes']} proof_bytes={proofs[0]}..{proofs[-1]} "
              f"secure at width m+n: {fits} | " + " | ".join(results))


def section_4():
    print("4  infinity-route matrices priced on the Euclidean table (Part 3), eighth-octave ladder (static)")
    print("   bound = C * Gamma^2 * N * Z_inf^2, Z_inf = (b/2) * (b^digits - 1)/(b - 1) * chunks")
    counts = collections.Counter()
    wins = collections.defaultdict(collections.Counter)
    for r in CENSUS:
        if r["route"] != "Linf":
            continue
        profile, d, rank, width = PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"])
        omega, _ = challenge(r)
        basis, digits, chunks = int(r["b"]), int(r["digits"]), int(r["chunks"])
        z_inf = (basis // 2) * ((basis**digits - 1) // (basis - 1)) * chunks
        counts[(profile, "matrices")] += 1
        if d not in OPERATOR_BOUND:
            continue
        counts[(profile, "with d in {64, 128}")] += 1
        for gamma_name, gamma in (("Gamma = omega", omega), ("Gamma = filtered", OPERATOR_BOUND[d])):
            for name, num, den in CONSTANTS:
                bound = ceil_div(num * gamma * gamma * width * d * z_inf * z_inf, den)
                priced = ladder_min_rank(profile, d, bound, width, 8)
                if priced is not None and priced < rank:
                    counts[(profile, gamma_name, name)] += 1
                    counts[(profile, gamma_name, name, "with at most 8 blocks")] += int(r["blocks"]) <= 8
                    wins[(gamma_name, name)][(profile, r["level"], d, width, basis, digits, rank, priced)] += 1
    for key in sorted(counts):
        print("   ", *key, counts[key])
    for key, shapes in wins.items():
        print("   ", *key, "(profile, level, d, width, b, digits, rank, new rank): count")
        for shape, count in sorted(shapes.items()):
            print("      ", shape, count)


def section_5():
    print("5  infinity-route matrices: exact bound against key, and an unrestricted stride (static)")
    counts = collections.Counter()
    for r in CENSUS:
        if r["route"] != "Linf":
            continue
        profile, d, rank, width = PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"])
        omega, _ = challenge(r)
        basis, digits, chunks = int(r["b"]), int(r["digits"]), int(r["chunks"])
        exact = int(r["exact_bound"])
        which = (profile, kind(r))
        counts[which + ("matrices",)] += 1
        at_exact = exact_min_rank("inf", profile, d, exact, width)
        assert at_exact is not None and at_exact <= rank, r
        counts[which + ("lower rank at the exact bound",)] += at_exact < rank
        if digits < 2:
            continue
        top = basis ** (digits - 1)
        strides = {1, max(1, top // 32), max(1, top // 16), max(1, top // 8), max(1, top // 4), max(1, top // 2), 3 * top // 4}
        lower = False
        for stride in strides:
            bound = 4 * omega * ((top - 1) + (basis - 1) * stride) * chunks
            priced = exact_min_rank("inf", profile, d, bound, width)
            lower |= priced is not None and priced < rank
        counts[which + ("lower rank at some tested stride",)] += lower
    for key in sorted(counts):
        print("   ", *key, counts[key])


def main():
    for section in (section_1, section_2, section_3, section_4, section_5):
        section()
        print()


if __name__ == "__main__":
    main()
