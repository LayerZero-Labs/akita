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
  the two generated SIS tables of the checked-out commit, read through
  table_structure_check.py (sections 3 and 4)

Sections printed:

  1  Euclidean-route matrices: how many get a lower rank, by extraction
     constant and by table ladder (Parts 1 and 2)
  2  Euclidean-route terminals: the best (rank, d_t, mode) of Part 5 and the
     bytes it saves, by extraction constant and ladder, for every terminal
     row and every rank from 1 to 20
  3  infinity-route terminals: the bytes Part 5 saves, both modes, every rank
     from the terminal's rank to 20
  4  infinity-route matrices priced on the Euclidean table (Part 3), with the
     operator-norm threshold of the ring that the fold draws its challenges
     in, with the digits fixed and then with a sampled set of strides of
     Part 4
  5  infinity-route matrices: exact bound against table key, and the stride
     gadget with an unrestricted stride (Parts 1 and 4)
  6  the drop counts at which each carry variant of Part 5 is admissible
  7  figures that the spec derives from the above: the rounding loss of the
     Euclidean keys, the range of the Euclidean bounds, the rank frontier of
     the terminal shapes on the eighth-octave ladder, and the savings of
     section 2 as shares of the `t` section and of the terminal response,
     and the estimate of `z` at the cap S and at the joint cap S + R

The bytes of sections 2 and 3 are the `t` section, the digest of the last
block and the carry payload with its length, as Part 5 counts them:

  off          (B - 1) a W / 8 + 32
  Recomputed   ceil((B - 1) a w / 8) + 32 + 4 + ceil(a c / 8)
  Sent         ceil(B a w / 8)

with a = rank * d coefficients in one inner image, w = W - d_t, and c the
planner's carry bits per coefficient.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/exact_pricing.py
"""
import bisect
import collections
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = {"Q32Offset99": "q32", "Q64Offset59": "q64", "Q128Offset6A23801F": "q128"}
MODULUS = {"q32": (32, 99), "q64": (64, 59), "q128": (128, 0x6A23801F)}
# certified operator-norm threshold of the filtered family, by the dimension
# of the ring the challenge is drawn in
OPERATOR_BOUND = {64: 18, 128: 13}
# the production family of each draw dimension, as the census prints it; the
# filtered family of dimension 64 is (31, 11)
DRAW_DIMENSION = {"31+10": 64, "31+11": 64, "31+0": 128, "23+0": 256, "19+0": 512, "16+0": 1024, "14+0": 2048}
MAX_RANK = 20  # SIS_MAX_MODULE_RANK
DIGEST_BYTES = 32
CARRY_LENGTH_BYTES = 4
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


def carry_variants(profile, drop, blocks, omega, kappa, f_max):
    """Admissible carry variants as (planner bits per coefficient, name), carry-only first."""
    width_bits, theta = MODULUS[profile]
    delta = 1 << drop
    q_cap = omega // 2 + 1
    variance = ceil_div((blocks + 1) * kappa, 12) + 1
    low_bits = rice_parameter(variance)
    options = []
    cap = ceil_div(theta * q_cap, delta) + ceil_div(f_max, delta) + 1
    if cap <= 2**15 - 2 and 2 * cap < 1 << (width_bits - drop):
        options.append((rice_parameter(variance + ceil_div(theta**2 * kappa, 12 * delta**2)) + 2, "carry"))
    cap = ceil_div(f_max, delta) + 1
    if (theta >= delta << 16 and cap <= 2**15 - 2 and 2 * cap < 1 << (width_bits - drop)
            and 2 * q_cap * theta + delta * (2 * cap + 1) < (1 << width_bits) - theta):
        options.append((2 * low_bits + 3, "carry and wrap"))
    return options


def carry_bits(profile, drop, blocks, omega, kappa, f_max):
    """Planner estimate of carry bits per coefficient, or None if no variant is admissible."""
    options = carry_variants(profile, drop, blocks, omega, kappa, f_max)
    return min(options)[0] if options else None


def residual_cap(blocks, kappa, coefficients, drop):
    """R of the Euclidean gate ||f||^2 <= R: the uniform mean plus four standard deviations."""
    delta = 1 << drop
    mean = ceil_div(blocks * kappa * coefficients * (delta * delta + 2), 12)
    return mean + ceil_div(4 * mean * isqrt_ceil(2 * coefficients), coefficients)


def residual_cap_inf(blocks, kappa, drop):
    """R_inf of the infinity gate |f| <= R_inf: six standard deviations of the uniform model."""
    delta = 1 << drop
    return isqrt_ceil(3 * blocks * kappa * (delta * delta + 2))


def mode_bytes(profile, coefficients, blocks, drop, bits):
    """Bytes of (Recomputed, Sent) at one drop count; Recomputed is None without a carry variant."""
    width_bits, _ = MODULUS[profile]
    kept = width_bits - drop
    sent = ceil_div(blocks * coefficients * kept, 8)
    if bits is None:
        return None, sent
    carry = CARRY_LENGTH_BYTES + ceil_div(coefficients * bits, 8)
    return ceil_div((blocks - 1) * coefficients * kept, 8) + DIGEST_BYTES + carry, sent


def off_bytes(profile, coefficients, blocks):
    return (blocks - 1) * coefficients * MODULUS[profile][0] // 8 + DIGEST_BYTES


def best_truncation(profile, d, width, blocks, omega, kappa, cap_s, num, den, steps, ranks=None):
    """Best (bytes, rank, d_t, mode) over `ranks` (default 1 to 20) on a Euclidean-route terminal.

    The bytes are the t section, the digest and the carry. Ties go to the
    smaller rank, then the smaller d_t, then Recomputed. Returns None when no
    rank of the domain is secure.
    """
    width_bits, theta = MODULUS[profile]
    gamma = OPERATOR_BOUND[d]
    best = None
    for candidate in ranks or range(1, MAX_RANK + 1):
        # the rank must be secure without truncation at width m
        if num * gamma * gamma * cap_s > den * ladder_max_key(profile, d, candidate, width, steps):
            continue
        coefficients = candidate * d
        options = [(off_bytes(profile, coefficients, blocks), candidate, 0, "off")]
        budget = ladder_max_key(profile, d, candidate, width + candidate, steps)
        for drop in range(1, width_bits - 15):
            residual = residual_cap(blocks, kappa, coefficients, drop)
            if num * gamma * gamma * (cap_s + residual) > den * budget:
                break
            if omega * (theta + (blocks << drop)) >= (1 << width_bits) - theta:
                break
            bits = carry_bits(profile, drop, blocks, omega, kappa, math.isqrt(residual))
            recomputed, sent = mode_bytes(profile, coefficients, blocks, drop, bits)
            if recomputed is not None:
                options.append((recomputed, candidate, drop, "Recomputed"))
            options.append((sent, candidate, drop, "Sent"))
        choice = min(options)
        if best is None or choice < best:
            best = choice
    return best


def section_2():
    print("2  Euclidean-route terminals: Part 5, best (rank, d_t, mode) and bytes saved (static)")
    print("   every terminal row is priced at its own cap S, over every rank from 1 to 20;")
    print("   a shape line gives the choices of its rows and the smallest and largest saving")
    groups = collections.OrderedDict()
    for r in CENSUS:
        if r["level"] != "T" or r["route"] != "L2":
            continue
        key = (PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"]), int(r["blocks"]), r["challenge"])
        groups.setdefault(key, []).append(r)
    higher_rank = 0
    for (profile, d, rank, width, blocks, family), rows in groups.items():
        omega, kappa = challenge(rows[0])
        caps = sorted({int(r["response_l2_sq_cap"]) for r in rows})
        t_bytes = int(rows[0]["t_bytes"])
        today = off_bytes(profile, rank * d, blocks)
        assert today == t_bytes + DIGEST_BYTES
        proofs = sorted(int(r["proof_bytes"]) for r in rows)
        print(f"   {profile} d={d} rank={rank} width={width} blocks={blocks} family={family} rows={len(rows)} "
              f"t_bytes={t_bytes} proof_bytes={proofs[0]}..{proofs[-1]} distinct S={len(caps)}")
        for name, num, den in CONSTANTS:
            cells = []
            for steps in (1, 4, 8):
                choices = collections.Counter()
                savings = []
                for cap_s in caps:
                    total, new_rank, drop, mode = best_truncation(
                        profile, d, width, blocks, omega, kappa, cap_s, num, den, steps)
                    count = sum(1 for r in rows if int(r["response_l2_sq_cap"]) == cap_s)
                    choices[(new_rank, drop, mode)] += count
                    savings.append(today - total)
                    # a rank above the smallest secure rank, chosen for the bytes
                    smallest = best_truncation(profile, d, width, blocks, omega, kappa, cap_s, num, den, steps,
                                               ranks=range(1, new_rank))
                    higher_rank += count * (smallest is not None)
                shown = ", ".join(f"rank {n} d_t {t} {m} x{c}" for (n, t, m), c in sorted(choices.items()))
                low, high = min(savings), max(savings)
                cells.append(f"ladder {steps}: {shown} saves {low}" + ("" if low == high else f"..{high}"))
            print(f"      C = {name}: " + " | ".join(cells))
    print(f"   choices (row, constant, ladder) at a rank above the smallest secure rank: {higher_rank}")


def section_3():
    import table_structure_check

    print("3  infinity-route terminals: Part 5, both modes, ranks from the terminal's rank to 20 (static)")
    print("   gate |f| <= R_inf; 'six sigma' is the rule of the spec, 'certain' the deterministic bound")
    table = table_structure_check.load("generated_sis_table")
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
        assert exact == int(rows[0]["key"])
        effective = table_structure_check.effective_rows(table[profile][d])[exact]
        width_bits, theta = MODULUS[profile]
        today = off_bytes(profile, rank * d, blocks)
        results = []
        for name in ("six sigma", "certain"):
            options = [(today, rank, 0, "off")]
            for candidate in range(rank, MAX_RANK + 1):
                if effective[candidate - 1] < width + candidate:
                    continue
                coefficients = candidate * d
                for drop in range(1, width_bits - 15):
                    r_inf = residual_cap_inf(blocks, kappa, drop) if name == "six sigma" else (blocks * omega << drop) // 2
                    if 8 * omega * r_inf > exact or omega * (theta + (blocks << drop)) >= (1 << width_bits) - theta:
                        break
                    bits = carry_bits(profile, drop, blocks, omega, kappa, r_inf)
                    recomputed, sent = mode_bytes(profile, coefficients, blocks, drop, bits)
                    if recomputed is not None:
                        options.append((recomputed, candidate, drop, "Recomputed"))
                    options.append((sent, candidate, drop, "Sent"))
            total, new_rank, drop, mode = min(options)
            results.append(f"{name}: rank {new_rank} d_t {drop} {mode} saves {today - total}")
        proofs = sorted(int(r["proof_bytes"]) for r in rows)
        secure = [n for n in range(rank, MAX_RANK + 1) if effective[n - 1] >= width + n]
        print(f"   {profile} d={d} rank={rank} width={width} blocks={blocks} family={family} b={basis} digits={digits} "
              f"rows={len(rows)} t_bytes={rows[0]['t_bytes']} proof_bytes={proofs[0]}..{proofs[-1]} "
              f"ranks secure at width m+n: {secure[0] if secure else '-'}..{secure[-1] if secure else '-'} | "
              + " | ".join(results))


def section_4():
    import bisect as _bisect

    import table_structure_check

    print("4  infinity-route matrices priced on the Euclidean table (Part 3) (static)")
    print("   bound = C * Gamma^2 * N * Z_inf^2, N = width * d, Z_inf = chunks * (b/2) * (b^digits - 1)/(b - 1)")
    print("   s is the dimension of the ring the fold draws its challenges in; Gamma(64) = 18, Gamma(128) = 13")
    counts = collections.Counter()
    wins = collections.defaultdict(collections.Counter)
    generated = table_structure_check.load("generated_l2_sis_table")
    for r in CENSUS:
        if r["route"] != "Linf":
            continue
        profile, d, rank, width = PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"])
        omega, _ = challenge(r)
        s = DRAW_DIMENSION[r["challenge"]]
        basis, digits, chunks = int(r["b"]), int(r["digits"]), int(r["chunks"])
        z_inf = (basis // 2) * ((basis**digits - 1) // (basis - 1)) * chunks
        counts[(profile, "0 matrices")] += 1
        if s not in OPERATOR_BOUND:
            continue
        counts[(profile, "1 with s in {64, 128}")] += 1
        if d in (256, 512):
            # no eighth-octave rows at these ring dimensions: the power-of-two table of main
            counts[(profile, "4 with s in {64, 128} and d in {256, 512}")] += 1
            rows = generated[profile][d]
            keys = sorted(rows)
            for name, num, den in CONSTANTS:
                bound = ceil_div(num * OPERATOR_BOUND[s] ** 2 * width * d * z_inf * z_inf, den)
                index = _bisect.bisect_left(keys, bound)
                priced = table_structure_check.first_match(rows[keys[index]], width) if index < len(keys) else None
                if priced is not None and priced < rank:
                    counts[(profile, "5 lower rank at d in {256, 512}, power-of-two keys", name)] += 1
        if d not in OPERATOR_BOUND:
            continue
        counts[(profile, "2 with s in {64, 128} and d in {64, 128}")] += 1
        counts[(profile, "2 of those, s < d")] += s < d
        thresholds = [("Gamma = omega, unfiltered", omega), ("Gamma(s), the fold's draw ring", OPERATOR_BOUND[s])]
        if s < d:
            thresholds.append(("Gamma(d), a candidate that draws in the matrix ring", OPERATOR_BOUND[d]))
        for gamma_name, gamma in thresholds:
            for name, num, den in CONSTANTS:
                bound = ceil_div(num * gamma * gamma * width * d * z_inf * z_inf, den)
                priced = ladder_min_rank(profile, d, bound, width, 8)
                assert priced is not None
                if priced < rank:
                    counts[(profile, "3 lower rank", gamma_name, name)] += 1
                    counts[(profile, "3 lower rank", gamma_name, name, "of those, at most 8 blocks")] += int(r["blocks"]) <= 8
                    wins[(gamma_name, name)][(profile, r["level"], d, s, width, basis, digits, rank, priced)] += 1
    for key in sorted(counts):
        print("   ", *key, counts[key])
    for key, shapes in sorted(wins.items()):
        print("   ", *key, "(profile, level, d, s, width, b, digits, rank, new rank): count")
        for shape, count in sorted(shapes.items()):
            print("      ", shape, count)
    # Parts 3 and 4 together: the same sampled strides as section 5. The
    # infinity route is priced at the exact bound of the stride, the
    # L2FromLinf route on the eighth-octave ladder with Gamma(s) and
    # Z_inf = chunks * (b/2) * (S_low + g). A matrix counts when, at some
    # sampled stride, L2FromLinf gives a lower rank than the infinity route
    # gives at that stride.
    print("   with a stride (Part 4), Gamma(s): L2FromLinf rank below the infinity-route rank at the same sampled stride")
    stride_counts = collections.Counter()
    for r in CENSUS:
        if r["route"] != "Linf":
            continue
        profile, d, rank, width = PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"])
        omega, _ = challenge(r)
        s = DRAW_DIMENSION[r["challenge"]]
        basis, digits, chunks = int(r["b"]), int(r["digits"]), int(r["chunks"])
        if s not in OPERATOR_BOUND or d not in OPERATOR_BOUND or digits < 2:
            continue
        top = basis ** (digits - 1)
        low = (top - 1) // (basis - 1)
        stride_counts[(profile, "matrices")] += 1
        for name, num, den in CONSTANTS:
            lower = False
            for stride in sampled_strides(top):
                linf = exact_min_rank("inf", profile, d, 4 * omega * ((top - 1) + (basis - 1) * stride) * chunks, width)
                z_inf = chunks * (basis // 2) * (low + stride)
                bound = ceil_div(num * OPERATOR_BOUND[s] ** 2 * width * d * z_inf * z_inf, den)
                priced = ladder_min_rank(profile, d, bound, width, 8)
                lower |= linf is not None and priced is not None and priced < linf
            stride_counts[(profile, name)] += lower
            stride_counts[(profile, name, "of those, at most 8 blocks")] += lower and int(r["blocks"]) <= 8
    for key in sorted(stride_counts):
        print("   ", *key, stride_counts[key])


def sampled_strides(top):
    return {1, max(1, top // 32), max(1, top // 16), max(1, top // 8), max(1, top // 4), max(1, top // 2), 3 * top // 4}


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
        lower = False
        for stride in sampled_strides(top):
            bound = 4 * omega * ((top - 1) + (basis - 1) * stride) * chunks
            priced = exact_min_rank("inf", profile, d, bound, width)
            lower |= priced is not None and priced < rank
        counts[which + ("lower rank at some tested stride",)] += lower
    for key in sorted(counts):
        print("   ", *key, counts[key])


def intervals(values):
    out, values = [], sorted(values)
    for value in values:
        if out and out[-1][1] == value - 1:
            out[-1][1] = value
        else:
            out.append([value, value])
    return ", ".join(str(a) if a == b else f"{a}..{b}" for a, b in out) or "none"


def section_6():
    print("6  Part 5: drop counts d_t at which each carry variant is admissible (preconditions 1 to 4)")
    print("   one line per terminal shape of the census; f_max is isqrt(R) or R_inf of that d_t")
    shapes = collections.OrderedDict()
    for r in CENSUS:
        if r["level"] != "T":
            continue
        key = (PROFILE[r["profile"]], r["route"], int(r["d"]), int(r["rank"]), int(r["blocks"]), r["challenge"])
        shapes.setdefault(key, r)
    for (profile, route, d, rank, blocks, family), r in shapes.items():
        omega, kappa = challenge(r)
        width_bits, theta = MODULUS[profile]
        coefficients = rank * d
        admissible = collections.defaultdict(list)
        for drop in range(1, width_bits - 15):
            if omega * (theta + (blocks << drop)) >= (1 << width_bits) - theta:
                break
            f_max = math.isqrt(residual_cap(blocks, kappa, coefficients, drop)) if route == "L2" \
                else residual_cap_inf(blocks, kappa, drop)
            for _, name in carry_variants(profile, drop, blocks, omega, kappa, f_max):
                admissible[name].append(drop)
        print(f"   {profile} {route} d={d} rank={rank} blocks={blocks} family={family}: "
              f"carry {intervals(admissible['carry'])} | carry and wrap {intervals(admissible['carry and wrap'])}")


def section_7():
    print("7  figures the spec derives (static)")
    l2 = [r for r in CENSUS if r["route"] == "L2"]
    loss = {1: [], 8: []}
    for r in l2:
        profile, d = PROFILE[r["profile"]], int(r["d"])
        bound = int(r["exact_bound"])
        for steps in loss:
            keys = [key for key, _ in ladder(profile, d, steps)]
            key = keys[bisect.bisect_left(keys, bound)]
            loss[steps].append(math.log2(key / bound))
    mean = {steps: sum(values) / len(values) for steps, values in loss.items()}
    print(f"   rounding loss of the key, bits of squared norm, {len(l2)} Euclidean-route matrices at C = 64: "
          f"power-of-two keys mean {mean[1]:.3f} max {max(loss[1]):.3f} | "
          f"eight keys per octave mean {mean[8]:.3f} max {max(loss[8]):.3f} | "
          f"mean recovered {mean[1] - mean[8]:.3f}")
    for name, num, den in CONSTANTS:
        bounds = [ceil_div(int(r["exact_bound"]) * num, 64 * den) for r in l2]
        print(f"   Euclidean bounds at C = {name}: 2^{math.log2(min(bounds)):.2f} to 2^{math.log2(max(bounds)):.2f}")
    part3 = []
    for r in CENSUS:
        s = DRAW_DIMENSION[r["challenge"]]
        if r["route"] != "Linf" or s not in OPERATOR_BOUND or int(r["d"]) not in OPERATOR_BOUND:
            continue
        basis, digits, chunks = int(r["b"]), int(r["digits"]), int(r["chunks"])
        z_inf = (basis // 2) * ((basis**digits - 1) // (basis - 1)) * chunks
        for name, num, den in CONSTANTS:
            part3.append(ceil_div(num * OPERATOR_BOUND[s] ** 2 * int(r["width"]) * int(r["d"]) * z_inf * z_inf, den))
    print(f"   Part 3 bounds with Gamma(s), d in {{64, 128}}, all three constants: "
          f"2^{math.log2(min(part3)):.2f} to 2^{math.log2(max(part3)):.2f}")
    print("   rank frontier of the Euclidean-route terminal shapes, eighth-octave ladder (ladder-derived):")
    print("   profile d rank width blocks rows | largest key at the rank | at the rank below | "
          "terminal bound at C = 64 | bits above the key of the rank below")
    shapes = collections.OrderedDict()
    for r in l2:
        if r["level"] == "T":
            key = (PROFILE[r["profile"]], int(r["d"]), int(r["rank"]), int(r["width"]), int(r["blocks"]))
            shapes.setdefault(key, []).append(r)
    for (profile, d, rank, width, blocks), rows in sorted(shapes.items()):
        at_rank = math.log2(ladder_max_key(profile, d, rank, width, 8))
        below = math.log2(ladder_max_key(profile, d, rank - 1, width, 8))
        bounds = [math.log2(int(r["exact_bound"])) for r in rows]
        print(f"   {profile} {d} {rank} {width} {blocks} {len(rows)} | 2^{at_rank:.3f} | 2^{below:.3f} | "
              f"2^{min(bounds):.2f} to 2^{max(bounds):.2f} | {min(bounds) - below:.2f} to {max(bounds) - below:.2f}")
    print("   Part 5 on the eighth-octave ladder: saving as a share of the t section and of the z, t and e payloads")
    for (profile, d, rank, width, blocks), rows in sorted(shapes.items()):
        omega, kappa = challenge(rows[0])
        t_bytes, payloads = int(rows[0]["t_bytes"]), {int(r["z_bytes"]) + int(r["t_bytes"]) + int(r["e_bytes"]) for r in rows}
        assert len(payloads) == 1
        cells = []
        for name, num, den in CONSTANTS:
            savings = set()
            for r in rows:
                best = best_truncation(profile, d, width, blocks, omega, kappa, int(r["response_l2_sq_cap"]), num, den, 8)
                savings.add((off_bytes(profile, rank * d, blocks) - best[0], best[1], best[2]))
            assert len(savings) == 1
            saving, new_rank, drop = savings.pop()
            cells.append(f"C = {name}: rank {new_rank} d_t {drop} saves {saving} B, "
                         f"{100 * saving / t_bytes:.1f}% of t, {100 * saving / payloads.copy().pop():.2f}% of the payloads")
        print(f"   {profile} d={d} rank={rank} blocks={blocks}: " + " | ".join(cells))
    print("   Part 5, the joint gate as an alternative: smallest estimate E(N, cap, k) of z over the window of Part 6,")
    print("   at cap S (separate caps) and at cap J = S + R (one joint check), C = 64, eighth-octave ladder")
    for (profile, d, rank, width, blocks), rows in sorted(shapes.items()):
        omega, kappa = challenge(rows[0])
        extra = set()
        for r in rows:
            cap_s, coords, scheduled = int(r["response_l2_sq_cap"]), int(r["z_coords"]), int(r["z_rice_low_bits"])
            best = best_truncation(profile, d, width, blocks, omega, kappa, cap_s, 64, 1, 8)
            joint = cap_s + residual_cap(blocks, kappa, best[1] * d, best[2])
            high = scheduled + 2
            at = [min((coords * (k + 1) + ((2 * math.isqrt(coords * cap)) >> k) + 7) // 8
                      for k in range(max(0, high - 6), high + 1)) for cap in (cap_s, joint)]
            extra.add((at[0], at[1], at[1] - at[0]))
        low, top = min(extra, key=lambda e: e[2]), max(extra, key=lambda e: e[2])
        print(f"   {profile} d={d} rank={rank} blocks={blocks}: the joint check adds {low[2]} B ({low[0]} at S, {low[1]} at J) "
              f"to {top[2]} B ({top[0]} at S, {top[1]} at J)")


def main():
    sys.path.insert(0, HERE)
    for section in (section_1, section_2, section_3, section_4, section_5, section_6, section_7):
        section()
        print()


if __name__ == "__main__":
    main()
