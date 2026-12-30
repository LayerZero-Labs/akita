#!/usr/bin/env python3
"""Structure of the two generated SIS tables of the checked-out commit.

Part 1 of specs/tier1-proof-size-optimizations.md adds keys to both tables
and states its rules on the *effective* rows, not on the generated rows.
This script measures what those rules rest on:

  1  Raw rows. A raw row is the list of widths that the estimator printed
     for one (ring dimension, key). The script counts the cells that break
     monotonicity: a width that falls when the rank rises, and a width that
     rises when the key rises.
  2  Effective rows. The effective width of (key, rank) is the largest raw
     width of that rank over all keys of the same profile and ring dimension
     that are at least the key. The script checks that the effective row
     is monotone in the key at every fixed rank, counts the cells where it
     differs from the raw row, and counts the catalog matrices whose rank it
     changes. The effective rows are not monotone in the rank: the script
     counts the cells where the effective width falls at the next rank, and
     prints the fixture that the explicit-rank rule of the spec is tested
     on. `explicit_rank_admits` is that rule.
  3  Total dimension. For ring dimensions d and 2d and ranks 2r and r the
     script compares width(2d, r) with floor(width(d, 2r) / 2), and counts
     the pairs that touch the search cap of the generator.
  4  Keys and stored size: the key count of the Euclidean ladder at 4, 8
     and 16 keys per octave over [2^32, 2^68), over every profile and on
     fp32, and how far the integer ladder is from an exact eighth of an
     octave, as a gap between adjacent keys and as the rounding loss of an
     integer bound.
  5  The role-A keys of the infinity-norm table. The script derives today's
     keys with a port of `derive_inner_coeff_linf_bounds`
     (crates/akita-params/src/sis/coverage.rs) and checks them against the
     generated table. It then derives the keys of Part 1, where the response
     differences lie on a quarter-octave ladder, and prints their counts, a
     golden list and a SHA-256 of every list. It also prints the largest
     rounding loss of an integer response difference D, log2(D' / D) for the
     registered difference D' that D rounds up to, over 6 <= D <= 2^33 - 1,
     and the loss of the differences below 6.

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/table_structure_check.py
"""
import collections
import csv
from fractions import Fraction
import hashlib
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
# the tree whose SIS tables are read: this checkout, or the pinned base that
# check_outputs.py --root names
ROOT = os.environ.get("AKITA_EVIDENCE_ROOT") or os.path.join(HERE, "..", "..", "..")
SIS = os.path.join(ROOT, "crates", "akita-params", "src", "sis")
PROFILES = ("q32", "q64", "q128")
CENSUS_PROFILE = {"Q32Offset99": "q32", "Q64Offset59": "q64", "Q128Offset6A23801F": "q128"}
ROW = re.compile(r"\((\d+), ([\d_]+)\) => Some\(&\[([^\]]*)\]\)")
SEARCH_CAP = 6_400_000_000_000  # SIS_REQUIRED_MAX_WIDTH


def load(folder):
    tables = {}
    for profile in PROFILES:
        rows = collections.defaultdict(dict)
        with open(os.path.join(SIS, folder, profile + ".rs")) as handle:
            for match in ROW.finditer(handle.read()):
                widths = [int(x.replace("_", "")) for x in match.group(3).split(",") if x.strip()]
                rows[int(match.group(1))][int(match.group(2).replace("_", ""))] = widths
        tables[profile] = rows
    return tables


def first_match(widths, width):
    for rank, supported in enumerate(widths, 1):
        if supported >= width:
            return rank
    return None


def explicit_rank_admits(effective_row, rank, pricing_width):
    """Explicit-rank admission of the spec: 1 <= rank <= 20 and effective(key, rank) >= pricing_width.

    The minimum-rank search is `first_match` on the same row. A rank above the
    first match is not admitted for that reason alone, because the effective
    rows are not monotone in the rank.
    """
    return 1 <= rank <= len(effective_row) and effective_row[rank - 1] >= pricing_width


def effective_rows(by_key):
    """Suffix maximum over the keys, rank by rank."""
    out, running = {}, None
    for key in sorted(by_key, reverse=True):
        row = by_key[key]
        running = list(row) if running is None else [max(a, b) for a, b in zip(running, row)]
        out[key] = list(running)
    return out


def section_raw(name, tables):
    print(f"1  raw rows of the {name} table")
    for profile in PROFILES:
        rank_breaks = key_breaks = cells = rows = 0
        for d, by_key in sorted(tables[profile].items()):
            keys = sorted(by_key)
            for index, key in enumerate(keys):
                row = by_key[key]
                rows += 1
                cells += len(row)
                rank_breaks += sum(1 for a, b in zip(row, row[1:]) if b < a)
                if index + 1 < len(keys):
                    key_breaks += sum(1 for a, b in zip(row, by_key[keys[index + 1]]) if b > a)
        print(f"   {profile}: rows {rows} cells {cells} | width falls at the next rank: {rank_breaks} "
              f"| width rises at the next key: {key_breaks}")


def section_effective(name, tables, census_route):
    print(f"2  effective rows of the {name} table")
    falls = {}
    for profile in PROFILES:
        changed = cells = rank_falls = 0
        for d, by_key in sorted(tables[profile].items()):
            effective = effective_rows(by_key)
            keys = sorted(by_key)
            for index, key in enumerate(keys):
                cells += len(by_key[key])
                changed += sum(1 for a, b in zip(by_key[key], effective[key]) if a != b)
                rank_falls += sum(1 for a, b in zip(effective[key], effective[key][1:]) if b < a)
                assert all(a <= b for a, b in zip(by_key[key], effective[key]))
                if index + 1 < len(keys):
                    # monotone in the key: a larger key never has a larger effective width
                    assert all(a >= b for a, b in zip(effective[key], effective[keys[index + 1]]))
                # first-match on the effective row equals the smallest first-match
                # rank over the raw rows of all keys at or above this one
                for width in sorted(set(by_key[key]) - {0}):
                    ranks = [first_match(by_key[k], width) for k in keys[index:]]
                    ranks = [r for r in ranks if r is not None]
                    assert first_match(effective[key], width) == (min(ranks) if ranks else None)
        falls[profile] = rank_falls
        print(f"   {profile}: cells {cells} | effective width differs from the raw width: {changed} "
              f"| effective width falls at the next rank: {rank_falls}")
    with open(os.path.join(HERE, "sizing-census-72d0519a4.tsv"), newline="") as handle:
        census = [r for r in csv.DictReader(handle, delimiter="\t") if r["route"] == census_route]
    lower = collections.Counter()
    for r in census:
        profile, d = CENSUS_PROFILE[r["profile"]], int(r["d"])
        by_key = tables[profile][d]
        key, width, rank = int(r["key"]), int(r["width"]), int(r["rank"])
        assert first_match(by_key[key], width) == rank
        effective = first_match(effective_rows(by_key)[key], width)
        assert effective <= rank
        lower[profile] += effective < rank
    print(f"   catalog matrices on this table: {len(census)} | with a lower rank on the effective row: "
          + ", ".join(f"{p} {lower[p]}" for p in PROFILES))
    return falls


def fixtures(tables):
    print("   regression fixtures, q32, d = 64 (raw width -> effective width):")
    by_key = tables["q32"][64]
    effective = effective_rows(by_key)
    for key, rank in ((1428, 4), (1484, 4), (52020, 4), (54060, 4), (104244, 4), (104244, 8)):
        print(f"      key {key} rank {rank}: {by_key[key][rank - 1]} -> {effective[key][rank - 1]}")
    assert by_key[1428][3] == 8 and by_key[1484][3] == 11 and effective[1428][3] == 11
    assert by_key[52020][2] == 5 and by_key[52020][3] == 0 and effective[52020][3] == 7
    # The effective row is not monotone in the rank. This is the largest key of
    # the cell, so its effective row is its raw row.
    key = 260046724
    by_key = tables["q32"][128]
    row = effective_rows(by_key)[key]
    assert key == max(by_key) and row == by_key[key]
    print(f"   explicit-rank fixture, q32, d = 128, key {key} (effective width by rank):")
    print("      " + ", ".join(f"rank {rank}: {row[rank - 1]}" for rank in (7, 8, 9, 10, 11, 12, 13)))
    assert [row[rank - 1] for rank in (7, 8, 11, 12)] == [8, 0, 14, 0]
    for width, smallest, rejected, admitted in ((8, 7, 8, 9), (14, 11, 12, 13)):
        assert first_match(row, width) == smallest
        assert explicit_rank_admits(row, smallest, width) and explicit_rank_admits(row, admitted, width)
        assert not explicit_rank_admits(row, rejected, width)
        print(f"      width {width}: the minimum-rank search returns {smallest}; an explicit rank {rejected} is "
              f"rejected (effective width {row[rejected - 1]}); an explicit rank {admitted} is admitted "
              f"(effective width {row[admitted - 1]})")


def section_total_dimension(name, tables):
    print(f"3  total dimension, {name} table: width(2d, r) against floor(width(d, 2r) / 2)")
    for profile in PROFILES:
        pairs = equal = capped = unequal_uncapped = 0
        table = tables[profile]
        for d in sorted(table):
            if 2 * d not in table:
                continue
            for key, row in table[d].items():
                other = table[2 * d].get(key)
                if other is None:
                    continue
                for rank in range(1, len(other) + 1):
                    if 2 * rank > len(row):
                        break
                    pairs += 1
                    source, derived = row[2 * rank - 1], other[rank - 1]
                    if derived == source // 2:
                        equal += 1
                    elif source >= SEARCH_CAP or derived >= SEARCH_CAP:
                        capped += 1
                    else:
                        unequal_uncapped += 1
        print(f"   {profile}: pairs {pairs} | equal {equal} | unequal with a width at the search cap {capped} "
              f"| unequal below the cap {unequal_uncapped}")


# ceil(2^(40 + i/8)) for i = 0..7
EIGHTH_MULTIPLIERS = (1099511627776, 1199025932246, 1307547050780, 1425890169699,
                      1554944255988, 1695678735019, 1849150772654, 2016513216443)
DENSE = range(32, 68)  # exponents p with eight keys per octave


def euclidean_ladder(largest_exponent):
    """The Euclidean keys of Part 1 up to 2^largest_exponent: dense on [2^32, 2^68), powers of two elsewhere."""
    keys = []
    for p in range(1, largest_exponent + 1):
        multipliers = EIGHTH_MULTIPLIERS if p in DENSE else EIGHTH_MULTIPLIERS[:1]
        keys += [-(-(mult << p) >> 40) for mult in multipliers]
    return keys


def section_ladder_precision():
    for i, mult in enumerate(EIGHTH_MULTIPLIERS):
        assert (mult - 1) ** 8 < 2 ** (320 + i) <= mult**8
    keys = euclidean_ladder(84)
    assert keys == sorted(set(keys)) and len(keys) == 336
    dense = [k for k in keys if (1 << 32) <= k <= (1 << 68)]
    # gap between adjacent keys, in bits of squared norm, minus one eighth
    gaps = [(math.log2(b) - math.log2(a) - 0.125, a, b) for a, b in zip(dense, dense[1:])]
    worst = max(gaps)
    print(f"   Euclidean ladder, dense interval: largest gap between adjacent keys is 1/8 bit plus "
          f"{worst[0]:.3e} bits, between {worst[1]} and {worst[2]}")
    # rounding loss of an integer bound: the worst bound is one above the previous key
    losses = [(math.log2(b) - math.log2(a + 1) - 0.125, a, b) for a, b in zip(dense, dense[1:])]
    worst_loss = max(losses)
    print(f"   Euclidean ladder, dense interval: largest rounding loss of an integer bound is 1/8 bit plus "
          f"{worst_loss[0]:.3e} bits (a bound of {worst_loss[1] + 1}, key {worst_loss[2]})")
    assert 2.0e-10 < worst[0] < 2.1e-10 and worst[1:] == (4683695048, 5107605668)
    assert worst_loss[0] < 1.2e-12
    # above the dense interval the keys are the powers of two of main
    assert [k for k in keys if k > 1 << 68] == [1 << p for p in range(69, 85)]
    print("   Euclidean ladder: above 2^68 the keys are the powers of two 2^69 to 2^84, as on main; "
          "below 2^32 the powers of two 2^1 to 2^31")
    for name, largest in (("fp64 and fp128", 84), ("fp32", 63)):
        octaves = len([p for p in DENSE if p <= largest])
        counts = {steps: largest + octaves * (steps - 1) for steps in (4, 8, 16)}
        assert counts[8] == len(euclidean_ladder(largest))
        print(f"   Euclidean key count on {name} at 4, 8 and 16 keys per octave: "
              + ", ".join(str(counts[steps]) for steps in (4, 8, 16)))


def section_keys(l2, linf):
    print("4  keys and stored size")
    section_ladder_precision()
    for profile in PROFILES:
        keys = sorted({k for rows in l2[profile].values() for k in rows})
        assert all(k & (k - 1) == 0 for k in keys)
        dims = sorted(l2[profile])
        ladder = sum(8 if 32 <= k.bit_length() - 1 < 68 else 1 for k in keys)
        totals = sorted({d * rank for d in dims for rank in range(1, 21)})
        print(f"   Euclidean {profile}: ring dimensions {dims} | keys {len(keys)} "
              f"(2^{keys[0].bit_length() - 1} to 2^{keys[-1].bit_length() - 1}) | keys on the eighth-octave ladder {ladder} "
              f"| cells per key {20 * len(dims)} | distinct total dimensions {len(totals)}")
        keys = {d: len(rows) for d, rows in sorted(linf[profile].items())}
        print(f"   infinity {profile}: keys per ring dimension {keys}")
    for folder in ("generated_l2_sis_table", "generated_sis_table"):
        sizes = {name: os.path.getsize(os.path.join(SIS, folder, name))
                 for name in ("mod.rs", "q32.rs", "q64.rs", "q128.rs")}
        print(f"   {folder}: " + ", ".join(f"{n} {s}" for n, s in sizes.items()) + f" | total {sum(sizes.values())} bytes")


# Port of crates/akita-params/src/sis/coverage.rs and of the production
# challenge ladder of crates/akita-challenges/src/config.rs.
CHALLENGE_L1 = {64: 51, 128: 31, 256: 23, 512: 19, 1024: 16, 2048: 14}
D64_SELECTIVE_L2_L1 = 53
GADGET_ANCHORS = {3, 7, 15, 31, 63, 127, 255}
EXPONENTS = (3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 21, 24, 25, 27, 28, 30, 32, 33)
Q128_REFINEMENTS = ((64, 417_384), (64, 1_670_760), (64, 3_341_520), (256, 416_976),
                    (256, 753_480), (256, 3_341_520), (512, 15_624), (512, 416_976))
MAX_DIFFERENCE = (1 << 33) - 1
PROFILE_MAX = {"q32": 268_435_455, "q64": 2_199_023_255_551, "q128": 17_592_186_044_415}
EXTENSION_DEGREE = {"q32": 4, "q64": 2, "q128": 1}
# ceil(2^(40 + i/8)) for i = 0, 2, 4, 6
QUARTER_MULTIPLIERS = (1099511627776, 1307547050780, 1554944255988, 1849150772654)


def today_differences():
    return [(1 << exponent) - 1 for exponent in EXPONENTS]


def ladder_differences():
    """Part 1: D(p, i) = ceil(2^p * mult_i / 2^40) - 1 for p = 3..32, and 2^33 - 1."""
    out = [-(-(mult << p) >> 40) - 1 for p in range(3, 33) for mult in QUARTER_MULTIPLIERS]
    return out + [MAX_DIFFERENCE]


def inner_keys(profile, d, differences):
    bounds = set()
    for challenge_dimension, l1 in CHALLENGE_L1.items():
        if challenge_dimension == d or d % (EXTENSION_DEGREE[profile] * challenge_dimension) == 0:
            bounds |= {4 * l1 * x for x in differences if x <= MAX_DIFFERENCE}
    if d == 64:
        bounds |= {4 * D64_SELECTIVE_L2_L1 * x for x in differences if x <= MAX_DIFFERENCE}
    if profile == "q128":
        bounds |= {bound for dimension, bound in Q128_REFINEMENTS if dimension == d}
    return sorted(x for x in bounds if x <= PROFILE_MAX[profile])


def section_infinity_ladder(linf):
    print("5  role-A keys of the infinity-norm table: today, and on the quarter-octave ladder of Part 1")
    for i, mult in enumerate(QUARTER_MULTIPLIERS):
        assert (mult - 1) ** 8 < 2 ** (320 + 2 * i) <= mult**8
    differences = ladder_differences()
    assert len(differences) == len(set(differences)) == 121 and differences == sorted(differences)
    assert set(today_differences()) <= set(differences)
    total_today = total_new = 0
    for profile in PROFILES:
        for d, rows in sorted(linf[profile].items()):
            today = inner_keys(profile, d, today_differences())
            if not today:
                continue
            assert set(today) | (GADGET_ANCHORS | {1}) >= set(rows) >= set(today)
            new = inner_keys(profile, d, differences)
            assert set(today) <= set(new)
            total_today += len(today)
            total_new += len(new)
            digest = hashlib.sha256(",".join(map(str, new)).encode()).hexdigest()
            print(f"   {profile} d={d}: keys today {len(today)} | on the ladder {len(new)} | "
                  f"largest {new[-1]} | sha256 of the comma-separated list {digest}")
    print(f"   all cells: keys today {total_today} | on the ladder {total_new}")
    print("   response differences of the first three octaves: " + ", ".join(map(str, differences[:12])))
    # The worst integer of a gap (a, b] is a + 1. Below the first registered
    # difference every D rounds up to 7.
    worst = max((Fraction(b, a + 1), a + 1, b) for a, b in zip(differences, differences[1:]))
    worst = max(worst, (Fraction(differences[0], 6), 6, differences[0]))
    assert worst[0] ** 4 <= 2
    print(f"   rounding loss of a response difference D with 6 <= D <= {MAX_DIFFERENCE}: at most "
          f"{math.log2(worst[0]):.6f} bits, at D = {worst[1]}, which rounds up to {worst[2]}")
    print("   below that interval: " + ", ".join(
        f"D = {x} loses {math.log2(differences[0] / x):.3f} bits" for x in range(1, 6)))
    golden = inner_keys("q32", 128, differences)
    print("   golden list, q32 d=128, first 16 keys: " + ", ".join(map(str, golden[:16])))
    print("   golden list, q32 d=128, last 4 keys: " + ", ".join(map(str, golden[-4:])))
    golden = inner_keys("q128", 64, differences)
    print("   golden list, q128 d=64, first 12 keys: " + ", ".join(map(str, golden[:12])))


def main():
    linf, l2 = load("generated_sis_table"), load("generated_l2_sis_table")
    section_raw("infinity-norm", linf)
    assert section_effective("infinity-norm", linf, "Linf") == {"q32": 13, "q64": 27, "q128": 0}
    fixtures(linf)
    print()
    section_raw("Euclidean", l2)
    assert section_effective("Euclidean", l2, "L2") == {"q32": 0, "q64": 0, "q128": 0}
    print()
    section_total_dimension("Euclidean", l2)
    section_total_dimension("infinity-norm", linf)
    print()
    section_keys(l2, linf)
    print()
    section_infinity_ladder(linf)
    print("all checks hold")


if __name__ == "__main__":
    main()
