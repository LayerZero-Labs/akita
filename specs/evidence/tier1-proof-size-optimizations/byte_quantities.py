#!/usr/bin/env python3
"""The three byte quantities of the terminal `z` payload, on the catalog.

specs/tier1-proof-size-optimizations.md separates three quantities:

  parser maximum                the scheduled byte budget `z_payload_bytes`,
                                which the parser and the prover enforce
  schedule-selection estimate   what the planner and the catalog's
                                `proof_bytes` count: on a Euclidean-route
                                terminal with one group,
                                min(budget, golomb_rice_l2_planner_payload_bytes)
  measured size                 the payload of a real proof

The estimate is `terminal_response_planner_bytes`
(crates/akita-params/src/layout/proof_size.rs), and the formula inside it is
`golomb_rice_l2_planner_payload_bytes`
(crates/akita-params/src/tail_golomb_rice_low_bits.rs):

    E(N, S, k) = floor( (N (k + 1) + ((2 isqrt(N S)) >> k) + 7) / 8 )

Sections printed:

  1  every Euclidean-route terminal of the census: budget, estimate, and
     which of the two the catalog counts
  2  Part 6: the estimate at each parameter of the window, and the change of
     the catalog's `proof_bytes` when the planner takes the smallest
  3  the terminal response as a share of `proof_bytes`, with `z` at the
     budget and with `z` at the estimate
  4  the measured payloads of replan/rice-measured.txt, each against the
     budget and the estimate of the catalog row whose schedule produced it

It needs only the Python standard library.

    python3 specs/evidence/tier1-proof-size-optimizations/byte_quantities.py
"""
import collections
import csv
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = {"Q32Offset99": "fp32", "Q64Offset59": "fp64", "Q128Offset6A23801F": "fp128"}
ORDER = ("fp32", "fp64", "fp128")


def estimate(coords, cap, low_bits):
    return (coords * (low_bits + 1) + ((2 * math.isqrt(coords * cap)) >> low_bits) + 7) // 8


def window(scheduled):
    high = scheduled + 2
    return max(0, high - 6), high


def terminals():
    with open(os.path.join(HERE, "sizing-census-72d0519a4.tsv"), newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["level"] == "T":
                yield row


def span(values):
    values = sorted(values)
    return f"{values[0]}" if values[0] == values[-1] else f"{values[0]} to {values[-1]}"


def section_1():
    print("1  Euclidean-route terminals: parser maximum and schedule-selection estimate of z")
    groups = collections.defaultdict(list)
    for row in terminals():
        if row["route"] != "L2":
            continue
        coords, cap = int(row["z_coords"]), int(row["response_l2_sq_cap"])
        scheduled, budget = int(row["z_rice_low_bits"]), int(row["z_bytes"])
        groups[PROFILE[row["profile"]]].append((budget, estimate(coords, cap, scheduled), row))
    below = total = 0
    for profile in ORDER:
        rows = groups[profile]
        under = [(b, e) for b, e, _ in rows if e < b]
        below += len(under)
        total += len(rows)
        print(f"   {profile}: terminals {len(rows)} | budget {span(b for b, _, _ in rows)} B "
              f"| estimate {span(e for _, e, _ in rows)} B | estimate below the budget on {len(under)} "
              f"| budget minus counted bytes {span(b - min(b, e) for b, e, _ in rows)} B")
    print(f"   all profiles: the catalog counts the estimate on {below} of {total} terminals "
          f"and the budget on {total - below}")
    return groups


def section_2(groups):
    print("2  Part 6: estimate over the window, and the change of the catalog's proof_bytes")
    for profile in ORDER:
        changes, chosen = [], collections.Counter()
        for budget, at_scheduled, row in groups[profile]:
            coords, cap = int(row["z_coords"]), int(row["response_l2_sq_cap"])
            scheduled = int(row["z_rice_low_bits"])
            low, high = window(scheduled)
            best = min(range(low, high + 1), key=lambda k: (estimate(coords, cap, k), k))
            before = min(budget, at_scheduled)
            after = min(budget, estimate(coords, cap, best)) + 1
            changes.append(after - before)
            chosen[(scheduled, best)] += 1
        print(f"   {profile}: change of proof_bytes min {min(changes)} max {max(changes)} "
              f"mean {statistics.mean(changes):.0f} median {statistics.median(changes):.0f} B "
              f"| rows that grow by the header byte {sum(1 for c in changes if c == 1)} "
              f"| (scheduled parameter, parameter of the smallest estimate): count "
              + ", ".join(f"({a}, {b}): {n}" for (a, b), n in sorted(chosen.items())))
    linf = [row for row in terminals() if row["route"] != "L2"]
    print(f"   infinity-route terminals: {len(linf)} rows | the catalog counts the budget, "
          f"so proof_bytes grows by the header byte on each")
    coords, cap = 16384, 1668080247
    print(f"   example, N = {coords}, S = {cap}: estimate "
          + ", ".join(f"k = {k}: {estimate(coords, cap, k)}" for k in range(6, 11)))
    assert estimate(coords, cap, 8) == 23538 and estimate(coords, cap, 9) == 23033


def section_3():
    print("3  terminal response (z, t and e payloads) as a share of proof_bytes, min / median / max")
    for name in ("z at the budget", "z at the counted bytes"):
        cells = []
        for profile in ORDER:
            shares = []
            for row in terminals():
                if PROFILE[row["profile"]] != profile or row["route"] != "L2":
                    continue
                budget = int(row["z_bytes"])
                counted = min(budget, estimate(int(row["z_coords"]), int(row["response_l2_sq_cap"]),
                                               int(row["z_rice_low_bits"])))
                z = budget if name == "z at the budget" else counted
                shares.append(100 * (z + int(row["t_bytes"]) + int(row["e_bytes"])) / int(row["proof_bytes"]))
            cells.append(f"{profile} {min(shares):.1f}% / {statistics.median(shares):.1f}% / {max(shares):.1f}%")
        print(f"   Euclidean-route rows, {name}: " + " | ".join(cells))


def section_4(groups):
    print("4  measured payloads (replan/rice-measured.txt), each against the budget and the estimate of its own schedule")
    by_row = {}
    for profile in ORDER:
        for budget, at_scheduled, row in groups[profile]:
            by_row[(row["family"], row["logical_key"])] = (budget, at_scheduled, row)
    below = collections.defaultdict(list)
    with open(os.path.join(HERE, "replan", "rice-measured.txt")) as handle:
        for line in handle:
            head = re.match(r"(\S+)_(fp\d+)-nv(\d+) coords=(\d+) sched_k=(\d+) payload=(\d+) budget=(\d+)", line)
            if not head:
                continue
            mode, profile, num_vars = head.group(1), head.group(2), head.group(3)
            payload, budget = int(head.group(6)), int(head.group(7))
            # the profile example proves one polynomial with no precommitted group
            row_budget, at_scheduled, row = by_row[(f"{profile}_{mode}", f"final={num_vars}:1;precommitted=")]
            assert row_budget == budget and int(row["z_coords"]) == int(head.group(4)), line
            assert int(row["z_rice_low_bits"]) == int(head.group(5)), line
            counted = min(budget, at_scheduled)
            below[profile].append(counted - payload)
            print(f"   {mode}_{profile}-nv{num_vars}: measured {payload} B | budget {budget} B "
                  f"(measured is {budget - payload} B below) | estimate of its own catalog row at the scheduled "
                  f"parameter {row['z_rice_low_bits']}: {counted} B (measured is {counted - payload} B below)")
    for profile in ORDER:
        print(f"   {profile}: measured payload below its own row's estimate by {span(below[profile])} B")
    assert span(below["fp32"]) == "1953 to 1971" and span(below["fp64"]) == "2386 to 2488"
    assert span(below["fp128"]) == "2256 to 2282"


def main():
    groups = section_1()
    section_2(groups)
    section_3()
    section_4(groups)
    print("all checks hold")


if __name__ == "__main__":
    main()
