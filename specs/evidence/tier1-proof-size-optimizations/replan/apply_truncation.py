#!/usr/bin/env python3
"""Subtract the Part 5 saving from the `proof_bytes` of a re-planned catalog.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/apply_truncation.py \
      FOLDER CONSTANT OUT.tsv

FOLDER holds the `*.aks` artifacts and `catalog.tsv` of one planner re-plan
that ran with `AKITA_PROTO_TRUNC=1`. CONSTANT is the extraction constant the
re-plan used at the terminal: `64`, `256/9` or `1543/100`.

The prototype planner subtracts an estimate of the saving while it searches,
but the `proof_bytes` it writes are the bytes of the untruncated wire format.
This script computes, for each row, the saving that the formulas of Part 5
give at the terminal the planner chose (its width, block count, challenge
family and response cap), with the eighth-octave ladder, and writes a copy of
the catalog with that saving subtracted. The formulas are `best_truncation`
of `../exact_pricing.py` over every rank from 1 to 20 and both modes. The
saving is the bytes of the planned terminal without truncation (its `t`
section and the digest of the last block) minus the bytes of the best choice
(its `t` section, the digest in the `Recomputed` mode, and the carry payload
with its length).

Infinity-route terminals keep their bytes: the prototype does not price
truncation for them.

Prints, for each field size, the number of rows with a saving and the
smallest, largest and mean saving in bytes, then the choice of each terminal
shape.
"""
import collections
import csv
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import exact_pricing  # noqa: E402
import schedule_shapes  # noqa: E402

CONSTANTS = {name: (num, den) for name, num, den in exact_pricing.CONSTANTS}
CHOICES = collections.Counter()  # (profile, planned rank, blocks, rank, d_t, mode) -> rows


def saving(terminal, num, den):
    matrix = terminal["inner"]["matrix"]
    route = matrix["security_route"]
    if "L2" not in route:
        return 0
    key = route["L2"]["table_key"]
    profile = exact_pricing.PROFILE[key["modulus_profile"]]
    d = key["ring_dimension"]
    rank, width = matrix["output_rank"], matrix["input_width"]
    blocks = terminal["blocks"]["live_blocks"]
    config = terminal["fold_challenge_config"]
    omega = config["count_pm1"] + 2 * config["count_pm2"]
    kappa = config["count_pm1"] + 4 * config["count_pm2"]
    cap = route["L2"]["response_l2_sq_cap"]
    best = exact_pricing.best_truncation(profile, d, width, blocks, omega, kappa, cap, num, den, 8)
    assert best is not None, (profile, d, rank, width, blocks, cap)
    CHOICES[(profile, rank, blocks, best[1], best[2], best[3])] += 1
    return exact_pricing.off_bytes(profile, rank * d, blocks) - best[0]


def main():
    folder, constant, out = sys.argv[1], sys.argv[2], sys.argv[3]
    num, den = CONSTANTS[constant]
    saved = {}
    for family, key, schedule in schedule_shapes.load(folder):
        saved[(family, key["logical_key"])] = saving(schedule["terminal"], num, den)
    with open(os.path.join(folder, "catalog.tsv"), newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows, fields = list(reader), reader.fieldnames
    by_field = {}
    for row in rows:
        s = saved[(row["family"], row["logical_key"])]
        row["proof_bytes"] = str(int(row["proof_bytes"]) - s)
        by_field.setdefault(row["family"].split("_")[0], []).append(s)
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for field in sorted(by_field):
        s = by_field[field]
        print(f"{field}: rows {len(s)} with a saving {sum(1 for x in s if x)} "
              f"saving min {min(s)} max {max(s)} mean {statistics.mean(s):.0f}")
    for (profile, planned, blocks, rank, drop, mode), count in sorted(CHOICES.items()):
        print(f"  {profile} planned rank {planned} blocks {blocks}: rank {rank} d_t {drop} {mode}, {count} rows")


if __name__ == "__main__":
    main()
