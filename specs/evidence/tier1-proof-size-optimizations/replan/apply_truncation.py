#!/usr/bin/env python3
"""Subtract the Part 5 saving from the `proof_bytes` of a re-planned catalog.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/apply_truncation.py \
      FOLDER CONSTANT OUT.tsv [ROWS.tsv]
    python3 specs/evidence/tier1-proof-size-optimizations/replan/apply_truncation.py \
      --check ROWS.tsv OUT.tsv

FOLDER holds the `*.aks` artifacts and `catalog.tsv` of one planner re-plan
that ran with `AKITA_PROTO_TRUNC=1`. CONSTANT is the extraction constant the
re-plan used at the terminal: `64`, `256/9` or `1543/100`.

The prototype planner subtracts an estimate of the saving while it searches,
but the `proof_bytes` it writes are the bytes of the untruncated wire format.
This script computes, for each row, the saving that the formulas of Part 5
give at the terminal the planner chose (its width, block count, challenge
family and response cap), with the eighth-octave ladder, and writes a copy of
the catalog with that saving subtracted. The formulas are `best_truncation`
of `../exact_pricing.py` at the planned rank, over both modes and every drop
count. The planner chose that rank and every other byte of the row depends on
it, so the script does not move it. It also runs the search over every rank
from 1 to 20 and asserts that the result is the same; on the five re-plans of
this folder it is, on every row. The saving is the bytes of the planned
terminal without truncation (its `t` section and the digest of the last
block) minus the bytes of the best choice (its `t` section, the digest in the
`Recomputed` mode, and the carry payload with its length).

With ROWS.tsv the script also writes one line per catalog row with the
inputs of the calculation (the planned terminal and the planner's
`proof_bytes`) and its result. `--check ROWS.tsv OUT.tsv` needs no planner
output: it recomputes every saving from the inputs in ROWS.tsv and compares
the result with ROWS.tsv and with the `proof_bytes` of OUT.tsv.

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


ROW_FIELDS = ("family", "logical_key", "planner_proof_bytes", "route", "profile", "d", "rank", "width", "blocks",
              "omega", "kappa", "response_l2_sq_cap", "constant", "off_bytes", "best_bytes", "d_t", "mode", "saving")


def compute(profile, d, rank, width, blocks, omega, kappa, cap, num, den):
    """(bytes off, bytes of the best choice, d_t, mode) at the planned rank."""
    best = exact_pricing.best_truncation(profile, d, width, blocks, omega, kappa, cap, num, den, 8, ranks=(rank,))
    assert best is not None, (profile, d, rank, width, blocks, cap)
    # the search over every rank finds no better choice at another rank
    assert exact_pricing.best_truncation(profile, d, width, blocks, omega, kappa, cap, num, den, 8) == best
    CHOICES[(profile, rank, blocks, best[1], best[2], best[3])] += 1
    return exact_pricing.off_bytes(profile, rank * d, blocks), best[0], best[2], best[3]


def terminal_inputs(terminal):
    matrix = terminal["inner"]["matrix"]
    route = matrix["security_route"]
    config = terminal["fold_challenge_config"]
    inputs = {
        "route": "L2" if "L2" in route else "Linf",
        "rank": matrix["output_rank"], "width": matrix["input_width"],
        "blocks": terminal["blocks"]["live_blocks"],
        "omega": config["count_pm1"] + 2 * config["count_pm2"],
        "kappa": config["count_pm1"] + 4 * config["count_pm2"],
    }
    if "L2" in route:
        key = route["L2"]["table_key"]
        inputs.update(profile=exact_pricing.PROFILE[key["modulus_profile"]], d=key["ring_dimension"],
                      response_l2_sq_cap=route["L2"]["response_l2_sq_cap"])
    else:
        key = route["Linf"]
        inputs.update(profile=exact_pricing.PROFILE[key["modulus_profile"]], d=key["ring_dimension"],
                      response_l2_sq_cap="-")
    return inputs


def result(inputs, num, den):
    """Adds the result columns to the inputs of one row."""
    if inputs["route"] != "L2":
        return dict(inputs, off_bytes="-", best_bytes="-", d_t=0, mode="off", saving=0)
    off, best, drop, mode = compute(
        inputs["profile"], int(inputs["d"]), int(inputs["rank"]), int(inputs["width"]), int(inputs["blocks"]),
        int(inputs["omega"]), int(inputs["kappa"]), int(inputs["response_l2_sq_cap"]), num, den)
    return dict(inputs, off_bytes=off, best_bytes=best, d_t=drop, mode=mode, saving=off - best)


def check(rows_path, out_path):
    with open(rows_path, newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    with open(out_path, newline="") as handle:
        written = {(r["family"], r["logical_key"]): int(r["proof_bytes"]) for r in csv.DictReader(handle, delimiter="\t")}
    assert len(rows) == len(written), (len(rows), len(written))
    searched = sum(1 for row in rows if row["route"] == "L2")
    for row in rows:
        num, den = CONSTANTS[row["constant"]]
        inputs = {name: row[name] for name in ROW_FIELDS[3:12]}
        again = result(inputs, num, den)
        for name in ("off_bytes", "best_bytes", "d_t", "mode", "saving"):
            assert str(again[name]) == row[name], (row["family"], row["logical_key"], name)
        assert written[(row["family"], row["logical_key"])] == int(row["planner_proof_bytes"]) - int(row["saving"]), row
    print(f"{len(rows)} rows: {searched} Euclidean-route rows, where the saving follows from the inputs at the "
          f"planned rank and the search over every rank from 1 to 20 agrees; {len(rows) - searched} infinity-route "
          f"rows, which the prototype leaves untruncated and does not search; on every row proof_bytes is the "
          f"planner's value minus the saving")


def main():
    if sys.argv[1] == "--check":
        check(sys.argv[2], sys.argv[3])
        return
    folder, constant, out = sys.argv[1], sys.argv[2], sys.argv[3]
    num, den = CONSTANTS[constant]
    results = {}
    for family, key, schedule in schedule_shapes.load(folder):
        results[(family, key["logical_key"])] = result(terminal_inputs(schedule["terminal"]), num, den)
    with open(os.path.join(folder, "catalog.tsv"), newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows, fields = list(reader), reader.fieldnames
    by_field, detail = {}, []
    for row in rows:
        entry = results[(row["family"], row["logical_key"])]
        detail.append(dict(entry, family=row["family"], logical_key=row["logical_key"],
                           planner_proof_bytes=row["proof_bytes"], constant=constant))
        row["proof_bytes"] = str(int(row["proof_bytes"]) - entry["saving"])
        by_field.setdefault(row["family"].split("_")[0], []).append(entry["saving"])
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(detail)
    for field in sorted(by_field):
        s = by_field[field]
        print(f"{field}: rows {len(s)} with a saving {sum(1 for x in s if x)} "
              f"saving min {min(s)} max {max(s)} mean {statistics.mean(s):.0f}")
    for (profile, planned, blocks, rank, drop, mode), count in sorted(CHOICES.items()):
        print(f"  {profile} planned rank {planned} blocks {blocks}: rank {rank} d_t {drop} {mode}, {count} rows")


if __name__ == "__main__":
    main()
