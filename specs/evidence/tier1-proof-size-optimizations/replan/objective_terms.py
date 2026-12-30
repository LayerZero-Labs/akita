#!/usr/bin/env python3
"""Objective terms of the planner's winner, on `main` and with the stride.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/objective_terms.py

Reads, in this folder:

  score-main.txt             one line per catalog row, printed by the
                             prototype with every switch off
  score-ladder8-stride.txt   the same with AKITA_PROTO_L2_STEPS=8 and
                             AKITA_PROTO_STRIDE=1
  catalog-ladder8-stride.tsv the catalog of that re-plan

and `artifacts/schedule-catalog.tsv`. Each score line is the winner of
`select_complete_candidate` (crates/akita-planner/src/schedule_params/objective.rs)
for one row, printed by the hunk of `prototype.patch` on that file when
`AKITA_PROTO_SCORE_DUMP` is set:

  cap     first direct setup capacity, in field elements
  out     output witness length of the first direct fold
  bytes   proof_bytes of the catalog
  work    work elements; the exact score is bytes * 2^18 + work
  setup   setup field elements
  levels  nonterminal fold levels (the catalog's fold_levels minus one)

The planner orders complete schedules by setup capacity first, then by the
exact score, then by bytes. On a family planned with a recursive setup the
padded setup envelope ranks before the first direct setup capacity; the
print does not show it. The script checks that the score lines of each
run are the rows of its catalog, and prints the terms of every row whose
`proof_bytes` rise under the stride.
"""
import collections
import csv
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
# the tree whose catalog is read: this checkout, or the pinned base that
# check_outputs.py --root names
ROOT = os.environ.get("AKITA_EVIDENCE_ROOT") or os.path.join(HERE, "..", "..", "..", "..")
WORK_PER_BYTE = 1 << 18
LINE = re.compile(r"SCORE cap=(\d+) out=(\d+) bytes=(\d+) work=(\d+) setup=(\d+) levels=(\d+)")


def catalog(path):
    with open(path, newline="") as handle:
        return {(r["family"], r["logical_key"]): r for r in csv.DictReader(handle, delimiter="\t")}


def scores(name):
    with open(os.path.join(HERE, name)) as handle:
        return [tuple(int(x) for x in LINE.match(line).groups()) for line in handle]


def row_terms(row):
    return (int(row["first_direct_setup_capacity"]), int(row["setup_fields"]),
            int(row["fold_levels"]) - 1, int(row["proof_bytes"]))


def check(rows, lines, name):
    """The score lines are the catalog rows, as multisets of (cap, setup, levels, bytes)."""
    from_catalog = collections.Counter(row_terms(r) for r in rows.values())
    from_lines = collections.Counter((cap, setup, levels, size) for cap, _, size, _, setup, levels in lines)
    assert from_catalog == from_lines, name
    print(f"{name}: {len(lines)} score lines equal the {len(rows)} catalog rows "
          "in setup capacity, setup field elements, fold levels and proof_bytes")


def winner(row, lines):
    cap, setup, levels, size = row_terms(row)
    found = {line for line in lines if (line[0], line[4], line[5], line[2]) == (cap, setup, levels, size)}
    assert len(found) == 1, (row["family"], row["logical_key"], found)
    return found.pop()


def main():
    base = catalog(os.path.join(ROOT, "artifacts", "schedule-catalog.tsv"))
    stride = catalog(os.path.join(HERE, "catalog-ladder8-stride.tsv"))
    base_lines, stride_lines = scores("score-main.txt"), scores("score-ladder8-stride.txt")
    check(base, base_lines, "main")
    check(stride, stride_lines, "ladder8-stride")
    for key in sorted(base):
        if int(stride[key]["proof_bytes"]) <= int(base[key]["proof_bytes"]):
            continue
        print(f"{key[0]} {key[1]}")
        terms = {}
        for name, rows, lines in (("main", base, base_lines), ("ladder8-stride", stride, stride_lines)):
            cap, out, size, work, setup, levels = winner(rows[key], lines)
            terms[name] = (cap, size * WORK_PER_BYTE + work, size)
            print(f"   {name}: setup capacity {cap} | first direct output {out} | proof_bytes {size} "
                  f"| work {work} | exact score {size * WORK_PER_BYTE + work} | setup field elements {setup} "
                  f"| nonterminal folds {levels}")
        old, new = terms["main"], terms["ladder8-stride"]
        if new[0] < old[0]:
            print("   the stride winner has the smaller setup capacity, which the planner ranks before bytes")
        else:
            assert new[0] == old[0] and new[1] > old[1]
            if "recursive" in key[0]:
                print("   same first direct setup capacity, larger exact score. The padded setup envelope, which "
                      "ranks first on a family planned with a recursive setup, is not in the print")
            else:
                print("   same setup capacity, larger exact score: the planner would keep the schedule of main "
                      "if it were a candidate at its cost on main")


if __name__ == "__main__":
    main()
