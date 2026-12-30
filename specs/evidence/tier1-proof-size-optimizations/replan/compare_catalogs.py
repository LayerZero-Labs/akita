#!/usr/bin/env python3
"""Compare a re-planned catalog with the checked-in catalog.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/compare_catalogs.py \
      artifacts/schedule-catalog.tsv \
      specs/evidence/tier1-proof-size-optimizations/replan/catalog-<variant>.tsv [N]

Prints, for each field size: the number of catalog rows, how many rows
changed `proof_bytes`, policy, or fold level count, the smallest, largest,
mean and median change in bytes and in percent, and how many rows grew.
The `no-growth` figures count a row that grew as unchanged: Invariant 4 of
the spec keeps the schedule of `main` on such a row. With N it
also lists the N rows of each field size that shrank most.
"""
import csv
import statistics
import sys


def load(path):
    with open(path) as handle:
        return {(r["family"], r["logical_key"]): r for r in csv.DictReader(handle, delimiter="\t")}


def main():
    base, new = load(sys.argv[1]), load(sys.argv[2])
    assert base.keys() == new.keys(), (len(base), len(new))
    groups = {}
    for key in base:
        before, after = int(base[key]["proof_bytes"]), int(new[key]["proof_bytes"])
        groups.setdefault(key[0].split("_")[0], []).append((
            after - before, before, key,
            base[key]["policy"] != new[key]["policy"],
            base[key]["fold_levels"] != new[key]["fold_levels"],
        ))
    for field in sorted(groups):
        rows = groups[field]
        delta = [r[0] for r in rows]
        percent = [100 * r[0] / r[1] for r in rows]
        print(
            f"{field}: rows {len(rows)} changed-bytes {sum(1 for x in delta if x)} "
            f"policy-changed {sum(r[3] for r in rows)} levels-changed {sum(r[4] for r in rows)} "
            f"bytes min {min(delta)} max {max(delta)} mean {statistics.mean(delta):.0f} "
            f"median {statistics.median(delta):.0f} "
            f"percent min {min(percent):.2f} max {max(percent):.2f} mean {statistics.mean(percent):.2f} "
            f"median {statistics.median(percent):.2f} "
            f"grew {sum(1 for x in delta if x > 0)} "
            f"no-growth percent mean {statistics.mean(min(x, 0) for x in percent):.2f} "
            f"median {statistics.median(min(x, 0) for x in percent):.2f}"
        )
    if len(sys.argv) > 3:
        for field in sorted(groups):
            for row in sorted(groups[field])[: int(sys.argv[3])]:
                print(field, row[0], row[1], *row[2])


if __name__ == "__main__":
    main()
