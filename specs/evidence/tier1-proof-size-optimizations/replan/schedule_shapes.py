#!/usr/bin/env python3
"""Summarize the A matrices of a folder of schedule artifacts.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/schedule_shapes.py FOLDER [--rows]

FOLDER holds `*.aks` artifacts and the catalog snapshot `catalog.tsv` that the
planner wrote with them (for the checked-in artifacts: pass `artifacts`, which
holds `schedules/` and `schedule-catalog.tsv`).

Prints, for each field size: the Euclidean table keys in use and whether each
lies in [2^32, 2^68); the number of Euclidean-route fold matrices and how many
of them have more than 8 blocks; the number of catalog rows that contain such
a matrix; and the terminal shapes with their row counts. With --rows it also
prints one line per catalog row.
"""
import csv
import glob
import json
import math
import os
import sys
from collections import Counter


def load(folder):
    catalog = os.path.join(folder, "catalog.tsv")
    schedules = folder
    if not os.path.exists(catalog):
        catalog = os.path.join(folder, "schedule-catalog.tsv")
        schedules = os.path.join(folder, "schedules")
    by_family = {}
    with open(catalog, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            by_family.setdefault(row["family"], []).append(row)
    for rows in by_family.values():
        rows.sort(key=lambda row: bytes.fromhex(row["row_digest"]))
    for path in sorted(glob.glob(os.path.join(schedules, "*.aks"))):
        with open(path) as handle:
            artifact = json.load(handle)
        keys = by_family[artifact["family_name"]]
        assert len(keys) == len(artifact["rows"]), artifact["family_name"]
        for row, key in zip(artifact["rows"], keys):
            yield artifact["family_name"], key, row["schedule"]


def route_of(matrix):
    route = matrix["security_route"]
    if "L2" in route:
        return "L2", route["L2"]["table_key"]["collision_l2_sq"], route["L2"]["table_key"]["ring_dimension"]
    return "Linf", route["Linf"]["coeff_linf_bound"], route["Linf"]["ring_dimension"]


def main():
    folder = sys.argv[1]
    per_row = "--rows" in sys.argv[2:]
    stats = {}
    for family, key, schedule in load(folder):
        field = family.split("_")[0]
        s = stats.setdefault(field, dict(keys=Counter(), folds=0, wide=0, rows=0, wide_rows=0, terminals=Counter()))
        s["rows"] += 1
        wide_here = False
        shapes = []
        for level, fold in enumerate([schedule["root"]] + list(schedule.get("recursive_folds", []))):
            for entry in fold["params"]["groups"]["entries"]:
                matrix = entry["profile"]["inner"]["matrix"]
                route, table_key, d = route_of(matrix)
                blocks = entry["profile"]["blocks"]["live_blocks"]
                shapes.append(f"{level}:{route}:d{d}:n{matrix['output_rank']}:B{blocks}")
                if route == "L2":
                    s["keys"][table_key] += 1
                    s["folds"] += 1
                    if blocks > 8:
                        s["wide"] += 1
                        wide_here = True
        terminal = schedule["terminal"]
        matrix = terminal["inner"]["matrix"]
        route, table_key, d = route_of(matrix)
        blocks = terminal["blocks"]["live_blocks"]
        if route == "L2":
            s["keys"][table_key] += 1
        shape = f"{route} d={d} rank={matrix['output_rank']} width={matrix['input_width']} blocks={blocks}"
        s["terminals"][shape] += 1
        s["wide_rows"] += wide_here
        if per_row:
            print(family, key["logical_key"], key["proof_bytes"], " ".join(shapes), "T:" + shape.replace(" ", ":"))
    for field in sorted(stats):
        s = stats[field]
        keys = s["keys"]
        outside = sum(c for k, c in keys.items() if not (2**32 <= k < 2**68))
        print(f"{field}: rows {s['rows']}")
        if keys:
            print(
                f"  Euclidean keys in use: {len(keys)} distinct, 2^{math.log2(min(keys)):.3f} to "
                f"2^{math.log2(max(keys)):.3f}; uses outside [2^32, 2^68): {outside}; "
                f"uses of a key that is not a power of two: {sum(c for k, c in keys.items() if k & (k - 1))}"
            )
        print(
            f"  Euclidean-route fold matrices: {s['folds']}, with more than 8 blocks: {s['wide']}, "
            f"catalog rows that contain one: {s['wide_rows']}"
        )
        for shape, count in sorted(s["terminals"].items(), key=lambda item: (-item[1], item[0])):
            print(f"  terminal {shape}: {count} rows")


if __name__ == "__main__":
    main()
