#!/usr/bin/env python3
"""D-commitment widths of every nonterminal fold in the checked-in schedules.

Reads artifacts/schedules/*.aks (JSON) and artifacts/schedule-catalog.tsv of
whichever commit is checked out, and prints one TSV row per nonterminal
fold: the catalog logical key, the D ring dimension, D rank, and D input
width of the artifact and, for folds that use SubringCoefficientPacking,
the D input width under two layouts:

  historical  partial width k*s, defined only when d_D divides k*s
              (specs/subring-coefficient-packing.md);
  collapsed   partial width s, D source units formed inside each
              (chunk, claim) (specs/galois-collapsed-packing.md).

The `matches` column says which of the two equals the artifact's width, so
the same script gives the baseline on the base commit and the result on the
head commit. A value that a layout does not define is printed as `-`.

Rows of an artifact are stored in row-digest order. The script recovers
each row's logical key by sorting the catalog rows of the same family by
`row_digest`, and checks the row counts and the fold-level counts.

It needs only the Python standard library.

    python3 specs/evidence/galois-collapsed-packing/d_width_census.py > out.tsv
    python3 specs/evidence/galois-collapsed-packing/d_width_census.py --self-test
"""
import csv
import glob
import json
import os
import sys

EXT_DEGREE = {"Q32Offset99": 4, "Q64Offset59": 2, "Q128Offset6A23801F": 1}
NA = "-"


def chunk_block_counts(blocks, chunks, inherited_ends):
    """Blocks of one group per witness chunk (`witness_block_ranges`).

    A group with inherited chunk ends uses them. Every other group uses the
    proportional partition: part i of P has
    floor((i + 1) * B / P) - floor(i * B / P) blocks.
    """
    if inherited_ends:
        assert len(inherited_ends) == chunks and inherited_ends[-1] == blocks
        starts = [0] + list(inherited_ends[:-1])
        assert all(end >= start for start, end in zip(starts, inherited_ends))
        return [end - start for start, end in zip(starts, inherited_ends)]
    return [(i + 1) * blocks // chunks - i * blocks // chunks for i in range(chunks)]


def historical_width(k, s, d_d, claims, blocks, digits):
    if (k * s) % d_d != 0:
        return None
    return claims * blocks * digits * (k * s // d_d)


def collapsed_width(s, d_d, claims, digits, chunk_blocks):
    """Returns (ring columns, whether any D source unit has an unused slot)."""
    source = max(s, d_d)
    slots = source // s
    ring_elements = source // d_d
    units = sum(-(-count // slots) for count in chunk_blocks)
    padded = any(count % slots for count in chunk_blocks)
    return claims * units * ring_elements * digits, padded


def fold_row(family, logical_key, row_index, level, params):
    open_matrix = params["open_matrix"]
    d_d = open_matrix["sis_table_key"]["ring_dimension"]
    k = EXT_DEGREE[open_matrix["sis_table_key"]["modulus_profile"]]
    chunks = params["witness_chunk"]["num_chunks"]
    entries = params["groups"]["entries"]
    methods = [entry["opening"]["opening_method"] for entry in entries]
    packing = [isinstance(m, dict) and "SubringCoefficientPacking" in m for m in methods]
    rec = {
        "family": family,
        "logical_key": logical_key,
        "row": row_index,
        "level": level,
        "packing": int(any(packing)),
        "k": k,
        "chunks": chunks,
        "d_D": d_d,
        "D_rank": open_matrix["output_rank"],
        "D_input_width": open_matrix["input_width"],
        "D_width_historical": NA,
        "D_width_collapsed": NA,
        "matches": NA,
        "pairs": sum(
            e["profile"]["group"]["num_polynomials"] * e["profile"]["blocks"]["live_blocks"]
            for e in entries
        ),
        "padding": 0,
        "groups": NA,
    }
    if not any(packing):
        return rec
    assert all(packing), (family, row_index, level)
    historical = 0
    collapsed = 0
    padded = False
    shapes = []
    for index, (entry, method) in enumerate(zip(entries, methods)):
        profile = entry["profile"]
        s = method["SubringCoefficientPacking"]["challenge_subring_dimension"]
        claims = profile["group"]["num_polynomials"]
        blocks = profile["blocks"]["live_blocks"]
        digits = entry["opening"]["num_digits_open"]
        d_a = next(iter(profile["inner"]["matrix"]["security_route"].values()))
        d_a = d_a.get("ring_dimension") or d_a["table_key"]["ring_dimension"]
        # only the last group of a recursive level inherits chunk ends
        ends = params.get("witness_chunk_ends") if index == len(entries) - 1 else None
        counts = chunk_block_counts(blocks, chunks, ends)
        width = historical_width(k, s, d_d, claims, blocks, digits)
        historical = None if historical is None or width is None else historical + width
        width, pad = collapsed_width(s, d_d, claims, digits, counts)
        collapsed += width
        padded |= pad
        shapes.append(f"{claims}x{blocks}x{digits}@s{s}/dA{d_a}")
    artifact = open_matrix["input_width"]
    same = [name for name, value in (("historical", historical), ("collapsed", collapsed)) if value == artifact]
    rec.update(
        {
            "D_width_historical": NA if historical is None else historical,
            "D_width_collapsed": collapsed,
            "matches": "+".join(same) if same else "neither",
            "padding": int(padded),
            "groups": ",".join(shapes),
        }
    )
    return rec


def logical_keys(root):
    """family -> logical keys in row-digest order, with the fold-level counts."""
    by_family = {}
    with open(os.path.join(root, "artifacts", "schedule-catalog.tsv"), newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            by_family.setdefault(row["family"], []).append(row)
    for rows in by_family.values():
        rows.sort(key=lambda row: bytes.fromhex(row["row_digest"]))
    return by_family


def census(root):
    catalog = logical_keys(root)
    out = []
    for path in sorted(glob.glob(os.path.join(root, "artifacts", "schedules", "*.aks"))):
        with open(path) as handle:
            artifact = json.load(handle)
        family = artifact["family_name"]
        keys = catalog[family]
        assert len(keys) == len(artifact["rows"]), family
        assert len({row["logical_key"] for row in keys}) == len(keys), family
        for row_index, (row, key) in enumerate(zip(artifact["rows"], keys)):
            schedule = row["schedule"]
            levels = [schedule["root"]] + list(schedule.get("recursive_folds", []))
            # the catalog counts the terminal as a fold level
            assert int(key["fold_levels"]) == len(levels) + 1, (family, row_index)
            for level, fold in enumerate(levels):
                out.append(fold_row(family, key["logical_key"], row_index, level, fold["params"]))
    return out


def self_test():
    # inherited chunk ends of fp128_dense_multi_chunk, row 0, level 1
    ends = [9, 18, 27, 36, 45, 54, 63, 75]
    assert chunk_block_counts(75, 8, ends) == [9, 9, 9, 9, 9, 9, 9, 12]
    assert chunk_block_counts(75, 8, None) == [9, 9, 10, 9, 9, 10, 9, 10]
    # s = 64, d_D = 128: two slots per unit; the two partitions differ
    assert collapsed_width(64, 128, 1, 43, chunk_block_counts(75, 8, ends)) == (41 * 43, True)
    assert collapsed_width(64, 128, 1, 43, chunk_block_counts(75, 8, None)) == (40 * 43, True)
    # the historical layout is undefined when d_D does not divide k * s
    assert historical_width(1, 64, 128, 1, 75, 43) is None
    assert historical_width(4, 64, 256, 1, 32, 11) == 352
    # d_D <= s: one slot per unit, no padding, both layouts agree for k = 1
    assert collapsed_width(64, 64, 2, 5, [3, 4]) == (2 * 7 * 5, False)
    assert historical_width(1, 64, 64, 2, 7, 5) == 70
    # d_D > s with one chunk: 26 blocks in units of 4 leave two unused slots
    assert collapsed_width(64, 256, 1, 8, [26]) == (7 * 8, True)
    print("self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    out = census(root)
    cols = list(out[0].keys())
    print("\t".join(cols))
    for rec in out:
        print("\t".join(str(rec[c]) for c in cols))
    packing = [r for r in out if r["packing"]]
    for k in sorted({r["k"] for r in packing}):
        rows = [r for r in packing if r["k"] == k]
        matches = {}
        for r in rows:
            matches[r["matches"]] = matches.get(r["matches"], 0) + 1
        historical = [r["D_width_historical"] for r in rows if r["D_width_historical"] != NA]
        summary = {
            "packing folds": len(rows),
            "artifact width matches": ", ".join(f"{name}: {n}" for name, n in sorted(matches.items())),
            "folds with padding under the collapsed layout": sum(r["padding"] for r in rows),
            "multi-chunk folds": sum(r["chunks"] > 1 for r in rows),
            "D ring columns in the artifact (sum)": sum(r["D_input_width"] for r in rows),
            "D ring columns, historical layout (sum over defined)": sum(historical),
            "D ring columns, collapsed layout (sum)": sum(r["D_width_collapsed"] for r in rows),
        }
        for key, value in summary.items():
            print(f"# k={k}: {key}: {value}", file=sys.stderr)


if __name__ == "__main__":
    main()
