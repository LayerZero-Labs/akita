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

Two columns describe padding under the collapsed layout. `padding` is 1 when
some D source unit of the fold has an unused block slot, and 0 otherwise.
`unused_slots` counts those slots: summed over the fold's groups, claims,
chunks, and digits, the block slots of the D source units that hold no
block. Each one is `s` zero coordinates in the D source.

Rows of an artifact are stored in row-digest order. The script recovers
each row's logical key by sorting the catalog rows of the same family by
`row_digest`, and checks the row counts and the fold-level counts.

`--summary` prints, per profile, what the spec's Performance section quotes:
the range of the per-fold ratio of the two widths, the clear partial-opening
payload of every terminal (`e_field_elems` times the base-field element
size), the inner digit count of the terminals, and the folds of the worked
example with its catalog logical key.

It needs only the Python standard library.

    python3 specs/evidence/galois-collapsed-packing/d_width_census.py > out.tsv
    python3 specs/evidence/galois-collapsed-packing/d_width_census.py --summary
    python3 specs/evidence/galois-collapsed-packing/d_width_census.py --self-test
"""
import csv
import glob
import json
import os
import sys
from fractions import Fraction

EXT_DEGREE = {"Q32Offset99": 4, "Q64Offset59": 2, "Q128Offset6A23801F": 1}
# canonical bytes of one base-field element, by the family name's profile
BASE_FIELD_BYTES = {"fp32": 4, "fp64": 8, "fp128": 16}
# the fold pair the spec's Performance section works through
WORKED_EXAMPLE = ("fp32_dense", 0)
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


def unused_slots(s, d_d, claims, digits, chunk_blocks):
    """Block slots of the collapsed layout's D source units that hold no
    block, over every (chunk, claim) and digit."""
    slots = max(s, d_d) // s
    return claims * digits * sum(-count % slots for count in chunk_blocks)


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
        "unused_slots": 0,
        "groups": NA,
    }
    if not any(packing):
        return rec
    assert all(packing), (family, row_index, level)
    historical = 0
    collapsed = 0
    padded = False
    unused = 0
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
        unused += unused_slots(s, d_d, claims, digits, counts)
        shapes.append(f"{claims}x{blocks}x{digits}@s{s}/dA{d_a}")
    artifact = open_matrix["input_width"]
    same = [name for name, value in (("historical", historical), ("collapsed", collapsed)) if value == artifact]
    rec.update(
        {
            "D_width_historical": NA if historical is None else historical,
            "D_width_collapsed": collapsed,
            "matches": "+".join(same) if same else "neither",
            "padding": int(padded),
            "unused_slots": unused,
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


def terminal_row(family, logical_key, row_index, terminal):
    """The terminal's clear partial-opening payload and what sizes it."""
    layout = terminal["response_shape"]["layout"]
    e_field_elems = sum(group["e_field_elems"] for group in layout["groups"])
    return {
        "family": family,
        "logical_key": logical_key,
        "row": row_index,
        "profile": family.split("_")[0],
        "route": next(iter(terminal["inner"]["matrix"]["security_route"])),
        "d_A": layout["ring_dimension"],
        "live_blocks": terminal["blocks"]["live_blocks"],
        "inner_digits": terminal["inner"]["digits"]["num_digits"],
        "e_field_elems": e_field_elems,
        "e_payload_bytes": e_field_elems * BASE_FIELD_BYTES[family.split("_")[0]],
    }


def census(root, terminals=None, schedules=None):
    """One record per nonterminal fold. `terminals` and `schedules`, when
    given, collect one record per terminal and each (family, row) schedule."""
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
            if terminals is not None:
                terminals.append(terminal_row(family, key["logical_key"], row_index, schedule["terminal"]))
            if schedules is not None:
                schedules[(family, row_index)] = levels
    return out


def width_ratios(rows):
    """Smallest and largest historical / collapsed width over the given folds."""
    ratios = [Fraction(r["D_width_historical"], r["D_width_collapsed"]) for r in rows]
    return min(ratios), max(ratios)


def spread(values):
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low} to {high}"


def summary_lines(root):
    terminals, schedules = [], {}
    out = census(root, terminals, schedules)
    lines = []
    for profile in ("fp32", "fp64", "fp128"):
        folds = [r for r in out if r["packing"] and r["family"].split("_")[0] == profile]
        k = folds[0]["k"]
        defined = [r for r in folds if r["D_width_historical"] != NA]
        low, high = width_ratios(defined)
        lines.append(f"{profile} (k = {k})")
        lines.append(f"  packing folds: {len(folds)}, with padding under the collapsed layout: "
                     f"{sum(r['padding'] for r in folds)}")
        lines.append(f"  unused block slots under the collapsed layout (sum): "
                     f"{sum(r['unused_slots'] for r in folds)}")
        lines.append(f"  D ring columns, historical layout (sum): {sum(r['D_width_historical'] for r in defined)}")
        lines.append(f"  D ring columns, collapsed layout (sum): {sum(r['D_width_collapsed'] for r in folds)}")
        lines.append(f"  per-fold ratio historical / collapsed: {float(low):.4f} to {float(high):.4f} "
                     f"({low} to {high})")
        mine = [t for t in terminals if t["profile"] == profile]
        lines.append(f"  terminals: {len(mine)}, inner digits per coordinate: "
                     f"{spread([t['inner_digits'] for t in mine])}")
        for route in ("L2", "Linf"):
            group = [t for t in mine if t["route"] == route]
            if not group:
                lines.append(f"  {route} terminals: 0")
                continue
            lines.append(
                f"  {route} terminals: {len(group)}, d_A {spread([t['d_A'] for t in group])}, "
                f"live blocks {spread([t['live_blocks'] for t in group])}, "
                f"partial-opening payload {spread([t['e_field_elems'] for t in group])} "
                f"base-field elements = {spread([t['e_payload_bytes'] for t in group])} bytes"
            )
        lines.append("")
    family, row_index = WORKED_EXAMPLE
    levels = schedules[(family, row_index)]
    rows = [r for r in out if r["family"] == family and r["row"] == row_index]
    lines.append(f"worked example: {family}, artifact row {row_index}, logical key {rows[0]['logical_key']}")
    for r in rows[:2]:
        output_len = levels[r["level"]]["output_witness_len"]
        historical, collapsed = r["D_width_historical"], r["D_width_collapsed"]
        lines.append(
            f"  level {r['level']}: groups {r['groups']}, d_D {r['d_D']}, output witness "
            f"{output_len} coordinates"
        )
        lines.append(
            f"    D ring columns {historical} -> {collapsed} "
            f"(ratio {float(Fraction(historical, collapsed)):.4f}), coordinates "
            f"{historical * r['d_D']} -> {collapsed * r['d_D']}, padding {r['padding']}, "
            f"unused block slots {r['unused_slots']}"
        )
    return lines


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
    # the count of unused slots: two per digit there, none without padding
    assert unused_slots(64, 256, 1, 8, [26]) == 2 * 8
    assert unused_slots(64, 64, 2, 5, [3, 4]) == 0
    assert unused_slots(128, 64, 2, 5, [3, 4]) == 0
    # per chunk: 9 blocks in units of 2 leave one slot, 12 leave none
    assert unused_slots(64, 128, 1, 43, chunk_block_counts(75, 8, ends)) == 7 * 43
    assert unused_slots(64, 128, 3, 2, [9, 12]) == 3 * 2 * 1
    # a unit count and its unused slots account for every block
    for count in range(1, 40):
        width, padded = collapsed_width(64, 256, 1, 1, [count])
        assert width * 4 - unused_slots(64, 256, 1, 1, [count]) == count
        assert padded == bool(unused_slots(64, 256, 1, 1, [count]))
    # the summary's helpers: ratio range, value spread, terminal payload
    rows = [
        {"D_width_historical": 208, "D_width_collapsed": 56},
        {"D_width_historical": 704, "D_width_collapsed": 176},
    ]
    assert width_ratios(rows) == (Fraction(26, 7), Fraction(4))
    assert spread([5, 5]) == "5" and spread([7, 5, 6]) == "5 to 7"
    terminal = {
        "blocks": {"live_blocks": 7},
        "inner": {"digits": {"num_digits": 1}, "matrix": {"security_route": {"L2": {}}}},
        "response_shape": {"layout": {"ring_dimension": 128, "groups": [{"e_field_elems": 768}]}},
    }
    record = terminal_row("fp32_dense", "final=20:1", 0, terminal)
    assert record["route"] == "L2" and record["e_field_elems"] == 6 * 128
    assert record["e_payload_bytes"] == 3072 and record["inner_digits"] == 1
    assert terminal_row("fp64_dense", "final=20:1", 0, terminal)["e_payload_bytes"] == 6144
    print("self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    if sys.argv[1:] == ["--summary"]:
        print("\n".join(summary_lines(root)))
        return
    if sys.argv[1:]:
        sys.exit(f"unknown arguments: {' '.join(sys.argv[1:])}")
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
