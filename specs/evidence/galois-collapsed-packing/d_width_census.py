#!/usr/bin/env python3
"""D-commitment widths of every packing fold in the checked-in schedules.

Reads artifacts/schedules/*.aks (JSON) and prints one TSV row per
nonterminal fold, with the D ring dimension, D rank, and D input width of
the artifact. For each fold that uses SubringCoefficientPacking it also
recomputes today's D input width from the group fields, to compare with the
artifact's `open_matrix.input_width`, and computes the width under the
layout of specs/galois-collapsed-packing.md at the same geometry. For other
folds those two columns repeat the artifact's width.

It needs only the Python standard library and reads the artifacts of
whichever commit is checked out, so it gives the baseline on the base commit
and the result on the head commit.

    python3 specs/evidence/galois-collapsed-packing/d_width_census.py > out.tsv
"""
import glob
import json
import os
import sys

EXT_DEGREE = {"Q32Offset99": 4, "Q64Offset59": 2, "Q128Offset6A23801F": 1}


def dyadic_block_counts(blocks, chunks):
    return [(i + 1) * blocks // chunks - i * blocks // chunks for i in range(chunks)]


def fold_rows(family, row_index, level, params):
    open_matrix = params["open_matrix"]
    d_d = open_matrix["sis_table_key"]["ring_dimension"]
    k = EXT_DEGREE[open_matrix["sis_table_key"]["modulus_profile"]]
    chunks = params["witness_chunk"]["num_chunks"]
    entries = params["groups"]["entries"]
    groups = [entry["profile"] for entry in entries]
    openings = [entry["opening"] for entry in entries]
    methods = [opening["opening_method"] for opening in openings]
    packing = [isinstance(m, dict) and "SubringCoefficientPacking" in m for m in methods]
    if not any(packing):
        return {
            "family": family,
            "row": row_index,
            "level": level,
            "packing": 0,
            "k": k,
            "chunks": chunks,
            "d_D": d_d,
            "D_rank": open_matrix["output_rank"],
            "D_input_width": open_matrix["input_width"],
            "D_width_recomputed": open_matrix["input_width"],
            "D_width_collapsed": open_matrix["input_width"],
            "pairs": sum(g["group"]["num_polynomials"] * g["blocks"]["live_blocks"] for g in groups),
            "padding": 0,
            "groups(claims x blocks x digits)": "",
        }
    assert all(packing), (family, row_index, level)
    today = 0
    collapsed = 0
    padded = False
    pairs = 0
    shapes = []
    for g, opening, method in zip(groups, openings, methods):
        s = method["SubringCoefficientPacking"]["challenge_subring_dimension"]
        claims = g["group"]["num_polynomials"]
        blocks = g["blocks"]["live_blocks"]
        digits = opening["num_digits_open"]
        d_a = g["inner"]["matrix"]["security_route"]
        d_a = next(iter(d_a.values()))["ring_dimension"]
        pairs += claims * blocks
        # today: partial width k*s, d_D divides it
        assert (k * s) % d_d == 0, (family, row_index, level)
        today += claims * blocks * digits * (k * s // d_d)
        # collapsed: partial width s, source units of max(s, d_D) coordinates
        # formed inside each (chunk, claim)
        source = max(s, d_d)
        slots = source // s
        ring_elems = source // d_d
        units = 0
        for chunk_blocks in dyadic_block_counts(blocks, chunks):
            units += -(-chunk_blocks // slots)
            padded |= chunk_blocks % slots != 0
        collapsed += claims * units * ring_elems * digits
        shapes.append(f"{claims}x{blocks}x{digits}@s{s}/dA{d_a}")
    return {
        "family": family,
        "row": row_index,
        "level": level,
        "packing": 1,
        "k": k,
        "chunks": chunks,
        "d_D": d_d,
        "D_rank": open_matrix["output_rank"],
        "D_input_width": open_matrix["input_width"],
        "D_width_recomputed": today,
        "D_width_collapsed": collapsed,
        "pairs": pairs,
        "padding": int(padded),
        "groups(claims x blocks x digits)": ",".join(shapes),
    }


def main():
    root = os.path.join(os.path.dirname(__file__), "..", "..", "..", "artifacts", "schedules")
    out = []
    for path in sorted(glob.glob(os.path.join(root, "*.aks"))):
        with open(path) as handle:
            artifact = json.load(handle)
        for row_index, row in enumerate(artifact["rows"]):
            schedule = row["schedule"]
            levels = [schedule["root"]] + list(schedule.get("recursive_folds", []))
            for level, fold in enumerate(levels):
                rec = fold_rows(artifact["family_name"], row_index, level, fold["params"])
                out.append(rec)
    cols = list(out[0].keys())
    print("\t".join(cols))
    for rec in out:
        print("\t".join(str(rec[c]) for c in cols))
    ext = [r for r in out if r["k"] > 1 and r["packing"]]
    bad = [r for r in ext if r["D_input_width"] != r["D_width_recomputed"]]
    summary = {
        "packing folds with k > 1": len(ext),
        "of those, today's width formula disagrees with the artifact": len(bad),
        "of those, with padding under the collapsed layout": sum(r["padding"] for r in ext),
        "D ring columns today (sum)": sum(r["D_input_width"] for r in ext),
        "D ring columns collapsed, same geometry (sum)": sum(r["D_width_collapsed"] for r in ext),
        "multi-chunk packing folds with k > 1": sum(r["chunks"] > 1 for r in ext),
    }
    for key, value in summary.items():
        print(f"# {key}: {value}", file=sys.stderr)


if __name__ == "__main__":
    main()
