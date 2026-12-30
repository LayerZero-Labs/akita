#!/usr/bin/env python3
"""Count, per catalog row, what the full scope of the spec changes in proof bytes
at unchanged geometry.

Reads the `policy` column of `artifacts/schedule-catalog.tsv`. For every row it
reports:

- the folds that use each opening method and relation mode today;
- the bytes of the extension opening reduction at nonterminal folds and at the
  terminal (`eor=` fields), which the spec removes;
- the collapse messages the spec adds: one per fold and one at the terminal
  when the extension degree `k` is above one, each `2(k - 1)` elements of 16
  bytes plus a nonce of at most two bytes;
- the difference.

"Unchanged geometry" means every level keeps its ring dimensions, ranks, digit
counts and block counts. The planner re-selects all of these after the change,
so the numbers are an estimate of what is at stake and not a proof size.

Run from the repository root:

    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --rows
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --self-test
"""

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

EXTENSION_DEGREE = {"fp32": 4, "fp64": 2, "fp128": 1}
EXTENSION_ELEMENT_BYTES = 16
COLLAPSE_NONCE_BYTES_MAX = 2
LEVEL = re.compile(r"(L\d+|T)\[([^\]]*)\]")


def collapse_bytes(k):
    """Largest size of one collapse message with its grinding nonce."""
    if k == 1:
        return 0
    return 2 * (k - 1) * EXTENSION_ELEMENT_BYTES + COLLAPSE_NONCE_BYTES_MAX


def parse_policy(policy):
    """Return the list of (name, fields) for the levels of one policy string."""
    levels = []
    for name, body in LEVEL.findall(policy):
        fields = {}
        for item in re.split(r"[;,]", body):
            if "=" in item:
                key, value = item.split("=", 1)
                fields[key] = value
        levels.append((name, fields))
    return levels


def row_census(family, proof_bytes, policy):
    profile = family.split("_")[0]
    k = EXTENSION_DEGREE[profile]
    levels = parse_policy(policy)
    if not levels or levels[-1][0] != "T":
        raise ValueError(f"{family}: policy has no terminal entry")
    packing_folds = trace_folds = reduced_folds = 0
    eor_nonterminal = 0
    for name, fields in levels[:-1]:
        if fields["witness"] == "PACK":
            packing_folds += 1
        elif fields["witness"] == "ET":
            trace_folds += 1
        else:
            raise ValueError(f"{family} {name}: unknown witness {fields['witness']}")
        if fields["rel"] == "reduced-evaluation":
            reduced_folds += 1
            if fields["witness"] != "ET":
                raise ValueError(f"{family} {name}: reduced evaluation without ET")
        eor_nonterminal += int(fields["eor"])
    terminal = levels[-1][1]
    if terminal["method"] != "ET":
        raise ValueError(f"{family}: terminal method {terminal['method']}")
    eor_terminal = int(terminal["eor"])
    folds = packing_folds + trace_folds
    added = collapse_bytes(k) * (folds + 1)
    return {
        "profile": profile,
        "k": k,
        "proof_bytes": int(proof_bytes),
        "packing_folds": packing_folds,
        "trace_folds": trace_folds,
        "reduced_folds": reduced_folds,
        "eor_nonterminal": eor_nonterminal,
        "eor_terminal": eor_terminal,
        "collapse_added": added,
        "net_saved": eor_nonterminal + eor_terminal - added,
    }


def summarize(values):
    return f"{min(values)} to {max(values)} (mean {statistics.mean(values):.0f})"


def self_test():
    assert collapse_bytes(1) == 0
    assert collapse_bytes(2) == 34
    assert collapse_bytes(4) == 98
    policy = (
        "final=3:1;L0[chunks=1@0,rel=quotient,qrm=1,cqrm=0,eor=0,in=1,out=1;"
        "witness=PACK,s=64,h=1,partial=256,quotient=256,src=canonical,dA=256,sec=Linf]"
        "/L1[chunks=1@0,rel=reduced-evaluation,qrm=1,cqrm=0,eor=624,in=1,out=1;"
        "witness=ET,s=-,h=-,partial=-,quotient=-,src=tensor-k4,dA=128,sec=L2]"
        "/T[method=ET,src=tensor-k4,eor=560,input=1,dA=128,sec=L2]"
    )
    row = row_census("fp32_dense", "70000", policy)
    assert row["packing_folds"] == 1 and row["trace_folds"] == 1
    assert row["reduced_folds"] == 1
    assert row["eor_nonterminal"] == 624 and row["eor_terminal"] == 560
    assert row["collapse_added"] == 3 * 98
    assert row["net_saved"] == 624 + 560 - 294
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", default="artifacts/schedule-catalog.tsv")
    parser.add_argument("--rows", action="store_true", help="print one line per row")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0

    rows = []
    with Path(args.catalog).open(newline="") as handle:
        for record in csv.DictReader(handle, delimiter="\t"):
            census = row_census(record["family"], record["proof_bytes"], record["policy"])
            census["family"] = record["family"]
            census["logical_key"] = record["logical_key"]
            rows.append(census)

    if args.rows:
        columns = [
            "family", "logical_key", "k", "proof_bytes", "packing_folds", "trace_folds",
            "reduced_folds", "eor_nonterminal", "eor_terminal", "collapse_added", "net_saved",
        ]
        print("\t".join(columns))
        for row in rows:
            print("\t".join(str(row[column]) for column in columns))
        return 0

    print(f"catalog rows: {len(rows)}")
    for profile in ("fp32", "fp64", "fp128"):
        group = [row for row in rows if row["profile"] == profile]
        print(f"\n{profile} (k = {group[0]['k']}): {len(group)} rows")
        for key, label in (
            ("proof_bytes", "proof bytes"),
            ("packing_folds", "packing folds"),
            ("trace_folds", "evaluation-trace folds"),
            ("reduced_folds", "reduced-evaluation folds"),
            ("eor_nonterminal", "opening reduction bytes, nonterminal"),
            ("eor_terminal", "opening reduction bytes, terminal"),
            ("collapse_added", "collapse bytes at every fold and the terminal"),
            ("net_saved", "net bytes saved at unchanged geometry"),
        ):
            print(f"  {label}: {summarize([row[key] for row in group])}")
        percent = [100.0 * row["net_saved"] / row["proof_bytes"] for row in group]
        print(f"  net saved, percent of proof: {min(percent):.1f} to {max(percent):.1f} "
              f"(mean {statistics.mean(percent):.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
