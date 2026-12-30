#!/usr/bin/env python3
"""Print the generated Euclidean SIS table of a checkout as TSV.

Reads crates/akita-params/src/sis/generated_l2_sis_table/{q32,q64,q128}.rs
under the given repository root and prints the rows of ring dimensions 64
and 128: `profile d collision_l2_sq max_width_by_rank`, where the last column
lists the largest secure width at rank 1, 2, ...

The prototype generates sixteen keys per octave. With `--eighth` the script
keeps the keys of the eighth-octave ladder of the spec, which are every
second key. Run it with `--eighth` on a checkout with `prototype.patch`
applied and the table regenerated to reproduce
`l2-eighth-octave-table-72d0519a4.tsv`.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/l2_table_to_tsv.py <root> [--eighth]
"""
import os
import re
import sys

EIGHTH = (1099511627776, 1199025932246, 1307547050780, 1425890169699,
          1554944255988, 1695678735019, 1849150772654, 2016513216443)


def on_eighth_ladder(key):
    power = key.bit_length() - 1
    return any(key == -(-(m << power) >> 40) for m in EIGHTH)


ROW = re.compile(r"\((\d+), ([\d_]+)\) => Some\(&\[([^\]]*)\]\)")


def main():
    root = sys.argv[1]
    eighth = "--eighth" in sys.argv[2:]
    print("profile", "d", "collision_l2_sq", "max_width_by_rank", sep="\t")
    for profile in ("q32", "q64", "q128"):
        path = os.path.join(root, "crates", "akita-params", "src", "sis", "generated_l2_sis_table", profile + ".rs")
        rows = []
        with open(path) as handle:
            for match in ROW.finditer(handle.read()):
                d, key = int(match.group(1)), int(match.group(2).replace("_", ""))
                if d in (64, 128) and (not eighth or on_eighth_ladder(key)):
                    widths = [x.strip().replace("_", "") for x in match.group(3).split(",") if x.strip()]
                    rows.append((d, key, ",".join(widths)))
        for d, key, widths in sorted(rows):
            print(profile, d, key, widths, sep="\t")


if __name__ == "__main__":
    main()
