#!/usr/bin/env python3
"""Write the job file for the `exact_width_rows` estimator example.

Reads the census TSV and prints one job per (norm, profile, ring dimension,
bound, rank range) that `exact_pricing.py` looks up: the exact bound of every
matrix under each extraction constant, the stride-gadget bounds, and the
Euclidean bound of every infinity-route fold. On the census of `72d0519a4`
that is 1,928 jobs on 1,846 distinct (norm, profile, ring dimension, bound)
keys: a key can have two rank ranges. The example prints one row per key
and rank, without a header line.

The job file is a superset of what `exact_pricing.py` reads. It also lists
the stride bounds of the twelve direct terminals. `exact_pricing.py` does not
look those up, because a direct terminal has no stride.

    python3 specs/evidence/tier1-proof-size-optimizations/replan/exact_width_jobs.py \
      specs/evidence/tier1-proof-size-optimizations/sizing-census-72d0519a4.tsv > jobs.txt
"""
import csv
import sys

PROFILE = {"Q32Offset99": "q32", "Q64Offset59": "q64", "Q128Offset6A23801F": "q128"}
# certified operator-norm thresholds of the filtered challenge families
GAMMA = {64: 18, 128: 13}
# 64, 256/9 and 1543/100, as multiples of 64
CONSTANTS = ((1, 1), (4, 9), (1543, 6400))


def main():
    with open(sys.argv[1]) as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    jobs = set()
    for r in rows:
        profile, d, rank = PROFILE[r["profile"]], int(r["d"]), int(r["rank"])
        low = max(1, rank - 3)
        pm1, pm2 = (int(x) for x in r["challenge"].split("+"))
        omega = pm1 + 2 * pm2
        exact = int(r["exact_bound"])
        if r["route"] == "L2":
            for num, den in CONSTANTS:
                jobs.add(("l2", profile, d, -(-exact * num // den), low, rank + 1))
            continue
        basis, digits, chunks = int(r["b"]), int(r["digits"]), int(r["chunks"])
        assert exact == 4 * omega * (basis**digits - 1) * chunks, r
        jobs.add(("inf", profile, d, exact, low, rank))
        if digits >= 2:
            top = basis ** (digits - 1)
            strides = {1, top // 32, top // 16, top // 8, top // 4, top // 2, 3 * top // 4}
            for stride in sorted(max(1, g) for g in strides):
                jobs.add(("inf", profile, d, 4 * omega * ((top - 1) + (basis - 1) * stride) * chunks, low, rank))
        # the same fold priced by its Euclidean norm (Part 3)
        reach = (basis // 2) * ((basis**digits - 1) // (basis - 1)) * chunks
        coordinates = int(r["width"]) * d
        for gamma in {omega, GAMMA.get(d, omega)}:
            for num, den in ((64, 1), (256, 9)):
                bound = -(-num * gamma * gamma * coordinates * reach * reach // den)
                if bound < 2**120:
                    jobs.add(("l2", profile, d, bound, low, rank))
    for job in sorted(jobs):
        print(*job)


if __name__ == "__main__":
    main()
