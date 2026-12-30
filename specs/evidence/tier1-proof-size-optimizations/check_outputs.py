#!/usr/bin/env python3
"""Run every evidence script and compare its output with the saved file.

    python3 -I -B specs/evidence/tier1-proof-size-optimizations/check_outputs.py \
      [--skip-model] [--root DIR]

Run it from the repository root. It writes nothing. The saved outputs are
tied to `main` at `72d0519a4`: the census, the table structure and the
catalog comparisons read the schedule artifacts, the catalog and the two
generated SIS tables of a source tree. By default that tree is the checkout
that holds this folder, which reproduces the outputs as long as those inputs
equal the ones of `72d0519a4`. After a part of the spec lands they no longer
do. `--root DIR` names the tree to read instead. To check against the pinned
base from any later checkout:

    git worktree add ../akita-72d0519a4 72d0519a4
    python3 -I -B specs/evidence/tier1-proof-size-optimizations/check_outputs.py \
      --root ../akita-72d0519a4

For each script it checks that the script exits 0 and, where a saved output
exists, that the standard output equals the saved file byte for byte:

  sizing_census.py              sizing-census-72d0519a4.tsv
  exact_pricing.py              exact-pricing-output.txt
  table_structure_check.py      table-structure-output.txt
  byte_quantities.py            byte-quantities-output.txt
  truncation_model.py           truncation-model-output.txt
  replan/objective_terms.py     replan/objective-terms.txt
  replan/compare_catalogs.py    the first block of each variant in
                                replan/results.txt
  replan/apply_truncation.py --check
                                replan/truncation-rows-<variant>.tsv against
                                replan/catalog-<variant>.tsv, for the five
                                variants with truncation: 581 Euclidean-route
                                rows, searched over every rank, and 49
                                infinity-route rows, which the prototype
                                leaves untruncated
  extraction_constants_check.py, stride_gadget_check.py,
  rice_parameter_check.py       exit status only

It also checks that `exact-width-rows-72d0519a4.tsv` has a row for every
key that `replan/exact_width_jobs.py` asks for, and that each line of PINNED
is in its saved output. PINNED holds the summary figures that the spec and
the README quote and that a script only prints: because the saved outputs
are compared with the scripts byte for byte, a pinned line is an assertion
on the script. `truncation_model.py` takes about three minutes;
`--skip-model` leaves it out.

The check does not re-run the planner or the SIS estimator. The re-planned
catalogs, the score lines, the two estimator data files and the measured
Rice sizes are inputs here; the README says how each was produced.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = [sys.executable, "-I", "-B"]
ENV = dict(os.environ)
TRUNCATED = (
    "ladder8-trunc",
    "ladder8-trunc-stride",
    "ladder8-trunc-stride-c256",
    "ladder8-trunc-stride-c256-t1543",
    "ladder8-trunc-stride-c1543",
)
# (saved output, line that must be in it, with leading spaces stripped)
PINNED = (
    ("table-structure-output.txt", "q32: cells 4780 | effective width differs from the raw width: 843 | effective width falls at the next rank: 13"),
    ("table-structure-output.txt", "q64: cells 9280 | effective width differs from the raw width: 2155 | effective width falls at the next rank: 27"),
    ("table-structure-output.txt", "q128: cells 7040 | effective width differs from the raw width: 1645 | effective width falls at the next rank: 0"),
    ("table-structure-output.txt", "rank 7: 8, rank 8: 0, rank 9: 10, rank 10: 12, rank 11: 14, rank 12: 0, rank 13: 18"),
    ("table-structure-output.txt", "Euclidean key count on fp64 and fp128 at 4, 8 and 16 keys per octave: 192, 336, 624"),
    ("table-structure-output.txt", "Euclidean key count on fp32 at 4, 8 and 16 keys per octave: 159, 287, 543"),
    ("table-structure-output.txt", "all cells: keys today 983 | on the ladder 5839"),
    ("exact-pricing-output.txt", "choices (row, constant, ladder) at a rank above the smallest secure rank: 0"),
    ("exact-pricing-output.txt", "q128 3 lower rank Gamma(s), the fold's draw ring 1543/100 25"),
    ("exact-pricing-output.txt", "q32 3 lower rank Gamma(s), the fold's draw ring 1543/100 5"),
    ("exact-pricing-output.txt", "q32 3 lower rank Gamma(s), the fold's draw ring 1543/100 of those, direct terminals 1"),
    ("exact-pricing-output.txt", "q64 3 lower rank Gamma(s), the fold's draw ring 1543/100 8"),
    ("exact-pricing-output.txt", "q128 256/9 32"),
    ("exact-pricing-output.txt", "q128 256/9 of those, at most 8 blocks 10"),
    ("exact-pricing-output.txt", "q128 256/9 of those, F at most 8 9"),
    ("exact-pricing-output.txt", "q32 256/9 0"),
    ("exact-pricing-output.txt", "q64 256/9 0"),
    ("exact-pricing-output.txt", "q128 1543/100 133"),
    ("exact-pricing-output.txt", "q128 1543/100 of those, at most 8 blocks 14"),
    ("exact-pricing-output.txt", "q128 1543/100 of those, F at most 8 13"),
    ("exact-pricing-output.txt", "q32 1543/100 18"),
    ("exact-pricing-output.txt", "q32 1543/100 of those, F at most 8 6"),
    ("exact-pricing-output.txt", "q64 1543/100 23"),
    ("exact-pricing-output.txt", "q64 1543/100 of those, F at most 8 2"),
    ("exact-pricing-output.txt", "q128 matrices 183"),
    ("exact-pricing-output.txt", "q32 matrices 30"),
    ("exact-pricing-output.txt", "q64 matrices 33"),
    ("exact-pricing-output.txt", "q128 fold lower rank at some tested stride 174"),
    ("exact-pricing-output.txt", "q32 fold lower rank at some tested stride 38"),
    ("exact-pricing-output.txt", "q64 fold lower rank at some tested stride 38"),
    ("exact-pricing-output.txt", "q128 terminal priced from the scheduled cap, lower rank on the keys of main 0"),
    ("exact-pricing-output.txt", "q32 terminal priced from the scheduled cap, lower rank on the keys of main 0"),
    ("exact-pricing-output.txt", "of the d in {256, 512} matrices, with a bound of 2^68 or more at some constant: 5"),
    ("exact-pricing-output.txt", "(b) C = 64 up to d_t = 49 | C = 256/9 up to d_t = 48 | C = 1543/100 up to d_t = 47"),
    (
        "exact-pricing-output.txt",
        "d_t = 47, C = 1543/100: (a) holds for carry, (b) holds, bound 2^119.959 is above the largest key: "
        "(c) fails and the schedule audit rejects",
    ),
    (
        "exact-pricing-output.txt",
        "d_t = 5: R_inf = 2193, 8 omega R_inf = 894744, 8 omega max(tau_T, R_inf) = 894744, key = 1670760, "
        "effective width at rank 5 = 245, pricing width 517: rejected",
    ),
    ("byte-quantities-output.txt", "all profiles: the catalog counts the estimate on 96 of 114 terminals and the budget on 18"),
    ("byte-quantities-output.txt", "fp32: measured payload below its own row's estimate by 1953 to 1971 B"),
    ("byte-quantities-output.txt", "fp64: measured payload below its own row's estimate by 2386 to 2488 B"),
    ("byte-quantities-output.txt", "fp128: measured payload below its own row's estimate by 2256 to 2282 B"),
)
PINNED_MODEL = (
    ("truncation-model-output.txt", "residual-gate failures over all cases: 13 of 106000 residual trials "
                                    "(Euclidean cases: 13 of 100000; infinity cases: 0 of 6000)"),
)


def run(script, *args):
    result = subprocess.run(
        PYTHON + [os.path.join(HERE, script), *args], capture_output=True, text=True, env=ENV
    )
    assert result.returncode == 0, (script, result.returncode, result.stderr[-2000:])
    return result.stdout


def saved(name):
    with open(os.path.join(HERE, name)) as handle:
        return handle.read()


def main():
    args = sys.argv[1:]
    skip_model = "--skip-model" in args
    root = os.path.join(HERE, "..", "..", "..")
    if "--root" in args:
        root = os.path.abspath(args[args.index("--root") + 1])
        ENV["AKITA_EVIDENCE_ROOT"] = root
    with_output = [
        ("sizing_census.py", "sizing-census-72d0519a4.tsv"),
        ("exact_pricing.py", "exact-pricing-output.txt"),
        ("table_structure_check.py", "table-structure-output.txt"),
        ("byte_quantities.py", "byte-quantities-output.txt"),
        ("replan/objective_terms.py", "replan/objective-terms.txt"),
    ]
    if not skip_model:
        with_output.append(("truncation_model.py", "truncation-model-output.txt"))
    for script, output in with_output:
        assert run(script) == saved(output), f"{script} does not reproduce {output}"
        print(f"ok  {script} reproduces {output}")
    for script in (
        "extraction_constants_check.py",
        "stride_gadget_check.py",
        "rice_parameter_check.py",
    ):
        run(script)
        print(f"ok  {script} exits 0")

    # replan/results.txt: the lines after "== <variant>" up to the first
    # indented line are the output of compare_catalogs.py
    catalog = os.path.join(root, "artifacts", "schedule-catalog.tsv")
    blocks, variant = {}, None
    for line in saved("replan/results.txt").splitlines():
        if line.startswith("== "):
            variant = line[3:].strip()
            blocks[variant] = []
        elif variant is not None and line and not line.startswith(" "):
            blocks[variant].append(line)
    assert len(blocks) == 12, sorted(blocks)
    for variant, lines in blocks.items():
        out = run(
            "replan/compare_catalogs.py",
            catalog,
            os.path.join(HERE, "replan", f"catalog-{variant}.tsv"),
        )
        assert out.splitlines() == lines, f"results.txt differs on {variant}"
    print("ok  replan/compare_catalogs.py reproduces the 12 comparisons of replan/results.txt")

    # the truncation catalogs follow from the per-row inputs at the planned rank
    searched = skipped = 0
    for variant in TRUNCATED:
        words = run(
            "replan/apply_truncation.py",
            "--check",
            os.path.join(HERE, "replan", f"truncation-rows-{variant}.tsv"),
            os.path.join(HERE, "replan", f"catalog-{variant}.tsv"),
        ).split()
        # "<rows> rows: <n> Euclidean-route rows, ...; <k> infinity-route rows, ..."
        searched += int(words[2])
        skipped += int(words[words.index("infinity-route") - 1])
    assert (searched, skipped) == (581, 49), (searched, skipped)
    print(
        f"ok  replan/apply_truncation.py --check reproduces the {len(TRUNCATED)} truncation catalogs from their rows: "
        f"{searched} Euclidean-route rows searched over every rank, {skipped} infinity-route rows left untruncated"
    )

    # summary figures that the spec and the README quote
    pinned = PINNED + (() if skip_model else PINNED_MODEL)
    for name, line in pinned:
        assert line in {text.strip() for text in saved(name).splitlines()}, (name, line)
    print(f"ok  the saved outputs hold the {len(pinned)} pinned summary lines")

    # every key of the job file has a row in the estimator data
    jobs = run("replan/exact_width_jobs.py", os.path.join(HERE, "sizing-census-72d0519a4.tsv"))
    have = set()
    for line in saved("exact-width-rows-72d0519a4.tsv").splitlines()[1:]:
        norm, profile, d, bound, rank, _ = line.split("\t")
        have.add((norm, profile, d, bound, int(rank)))
    job_lines = jobs.splitlines()
    keys = set()
    for line in job_lines:
        norm, profile, d, bound, low, high = line.split()
        keys.add((norm, profile, d, bound))
        for rank in range(int(low), int(high) + 1):
            assert (norm, profile, d, bound, rank) in have, line
    print(
        f"ok  exact-width-rows-72d0519a4.tsv covers the {len(job_lines)} jobs "
        f"({len(keys)} distinct keys) of replan/exact_width_jobs.py"
    )
    if skip_model:
        print("skipped truncation_model.py")
    print("all outputs reproduce")


if __name__ == "__main__":
    main()
