#!/usr/bin/env python3
"""Run every evidence script and compare its output with the saved file.

    python3 -I -B specs/evidence/tier1-proof-size-optimizations/check_outputs.py [--skip-model]

Run it from the repository root. It writes nothing. For each script it
checks that the script exits 0 and, where a saved output exists, that the
standard output equals the saved file byte for byte:

  sizing_census.py              sizing-census-72d0519a4.tsv
  exact_pricing.py              exact-pricing-output.txt
  table_structure_check.py      table-structure-output.txt
  byte_quantities.py            byte-quantities-output.txt
  truncation_model.py           truncation-model-output.txt
  replan/objective_terms.py     replan/objective-terms.txt
  replan/compare_catalogs.py    the first block of each variant in
                                replan/results.txt
  extraction_constants_check.py, stride_gadget_check.py,
  rice_parameter_check.py       exit status only

It also checks that `exact-width-rows-72d0519a4.tsv` has a row for every
key that `replan/exact_width_jobs.py` asks for. `truncation_model.py` takes
about three minutes; `--skip-model` leaves it out.

The check does not re-run the planner or the SIS estimator. The re-planned
catalogs, the score lines, the two estimator data files and the measured
Rice sizes are inputs here; the README says how each was produced.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = [sys.executable, "-I", "-B"]


def run(script, *args):
    result = subprocess.run(
        PYTHON + [os.path.join(HERE, script), *args], capture_output=True, text=True
    )
    assert result.returncode == 0, (script, result.returncode, result.stderr[-2000:])
    return result.stdout


def saved(name):
    with open(os.path.join(HERE, name)) as handle:
        return handle.read()


def main():
    skip_model = "--skip-model" in sys.argv[1:]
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
    catalog = os.path.join(HERE, "..", "..", "..", "artifacts", "schedule-catalog.tsv")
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
