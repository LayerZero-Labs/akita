#!/usr/bin/env python3
"""What the benchmark report gives for peak memory and proof length.

`specs/galois-collapsed-packing.md` decides a benchmark from the median of
three measured runs. This script loads `scripts/profile_bench_report.py`
of the checked-out commit, combines three runs whose peak RSS and
serialized proof length are both 100, 120, and 101, and prints what the
combined summary reports for each next to the median. On `main` at
`72d0519a4` the combined summary reports the maximum of the RSS and the
proof length of the first run, and its per-run samples do not retain the
proof length. The output is checked in as
`benchmark-statistic-72d0519a4.txt`.

Run it from the repository root. It needs only the Python standard
library and writes no bytecode.

    python3 specs/evidence/galois-collapsed-packing/benchmark_statistic_check.py
    python3 specs/evidence/galois-collapsed-packing/benchmark_statistic_check.py --self-test
"""

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

SAMPLES = (100, 120, 101)
QUANTITIES = ("max_rss_kib", "proof_size_bytes")


def load_combine(root):
    """`combine_case_run_summaries` of the checked-out reporting script."""
    scripts = Path(root) / "scripts"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(
        "profile_bench_report", scripts / "profile_bench_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.combine_case_run_summaries


def report(combine):
    runs = [
        {"run_index": index, "exit_code": 0, **{name: value for name in QUANTITIES}}
        for index, value in enumerate(SAMPLES)
    ]
    combined = combine(runs)
    lines = [
        "samples\t" + ", ".join(str(value) for value in SAMPLES),
        f"median\t{statistics.median(SAMPLES)}",
    ]
    for name in QUANTITIES:
        retained = [sample[name] for sample in combined["samples"] if name in sample]
        lines.append(f"{name} in the combined summary\t{combined[name]}")
        lines.append(f"{name} values retained per run\t{len(retained)} of {len(SAMPLES)}")
    return lines


def self_test():
    def first_and_max(runs):
        """The behavior of the base commit."""
        combined = dict(runs[0])
        combined["max_rss_kib"] = max(run["max_rss_kib"] for run in runs)
        combined["samples"] = [{"max_rss_kib": run["max_rss_kib"]} for run in runs]
        return combined

    def medians(runs):
        """The behavior the spec requires of the review report."""
        combined = {name: statistics.median(run[name] for run in runs) for name in QUANTITIES}
        combined["samples"] = [{name: run[name] for name in QUANTITIES} for run in runs]
        return combined

    assert report(first_and_max) == [
        "samples\t100, 120, 101",
        "median\t101",
        "max_rss_kib in the combined summary\t120",
        "max_rss_kib values retained per run\t3 of 3",
        "proof_size_bytes in the combined summary\t100",
        "proof_size_bytes values retained per run\t0 of 3",
    ]
    assert report(medians)[2:] == [
        "max_rss_kib in the combined summary\t101",
        "max_rss_kib values retained per run\t3 of 3",
        "proof_size_bytes in the combined summary\t101",
        "proof_size_bytes values retained per run\t3 of 3",
    ]
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="the repository root")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    print("\n".join(report(load_combine(args.root))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
