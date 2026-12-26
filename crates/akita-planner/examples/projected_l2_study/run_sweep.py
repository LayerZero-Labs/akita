#!/usr/bin/env python3
"""Shardable runner for the projected-L2 study over many cases.

usage:
  run_sweep.py cases                                     print the sweep's case labels
  run_sweep.py run --binary BIN --out DIR [--rows R,...] [--row-seconds S] CASE...
  run_sweep.py assemble --out DIR                        merge every shard under DIR

`run` plans each case's baseline with the production generator (`json-catalog` with
`STUDY_BASELINE_DIR=DIR/baselines`), then runs the rows one process at a time and
writes `DIR/rows/<case>.<row>.json` with `DIR/times/<case>.<row>.json` (wall, CPU, peak
RSS) beside it. Finished rows are skipped, so a run resumes, and shards that share
nothing but the case list can run on separate machines; copy their `rows/` and
`times/` into one DIR before `assemble`.

Rows `A-i16` and `+3` run only when a larger row cannot stand in for them. Each added
lever only enlarges the search space, so a smaller row equals the larger row whenever
the larger row's optimum lies in the smaller space:
- `A-i16` equals `+1` when `+1` needs no I32 witness cells (every deterministic cell
  bound fits i16);
- `+3` equals `+5` when `+5` uses no evaluation-trace 256/512 filter.
The two rows search on different grids, so an inferred row can differ from a run one by
the search's slack. `assemble` marks every inferred cell.

`BIN` is the `projected_l2_study` example built with `--features catalog-security`.
"""

import argparse
import json
import os
import subprocess
import sys
import time

SOURCES = {"dense": range(18, 31, 2), "onehot": range(28, 41, 2), "bits": range(24, 37, 2)}
FIELDS = ["fp128", "fp64"]
ROWS = ["A", "+1", "+2", "+5", "+6", "+7"]
TABLE_ROWS = ["catalog", "A", "A-i16", "+1", "+2", "+3", "+5", "+6", "+7"]
I32 = "I32 witness cells"
ET_FILTER = "evaluation-trace 256/512 filter"


def sweep_cases():
    return [f"{field}-{source}-{nv}" for field in FIELDS for source, sizes in SOURCES.items() for nv in sizes]


def write_json(path, value):
    temporary = f"{path}.tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=1)
    os.replace(temporary, path)


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def timed(command, env, log_stem):
    """Run `command`, logging to `log_stem.{txt,log}`; return its exit code and resources."""
    started = time.monotonic()
    with open(f"{log_stem}.txt", "w") as out, open(f"{log_stem}.log", "w") as err:
        child = subprocess.Popen(command, env=env, stdout=out, stderr=err)
        _, status, usage = os.wait4(child.pid, 0)
    wall = time.monotonic() - started
    code = os.waitstatus_to_exitcode(status)
    return code, {
        "wall_s": round(wall, 1),
        "cpu_s": round(usage.ru_utime + usage.ru_stime, 1),
        "max_rss_mb": round(usage.ru_maxrss / 1024),
        "exit": code,
        "load_1m": float(open("/proc/loadavg").read().split()[0]),
    }


def run_row(args, case, row, env):
    out = args.out
    row_path = f"{out}/rows/{case}.{row}.json"
    if os.path.exists(row_path):
        return read_json(row_path)
    mode = ["json-catalog", case] if row == "catalog" else ["study", case]
    env = dict(env, STUDY_GROUP=row)
    code, usage = timed([args.binary, *mode], env, f"{out}/logs/{case}.{row}")
    usage["row"], usage["case"] = row, case
    write_json(f"{out}/times/{case}.{row}.json", usage)
    print(f"{case} {row} exit={code} wall={usage['wall_s']}s", flush=True)
    return read_json(row_path) if os.path.exists(row_path) else None


def run(args):
    out = args.out
    for directory in ["rows", "times", "logs", "baselines"]:
        os.makedirs(f"{out}/{directory}", exist_ok=True)
    env = dict(
        os.environ,
        STUDY_BASELINE_DIR=f"{out}/baselines",
        STUDY_JSON_DIR=f"{out}/rows",
        STUDY_THREADS="1",
        STUDY_SEARCH_THREADS=str(args.search_threads),
        STUDY_ROW_SECONDS=str(args.row_seconds),
    )
    rows = args.rows.split(",") if args.rows else ["catalog", *ROWS]
    for case in args.cases:
        results = {row: run_row(args, case, row, env) for row in rows}
        plus1, plus5 = results.get("+1"), results.get("+5")
        if plus1 is not None and I32 in plus1["needs"]:
            run_row(args, case, "A-i16", env)
        if plus5 is not None and ET_FILTER in plus5["needs"]:
            run_row(args, case, "+3", env)


def level_summary(row):
    levels = row.get("levels", [])
    terminal = row.get("terminal", {})
    return f"{len(levels)} folds, T d={terminal.get('ring_dims', {}).get('A', '?')}"


def assemble(args):
    out = args.out
    rows, times = {}, {}
    for name in os.listdir(f"{out}/rows"):
        if name.endswith(".json"):
            case, row = name[: -len(".json")].split(".", 1)
            rows[(case, row)] = read_json(f"{out}/rows/{name}")
    for name in os.listdir(f"{out}/times"):
        if name.endswith(".json"):
            case, row = name[: -len(".json")].split(".", 1)
            times[(case, row)] = read_json(f"{out}/times/{name}")
    cells = {}
    for case in sweep_cases():
        resolved = {}
        for row in TABLE_ROWS:
            if (case, row) in rows:
                resolved[row] = (rows[(case, row)], None)
        if "A-i16" not in resolved and "+1" in resolved and I32 not in resolved["+1"][0]["needs"]:
            resolved["A-i16"] = (resolved["+1"][0], "+1")
        if "+3" not in resolved and "+5" in resolved and ET_FILTER not in resolved["+5"][0]["needs"]:
            resolved["+3"] = (resolved["+5"][0], "+5")
        cells[case] = {
            row: {
                "total_bytes": value["total_bytes"],
                "inferred_from": source,
                "needs": value.get("needs", []),
                "summary": level_summary(value),
                "shipped_catalog_bytes": value.get("shipped_catalog_bytes"),
                "time": times.get((case, row)) if source is None else None,
            }
            for row, (value, source) in resolved.items()
        }
    write_json(f"{out}/sweep.json", cells)
    os.makedirs(f"{out}/tables", exist_ok=True)
    for field in FIELDS:
        for source, sizes in SOURCES.items():
            lines = [f"# {field} {source}", "", "Bytes, and % against the production baseline (`catalog`). `= R` marks a row equal to row R by the superset rule.", ""]
            lines.append("| row | " + " | ".join(f"2^{nv}" for nv in sizes) + " |")
            lines.append("|---|" + "---|" * len(sizes))
            for row in TABLE_ROWS:
                entries = []
                for nv in sizes:
                    entry = cells[f"{field}-{source}-{nv}"].get(row)
                    base = cells[f"{field}-{source}-{nv}"].get("catalog")
                    if entry is None:
                        entries.append("pending")
                        continue
                    text = f"{entry['total_bytes']:,}"
                    if base is not None and row != "catalog":
                        text += f" ({100 * (entry['total_bytes'] - base['total_bytes']) / base['total_bytes']:+.1f}%)"
                    if entry["inferred_from"]:
                        text += f" = {entry['inferred_from']}"
                    entries.append(text)
                lines.append(f"| {row} | " + " | ".join(entries) + " |")
            with open(f"{out}/tables/{field}-{source}.md", "w") as handle:
                handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    runner = commands.add_parser("run")
    runner.add_argument("--binary", required=True)
    runner.add_argument("--out", required=True)
    runner.add_argument("--rows")
    runner.add_argument("--row-seconds", type=int, default=7200)
    runner.add_argument("--search-threads", type=int, default=2)
    runner.add_argument("cases", nargs="+")
    assembler = commands.add_parser("assemble")
    assembler.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "cases":
        print("\n".join(sweep_cases()))
    elif args.command == "run":
        run(args)
    else:
        assemble(args)


if __name__ == "__main__":
    sys.exit(main())
