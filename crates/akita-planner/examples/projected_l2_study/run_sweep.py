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


STEPS = [("A", "catalog"), ("A-i16", "A"), ("+1", "A-i16"), ("+2", "+1"), ("+3", "+2"), ("+5", "+3"), ("+6", "+5"), ("+7", "+6")]


def level_slices(level, catalog):
    """B slices of a row level: its own field, else a kept catalog level's slices from the
    case's catalog row, else one (a searched level written before slices were recorded)."""
    if "slices" in level:
        return level["slices"]
    if level.get("norm_route") != "projected-l2" and catalog:
        return catalog["levels"][level["index"]]["slices"]
    return 1


def setup_shape_line(ident, row, catalog):
    """One `setup-score` line for a row JSON, or None when the row has no levels."""
    if not row.get("levels") or "terminal" not in row:
        return None
    parts = [f"{ident} {row['case']}"]
    for level in row["levels"]:
        dims, ranks, digits = level["ring_dims"], level["ranks"], level["digits"]
        subring = dims["challenge"] if level["packing"] == "coefficient" else 0
        fields = [
            dims["A"], dims["B"], dims["D"], ranks["A"], ranks["B"], ranks["D"],
            level["positions"], digits["inner"], level["blocks"], level_slices(level, catalog),
            digits["t"], digits["e"], subring, 1 if level["commitment"] == "compressed" else 0,
        ]
        parts.append(" ".join(str(field) for field in fields))
    terminal = row["terminal"]
    parts.append(f"{terminal['ring_dims']['A']} {terminal['ranks']['A']} {terminal['positions']}")
    return ";".join(parts)


def score_setup(binary, rows_dir, out_path):
    """Score every study row in `rows_dir` with production's setup sizing. A catalog row
    carries its own `setup`, from the production functions on its schedule."""
    lines, scores, rows = [], {}, {}
    for name in sorted(os.listdir(rows_dir)):
        if name.endswith(".json"):
            with open(os.path.join(rows_dir, name)) as handle:
                rows[name[: -len(".json")]] = json.load(handle)
    catalogs = {row["case"]: row for row in rows.values() if row.get("row") == "catalog"}
    for ident, row in rows.items():
        if row.get("row", "").startswith("catalog"):
            if "setup" in row:
                scores[ident] = row["setup"]
            continue
        line = setup_shape_line(ident, row, catalogs.get(row.get("case")))
        if line:
            lines.append(line)
    shapes = out_path + ".shapes"
    with open(shapes, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    output = subprocess.run([binary, "setup-score", shapes], check=True, capture_output=True, text=True).stdout
    for line in output.splitlines():
        ident, first, fields, a, b, d = line.split()
        scores[ident] = {
            "first_direct_setup_capacity": int(first),
            "setup_fields": int(fields),
            "root_footprints": {"A": int(a), "B": int(b), "D": int(d)},
        }
    with open(out_path, "w") as handle:
        json.dump(scores, handle, indent=1, sort_keys=True)
    return scores


def levels_needing(row, need):
    return [f"L{level['index']}" for level in row.get("levels", []) if need in level.get("needs", [])]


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
                "i32_levels": levels_needing(value, I32),
                "et_filter_levels": levels_needing(value, ET_FILTER),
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
    write_summary(out, cells)


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else None


def write_summary(out, cells):
    """Per-step marginal bytes, the +1 and +5 verdicts per case, and planner time."""
    lines = ["# Sweep summary", "", "## Marginal bytes per step", ""]
    lines.append("Each column is the row minus the row before it; `=` marks a step that is zero by the superset rule.")
    lines.append("")
    lines.append("| case | catalog | " + " | ".join(f"{row} − {prev}" for row, prev in STEPS) + " | +7 vs catalog |")
    lines.append("|---|---|" + "---|" * (len(STEPS) + 1))
    marginals = {row: [] for row, _ in STEPS}
    verdicts = []
    for case, rows in cells.items():
        if "catalog" not in rows:
            continue
        entries = [f"{rows['catalog']['total_bytes']:,}"]
        for row, prev in STEPS:
            if row in rows and prev in rows:
                delta = rows[row]["total_bytes"] - rows[prev]["total_bytes"]
                marginals[row].append(delta)
                entries.append("=" if rows[row]["inferred_from"] else f"{delta:+,}")
            else:
                entries.append("pending")
        last = rows.get("+7")
        entries.append(
            f"{100 * (last['total_bytes'] - rows['catalog']['total_bytes']) / rows['catalog']['total_bytes']:+.1f}%"
            if last
            else "pending"
        )
        lines.append(f"| {case} | " + " | ".join(entries) + " |")
        plus1, plus5 = rows.get("+1"), rows.get("+5")
        if plus1 and "A-i16" in rows:
            levels = plus1["i32_levels"]
            delta = plus1["total_bytes"] - rows["A-i16"]["total_bytes"]
            reason = f"I32 fallback at {', '.join(levels)}" if levels else "no level needs the I32 fallback, so +1 = A-i16"
            verdicts.append((case, "+1", delta, reason))
        if plus5 and "+3" in rows:
            levels = plus5["et_filter_levels"]
            delta = plus5["total_bytes"] - rows["+3"]["total_bytes"]
            reason = f"256/512 filter at {', '.join(levels)}" if levels else "no 256/512 filter drawn, so +5 = +3"
            verdicts.append((case, "+5", delta, reason))
    lines += ["", "| step | cases | nonzero | min | median | max |", "|---|---|---|---|---|---|"]
    for row, prev in STEPS:
        values = marginals[row]
        if values:
            lines.append(
                f"| {row} − {prev} | {len(values)} | {sum(1 for v in values if v)} | {min(values):+,} | {median(values):+,} | {max(values):+,} |"
            )
    lines += ["", "## Do +1 and +5 move bytes?", "", "| case | step | bytes vs the row without it | why |", "|---|---|---|---|"]
    lines += [f"| {case} | {step} | {delta:+,} | {reason} |" for case, step, delta, reason in verdicts]
    lines += ["", "## Baseline against the shipped catalog", "", "| case | generator | shipped |", "|---|---|---|"]
    for case, rows in cells.items():
        catalog = rows.get("catalog")
        if catalog and catalog["shipped_catalog_bytes"] is not None:
            shipped = catalog["shipped_catalog_bytes"]
            mark = "" if shipped == catalog["total_bytes"] else " (differs)"
            lines.append(f"| {case} | {catalog['total_bytes']:,} | {shipped:,}{mark} |")
    lines += ["", "## Planner time", "", "| row | runs | median wall (s) | max wall (s) | max peak RSS (MB) | lane-hours |", "|---|---|---|---|---|---|"]
    total = 0.0
    for row in TABLE_ROWS:
        runs = [entry["time"] for rows in cells.values() if (entry := rows.get(row)) and entry["time"]]
        if runs:
            hours = sum(run["wall_s"] for run in runs) / 3600
            total += hours
            lines.append(
                f"| {row} | {len(runs)} | {median([r['wall_s'] for r in runs])} | {max(r['wall_s'] for r in runs)} | {max(r['max_rss_mb'] for r in runs)} | {hours:.2f} |"
            )
    lines.append(f"| all | | | | | {total:.2f} |")
    with open(f"{out}/summary.md", "w") as handle:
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
    scorer = commands.add_parser("setup", help="score rows' shared setup with production's sizing")
    scorer.add_argument("--binary", required=True)
    scorer.add_argument("--rows", required=True)
    scorer.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "cases":
        print("\n".join(sweep_cases()))
    elif args.command == "run":
        run(args)
    elif args.command == "setup":
        score_setup(args.binary, args.rows, args.out)
    else:
        assemble(args)


if __name__ == "__main__":
    sys.exit(main())
