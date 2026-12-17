"""Summarize run_matched.sh logs into the matched LaZer comparison table.

Usage: python3 -I summarize.py OUT_DIR [--json FILE]

For every process, the script takes the median of its three timed runs
(Whiteout's BENCH_JSON line already reports these medians; for LaZer it drops
repetition 0, the warm-up). A table cell is the median over processes of these
per-process medians, followed by the smallest and largest per-process median.
The cost of zero knowledge is the ZK cell minus the clear cell. Memory is the
largest peak resident set over the ZK processes.
"""
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
json_path = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
NAME = re.compile(r"(whiteout|lazer)-(clear|zk)-(\d+)-r(\d+)\.log$")


def rss_gib(text):
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    return int(m.group(1)) / 2**20


def exit_status(text):
    m = re.search(r"Exit status: (\d+)", text)
    return int(m.group(1)) if m else None


def whiteout(text):
    line = next(l for l in text.splitlines() if l.startswith("BENCH_JSON "))
    d = json.loads(line[len("BENCH_JSON "):])
    return {"prove_s": d["prove_ms"] / 1e3, "verify_ms": d["verify_ms"],
            "kib": (d["proof_bytes"] + d["commitment_bytes"]) / 1024, "reps": d["reps"]}


def lazer(text):
    reps = [l.split() for l in text.splitlines() if l.startswith("=== OH result")]
    # Fields after "rep=i": internal, expansion, prove, verify (seconds).
    timed = reps[1:]
    kb = float(re.search(r"Estimated proof size: ([\d.]+)KB", text).group(1))
    return {"prove_s": st.median(float(r[6]) for r in timed),
            "verify_ms": st.median(float(r[7]) for r in timed) * 1e3, "kib": kb, "reps": len(timed)}


procs = defaultdict(dict)  # (system, mode, size) -> {round: record}
for path in sorted(out.glob("*.log")):
    m = NAME.search(path.name)
    if not m:
        continue
    system, mode, size, rnd = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    text = path.read_text()
    if exit_status(text) != 0:
        sys.exit(f"{path.name}: process did not exit cleanly")
    rec = whiteout(text) if system == "whiteout" else lazer(text)
    if rec["reps"] != 3:
        sys.exit(f"{path.name}: expected 3 timed runs, found {rec['reps']}")
    rec["rss_gib"] = rss_gib(text)
    procs[(system, mode, size)][rnd] = rec

sizes = sorted({k[2] for k in procs})
rounds = sorted({r for v in procs.values() for r in v})
for k, v in procs.items():
    if sorted(v) != rounds:
        sys.exit(f"{k}: rounds {sorted(v)} differ from {rounds}")


def cell(system, mode, size, key):
    vals = [procs[(system, mode, size)][r][key] for r in rounds]
    return {"median": st.median(vals), "min": min(vals), "max": max(vals), "values": vals}


rows = []
for s in sizes:
    row = {"log2_outputs": s}
    for system in ("lazer", "whiteout"):
        for mode in ("clear", "zk"):
            row[f"{system}_{mode}"] = {k: cell(system, mode, s, k) for k in ("prove_s", "verify_ms", "kib", "rss_gib")}
        z, c = row[f"{system}_zk"], row[f"{system}_clear"]
        row[f"{system}_added"] = {k: z[k]["median"] - c[k]["median"] for k in ("prove_s", "verify_ms", "kib")}
        row[f"{system}_zk_rss_gib_max"] = z["rss_gib"]["max"]
    row["verify_added_ratio"] = row["lazer_added"]["verify_ms"] / row["whiteout_added"]["verify_ms"]
    # Same ratio within each round, from that round's four processes.
    per_round = []
    for r in rounds:
        g = lambda sy, mo: procs[(sy, mo, s)][r]["verify_ms"]
        per_round.append((g("lazer", "zk") - g("lazer", "clear")) / (g("whiteout", "zk") - g("whiteout", "clear")))
    row["verify_added_ratio_per_round"] = per_round
    rows.append(row)

print(f"{len(rounds)} processes per size and mode; cells are medians of per-process medians [min, max]\n")
print("| Outputs | system | prove clear (s) | prove ZK (s) | verify clear (ms) | verify ZK (ms) | +prove (s) | +verify (ms) | +proof (KiB) | ZK RSS (GiB) |")
print("|---|---|---|---|---|---|---:|---:|---:|---:|")
for row in rows:
    for system in ("lazer", "whiteout"):
        c, z, a = row[f"{system}_clear"], row[f"{system}_zk"], row[f"{system}_added"]
        f = lambda x, p: f"{x['median']:.{p}f} [{x['min']:.{p}f}, {x['max']:.{p}f}]"
        print(f"| 2^{row['log2_outputs']} | {system} | {f(c['prove_s'], 2)} | {f(z['prove_s'], 2)} | "
              f"{f(c['verify_ms'], 1)} | {f(z['verify_ms'], 1)} | {a['prove_s']:+.2f} | {a['verify_ms']:+.1f} | "
              f"{a['kib']:+.1f} | {row[f'{system}_zk_rss_gib_max']:.2f} |")
print()
print("| Outputs | added verify ratio (LaZer / Whiteout) | per-round ratios |")
print("|---|---:|---|")
for row in rows:
    pr = ", ".join(f"{x:.1f}" for x in row["verify_added_ratio_per_round"])
    print(f"| 2^{row['log2_outputs']} | {row['verify_added_ratio']:.1f} | {pr} |")
print()
for row in rows:
    lc = row["lazer_clear"]["prove_s"]
    spread = lc["max"] - lc["min"]
    if row["lazer_added"]["prove_s"] < spread:
        print(f"note: at 2^{row['log2_outputs']} LaZer's added proving time {row['lazer_added']['prove_s']:.2f} s "
              f"is below the {spread:.2f} s spread of its clear processes")


def thou(v, p):
    return f"{v:,.{p}f}".replace(",", "{,}")


print("\n### LaTeX rows (ZK value, then ZK minus clear)")
for row in rows:
    def tex(system, key, fv, fd):
        z = row[f"{system}_zk"][key]["median"]
        return f"${fv(z)}$ (${fd(row[f'{system}_added'][key])}$)"
    vf = lambda v: thou(v, 0) if v >= 100 else f"{v:.1f}"
    vd = lambda d: ("+" + thou(d, 0)) if abs(d) >= 100 else f"{d:+.1f}"
    two = lambda v: f"{v:.2f}"
    twod = lambda d: f"{d:+.2f}"
    one = lambda v: f"{v:.1f}"
    oned = lambda d: f"{d:+.1f}"
    cols = [f"$2^{{{row['log2_outputs']}}}$",
            tex("lazer", "prove_s", two, twod), tex("whiteout", "prove_s", two, twod),
            tex("lazer", "verify_ms", vf, vd), tex("whiteout", "verify_ms", vf, vd),
            tex("lazer", "kib", one, oned), tex("whiteout", "kib", one, oned),
            f"${row['lazer_zk_rss_gib_max']:.2f}$", f"${row['whiteout_zk_rss_gib_max']:.2f}$"]
    print(" & ".join(cols) + r" \\")

if json_path:
    Path(json_path).write_text(json.dumps({"rounds": rounds, "rows": rows}, indent=1))
