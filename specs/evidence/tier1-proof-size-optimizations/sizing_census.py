#!/usr/bin/env python3
"""Census of the A matrices and terminals of the checked-in schedules.

Reads artifacts/schedules/*.aks, artifacts/schedule-catalog.tsv, and the two
generated SIS tables of whichever commit is checked out. It prints one TSV
row per A matrix (one per group of every nonterminal fold, and one per
terminal) and a summary on stderr. It needs only the Python standard
library.

    python3 specs/evidence/tier1-proof-size-optimizations/sizing_census.py > out.tsv

Columns that do not apply to a row are printed as `-`.

Every row:
  family, logical_key, proof_bytes   the catalog row
  level            fold level, or T for the terminal
  route            Linf or L2, the security route of the artifact
  profile, d       modulus profile and ring dimension of the table key
  rank, width      output rank and input width of the A matrix
  rank_check       the smallest rank of the table row at the artifact's key;
                   the script asserts that it equals `rank`
  challenge        count of +-1 and count of +-2 coefficients
  b, digits, chunks  opening basis, fold-response digits, witness chunks
  exact_bound      Linf: 4 * omega * (b^digits - 1) * chunks, the collision
                   bound of `rounded_up_role_a_inf_norm` before rounding.
                   L2: 64 * Gamma^2 * S.
  key              the table key of the artifact
  response_l2_sq_cap  L2 only: S, the verifier's bound on ||z||_2^2
  blocks           live blocks of the fold group or of the terminal
  fold_challenges  F of the fold that folds the matrix's blocks: the sum over
                   the fold's groups of num_polynomials * live_blocks, as
                   `fold_challenge_runs` counts it; the blocks on a terminal

A terminal also has:
  z_coords, z_rice_low_bits, z_linf_cap, z_bytes, t_bytes, e_bytes
                   the scheduled response shape and payload sizes
  rice_bits        modeled bits per coordinate of the response at the
                   scheduled Rice parameter, for a centered Gaussian whose
                   variance is the honest mean of ||z||^2 per coordinate
  rice_best, rice_best_bits   the parameter that minimizes that model and
                   its bits per coordinate
  rice_entropy     the entropy of the same Gaussian, in bits

`exact_pricing.py` prices these matrices at bounds that are not table keys.
"""
import csv
import functools
import glob
import json
import math
import os
import re
import sys

NA = "-"
# the tree whose artifacts and SIS tables are read: this checkout, or the
# pinned base that check_outputs.py --root names
ROOT = os.environ.get("AKITA_EVIDENCE_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
FIELD_BYTES = {"Q32Offset99": 4, "Q64Offset59": 8, "Q128Offset6A23801F": 16}
TABLE_FILE = {"Q32Offset99": "q32", "Q64Offset59": "q64", "Q128Offset6A23801F": "q128"}
# certified operator-norm thresholds of the two selective-L2 challenge families
OPERATOR_BOUND = {(31, 11): 18, (31, 0): 13}
ROW = re.compile(r"\((\d+), ([\d_]+)\) => Some\(&\[([^\]]*)\]\)")


def load_table(folder):
    tables = {}
    for profile, name in TABLE_FILE.items():
        path = os.path.join(ROOT, "crates", "akita-params", "src", "sis", folder, name + ".rs")
        rows = {}
        with open(path) as handle:
            for match in ROW.finditer(handle.read()):
                widths = [int(x.replace("_", "")) for x in match.group(3).split(",") if x.strip()]
                rows[(int(match.group(1)), int(match.group(2).replace("_", "")))] = widths
        tables[profile] = rows
    return tables


LINF = load_table("generated_sis_table")
L2 = load_table("generated_l2_sis_table")


def min_rank(table, profile, d, key, width):
    widths = table[profile].get((d, key))
    if widths is None:
        return None
    for rank, supported in enumerate(widths, 1):
        if supported >= width:
            return rank
    return None


def next_power_of_two(value):
    power = 2
    while power < value:
        power *= 2
    return power


def show(value):
    return NA if value is None else value


def matrix_row(base, matrix, challenge, log_basis, digits, chunks):
    route = matrix["security_route"]
    rank, width = matrix["output_rank"], matrix["input_width"]
    pm1, pm2 = challenge["count_pm1"], challenge["count_pm2"]
    omega = pm1 + 2 * pm2
    rec = dict(base)
    rec.update(rank=rank, width=width, challenge=f"{pm1}+{pm2}", b=1 << log_basis, digits=digits, chunks=chunks)
    if "Linf" in route:
        key = route["Linf"]
        profile, d = key["modulus_profile"], key["ring_dimension"]
        rec.update(
            route="Linf", profile=profile, d=d, key=key["coeff_linf_bound"],
            exact_bound=4 * omega * ((1 << (log_basis * digits)) - 1) * chunks,
            rank_check=show(min_rank(LINF, profile, d, key["coeff_linf_bound"], width)),
        )
    else:
        key = route["L2"]["table_key"]
        profile, d = key["modulus_profile"], key["ring_dimension"]
        gamma = OPERATOR_BOUND[(pm1, pm2)]
        cap = route["L2"]["response_l2_sq_cap"]
        exact = 64 * gamma * gamma * cap
        assert next_power_of_two(exact) == key["collision_l2_sq"], base
        rec.update(
            route="L2", profile=profile, d=d, exact_bound=exact, key=key["collision_l2_sq"],
            rank_check=show(min_rank(L2, profile, d, key["collision_l2_sq"], width)),
            response_l2_sq_cap=cap,
        )
    return rec


@functools.lru_cache(maxsize=None)
def rice_model(variance_times_1000, scheduled):
    """Expected Rice bits per coordinate of a centered Gaussian, zigzag mapped."""
    variance = variance_times_1000 / 1000
    limit = int(12 * math.sqrt(variance)) + 2
    weights = [math.exp(-j * j / (2 * variance)) for j in range(-limit, limit + 1)]
    total = sum(weights)
    entropy = -sum(p / total * math.log2(p / total) for p in weights)
    cost = {}
    for k in range(max(0, scheduled - 3), scheduled + 4):
        bits = 0.0
        for j, p in zip(range(-limit, limit + 1), weights):
            mapped = 2 * j if j >= 0 else -2 * j - 1
            bits += p * ((mapped >> k) + 1 + k)
        cost[k] = bits / total
    best = min(cost, key=cost.get)
    return cost[scheduled], best, cost[best], entropy


def catalog_rows():
    by_family = {}
    with open(os.path.join(ROOT, "artifacts", "schedule-catalog.tsv"), newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            by_family.setdefault(row["family"], []).append(row)
    for rows in by_family.values():
        rows.sort(key=lambda row: bytes.fromhex(row["row_digest"]))
    return by_family


COLUMNS = [
    "family", "logical_key", "proof_bytes", "level", "route", "profile", "d", "rank", "rank_check", "width",
    "challenge", "b", "digits", "chunks", "exact_bound", "key", "response_l2_sq_cap", "blocks",
    "fold_challenges", "z_coords",
    "z_rice_low_bits", "z_linf_cap", "z_bytes", "t_bytes", "e_bytes", "rice_bits", "rice_best",
    "rice_best_bits", "rice_entropy",
]


def census():
    catalog = catalog_rows()
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "artifacts", "schedules", "*.aks"))):
        with open(path) as handle:
            artifact = json.load(handle)
        family = artifact["family_name"]
        keys = catalog[family]
        assert len(keys) == len(artifact["rows"]), family
        for row, key in zip(artifact["rows"], keys):
            schedule = row["schedule"]
            base = {"family": family, "logical_key": key["logical_key"], "proof_bytes": int(key["proof_bytes"])}
            levels = [schedule["root"]] + list(schedule.get("recursive_folds", []))
            assert int(key["fold_levels"]) == len(levels) + 1, (family, key["logical_key"])
            for level, fold in enumerate(levels):
                params = fold["params"]
                chunks = params["witness_chunk"]["num_chunks"]
                challenges = sum(
                    entry["profile"]["group"]["num_polynomials"] * entry["profile"]["blocks"]["live_blocks"]
                    for entry in params["groups"]["entries"]
                )
                for entry in params["groups"]["entries"]:
                    opening = entry["opening"]
                    out.append(matrix_row(
                        dict(base, level=level, blocks=entry["profile"]["blocks"]["live_blocks"],
                             fold_challenges=challenges),
                        entry["profile"]["inner"]["matrix"],
                        opening["fold_challenge_config"], opening["log_basis_open"],
                        opening["num_digits_fold"], chunks,
                    ))
            terminal = schedule["terminal"]
            group = terminal["response_shape"]["layout"]["groups"]
            assert len(group) == 1
            group = group[0]
            challenge = terminal["fold_challenge_config"]
            rec = matrix_row(
                dict(base, level="T"), terminal["inner"]["matrix"], challenge,
                terminal["fold"]["log_basis"], terminal["fold"]["num_digits"], 1,
            )
            field = FIELD_BYTES[rec["profile"]]
            blocks = terminal["blocks"]["live_blocks"]
            assert group["t_field_elems"] == (blocks - 1) * rec["rank"] * rec["d"]
            rec.update(
                z_coords=group["z_coords"], z_rice_low_bits=group["z_rice_low_bits"],
                z_linf_cap=show(group["z_linf_cap"]), z_bytes=group["z_payload_bytes"],
                t_bytes=group["t_field_elems"] * field, e_bytes=group["e_field_elems"] * field,
                blocks=blocks, fold_challenges=blocks,
            )
            if rec["route"] == "L2":
                # the cap is 40/39 * 1.03 times the honest mean of ||z||^2
                variance = rec["response_l2_sq_cap"] * 39 / (40 * 1.03) / group["z_coords"]
                at_scheduled, best, at_best, entropy = rice_model(round(variance * 1000), group["z_rice_low_bits"])
                rec.update(
                    rice_bits=f"{at_scheduled:.3f}", rice_best=best, rice_best_bits=f"{at_best:.3f}",
                    rice_entropy=f"{entropy:.3f}",
                )
            out.append(rec)
    return out


def main():
    out = census()
    print("\t".join(COLUMNS))
    for rec in out:
        print("\t".join(str(rec.get(c, NA)) for c in COLUMNS))

    def note(text):
        print("# " + text, file=sys.stderr)

    def spread(values):
        values = sorted(values)
        return f"{values[0]}/{values[len(values) // 2]}/{values[-1]}"

    assert all(r["rank_check"] == r["rank"] for r in out), "a rank does not match its table row"
    note(f"A matrices: {len(out)}; every artifact rank equals the smallest rank of its table row")
    for profile in FIELD_BYTES:
        rows = [r for r in out if r["profile"] == profile]
        linf = [r for r in rows if r["route"] == "Linf" and r["level"] != "T"]
        l2 = [r for r in rows if r["route"] == "L2" and r["level"] != "T"]
        terminals = [r for r in rows if r["level"] == "T"]
        t_l2 = [r for r in terminals if r["route"] == "L2"]
        note(profile)
        rounded = [r for r in linf if r["key"] != r["exact_bound"]]
        note(f"  nonterminal Linf matrices: {len(linf)}; key above the exact bound: {len(rounded)} "
             f"(multi-chunk: {sum(r['chunks'] > 1 for r in rounded)})")
        note(f"  nonterminal L2 matrices: {len(l2)}")
        folds = [r for r in rows if r["level"] != "T"]
        note(f"  nonterminal matrices with at most 8 blocks: {sum(r['blocks'] <= 8 for r in folds)}; "
             f"with F at most 8: {sum(r['fold_challenges'] <= 8 for r in folds)}")
        note(f"  terminals: {len(terminals)}, of which L2: {len(t_l2)}")
        if t_l2:
            off = [r for r in t_l2 if r["rice_best"] != r["z_rice_low_bits"]]
            gain = [round((float(r["rice_bits"]) - float(r["rice_best_bits"])) * r["z_coords"] / 8) for r in off]
            gap = [round((float(r["rice_bits"]) - float(r["rice_entropy"])) * r["z_coords"] / 8) for r in t_l2]
            best_gap = [round((float(r["rice_best_bits"]) - float(r["rice_entropy"])) * r["z_coords"] / 8) for r in t_l2]
            note(f"    Rice model: scheduled parameter is not the model optimum on {len(off)} of {len(t_l2)}"
                 + (f"; bytes saved at the optimum min/median/max: {spread(gain)}" if off else ""))
            note(f"    Rice model: bytes above the entropy at the scheduled parameter min/median/max: {spread(gap)}")
            note(f"    Rice model: bytes above the entropy at the model optimum min/median/max: {spread(best_gap)}")
        for name in ("z_bytes", "t_bytes", "e_bytes", "proof_bytes"):
            note(f"    {name} min/median/max: {spread(r[name] for r in terminals)}")
        shares = sorted(100 * (r["z_bytes"] + r["t_bytes"] + r["e_bytes"]) / r["proof_bytes"] for r in terminals)
        note(f"    terminal payload share of proof_bytes min/median/max: "
             f"{shares[0]:.0f}%/{shares[len(shares) // 2]:.0f}%/{shares[-1]:.0f}%")


if __name__ == "__main__":
    main()
