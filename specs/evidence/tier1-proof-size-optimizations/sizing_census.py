#!/usr/bin/env python3
"""Census of the A matrices and terminals of the checked-in schedules.

Reads artifacts/schedules/*.aks, artifacts/schedule-catalog.tsv, and the two
generated SIS tables of whichever commit is checked out. It prints one TSV
row per A matrix (one per group of every nonterminal fold, and one per
terminal) and a summary on stderr. It needs only the Python standard
library.

    python3 specs/evidence/tier1-proof-size-optimizations/sizing_census.py > out.tsv

Columns that do not apply to a row are printed as `-`.

For a matrix on the infinity-norm route:
  exact_bound      4 * omega * (b^delta - 1) * chunks, the collision bound of
                   `rounded_up_role_a_inf_norm` before rounding
  key              the table key of the artifact
  rank_floor_key   the smallest rank at the largest table key that does not
                   exceed exact_bound. Where key > exact_bound, a table row
                   at exact_bound cannot give a rank below this one.
  rank_prev_digit  the smallest rank at the key for delta - 1 digits. A
                   response bound between the reach of delta - 1 and delta
                   digits cannot give a rank below this one.
  rank_l2_pricing  the smallest rank when the same matrix is priced on the
                   Euclidean table from ||y||_2^2 <= N * Z^2, with
                   Z = (b^delta - 1) * chunks / 2 and N = width * d
                   coefficients, at the constant 64, and with Gamma the
                   certified operator bound for d in {64, 128} and the
                   challenge L1 norm for d in {256, 512}. `-` where the
                   Euclidean table has no row.
  rank_l2_pricing_4_9  the same at 4/9 of that bound

For a matrix on the Euclidean route:
  exact_bound      64 * Gamma^2 * S, with S the response cap of the artifact
  key              the table key of the artifact (next power of two)
  rank_at_half_key the smallest rank at half the key: a lower bound on what
                   a finer table could give
  rank_at_4_9      the smallest rank at the key of ceil(exact_bound * 4 / 9)
  rank_floor_4_9   the smallest rank at the largest power of two that does
                   not exceed exact_bound * 4 / 9: a lower bound on the rank
                   at 4/9 of the bound with any finer table
  max_key          the largest key at which the artifact's rank still
                   supports the artifact's width plus `rank` extra columns

For a terminal:
  z_bytes, t_bytes, e_bytes   the scheduled payload sizes
  drop_bits        the largest d_t allowed by the model of Part 1 of the
                   spec with today's table and extraction constant
  drop_saving      bytes saved at that d_t by the same model
  drop_bits_4_9, drop_saving_4_9   the same with the constant 64 replaced
                   by 256 / 9
  rice_bits        modeled bits per coordinate of the response at the
                   scheduled Rice parameter, for a centered Gaussian whose
                   variance is the honest mean of ||z||^2 per coordinate
  rice_best, rice_best_bits   the parameter that minimizes that model and
                   its bits per coordinate
  rice_entropy     the entropy of the same Gaussian, in bits
"""
import csv
import glob
import functools
import json
import math
import os
import re
import sys

NA = "-"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
FIELD_BYTES = {"Q32Offset99": 4, "Q64Offset59": 8, "Q128Offset6A23801F": 16}
TABLE_FILE = {"Q32Offset99": "q32", "Q64Offset59": "q64", "Q128Offset6A23801F": "q128"}
# certified operator-norm thresholds of the two selective-L2 challenge families
OPERATOR_BOUND = {(31, 11): 18, (31, 0): 13}
# certified operator-norm threshold by ring dimension, for the pricing test
OPERATOR_BOUND_BY_DIMENSION = {64: 18, 128: 13}
OFFSET_BITS = {"Q32Offset99": 7, "Q64Offset59": 6, "Q128Offset6A23801F": 31}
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
        exact = 4 * omega * ((1 << (log_basis * digits)) - 1) * chunks
        prev = None
        if digits >= 2:
            prev_key = 4 * omega * ((1 << (log_basis * (digits - 1))) - 1) * chunks
            prev = min_rank(LINF, profile, d, prev_key, width)
        gamma = OPERATOR_BOUND_BY_DIMENSION.get(d, omega)
        diameter = ((1 << (log_basis * digits)) - 1) * chunks
        bound = 16 * gamma * gamma * width * d * diameter * diameter
        priced = {}
        for name, value in (("rank_l2_pricing", bound), ("rank_l2_pricing_4_9", -(-bound * 4 // 9))):
            priced[name] = show(min_rank(L2, profile, d, next_power_of_two(value), width))
        below = max((k for (dd, k) in LINF[profile] if dd == d and k <= exact), default=None)
        floor_rank = None if below is None else min_rank(LINF, profile, d, below, width)
        rec.update(
            rank_floor_key=show(floor_rank),
            route="Linf", profile=profile, d=d, exact_bound=exact, key=key["coeff_linf_bound"],
            rank_check=show(min_rank(LINF, profile, d, key["coeff_linf_bound"], width)),
            rank_prev_digit=show(prev), rank_at_4_9=NA, rank_floor_4_9=NA, max_key=NA,
            rank_at_half_key=NA, **priced,
        )
    else:
        key = route["L2"]["table_key"]
        profile, d = key["modulus_profile"], key["ring_dimension"]
        gamma = OPERATOR_BOUND[(pm1, pm2)]
        cap = route["L2"]["response_l2_sq_cap"]
        exact = 64 * gamma * gamma * cap
        assert next_power_of_two(exact) == key["collision_l2_sq"], base
        reduced = next_power_of_two(-(-exact * 4 // 9))
        max_key = max(
            (k for (dd, k), widths in L2[profile].items() if dd == d and widths[rank - 1] >= width + rank),
            default=None,
        )
        rec.update(
            route="L2", profile=profile, d=d, exact_bound=exact, key=key["collision_l2_sq"],
            rank_check=show(min_rank(L2, profile, d, key["collision_l2_sq"], width)),
            rank_prev_digit=NA, rank_at_4_9=show(min_rank(L2, profile, d, reduced, width)),
            rank_at_half_key=show(min_rank(L2, profile, d, key["collision_l2_sq"] // 2, width)),
            rank_floor_4_9=show(min_rank(
                L2, profile, d,
                next_power_of_two(reduced) if next_power_of_two(reduced) == reduced
                else next_power_of_two(reduced) // 2,
                width,
            )),
            rank_l2_pricing=NA, rank_l2_pricing_4_9=NA, rank_floor_key=NA,
            max_key=show(max_key), response_l2_sq_cap=cap, gamma=gamma,
        )
    return rec


def drop_model(rec, blocks, pm1, pm2, numerator=64, denominator=1):
    """Largest d_t under the model of Part 1 of the spec, and the bytes saved.

    Budget: (numerator / denominator) * Gamma^2 * (S + R) <= max_key, with R
    the cap on the squared norm of the residual. R is the mean of the honest
    residual, blocks * weight * coefficients * (Delta^2 + 2) / 12, times
    1 + 4 * sqrt(2 / coefficients): four standard deviations of a chi-square
    variable with one degree of freedom per coefficient.

    The carry of the recovered block is priced at 5 bits per coefficient
    when the modulus offset is below Delta and at 9 bits when the wrap
    polynomial is sent too. `truncation_model.py` measures 4.0 to 4.8 and 8.3
    to 8.4 bits.
    """
    if rec["route"] != "L2" or rec["max_key"] == NA:
        return NA, NA
    budget = rec["max_key"] * denominator // (numerator * rec["gamma"] ** 2) - rec["response_l2_sq_cap"]
    weight = pm1 + 4 * pm2
    coefficients = rec["rank"] * rec["d"]
    field_bits = 8 * FIELD_BYTES[rec["profile"]]
    sent = (blocks - 1) * coefficients
    best, best_saving = 0, 0
    for bits in range(1, field_bits - 1):
        mean = blocks * weight * coefficients * ((1 << (2 * bits)) + 2) / 12
        if mean * (1 + 4 * math.sqrt(2 / coefficients)) > budget:
            break
        carry_bits = 5 if bits >= OFFSET_BITS[rec["profile"]] else 9
        saving = (sent * bits - carry_bits * coefficients) // 8
        if saving > best_saving:
            best, best_saving = bits, saving
    return best, best_saving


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
    "challenge", "b", "digits", "chunks", "exact_bound", "key", "rank_floor_key", "rank_prev_digit",
    "rank_l2_pricing",
    "rank_l2_pricing_4_9", "rank_at_half_key", "rank_at_4_9", "rank_floor_4_9", "max_key", "z_coords", "z_rice_low_bits",
    "z_linf_cap", "z_bytes", "t_bytes", "e_bytes", "blocks", "drop_bits", "drop_saving", "drop_bits_4_9",
    "drop_saving_4_9", "rice_bits", "rice_best", "rice_best_bits", "rice_entropy",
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
                for entry in params["groups"]["entries"]:
                    opening = entry["opening"]
                    out.append(matrix_row(
                        dict(base, level=level), entry["profile"]["inner"]["matrix"],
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
            pm1, pm2 = challenge["count_pm1"], challenge["count_pm2"]
            bits, saving = drop_model(rec, blocks, pm1, pm2)
            bits_4_9, saving_4_9 = drop_model(rec, blocks, pm1, pm2, 256, 9)
            rec.update(
                z_coords=group["z_coords"], z_rice_low_bits=group["z_rice_low_bits"],
                z_linf_cap=show(group["z_linf_cap"]), z_bytes=group["z_payload_bytes"],
                t_bytes=group["t_field_elems"] * field, e_bytes=group["e_field_elems"] * field,
                blocks=blocks, drop_bits=bits, drop_saving=saving, drop_bits_4_9=bits_4_9,
                drop_saving_4_9=saving_4_9,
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

    def lower(rows, column):
        return sum(r[column] != NA and r[column] < r["rank"] for r in rows)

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
        note(f"  nonterminal Linf matrices: {len(linf)}; key equals exact bound: {len(linf) - len(rounded)}")
        if rounded:
            ratio = max(r["key"] / r["exact_bound"] for r in rounded)
            note(f"    key above exact bound: {len(rounded)} (multi-chunk: {sum(r['chunks'] > 1 for r in rounded)}), "
                 f"by at most a factor {ratio:.1f}; lower rank at the table key below the exact bound: "
                 f"{lower(rounded, 'rank_floor_key')}")
        with_prev = [r for r in linf if r["rank_prev_digit"] != NA]
        note(f"    with a table row for one digit fewer: {len(with_prev)}; lower rank there: "
             f"{lower(with_prev, 'rank_prev_digit')}")
        priced = [r for r in linf if r["rank_l2_pricing"] != NA]
        note(f"    with a Euclidean table row: {len(priced)}; lower rank under Euclidean pricing: "
             f"{lower(priced, 'rank_l2_pricing')}; at 4/9 of the bound: {lower(priced, 'rank_l2_pricing_4_9')}")
        note(f"  nonterminal L2 matrices: {len(l2)}; lower rank at half the key: {lower(l2, 'rank_at_half_key')}; "
             f"at 4/9 of the bound: {lower(l2, 'rank_at_4_9')}; at 4/9 with any finer table, at most: "
             f"{lower(l2, 'rank_floor_4_9')}")
        note(f"  terminals: {len(terminals)}, of which L2: {len(t_l2)}; lower rank at half the key: "
             f"{lower(t_l2, 'rank_at_half_key')}; at 4/9 of the bound: {lower(t_l2, 'rank_at_4_9')}; "
             f"at 4/9 with any finer table, at most: {lower(t_l2, 'rank_floor_4_9')}")
        if t_l2:
            for suffix in ("", "_4_9"):
                share = sorted(100 * r["drop_saving" + suffix] / r["proof_bytes"] for r in t_l2)
                note(f"    drop_bits{suffix} values: {sorted({r['drop_bits' + suffix] for r in t_l2})}; "
                     f"saving bytes min/median/max: {spread(r['drop_saving' + suffix] for r in t_l2)}; "
                     f"share of proof bytes min/max: {share[0]:.1f}%/{share[-1]:.1f}%")
            off = [r for r in t_l2 if r["rice_best"] != r["z_rice_low_bits"]]
            gain = [round((float(r["rice_bits"]) - float(r["rice_best_bits"])) * r["z_coords"] / 8) for r in off]
            gap = [round((float(r["rice_bits"]) - float(r["rice_entropy"])) * r["z_coords"] / 8) for r in t_l2]
            note(f"    Rice model: scheduled parameter is not the model optimum on {len(off)} of {len(t_l2)}"
                 + (f"; bytes saved at the optimum min/median/max: {spread(gain)}" if off else ""))
            note(f"    Rice model: bytes above the entropy at the scheduled parameter min/median/max: {spread(gap)}")
        for name in ("z_bytes", "t_bytes", "e_bytes", "proof_bytes"):
            note(f"    {name} min/median/max: {spread(r[name] for r in terminals)}")


if __name__ == "__main__":
    main()
