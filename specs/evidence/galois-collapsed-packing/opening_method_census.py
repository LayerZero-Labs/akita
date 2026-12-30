#!/usr/bin/env python3
"""Check the opening methods of every catalog row, and count what the full
scope of the spec changes in fixed proof bytes at unchanged geometry.

Reads the `policy` column of `artifacts/schedule-catalog.tsv`. It parses every
level, every group record (`witness=`, `preN=`, `prefix=`) and the terminal
record on its own, and rejects a record with a missing, repeated, or unknown
field. It has three modes, one per catalog format of
`specs/galois-collapsed-packing.md` (section "Catalog report"):

historical (default)
    The catalog of the base commit. Packing records print `h=` and the
    uncollapsed width `k s`. Reduced evaluation needs `EvaluationTrace`, a
    packing fold uses the Linf route, the terminal uses `EvaluationTrace`.
    The summary reports, per profile:

    - the folds that use each opening method and relation mode today;
    - the fixed message bytes of the extension opening reduction at
      nonterminal folds and at the terminal (`eor=` fields), which the spec
      removes. The `eor=` field does not include the reduction's own grinding
      nonces (`--grinding-entries` counts them);
    - the largest collapse charge the spec adds: one message per fold and one
      at the terminal when the extension degree `k` is above one, each
      `2(k - 1)` elements of 16 bytes plus a nonce of at most two bytes;
    - the difference: removed fixed reduction message bytes less maximum
      collapse charges.

    "Unchanged geometry" means every level keeps its ring dimensions, ranks,
    digit counts and block counts. The planner re-selects all of these after
    the change, so the numbers are an estimate of what is at stake and not a
    proof size.

transition, with `--step 2`, `3`, `4`, or `5`
    The catalog after that step of the spec. Packing records print `rho=`
    and the collapsed width `s`. Step 2 keeps the admission `k s | d_A`;
    step 3 needs only `s | d_A`; step 4 also permits a packing fold with
    reduced evaluation (`quotient=0`) and on the L2 route; step 5 also
    permits a packing terminal, and the terminal record carries `s=`. In
    every step the source encoding of a level must be the one its own
    opening method reads, and `eor=` must be the reduction's price for an
    `EvaluationTrace` consumer with `k > 1` and zero otherwise.
    `--packing-only` also fails on any `EvaluationTrace` record, which is
    the precondition of step 6.

final
    The catalog after step 6. Every witness, precommitted group, setup
    prefix, and terminal uses packing. The records have no `src=` and no
    `eor=` field, so a record that still carries one is rejected.

Run from the repository root:

    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --rows
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --grinding-entries
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 4
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode final
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --self-test
"""

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

EXTENSION_DEGREE = {"fp32": 4, "fp64": 2, "fp128": 1}
EXTENSION_ELEMENT_BYTES = 16
COLLAPSE_NONCE_BYTES_MAX = 2
# Ring dimensions with a production fold-challenge family, and the two with a
# certified operator-norm family (`crates/akita-challenges/src/config.rs`).
PRODUCTION_DIMENSIONS = (64, 128, 256, 512, 1024, 2048)
L2_DIMENSIONS = (64, 128)
LEVEL = re.compile(r"(L\d+|T)\[([^\]]*)\]")
GROUP_LABEL = re.compile(r"witness|prefix|pre\d+")


class PolicyError(ValueError):
    """A catalog policy that the selected mode does not permit."""


class Rules:
    """What one catalog format permits."""

    def __init__(self, name, step):
        self.name = name
        self.step = step
        historical = name == "historical"
        final = name == "final"
        # field names
        self.ratio_key = "h" if historical else "rho"
        self.has_source_and_eor = not final
        self.terminal_has_s = final or step == 5
        # semantics
        self.collapsed = not historical
        self.admission_needs_ks = historical or step == 2
        self.reduced_packing = final or step in (4, 5)
        self.l2_packing = final or step in (4, 5)
        self.trace_allowed = not final
        self.terminal_methods = ("PACK",) if final else ("ET", "PACK") if step == 5 else ("ET",)

    def fold_keys(self):
        keys = ["chunks", "rel", "qrm", "cqrm", "eor", "in", "out"]
        return keys if self.has_source_and_eor else [k for k in keys if k != "eor"]

    def group_keys(self):
        keys = ["s", self.ratio_key, "partial", "quotient", "src", "dA", "sec"]
        return keys if self.has_source_and_eor else [k for k in keys if k != "src"]

    def terminal_keys(self):
        keys = ["method"]
        if self.terminal_has_s:
            keys.append("s")
        if self.has_source_and_eor:
            keys += ["src", "eor"]
        return keys + ["input", "dA", "sec"]


def rules_for(mode, step=None):
    if mode == "transition":
        if step not in (2, 3, 4, 5):
            raise PolicyError("transition mode needs --step 2, 3, 4, or 5")
        return Rules(mode, step)
    if mode not in ("historical", "final"):
        raise PolicyError(f"unknown mode {mode}")
    if step is not None:
        raise PolicyError(f"--step applies to transition mode only, not {mode}")
    return Rules(mode, None)


def collapse_bytes(k):
    """Largest size of one collapse message with its grinding nonce."""
    if k == 1:
        return 0
    return 2 * (k - 1) * EXTENSION_ELEMENT_BYTES + COLLAPSE_NONCE_BYTES_MAX


def opening_vars(witness_len):
    """`padded_boolean_opening_vars`: log2 of the next power of two."""
    return (witness_len - 1).bit_length()


def reduction_rounds(k, witness_len):
    """Sum-check rounds of the extension opening reduction."""
    return opening_vars(witness_len) - (k.bit_length() - 1)


def reduction_bytes(k, witness_len):
    """`extension_opening_reduction_level_bytes` for one opening claim.

    `k` partial elements, one claim handle, and two elements per sum-check
    round. Every `EvaluationTrace` level of the checked-in catalog has one
    claim; every mode that reads `eor=` asserts this formula against it.
    """
    if k == 1:
        return 0
    return EXTENSION_ELEMENT_BYTES * (k + 1 + 2 * reduction_rounds(k, witness_len))


def reduction_grinding_entries(k, witness_len):
    """Plan entries of `append_eor` for one claim: the opening point and one
    per sum-check round. Each entry carries one nonce in the proof."""
    if k == 1:
        return 0
    return 1 + reduction_rounds(k, witness_len)


def parse_fields(text, keys, where):
    """Parse `key=value,...` and require exactly the keys in `keys`."""
    fields = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        if not sep or not key or value == "":
            raise PolicyError(f"{where}: malformed field {item!r}")
        if key in fields:
            raise PolicyError(f"{where}: repeated field {key}")
        if key not in keys:
            raise PolicyError(f"{where}: unknown field {key}")
        fields[key] = value
    missing = [key for key in keys if key not in fields]
    if missing:
        raise PolicyError(f"{where}: missing field {missing[0]}")
    return fields


def number(fields, key, where):
    value = fields[key]
    if not value.isdigit():
        raise PolicyError(f"{where}: {key}={value} is not a number")
    return int(value)


def parse_policy(policy, rules, where):
    """Return (cutover, levels, terminal) with every record parsed on its own.

    A level is (fold fields, [(label, method, fields)]).
    """
    head, sep, rest = policy.partition(";")
    if not sep or not head.startswith("cutover="):
        raise PolicyError(f"{where}: policy does not start with cutover=")
    cutover = head[len("cutover="):]
    parts = rest.split("/")
    levels = []
    terminal = None
    for index, part in enumerate(parts):
        match = LEVEL.fullmatch(part)
        if not match:
            raise PolicyError(f"{where}: malformed level {part!r}")
        name, body = match.groups()
        if index == len(parts) - 1:
            if name != "T":
                raise PolicyError(f"{where}: policy has no terminal entry")
            terminal = parse_fields(body, rules.terminal_keys(), f"{where} T")
            continue
        if name != f"L{index}":
            raise PolicyError(f"{where}: expected L{index}, found {name}")
        records = body.split(";")
        fold = parse_fields(records[0], rules.fold_keys(), f"{where} {name}")
        groups = []
        for record in records[1:]:
            first, sep, tail = record.partition(",")
            label, eq, method = first.partition("=")
            if not sep or not eq or not GROUP_LABEL.fullmatch(label):
                raise PolicyError(f"{where} {name}: malformed group record {record!r}")
            if any(label == other for other, _, _ in groups):
                raise PolicyError(f"{where} {name}: repeated group record {label}")
            fields = parse_fields(tail, rules.group_keys(), f"{where} {name} {label}")
            groups.append((label, method, fields))
        levels.append((fold, groups))
    if not levels:
        raise PolicyError(f"{where}: policy has no fold level")
    return cutover, levels, terminal


def check_group(rules, k, level, chunks, reduced, labels, label, method, fields, where):
    """Check one group record of a nonterminal level."""
    d_a = number(fields, "dA", where)
    route = fields["sec"]
    if route not in ("Linf", "L2"):
        raise PolicyError(f"{where}: unknown security route {route}")
    single_claim = labels == ["witness"]
    if method == "ET":
        if not rules.trace_allowed:
            raise PolicyError(f"{where}: EvaluationTrace record in {rules.name} mode")
        for key in ("s", rules.ratio_key, "partial", "quotient"):
            if fields[key] != "-":
                raise PolicyError(f"{where}: EvaluationTrace record has {key}={fields[key]}")
        route_dimension = d_a
    elif method == "PACK":
        if reduced and not rules.reduced_packing:
            raise PolicyError(f"{where}: reduced evaluation without ET")
        if route == "L2" and not rules.l2_packing:
            raise PolicyError(f"{where}: packing record on the L2 route")
        s = number(fields, "s", where)
        if s not in PRODUCTION_DIMENSIONS:
            raise PolicyError(f"{where}: s={s} has no production challenge family")
        if d_a % s:
            raise PolicyError(f"{where}: s={s} does not divide dA={d_a}")
        if rules.admission_needs_ks and d_a % (k * s):
            raise PolicyError(f"{where}: k s={k * s} does not divide dA={d_a}")
        ratio = d_a // s if rules.collapsed else d_a // (k * s)
        if number(fields, rules.ratio_key, where) != ratio:
            raise PolicyError(f"{where}: {rules.ratio_key}={fields[rules.ratio_key]}, expected {ratio}")
        width = s if rules.collapsed else k * s
        if number(fields, "partial", where) != width:
            raise PolicyError(f"{where}: partial={fields['partial']}, expected {width}")
        quotient = 0 if reduced else width
        if number(fields, "quotient", where) != quotient:
            raise PolicyError(f"{where}: quotient={fields['quotient']}, expected {quotient}")
        route_dimension = s
    else:
        raise PolicyError(f"{where}: unknown witness {method}")
    if route == "L2":
        if level < 3 or chunks != 1 or not single_claim:
            raise PolicyError(f"{where}: L2 route needs level 3 or later, one chunk, one claim")
        if route_dimension not in L2_DIMENSIONS:
            raise PolicyError(f"{where}: no certified L2 challenge family at dimension {route_dimension}")
    if rules.has_source_and_eor:
        tensor = label == "witness" and level >= 1 and method == "ET" and k > 1
        expected = f"tensor-k{k}" if tensor else "canonical"
        if fields["src"] != expected:
            raise PolicyError(f"{where}: src={fields['src']}, but its consumer reads {expected}")


def row_census(family, proof_bytes, policy, rules=None):
    rules = rules or rules_for("historical")
    profile = family.split("_")[0]
    if profile not in EXTENSION_DEGREE:
        raise PolicyError(f"{family}: unknown profile")
    k = EXTENSION_DEGREE[profile]
    cutover, levels, terminal = parse_policy(policy, rules, family)

    packing_folds = trace_folds = reduced_folds = 0
    reduced_packing_folds = l2_packing_folds = 0
    eor_nonterminal = 0
    grinding_entries = 0
    first_reduced = None
    previous_out = None
    for level, (fold, groups) in enumerate(levels):
        where = f"{family} L{level}"
        chunk_text, sep, activated = fold["chunks"].partition("@")
        if not sep or not chunk_text.isdigit() or not activated.isdigit():
            raise PolicyError(f"{where}: malformed chunks={fold['chunks']}")
        chunks = int(chunk_text)
        if fold["rel"] not in ("quotient", "reduced-evaluation"):
            raise PolicyError(f"{where}: unknown relation mode {fold['rel']}")
        reduced = fold["rel"] == "reduced-evaluation"
        witness_in = number(fold, "in", where)
        witness_out = number(fold, "out", where)
        if previous_out is not None and witness_in != previous_out:
            raise PolicyError(f"{where}: in={witness_in} differs from the previous out={previous_out}")
        previous_out = witness_out
        removed = number(fold, "qrm", where) + number(fold, "cqrm", where)
        if not reduced and removed:
            raise PolicyError(f"{where}: quotient-lift level reports removed quotient coefficients")

        labels = [label for label, _, _ in groups]
        if not labels or labels[0] != "witness":
            raise PolicyError(f"{where}: first group record is not witness=")
        extra = labels[1:]
        if level == 0:
            if extra != [f"pre{index}" for index in range(len(extra))]:
                raise PolicyError(f"{where}: precommitted records are not pre0, pre1, ...")
        elif extra not in ([], ["prefix"]):
            raise PolicyError(f"{where}: unexpected group records {extra}")
        method = groups[0][1]
        if any(other != method for _, other, _ in groups):
            raise PolicyError(f"{where}: group records mix opening methods")

        if reduced:
            if level < 2 or chunks != 1 or "prefix" in labels:
                raise PolicyError(
                    f"{where}: reduced evaluation needs level 2 or later, one chunk, no setup prefix"
                )
            first_reduced = level if first_reduced is None else first_reduced
        elif first_reduced is not None:
            raise PolicyError(f"{where}: quotient lift after the reduced-evaluation cutover")
        if (level < 2 or chunks > 1) and method != "PACK":
            raise PolicyError(f"{where}: this level requires packing")

        for label, group_method, fields in groups:
            check_group(
                rules, k, level, chunks, reduced, labels, label, group_method, fields,
                f"{where} {label}",
            )

        if method == "PACK":
            packing_folds += 1
            reduced_packing_folds += int(reduced)
            l2_packing_folds += int(groups[0][2]["sec"] == "L2")
        else:
            trace_folds += 1
        reduced_folds += int(reduced)
        if rules.has_source_and_eor:
            expected = reduction_bytes(k, witness_in) if method == "ET" else 0
            eor = number(fold, "eor", where)
            if eor != expected:
                raise PolicyError(f"{where}: eor={eor}, expected {expected} for witness={method}")
            eor_nonterminal += eor
            if method == "ET":
                grinding_entries += reduction_grinding_entries(k, witness_in)

    expected_cutover = "none" if first_reduced is None else f"L{first_reduced}"
    if cutover != expected_cutover:
        raise PolicyError(f"{family}: cutover={cutover}, but the levels give {expected_cutover}")

    where = f"{family} T"
    method = terminal["method"]
    if method not in ("ET", "PACK"):
        raise PolicyError(f"{where}: unknown terminal method {method}")
    if method not in rules.terminal_methods:
        raise PolicyError(f"{where}: terminal method {method}")
    d_a = number(terminal, "dA", where)
    route = terminal["sec"]
    if route not in ("Linf", "L2"):
        raise PolicyError(f"{where}: unknown security route {route}")
    terminal_input = number(terminal, "input", where)
    if terminal_input != previous_out:
        raise PolicyError(f"{where}: input={terminal_input} differs from the previous out={previous_out}")
    route_dimension = d_a
    terminal_s = None
    if rules.terminal_has_s:
        if method == "ET":
            if terminal["s"] != "-":
                raise PolicyError(f"{where}: EvaluationTrace terminal has s={terminal['s']}")
        else:
            terminal_s = number(terminal, "s", where)
            if terminal_s not in PRODUCTION_DIMENSIONS:
                raise PolicyError(f"{where}: s={terminal_s} has no production challenge family")
            if d_a % terminal_s:
                raise PolicyError(f"{where}: s={terminal_s} does not divide dA={d_a}")
            route_dimension = terminal_s
    if route == "L2" and route_dimension not in L2_DIMENSIONS:
        raise PolicyError(f"{where}: no certified L2 challenge family at dimension {route_dimension}")
    eor_terminal = 0
    if rules.has_source_and_eor:
        tensor = method == "ET" and k > 1
        expected = f"tensor-k{k}" if tensor else "canonical"
        if terminal["src"] != expected:
            raise PolicyError(f"{where}: src={terminal['src']}, but its consumer reads {expected}")
        expected = reduction_bytes(k, terminal_input) if method == "ET" else 0
        eor_terminal = number(terminal, "eor", where)
        if eor_terminal != expected:
            raise PolicyError(f"{where}: eor={eor_terminal}, expected {expected} for method={method}")
        if method == "ET":
            grinding_entries += reduction_grinding_entries(k, terminal_input)

    folds = packing_folds + trace_folds
    added = collapse_bytes(k) * (folds + 1)
    return {
        "profile": profile,
        "k": k,
        "proof_bytes": int(proof_bytes),
        "packing_folds": packing_folds,
        "trace_folds": trace_folds,
        "reduced_folds": reduced_folds,
        "reduced_packing_folds": reduced_packing_folds,
        "l2_packing_folds": l2_packing_folds,
        "packing_terminal": int(method == "PACK"),
        "terminal_s": terminal_s,
        "trace_records": trace_folds + int(method == "ET"),
        "eor_nonterminal": eor_nonterminal,
        "eor_terminal": eor_terminal,
        "collapse_added": added,
        "net_saved": eor_nonterminal + eor_terminal - added,
        "reduction_grinding_entries": grinding_entries,
        "collapse_grinding_entries": (folds + 1) * int(k > 1),
    }


def summarize(values):
    return f"{min(values)} to {max(values)} (mean {statistics.mean(values):.0f})"


# ---------------------------------------------------------------------------
# Self-test fixtures. `policy` builds one row: two packing folds with quotient
# lift, two later folds, and a terminal, in the format of the given rules.


def group_record(rules, k, label, method, d_a, s=None, route="Linf", reduced=False, level=0):
    if method == "ET":
        head = f"{label}=ET,s=-,{rules.ratio_key}=-,partial=-,quotient=-"
        tensor = label == "witness" and level >= 1 and k > 1
    else:
        width = s if rules.collapsed else k * s
        ratio = d_a // s if rules.collapsed else d_a // (k * s)
        quotient = 0 if reduced else width
        head = f"{label}=PACK,s={s},{rules.ratio_key}={ratio},partial={width},quotient={quotient}"
        tensor = False
    source = f",src={'tensor-k' + str(k) if tensor else 'canonical'}" if rules.has_source_and_eor else ""
    return f"{head}{source},dA={d_a},sec={route}"


def policy(rules, k, later, terminal, prefix=False):
    """`later` lists (method, s, route) for levels 2 and 3, both reduced.
    `terminal` is (method, s, route). Levels 0 and 1 are packing folds at
    `d_A = 1024` with `s = 64`; the later levels and the terminal have
    `d_A = 128`."""
    sizes = [1 << 20, 1 << 19, 1 << 18, 1 << 17, 1 << 16]
    levels = []
    for level in range(2 + len(later)):
        reduced = level >= 2
        method, s, route = ("PACK", 64, "Linf") if level < 2 else later[level - 2]
        d_a = 1024 if level < 2 else 128
        eor = reduction_bytes(k, sizes[level]) if method == "ET" else 0
        fold = f"chunks=1@0,rel={'reduced-evaluation' if reduced else 'quotient'}"
        fold += f",qrm={8 if reduced else 0},cqrm=0"
        if rules.has_source_and_eor:
            fold += f",eor={eor}"
        fold += f",in={sizes[level]},out={sizes[level + 1]}"
        records = [group_record(rules, k, "witness", method, d_a, s, route, reduced, level)]
        if level == 0:
            records.append(group_record(rules, k, "pre0", "PACK", 1024, 64))
        if level == 1 and prefix:
            records.append(group_record(rules, k, "prefix", "PACK", 1024, 64))
        levels.append(f"L{level}[{fold};{';'.join(records)}]")
    method, s, route = terminal
    final_size = sizes[2 + len(later)]
    fields = [f"method={method}"]
    if rules.terminal_has_s:
        fields.append(f"s={'-' if method == 'ET' else s}")
    if rules.has_source_and_eor:
        tensor = method == "ET" and k > 1
        fields.append(f"src={'tensor-k' + str(k) if tensor else 'canonical'}")
        fields.append(f"eor={reduction_bytes(k, final_size) if method == 'ET' else 0}")
    fields += [f"input={final_size}", "dA=128", f"sec={route}"]
    return "cutover=L2;" + "/".join(levels) + f"/T[{','.join(fields)}]"


def altered(text, old, new):
    """Replace the first occurrence, and fail if the fixture lacks it."""
    assert old in text, old
    return text.replace(old, new, 1)


def rejects(family, text, rules, fragment):
    try:
        row_census(family, "70000", text, rules)
    except PolicyError as error:
        assert fragment in str(error), (fragment, str(error))
        return
    raise AssertionError(f"accepted a policy that should fail with {fragment!r}")


def self_test():
    assert collapse_bytes(1) == 0
    assert collapse_bytes(2) == 34
    assert collapse_bytes(4) == 98
    # the reduction's price, against three catalog values of fp32_dense
    assert reduction_bytes(4, 780672) == 656
    assert reduction_bytes(4, 252416) == 592
    assert reduction_bytes(4, 81152) == 560
    assert reduction_bytes(1, 81152) == 0
    assert reduction_grinding_entries(4, 81152) == 16

    trace = [("ET", None, "Linf"), ("ET", None, "L2")]
    reduced_pack = [("PACK", 128, "Linf"), ("PACK", 64, "L2")]

    # historical: positive, with a setup prefix at level 1
    historical = rules_for("historical")
    text = policy(historical, 4, trace, ("ET", None, "L2"), prefix=True)
    row = row_census("fp32_dense", "70000", text)
    assert row["packing_folds"] == 2 and row["trace_folds"] == 2
    assert row["reduced_folds"] == 2 and row["reduced_packing_folds"] == 0
    assert row["eor_nonterminal"] == reduction_bytes(4, 1 << 18) + reduction_bytes(4, 1 << 17)
    assert row["eor_terminal"] == reduction_bytes(4, 1 << 16)
    assert row["collapse_added"] == 5 * 98
    assert row["net_saved"] == row["eor_nonterminal"] + row["eor_terminal"] - 490
    assert row["collapse_grinding_entries"] == 5
    base_field = policy(historical, 1, trace, ("ET", None, "L2"))
    assert row_census("fp128_dense", "70000", base_field)["net_saved"] == 0
    # historical: negative
    rejects("fp32_dense", altered(text, "h=4,", ""), historical, "missing field h")
    rejects("fp32_dense", altered(text, "dA=1024,", "dA=1024,dA=1024,"), historical, "repeated field dA")
    rejects("fp32_dense", altered(text, "sec=Linf]", "sec=Linf,rank=3]"), historical, "unknown field rank")
    rejects("fp32_dense", altered(text, ";pre0=", ";witness="), historical, "repeated group record")
    rejects("fp32_dense", altered(text, "cutover=L2", "cutover=L3"), historical, "cutover=L3")
    rejects("fp32_dense", altered(text, "method=ET", "method=PACK"), historical, "terminal method PACK")
    rejects(
        "fp32_dense", policy(historical, 4, reduced_pack, ("ET", None, "L2")), historical,
        "reduced evaluation without ET",
    )
    rejects(
        "fp32_dense", altered(text, "src=tensor-k4,dA=128,sec=Linf", "src=canonical,dA=128,sec=Linf"),
        historical, "its consumer reads tensor-k4",
    )
    rejects("fp32_dense", altered(text, "eor=0,in=1048576", "eor=16,in=1048576"), historical, "eor=16")
    rejects(
        "fp32_dense",
        altered(text, "rel=quotient,qrm=0,cqrm=0,eor=0,in=524288",
                "rel=reduced-evaluation,qrm=0,cqrm=0,eor=0,in=524288"),
        historical, "reduced evaluation needs level 2",
    )

    # transition, steps 2 and 3: collapsed widths, `rho`, methods as before
    for step in (2, 3):
        rules = rules_for("transition", step)
        text = policy(rules, 4, trace, ("ET", None, "L2"))
        row = row_census("fp32_dense", "70000", text, rules)
        assert row["packing_folds"] == 2 and row["trace_records"] == 3
        rejects("fp32_dense", altered(text, "partial=64", "partial=256"), rules, "partial=256")
        rejects("fp32_dense", altered(text, "rho=16", "h=4"), rules, "unknown field h")
        rejects("fp32_dense", policy(rules, 4, reduced_pack, ("ET", None, "L2")), rules,
                "reduced evaluation without ET")
        rejects("fp32_dense", altered(text, "method=ET", "method=PACK"), rules, "terminal method PACK")
        rejects("fp32_dense", altered(text, "T[method=ET,", "T[method=ET,s=-,"), rules, "unknown field s")
    # the wider admission: s = 128 at d_A = 128 with k = 4 needs step 3
    narrow = "witness=PACK,s=64,rho=16,partial=64,quotient=64,src=canonical,dA=1024,sec=Linf;pre0"
    wide = "witness=PACK,s=128,rho=1,partial=128,quotient=128,src=canonical,dA=128,sec=Linf;pre0"
    step2, step3 = rules_for("transition", 2), rules_for("transition", 3)
    text = altered(policy(step3, 4, trace, ("ET", None, "L2")), narrow, wide)
    assert row_census("fp32_dense", "70000", text, step3)["packing_folds"] == 2
    rejects("fp32_dense", text, step2, "k s=512 does not divide dA=128")

    # transition, step 4: a reduced packing fold and an L2 packing fold
    step4 = rules_for("transition", 4)
    text = policy(step4, 4, reduced_pack, ("ET", None, "L2"))
    row = row_census("fp32_dense", "70000", text, step4)
    assert row["packing_folds"] == 4 and row["reduced_packing_folds"] == 2
    assert row["l2_packing_folds"] == 1 and row["eor_nonterminal"] == 0
    assert row["trace_records"] == 1
    assert row_census("fp32_dense", "70000", policy(step4, 4, trace, ("ET", None, "L2")), step4)
    rejects("fp32_dense", altered(text, "partial=128,quotient=0", "partial=128,quotient=128"), step4,
            "quotient=128, expected 0")
    rejects("fp32_dense", altered(text, "src=canonical,dA=128,sec=Linf", "src=tensor-k4,dA=128,sec=Linf"),
            step4, "its consumer reads canonical")
    rejects("fp32_dense", altered(text, "eor=0,in=262144", "eor=624,in=262144"), step4, "eor=624, expected 0")
    rejects("fp32_dense", policy(step4, 4, [("PACK", 128, "L2"), ("PACK", 64, "L2")], ("ET", None, "L2")),
            step4, "L2 route needs level 3")
    rejects("fp32_dense", altered(text, "dA=1024,sec=Linf;pre0", "dA=1024,sec=L2;pre0"), step4,
            "L2 route needs level 3")
    rejects("fp32_dense", altered(text, "s=64,rho=2,partial=64,quotient=0,src=canonical,dA=128,sec=L2",
                                  "s=256,rho=1,partial=256,quotient=0,src=canonical,dA=256,sec=L2"),
            step4, "no certified L2 challenge family at dimension 256")
    rejects("fp32_dense", altered(text, "method=ET", "method=PACK"), step4, "terminal method PACK")

    # transition, step 5: an equal-dimension packing terminal, and s < d_A
    step5 = rules_for("transition", 5)
    text = policy(step5, 4, reduced_pack, ("PACK", 128, "L2"))
    row = row_census("fp32_dense", "70000", text, step5)
    assert row["packing_terminal"] == 1 and row["terminal_s"] == 128
    assert row["trace_records"] == 0 and row["eor_terminal"] == 0
    row = row_census("fp32_dense", "70000", policy(step5, 4, reduced_pack, ("PACK", 64, "L2")), step5)
    assert row["terminal_s"] == 64
    row = row_census("fp32_dense", "70000", policy(step5, 4, trace, ("ET", None, "L2")), step5)
    assert row["packing_terminal"] == 0 and row["trace_records"] == 3
    rejects("fp32_dense", altered(text, "method=PACK,s=128,", "method=PACK,"), step5, "missing field s")
    rejects("fp32_dense", altered(text, "method=PACK,s=128,", "method=PACK,s=-,"), step5, "s=- is not a number")
    rejects("fp32_dense", altered(text, "method=PACK,s=128,", "method=PACK,s=256,"), step5,
            "s=256 does not divide dA=128")
    rejects("fp32_dense", altered(text, "method=PACK,s=128,src=canonical", "method=PACK,s=128,src=tensor-k4"),
            step5, "its consumer reads canonical")
    rejects("fp32_dense", altered(text, "eor=0,input", "eor=560,input"), step5, "eor=560, expected 0")
    rejects("fp32_dense", altered(text, "method=PACK,s=128,", "method=ET,s=128,"), step5,
            "EvaluationTrace terminal has s=128")

    # final: packing everywhere, no source or reduction fields
    final = rules_for("final")
    text = policy(final, 2, reduced_pack, ("PACK", 128, "L2"), prefix=True)
    row = row_census("fp64_dense", "70000", text, final)
    assert row["packing_folds"] == 4 and row["trace_records"] == 0 and row["packing_terminal"] == 1
    assert row_census("fp128_dense", "70000", policy(final, 1, reduced_pack, ("PACK", 64, "Linf")), final)
    rejects("fp64_dense", altered(text, "method=PACK", "method=ET"), final, "terminal method ET")
    rejects("fp64_dense", altered(text, "partial=128,quotient=0,", "partial=128,quotient=0,src=canonical,"),
            final, "unknown field src")
    rejects("fp64_dense", altered(text, "cqrm=0,in=262144", "cqrm=0,eor=0,in=262144"), final, "unknown field eor")
    rejects("fp64_dense", altered(text, "T[method=PACK,s=128,", "T[method=PACK,s=128,eor=0,"), final,
            "unknown field eor")
    rejects("fp64_dense", altered(text, "witness=PACK,s=128,rho=1,partial=128,quotient=0",
                                  "witness=ET,s=-,rho=-,partial=-,quotient=-"),
            final, "EvaluationTrace record in final mode")
    rejects("fp64_dense", altered(text, "witness=PACK,s=64,rho=2,partial=64,quotient=0,dA=128,sec=L2",
                                  "witness=PACK,s=64,rho=2,partial=64,quotient=0,dA=128"),
            final, "missing field sec")
    rejects("fp64_dense", altered(text, "T[method=PACK,s=128,", "T[method=PACK,"), final, "missing field s")
    # a mode refuses a catalog in another mode's format
    rejects("fp64_dense", text, historical, "missing field eor")
    rejects("fp32_dense", policy(historical, 4, trace, ("ET", None, "L2")), final, "unknown field")
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", default="artifacts/schedule-catalog.tsv")
    parser.add_argument("--mode", choices=("historical", "transition", "final"), default="historical")
    parser.add_argument("--step", type=int, help="transition mode: the step the catalog was made at")
    parser.add_argument("--packing-only", action="store_true",
                        help="transition mode: fail on any EvaluationTrace record")
    parser.add_argument("--rows", action="store_true", help="print one line per row")
    parser.add_argument("--grinding-entries", action="store_true",
                        help="historical mode: count the grinding entries removed and added")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        rules = rules_for(args.mode, args.step)
        if args.packing_only and args.mode != "transition":
            raise PolicyError("--packing-only applies to transition mode only")
        if args.grinding_entries and args.mode != "historical":
            raise PolicyError("--grinding-entries applies to historical mode only")
        rows = []
        with Path(args.catalog).open(newline="") as handle:
            for record in csv.DictReader(handle, delimiter="\t"):
                census = row_census(record["family"], record["proof_bytes"], record["policy"], rules)
                census["family"] = record["family"]
                census["logical_key"] = record["logical_key"]
                rows.append(census)
        remaining = [row for row in rows if row["trace_records"]]
        if args.packing_only and remaining:
            first = remaining[0]
            raise PolicyError(
                f"{len(remaining)} rows still select EvaluationTrace, first "
                f"{first['family']} {first['logical_key']}"
            )
    except PolicyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.rows:
        columns = [
            "family", "logical_key", "k", "proof_bytes", "packing_folds", "trace_folds",
            "reduced_folds", "eor_nonterminal", "eor_terminal", "collapse_added", "net_saved",
        ]
        if args.mode != "historical":
            columns = columns[:7] + ["reduced_packing_folds", "l2_packing_folds", "packing_terminal"]
            if rules.has_source_and_eor:
                columns += ["eor_nonterminal", "eor_terminal"]
        print("\t".join(columns))
        for row in rows:
            print("\t".join(str(row[column]) for column in columns))
        return 0

    if args.mode == "historical":
        print(f"catalog rows: {len(rows)}")
        labels = (
            ("proof_bytes", "proof bytes"),
            ("packing_folds", "packing folds"),
            ("trace_folds", "evaluation-trace folds"),
            ("reduced_folds", "reduced-evaluation folds"),
            ("eor_nonterminal", "opening reduction bytes, nonterminal"),
            ("eor_terminal", "opening reduction bytes, terminal"),
            ("collapse_added", "collapse bytes at every fold and the terminal"),
            ("net_saved", "net bytes saved at unchanged geometry"),
        )
        if args.grinding_entries:
            labels = (
                ("reduction_grinding_entries", "opening reduction grinding entries removed, one nonce each"),
                ("collapse_grinding_entries", "collapse grinding entries added, one nonce each"),
            )
    else:
        step = f", step {args.step}" if args.step else ""
        print(f"catalog rows: {len(rows)} ({args.mode} mode{step})")
        labels = (
            ("proof_bytes", "proof bytes"),
            ("packing_folds", "packing folds"),
            ("trace_folds", "evaluation-trace folds"),
            ("reduced_folds", "reduced-evaluation folds"),
            ("reduced_packing_folds", "reduced-evaluation packing folds"),
            ("l2_packing_folds", "L2 packing folds"),
        )
        if rules.has_source_and_eor:
            labels += (
                ("eor_nonterminal", "opening reduction bytes, nonterminal"),
                ("eor_terminal", "opening reduction bytes, terminal"),
            )
    for profile in ("fp32", "fp64", "fp128"):
        group = [row for row in rows if row["profile"] == profile]
        if not group:
            continue
        print(f"\n{profile} (k = {group[0]['k']}): {len(group)} rows")
        for key, label in labels:
            print(f"  {label}: {summarize([row[key] for row in group])}")
        if args.mode == "historical" and not args.grinding_entries:
            percent = [100.0 * row["net_saved"] / row["proof_bytes"] for row in group]
            print(f"  net saved, percent of proof: {min(percent):.1f} to {max(percent):.1f} "
                  f"(mean {statistics.mean(percent):.1f})")
        if args.mode != "historical":
            print(f"  packing terminals: {sum(row['packing_terminal'] for row in group)} of {len(group)}")
            sizes = sorted({row["terminal_s"] for row in group if row["terminal_s"]})
            if sizes:
                print(f"  terminal subring dimensions: {', '.join(str(size) for size in sizes)}")
            print(f"  rows with an EvaluationTrace record: {sum(bool(row['trace_records']) for row in group)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
