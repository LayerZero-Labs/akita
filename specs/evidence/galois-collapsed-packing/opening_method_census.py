#!/usr/bin/env python3
"""Check the opening methods of every catalog row, and count what the full
scope of the spec changes in fixed proof bytes at unchanged geometry.

Reads the `policy` column of `artifacts/schedule-catalog.tsv` and joins every
row to its schedule in `artifacts/schedules/*.aks`. It parses every level,
every group record (`witness=`, `preN=`, `prefix=`) and the terminal record
on its own, and rejects a record with a missing, repeated, or unknown field.

The join gives what the policy text does not print. The `.aks` rows of one
family are stored in row-digest order, so the script sorts the family's
catalog rows by `row_digest` and pairs them in order. From each artifact row
it reads, per level, the witness lengths, the chunk count, the number of
groups, the aggregate opening (the claim count and the largest arity over
the level's own witness and its preceding groups), the fold basis, the
relation mode, the source encoding, and for every group its opening method,
subring dimension, A-ring dimension, and security route. From the terminal
it reads the input length, the fold basis, the A-ring dimension, the route,
and, from step 5, the opening method. Every mode requires:

- a catalog with at least one row, and no repeated `(family, logical_key)`;
- the same set of families in the catalog and in the artifact directory,
  and the same number of rows per family;
- the artifact's `protocol_epoch` of the mode: 6 for the base catalog,
  `N + 5` after step `N` for `N` from 2 to 5, and 11 after step 6. A catalog
  of one step is therefore rejected under every other step;
- per level, the catalog's `in`, `out`, chunk count, and number of group
  records equal to the artifact's, and `fold_levels` equal to the number of
  levels plus the terminal;
- a chunk count of at least one at every level;
- for an `EvaluationTrace` consumer with `k > 1`, `eor=` equal to
  `extension_opening_reduction_proof_bytes` of the level's aggregate
  opening: `16 * (claims * (k + 1) + 2 * (arity - log2 k))`. A level that
  opens its witness and a setup prefix has two claims;
- a positive integer polynomial count in every artifact group, and a count
  of one in the witness group of every recursive level. The claim count of
  a level is the sum of the serialized counts of all its groups, the
  level's own witness included. A root witness group keeps its serialized
  count, which can be above one;
- for the L2 route, the conditions of `selective_l2_inner_matrix` on the
  whole opening occurrence: level 3 or later (the terminal's level is the
  number of nonterminal levels), one chunk, one group with one claim (no
  setup prefix and no precommitted group, and one polynomial in the witness
  group), a fold basis of at least 8, and a certified challenge family at
  the route's dimension;
- every policy record equal to its artifact group: the witness record to
  the level's last group and each `preN=` or `prefix=` record to the
  preceding group in the same position, in opening method, subring
  dimension, A-ring dimension, and security route; the level's `rel=` equal
  to the artifact's relation mode; and the witness record's `src=` equal to
  the artifact's source encoding. The terminal record equals the artifact
  terminal in A-ring dimension and route and, from step 5, in method and
  subring dimension. Before step 5 an artifact terminal has no
  `opening_method` field, and in final mode an artifact level has no
  `source_encoding` field; a record that carries one is rejected.

The count of `EvaluationTrace` records of a row, which `--packing-only`
reads, is taken from the artifact's methods after this comparison, and not
from the policy text.

It has three modes, one per catalog format of
the Galois collapse specs (`specs/galois-collapse.md` and the three after it):

historical (default)
    The catalog of the base commit. Packing records print `h=` and the
    uncollapsed width `k s`. Reduced evaluation needs `EvaluationTrace`, a
    packing fold uses the Linf route, the terminal uses `EvaluationTrace`.
    The summary reports, per profile:

    - the folds that use each opening method and relation mode today;
    - the fixed message bytes of the extension opening reduction at
      nonterminal folds and at the terminal (`eor=` fields), which the spec
      removes. The `eor=` field does not include the reduction's own grinding
      nonces (`--grinding-entries` counts them: one for the opening point,
      one for the claim batch when the opening has several claims, and one
      per sum-check round);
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
    opening method reads.

    `--packing-only` is the precondition of step 6. It passes exactly when
    the rows that still have an `EvaluationTrace` record are the rows of
    the exception list (`--exceptions FILE`, a TSV with the columns
    `family`, `logical_key`, `step5_proof_bytes`,
    `forced_packing_proof_bytes`, `decision`). A row with an
    `EvaluationTrace` record that the list does not name fails. So does a
    listed row that is not in the catalog or no longer selects
    `EvaluationTrace`, a listed row whose `step5_proof_bytes` differs from
    the catalog's `proof_bytes`, a repeated row, a size that is not a
    number, and an empty `decision`. Without `--exceptions` the list is
    empty.

`--l2-dimensions`, in every mode, prints the number of A matrices on the L2
route by profile, kind (nonterminal fold or terminal), and A-ring dimension,
and lists the L2 folds whose dimension is not the most common one of their
profile.

final
    The catalog after step 6. Every witness, precommitted group, setup
    prefix, and terminal uses packing. The records have no `src=` and no
    `eor=` field, so a record that still carries one is rejected.

    With `--exceptions FILE`, every row of the exception list must be in
    the catalog with `proof_bytes` equal to the entry's
    `forced_packing_proof_bytes`: the size the maintainer decided on is the
    size step 6 produced.

Run from the repository root:

    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --rows
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --grinding-entries
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --l2-dimensions
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 4
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode transition --step 5 \
        --packing-only --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --mode final \
        --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv
    python3 specs/evidence/galois-collapsed-packing/opening_method_census.py --self-test
"""

import argparse
import copy
import csv
import json
import re
import statistics
import sys
import tempfile
from pathlib import Path

EXTENSION_DEGREE = {"fp32": 4, "fp64": 2, "fp128": 1}
EXTENSION_ELEMENT_BYTES = 16
COLLAPSE_NONCE_BYTES_MAX = 2
# Ring dimensions with a production fold-challenge family, and the two with a
# certified operator-norm family (`crates/akita-challenges/src/config.rs`).
PRODUCTION_DIMENSIONS = (64, 128, 256, 512, 1024, 2048)
L2_DIMENSIONS = (64, 128)
# `selective_l2_inner_matrix` (`crates/akita-schedules/src/candidate.rs`)
L2_MIN_LEVEL = 3
L2_MIN_FOLD_BASIS = 8
# `protocol_epoch` of the `.aks` artifacts: the base catalog, then steps 2 to 6
BASE_EPOCH = 6
FINAL_EPOCH = 11
EXCEPTION_COLUMNS = (
    "family", "logical_key", "step5_proof_bytes", "forced_packing_proof_bytes", "decision",
)
RELATION_MODES = {"QuotientLift": "quotient", "ReducedEvaluation": "reduced-evaluation"}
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
        self.epoch = BASE_EPOCH if historical else FINAL_EPOCH if final else step + 5
        self.label = "the base catalog" if historical else "step 6" if final else f"step {step}"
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


def reduction_rounds(k, arity):
    """Sum-check rounds of the extension opening reduction."""
    return arity - (k.bit_length() - 1)


def reduction_bytes(k, claims, arity):
    """`extension_opening_reduction_proof_bytes` of an aggregate opening.

    `k` partial elements and one claim handle per claim, and two elements
    per sum-check round. `claims` and `arity` are the total polynomial count
    and the largest arity over the groups that the level opens
    (`aggregate_polynomial_group_layout`).
    """
    if k == 1:
        return 0
    return EXTENSION_ELEMENT_BYTES * (claims * (k + 1) + 2 * reduction_rounds(k, arity))


def reduction_grinding_entries(k, claims, arity):
    """Plan entries of `append_eor`: the opening point, the claim batch when
    the opening has several claims, and one per sum-check round. Each entry
    carries one nonce in the proof."""
    if k == 1:
        return 0
    return 1 + int(claims > 1) + reduction_rounds(k, arity)


def single_variant(value):
    """(variant, field, field value) of a serialized enum variant that has
    one field, or None."""
    try:
        (variant, body), = value.items()
        (field, inner), = body.items()
    except (AttributeError, TypeError, ValueError):
        return None
    return variant, field, inner


def artifact_method(value, where):
    """(method, s) of a serialized `OpeningMethod`."""
    if value == "EvaluationTrace":
        return "ET", None
    variant = single_variant(value)
    if (
        variant is None
        or variant[:2] != ("SubringCoefficientPacking", "challenge_subring_dimension")
        or type(variant[2]) is not int
    ):
        raise PolicyError(f"{where}: unknown opening method in the artifact")
    return "PACK", variant[2]


def artifact_route(matrix, where):
    """(route, ring dimension) of a serialized A matrix."""
    try:
        (kind, body), = matrix["security_route"].items()
        dimension = body["ring_dimension"] if kind == "Linf" else body["table_key"]["ring_dimension"]
    except (AttributeError, KeyError, TypeError, ValueError):
        kind = dimension = None
    if kind not in ("Linf", "L2") or type(dimension) is not int:
        raise PolicyError(f"{where}: unknown security route in the artifact")
    return kind, dimension


def artifact_source(value, where):
    """The `src=` text of a serialized `CommittedSourceEncoding`."""
    if value == "CanonicalCoefficientTable":
        return "canonical"
    variant = single_variant(value)
    if (
        variant is None
        or variant[:2] != ("TensorSubfieldProjection", "extension_degree")
        or type(variant[2]) is not int
    ):
        raise PolicyError(f"{where}: unknown source encoding in the artifact")
    return f"tensor-k{variant[2]}"


def polynomial_count(group, where):
    """The serialized polynomial count of one artifact group."""
    count = group["num_polynomials"]
    if type(count) is not int or count < 1:
        raise PolicyError(f"{where}: polynomial count {count!r} is not a positive integer")
    return count


def schedule_facts(schedule, rules, where):
    """What one `.aks` row says about its openings. Returns (levels,
    terminal).

    The aggregate opening of a level has the arity `opening_vars(in)` for
    the level's own witness and each preceding group's own arity. Its claim
    count is the sum of the serialized polynomial counts of all its groups.
    A recursive witness group has one polynomial: `visit_schedule_groups`
    (`crates/akita-schedules/src/traversal.rs`) replays it with one claim
    and reads the serialized count at the root only. An artifact that
    stores another count there is rejected. `catalog_policy_report` prices
    the reduction with one claim for the level's own witness. The two
    counts agree wherever the price is not zero, because an
    `EvaluationTrace` level is at level 2 or later.

    `records` lists the method, subring dimension, A-ring dimension, and
    route of every group, the level's own witness first and the preceding
    groups after it, which is the order of the policy text.
    """
    try:
        levels = []
        for index, fold in enumerate([schedule["root"], *schedule["recursive_folds"]]):
            here = f"{where} L{index}"
            params = fold["params"]
            entries = params["groups"]["entries"]
            preceding = [entry["profile"]["group"] for entry in entries[:-1]]
            counts = [
                polynomial_count(entry["profile"]["group"], here) for entry in entries
            ]
            if index >= 1 and counts[-1] != 1:
                raise PolicyError(
                    f"{here}: a recursive witness group has {counts[-1]} polynomials, expected 1"
                )
            witness_in = fold["input_witness_len"]
            relation = params["ring_relation_mode"]
            if relation not in RELATION_MODES:
                raise PolicyError(f"{here}: unknown relation mode in the artifact")
            if rules.has_source_and_eor:
                source = artifact_source(params["source_encoding"], here)
            elif "source_encoding" in params:
                raise PolicyError(f"{here}: the artifact carries source_encoding in {rules.name} mode")
            else:
                source = None
            records = []
            for entry in entries:
                method, s = artifact_method(entry["opening"]["opening_method"], here)
                route, d_a = artifact_route(entry["profile"]["inner"]["matrix"], here)
                records.append({"method": method, "s": s, "dA": d_a, "sec": route})
            levels.append({
                "in": witness_in,
                "out": fold["output_witness_len"],
                "chunks": params["witness_chunk"]["num_chunks"],
                "groups": len(entries),
                "claims": sum(counts),
                "witness_polynomials": counts[-1],
                "arity": max([opening_vars(witness_in)] + [group["num_vars"] for group in preceding]),
                "fold_basis": 1 << entries[-1]["opening"]["log_basis_open"],
                "rel": RELATION_MODES[relation],
                "src": source,
                "records": [records[-1], *records[:-1]],
            })
        terminal = schedule["terminal"]
        here = f"{where} T"
        if rules.terminal_has_s:
            method, s = artifact_method(terminal["opening_method"], here)
        elif "opening_method" in terminal:
            raise PolicyError(f"{here}: the artifact terminal carries opening_method before step 5")
        else:
            method, s = "ET", None
        route, d_a = artifact_route(terminal["inner"]["matrix"], here)
        return levels, {
            "input": terminal["input_witness_len"],
            "fold_basis": 1 << terminal["fold"]["log_basis"],
            "method": method, "s": s, "dA": d_a, "sec": route,
        }
    except PolicyError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise PolicyError(f"{where}: malformed artifact row ({error!r})") from None


def check_record(method, s, d_a, route, actual, where):
    """One policy record against the method, the dimensions, and the route
    of its artifact group or terminal."""
    for key, value in (("method", method), ("s", s), ("dA", d_a), ("sec", route)):
        if value != actual[key]:
            shown, found = ("-" if item is None else item for item in (value, actual[key]))
            raise PolicyError(f"{where}: {key}={shown}, but its artifact row has {found}")


def check_l2(level, chunks, groups, claims, fold_basis, dimension, where):
    """The L2 route's admission: the conditions of `selective_l2_inner_matrix`
    on the whole opening occurrence (the level opens one group with one
    claim: no setup prefix and no precommitted group) and a certified
    challenge family at the route's dimension."""
    if level < L2_MIN_LEVEL or chunks != 1 or groups != 1 or claims != 1:
        raise PolicyError(
            f"{where}: L2 route needs level 3 or later, one chunk, one group, one claim"
        )
    if fold_basis < L2_MIN_FOLD_BASIS:
        raise PolicyError(f"{where}: L2 route needs a fold basis of at least 8, found {fold_basis}")
    if dimension not in L2_DIMENSIONS:
        raise PolicyError(f"{where}: no certified L2 challenge family at dimension {dimension}")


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


def check_group(rules, k, level, chunks, reduced, facts, label, method, fields, where):
    """Check one group record of a nonterminal level."""
    d_a = number(fields, "dA", where)
    route = fields["sec"]
    if route not in ("Linf", "L2"):
        raise PolicyError(f"{where}: unknown security route {route}")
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
        check_l2(
            level, chunks, facts["groups"], facts["claims"], facts["fold_basis"], route_dimension, where
        )
    if rules.has_source_and_eor:
        tensor = label == "witness" and level >= 1 and method == "ET" and k > 1
        expected = f"tensor-k{k}" if tensor else "canonical"
        if fields["src"] != expected:
            raise PolicyError(f"{where}: src={fields['src']}, but its consumer reads {expected}")


def row_census(family, proof_bytes, policy, rules, schedule):
    """Check one catalog row against the rules of its mode and its `.aks`
    schedule, and return its counts."""
    profile = family.split("_")[0]
    if profile not in EXTENSION_DEGREE:
        raise PolicyError(f"{family}: unknown profile")
    k = EXTENSION_DEGREE[profile]
    cutover, levels, terminal = parse_policy(policy, rules, family)
    level_facts, terminal_facts = schedule_facts(schedule, rules, family)
    if len(level_facts) != len(levels):
        raise PolicyError(
            f"{family}: the policy has {len(levels)} levels, its artifact row has {len(level_facts)}"
        )

    packing_folds = trace_folds = reduced_folds = 0
    reduced_packing_folds = l2_packing_folds = 0
    eor_nonterminal = 0
    grinding_entries = 0
    first_reduced = None
    previous_out = None
    l2_matrices = []
    for level, (fold, groups) in enumerate(levels):
        where = f"{family} L{level}"
        chunk_text, sep, activated = fold["chunks"].partition("@")
        if not sep or not chunk_text.isdigit() or not activated.isdigit():
            raise PolicyError(f"{where}: malformed chunks={fold['chunks']}")
        chunks = int(chunk_text)
        if chunks < 1:
            raise PolicyError(f"{where}: chunks={fold['chunks']} has no positive chunk count")
        facts = level_facts[level]
        if fold["rel"] not in ("quotient", "reduced-evaluation"):
            raise PolicyError(f"{where}: unknown relation mode {fold['rel']}")
        reduced = fold["rel"] == "reduced-evaluation"
        witness_in = number(fold, "in", where)
        witness_out = number(fold, "out", where)
        if previous_out is not None and witness_in != previous_out:
            raise PolicyError(f"{where}: in={witness_in} differs from the previous out={previous_out}")
        previous_out = witness_out
        for key, value in (("in", witness_in), ("out", witness_out), ("chunks", chunks)):
            if value != facts[key]:
                raise PolicyError(f"{where}: {key}={value}, but its artifact row has {facts[key]}")
        removed = number(fold, "qrm", where) + number(fold, "cqrm", where)
        if not reduced and removed:
            raise PolicyError(f"{where}: quotient-lift level reports removed quotient coefficients")

        labels = [label for label, _, _ in groups]
        if len(groups) != facts["groups"]:
            raise PolicyError(
                f"{where}: {len(groups)} group records, but its artifact row has {facts['groups']} groups"
            )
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

        if fold["rel"] != facts["rel"]:
            raise PolicyError(f"{where}: rel={fold['rel']}, but its artifact row has {facts['rel']}")
        for (label, group_method, fields), actual in zip(groups, facts["records"]):
            here = f"{where} {label}"
            check_group(rules, k, level, chunks, reduced, facts, label, group_method, fields, here)
            s = number(fields, "s", here) if group_method == "PACK" else None
            check_record(group_method, s, number(fields, "dA", here), fields["sec"], actual, here)
        if rules.has_source_and_eor and groups[0][2]["src"] != facts["src"]:
            raise PolicyError(
                f"{where} witness: src={groups[0][2]['src']}, but its artifact row has {facts['src']}"
            )

        # From here on the methods are the artifact's, which the comparison
        # above has shown equal to the policy's.
        method = facts["records"][0]["method"]
        if facts["records"][0]["sec"] == "L2":
            l2_matrices.append(("fold", level, facts["records"][0]["dA"]))
        if method == "PACK":
            packing_folds += 1
            reduced_packing_folds += int(reduced)
            l2_packing_folds += int(facts["records"][0]["sec"] == "L2")
        else:
            trace_folds += 1
        reduced_folds += int(reduced)
        if rules.has_source_and_eor:
            claims, arity = facts["claims"], facts["arity"]
            expected = reduction_bytes(k, claims, arity) if method == "ET" else 0
            eor = number(fold, "eor", where)
            if eor != expected:
                raise PolicyError(
                    f"{where}: eor={eor}, expected {expected} for witness={method} "
                    f"with {claims} claims of arity at most {arity}"
                )
            eor_nonterminal += eor
            if method == "ET":
                grinding_entries += reduction_grinding_entries(k, claims, arity)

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
    if terminal_input != terminal_facts["input"]:
        raise PolicyError(
            f"{where}: input={terminal_input}, but its artifact row has {terminal_facts['input']}"
        )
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
    if route == "L2":
        # The terminal's fold level is the number of nonterminal levels. It
        # opens one claim in one chunk.
        check_l2(len(levels), 1, 1, 1, terminal_facts["fold_basis"], route_dimension, where)
    terminal_arity = opening_vars(terminal_input)
    eor_terminal = 0
    if rules.has_source_and_eor:
        tensor = method == "ET" and k > 1
        expected = f"tensor-k{k}" if tensor else "canonical"
        if terminal["src"] != expected:
            raise PolicyError(f"{where}: src={terminal['src']}, but its consumer reads {expected}")
        expected = reduction_bytes(k, 1, terminal_arity) if method == "ET" else 0
        eor_terminal = number(terminal, "eor", where)
        if eor_terminal != expected:
            raise PolicyError(f"{where}: eor={eor_terminal}, expected {expected} for method={method}")
        if method == "ET":
            grinding_entries += reduction_grinding_entries(k, 1, terminal_arity)
    check_record(method, terminal_s, d_a, route, terminal_facts, where)
    method = terminal_facts["method"]
    if terminal_facts["sec"] == "L2":
        l2_matrices.append(("terminal", len(levels), terminal_facts["dA"]))

    folds = packing_folds + trace_folds
    added = collapse_bytes(k) * (folds + 1)
    return {
        "profile": profile,
        "k": k,
        "proof_bytes": int(proof_bytes),
        "folds": folds,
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
        "l2_matrices": l2_matrices,
        "witness_polynomials": [facts["witness_polynomials"] for facts in level_facts],
    }


def check_catalog(records, artifacts, rules):
    """Check a whole catalog against its artifacts and return one census per
    row, in catalog order.

    `records` are the catalog's rows as dictionaries. `artifacts` maps a
    family name to its parsed `.aks` envelope.
    """
    if not records:
        raise PolicyError("the catalog has no rows")
    by_family = {}
    keys = set()
    for record in records:
        family, logical_key = record["family"], record["logical_key"]
        if not family or not logical_key:
            raise PolicyError(f"{family or 'catalog'}: empty family or logical key")
        if (family, logical_key) in keys:
            raise PolicyError(f"{family}: repeated logical key {logical_key}")
        keys.add((family, logical_key))
        by_family.setdefault(family, []).append(record)
    for family in sorted(set(by_family) ^ set(artifacts)):
        missing = "artifact" if family in by_family else "catalog row"
        raise PolicyError(f"{family}: the family has no {missing}")

    schedules = {}
    for family, group in by_family.items():
        envelope = artifacts[family]
        try:
            epoch, rows = envelope["protocol_epoch"], envelope["rows"]
            digests = [bytes.fromhex(record["row_digest"]) for record in group]
        except (KeyError, TypeError, ValueError) as error:
            raise PolicyError(f"{family}: malformed artifact or row digest ({error!r})") from None
        if epoch != rules.epoch:
            raise PolicyError(
                f"{family}: artifact protocol_epoch {epoch}, but {rules.label} has epoch {rules.epoch}"
            )
        if len(rows) != len(group):
            raise PolicyError(f"{family}: {len(group)} catalog rows, but {len(rows)} artifact rows")
        if len(set(digests)) != len(digests):
            raise PolicyError(f"{family}: repeated row digest")
        order = sorted(range(len(group)), key=digests.__getitem__)
        for index, row in zip(order, rows):
            try:
                schedules[family, group[index]["logical_key"]] = row["schedule"]
            except (KeyError, TypeError) as error:
                raise PolicyError(f"{family}: malformed artifact row ({error!r})") from None

    result = []
    for record in records:
        family, logical_key = record["family"], record["logical_key"]
        census = row_census(
            family, record["proof_bytes"], record["policy"], rules, schedules[family, logical_key]
        )
        if record["fold_levels"] != str(census["folds"] + 1):
            raise PolicyError(
                f"{family} {logical_key}: fold_levels={record['fold_levels']}, "
                f"but the policy has {census['folds']} levels and a terminal"
            )
        census["family"] = family
        census["logical_key"] = logical_key
        result.append(census)
    return result


def listed_exceptions(exceptions):
    """The exception list keyed by row, after the checks that need no catalog."""
    listed = {}
    for entry in exceptions:
        key = (entry["family"], entry["logical_key"])
        if key in listed:
            raise PolicyError(f"exception list repeats {key[0]} {key[1]}")
        for column in ("step5_proof_bytes", "forced_packing_proof_bytes"):
            if not entry[column].isdigit():
                raise PolicyError(f"exception {key[0]} {key[1]}: {column} is not a number")
        if not entry["decision"].strip():
            raise PolicyError(f"exception {key[0]} {key[1]}: no recorded decision")
        listed[key] = entry
    return listed


def check_forced_packing(rows, exceptions):
    """Final mode: every approved exception has the proof bytes its entry
    predicted for a packing-only schedule.

    The maintainer decided on `forced_packing_proof_bytes`. If the step-6
    catalog has another size for the row, the decision was made on a wrong
    number, and the check fails.
    """
    by_key = {(row["family"], row["logical_key"]): row for row in rows}
    for key, entry in listed_exceptions(exceptions).items():
        if key not in by_key:
            raise PolicyError(f"exception {key[0]} {key[1]}: the catalog has no such row")
        if int(entry["forced_packing_proof_bytes"]) != by_key[key]["proof_bytes"]:
            raise PolicyError(
                f"exception {key[0]} {key[1]}: forced_packing_proof_bytes="
                f"{entry['forced_packing_proof_bytes']}, but the catalog has {by_key[key]['proof_bytes']}"
            )


def check_packing_only(rows, exceptions):
    """The precondition of step 6: the rows with an `EvaluationTrace` record
    are exactly the approved exceptions.

    `rows` is the result of `check_catalog`. `exceptions` is a list of
    dictionaries with the columns of `EXCEPTION_COLUMNS`.
    """
    listed = listed_exceptions(exceptions)
    remaining = {(row["family"], row["logical_key"]): row for row in rows if row["trace_records"]}
    unlisted = [key for key in remaining if key not in listed]
    if unlisted:
        raise PolicyError(
            f"{len(unlisted)} rows still select EvaluationTrace and are not approved exceptions, "
            f"first {unlisted[0][0]} {unlisted[0][1]}"
        )
    for key, entry in listed.items():
        if key not in remaining:
            raise PolicyError(
                f"exception {key[0]} {key[1]}: the catalog has no such row with an EvaluationTrace record"
            )
        if int(entry["step5_proof_bytes"]) != remaining[key]["proof_bytes"]:
            raise PolicyError(
                f"exception {key[0]} {key[1]}: step5_proof_bytes={entry['step5_proof_bytes']}, "
                f"but the catalog has {remaining[key]['proof_bytes']}"
            )


def load_artifacts(directory):
    """Parse every `.aks` file of `directory`, keyed by family name."""
    artifacts = {}
    for path in sorted(Path(directory).glob("*.aks")):
        try:
            with path.open() as handle:
                envelope = json.load(handle)
            family = envelope["family_name"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise PolicyError(f"{path}: unreadable artifact ({error!r})") from None
        if family in artifacts:
            raise PolicyError(f"{path}: second artifact of family {family}")
        artifacts[family] = envelope
    return artifacts


def load_exceptions(path):
    """Parse the exception list, and require exactly its five columns."""
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if tuple(reader.fieldnames or ()) != EXCEPTION_COLUMNS:
            raise PolicyError(f"{path}: the columns are not {', '.join(EXCEPTION_COLUMNS)}")
        entries = list(reader)
    for entry in entries:
        if None in entry or any(value is None for value in entry.values()):
            raise PolicyError(f"{path}: a row does not have five columns")
    return entries


def l2_dimension_report(rows):
    """Lines of `--l2-dimensions`: the A matrices on the L2 route by profile,
    kind, and A-ring dimension, and the L2 folds whose dimension is not the
    most common one of their profile."""
    counts = {}
    for row in rows:
        for kind, _, d_a in row["l2_matrices"]:
            key = (row["profile"], kind, d_a)
            counts[key] = counts.get(key, 0) + 1
    lines = [
        "A matrices on the L2 route, by profile, kind, and A-ring dimension",
        "profile\tkind\tdA\tcount",
    ]
    minority = []
    for profile in ("fp32", "fp64", "fp128"):
        for kind in ("fold", "terminal"):
            dimensions = sorted(d_a for name, other, d_a in counts if (name, other) == (profile, kind))
            for d_a in dimensions:
                lines.append(f"{profile}\t{kind}\t{d_a}\t{counts[profile, kind, d_a]}")
            if kind != "fold" or not dimensions:
                continue
            common = max(dimensions, key=lambda d_a: (counts[profile, kind, d_a], -d_a))
            for row in rows:
                if row["profile"] != profile:
                    continue
                for other, level, d_a in row["l2_matrices"]:
                    if other == "fold" and d_a != common:
                        minority.append(f"{row['family']}\t{row['logical_key']}\tL{level}\tdA={d_a}")
    lines += ["", "L2 folds at a dimension other than the most common one of their profile"]
    return lines + (minority or ["none"])


def witness_polynomial_report(rows):
    """Lines of `--witness-polynomials`: the witness groups by profile, kind
    (root or recursive level), and serialized polynomial count."""
    counts = {}
    for row in rows:
        for level, count in enumerate(row["witness_polynomials"]):
            key = (row["profile"], "root" if level == 0 else "recursive", count)
            counts[key] = counts.get(key, 0) + 1
    lines = [
        "Witness groups, by profile, kind, and serialized polynomial count",
        "profile\tkind\tpolynomials\tcount",
    ]
    for profile in ("fp32", "fp64", "fp128"):
        for kind in ("root", "recursive"):
            for name, other, count in sorted(counts):
                if (name, other) == (profile, kind):
                    lines.append(f"{profile}\t{kind}\t{count}\t{counts[name, other, count]}")
    return lines


def summarize(values):
    return f"{min(values)} to {max(values)} (mean {statistics.mean(values):.0f})"


# ---------------------------------------------------------------------------
# Self-test fixtures. `fixture` builds one catalog row and its artifact row:
# two packing folds with quotient lift, the given later folds, and a terminal,
# in the format of the given rules. `catalog` builds a catalog and its
# artifacts from such rows.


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


def later_level(method, s=None, route="Linf", reduced=True, prefix=None, log_basis=4):
    """One level after the two packing folds. `prefix` is the
    (num_vars, num_polynomials) of a setup-prefix group that the level also
    opens, or None. `log_basis` is the base-2 logarithm of the fold basis."""
    return {
        "method": method, "s": s, "route": route, "reduced": reduced,
        "prefix": prefix, "log_basis": log_basis,
    }


def artifact_method_value(method, s):
    """The serialized `OpeningMethod`."""
    if method == "ET":
        return "EvaluationTrace"
    return {"SubringCoefficientPacking": {"challenge_subring_dimension": s}}


def artifact_matrix(route, d_a):
    """The part of a serialized A matrix that `artifact_route` reads."""
    key = {"ring_dimension": d_a}
    return {"security_route": {"Linf": key} if route == "Linf" else {"L2": {"table_key": key}}}


def artifact_level(rules, k, level, spec, d_a, witness_in, witness_out, preceding):
    """The part of an `.aks` level that `schedule_facts` reads. `preceding`
    lists (num_vars, num_polynomials) of the groups before the level's own.
    A preceding group has the level's method and the Linf route."""
    groups = [(*group, "Linf") for group in preceding]
    groups.append((opening_vars(witness_in), 1, spec["route"]))
    entries = [
        {
            "profile": {
                "group": {"num_vars": num_vars, "num_polynomials": polynomials},
                "inner": {"matrix": artifact_matrix(route, d_a)},
            },
            "opening": {
                "opening_method": artifact_method_value(spec["method"], spec["s"]),
                "log_basis_open": spec["log_basis"],
            },
        }
        for num_vars, polynomials, route in groups
    ]
    params = {
        "groups": {"entries": entries},
        "witness_chunk": {"num_chunks": 1},
        "ring_relation_mode": "ReducedEvaluation" if spec["reduced"] else "QuotientLift",
    }
    if rules.has_source_and_eor:
        tensor = spec["method"] == "ET" and level >= 1 and k > 1
        params["source_encoding"] = (
            {"TensorSubfieldProjection": {"extension_degree": k}} if tensor
            else "CanonicalCoefficientTable"
        )
    return {"params": params, "input_witness_len": witness_in, "output_witness_len": witness_out}


def fixture(rules, k, later, terminal, prefix=False, terminal_log_basis=5, head=(1024, 64)):
    """Return (policy text, artifact schedule) of one row.

    `later` lists `later_level` values for the levels from 2 on. `terminal`
    is (method, s, route). Levels 0 and 1 are packing folds with quotient
    lift at the `(d_A, s)` of `head`; level 0 also opens one precommitted
    group and, with `prefix`, level 1 opens a setup prefix. The later levels
    and the terminal have `d_A = 128`. Every `eor=` field is the price of the
    level's aggregate opening. The artifact carries, for every group and for
    the terminal, the method, dimensions, and route that the policy prints.
    """
    sizes = [1 << 20, 1 << 19, 1 << 18, 1 << 17, 1 << 16]
    first = later_level("PACK", head[1], reduced=False)
    second = later_level("PACK", head[1], reduced=False, prefix=(19, 1) if prefix else None)
    specs = [first, second, *later]
    levels = []
    folds = []
    reduced_levels = [level for level, spec in enumerate(specs) if spec["reduced"]]
    for level, spec in enumerate(specs):
        method, reduced = spec["method"], spec["reduced"]
        d_a = head[0] if level < 2 else 128
        extra_label = "pre0" if level == 0 else "prefix"
        preceding = [(10, 1)] if level == 0 else [spec["prefix"]] if spec["prefix"] else []
        claims = 1 + sum(polynomials for _, polynomials in preceding)
        arity = max([opening_vars(sizes[level])] + [num_vars for num_vars, _ in preceding])
        eor = reduction_bytes(k, claims, arity) if method == "ET" else 0
        fold = f"chunks=1@0,rel={'reduced-evaluation' if reduced else 'quotient'}"
        fold += f",qrm={8 if reduced else 0},cqrm=0"
        if rules.has_source_and_eor:
            fold += f",eor={eor}"
        fold += f",in={sizes[level]},out={sizes[level + 1]}"
        records = [group_record(rules, k, "witness", method, d_a, spec["s"], spec["route"], reduced, level)]
        if preceding:
            records.append(group_record(rules, k, extra_label, method, d_a, spec["s"], level=level))
        levels.append(f"L{level}[{fold};{';'.join(records)}]")
        folds.append(
            artifact_level(rules, k, level, spec, d_a, sizes[level], sizes[level + 1], preceding)
        )
    method, s, route = terminal
    final_size = sizes[len(specs)]
    fields = [f"method={method}"]
    if rules.terminal_has_s:
        fields.append(f"s={'-' if method == 'ET' else s}")
    if rules.has_source_and_eor:
        tensor = method == "ET" and k > 1
        fields.append(f"src={'tensor-k' + str(k) if tensor else 'canonical'}")
        eor = reduction_bytes(k, 1, opening_vars(final_size)) if method == "ET" else 0
        fields.append(f"eor={eor}")
    fields += [f"input={final_size}", "dA=128", f"sec={route}"]
    cutover = f"L{reduced_levels[0]}" if reduced_levels else "none"
    text = f"cutover={cutover};" + "/".join(levels) + f"/T[{','.join(fields)}]"
    artifact_terminal = {
        "input_witness_len": final_size,
        "fold": {"log_basis": terminal_log_basis},
        "inner": {"matrix": artifact_matrix(route, 128)},
    }
    if rules.terminal_has_s:
        artifact_terminal["opening_method"] = artifact_method_value(method, s)
    schedule = {"root": folds[0], "recursive_folds": folds[1:], "terminal": artifact_terminal}
    return text, schedule


def catalog(rules, entries):
    """Build (records, artifacts) from `entries`, a list of
    (family, logical_key, (policy text, schedule)).

    The row digests fall as the catalog order rises, so an artifact stores
    its rows in the reverse of the catalog order, as a real artifact stores
    them in digest order and not in catalog order.
    """
    records = []
    for index, (family, logical_key, (text, schedule)) in enumerate(entries):
        records.append({
            "family": family,
            "logical_key": logical_key,
            "proof_bytes": "70000",
            "fold_levels": str(len(schedule["recursive_folds"]) + 2),
            "row_digest": f"{255 - index:02x}" * 32,
            "policy": text,
        })
    artifacts = {}
    for record, entry in reversed(list(zip(records, entries))):
        family = record["family"]
        envelope = artifacts.setdefault(
            family, {"family_name": family, "protocol_epoch": rules.epoch, "rows": []}
        )
        envelope["rows"].append({"schedule": entry[2][1]})
    return records, artifacts


def altered(row, old, new):
    """Replace the first occurrence in the policy text, and fail if the
    fixture lacks it. The artifact schedule stays as it is."""
    text, schedule = row
    assert old in text, old
    return text.replace(old, new, 1), schedule


def edited(row, *edits):
    """Apply `edits` to a copy of the artifact schedule. The policy text
    stays as it is."""
    text, schedule = row
    schedule = copy.deepcopy(schedule)
    for edit in edits:
        edit(schedule)
    return text, schedule


def artifact_params(schedule, level):
    fold = schedule["root"] if level == 0 else schedule["recursive_folds"][level - 1]
    return fold["params"]


def set_method(level, method, s=None, index=-1):
    """Edit: the opening method of one artifact group. `index` counts the
    level's groups in artifact order, where the level's own witness is last."""
    def edit(schedule):
        entry = artifact_params(schedule, level)["groups"]["entries"][index]
        entry["opening"]["opening_method"] = artifact_method_value(method, s)
    return edit


def set_matrix(level, route, d_a, index=-1):
    """Edit: the route and A-ring dimension of one artifact group."""
    def edit(schedule):
        entry = artifact_params(schedule, level)["groups"]["entries"][index]
        entry["profile"]["inner"]["matrix"] = artifact_matrix(route, d_a)
    return edit


def set_polynomials(level, count, index=-1):
    """Edit: the serialized polynomial count of one artifact group."""
    def edit(schedule):
        entry = artifact_params(schedule, level)["groups"]["entries"][index]
        entry["profile"]["group"]["num_polynomials"] = count
    return edit


def set_param(level, key, value):
    """Edit: one field of an artifact level's parameters. None deletes it."""
    def edit(schedule):
        params = artifact_params(schedule, level)
        if value is None:
            del params[key]
        else:
            params[key] = value
    return edit


def set_terminal(key, value):
    """Edit: one field of the artifact terminal. None deletes it."""
    def edit(schedule):
        if value is None:
            del schedule["terminal"][key]
        else:
            schedule["terminal"][key] = value
    return edit


def census(family, row, rules):
    text, schedule = row
    return row_census(family, "70000", text, rules, schedule)


def rejects(family, row, rules, fragment):
    try:
        census(family, row, rules)
    except PolicyError as error:
        assert fragment in str(error), (fragment, str(error))
        return
    raise AssertionError(f"accepted a policy that should fail with {fragment!r}")


def catalog_rejects(records, artifacts, rules, fragment, packing_only=False, exceptions=()):
    try:
        run_checks(records, artifacts, rules, packing_only, exceptions)
    except PolicyError as error:
        assert fragment in str(error), (fragment, str(error))
        return
    raise AssertionError(f"accepted a catalog that should fail with {fragment!r}")


def by_mode_step(step):
    return rules_for("transition", step)


def self_test():
    assert collapse_bytes(1) == 0
    assert collapse_bytes(2) == 34
    assert collapse_bytes(4) == 98
    # the reduction's price for one claim, against three catalog values of
    # fp32_dense, and for two claims
    assert reduction_bytes(4, 1, opening_vars(780672)) == 656
    assert reduction_bytes(4, 1, opening_vars(252416)) == 592
    assert reduction_bytes(4, 1, opening_vars(81152)) == 560
    assert reduction_bytes(1, 1, opening_vars(81152)) == 0
    assert reduction_bytes(4, 2, 18) == 672
    assert reduction_bytes(2, 2, 18) == 16 * (2 * 3 + 2 * 17)
    assert reduction_grinding_entries(4, 1, 17) == 16
    assert reduction_grinding_entries(4, 2, 18) == 18
    assert reduction_grinding_entries(1, 2, 18) == 0

    trace = [later_level("ET"), later_level("ET", route="L2")]
    reduced_pack = [later_level("PACK", 128), later_level("PACK", 64, "L2")]
    trace_terminal = ("ET", None, "L2")

    # historical: positive, with a setup prefix at level 1
    historical = rules_for("historical")
    row = fixture(historical, 4, trace, trace_terminal, prefix=True)
    result = census("fp32_dense", row, historical)
    assert result["packing_folds"] == 2 and result["trace_folds"] == 2
    assert result["reduced_folds"] == 2 and result["reduced_packing_folds"] == 0
    assert result["eor_nonterminal"] == reduction_bytes(4, 1, 18) + reduction_bytes(4, 1, 17)
    assert result["eor_terminal"] == reduction_bytes(4, 1, 16)
    assert result["collapse_added"] == 5 * 98
    assert result["net_saved"] == result["eor_nonterminal"] + result["eor_terminal"] - 490
    assert result["collapse_grinding_entries"] == 5
    assert result["reduction_grinding_entries"] == 17 + 16 + 15
    base_field = fixture(historical, 1, trace, trace_terminal)
    assert census("fp128_dense", base_field, historical)["net_saved"] == 0
    # historical: negative
    rejects("fp32_dense", altered(row, "h=4,", ""), historical, "missing field h")
    rejects("fp32_dense", altered(row, "dA=1024,", "dA=1024,dA=1024,"), historical, "repeated field dA")
    rejects("fp32_dense", altered(row, "sec=Linf]", "sec=Linf,rank=3]"), historical, "unknown field rank")
    rejects("fp32_dense", altered(row, ";pre0=", ";witness="), historical, "repeated group record")
    rejects("fp32_dense", altered(row, "cutover=L2", "cutover=L3"), historical, "cutover=L3")
    rejects("fp32_dense", altered(row, "method=ET", "method=PACK"), historical, "terminal method PACK")
    rejects(
        "fp32_dense", fixture(historical, 4, reduced_pack, trace_terminal), historical,
        "reduced evaluation without ET",
    )
    rejects(
        "fp32_dense", altered(row, "src=tensor-k4,dA=128,sec=Linf", "src=canonical,dA=128,sec=Linf"),
        historical, "its consumer reads tensor-k4",
    )
    rejects("fp32_dense", altered(row, "eor=0,in=1048576", "eor=16,in=1048576"), historical, "eor=16")
    rejects(
        "fp32_dense",
        altered(row, "rel=quotient,qrm=0,cqrm=0,eor=0,in=524288",
                "rel=reduced-evaluation,qrm=0,cqrm=0,eor=0,in=524288"),
        historical, "reduced evaluation needs level 2",
    )

    # The reduction is priced from the aggregate opening. An fp32
    # `EvaluationTrace` level that opens its witness and a setup prefix has
    # two claims: 672 bytes at arity 18, and not the one-claim 592.
    for rules in (historical, rules_for("transition", 2)):
        two_claims = [later_level("ET", reduced=False, prefix=(18, 1)), later_level("ET", route="L2")]
        row = fixture(rules, 4, two_claims, trace_terminal)
        assert "eor=672,in=262144" in row[0]
        result = census("fp32_dense", row, rules)
        assert result["eor_nonterminal"] == 672 + reduction_bytes(4, 1, 17)
        assert result["reduction_grinding_entries"] == 18 + 16 + 15
        rejects("fp32_dense", altered(row, "eor=672", "eor=592"), rules, "eor=592, expected 672")
        # the prefix sets the arity when it is the larger one
        wide_prefix = [later_level("ET", reduced=False, prefix=(19, 1)), later_level("ET", route="L2")]
        row = fixture(rules, 4, wide_prefix, trace_terminal)
        assert "eor=704,in=262144" in row[0] and census("fp32_dense", row, rules)
        rejects("fp32_dense", altered(row, "eor=704", "eor=672"), rules, "eor=672, expected 704")
        # and every polynomial of the prefix group is a claim
        batch = [later_level("ET", reduced=False, prefix=(17, 3)), later_level("ET", route="L2")]
        row = fixture(rules, 4, batch, trace_terminal)
        assert "eor=832,in=262144" in row[0] and census("fp32_dense", row, rules)

    # The L2 route in every mode: level 3 or later (a terminal after only
    # levels 0 and 1 has level 2), one claim, a fold basis of at least 8.
    row = fixture(historical, 4, trace, trace_terminal)
    rejects("fp32_dense", fixture(historical, 4, [], trace_terminal), historical, "L2 route needs level 3")
    assert census("fp32_dense", fixture(historical, 4, [], ("ET", None, "Linf")), historical)
    # a terminal after levels 0, 1 and 2 has level 3
    assert census("fp32_dense", fixture(historical, 4, [later_level("ET")], trace_terminal), historical)
    rejects(
        "fp32_dense",
        fixture(historical, 4, [later_level("ET"), later_level("ET", route="L2", log_basis=2)],
                trace_terminal),
        historical, "fold basis of at least 8, found 4",
    )
    rejects(
        "fp32_dense", fixture(historical, 4, trace, trace_terminal, terminal_log_basis=2),
        historical, "fold basis of at least 8, found 4",
    )
    rejects(
        "fp32_dense",
        fixture(historical, 4,
                [later_level("ET", reduced=False),
                 later_level("ET", route="L2", reduced=False, prefix=(16, 1))],
                trace_terminal),
        historical, "L2 route needs level 3 or later, one chunk, one group, one claim",
    )
    # the L2 A matrices of a row, with their kind, level, and dimension
    assert census("fp32_dense", row, historical)["l2_matrices"] == [("fold", 3, 128), ("terminal", 4, 128)]
    # a chunk count is at least one
    rejects("fp32_dense", altered(row, "chunks=1@0", "chunks=0@0"), historical, "no positive chunk count")

    # every level is reconciled with its artifact row
    rejects("fp32_dense", altered(row, "in=1048576", "in=1048575"), historical,
            "in=1048575, but its artifact row has 1048576")
    rejects("fp32_dense", (row[0], fixture(historical, 4, trace, trace_terminal, prefix=True)[1]),
            historical, "1 group records, but its artifact row has 2 groups")
    rejects("fp32_dense", (row[0], fixture(historical, 4, [], trace_terminal)[1]), historical,
            "the policy has 4 levels, its artifact row has 2")
    rejects("fp32_dense", (row[0], {"root": {}, "recursive_folds": [], "terminal": {}}), historical,
            "malformed artifact row")

    # transition, steps 2 and 3: collapsed widths, `rho`, methods as before
    for step in (2, 3):
        rules = rules_for("transition", step)
        row = fixture(rules, 4, trace, trace_terminal)
        result = census("fp32_dense", row, rules)
        assert result["packing_folds"] == 2 and result["trace_records"] == 3
        rejects("fp32_dense", altered(row, "partial=64", "partial=256"), rules, "partial=256")
        rejects("fp32_dense", altered(row, "rho=16", "h=4"), rules, "unknown field h")
        rejects("fp32_dense", fixture(rules, 4, reduced_pack, trace_terminal), rules,
                "reduced evaluation without ET")
        rejects("fp32_dense", altered(row, "method=ET", "method=PACK"), rules, "terminal method PACK")
        rejects("fp32_dense", altered(row, "T[method=ET,", "T[method=ET,s=-,"), rules, "unknown field s")
    # the wider admission: s = 128 at d_A = 128 with k = 4 needs step 3
    step2, step3 = rules_for("transition", 2), rules_for("transition", 3)
    row = fixture(step3, 4, trace, trace_terminal, head=(128, 128))
    assert "witness=PACK,s=128,rho=1,partial=128,quotient=128,src=canonical,dA=128,sec=Linf;pre0" in row[0]
    assert census("fp32_dense", row, step3)["packing_folds"] == 2
    rejects("fp32_dense", row, step2, "k s=512 does not divide dA=128")

    # transition, step 4: a reduced packing fold and an L2 packing fold
    step4 = rules_for("transition", 4)
    row = fixture(step4, 4, reduced_pack, trace_terminal)
    result = census("fp32_dense", row, step4)
    assert result["packing_folds"] == 4 and result["reduced_packing_folds"] == 2
    assert result["l2_packing_folds"] == 1 and result["eor_nonterminal"] == 0
    assert result["trace_records"] == 1
    assert census("fp32_dense", fixture(step4, 4, trace, trace_terminal), step4)
    rejects("fp32_dense", altered(row, "partial=128,quotient=0", "partial=128,quotient=128"), step4,
            "quotient=128, expected 0")
    rejects("fp32_dense", altered(row, "src=canonical,dA=128,sec=Linf", "src=tensor-k4,dA=128,sec=Linf"),
            step4, "its consumer reads canonical")
    rejects("fp32_dense", altered(row, "eor=0,in=262144", "eor=624,in=262144"), step4, "eor=624, expected 0")
    rejects(
        "fp32_dense",
        fixture(step4, 4, [later_level("PACK", 128, "L2"), later_level("PACK", 64, "L2")], trace_terminal),
        step4, "L2 route needs level 3",
    )
    rejects("fp32_dense", altered(row, "dA=1024,sec=Linf;pre0", "dA=1024,sec=L2;pre0"), step4,
            "L2 route needs level 3")
    rejects("fp32_dense", altered(row, "s=64,rho=2,partial=64,quotient=0,src=canonical,dA=128,sec=L2",
                                  "s=256,rho=1,partial=256,quotient=0,src=canonical,dA=256,sec=L2"),
            step4, "no certified L2 challenge family at dimension 256")
    rejects("fp32_dense", altered(row, "method=ET", "method=PACK"), step4, "terminal method PACK")
    rejects(
        "fp32_dense",
        fixture(step4, 4, [later_level("PACK", 128), later_level("PACK", 64, "L2", log_basis=2)],
                trace_terminal),
        step4, "fold basis of at least 8, found 4",
    )
    # a packing level with no chunk
    rejects("fp32_dense", altered(row, "chunks=1@0", "chunks=0@0"), step4, "no positive chunk count")

    # transition, step 5: an equal-dimension packing terminal, and s < d_A
    step5 = rules_for("transition", 5)
    row = fixture(step5, 4, reduced_pack, ("PACK", 128, "L2"))
    result = census("fp32_dense", row, step5)
    assert result["packing_terminal"] == 1 and result["terminal_s"] == 128
    assert result["trace_records"] == 0 and result["eor_terminal"] == 0
    result = census("fp32_dense", fixture(step5, 4, reduced_pack, ("PACK", 64, "L2")), step5)
    assert result["terminal_s"] == 64
    result = census("fp32_dense", fixture(step5, 4, trace, trace_terminal), step5)
    assert result["packing_terminal"] == 0 and result["trace_records"] == 3
    rejects("fp32_dense", altered(row, "method=PACK,s=128,", "method=PACK,"), step5, "missing field s")
    rejects("fp32_dense", altered(row, "method=PACK,s=128,", "method=PACK,s=-,"), step5, "s=- is not a number")
    rejects("fp32_dense", altered(row, "method=PACK,s=128,", "method=PACK,s=256,"), step5,
            "s=256 does not divide dA=128")
    rejects("fp32_dense", altered(row, "method=PACK,s=128,src=canonical", "method=PACK,s=128,src=tensor-k4"),
            step5, "its consumer reads canonical")
    rejects("fp32_dense", altered(row, "eor=0,input", "eor=560,input"), step5, "eor=560, expected 0")
    rejects("fp32_dense", altered(row, "method=PACK,s=128,", "method=ET,s=128,"), step5,
            "EvaluationTrace terminal has s=128")
    # A packing terminal on the L2 route that follows only levels 0 and 1 has
    # terminal level 2. The same terminal on the Linf route is permitted.
    rejects("fp32_dense", fixture(step5, 4, [], ("PACK", 64, "L2")), step5, "L2 route needs level 3")
    assert census("fp32_dense", fixture(step5, 4, [], ("PACK", 64, "Linf")), step5)["packing_terminal"] == 1
    rejects("fp32_dense", fixture(step5, 4, reduced_pack, ("PACK", 64, "L2"), terminal_log_basis=2),
            step5, "fold basis of at least 8, found 4")

    # final: packing everywhere, no source or reduction fields
    final = rules_for("final")
    row = fixture(final, 2, reduced_pack, ("PACK", 128, "L2"), prefix=True)
    result = census("fp64_dense", row, final)
    assert result["packing_folds"] == 4 and result["trace_records"] == 0 and result["packing_terminal"] == 1
    assert census("fp128_dense", fixture(final, 1, reduced_pack, ("PACK", 64, "Linf")), final)
    rejects("fp64_dense", altered(row, "method=PACK", "method=ET"), final, "terminal method ET")
    rejects("fp64_dense", altered(row, "partial=128,quotient=0,", "partial=128,quotient=0,src=canonical,"),
            final, "unknown field src")
    rejects("fp64_dense", altered(row, "cqrm=0,in=262144", "cqrm=0,eor=0,in=262144"), final, "unknown field eor")
    rejects("fp64_dense", altered(row, "T[method=PACK,s=128,", "T[method=PACK,s=128,eor=0,"), final,
            "unknown field eor")
    rejects("fp64_dense", altered(row, "witness=PACK,s=128,rho=1,partial=128,quotient=0",
                                  "witness=ET,s=-,rho=-,partial=-,quotient=-"),
            final, "EvaluationTrace record in final mode")
    rejects("fp64_dense", altered(row, "witness=PACK,s=64,rho=2,partial=64,quotient=0,dA=128,sec=L2",
                                  "witness=PACK,s=64,rho=2,partial=64,quotient=0,dA=128"),
            final, "missing field sec")
    rejects("fp64_dense", altered(row, "T[method=PACK,s=128,", "T[method=PACK,"), final, "missing field s")
    rejects("fp64_dense", fixture(final, 2, [], ("PACK", 64, "L2")), final, "L2 route needs level 3")
    rejects("fp64_dense", altered(row, "chunks=1@0", "chunks=0@0"), final, "no positive chunk count")
    # a mode refuses a catalog in another mode's format
    rejects("fp64_dense", row, historical, "missing field eor")
    rejects("fp32_dense", fixture(historical, 4, trace, trace_terminal), final, "unknown field")

    # Every policy record is compared with its artifact group. `row4` has
    # packing folds at levels 0 to 3 (level 2 on the Linf route, level 3 on
    # the L2 route, both with reduced evaluation) and an `EvaluationTrace`
    # terminal on the L2 route.
    tensor = {"TensorSubfieldProjection": {"extension_degree": 4}}
    row4 = fixture(step4, 4, reduced_pack, trace_terminal)
    for edit, fragment in (
        (set_method(2, "ET"), "L2 witness: method=PACK, but its artifact row has ET"),
        (set_method(2, "PACK", 64), "L2 witness: s=128, but its artifact row has 64"),
        (set_matrix(2, "Linf", 256), "L2 witness: dA=128, but its artifact row has 256"),
        (set_matrix(2, "L2", 128), "L2 witness: sec=Linf, but its artifact row has L2"),
        (set_matrix(3, "Linf", 128), "L3 witness: sec=L2, but its artifact row has Linf"),
        (set_param(2, "ring_relation_mode", "QuotientLift"),
         "L2: rel=reduced-evaluation, but its artifact row has quotient"),
        (set_param(2, "source_encoding", tensor),
         "L2 witness: src=canonical, but its artifact row has tensor-k4"),
        (set_method(0, "ET", index=0), "L0 pre0: method=PACK, but its artifact row has ET"),
        (set_matrix(0, "Linf", 512, index=0), "L0 pre0: dA=1024, but its artifact row has 512"),
        (set_param(2, "ring_relation_mode", "Other"), "unknown relation mode in the artifact"),
        (set_param(2, "ring_relation_mode", None), "malformed artifact row"),
        (set_param(2, "source_encoding", "Other"), "unknown source encoding in the artifact"),
        (set_param(2, "source_encoding", None), "malformed artifact row"),
        (set_terminal("opening_method", "EvaluationTrace"),
         "the artifact terminal carries opening_method before step 5"),
        (set_terminal("inner", {"matrix": artifact_matrix("Linf", 128)}),
         "T: sec=L2, but its artifact row has Linf"),
        (set_terminal("inner", {"matrix": artifact_matrix("L2", 64)}),
         "T: dA=128, but its artifact row has 64"),
        (set_terminal("inner", {"matrix": {"security_route": "Other"}}),
         "unknown security route in the artifact"),
    ):
        rejects("fp32_dense", edited(row4, edit), step4, fragment)

    def unknown_method(schedule):
        entry = artifact_params(schedule, 2)["groups"]["entries"][-1]
        entry["opening"]["opening_method"] = {"Other": {"challenge_subring_dimension": 128}}

    rejects("fp32_dense", edited(row4, unknown_method), step4, "unknown opening method in the artifact")
    # a setup prefix is compared with the preceding group of its level
    prefixed = fixture(step4, 4, reduced_pack, trace_terminal, prefix=True)
    assert census("fp32_dense", prefixed, step4)
    rejects("fp32_dense", edited(prefixed, set_method(1, "PACK", 128, index=0)), step4,
            "L1 prefix: s=64, but its artifact row has 128")
    rejects("fp32_dense", edited(prefixed, set_method(1, "ET", index=0)), step4,
            "L1 prefix: method=PACK, but its artifact row has ET")

    # The terminal's method is read from the artifact from step 5. `row5`
    # reports packing at every level and a packing terminal with s = d_A.
    row5 = fixture(step5, 4, reduced_pack, ("PACK", 128, "L2"))
    trace5 = fixture(step5, 4, trace, trace_terminal)
    rejects("fp32_dense", edited(row5, set_terminal("opening_method", "EvaluationTrace")), step5,
            "T: method=PACK, but its artifact row has ET")
    rejects("fp32_dense", edited(row5, set_terminal("opening_method", artifact_method_value("PACK", 64))),
            step5, "T: s=128, but its artifact row has 64")
    rejects("fp32_dense", edited(trace5, set_terminal("opening_method", artifact_method_value("PACK", 128))),
            step5, "T: method=ET, but its artifact row has PACK")
    rejects("fp32_dense", edited(row5, set_terminal("opening_method", None)), step5,
            "malformed artifact row")
    # a policy that reports packing while its schedule keeps the
    # `EvaluationTrace` folds and terminal
    rejects("fp32_dense", (row5[0], trace5[1]), step5, "L2 witness: method=PACK, but its artifact row has ET")
    # and the step-6 precondition does not pass on such a row
    catalog_rejects(
        *catalog(step5, [("fp32_dense", "final=20:1;precommitted=",
                          edited(row5, set_terminal("opening_method", "EvaluationTrace")))]),
        step5, "T: method=PACK, but its artifact row has ET", packing_only=True,
    )
    catalog_rejects(
        *catalog(step5, [("fp32_dense", "final=20:1;precommitted=", (row5[0], trace5[1]))]),
        step5, "L2 witness: method=PACK, but its artifact row has ET", packing_only=True,
    )

    # Final mode: no artifact level carries a source encoding, and no
    # artifact group or terminal names `EvaluationTrace`.
    rejects("fp64_dense", edited(row, set_param(2, "source_encoding", "CanonicalCoefficientTable")), final,
            "the artifact carries source_encoding in final mode")
    rejects("fp64_dense", edited(row, set_method(3, "ET")), final,
            "L3 witness: method=PACK, but its artifact row has ET")
    rejects("fp64_dense", edited(row, set_method(1, "ET", index=0)), final,
            "L1 prefix: method=PACK, but its artifact row has ET")
    rejects("fp64_dense", edited(row, set_terminal("opening_method", "EvaluationTrace")), final,
            "T: method=PACK, but its artifact row has ET")

    # Polynomial counts. The claim count of a level is the sum of the
    # serialized counts of all its groups. A root witness group can hold
    # several polynomials. A recursive witness group holds one. An L2
    # record whose sole group stores two polynomials is therefore rejected
    # in every mode, for an `EvaluationTrace` fold and for a packing fold.
    key = "final=20:1;precommitted="
    try:
        check_l2(3, 1, 1, 2, 16, 64, "x")
    except PolicyError as error:
        assert "one claim" in str(error), str(error)
    else:
        raise AssertionError("check_l2 accepted two claims")
    check_l2(3, 1, 1, 1, 16, 64, "x")
    two = "a recursive witness group has 2 polynomials, expected 1"
    for rules in (historical, by_mode_step(2), by_mode_step(4), by_mode_step(5)):
        trace_row = fixture(rules, 4, trace, trace_terminal)
        plain = census("fp32_dense", trace_row, rules)
        facts, _ = schedule_facts(trace_row[1], rules, "x")
        assert [level["claims"] for level in facts] == [2, 1, 1, 1]
        # positive: a root witness group with two or four polynomials
        for count in (2, 4):
            wide_root = edited(trace_row, set_polynomials(0, count))
            facts, _ = schedule_facts(wide_root[1], rules, "x")
            assert [level["claims"] for level in facts] == [1 + count, 1, 1, 1]
            result = census("fp32_dense", wide_root, rules)
            assert result["witness_polynomials"] == [count, 1, 1, 1]
            assert dict(result, witness_polynomials=None) == dict(plain, witness_polynomials=None)
            assert run_checks(*catalog(rules, [("fp32_dense", key, wide_root)]), rules)
        # negative: the sole witness group of the level-3 L2 trace fold
        bad = edited(trace_row, set_polynomials(3, 2))
        rejects("fp32_dense", bad, rules, "L3: " + two)
        catalog_rejects(*catalog(rules, [("fp32_dense", key, bad)]), rules, "L3: " + two)
        # a recursive witness group on the Linf route is a singleton too
        rejects("fp32_dense", edited(trace_row, set_polynomials(2, 2)), rules, "L2: " + two)
        rejects("fp32_dense", edited(trace_row, set_polynomials(1, 4)), rules,
                "L1: a recursive witness group has 4 polynomials")
        for count in (0, -1, True, "2", None):
            rejects("fp32_dense", edited(trace_row, set_polynomials(0, count)), rules,
                    "is not a positive integer")
        rejects("fp32_dense", edited(trace_row, set_polynomials(0, 0, index=0)), rules,
                "L0: polynomial count 0 is not a positive integer")
    # negative: the sole witness group of the level-3 L2 packing fold, in
    # step-5 `--packing-only` mode and in final mode
    for rules, k, family in ((by_mode_step(4), 4, "fp32_dense"), (by_mode_step(5), 4, "fp32_dense"),
                             (rules_for("final"), 2, "fp64_dense")):
        terminal = ("PACK", 128, "L2") if "PACK" in rules.terminal_methods else trace_terminal
        pack_row = fixture(rules, k, reduced_pack, terminal)
        assert census(family, pack_row, rules)["l2_packing_folds"] == 1
        bad = edited(pack_row, set_polynomials(3, 2))
        rejects(family, bad, rules, "L3: " + two)
        records, artifacts = catalog(rules, [(family, key, bad)])
        catalog_rejects(records, artifacts, rules, "L3: " + two)
        if rules.step == 5:
            catalog_rejects(records, artifacts, rules, "L3: " + two, packing_only=True)
            good = catalog(rules, [(family, key, pack_row)])
            assert run_checks(*good, rules, packing_only=True)
        wide_root = edited(pack_row, set_polynomials(0, 4))
        result = census(family, wide_root, rules)
        assert result["witness_polynomials"] == [4, 1, 1, 1]
        assert dict(result, witness_polynomials=None) == dict(
            census(family, pack_row, rules), witness_polynomials=None
        )

    # `--l2-dimensions`: counts by profile, kind, and dimension, and the
    # folds at a dimension other than the most common one of their profile
    report = l2_dimension_report([
        {"profile": "fp64", "family": "fp64_dense", "logical_key": "a",
         "l2_matrices": [("fold", 3, 64), ("fold", 4, 64), ("terminal", 5, 64)]},
        {"profile": "fp64", "family": "fp64_dense_recursive", "logical_key": "b",
         "l2_matrices": [("fold", 3, 128), ("terminal", 4, 64)]},
        {"profile": "fp32", "family": "fp32_dense", "logical_key": "c", "l2_matrices": []},
    ])
    assert report[2:5] == ["fp64\tfold\t64\t2", "fp64\tfold\t128\t1", "fp64\tterminal\t64\t2"]
    assert report[-1] == "fp64_dense_recursive\tb\tL3\tdA=128"
    assert l2_dimension_report([])[-1] == "none"
    report = witness_polynomial_report([
        {"profile": "fp128", "witness_polynomials": [2, 1, 1]},
        {"profile": "fp128", "witness_polynomials": [4, 1]},
        {"profile": "fp32", "witness_polynomials": [1, 1]},
    ])
    assert report[2:] == [
        "fp32\troot\t1\t1", "fp32\trecursive\t1\t1",
        "fp128\troot\t2\t1", "fp128\troot\t4\t1", "fp128\trecursive\t1\t3",
    ]

    # Whole catalogs. Two rows of one family with different level counts
    # check the join: pairing them in catalog order would mismatch.
    def entries(rules):
        return [
            ("fp32_dense", "final=20:1;precommitted=", fixture(rules, 4, trace, trace_terminal)),
            ("fp32_dense", "final=18:1;precommitted=", fixture(rules, 4, [], ("ET", None, "Linf"))),
            ("fp64_dense", "final=20:1;precommitted=", fixture(rules, 2, trace, trace_terminal)),
        ]

    records, artifacts = catalog(historical, entries(historical))
    rows = run_checks(records, artifacts, historical)
    assert [row["folds"] for row in rows] == [4, 2, 4]
    assert [row["logical_key"] for row in rows] == [record["logical_key"] for record in records]
    catalog_rejects([], artifacts, historical, "the catalog has no rows")
    catalog_rejects(records + [dict(records[0])], artifacts, historical, "repeated logical key")
    catalog_rejects(records[:2], artifacts, historical, "fp64_dense: the family has no catalog row")
    catalog_rejects(records, {"fp32_dense": artifacts["fp32_dense"]}, historical,
                    "fp64_dense: the family has no artifact")
    catalog_rejects(records[1:], artifacts, historical, "1 catalog rows, but 2 artifact rows")
    catalog_rejects([dict(records[0], fold_levels="4"), *records[1:]], artifacts, historical,
                    "fold_levels=4, but the policy has 4 levels and a terminal")
    catalog_rejects([records[0], dict(records[1], row_digest=records[0]["row_digest"]), records[2]],
                    artifacts, historical, "repeated row digest")
    catalog_rejects([dict(records[0], logical_key=""), *records[1:]], artifacts, historical,
                    "empty family or logical key")
    # catalog order in place of digest order pairs the rows wrongly
    swapped = dict(artifacts, fp32_dense=dict(artifacts["fp32_dense"],
                                              rows=artifacts["fp32_dense"]["rows"][::-1]))
    catalog_rejects(records, swapped, historical, "levels, its artifact row has")

    # The artifact epoch tells the steps apart. A valid step-2 catalog has
    # the format of steps 3 and 4 as well, and both reject it.
    by_step = {step: rules_for("transition", step) for step in (2, 3, 4, 5)}
    for step, rules in by_step.items():
        records, artifacts = catalog(rules, entries(rules))
        assert len(run_checks(records, artifacts, rules)) == 3
        for other, other_rules in by_step.items():
            if other != step:
                catalog_rejects(records, artifacts, other_rules,
                                f"artifact protocol_epoch {step + 5}, but step {other} has epoch {other + 5}")
    records, artifacts = catalog(by_step[2], entries(by_step[2]))
    catalog_rejects(records, artifacts, by_step[3], "artifact protocol_epoch 7, but step 3 has epoch 8")
    catalog_rejects(records, artifacts, by_step[4], "artifact protocol_epoch 7, but step 4 has epoch 9")
    records, artifacts = catalog(final, [("fp64_dense", "final=20:1;precommitted=", row)])
    assert run_checks(records, artifacts, final)
    stale_epoch = {"fp64_dense": dict(artifacts["fp64_dense"], protocol_epoch=10)}
    catalog_rejects(records, stale_epoch, final, "artifact protocol_epoch 10, but step 6 has epoch 11")

    # `--packing-only`: the step-6 precondition and its exception list
    packing = fixture(step5, 4, reduced_pack, ("PACK", 128, "L2"))
    records, artifacts = catalog(step5, [
        ("fp32_dense", "final=20:1;precommitted=", packing),
        ("fp32_dense", "final=21:1;precommitted=", fixture(step5, 4, trace, trace_terminal)),
    ])
    exception = {
        "family": "fp32_dense", "logical_key": "final=21:1;precommitted=",
        "step5_proof_bytes": "70000", "forced_packing_proof_bytes": "70400",
        "decision": "maintainer decision recorded in the step-6 pull request",
    }
    assert len(run_checks(records, artifacts, step5)) == 2
    catalog_rejects(records, artifacts, step5,
                    "1 rows still select EvaluationTrace and are not approved exceptions",
                    packing_only=True)
    assert run_checks(records, artifacts, step5, True, [exception])
    catalog_rejects(records, artifacts, step5, "step5_proof_bytes=70001, but the catalog has 70000",
                    packing_only=True, exceptions=[dict(exception, step5_proof_bytes="70001")])
    catalog_rejects(records, artifacts, step5, "no recorded decision",
                    packing_only=True, exceptions=[dict(exception, decision=" ")])
    catalog_rejects(records, artifacts, step5, "forced_packing_proof_bytes is not a number",
                    packing_only=True, exceptions=[dict(exception, forced_packing_proof_bytes="-")])
    catalog_rejects(records, artifacts, step5, "exception list repeats",
                    packing_only=True, exceptions=[exception, dict(exception)])
    catalog_rejects(records, artifacts, step5, "no such row with an EvaluationTrace record",
                    packing_only=True,
                    exceptions=[exception, dict(exception, logical_key="final=20:1;precommitted=")])
    catalog_rejects(records, artifacts, step5, "no such row with an EvaluationTrace record",
                    packing_only=True,
                    exceptions=[exception, dict(exception, logical_key="final=22:1;precommitted=")])
    all_packing = catalog(step5, [("fp32_dense", "final=20:1;precommitted=", packing)])
    assert run_checks(*all_packing, step5, True)
    catalog_rejects(*all_packing, step5, "no such row with an EvaluationTrace record",
                    packing_only=True, exceptions=[exception])
    # a catalog with a header and no row does not pass
    catalog_rejects([], all_packing[1], step5, "the catalog has no rows", packing_only=True)
    catalog_rejects([], {}, step5, "the catalog has no rows", packing_only=True)

    # final mode with the exception list: the step-6 catalog has the size the
    # entry predicted for a packing-only schedule
    final_catalog = catalog(final, [("fp64_dense", "final=20:1;precommitted=", row)])
    approved = dict(exception, family="fp64_dense", logical_key="final=20:1;precommitted=",
                    forced_packing_proof_bytes="70000")
    assert run_checks(*final_catalog, final, False, [approved])
    catalog_rejects(*final_catalog, final,
                    "forced_packing_proof_bytes=70400, but the catalog has 70000",
                    exceptions=[dict(approved, forced_packing_proof_bytes="70400")])
    catalog_rejects(*final_catalog, final, "the catalog has no such row",
                    exceptions=[dict(approved, logical_key="final=22:1;precommitted=")])
    catalog_rejects(*final_catalog, final, "exception list repeats",
                    exceptions=[approved, dict(approved)])

    # the exception list on disk: its header, a row, and the checked-in file
    header = "\t".join(EXCEPTION_COLUMNS) + "\n"
    line = "\t".join(exception[column] for column in EXCEPTION_COLUMNS) + "\n"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "exceptions.tsv"
        path.write_text(header + line)
        assert load_exceptions(path) == [exception]
        assert run_checks(records, artifacts, step5, True, load_exceptions(path))
        for text, fragment in (
            (header.replace("decision", "reason") + line, "the columns are not"),
            (header + line.rsplit("\t", 1)[0] + "\n", "does not have five columns"),
            (header + line.rstrip("\n") + "\textra\n", "does not have five columns"),
        ):
            path.write_text(text)
            try:
                load_exceptions(path)
            except PolicyError as error:
                assert fragment in str(error), (fragment, str(error))
            else:
                raise AssertionError(f"accepted an exception list that should fail with {fragment!r}")
    checked_in = Path(__file__).with_name("step6-exceptions.tsv")
    for entry in load_exceptions(checked_in):
        assert entry["decision"].strip(), entry
    print("self-test passed")


def run_checks(records, artifacts, rules, packing_only=False, exceptions=()):
    """Everything a run checks: the catalog against its artifacts and, with
    `packing_only`, the step-6 precondition. Without `packing_only`, a
    nonempty exception list is checked against the final catalog. Returns one
    census per row."""
    rows = check_catalog(records, artifacts, rules)
    if packing_only:
        check_packing_only(rows, exceptions)
    elif exceptions:
        check_forced_packing(rows, exceptions)
    return rows


CATALOG_COLUMNS = ("family", "logical_key", "proof_bytes", "fold_levels", "row_digest", "policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", default="artifacts/schedule-catalog.tsv")
    parser.add_argument("--schedules", default="artifacts/schedules",
                        help="directory of the `.aks` artifacts that the catalog describes")
    parser.add_argument("--mode", choices=("historical", "transition", "final"), default="historical")
    parser.add_argument("--step", type=int, help="transition mode: the step the catalog was made at")
    parser.add_argument("--packing-only", action="store_true",
                        help="transition mode: fail on an EvaluationTrace record outside --exceptions")
    parser.add_argument("--exceptions",
                        help="TSV of the rows approved to keep EvaluationTrace: with --packing-only "
                             "the rows that may; in final mode their predicted sizes are checked")
    parser.add_argument("--rows", action="store_true", help="print one line per row")
    parser.add_argument("--grinding-entries", action="store_true",
                        help="historical mode: count the grinding entries removed and added")
    parser.add_argument("--l2-dimensions", action="store_true",
                        help="count the A matrices on the L2 route by profile, kind, and dimension")
    parser.add_argument("--witness-polynomials", action="store_true",
                        help="count the witness groups by profile, kind, and polynomial count")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        rules = rules_for(args.mode, args.step)
        if args.packing_only and args.mode != "transition":
            raise PolicyError("--packing-only applies to transition mode only")
        if args.exceptions and not (args.packing_only or args.mode == "final"):
            raise PolicyError("--exceptions applies with --packing-only or with --mode final only")
        if args.grinding_entries and args.mode != "historical":
            raise PolicyError("--grinding-entries applies to historical mode only")
        with Path(args.catalog).open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            absent = [column for column in CATALOG_COLUMNS if column not in (reader.fieldnames or ())]
            if absent:
                raise PolicyError(f"{args.catalog}: no {absent[0]} column")
            records = list(reader)
        if any(None in record.values() or None in record for record in records):
            raise PolicyError(f"{args.catalog}: a row does not have the header's columns")
        exceptions = load_exceptions(args.exceptions) if args.exceptions else []
        rows = run_checks(records, load_artifacts(args.schedules), rules, args.packing_only, exceptions)
    except PolicyError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.l2_dimensions:
        print("\n".join(l2_dimension_report(rows)))
        return 0

    if args.witness_polynomials:
        print("\n".join(witness_polynomial_report(rows)))
        return 0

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
