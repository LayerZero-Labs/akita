#!/usr/bin/env python3
"""File inventory and identifier check for step 6 of the spec, which removes
`EvaluationTrace`, the tensor source encoding, and the extension opening
reduction.

Default mode: the inventory. It lists every file the removal deletes or
partly deletes, with its line count on the checked-out commit and its class:

  whole   a source file the removal deletes whole;
  test    a test, bench, or benchmark-support file the removal deletes whole;
  shared  a file that also holds code that stays. Its line count is an upper
          bound on what the removal takes from it.

It fails if a listed file is missing, or if a tracked file under `crates/`
whose path has one of the removed module names is not listed. Branches inside
other shared files (schedule validation, the grinding plan, proof-size
pricing, the planner) are not counted.

`--identifiers`: the removed names, matched as whole identifier components,
never as substrings. `eor` matches `eor_sites`, `append_eor`, and `EorPlan`,
and does not match `reordered`. It prints, per name, how many identifiers in
tracked Rust files contain it. `--check-removed` runs the same search and
fails if any is left; it is the check step 6 must pass.

Run from anywhere inside the repository:

    python3 specs/evidence/galois-collapsed-packing/removal_inventory.py
    python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --identifiers
    python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --check-removed
    python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --self-test
"""

import os
import re
import subprocess
import sys

INVENTORY = [
    ("whole", "crates/akita-cpu-backend/src/arithmetic/extension_opening_reduction.rs"),
    ("whole", "crates/akita-cpu-backend/src/opaque/eor.rs"),
    ("whole", "crates/akita-cpu-backend/src/opaque/eor_plans.rs"),
    ("whole", "crates/akita-cpu-backend/src/opaque/recursive/witness/tensor.rs"),
    ("whole", "crates/akita-prover/src/protocol/prove/opening_reduction.rs"),
    ("whole", "crates/akita-types/src/eor_sites.rs"),
    ("whole", "crates/akita-types/src/extension_opening_reduction.rs"),
    ("whole", "crates/akita-types/src/trace_weight/evaluation_trace.rs"),
    ("whole", "crates/akita-verifier/src/relation/evaluation_trace.rs"),
    ("whole", "crates/akita-verifier/src/stages/opening_claims/extension_claim.rs"),
    ("test", "crates/akita-cpu-backend/src/tests/extension_opening_reduction_tests.rs"),
    ("test", "crates/akita-pcs/tests/small_field_drivers/reduced_eor.rs"),
    ("test", "crates/akita-verifier/benches/evaluation_trace.rs"),
    ("test", "crates/akita-verifier/src/benchmark_support/evaluation_trace.rs"),
    ("shared", "crates/akita-cpu-backend/src/opaque/sumcheck/relation_range_image/evaluation_trace.rs"),
    ("shared", "crates/akita-cpu-backend/src/opaque/sumcheck/relation_range_image/evaluation_trace/tests.rs"),
]

# A path belongs to the removal when one of its components, without `.rs`,
# is one of these module names.
MODULE_NAME = re.compile(
    r"evaluation_trace|eor|eor_\w+|\w+_eor|extension_opening_reduction(_\w+)?"
    r"|opening_reduction|extension_claim|tensor"
)

# Removed names, as runs of lower-case identifier components.
REMOVED_NAMES = [
    "eor",
    "evaluation trace",
    "opening reduction",
    "extension opening",
    "extension claim",
    "source encoding",
    "tensor subfield",
    "tensor packed",
    "tensor opening",
    "pack tensor",
    "psi embed",
    "recover ring subfield",
    "ring multiplier opening",
    "opening family",
    "fold requires coefficient packing",
]

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
COMPONENT = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def components(identifier):
    """Lower-case components of a snake-case or camel-case identifier."""
    return [part.lower() for part in COMPONENT.findall(identifier)]


def removed_name(identifier):
    """The first removed name the identifier contains, or None."""
    parts = components(identifier)
    for name in REMOVED_NAMES:
        wanted = name.split()
        for start in range(len(parts) - len(wanted) + 1):
            if parts[start:start + len(wanted)] == wanted:
                return name
    return None


def is_removal_path(path):
    return any(
        MODULE_NAME.fullmatch(part[:-3] if part.endswith(".rs") else part)
        for part in path.split("/")
    )


def tracked(root, *patterns):
    out = subprocess.run(
        ["git", "-C", root, "ls-files", "--", *patterns],
        check=True, capture_output=True, text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def line_count(root, path):
    with open(os.path.join(root, path), "rb") as handle:
        return sum(1 for _ in handle)


def inventory(root):
    listed = {path for _, path in INVENTORY}
    unlisted = [path for path in tracked(root, "crates") if is_removal_path(path) and path not in listed]
    if unlisted:
        sys.exit("not in the inventory: " + ", ".join(unlisted))
    totals = {}
    print("class\tlines\tpath")
    for kind, path in INVENTORY:
        if not os.path.exists(os.path.join(root, path)):
            sys.exit(f"missing: {path}")
        lines = line_count(root, path)
        totals[kind] = totals.get(kind, 0) + lines
        print(f"{kind}\t{lines}\t{path}")
    print()
    for kind in ("whole", "test", "shared"):
        count = sum(1 for other, _ in INVENTORY if other == kind)
        print(f"{kind}: {count} files, {totals[kind]} lines")
    print(f"whole + test: {totals['whole'] + totals['test']} lines")
    print(f"all listed files: {sum(totals.values())} lines")


def identifier_census(root):
    """name -> (identifier occurrences, files, a few distinct identifiers)."""
    found = {name: [0, set(), set()] for name in REMOVED_NAMES}
    for path in tracked(root, "*.rs"):
        with open(os.path.join(root, path), encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        for identifier in IDENTIFIER.findall(text):
            name = removed_name(identifier)
            if name is not None:
                found[name][0] += 1
                found[name][1].add(path)
                found[name][2].add(identifier)
    return found


def identifiers(root, fail_if_present):
    found = identifier_census(root)
    print("name\toccurrences\tfiles\tdistinct_identifiers\texamples")
    for name in REMOVED_NAMES:
        occurrences, files, distinct = found[name]
        examples = ", ".join(sorted(distinct)[:4])
        print(f"{name}\t{occurrences}\t{len(files)}\t{len(distinct)}\t{examples}")
    left = sum(occurrences for occurrences, _, _ in found.values())
    if fail_if_present and left:
        sys.exit(f"{left} removed identifiers are still present")


def self_test():
    assert components("EvaluationTraceWeights") == ["evaluation", "trace", "weights"]
    assert components("append_eor") == ["append", "eor"]
    assert components("EORPlan") == ["eor", "plan"]
    assert components("pack_tensor_base_lift_i8_digits") == [
        "pack", "tensor", "base", "lift", "i", "8", "digits",
    ]
    # removed names
    for identifier, name in (
        ("eor_sites", "eor"),
        ("append_eor", "eor"),
        ("EorPlan", "eor"),
        ("EOR", "eor"),
        ("OpeningMethod", None),
        ("EvaluationTrace", "evaluation trace"),
        ("is_direct_evaluation_trace", "evaluation trace"),
        ("prove_extension_opening_reduction", "opening reduction"),
        ("ExtensionOpeningClaimBatch", "extension opening"),
        ("CommittedSourceEncoding", "source encoding"),
        ("TensorSubfieldProjection", "tensor subfield"),
        ("psi_embed", "psi embed"),
        ("tensor_packed_moments", "tensor packed"),
        ("RingMultiplierOpeningPoint", "ring multiplier opening"),
        ("fold_requires_coefficient_packing", "fold requires coefficient packing"),
    ):
        assert removed_name(identifier) == name, identifier
    # names that stay: no substring match
    for identifier in (
        "tape_rejects_missing_excess_and_reordered_advice",
        "reorder", "theorem", "PreparedTraceSource", "embed_subfield", "tensor_eq_table",
        "SubringCoefficientPacking", "source_moment", "encoding", "evaluation", "trace_weight",
        "OpeningClaimsLayout", "extension_degree",
    ):
        assert removed_name(identifier) is None, identifier
    # paths
    assert is_removal_path("crates/a/src/eor.rs")
    assert is_removal_path("crates/a/src/eor_plans.rs")
    assert is_removal_path("crates/a/tests/reduced_eor.rs")
    assert is_removal_path("crates/a/src/evaluation_trace/tests.rs")
    assert is_removal_path("crates/a/src/tests/extension_opening_reduction_tests.rs")
    assert is_removal_path("crates/a/src/witness/tensor.rs")
    assert not is_removal_path("crates/a/src/offset_eq/tensor_pair/mod.rs")
    assert not is_removal_path("crates/a/src/reorder.rs")
    assert not is_removal_path("crates/a/src/trace_weight/mod.rs")
    assert len({path for _, path in INVENTORY}) == len(INVENTORY)
    print("self-test ok")


def main():
    args = sys.argv[1:]
    if args == ["--self-test"]:
        self_test()
        return
    root = subprocess.run(
        ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--show-toplevel"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not args:
        inventory(root)
    elif args == ["--identifiers"]:
        identifiers(root, fail_if_present=False)
    elif args == ["--check-removed"]:
        identifiers(root, fail_if_present=True)
    else:
        sys.exit(f"unknown arguments: {' '.join(args)}")


if __name__ == "__main__":
    main()
