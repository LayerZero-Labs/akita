#!/usr/bin/env python3
"""Validate the vendored PCS bundle; full-source comparison is an offline option."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

FROZEN_SOURCES = {
    "security/instantiation/profile.json": "59440e7e11b9eb4a186dcc06565beb11e63014c7deee39aae4451f1bc9c96b37",
    "security/instantiation/descriptor.json": "337abe94b7c9dafbb813894cb9c2065b7de47f1b4f50ccec21da3a0b8cf1de5e",
}
PROJECTIONS = {"profile-pcs.json", "descriptor-pcs.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(bundle, source_root=None):
    manifest = json.loads((bundle / "manifest.json").read_text())
    require(manifest["schema_version"] == 1, "unknown bundle schema")
    require(manifest["production_admission"] is False and manifest["fallback_selected"] is False,
            "bundle cannot admit production or select a fallback")
    require(manifest["selected_classical_bits"] == 128 and manifest["minimum_quantum_lattice_bits"] == 169,
            "selected security policy changed")
    require({p: value["sha256"] for p, value in manifest["sources"].items()} == FROZEN_SOURCES,
            "frozen source identities changed")
    require(set(manifest["projections"]) == PROJECTIONS, "unexpected projection files")
    payloads = {}
    for name, recipe in manifest["projections"].items():
        raw = (bundle / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == recipe["sha256"], "projection digest mismatch: " + name)
        payloads[name] = json.loads(raw)
        if source_root is not None:
            source_path = recipe["source"]
            require(source_path in FROZEN_SOURCES, "unregistered source path")
            source_raw = (source_root / source_path).read_bytes()
            require(hashlib.sha256(source_raw).hexdigest() == FROZEN_SOURCES[source_path],
                    "full source digest mismatch: " + source_path)
            source = json.loads(source_raw)
            expected = {key: source[key] for key in recipe["top_level_keys"]}
            for key, children in recipe["nested_projections"].items():
                expected[key] = {child: source[key][child] for child in children}
            require(payloads[name] == expected, "projection differs from frozen source: " + name)
    profile = payloads["profile-pcs.json"]
    descriptor = payloads["descriptor-pcs.json"]
    roles = descriptor["backend_roles"]
    require(len(roles) == 601, "expected exactly 601 backend roles")
    require(all(isinstance(role, list) and len(role) == 8 for role in roles), "invalid backend role row")
    require(all(type(role[4]) is int and 0 <= role[4] <= 12 for role in roles), "invalid backend gate")
    require(all(int(role[6]) > 0 and int(role[7]) > 0 for role in roles), "invalid backend debit fraction")
    require([role[0] for role in roles] == list(range(601)), "backend role order changed")
    require(len({role[1] for role in roles}) == 601, "duplicate backend role identity")
    # Independent exact arithmetic, rather than trusting the ledger's precomputed Boolean.
    require(all(Fraction(int(role[6]), int(role[7])) / (1 << role[4]) <= Fraction(1, 1 << 130)
                for role in roles), "backend debit exceeds its protected-copy rho")
    pricing = profile["backend_physical_ledger"]
    require(pricing["physical_role_count"] == len(roles), "pricing role count disagrees")
    require(int(pricing["expected_total_gate_queries"]) == sum(1 << role[4] for role in roles),
            "protected-copy expected work disagrees")
    require(profile["upstream_pin"] == manifest["reviewed_akita_dev"], "reviewed Akita pin disagrees")
    require(descriptor["source_geometry"] == profile["geometry"], "source geometry disagrees")
    require(profile["geometry"]["N_carriers"] == 1 << 22 and profile["geometry"]["C_columns"] == 256
            and profile["geometry"]["word_bits"] == 128 and profile["geometry"]["prime_planes"] == 0,
            "fixed selected source geometry changed")
    require(descriptor["matrix_relations"] == profile["actual_matrix_inventory"], "matrix inventory disagrees")
    require(len(descriptor["matrix_relations"]) == 24, "expected all24 matrix inventory")
    require(descriptor["ordinary_folds"] == profile["ordinary_recursive_folds"], "ordinary fold tables disagree")
    require(descriptor["terminal"] == profile["terminal"], "terminal tables disagree")
    require(descriptor["setup"]["seed_hex"] == profile["setup_embedding"]["registered_seed_hex"],
            "registered setup seed disagrees")
    require(descriptor["fields"]["q"] == profile["root"]["q"] == 268433353, "root modulus disagrees")
    require(descriptor["copies"]["second_copy_gate_bits"] == profile["copy_policy"]["copy2_g"] == 0
            and profile["copy_policy"]["copy2_work_nonce_value"] == 0, "second-copy policy changed")
    return {"backend_roles": len(roles), "matrix_relations": 24,
            "protected_backend_queries": sum(1 << role[4] for role in roles),
            "full_source_comparison": source_root is not None, "production_admission": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path,
                        default=Path(__file__).resolve().parents[1] / "specs/magnetar-selected")
    parser.add_argument("--source-root", type=Path, help="Offline provenance audit only; never required by runtime")
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.bundle, args.source_root), sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, "selected bundle rejected: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
