"""Exercise dependency policies with a local Cargo stub and no real build."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = (
    "akita-error",
    "akita-projection",
    "akita-params",
    "akita-sis-estimator",
    "akita-verifier",
    "akita-types",
    "akita-prover",
    "akita-cpu-backend",
    "akita-config",
    "akita-schedules",
    "akita-planner",
    "akita-zk-common",
    "akita-zk-verifier",
    "akita-zk-prover",
    "akita-zk",
    # Last: the missing-package test drops it.
    "akita-setup",
)
# Packages whose dev-dependency edges the policy also checks.
DEV_EDGE_PACKAGES = ("akita-verifier", "akita-zk-common", "akita-zk-verifier")


class CrateDependencyTests(unittest.TestCase):
    def run_check(self, *args, packages=PACKAGES, metadata_status=0, output=None, tree=""):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            stub = Path(directory) / "cargo"
            stub.write_text("""#!/usr/bin/env bash
set -eu
case "$1" in
  metadata) echo "$METADATA"; exit "$METADATA_STATUS" ;;
  tree) echo "$@" >> "$TREE_LOG"; echo "$TREE" ;;
  *) exit 2 ;;
esac
""")
            stub.chmod(0o755)
            log = Path(directory) / "trees"
            log.touch()
            # A dependency with the same name is not a workspace package.
            metadata = {
                "packages": [
                    {
                        "name": name,
                        "features": {},
                        "dependencies": [{"name": "akita-setup"}],
                    }
                    for name in packages
                ]
            }
            result = subprocess.run(
                ["scripts/check-crate-deps.sh", *args],
                cwd=ROOT,
                env=dict(
                    os.environ,
                    PATH=directory + os.pathsep + os.environ["PATH"],
                    METADATA=json.dumps(metadata) if output is None else output,
                    METADATA_STATUS=str(metadata_status),
                    TREE_LOG=str(log),
                    TREE=tree,
                ),
                capture_output=True,
                text=True,
            )
            return result, log.read_text().splitlines()

    def test_aggregate_checks_both_graphs_for_every_package(self):
        result, trees = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        for package in PACKAGES:
            edges = "normal,dev" if package in DEV_EDGE_PACKAGES else "normal"
            command = f"tree -p {package} --edges {edges}"
            self.assertIn(command, trees)
            self.assertIn(command + " --all-features", trees)

    def test_metadata_failure_stops_with_or_without_output(self):
        for args in [(), ("akita-error",)]:
            for output in ["", None]:
                with self.subTest(args=args, output=output):
                    result, trees = self.run_check(*args, metadata_status=42, output=output)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(trees, [])

    def test_invalid_metadata_never_skips_a_policy(self):
        for output in ["", "{", '{"packages": {}}']:
            with self.subTest(output=output):
                result, trees = self.run_check("akita-error", output=output)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(trees, [])

    def test_missing_package_is_optional_only_when_explicit(self):
        result, _ = self.run_check(packages=PACKAGES[:-1])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("akita-setup", result.stderr)
        result, trees = self.run_check("akita-setup", packages=PACKAGES[:-1])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(trees, [])

    def test_projection_is_required_even_when_explicit(self):
        packages = tuple(name for name in PACKAGES if name != "akita-projection")
        result, trees = self.run_check("akita-projection", packages=packages)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("required package akita-projection is missing", result.stderr)
        self.assertEqual(trees, [])

    def test_explicit_policy_can_override_defaults(self):
        result, _ = self.run_check("akita-error", "custom-crate", tree="custom-crate v1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("forbidden dependency found in akita-error", result.stderr)

    def test_forbidden_dependency_fails_aggregate(self):
        result, _ = self.run_check(tree="akita-constant-time v1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("forbidden dependency found in akita-error", result.stderr)
