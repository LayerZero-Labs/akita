"""Run the exact projection soundness certificates of akita-projection's pinned topologies."""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CERTIFICATE_ROOT = REPO_ROOT / "scripts" / "projection_certificates"
PLAN_RS = REPO_ROOT / "crates" / "akita-projection" / "src" / "plan.rs"


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(CERTIFICATE_ROOT / script), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )


class ProjectionCertificateTests(unittest.TestCase):
    def assert_passes(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("ALL CHECKS PASS", result.stdout)

    def test_fastbool_scalar_constant(self) -> None:
        self.assert_passes(run("scalar_bound.py"))

    def test_aerie_scalar_constant(self) -> None:
        # Aerie's Lemma A.3 states this pair.
        self.assert_passes(run("scalar_bound.py", "3", "21/40"))

    def test_scalar_constant_below_the_value_at_w_one(self) -> None:
        # h_t(1) = (1 + e^-t)/2 > 0.54054 at t = 25123/10000.
        result = run("scalar_bound.py", "25123/10000", "27/50")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("ALL CHECKS PASS", result.stdout)

    def test_pinned_topologies(self) -> None:
        result = run("topology_bound.py")
        self.assert_passes(result)
        self.assertEqual(result.stdout.count("FastBool's exponent reproduced: True"), 7)

    def test_tampered_topology_is_rejected(self) -> None:
        text = PLAN_RS.read_text()
        cases = {
            "grid exponent": ("rho_grid_exponent: 595,", "rho_grid_exponent: 610,"),
            "rho lower bound": (
                "rho_lb_num: 1_573_536_916_251_643_566_847,",
                "rho_lb_num: 1_573_536_916_251_643_566_848,",
            ),
        }
        for name, (old, new) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(len(re.findall(re.escape(old), text)), 1)
                tampered = Path(directory) / "plan.rs"
                tampered.write_text(text.replace(old, new))
                result = run("topology_bound.py", str(tampered))
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("ALL CHECKS PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
