"""Run the exact projection soundness certificates of akita-projection's pinned topologies."""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CERTIFICATE_ROOT = REPO_ROOT / "scripts" / "projection_certificates"

# One topology in the format of plan.rs: FB 4g x (64, 64) with its tier table. At grid
# exponent 595 its rho_lb_num is floor(2^64 rho), so adding one breaks rho_lb <= rho. At
# exponent 610 the bound over all four groups is about 2^-85 under FastBool's scalar and
# 2^-53 under Aerie's, far above 2^-136.
FIXTURE = """
const FIXTURE_TIERS: &[HonestCapTier] = &[
    HonestCapTier {
        abort_bits: 40,
        moment_order: 41,
        mult_num: 22_372_835_684_455,
    },
];

pub const TOPOLOGY_FIXTURE: CertifiedTopology = CertifiedTopology {
    groups: 4,
    num_layers: 2,
    widths: [64, 64, 0],
    rho_grid_exponent: {exponent},
    rho_lb_num: {rho_lb_num},
    honest_tiers: FIXTURE_TIERS,
};
"""
FIXTURE_EXPONENT = 595
FIXTURE_RHO_LB_NUM = 1_573_536_916_251_643_566_847


def run(script: str, *args: str, optimize: bool = False) -> subprocess.CompletedProcess:
    flags = ["-I", "-O"] if optimize else ["-I"]
    return subprocess.run(
        [sys.executable, *flags, str(CERTIFICATE_ROOT / script), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )


def fixture(exponent: int, rho_lb_num: int) -> str:
    return FIXTURE.replace("{exponent}", str(exponent)).replace("{rho_lb_num}", str(rho_lb_num))


class ProjectionCertificateTests(unittest.TestCase):
    def assert_passes(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("ALL CHECKS PASS", result.stdout)

    def assert_fails(self, result: subprocess.CompletedProcess, reason: str) -> None:
        self.assertEqual(result.returncode, 1, msg=result.stderr)
        self.assertNotIn("ALL CHECKS PASS", result.stdout)
        self.assertIn(reason, result.stderr)

    def test_fastbool_scalar_constant(self) -> None:
        self.assert_passes(run("scalar_bound.py"))

    def test_aerie_scalar_constant(self) -> None:
        # Aerie's Lemma A.3 states this pair.
        self.assert_passes(run("scalar_bound.py", "3", "21/40"))

    def test_scalar_constant_below_the_value_at_w_one(self) -> None:
        # h_t(1) = (1 + e^-t)/2 > 0.54054 at t = 25123/10000.
        for optimize in (False, True):
            with self.subTest(optimize=optimize):
                result = run("scalar_bound.py", "25123/10000", "27/50", optimize=optimize)
                self.assert_fails(result, "is not below K")

    def test_pinned_topologies(self) -> None:
        result = run("topology_bound.py")
        self.assert_passes(result)
        self.assertEqual(result.stdout.count("FastBool's exponent reproduced: True"), 7)
        # With the collapse term, FastBool's scalar misses 2^-136 at exactly the primaries
        # (specs/projected-l2-norm-check-proofs.md, §1.3 and §1.4).
        uncertified = re.findall(
            r"^(TOPOLOGY_\w+):.*\n.*\n    K = 681/1250, t = 25123/10000: .*\(not certified\)$",
            result.stdout,
            re.M,
        )
        self.assertEqual(uncertified, ["TOPOLOGY_3L_4X_43_43_40", "TOPOLOGY_2L_4X_43_40"])

    def test_uncertified_topology_is_rejected(self) -> None:
        cases = {
            "rho_lb exceeds rho": (FIXTURE_EXPONENT, FIXTURE_RHO_LB_NUM + 1),
            "no scalar certifies": (610, FIXTURE_RHO_LB_NUM),
        }
        for reason, (exponent, rho_lb_num) in cases.items():
            for optimize in (False, True):
                with self.subTest(reason, optimize=optimize), tempfile.TemporaryDirectory() as tmp:
                    plan_rs = Path(tmp) / "plan.rs"
                    plan_rs.write_text(fixture(exponent, rho_lb_num))
                    result = run("topology_bound.py", str(plan_rs), optimize=optimize)
                    self.assert_fails(result, reason)


if __name__ == "__main__":
    unittest.main()
