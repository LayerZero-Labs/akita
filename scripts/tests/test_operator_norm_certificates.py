"""Run the bundled exact operator-norm accepted-support certificates."""

import json
import re
import subprocess
import sys
import unittest
from fractions import Fraction as F
from math import comb
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CERTIFICATE_ROOT = REPO_ROOT / "scripts" / "operator_norm"


class OperatorNormCertificateTests(unittest.TestCase):
    def run_checker(self, dimension: str, certificate: str) -> None:
        directory = CERTIFICATE_ROOT / dimension
        result = subprocess.run(
            [sys.executable, "check_cert.py", certificate],
            cwd=directory,
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("ALL CHECKS PASS", result.stdout)

    def test_d64_certificate(self) -> None:
        self.run_checker("d64", "cert_d64_a31_b11_gamma18.json")

    def test_d128_certificate(self) -> None:
        self.run_checker("d128", "cert_d128_w31_gamma13.json")


def rust_table(path: Path, name: str) -> list:
    """The `(pool, bound)` rows of one generated Rust pool-exhaustion table."""
    text = path.read_text(encoding="utf-8")
    header = f"const {name}: PoolExhaustionTable = PoolExhaustionTable(&["
    block = text.split(header, 1)[1].split("]);", 1)[0]
    return [(int(pool), int(bound)) for pool, bound in re.findall(r"\((\d+), (\d+)\)", block)]


class PoolExhaustionTableTests(unittest.TestCase):
    def test_generated_tables_are_current(self) -> None:
        result = subprocess.run(
            [sys.executable, str(CERTIFICATE_ROOT / "pool_exhaustion_tables.py"), "--check"],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_exhaustion_bounds_cover_the_exact_tail(self) -> None:
        """Entries against the exact rational tail at the certified rate."""
        table = REPO_ROOT / "crates/akita-challenges/src/operator_norm/pool_exhaustion_table.rs"
        for name, certificate, counts in [
            ("D128", "d128/cert_d128_w31_gamma13.json", [8, 191]),
            ("D64", "d64/cert_d64_a31_b11_gamma18.json", [64, 130]),
        ]:
            data = json.loads((CERTIFICATE_ROOT / certificate).read_text(encoding="utf-8"))
            raw = int(data["N_raw"])
            rate = F(data["claimed"]["p0"]) * raw / (1 << raw.bit_length())
            rows = rust_table(table, name)
            for count in counts:
                pool, bound = rows[count - 1]
                hit, total = rate.numerator, rate.denominator
                numerator = sum(
                    comb(pool, accepted) * hit**accepted * (total - hit) ** (pool - accepted)
                    for accepted in range(count)
                )
                exact = -((-numerator << 64) // total**pool)
                self.assertGreaterEqual(bound, exact, msg=f"{name} W={count}")
                self.assertLessEqual(bound, exact + 1, msg=f"{name} W={count}")

    def test_margins_bound_the_exact_margin(self) -> None:
        """`m(n) = q - 39/40` with `q^4096 = 2^-128/n`, to within two units."""
        table = REPO_ROOT / "crates/akita-params/src/schedule/pool_exhaustion/attempt_margin_table.rs"
        margins = [int(value) for value in re.findall(r"^    (\d+),$", table.read_text(), re.M)]
        self.assertEqual(len(margins), 16)
        for levels in [1, 7, 16]:
            margin = margins[levels - 1]
            # `(units/2^64 + 39/40)^4096 · n` against `2^-128`, scaled by `(40·2^64)^4096`.
            success = lambda units: (40 * units + (39 << 64)) ** 4096 * levels << 128
            limit = (40 << 64) ** 4096
            self.assertLessEqual(success(margin), limit)
            self.assertGreater(success(margin + 2), limit)


if __name__ == "__main__":
    unittest.main()
