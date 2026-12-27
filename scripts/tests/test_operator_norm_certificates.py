"""Run the bundled exact operator-norm accepted-support certificates."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F
from math import comb
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CERTIFICATE_ROOT = REPO_ROOT / "scripts" / "operator_norm"


def load_shared_checker():
    spec = importlib.util.spec_from_file_location(
        "operator_norm_check_cert", CERTIFICATE_ROOT / "check_cert.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def product(*roots):
    """Monomial coefficients, lowest degree first, of the product of (x - root)."""
    polynomial = [F(1)]
    for root in roots:
        shifted = [F(0)] + polynomial
        for i, coefficient in enumerate(polynomial):
            shifted[i] -= root * coefficient
        polynomial = shifted
    return polynomial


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

    def run_script(self, script: str, certificate: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(CERTIFICATE_ROOT / script), str(certificate)],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )

    def test_shared_checker_accepts_each_signed_unit_certificate(self) -> None:
        for certificate, proved in [
            ("d128/cert_d128_w31_gamma13.json", "accepted support is at least 2^128"),
            ("d256/cert_d256_w23_gamma11.json", "accepted support is at least 2^129"),
            ("d512/cert_d512_w19_gamma11.json", "accepted support is at least 2^132"),
        ]:
            with self.subTest(certificate=certificate):
                result = self.run_script("check_cert.py", CERTIFICATE_ROOT / certificate)
                self.assertEqual(
                    result.returncode,
                    0,
                    msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
                )
                self.assertIn(f"[PASS] {proved}", result.stdout)
                self.assertIn("ALL CHECKS PASS", result.stdout)

    def test_dual_coefficients_follow_from_the_recorded_nodes(self) -> None:
        for certificate in ["d256/cert_d256_w23_gamma11.json", "d512/cert_d512_w19_gamma11.json"]:
            with self.subTest(certificate=certificate):
                result = self.run_script("derive_dual.py", CERTIFICATE_ROOT / certificate)
                self.assertEqual(
                    result.returncode,
                    0,
                    msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
                )
                self.assertIn("DERIVATION REPRODUCED", result.stdout)

    def assert_tamper_rejected(self, source: Path, name: str, tamper, failed_check: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for residues in source.glob("moments_*.txt"):
                shutil.copy(residues, tmp)
            cert = json.loads((source / name).read_text())
            tamper(cert, Path(tmp))
            path = Path(tmp) / "cert.json"
            path.write_text(json.dumps(cert))
            result = self.run_script("check_cert.py", path)
        self.assertEqual(result.returncode, 1, msg=result.stdout + result.stderr)
        self.assertIn("RESULT: FAILURE", result.stdout)
        self.assertRegex(result.stdout, re.escape("[FAIL] ") + failed_check)

    def test_shared_checker_rejects_tampered_certificates(self) -> None:
        def larger_support(cert: dict, _: Path) -> None:
            cert["params"]["lambda_bits"] = 129

        def smaller_margin(cert: dict, _: Path) -> None:
            containment = cert["fixed_point_containment"]
            containment["rounding_margin_units"] -= 1
            bound = 13 * 2**48 - containment["rounding_margin_units"]
            containment["certified_true_norm_upper_bound"] = f"{bound}/{2**48}"
            containment["certified_tail_start_sq"] = f"{bound * bound}/{2**96}"

        def altered_moment(cert: dict, _: Path) -> None:
            numerator, denominator = cert["moments_M0_to_M30"]["30"].split("/")
            cert["moments_M0_to_M30"]["30"] = f"{int(numerator) - 1}/{denominator}"

        def negative_dual(cert: dict, _: Path) -> None:
            numerator, denominator = cert["dual_poly"]["coeffs_r0_to_r30"]["0"].split("/")
            cert["dual_poly"]["coeffs_r0_to_r30"]["0"] = f"{-int(numerator)}/{denominator}"

        def altered_residue(cert: dict, directory: Path) -> None:
            prime = cert["moment_generation"]["independent_check_prime"]
            path = directory / f"moments_{prime}.txt"
            lines = path.read_text().splitlines()
            m, residue = lines[-1].split()
            lines[-1] = f"{m} {(int(residue) + 1) % prime}"
            path.write_text("\n".join(lines) + "\n")

        def dual_below_zero(cert: dict, _: Path) -> None:
            # At each node below t the dual is the 2^-64 shift up to 2^-249 of rounding, so
            # lowering it by 2^-62 makes it negative there.
            coefficients = cert["dual_poly"]["coeffs_r0_to_r70"]
            coefficients["0"] = str(F(coefficients["0"]) - F(1, 2**62))

        d128 = (CERTIFICATE_ROOT / "d128", "cert_d128_w31_gamma13.json")
        d512 = (CERTIFICATE_ROOT / "d512", "cert_d512_w19_gamma11.json")
        exact = re.escape
        for (source, name), tamper, failed_check in [
            (d128, larger_support, exact("accepted support is at least 2^129")),
            (d128, smaller_margin,
             exact("fixed-point margin is the least strict integer upper bound")),
            (d128, altered_moment, exact("all moments match the 8 modular generator outputs")),
            (d128, negative_dual, exact("Q>0 exact Sturm certificate on [-1,1]")),
            (d512, altered_residue, exact("all moments match the 13 modular generator outputs")),
            # Positive at both ends, so the failure is roots found inside, not an endpoint.
            (d512, dual_below_zero,
             exact("Q>0 exact Sturm certificate on [-1,1]: roots=") + "[1-9]"),
        ]:
            with self.subTest(certificate=name, tamper=tamper.__name__):
                self.assert_tamper_rejected(source, name, tamper, failed_check)

    def test_sturm_positivity_counts_distinct_roots(self) -> None:
        checker = load_shared_checker()
        positive = checker.strictly_positive_on_interval
        half, third = F(1, 2), F(1, 3)
        cubic = product(third, half, F(-2))
        self.assertEqual(positive(cubic, F(-1), F(1)), (False, 2))
        self.assertEqual(positive(cubic, F(3, 5), F(1)), (True, 0))
        self.assertEqual(positive(cubic, F(0), F(2, 5)), (False, None))
        # A double root touches zero without a sign change; the sequence still counts it once.
        self.assertEqual(positive(product(half, half, F(-3)), F(0), F(1)), (False, 1))
        self.assertEqual(positive([F(1, 1000), F(0), F(1)], F(-1), F(1)), (True, 0))
        octic = product(*[F(k, 7) for k in range(1, 7)], F(-5, 3), F(-9, 4))
        self.assertEqual(positive(octic, F(0), F(1)), (False, 6))
        self.assertEqual(positive(octic, F(-1, 2), F(1, 8)), (True, 0))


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
