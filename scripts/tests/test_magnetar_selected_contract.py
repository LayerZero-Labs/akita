"""Independent malformed-input checks for the frozen PCS bundle boundary."""
import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("selected_bundle", ROOT / "scripts/check_magnetar_selected_contract.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SelectedContractTests(unittest.TestCase):
    def test_vendored_bundle_validates_without_frontend_checkout(self):
        result = module.validate(ROOT / "specs/magnetar-selected")
        self.assertEqual(result["backend_roles"], 601)
        self.assertEqual(result["matrix_relations"], 24)
        self.assertFalse(result["production_admission"])

    def check_mutation(self, mutate, rehash=False):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            shutil.copytree(ROOT / "specs/magnetar-selected", bundle)
            manifest = json.loads((bundle / "manifest.json").read_text())
            descriptor = json.loads((bundle / "descriptor-pcs.json").read_text())
            mutate(manifest, descriptor)
            raw = json.dumps(descriptor).encode()
            (bundle / "descriptor-pcs.json").write_bytes(raw)
            if rehash:
                manifest["projections"]["descriptor-pcs.json"]["sha256"] = hashlib.sha256(raw).hexdigest()
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                module.validate(bundle)

    def test_changed_projection_is_rejected(self):
        self.check_mutation(lambda m, d: d["backend_roles"][0].__setitem__(4, 0))

    def test_rehashed_invalid_debit_is_rejected(self):
        self.check_mutation(lambda m, d: d["backend_roles"][0].__setitem__(4, 0), rehash=True)

    def test_rehashed_short_role_is_rejected(self):
        self.check_mutation(lambda m, d: d["backend_roles"].__setitem__(0, []), rehash=True)

    def test_rehashed_zero_denominator_is_rejected(self):
        self.check_mutation(lambda m, d: d["backend_roles"][0].__setitem__(7, "0"), rehash=True)

    def test_rehashed_role_reordering_is_rejected(self):
        self.check_mutation(lambda m, d: d["backend_roles"].reverse(), rehash=True)

    def test_rehashed_wrong_geometry_is_rejected(self):
        self.check_mutation(lambda m, d: d["source_geometry"].__setitem__("C_columns", 128), rehash=True)

    def test_changed_frozen_source_identity_is_rejected(self):
        self.check_mutation(lambda m, d: m["sources"]["security/instantiation/profile.json"].__setitem__("sha256", "0" * 64), rehash=True)


if __name__ == "__main__":
    unittest.main()
