"""Offline independent selected-catalog snapshot check; the Rust test reads only its fixture."""
import hashlib
import json
from pathlib import Path
import sys

if sys.flags.optimize:
    raise SystemExit("Physical-shape oracle requires assertions enabled; omit -O/-OO.")

snapshot = json.loads(Path(__file__).with_name("t22-physical-shapes.json").read_text())
source = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest() == snapshot["provenance"]["artifact_sha256"]
assert snapshot["provenance"]["source_commit"] == "8b5592da2b5598555ba6d1570ab3622146126c7a"
catalog = json.loads(source)
assert catalog["catalog_id_sha256"] == snapshot["provenance"]["catalog_id_sha256"]
roles = catalog["payload"]["roles"][516:]
columns = ["id", "codec", "dimension", "raw_tape_bytes", "protected_gate_bits", "protected_nonce_limit", "name"]
assert snapshot["columns"] == columns
assert len(roles) == len(snapshot["roles"]) == 601
assert snapshot["roles"] == [[role[key] for key in columns] for role in roles]
for index, role in enumerate(roles):
    assert role["id"] == 516 + index and role["backend"]
    assert role["protected_nonce_limit"] > 0
role = roles[57]
assert (role["id"], role["dimension"], role["raw_tape_bytes"]) == (573, 1, 4096)
assert role["debit"]["numerator"] == "2"  # An error bound, not a dimension.
print(json.dumps({"independently_checked_roles": len(roles), "catalog_sha256": hashlib.sha256(source).hexdigest(), "role573": {key: role[key] for key in columns}, "runtime_magnetar_read": False, "production_admission": False}, indent=2))
