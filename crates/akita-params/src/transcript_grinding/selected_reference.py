"""Independent exact-integer oracle for the frozen physical pricing table.
No network, Rust production arithmetic, frontend import or runtime checkout read.
"""
import collections
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BUNDLE = ROOT / "specs/magnetar-selected"
P = (1 << 128) - 275
Q = 268433353
BALL = sum(math.comb(162, w) for w in range(47))
ORDERS = {"P128": P, "BinaryBall162Weight46": BALL, "Q28Power7": Q ** 7,
          "Ordinary128": 1 << 128, "Ordinary129": 1 << 129}


def bits(loss, order):
    if loss <= 0 or order <= 0:
        raise ValueError("zero or negative debit/order")
    for g in range(58):
        if loss * (1 << 130) <= order * (1 << g):
            return g
    raise ValueError("unattainable difficulty")


def main():
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    assert manifest["sources"]["security/instantiation/profile.json"]["sha256"] == "59440e7e11b9eb4a186dcc06565beb11e63014c7deee39aae4451f1bc9c96b37"
    assert manifest["sources"]["security/instantiation/descriptor.json"]["sha256"] == "337abe94b7c9dafbb813894cb9c2065b7de47f1b4f50ccec21da3a0b8cf1de5e"
    for name, projection in manifest["projections"].items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == projection["sha256"]
    profile = json.loads((BUNDLE / "profile-pcs.json").read_text())
    descriptor = json.loads((BUNDLE / "descriptor-pcs.json").read_text())
    expected = descriptor["backend_roles"]
    assert len(expected) == 601
    assert BALL == 107268495235892251993000716928106195079952
    components = [[profile["root"]["challenge_codec"]["challenge_count"]]]
    components += [[g["profile"]["blocks"]["live_blocks"] for g in fold["params"]["groups"]["entries"]]
                   for fold in profile["ordinary_recursive_folds"]]
    components += [[profile["terminal"]["blocks"]["live_blocks"]]]
    assert components == [[256], [256, 63], [53], [24], [8], [10], [7], [6]]
    text = Path(__file__).with_name("selected_rows.rs").read_text()
    pattern = re.compile(r"^    role\((\d+), (.*), Owner::(\w+)(?:\((\d+)\))?, (\d+), Order::(\w+), (\d+), \[(\d+), (\d+)\]\),$", re.M)
    actual = []
    logical_cursor = 0
    for index, match in enumerate(pattern.finditer(text)):
        logical, site, owner, cp, loss, order, g, first, second = match.groups()
        if site.startswith("Site::Ordinary(GrindingSite::"):
            site = site[len("Site::Ordinary(GrindingSite::"):-1].replace("SumcheckProtocol::", "")
        elif site == "Site::BinaryProjectionRows":
            site = "BinaryProjectionRows { level: 0 }"
        else:
            round_number = int(re.search(r"round: (\d+)", site).group(1))
            site = "NativeFusedRangeRelationSumcheckRound { level: 0, round: %d }" % round_number
        level = int(re.search(r"level: (\d+)", site).group(1))
        if site.startswith("FoldChallengeWork"):
            logical_cursor += 1  # omitted legacy response metadata
        assert int(logical) == logical_cursor
        logical_cursor += 1
        if site.startswith("FoldChallengeWork"):
            logical_cursor += len(components[level])  # decoded components, no physical Q
        name = "fold_%d" % level if site.startswith("FoldChallengeWork") else "projection_0" if site.startswith("BinaryProjectionRows") else "field_%s" % logical
        owner = "application_tail" if owner == "ApplicationTail" else "CP%s%s" % (cp, "_tail_authenticator" if owner == "TailAuthenticator" else "")
        actual.append([index, name, site, level, int(g), owner, loss, str(ORDERS[order])])
        assert bits(int(loss), ORDERS[order]) == int(g)
        pieces = [int(x) for x in (first, second) if int(x)]
        if name.startswith("fold"):
            assert pieces == components[level]
            assert sum(pieces) == int(loss)
            assert owner == ("application_tail" if level == 0 else "CP%d_tail_authenticator" % (level - 1))
        else:
            assert pieces == []
            assert owner.startswith("CP") and "tail" not in owner
    assert logical_cursor == 618
    assert actual == expected, "compiled selected rows differ from frozen exact roles/debits/owners"
    trace = "".join("|".join(map(str, row)) + "\n" for row in actual)
    digest = hashlib.sha3_256(trace.encode()).hexdigest()
    tests = Path(__file__).with_name("selected_tests.rs").read_text()
    pinned = re.search(r'REFERENCE_TRACE_SHA3: &str =\s*"([a-f0-9]{64})"', tests).group(1)
    assert digest == pinned
    ledger = profile["backend_physical_ledger"]
    assert sum(1 << row[4] for row in actual) == ledger["expected_total_gate_queries"] == 27357
    assert sum(int(row[6]) for row in actual if int(row[7]) == P) == 4571
    assert dict(collections.Counter(str(row[4]) for row in actual)) == ledger["grind_histogram"]
    assert dict(collections.Counter(row[5] for row in actual)) == ledger["checkpoint_ownership_summary"]
    fused = [row for row in actual if row[2].startswith("NativeFused")]
    assert len(fused) == 25 and all(row[6:] == ["19", str(P)] for row in fused)
    assert not any(row[2].startswith("SumcheckRound { protocol: Stage1, level: 0") or row[2].startswith("SumcheckRound { protocol: Stage2, level: 0") for row in actual)
    assert bits(1, P) == 3 and bits(1, 1 << 128) == 2
    assert bits(319, 1 << 129) == 10 and bits(1, Q ** 7) == 0
    print("PASS:601 exact physical rows, eight compound folds, seven checkpoint owners, 4571/P field loss,27357 gates; trace SHA3-256=" + digest)


if __name__ == "__main__":
    main()
