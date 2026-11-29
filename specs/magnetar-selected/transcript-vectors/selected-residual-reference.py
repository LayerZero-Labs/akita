#!/usr/bin/env python3
"""Independent integer schoolbook oracle for the actual carrier[0]=X fixture.

Reads only the replayed C0 and observed remainder arrays, plus the independent
written-grammar/hashlib setup oracle. No candidate Rust arithmetic is imported.
This component identity is not a complete selected PCS acceptance result.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("source_oracle", HERE / "selected-source-reference.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
Q = 268_433_353


def reduce(poly):
    poly = list(poly) + [0] * max(0, 648 - len(poly))
    for i in range(len(poly) - 1, 647, -1):
        value = poly[i]
        poly[i] = 0
        poly[i - 324] += value
        poly[i - 648] -= value
    return poly[:648]


def multiply(a, b):
    poly = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    poly[i + j] += x * y
    return reduce(poly)


def check(log):
    text = Path(log).read_text()
    challenges = json.loads(re.search(r"selected-root-c0-json:(\[[^\n]+)", text)[1])
    observed = json.loads(re.search(r"selected-root-residual-json:(\[[^\n]+)", text)[1])
    assert len(challenges) == 256 and len(observed) == 6
    positions, signs = challenges[0]
    assert len(positions) == len(signs) <= 46
    assert positions == sorted(set(positions)) and all(0 <= p < 162 for p in positions)
    assert all(s in (-1, 1) for s in signs)
    gamma = [0] * 648
    for position, sign in zip(positions, signs):
        gamma[4 * position] = (-1) ** position * sign
    # The signed module map embeds source carrier X as -Y^4.
    x = [0, 0, 0, 0, -1]
    z = multiply(gamma, x)
    expected = []
    for row in range(6):
        a = source.derive_entry(source.g.ENTRIES[2], row, 0)
        a = [v if v <= Q // 2 else v - Q for v in a]
        t = multiply(a, x)
        t = [(v % Q) if v % Q <= Q // 2 else v % Q - Q for v in t]
        az, ct = multiply(a, z), multiply(gamma, t)
        remainder = [a - b for a, b in zip(az, ct)]
        assert all(v % Q == 0 and abs(v) <= 18_676_911_441_073_729_536 for v in remainder)
        expected.append(remainder)
    assert observed == expected
    canonical = json.dumps(expected, separators=(",", ":")).encode()
    return {"component_only": True, "independent_ring": "Z[Y]/(Y^648-Y^324+1)",
            "rows": 6, "coefficients": 3888,
            "source": "carrier[0]=X; all other carriers0",
            "remainder_sha256": hashlib.sha256(canonical).hexdigest(),
            "setup_grammar_sha256": source.g.GRAMMAR_SHA}


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), indent=2))
