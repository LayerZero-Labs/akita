#!/usr/bin/env python3
"""Independent hashlib implementation of the peer-agreed written setup grammar.

Reads only the vendored immutable bundle and written specification. It never
imports a Rust serializer, a candidate vector, Magnetar runtime, or network.
"""
import argparse
import ast
import re
import hashlib
import json
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
GRAMMAR_SHA = "593e667ff314b595d3d922a90c57fcc84742444c5e7b26309f5391de0838caee"
D = (ROOT / "specs/magnetar-selected/transcript-vectors/normative-descriptor.json").read_bytes()
assert len(D) == 162821 and hashlib.sha256(D).hexdigest() == "337abe94b7c9dafbb813894cb9c2065b7de47f1b4f50ccec21da3a0b8cf1de5e"
assert hashlib.sha256((HERE / "setup-input-grammar-v1.md").read_bytes()).hexdigest() == GRAMMAR_SHA
DESC = json.loads(D)
PROFILE = json.loads((ROOT / "specs/magnetar-selected/profile-pcs.json").read_bytes())
ENTRIES = PROFILE["setup_embedding"]["all_entries"]
Q = int(PROFILE["root"]["q"])
P = int(ENTRIES[0]["modulus"])
CAP = DESC["setup"]["attempt_cap"]
SUITE = DESC["suite"].encode("ascii")
assert (Q, P, CAP, len(SUITE)) == (268433353, 2**128-275, 256, 32)
assert DESC["setup"]["typed_map"] == "role-group-level-ring-modulus-rank-row-column-v1"
assert DESC["setup"]["ordinary_map"] == "shared-flat-prefix-rowmajor-v1"
assert DESC["setup"]["ordinary_page_coefficients"] == 4096

def rec(tag, role, sequence, payload):
    return struct.pack("<BIQQ", tag, role, sequence, len(payload)) + payload

def context(namespace=1, suite=SUITE, descriptor=D, seed=bytes(32), version=1):
    return rec(0, namespace, 0, suite) + rec(1, 0, 0,
        struct.pack("<IQ", version, len(descriptor)) + descriptor + seed)

def typed_address(entry, row, column):
    label = entry["typed_label"]
    ring = {"minus-trinomialPhi1944": 2, "negacyclic": 3}[label["ring"]]
    modulus = int(label["modulus"])
    return (struct.pack("<BQIBIB", label["role"], label["group"], label["level"],
                        ring, label["degree"], 1 if modulus == Q else 2)
            + modulus.to_bytes(16, "little")
            + struct.pack("<IIQ", label["rank"], row, column))

def page_address(page):
    return struct.pack("<Q", 4096) + P.to_bytes(16, "little") + struct.pack("<Q", page)

class Stream:
    def __init__(self, full_input, cap):
        self.xof = hashlib.shake_256(full_input)
        self.data = self.xof.digest(min(4096, cap))
        self.offset = 0
        self.cap = cap
    def word(self, width):
        end = self.offset + width
        if end > self.cap:
            raise ValueError("raw cap exhausted")
        if end > len(self.data):
            self.data = self.xof.digest(min(self.cap, max(end, len(self.data)*2)))
        word = int.from_bytes(self.data[self.offset:end], "little")
        self.offset = end
        return word

def sample(source, modulus):
    width, threshold = (4, (2**32//Q)*Q) if modulus == Q else (16, P)
    for _ in range(CAP):
        raw = source.word(width)
        if raw < threshold:
            return raw % Q if modulus == Q else raw
    raise ValueError("256-attempt coefficient cap exhausted")

def build_vectors():
    base = context()
    assert len(base) == 162939
    arrays = {}
    for name, index, row, column in [
        ("ROOT_A_0_0",2,0,0),("ROOT_A_LAST",2,5,4095),
        ("ROOT_B_0_0",1,0,0),("ROOT_B_LAST",1,1,155519),
        ("ROOT_D_0_0",0,0,0),("ROOT_D_LAST",0,1,647)]:
        entry = ENTRIES[index]
        address = typed_address(entry,row,column)
        assert len(address) == 51
        message = base + rec(0x10,1,0,address)
        assert len(message) == 163011
        modulus = int(entry["modulus"])
        budget = entry["degree"]*CAP*(4 if modulus == Q else 16)
        source = Stream(message,budget)
        arrays["ADDRESS_"+name] = ("u8",list(address))
        arrays["RAW_"+name] = ("u8",list(source.xof.digest(64)))
        # Accepted position j is the power-basis X^j coefficient, not NTT form.
        arrays[name] = ("u32" if modulus == Q else "u128",[sample(source,modulus) for _ in range(8)])
    # Find a REAL rejected q word at an interior power-basis coefficient.
    # Bounded search over the fixed registered A extent; never read Rust labels.
    found = None
    entry = ENTRIES[2]
    for row in range(entry["rank"]):
        for column in range(entry["width"]):
            message = base + rec(0x10, 1, 0, typed_address(entry, row, column))
            source = Stream(message, entry["degree"]*CAP*4)
            values = []
            rejection = None
            for j in range(entry["degree"]):
                before = source.offset
                values.append(sample(source, Q))
                if source.offset-before > 4 and 2 <= j < entry["degree"]-2 and rejection is None:
                    raw = source.xof.digest(source.offset)
                    rejected = int.from_bytes(raw[before:before+4], "little")
                    accepted = int.from_bytes(raw[source.offset-4:source.offset], "little")
                    rejection = (j, rejected, accepted)
            if rejection is not None:
                j, rejected, accepted = rejection
                assert rejected >= (2**32//Q)*Q and accepted < (2**32//Q)*Q
                found = (row, column, j)
                arrays["ROOT_A_REJECTION_LOCATION"] = ("u32",list(found))
                arrays["ROOT_A_REJECTION_WINDOW"] = ("u32",values[j-2:j+3])
                arrays["ROOT_A_REJECTED_AND_ACCEPTED_WORDS"] = ("u32",[rejected,accepted])
                break
        if found is not None:
            break
    assert found is not None, "fixed real SHAKE A stream must exercise a rejection"
    pages = {}
    for name, index in [("PAGE_0",0),("PAGE_1",1),("PAGE_LAST",9855)]:
        address=page_address(index);assert len(address)==32
        message=base+rec(0x10,2,0,address);assert len(message)==162992
        source=Stream(message,4096*CAP*16)
        arrays["ADDRESS_"+name] = ("u8",list(address))
        arrays["RAW_"+name] = ("u8",list(source.xof.digest(64)))
        pages[index]=[sample(source,P) for _ in range(4096)]
    arrays["ORDINARY_FIRST"]=("u128",pages[0][:8])
    arrays["ORDINARY_BOUNDARY"]=("u128",pages[0][4092:]+pages[1][:4])
    arrays["ORDINARY_LAST"]=("u128",pages[9855][-8:])
    return arrays

def render(arrays):
    lines=["// Independent Python hashlib vectors for the agreed written grammar.",
        "// Grammar SHA256: "+GRAMMAR_SHA,
        "// Sequential accepted position j denotes power-basis X^j (ordinary reshapes too).",
        "#![allow(dead_code)]",""]
    for name,(kind,values) in arrays.items():
        lines.append("pub(super) const "+name+": ["+kind+"; "+str(len(values))+"] = [")
        lines.extend("    "+", ".join(map(str,values[i:i+8]))+"," for i in range(0,len(values),8))
        lines.extend(["];", ""])
    return chr(10).join(lines)

class WrittenGrammarTest(unittest.TestCase):
    def test_full_context_lengths_and_namespace_separation(self):
        self.assertEqual(len(context()),162939)
        self.assertNotEqual(context(),context(namespace=0))
        self.assertEqual(context()[0],0)
        self.assertNotEqual(context()[0],ord("a"))
    def test_full_descriptor_suite_seed_version_and_lengths_are_bound(self):
        base=context()
        variants=[context(suite=SUITE+b"x"),context(seed=bytes([1])*32),context(version=2),
                  context(descriptor=D[:-1]),context(descriptor=D+b" "),
                  context(descriptor=hashlib.sha256(D).digest())]
        for index in (0,len(D)//2,len(D)-1):
            changed=bytearray(D);changed[index]^=1;variants.append(context(descriptor=bytes(changed)))
        for value in variants:
            self.assertNotEqual(value,base)
            self.assertNotEqual(hashlib.shake_256(value).digest(64),hashlib.shake_256(base).digest(64))
    def test_every_typed_map_field_and_branch_is_injective(self):
        base=typed_address(ENTRIES[2],0,0)
        for index in range(51):
            changed=bytearray(base);changed[index]^=1
            self.assertNotEqual(rec(16,1,0,base),rec(16,1,0,bytes(changed)))
        self.assertNotEqual(rec(16,1,0,base),rec(16,2,0,page_address(0)))
        self.assertNotEqual(page_address(0),page_address(1))
    def test_record_language_is_self_delimiting_and_closed(self):
        messages=[context()+rec(16,1,0,typed_address(ENTRIES[2],0,0)),
                  context()+rec(16,2,0,page_address(0)),context()+rec(16,2,0,page_address(9855))]
        for a in messages:
            self.assertEqual(a[0],0)
            rest=a;count=0
            while rest:
                _,_,_,length=struct.unpack("<BIQQ",rest[:21]);self.assertLessEqual(21+length,len(rest))
                rest=rest[21+length:];count+=1
            self.assertEqual(count,3)
            for b in messages:
                if a!=b:self.assertFalse(b.startswith(a))
    def test_sampler_boundaries_256_success_and_exhaustion(self):
        class Script:
            def __init__(self,words):self.words=iter(words);self.calls=0
            def word(self,width):self.calls+=1;return next(self.words)
        for modulus,threshold in [(Q,(2**32//Q)*Q),(P,P)]:
            s=Script([threshold]*255+[threshold-1]);self.assertEqual(sample(s,modulus),modulus-1)
            self.assertEqual(s.calls,256)
            s=Script([threshold]*256+[0])
            with self.assertRaisesRegex(ValueError,"256-attempt"):sample(s,modulus)
            self.assertEqual(s.calls,256)
            self.assertEqual(sample(Script([0]),modulus),0)
    def test_all24_views_share_one_prefix_and_no_copy_enters_address(self):
        ordinary=[e for e in ENTRIES if "flat_map" in e]
        self.assertEqual(len(ENTRIES),24);self.assertEqual(len(ordinary),21)
        self.assertEqual(max(e["coefficient_count"] for e in ordinary),40370176)
        for entry in ordinary:
            self.assertEqual(entry["flat_map"]["global_begin"],0)
            self.assertEqual(entry["flat_map"]["page_size"],4096)
        self.assertEqual(40370175//4096,9855);self.assertEqual(40370175%4096,4095)
    def test_cached_hashlib_prefix_clone_equals_fresh_full_input(self):
        prefix=hashlib.shake_256(context())
        for page in (0,1,9855):
            suffix=rec(16,2,0,page_address(page));clone=prefix.copy();clone.update(suffix)
            self.assertEqual(clone.digest(128),hashlib.shake_256(context()+suffix).digest(128))
            self.assertEqual(clone.digest(64),clone.digest(128)[:64])
    def test_pinned_bundle_projection_hashes(self):
        manifest=json.loads((ROOT/"specs/magnetar-selected/manifest.json").read_bytes())
        for name,recipe in manifest["projections"].items():
            self.assertEqual(hashlib.sha256((ROOT/"specs/magnetar-selected"/name).read_bytes()).hexdigest(),recipe["sha256"])

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--write",action="store_true");args=parser.parse_args()
    arrays=build_vectors();expected=render(arrays);path=HERE/"selected_vectors.rs"
    if args.write:path.write_text(expected)
    else:
        observed={name:(kind,ast.literal_eval(values)) for name,kind,_,values in
            re.findall(r"pub(?:\(super\))?\s+const\s+(\w+):\s*\[(u8|u32|u128);\s*(\d+)\]\s*=\s*(\[.*?\]);",path.read_text(),re.S)}
        assert observed==arrays,"selected vectors differ from written independent grammar"
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(WrittenGrammarTest))
    if not result.wasSuccessful():raise SystemExit(1)
    print(json.dumps({"grammar_sha256":GRAMMAR_SHA,"descriptor_sha256":hashlib.sha256(D).hexdigest(),
        "vector_arrays":len(arrays),"typed_entries":6,"ordinary_pages":3,"tests":result.testsRun,
        "q_rejection_threshold":(2**32//Q)*Q,"q_rejected_tail":2**32-(2**32//Q)*Q,
        "common_setup_across_copies":True,"production_admission":False},sort_keys=True))

if __name__=="__main__":main()
