#!/usr/bin/env python3
"""Independent actual-setup source commitment for the Carrier X-at-index0 fixture.
Uses the prior written-grammar hashlib oracle and exact integer schoolbook rings;
no candidate Rust serializer, setup reader, NTT, commitment code or arrays imported.
This one-source construction does not certify a complete PCS opening.
"""
import hashlib, importlib.util, json, re, sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location("written_setup_oracle",ROOT/"crates/akita-params/src/binary_setup/selected_reference.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)

def derive_entry(entry,row,column):
    # Cache only the full agreed immutable context, never a digest substitute.
    xof=hashlib.shake_256(g.context());xof.update(g.rec(16,1,0,g.typed_address(entry,row,column)))
    modulus=int(entry["modulus"]);width=4 if modulus==g.Q else 16
    # The independent cap/rejection decoder is exactly the prior written oracle.
    stream=g.Stream(b"",entry["degree"]*g.CAP*width);stream.xof=xof;stream.data=xof.digest(4096);stream.offset=0
    return [g.sample(stream,modulus) for _ in range(entry["degree"])]

def source_commitment():
    # Signed module map of carrier X in the first component is -Y^4.
    # Compute rem_{Y^648-Y^324+1}(-Y^4*A_i0) explicitly over integers modq.
    digits=[]
    for row in range(6):
        a=derive_entry(g.ENTRIES[2],row,0)
        poly=[0]*652
        for j,x in enumerate(a):poly[j+4]=-x
        for j in range(651,647,-1):
            x=poly[j];poly[j]=0;poly[j-324]+=x;poly[j-648]-=x
        centered=[(x%g.Q) if x%g.Q<=g.Q//2 else (x%g.Q)-g.Q for x in poly[:648]]
        planes=[[0]*648 for _ in range(10)]
        for j,x in enumerate(centered):
            for plane in planes:
                d=x%8
                if d>=4:d-=8
                plane[j]=d;x=(x-d)//8
            assert x==0
        digits.extend(x for plane in planes for x in plane)
    # All other columns have zero source and hence zero image/digits. Their
    # terms vanish; the all24 G capability is a separate runtime obligation.
    columns=(len(digits)+63)//64
    output=[[0]*64 for _ in range(2)]
    for column in range(columns):
        chunk=digits[64*column:64*(column+1)]
        for row in range(2):
            a=derive_entry(g.ENTRIES[1],row,column)
            for i,x in enumerate(a):
                for j,d in enumerate(chunk):
                    k=i+j;output[row][k%64]+=(x*d if k<64 else -x*d)
    return b"".join((x%g.P).to_bytes(16,"little") for row in output for x in row)

def check(log):
    observed=bytes.fromhex(re.search(r"carrier-component-root-hex:([0-9a-f]+)",Path(log).read_text())[1])
    expected=source_commitment();assert expected==observed
    return {"component_only":True,"actual_source":"carrier[0]=X; all other carriers0","setup_grammar_sha256":g.GRAMMAR_SHA,"commitment_sha256":hashlib.sha256(expected).hexdigest(),"root_bytes":len(expected),"independent_integer_rings":["q28 minus trinomial648","P128 negacyclic64"]}
if __name__=="__main__":print(json.dumps(check(sys.argv[1]),indent=2))
