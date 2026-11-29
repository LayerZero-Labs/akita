#!/usr/bin/env python3
"""Independent SHAKE/bit-polynomial replay of the explicit X-at-index0 Carrier fixture.
This validates the component transcript and equations, not a complete PCS proof or
setupB admission. No candidate Rust modules or generated challenge arrays are read.
"""
import hashlib, json, re, struct, sys
from pathlib import Path
D=162
MASK=(1<<D)-1
POLY=(1<<D)|(1<<81)|1

def mul(a,b):
    out=0
    while b:
        if b&1:out^=a
        b>>=1;a<<=1
        if a>>D:a^=POLY
    return out

def record(tag,role,seq,payload):
    return bytes([tag])+struct.pack("<IQQ",role,seq,len(payload))+payload

def check(log, actual_setup=False):
    text=Path(log).read_text()
    tag="carrier-actual-setup" if actual_setup else "carrier-component"
    root=bytes.fromhex(re.search(tag+r"-root-hex:([0-9a-f]+)",text)[1])
    proof=bytes.fromhex(re.search(tag+r"-proof-hex:([0-9a-f]+)",text)[1])
    assert len(root)==2048 and len(proof)==3177
    header=Path(__file__).with_name("trusted-headers").joinpath("header-0.bin").read_bytes()
    if actual_setup:header=header[:-4096]+Path(__file__).with_name("selected-actual-setup-b-v1.bin").read_bytes()
    prefix=record(0,0,0,b"magnetar-akita-q28-raw-e2e128-v1")+record(1,0,0,header)+record(2,0,0,root)
    seq=0;cursor=0;queries=0
    def absorb(role,payload):
        nonlocal prefix,seq
        prefix+=record(0x10,role,seq,payload);seq+=1
    def take(n):
        nonlocal cursor
        value=proof[cursor:cursor+n];assert len(value)==n;cursor+=n;return value
    def query(role,count):
        nonlocal prefix,seq,queries
        nonce=take(8);assert nonce==bytes(8)
        n=record(0x11,role,seq,nonce)
        q=record(0xff,role,seq,struct.pack("<QQQ",1,21*count,0))
        raw=hashlib.shake_256(prefix+n+q).digest(32+21*count)[32:]
        prefix+=n;seq+=1;queries+=1
        return [int.from_bytes(raw[21*i:21*(i+1)],"little")&MASK for i in range(count)]
    absorb(493,bytes(16)) # Mosaic alone emitted g, once, before the Carrier.
    partials=take(2048);assert partials[:16]==(2).to_bytes(16,"little") and partials[16:]==bytes(2032)
    absorb(493,partials)
    lam=query(493,7)
    eq0=1
    for x in lam:eq0=mul(eq0,1^x)
    claim=mul(2,eq0); endpoint=2
    challenges=[]
    for round in range(22):
        body=take(42);c0=int.from_bytes(body[:21],"little");c2=int.from_bytes(body[21:],"little")
        assert c0==claim and c2==claim
        absorb(494+round,body)
        z=query(494+round,1)[0];challenges.append(z)
        claim=mul(claim,1^mul(z,z));endpoint=mul(endpoint,1^z)
    terminal=take(21);assert int.from_bytes(terminal,"little")==endpoint
    absorb(516,terminal)
    assert cursor==len(proof) and queries==23 and seq==48
    # Asymmetric polynomial-basis row counterexample to a transposed dot:
    # low7 Boolean0 selects bit0: L(X)=0 and L(1)=1, hence q0=X,q3=1 -> X^3.
    assert ((2&1)<<0)^((1&1)<<3)==8 and 2!=8
    return {"component_only":True,"proof_sha256":hashlib.sha256(proof).hexdigest(),"root_sha256":hashlib.sha256(root).hexdigest(),"header_sha256":hashlib.sha256(header).hexdigest(),"query_count":queries,"final_sequence":seq,"endpoint_hex":hex(endpoint),"lambda":[hex(x) for x in lam],"round_challenges":[hex(x) for x in challenges]}
if __name__=="__main__":print(json.dumps(check(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=="--actual-setup"),indent=2))
