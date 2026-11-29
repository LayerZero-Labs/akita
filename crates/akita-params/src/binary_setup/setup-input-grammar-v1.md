# Magnetar selected setup-input grammar v1

Review status: written grammar submitted for non-builder agreement before Rust framing or selected vectors. The exact commit and SHA256 are the review identity. This file grants no production admission and does not change the frozen profile, descriptor, setup geometry, sampler or security theorem.

This version is `magnetar-selected-setup-input-v1`. It realizes the selected namespace1, exact full normative descriptor/registered seed and descriptor setup maps using the shared T60 structural framing. Historical legacy-address selected vectors are not conformance evidence for this version. Unselected constructors and their setup/proof bytes remain unchanged. The temporary candidate document and earlier candidate vectors are not imported as normative evidence.

## Frame and legal query language

Define `R(t,r,s,p) = U8(t) || LE32(r) || LE64(s) || LE64(len(p)) || p`. All integers are unsigned; all multi-byte integers are little-endian. There are no NUL terminators, varints, implicit padding, host-size integers or parser-normalized strings. Overflow, unknown values and wrong lengths reject. Output length is a bound on reading a single XOF answer and is NOT appended to input.

Let `S` be the exact 32 ASCII bytes `magnetar-akita-q28-raw-e2e128-v1`; `D` the opaque exact 162821 descriptor bytes with SHA256 `337abe94b7c9dafbb813894cb9c2065b7de47f1b4f50ccec21da3a0b8cf1de5e`; `Z` the registered 32 zero bytes; `P=340282366920938463463374607431768211181`; `q=268433353`.

The only legal complete setup query consists of exactly THREE records in this order:

1. Suite/namespace: `N = R(0x00, 1, 0, S)` (53 bytes). This is exactly the automatic `FramedPrefix::new(1,S,limits)` record.
2. Version/full context: `C = R(0x01, 0, 0, LE32(1) || LE64(len(D)) || D || Z)` (162886 bytes). `LE32(1)` is the grammar version1. Cache ONLY the absorb-only state after `N || C`, total162939 bytes. Both descriptor lengths (outer record and inner descriptor length) are exact; the descriptor is not JSON-parsed/reserialized or hashed into input. The seed is32 fixed bytes, not length-variable. Selected construction first compares full trusted suite/D/Z, including byte lengths, before creating this capability.
3. Exactly one typed-entry `E` OR ordinary-page `O` record as below, then finalize the cloned state as a bounded raw SHAKE256 stream. The cached context alone, another context record, multiple addresses or trailing bytes are not legal complete setup queries.

The numeric tags reuse T60 structural `RecordTag` variants (`Namespace`, `Header`, `Prover`) only within namespace1. The address record is not a proof message and consumes no FS role/sequence; all setup sequences are fixed zero. There is NO root0x02, nonce0x11, query0xff, gate bytes, grind, copyID, sampler attempt index or coefficient index in these inputs. No direct low-level SHAKE or legacy setup stream is needed.

## Typed entry address

`E = R(0x10, 1, 0, T)`, where `T` is exactly51 bytes:

| Order | Field | Encoding |
| --- | --- | --- |
| 1 | matrix role | u8: A=1, B=2, D=3 |
| 2 | group | LE64 |
| 3 | level | LE32 |
| 4 | ring kind | u8: minus-trinomialPhi1944=2, negacyclic=3 |
| 5 | degree (part of ring identity) | LE32 |
| 6 | modulus kind | u8: q28=1, P128=2 |
| 7 | full modulus | LE128 |
| 8 | rank | LE32 |
| 9 | row | LE32 |
| 10 | column | LE64 |

This realizes descriptor `role-group-level-ring-modulus-rank-row-column-v1`, treating ring as `(kind,degree)` and modulus as `(kind,value)`. The exact source `typed_label` fields are all represented: role/group/level/rank/row/column/ring/degree/modulus; `coefficient_position` is its specified sequential position within one entry after exact rejection, not another logical input. Matrix width remains a trusted admission bound on column, not an added domain field. Selected registry admits ONLY A `(role1,group0,level0,ring2,degree648,q28,rank6,row<6,column<4096)`, B `(role2,group0,level0,ring3,degree64,P128,rank2,row<2,column<155520)` and D `(role3,group0,level0,ring3,degree64,P128,rank2,row<2,column<648)`. Wrong tuples fail before stream access; no optional P64 entry is admitted.

`len(E)=72`; complete typed input163011 bytes. A stream supplies648 accepted q coefficients, B/D64 accepted P coefficients. Sequential accepted coefficient j is the power-basis coefficient of X^j, never an NTT coordinate. Each coefficient consumes consecutive little-endian candidate words with at most256 attempts. q accepts32-bit words `<16q=4294933648` then maps moduloq (tail33648); P accepts128-bit words `<P`. Failure poisons the selected entry; no attempt257 is read. Neither sampler changes under this grammar.

## Ordinary page address

`O = R(0x10, 2, 0, LE64(4096) || LE128(P) || LE64(page))`, exactly53 bytes,32-byte payload. Complete ordinary input162992 bytes. Legal page is0..9855 inclusive. Each page supplies exactly4096 accepted P coefficients with the same256-attempt cap. For global coefficient `k`, page=`k//4096` and accepted position=`k%4096`; skip accepted coefficients, not raw candidates.

Every ordinary matrix/copy views `S_flat[0:n]` with row-major `k=((row*width)+column)*degree+coefficient`. Its own rank/width/degree/role/position/certificate/copy do NOT enter `O`, so equal overlapping coefficients are identical, including across the two copies. Global end is40370176 and page boundaries are part of the independent oracle tests.

## Encoding argument and bounds

Frames are self-delimiting with21 fixed header bytes and checked payload lengths. The legal language has exactly three records and a closed final branch; distinct branches have address-frame role1 versus2. Fixed-width typed components are reversible; ring degree and modulus value prevent aliasing compressed type tags. Full context lengths and values are exact and checked. Thus two distinct legal logical addresses cannot encode to the same string, and no legal complete input is a strict prefix of another. This argument concerns legal query encodings, not SHAKE output collision freedom. Arbitrary malformed XOF queries remain allowed in the declared ROM and cannot become admitted setup capabilities.

FS namespace0 differs from setup namespace1 in the first record's LE32 role. The sign helper starts0x61 while both framed languages start0x00. Distinct setup branch role/frame values never introduce an extra primitive namespace. Copy1/2 share N/C/E/O exactly; copy IDs belong only to admission and proof/cursor context.

Internal limits: max_payload162865, max_input163011, max_output16777216. Exact raw budgets: A648*256*4=663552; B/D64*256*16=262144; ordinary4096*256*16=16777216. Limits do not enter the XOF input; rejection/cursor clone/overread semantics must be independently tested. The finite raw cap cannot be bypassed by reconstructing a stream after entry exhaustion.

## Independent conformance checks

Python `hashlib.shake_256` implements this written grammar independently (no Rust serializer/generated addresses or existing candidate-vector imports). Audit complete input bytes and lengths first, then raw first64/decoded coefficients for A/B/D first and last entries, pages0/1/9855 and accepted coefficients4092..4100/global40370175. Mutate every encoded field, version, inner/outer length, descriptor byte and namespace. Constructor negatives include same JSON with changed whitespace, digest-only, truncated/appended D, wrong suite/seed and unknown grammar version. Compare cached/fresh and interleaved readers, both copies, all24 position admissions and wrong-position equal-shape rejections. Scripted candidate tapes independently test attempt256 success and256 rejection exhaustion for q and P, entry/page budget, atomic RawTape overread and poisoned entry behavior. Do not perform76m-coefficient expansion merely to choose the grammar.
