# Frozen native root and physical gate pricing

The canonical parameter API is `akita_params::transcript_grinding::selected`.
It implements only the reviewed selected backend pricing contract. It does not
select a PCS route, verify a cryptographic work gate or admit a proof. The old
`GrindingPlan`, native root Stage1/Stage2 plan and their proof bytes stay intact.

The source profile SHA256 is `59440e7e11b9eb4a186dcc06565beb11e63014c7deee39aae4451f1bc9c96b37`;
the source descriptor SHA256 is `337abe94b7c9dafbb813894cb9c2065b7de47f1b4f50ccec21da3a0b8cf1de5e`.
`selected_rows.rs` projects the601 ordered physical rows from the earlier vendored
bundle. `selected_reference.py` independently checks its complete row/owner/debit
trace and derives minimal gate difficulties with Python integers. Rust tests
also check every difficulty and power boundary with independent BigUint arithmetic.
No downstream frontend dependency or runtime read from a downstream checkout exists.

For exact debit L/S, protected-copy pricing takes the smallest integer g with
`L * 2^130 <= S * 2^g`, using the existing shared Jolt exact-integer routine.
P128 is exactly `2^128-275`, so debit1/P requires g3, whereas1/2^128 requires g2.
The native root ball cardinality is the full sum of binomial(162,w),0<=w<=46;
the projection order is exactlyq^7. No nominal field width replaces an order.
The largest selected difficulty is12. Copy2 has the same roles/debits/owners but
all g0, with work nonce0. Every physical answer carries one LE64 work nonce;
g0 requires zero and positive g requires nonce<2^(g+16). Pricing admission does
not establish that the nonce actually passes the transcript work gate.

Scalar powers batches use(n-1)/P and require n>=2. Independent vector batches
use n/P and require n>0. Polynomial losses are positive conservative declared
degrees. Zero, empty or overflowing compound debits reject rather than becoming
an unpriced answer. The root Tau1 vector is conservatively13/P, not1/P.
The selected root has25 fused range/relation rounds at19/P each, retaining its
Stage3 rounds and omitting both old root Stage1 and root Stage2 sumchecks.
The complete physical field debit is4571/P.

The eight fold widths are256,319,53,24,8,10,7,6. Fold1's setup256 and source63
components share one physical answer and one1024-query gate; no extra group Q
or response-retry role exists. Component order and widths are checked exactly.
The seven producer checkpoints include their strong checks and the immediate
successor receiver prefix before its C-star. The C-star tail authenticator is
owned by the preceding producer, including terminal fold7 byCP6. Root fold0 is
owned by the application tail. Field sums by producer are1216,950,515,481,481,
464,464, with57,106,94,86,86,82,82 owned physical roles respectively.

`SelectedPricingPlan::admit` checks copy, physical index/global role, semantic
site, exact debit/order, checkpoint owner, component list, gate and nonce bounds
against immutable canonical rows. `SelectedPricingCursor` in the existing Akita
types binary-source API requires all601 declarations once in exact order and
rejects missing/repeated/reordered roles without advancing on failure. Its end
check is pricing coverage only. Actual message/transcript/gate/EOF and PCS
verification remain the selected PCS obligations.

Backend-only totals are601 roles,4808 nonce bytes and27357 expected gate queries
for copy1; copy2 uses601 queries and4808 bytes. Combined backend totals are27958
queries and9616 nonce bytes. These exclude the516 frontend roles per copy.
Unselected default/extension ordinary and binary/mixed/narrow goldens must be
rerun on the final source tree. No setup namespace conformance or production
admission follows from this pricing implementation; the admission-registry context gap remains
subject to its separate reviewed reopening.
