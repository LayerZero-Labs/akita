# 24 — Independent audit of the projected-L2 proof-size study model

Audited: `quang/projected-l2-study-v2`, `crates/akita-planner/examples/projected_l2_study/`,
at `9d34f3c30` (the head when the audit started) and re-checked at `98441de2e` (the head
when it finished; two commits put packed levels in the mode and change the challenge
filters, see F2). Spec: `origin/quang/pl2-spec` `017ca039c`. Production code: `origin/dev`
`3779680b0` (its params, planner and schedules match the study's base `4fbd2e16b`).
Nothing in the study worktree was modified. All probes ran on a private copy with
environment switches added (listed at the end).

## Verdict

**Per-level arithmetic is trustworthy; the headline numbers are not quotable.**

- Given a level shape, the model's bytes are right to within a few bytes per level. It
  reproduces every production component on the shipped schedules with zero residual
  (cells by segment, relation rounds, payloads, Stage 2, evaluations, nonces outside
  Stage 1, terminal t/e/z/framing/nonces). I rebuilt one projected-L2 level byte by byte
  and reconciled it with the catalog level it replaces (below). The search grid and the
  24-B cost slack can only make plans worse, never cheaper, because every kept plan is
  re-priced exactly.
- What is not trustworthy is **which shapes are admissible**. The headline "typical" rows
  size B, D and the next level's source energy from heuristic caps (1.07 × uniform digit
  energy, 8σ response cells). The spec's caps are the C4 worst-case envelopes (V3
  enforces them, Invariant 8 prices them). The model's own "rigorous" row also shifts ê
  and t̂, which the spec does not specify (O-8). The search also skips several P1
  admissibility checks.
- Corrected for those, the savings at today's storage widths shrink a lot. Each pair below
  is the study's typical row → spec-conformant caps and checks with the terminal's `i16`
  fit modelled; all rows at the study head, packed folds in the mode:
  - fp128 dense 2^26: −13.8 kB → **−6.0 kB** (63,923 → 71,724 B; catalog 77,707)
  - fp128 one-hot 2^30: −12.5 kB → **−4.7 kB** (63,833 → 71,585 B; catalog 76,321)
  - fp64 dense 2^26: −17.4 kB → **−3.1 kB** (57,667 → 71,940 B; catalog 75,062)

  If the terminal's `i16` fit has to be proved, the savings fall to −2.2 kB, −0.9 kB and
  0 kB. Letting the search use `I16` cells (the spec allows them) restores much of the
  loss: −13.8 kB on one-hot, and −9.3 kB on fp128 dense even with a proved fit. With the
  catalog's packed L0–L1 kept (the `9d34f3c30` default, 68,065 B typical), fp128 dense
  saves only 3.1 kB under the spec's rules. Full tables under "Corrected estimates".
- Packed levels in the mode: pricing A with `Γ = κ₁`, as spec 017 requires, costs 0–62 B,
  within the search's noise. That is much less than I expected. The search moves packed
  folds between the subring-64 (κ₁ = 51) and subring-128 (κ₁ = 31) families and loses
  almost nothing (F2).

Before any number is quoted: replace the typical caps with the C4 envelopes (or label
every typical number as heuristic completeness), drop the ê/t̂ field shift, enforce the P1
checks (power-of-two δ, power-of-two SIS buckets, ring ≤ 512, accumulator, packing
monotonicity), price packed levels at `Γ = κ₁` in the main rows, and state whether the
terminal's `i16` fit is proved or modelled.

## Reconstruction of one level (typical row, 68,065 B, level L3)

Shape: source 622,592 cells (the L2 next witness), ET d_A = 64, 1024 positions, so blocks
= ⌈622592/65536⌉ = 10; n_A = 4, n_B = 1, n_D = 1; response route (b) with δ = 2 planes of
radix 2^4; ê and t̂ radix 2^4 (32 digits); B and D compressed.

Next-witness cells (match `WitnessLayout::new`: one chunk, so no chunk alignment, unit
`[Z|E|T]`, then the tail):

| segment | formula | cells |
|---|---|---|
| ẑ | positions·d_A·δ = 1024·64·2 | 131,072 |
| ê | blocks·digits_e·d_A = 10·32·64 | 20,480 |
| t̂ | blocks·n_A·digits_t·d_A = 10·4·32·64 | 81,920 |
| compression | witness cells of B and D chains (production `CompressionMapPlan`) = 2·12,288 | 24,576 |
| total | ν = ⌈log₂ 258,048⌉ = 18 | 258,048 |

Bytes:

| item | rule | bytes |
|---|---|---|
| D payload (opening) | compressed: 16 coeffs × 16 B | 256 |
| B payload (next binding) | compressed | 256 |
| projection image | `ProjectionPlan::packed_response_bytes` = ⌈(160·21 + 24)/8⌉, `4g×(43,43,40)` | 423 |
| norm sums | (δ + 2) sums × 4 B (lift 2^23.1) | 16 |
| Stage 2 | 18 rounds × 3 coeffs × 16 B (degree 3) | 864 |
| evaluation | one claim | 16 |
| nonces | fold response 2, fold work 2, α 2, τ0 2, τ1 2, compression-binary 2, Stage-2 batch 2, 18 rounds × 2, projection 2 × 2 | 54 |
| **total** | | **1,885** ✓ (model 1,885) |

Corrections at this level (all < 10 B): the image carries a `sum_sq_z` field that spec
O-4 does not send (−3 B, 420 B); the λ site batches n_P·160 independent challenges, so its
grinding loss is 160 and its nonce is 3 B, not 2 (+1 B).

Catalog level it replaces (shipped L3, 6,214 B): opening 256 + Stage 1 2,848 + Stage 2 912
(19 rounds) + next payload 2,048 (L4 raw, n_B = 2) + evaluation 16 + nonces 134. The
catalog books a level's *outgoing* payload; the model books the level's own B. Put on the
model's footing: 6,214 − 2,048 + 256 = 4,422. Difference to 1,885 = 2,537 = Stage 1 2,848 −
projection 423 − norm sums 16 + Stage 2 48 (19 → 18 rounds) + Stage-1 nonces 80 (19
degree-5 rounds, interstage, norm merge, physical-L2 rounds, virtual batch). Every byte
reconciles.

**Why a projected level is this cheap, and when it is not.** The 2.8 kB Stage-1 digit-range
proof becomes a ~0.42–0.5 kB image. A compressed level pays a fixed 256 B per commitment
whatever the rank. A raw level pays rank·64·16 B per commitment, 1,024 B per rank. In the
typical row L2–L4 are compressed (~1.9–2.0 kB) and L5–L6 are raw (3.4 and 4.4 kB). The
payload rule matches `CommitmentPayloadPhase::candidate_modes`: compressed at levels 0–1,
then a compressed prefix and a raw suffix, never back. Compression does have a cost: each
compressed level adds 24–49 k binary cells to the next witness, which the next level folds
and projects. The model charges that through the production compression chain. The cheap
compressed levels are real. Their cost rests on rank 1 for B and D (log₂ collision² 20.5–22.8
against the rank-1 limit 23.22). Under C4 caps that becomes rank 2, which is free on a
compressed level (more compression cells) and +1,024 B on a raw one. Caps, not payload
accounting, decide the raw-level bytes.

## Findings

### Severity > 1 kB

**F1. The headline caps are heuristic and not admissible under the spec.**
`model.rs:98–106` (`Caps::Typical`: digit energy `1.07·N·b²/12` on ê, t̂ and the lower z
planes), `model.rs:34,941` (response cell bound 8σ + 1), `calibrate.rs:76–83` (uniform root
digits). Spec C4 caps lower planes at `N·(B/2)²` and field scalars at `(δ'−1)(b/2)² + top²`,
which is ≈ 3× uniform, so 2.8× (+1.49 bits) over the typical cap. C2 says the fold-0
`E_s` "is the worst case of the root source's encoding". Invariant 8 says B and D are
priced at exactly the radii V3 enforces. An honest witness whose digits are not uniform
(for example, all ±b/2) fails V3 under the typical caps, so completeness rests on the
witness looking random. Effect, including the other fixes: fp128 dense +6.6 kB with the
catalog's packed folds kept (68,065 → 74,650 B) and +7.8 kB with packed folds in the mode
(63,961 → 71,724 B); one-hot +7.8 kB; fp64 +14.2 kB. B/D ranks go 1 → 2, and each raw level
gains 1–2 kB.
*Correction:* `digits()` must return `N·(b/2)²` for lower z planes and ê/t̂ digits (top
digit at its range), compression at `N`, and the C4 top-plane bound
`⌈((√Z_acc + √N·H_low)/M)²⌉`. Root `E_s` worst case. Keep typical only as a labelled
"heuristic completeness" sensitivity row.

**F2. Packed levels: the main rows do not price A at `Γ = κ₁`.**
At `9d34f3c30`, `family()` (`model.rs:352–375`) gives packed draws the code's certified
filter (Γ = 18 at ring 64, 13 at 128) unless `OpNorm::AsDrawnToday`. Every study row used
`OpNorm::Shipped` (`main.rs:224`), labelled "shipped(certified in code)". Since
`FoldChallengeFamily::new` refuses filtered packing draws, that row was hypothetical, not
shipped. That includes the old 63,979 B packed headline. At `98441de2e`, `reference()`
(`main.rs:220–229`) uses `OpNorm::Planned`: packed draws filtered, plus the 256/512
threshold-11 filters of draft PR #544 on *every* draw (`model.rs:351–368`). `AsDrawnToday`
is now a sensitivity row labelled "today(packed draws unfiltered, gamma=kappa1)". Spec 017
still prices packed A at `Γ = κ₁` (O-18 open), so the main rows remain hypothetical in two
ways: filtered packing draws, and unmerged filters at rings 256/512. The label names #544
but not that the main row depends on it.
*Measured cost of the fix (fp128 dense, packed levels in mode):* typical 63,923 → 63,947 B
(+24), with the P1 checks 63,961 B. Rigorous (z-only shift, P1 checks) 71,720 → 71,724 B
(+4). The search switches packed L0/L1 between subring 64 (κ₁ = 51) and subring 128
(κ₁ = 31, so Γ = κ₁ = 31 against 13). Head-copy numbers with `Planned` against `today` are
in the table. My earlier expectation of > 1 kB was wrong, but the main row should still use
`today`.
Multi-chunk: the model has no chunk dimension (no `chunk` anywhere in model.rs, search.rs or
main.rs). Every fp128 case is single-chunk, so V6's factor `C` and the honest cap
`⌈(√(C·Z_acc)+C·ε)²⌉` never apply. The model cannot price a multi-chunk schedule; spec 017's
first slice keeps one chunk too. Tensor packing: `tensor_packing` (`model.rs:167`) uses
`(2K−1)/K` typical and 2 provable. The spec counts tensor-packed coordinates twice, so only
the provable value is spec-conformant. It has no effect on fp128 (K = 1). Opening-method
costs (ring-switch quotient cells, packing payloads) calibrate with zero residual on the
shipped packed L0/L1.

**F3. The rigorous row shifts ê and t̂, which the spec does not specify.**
`model.rs:114–126` (`field_digits` under `Shifted`, "note 22, F-A"), `model.rs:133`, and the
bytes for those shifts in `model.rs:1072–1091`. Spec 017 specifies only a scalar shift on z
(O-8 leaves the ê/t̂ shift open). The root encoding also takes the shift on the rigorous
row (`RootPin::InnerBasis`), which changes the committed root encoding. Effect: study
rigorous 72,570 B; with z-only shift 74,602 B; with z-only shift and P1 checks 74,650 B.
*Correction:* under `Shifted`, `field_digits` returns the unshifted C4 envelope; no field
shift bytes and no compression flip bit.

**F4. The terminal's `i16` fit is flagged, not enforced, and the rigorous row exceeds it.**
`model.rs:1375` sets `exceeds_i16` from the tail bound but still returns the terminal.
Production rejects terminal coefficients above `i16::MAX` (`norm_bound.rs:132–138`,
`TERMINAL_RESPONSE_WIRE_LINF_LIMIT`, `i16::try_from` → `InvalidProof`). On the rigorous
rows the bound is 34,301 > 32,767 (source cells 125, 7 blocks). Spec C3 lets the terminal
keep its modelled rate ("L∞ wire cap and L2 cap have no provable joint acceptance"), and P1
says the terminal "still fits its i16 wire" without saying proved. So the row is admissible
only if the fit may be modelled (8σ ≈ 2,100). If it must be proved, rejecting such
terminals costs +3.7 kB (74,650 → 78,310 B; the search moves L3/L4 to route (c) and
shrinks the terminal's source cells to 63).
*Correction:* decide which one the spec means and enforce it in `terminal()`.

### Severity 100 B – 1 kB (can exceed 1 kB on other rows)

**F5. Unbucketed SIS pricing.** `priced()` (`model.rs:883–890`) compares exact log₂
collision² with estimator thresholds unless `bucketed`. P1 requires power-of-two buckets
(`ceil_supported_l2_collision_sq`). I parsed the shipped L2 table (`generated_l2_sis_table/q128.rs`):
its per-rank maxima (d = 64: 23, 32, 40, 46, 51, 56, 61, 65; d = 128: 32 … 80, then 84)
equal the model's estimator thresholds floored. The fractional headroom the model uses
does not exist in the shipped table. Measured: 0 B on the typical fp128 dense row, +14 B on
packed typical. On the study's rigorous rows several levels have "a rank fails at the
power-of-two bucket"; each such raw level costs +1,024 B per payload.

**F6. Non-power-of-two δ.** `response_candidates` tries `2..=12` planes (`model.rs:964`).
D7's plane indicators need δ a power of two and `I_Z` aligned to δ·a. The rigorous rows
chose δ = 3, and the old packed headline chose δ = 5 at L0. Fixing this alone is free on
the typical row. On the rigorous row it is part of the +48 B between 74,602 and 74,650.

**F7. Admissibility checks missing from the search.** Ring dimensions up to 2048
(`search.rs:17`) against the table's 32–512. No collision² ≤ 2^84 check. No accumulator
check `|cell|·blocks·κ₁ ≤ 2^31−1`. `CellCap::I32` rows (cells ≤ 2^24) are out of spec (P1:
`Packed` ≤ 8 bits and `I16` only). Packing can follow an ET level, because the search does
not track `RingRelationPhase`'s monotone QuotientLift → ReducedEvaluation order
(`ring_relation_mode.rs:115–135`). None of these changed the final fp128 plans (T0 = T2;
no ET-then-PACK in any output), but the I32 rows (63,507 B) must not be quoted. The study's
`I16` axis in fact uses `digit_log_basis 15` (`model.rs` `CellCap::I16`), which is in spec.

### Severity < 100 B

- Image bytes include the `sum_sq_z` field (`proj.rs`, `plan.packed_response_bytes()` in
  akita-projection `plan.rs` ~904–912); spec O-4 sends only the image: −3 B per projection.
- λ nonce: loss 160 gives 3 B, not 2: +1 B per level. The other per-level sites (fold
  response, fold work, α, τ0 at loss = relation rounds, τ1, compression binary, Stage-2
  batch, degree-3 rounds) match `transcript_grinding/plan.rs` and calibrate exactly.
- ν per part is ⌈log₂(cells/parts)⌉ instead of the full ν (one part per level in every
  plan, so no effect).
- Norm sums are byte-rounded at the total lift (slightly conservative).
- Route (c) with a shift needs δ linear sums, not 1 (only on rows using route (c); a few bytes).
- Filtered families: C2's `Z_acc` carries `(1+β)` with β bounded by no certificate (O-5);
  the model uses β = 0. Unpriceable until O-5 closes.
- The energy model's 0.05–0.12-bit calibration residual is below every final plan's A
  headroom (≥ 0.6 bit), so no rank flips.

### Checked and found sound (not optimistic)

Grid bucketing and the 24-B slack (plans re-priced exactly; suboptimality only). The SIS
estimator at width 2^26 (conservative against exact widths) under the same Quantum169
ADPS16 policy as the shipped tables. A at `64·Γ²·cap_Z2`, B at `4·cap_T`, D at `4·cap_E`
(S3/S4). For recursive levels the comparison class is the occurrence itself, so the
right C is the level's own t̂/ê cap; the root B rank is not in the proof. The compressed
payload (256 B) and the compression witness cells come from the production chain
(`MAX_COMPRESSION_INPUT_BYTES` 8 KiB, 2 maps). Next-witness segment lengths match
`WitnessLayout::new` (chunk alignment only for multi-chunk; tail alignment calibrated at
0). Stage 2 is ν·3·16 B. One evaluation claim per level. Terminal t/e/z/framing/nonces and
Rice coding calibrate exactly. The terminal A rank is L2-priced like the shipped selective-L2
terminal (shipped: d = 64, n_A = 4, L2 cap 2^30.64, pm1 = 31, pm2 = 11). The frozen-root
option over-charges (whole L0 Stage 1) and is not used by default. Projection bytes come
from `ProjectionPlan::select_for_modulus` with tier 40, as spec C5 pins.

## Corrected estimates (fp128 dense 2^26; catalog 77,707 B)

"P1 checks" = power-of-two δ, power-of-two SIS buckets, ring ≤ 512 and collision² ≤ 2^84,
accumulator bound. "C4" = proved caps: z-only scalar shift, ê/t̂/compression at C4
envelopes, worst-case root, tail coefficient bound at 2^-128 per proof (the study's
`rigorous`, minus F3). Cells "today" = digits ≤ 2^6, response ≤ 8 bits; "I16" = digits ≤
2^15.

| row | caps | packed L0–L1 | cells | terminal i16 | bytes | vs catalog |
|---|---|---|---|---|---|---|
| study headline (9d34f3c30) | typical | catalog kept | today | modelled | 68,065 | −9,642 |
| + P1 checks | typical | kept | today | modelled | 68,065 | −9,642 |
| study rigorous (9d34f3c30) | shifted ê/t̂/z, tail | kept | today | flagged >i16 | 72,570 | −5,137 |
| **spec-conformant** | C4, z shift | kept | today | modelled | **74,650** | **−3,057** |
| spec-conformant | C4, z shift | kept | I16 | modelled | 65,631 | −12,076 |
| spec-conformant, i16 proved | C4, z shift | kept | today | proved | 78,310 | +603 |
| spec-conformant, i16 proved | C4, z shift | kept | I16 | proved | 71,049 | −6,658 |
| provable, no shift, i16 proved | C4 | kept | today | proved | 81,439 | +3,732 |
| provable, no shift, i16 proved | C4 | kept | I16 | proved | 72,918 | −4,789 |
| typical, packed in mode | typical | Γ = κ₁ | today | modelled | 63,961 | −13,746 |
| typical, packed in mode | typical | filtered (hypothetical) | today | modelled | 63,923 | −13,784 |
| spec-conformant, packed in mode | C4, z shift | Γ = κ₁ | today | modelled | 71,724 | −5,983 |
| spec-conformant, packed in mode | C4, z shift | filtered (hypothetical) | today | modelled | 71,720 | −5,987 |
| spec-conformant, packed, i16 proved | C4, z shift | Γ = κ₁ | today | proved | 75,487 | −2,220 |
| typical, I16 cells, P1 checks | typical | kept | I16 | — | 64,215 | −13,492 |

At the study head (`98441de2e`, packed folds in the mode by default, `OpNorm::Planned`),
fp128 dense:

| row | bytes | vs catalog |
|---|---|---|
| study head headline: typical, `Planned` filters (packed and 256/512, hypothetical) | 63,923 | −13,784 |
| same at `today` (`Γ = κ₁` on packed) | 63,947 | −13,760 |
| + P1 checks | 63,961 | −13,746 |
| study head rigorous: field shift, `Planned`, δ = 5 at L0 and δ = 3 at L2/L5, terminal flagged > i16 | 69,806 | −7,901 |
| **spec-conformant**: C4 + z shift, `today`, P1 checks, terminal fit modelled | **71,724** | **−5,983** |
| spec-conformant, terminal fit proved | 75,487 | −2,220 |
| spec-conformant, `I16` cells, terminal fit modelled | not finished (stopped to free shared memory); at most the next row | |
| spec-conformant, `I16` cells, terminal fit proved | 68,432 | −9,275 |

The `today`-against-filtered difference is within the search's own noise. With the
terminal fit proved and packed folds in the mode, the filtered run came out 64 B *larger*
than the unfiltered one (75,551 against 75,487), because the grid search is not exact.
Treat differences under ~100 B between rows as noise.

The other two cases, at the study head, with packed folds in the mode:

| case (catalog) | study head typical (`Planned`) | typical, `today` | spec-conformant, terminal fit modelled | spec-conformant, terminal fit proved | spec-conformant, `I16` cells, modelled |
|---|---|---|---|---|---|
| fp128 one-hot 2^30 (76,321) | 63,833 (−12,488) | 63,832 | **71,585 (−4,736)** | 75,390 (−931) | 62,568 (−13,753) |
| fp64 dense 2^26 (75,062) | 57,667 (−17,395) | 57,729 | **71,940 (−3,122)** | 75,038 (−24) | not run |

The fp64 typical row is the most optimistic of the three. It also takes the typical
tensor-packing factor 1.5 instead of the spec's 2, picks δ = 5 at L0 and δ = 3 at L3, and
three of its levels fail at the power-of-two bucket (L5 has 0.0 bit of A headroom). Its
apparent 17.4 kB saving is 3.1 kB under the spec's rules.

Reading: with packed folds in the mode at `Γ = κ₁` and spec-conformant caps, fp128 dense
saves about 6.0 kB (7.7%) at today's widths with a modelled terminal fit, and 2.2 kB with
a proved one. With the catalog's packed folds kept it saves 3.1 kB, or nothing if the fit
must be proved. `I16` cells add 5–9 kB of saving in every caps setting, more than any
other lever in the table.

## What must change before quoting

1. Make C4 envelopes the main rows' caps; label typical rows "heuristic completeness".
2. Remove the ê/t̂ and root field shifts from the rigorous row, or add them to the spec first.
3. Price packed A at `Γ = κ₁` (and 256/512 unfiltered) in the main rows. Keep `Planned`
   as a row labelled hypothetical, depending on O-18 and draft PR #544.
4. Enforce the P1 checks in the search: power-of-two δ, power-of-two buckets, ring ≤ 512,
   collision² ≤ 2^84, the accumulator bound, the terminal `i16` fit (state whether proved
   or modelled), and packing monotonicity. Drop the `I32` rows.
5. Small byte fixes: no `sum_sq_z` field (−3 B per projection), λ nonce 3 B (+1 B per level).
6. If multi-chunk schedules are wanted: add the chunk count and V6's factor `C`.

## Reproduction

Private copies: `/tmp/claude-0/s/069108245065/scratchpad/model-audit/tree` (study at
`9d34f3c30`) and `/tmp/claude-0/s/069108245065/scratchpad/model-audit/tree2` (study at
`98441de2e`), each with an `audit <case>` subcommand and environment switches:
`AUDIT_CAPS` (typical | rigorous | provable-tail), `AUDIT_CELLS` (15 for `I16`),
`AUDIT_ZSHIFT_ONLY` (F3), `AUDIT_POW2` (F6), `AUDIT_BUCKET` (F5), `AUDIT_SPEC_TABLE` (ring ≤ 512,
collision² ≤ 2^84), `AUDIT_ACC` (accumulator), `AUDIT_I16` (reject terminals over `i16`),
`AUDIT_PACKED`/`AUDIT_KEPT` and `AUDIT_OPNORM` (today | shipped/planned | research). Drivers:
`/tmp/claude-0/s/069108245065/scratchpad/model-audit/runs.sh`, `/tmp/claude-0/s/069108245065/scratchpad/model-audit/runs2.sh`,
`/tmp/claude-0/s/069108245065/scratchpad/model-audit/runs3.sh`. Outputs are in
`/tmp/claude-0/s/069108245065/scratchpad/model-audit/runs/`. Shipped-table parser:
`/tmp/claude-0/s/069108245065/scratchpad/model-audit/parse_l2.py`. The switches are audit
probes, not proposed code. The target directories were deleted after the runs; rebuild with
`acargo build --release -p akita-planner --features catalog-security --example
projected_l2_study` from either tree. The scripts expect the binaries under
`/home/user/targets/model-audit{,2}`.
