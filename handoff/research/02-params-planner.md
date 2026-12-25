# 02 — Parameter selection, planner and SIS sizing on `main` (read-only map)

Scope: `/home/user/akita` (branch `main` checkout). Everything below is read from code/specs/artifacts;
nothing was built or run with cargo. Paths are relative to `/home/user/akita` unless absolute.
Statements marked **(inferred)** are my own derivations/arithmetic, not statements found in the repo.

Gaps: `specs/guided-schedule-adaptation.md` and `specs/setup-offloading-planner.md` were only
skimmed by heading (they concern schedule adaptation and setup offloading, not norms);
`crates/akita-params/src/sis/honest_fold_policy.rs` lines 130–906 (one-hot fold policy details) not read;
the L∞ estimator internals (`lattice.rs`, `optimizer.rs`, `simulator/`) not read beyond the public API.

---

## 0. Headline findings

1. **`main` already has a "selective L2" route** (spec status *implemented*, PR #369,
   `specs/selective-l2-fold-security-sizing.md:8`). It is much narrower than the proposed change:
   it prices **only the A-role folded response `z`**, **only at fold level ≥ 3**, one claim, one chunk,
   fold basis ≥ 8, evaluation-trace openings; it **keeps the digit range proof** and adds an exact
   squared-norm sum on top. `t̂` (B) and `ê` (D) are always L∞/gadget-anchor sized. The spec lists
   "Global L2 replacement" and "Four-square inequality proof" as *rejected/deferred alternatives*
   (`specs/selective-l2-fold-security-sizing.md:158-168`, `:1390-1394`, `:1414-1418`).
2. **Exact L2 is sound today only because the range proof gives a public per-coefficient bound**
   that makes the field sum of squares equal the integer one (`Direct`: `len·max² < q`;
   `LimbGram` for small fields) — `crates/akita-params/src/sis/physical_l2.rs:265-316`. Removing the
   digit range proof removes that no-wrap precondition; a projection (integer-lift) argument is the
   replacement. **A crate for exactly that exists on `main`: `crates/akita-projection`** (structured
   ternary FastBool projection, Q64 + Q128, 136-bit certified lift soundness, certified honest-abort
   tiers up to 2^-129) — but nothing depends on it yet (only its own `Cargo.toml` and the workspace
   `Cargo.toml` mention it).
3. **Two different basis knobs exist**: `log_basis_inner` (A/source digits, 3..=16) and
   `log_basis_open` (B/D digits **and** `z` digits **and** the stage-1 range-check radix, 3..=6, root
   pinned to 3). The second one is what the range check forces small, and it is what drives
   `δ_open` = 43/26/22 digits (q128) or 22/16/13/11 (q64) and `δ_fold` = 9 at the dense root.
4. **Where the witness goes** (default 128-bit dense, nv=26, root fold): next witness 31.0M field
   coefficients = `z` 18.9M (61 %) + `t̂` 11.3M (36 %) + `ê` 0.70M (2 %) + tails. The blow-up factors are
   `δ_commit·δ_fold = 8·9` on `z` and `δ_outer = 43` on `t̂`. The root fold contracts only 2.16×.
5. **Completeness today is heuristic/model-based** for the L2 route (3 % empirical model envelope +
   Markov 1/40 + 4096 nonce grinds) and sub-Gaussian for L∞ (p = 1/8 target per attempt, with a caveat
   that operator-norm-filtered challenges rely on measured covariance). `akita-projection` already
   ships *certified* honest-abort tiers; `FoldFailureTarget::OneShot` and
   `FoldResponseSearch::OneShot` are existing-but-unused seams for a provable no-grind bound.
6. **The Euclidean SIS table is narrow**: ring dims {32,64,128,256,512}, collision buckets
   `2^1..2^84`, rank ≤ 20. Root A dims are 1024 (fp128) / 2048 (fp64) → no L2 cell; large-basis
   `t̂`/`z` at the root quickly approaches `2^84`. Empirical rank law from the table **(inferred)**:
   rows `n_rank·d ≈ 70·(log2 C_2)² / log2 q` — i.e. q64 needs ~2× the rows of q128 for the same norm.

---

## 1. What is a "schedule"

A schedule is the public, precomputed plan for one opening shape: one root fold, zero or more
recursive folds, and a clear terminal. It is produced offline by `akita-planner`, checked in as
canonical JSON (`artifacts/schedules/*.aks`), indexed in `artifacts/schedule-catalog.tsv`, embedded by
`akita-schedules`, and looked up at runtime by `ScheduleLookupKey`
(`crates/akita-params/src/schedule/profiles.rs:422-431`). Book: "The schedule is a public plan chosen
before proving. It records the bases, digit counts, matrix sizes…" (`book/src/foundations/gadget-decomposition.md:273-275`).

### 1.1 Top-level structs (`crates/akita-params/src/schedule.rs`)

```rust
pub struct FoldSchedule {                         // schedule.rs:406-414
    root_accumulated_setup_prefix_len,            // setup prefix carried into root
    root:            FoldParams,
    recursive_folds: Vec<FoldParams>,
    terminal:        TerminalFoldParams,
}
pub struct FoldParams {                           // schedule.rs:60-69
    params:             CommittedGroupParams,     // everything about this level's commitment+opening
    input_witness_len:  usize,                    // field coefficients consumed
    output_witness_len: usize,                    // field coefficients of next-level witness
}
pub struct TerminalFoldParams {                   // schedule.rs:99-113
    blocks:   BlockGeometry,
    inner:    InnerRoleParams,                    // A matrix + source digits
    fold:     GadgetDigits,                       // (log_basis, num_digits) of the clear response
    fold_challenge_config: SparseChallengeConfig,
    response_shape: …,                            // z_coords, e/t field elems, z_linf_cap, rice bits, payload bytes
    input_witness_len: usize,
}
```
Other: `FoldScheduleEstimate` (`schedule.rs:892-909`), `PlannedFoldSchedule` (`schedule.rs:942-946`);
`TERMINAL_RESPONSE_MIN_TARGET_RETAIN = 1/2` (`schedule.rs:119-120`);
`fold_requires_coefficient_packing(level, chunks) = level < 2 || chunks > 1` (`schedule.rs:22-24`);
coefficient packing requires an L∞ A route (`schedule.rs:820-824`).

### 1.2 Per-level structs

| Struct | File:line | Fields (meaning) |
|---|---|---|
| `CommittedGroupParams` | `crates/akita-params/src/layout/params.rs:93-132` | `groups: FoldGroups` (per-group commit+open params), `open_matrix: OpenCommitMatrixParams` (D), `payload_mode` (Compressed/Raw), `ring_relation_mode` (QuotientLift / ReducedEvaluation), `source_encoding`, `witness_chunk: ChunkedWitnessCfg`, `successor_block_len`, `witness_chunk_ends`, `eval_blinding_cols` |
| `GroupCommitPhaseParams` | `crates/akita-params/src/schedule/profiles.rs:82-111` (VERSION 4) | `group: PolynomialGroupLayout`, `blocks: BlockGeometry`, `outer_slice_count`, `inner: InnerRoleParams` (A), `outer: OuterRoleParams` (B), `blinding_cols`. Validation: A width = `positions_per_block × inner.num_digits` (`:299-311`) |
| `GroupOpenPhaseParams` | `crates/akita-params/src/layout/params/precommitted.rs:161-172` | `profile`, `opening: GroupOpeningPlan`, `setup_natural_len` |
| `GroupOpeningPlan` | `…/precommitted.rs:104-115` | `opening_method` (`EvaluationTrace` \| `SubringCoefficientPacking{challenge_subring_dimension}`, `:15-23`), `fold_challenge_config`, `log_basis_open`, `num_digits_open` (δ_open), `num_digits_fold` (δ_fold) |
| `BlockGeometry` | `crates/akita-params/src/layout/geometry.rs:27-34` | `live_ring_elements_per_claim` (N), `positions_per_block` (M), `live_blocks` (B = ⌈N/M⌉) |
| `GadgetDigits` | `…/geometry.rs:150-155` | `log_basis`, `num_digits`; validity requires a `SignedDigitKernel` for the basis and depth ≤ field width (`:178-189`) |
| `RoleParams<M>` | `…/geometry.rs:233-238` | `digits: GadgetDigits`, `matrix: M`; aliases `Inner/Outer/OpenRoleParams` (`:202-208`) |
| `InnerCommitMatrixParams` | `crates/akita-params/src/sis/ajtai_key.rs:128-132` | `output_rank` (n_A), `input_width`, `security_route: InnerCommitSecurityRoute` |
| `LinfCommitMatrix<R>` (B, D) | `…/ajtai_key.rs:487-504` | `output_rank`, `input_width`, `sis_table_key` |
| `InnerCommitSecurityRoute` | `crates/akita-params/src/sis/physical_l2.rs:154-163` | `Linf(SisTableKey)` \| `L2 { table_key: SisL2TableKey, response_l2_sq_cap, norm_proof_shape }` |
| `PhysicalL2NormProofShape` | `…/physical_l2.rs:138-148` | `Direct{physical_response_len}` \| `LimbGram{physical_response_len, block_len, limb_count}` |
| `DecompositionParams` | `crates/akita-params/src/config.rs:13-…` | `log_basis`, `log_commit_bound` (declared root source bit-width; drives A digit depth and the source-moment model), `log_open_bound: Option<u32>` (opening values `t̂`/`ŵ` and setup prefixes are genuine field elements ⇒ field width) |

Constraint worth knowing: the opening basis must dominate the outer basis
(`layout/params.rs:364-368`), and D digits share `shared_d_digit_log_basis` (`layout/params.rs:80-86`).

### 1.3 Roles / notation used below

- **A (inner)**: commits the source `s` (decomposed with `log_basis_inner`, δ_commit digits). Ring dim d_A, rank n_A.
- **B (outer)**: commits `t̂` = digits of `t = A·s` (per block). Ring dim d_B, rank n_B, digits δ_outer at `log_basis_open`.
- **D (open)**: commits `ê` (= `ŵ`, opening-value digits). Ring dim d_D, rank n_D, digits δ_open at `log_basis_open`.
- **z**: folded response `z = Σ_i c_i·s_i`; at a non-terminal level its δ_fold balanced digits at
  `log_basis_open` are committed inside the next witness; at the terminal it is sent in the clear.

### 1.4 Next-level witness layout

`specs/role-native-projected-digit-layout.md:39-56`: per chunk `[group: Z | E | T] …`, then shared native
`R` rows (quotient), then zero suffix. Exact coefficient lengths (`…:264-281`,
code `crates/akita-params/src/witness.rs:1045-1075`):

```
L_Z = M · δ_commit · δ_fold · d_A                       (complete copy per chunk)
L_E = claims · chunk_live_blocks · δ_open · opening_physical_coefficient_width
L_T = claims · chunk_live_blocks · n_A · δ_outer · d_A
```
`MAX_WITNESS_CHUNKS = 64` (`witness.rs:1173`).

---

## 2. "Log basis" today

### 2.1 Definition

`b = 2^ℓ`, balanced signed digits in `[-b/2, b/2 - 1]`; `ℓ` is stored as `log_basis`
(`book/src/foundations/gadget-decomposition.md:63-121`). Digit math lives in
`crates/akita-params/src/sis/decomposition_digits.rs`:

| Function | Lines | Meaning |
|---|---|---|
| `num_digits_for_linf_cap` | 140-156 | smallest depth whose balanced range covers a cap |
| `balanced_digit_max` / `balanced_digit_abs_max` | 165-173 / 186-192 | max representable magnitude |
| `balanced_digit_interval_diameter` | 207-216 | `b^n − 1` (max difference of two n-digit values) |
| `compute_num_digits_field_width` | 272-278 | `⌈field_bits / log_basis⌉` |
| `num_digits_inner` | 302-309 | root: from `log_commit_bound`; recursive: 1 digit at the incoming basis |
| `num_digits_open` | 329-335 | from `log_open_bound` (field width) |
| `decomposed_s_block_ring_count` | 339-344 | `M · δ_commit` |

### 2.2 The two knobs and their ranges

- `PlannerPolicy.inner_basis_range` and `.opening_basis_range` (`crates/akita-schedules/src/runtime.rs:195-221`),
  sourced from `CommitmentConfig::inner_basis_range()` / `opening_basis_range()`
  (`crates/akita-config/src/lib.rs:453-459`).
- Preset values (`crates/akita-config/src/proof_optimized.rs:22-43`): opening `3..=6`;
  inner max 16 (q32: 10). `MAX_I16_LOG_BASIS = 16` (`crates/akita-params/src/signed_digit.rs:10`) is the
  hard digit-kernel limit — digits are stored as `i16`.
- Per-level search (`crates/akita-planner/src/policy.rs`):
  - `InnerBasisSource::search_range` (`:20-35`): raw root coefficients sweep `min..=min(max, log_bound)`;
    one-hot is pinned to `min`; a recursive witness (`BalancedDigits{log_basis}`) is pinned to the
    basis it was produced in, and re-decomposition at another basis is an error (`:37-57`).
  - `log_basis_search_range_at_level` (`:59-66`): **level 0 opening basis is pinned to the configured
    minimum (3)**; later levels sweep `min..=max`.
  - `suffix_dp/candidates.rs:446-477`: the opening basis at a level must also be ≥ the incoming
    witness basis (`min_open_basis.max(state.current_lb)`, `:509`), so bases are **non-decreasing down
    the recursion** (3 → 3 → 5 → 5 → 6 → 6 in the worked example).
- Stage-1 digit-range plan supports only bases {4, 8, 16, 32, 64}
  (`crates/akita-params/src/layout/digit_range.rs:145-154`) — this is the real reason
  `log_basis_open ≤ 6`.

### 2.3 Digit counts per role

| Quantity | Value | Where |
|---|---|---|
| δ_commit (A, root) | `⌈log_commit_bound / log_basis_inner⌉` (fp128 dense: 128/16 = 8; fp64 dense: 4; one-hot: 1) | `decomposition_digits.rs:302-309`, `policy.rs:37-57` |
| δ_commit (A, recursive) | 1 (the witness is already digits) | same |
| δ_outer = δ_t (B) | `⌈field_bits / log_basis_open⌉`: q128 → 43 / 32 / 26 / 22 for ℓ = 3/4/5/6; q64 → 22 / 16 / 13 / 11 | `decomposition_digits.rs:272-278`, `:329-335` |
| δ_open (D) | same as δ_outer (same basis, field-width values) | `layout/params.rs:80-86` |
| δ_fold (z) | `min(universal, num_digits_for_linf_cap(modeled cap))` at basis `log_basis_open` | `crates/akita-planner/src/schedule_params/candidate.rs:134-204` |

### 2.4 How digit depth feeds the next witness and the ranks

- **Width of A**: `M · δ_commit` ring elements (`profiles.rs:299-311`).
- **Width of B**: per slice `blocks · n_A · δ_outer · (d_A / d_B) / slices`
  (`candidate.rs:75-131`, via `CommitmentSliceGeometry`); verified on the catalog row:
  `256·1·43·16/8 = 22016` ✓.
- **Width of D**: `δ_open × live_blocks × claims × (physical_width / d_D)`
  (`layout/params/precommitted.rs:71-100`); `43·256·1·1 = 11008` ✓.
- **Next witness**: `L_Z, L_E, L_T` formulas in §1.4 — linear in `δ_commit·δ_fold`, `δ_open`, `n_A·δ_outer`.
- **A rank**: looked up from the collision bound, which itself contains `b^δ_fold − 1` (L∞ route) —
  so a deeper/larger `z` representation directly raises n_A, which raises `L_T` (n_A multiplies `t`).
- **B/D rank**: looked up from `2^log_basis_open − 1` rounded to anchors
  {3,7,15,31,63,127,255} (`crates/akita-params/src/sis/coverage.rs:27`,
  `norm_bound.rs:28-44`).

---

## 3. Norm-bound algebra today

All in `crates/akita-params/src/sis/norm_bound.rs` unless noted.

### 3.1 What the verifier enforces, per object

| Object | Verifier-enforced bound today | Mechanism |
|---|---|---|
| root source `s` | balanced digits at `log_basis_inner` (dense) or one-hot structure | commit-time admission + stage-1 range on the *next* level only for recursive; root digits are bound through the A relation (source contract `sis/committed_source.rs`, not read in detail) |
| `t̂`, `ê` digits | every committed coefficient ∈ balanced base-`2^log_basis_open` set | stage-1 digit range sumcheck over the whole next witness (`layout/digit_range.rs`, verifier `akita-verifier/src/stages/stage1.rs` per `gadget-decomposition.md:385`) |
| `z` digits (non-terminal) | δ_fold balanced digits at `log_basis_open` ⇒ `|z| ≤` balanced max, differences ≤ `b^δ_fold − 1` | same stage-1 range proof |
| `z` on an L2 route | additionally `‖z‖₂² ≤ response_l2_sq_cap` over the *physical* Z coefficients | fused norm leaf in stage 1 + stage-2 binding (spec `:537-582`) |
| terminal `z` | cleartext: `‖z‖∞ ≤` SIS-certified cap (`certified_terminal_response_linf_cap`, `:156-184`; wire limit `i16::MAX`, `:138`) or exact integer `‖z‖²` ≤ cap on an L2 terminal (spec `:597-609`) | direct check |
| alignment filler | range-checked like any digit; no relation rows | `book/src/how/security.md:293-308` |

### 3.2 Conversion to SIS collision bounds

**A role, L∞ route** (the corrected weak-binding bound; history in
`specs/archive/2026-Q3/weak-binding-norm-fix.md:37-108`):

```
diam        = balanced_digit_interval_diameter(log_basis_open, δ_fold) × num_chunks   = (b^δ_fold − 1)·C
C_inf       = 4 · κ₁ · diam            (response-difference form;  norm_bound.rs:81-86, :206-235)
            = 8 · κ₁ · Z_inf           (response-bound form;       norm_bound.rs:64-72)
collision   = ceil to the smallest audited A cell ≥ C_inf   (rounded_up_role_a_inf_norm, :206-235)
```
`κ₁ = ‖c‖₁` of the fold challenge. Legacy helper `weak_binding_inf_norm = 2·‖c‖₁·‖z‖∞` (`:52-56`).
Rationale (archived spec `:39-70`): the extractor yields `c̄'·(c̄·s) − c̄·(c̄'·s')`, governed by the
**fold-response difference**, not by one short product, and negacyclic division is not norm preserving;
hence only the terminal cleartext level is "anchored". Public basis cited: Hachi Lemma 7 and
SuperNeo (ePrint 2026/242) Theorem 4 (`:110-124`).

**A role, L2 route**:
```
C_2²  = 64 · γ² · S_max          (role_a_collision_l2_sq_for_response_bound, norm_bound.rs:101-108)
```
`γ` = verifier-enforced operator-norm threshold if a certified family exists, else `κ₁`
(`crates/akita-schedules/src/candidate.rs:34-95`). Certified families
(`specs/selective-l2-fold-security-sizing.md:418-421`, `book/src/how/security.md:274-280`):
D64 shell (31×±1, 11×±2), threshold 18; D128 shell (31×±1), threshold 13; 48-bit fixed-point
checker, ≥ 128 bits of challenge space retained. Selection:
`selective_l2_challenge_config(ring_d)` only for 64/128 (`crates/akita-challenges/src/config.rs:107-113`).
Production challenge ladder (`…/config.rs:152-159`): D64 (31,10)*, D128 (31,0), D256 (23,0),
D512 (19,0), D1024 (16,0), D2048 (14,0) — (* the D64 production counts are named constants; the catalog
rows show (31,10) for L∞ folds and (31,11) for L2 folds).

No extra factors: no Hachi logical→physical ψ factor at the physical boundary
(spec `:325-353`, `security.md:221-224`); no width factor — the Euclidean estimator receives
`sqrt(C_2²)` for the *whole* collision vector, width stays in `m` (spec `:355-373`,
`crates/akita-sis-estimator/src/akita.rs` doc on `scalar_sis_from_ring_euclidean`).

**B and D roles**: collision L∞ = `2^log_basis_open − 1`, rounded up to an anchor
(`rounded_up_collision_inf_norm`, `:28-44`); *no challenge factor, no L2 option*.
Planner call sites: `derive_outer_commitment_candidate`
(`crates/akita-planner/src/schedule_params/candidate.rs:75-131`) and
`projected_collision_role_price(Open)` (`crates/akita-schedules/src/candidate.rs:116-141`).

**Honest-response sizing** (not a security input): `FoldWitnessNorms::bounded` (`‖s‖∞ = 2^(ℓ−1)`,
`‖s‖₁ = D·‖s‖∞`; `:310-316`), `fold_witness_beta_inf = claims·blocks·min(‖c‖∞‖s‖₁, ‖c‖₁‖s‖∞)`
(`:362-388`), `fold_witness_linf_cap = min(β_inf, ⌈sqrt(t*²)⌉)` (`:395-418`).

Chunked responses: the A rows bind `z_sum = Σ_chunks z^(c)`, so the target carries the chunk count
(`security.md:226-252`); selective L2 is restricted to one chunk.

### 3.3 Exactly what "selective L2" is

Live on `main` (spec `specs/selective-l2-fold-security-sizing.md`, book `how/security.md:203-291`):

- Typed per-fold route enum (§1.2). Eligibility (`crates/akita-schedules/src/candidate.rs:34-95`,
  spec `:48-57`, `:943-956`): `fold_level ≥ 3 && num_claims == 1 && num_chunks == 1 && fold_basis ≥ 8`,
  opening method EvaluationTrace (L2 candidates appended only when not coefficient packing:
  `crates/akita-planner/src/schedule_params/candidate/recursive.rs:733-774`), and **kept only if the L2
  rank is strictly lower than the L∞ rank** (`…/recursive.rs:699`).
- What is proven: exact `Σ z_i² ≤ S_max` over the same physical Z coefficients used for SIS pricing,
  **in addition to** the digit range proof (spec `:158-168`: "does not remove the digit range proof
  from an L2 route", "does not replace Linf with L2 globally", "does not select L2 before fold
  level 3", "does not add four-square slack").
- Proof shapes (`physical_l2.rs:194-316`): `Direct` requires
  `len · (Σ_j (b/2)·b^j)² < q` — the *public digit bound* guarantees no wrap, so the field identity is
  an integer identity; `LimbGram` (small fields) proves blockwise limb Gram inner products with
  `block_len ≤ 4096` (`physical_l2.rs:11`) and `block_len·(b/2)² < q/2`, reconstructing the integer
  norm publicly. No inequality proof is needed because the verifier compares the *public* opened sum
  with the public cap.
- Stage wiring: norm term fused into the last stage-1 leaf (degree leaf+1,
  `layout/digit_range.rs:271-297`); stage-2 binds with η-batching (spec `:551-582`); terminal L2 check
  is a direct integer sum (spec `:597-609`).
- Cap: `S_max = ⌈M_model · q_c · 1.03 · 40/39⌉` (`crates/akita-planner/src/response_model.rs:30`,
  `:43-44`, `:190-200`).
- Model id: `SelectiveL2ResponseModelId::{Disabled, TypedProtocolMomentsV1}`
  (`crates/akita-schedules/src/runtime.rs:21-27`).

Proposed-only / explicitly not on main: L2 for `t̂`/`ê`; L2 at levels 0–2 or under coefficient
packing; dropping the range proof; projection-based norm checks; four-square slack; multi-claim or
multi-chunk L2; D ≥ 256 certified operator-norm families; Euclidean cells at D ≥ 1024.

---

## 4. Completeness heuristics today

| Mechanism | Constant / formula | Where |
|---|---|---|
| Fold-response nonce grinding | 12-bit nonce, `FOLD_RESPONSE_ATTEMPTS = 4096`; exhaustion is a prover error | `crates/akita-params/src/transcript_grinding.rs:16-21`; loop `crates/akita-prover/src/protocol/fold_grind.rs:194-207`; spec `specs/fold-linf-rejection.md:84-113` |
| Universal L∞ cap | `cap = min(β_inf, t*)`, `t*² = 2·B·q_c·s_inf²·⌈ln(2N/(1−p))⌉`, `p = 1/8` | `crates/akita-params/src/sis/fold_linf_cap.rs:14-15`, `:40-61`, `:89-122`; spec `fold-linf-rejection.md:49-82` |
| Typed L∞ (Gaussian-slab) model | per-attempt target 1/40 | spec `selective-l2…:857-923`; `response_model.rs:210-243` |
| L2 cap | `S_max = M·q_c·1.03·(40/39)`; Markov ⇒ accept ≥ 1/40 per attempt *if* the 3 % envelope holds ⇒ `< 2^-149` over 4096 attempts | `response_model.rs:30-66`, `:190-200`; `book/src/how/configuration.md:303-314`; spec `:768-812` |
| Source-moment propagation | typed Z/E/T/R/compression/tensor-packing moments, 7-bit upward rounding | `response_model.rs:48-66`, `:257-262` (`(b²+2)/12` digit moment), fns at `:336-706`; `configuration.md:284-302` |
| Terminal payload budget | Golomb–Rice byte budget also gates acceptance | `fold_grind.rs:60-…`; `layout/proof_size.rs:70-96` |

**Where it is heuristic** (explicit in the repo):

- "The 1.03 factor covers approximations in the normal, field digit, challenge covariance, and finite
  mixing models. It is an empirical completeness margin, not a soundness claim."
  (`book/src/how/configuration.md:316-323`). Component validation found ≤ 2.24 % unfavourable error
  (`:325-329`). Empirical data: 51 L2 responses, cap slack 0.08–10.5 %, attempts 1–6, mean 1.57
  (spec `:1167-1174`).
- Operator-norm-filtered challenges: signs are no longer independent of positions, so the Rademacher
  proof does not literally apply; completeness "rests on the measured covariance" — 0.07 % measured
  defect (`fold-linf-rejection.md:138-144`, `security.md:442-447`).
- Multi-group folds share one nonce; `p = 1/8` is marginal per group, "does not assert independence
  between groups or a joint expected-attempt bound" (`fold-linf-rejection.md:108-113`).
- Soundness is unaffected: "A model error can make proving fail more often, but it cannot make the
  verifier accept a response above the cap" (`security.md:288-291`). Grinding costs no per-fold
  soundness debit — it is absorbed in the RO query budget (`fold-linf-rejection.md:100-106`).

**Existing seams for a provable bound**:

- `FoldFailureTarget::{PerAttempt, OneShot{security_bits, masked_folds}}`
  (`crates/akita-params/src/sis/honest_fold_policy.rs:19-33`), `fold_witness_linf_one_shot_union_ln`
  (`fold_linf_cap.rs:68-87`), `FoldWitnessLinfCapConfig::one_shot_for_fold_coeffs` (`:154-159`),
  `FoldResponseSearch::OneShot → FoldResponseError::FoldOverflow` (`fold_grind.rs:216-226`). These are
  the ZK extension seams (akita#120); **unused on main**.
- `akita-projection` honest-cap tiers: certified abort probabilities `2^-40 … 2^-129` with
  exact-rational moment multipliers (`crates/akita-projection/src/plan.rs:73-168`; 3-layer tiers:
  40 bits ↔ moment order 27, 64 ↔ 36, 80 ↔ 42, 128 ↔ 57, 129 ↔ 58).

**What a provable completeness bound needs (inferred)**:

1. A *deterministic* or tail-certified bound on `‖z‖₂²` given a deterministic bound on `‖s‖₂`
   and a challenge family with a proven moment/operator-norm bound. With a verifier-enforced
   operator norm `γ`, `‖c·s‖₂ ≤ γ‖s‖₂` is deterministic per block, giving
   `‖z‖₂ ≤ γ·Σ_i‖s_i‖₂ ≤ γ·sqrt(B)·‖s‖₂` — a worst-case cap with **zero** failure probability but
   a `sqrt(B)`-to-`B` loss against the typical `q_c·‖s‖²`; or a Hanson–Wright/sub-Gaussian tail on
   the independent-sign families (not the filtered ones) at a `2^-λ` level.
2. A deterministic bound on the source energy at each level — available for digits
   (`len·(b/2)²`) and for the terminal; for *undecomposed* recursive witnesses it must be the
   previous level's **proved** `S_max` (which is exact under an exact-L2 design: the proved cap of
   level i becomes the hard source bound of level i+1 — a real advantage over the L∞ chain).
3. For `t̂`/`ê` digits the bound is deterministic: `‖t̂‖² ≤ len·(b/2)²`; no abort needed.
4. For the projection: the certified honest-abort tier of `akita-projection` already gives
   `Pr[abort] ≤ 2^-abort_bits` for the projected-norm cap `C_z` given `‖z‖² ≤ H_z`.
5. Replace `FOLD_RESPONSE_ATTEMPTS` grinding with `OneShot` where (1)–(4) give ≥ the target bits;
   masked (ZK) folds need this anyway (`FoldFailureTarget::OneShot.masked_folds`).

---

## 5. SIS estimator interface

### 5.1 Offline estimator crate (`crates/akita-sis-estimator`)

- Entry: `estimate(&SisParameters, &EstimateConfig) -> LatticeCost` dispatching on
  `SisNorm::{Euclidean, Infinity}` (`src/lib.rs`, `estimate`); `cost_infinity`, `cost_zeta` for
  fixed-β/ζ L∞ evaluation.
- `SisParameters { n, q: BigUint, m: Option<u64>, length_bound: Bound, norm: SisNorm }`
  (`src/params.rs`), `Bound::{Integer, Float, Rational, SqrtInteger}`.
- Ring → scalar mapping (`src/akita.rs`): `n = rank·d`, `m = width·d`,
  L∞: `length_bound = coeff_linf_bound` (`scalar_sis_from_ring[_wide]`);
  L2: `length_bound = sqrt(collision_l2_sq)` (`scalar_sis_from_ring_euclidean`; doc: the bound covers
  the complete scalar collision vector — do not multiply by width).
- Euclidean cost (`src/euclidean.rs:16-82`): rejects `length_bound ≥ q` ("SIS trivially easy:
  Euclidean length_bound must be below q" — the triviality threshold is `q`, *not* `(q−1)/2`,
  `:98-110`); optimal sub-dimension `d = min(m, ⌊sqrt(n·log q / log δ)⌋)` (`:84-96`); solves for
  root-Hermite δ → BKZ β → ADPS16 quantum cost.
- Policy: `Quantum169BitADPS16` (wire tag 2; BKZ block size ≥ 638; NIST cat. 3 ≙ ML-DSA-65;
  `specs/sis-nist-level3-policy.md:84-98`); calibration table reproduces ML-DSA numbers (`:64-82`).
  FS/challenge-space targets stay at 128 bits (`:13-20`).
- Generators: `examples/infinity_width_table.rs`, `examples/euclidean_width_table.rs`
  (`src/width_table.rs`, `src/euclidean_width_table.rs`: `EUCLIDEAN_RING_DIMS = [32,64,128,256,512]`
  `:26`, buckets `MIN_LOG_BUCKET = 1 … MAX_LOG_BUCKET = 84` `:28-30`).
- Audit: `estimate_schedule_security(&FoldSchedule)` re-prices every SIS occurrence of a schedule
  (`src/schedule_security.rs:86-…`, bound enum `ScheduleSisBound::{Linf, L2Squared}`).

### 5.2 Runtime tables (`crates/akita-params/src/sis`)

- L∞: `SisTableKey { policy, table_digest, modulus_profile, role, ring_dimension, coeff_linf_bound }`
  → max widths per rank 1..=20 (`ajtai_key/table.rs`; spec `specs/sis-quantum128-scalar-n-table.md:397-417`).
  Lookup `min_secure_rank(key, width)`. `SIS_MAX_MODULE_RANK = 20`, `SIS_REQUIRED_MAX_WIDTH = 6.4e12`
  (`coverage.rs:64-67`). A cells: exact response-difference targets for ℓ ∈ 3..=6, ℓ·δ ≤ 33
  (`coverage.rs:34-36`, `MAX_INNER_RESPONSE_DIFFERENCE = 2^33 − 1` `:54`); B/D cells: the 7 anchors.
  Generated tables: `generated_sis_table/{q32,q64,q128}.rs`.
- L2: `SisL2TableKey { policy, table_digest, modulus_profile, ring_dimension, collision_l2_sq }`
  (`l2_table.rs:35-42`), bucket = next power of two (`ceil_supported_l2_collision_sq`, `:50-58`),
  `min_secure_l2_rank(key, width)` (`:92-105`). Generated: `generated_l2_sis_table/{q32,q64,q128}.rs`.
- Changing role bounds requires regenerating cells and schedules in the same change; table digest
  and catalog identity must change (`sis-quantum128-scalar-n-table.md:551-554`).

### 5.3 How the planner calls it

The planner never runs the estimator online ("online lattice estimation" is a non-goal,
`fold-linf-rejection.md:171-176`). It calls table lookups only:

- A, L∞: `rounded_up_role_a_inf_norm` → `InnerCommitMatrixParams::try_new_with_min_rank`
  (`crates/akita-planner/src/schedule_params/candidate.rs:134-204`).
- A, L2: `selective_l2_inner_matrix` → `role_a_collision_l2_sq_for_response_bound` →
  `sis_l2_table_key_for_collision_sq` → `try_new_l2_with_min_rank`
  (`crates/akita-schedules/src/candidate.rs:34-95`).
- B: `rounded_up_collision_inf_norm(Outer, d_B, log_basis_open)` + slice geometry width
  (`…/candidate.rs:75-131`). D: `projected_collision_role_price(Open)`
  (`akita-schedules/src/candidate.rs:116-141`).

### 5.4 What the Euclidean table says (extracted from `generated_l2_sis_table`, my script)

Minimum rank at which the admissible width is unbounded (≥ 6.4e12), by `log2(C_2²)`:

| family, d | 2^24 | 2^36 | 2^44 | 2^48 | 2^52 | 2^60 | 2^68 | 2^76 | 2^84 |
|---|---|---|---|---|---|---|---|---|---|
| q128, d=64  | 2 | 3 | 4 | 5 | 6 | 7 | 9 | 11 | 14 |
| q128, d=128 | 1 | 2 | 2 | 3 | 3 | 4 | 5 | 6 | 7 |
| q128, d=256 | 1 | 1 | 1 | 2 | 2 | 2 | 3 | 3 | 4 |
| q128, d=512 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 2 |
| q64,  d=64  | 3 | 5 | 8 | 9 | 11 | 14 | 18 | — (>20) | — |
| q64,  d=128 | 2 | 3 | 4 | 5 | 6 | 7 | 9 | 11 | 14 |
| q64,  d=256 | 1 | 2 | 2 | 3 | 3 | 4 | 5 | 6 | 7 |
| q64,  d=512 | 1 | 1 | 1 | 2 | 2 | 2 | 3 | 3 | 4 |

Observations **(inferred)**:

- Past a small threshold the Euclidean width is unbounded (the attack uses its optimal sub-dimension),
  so L2 pricing is essentially **width-independent but energy-dependent**; the L∞ table is the
  opposite (tiny bound, width-sensitive: q128 d=64 `C=7` allows width 76,306 at rank 1; `C=255`
  only 16 at rank 1, 42,604 at rank 2 — `generated_sis_table/q128.rs:21,26`).
- Row law: `rank·d ≈ 70·(log2 C_2)²/log2 q`. q64 costs ≈ 2× the rows of q128 at equal norm.
- Consequence: L2 is *not* automatically cheaper for a very wide, tiny-digit vector. Example: root
  `t̂` of the fp128 dense row has 22016·64 = 1.41M coefficients at basis 8; worst-case energy
  `1.41M·16 ≈ 2^24.4`, collision `4·S ≈ 2^26.4` ⇒ q128 d=64 rank 2, whereas L∞ (`C=7`) gives rank 1.
  L2 wins when it lets the *basis grow* (fewer digits) or when the vector is short (late folds).

---

## 6. Planner search space and cost model

### 6.1 Structure

Offline suffix DP (`crates/akita-planner/README.md`; `src/schedule_params/suffix_dp*.rs`).
Per level the planner enumerates:

- inner basis (range §2.2) and opening basis (`suffix_dp/candidates.rs:446-477`);
- block split `(M, B)` / position bits (`candidate/recursive.rs:426-531` `walk_splits`);
- ring dimensions per role from `RingDimensionSchedule` (`akita-schedules/src/runtime.rs:176-184`;
  presets `crates/akita-config/src/proof_optimized/{fp64,fp128}.rs`: fp128 dense A ∈ [64..1024],
  B/D ∈ [64,128]; fp64 dense A ∈ [64..2048], B/D ∈ [64,128,256]; suffix dims [64,128]);
- opening method (`candidate/opening.rs`: EvaluationTrace / SubringCoefficientPacking);
- payload mode, relation mode, witness chunking, setup offloading (specs
  `setup-offloading-planner.md`, `guided-schedule-adaptation.md`);
- A security route (L∞ always; L2 appended by `append_selective_l2_candidates`,
  `candidate/recursive.rs:604-731`).

Limits: `MAX_RECURSION_DEPTH = 12` (`runtime.rs:290`), `ADAPTIVE_SEARCH_LEVELS = 2` (`:187`; split
frontiers are retained only for the first search levels, `suffix_dp/candidates.rs:497-503`).
`PlannerPolicy` (all knobs incl. `sis_l2_table_digest`, `selective_l2_response_model`,
`inner_basis_range`, `opening_basis_range`): `runtime.rs:195-221`.

Core candidate derivation (`candidate/recursive.rs:169-297` `candidate_core`):
`width_s = M·δ_commit`, `num_fold_coeffs = width_s·d_A·chunks`, modeled L∞ cap →
`derive_inner_commitment_candidate` (δ_fold + A rank) → `opening_d_segment_width` → D price → B price →
`witness_unit_lengths` → next witness length → recursion.

### 6.2 Objective

`ProofCost { payload_bytes, nonce_bytes, nonce_bits, expanded_query_count, work_elements }`
(`crates/akita-planner/src/schedule_params.rs:372-380`) with

```
exact_score = (payload_bytes + nonce_bytes) · 2^18 + work_elements      (schedule_params.rs:12, :477-485)
work_elements = Σ fold output-witness elements + Σ direct setup-scan work
direct_setup_scan_work = 2·natural_field_len + 64·⌈natural_field_len / base_ring_dim⌉   (schedule_params.rs:16-30)
```
compared inside setup-capacity buckets by `CompleteObjectiveBound::{SetupFirst, PaddedSetupEnvelopeFirst}`
(`schedule_params/objective.rs:9-33`), selection policies `…V5` / `…V6` (`runtime.rs:65-72`),
cost model id `NoncePayloadAndSetupEnvelopeV2` (`runtime.rs:14-17`).

**Prover work is priced only as "output witness elements"** — one unit per next-witness field
coefficient, independent of sumcheck degree, basis, ring dimension, or commitment cost.

### 6.3 Where the digit-range check is priced

- Bytes: `stage1_proof_bytes` (`crates/akita-params/src/proof_size.rs:26-42`):
  `Σ_stages (rounds·degree·elem + child_claims·elem) + elem + [norm: 16 + (subclaims+virtual_evals)·elem + rounds·degree·elem]`;
  shape from `DigitRangePlan::new(1 << log_basis_open)` (`proof_size.rs:158-195`), i.e. product-stage
  arities `ℓ=2,3: []; 4: [2]; 5: [4]; 6: [2,4]`, leaf degree 4 (2 for base 4)
  (`layout/digit_range.rs:170-209`), norm leaf degree = leaf+1 (`:271-297`).
  Level total: opening payload + stage 1 + stage 2 (`rounds × degree 3`) + next outer commitment + 1
  next-witness evaluation (`proof_size.rs:93-122`); wrapper
  `nonterminal_level_payload_bytes` (`akita-schedules/src/runtime.rs:532-581`).
- Prover time: **not priced separately** — only through the output-witness element count. The
  range-check degree (4–5 per round over the whole witness) is invisible to the objective.
- Terminal: `terminal_response_max_bytes` / `terminal_response_planner_bytes`
  (`crates/akita-params/src/layout/proof_size.rs:25-96`).

### 6.4 What must change

**(a) No decomposition / larger basis at early levels**

| Change | Code |
|---|---|
| Decouple the three meanings of `log_basis_open` (B/D digit basis, `z` digit basis, stage-1 radix) | `GroupOpeningPlan` (`layout/params/precommitted.rs:104-115`), `shared_d_digit_log_basis` + "opening basis dominates outer basis" (`layout/params.rs:80-86`, `:364-368`), `TerminalFoldParams::from_expanded_group` (`schedule.rs:168-171`) |
| Allow `δ_fold = 1` with an *undecomposed* `z` (a response-representation enum instead of `GadgetDigits`) | `witness_unit_lengths` (`witness.rs:1045-1075`), `derive_inner_commitment_candidate` (`akita-planner/src/schedule_params/candidate.rs:134-204`), `num_digits_for_linf_cap` users |
| Basis range and per-level pinning | `PROOF_OPTIMIZED_LOG_BASIS_{MIN,MAX}`, `…INNER_LOG_BASIS_MAX` (`akita-config/src/proof_optimized.rs:22-43`); `log_basis_search_range_at_level` (root pinned to min) and `InnerBasisSource` (`akita-planner/src/policy.rs:8-66`); monotone-basis rule `min_open_basis.max(state.current_lb)` (`suffix_dp/candidates.rs:509`) |
| Recursive source is no longer "balanced digits at basis ℓ": the next level's A source is a raw bounded-energy vector | `InnerBasisSource::BalancedDigits` (`policy.rs:8-57`), `num_digits_inner` (`decomposition_digits.rs:302-309`), `FoldWitnessNorms::bounded` (`norm_bound.rs:310-316`), `CommittedSourceEncoding` (`schedule/profiles.rs:15-24`) |
| Digit storage width: `i16` kernel limit (ℓ ≤ 16); undecomposed `z`/large digits need i32/i64 or field storage | `signed_digit.rs:10-36` (`MAX_I16_LOG_BASIS`), `TERMINAL_RESPONSE_WIRE_LINF_LIMIT = i16::MAX` (`norm_bound.rs:138`), `GadgetDigits::validate` (`geometry.rs:178-189`) |
| Stage-1 plan only knows bases 4..64 | `DigitRangePlan` (`layout/digit_range.rs:145-209`), `nonterminal_level_layout` (`proof_size.rs:158-195`) |
| L∞ A-cell coverage assumes ℓ ∈ 3..=6, ℓ·δ ≤ 33; B/D anchors stop at 255 | `coverage.rs:27-54` — irrelevant once those roles are L2-priced, but the L∞ fallbacks remain |

**(b) Per-role exact-L2 bounds (z, t̂, ê)**

| Change | Code |
|---|---|
| B and D get a route enum (today `LinfCommitMatrix<R>` hard-codes `sis_table_key`) | `ajtai_key.rs:487-504`; `OuterCommitMatrixParams`/`OpenCommitMatrixParams`; `derive_outer_commitment_candidate` (`candidate.rs:75-131`); `projected_collision_role_price` (`akita-schedules/src/candidate.rs:116-141`) |
| New collision formulas for B/D: plain binding ⇒ `C_2² = 4·S_role` (difference of two openings each of energy ≤ S) **(inferred — no challenge factor, mirroring today's `2^ℓ − 1` difference bound)** | new fns next to `role_a_collision_l2_sq_for_response_bound` (`norm_bound.rs:101-108`) |
| Lift the selective-L2 gates (level ≥ 3, 1 claim, 1 chunk, basis ≥ 8, ET only, "only if rank drops") | `selective_l2_inner_matrix` (`akita-schedules/src/candidate.rs:34-95`), `append_selective_l2_candidates` (`recursive.rs:604-731`, rank gate `:699`), `derive_best_fold_candidates` (`:733-774`), packing-requires-L∞ check (`schedule.rs:820-824`) |
| Challenge mass γ for d_A ∉ {64,128} | `selective_l2_challenge_config` / `selective_l2_operator_norm_rejection` (`akita-challenges/src/config.rs:107-128`) — today γ falls back to ‖c‖₁ (D256: 23, D512: 19, D1024: 16, D2048: 14) |
| Euclidean table domain: dims > 512, buckets > 2^84, more roles; digest change | `l2_table.rs:35-105`, `akita-sis-estimator/src/euclidean_width_table.rs:16-30`, generator example, `generated_l2_sis_table/*`, `PlannerPolicy.sis_l2_table_digest` |
| Deterministic/modeled energy caps for `t̂`, `ê` (digit energy) and exact propagation of proved caps level-to-level | `response_model.rs` (components Z/E/T/R at `:48-53`, `next_source_moment` `:706`), `SelectiveL2ResponseModelId` (`runtime.rs:21-27`) |
| Schedule audit and security re-pricing | `schedule/sis_occurrences.rs`, `akita-schedules/src/audit.rs`, `akita-sis-estimator/src/schedule_security.rs` (`ScheduleSisBound`) |
| Chunked / multi-claim L2 (A binds `z_sum`) — needs an L2 analogue of the chunk-aware target | `security.md:226-252`, `rounded_up_role_a_inf_norm` (`norm_bound.rs:206-235`) |

**(c) Projection + exact-L2 check cost**

| Change | Code |
|---|---|
| Replace `DigitRangePlan`-derived stage-1 shape with a projection+norm shape; bytes = packed `(y_Π, B_z)` per checked object + fused sumcheck of the new degree | `stage1_proof_bytes` (`proof_size.rs:26-42`), `NonterminalLevelLayout` (`:46-54`, `:93-122`, `:158-195`), `Stage1StageShape`/`PhysicalL2NormProofWireShape` (`layout/digit_range.rs:84-100`), `nonterminal_level_payload_bytes` (`runtime.rs:532-581`) |
| Use `ProjectionPlan::select_for_modulus(q, nu_z, h_z_bound, z_abs_cap, honest_abort_bits)` and its `packed_response_bytes()`, `num_outputs()` as the single sizing owner | `crates/akita-projection/src/plan.rs:530-…`, accessors `:805-930` |
| Price verifier work for projection evaluation (the objective has no verifier term today) and prover work per object with a degree weight | `ProofCost` / `WORK_ELEMENTS_PER_OBJECTIVE_BYTE` (`schedule_params.rs:12`, `:372-485`), cost-model id (`runtime.rs:14-17`) — a new `PlannerCostModelId` variant (enum is identity-bearing) |
| Two-stage sumcheck (z-norm first, then relations + t̂/ê norms) changes round counts per level | `SumcheckShape::new(rounds, 3)` for stage 2 (`proof_size.rs:158-195`), `stage3_setup_product_bytes` (`:211-224`) |
| Completeness policy: `OneShot` target instead of grind | `FoldFailureTarget` (`honest_fold_policy.rs:19-33`), `transcript_grinding.rs:16-21`, `fold_grind.rs:194-226` |
| Catalog/identity: protocol epoch (6 today in `.aks`), policy digest, table digests, all `artifacts/schedules/*` regenerated | `artifacts/schedule-catalog.tsv`, `akita-planner/README.md` generation commands |

---

## 7. Field tiers and "norm wraps mod q"

### 7.1 Moduli

| Profile | q | challenge/claim ext. degree | Where |
|---|---|---|---|
| `Q32Offset99` | 2^32 − 99 | 4 | `sis/ajtai_key/table.rs`, `coverage.rs:89-95` |
| `Q64Offset59` | 2^64 − 59 | 2 | same; `akita-projection/src/plan.rs:43` |
| `Q128Offset6A23801F` | 2^128 − 1780711455 | 1 | same; `akita-projection/src/plan.rs:37` |

Field configs: `crates/akita-config/src/proof_optimized/{fp64,fp128}.rs` (and fp32).

### 7.2 Where wrap is discussed today

- **Direct L2 shape**: integer soundness requires the worst-case sum under the public digit bound to
  stay below q: `len·(Σ_j (b/2)·b^j)² < q` (`physical_l2.rs:265-294`; spec `:479-492`). Then
  `Σ z_i² mod q` *is* the integer norm.
- **LimbGram** for small fields: every block inner product `|I_jk| < q/2`
  (`block_len·(b/2)² < q/2`), centered lift, integer reconstruction over limbs
  (`physical_l2.rs:295-316`; spec `:494-535`).
- **Euclidean SIS triviality**: `length_bound < q` (`akita-sis-estimator/src/euclidean.rs:16-23`,
  `:98-110`) ⇒ `C_2² < q²`.
- **Terminal**: integer sum computed directly by the verifier on decoded coefficients (spec `:597-609`).
- **Projection crate** (`crates/akita-projection/src/plan.rs:8-21`): integer lift
  `Q_z = ⌈(C_z+1)·2^64/ρ_lb⌉` must satisfy `Q_z < q` and `2^{ν_z}·Q_z < (q − Q_z)²`; Lemma B
  `fan_in_i·(τ_i − 1) ≤ (q−1)/2` (modular non-wraparound per layer); comparison-chain non-clipping
  `9·C_z < q²`, `9·Q_z·peak ≤ q²`; deterministic `i64` non-overflow from `|z_a| ≤ z_abs_cap`
  (`z_abs_cap ≤ 2^31`, `h_z_bound < q`, `ν_z ∈ 10..=26`; `plan.rs:49-52`, `:536-556`).
  Verifier-side integer checks on the clear response (`codec.rs:35-72`): `sum_sq_z ≤ H_z`,
  `|y_{g,j}| ≤ ⌊sqrt(C_z)⌋`, per-group `Σ_j y² ≤ C_z`.

### 7.3 When is "exact L2 over the field" sound? (inferred synthesis)

A field identity `Σ_i z_i² ≡ S (mod q)` implies the integer statement `‖z‖₂² = S` **only if** an
independent argument bounds the integer value below q. Options:

1. *Public coefficient bound* (today): range proof gives `|z_i| ≤ Z`, need `len·Z² < q`.
   q128 has huge headroom (`2^26` coefficients of size `2^50` still fit); q64 does not
   (`2^21` coefficients of magnitude `2^22` already reach `2^65`), hence LimbGram; q32 always needs limbs.
2. *Projection / integer lift* (proposed; `akita-projection`): a random structured ternary projection
   `y = Πz` is sent in the clear and checked as integers; the certificate says that if the centered
   lift of `z` had squared norm above `Q_z`-scale, the projection bound fails except with
   `2^-136`; then `2^{ν_z}·Q_z < (q − Q_z)²` rules out wrap of the exact sum of squares, so the
   field value `B_z = Σ z_a²` is the integer norm. This removes the need for any per-coefficient
   range proof. Preconditions per modulus are the plan's exact-rational checks; Q64 needs the wider
   fallback topologies ("high-energy Whiteout responses", `plan.rs:333-346`, `:375-…`).
3. *No range proof and no projection*: unsound — an adversary can pick a huge-norm `z` whose squares
   sum to a small residue.

Extra constraints specific to this codebase **(inferred)**:

- `h_z_bound < q` (`plan.rs:546-550`): the admitted squared norm of each checked object must be
  below the modulus (necessary; the binding condition is `Q_z < q`, next bullets).
- **What is extractable is the exact norm, not the projection bound.** The clear response carries
  `sum_sq_z = B_z = Σ_a z_a²` ("Exact squared Euclidean norm", `codec.rs:19-25`) checked against
  `H_z` (`codec.rs:48-50`); the projection `y_Π` only certifies the coarse lift bound `Q_z` that
  rules out wrap. So the SIS collision should be priced from the **exact** cap `H_z` (as today's
  `64·γ²·S_max`), with no projection slack in the norm — provided the fused sumcheck binds `B_z` to
  the committed coefficients.
- **The projection gap is an admissibility constraint instead**: `C_z = ⌈H_z·mult/2^32⌉`,
  `Q_z = ⌈(C_z+1)·2^64/ρ_lb⌉ < q` (`plan.rs:625-650`). For the primary 3-layer topology
  (`ρ ≈ 16.57`; multipliers 456451947108476/2^32 ≈ 1.06e5 at 40-bit abort …
  2030074128612032/2^32 ≈ 4.7e5 at 128-bit abort; `plan.rs:112-139`, `:170-187`) this means
  `H_z ≲ q / 2^12.6` (40-bit abort) to `q / 2^14.8` (128-bit abort). q128: `H_z ≲ 2^113` — never
  binding. **q64: `H_z ≲ 2^49–2^51`** with the primary topology (the Q64 fallback topologies have other
  ratios, not computed here). A dense undecomposed root `z` on fp64 (`≈ 2^61`, §8.4) is **not
  admissible as one projected object**; it would need per-chunk projections with per-chunk exact
  norms, or more decomposition.
- Also `z_abs_cap ≤ 2^31` (deterministic `i64` non-overflow of the layered projection,
  `plan.rs:551-555`) and `ν_z ≤ 26` (≤ 67M coefficients per projected object).
- The sum-of-squares condition `2^{ν_z}·Q_z < (q − Q_z)²` is slack for q128 and not the binding one
  for q64 (`Q_z < q` binds first).
- Packed response size per projected object: `num_outputs·elem_bits + sum_sq_z_bits` bits
  (`plan.rs:893-905`); with 160 outputs and `elem_bits ≈ ½·log2(C_z)+1` this is ≈ 0.5 kB for a suffix
  `z` (`H_z ≈ 2^31`) and ≈ 0.8 kB for `H_z ≈ 2^61` **(inferred arithmetic)**.

---

## 8. Worked examples from the catalog

Source: `artifacts/schedule-catalog.tsv` rows + `artifacts/schedules/*.aks`, decoded with my
scratch script `/tmp/claude-0/s/069108245065/scratchpad/tools/dump_row.py` (protocol epoch 6).
Catalog columns: family, logical key, lookup digest, `setup_fields`, `first_direct_setup_capacity`,
`proof_bytes`, `fold_levels`, row digest, per-level policy string.

Selected catalog totals (setup_fields / first-direct cap / proof bytes / levels):

| family, nv | proof bytes | levels |
|---|---|---|
| fp128_dense nv=14 / 24 / **26** / 28 / 30 / 32 | 71,416 / 76,204 / **77,707** / 78,203 / 79,324 / 79,556 | 6 / 7 / 7 / 7 / 8 / 8 |
| fp128_dense_bounded nv=26 | 76,321 | 7 |
| fp128_onehot nv=20 / 28 / **30** / 32 / 36 / 40 / 44 / 50 | 71,416 / 75,749 / **76,321** / 77,823 / 79,439 / 80,244 / 81,064 / 83,943 | 6 / 7 / 7 / 7 / 8 / 8 / 8 / 9 |
| fp64_dense nv=14 / 20 / **26** / 28 / 30 | 66,513 / 70,971 / **75,062** / 75,617 / 75,849 | 5 / 6 / 7 / 8 / 8 |
| fp64_onehot nv=28 / 30 / 32 | 73,229 / 74,804 / 75,617 | 7 / 7 / 8 |
| fp32_dense nv=26 / 30 | 71,019 / 73,231 | 7 / 7 |

### 8.1 fp128 dense, nv = 26 (77,707 B, 7 levels; setup 2,097,152)

Notation: (N, M, B) = block geometry; "ET" = EvaluationTrace; "PACK(s)" = SubringCoefficientPacking.

| Lvl | in → out witness | (N, M, B) | A: d_A, ℓ_in, δ_c, n_A, width, route | B: d_B, ℓ, δ_t, n_B, width | open: method, chal (±1,±2), ℓ_open, δ_open, δ_fold | D: d_D, n_D, width |
|---|---|---|---|---|---|---|
| L0 root | 67,108,864 → 31,008,704 (÷2.16) | (65536, 256, 256), 8 slices | 1024, 16, 8, 1, 2048, L∞ C=27,380,416,308 | 64, 3, 43, 1, 22016, C=7 | PACK(64), (31,10), 3, 43, **9** | 64, 1, 11008, C=7 |
| L1 | 31,008,704 → 4,131,584 (÷7.5) | (60564, 512, 119), 8 slices | 512, 3, 1, 1, 512, L∞ C=835,380 | 64, 3, 43, 1, 5160 | PACK(64), 3, 43, 4 | 64, 1, 5117 |
| L2 | 4,131,584 → 614,400 (÷6.7) | (64556, 2048, 32) | 64, 3, 1, 5, 2048, L∞ C=208,692 | 64, 5, 26, 2, 4160, C=31 | ET, (31,10), 5, 26, 2 | 64, 1, 832, C=31 |
| L3 | 614,400 → 280,960 (÷2.19) | (9600, 512, 19) | 64, 5, 1, 4, 512, **L2** C₂²=2^46, S_max=3,101,201,330, Direct(32768) | 64, 5, 26, 1, 1976 | ET, (31,11), 5, 26, 3 | 64, 1, 494 |
| L4 | 280,960 → 128,896 (÷2.18) | (4390, 512, 9) | 64, 5, 1, 4, 512, L2 2^45, S_max=1,434,094,671 | 64, 6, 22, 2, 792, C=63 | ET, (31,11), 6, 22, 2 | 64, 1, 198, C=63 |
| L5 | 128,896 → 93,696 (÷1.38) | (2014, 512, 4) | 64, 6, 1, 4, 512, L2 2^46, S_max=2,562,482,807 | 64, 6, 22, 1, 352 | ET, 6, 22, 2 | 64, 1, 88 |
| T | 93,696 | (1464, 256, 6) | 64, 6, 1, 4, 256, L2 2^45, S_max=1,668,080,247, Direct(16384) | — | fold digits (ℓ=6, 2), chal (31,11) | — |

Terminal response shape: `z_coords = 16384`, `z_rice_low_bits = 8`, `z_payload_bytes = 24,576`
(12 bits/coordinate), `e_field_elems = 320`, `t_field_elems = 1280`, `z_linf_cap = null` (L2 route).

**Root next-witness decomposition (my arithmetic from §1.4, checks against `out`)**:
```
L_Z = 256 · 8 · 9 · 1024        = 18,874,368   (60.9 %)
L_E = 256 · 43 · 64             =    704,512   ( 2.3 %)
L_T = 256 · 1 · 43 · 1024       = 11,272,192   (36.4 %)
sum                             = 30,851,072 ;  out − sum = 157,632  (quotient/compression tail)
```
The same for L1 (`δ_fold = 4`): `L_Z = 512·1·4·512 = 1,048,576`; `L_T = 119·1·43·512 = 2,619,904`;
`L_E = 119·43·64 = 327,488`; sum 3,995,968 of 4,131,584 — at L1 **`t̂` is 63 % of the witness**.

**Proof-size contributions (inferred estimate, ±15 %; no per-level byte breakdown is checked in)**:

- Terminal ≈ 24,576 (z, upper bound) + 320·16 + 1280·16 = **≈ 50.2 kB** (≈ 65 % of the proof).
  Of this, `t` (1280 field elements = (B−1)·n_A·d_A = 5·4·64) is 20.5 kB and is *undecomposed*.
- Per non-terminal level (elem = 16 B, rounds = ⌈log2(out)⌉ = 25, 22, 20, 19, 17, 17):
  stage 1 ≈ `64·r+16` (ℓ=3), `128·r+80` (ℓ=5), `160·r+176` (ℓ=6), + ≈ `80·r + small` for an L2 norm
  leaf; stage 2 = `48·r`; next outer commitment `n_B·d_B·16` B (1,024 or 2,048 B); opening payload;
  nonce. ⇒ roughly L0 ≈ 3.9 kB, L1 ≈ 3.5 kB, L2 ≈ 5.7 kB, L3–L5 ≈ 4.5–6 kB each; ≈ 27.5 kB total.
- So: **each fold level costs ≈ 3.5–6 kB; the terminal costs ≈ 50 kB.** Range-check sumcheck bytes are
  ~1.4–3 kB per level (≈ 30–50 % of a level, ≈ 15–20 % of the whole proof).

### 8.2 fp64 dense, nv = 26 (75,062 B, 7 levels; setup 1,441,792)

| Lvl | in → out | (N, M, B) | A | B | open | D |
|---|---|---|---|---|---|---|
| L0 | 67,108,864 → 22,575,488 (÷2.97) | (32768, 128, 256), 8 slices | d=2048, ℓ_in=16, δ_c=4, n=1, w=512, L∞ C=16,642,998,148 | d=128, ℓ=3, δ_t=22, n=1, w=11264, C=7 | PACK(128), (31,0), ℓ=3, δ_open=22, **δ_fold=9** | d=128, n=1, w=11264 |
| L1 | 22,575,488 → 2,089,984 (÷10.8) | (88186, 1024, 87), 2 slices | d=256, ℓ=3, δ_c=1, n=3, w=1024, L∞ C=835,380 | d=128, ℓ=4, δ_t=16, n=1, w=4224, C=15 | PACK(64), (31,10), ℓ=4, 16, δ_fold=3 | d=128, n=1, w=1392 |
| L2 | 2,089,984 → 633,856 (÷3.3) | (16328, 512, 32) | d=128, ℓ=4, n=5, w=512, L∞ C=835,380 | d=128, ℓ=4, δ_t=16, n=1, w=2560 | PACK(64), ℓ=4, 16, δ_fold=3 | n=1, w=512 |
| L3 | 633,856 → 214,272 (÷2.96) | (4952, 512, 10), src TensorSubfieldProjection(2) | d=128, ℓ=4, n=4, w=512, L∞ C=126,852 | d=128, ℓ=5, δ_t=13, n=1, w=520 | ET, (31,0), ℓ=5, 13, δ_fold=2 | n=1, w=130 |
| L4 | 214,272 → 109,888 (÷1.95) | (3348, 512, 7) | d=64, ℓ=5, n=8, w=512, **L2** 2^45, S_max=1,535,672,320, Direct(32768) | d=64, ℓ=6, δ_t=11, n=3, w=616 | ET, (31,11), ℓ=6, 11, δ_fold=2 | n=2, w=77 |
| L5 | 109,888 → 77,120 (÷1.42) | (1717, 256, 7) | d=64, ℓ=6, n=8, w=256, L2 2^46, S_max=3,050,574,770, Direct(16384) | d=64, ℓ=6, δ_t=11, n=3, w=616 | ET, ℓ=6, 11 | n=2, w=77 |
| T | 77,120 | (1205, 256, 5) | d=64, ℓ=6, n=8, w=256, L2 2^46, S_max=2,417,093,711 | — | fold (6, 2) | — |

Terminal: `z_coords = 16384`, `z_payload_bytes = 24,576`, `e_field_elems = 256`, `t_field_elems = 2048`
(elements are 8 B in the base field / 16 B in Ext2 — not disambiguated here).

Root decomposition: `L_Z = 128·4·9·2048 = 9,437,184` (41.8 %); `L_T = 256·1·22·2048 = 11,534,336`
(51.1 %); `L_E = 256·22·256 = 1,441,792` (6.4 %); sum 22,413,312; tail 162,176.
Note q64 ranks: suffix A needs n_A = 8 at d=64 (vs 4 for q128) and B needs n_B = 3 — the
`log²β / log q` law of §5.4 is already visible.

### 8.3 fp128 one-hot, nv = 30 (76,321 B, 7 levels)

L0: 2^30 → 21,205,440; (2097152, 4096, 512), 8 slices; A d=512, ℓ_in=3, δ_c=1, n=1, width 4096,
L∞ C=835,380; B d=64, ℓ=3, δ_t=43, width 22016; PACK(64), (31,10), ℓ_open=3, δ_open=43, δ_fold=4;
D width 22016. L1: → 3,190,400 (A d=512, n=1, w=512; δ_t=43, δ_fold=4). L2: → 1,030,464 (A d=64,
n=6, w=2048, L∞; ℓ_open=3, δ_open=43, δ_fold=4). L3: → 288,768 (A n=4, w=1024, **L2** 2^43,
S_max=345,948,160, Direct(65536); ℓ_open=5, δ=26, δ_fold=2). L4/L5/T: same shape as the fp128
dense suffix.

Root decomposition **(inferred)**: `L_T = 512·1·43·512 = 11,272,192`; `L_Z = 4096·1·4·512 = 8,388,608`;
`L_E` ≈ 512·43·64 = 1,408,896 (D width 22016 = 43·512·1 ✓) — here `t̂` is the largest unit (53 %).

### 8.4 What the examples say about the proposed change (inferred)

1. **Decomposition overheads at the root** (fp128 dense): `z` is inflated 72× over the raw
   ring-element count (δ_commit 8 × δ_fold 9); `t̂` 43×. With an undecomposed `z` over an
   undecomposed-digit source (δ_fold = 1): `L_Z = 256·8·1·1024 = 2,097,152` (9× smaller). With the A
   source itself undecomposed (δ_commit = 1, a 128-bit raw source) `L_Z = 262,144` but then `z` is a
   full-field value and has no small norm — **δ_commit cannot be removed for a dense full-width root**;
   only δ_fold can. For one-hot / bounded sources δ_commit is already 1.
2. **`t̂`/`ê` cannot be "undecomposed"**: `t = A·s mod q` is uniform; it must be digit-decomposed to
   have a norm. What L2 buys is a **larger digit basis** (today ≤ 2^6 because of the range-check
   radix and B/D anchors ≤ 255). Rough L2 price for root `t̂` of the fp128 dense row at basis 2^16
   (δ_t = 8): `len = 256·8·1024 = 2.1M`, worst-case energy `len·2^30 = 2^51`, `C_2² = 4·S ≈ 2^53`
   ⇒ q128: d=64 rank 6, d=128 rank 3, d=256 rank 2 (commitment = 384–512 field elements instead of
   64 today, i.e. +5–7 kB in the proof per such commitment unless B dims grow), but `L_T` drops from
   11.3M to 2.1M. At basis 2^32 (δ_t = 4): worst case `C_2² = 4·2^20·2^62 = 2^84` — **exactly the
   last Euclidean bucket** (q128: d=512 rank 2, d=256 rank 4; q64: d=512 rank 4). The planner must trade commitment bytes (`n_B·d_B·elem`)
   against witness length; today's objective (2^18 work units per byte) will need recalibration.
3. **Root `z` under L2**: honest energy ≈ `len·B·q_c·E[s²]` = `2^21·2^8·16·(2^32/12) ≈ 2^61.4`;
   `C_2² = 64·γ²·S` with γ = ‖c‖₁ = 16 at d=1024 ⇒ ≈ 2^75.4. That fits the bucket range (≤ 2^84)
   but **the Euclidean table has no d = 1024/2048 cells** (stops at 512, where 2^76 costs rank 2 for
   q128, rank 3 for q64). A certified operator-norm family for large d (γ < ‖c‖₁) would cut `γ²`.
   Smaller inner basis (e.g. 2^8 digits, δ_commit = 16) lowers the energy by 2^16 at 2× the width —
   the "little decomposition" optimum is a planner trade, not a fixed rule.
4. **Norm growth down the recursion**: an undecomposed `z` of level i is the A-source of level i+1,
   so `‖s_{i+1}‖` is no longer `b/2`-bounded; energy multiplies by ≈ `B_i·q_c` per level until a
   decomposition (or a short terminal) resets it. Today's `next_source_moment`
   (`response_model.rs:706`) already propagates typed moments, but the *security* side needs the
   proved exact cap (`S_max`) as the next level's source bound.
5. **q64 is structurally tighter**: projection admissibility `Q_z < q` ⇒ `H_z ≲ 2^49–2^51` per
   projected object (§7.3), Euclidean triviality `C_2 < q`, and 2× rank cost per norm bit. Expect more
   decomposition (or chunked projections) to remain on fp64 than on fp128.
6. **Terminal dominates bytes** (≈ 50 of 77 kB), and inside it the undecomposed `t` (20.5 kB) and
   clear `z` (≤ 24.6 kB). Fewer levels save ≈ 3.5–6 kB each; removing range-check sumchecks saves
   ≈ 1.4–3 kB per level but adds a projection response per checked object (`packed_response_bytes`,
   160 outputs for the 4×(43,43,40) topology — ≈ 0.5–0.8 kB per object, **inferred**, §7.3).

---

## 9. File index (most relevant first)

- `/home/user/akita/specs/selective-l2-fold-security-sizing.md` — existing selective-L2 design, formulas, alternatives.
- `/home/user/akita/crates/akita-params/src/sis/norm_bound.rs` — all collision/cap formulas.
- `/home/user/akita/crates/akita-params/src/sis/physical_l2.rs` — route enum, Direct/LimbGram no-wrap conditions.
- `/home/user/akita/crates/akita-params/src/sis/l2_table.rs`, `…/sis/generated_l2_sis_table/` — Euclidean table.
- `/home/user/akita/crates/akita-params/src/sis/coverage.rs`, `…/sis/ajtai_key.rs`, `…/sis/ajtai_key/table.rs` — L∞ table + matrix params.
- `/home/user/akita/crates/akita-params/src/sis/decomposition_digits.rs`, `…/sis/fold_linf_cap.rs`, `…/sis/honest_fold_policy.rs` — digits, tails, failure targets.
- `/home/user/akita/crates/akita-params/src/witness.rs`, `…/layout/digit_range.rs`, `…/proof_size.rs`, `…/layout/proof_size.rs`, `…/schedule.rs`, `…/layout/params.rs`, `…/layout/params/precommitted.rs`, `…/layout/geometry.rs`, `…/schedule/profiles.rs`.
- `/home/user/akita/crates/akita-schedules/src/candidate.rs`, `…/runtime.rs` — L2 candidate gates, `PlannerPolicy`, proof components.
- `/home/user/akita/crates/akita-planner/src/policy.rs`, `…/schedule_params.rs`, `…/schedule_params/candidate.rs`, `…/schedule_params/candidate/recursive.rs`, `…/schedule_params/suffix_dp/candidates.rs`, `…/schedule_params/objective.rs`, `…/response_model.rs`, `/home/user/akita/crates/akita-planner/README.md`.
- `/home/user/akita/crates/akita-config/src/lib.rs`, `…/proof_optimized.rs`, `…/proof_optimized/{fp64,fp128}.rs`.
- `/home/user/akita/crates/akita-sis-estimator/src/{lib.rs,akita.rs,euclidean.rs,euclidean_width_table.rs,schedule_security.rs}`.
- `/home/user/akita/crates/akita-projection/src/{lib.rs,plan.rs,codec.rs,core.rs}` — existing projection stack (unused).
- `/home/user/akita/crates/akita-challenges/src/config.rs` — challenge ladder, certified L2 families.
- `/home/user/akita/crates/akita-prover/src/protocol/fold_grind.rs`, `/home/user/akita/crates/akita-params/src/transcript_grinding.rs`.
- Specs: `/home/user/akita/specs/fold-linf-rejection.md`, `…/sis-nist-level3-policy.md`, `…/sis-quantum128-scalar-n-table.md`, `…/role-native-projected-digit-layout.md`, `…/structured-e-term.md`, `…/archive/2026-Q3/weak-binding-norm-fix.md`.
- Book: `/home/user/akita/book/src/how/security.md`, `…/how/configuration.md`, `…/foundations/lattices-sis.md`, `…/foundations/gadget-decomposition.md`.
- Artifacts: `/home/user/akita/artifacts/schedule-catalog.tsv`, `/home/user/akita/artifacts/schedules/*.aks`.
- Scratch tools (mine): `/tmp/claude-0/s/069108245065/scratchpad/tools/dump_row.py`, `…/tools/l2cells.py`, `…/tools/l2rank.py`.
