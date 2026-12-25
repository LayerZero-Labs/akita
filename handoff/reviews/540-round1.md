# Review of PR #540, round 1 (preview mode, no GitHub writes)

- PR: LayerZero-Labs/akita#540, draft, labels `no-spec`, `run-full-tests`
- Head reviewed: `c1bc259da923f6236ec89acfd84fc5f073c87c6b` (3 commits: `1135ad4ea`, `7b959e8bd`, `c1bc259da`)
- Base: `dev` at `3779680b05f0a1a349d01b7cd6ce9e9a874de747` (= merge base)
- Skill: `.github/skills/ai-pr-review/SKILL.md` + `references/review-rubric.md`, preview mode
- Tracking issue #538 and `docs/branches.md` read.

## Verdict

- **No BLOCKER.** No shipped schedule can overflow the `i32` fold accumulators. Worst case,
  recomputed independently from the raw schedule fields: 2,080,374,784 (fp128_dense row 10 root:
  16-bit inner digits → 32,768 × 2,048 live blocks × 1 polynomial × challenge L1 31) against
  `i32::MAX` = 2,147,483,647.
- **One MAJOR remains (F1)**: a repo-contract violation (second implementation of the β∞ fold
  envelope), not a correctness bug. Small fix.
- Behaviour on every shipped schedule is preserved: same storage widths, no hot-loop change,
  golden digests pass in CI.
- Benefit: **supported.** Three pass-through accessors are deleted, the coefficient field is
  private, the storage width has one named derivation, and an unchecked `i32` accumulation with a
  3.1 % margin gets a release-mode guard.

## Findings

### F1 (MAJOR): `response_abs` re-implements the β∞ envelope that `sis::fold_witness_beta_inf` owns

- Where: `crates/akita-params/src/schedule/bounds.rs:41-52` (`response_abs`), used at :108-115 and :182-187.
- Evidence: `crates/akita-params/src/sis/norm_bound.rs:369-395` `fold_witness_beta_inf(num_live_blocks,
  num_claims, FoldChallengeNorms, FoldWitnessNorms)` is "Worst-case negacyclic ring-product envelope
  for one folded response": `num_claims · num_live_blocks · min(‖c‖∞·‖s‖₁, ‖c‖₁·‖s‖∞)`, checked. The
  planner (`fold_witness_linf_cap`, `TerminalFoldParams::try_from_expanded_group`) reads it.
  `response_abs` computes only the `‖c‖₁·‖s‖∞` side of the same envelope. AGENTS.md "Single source of
  truth" asks for one canonical function per concept, and that sizing contracts use the same
  primitives. With two formulas, the planner's envelope and this capacity check can drift.
- Fix: call `crate::sis::fold_witness_beta_inf(live_blocks, num_polynomials,
  FoldChallengeNorms::new(&config), FoldWitnessNorms::new(src, src * d_a))`. Make
  `fold_response_abs`/`capacity` `u128`, or convert. Every shipped group-level gives the same value
  (L1 ≤ 51 < D·‖c‖∞ for all 798), so it stays byte-neutral.
- Proposed inline comment (bounds.rs:41):
  > [P2] this is the `‖c‖₁·‖s‖∞` side of `sis::fold_witness_beta_inf` (norm_bound.rs:370), which already owns the worst-case fold envelope and takes the min with `‖c‖∞·‖s‖₁`. can we call it with `FoldChallengeNorms::new(&config)` and `FoldWitnessNorms::new(src, src * d_a)` instead of a second formula? every shipped row gets the same number, and the planner's β∞ and this capacity check can't drift apart.

### F2 (MINOR): the seam has one owner for storage width, but the coefficient bound is still certified from `witness_log_basis`

- Where: `crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs:699,702,751`.
  `crates/akita-params/src/schedule/bounds.rs:16-18`.
- Evidence: the builder sizes storage from `lp.witness_coeff_abs()` (:702). The certificate
  `RecursiveWitnessFlat::from_witness_layout(.., known_balanced_log_basis)` (:751 →
  opening_and_flat.rs:149 `fits_balanced_log_basis(log_basis)`) reads `lp.witness_log_basis()` (:699).
  The same applies to the import certificates `transfer.rs:512` and `transfer.rs:660`, through
  `RecursiveWitnessHandoffPlan::log_basis()`. When the extension makes `witness_coeff_abs` report a
  norm bound, those checks still enforce the digit basis. Also, `HonestMagnitudes` says "the backends
  keep reading this one type", but no backend reads it. `HonestMagnitudes` and `honest_magnitudes` are
  exported with no consumer outside `bounds.rs`.
- Fix: let `CpuRecursiveWitnessBuilder` keep `coeff_abs` and check the bounds (`negative_abs_max ≤ coeff_abs
  && positive_max < coeff_abs`) in `finish()`. Drop the `log_basis` parameter of `from_witness_layout` and
  `known_balanced_log_basis`, and give the transfer checks the same bound. Then make `HonestMagnitudes`
  non-public (or read `honest_magnitudes().coeff_abs` in the backend) and correct the doc sentence.
- Proposed inline comment (finalize.rs:699):
  > [P2] storage width now comes from `witness_coeff_abs()`, but the certificate two lines down (`from_witness_layout(.., known_balanced_log_basis)`, and the import checks in transfer.rs:512/660) still reads `witness_log_basis()`. once the extension changes the bound, these two disagree. could the builder keep `coeff_abs` and check the bounds in `finish()`, so `from_witness_layout` loses its `log_basis` argument?
- Proposed inline comment (bounds.rs:18):
  > [P3] no backend reads `HonestMagnitudes`: the CPU backend calls `witness_coeff_abs()` and `validate_fold_response_capacity()`. either read it there or make it and `honest_magnitudes` private and drop "the backends keep reading this one type".

### F3 (MINOR, PR-level): capacity check placement is right, but it is not behaviour-preserving and has no `main` PR

- Judgement on placement: admission is the right place. `validate_structure` runs on the verifier.
  Putting the check there would make `dev` reject catalogs that `main` accepts (rule 4 of
  `docs/branches.md`) and tie verifier acceptance to one backend's integer width.
- Consequences to state: (a) `dev`'s CPU prover now refuses caller-supplied catalogs that `main` proves.
  Rule 1 covers "every caller-supplied catalog that `TrustedScheduleCatalog::new` accepts". #538 still
  lists the item as a behaviour-preserving seam "validated at schedule time". (b) There is no PR
  against `main` ("Land seams on main first"; #539, #540 and #541 all target `dev`). (c) With a
  mixed-backend policy, the CPU backend checks levels it does not execute (conservative).
- Fix: open the `main` PR, or split the guard out as a correctness fix. Update #538's item text and the
  PR body to say "refused at CPU proof admission" and to name the rule-1 deviation until `main` has it.
- No inline anchor (PR-level).

### F4 (MINOR): native-root rows: the first successor's source bound is assumed, not pinned

- Where: `crates/akita-params/src/schedule/bounds.rs:159-164`.
- Evidence: in a native-root row (binary, `dev`), the root fold is replaced by the binary `i64` kernel
  (`kernels/binary/fold.rs`). The first successor reads the native root's `log_digit_bound`-bit digits:
  `audit_native_root` requires the successor's inner basis to equal `log_digit_bound`, and
  `BINARY_ROOT_LOG_DIGIT_BOUND` = 3. The check uses `root.params.witness_coeff_abs()` instead, so it is
  sound only while `log_digit_bound ≤ root.params.witness_log_basis()`. Nothing pins that. Today it is
  conservative: CI `binary_end_to_end` passes 44/44 through the CPU `prepare_executor`.
- Fix: pin `root.params.witness_log_basis() >= log_digit_bound` in `audit_native_root`, or document
  the assumption at :164.
- Proposed inline comment (bounds.rs:164):
  > [P3] for a native-root row the first successor reads the native root's `log_digit_bound`-bit digits, not `root.params`' witness, and the root fold here never runs. this is only conservative while `log_digit_bound <= root.params.witness_log_basis()`. can `audit_native_root` pin that, or can we note the assumption here?

### F5 (NIT): width formula duplicates `minimum_signed_bit_width`; dead error branch

- Where: `crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs:148-151`.
- Evidence: `u64::BITS - lz(coeff_abs-1) + 1` is at most 65, so `u8::try_from` cannot fail, and the
  "does not fit i8 storage" error is unreachable. The real limit is `validate_bit_width` (1..=8) in
  `PackedSignedDigitWriter::new`. `packed_digits/mod.rs:981` `minimum_signed_bit_width` already owns
  "minimum two's-complement width for bounds".
- Fix: add a writer constructor that takes a balanced bound in `packed_digits` and reuse its width
  rule. Delete the `map_err`.
- Proposed inline comment:
  > [nit] `u8::try_from` here can't fail (the value is at most 65), so this error is dead. the real limit is `validate_bit_width` in the writer. a constructor in packed_digits that takes a balanced bound would reuse `minimum_signed_bit_width` and keep the width rule in one place.

### F6 (NIT, PR-level): description accuracy

- "All commands ran … on commit `997c19a32`": that commit predates the rebase. Its diff to the head
  is base-side files (`portability.yml`, `check-crate-deps.sh`) plus three doc-comment lines. Say so,
  or re-run.
- "Port to main … applies unchanged except `field_reduction.rs`": `git apply --check` against
  `origin/main` also fails on `akita-params/src/lib.rs` and `schedule.rs`. These are context
  conflicts from the dev-only `mod native_root` and `ScheduleSmallModulusOccurrence`.
- "margin is 3.2 %": that is relative to the bound. Relative to `i32::MAX` it is 3.1 %
  (67,108,863 = 2²⁶−1).
- `fold_response_abs` doc "The bound is attained …" is not true for one-hot roots (sources 0/1
  against the bound 4).
- Accurate: 23 artifacts / 798 group-levels / 126 terminals / 2,080,374,784. The clippy note
  (E0283 at `opening_tests.rs:286` on base as well) is also accurate. Both were verified, see below.

## Verification

1. **Bound soundness, every accumulator on the fold-response path** (read at head):
   - `poly_helpers/decompose_fold_partitioned.rs`: wide `i32` tile accumulators (unchecked `+=`) cover
     one polynomial × one chunk × all blocks in the chunk. The narrow `i16` buffers run under the
     per-challenge guard `digit_abs_bound·mass ≤ i16::MAX` and flush into the same `i32` tile.
     `rotated_accum.rs` (D=64, weight ≥ 42) has `i16` challenge entries widened to `i32` per term.
     `sparse_mul_acc*` (scalar, AVX2 `cvtepi8/16_epi32`, NEON) widen per term. Every partial sum is
     a subset sum of the same `|c_j|·|s_i|` terms, so the final envelope bounds it.
   - `sources/onehot/decompose_fold.rs`: fused `i32` across polynomials and blocks. Per ring
     ≤ ‖c‖₁ (D/K hot lanes), under the PR's src=2^(lb−1)≥1.
   - Dense (`dense/ops.rs`, `LiveRings`/`CachedDigits`) and signed blocks (`signed_blocks/kernels.rs`)
     use the same partitioned kernel. Balanced decomposition keeps every digit, the top one included,
     in [−b/2, b/2) (`decomposition.rs` bias construction).
   - Recursive and terminal (`SuffixWitnessView::decompose_fold`) need `num_digits == 1` and read the
     committed (tensor-packed, if any) witness (`recursive_kernels.rs:38`). The tensor packing
     (`akita-types/src/field_reduction.rs:362-466`) adds at most two coordinates per output position:
     I derived the position map (m=0 and m=k single, other m from two slots). So the 2× rule holds.
   - Cross-polynomial and cross-chunk sums use `checked_add` (`opaque/fold.rs:518`). Groups are folded
     separately (`fold_grind.rs:259` per-group `probe_opening_fold`), so max-over-groups is right.
   - Binary root fold: separate `i64` kernel with its own argument. Not covered by this check (see F4).
   - Not re-derived: internal lane arithmetic of `shifted_accum.rs`/`windowed_accum.rs`. It is
     orthogonal to the `i32` capacity because of the `i16` guard.
2. **Independent recompute**: a throwaway probe
   (`crates/akita-config/tests/probe540.rs`, local only, deleted). It recomputes per group from raw
   fields (inner `log_basis`, `live_blocks`, `num_polynomials`, `l1_norm`, predecessor
   `witness_log_basis`, tensor ×2, terminal with `EXT_DEGREE>1` ×2). It asserts equality with the
   PR's `honest_magnitudes` per level and the accept/reject boundary of `validate_fold_response_capacity`.
   Result: 23 families, 719 levels, 798 group-levels, 126 terminals. Global max 2,080,374,784 at
   fp128_dense row 10 root. Rows checked by hand: fp128_dense root 32768·2048·31 = 2,080,374,784;
   fp64_dense row 7 root 32768·512·51 = 855,638,016; fp128_onehot_recursive_multi_chunk_w8r2 row 1
   level 1 prefix group 4096·512·51 = 106,954,752.
3. **Storage width**: the new width equals `witness_log_basis` on all 719 levels (probe). By algebra
   it is identical for lb ∈ 1..=16. Error paths differ only for lb ∉ 1..=16 (InvalidSetup earlier).
4. **Hot loops**: tensor.rs hoists the same `PackedSignedDigitView` and still calls `get`.
   `SuffixTensorRow`, coefficient packing and field reduction read the identical value through an
   inline accessor. No new branch. The builder width is computed once per level and the check runs
   once per proof.
5. **CI at head** (merge `5efc8b5` = head tree): Test 2583/2583 passed, including
   `golden_proof_digests::clear_catalog_rows_keep_their_golden_digests`, both new admission tests
   and both `schedule::bounds` tests. Test dev protocol 2580/2580. Full tests gate, Binary trinomial
   (binary_end_to_end 44/44), Schedule artifact drift, Clippy, Format and Portability gate are green.
   Dev protocol schedule artifact drift and the two Transcript semantics jobs were still running at
   06:40 UTC.
6. **Clippy note**: `acargo --heavy clippy -p akita-cpu-backend --all-targets --features
   response-model-diagnostics` gives the same single E0283 at `opening_tests.rs:286` on base
   `3779680b0` and on head `c1bc259da`.

## Not verified

- The root `witness_log_basis` of the binary stage-3 fixture rows (F4 is argued from code; CI passes).
- Proof bytes beyond the rows that `golden_proof_digests` pins.
- Byte equality for caller-supplied catalogs (by design, over-capacity ones are refused).
