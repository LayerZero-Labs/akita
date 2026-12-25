# Review of LayerZero-Labs/akita#543, round 1 (PREVIEW, no GitHub writes)

- PR: "refactor(challenges): read operator-norm filters from a certificate table", draft, base `dev`.
- Head reviewed: `5cad4733611f8cc259bd02062fb45e26ab26cf83` (one commit). Base: `3779680b05f0a1a349d01b7cd6ce9e9a874de747` (= `origin/dev`).
- Related: #541 head `7dd63dcba04a350382a7d0351d6bb078369f1983`; tracking issue #538.
- Mode: preview per `.github/skills/ai-pr-review/SKILL.md` and its rubric. Nothing posted.

## Verdict

**No BLOCKER and no MAJOR.** Behaviour is preserved byte for byte, the A collision bound has one owner, the full CI pass (including `golden_proof_digests`, the transcript jobs and both schedule-drift jobs) is green on the head, and the #541 conflict is as described and resolves cleanly. Open items: 2 MINOR (an API name that hides a soundness precondition; several description inaccuracies) and 2 NIT.

Usefulness: **supported.** Three parallel `match`es on the rejection constants (`validate`, `operator_norm_rates`, two `LazyLock` statics) collapse into one table; each row's constants are now pinned to its shipped certificate JSON by a test (independent ground truth); the A-pricing rule moves from an open-coded block in `akita-schedules` to one method. The three seam points cost little (single-variant enums and one private constructor indirection) and are declared seams for #538, which `docs/branches.md` accepts as their justification. Seams staying on `dev` is the owner's decision recorded in #538.

## Findings

### MINOR-1: `collision_operator_bound` is a public owner whose name hides a precondition the bound needs to be sound
- `crates/akita-challenges/src/family.rs:93-102`
- Evidence: the method returns the certified threshold whenever `operator_norm_rejection(ring_d)` is `Some`, whatever route the caller prices. The D128 production family *is* the `(31, 0)` shell the D128 filter certifies (`config.rs` ladder row `(128, 31, 0, 129)`), so `FoldChallengeDistribution::production_for_ring_dim(128).unwrap().collision_operator_bound(128) == 13` (confirmed by probe: `rej 128 (31,0) ... bound 13`). An L∞-route fold at D128 draws **unfiltered** (`precommitted.rs:550-553` attaches the rejection only on the L2 route), so 13 would be an unsound collision bound there. The doc comment states the precondition, and the PR body already has to warn that #541 "must not call `collision_operator_bound`". No caller misuses it today (only `candidate.rs:62-64`, which is selective-L2 only and shared by planner and the verifier-side audit at `audit.rs:503-524`).
- Fix: put the route in the name (`selective_l2_collision_operator_bound`), or take the rejection the fold actually draws under (`Option<OperatorNormRejection>`, as `FoldChallengeFamily::rejection()` carries it) so the bound is tied to what the sampler enforces.
- Proposed inline comment:
  > [P3] this is now the public owner of the A bound, but the name doesn't carry its precondition. The D128 production family is the same `(31, 0)` shell the filter certifies, so `production_for_ring_dim(128).collision_operator_bound(128)` returns 13 even for an L∞ fold that draws unfiltered, where only 31 is sound. The PR body already has to tell #541 not to call it. Could we name the route (`selective_l2_collision_operator_bound`) or take the rejection the fold actually draws under, so a non-L2 caller can't pick up the threshold by accident?

### MINOR-2: PR description inaccuracies (PR-level, no inline anchor)
1. "It should also be proposed to `main`." contradicts #538: the owner decided these seams land on `dev` and "are not proposed to `main` until the extension has matured".
2. "A copy on `FoldChallengeFamily` that nothing called is removed." No such change: `fold_draw.rs` is not in the diff, and the base `FoldChallengeFamily` has no operator-bound method (`git show 3779680b0:crates/akita-challenges/src/fold_draw.rs`).
3. "206 fixture rows": the fixture has 198 data rows (the test asserts `rows == 198`); 206 includes the 8 `#` header lines. The 18 + 18 filtered rows and the CT path are correct.
4. "A sparse shell looks up its row once, and the pool, the predicate table and the constant-time sampler all read that row" (the commit message says the same about the predicate table). The decode path passes `self.shell.rejection()` to `ChallengePolicy::new`, which calls `certificate()` again (`stream.rs:334-338`, `sampler/mod.rs:92-95`); the CT sampler resolves its own D64 row (`constant_time.rs:68-74`). See NIT-1.
5. "The A-matrix bound had two owners once #541 lands": #541's current head leaves the A bound untouched, and its `collision_bound` doc excludes `A` explicitly. Only "as first written" was true. Reword it as history, or drop it.
- Fix: edit the body (and amend the commit message for item 4, or apply NIT-1).

### NIT-1: the decode path re-resolves the certificate the shell already holds
- `crates/akita-challenges/src/sampler/stream.rs:334-338`, `crates/akita-challenges/src/sampler/mod.rs:84-99`
- Proposed inline comment:
  > [nit] the shell already holds its `&'static OperatorNormCertificate`, but decode hands `ChallengePolicy::new` the bare rejection and it looks the row up again. If `ChallengePolicy::new` took `Option<&'static OperatorNormCertificate>` (with `indexed.rs` resolving once through `certificate`), the second `InvalidSetup` mapping would go away and "the shell resolves its row once" would hold.

### NIT-2: nothing enforces unique table keys; every lookup is a `find`
- `crates/akita-challenges/src/operator_norm.rs:142` (table), `:177-181`, `:72-83`; test at `:214-257`
- Proposed inline comment:
  > [nit] `certificate`, `selective_l2_certificate` and `op_norm_table` all take the first match, so a second row with the same `(ring_dimension, config, rejection)`, or a second `SelectiveL2` row at one dimension, would be silently shadowed. Since the module promises "adding a filter is adding a row", a two-line uniqueness assertion in `certificate_rows_match_the_shipped_certificates` would guard that.

## What I verified and how

**Behaviour preservation (byte for byte):**
- Static diff: rows carry identical constants. `certificate()` accepts exactly the triples `validate` accepted. `op_norm_table` calls `OpNormTable::new(ring_dimension, fractional_bits=48, config.l1_norm(), threshold)`, which takes the same arguments as the old statics (`OP_NORM_PREDICATE_SCALE` was 48), followed by the same containment check. `new` → `from_base_tables(..., base_tables)` keeps the `ont-static-base` dispatch. Pool rates (3611/10000, 64/100; 5999/10000, 132/100) and `accepted_set_bits` 128 are unchanged.
- **Differential probe** (throwaway integration test, not committed) run at base `3779680b0` and at head. It covers public `FoldChallengeFamily::stream(count).decode` for D64 and D128 filtered and unfiltered families (counts 1–64, 21 messages each including an all-`0xff` exhausted pool), mismatched policy and family errors, `sample_indexed_challenges_from_seed` (D64 and D128 filtered), 64 seeds of `sample_challenge_ct_counted` (22 with redraws), `selective_l2_challenge_config` and `selective_l2_operator_norm_rejection` for d ∈ {32…2048} × 5 configs, and the open-coded A-bound rule. Output: 844 lines, sha256 `6cc4033a…82d8`, **identical** at base, at head, and at head with `--features ont-static-base`. At head an extra assertion `collision_operator_bound == open-coded rule` held for 7 d × 7 configs.
- Golden coverage: `golden_proof_digests` rows `fp128_onehot 16+14`, `fp128_onehot 18`, `fp64_dense 14` use `dA=64, sec=L2` at L3 and the terminal, so the D64 filter is pinned at proof-byte level. No golden row uses D128 L2 (only fp32 rows do). D128 is pinned by 18 indexed-fixture rows (2 of which differ from unfiltered, so rejections are exercised), by the pool and length test, by the probe above, and end to end by `fp32_nv20_shipped_terminal_route_roundtrip_and_rejections` (roundtrip only).
- CI runs all of these: full-tests job 159984769024 PASSed `fixed_seeds_match_preview_output_bytes`, `indexed_sampling_matches_frozen_akita_vectors`, `operator_norm_pools_match_the_specification`, `operator_norm_decode_accepts_only_predicate_challenges`, `certificate_rows_match_the_shipped_certificates`, `d128_l2_candidate_prices_the_certified_operator_threshold` and `golden_proof_digests::clear_catalog_rows_keep_their_golden_digests` (2581/2581 passed).

**A collision bound identical for every shipped schedule:** the Schedule artifact drift job (159984644264) succeeded with "126 equal", an empty `diff -ru`, and planner-cost totals matching #541's run on the same base (the `generated_candidates` drop below the baseline is the same on #541, so it comes from `dev`, not this PR). Dev-protocol drift also succeeded.

**Single owner:** `rg` across `crates/` for `operator_norm_rejection(`, `.threshold`, `FoldChallengeNorms::new(..).l1_norm`, `role_a_collision_l2_sq_for_response_bound` and `gamma` finds no other A-pricing site. The remaining hits are tests (independent literals), report or audit existence checks (`audit.rs:503`, `report.rs:357`, `artifact.rs:863`), the draw-policy sites (`precommitted.rs:552`, `schedule.rs:288`), and unrelated batching `gamma`s. The audit path prices through `selective_l2_inner_matrix`, so planner and verifier audit share the owner. This also holds after merging #541.

**Seam quality:** `OperatorNormSelection` (used by `selective_l2_certificate`'s filter), `RootRounding` (matched in `op_norm_table`) and `from_base_tables` (sole caller `new`) have no non-identity caller today. Each carries `Extension seam: projected L2 norm check (#538)` with a specific, informative sentence, which fits the existing mid-doc convention (`proof_stream.rs:90`, `prover/error.rs:14`). Placement: the policy table lives in `operator_norm.rs` at the crate root and the predicate stays in `sampler/op_norm.rs`. That is defensible: `PoolRates` and `RootRounding` are sampler concerns, but the row is meant to be the single source.

**Verifier closure:** no new `unwrap`, `expect`, indexing or panic in non-test code. The new lookup failure returns `AkitaError::Internal` (unreachable) or `InvalidSetup`. Errors are unchanged per the probe.

**#541 interaction:** `git merge-tree` of both heads conflicts only in `crates/akita-schedules/src/candidate.rs` in the `use akita_params::sis::{…}` list (diff3 confirms; #541's `use akita_params::{…}` reshape merges cleanly). I applied the described resolution (#541's list minus `FoldChallengeNorms`, keeping the test-module import) on a scratch merge. `cargo clippy -p akita-schedules --all-targets -- -D warnings` was clean and `cargo test -p akita-schedules --lib` passed 19/19. The conflict is unavoidable as stated: the old import is unused in library code after this PR.

**Local runs (head, private target):** `cargo test -p akita-challenges` (lib 94 passed and 1 ignored; integration 1+1+3; probe 2), and the same with `--features ont-static-base` (lib 97 passed and 1 ignored).

**Other CI on head:** CI gate, Full tests gate (159992797500), Portability gate, Clippy, Documentation, Doc guardrails, both Transcript semantics jobs, Fuzz and Binary trinomial all passed. The earlier failed "Full tests gate" (159984647668) belongs to the cancelled first run and was superseded. "Spec Review Request" `startup_failure` also occurs on every recent `quang/*` branch, so it is infrastructure.

**External API:** `OperatorNormRejection::validate` was removed. No workspace caller exists, and the local Jolt checkout (`jolt-akita`, `jolt-akita-verifier`) uses only `SparseChallenge`, `SparseChallengeConfig` and `Challenges`.

## Not verified
- I did not run the schedule generator locally; CI's drift job covers it.
- I did not independently re-check the certificate mathematics (`scripts/operator_norm/*/check_cert.py`); out of scope for a refactor.
- Process note: #538's checklist entry "Operator-norm filters as a certificate table…" does not yet link #543.
