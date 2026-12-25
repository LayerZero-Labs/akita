# PR #541 review, round 1 (preview mode: no GitHub writes)

- PR: LayerZero-Labs/akita#541 "refactor(params): one owner for B and D collision pricing" (draft, labels `no-spec`, `run-full-tests`).
- Head `7dd63dcba04a350382a7d0351d6bb078369f1983` (commits `5f1517033`, `931bdc06e`, `7dd63dcba`), base `dev` at `3779680b0`.
- Discussion on the PR: two bot comments (the large-PR spec warning and the doc blast radius). No reviews, no inline threads.
- Sources read: PR body, issue #538, `docs/branches.md`, `AGENTS.md`, `21-architecture.md` (naming table, A.5, A.8, C.1 S5/S6, C.3), the full diff, the call sites, and the operator-norm seam branch `quang/pl2-operator-norm-certs` (`/home/user/wt/pl2-opnorm`, `50c1f8eb8`, `01d2d6e9a`).

## Verdict

**No BLOCKER. One MAJOR remains:** the seam stops at the accessor, and the description claims more than the code delivers. Bytes are unchanged and so is the security pricing. CI shows this for artifacts, digests and proofs; a local probe on both commits shows it for every SIS occurrence and every audit-required price.

Usefulness: **the benefit is supported, but only partly delivered.** On main the PR removes the duplicate B/D occurrence builders and gives the audit, the admission check and the planner one comparison (`covers`). Its main value is as the seam for the projected L2 check, and MAJOR-1 limits that value.

## Findings

### MAJOR-1: rebuild, re-rank and audit consumers still take the L∞ key apart, so an L2 key would still need consumer edits on `dev`

**Where:**
- `crates/akita-schedules/src/audit.rs:126,135`: `audit_sis_key(label, matrix.sis_table_key()?, ..)`.
- `crates/akita-params/src/layout/setup_prefix_slots.rs:568-580`: same-key B width rebuild through `new_unchecked(.., sis_table_key()?.coeff_linf_bound, ..)`.
- `crates/akita-planner/src/planner.rs:345`, `.../candidate/recursive/level_search.rs:108-111`, `.../suffix_dp/candidates.rs:351-354`: same-key re-rank through `try_new_with_min_rank(sis_table_key()?, width)`.
- `crates/akita-params/src/layout/params/builder.rs:137-145, 161-169, 203-211, 236-244`: the same width rebuild in the public `with_decomp` and `with_layout` builders. Their callers are fixtures, tests and `benchmark_support`.
- Storage, constructors, `validate` and descriptor bytes are still L∞-typed: `crates/akita-params/src/sis/ajtai_key.rs:640` stores `sis_table_key: SisTableKey`, and `try_new`, `try_new_with_min_rank` and `new_unchecked` all take L∞ fields. None of these is marked as a seam.

**Evidence:** The description says: "After this change the extension registers at declared seams and edits no consumer." Once `SisKey::L2` exists, `sis_table_key()` returns `Err` at all six production sites above. The audit then refuses every L2-keyed B or D. The planner refuses such a key at the root D batch, the setup-prefix D and the small-modulus root B. The setup prefix cannot carry an L2 B.

Because these sites read a fallible L∞ accessor instead of matching `security_key()`, adding the variant compiles cleanly. The extension author finds these sites through failing tests, not through compile errors.

The A matrix already shows the right pattern: `InnerCommitMatrixParams::try_with_input_width` (`ajtai_key.rs:328`) dispatches on the route, so an L2 A survives rebuilds.

**Fix:**
- (a) Add `CommitMatrix::with_input_width(self, w) -> Self`, which keeps the key and the rank, and `CommitMatrix::try_with_min_rank(self, w) -> Result<Self, AkitaError>`, which re-ranks under the same key. Route the rebuild and re-rank sites through them. Those sites then stop reading the key, and most of the ~70 test-side `new_unchecked(m.security_policy(), m.sis_table_key().unwrap()…)` copies go away, along with their `.unwrap()` churn.
- (b) Make `audit_outer_matrix` and `audit_open_matrix` match on `security_key()`, as `audit_inner_matrix` matches on the route. The L2 arm then becomes a compile-time obligation.
- (c) Either store `SisKey` now, with a codec that writes today's bytes, or mark `CommitMatrix` storage, `validate` and descriptor bytes as a further seam and drop "edits no consumer" from the description.

**Proposed inline comment** (`crates/akita-params/src/layout/setup_prefix_slots.rs:568`):

> [P2] this keeps the B key and only changes the width, but it takes the key apart through `sis_table_key()?` and rebuilds it with `new_unchecked`. once `SisKey::L2` exists this errors, and so do the planner re-ranks (`planner.rs:345`, `level_search.rs:109`, `suffix_dp/candidates.rs:352`) and `audit_outer_matrix`/`audit_open_matrix`. the variant compiles cleanly and these only fail at run time, so the extension ends up editing these files, which the description says it won't. a key-preserving `CommitMatrix::with_input_width` / `try_with_min_rank` (like `InnerCommitMatrixParams::try_with_input_width`) plus a `match security_key()` in the audit would make these sites key-agnostic, and would delete most of the `.unwrap()` churn in tests and the four copies in `builder.rs`. can we add those here, or narrow the claim in the description?

### MINOR-1: the operator bound in `candidate.rs` has no owner in either PR

**Where:** PR description (deviation 5), and `crates/akita-schedules/src/candidate.rs:64-70`.

**Evidence:** The description says the operator bound stays because "seam S6 changes the same lines". The S6 branch adds `FoldChallengeFamily::collision_operator_bound()` (`akita-challenges/src/fold_draw.rs:186`, "threshold if filtered, otherwise ℓ1"), but neither of its commits touches `candidate.rs`. If both land as they are, the rule has two definitions: S6's method and the `map_or_else` in `candidate.rs`.

**Which calls which:** A's pricing (`candidate.rs`, and `role_a_*` in `norm_bound.rs` if it ever uses the filtered bound) calls `collision_operator_bound`. `collision_bound` must not call it, because B and D collisions involve no challenge. When `collision_bound` later takes A (the end state `collision_bound(role, bound, family)`), its A arm calls `collision_operator_bound`. The dependency direction already exists: akita-params depends on akita-challenges.

**Fix:** S6 replaces `candidate.rs:64-70` with a call to that method. #541's description says the line is S6's to delete. There is no inline comment; this is PR-level.

### NITs

- **N1** `crates/akita-params/src/layout/setup_prefix_commit_matrix.rs:40,49`: `.ok()` throws away the typed refusal. The serializer (`:131`, `:144`) then reports "setup prefix cannot use an L2 A security route" for a B matrix.
  - Inline: "[nit] `.ok()` drops the refusal reason, and the serializer then says 'L2 A security route' for a B matrix. map the error through instead?"
- **N2** `crates/akita-params/src/schedule/sis_occurrences.rs:5`: `pub use crate::sis::ScheduleSisBound;` is a pass-through alias that only keeps the old path in `schedule.rs`'s re-export list. The type now has three public paths. Re-export it from `sis` in `lib.rs` and drop the alias (`AGENTS.md`: no pass-through aliases).
- **N3** `crates/akita-params/src/sis/norm_bound.rs:84-103`: `rounded_up_collision_bound` returns `None` for three different cases: overflow, no audited row, and a norm with no B/D ladder (dead today). Callers report all three as "accepted envelope has no SIS row" or "no precommitted B-role norm". The note proposed `Result<_, AkitaError>`; at the latest, change it when the L2 arm lands.
- **N4** `crates/akita-params/src/sis/ajtai_key.rs:582`: `SisKey` derives `Hash`, `PartialOrd` and `Ord`, but nothing uses them.
- **N5** `crates/akita-params/src/binary_setup.rs:101-109`: the dev-only binary root prices B and D at a literal `coeff_linf_bound: 7` (`DigitRange{3}`). That admission is documented as "makes no security claim". Even so, on `dev` the bold "only map" in `collision_bound`'s doc is not literally true. Either route it through `collision_bound` or scope the claim to `main`.
- **N6** Description:
  - The checks ran at `4ab9651c4`, before the rebase. It differs from head by two doc lines plus #537's base changes.
  - "About 45 production call sites gain `?`": I count about 20 production `sis_table_key()?` reads.

## What was verified, and how

- **Artifacts, catalog and policy digests, JSON:** CI job "Schedule artifact drift" (`159942585173`) ran on merge `4bac04c` (head into dev `3779680b0`) and succeeded.
  - `trusted_schedule_artifact`: 26 passed.
  - Regeneration: "catalog revision comparison: 0 added, 0 removed, 0 changed, 126 equal", and `diff -ru artifacts/schedules` produced no output.
  - `catalog_security --check` passed.
  - Planner cost: `suffix_calls`, `completed_states` and `descriptor_builds` equal the baseline. `generated_candidates` is 131808006 against a baseline of 133585708, but #536's and #537's drift runs show the same 131808006. That is pre-existing drift of `dev` against the baseline file, not this PR.
- **Proof bytes:** CI "Test" (`159942727853`) ran 2581 tests and all passed, including `golden_proof_digests::clear_catalog_rows_keep_their_golden_digests`. "Test dev protocol" (`159942727862`) passed, also including the golden test. The PR does not touch the golden table, so commitment bytes, proof lengths and proof bytes of the five pinned rows are unchanged.
- **Dev protocol schedule artifact drift (`159942585181`):** succeeded. "catalog revision comparison: 0 added, 0 removed, 0 changed, 126 equal", and `diff -ru artifacts/schedules-dev` was empty.
- **Security pricing, local probe:** an uncommitted akita-config integration test, run on head and on base through the wrapper (`--release`, `-j 2`).
  - Scope: all 23 checked-in artifacts, 126 rows.
  - It printed every SIS occurrence with its priced bound: 4523 occurrences (798 B, 719 D, 924 A, 2082 compression maps).
  - It printed the audit-required B and D price at every nonterminal fold (B at the opening basis, D at the shared basis) and, for every preceding group, B at the frozen opening basis, at the outer basis and at the consumer's opening basis.
  - It printed the row digest, descriptor digest, catalog digest and policy digest.
  - Result: the two outputs are byte-identical (sha256 `6fc06b2d…` for the first run; the second run, with digests, is also identical). All 126 row digests equal `artifacts/schedule-catalog.tsv`. On head every artifact also passes `from_artifact_bytes`, which includes the canonical re-encode check.
- **Single owner:**
  - Gone from the tree: `rounded_up_collision_inf_norm`, `LinfCommitMatrix`, `LinfMatrixRole`, `outer_occurrence`, `open_occurrence`, and `coeff_linf_bound()` on B and D.
  - The remaining `ceil_supported_linf_bound` and `sis_table_key_for_linf_bound` calls are in A pricing, test fixtures, or the binary root (N5).
  - `zk.rs:118` open-codes the digit diameter for the LS18 hiding check. That is dev zk code and not SIS pricing; noted for information only.
  - At all six comparison sites, `!declared.covers(required)` is equivalent to the old `declared < required`.
- **No panics:** every `.unwrap()` the PR adds is inside `#[cfg(test)]`. On the verifier-reachable path, `wire.rs` serialize maps to `SerializationError::InvalidData`, and the deserialize check is equivalent to the old one.
- **Design:**
  - Leaving out the L2 arms is right under `docs/branches.md` ("Include no extension code").
  - A `collision_bound` without a role fits B and D, whose collision depends on neither the challenge nor the role.
  - `SegmentBound` in `layout/` fits; it can be referenced from `FoldProofShape` later.
  - `DigitRange { log_basis }` instead of a plan is justified: B is priced at the frozen outer basis and before a range plan exists.
  - Not moving `z_linf_cap` is acceptable: it is A's response cap and belongs to S3.
  - The choice "B is bounded by the opening basis" is still written at each call site, as the PR states.
- **Not compiled locally:** heavy test binaries, as instructed; CI covered them.

## Not verified

- Proof bytes outside the five golden rows. The blake2b golden comparison is skipped by design.
- Whether a hand-written serde codec storing `SisKey` would be byte-neutral under every codec in use (needed for option (c) of MAJOR-1).
- Whether `with_decomp` and `with_layout` have external callers. Inside the repository they are reached only from tests, fixtures and `benchmark_support`.

The probe file, both worktrees and the target directory were removed after the run.
