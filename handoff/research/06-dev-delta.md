# 06 — `dev` vs `main` delta for the L2-norm-proof change

Read-only research. Repos: `main` checkout `/home/user/akita` (HEAD `08043b3aa` = `origin/main`), `dev` worktree
`/home/user/wt/dev` (`e70338cda` = `origin/dev`), Whiteout worktree `/home/user/wt/whiteout-e2e` (`5658dae25` =
`origin/whiteout/e2e`). All `path:line` cites are in `/home/user/wt/dev` unless prefixed `main:` or `e2e:`.
Statements marked **(inferred)** are my reading, not something a file states.

## 0. Headline findings

1. **`main` already has an exact L2 norm proof for the fold response** ("selective L2" / "physical L2", PR #369,
   `specs/selective-l2-fold-security-sizing.md`, status *implemented*). It is schedule-selected per fold level
   (`InnerCommitSecurityRoute::L2`), fused into the last Stage 1 range leaf, bound in Stage 2, and it **keeps** the
   digit-range proof. Its spec lists "replace Linf with L2 globally", "remove the digit range proof from an L2 route" and
   "four-square slack" as explicit non-goals (`specs/selective-l2-fold-security-sizing.md:156-169`). The planned change
   is the thing that spec deferred. This code is **byte-identical on `dev`** (see §3.1).
2. **`dev` has two different opt-in mechanisms**, and the planned change must pick one:
   (a) *configuration/schedule-selected extension* (binary roots, small-modulus roots, `RootRowBatching`,
   `SelectiveL2ResponseModelId` variant) and (b) the **`dev-protocol` Cargo feature** for "extensions [that] replace
   part of the current proof grammar instead of adding a configuration beside it" (`docs/branches.md:125-163`), with its
   own schedule set `artifacts/schedules-dev/` and CI jobs. The `dev-protocol` change table is currently **empty**
   (`docs/branches.md:161-163`: "*(none)* … the dev protocol currently equals the current protocol") and `artifacts/schedules-dev` is byte-equal to `artifacts/schedules`.
3. **Whiteout is not on `dev`.** `dev` has only the ZK *seams* that landed on `main` (#431, #491–#494, #517) plus two
   stub crates (309 lines total, "no proof path depends on it"). The full Whiteout implementation lives on
   `whiteout/e2e`, which is cut from **`main`@`b5cd0fb17` (#517)**, 160 commits ahead, and does **not** contain any
   `dev` extension. A dry-run merge of `whiteout/e2e` into `dev` conflicts in **85 files**.
4. **`akita-projection` does not exist on `dev`.** It was added to `main` by #518 (one of the two commits `dev` has not
   synced). `main` has only plan/codec/core (2,827 lines, no dependents). The forward and transpose kernels are on
   `quang/akita-projection` (`main`+9) and, as a separate copy, on `whiteout/e2e`.
5. The **binary (LaBinius) path has no norm mechanism of its own**: it reuses the ordinary Stage 1 digit-range engine
   through seams (`begin_root_digit_range`, `prove_stage1_session`), and its suffix is the ordinary fold. Replacing the
   digit-range proof therefore touches the binary root on `dev`.
6. The "September design" the user remembers is most likely `origin/codex/iterated-jl-foundation` (last commit
   2026-09-12; `specs/iterated-jl-shortness.md` 1,196 lines, `crates/akita-{prover,verifier}/src/protocol/jl.rs`,
   `crates/akita-types/src/jl/`), 40 commits off an old `dev`, 396 behind current `dev` **(inferred from branch name,
   date and contents; not verified against the user's memory)**.

## 1. `git diff --stat origin/main origin/dev` by crate

Topology: merge base `b5cd0fb17` (#517). `dev` is **651 commits ahead, 2 behind** `main`
(behind: #518 `akita-projection`, #374 golden digests). `main` itself has only 50 commits.

Two-dot diff `origin/main origin/dev`: 828 files, +137,759 / −7,077.
Three-dot footprint (`origin/main...origin/dev`): 815 files, +137,758 / −3,939; of those **411 files of `main` are
modified** (`--diff-filter=MDR`: +21,491 / −3,939) and 404 are added.

| Area | files | + | − | Notes |
|---|---|---|---|---|
| `crates/akita-types` | 124 | 31,391 | 959 | new `binary/`, `native_root_relation/`, `proof/commitment/`; 36 `main` files modified (+1,035/−959) |
| `crates/akita-cpu-backend` | 183 | 28,839 | 1,095 | binary root kernels + heavy perf work; **114 `main` files modified (+8,589/−1,095)** |
| `crates/akita-algebra` | 97 | 19,937 | 142 | trinomial ring, binary field, NTT kernels |
| `specs` | 28 | 14,740 | 12 | `binary-*.md`, archived `labinius-*.md` |
| `crates/akita-pcs` | 48 | 10,919 | 323 | binary e2e, small-modulus root, bytes pin test |
| `crates/akita-params` | 61 | 6,365 | 449 | 50 `main` files modified (+2,083/−449) |
| `crates/akita-metal` | 30 | 6,298 | 0 | **dev only** |
| `crates/akita-verifier` | 33 | 3,999 | 326 | binary root, small-modulus scan |
| `artifacts` | 26 | 3,071 | 0 | `schedules-dev/`, `schedule-catalog-dev.tsv`, `schedules-binary-stage3*` |
| `crates/akita-challenges` | 17 | 2,939 | 72 | `FoldChallengeDistribution`, binary challenge family |
| `crates/akita-planner` | 41 | 2,133 | 65 | `native_root.rs`, `prime_planes.rs`, response model #512 |
| `crates/akita-prover` | 19 | 1,354 | 450 | binary root, session-transport seams |
| `scripts` | 11 | 1,097 | 28 | `binary-full-size.sh`, `check-jolt-pins-on-main.sh`, `--dev` artifact flag |
| `crates/akita-transcript` | 8 | 983 | 33 | canonical receive, logging |
| `crates/akita-sis-estimator` | 17 | 776 | 2 | q24 width table, `Q128Offset275` row sharing; **no L2 change** |
| `crates/akita-schedules` | 10 | 688 | 101 | `native_root.rs`, root-transition seam, response model id |
| `crates/akita-config` | 15 | 337 | 46 | `ROOT_ROW_BATCHING`, `selective_l2_response_model()` |
| `crates/akita-zk-verifier` | 4 | 219 | 0 | **dev only**, stub |
| `crates/akita-zk-prover` | 4 | 90 | 0 | **dev only**, stub |
| `crates/akita-projection` | 12 | 0 | 2,827 | **main only** (dev has not synced #518) |
| `crates/akita-sumcheck` | 1 | 7 | 2 | Cargo.toml only |

Crates only on `dev`: `akita-metal`, `akita-zk-prover`, `akita-zk-verifier`. Crate only on `main`: `akita-projection`.
Other build differences: `dev` pins jolt `0029819d…`, `main` pins `25d87ba6…` (and `whiteout/e2e` pins `b30f2fe4…`,
`quang/akita-projection` pins `1d991ce9…` — four branches, four pins). Toolchain is 1.99.1 everywhere.

## 2. Rules that constrain a protocol extension

### 2.1 `docs/branches.md`

Base-branch table (`docs/branches.md:22-33`): "New protocol extension, opt-in feature, or compute backend → `dev`";
"Change to the current protocol → `main`, with a spec per CONTRIBUTING.md"; "Behavior-preserving refactor that an
extension needs (an extension seam) → `main`".

Extension contract (`docs/branches.md:71-123`), for every *existing configuration* (any schedule catalog `main`
accepts) with no extension selected:

1. default-feature `dev` MUST produce the same setup, commitment and proof bytes and transcript state as `main`;
2. the same with every extension Cargo feature enabled (Cargo feature unification);
3. enabling a Cargo feature MUST NOT select an extension;
4. `dev` accepts a proof exactly when `main` accepts;
5. a compute backend MUST produce the CPU backend's proof bytes;
6. `dev` MUST NOT modify an existing trusted schedule artifact (it MAY add new ones);
7. verifier-reachable extension code follows the verifier no-panic contract.

"A caller *selects* an extension by choosing it explicitly at runtime, for example through a configuration type, a
schedule, or a backend handle" (`docs/branches.md:77-79`).

**`dev` only** — the dev protocol (`docs/branches.md:125-163`; absent on `main`): rules 2 and 3 do not apply to the
`dev-protocol` feature. It MUST be off by default and enabled by no other feature; with it off rules 1, 4, 6 hold;
`akita-params` owns it, defines `DEV_PROTOCOL` and **one constant per change**, and other crates read the constant and
MUST NOT test the feature; it has its own schedule set (`artifacts/schedules-dev/`, `artifacts/schedule-catalog-dev.tsv`)
regenerated with `scripts/generate-schedule-artifacts.sh --dev`; CI jobs `test-dev-protocol-drift` and
`test-dev-protocol`; every change MUST be listed in the table, which currently reads "*(none)* … the dev protocol
currently equals the current protocol".

Footprint rules (`docs/branches.md:165-270`): extension code in new crates/modules behind an off-by-default Cargo
feature; `main` files change only to register at a declared seam; anything larger lands first on `main` as a
behaviour-preserving refactor marked `Extension seam:` plus a tracking issue; sync `main`→`dev` with a merge commit;
`git diff --name-only --diff-filter=MDR origin/main -- artifacts/schedules/` must print nothing.

Moving to `main` (`docs/branches.md:272-287`): never merge `dev` wholesale; cherry-pick the extension's files and seam
registrations onto a branch from `main` and follow the spec workflow.

### 2.2 CONTRIBUTING.md / AGENTS.md / STACK.md

- CONTRIBUTING.md (identical on both branches): a spec is required for "proof, transcript, serialization, or verifier
  behavior changes" and for changes over ~500 non-trivial lines; workflow `specs/TEMPLATE.md` → `spec` label →
  `spec-review-request` → rubric `specs/SPEC_REVIEW.md` (ambiguity ≤ 20 %) → `spec-approved` → implement. Docs must not
  drift (`./scripts/check-doc-guardrails.sh`; fold shipped specs into the book per `specs/PRUNING.md`). The production
  `generated_sis_table/` is regenerated by the Rust generator, and Sage goldens "must not overwrite the production
  L-infinity table".
- AGENTS.md: "NO backward-compatibility guarantees"; "On `dev`, an unselected extension must leave setup, commitment,
  and proof bytes identical to `main`, even when its Cargo feature is enabled"; single source of truth ("Security and
  sizing contracts must use the same primitives the verifier enforces. No split-brain where certification and MSIS
  pricing read different bounds"; no thin wrappers; checked `usize` formulas only from `akita_error::checked`);
  verifier no-panic contract; the Book must not cite the unpublished paper. `dev` adds three `check-crate-deps.sh`
  targets (`akita-metal`, `akita-zk-verifier`, `akita-zk-prover`) and `scripts/check-jolt-pins-on-main.sh`.
- STACK.md (identical): describes the setup-offloading stack; the generally applicable rules are semantic stack
  branches each green against its parent, generated schedule tables isolated from protocol-review diffs, no
  compatibility shims. It also records an "optimized target" two-stage shape for a level
  (`STACK.md`, "Slice 03B/04") that is relevant background for restaging.
- Precedent for a grammar-replacing change: `specs/recompute-last-terminal-block.md` — landed on `dev` behind
  `dev-protocol` (#177, constant `RECOMPUTE_LAST_BLOCK = DEV_PROTOCOL` read at
  `akita-prover …/fold/mod.rs`, `…/suffix.rs`, `akita-verifier fold/mod.rs`, `fold/terminal.rs` in commit `12d486b0b`),
  then promoted to `main` by spec/PR #293.

### 2.3 What "opt-in extension selected through configuration" looks like in code

**Config type.** `CommitmentConfig` (`crates/akita-config/src/lib.rs:388-543`) is a compile-time trait whose items are
the selection surface. Extension-relevant items, each with a default equal to `main` behaviour:

| Item | Line | Selects |
|---|---|---|
| `const ROOT_ROW_BATCHING: RootRowBatching = Independent` | `lib.rs:426` | root evaluation batching rule (dev only) |
| `fn ring_challenge_config(d) -> FoldChallengeDistribution` | `lib.rs:444` | fold challenge family (type widened on dev) |
| `fn opening_basis_range()` / `inner_basis_range()` | `lib.rs:472,476` | log-basis search domains |
| `fn recursive_setup_planning()` / `selection_policy()` | `lib.rs:496,506` | planner objective |
| `fn selective_l2_response_model() -> SelectiveL2ResponseModelId` | `lib.rs:523` | response model (dev only, #512) |
| `fn schedule_family_name()` | `lib.rs:528` | which `.aks` artifact is loaded |
| `const IS_ZK: bool = false` | `lib.rs:535` | zero knowledge (seam from main #494) |
| `const ZK_SCHEDULE_FAMILY_NAME: Option<&str> = None` | `lib.rs:542` | ZK schedule family |

Adapters must forward every item (`impl_catalog_family!` at `lib.rs:20-66`,
`crates/akita-config/src/recursive_commitment.rs:62-64`); #512 added a test that an adapter forwards the response
model (`lib.rs:684-710`).

**Config → planner policy → catalog identity.** `policy_of::<Cfg>` (`lib.rs:102-125`) builds `PlannerPolicy`
(`crates/akita-schedules/src/runtime.rs:246-272`), whose fields (cost model tag, response model tag, selection policy
tag, both SIS table digests, basis ranges, ring-dimension schedule, …) are hashed by
`crates/akita-schedules/src/policy_digest.rs:10-48`. A catalog planned under one policy does not bind to a config that
declares another. Identity enums carry explicit, never-reused tags (`runtime.rs:56-64`, `SelectionPolicyId::tag`).

**Schedule encodes the per-level mechanism.** The A-role norm mechanism is already a schedule field:
`InnerCommitSecurityRoute` (`crates/akita-params/src/sis/physical_l2.rs:153-176`) with variants `Linf(SisTableKey)`,
`L2 { table_key, response_l2_sq_cap, norm_proof_shape }` and, on `dev`, `LinfSmallModulus { key, prime }` — documented
as "the last one, so the serialized form of the other two is unchanged". Catalog snapshot rows show it per level
(`artifacts/schedule-catalog.tsv`, policy column: `…dA=64,sec=Linf]/L3[…sec=L2]/…/T[…sec=L2]`).

**Prover/verifier branch on the schedule, not on a feature.**
- Verifier Stage 1 asks the schedule for shapes: `plan.digit_range_plan().proof_shapes_for_route(num_rounds,
  lp.inner().matrix.security_route())` (`crates/akita-verifier/src/stages/stage1.rs:248`), then matches
  `InnerCommitSecurityRoute::L2 { .. }` (`stage1.rs:260-262`) and calls `verify_physical_l2_norm` (`stage1.rs:148`).
- `DigitRangePlan::proof_shapes_for_route` maps route → shape (`crates/akita-params/src/layout/digit_range.rs:252-297`).
- Prover: `prove_stage1` reads the same route and cap
  (`crates/akita-prover/src/protocol/prove/fold/sumcheck.rs:161-279`).
- Root dispatch by claim kind: `match claims.groups().first().map(|g| g.kind())` in
  `crates/akita-verifier/src/fold/root.rs:10-59` and `crates/akita-prover/src/protocol/prove/root.rs:57-125`;
  `GroupClaimKind::{Ordinary, Binary{..}}` in `crates/akita-types/src/opening_claims/kind.rs:6-20`, with a fallthrough
  arm returning "root group kind is not enabled in this protocol engine".
- ZK guard: the clear prover and verifier refuse `Cfg::IS_ZK`
  (`crates/akita-prover/src/protocol/prove/execution.rs:301-305`, `crates/akita-verifier/src/fold/verify.rs:108-112`).

**Cargo feature only compiles the variant in.** E.g. `RootRowBatching::TwoSingletonPowers` exists only under
`root-row-powers` (`crates/akita-params/src/transcript_grinding/root_row.rs:9-17`), but it is *selected* by
`Cfg::ROOT_ROW_BATCHING`; `binary` compiles `GroupClaimKind::Binary` but a caller selects it by building a binary
claim. This satisfies rules 2/3.

**Transcript domain separation / protocol ids.** Global identifiers are equal on `main`, `dev` and `whiteout/e2e`
and an extension must not bump them (that would break rule 1):
`PROTOCOL_VERSION = 8` and `CONTEXT_DOMAIN = "akita-pcs/native-context/v8"`
(`crates/akita-transcript/src/proof_stream.rs:60,88`); `AKITA_INSTANCE_DESCRIPTOR_VERSION = 6`
(`crates/akita-params/src/descriptor_bytes.rs:8`); `GRINDING_ENCODING_VERSION = 5`,
`GRINDING_QUERY_POLICY_REVISION = 5`, `FOLD_COORDINATE_ORACLE_REVISION = 2`
(`crates/akita-params/src/transcript_grinding.rs:25-29`); `GroupCommitPhaseParams::VERSION = 4`
(`crates/akita-params/src/schedule/profiles.rs:115`); artifact `AKSCHD01` v1
(`crates/akita-schedules/src/artifact.rs:27-28`). Extensions separate themselves by:
- the **instance descriptor**: `SetupSection.protocol_features = ProtocolFeatureSet { zk: Cfg::IS_ZK }`
  (`crates/akita-types/src/instance_descriptor/mod.rs:161-165,178`; set at
  `crates/akita-config/src/transcript_binding.rs:74`; decode rejects any set other than the expected one), and
  `PlanSection { schedule_selection, effective_schedule_digest }` which binds the full effective schedule, hence the
  route of every level (`main:crates/akita-types/src/instance_descriptor/mod.rs:200-215`);
- a **grinding-plan domain**: `RootRowBatching::plan_domain()` returns `b"akita/grinding-plan/v1"` or
  `b"akita/grinding-plan/root-row-powers/v1"` (`root_row.rs:20-26`; base domain at `transcript_grinding.rs:41`);
- **new site discriminators appended after the legacy ones**: binary group grinding runs push discriminators 17/18,
  "New discriminators keep every legacy site's encoding unchanged" (`git diff origin/main origin/dev --
  crates/akita-params/src/transcript_grinding.rs`); site families are `SITE_FAMILY_* = 1..=13`
  (`proof_stream.rs:95-119`), with `SITE_FAMILY_PHYSICAL_L2 = 5` already taken and `whiteout/e2e` taking 14
  (`e2e:crates/akita-transcript/src/proof_stream.rs:121`, `SITE_FAMILY_RESPONSE`);
- **append-only enum tags**: `SisModulusProfileId::Q128Offset275 => 4` with "Tag 3 stays unassigned"
  (`descriptor_bytes.rs` diff); `SelectiveL2ResponseModelId` tag 2 (`runtime.rs:61`);
- a serde trick that preserves legacy encodings: `FoldChallengeDistribution` serialises `SignedSparse` exactly as the
  old `SparseChallengeConfig` and encodes `BinaryRoot` as a reserved impossible weight
  (`crates/akita-challenges/src/family.rs:13-53`).

**Schedule/catalog admission of extension rows.** Extension rows that are not ordinary artifacts need explicit
admission: `ResolvedScheduleRow::with_root_transition` and `require_ordinary_artifact`
(`crates/akita-schedules/src/resolve.rs:43-80`), trait `RootTransitionValidation` (`resolve.rs:111-125`),
`NativeRootTransition` (`crates/akita-schedules/src/native_root.rs:1-45`: "Native rows are never ordinary
artifacts"). Separate artifact directories exist per extension (`artifacts/schedules-binary-stage3*`).

**The `dev-protocol` alternative.** `DEV_PROTOCOL = cfg!(feature = "dev-protocol")`, `SCHEDULE_ARTIFACT_SET`,
`SCHEDULE_CATALOG_SNAPSHOT` (`crates/akita-params/src/layout/tail_segments.rs:27-49`); feature declared at
`crates/akita-params/Cargo.toml:33` and forwarded by `akita-config`, `akita-pcs`, `akita-planner`,
`profile/akita-recursion/artifact`. Tests that pin current-protocol bytes opt out with
`#![cfg(not(feature = "dev-protocol"))]` (`crates/akita-pcs/tests/ordinary_grouped_root_bytes.rs:5`,
`live_prefix_two_group.rs:5`, `small_modulus_root.rs:13`).

## 3. Fold-level protocol path: where `dev` differs from `main`

### 3.1 Per-file delta (two-dot numstat `origin/main origin/dev`; "identical" = no diff)

Stage verifiers / fold drivers:

| File | main lines | dev lines | delta | What changed on dev |
|---|---|---|---|---|
| `crates/akita-verifier/src/stages/stage1.rs` | 320 | 320 | identical | — |
| `crates/akita-verifier/src/stages/physical_l2_norm.rs` | 336 | 336 | identical | — |
| `crates/akita-verifier/src/stages/stage2.rs` | 782 | 777 | +14/−19 | relation weights behind `&dyn Stage2RelationWeights` (binary root supplies its own) |
| `crates/akita-verifier/src/stages/stage3.rs` | 436 | 477 | +41/−0 | singleton Stage 3 replay seam (`stage3.rs:71`) |
| `crates/akita-verifier/src/fold/mod.rs` (`verify_fold` at `:99`) | — | — | +6/−0 | module registrations |
| `crates/akita-verifier/src/fold/suffix.rs` | 398 | 398 | identical | — |
| `crates/akita-verifier/src/fold/verify.rs` | 325 | 331 | +37/−31 | `verify_on_state` output hook; admission moved to `fold/admission.rs` |
| `crates/akita-verifier/src/fold/root.rs` | 175 | 59 | +33/−149 | now a kind dispatcher; body moved to new `fold/ordinary_root.rs` (176) |
| `crates/akita-verifier/src/terminal/direct.rs` | 840 | 1,010 | +207/−37 | small-modulus/integer-quotient terminal handling |
| `crates/akita-verifier/src/claims.rs` | 311 | 311 | identical | — |

Stage provers:

| File | main | dev | delta | What changed on dev |
|---|---|---|---|---|
| `crates/akita-prover/src/protocol/prove/fold/mod.rs` (`prove_fold` at `:519`) | 882 | 773 | +7/−116 | `commit_next_witness` moved to new `fold/commitment.rs` (119) |
| `crates/akita-prover/src/protocol/prove/fold/sumcheck.rs` | 914 | 913 | +168/−169 | Stage 1/2/3 split into reusable *session transports*: `prove_stage1_session` (`:291`), `prove_stage2_session` (`:650`), `prove_stage3_session` (`stage3_transport.rs`) |
| `crates/akita-prover/src/protocol/prove/root.rs` | 225 | 132 | +43/−136 | kind dispatcher; body in new `ordinary_root.rs` (177) |
| `crates/akita-prover/src/protocol/prove/suffix.rs` | 681 | 681 | identical | — |
| `crates/akita-prover/src/protocol/fold_grind.rs` | 633 | 634 | +8/−7 | challenge type rename |
| `crates/akita-prover/src/backend/traits.rs` | 250 | 331 | +81/−0 | seams `begin_root_digit_range` (`:178`), `begin_root_relation` (`:244`), `prepare_root_group`, `build_root_group`, `import_root_witness` |
| `crates/akita-prover/src/backend/plans/{mod,relation}.rs` | 540/201 | 543/222 | +4/−1, +21/−0 | typed relation request seam |
| `crates/akita-prover/src/backend/messages.rs` | 254 | 254 | identical | — |

CPU kernels:

| File | delta | Note |
|---|---|---|
| `crates/akita-cpu-backend/src/opaque/sumcheck/physical_l2_norm.rs` | +2/−2 | cosmetic |
| `…/sumcheck/digit_range/session.rs` | +6/−1 | |
| `…/sumcheck/digit_range/round_accumulation.rs` | +284/−5 | perf (dev-only tile/class work) |
| `…/sumcheck/digit_range/class_indexed_product.rs` | +246/−4 | perf |
| `…/sumcheck/digit_range/compact_digit_source.rs`, `exact_prefix.rs` | +62/−25, +29/−62 | perf |
| `…/sumcheck/relation_range_image/*` | ~+330/−80 over 8 files | negative-binary weights, wide mass, weight oracle |
| `crates/akita-cpu-backend/src/opaque/fold.rs` (ẑ planes from z) | +43/−17 | `try_write_generated_planes`, `centered_response_rows` |
| `…/opaque/witness_build/finalize.rs` | +380/−26 | integer-quotient rows, generated planes |
| `…/opaque/recursive/witness/stage_sessions.rs` | +175/−10 | dense/structured public relation weights seams (`:260`, `:307`) |

Wire types / transcript:

| File | delta | Note |
|---|---|---|
| `crates/akita-types/src/l2_sites.rs` | identical | physical-L2 proof-stream grammar |
| `crates/akita-types/src/fold_sites.rs` | identical | |
| `crates/akita-types/src/proof/stage1.rs` | identical | |
| `crates/akita-types/src/proof/relation_range_image.rs` | +1/−0 | |
| `crates/akita-types/src/proof/{mod,fold_challenges}.rs` | +4/−3, +1/−1 | |
| `crates/akita-types/src/transcript_grinding/replay.rs` | +31/−5 | |
| `crates/akita-types/src/proof/setup.rs`, `proof/commitment.rs` | +587/−507, +29/−346 | setup/commitment wire refactors (small-modulus, kind-tagged commitments); not fold stages |
| `crates/akita-transcript/src/proof_stream.rs` | +294/−18 | canonical receive (#510), no new site family |
| `crates/akita-sumcheck/src/proof_stream.rs` | identical | |

Params / norm bounds:

| File | delta | Note |
|---|---|---|
| `crates/akita-params/src/sis/physical_l2.rs` | +18/−3 | adds `LinfSmallModulus` route variant |
| `crates/akita-params/src/layout/digit_range.rs` | +2/−1 | new match arm |
| `crates/akita-params/src/layout/proof_size.rs` (proof-size oracle) | identical | |
| `crates/akita-params/src/sis/norm_bound.rs` | +38/−26 | `SparseChallengeConfig` → `FoldChallengeDistribution`; small-prime refusal at `:156-167` |
| `crates/akita-params/src/sis/honest_fold_policy.rs` | +26/−24 | type rename only |
| `crates/akita-params/src/sis/fold_linf_cap.rs` | +3/−3 | type rename only |
| `crates/akita-params/src/sis/l2_table.rs` | +6/−3 | `modulus_profile.row_owner()` (Q128Offset275 shares rows) |
| `crates/akita-params/src/sis/ajtai_key.rs` | +166/−2 | `Q128Offset275`, small-modulus matrix params |
| `crates/akita-params/src/schedule.rs` | +124/−14 | binary challenge selection seam (`:167`), native root |
| `crates/akita-params/src/schedule/sis_occurrences.rs` | +317/−20 | small-modulus SIS occurrences |
| `crates/akita-params/src/witness.rs` | +209/−185 | `ChunkedWitnessCfg` moved to submodule; new tail segment `WitnessIntegerQuotientRowLayout` (`:105-125`) |
| `crates/akita-params/src/layout/relation_layout.rs` | +102/−15 | integer-quotient relation rows |
| `crates/akita-params/src/transcript_grinding.rs` | +78/−2 | `RootRowBatching`, indexed binary group runs |
| `crates/akita-params/src/zk.rs` | +10/−5 | refuses hiding for `Q128Offset275` |

Planner / schedules / SIS estimator:

| File | delta | Note |
|---|---|---|
| `crates/akita-planner/src/response_model.rs` | identical | typed moment model |
| `…/schedule_params/candidate/recursive.rs` | +59/−3 | `models_recursive_linf_fold_digits()` at `:184` (#512) |
| `…/schedule_params/candidate/recursive/level_search.rs` | +70/−0 | extension-trace excludes setup prefixes (+test) |
| `…/schedule_params/suffix_dp/{candidates,search,terminal}.rs` | +96/−0, +12/−6, +2/−1 | |
| `crates/akita-planner/src/planner.rs` | +24/−6 | |
| new `crates/akita-planner/src/{native_root,prime_planes,root_setup}.rs` | 1,155 / 434 / 65 | binary root planning |
| `crates/akita-schedules/src/runtime.rs` | +130/−3 | `TypedProtocolMomentsUniversalLinfFoldDigitsV1` (`:21-96`) |
| `crates/akita-schedules/src/resolve.rs` | +173/−63 | root-transition seam |
| `crates/akita-schedules/src/{artifact,audit,candidate,policy_digest}.rs` | +52/−9, +34/−10, +15/−12, +53/−1 | |
| `crates/akita-sis-estimator/src/{euclidean,euclidean_width_table,width_table}.rs` | identical | Euclidean estimator untouched |
| `crates/akita-sis-estimator/src/akita.rs`, new `q24_width_table.rs` | +36/−0, +259 | q24 small-modulus table |
| `crates/akita-config/src/lib.rs`, `transcript_binding.rs` | +130/−12, +17/−2 | §2.3 |

Summary: the stage verifiers, the L2 proof code, the L2 proof-stream grammar, the proof-size oracle, the response
model and the Euclidean estimator are identical. `dev`'s edits in this path are (i) relocations into seams for the
binary root, (ii) the pervasive `SparseChallengeConfig` → `FoldChallengeDistribution` rename, (iii) one extra route
variant plus one extra witness tail segment for small-modulus groups, (iv) digit-range and relation kernel perf work in
`akita-cpu-backend`.

### 3.2 The existing L2 seam (same on both branches)

`rg -i "\bl2\b|l2_|_l2|euclid|norm_sq|squared_norm|sq_norm" crates`: `main` 1,490 matches in 172 files, `dev` 1,645 in
221 files. The extra `dev` matches are almost all false positives in new binary/NTT/Metal code (`l2` as a local name)
plus the response-model variant in `akita-schedules/src/runtime.rs` (16 → 29), `akita-config/src/lib.rs` (6 → 16),
`akita-schedules/src/policy_digest.rs` (4 → 7) and `akita-planner/…/recursive/tests.rs` (8 → 18).

What exists today (cites valid on `dev`; identical files on `main`):
- Route and shape: `InnerCommitSecurityRoute::L2`, `PhysicalL2NormProofShape::{Direct, LimbGram}`
  (`crates/akita-params/src/sis/physical_l2.rs:138-176`).
- Eligibility: `selective_l2_inner_matrix` returns `None` if `fold_level < 3 || num_claims != 1 || num_chunks != 1 ||
  fold_basis < 8` (`crates/akita-schedules/src/candidate.rs:34-45`); collision bound
  `role_a_collision_l2_sq_for_response_bound` (`crates/akita-params/src/sis/norm_bound.rs:101`), i.e.
  `C_2² = 64·γ²·S_max`.
- Verifier: `verify_physical_l2_norm` (`crates/akita-verifier/src/stages/physical_l2_norm.rs:210-311`), cap check at
  `:163`, exact integer reconstruction via centered lifts (`:112-205`); called from Stage 1 (`stages/stage1.rs:148`);
  Stage 2 batch challenge `GrindingSite::L2VirtualBatch` (`stage1.rs:282`).
- Proof-stream grammar: `l2_prefix`, `l2_virtual_evaluations` (`crates/akita-types/src/l2_sites.rs:27-78`);
  sumcheck protocol tag `SumcheckProtocol::PhysicalL2` (`crates/akita-params/src/transcript_grinding.rs:75-82`);
  grinding sites `L2SubclaimBatch`, `L2NormMerge`, `L2VirtualBatch` (`transcript_grinding.rs:155-163`; `:153-161` on `main`).
- Prover: `prepare_physical_l2_batch` (`crates/akita-prover/src/protocol/prove/fold/mod.rs:355`), kernel
  `crates/akita-cpu-backend/src/opaque/sumcheck/physical_l2_norm.rs`.
- Terminal: direct clear check of the exact squared norm (`crates/akita-verifier/src/terminal/direct.rs`).
- Euclidean SIS table: `crates/akita-params/src/sis/l2_table.rs`, `generated_l2_sis_table/`, estimator
  `crates/akita-sis-estimator/src/euclidean.rs`, `euclidean_width_table.rs`; digest in policy
  (`PlannerPolicy::sis_l2_table_digest`, `runtime.rs:262`).
- **ZK incompatibility today:** physical L2 refuses a masked channel — "The integer goes out through a plain
  exchange, which a masking channel would publish, so physical L2 is only admitted on a clear channel"
  (`crates/akita-types/src/l2_sites.rs:40-46,72-76`; `physical_l2_norm.rs:223-227`).

It covers only **z** (the physical response consumed by A), needs the digit bounds for no-wrap integer soundness, and
has no t̂/ê norm statement. `rg` finds no projection-based norm check anywhere in `crates/` on `dev`.

### 3.3 ZK on `dev`

- Crates: `crates/akita-zk-prover` (4 files, 90 lines) and `crates/akita-zk-verifier` (4 files, 219 lines) — ring
  helpers only. `crates/akita-zk-prover/src/lib.rs:1-7`: "exposes no zero-knowledge mode: nothing on the Akita proof
  path depends on it, and a caller cannot select it". `docs/crate-graph.md:34-35` says the same.
- Seams (all landed on `main`, so identical on `dev`; tracking issue akita#120):
  private-message channel `PrivateProofChannel` (`crates/akita-transcript/src/proof_stream/private.rs:1-30`);
  masked sumcheck hooks `bind_input_claim`, `exchange_round_body` (`crates/akita-sumcheck/src/proof_stream.rs:90-102`);
  masked-claim holder (`crates/akita-verifier/src/claims.rs:7`); masked prefix entry points
  (`crates/akita-prover/src/protocol/prove/suffix.rs:98`, `…/prove/ordinary_root.rs:75`,
  `crates/akita-verifier/src/fold/suffix.rs:315`, `fold/verify.rs:183`); cut end for replay `finish_through`
  (`crates/akita-types/src/transcript_grinding/replay.rs:603,771,792`); one-shot fold response (`nonce_bits = 0`,
  `crates/akita-transcript/src/proof_stream.rs:920`, `crates/akita-prover/src/error.rs:14`
  `FoldOverflow`, `crates/akita-params/src/transcript_grinding.rs:425`); one-shot sizing
  `FoldFailureTarget::OneShot { security_bits, masked_folds }`
  (`crates/akita-params/src/sis/honest_fold_policy.rs:18-32`); zero-width hiding-randomness/blinding columns
  (`crates/akita-params/src/schedule/profiles.rs:98-112` `blinding_cols`, `commitment_slicing.rs:261`,
  `layout/params.rs:127`, `witness.rs` `WitnessRandomnessLayout`, `akita-cpu-backend …/commitment_stage.rs:74`,
  `…/witness_build/assembly.rs:102`, `…/commitment/state_policy.rs:544`); hiding sizing
  `blinding_cols_for` (`crates/akita-params/src/zk.rs`); `ProtocolFeatureSet.zk`; `IS_ZK`,
  `ZK_SCHEDULE_FAMILY_NAME`.
- Whiteout branches: `whiteout/e2e` (main-based, +160) adds `akita-zk`, `akita-zk-common`, `akita-zk-prover`,
  `akita-zk-verifier` (≈27k lines), its own `akita-projection` (6,557 lines) used by all four zk crates
  (`e2e:crates/akita-zk*/Cargo.toml`), `ScheduleAdmission::{Clear, ZeroKnowledge}` and `require_clear_opening`
  (`e2e:crates/akita-config/src/lib.rs`), `masked_prefix.rs` in the verifier, a rewritten prover Stage 1
  (`e2e:…/prove/fold/stage1_sumcheck.rs` +587, `sumcheck.rs` −500), `sis/sigma_binding/`. An older stack
  `whiteout/w4-*` (2026-11-08) was cut from `dev` and is 90 `dev` commits stale; none of it is merged.

### 3.4 Binary (LaBinius) path on `dev`

- No separate norm check. The binary root imports an `i8` digit table and range-checks it with the ordinary engine:
  `DigitRangePlan::new(8)` → `backend.begin_root_digit_range(..)` → `prove_stage1_session`
  (`crates/akita-prover/src/protocol/prove/binary_root.rs:368-370`), then `prove_stage2_session` (`:389`) with a
  negative-binary `w(w+1)` predicate, then `prove_stage3_session` (`:458`). Spec: "Stage 1 range-checks the outgoing
  digit table, and Stage 2 binds the range image and linear identities to its one witness opening"
  (`specs/binary-opening.md:355-358`); padding cells are covered by "the Stage 1 range check, the successor's
  authentication of the table it committed and the physical-norm checks" (`:366-369`).
- "Projections" in the binary code are **not** norm projections: `BINARY_PROJECTION_COUNT = 7` uniform rows mod the
  small prime q that test a residual for divisibility, with a clear magnitude bound `2·U_J < P`
  (`crates/akita-types/src/binary/projection.rs:14-70`; `specs/binary-opening.md:345-351`).
- Small-modulus groups add `InnerCommitSecurityRoute::LinfSmallModulus` and integer-quotient digit rows in the
  witness tail, also covered by the ordinary digit range.
- Suffix folds after a binary root are ordinary folds and can already select the existing physical L2
  (the binary spec reports a "Physical L2" proof-size category, `specs/binary-opening.md:1750-1764`).

### 3.5 `akita-projection` on `dev`

Absent (`git ls-tree origin/dev crates/` has no such crate; no `Cargo.toml` references it). On `main` it is a
workspace member with no dependents (`main:Cargo.toml:16`; only `docs/crate-graph.md`, `scripts/check-crate-deps.sh`,
`book/src/how/architecture.md` mention it). `main:crates/akita-projection/src/lib.rs:1-46` exports `ProjectionPlan`
(certified topologies for `nu_z ∈ 10..=26`, Q64 and Q128 only, 136-bit integer-lift soundness), `ProjectionResponse`
(`(y_Pi, B_z)` codec), `TernaryCore`. `quang/akita-projection` adds `forward.rs`, `transpose/`, NEON and portable
kernels (+3,888 lines over `main`).

### 3.6 Other `dev`-only items that touch the same concepts

- #512 `TypedProtocolMomentsUniversalLinfFoldDigitsV1`: lets a config stop using the modelled source moment for Linf
  fold digits on recursive levels and take the universal fold policy's count instead
  (`crates/akita-schedules/src/runtime.rs:29-52,89-95`; read at
  `crates/akita-planner/src/schedule_params/candidate/recursive.rs:184`). No production config selects it yet (only
  tests reference it). It is the closest existing template for "new planner model selected by config, new catalog
  identity, old catalogs untouched".
- `FoldChallengeDistribution` replaces `SparseChallengeConfig` in every sizing signature
  (`crates/akita-challenges/src/family.rs:13`).
- `SisModulusProfileId::Q128Offset275` (second 128-bit prime; shares SIS rows through `row_owner()`).
- `akita-metal` is a kernel library (NTT, matvec, decompose, one-hot), not a `ProverBackend`; no Stage 1/2 kernel
  lives there, so rule 5 is not directly engaged by a sumcheck change **(inferred from `crates/akita-metal/src/lib.rs`
  module list)**.

## 4. Recommendation and merge hazards

### 4.1 Base branch

**Recommended: `dev`, after a fresh `main`→`dev` sync, clear (non-ZK) protocol first; do not base on `whiteout/e2e`.**
(Judgement; reasons below.)

- Policy: a new opt-in protocol mechanism belongs on `dev` (`docs/branches.md:22-33`). If the maintainers instead
  intend it as the new *current* protocol immediately, the documented route is `main` + spec; the precedent
  (#177 → #293) did `dev` first and promoted later.
- Technically cheap: the sync is small — a dry-run `git merge-tree` of `origin/main` into `origin/dev` conflicts in
  only 2 files (`.github/workflows/portability.yml`, `crates/akita-pcs/tests/integration.rs`) and brings in
  `akita-projection` (#518) and the golden-digest test (#374), both of which this work needs.
- Portable: the files that define the stage structure are identical on both branches (§3.1), so work based on `dev`
  moves to `main` later with modest rework, concentrated in hazards 1–3 of §4.3.
- `whiteout/e2e` is unmerged, 160 commits, has its own jolt pin and its own `akita-projection` copy, and conflicts
  with `dev` in 85 files and with `main` in 15 (10 of them inside `crates/akita-projection`). Building on it would tie
  this change's landing to Whiteout's. The ZK-masked variant (masked projections, four-square slack) should be a
  follow-up that attaches where Whiteout lands **(inferred)**.

Sub-choice on `dev` (this needs a decision from the user/maintainers; it changes the wiring plan):

| | A. schedule/config-selected | B. `dev-protocol` constant |
|---|---|---|
| Fits | "for 64 and 128 bit fields" while fp32 keeps Linf; per-level choice already exists (`InnerCommitSecurityRoute`); ZK and #512 use the same pattern | "replace part of the current proof grammar" (`docs/branches.md:127-131`); slot is idle |
| Cost | must thread a per-level mode through fold drivers and keep legacy bytes exact; new enum variants must be appended last; new schedule families and config presets | one build speaks only the new protocol; every workspace test must pass under `dev-protocol`; byte-pin tests need `cfg(not(feature = "dev-protocol"))` |
| Artifacts | new `.aks` families in `artifacts/schedules/` (allowed: "MAY add new artifacts") | regenerate `artifacts/schedules-dev/` with `--dev` |
| Rule 1–4 exposure | high care (shared code paths) | low with feature off |

My lean is A for the route/sizing/planner layers (they are already schedule-driven) and B only if the two-stage
restaging cannot be expressed without perturbing legacy transcripts **(inferred)**.

### 4.2 Divergence in the files we would touch

See §3.1 for per-file numbers. Condensed risk view:

- No divergence (edit freely, ports cleanly): `akita-verifier/src/stages/{stage1,physical_l2_norm}.rs`,
  `akita-verifier/src/fold/suffix.rs`, `akita-verifier/src/claims.rs`, `akita-types/src/{l2_sites,fold_sites}.rs`,
  `akita-types/src/proof/stage1.rs`, `akita-prover/…/suffix.rs`, `akita-prover/src/backend/messages.rs`,
  `akita-params/src/layout/proof_size.rs`, `akita-planner/src/response_model.rs`,
  `akita-sis-estimator/src/{euclidean,euclidean_width_table,width_table}.rs`, `akita-sumcheck/src/proof_stream.rs`,
  `akita-challenges/src/config.rs`.
- Small divergence (< 40 lines): `stage2.rs`, `fold/verify.rs`, `fold_grind.rs`, `physical_l2.rs`, `digit_range.rs`,
  `norm_bound.rs`, `honest_fold_policy.rs`, `fold_linf_cap.rs`, `l2_table.rs`, `candidate.rs`, `audit.rs`,
  `transcript_grinding/replay.rs`.
- Large divergence: `akita-prover/…/fold/sumcheck.rs` (+168/−169), `…/fold/mod.rs` (−116), `…/prove/root.rs`
  (−136), `akita-verifier/src/fold/root.rs` (−149), `akita-params/src/witness.rs` (+209/−185),
  `…/schedule/sis_occurrences.rs` (+317), `…/schedule.rs` (+124), `…/sis/ajtai_key.rs` (+166),
  `akita-schedules/src/{runtime,resolve}.rs` (+130, +173/−63), `akita-config/src/lib.rs` (+130),
  `akita-cpu-backend/…/digit_range/*` and `…/witness_build/finalize.rs` (+380).

### 4.3 Specific hazards

1. **Shared Stage 1 transport.** On `dev`, `prove_stage1_session` and `begin_root_digit_range` are shared with the
   binary root. Changing Stage 1's contract (two stages, z-L2 first) must keep the binary root's digit-range use
   intact or give it its own path; the seam's doc comment names issue #285.
2. **Type rename.** Every sizing function takes `&FoldChallengeDistribution` on `dev` and `&SparseChallengeConfig` on
   `main` (and on `whiteout/e2e`). New sizing code written on `dev` will not compile on `main`/`e2e` unchanged.
3. **Append-only serialized enums and tags.** `InnerCommitSecurityRoute` already has a third variant on `dev`
   (`LinfSmallModulus`); `main` and `e2e` have two. A new variant must be appended after it on `dev`, which gives it a
   different serde index than it would get on `main`. Same for `SumcheckProtocol` tags, `GrindingSite`
   discriminators (17/18 used by binary on `dev`), `SITE_FAMILY_*` (14 used by `e2e`), `SelectiveL2ResponseModelId`
   tag 2 (used on `dev`), `PlannerCostModelId`, `SelectionPolicyId` ("Never reuse an objective tag").
4. **Global versions must not move** on `dev` (`PROTOCOL_VERSION`, `AKITA_INSTANCE_DESCRIPTOR_VERSION`,
   `GRINDING_QUERY_POLICY_REVISION`, `GroupCommitPhaseParams::VERSION`): bumping any changes every existing proof and
   artifact and violates rules 1 and 6. PR #369 did bump them, but that was a `main` protocol change.
5. **Existing schedule artifacts must stay byte-identical** (rule 6; CI `test-schedule-artifact-drift` regenerates
   and diffs, with `--require-catalog-baseline-match` and a planner-cost baseline). Any change to the planner's
   default candidate set, tie-breaking or cost model that perturbs the 23 existing families fails CI. New candidates
   must be gated on the new policy identity.
6. **SIS tables.** `PlannerPolicy` binds both table digests (`SisTableDigest`, `SisL2TableDigest`). Extending the
   Euclidean table (it stops at D512 and three modulus profiles per the selective-L2 spec) changes
   `SisL2TableDigest::CURRENT` and therefore every existing catalog's policy digest unless the new cells live under a
   separate table/digest **(inferred from `validate_policy` requiring "the current audited Euclidean table",
   `runtime.rs` test at `:1065-1077`)**.
7. **Golden digests.** After the sync, `crates/akita-pcs/tests/golden_proof_digests.rs` pins five rows
   (`fp128_onehot` 12/18/16+14, `fp128_dense` 14, `fp64_dense` 14). They must not move under approach A; under B the
   test needs the `cfg(not(feature = "dev-protocol"))` treatment.
8. **cpu-backend churn.** `dev` has active perf work in `digit_range/` and `relation_range_image/` (#527, #530, #532
   in the last days); expect conflicts if the new L2 kernels edit those files rather than adding new modules.
9. **jolt pin.** `dev`, `main`, `whiteout/e2e`, `quang/akita-projection` pin four different jolt revisions; `dev`
   enforces `scripts/check-jolt-pins-on-main.sh`. Pulling projection kernels from `quang/akita-projection` drags
   jolt-API refactors (`refactor: use jolt-poly equality tables`, `express Akita stage checks over jolt ClaimDomain`)
   that conflict with `dev` in 36 files in a dry-run merge.
10. **Whiteout later.** `whiteout/e2e` rewrites `prove/fold/sumcheck.rs` (−500, new `stage1_sumcheck.rs`),
    `stages/stage1.rs` (+111), `stages/stage2.rs` (+69/−74), `honest_fold_policy.rs` (+226), and
    `schedules/artifact*.rs`. Whichever of the two lands second will rebase across the same Stage 1/2 code.
11. **Existing L2 is clear-only** (`l2_sites.rs:40-46`): the public integer `response_l2_sq` is sent in the clear. A
    masked variant needs a different statement (inequality with slack), which the selective-L2 spec explicitly did not
    build (`specs/selective-l2-fold-security-sizing.md:167-168,1414-1418`).

## 5. Test / CI infrastructure relevant to a protocol change

Golden / byte pins
- `main:crates/akita-pcs/tests/golden_proof_digests.rs` (#374; not yet on `dev`): SHA3-256 of serialized commitments,
  proof length and proof digest for five clear catalog rows; regenerate by copying the `actual` table from the failure
  message into `CURRENT_PROTOCOL`. Run: `cargo nextest run -p akita-pcs --test integration -E 'test(golden_proof_digests)'`.
- `dev`: `crates/akita-pcs/tests/ordinary_grouped_root_bytes.rs` (grouped root proof bytes),
  `binary_end_to_end.rs` (binary pins), SIS goldens in `crates/akita-sis-estimator/tests/`
  (`euclidean_width_goldens.rs`, `fixed_infinity_goldens.rs`, `infinity_optimizer_goldens.rs`).
- `docs/branches.md` "Enforcement gap": until bytes are pinned, a `dev` PR that changes `main` files MUST compare proof
  bytes against `main` and record the result in the PR.

Schedule catalog
- `scripts/generate-schedule-artifacts.sh [--dev] [--check-catalog]` →
  `cargo run --release -p akita-planner --features catalog-gen[,dev-protocol] --bin gen_schedule_artifacts -- <dir>`.
- Artifacts: `artifacts/schedules/*.aks` (23 families, 126 rows in `artifacts/schedule-catalog.tsv`),
  `artifacts/schedule-planner-cost.tsv`, `artifacts/schedules-dev/`, `artifacts/schedule-catalog-dev.tsv`,
  `artifacts/schedules-binary-stage3*`.
- CI `test-schedule-artifact-drift` (`.github/workflows/ci.yml:200-247`): `scripts/check-external-schedule-artifacts.sh`;
  `cargo test --release -p akita-config --test trusted_schedule_artifact`; regenerate with `--row-progress
  --catalog-baseline artifacts/schedule-catalog.tsv --require-catalog-baseline-match --planner-cost-baseline
  artifacts/schedule-planner-cost.tsv` (≈18 min, 35 min timeout) and `diff -ru artifacts/schedules`; then
  `cargo run --release -p akita-planner --features catalog-security --example catalog_security -- --check`
  (direct modelled SIS cost of every schedule).
- CI `test-dev-protocol-drift` (`ci.yml:249-283`): the same with `dev-protocol` against `artifacts/schedules-dev`.

SIS tables
- `cargo run -p akita-sis-estimator --release --features parallel --example infinity_width_table -- --format
  rust-split --profile local-minimum`; Euclidean example `crates/akita-sis-estimator/examples/euclidean_width_table.rs`;
  Sage goldens under `scripts/sis_golden/`; `scripts/gen_sis_table.py`, `scripts/stitch_generated_sis_table.py`.

Proof-size oracle
- `crates/akita-params/src/layout/proof_size.rs` (planner and serializer share it) and
  `crates/akita-types/src/proof_size_tests.rs`; profile report `crates/akita-pcs/examples/profile/report.rs`.

Soundness / transcript suites
- `crates/akita-pcs/tests/{protocol_soundness,transcript_hardening,transcript_hardening_proptest,fold_linf}.rs`,
  `crates/akita-pcs/tests/akita_small_field_e2e/selective_l2.rs`,
  `crates/akita-pcs/src/scheme/tests/onehot/selective_l2.rs`
  (`selective_l2_proof_rejects_transcript_mutations`).
- CI `test-transcript-backends` (`ci.yml:285-346`, matrix `transcript-blake2b`/`transcript-keccak`) runs those with
  `logging-transcript`, plus `cargo test --release -p akita-types --no-default-features --features
  prover,logging-transcript,<backend>` ("Audit the grinding plan across akita-types shapes").
- `scripts/check-proof-stream-guardrails.sh` (CI "Enforce proof-input guardrails").

Fuzz
- `fuzz/fuzz_targets/`: `pcs_{batch,dense,liveness,onehot,parallel,recursive,reject,shared}.rs`,
  `sumcheck_{rounds,roundtrip}.rs`, `transcript_{labels,roundtrip}.rs`, `fold_challenges.rs`, `decompose.rs`,
  `schedule_artifact.rs`, `public_deserialize.rs`, `verifier_boundary.rs`, `prover_boundary.rs`, … Weekly on `main`
  only (`.github/workflows/fuzz.yml`, cron `43 9 * * 1`).

Full test pass and labels
- `.github/workflows/full-tests.yml`: runs in the `main` merge queue, on a PR labelled **`run-full-tests`**, on manual
  dispatch and nightly. Command:
  `cargo nextest run --lib --bins --tests --profile ci --cargo-profile ci-test --no-default-features --features
  parallel,disk-persistence,catalog-gen,transcript-keccak`; job `test-dev-protocol` adds `,dev-protocol`.
  Note the `binary` feature is not in either list; binary tests run in the `binary-trinomial`/`binary-field` CI jobs.
- Benchmarks: label **`run-benchmarks`** (`.github/workflows/profile-bench.yml`); on a PR into `dev` they run the dev
  protocol.
- Required checks on `main`: `CI gate`, `Portability gate`, `Doc guardrails`, `Full tests gate`.

Preflight (AGENTS.md, exact)
```bash
scripts/generate-schedule-artifacts.sh
cargo fmt --all --check
taplo fmt --check
scripts/test-rust-file-lines.sh
scripts/check-rust-file-lines.sh --no-baseline
python3 -m unittest discover -s scripts/tests -p "test_*.py"
scripts/check-crate-deps.sh akita-verifier
scripts/check-crate-deps.sh akita-prover
scripts/check-crate-deps.sh akita-cpu-backend
scripts/check-crate-deps.sh akita-config
scripts/check-crate-deps.sh akita-planner
scripts/check-crate-deps.sh akita-setup
scripts/check-crate-deps.sh akita-metal          # dev only
scripts/check-crate-deps.sh akita-zk-verifier    # dev only
scripts/check-crate-deps.sh akita-zk-prover      # dev only
scripts/check-shared-field-identity.sh
scripts/check-jolt-pins-on-main.sh               # dev only
scripts/check-external-schedule-artifacts.sh
cargo machete --with-metadata
typos
./scripts/check-doc-guardrails.sh   # when changing book, specs, or docs/
```
Clippy (all must pass):
```bash
cargo clippy --all --all-targets --release --no-default-features --features parallel,disk-persistence,transcript-keccak -- -D warnings
cargo clippy --all --all-targets --release --no-default-features --features transcript-keccak -- -D warnings
cargo clippy -p akita-pcs --all-targets --release --no-default-features --features parallel,response-model-diagnostics,transcript-keccak -- -D warnings
cargo clippy --all --all-targets --release --no-default-features --features parallel,disk-persistence,transcript-keccak,dev-protocol -- -D warnings   # dev CI only
```
Tests: prefix nextest with `rtk`; scope with `-p/--lib/--test` before `-E`; final validation copies the command from
`full-tests.yml`. A new crate needs a `scripts/check-crate-deps.sh` entry and a `docs/crate-graph.md` row; Rust files
are line-capped (`scripts/check-rust-file-lines.sh --no-baseline`).

## 6. Method notes

- Diffs: `git diff [--stat|--numstat] origin/main origin/dev` and three-dot variants from `/home/user/akita`.
- Conflict counts come from `git merge-tree --write-tree --name-only` run with a scratch `GIT_OBJECT_DIRECTORY`
  (alternates pointing at the real object store), so no repository file, ref or object was written.
- Not done: no cargo build or test was run; conflict counts are file counts, not hunk counts; I did not read
  `whiteout/e2e`'s norm/projection protocol in depth (other reports cover it) nor verify the September branch
  identification with anything beyond branch name, date and contents.
