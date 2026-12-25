# 05 — The September L2/JL design and the current `akita-projection` crate

Read-only research. Repo `/home/user/akita` (all `origin/*` fetched). Cites are `path:line` on `main`
or `ref:path:line`. Statements I derived rather than read are marked **(inferred)**.

Shorthand for refs:

- `JL` = `origin/codex/iterated-jl-foundation` (worktree `/home/user/wt/codex-iterated-jl-foundation`, head `2109fa2c5`, 2026-09-12)
- `QP` = `origin/quang/akita-projection` (worktree `/home/user/wt/quang-akita-projection`, head `de7609f47`, 2026-12-22; open PR #503 against `main`)
- `WO` = `origin/whiteout/e2e` (head `5658dae25`, 2026-12-16)

---

## 0. Bottom line

1. **The September design exists and is intact**: `JL:specs/iterated-jl-shortness.md` (1,196 lines, status
   *proposed*, created 2026-09-03) is exactly the two-stage design described in the request: Stage 1 = exact
   norm of semantic `Z` only, virtualized in Stage 2 through committed `Zhat`; Stage 2 = existing relation +
   direct `Ehat`/`That` square terms. No-wrap comes from *iterated* dense 256-row balanced-ternary JL
   projections with a reverse chain of projection-reduction sumchecks.
2. **Only the projection half was built** (~9.5k lines: kernels, matrix MLE, planner types, wire, a
   schedule-inert prover/verifier for the projection reductions, an integration test). Stage 1 norm, Stage 2
   E/T terms, the schedule selector, the planner and the SIS inventory (spec slices 3–6) were never started.
   The branch stops on 2026-09-12 after x86 kernel tuning. No document records why (see §1.6).
3. **An exact-L2 norm sumcheck for `Z` already ships on `main`** — "selective L2" (PR #369, August). It is the
   real predecessor: Stage-1 norm sumcheck fused into the last range leaf, Stage-2 recomposition binding
   `z(r) = Σ_j B^j ẑ_j(r)`, Euclidean SIS pricing `64 γ² S_max`. Its no-wrap argument still depends on the digit
   range check; the September spec replaces that dependence with JL.
4. **The "better projection" is `akita-projection`**: one structured ternary map `Π : Z^{2^ν} → Z^{160}` (a
   tensor train of 2–3 ternary cores, 4 independent groups), certified once for the whole domain at
   `2^-136`, whose transpose MLE `(Πᵀλ)~(r)` the verifier evaluates in about 1M table lookups regardless of
   `ν ≤ 26`. In Whiteout the projection claim is fused into the norm sumcheck as one extra degree-2 term,
   so the whole September "JL prelude" (layer chain, reduction sumchecks, envelope manifest, per-event
   failure ledger) disappears.
5. **`main` has only the plan, sampler and codec** (PR #518). The forward and transpose evaluators are on
   `QP` (PR #503, open) and on the Whiteout branches. `dev` does not have the crate at all. On `main` nothing
   consumes it.

---

## 1. Task 1 — the September L2 / JL design

### 1.1 Where it is

| Item | Location |
|---|---|
| Spec | `JL:specs/iterated-jl-shortness.md` (blob `9bb1a54b`, exists on no other branch) |
| Spec commits | `33562ae6a` (2026-09-04, 957 lines), `cbda47620`, `6c3c381e4` "bind chunk-aggregated Z norm", `cfead6d79` "allocate certified tails by projection use" |
| Code commits | `b468ef089`, `422d4162b` (2026-09-04) then 33 commits `6111dbb18..2109fa2c5` (09-04 → 09-12) |
| Last merge from main | `727542801` (merge of `a5ab55cc7`) |
| PR | Spec header says "#471" (`JL:specs/iterated-jl-shortness.md:8`). In the current repository #471 is an unrelated closed PR, and no PR has this branch as head (REST lookup returned nothing). The link predates a repository renumbering **(inferred)**. |

Code added after `727542801` (`git diff --stat 727542801 JL`: 37 files, +11,229):

| Crate | Files | Content |
|---|---|---|
| `akita-algebra` | `src/jl/{mod,projection,mle,tests}.rs`, `jl/projection/{dense,x86_64}.rs`, `jl/mle/x86_64.rs` (≈5.1k lines) | packed balanced-ternary matrix, i8/i16/i32/i64/i128/field projection, block application, upper-left prefix, matrix MLE, column weights, block-tensor MLE |
| `akita-challenges` | `src/jl.rs`, `src/jl/aes_ctr.rs`, `jl/aes_ctr/x86.rs` | SHAKE256 → AES-128-CTR matrix expansion (`JL:crates/akita-challenges/src/jl.rs:25,66`) |
| `akita-types` | `src/jl.rs`, `src/jl/projection.rs` (1,326), `src/jl/wire.rs` (586) | CertifiedJL constants, envelope domain, member manifest, chain/batch/aligned-ET plans, headerless wire |
| `akita-transcript` | `src/labels.rs:98-108` | labels `ak/a/jlr`, `ak/c/jls`, `ak/a/jli`, `ak/c/jip`, `ak/a/jlt`, `ak/a/jle` |
| `akita-prover` | `src/protocol/jl.rs` (656) | "Schedule-inert prover for iterated JL block projection reductions" |
| `akita-verifier` | `src/protocol/jl.rs` (450) | matching verifier |
| `akita-pcs` | `tests/jl_projection_reduction.rs` (650) | round-trip, mutation, wire-shape, aligned-join tests |
| scripts/docs | `scripts/jl_budget_factory.{py,md}`, two JSON examples, `docs/jl-x86-kernel-measurements.md` | exact-rational failure-budget planner, measurements |

### 1.2 The protocol in the spec

**Selector.** One schedule-wide choice, `DigitRangeV1` or `IteratedJlExactL2V1`; no mixing across levels
(`JL:specs/iterated-jl-shortness.md:72-85`). First target fp64 and larger; fp32 is a shape specialization
(`:56-57`).

**What is constrained** (`:113-122`, `:152-159`):

| Vector | Integer claim / cap | SIS consumer | JL source | Where proven |
|---|---|---|---|---|
| aggregate semantic `Z = ‖_g Z_g`, `Z_g = ctr_q(Σ_c G_b Ẑ_g^(c))` | `S_Z ≤ C_Z` | every `A_g` | `ProjZ` | Stage 1 norm sumcheck; Stage 2 virtualization |
| literal `Ê` | `S_E ≤ C_E` | `D` | `ProjET` | direct Stage-2 square term |
| literal `T̂` | `S_T ≤ C_T` | `B` | `ProjET` | direct Stage-2 square term |
| `Ẑ` | none | none | none | committed gadget preimage only |
| compression `F`/`H` digits | none | compression matrices | none | negative-binary predicate stays |
| quotient rows, padding | none | none | none | relation and layout only |

Two points the spec calls load-bearing:

- `Z` is the *chunk-aggregated* response. A norm of concatenated chunk responses omits cross terms of
  `‖Z_g‖²` and under-prices the shared `A_g` rows (`:105-111`, `:757-762`).
- `Ẑ` need not be canonical. Dropping the digit predicate makes gadget recomposition non-injective
  (`(b, −1, 0, …)` is in the kernel of `[1, b, b², …]`), and that is acceptable: `A_g` consumes the norm of
  `Z_g`, not uniqueness of `Ẑ` (`:165-188`).

**Transcript order per nonterminal level** (`:246-264`):

```text
1. Bind the outgoing recursive witness (Ẑ, Ê, T̂).
2. Absorb one candidate index; derive every matrix envelope of the level's projection forest.
3. Send the final clear Z and ET projection images.
4. Check both clear-image energies against public thresholds.
5. Run the projection-reduction sumchecks.
6. Send S_Z; run Stage 1 (only relation: exact aggregate Z norm).
7. Fix every projection and Z-norm terminal claim.
8. Send S_E, S_T; check their caps.
9. Sample Stage-2 batching challenges.
10. Stage 2: ordinary relation, direct Ê/T̂ norms, compression relation + binary predicate, deferred linear bindings.
11. Authenticate the final witness MLE evaluation against the outgoing commitment.
```

**JL prelude** (`:277-331`). Two logical certificates, `ProjZ : Z → clear v_Z` and
`ProjET : Ê ‖ T̂ → clear v_ET`, with separate energy predicates and separate no-wrap caps `Q_Z`, `Q_ET`.
Each is a *chain* of block layers `P_i = I_{r_i} ⊗ J_i` with intermediate vectors kept prover-local; `Ê` and
`T̂` get private stems until both reach the same power-of-two length, then a public selector join feeds a
shared ET tail. The first cutover commits no projected image (`:69`).

**Succinct projection verification** (`:574-609`). For one block layer `Y[b,u] = Σ_v J[u,v] X[b,v]`:

```text
Y~(r_b, r_u) = Σ_{(b,v)} X[b,v] · eq(r_b, b) · J~(r_u, v)
```

a degree-2 sumcheck over `(b,v)`; at the terminal point the verifier evaluates `eq(r_b,s_b)·J~(r_u,s_v)` by
scanning the one local `J`. A reverse chain of these reductions leaves source MLE claims on `Z`, `Ê`, `T̂`,
which are deferred and closed in Stage 2.

**Stage 1** (`:611-643`): `Σ_u Z(u)² = S_Z mod q`, one claim even with several groups/chunks. Before the
sumcheck the verifier checks `S_Z ≤ C_Z`; `ProjZ` gives `‖Z‖² < Q_Z < q`, so the field equality lifts to an
integer equality. Terminal evaluations of `Z` are *not* authenticated here. Stage 1 "replaces the current
digit-range tree; it is not fused with a surviving range leaf".

**Stage 2** (`:645-700`). With `W` the literal witness table and `χ_E`, `χ_T` public indicator MLEs:

```text
W(X)·relation_weight(X)
+ ρ_E χ_E(X) W(X)² + ρ_T χ_T(X) W(X)²
+ ρ_bin eq(τ_bin,X) χ_bin(X) W(X)(W(X)+1)
+ W(X)·deferred_linear_weight(X)
+ opening and compression-relation terms          input claim adds ρ_E S_E + ρ_T S_T
```

"No E/T virtual table, preliminary norm sumcheck, or E/T norm terminal evaluation is permitted" (`:677`). The
direct squares "fit the existing degree-three Stage-2 bound" and add no rounds (`:685`, `:803-805`).

**Virtualizing `Z` through `Ẑ`** (`:702-730`). Every functional of semantic `Z` left by `ProjZ` and by the
Stage-1 norm sumcheck is rewritten as a public linear functional of all committed group/chunk planes:

```text
L(Z) = Σ_g Σ_u L_{g,u} Σ_c Σ_h b^h · W(π_Z(g,c,u,h))
```

a field equality, batched with fresh Stage-2 coefficients after all right-hand sides are absorbed, and
reduced to the same final `W(r)` that is opened against the outgoing commitment. `WitnessLayout` owns `π_Z`.

**Compression** (`:732-745`): the `F`/`H` negative-binary predicate stays, but its equality point must now be
sampled independently, because the old reuse of the range-tree Stage-1 point no longer makes sense.

**Exact SIS radii** (`:747-777`): `η²_{A_g,2} = 64 Γ_g² C_Z`; `η²_{D,2} ≤ (√C_E + √C_E')²`,
`η²_{B,2} ≤ (√C_T + √C_T')²` (= `4C_E`, `4C_T` with a uniform cap). The JL caps never price a matrix.

**fp32** (`:807-989`): role *shards*. Partition a role into fixed coordinate shards, each with its own JL cap
`< q`, prove each shard's field square-sum, lift, and add shard norms as checked integers. `Z` shards are cut
*after* chunk aggregation. Norm sharding and matrix sharding are separate decisions.

### 1.3 Parameter analysis in the spec

**Matrix law.** Balanced ternary, `Pr[0]=1/2`, `Pr[±1]=1/4`; "binary sign matrices are not a compatible
substitution for the pinned theorems" (`:509-512`).

**Constants.** Pinned from CertifiedJL revision `8ac6eda09c6f8b6fe38770f78489af610eb05023`
(`JL:crates/akita-types/src/jl.rs:23`, record at `:203-235`):

| 256-row result | Failure | Lower statement | Upper statement |
|---|---|---|---|
| L2 | `2^-128` each tail | `b² ≤ ‖w‖²` and `3b ≤ q` ⇒ output energy `≥ 29 b²` | output energy `≤ 338 ‖w‖²` |
| Linf | lower `2^-130`, upper `2^-128` | `b² ≤ ‖w‖²` and `2b ≤ q` ⇒ output Linf `> (21/50) b` | output Linf `≤ (39/4)‖w‖₂` |

(`JL:specs/iterated-jl-shortness.md:465-468`.) One-layer energy distortion is `338/29 ≈ 11.66`. L2 is the
baseline; Linf loses about `(975/42)²` per layer when converted back to energy (`:470-475`).

Comparison with LaBRADOR, from memory and not from the repo: LaBRADOR uses the same 256-row law with
`‖Πw‖ ≥ √30·b` under `b ≤ q/125` and `‖Πw‖ ≤ √337‖w‖`, each at `2^-128`. The repo's certified points are
`29` with margin `3b ≤ q` and `338`. The repo's only explicit LaBRADOR remark is that the paired-Rademacher
expansion "is the two-binary-pass law used by optimized LaBRADOR implementations"
(`JL:crates/akita-challenges/src/jl.rs`, doc on `expand_balanced_ternary_matrix`).

**Completeness / extraction inequalities** (`:345-368`). With per-layer floors `L_i`, upper thresholds `U_i`,
honest source cap `H`, accepted final energy `Ω`:

```text
completeness:  H · Π_i U_i ≤ Ω
extracted cap: Q = floor(Ω / Π_i L_i) + 1          (strict +1; structured block layers add a block-allocation factor)
admission:     Q < q, and every invoked threshold b satisfies 3b ≤ q
```

So the no-wrap cap exceeds the honest energy by the *product* of `U_i/L_i` over the chain.

**Wrap-around mod q.** Two mechanisms: the threshold form of the lower-tail theorem (`3b ≤ q`; "the actual
adversarial input norm is otherwise unrestricted", `:366-368`), and the final `Q < q` so that
`Σ Z² ≡ S_Z` lifts uniquely (`:630-633`).

**Failure ledger** (`:555-572`):

```text
ε_JL ≤ Σ_level candidates_level · Σ_depth Σ_use blocks_use · (δ_lower,use + δ_upper,use)
```

It counts logical uses and structured blocks, not matrices. For the dense nv30 planning estimate
(`:384-422`): 5,548 charged block applications with every chunk capped at 16,384 coefficients and every chain
ending at 256 rows; fold-level block counts `[4944, 458, 92, 28, 16, 10]`; 46 logical uses sharing 20
`(fold, depth)` envelopes; with two whole-forest candidates, `ε_JL ≤ 4·5548·2^-b < 2^-(b−14.438)`, so a
uniform `b = 151` gives `> 136.56` bits. The pinned registry only has 128-bit endpoints, so "a production
plan with several tail events MUST pin a strengthened per-event frontier" (`:378-382`).

**Path distortion actually computed** (`JL:scripts/jl_budget_factory.md`, table near the end), all at a
`2^-136` JL budget for the exploratory nv30 forest:

| Assignment | Budget used | Largest elementary path `Π U/L` |
|---|---|---|
| uniform 151 bits | `1387/2048` | ≈ 109,268 (`2^16.7`) |
| per-fold `[151,151,148,146,146,145]` | `4093/4096` | ≈ 109,268 |
| per-use greedy improvement | `1` | ≈ 85,452 (`2^16.4`) |

These omit the structured block-allocation and join factors, and the tool always reports
`productionAdmissible = false`.

**Matrix reuse and retries** (`:477-553`). One envelope `J_max[level, depth]` per (fold level, topological
depth); every use takes a literal upper-left prefix. No envelope may be applied twice along a dependency
path. Default is one attempt; if retries are allowed there is one candidate index for the whole level
forest, and retries multiply every tail opportunity.

### 1.4 What the code does and does not do

Implemented and tested:

- Balanced-ternary expansion and packed matrix with scalar / NEON / AVX2 / AVX-512 kernels; block
  projection `I_r ⊗ J`; centered-lift validation; matrix MLE `J~(r_u, r_v)` and column-weight tables.
- `JlProjectionBatchPlan`, `JlAlignedEtProjectionPlan`, envelope/member manifest validation, workspace
  bounds, retry encoding (`JL:crates/akita-types/src/jl/projection.rs:375-1104`).
- Prover: `prepare_jl_aligned_et_projection` → `absorb_jl_aligned_et_images` → `prove_jl_aligned_et_reduction`
  (`JL:crates/akita-prover/src/protocol/jl.rs:161,213,428`); the reduction is a plain product sumcheck
  (`BlockProjectionReductionProver`, `:558`). Verifier mirrors it
  (`JL:crates/akita-verifier/src/protocol/jl.rs:127,186,363`) and outputs `JlAlignedEtSourceClaims` (`:60`).
- Integration test `JL:crates/akita-pcs/tests/jl_projection_reduction.rs` (round trips on all shipped
  fields, mutation rejection, noncanonical clear-image aliases, headerless shape, aligned join).

Explicitly not done, by the code's own comments:

- "This foundation does not prove the private E/T stems or link them to that joined source; callers must
  authenticate the returned deferred source claim later" (`JL:crates/akita-prover/src/protocol/jl.rs:25-27`).
- The schedule identity is caller-supplied, not recomputed (`JL:crates/akita-types/src/jl/projection.rs:137-140, 165`).
- Nothing calls these modules from the fold prover/verifier. There is no `S_Z` Stage 1, no `χ_E`/`χ_T` Stage-2
  terms, no `IteratedJlExactL2V1` selector, no planner or proof-size integration, no SIS inventory entries.
  Spec slices 3–6 (`JL:specs/iterated-jl-shortness.md:1033-1069`) and every acceptance box (`:1114-1141`) are open.

### 1.5 Measured numbers

All from `JL:docs/jl-x86-kernel-measurements.md` (AMD EPYC 9554P, 2 visible CPUs, one Rayon thread).
They are kernel numbers, "not a complete PCS benchmark or a schedule-wide security claim".

| Operation at 256 × 16K | Time |
|---|---|
| Matrix expansion (public API) | 0.067 ms |
| Expansion + cold i32 projection | 0.32 ms |
| Packed AVX-512 integer projection kernel, i8 / i16 / i32 / i64 | 133 / 134 / 273 / 264 µs |
| Matrix field contraction (verifier scan), Fp32Ext / Fp64Ext / Fp128, AVX2 | 2.42 / 2.29 / 2.32 ms |
| Matrix MLE incl. eq tables, Fp32Ext / Fp64Ext / Fp128 | 2.99 / 2.30 / 2.57 ms |
| Column weights from point, Fp32Ext / Fp64Ext / Fp128 | 2.34 / 3.47 / 2.34 ms |
| AES expansion throughput | 7.6 GB/s stock, 22.5 GB/s VAES-512 |

Reading: one verifier scan of a local `J` costs about 2.3–3 ms single-threaded, and the nv30 plan had 20
envelopes, so up to roughly 50–60 ms of verifier matrix work for the whole proof if every envelope were
full size **(inferred, by multiplication; the branch never measured an end-to-end proof)**. No proof-size,
prover-time, or end-to-end verifier number exists for this design.

### 1.6 Why it stopped

No commit, spec section or note states a reason. What the record shows:

- The last eight days of work were x86 SIMD tuning of projection and MLE kernels, not protocol wiring.
- The last doc commit says the final tree did not get a completed full-suite run
  (`JL:docs/jl-x86-kernel-measurements.md`, "Validation scope").
- The spec's own open list (`:1091-1110`) is long: stem/tail shapes, envelope manifests, a certified per-use
  frontier above 128 bits, retry policy, clear-image encoding, fp32 shard counts.

Plausible causes **(inferred)**: the design carried a lot of planner surface (a projection forest per level,
46 uses / 20 envelopes, an exact-rational failure ledger, strengthened CertifiedJL endpoints that were not
yet pinned); verifier work linear in each local matrix; and main moved substantially afterwards
(compute-backend split, Whiteout). The structured single-shot projection in §2 removes most of that surface.

### 1.7 The earlier, shipped L2 design: selective L2 (on `main` and `dev`)

`specs/selective-l2-fold-security-sizing.md` (status *implemented*, PR #369, created 2026-08-06). The
September spec cites it as "the implemented selective physical-`Z` norm route that this proposal
generalizes" (`JL:specs/iterated-jl-shortness.md:1184-1185`).

- Linf stays at every fold. An L2 candidate is allowed at fold level ≥ 3 with one opening claim, one
  physical chunk, basis ≥ 8, and only if it lowers the A rank (`specs/selective-l2-fold-security-sizing.md:48-58`).
- Pricing: `C_2² = 64 γ² S_max` versus `C_inf = 8 κ₁ Z_inf` (`:64-75`); `γ` is a certified operator norm at
  D64/D128.
- **Direct shape**: if the largest square sum allowed *by the response digit ranges* is below `q`, Stage 1
  proves `S = Σ_x z(x)²` in the field (`:479-492`). The no-wrap bound therefore comes from the digit range
  check. **LimbGram shape** for small fields: block-wise limb Gram sums `I_jk`, each lifted from a centered
  interval and recombined as integers (`:494-535`).
- The norm term is fused into the last Stage-1 range leaf (`:537-549`).
- Stage 2 binds the virtual evaluation by recomposition `z(r) = Σ_j B^j ẑ_j(r)` with coefficients
  `[η, η², …]` reserved away from the constant term (`:551-582`).
- Cap: `S_max = ceil(M · q_c · 1.03 · 40/39)`; the `40/39` gives a Markov `1/40` per-nonce acceptance and 4,096
  nonces give `< 2^-149` exhaustion, *conditional on* the 3% source-model envelope, which is empirical
  (`:770-803`). This is the "current heuristic" completeness.
- "Four-square inequality proof" is listed as a rejected alternative because an exact integer norm plus a
  public comparison needs no slack variables (`:1414-1418`).
- Code: `crates/akita-verifier/src/stages/physical_l2_norm.rs` (336 lines),
  `crates/akita-cpu-backend/src/opaque/sumcheck/physical_l2_norm.rs` (380),
  `crates/akita-params/src/sis/physical_l2.rs` (`PhysicalL2NormProofShape`, `InnerCommitSecurityRoute`, `:138-154`),
  `akita_types::PhysicalResponsePlan`, test `crates/akita-pcs/tests/akita_small_field_e2e/selective_l2.rs`.

### 1.8 Other traces across branches

Swept every `origin/*` ref for `l2.norm|ell_2|norm.?sumcheck|johnson|\bJL\b|four.?square` in `specs`, `docs`,
`book/src`, `*.md`, deduped by blob id.

- `specs/iterated-jl-shortness.md`, `scripts/jl_budget_factory.md`, `docs/jl-x86-kernel-measurements.md`: only on `JL`.
- `crates/akita-algebra/src/jl/`: only on `JL`.
- `specs/selective-l2-fold-security-sizing.md`: 7 blob variants across branches, all the same implemented design.
- `specs/archive/2026-Q3/weak-binding-norm-fix.md`: superseded by selective L2 (`:9`). `relation-range-image-sumcheck.md` has no L2 content.
- `specs/fold-linf-rejection.md:46-47` only points at the selective L2 route.
- `specs/whiteout-akita.md` (on `origin/whiteout/sigma-retune`, `origin/quang/j0a-harness-row-l` and two others; not on `WO`) mentions a "hidden L2 check" as a Whiteout item (`origin/whiteout/sigma-retune:specs/whiteout-akita.md:698`) but contains no projection analysis.
- `origin/astra/compact-dense-prefix:STACK.md:231` mentions the "Stage-1 range/norm sumcheck" in passing.
- `origin/quang/binary-source-projections` is a different notion: seven "exact divisibility projections" for binary-source openings (`…:crates/akita-types/src/binary_source/projection.rs`), not a norm proof.

No other L2-norm-sumcheck design was found.

### 1.9 What is salvageable

| Asset | Use in the new design |
|---|---|
| Spec's security roles, source-coverage table, non-canonical `Ẑ` argument, chunk-aggregation rule | Carry over verbatim; they are independent of the projection family |
| Stage 1 / Stage 2 split, deferred-binding formula `L(Z)`, independent compression point, exact SIS radii | Carry over verbatim |
| fp32 role-shard construction | Only if fp32 is in scope; `akita-projection` supports Q64 and Q128 only |
| Selective-L2 code on `main` (Stage-1 norm sumcheck, `PhysicalResponsePlan`, recomposition binding, Euclidean SIS table, `InnerCommitSecurityRoute::L2`) | The actual implementation base for the `Z` half; needs the range-leaf fusion removed and the no-wrap source swapped |
| `jl_budget_factory.py` exact-rational ledger | Mostly unnecessary: one projection per role per level instead of thousands of block events |
| Dense 256-row kernels, AES expander, matrix MLE, reduction prover/verifier, envelope manifest | Superseded by `akita-projection`; keep only as a fallback or cross-check |

---

## 2. Task 2 — the `akita-projection` crate

### 2.1 What is where

| Ref | Crate contents |
|---|---|
| `main` (`121e539dd`, PR #518, merged 2026-12-22) | `plan.rs` (976), `plan/certificate.rs`, `core.rs` (sampler), `codec.rs`, `arith.rs` (U256), `kernels/chacha.rs`. No evaluator. 2,798 lines |
| `QP` (PR #503, open, base `main`) | adds `forward.rs` (583), `transpose.rs` (369), `transpose/{point,selectors,tests}.rs`, `kernels/{portable,neon,avx2,avx512}.rs`. 6,651 lines |
| `origin/quang/projection-certs` | same as the #518 content, based on `dev`-era `b5cd0fb17` |
| `WO` and other `whiteout/*`, `quang/whiteout-*` | an earlier copy with forward + transpose; same mathematics (the `plan.rs` diff against `QP` is one arithmetic helper) |
| `dev` | crate absent |

Crate description: "Structured ternary integer projections, exact-rational certificates and seekable
selector streams for Akita" (`crates/akita-projection/Cargo.toml`). The construction and the certifier are
attributed to FastBool and formalized in Lean in "Projection Certificates"
(`crates/akita-projection/src/lib.rs:11-14`).

### 2.2 Mathematical definition

Parameters of a plan: groups `g`, layers `L ∈ {2,3}`, widths `c_0..c_{L-1}`, power-of-two radices
`d_0..d_{L-1}` with `Π d_ℓ = 2^{ν}` (`crates/akita-projection/src/plan.rs:87-110, 809-814`).

Write a domain index in mixed radix, layer 0 on the least-significant digits:
`idx = a_0 + d_0·(a_1 + d_1·a_2)` (`QP:crates/akita-projection/src/transpose.rs:14-21`).

Each layer `ℓ` and group `γ` has a ternary core `T^ℓ_γ[o, i, a] ∈ {−1,0,+1}` with `o < c_ℓ`,
`i < c_{ℓ-1}` (`c_{-1} = 1`), `a < d_ℓ` (`crates/akita-projection/src/core.rs:48-62`). The forward map is

```text
u^0_γ[o, rem]  = Σ_{a<d_0}            T^0_γ[o, 0, a] · z[rem·d_0 + a]
u^ℓ_γ[o, rem'] = Σ_{i<c_{ℓ-1}} Σ_{a<d_ℓ} T^ℓ_γ[o, i, a] · u^{ℓ-1}_γ[i, rem'·d_ℓ + a]
y_{γ,o}        = u^{L-1}_γ[o, 0]
```

(`QP:crates/akita-projection/src/forward.rs:80-121`, reference at `:306-350`). Equivalently each group is a
matrix-product (tensor-train) row map

```text
Π_γ(idx) = T^{L-1}_γ(a_{L-1}) · … · T^1_γ(a_1) · T^0_γ(a_0)      (c_{L-1} × 1),
```

where `T^ℓ_γ(a)` is the `c_ℓ × c_{ℓ-1}` slice (test-only column oracle `QP:crates/akita-projection/src/core.rs:243-266`).

- **Output dimension**: `g · c_{L-1}` (`plan.rs:816-828`): 160 for the primary topologies.
- **Coefficient law**: every core entry is an independent balanced ternary: `P(+1)=P(−1)=1/4`, `P(0)=1/2`
  (`core.rs:14-19`). `Π` itself is a sum of products of such entries, so it is not sparse and not ternary.
- **Groups are independent chains**; acceptance requires every group's squared norm to be under the cap.

### 2.3 Deriving coefficients

Per layer, a ChaCha12 key is the first 32 bytes of

```text
SHAKE128("akita.projection.core.v2" ‖ seed(32) ‖ u64le(layer) ‖ u64le(groups) ‖ u64le(c_out) ‖ u64le(c_in) ‖ u64le(radix))
```

zero nonce, 64-bit block counter from 0 (`core.rs:3-19`, `layer_key` at `:122-139`). Selector bytes are laid
out `[group][block][input][address]` with `blocks = ceil(c_out/4)`; one byte gives four coefficients via
`coeff(j) = bit(2j) − bit(2j+1)` (`core.rs:41-46`). The stream is seekable (`fill_at`), so a verifier can
regenerate any block without holding the matrix; "projection soundness assumes ChaCha12 is a secure
pseudorandom generator for those bytes" (`lib.rs:16-18`).

In Whiteout the 32-byte `seed_Π` is drawn from the transcript after the root commitments are absorbed and
with zero proof-of-work bits (`WO:crates/akita-zk-verifier/src/completion/verifier.rs:259-268`).

### 2.4 The plan and its validation

`ProjectionPlan::select_for_modulus(modulus, nu_z, h_z_bound, z_abs_cap, honest_abort_bits)`
(`plan.rs:530-607`) is `O(1)` and either returns a fully checked plan or `InvalidSetup`.

Inputs and limits:

- `modulus ∈ {Q64 = 2^64 − 59, Q128 = 2^128 − 0x6a23801f}` only (`plan.rs:36-46, 537-541`).
- `nu_z ∈ 10..=26` (`:48-52`).
- `h_z_bound = H_z`, the admitted honest squared norm, `1 ≤ H_z < q` (`:547-551`).
- `z_abs_cap ≤ 2^31`, a deterministic per-coordinate bound (`:552-556`).
- `honest_abort_bits ∈ 1..=129`, rounded up to a tier in `{40, 64, 80, 128, 129}` (`:558-562`, `:427-437`).

Checks performed in `certify` (`plan.rs:609-765`; summary in the module doc `:9-22`):

1. **Honest cap** `C_z = ceil(H_z · M_num / 2^32)`.
2. **Integer lift** `Q_z = ceil((C_z + 1) · 2^64 / ρ_lb_num)`, requiring `Q_z < q` and `2^{ν}·Q_z < (q − Q_z)²`.
3. **Lemma A**: `2(τ_{i+1} − 1) < τ_i` with `τ_i = (2·floor(√C_z) + 1)·2^{L−i}`.
4. **Lemma B**: `fan_in_i · (τ_i − 1) ≤ (q − 1)/2` with `fan_in_i = c_{i-1}·d_i`; this fixes the largest admissible radix per layer.
5. **Comparison chain**: `9·C_z < q²` and `9·Q_z·peak ≤ q²`, `peak = max_k Π_{j<k} (121·c_j/500)`.
6. **Deterministic `i64` bound**: `det_ℓ = z_abs_cap · Π_{j<ℓ}(c_{j-1}·d_j) ≤ i64::MAX` at every layer.

Topology and radix choice:

- Q128: `(43,40)` for `ν < 14`, `(43,43,40)` otherwise, with fixed radices `[2^{ν−6}, 64]` or
  `[2^{ν−12}, 64, 64]` (`plan.rs:564-585, 686-695`).
- Q64: tries the primary topology, then fallbacks in order, and picks radices by a cost model over
  sampled coefficients plus retained prefix entries, first radix `≤ 2^15` (`plan.rs:598-605, 936-973`).

Serialization: only `(modulus, nu_z, h_z_bound, z_abs_cap, honest_abort_bits)` goes on the wire;
deserialization re-runs selection, so a decoded plan is always certified (`plan.rs:463-501`).

### 2.5 "Certs": what is certified

Each `CertifiedTopology` pins `(groups, widths, ρ grid exponent e, ρ_lb_num, comparison peak, honest tiers,
certificate_hash)` (`plan.rs:85-110`). `certificate::validate` (`plan/certificate.rs:4-61`) re-derives at run
time only the arithmetic that can be re-derived: the expected exponent per known topology, the exact peak,
and `ρ_lb_num/2^64 ≤ (1/1024)^L·(33/32)^e`. The probability statements themselves are *not* recomputed in the
crate; they are imported from `fastbool-params certify` and the Lean development.

**Soundness (lower tail).** In the crate's words: "136-bit integer-lift soundness" (`lib.rs:5-7`);
"`rho_exact = (1/1024)^3 · (33/32)^767 ≈ 16.56756354678`, `soundness <= 2^-136.039457` (zero PoW bits
required on `seed_Pi`)" for `4g × (43,43,40)` (`plan.rs:172-175`); "`rho_exact ≈ 2.19101720722`,
`soundness <= 2^-136.058088`" for `4g × (43,40)` (`plan.rs:192-195`). The external FastBool parameter notes
and Lean README (fetched and machine-summarized, not checked verbatim) state it as: `ρ` is the smallest
grid point at which the failure probability is at most `2^-136`; the source threshold is `Q_0 = (C+1)/ρ`;
"false acceptance probability at most `2^-136` when the centered squared source norm is at least `Q_0` and
every stage meets its fan-in bound". Put together **(inferred form)**:

```text
for every z ∈ Z_q^{2^ν} whose centered lift has ‖z‖² ≥ Q_z = (C_z + 1)/ρ:
    Pr_Π[ every group γ has centered ‖Π_γ z mod q‖² ≤ C_z ] ≤ 2^-136
```

so an accepted `y` certifies `‖z‖² < Q_z < q`. Lemmas A and B are the mod-`q` part: Lemma B says a layer
whose inputs are all below `τ_i` cannot wrap; Lemma A says a large coordinate cannot be cancelled into the
next, halved threshold **(inferred from the inequalities; the crate states only the inequalities)**.

**Completeness (upper tail).** Each tier satisfies
"`(mult_num / 2^32)^p >= g · 2^abort_bits · prod_i (c_i / 2)_p`" (`plan.rs:73-74`), a `p`-th-moment Markov
bound with a union over groups. So **(inferred)**: for `‖z‖² ≤ H_z`,
`Pr[some group has ‖Π_γ z‖² > C_z] ≤ 2^-abort_bits`. No Gaussian or heuristic assumption on `z` is used.

**Constants.** `M = mult_num/2^32`, `ρ = ρ_lb_num/2^64`, mean per-group gain `Π c_i / 2^L`. The last column is
the slack between the admitted honest norm and the extracted norm, `Q_z/H_z ≈ M/ρ` (computed from the pinned
integers; script at `/tmp/claude-0/s/069108245065/scratchpad/tools05/ratios.py`):

| Topology (`plan.rs` line) | Outputs | `ρ` | `M` at 2^-40 | `Q_z/H_z` at 2^-40 | `Q_z/H_z` at 2^-128 |
|---|---|---|---|---|---|
| `4g × (43,43,40)` (`:176`) | 160 | 16.57 | 106,276 | 6,415 (`2^12.65`) | 28,529 (`2^14.80`) |
| `4g × (43,40)` (`:196`) | 160 | 2.191 | 3,031 | 1,383 (`2^10.43`) | 4,296 (`2^12.07`) |
| `4g × (64,64)` (`:211`, Q64 fallback) | 256 | 85.30 | 5,209 | 61.1 (`2^5.93`) | 163.8 (`2^7.36`) |
| `4g × (56,56,56)` (`:252`, Q64 fallback) | 224 | 606.5 | 189,897 | 313 (`2^8.29`) | 1,210 (`2^10.24`) |
| `2g × (128,128)` (`:293`, Q64 fallback) | 256 | 351.3 | 13,442 | 38.3 (`2^5.26`) | 83.4 (`2^6.38`) |
| `1g × (384,384)` (`:335`, Q64, "high-energy Whiteout responses") | 384 | 4,954.5 | 75,015 | 15.1 (`2^3.92`) | 25.1 (`2^4.65`) |
| `1g × (512,512)` (`:377`, Q64) | 512 | 10,054.7 | 121,907 | 12.1 (`2^3.60`) | 19.0 (`2^4.25`) |

All are pinned at `CERTIFIED_SOUNDNESS_BITS = 136` (`plan.rs:60-62`); the two widest are documented as 137.35
and 145.10 bits (`plan.rs:333-334, 375-376`).

Consequences for field size:

- Q128: `H_z < 2^128 / 2^12.65 ≈ 2^115` with 160 outputs. Never binding in practice.
- Q64: `H_z ≲ 2^51` with the 160-output primary, up to `H_z ≤ 1,521,465,420,939,743,971 ≈ 2^60.4` at
  `ν = 21` through the fallbacks (`plan/tests.rs:166-172`), at the price of 256–512 outputs.

### 2.6 Forward kernel (prover)

`project_and_l2_sq_i32(plan, seed, z: &[i32]) -> (Vec<i64>, u128)`
(`QP:crates/akita-projection/src/forward.rs:35`). One pass computes `y = Πz`, the exact `B_z = Σ z_a²` as
`u128`, and `max|z_a|`, rejecting inputs over `z_abs_cap`. Layer 0 is `i32 → i64`, later layers are dense
`i64 → i64` ternary contractions, exact under the plan's deterministic bound. Inputs shorter than the domain
are zero-extended without copying. Portable, NEON, AVX2, AVX-512 backends; Rayon under `parallel`.

Operation count: layer 0 dominates at `g·c_0 = 172` signed adds per input coordinate. Totals (script
`/tmp/claude-0/s/069108245065/scratchpad/tools05/cost.py`): `≈ 179·N` at `ν = 22`, `≈ 173·N` at `ν = 26`,
compared with `256·N` for one dense 256-row layer. For small Q128 domains the fixed upper radices of 64 make
it relatively expensive (`≈ 2048·N` at `ν = 14`).

Memory bounds are documented at `QP:crates/akita-projection/src/forward.rs:9-17`. No timing is recorded in
the repo: the benchmark is an ignored manual test (`forward.rs:522-583`).

### 2.7 Transpose kernels and the succinct verifier evaluation

Because `eq_LE(r, idx) = Π_ℓ eq_LE(r_ℓ, a_ℓ)` and `Π_γ` is a matrix product, the MLE factorizes:

```text
(Πᵀλ)~(r) = Σ_γ λ_γᵀ · T~^{L-1}_γ(r_{L-1}) · … · T~^0_γ(r_0),     T~^ℓ_γ(r_ℓ) = Σ_a eq(r_ℓ, a) T^ℓ_γ(a)
```

"the verifier contracts `lambda` backwards through the `L` ternary cores and avoids allocating a
full-domain vector" (`QP:crates/akita-projection/src/transpose.rs:23-25`).

- **Verifier**: `eval_transpose_at_point(plan, seed, λ, r)` (`QP:…/transpose/point.rs:57`, core loop `:118-266`).
  It streams selector bytes from the seed, turns each byte into a lookup in a per-block table built from
  the current boundary weights (256 or 81 entries, one per four outputs), and dots with small `eq` tables.
  Work is the number of core coefficients, `g·(c_0 d_0 + c_0 c_1 d_1 + c_1 c_2 d_2)`, independent of how
  many coordinates of `z` are active:

  | Plan | Core coefficients | Selector bytes |
  |---|---|---|
  | Q128 `(43,43,40)`, `ν=18`, radices `[64,64,64]` | 924,672 | 233,984 |
  | Q128 `(43,43,40)`, `ν=22`, `[1024,64,64]` | 1,089,792 | 276,224 |
  | Q128 `(43,43,40)`, `ν=26`, `[16384,64,64]` | 3,731,712 | 952,064 |
  | Q64 `(43,43,40)`, `ν=21`, `[2048,32,32]` | 809,088 | 205,696 |
  | Q64 `1g × (512,512)`, `ν=21`, `[16384,128]` | 41,943,040 | 10,485,760 |
  | for scale: one September 256 × 16,384 matrix | 4,194,304 | — |

  Shared scratch stays below 33 MiB (`transpose.rs:44-57`). It checks that the field's characteristic equals
  the plan's modulus (`transpose.rs:90-106`), and supports Q128, Q64 and Q64-Ext2 with limb accumulators.
- **Prover**: `TransposeEvaluator` / `PreparedTranspose` produce `(Πᵀλ)[slab]` for the sumcheck without a
  full-domain allocation (`transpose.rs:133, 195, 304`): contract the top layer once, cache one middle slice,
  rebuild 44 layer-0 tables per fiber, then about 44 limb additions per output element **(count inferred from
  `g·ceil(c_0/4)`)**.

### 2.8 Codec

`ProjectionResponse { y: Vec<i64>, sum_sq_z: u128 }` (`crates/akita-projection/src/codec.rs:19-27`).
`verify` checks length, `sum_sq_z ≤ H_z`, every `|y_{γ,j}| ≤ m_cap = floor(√C_z)`, and every group's
`Σ_j y² ≤ C_z` (`codec.rs:36-71`). The packed form is offset binary: each coordinate in
`elem_bits = bitlen(2·m_cap + 1)` bits, then `sum_sq_z` in `bitlen(H_z)` bits, zero-padded to a byte; decoding
fails closed on length, padding, range or norm (`codec.rs:1-13, 99-137`). Size is
`num_outputs·elem_bits + sum_sq_z_bits` (`plan.rs:900-912`): for 160 outputs and `H_z = 2^67` that is
`160·43 + 68` bits = 869 bytes at the 2^-40 tier and 889 bytes at the 2^-128 tier **(computed from the
plan formulas, not from a recorded proof)**.

### 2.9 Consumers

- `main`: none. Only `Cargo.toml`, CI, `docs/crate-graph.md`, `book/src/how/architecture.md` and
  `scripts/check-crate-deps.sh` mention it.
- `dev`: crate absent.
- `QP`: no consumer either; the PR adds evaluators only.
- `WO` (Whiteout):
  - `crates/akita-params/src/zk/l2_plan.rs:81-93` — `ResponseBounds::projection` picks the plan from
    `(modulus, ceil_log2(n_z), H_z, β_∞, abort bits)`; `DEFAULT_PROJECTION_HONEST_ABORT_BITS = 40` (`:22`);
    `AkitaZkL2Plan` stores it next to the Euclidean SIS ranks.
  - `crates/akita-zk-common/src/sumcheck/fused.rs:10-55` — the fused statement.
  - `crates/akita-zk-prover/src/completion/prover.rs:511-512`, `…/sumcheck/fused/prover.rs:33` — sample and apply.
  - `crates/akita-zk-verifier/src/completion/verifier.rs:259-268, 311-316` and `…/sumcheck/fused.rs:75-81, 109`.

The Whiteout pattern, exactly as coded:

```text
order:   absorb root commitments → draw seed_Π → send packed (y_Π, B_z), decode + range-check
         → … → draw λ ∈ F^{160} → fused sumcheck

claim:   B_z + ⟨λ, y_Π⟩ + γ_lin·b_η
       = Σ_x [ Z~(x)·(Z~(x) + (Πᵀλ)~(x))
             + γ_lin·(A_z~(x)·Z~(x) + A_aux~(x)·Aux~(x))
             + ζ·eq(τ_aux, x)·Aux~(x)·(Aux~(x) + 1) ]

terminal: z̃·(z̃ + π̃) + γ_lin·(…) + ζ·(…)  with  π̃ = eval_transpose_at_point(plan, seed_Π, λ, r_z)
```

The exact norm and the projection share one degree-2 term; the only outputs are evaluation claims
`Z(r_z)`, `Aux(r_aux)` handed to the PCS.

### 2.10 Compared with dense JL and the September design

The repo contains no written comparison between `akita-projection` and dense Gaussian/±1 JL. Side by side
from the two code bases:

| | September (`JL`) | `akita-projection` |
|---|---|---|
| Map | chain of `I_r ⊗ J_i`, `J_i` 256 × ≤16,384 iid balanced ternary | one tensor-train map, 2–3 ternary cores, 4 groups |
| Clear image | 256 values per certificate | 160 values (224–512 on Q64 fallbacks) |
| Soundness unit | per block application; 5,548 events on nv30, needs ~151-bit tails | one event per projected vector, `2^-136` |
| Honest/extracted energy gap | `Π U_i/L_i`, 11.66 per layer; ≈ `2^16.4–2^16.7` on nv30 before block factors | `2^10.4–2^12.7` at 2^-40 abort, `2^12.1–2^14.8` at 2^-128 (160 outputs) |
| Completeness tail | 128-bit+ upper theorem, one attempt | tiered, 2^-40 default in Whiteout, up to 2^-129 |
| Linking image to source | reverse chain of degree-2 reduction sumchecks, then deferred claims | none: `Z·(Πᵀλ)` term inside the norm sumcheck |
| Verifier matrix work | scan every local `J` (≈2.3–3 ms each measured), ~20 envelopes | one contraction over ~0.8–3.7M coefficients |
| Planner surface | forest, depths, envelope manifest, per-use failure allocation | five integers per plan |
| Fields | fp32 (shards), fp64, fp128 | Q64 and Q128 only |
| Mod-`q` argument | threshold theorem with `3b ≤ q`, plus `Q < q` | Lemmas A/B per layer, plus `Q_z < q` |

### 2.11 Gaps to close before Akita can use it for fold responses

1. **Coordinate size.** The forward kernel takes `i32` and the plan rejects `z_abs_cap > 2^31`
   (`plan.rs:552-556`). The deterministic `i64` bound is tighter still: at `ν = 24` a cap of 350,000,000 is
   rejected (`plan/tests.rs:80-87`), i.e. roughly `|z| ≲ 2^28`; at `ν = 22` about `2^30` **(inferred from
   the fan-in product)**. An un-decomposed fold response with larger coefficients needs a wider kernel
   (or arithmetic mod `q`) and a matching change to check 6.
2. **Domain.** `ν ≤ 26`, power-of-two domain, zero-extended. Longer responses need blocks with one
   projection each.
3. **Small levels.** Verifier cost is flat at ~0.9M coefficient lookups for Q128 even when the vector has
   `2^14` entries, because the Q128 radices are fixed at 64 for the upper layers. Q64 already has a
   cost-driven radix search (`plan.rs:936-973`); Q128 would want the same for late folds.
4. **The second lift condition.** `2^{ν}·Q_z < (q − Q_z)²` comes from FastBool's Booleanity lift
   (`Σ s(s−1)`), where a linear term must also not wrap **(inferred from the external lift inequality
   `Q_0 + √(n·Q_0) < p`)**. A pure `Σ z² = B_z` statement needs only `Q_z < q`. It is harmless on Q128 and
   costs almost nothing on Q64, but it should be stated correctly in the new security argument.
5. **Abort tier.** Whiteout uses 2^-40 with a retry. For a provable completeness bound without retries use
   the 128/129-bit tier; it costs about 2.2 bits of `Q_z/H_z`.
6. **Roles.** The crate projects one vector. `Ê ‖ T̂` needs its own plan and seed (own cap `Q_ET`), or the
   digit ranges of `Ê`, `T̂` must be shown to give no-wrap some other way. The September spec's separate-caps
   rule (`JL:specs/iterated-jl-shortness.md:296-299`) still applies.
7. **Aggregate `Z`.** The projection must be applied to `ctr_q(Σ_c G_b Ẑ^(c))` per group, not to chunk
   planes (`JL:specs/iterated-jl-shortness.md:288-294`).
8. **Availability.** Evaluators are not on `main` or `dev`; PR #503 is open. Any implementation on `dev`
   has to bring the crate with it.
9. **Evidence.** The probability statements are trusted from an external certifier and Lean repo; the crate
   only re-checks the rational arithmetic. No timing for forward or transpose evaluation is recorded
   anywhere in the repository.
