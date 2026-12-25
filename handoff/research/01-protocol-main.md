# 01 — One fold level of the CURRENT Akita protocol on `main`

Scope: `/home/user/akita` at `08043b3aa` (= `main` = `origin/main`; the working copy is on a
local branch `quang/serene-planck-fyxx8a` that points at the same commit, tree clean).
Read-only research: no cargo run, nothing modified. All paths are relative to
`/home/user/akita` unless absolute. "(inferred)" marks statements not read literally in code/book.

Citation caveats: a handful of line numbers were recorded before a context compaction and
not re-opened afterwards; they were all read directly with line numbers and are believed
exact, but treat any single line number as ±3. Numbers re-verified in the final pass are
the ones in §0, §1.4–1.6, §3.1, §5, §7.

---

## 0. The headline: `main` already contains the `z` half of the proposed design

Before the per-question map, the fact that reframes the whole task:

**`main` already ships a "selective L2" A-role route** (PR #369,
`specs/selective-l2-fold-security-sizing.md`). It has exactly the shape the proposal
describes for `z`:

* Stage 1's final sumcheck is *fused* with an exact square-sum claim on the
  **un-hatted physical response** `S = Σ_x z(x)²`
  (`book/src/how/proving/sumcheck-stages.md:347-373`,
  `crates/akita-prover/src/protocol/prove/fold/sumcheck.rs:289-391`,
  `crates/akita-verifier/src/stages/physical_l2_norm.rs:210-311`).
* The resulting evaluation claim `z̃(r₁)` is a **virtual** claim; Stage 2 binds it to the
  committed digit planes `ẑ` of the *next-level witness* through a linear "Z virtualization"
  term `z(r) = Σ_j b^j ẑ_j(r)` batched with `η, η², …`
  (`book/src/how/proving/sumcheck-stages.md:416-443`,
  `crates/akita-types/src/proof/relation_range_image.rs:265-309`,
  `crates/akita-verifier/src/stages/stage2.rs:334-343`).
* The A matrix is then priced in a Euclidean SIS table:
  `InnerCommitSecurityRoute::L2 { table_key, response_l2_sq_cap, norm_proof_shape }`
  (`crates/akita-params/src/sis/physical_l2.rs:154-163`).

What it does **not** do (so what the new design would add/change):

| Gap on `main` | Evidence |
|---|---|
| Digit range proof on *every* witness coordinate stays mandatory; L2 is additive | `specs/selective-l2-fold-security-sizing.md:162` ("It does not remove the digit range proof from an L2 route"); `book/src/how/security.md:267-272` |
| Integer (no-wrap) soundness of the field square-sum is derived from the **public digit bounds**, i.e. from the range proof | `crates/akita-params/src/sis/physical_l2.rs:250-293` (`validate_integer_soundness`: Direct needs `len · max_response² < q`); verifier re-check `crates/akita-verifier/src/stages/physical_l2_norm.rs:141-206` |
| No L2 statement for `t̂` or `ê`; they are short only via the digit range check, priced in L∞ tables for B and D | `crates/akita-schedules/src/audit.rs:369-392` |
| No random projection in the protocol | `crates/akita-projection` is in the workspace (`Cargo.toml:16`) but has **no consumer** (`rg akita_projection` hits only that crate) |
| No four-square slack / field inequality proof | `specs/selective-l2-fold-security-sizing.md:167-168`, `:1414-1418` |
| L2 only from fold level ≥ 3 (and terminal), one claim, one chunk, basis ≥ 8, scalar group | `specs/selective-l2-fold-security-sizing.md:48-57`, `:941-952`; `crates/akita-types/src/proof/relation_range_image.rs:67-71` |
| Clear channel only (rejected on a masked/ZK channel) | `crates/akita-verifier/src/stages/physical_l2_norm.rs:223-227`; `crates/akita-types/src/l2_sites.rs:42,72` |

In the shipped catalog (`artifacts/schedule-catalog.tsv`, 126 rows) the per-level route
counts are: fp128 — 277 `L2` level-cells vs 327 `Linf`; fp64 — 62 vs 67; fp32 — 39 vs 73
(computed from the `sec=` field of the policy column; these counts include the terminal
cell). Exact breakdown over the whole catalog: 264 *nonterminal* `sec=L2` cells, every one of
them `witness=ET, rel=reduced-evaluation, chunks=1`, at levels L3 (58), L4 (80), L5 (69),
L6 (48), L7 (9) — never L0–L2 — plus 114 of 126 terminals. Example row, `fp64_dense`
`final=14:1`: `L0 dA=1024 Linf / L1 dA=512 Linf / L2 dA=128 Linf / L3 dA=64 L2 / T dA=64 L2`.
So the first three folds — the big ones, where the proposal wants "as little decomp as
possible" — are always L∞ today.

Also on `main`: `akita-projection` already implements the structured ternary projection
plan + codec for exactly the Q64 and Q128 primes
(`crates/akita-projection/src/lib.rs:1-25`), including a clear response
`ProjectionResponse { y: Vec<i64>, sum_sq_z: u128 }` documented as
"Clear integer projection response `(y_Pi, B_z)` sent before the fused sumcheck"
(`crates/akita-projection/src/codec.rs:1-27`) and a plan certifying a 136-bit
integer-lift soundness (`crates/akita-projection/src/plan.rs:1-28`, `:440-461`;
constants `MIN_NU_Z=10`, `MAX_NU_Z=26`, `CERTIFIED_SOUNDNESS_BITS=136` at `:49-62`).
It is not wired into prover, verifier, planner or transcript.

---

## 1. Objects and notation

### 1.1 Rings, matrices, roles

* `R = F[X]/(X^D+1)`; every role has its own ring dimension (`d_A`, `d_B`, `d_D`), all
  views read one shared public field stream from index 0
  (`book/src/how/commitment.md:54-73`).
* **A** (inner, `SisMatrixRole::Inner`): `t_b = A·s_b`, `A ∈ R^{n_A × L·k_in}`
  (`book/src/how/commitment.md:120-126`).
* **B** (outer, `SisMatrixRole::Outer`): `u = B·t̂` (`commitment.md:150-156`).
* **D** (opening, `SisMatrixRole::Open`): `v_D = D·ê`
  (`book/src/how/proving/akita-fold.md` eq. (7); row layout comment
  "consistency (1) | A (n_a) | B (n_b·nc) | D" at
  `crates/akita-params/src/layout/params.rs:321-327`).
* Optional compression chain **F/H** (two rank-one maps with digits in `{-1,0}`)
  turns `u` (and `v_D`) into a 256-byte payload `p_F` (`commitment.md:162-187`).

### 1.2 Per-level objects (one group, one chunk, common ring)

Book equations (`book/src/how/proving/akita-fold.md`, eqs. (1)–(15)):

| Symbol | Meaning | Hatted? | Basis / digit count |
|---|---|---|---|
| `s_{b,p,a}` | inner digits of source element `F_{p,b}`; `F = Σ_a G^in_a s` | this *is* the decomposition of the source | basis `2^{log_basis_inner}`, `δ_commit = num_digits_inner` (`crates/akita-params/src/sis/decomposition_digits.rs:296-325`) |
| `t_b = A s_b` | inner images, full field-size ring elements | `t̂`: `t = Σ_h G^out_h t̂_h` | basis `2^{log_basis_outer}`, `δ_outer` = field-width digit count at the outer basis (`crates/akita-params/src/layout/params/precommitted.rs:272-280`) |
| `u = B t̂` | commitment payload (raw or compressed to `p_F`) | public | — |
| `E_b = Σ_p Q_p F_{p,b}` | ring opening partial ("opening rows"; Hachi's `w`; the code comment calls the digits "`t̂` / `ŵ`", `decomposition_digits.rs:327-328`) | `ê`: `E = Σ G^open ê` | basis `2^{log_basis_open}`, `δ_open = ceil(field_bits / log_basis_open)` because `log_open_bound = field_bits` (`decomposition_digits.rs:329-335`; preset `crates/akita-config/src/proof_optimized.rs:162-171`) |
| `v_D = D ê` | opening payload, sent per fold | public | — |
| `c_b` | sparse ring fold challenges | public | `SparseChallengeConfig`, coefficients in `{±1,±2}` |
| `z_{p,a} = Σ_b c_b s_{b,p,a}` | fold response — short but **not** a digit | `ẑ`: `z = Σ_j G^fold_j ẑ_j` | basis `2^{log_basis_open}` (same as E!), `δ_fold = num_digits_fold` (`crates/akita-params/src/layout/params/commitment.rs:28-30`) |
| `r̂` | digits of the polynomial-modulus quotients (QuotientLift only) | hatted | opening basis, `r_decomp_levels` (`crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs:712-719`) |
| `ξ_F, ξ_H` | compression-chain digits | alphabet `{-1,0}` | binary |

Important coupling facts, all from code:

* **One opening basis for Z, E, and the quotient tail; T may use a smaller outer basis.**
  "Z and the quotient tail use the opening basis, E uses the opening basis, and T uses
  the outer basis. The inner basis controls how many Z planes exist; it is not the basis
  used to decompose their coefficients."
  (`crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs:678-684`).
* `open.log_basis >= outer.log_basis` is enforced, and all groups in a fold share one
  opening basis (`crates/akita-params/src/layout/params.rs:358-402`, esp. `:364-368`,
  `:389-393`); `witness_log_basis()` is the max (`params.rs:553-558`).
* Stage 1 uses **a single basis** `b = 2^{open.log_basis}` for the *whole* witness table
  (prover `crates/akita-prover/src/protocol/ring_switch.rs:123` and `:198`; verifier
  `crates/akita-verifier/src/stages/ring_switch.rs:234-236`,
  `crates/akita-verifier/src/stages/stage1.rs:246-247`).
* Digit storage is `i8` for everything in the recursive witness
  (`validate_i8_setup_log_basis`, `crates/akita-prover/src/protocol/ring_relation.rs:26-34`;
  `MAX_I8_LOG_BASIS = 8`, `MAX_I16_LOG_BASIS = 16` at
  `crates/akita-params/src/signed_digit.rs:7-10`; opening range capped by the i8 kernel,
  inner by i16: `crates/akita-schedules/src/runtime.rs:330-331`).
* Supported range-check bases are exactly `{4, 8, 16, 32, 64}`
  (`crates/akita-params/src/layout/digit_range.rs:145-154`).
* Planner search domains: opening basis `log ∈ [3, 6]`, pinned to `3` at the root;
  inner/source basis up to `16` for q64/q128 and `10` for q32
  (`crates/akita-config/src/proof_optimized.rs:15-43`, `:185-196`;
  `crates/akita-planner/src/policy.rs:59-66`).
* At a recursive level the source is already a balanced-digit witness, so
  `num_digits_inner(_, is_root=false)` uses bound = `log_basis`, i.e. one digit when the
  inner basis equals the source basis (`decomposition_digits.rs:296-309`).

### 1.3 Where the prover computes each object

| Object | Computed at |
|---|---|
| `E_b` (opening partials) and the opening payload | `backend.prepare_openings` in `prepare_fold` (`crates/akita-prover/src/protocol/prove/fold/mod.rs:209`), payload sent as `FoldSite::OpeningPayload` in `RingRelationProver::prepare` (`crates/akita-prover/src/protocol/ring_relation.rs:264-272`) |
| `ê` | `decompose_opening_rows` → `balanced_decompose_pow2_i8_into_with_params` (`crates/akita-cpu-backend/src/opaque/witness_build/prepared_openings.rs:26-55`); coefficient-packing variant `materialize_coefficient_packing_d_input` (`:85-103`) |
| `v_D = D ê` (+ quotient in QuotientLift) | `compute_relation_d_rows` (`crates/akita-cpu-backend/src/opaque/witness_build/d_rows.rs:26-60`) |
| `t̂` | re-derived from the commitment hint's inner rows: `decompose_commit_blocks_into(blocks, num_digits_outer, log_basis_outer)` (`crates/akita-cpu-backend/src/opaque/witness_build/finalize.rs:550-585`) |
| fold challenges `c_b` + nonce grind | `sample_multi_group_fold_decompose_witnesses` (`crates/akita-prover/src/protocol/fold_grind.rs:415+`), called from `ring_relation.rs:337-346` |
| `z` (centered `i32`) | backend `decompose_fold_batch` inside `cpu_fold_probe` (`crates/akita-cpu-backend/src/opaque/fold.rs:760-819`); stored in `DecomposeFoldWitness { centered_coeffs_flat: Vec<i32>, centered_min, centered_max, ring_dim }` (`crates/akita-cpu-backend/src/opaque/decompose_fold.rs:11-16`) inside `CpuAcceptedFold` (`fold.rs:32-39`) |
| `ẑ` | `emit_z_planes` (`crates/akita-cpu-backend/src/opaque/fold.rs:196-264`) calling `balanced_decompose_centered_i32_i8_into(row, planes, log_basis_open)` (`finalize.rs:745-770`) |
| witness assembly `[Z|E|T]…tail` | `build_witness_unit` (`finalize.rs:377-456`), tail `emit_witness_tail` / `emit_reduced_witness_tail` (`finalize.rs:709-725`) |
| quotients `r` | `a_relation_quotients`, `z_consistency_high_half` use un-decomposed `z` (`fold.rs:266+`, `:307+`) |

### 1.4 The next-level witness (what the proof binds)

```
chunk c:  [group 0: Z | E | T] [group 1: Z | E | T] … [alignment]
shared:   [R quotient rows]  (QuotientLift only)
          [compression F/H digit spans]  (compressed payload only)
          [hiding randomness]  (zero width on main)
suffix:   zeros up to the successor Boolean domain
```

(`specs/role-native-projected-digit-layout.md` "Decision";
`crates/akita-params/src/witness.rs:611-784`; table of what enters by mode at
`book/src/how/proving/ring-relation-checking.md:402-460`; randomness seam
`crates/akita-params/src/witness.rs:111-113`.)

Exact unit lengths (`crates/akita-params/src/witness.rs:1045-1075`):

```
z_len = positions_per_block · δ_commit · δ_fold · d_A
e_len = num_claims · live_blocks_in_chunk · δ_open · physical_coefficient_width(opening geometry)
t_len = num_claims · live_blocks_in_chunk · n_A · δ_outer · d_A
```

Z index: `((position·δ_commit + commit_digit)·δ_fold + fold_digit)·D + coeff`
(`crates/akita-params/src/witness.rs:363-405`).

The witness is prover state only; a nonterminal fold never sends it. What goes on the
wire is its binding (next commitment payload, or the successor's inner images on the last
edge) plus the sumcheck transcripts (`book/src/how/recursion.md:80-93`).

---

## 2. The fold relations the verifier checks per level

Semantic relations (`book/src/how/proving/akita-fold.md` eqs. (12a)–(15); summary table
`book/src/how/verifying/matrix_evaluation.md:12-30`):

```
(12a/12b) consistency:   Σ_b c_b · (Σ_k G^open_k ê_{b,k})  =  Σ_{p,a} Q_p G^in_a (Σ_j G^fold_j ẑ_{p,a,j})
          and the scalar opening   v = ⟨block/coeff weights, E⟩      (EvaluationTrace)
(13)      A relation:    Σ_b c_b · (Σ_h G^out_h t̂_{b,h})  =  A · (Σ_j G^fold_j ẑ_j)
(14)      B relation:    B · t̂ = u                 (u = this level's source commitment payload)
(15)      D relation:    D · ê = v_D               (v_D = this level's opening payload)
```

plus, when the payload is compressed, the F/H recomposition/compression rows
(`book/src/how/proving/akita-fold-realizations.md`), and, in `QuotientLift` mode, each ring
row is lifted with a quotient: `P_i(α) − (α^{d_i}+1)·r_i(α) = y_i(α)`
(`book/src/how/proving/ring-relation-checking.md:273-278`); in `ReducedEvaluation` mode
the public weights absorb the negacyclic wrap and no quotient is committed (`:280-291`).

How they become one field claim:

1. Ring switch: sample `α` (evaluates X), `τ₀` (range point), `τ₁` (row batching)
   **after** the next-witness binding is absorbed
   (`crates/akita-prover/src/protocol/ring_switch.rs:143-152`;
   `book/src/how/recursion.md:86-93`).
2. Every row `i` becomes `Σ_x w(x)·K_i(x) = y_i(α)` with `K_i` built from each stored
   digit's physical address **including its gadget recomposition factor**; rows are
   batched with `β_i = eq(τ₁, i)` into
   `Σ_x w(x)·K(x) = y_τ` (`ring-relation-checking.md:308-345`, eq. (12)).
3. Stage 2 proves that claim fused with the range-image binding and the opening claim (§3).

"Range checking remains necessary in both modes. The ring relation checks algebraic
consistency; the range check certifies small witness digits."
(`ring-relation-checking.md:356-357`.)

Security argument's use of shortness (`book/src/how/security.md:205-221`, code
`crates/akita-params/src/sis/norm_bound.rs`):

* A-role L∞: collision `2·c̄·Δz` with `c̄ = 2‖c‖₁`, `Δz = (b^{δ_fold} − 1)·num_chunks`
  (the diameter of the digit-representable interval, not the honest cap)
  → `rounded_up_role_a_inf_norm` (`norm_bound.rs:206-235`); i.e. `C_inf = 8·κ₁·Z_inf`-type.
* A-role L2: `C_2² = 64·γ²·S` with `γ` either `‖c‖₁` or a verifier-enforced operator-norm
  threshold (`norm_bound.rs:88-108`, `role_a_collision_l2_sq_for_response_bound`).
* B-role: collision L∞ `= 2^{log_basis_open} − 1` (difference of two balanced digits; the
  *opening* basis because "the shared witness scanner certifies the opening alphabet for
  t_hat too") (`crates/akita-schedules/src/audit.rs:369-381`,
  `norm_bound.rs:25-44`).
* D-role: collision L∞ `= 2^{shared_d_digit_log_basis} − 1`
  (`audit.rs:382-392`, `crates/akita-params/src/layout/params.rs:81-86`).

So, per the code, the objects whose shortness the *binding argument* consumes are
exactly: **`z` (un-hatted, via the digit-representable interval of `ẑ` or the L2 cap) for
A; `t̂` for B; `ê` for D.** This matches the user's statement "t̂, ê, and z (no hat)".
The remaining range-checked coordinates (`r̂`, `ξ`, alignment, padding) are short for
other reasons: integer/no-wrap correctness of the quotient lift (inferred), the
compression maps' own SIS instances, and alignment-filler rules
(`book/src/how/security.md:292-313`).

---

## 3. How shortness is enforced today

### 3.1 What is range-checked, and by what

**Every coordinate of the outgoing witness `w^{(i+1)}`** — `ẑ`, `ê`, `t̂`, quotient digits
`r̂`, compression digits, alignment filler, zero padding — is proven to lie in the balanced
alphabet `A_b = [−b/2, b/2−1]` for the single basis `b = 2^{open.log_basis}`, by Stage 1 +
the Stage 2 range-image binding. There is no per-segment basis.

Mechanism (`book/src/how/proving/sumcheck-stages.md:105-164`):

```
S(x) = w(x)(w(x)+1)          (virtual "range image"; not committed)
R_b(T) = Π_{k=0}^{b/2−1} (T − k(k+1))
0 = Σ_{x∈{0,1}^n} eq(τ₀, x) · R_b(S(x))
```

`R_b` has degree `b/2`; for `b ≥ 16` it is split into quartic leaves `L_ℓ` combined by
product substages (`sumcheck-stages.md:168-194`,
`crates/akita-params/src/layout/digit_range.rs:170-209`):

| b | product substages (arity → child claims) | final leaf degree | leaf factors |
|---:|---|---:|---:|
| 4 | none | 2 | 1 |
| 8 | none | 4 | 1 |
| 16 | arity 2 → 2 | 4 | 2 |
| 32 | arity 4 → 4 | 4 | 4 |
| 64 | arity 2 → 2, then arity 4 → 8 | 4 | 8 |

Each substage is an **eq-factored sumcheck over all `n` witness-address variables**
(`n = log2` of the padded witness length), so a basis-64 fold runs *three* full-length
sumchecks in Stage 1 alone. This is the cost the proposal targets.

Separately, compression digits get a `{-1,0}` constraint in Stage 2
(`ρ · B_comp · w(w+1)` term; `sumcheck-stages.md:407-414`;
`GrindingSite::CompressionBinary`, `crates/akita-prover/src/protocol/prove/fold/mod.rs:382-398`).

### 3.2 Stages per fold

Transcript order per fold: fold response nonce → fold challenges → successor witness
binding → ring switch (`α, τ₀, τ₁`) → Stage 1 → Stage 2 rounds → Stage 3 → Stage 2
output check (`crates/akita-verifier/src/fold/mod.rs:89-91`, body `:93-255`). Prover
mirror: `prove_fold` (`crates/akita-prover/src/protocol/prove/fold/mod.rs:628-879`).

| Stage | Job | Sumcheck shape | Emits |
|---|---|---|---|
| (EOR, optional) | extension-opening reduction, only for `EvaluationTrace` with a proper extension field | degree 2 (`crates/akita-types/src/proof/levels.rs:82-92`) | transformed point/claim |
| **Stage 1** product substages (0–2) | product tree over range leaves | eq-factored, `n` rounds, degree = arity (2 or 4) (`digit_range.rs:219-236`) | child claims (2/4/8 field elements), then `Stage1InterstageBatch` challenge (`fold/sumcheck.rs:223-286`) |
| **Stage 1** leaf, L∞ route | `v = Σ_x eq(ξ,x)·B(S(x))` | eq-factored, `n` rounds, degree 2 (b=4) or 4 (`fold/sumcheck.rs:392-439`) | `range_image_evaluation = S̃(r₁)` (`levels.rs:27-36`) |
| **Stage 1** leaf, L2 route | fused `eq(ξ,x)·B(S(x)) + merge·norm(x)` with `norm = z(x)²` (Direct) or blockwise limb Gram (LimbGram) | *standard* sumcheck, `n` rounds, degree `leaf_degree + 1` = 5 (`digit_range.rs:271-297`; `fold/sumcheck.rs:289-391`; kernel `crates/akita-cpu-backend/src/opaque/sumcheck/physical_l2_norm.rs:173-232`) | `response_l2_sq: u128`, `subclaims`, `virtual_evaluations` (1 for Direct, `limb_count` for LimbGram), plus `range_image_evaluation` (`levels.rs:40-50`) |
| **Stage 2** | one fused sumcheck: `γ·eq(r₁,x)·w(w+1)` (range-image binding) + `w·K_rel` + `w·C_comp` + `ρ·B_comp·w(w+1)` + `w·K_open` (+ `w·K_L2virt` on the L2 route) | standard, `n` rounds, **degree 3** (`fold/sumcheck.rs:600`; verifier `crates/akita-verifier/src/stages/stage2.rs:268-359`) | `next_w_eval = w̃(r₂)` (`levels.rs:67-74`) |
| **Stage 3** (optional) | setup-product sumcheck for offloaded setup contributions | degree 2 (`levels.rs:96-103`; `book/src/how/proving/sumcheck-stages.md:951-1020`) | setup-prefix evaluation claim → a second (precommitted) group at the next fold |

Stage 2 input claim (prover `fold/sumcheck.rs:573-579`; verifier `stage2.rs:390-399`):

```
claim₂ = γ · range_image_evaluation + relation_claim + trace_opening_claim + physical_l2_claim
```

Stage 2 output check (verifier `stage2.rs:268-359`):

```
final = w̃(r₂)·(K_rel(r₂) + K_pack(r₂)) + compression_oracle
      + trace_oracle
      + w̃(r₂) · eval_boolean_pair_tensor_families(r₂, r₁, families)       [L2 only, :334-343]
      + γ · eq(r₁, r₂) · w̃(r₂)(w̃(r₂)+1)                                 [:350-354]
```

`τ₀` is supplied column-then-ring and reordered to physical address-bit order by
`DigitRangeEqualityPoint::from_column_then_ring_challenges`
(`crates/akita-types/src/proof/stage1.rs:14-52`).

### 3.3 Claims/openings produced per fold

* One witness evaluation `w̃^{(i+1)}(r₂) = v_w` → the next fold's single opening claim.
* Optionally one setup-prefix evaluation (Stage 3) → an additional group at the next fold.
* Everything else (`range_image_evaluation`, child claims, `z̃(r₁)`) is *virtual* and is
  discharged inside the same fold by Stage 2. No extra PCS opening.

### 3.4 Fold-response admission (completeness side)

The prover grinds a 12-bit nonce (`FOLD_RESPONSE_ATTEMPTS = 4096`,
`crates/akita-params/src/transcript_grinding.rs:21`) until the realized `z` fits
`balanced_digit_representable_bounds(log_basis_open, δ_fold)` — and, on an L2 route, the
squared-norm cap (`crates/akita-prover/src/protocol/fold_grind.rs:453-470`;
`crates/akita-cpu-backend/src/opaque/fold.rs:409-451`;
`ValidatedFoldAcceptancePlan`, `crates/akita-prover/src/backend/plans/mod.rs:37-71`).
The honest cap is `min(β_inf, t*)` with `t*² = 2·B·‖c‖₂²_max·s_inf²·ceil(ln(2N/(1−p)))`,
`p = 1/8` (`specs/fold-linf-rejection.md:49-82`). This is the "current heuristics" for
completeness: a sub-Gaussian tail for unfiltered challenges and a *measured covariance*
for operator-norm-filtered families (`fold-linf-rejection.md:138-144`); acceptance
1/8 universal, 1/40 modeled (`book/src/how/proving/akita-fold.md:578-587`). The verifier
does not trust the nonce: "relies on the digit-range or terminal-response checks"
(`fold-linf-rejection.md:150-152`).

---

## 4. The recursion

### 4.1 Handoff

`f^{(i+1)} = w^{(i+1)}`, `r^{(i+1)} = r₂`, `v^{(i+1)} = v_w`
(`book/src/how/recursion.md:107-121`, eq. (5)). In code: `prove_fold` ends with
`advance_witness_level` and a next state carrying `opening: w_eval` and the Stage 2
challenges (`crates/akita-prover/src/protocol/prove/fold/mod.rs:864-878`); verifier
`FoldVerifyOutput` / `NextWitness` (`crates/akita-verifier/src/fold/mod.rs:63-85`).

The next witness is committed with the *successor's* parameters before `α`:
`commit_next_witness` (`fold/mod.rs:514-613`) sends `FoldSite::NextWitnessPayload`
(recursive successor) or the successor's inner images + a digest of the last block
(`NextWitnessInnerState`, `NextWitnessInnerStateDigest`) when the successor is terminal
(`crates/akita-types/src/fold_sites.rs:22-50`).

At level `i+1` the digits of `w^{(i+1)}` are the source `s`; because they are already
balanced digits, `δ_commit` collapses (§1.2) and the source's L∞ bound is `b/2`.

### 4.2 Opening cost structure (why it is expensive today)

For each fold the next witness has (§1.4):

```
|Z| = L · δ_commit · δ_fold · d_A                  (short response, δ_fold ≈ 2–3 inferred from caps)
|E| = claims · blocks · δ_open  · width_D           (δ_open  = ceil(field_bits / log_basis_open))
|T| = claims · blocks · n_A · δ_outer · d_A         (δ_outer = ceil(field_bits / log_basis_outer))
```

`E_b` and `t_b` are uniformly random field-size ring elements, so their digit counts are
full-field: with the opening basis capped at `2^6` (range-check topology + `i8` kernel),
`δ_open ≥ ceil(128/6) = 22` for fp128, `≥ 11` for fp64, and at the root (basis `2^3`)
`43` / `22`. These digits are then (a) committed at the next level, (b) range-checked
coordinate-by-coordinate in up to three length-`n` sumchecks, (c) folded again. This is
the quantity an L2-only design reduces: without a per-coordinate alphabet proof, the
decomposition basis of `ê`/`t̂` is no longer tied to `{4,…,64}`.
The catalog shows the effect of digit expansion directly: e.g. `fp128_dense final=14:1`
has `L0: in=16384, out=493504` (witness grows 30× at the root; `in`/`out` read as field-coefficient counts — inferred) and `fp64_dense`:
`in=16384, out=355712` (`artifacts/schedule-catalog.tsv`, rows 2 and the first
`fp64_dense` row).

The same single opening basis also sets `δ_fold` for `z` and the B/D SIS norms, so today
basis choice is one coupled knob per fold ("the notion of log basis needs to change" in
the brief corresponds to splitting this knob per segment).

### 4.3 Terminal level

No B/D, no Stage 1/2/3; optional EOR only
(`book/src/how/verifying/terminal.md:98-100`, `:145-147`). The prover sends in clear
(`crates/akita-types/src/proof/tail_segments.rs:22-32`):

* `z_payloads` — the **un-decomposed** centered response, Golomb–Rice coded, signed-16-bit
  wire limit;
* `e_fields` — recomposed ring partials `E_b` for all but the last live block;
* `t_fields` — recomposed inner images `t_b` for all but the last live block;
* two 32-byte digests binding the omitted last block (recovered by inverting `c_{m−1}`).

"terminal `e` and `t` are never gadget decomposed"
(`crates/akita-prover/src/protocol/fold_grind.rs:61-63`).

Checks (`crates/akita-verifier/src/terminal/direct.rs:257+`, trace `:441+`;
`crates/akita-verifier/src/fold/terminal.rs:17+`):

```
Σ_b c_b E_b = Σ_{p,a} Q_p G^in_a z_{p,a}        A z = Σ_b c_b t_b
v = Σ_b B_b · Σ_ℓ I_ℓ E_{b,ℓ}                    (or the trace-open form after EOR)
‖z‖_∞ ≤ B_z   (L∞ route)   or   Σ z² ≤ B²_{2,z} as an exact integer  (L2 route)
```

(`book/src/how/verifying/terminal.md:62-96`, `:149-176`; the integer L2 check is
`checked_centered_l2_sq(&z_values) ≤ cap` at `direct.rs:305-309`.)

Note for the redesign: the terminal already is the "exact integer L2 on un-hatted z"
endpoint; nothing there needs a projection.

---

## 5. Where un-decomposed `z` lives, the `z ↔ ẑ` relation, and virtual-claim machinery

### 5.1 Un-decomposed `z`

* Type: `DecomposeFoldWitness { centered_coeffs_flat: Vec<i32>, centered_min, centered_max, ring_dim }`
  (`crates/akita-cpu-backend/src/opaque/decompose_fold.rs:6-16`), "a CPU kernel value, not
  a protocol-facing witness".
* Owner: `CpuAcceptedFold { global: DecomposeFoldWitness, chunks: Option<Vec<Vec<i32>>>, … }`
  (`crates/akita-cpu-backend/src/opaque/fold.rs:32-39`); terminal analogue
  `CpuAcceptedTerminalFold` (`fold.rs:42-50`).
* Protocol code only sees an opaque accepted-fold handle; `specs/opaque-chunk-aware-fold-response.md`
  (status *proposed*) wants the backend to be "the sole owner of `z` and `z_i` for their
  complete lifecycle: computation, admission, A-side relation arithmetic, recursive Z
  emission, and terminal Z encoding". An exact-L2 proof on `z` needs a new backend
  operation in that same family (today: `Stage1Step::FusedRangeNorm`).
* Uses of raw `z`: admission (`fold.rs:409-451`), A-relation quotients and consistency
  high half (`fold.rs:266+`, `:307+`), Z-plane emission (`fold.rs:196-264`), and the L2
  norm term materialization `prepare_norm_term`
  (`crates/akita-cpu-backend/src/opaque/sumcheck/physical_l2_norm.rs:312-380`,
  via `PhysicalResponsePlan::materialize_virtual_integers`,
  `crates/akita-types/src/proof/relation_range_image.rs:168-261`).

### 5.2 `z ↔ ẑ`

`z = Σ_{j=0}^{δ_fold−1} b^j · ẑ_j`, `b = 2^{log_basis_open}`, balanced digits in
`[−b/2, b/2−1]`, computed by carry propagation in
`balanced_decompose_centered_i32_i8_into` (`finalize.rs:745-770`). In the witness, digit
`j` of coefficient `c` of Z row `(position, commit_digit)` sits at
`((position·δ_commit + commit_digit)·δ_fold + j)·D + c` (`witness.rs:363-405`), i.e. the
fold-digit axis is a *stride-`D`* axis inside each Z row.

### 5.3 Virtual-polynomial machinery that already exists

1. **General linear-functional claims on `w`.** Stage 2's core is
   `Σ_x w(x)·K(x) = claim` for a public weight `K` whose MLE the verifier evaluates at
   `r₂` (relation weights, packing weights, trace/opening weights:
   `crates/akita-verifier/src/stages/stage2.rs:278-333`; prover side
   `RelationWeightRequest`, `Stage2OpeningDescription`, `ValidatedRelationSessionPlan`
   at `crates/akita-prover/src/backend/plans/relation.rs:7-125`). Any claim on a
   polynomial that is a *linear function of the committed witness* can be added as one
   more `w·K_new` summand without raising the degree (stays 3).
2. **Z virtualization (exactly "claim on z via ẑ").**
   `PhysicalResponsePlan` (`crates/akita-types/src/proof/relation_range_image.rs:43-131`)
   describes the physical-response domain (every live Z coefficient once, zero on
   padding) and maps it to witness Z segments. `virtualization_families`
   (`:265-309`) builds `EqPairTensorFamily`s with axes
   `unit(D) × dense(limb weights η·b^j) × unit(row_count, stride δ_fold·D)`, so that
   `z̃(r₁) = Σ_x w(x)·K_L2virt(x; r₁)`. Batching coefficients are `η^{i+1}`
   (`batch_l2_virtual_evaluations`, `:28-38`; the shift from 1 is load-bearing,
   `sumcheck-stages.md:421-438`). Verifier evaluation:
   `eval_boolean_pair_tensor_families(challenges, stage1_point, families)`
   (`stage2.rs:334-343`); prover request type `PhysicalL2WeightRequest`
   (`plans/relation.rs:20-24`); CPU weights in
   `crates/akita-cpu-backend/src/opaque/relation_weights/stage2.rs`.
3. **Virtual quadratic image.** `range_image_evaluation = S̃(r₁)` with `S = w(w+1)` is
   bound to `w` by the degree-3 term `γ·eq(r₁,x)·w(x)(w(x)+1)` in Stage 2. The same
   pattern (a Stage 1 claim on a virtual pointwise-quadratic table, closed in Stage 2)
   is the template for `Σ_x sel_T(x)·w(x)²`-style L2 claims on `t̂` / `ê` (inferred:
   a segment selector's MLE is already evaluated cheaply by the verifier in LimbGram via
   `EqPolynomial::prefix_sum`, `crates/akita-verifier/src/stages/physical_l2_norm.rs:68-106`).
4. **Transcript sites for the L2 exchange** already exist: `l2_prefix` (u128 integer +
   subclaims) and `l2_virtual_evaluations` (`crates/akita-types/src/l2_sites.rs:28`, `:61`),
   grinding sites `L2SubclaimBatch`, `L2NormMerge`, `L2VirtualBatch`
   (`crates/akita-params/src/transcript_grinding.rs:153-161`), sumcheck protocol tag
   `SumcheckProtocol::PhysicalL2 = 2` (`:73-93`).

### 5.4 Why the existing L2 path still needs the range proof (the crux)

The field identity `Σ_x z(x)² = S (mod q)` only implies the integer statement if no wrap
is possible. Today that is guaranteed *publicly* from digit bounds:
`max_response = digit-representable reach`, and Direct mode requires
`physical_len · max_response² < q` (`physical_l2.rs:282-293`); when that fails (small
fields), `LimbGram` splits into blocks of ≤ `2^12` coordinates (`physical_l2.rs:11`) and
proves bounded limb inner products whose centered lifts are unique
(`sumcheck-stages.md:364-369`; verifier `centered_lift`, `physical_l2_norm.rs:112-139`).
Remove the digit range proof and this no-wrap premise disappears — that is precisely the
role a random projection with a certified integer lift (`akita-projection`:
`Q_z < q` and `2^{ν_z}·Q_z < (q − Q_z)²`, `plan.rs:11-13`) would take over.

---

## 6. What would change if digit-range checks were removed/replaced

Legend: **W** = wire/proof type, **T** = transcript site, **P** = prover, **V** = verifier,
**C** = claim/plan struct, **S** = schedule/planner/security.

### 6.0 Shared (any of z / t̂ / ê)

* **W** `AkitaStage1Proof { stages, range_image_evaluation, norm_proof }`,
  `AkitaStage1StageProof`, `PhysicalL2NormProof`, `AkitaStage2Proof`, `FoldLevelProof`
  (`crates/akita-types/src/proof/levels.rs:15-118`); real wire is the headerless
  spongefish stream (`levels.rs:1-8`), shapes derived from the schedule:
  `Stage1StageShape`, `PhysicalL2NormProofWireShape`, `DigitRangePlan::proof_shapes_for_route`,
  `DigitRangeRouteShape` (`crates/akita-params/src/layout/digit_range.rs:84-100`, `:252-297`,
  `:382-400`); proof-size model `crates/akita-params/src/proof_size.rs`,
  `crates/akita-params/src/layout/proof_size.rs`.
* **T** `stage1_child_claims`, `stage1_range_image`
  (`crates/akita-types/src/stage1_sites.rs:26`, `:43`); `stage2_w_eval`
  (`crates/akita-types/src/stage2_sites.rs:22`); `l2_prefix`, `l2_virtual_evaluations`
  (`crates/akita-types/src/l2_sites.rs:28`, `:61`); `GrindingSite::{Tau0Point,
  Stage1InterstageBatch, L2SubclaimBatch, L2NormMerge, L2VirtualBatch, Stage2Batch}`
  and `SumcheckProtocol::{Stage1, PhysicalL2, Stage2}`
  (`crates/akita-params/src/transcript_grinding.rs:73-172`); grinding plan pricing of
  sumcheck degrees: `crates/akita-params/src/transcript_grinding/plan.rs`,
  `crates/akita-config/src/transcript_grinding_plan.rs`. A new clear projection message
  needs a new `FoldSite`/site family (`crates/akita-types/src/fold_sites.rs:22-50`).
* **P (protocol)** `prove_fold` shape check + stage orchestration
  (`crates/akita-prover/src/protocol/prove/fold/mod.rs:739-860`), `prove_stage1`
  (`fold/sumcheck.rs:157-496`), `prove_stage2` (`:499-625`), `prepare_physical_l2_batch`
  (`fold/mod.rs:360-380`), `ring_switch_finalize` (builds `DigitRangePlan` and
  `RelationRangeImagePlan`, `ring_switch.rs:120-126`, `:198`).
* **P (backend trait surface)** `OpaqueStage1Kernel` (`begin_stage1`,
  `stage1_round_polynomial`, `bind_stage1_challenge`, `stage1_public_transition`,
  `bind_stage1_batch_challenge`, `finish_stage1`) and `OpaqueStage2Kernel`
  (`crates/akita-prover/src/backend/traits.rs:126-212`); enums `Stage1Step {Product,
  RangeLeaf, FusedRangeNorm}`, `Stage1Transition {ProductBatch, L2SubclaimBatch,
  RangeNormMerge}`, `Stage1RoundPolynomial`, `Stage1PublicTransition`, `Stage1FinalClaims`
  (`crates/akita-prover/src/backend/metadata.rs:180-225`); `ValidatedStage1Plan`
  (`crates/akita-prover/src/backend/plans/mod.rs:193-236`).
* **P (CPU kernels)** `crates/akita-cpu-backend/src/opaque/sumcheck/digit_range/*`
  (`session.rs`, `direct_range_leaf.rs`, `class_indexed_product.rs`,
  `class_indexed_range_leaf.rs`, `range_class_tables.rs`, `compact_digit_source.rs`),
  `…/sumcheck/physical_l2_norm.rs`, `…/sumcheck/relation_range_image/*`,
  `…/relation_weights/stage2.rs`, `…/recursive/witness/stage_sessions.rs`.
* **V** `Stage1Verifier`, `verify_product_prefix`, `verify_stage1`
  (`crates/akita-verifier/src/stages/stage1.rs:22-320`), `verify_physical_l2_norm` and
  `PhysicalL2NormVerifier` (`stages/physical_l2_norm.rs`), `AkitaStage2Verifier`,
  `expected_output_claim`, `replay_stage2`, `validate_stage2_replay`
  (`stages/stage2.rs:148-484`), `verify_fold` (`fold/mod.rs:93-255`), ring switch
  (`stages/ring_switch.rs:85-236`).
* **C** `RelationRangeImagePlan` (requires a `DigitRangePlan`,
  `crates/akita-types/src/proof/relation_range_image.rs:414-588`, `digit_range_plan()` `:610`),
  `PhysicalResponsePlan` (`:43-131`), `DigitRangeEqualityPoint`
  (`crates/akita-types/src/proof/stage1.rs:14-74`), `DigitRangePlan` and
  `FlatBooleanDomain` (`crates/akita-params/src/layout/digit_range.rs:16-80`, `:135-209`).
* **S** `InnerCommitSecurityRoute`, `PhysicalL2NormProofShape`, `LimbGramLayout`
  (`crates/akita-params/src/sis/physical_l2.rs`), `ajtai_key.rs` (`security_route()`,
  `coeff_linf_bound()`), `l2_table.rs`; audit `crates/akita-schedules/src/audit.rs:160-392`;
  candidate sizing `crates/akita-schedules/src/candidate.rs`,
  `crates/akita-planner/src/schedule_params/{candidate.rs, candidate/recursive.rs,
  suffix_dp.rs, suffix_dp/candidates.rs, suffix_dp/terminal.rs}`,
  `crates/akita-planner/src/{planner.rs, policy.rs, response_model.rs}`; schedule
  artifact encoding `crates/akita-schedules/src/artifact.rs`; descriptor bytes
  `crates/akita-params/src/layout/params/descriptor.rs`.

### 6.a For `z`

* Lift the eligibility gates: `PhysicalResponsePlan::new` rejects precommitted groups and
  multi-group folds (`relation_range_image.rs:67-71`); the planner gate is
  `fold_level >= 3, num_claims == 1, num_chunks == 1, fold_basis >= 8`
  (`specs/selective-l2-fold-security-sizing.md:941-952`; implemented by
  `selective_l2_inner_matrix`, `crates/akita-schedules/src/candidate.rs:34`, body not
  re-opened; consumed by `crates/akita-planner/src/schedule_params/candidate/recursive.rs`
  and `suffix_dp/*`); the prover asserts
  "L2 fold grinding requires one scalar group" (`fold_grind.rs:459-470`).
* Replace the no-wrap premise: `validate_integer_soundness`
  (`physical_l2.rs:250+`) and the verifier's `validate_integer_claim`
  (`physical_l2_norm.rs:141-206`) currently derive it from digit bounds.
* Admission: `ValidatedFoldAcceptancePlan` L∞ bounds come from
  `balanced_digit_representable_bounds` (`fold_grind.rs:453-458`); with L2-only they
  would be replaced by the L2 cap plus whatever box cap the projection plan needs
  (`ProjectionPlan::z_abs_cap`, `crates/akita-projection/src/plan.rs:840`).
* A-role pricing: `rounded_up_role_a_inf_norm` (L∞, `norm_bound.rs:206-235`) vs
  `role_a_collision_l2_sq_for_response_bound` (`norm_bound.rs:88-108`); operator-norm
  rejection exists only for D64/D128 (`book/src/how/security.md:274-280`;
  `crates/akita-challenges/src/sampler/op_norm.rs`), Euclidean table covers D32–D512.
* Decomposition of `z` itself: `emit_z_planes` + `δ_fold` + `z_len` — if `z` were
  committed with fewer/larger digits (or un-decomposed), `num_digits_fold`,
  `z_coefficient_index`, the `i8` packed witness (`PackedSignedDigits`,
  `finalize.rs:684-691`) and the A-matrix width change.

### 6.b For `t̂`

* B-role bound is tied to the Stage 1 alphabet: `audit.rs:369-381`,
  `precommitted.rs:281-335`, `rounded_up_collision_inf_norm` (`norm_bound.rs:28-44`);
  planner `crates/akita-planner/src/planner.rs:180`,
  `schedule_params/candidate.rs:100`. An L2 route needs a B-role Euclidean table key
  (today `InnerCommitSecurityRoute` exists for A only; "frozen groups cannot use an L2 A
  security route", `audit.rs:170`).
* Layout/digits: `t_len`, `t_coefficient_index` (`witness.rs:305-360`),
  `decompose_commit_blocks_into` (`finalize.rs:577-581`), `num_digits_outer`,
  `log_basis_outer` (`precommitted.rs:595`, `:613`), constraint
  `open.log_basis >= outer.log_basis` (`params.rs:364-368`).
* Commitment-time coupling: `t̂` is also what the *commit* phase feeds to B, so its basis
  is frozen in the commitment profile for precommitted groups
  (`precommitted.rs:272-298`); a root-level change touches `akita-pcs` commit and the
  golden digests pinned by HEAD commit #374.
* New Stage 2 summand (or Stage 1 fused term) `Σ_x sel_T(x)·w(x)²` and its verifier
  oracle; selector geometry must come from `WitnessLayout` (`witness.rs:83-109`).

### 6.c For `ê`

* D-role bound: `audit.rs:382-392`, `shared_d_digit_log_basis` (`params.rs:81-86`,
  `:194-195`).
* Layout/digits: `e_len`, `e_coefficient_index` (`witness.rs:257-302`),
  `decompose_opening_rows` (`prepared_openings.rs:26-55`), coefficient-packing D input
  (`coefficient_packing::materialize_coefficient_packing_d_input`), `num_digits_open`,
  `log_basis_open`, `opening_d_segment_width` (`precommitted.rs:71-100`),
  `GroupOpeningPlan` (`precommitted.rs:104-115`); verifier structured-E evaluation
  (`specs/structured-e-term.md`, `crates/akita-verifier/src/relation/*`).
* Same new L2 summand with a selector over E ranges; multi-chunk folds have per-chunk E
  ranges of unequal length (`specs/structured-e-term.md` "Dyadic Chunk Geometry"), so the
  selector is a union of dyadic-unaligned intervals.

### 6.d Things that are range-checked today and are *not* z / t̂ / ê

If Stage 1 is deleted outright these lose their only bound and need an explicit decision:

* quotient digits `r̂` (QuotientLift folds — levels 0/1 and every multi-chunk fold are
  required to use QuotientLift + coefficient packing,
  `ring-relation-checking.md:492-499`);
* compression digits (they keep their own `{-1,0}` Stage 2 constraint, but that term is
  `ρ·B_comp·w(w+1)` and shares machinery with the range image);
* alignment filler coordinates (`security.md:292-313`) and the zero suffix;
* hiding randomness spans on the ZK extension (`witness.rs:111-142`,
  `finalize.rs:897-929`).

---

## 7. Field / ring configurations

| Preset family | Base field | Extension (claims/challenges) | SIS modulus profile | A dims | B/D dims | suffix dims |
|---|---|---|---|---|---|---|
| fp128 | `Prime128Offset6A23801F` = `2^128 − 1780711455` | none (degree 1) | `Q128Offset6A23801F` | Dense 64–1024, OneHot 64–512 | 64, 128 | — |
| fp64 | `Prime64Offset59` | `Ext2` | `Q64Offset59` | 64–2048 | 64–256 | 64, 128 |
| fp32 | `Prime32Offset99` | `FpExt4` | `Q32Offset99` | 64–2048 | 64–256 | 64, 128 |

Sources: `crates/akita-config/src/proof_optimized/fp128.rs:1-31`,
`fp64.rs:1-56`, `fp32.rs:6-50`, imports at `proof_optimized.rs:13`.
`DecompositionParams { log_basis: 3, log_commit_bound, log_open_bound }` with
`log_commit_bound` = field bits for dense, `1` for one-hot
(`proof_optimized.rs:162-171`; `crates/akita-params/src/config.rs:13-68`).

Field-size-specific pieces in the norm-check path:

* **Direct vs LimbGram** norm proof shape is chosen by whether
  `len · max_response² < q` (`physical_l2.rs:194-293`): large fields use Direct, small
  fields LimbGram with ≤ 4096-coordinate blocks (`physical_l2.rs:11`).
* The norm sumcheck runs over the **extension** field `E` (challenges), while the integer
  claim lives in the **base** field; the verifier lifts subclaims with `centered_lift`
  and requires `response_l2_sq < modulus` in Direct mode (`physical_l2_norm.rs:112-139`,
  `:170`).
* `akita-projection` supports only the Q64 and Q128 primes (`plan.rs:36-46`,
  `select_for_modulus` `:518-535`) — consistent with the brief's "for 64 and 128 bit
  fields"; there is no q32 plan.
* Euclidean SIS table coverage D32–D512 only; "a future D1024 L2 geometry has no L2 table
  row" (`specs/selective-l2-fold-security-sizing.md:145`, `:1430-1432`). Root folds use
  `dA` up to 1024 (fp64 dense: 1024; fp32 dense: 2048 in the catalog) — an L2 route at
  the root needs new table rows.
* Operator-norm challenge rejection only for D64 (γ=18) and D128 (γ=13)
  (`book/src/how/security.md:274-280`); other dimensions fall back to `‖c‖₁`.
* Opening method by level: `SubringCoefficientPacking` is *required* at levels 0 and 1
  and every multi-chunk fold; `EvaluationTrace` only from level 2
  (`book/src/how/proving/fold-path.md:6-9`). The existing L2 machinery has only ever run
  with `EvaluationTrace` + `ReducedEvaluation` + a single chunk (verified over the full
  catalog: all 264 nonterminal `sec=L2` cells are `witness=ET, rel=reduced-evaluation,
  chunks=1`). Moving L2 to folds 0/1 means making it work with coefficient packing,
  quotient lift, multi-chunk responses and multiple groups, none of which
  `PhysicalResponsePlan::new` accepts today.
* Extension-field schedules may store a tensor subfield projection of the witness
  (`src=tensor-k2` / `tensor-k4` in the catalog; `book/src/how/recursion.md:123-127`), so
  "the committed polynomial" at fp64/fp32 suffix levels is not byte-identical to the
  logical digit table — relevant to any claim virtualized "via the next layer's committed ẑ".

---

## 8. Book vs code

No contradiction found between book and code on the points checked. Two places where the
book is silent and the code is the only source:

1. `t̂` is decomposed in the *outer* basis but certified only to the *opening* alphabet,
   and B is priced at the opening basis (`audit.rs:377-379`, `finalize.rs:678-684`).
2. The L2 route's restriction to scalar single-group folds is enforced in
   `PhysicalResponsePlan::new` (`relation_range_image.rs:67-71`) and `fold_grind.rs:459-470`,
   beyond the planner-level list in the spec.

The spec `specs/opaque-chunk-aware-fold-response.md` is status *proposed*, but the code
already has opaque accepted-fold handles (`CpuAcceptedFold`); treat that spec as partly
implemented (inferred).

---

## 9. Not covered / open

* `dev` branch and the "whiteout e2e" branch were out of scope for this report.
* Not re-read after compaction: exact bodies of `selective_l2_inner_matrix`, the planner
  response model, `akita-verifier/src/relation/*` matrix evaluation, and Stage 3 internals.
* Whether `r̂` shortness is needed for soundness or only for encoding is marked inferred
  in §2; the security chapter should be checked before deleting the range proof on
  QuotientLift folds.
