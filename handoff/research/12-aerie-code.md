# 12 — Aerie code: what exists for projection-certified exact L2, and what to port

Read-only research. Nothing in any repository was changed, no cargo, nothing posted.
Tags: **[read]** = read in the code/spec; **[computed]** = I ran exact arithmetic in the scratchpad;
**[inferred]** = my conclusion, not stated in the source.

Repos and commits
- Aerie worktree `/home/user/a16z/aerie-whiteout-e2e`, branch `whiteout/e2e` @ `ec0b80c`. Paths below are
  relative to it unless they start with `/`.
- Lineage (git log, linear): `49b6c21` (main) → `fd8d470` (Balanced Akita ZK) → `1397f6f` (Gaussian transport
  sampler port) → `8d1f42c` = tip of `origin/quang/akita-zk-q64` → `1d52b69` → `e5850ad` = tip of
  `origin/quang/whiteout-zk-tuning` → `8e2a801` → `ec0b80c`. So q64 ⊂ tuning ⊂ e2e; the e2e tree contains both.
- Akita worktree `/home/user/wt/whiteout-e2e` (crate `crates/akita-projection`).
- `/home/user/quangvdao/fast-bool` @ `80ee146`, `/home/user/quangvdao/projection-certificates` @ `42e5724`.

## 0. Headline facts

1. **Aerie does not use `akita-projection`.** No `akita_projection` in any Cargo.toml or source file; the Akita
   deps are listed at `Cargo.toml:63-107` (algebra, challenges, config, pcs, planner, prover, verifier, zk-*).
   Aerie has its own projection code in `crates/aerie-falcon/src/protocol/projection/` (cSHAKE256 row streams,
   dense `Core` matrices, a *shared terminal* core) and `crates/aerie-prover/src/protocol/projection/`. The only
   Akita sumcheck helper it uses is `akita_algebra::{gruen_split_eq, GruenSplitEqPolynomial}`
   (`crates/aerie-prover/src/protocol/stage3/fused_rounds.rs:10`). [read]
2. The **clear** projection is specified (`specs/falcon.md`, `specs/falcon-projection-theorem.md`) and certified
   (`specs/scripts/falcon_projection_certificate.py`, CI `.github/workflows/spec-checks.yml:32`, Lean in
   `projection-certificates`). The **masked (Balanced) projection has no spec and no certificate in the repo**;
   its constants are hard-coded in `balanced.rs:68-141`. [read]

## 1. Four-square slack

- Producer: `crates/aerie-falcon-witness/src/direct.rs:337-375` `four_squares(value) -> Option<[u64;4]>`.
  Descending search for `a ≤ min(isqrt(value), 8191)`, stop when the remainder cannot fit three capped squares,
  skip unless the remainder is a sum of three squares (Legendre test: strip 4s, `% 8 != 7`), then descending `b`
  and a brute-force `two_squares`. Called with `slack = BETA_SQUARED − norm` at `direct.rs:164-166` (also
  `direct/compact.rs:219`); failure is `CappedFourSquaresUnavailable`. [read]
- Cost/behaviour: O(√δ) integer square roots per record in the worst case; **variable time in the secret gap**
  (data-dependent loop bounds). Fine for Falcon (signatures are public); a porting concern for a ZK fold. [inferred]
- Width: honest `|e| ≤ 8191`, signed width 14. At Falcon-1024 a greedy decomposition can need 8382, so the
  producer caps at 8191 and `specs/scripts/falcon_slack_width_check.py` (79 lines) checks exhaustively that a
  capped decomposition exists (`specs/falcon.md` §5). [read]
- Commitment: own Akita group (`GroupRole::Slack`), 4 cells per record, committed with the witness **before**
  the projection seed (`specs/falcon.md` §5 table, §7.1). [read]
- Identity (`specs/falcon.md` eq. 7.11, stage 3 `norm_equality`), **one per record**, batched over records by
  an eq point: `Σ_{j,i} eq(r,i)(S1² + M²) + Σ_{k,i} eq(r,i) e(k,i)² = ⌊β²⌋ Σ_i eq(r,i)`. Verifier terminal:
  `crates/aerie-falcon/src/protocol/stage3/norm_equality.rs:5-25`. Prover: `fused_rounds.rs:83-84, 251-252`
  (Gruen split-eq, batching scalar `gamma[7]`). [read]
- **The slack is covered by the projection**: the norm source is `S = S1 ‖ e`
  (`crates/aerie-prover/src/protocol/projection/sources.rs:1-11`, `NormSourceOrder::S1ThenSlack`). One global
  energy bound `E(S) < Q_S`, no union bound over records. [read]
- No-wrap: `Q_S + n·2047² < p` — certificate check `"lift"` at `falcon_projection_certificate.py:802`
  (`specs/falcon.md` eqs. 9.3/9.4). Lift slack 6.89 bits (512), 5.85 bits (1024). The second term is Falcon's
  unprojected part `M` (bounded by digit range proofs). [read]

## 2. Masked projection (Balanced)

Files: `crates/aerie-prover/src/protocol/projection/masked.rs` (897), `crates/aerie-falcon/src/protocol/projection/balanced.rs`
(701), `crates/aerie-falcon/src/protocol/zk_stages.rs` (539), `crates/aerie-prover/src/protocol/pcs/aggregate_zk.rs`
(697), `crates/aerie-falcon/src/protocol/pcs/aggregate_zk.rs` (534).

Shape (`balanced.rs:21-36`): 180 norm outputs + 45 residual outputs, 4 groups × 3 cores of width 48 + shared
terminal, residual entries uniform in {−4..4}, mask table 2^8 = 256 cells
`[r_y (180) | q·r_z (45) | β_y | β_z | zeros]`, 48-byte nonce, `MAX_ATTEMPTS = 128`.

Attempt loop — `project_masked`, `masked.rs:53-149`:
1. Precompute `Δ/q` (`quotient_table`, `masked.rs:442`).
2. Per attempt: sample `r_y ← D_{σ_y}^{180}`, `r_z ← D_{σ_z}^{45}` (`gaussian`, `masked.rs:183`), two signs
   (`sign`, `masked.rs:151`), a fresh nonce.
3. **Commit the mask first**, then derive the projection seed (callback `commit_and_seed`).
4. Compute the shifts `v_y = Π_norm(S)`, `v_z = Π_res(Δ/q)` exactly (`shifts`, `masked.rs:472`).
5. Bimodal rejection on each leg (`reject2`, `masked.rs:237`): accept with probability
   `2·exp(A−|B|) / (M(1+exp(−2|B|)))`, `A = ‖v‖²/2σ²`, `B = ⟨r,v⟩/σ²`, `M = exp(T²/2σ²)`; rejects outright if
   `‖v‖² > T²`. Then check `‖y‖² ≤ norm_cap` and `|z|∞ ≤ residual_box`; otherwise `continue`.
6. Output `y = r_y + β_y v_y`, `z = q(r_z + β_z v_z)`.

Sampler: rejection from a uniform box of radius `18σ` (`GAUSSIAN_RADIUS = 18`, `masked.rs:24`), acceptance coin
`exp(−x²/2σ²)` evaluated in Q64.256 fixed point (`exp_neg`, `masked.rs:405`). **Not constant time.** [read]

Constants (`balanced.rs:68-141`), Falcon-512 / Falcon-1024:
| | 512 | 1024 |
|---|---|---|
| `T_y` (shift bound, norm leg) | 13,266,281,662 | 19,061,556,364 |
| `T_z` | 13,709,280,044,970 | 39,396,423,297,682 |
| `σ_y = 1.5·T_y`, `σ_z = 2·T_z` | | |
| `norm_cap` | ≈ 2^76.45 | ≈ 2^77.5 |
| `residual_box = 5σ_z` | | |
| `max_rice_bytes` | 1125 | 1146 |
Shift bounds are described as 2^-133 moment bounds for a full batch of 2^16 records and are scaled by
`T²·N/2^16` for smaller batches (`scaled_shift_bound`, `balanced.rs:45`, commit `1d52b69`). Expected attempts
`e^{2/9}·e^{1/8} ≈ 1.415` at 2^16 (ignored test `masked_acceptance_rate_matches_envelope`, `masked.rs:798-843`). [read]

Hiding failed attempts (`crates/aerie-prover/src/protocol/pcs/aggregate_zk.rs:229-275`): the four witness groups
are committed and absorbed into a `checkpoint` transcript (`crates/aerie-falcon/src/protocol/pcs/aggregate_zk.rs:277`);
each attempt commits the mask as a fifth Akita group and calls
`projection_seed(&mut checkpoint.clone(), nonce, commitment)` (`…/aggregate_zk.rs:264`; definition
`crates/aerie-falcon/src/protocol/pcs/aggregate_zk.rs:316`). Because the checkpoint is cloned, nothing from a
failed attempt enters the transcript or the proof; the attempt count is not revealed. [read]

Revealed: `BalancedOutputs { y, z }`, Rice-coded (`balanced.rs:215-250`); verifier `check_caps` (`balanced.rs:205`).

Relations proved inside the argument (`zk_stages.rs:311-` `build_continuation`):
- `β² = 1` for both signs: `replay.product(sign, sign.clone(), Row::constant(E::one()))` (`zk_stages.rs:339`).
- Link: `λ = eq_table(μ)`, `μ ∈ K^8` (`zk_stages.rs:336`); initial claim
  `⟨λ,(y,z)⟩ − mask(μ) + λ[225]β_y + λ[226]β_z`, equal to `β_y·⟨Π_normᵀλ, S⟩ + β_z·⟨Π_resᵀλ, Δ⟩`; the signs enter
  as product pairs with the stage-1 terminal claims (`zk_stages.rs:373-378`).
- Mask binding: `reduce_mask` (`crates/aerie-prover/src/protocol/pcs/aggregate_zk.rs:537`) — an 8-round degree-2
  sumcheck reducing `mask(μ)`, `β_y`, `β_z` to one opening of the mask group (5 limbs × 14 bits,
  `limbs`, same file `:521`).
- Zero padding of mask cells 227..255 is enforced only through the random point `μ` (Schwartz–Zippel). [inferred]

Reusable as-is vs Falcon-tied
- Generic: sampler + `Fixed`/`exp_neg` + `reject2` + `inverse_envelope` (`masked.rs:151-440`, about 290 lines,
  generic in output count and σ); the attempt-loop skeleton with the commit-then-seed callback; the
  checkpoint-clone / nonce / seed pattern; the mask-cell layout, `reduce_mask`, and the `β² = 1` rows.
- Falcon-tied: `quotient_table`, `shifts` (S1/slack lanes, the residual leg, the `q` scaling), every constant in
  `BalancedProfile`, `Geometry` (12-bit first block), the 5×14-bit mask packing.
- Akita already has a different, **constant-time** Gaussian sampler (`/home/user/wt/whiteout-e2e/crates/akita-zk-prover/src/gaussian/`,
  3,304 lines, CDT tables, `sampler.rs:71 for_sigma`). I did not check whether it supports σ in the 2^34–2^46
  range the masked projection needs. [read, range unchecked]

## 3. Projection of a virtual object (precedent for `z = Gẑ`)

- `Δ = S1 + h⊛S2 − C` is never committed (`specs/falcon.md` eq. 6.2). The prover materialises it over the
  integers (`sources.rs:26-56`). [read]
- **Two-step reduction, not a push-through of `Πᵀλ` through the linear map**:
  (a) stage 1 `projection_link` includes `Σ w_Δ·Δ` with `w_Δ = Π_resᵀλ` and ends with a prover-sent virtual
  evaluation `v_Δ = Δ(r_Π)` — verifier `crates/aerie-falcon/src/protocol/stage1.rs:109-125`;
  (b) the verifier forms `v_ring = v_Δ − v_S1 + C(r_Π)` and stage 3 `ring_functional` proves
  `v_ring = Σ w_ring·σ·M`, where `w_ring = eq(r_Π,·)` pulled back through the linear map
  (`crates/aerie-prover/src/protocol/stage3/ring_functional.rs:28-60`; verifier
  `crates/aerie-falcon/src/protocol/stage3/ring_functional.rs:5-23`, `specs/falcon.md` §8.1-8.3). [read]
- This is the plan's "stage A → `Z̃(r_A)`; stage B: kernel of the virtual map at `r_A`" pattern. For Akita,
  `z = Gẑ` is a gadget recomposition, so the stage-B kernel is a small public tensor rather than Falcon's
  ring-multiplication kernel. [inferred]

## 4. Sumcheck fusion

- Stage 1: degree ≤ 3, three extension elements per round; the link term is degree 2 and is batched with
  `basis16_product` by an independent γ. Variable order: high record bits first ("rest"), then coefficient
  bits, then low record bits; verifier re-indexes (`crates/aerie-falcon/src/protocol/stage1.rs:181-199`). [read]
- **The prover does not materialise `Πᵀλ` over the full domain.** `rest_weights` (`reverse.rs:346`) gives a
  `rest × channels` table (203 channels clear, 237 Balanced) and the forward pass retains first-core channel
  outputs of the same shape; rest rounds are `Σ_ρ Σ_c U_c(ρ)·V_c(ρ)` (`raw_round_sums`, `fold_rest_round`,
  `stage1/projection_link.rs:403, 532`). Only after the rest bits are bound does `enter_coefficient_block`
  (`projection_link.rs:288`) expand first-block weights (`first_norm_weights`, `reverse.rs:486`; 4096 entries). [read]
- Verifier `(Πᵀλ)(r)`: `point_weights` (`reverse.rs:392`) contracts λ backward through the terminal and later
  cores against eq tables of the point (`backward_eq`, `reverse.rs:281`), then an eq-dot over the first block.
  Balanced analogue `weights_at` (`balanced.rs:440`). [read]
- Stage 3: 12 instances fused, degree 3; the exact-norm term is `eq(r,i)·S1²`. [read]
- `akita-projection` APIs called by Aerie: **none** (§0). For reference the crate offers
  `Projection::sample`, `project_and_l2_sq_i32`, `TransposeEvaluator`/`eval_transpose_at_point`/
  `eval_transpose_slab`, `ProjectionResponse::{verify, encode_packed, decode_packed}`, `ProjectionPlan::select`.

## 5. Projection plan and certificates

Shapes differ:
- Aerie clear: 4 groups × 4 cores of width 43 **+ shared ternary terminal of 156 rows**, one cap on the whole
  output (`profile.rs:14-48`).
- Akita: `4×(43,43,40)` and `4×(43,40)` with **no terminal** and **a cap per group** —
  `ProjectionResponse::verify`, `/home/user/wt/whiteout-e2e/crates/akita-projection/src/codec.rs:44-73`. [read]

Certificate method (`falcon_projection_certificate.py`): `LaplacePair(t=3, K=21/40)` (`:374`, constants `:131-136`),
grid law `distribution` (`:424`), `boosted_prefix_law` (`:526`, adds the per-stage escape term),
`summed_boosted_law` (`:550`), `mixed_tail(bits, widths, groups, out, lap)` (`:587`), moments and cap
(`:625, :642`), assembly `norm_leg` (`:789`). Falcon inputs are module constants: `P` (`:90`), `N_RECORDS`,
`EPS_BITS = 136`, `ETA_PROJ = 2^15`, `HONEST_BITS = 129`, `S2_MAX`, `S_WIDTHS/S_GROUPS/S_OUT` (`:110-112`). [read]

**Experiment [computed].** I imported the script's functions from a scratch script (exact rationals, nothing
edited; the bytecode cache Python wrote into `specs/scripts/__pycache__` was removed afterwards) and applied
them to Akita's predicate (product over groups of the per-group boosted tail):

| Akita topology | pinned exponent | failure bound at the pinned ρ, published constants | largest exponent still ≤ 2^-136 |
|---|---|---|---|
| 4×(43,43,40) | 767 | 2^-143.06 | 801 |
| 4×(43,40) | 476 | 2^-143.22 | 508 |
| 4×(64,64) | 595 | **2^-120.65** | 590 |
| 4×(56,56,56) | 884 | **2^-120.58** | 877 |
| 2×(128,128) | 641 | **2^-121.23** | 636 |
| 1×(384,384), 1×(512,512) | 727, 750 | engine refuses (`exp_grid_upper argument out of range`) | — |

These agree with the float reproduction in `research/10-paper-projections.md:115-123` to two decimals, now in
exact arithmetic. Sanity: the same engine reproduces Aerie's own shape (grid exponent 1470, 2^-136.44) and the
Balanced shape 4×(48,48,48)+180 (exponent 1223, ρ = 2^14.294, 2^-136.39 — matching the paper's ζ ≈ 2^14.29).

Verdict
- The engine certifies the two 160-output shapes with a ~10-line driver (no terminal: skip `mixed_tail`, use
  `boosted_prefix_law` per group). What it does **not** provide for Akita: the honest cap for Akita's inputs
  (`source_moments` assumes the terminal), the lift inequality in Akita's form, Lemma B fan-ins for Akita's
  radices, and wide layers (≥ ~213, same limit as `fastbool-params`). [computed + inferred]
- Akita's pinned 136-bit comments come from the *clipped-energy* scalar (K = 681/1250, t = 2.5123) of
  `fastbool-params` (`/home/user/quangvdao/fast-bool/docs/params.md:114-123, 149-157`), which the published
  theorem and Lean do not use. Under the published constants the five Q64 fallback shapes miss 136 bits at
  their pinned ρ; re-pinning 5–7 grid steps lower fixes the three I could evaluate. [read + computed]
- Lean: `projection-certificates` proves `falcon512/1024_projection_sound/complete` for Aerie's shape and
  FastBool theorems for four independent chains, `n = 2^k`, 20 ≤ k ≤ 34
  (`/home/user/quangvdao/projection-certificates/README.md`). Neither statement is Akita's topology/predicate
  as-is. [read; applicability inferred]
- Nothing certifies the masked (shifted) variant: no script, no Lean, and the README says the ZK aggregate has
  no specification yet. [read]

## 6. 64-bit specifics (`origin/quang/akita-zk-q64`, commit `8d1f42c`)

- Field: base `p = 2^64 − 59`, challenges in the quadratic extension (`crates/aerie-falcon/src/substrate.rs`). [read]
- "Z19 completion": the Σ-response completion PCS preset changed `CompletionFp64Z26 → CompletionFp64Z19`
  (Akita presets at `crates/akita-zk-common/src/completion/pcs.rs:113-120`). [read]
- "Live digit bounds": Aerie's hand-rolled L2 plan was replaced by Akita's
  `PadCommitmentParams::plan_for_residual` (`crates/akita-zk-common/src/pad_commit/setup.rs:164-215`), which
  sizes the Gaussian from live digits only. Akita pin moved `99fad1a5 → 4005333a`. [read]
- Later on e2e: `CUT_LEVEL = 2`, `RESIDUAL_DIM = 256`, `RESPONSE_DIGITS = 7`
  (`crates/aerie-falcon/src/protocol/pcs/zk.rs:33-36`). [read]
- Lift budget at 64 bits: clear 6.89 / 5.85 bits (certificate). Masked: `Q ≈ cap/2^14.29 ≈ 2^62.2 / 2^63.2`
  against `p ≈ 2^64`, so about 1.8 / 0.8 bits before the Falcon-specific `n·2047²` term. [inferred from the
  constants; no in-repo check]

## 7. Recorded costs

- README lines 180-216, **clear** aggregate, Apple M4 Max, median of 7, Falcon-512:
  | records | prove (16 threads) | verify (1 thread) | aggregate size | peak memory |
  |---|---|---|---|---|
  | 1,024 | 132 ms | 5.5 ms | 102 KiB | 198 MiB |
  | 16,384 | 386 ms | 29.0 ms | 705 KiB | 1,126 MiB |
  | 65,536 | 1,071 ms | 101.2 ms | 2,627 KiB | 4,127 MiB |
  Falcon-1024 at 65,536: 1,861 ms / 177.0 ms / 2,627 KiB / 7,947 MiB. [read]
- `scratch/aerie_pcs_bench_results.log` (only on `origin/quang/akita-zk-q64`): standalone PCS opening, clear
  65.5–72.1 kB vs ZK 84.4–93.5 kB (of which completion ≈ 72–73 kB); verify 6–16 ms vs 37–48 ms. The machine was
  under heavy load, so only sizes are reliable. [read]
- Masked projection wire: ≤ 1125 / 1146 bytes for 225 outputs. Attempts: 1.415 expected at 2^16 (formula).
- **No recorded prover time, verifier time or attempt counts for the masked projection** were found; only
  ignored benches (`balanced_projection_cost`, `masked_release_sampling_time`) and an unpopulated
  `AggregateZkMetrics` struct. [read]

## 8. Porting list

(a) Clear per-fold projected L2
| item | source | lines | generic? |
|---|---|---|---|
| Channel-factored link prover (rest rounds on `rest × channels`, late expansion) | `stage1/projection_link.rs` | 1050 | idea generic; code tied to Falcon geometry and lanes |
| Verifier transpose at a point | `reverse.rs` | 738 | redundant with Akita's `TransposeEvaluator`; port ideas only |
| Virtual-claim two-step pattern | `stage1.rs:109-125`, `stage3/ring_functional.rs` | ~200 | pattern generic; kernel Falcon-specific |
| Four-square producer + width check | `direct.rs:337-375`, `falcon_slack_width_check.py` | ~40 + 79 | generic; needs a constant-time variant and a new width bound |
| Norm-equality sumcheck term | `stage3/norm_equality.rs`, `fused_rounds.rs:83-84` | 25 + ~30 | generic |
| Certificate engine | `falcon_projection_certificate.py` | ~700 of 1190 generic | constants, residual leg, lift form are Falcon's |
| Rice codec | `projection/codec.rs` | 527 | generic (not read in detail) |

(b) Masked folds
| item | source | lines | generic? |
|---|---|---|---|
| Sampler + Rej2 + fixed point | `masked.rs:151-440` | ~290 | generic, variable time |
| Attempt loop with commit-then-seed | `masked.rs:53-149` | ~100 | skeleton generic |
| Checkpoint clone / nonce / seed | `aerie-falcon/.../pcs/aggregate_zk.rs:277-327` | ~50 | generic |
| Mask reduction, limbs, tape | `aerie-prover/.../pcs/aggregate_zk.rs:475-580` | ~100 | generic modulo limb sizing |
| Relation builder (`β²=1`, masked link) | `zk_stages.rs:311-380` | ~70 of 539 | generic part small |
| Outputs encode/decode/caps, `weights_at` | `balanced.rs` | 701 | shape constants Falcon's |
Dependencies: `jolt_zk::masking` (pads, affine/product rows, residual relation), `akita_zk_prover`
(pad commitment, masked prefix), `aerie_keccak::CShake256`. Missing for any port: a certificate for the
masked constants (shift bounds, caps, soundness with the shift).

## 9. Not examined

`projection/codec.rs` body, `forward.rs` body, `fused_rounds.rs` body beyond the cited lines, `stage2.rs`,
`crates/aerie-falcon/src/protocol.rs`, `benches/projection.rs`, the diff of `1397f6f`, the Lean sources
themselves (README only), and whether Akita's constant-time sampler covers the masked projection's σ range.
