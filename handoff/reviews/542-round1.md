# Review of PR #542 — `specs/projected-l2-norm-check.md`, round 1 (PREVIEW)

- PR: LayerZero-Labs/akita#542, draft, base `dev`, head `5326c9043f81bb348ee0524b9e86366ec06bec2f` (branch `quang/pl2-spec`, one file, +607).
- Mode: preview. No GitHub writes, no push, no branch edits. No cargo was run; no check needed it.
- Existing discussion: only the doc-blast-radius bot comment. No review threads.
- CI at head: Documentation, Typos, Clippy, TOML, Script tests and others succeeded. Schedule artifact drift and the transcript and proof-channel jobs were still running when checked. A docs-only change should not affect them.

## Verdict

The core lift argument is correct. Lemma L is sound with only `Q_j < q`, given the verifier's interval checks (V3, V4, V6). The derivation is in §1. The A, B and D formulas match the paper for a single opening profile. The transcript order binds everything the lift needs before the seed.

- **BLOCKER: none.**
- **MAJOR: one.** Integer quotient digits of small-modulus groups (F1).
- MINOR: eight (F2–F9). NIT: eleven (N1–N11).

## 1. Soundness verification (what I checked and how)

### Lemma L (integer lift): correct

Whiteout Thm 2.10(1) (paper text, l. 875ff) applies to a vector fixed independently of Π. Its predicate is the per-group check `E(y_g) ≤ C_z` only. That matches V2, which is `ProjectionResponse::verify` (`akita-projection/src/codec.rs:45`) minus its `sum_sq_z ≤ H_z` clause. Dropping that clause is safe because the theorem does not use it.

The modulus side is enforced in code. `select_for_modulus` computes `Q_z = ceil((C_z+1)·2^64/ρ_lb)` as an integer, and it rejects unless `Q_z < q` and `2^ν·Q_z < (q − Q_z)^2` (`plan.rs:634–648`).

Given `‖w_j‖² < Q_j`:

- **Squares and Gram diagonals.** The true value is `‖u‖² ∈ [0, Q_j)`. The claimed value lies in `[0, cap_σ] ⊂ [0, Q_j)` by V3, or in `[0, Q_j)` by V6(c). Two integers in one half-open interval of length `Q_j < q` that are congruent mod `q` are equal.
- **Off-diagonal Gram entries.** Planes are disjoint index sets (`z_coefficient_index`, `witness.rs:470`: coefficient bits low, fold digit next). So `|⟨u,v⟩| ≤ (‖u‖²+‖v‖²)/2 ≤ ‖w_j‖²/2 < Q_j/2`. Both values lie in `(−Q_j/2, Q_j/2)`, an open interval of length `Q_j`. Therefore **route (c) needs only `Q_j < q`.** The earlier `2Q < q` comes from Cauchy–Schwarz without disjointness, which gives the interval `(−Q, Q)`. The refinement is valid, and it stays valid when the LimbGram block partition splits planes further, because blocks are disjoint as well.
- **Linear sums.** After the square sums are exact, V4 places both `L_k` and `⟨ẑ_k,1⟩` in `[−√(N S_k), √(N S_k)]`. That interval has length below `q` when `4N·Q_j < q²`. The condition is vacuous: `ν ≤ 26` and `q > 2^28` imply it (N10).

The congruences come from Stage 2. Squares: `Q` gains `ρχ̃` and `L` gains `−ρχ̃`, so the term is `ρχ̃W̃²`. The λ term checks images: `⟨λ, y − Πw⟩ ≠ 0` except with probability `1/|E|`.

### V6 routes: algebra re-derived

- **(b) unshifted.** `U ≥ Σ_k B^k‖ẑ_k‖ ≥ ‖z‖`.
- **(b) shifted.** Write `z = Σ_k B^k ẑ_k^⊥ + (D/N)·1`. Then `N‖z‖² = N‖Σ_k B^k ẑ_k^⊥‖² + D² ≤ U² + D²`. V4 guarantees the radicand `N S_k − L_k² ≥ 0`.
- **(c).** `S_Z = ‖Σ_k B^k ẑ_k − T·1‖²` exactly.
- **Honest side.** The enforced shifted cap `(√S_z + 2Λ + Σ_k B^k/√N)²` is complete, given the lower-plane envelope `N·u_B`. I re-derived it.
- **Lower-plane envelope.** `u_B = (B²+2)/12` is exactly the average of the squared balanced residue. Greedy per-plane averaging over `T`'s digits makes every lower-plane bound hold at once.
- **Top-plane bound** (total-optimal `T`). Brute force over B∈{4,8}, δ∈{2,3} and random z found no counterexample. Script: `/tmp/claude-0/s/069108245065/scratchpad/scripts/shift_check.py`.

### A, B and D collision bounds

- **A.** Paper Cor. 10.26 (eq. 179) gives `‖z_A‖² ≤ 64·min{κ₁²Z₂², Γ²Z₂², κ₂²Z_mul²}`. Cor. 10.35(ii) gives `η² = 64Γ²S_max`. The code matches: `role_a_collision_l2_sq_for_response_bound = 64·Γ²·cap` (`norm_bound.rs:101`). Any integer representative of `z` serves, because centered reduction is coordinatewise non-increasing and the corollary states it needs no no-wrap premise. For route (b) the bound comes from `U ≥ ‖z‖`. **Correct.**
- **B and D.** `‖t̂−t̂'‖ ≤ 2√C` within one occurrence. **Correct.** The class-level (cross-profile) case is not stated; see F5.
- **Compression.** The zero-check at `τ_C` is sound without a lift. `w(w+1)=0` in `F_q` gives `{−1,0}`. Schwartz–Zippel gives `ν/|E|`, plus `1/|E|` for `ρ_C`.

### Transcript order

`W` is bound at step 1, after the fold challenges. `T` comes at step 2, then the seed, then the images and sums, then `λ`, then `α/τ_C/τ₁`, then batching. Everything the lift needs is fixed before its challenge.

- **Shift.** `T` cannot affect `w_j`. Grinding over `T` to resample the seed is ordinary oracle queries, counted in `Q_max`. Placing `T` before the seed is conservative but harmless.
- **No proof of work on the seed.** Acceptable at `k·2^-136 ≤ 2^-128`; see N9.
- **Checkpoint.** The candidate-binding argument (Def. 10.16(vi) via Cor. 10.25) is the right shape. O-2 correctly marks the write-up as open.

### Completeness

- `(39/40)^4096 = 2^-149.61` (computed). Expected attempts ≤ 40.
- C1 holds: Galois invariance forces `E[c̄c]` to be a scalar, and negation makes the cross terms zero. It agrees with Lemma K.7 as cited.
- Lift slack, computed from the `plan.rs` tier constants:
  - 3-layer: `Q/H = 2^12.65` (tier 40) to `2^14.82` (tier 129).
  - 2-layer: `2^10.43` to `2^12.08`.
  - The spec's "2^12.1–2^14.8" is the 128-bit tier across the two topologies, not "the tier" (N7).

### Code statements verified on the branch

- Names and order of `GrindingSite` (`transcript_grinding.rs:142–169`, `plan.rs:192–348`). `SumcheckProtocol` tags.
- `FOLD_RESPONSE_ATTEMPTS = 4096`, `TERMINAL_RESPONSE_WIRE_LINF_LIMIT`, `CERTIFIED_SOUNDNESS_BITS = 136`, `ν ∈ 10..=26`, the two moduli, `z_abs_cap ≤ 2^31`.
- Operator-norm thresholds: Γ = 18 (h = 600) and Γ = 13 (h = 351).
- L2 table ceiling `2^84`.
- The selective-L2 audit conditions (`akita-schedules/src/candidate.rs:40–44`).
- `evaluate_compression_oracle` uses `eq(stage1_point)`.
- `EqPolynomial::prefix_sum` is little-endian.
- The fp128_dense L3 and L4 levels are `sec=L2`, `dA=64`.
- Every file the spec references exists.

### Not verified

- The unpublished clipped-energy constant. I relied on the reproduction in research note 13; the spec's Q64 numbers equal the upper ends of its rigorous intervals.
- The S10 certificates at ring dimensions 256 and 512.
- The δ_pool rates.
- The accumulator figure 2,080,374,784.
- Stage-2 kernel exactness at `2^30`.
- The CRT capacity limits.
- The transpose timings and image byte counts.
- That Euclidean pricing never lowers a B or D rank.
- The greedy-with-recentering top-plane bound.

## 2. Findings

### F1 — MAJOR — integer quotient digits need a bound (Goal l.37–38, S6 l.330, `SegmentBound` l.423, Alternatives l.460)

**Problem.** "Nothing for quotient digits" and "S6: Lemma 7.1(2)" hold for ring-switch quotients (`r_rows`). They do not hold for the **integer quotient rows `k_j` of small-modulus groups** (`InnerCommitSecurityRoute::LinfSmallModulus`). The row is `Σ c t − A'z − q'k = (X^d+1)r` over `F_p` (`integer_quotient.rs:1–15`). It implies `A'z ≡ Σ c t (mod q')` only if it does not wrap. The no-wrap bound uses the digit range check's reach for `z`, `t̂` and `k` (`integer_quotient.rs` "as the digit range check admits them"; `integer_quotient_tail.rs:6` "digits of k sit … under the digit range check").

**Counterexample.** With Stage 1 removed and `k` unbounded, set `k_j := (Σ c t − A'z)·q'^{-1} mod p`. The `F_p` identity then holds for every `z`, so A′ binding is lost entirely. The current total map sends these cells to `QuotientDigits → Unbounded`. The verifier supports small-modulus groups today (`integer_quotient_tail.rs`). The first slice is unaffected.

**Fix.** Make `FoldProofShape::derive` reject a projected-L2 level whose witness has integer quotient rows or whose group has a small-modulus inner matrix. Add this to the acceptance list. Restrict S6 and the Goal to ring-switch quotients. Optionally, add an open item for supporting small-modulus groups: cap `k` in a part, and compute the no-wrap numerator from `√cap_Z2`.

**Proposed inline comment.**
> [P1] Lemma 7.1(2) covers ring-switch quotients only. The integer quotient rows `k_j` of small-modulus groups (`integer_quotient.rs`) rely on the digit range check. Without it, any `k_j = (Σct − A'z)/q' mod p` satisfies the row, so A′ binding is lost. Please make `FoldProofShape::derive` reject projected L2 on levels with integer quotient rows or a small-modulus group, and narrow S6 and "nothing for quotient digits" to ring-switch quotients.

### F2 — MINOR (soundness-relevant) — route (a) ignores the shift (V6 l.261, shape l.422)

**Problem.** `ProjectedL2Shape` allows an optional shift with any route. V6(a) bounds `‖ẑ_0‖² = ‖z + T·1‖²`, not `‖z‖²`. A would then be priced at `cap_Z2` while `‖z‖ ≤ √cap + T_max√N`. With the stated `T_max` that is up to a 4× collision underprice.

**Fix.** Make derive reject a shift with route (a). The shift is pointless at δ = 1.

**Proposed inline comment.**
> [P2] V6(a) checks `‖z+T·1‖²`, so a shifted δ = 1 shape would underprice A. Reject a shift on route (a) in `derive`.

### F3 — MINOR — the compression weight is written as a product of MLEs (l.222, l.243)

**Problem.** `eq(τ_C, x)·χ̃_{I_C}(x)` has degree 2 per variable. Inside `Q·W̃(W̃+1)` it makes the round polynomial degree 4, which contradicts "degree 3". The cited function computes the single MLE `Σ_{i∈I_C} eq(τ_C,i)·eq(i,r)` (`compression_relation_weights.rs:111–117`, doc: "not the product").

**Fix.** Write it as `ẽq_{I_C}(τ_C, x) := Σ_{i∈I_C} eq(τ_C,i)·eq(i,x)` in both places.

### F4 — MINOR — the completeness source bound `E_s` uses proved caps that do not exist (C2 l.347–349)

**Problem.** Ring-switch quotient digits, alignment cells, and route-(c) planes have no proved cap. So "the previous level's proved caps" cannot bound `Σ_b‖s_b‖²`.

**Fix.** Define `E_s` over the **honest** source: C3 envelopes and `HonestMagnitudes` for every segment, with enforced caps only where they exist. Clarify the Goal (l.37) as well: under route (c), response digits are projected but carry no enforced `L2Squared` cap.

### F5 — MINOR — class-level and frozen-group pricing (S4 l.328, Arch l.436–437, Acceptance l.101)

**Problem.**

- The paper prices B per source-comparison class: the maximum cross-profile diameter (eq. 167), and for A the mixed envelopes (eq. 166).
- The spec gives only diagonal formulas. `collision_bound(role, bound, family)` takes one bound.
- Frozen and precommitted groups have L∞ A by construction (`precommitted.rs`: "precommitted A cannot use an L2 security route"), so they cannot be scanned by a projected-L2 level. The spec checks only B.
- The existing coverage check is in the precommitted constructor (`precommitted.rs:344–355`), not `validate()`. The Acceptance and Architecture sections disagree on which component owns the check.

**Fix.**

- State that the norm-kind rule applies to A as well, so derive rejects projected L2 on levels opening precommitted or setup groups until A gains an L2 frozen route.
- State that a class's shared B key covers `max_{ν,ν'} (√C_ν + √C_ν')²`, which is at most `4·max C_ν`, including the canonical reference occurrence.
- Name one owner for the check.

### F6 — MINOR — Q64 fallback topologies are not enforced off (S1 l.325, P1 l.390, O-1)

**Problem.** P1 admits Q64. `select_for_modulus` silently falls back to topologies that the published bound certifies only to `2^-80…2^-124`.

**Fix.** Make derive reject any plan whose topology is not one of the two primary shapes, until O-1 closes.

### F7 — MINOR — one owner for the enforced response cap (l.440)

**Problem.** A's stored `InnerCommitSecurityRoute::L2 { response_l2_sq_cap, norm_proof_shape }` and the shape's `cap_Z2` can disagree. The route-(b) cap is larger than `S_z` by `(1+1/s_top)²`. "E1 decides" is not listed as an open item.

**Fix.** Add an open item. Require V6 to enforce exactly the cap A was priced at, and say that A's `norm_proof_shape` is ignored on projected-L2 levels.

### F8 — MINOR — rollout vs `docs/branches.md` (Execution l.526–537)

**Problem.** The spec says seams "belong on `main`". #539, #540 and #541 all target `dev`, and no `main` PR exists. The branches.md carry procedure presupposes a `main` PR in review. Also, #541 is not a draft, although the spec calls it one.

**Fix.** List or open the `main` PRs, and correct the draft status.

### F9 — MINOR — derive check list is incomplete (Arch l.433–437)

**Fix.** Add these checks:

- every square set lies in one part;
- route (c) has all of `I_Z` in one part;
- no shift on route (a) (F2);
- no small-modulus group (F1).

### NITs

- **N1.** Names: use `PhysicalL2NormProofShape`, the code name (l.278, 281, 424). Per the naming table, `ShortnessTerms` should be `NormCheckTerms` (l.215, 428).
- **N2.** Notation collisions: `S_z` (cap) vs `S_Z` (recomputed); `D` (V6) vs matrix D; `Q(x)` vs `Q_j`; `k` used for both parts and planes; `L(x)` vs `L_k`.
- **N3.** The header `PR` field is empty; set it to #542.
- **N4.** Invariant 1 (l.49): the rule-4 argument is that a projected-L2 catalog is not an existing configuration because `main` rejects it. "`main` fails to decode" is the reason it isn't one, not a proof of rule 4 for existing configurations.
- **N5.** V6(b) unshifted is implied by V3 when `cap_Z2 = (Σ B^k⌈√cap_k⌉)²`.
- **N6.** Route (c): cite Prop. 6.5 with Lemma L replacing Lemma 6.4's range premise. "δ(δ+1)/2 integers" assumes one LimbGram block.
- **N7.** C4 slack: the range depends on the topology at the 128-bit tier. Lower tiers give `2^10.4–2^13.8`.
- **N8.** l.170: 160 outputs holds for the Q128 shapes only; the fallbacks have 256–512.
- **N9.** S2: the seed site's error is `k·ε_Π`. Bound `k ≤ 2^8`, or price it.
- **N10.** `4N·Q_j < q²` is implied by `ν ≤ 26` and `Q_j < q`; say so instead of listing a separate check.
- **N11.** Alternatives (l.474): branches.md does not "exclude" `dev-protocol`. The reason is per-level coexistence with the digit-range route.
