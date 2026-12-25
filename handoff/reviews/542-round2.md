# Review of PR #542 — `specs/projected-l2-norm-check.md`, round 2 (PREVIEW)

- PR: LayerZero-Labs/akita#542, draft, base `dev`, head `a8457fe8b6bd32c6d89f277b963515a06e3957df` (one commit since round 1: "address round-1 review").
- Mode: preview. No GitHub writes, no push, no edits. No cargo was run; no check needed it. Code was read at `origin/dev` (`3779680b0`, which is also the PR's merge base).
- Completeness target: the spec at this head says 2^-136. The owner has since moved it to 2^-128. Both targets are checked below (§3).

## Verdict

- **BLOCKER: none. MAJOR: none.** F1 is fixed. The new retry-on-image-abort design is sound and complete as specified.
- MINOR: seven (R1–R7). R7 is the edit list for the 2^-128 change, which the author still has to make. NIT: twelve.

## 1. Round-1 findings, checked against the text

| # | Status | Where |
|---|---|---|
| F1 (MAJOR) | **Fixed.** D12 (l.498–499) rejects integer quotient rows and small-modulus groups. The rule is complete: integer quotient rows arise only from small-modulus groups (`witness/small_modulus_tests.rs:548`), and D1 ("A included") already forces an L2 A key, so a `LinfSmallModulus` A could not pass anyway. D12 is redundant with D1 but harmless. The Goal (l.41–45), S6 (l.360), Non-goals (l.85) and Known Limitations (l.580–582) are all narrowed. No other passage relies on the range check: ring-switch quotients rest on Lemma 7.1(2), which is pure polynomial algebra; the compression check is a zero-check over the field; all other relations are linear mod q. One residual gap is in O-16 (R6). | |
| F2 | Fixed: D8 (l.493), l.311–312, and V6(a) now reads "no shift". | |
| F3 | Fixed: `ẽq_{I_C}` is defined at l.229 and used at l.239 and l.260. | |
| F4 | Fixed: l.379–382 and Goal l.39–40. | |
| F5 | Fixed: S3 class envelope, S4 class maximum, D13, and one owner (the inventory) for D15/D16. `GroupOpenPhaseParams::admit` exists (`precommitted.rs:234`). | |
| F6 | Fixed: D10, S1, P3. | |
| F7 | Fixed: Invariant 8, D14, O-15 (NIT N1 remains). | |
| F8 | Fixed to the owner's decision; #538 records "these seams land on `dev` for now". NIT N8 remains. | |
| F9 | Fixed: D3, D4, D8, D12. | |
| N1–N11 | All fixed: names, notation (`Δ`, `ω₁/ω₂`, `j` for parts), PR field, Invariant 1, the V6(b) note, Prop. 6.5, C5 ranges per topology, `m = 160` for the primaries, `n_P·ε_Π`, the `2√(NQ_j) < q` derivation, and the `dev-protocol` rationale. New notation collisions are in N6. | |

## 2. The new design: projection-image acceptance inside each fold attempt

### Soundness: holds

- **Order.** The nonce is absorbed at the `FoldResponse` site before the fold challenges (`fold_grind.rs:103–110`, `preview_fold_response(site, nonce)`). The protocol table then binds the next witness, absorbs `T`, and only then squeezes the seeds. Every quantity the nonce changes (challenges → `z` → `W` → binding) is in the sponge before `s_j`. Invariant 5 holds for each attempt.
- **Cost beyond counting queries: none.**
  - The verifier is unchanged. It sees one nonce, below 4096 (`multigroup.rs:108`), and never sees an aborted attempt. It cannot tell, and need not care, whether the nonce was the first passing one.
  - A malicious prover can already resample the seed for one hash call per query, by changing `T` or the binding bytes, with no proof of work. The nonce path is the costlier way to do the same thing, since it also pays the fold proof of work.
  - Each query sees a `w_j` fixed before its seed, so its bad-seed probability is at most `n_P·ε_Π ≤ 2^8·2^-136.04 = 2^-128.04`. That meets the book's per-query rule ("one hash call buys at most about 2^-128", `pcs-and-binding.md` §"The fold proof of work"; "Every nonce trial is another random-oracle query", `security.md:407–410`).
  - FastBool §2.2's "retries multiply ε_proj by R" is exactly this query count, not an extra factor.
- **Seed selection by aborts:** not possible beyond the per-query bound. Aborts are honest-prover behaviour only, and Lemma L quantifies over any seed query against a fixed `w_j`.
- **`ε_Π` does not depend on the tier.** `Q = ⌈(C+1)/ρ_lb⌉`, so every tier keeps the 136-bit certificate (`plan.rs:176–207`).

### Completeness: holds, and is stronger than before

- **Per-attempt union bound.**
  - `Pr[(i)] ≥ 1/40` by Markov.
  - The tier bound `2^-a_j` holds for any `w_j` with `‖w_j‖² ≤ H_j`. That norm bound is a deterministic consequence of (i), so `Pr[(i) ∧ ¬(ii)] ≤ Σ_j 2^-a_j`.
  - Pool run-out is a fresh event at each nonce: the code returns `None` and moves to the next nonce.
  - Each attempt's challenges and seed are fresh oracle outputs, so attempts are independent in the ROM and `(1−p)^4096` is valid.
- **Adversarial witness.** An adversary who influences the witness must now make all 4096 attempts fail, which takes about 2^target work. Without retry it would take about 2^40 to trigger one abort (FastBool §2.2).

### Code check of tiers and lift room

- Tiers for both primary topologies are {40, 64, 80, 128, 129}, and `MAX_HONEST_ABORT_BITS = 129`.
- `honest_tier` rounds a request up to the next tier (`plan.rs:429–437`), so any request ≤ 40 bits yields tier 40. Forty is the floor of the pinned tables.
- Slack `Q/H ≈ (mult_num/2^32)·2^64/rho_lb_num`, computed:

  | Topology | Tier 40 | Tier 129 | Gain |
  |---|---|---|---|
  | Three-layer | 2^12.647 | 2^14.818 | **2.17 bits** |
  | Two-layer | 2^10.434 | 2^12.082 | **1.65 bits** |

  The spec's C5 figures are correct. The PR summary's "about 2.2 bits" holds only for the three-layer topology.

## 3. C3 arithmetic, both targets

| Target | `p_req(7)` | Margin under `1/40` | Check |
|---|---|---|---|
| 2^-136 (spec) | 0.02322 ✓ | 0.00178 ✓ | `(39/40)^4096 = 2^-149.61` ✓ |
| 2^-128 (owner) | **0.02189** | **0.00311** | |

- At L = 16 the margins are 0.00159 (2^-136) and 0.00291 (2^-128).
- The other per-attempt events total `n_P·2^-40 + δ_pool ≤ 2^-32 + 2^-32 ≈ 4.7·10^-10`.
- **The 40-bit tier conclusion holds at both targets, with about six orders of magnitude to spare.** The margin would admit tiers far below 40 bits if new tier certificates were pinned (more lift room). Relaxing `t` buys under 0.01 bit and is not worth doing.

## 4. Findings

### R1 — MINOR — C3 claims a proved bound over levels that have none (l.396–405, l.109, l.427–429)

**Problem.**
- C3 union-bounds over "its `L` levels … (the terminal included)". The Acceptance criteria require the bound to be "computed by the planner, not asserted", and the Heuristic paragraph says "Everything else is proved."
- In any mixed schedule, the first slice included, the other levels have no provable per-attempt acceptance:
  - digit-range L∞ levels use the Gaussian slab model;
  - selective-L2 levels have Markov only "conditional on the 3 percent source envelope" (`selective-l2-fold-security-sizing.md:108–113`);
  - the terminal has an L∞ wire cap plus an L2 cap, and the spec's own Alternatives (l.540–541) say two such events "cannot both be accepted provably".

**Fix.** State that C3 is proved for projected-L2 levels only. Other levels contribute their existing modelled bound, which the Heuristic paragraph should list.

**Proposed inline comment.**
> C3 union-bounds over every level, the terminal included, but only projected-L2 levels have a proved per-attempt `p`. Digit-range levels use the slab model, selective-L2 levels the 3 % envelope, and the terminal has two caps, which l.540 says cannot be jointly accepted provably. Please scope "computed, not asserted" and "everything else is proved" to the projected-L2 levels and list the other levels' bounds as modelled.

### R2 — MINOR — the retry's soundness argument is missing from Security (S2 l.356, C5 l.419)

**Problem.** The retry is argued only in Completeness. S2 does not mention it, and the cited FastBool §2.2 says retries multiply ε_proj by R.

**Fix.** Add the §2 argument to S2.

**Proposed inline comment.**
> Please add to S2: retrying an image abort changes no verifier step. A cheating prover can already redraw the seed through `T`, the binding or the nonce at one counted query per seed, each against a `w_j` fixed before the seed, so the seed site stays at `n_P·ε_Π ≤ 2^-128` per query. FastBool's "×R" is this query count.

### R3 — MINOR — gaps in D1–D16 (l.483–510)

The list has no check for any of the following:

- (a) **B and D enforcement.** Invariant 8 covers A only. The radii `C_ν` and `cap_E` that D15 prices must equal the sum of V3's `cap_σ` over `I_T` and `I_E`.
- (b) **Square-set partition.** The square sets of each `L2Squared` segment must partition it.
- (c) **Parts.** The parts must be disjoint and cover `I_Z ∪ I_E ∪ I_T` (Notation, l.173).
- (d) **Mixed classes for A.** S3's "Euclidean choice admissible only if every occurrence pair of the class has an L2 route".
- (e) **Integer widths.** The "intermediates below 2^127" rule of l.265–266.

**Proposed inline comment.**
> D1–D16 do not pin: (a) B/D priced radii = Σ V3 caps over `I_T`/`I_E` (Invariant 8 covers A only); (b) square sets partition each L2Squared segment; (c) parts disjoint and covering `I_Z ∪ I_E ∪ I_T`; (d) S3's all-L2 class condition for A; (e) the 2^127 intermediate bound. Please add them or name where each is enforced.

### R4 — MINOR — D15/D16 land after the first schedule that needs them (Execution l.621–626)

**Problem.** E4 ships a projected-L2 end-to-end schedule and a golden row. The class-coverage and table-ceiling checks arrive only in E6.

**Fix.** Move D15/D16 into E1 or E2, or gate E4's schedule on them.

**Proposed inline comment.**
> E4 already produces a projected-L2 schedule with L2 B and D keys, but D15/D16 (class coverage, table ceiling) arrive in E6. Please move them before E4.

### R5 — MINOR — scope omits coefficient-packing levels (Goal l.43–45, Known Limitations l.580)

**Problem.** Packing is mandatory at folds 0 and 1 and on every multi-chunk fold (`fold_requires_coefficient_packing`). Packing requires an L∞ A route (`schedule.rs` `validate_nonterminal_opening_execution`; `precommitted.rs:563–571`). D1 and D14 require an L2 A. So the mode can never apply on those levels.

**Proposed inline comment.**
> Folds 0 and 1 and every multi-chunk fold must use subring coefficient packing, which requires an L∞ A route. D1 and D14 therefore exclude them. Please add them to the Goal's excluded list and to Known Limitations; it bounds the Performance rows.

### R6 — MINOR — O-16's no-wrap sketch is incomplete (l.674–679)

**Problem.**
- Today's numerator is `N = W·d·h·Z + B·C·T` (`integer_quotient.rs`). Both `Z` and `T` are reaches "as the digit range check admits them".
- The sketch replaces `Z` with `‖a'‖·√cap_Z2`, which is correct by Cauchy–Schwarz over a signed negacyclic rotation. It leaves `|Σct|_∞` unbounded, but `T` is the reach of the `t̂` digits and needs `cap_T` as well.
- `k` is stored as digits at the opening basis, so `√cap_k` must be the reach of the recomposed quotient, `Σ_l b^l·√cap_{k,l}`.

**Proposed inline comment.**
> O-16: `|Σ c t|_∞` also comes from the range check today (`T` in `integer_quotient.rs`). Please bound it from `cap_T`, e.g. `κ₁·Σ_i b^i·√cap_T` per block. Also state that `cap_k` bounds the recomposed `k`, not one digit plane.

### R7 — MINOR (pending) — edits for the 2^-128 target

- l.109: change 2^-136 to 2^-128.
- l.397–403: `(1−p)^4096 ≤ 2^-128/L`; `p_req(L) = 1 − 2^(−(128+log₂L)/4096)`; `p_req(7) = 0.02189`; margin `0.00311`.
- l.542–544: "one unretried abort alone exceeds 2^-136" becomes false. Suggested text: "unretried aborts cost at least `L·n_P·2^-129`, above 2^-128 whenever `L·n_P ≥ 2`, and force the 129-bit tier (−2.17 / −1.65 bits of lift room)."
- S1 and S2 (ε_Π, 2^-136) are soundness figures and stay as they are.

### NITs

- **N1** Invariant 8 says "held once in `ProjectedL2Shape`", while D14 checks the shape's cap against A's stored copy and O-15 leaves single storage open. Write "enforced equal (D14)".
- **N2** The multi-group event (l.394) omits `(1+β)`.
- **N3** "Expected attempts ≤ 40" should read `≤ 1/p`, which is slightly above 40.
- **N4** The bound `Σ_j 2^-a_j` holds given (i). Cite Whiteout Lemma B.2 for the tiers.
- **N5** In the Heuristic paragraph, "δ_pool at the measured rather than certified rate" reads as if δ_pool were heuristic; say "past the certified range (O-14)". Add the random-oracle premise (and ChaCha12) that makes attempts independent.
- **N6** Symbols are reused:
  - `L`: levels (C3), a length (S4), `⌈log₂ L⌉` (S10), and `L_k`;
  - `p`: success probability vs the field prime (S6, O-16);
  - `t`: the Markov factor vs the clipped-energy `t` (S1).
- **N7** C3 "Each level then needs" should read "With an equal split, each level needs".
- **N8** Execution: name this as an owner exception to `docs/branches.md` "Land seams on `main` first".
- **N9** The retry conditions accepted transcripts on a witness-dependent event. That is fine in clear mode (D11); note it so `whiteout/e2e` does not reuse it unargued.
- **N10** S1: say whether, under D10, the published bound (2^-143 for the primaries, per research note 10) suffices, so that the unpublished constant is not load-bearing.
- **N11** C5 "recomputes the commitment": also the response, decomposition and fold proof of work.
- **N12** C5: note that requests below 40 bits map to tier 40 (`honest_tier`).

## 5. Verified, and how

- **Spec text.** Full current text read; word diff against `5326c9043` read.
- **`plan.rs` on `origin/dev`.**
  - Tiers, `MAX_HONEST_ABORT_BITS`, `CERTIFIED_SOUNDNESS_BITS` (2^-136.039 and 2^-136.058), `honest_tier`.
  - Fallbacks are tried only for Q64.
  - Slack computed from `mult_num` and `rho_lb_num` with Python.
- **`fold_grind.rs`.** Nonce, preview, pool-exhaustion handling.
- **`multigroup.rs:108`.** The verifier rejects a nonce at or above 4096.
- **Book.** `security.md` and `pcs-and-binding.md`: the per-query rule.
- **`integer_quotient.rs`.** The no-wrap rule `N + q'K ≤ (p−1)/2`.
- **Code names exist on `origin/dev`.** `WitnessLayout::integer_quotient_rows` (`witness.rs:1056`), `LinfSmallModulus`, `admit`, `PhysicalL2NormProofShape::{Direct, LimbGram}`, `evaluate_restricted_equality_at_point`, `eval_transpose_at_point`.
- **Packing rules.** `fold_requires_coefficient_packing` and the L∞-A requirement for packing.
- **Issue #538.** Read through `gh api`.
- **C3 numbers.** Both targets computed.
- **Accumulator figure.** `31·2^26 = 2,080,374,784`.

## 6. Not verified

- The δ_pool rates.
- That L = 7 matches any real schedule.
- The published-bound 2^-143 figure, and that the tiers satisfy Lemma B.2 (both relied on research note 10).
- The paper's eq. 195 and the Def. 10.16 checkpoint argument.
- The B/D class lemma (O-2).
