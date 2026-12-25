# Akita: projection-certified exact L2 shortness — plan (draft 3)

Status: for review, 2026-12-25. Nothing has been implemented, committed or pushed.

Evidence base
- Code: eight read-only passes over `akita` (`main` @ 08043b3a, `dev` @ e70338cd, `whiteout/e2e` @ 5658dae2,
  `codex/iterated-jl-foundation` @ 2109fa2c, `quang/akita-projection` @ de7609f4) and `jolt` `main`.
- Papers, read from opencryptology.org: Akita 2026/1983, Whiteout 2026/3534, Aerie 2026/2501,
  FastBool 2026/3264, Hachi 2026/156, Greyhound 2024/1293, LaBRADOR 2022/1341, LNP22 2022/284,
  BLNS23 2023/077, ZK toolkit 2026/1289, Osadnik 2026/721, SALSAA 2025/2124, PikkuFold 2026/1809,
  Neo/SuperNeo 2026/242, RoK and Roll 2025/1220, tensor-train projections 2026/2146, RoKoko 2026/575.
- Reports with citations: `/tmp/claude-0/s/069108245065/scratchpad/research/` (`01`–`11`).

Draft 2 differed from draft 1 where the papers corrected it (§9). Draft 3 adds the decisions taken, the
code reads of Aerie, Dovetail and the projection-certificate repositories (reports `12`–`14`), and the
state of the working branch (§0).

## 0. Decisions taken and branch state

- Base branch `dev`; opt-in selected by the schedule/config, never by the `dev-protocol` feature
  (Dovetail enables that feature, so anything gated on it would switch Dovetail's proofs).
- Working branch `quang/serene-planck-fyxx8a` in `LayerZero-Labs/akita`, cut from `dev` @ e70338cd:
  1. merge of `main` @ 08043b3a (brings the projection plan crate #518 and the golden digest test #374);
  2. port of the forward and transpose evaluators from #503, adapted to `dev` (jolt-field at dev's
     revision; `EqPolynomial::evals` in place of the `eq_evals` wrapper that #503 gets from a refactor
     `dev` lacks). 41 crate tests pass with SIMD+Rayon and with the portable backend; clippy clean.
  3. the offline parameter study, `crates/akita-sis-estimator/examples/projected_l2_study.rs`;
  4. the spec, `specs/projected-l2-norm-check.md`.
  Four local commits; not yet on the remote (the push was blocked in this session).
- `main`'s golden digest test passes on the branch: with no extension selected it still produces
  `main`'s exact commitment and proof bytes for the five pinned catalog rows.
- Whiteout's fused sumcheck itself is not ported: it is shaped for the Σ-tail (two groups, secret-pool
  worker). What carries over is the projection crate, the fused identity, and the slab-streamed
  transpose (`PreparedTranspose::eval_slab`).

---

## 0a. Phase 0 result: the parameter study

Coarse model, real Euclidean estimator at the production target, beam search over level shapes; bytes
good to about 15%; no commitment time, verifier time, chunking, packing or grinding.

| Case | Catalog today | Model, new mode |
|---|---|---|
| 128-bit dense, 2^26 | 77,707 B; 36.2M next-witness cells over 6 folds; root 31.0M | about 72–73 kB; 5.3–5.5M cells; root about 3.5M |
| 128-bit one-hot, 2^30 | 76,321 B; about 26M cells; root 21.2M | about 69–70 kB; 6.2–8.0M cells; root 4.8M |
| 64-bit dense, 2^26 | 75,062 B; 25.7M cells | no schedule with today's 16-bit root digits; 64–66 kB only with 4-bit root digits |

What it shows:

- **Prover side: large and robust.** Next-witness cells fall four- to seven-fold (nine-fold at the dense
  root), and each level runs one or two sumchecks of degree ≤ 3 in place of up to four of degree ≤ 5.
- **Proof size: small.** 5–9% in the model, inside its error. The terminal level is about 70% of the
  proof and does not change. Levels drop from about 27.5 kB to about 17 kB in total.
- **Shape of the 128-bit dense schedule** (provable Markov margin 2):
  root keeps `z` whole (entries to about 2^25) with `t̂`, `ê` at basis 2^24 (6 digits, not 43), A at ring
  256 rank 3, B and D at rank 8–9; later levels alternate between a whole `z` and a `z` re-split into
  2–3 digits to reset the energy. So the two-stage form is the general case; stage A is present on about
  half the levels.
- **Collision bounds reach 2^78** at the dense root, near the Euclidean table's 2^84 ceiling.
- **64-bit root does not fit one 160-output projection** at today's root digits, as predicted. It needs
  segmented or per-plane projections, or the root stays on the range proof.
- **Verifier adds 7–11 projection contractions per proof.** Not priced yet; needs the small-domain radix
  rebalancing and a verifier term in the planner objective.

Measured projection costs on this session's 4-core x86 machine (128-bit field, 160 outputs, 2^-129 tier):

| Domain | Image bytes | Prover forward | Verifier point evaluation | Full transpose table |
|---|---|---|---|---|
| 2^22, 24-bit entries | 909 | 24 ms | 0.87 ms | 150 ms |
| 2^20, 12-bit | 646 | 11 ms | 0.59 ms | 49 ms |
| 2^18, 10-bit | 585 | 6 ms | 0.55 ms | 47 ms |
| 2^14, 6-bit | 464 | 6 ms | 0.59 ms | 34 ms |
| 2^12, 6-bit | 403 | 0.3 ms | 0.26 ms | 0.6 ms |

So 7–11 projections cost the verifier about 5–8 ms before any radix rebalancing; the three-layer shape
costs about 0.6 ms even at 2^14, which is the case rebalancing fixes.

Gate: passed for prover cost on the 128-bit field; proof size is roughly neutral, not a win.

## 1. What exists today

| Piece | Where | State |
|---|---|---|
| Exact `Σ z²` on the un-hatted response, bound to the committed `ẑ` cells in stage 2, Euclidean SIS pricing for A | `main` and `dev` (PR #369); Akita paper §2.8, §6.2 | Only for one unchunked recursive response at level ≥ 3 or the terminal. **Keeps the digit range proof**: no-wrap is `max{U_dir, S_max} < q` from the digit ranges (paper Lemma 6.3). Never used at folds 0–2 in the catalog. |
| L2 for `t̂`, `ê` | — | Does not exist. B and D are L∞-priced at diameter `b − 1` (paper Table 3). |
| Structured projection: tensor train of ternary cores, 160 outputs, soundness 2^-136, moment-certified completeness tiers 2^-40 … 2^-129 | Plan, sampler, codec on `main` (#518); evaluators in open PR #503 and on Whiteout; absent on `dev`. Theorem: Whiteout Thm 2.10, from Aerie Thm 5.1. | No consumer outside Whiteout. |
| Projection + exact L2 in one degree-3 sumcheck, `S_z + ⟨γ, y_Π⟩ = Σ Z(Z + Πᵀγ) + …` | Whiteout §4.4 eq. (7), on the public Σ-response in the tail | Clear only. SIS priced from the exact cap (`8Γ√H_z`). |
| Masked projections + four-square slack | Whiteout §6.4 and Appendix C (Aerie's ZK aggregate inside the masked prefix); code in `a16z/aerie` branch `whiteout/e2e` | Specified, proved, benchmarked on paper. That repository is outside this session's access. Akita's own masked folds still use L∞ range rows and reject L2 at admission. |
| September two-stage design | `codex/iterated-jl-foundation`, `specs/iterated-jl-shortness.md` | Spec plus ~9.5k lines of dense-projection plumbing; never wired into a fold. Its statement of what to prove is right; its projection machinery is superseded. |

## 2. What must be bounded

Confirmed against the Akita paper (Def. 10.22, Lemma 10.23, Cor. 10.35, Remark 10.24, Lemma 7.1, Lemma 4.3).

| Object | Bound needed | Consumer | Radius |
|---|---|---|---|
| `z`, un-hatted, chunk-aggregated, per group | yes | A | squared `64·Γ²·S_max`, Γ = challenge operator norm (Cor. 10.35(ii)) |
| `t̂` | yes | B | today L∞ diameter `b − 1`; Euclidean `4·C_T` is **new analysis** (Greyhound Lemma 2.11 has that form) |
| `ê` | yes | D | same, `4·C_E` |
| compression digits | yes, exact `{−1,0}` | F/H | unchanged |
| `ẑ` | **no** | — | No lemma takes its bound as a hypothesis; it need not be canonical. Today its range serves only to bound `z = Gẑ` and to give no-wrap. |
| quotient digits | no | — | The lift is sound "for any choice of quotients" (Lemma 7.1). |
| alignment, padding | no, except padding that is an input column of F/H | — | |

Per-coordinate smallness is used by the paper's proof in exactly two places: the `{−1,0}` predicate, and the
integer lift of the norm identity (Lemma 10.42). The second is what the projection replaces.

New proof obligations for the spec:

1. A replacement no-wrap premise for Lemma 10.42 from the projection theorem.
2. The projection as a new transition with a non-empty bad set in the soundness budget. Two readings
   disagree on whether its 2^-136 is multiplied by the query bound (Akita budget (195)) or handled by the
   bad-seed-fraction argument (Aerie Lemma C.2, zero PoW bits on the seed). The spec must settle this.
3. The extracted witness must be independent of the projection coins (PikkuFold needs a second
   extraction for this). In Akita's proof the seed would join the checkpoint stage.
4. Euclidean pricing of B and D, and of frozen commitments: "a collision norm is a property of the level
   that scans a segment, not of the level that commits it" (Remark 10.24), so a root or setup commitment
   later scanned under L2 needs B priced for the Euclidean radius when it is formed.
5. L2 for root, multi-group, setup-group and chunked responses, all outside the paper's proven family.
   Chunking costs a factor `N_chunk` by triangle inequality today (Thm 11.2).

## 3. Protocol (clear mode)

A per-level shortness mode `ProjectedL2`, selected by the schedule, beside the existing `Linf` and legacy
`L2` routes. A level in this mode has no digit-range proof.

Next witness: `W = [ẑ | ê | t̂ | quotient digits | compression digits | alignment | pad]`.

1. Unchanged: nonce, fold challenges, compute `z`, build `W`, bind the successor commitment.
2. **New:** derive 256-bit projection seeds from the transcript, after the binding.
3. **New:** send in clear the projection images and the exact integers `S_Z`, `S_E`, `S_T`. Verifier checks
   each `S ≤ C`, read as a canonical integer below the base prime, and the image bounds from the plan.
4. Ring-switch challenges as today.
5. **Stage A — response norm.** Degree-2 sumcheck over the `z` domain, Whiteout's fused form on the
   virtual aggregated response:
   `S_Z + ⟨λ_Z, y_Z⟩ = Σ_u Z(u)·(Z(u) + (Π_Zᵀλ_Z)(u))`. Output: one virtual claim `Z̃(r_A)`.
6. **Stage B — relations.** One degree-3 sumcheck over the `W` domain:

   ```
   W·K_rel + W·K_open + compression relation                      (existing)
   + η · W · K_virt(·; r_A)                                       (existing: Z̃(r_A) through the ẑ cells)
   + ρ_E · χ_E · W²  +  ρ_T · χ_T · W²                            (new: exact ‖ê‖², ‖t̂‖²)
   + ρ_bin · χ_bin · W(W+1)                                       (changed: plain sum, no equality point)
   + ρ_Π · W · (Π_Wᵀλ_W)                                          (new: projection of the literal W)
   input claim adds  ρ_E·S_E + ρ_T·S_T + ρ_Π·⟨λ_W, y_W⟩
   ```

   Output: the single `W̃(r_B)` opening, as today.
7. Stage 3 and the terminal level unchanged.

Design choices:

- **The stage A → stage B hand-off has a code precedent.** Aerie ends its first stage with a prover-sent
  evaluation of an uncommitted quantity and proves that evaluation later against committed data through
  the transposed linear map (`aerie-falcon/src/protocol/stage1.rs:109-125`,
  `aerie-prover/src/protocol/stage3/ring_functional.rs:28-60`). The projection weights are never pushed
  through the map.
- **The prover need not materialise `Πᵀλ` over the whole domain.** Aerie factors it by channel and expands
  the first block late (`stage1/projection_link.rs`); Akita's crate offers cache-sized slabs.
- **Two projections by default: the virtual `z` in stage A, the literal `W` in stage B.** Draft 1 proposed
  one projection over `W` and a Cauchy–Schwarz bound for `z`. That is sound, with the condition
  `(b^{2δ}−1)/(b²−1)·Σα_c²·(Q_W−1) < q`, but it is lossy and fails on the 64-bit field for any digit
  count above one. Projecting `z` itself removes the factor. The planner may drop the `z` projection when
  the condition holds, which is typical on the 128-bit field.
- **Undecomposed `z` (one digit, one chunk) removes stage A entirely:** `Z` is then a segment of `W`, its
  norm is one more `χ_Z·W²` term, and the fold has one sumcheck and one projection.
- **The `{−1,0}` predicate becomes a plain sum.** Under the `W` lift, `Σ χ_bin·W(W+1) = 0` over the
  integers forces every term to zero, so it needs no equality point (today it rides on the range point).
- **SIS is priced from the exact caps.** The projection slack is an admissibility condition only; set the
  acceptance bound as large as the lift allows.
- **The honest cap `H_W` must bound the whole table,** padding and quotient digits included: the abort
  bound degrades as `(‖W‖²/H)^r` with `r` = 27–58.
- **Per-level selection is kept,** so late levels can stay on the range proof if that is cheaper.

Cost per fold:

| | Today (basis 64) | Proposed |
|---|---|---|
| Full-witness sumchecks | 3 range sumchecks (round degrees 3, 5, 5 per the paper) + 1 at degree 3 | 1 at degree 3 |
| Extra | — | 1 at degree 2 over the `z` domain (none if `z` undecomposed) |
| Clear bytes | range transcripts | under 1 kB per projection image (Whiteout) |
| Verifier | — | one core contraction per projection: ~0.9M ternary additions, measured 3.6 ms in Whiteout and 0.6 ms in FastBool; 72k–158k coefficients at 2^10–2^14 entries after radix rebalancing |

## 4. Parameters and planner

**"Log basis" splits into per-role knobs.** Today one opening basis (4…64, limited by the range predicate's
degree `b/2`, the tree depth and the B/D diameter) sets the `ẑ` digits, the `ê` digits, the quotient
digits and the B/D norms.

| Knob | Today | Proposed |
|---|---|---|
| `z` | up to 9 digits at the opening basis | undecomposed, or few digits at a large basis |
| `ê` basis | opening basis: 22–43 digits on the 128-bit field | free |
| `t̂` basis | outer basis ≤ opening basis | free, independent of `ê` |
| quotient digits | opening basis | free; completeness only |
| next level's source | balanced digits at one basis | bounded-energy vector with mixed widths |

Planner constraints that replace the alphabet rule:

- Lift: `Q < q` per projected object (the crate's second inequality is a Booleanity artifact).
- Projection kernel: per-layer fan-in bound; 64-bit accumulator bound `1849·2^ν·|w| ≤ 2^63`, i.e.
  `|w| ≤ 2^26` at 2^26 entries and `2^28` at 2^24; domain ≤ 2^26.
- Euclidean SIS table: today ring dimension ≤ 512 and collision² ≤ 2^84; root dimensions reach 1024.
- Energy propagation: an undecomposed `z` is the next level's source.

**What L2 buys.** For `z`: removes digit round-up, the union-bound tail and κ₁→Γ. For `t̂`/`ê` at equal
basis: slightly worse (128-bit dense root `t̂` at basis 8 goes from rank 1 to 2), because Euclidean pricing
is energy-dependent; the gain is basis freedom. RoKoko runs base-2^16 digits at a 50-bit modulus.

**Proof size is not automatically better.** Osadnik's L2 variant of LatticeFold+ reports none
(110–175 kB against about 100 kB); its gain is prover time. The Akita paper has no byte breakdown, so
the "terminal ≈ 65%" figure is this investigation's estimate. Phase 0 must produce the number.

**Example** (128-bit dense root, 2^26, table lookups only): `Z` 18.9M → 2.1M coordinates, `t̂` 11.3M → 2.1M
at basis 2^16, with B rank 1 → about 3–6.

**Completeness.**
- `z`: the paper already proves a cap for filtered challenges (Lemma K.7, Cor. K.10, Markov), but it is
  loose (about 319 against 75 at ring dimension 64). A Galois-stability argument would give
  `E‖c·s‖² = E‖c‖²·‖s‖²` exactly for the filtered families; this is unchecked.
- An undecomposed `z` is capped by the enforced bound, which removes the digit-carry problem of App. K.4.
- `ê`, `t̂`: deterministic cap `n·(b/2)²`, as SALSAA and RoKoko use.
- Projection abort: the 2^-129 tier needs no retry and costs 2.2 bits of lift slack.

**Fields.**
- 128-bit: lift never binds (`H ≲ 2^107` in code); the Euclidean table binds first.
- 64-bit: `H ≲ 2^49–2^51` at 160 outputs. Challenges and λ live in the quadratic extension; vectors,
  norms and lifts stay over the base prime. Suffix levels commit a subfield projection of the witness.
- 32-bit: out of scope, stays L∞.

## 5. Projection crate: work before it can carry this

Certificate status (report `13`, exact reproduction):

- All seven pinned `(e, rho_lb_num, hash)` triples in `plan.rs` are the output of `fastbool-params` under
  the clipped-energy scalar `K = 681/1250, t = 2.5123`. That bound is named in `fast-bool/docs/params.md`
  and `fastbool-params/src/model.rs` but is not stated or proved in either repository, on any branch, or in
  the bundled PDF. The paper and the Lean development prove `K = 21/40, t = 3` with a collapse term.
- Under the proved bound, at the pinned exponents (rigorous enclosures, bits):

  | Shape | Bits | Re-pin | Cost in `log2(Q/H)` |
  |---|---|---|---|
  | 4×(43,43,40) | 143.15–143.21 | holds at 767 | none |
  | 4×(43,40) | 143.25–143.30 | holds at 476 | none |
  | 4×(64,64) | 121.9–123.2 | 595 → 590 | +0.22 |
  | 4×(56,56,56) | 122.8–124.1 | 884 → 877 | +0.31 |
  | 2×(128,128) | 122.9–124.2 | 641 → 636 | +0.22 |
  | 1×(384,384) | 92.5–95.6 | 727 → 720 | +0.31 |
  | 1×(512,512) | 75.0–79.7 | 750 → 743 | +0.31 |

  This shows the proved bound does not certify the five fallbacks as pinned, not that they are unsound.
- The 128-bit field only ever selects the two primary shapes, so it is covered today. The 64-bit field is
  covered only when a primary shape is selected.
- Alternative to re-pinning: the published proof with scalar `(2.5123, 681/1250)` plus the collapse term
  would certify the fallbacks as pinned; it needs one new scalar lemma (float-checked only).
- No Lean theorem covers any Akita shape (Lean has 4×(43,43,43,43,40) for n = 2^20–2^34 and Aerie's
  shapes). No certificate file is shipped for any of the seven. (384,384) and (512,512) came from a
  certifier patched past upstream's width limit. `plan/certificate.rs` rechecks only grid arithmetic.
- All 35 completeness tiers are exactly valid and minimal; the only honest hypothesis is `‖w‖² ≤ H`.
- No certificate of any kind exists for a masked projection.
- SHAKE128 + ChaCha12 seed expansion is outside every theorem; state the model as random oracle / ideal
  cipher.

Work items:

- Re-pin the five fallbacks or get the clipped-energy proof written; correct the doc claims at
  `lib.rs:20` and `plan.rs:24-26,172,192`.
- Ship an exact-rational tail checker (a 250-line dependency-free one is in the scratchpad,
  `certs/tail.py`, `certs/repin.py`).
- A norm identity needs only `Q < q` plus the two lemma conditions; `2^ν·Q < (q−Q)²` is Booleanity-only
  and check 5 serves only the unproved route. Dropping them widens the admissible range slightly.
- Rebalance the 128-bit radices for small domains (no new certificate).
- Wider inputs if the planner needs entries above the accumulator bound.
- LaBRADOR's own projection constants are reported refuted (2026/2898, via a reader comment, unverified);
  PikkuFold Thm 2 gives certified dense constants (27.37, 343.2, 126), usable for vectors under ~2^11.

## 6. Zero knowledge (masked folds)

- **Code precedent:** `a16z/aerie` `whiteout/e2e`. It has its own projection (shared terminal core), not
  Akita's crate. Reusable mechanics: the attempt loop on a cloned transcript checkpoint so failed attempts
  leave no trace, the Gaussian mask and bimodal rejection (`aerie-prover/.../projection/masked.rs`), the
  in-argument `β² = 1` rows, and a 40-line four-square search (`aerie-falcon-witness/src/direct.rs:337-375`).
  Not reusable as-is: the shift bounds, σ and caps are hard-coded with no script, spec or Lean proof, the
  sampler and the four-square search are variable-time, and the lift has about 1–2 bits of headroom on the
  64-bit field.
- **Template:** Whiteout Appendix C. Commit a Gaussian mask and a sign before the seed; reveal
  `y = w + β·Π(S)` after bimodal rejection; prove `β² = 1` and the masking relation inside the argument;
  slack as four squares committed inside the projected vector, identity `Σ χ·W² + slack = C` with public `C`.
  Lemma C.2 / Thm C.4: no soundness loss, one extra threshold condition, proved for the shared-terminal
  shape only.
- **Not one-shot:** an attempt loop with a fresh mask commitment per attempt, failures hidden, 1.04–1.42
  expected attempts. No paper has a rejection-free variant.
- **Must stay one-shot:** the fold response cap and the slack. Whiteout proves only an L∞ Hoeffding lemma
  (Lemma 4.1); an L2 one-shot lemma is new work.
- **Constraint:** masked folds may reveal no norm or projection of hidden data (Whiteout Def. 3.2 (C2)).
- **Lift cost:** about 5 bits (inferred from Aerie's two profiles); free on 128-bit, binding on 64-bit.
  For 64-bit the alternative is to commit the unmasked image in bits after the seed and prove the bits
  exactly, which is one-shot but needs a new mid-fold commitment site.
- **Immediate, no ZK work:** clear `ProjectedL2` levels after the cut, in Whiteout's completion opening
  (69.8 of 106.7 KiB).
- Draft 1's option of handing a hidden image to the Σ-protocol tail is unsupported: the tail gives only a
  weak opening.

## 7. Phases

**Phase 0 — spec and parameter study.**
- Spec `specs/projected-l2-norm-check.md` from `specs/TEMPLATE.md`, covering the five obligations of §2.
- Offline: Euclidean table cells for dimensions 1024/2048 and buckets past 2^84; a paper planner over
  128-bit dense 2^26, one-hot 2^30 and 64-bit dense 2^26 reporting proof bytes, witness lengths, ranks,
  prover sumcheck work and verifier projection work.
- **Gate:** continue only if the numbers beat the current catalog rows.

**Phase 1 — projection plumbing.** Land PR #503's evaluators on the base branch; benchmarks; §5 items.

**Phase 2 — protocol core:** clear, 128-bit, one recursive evaluation-trace level, one group, one chunk.
- `akita-params`: level shortness mode; B/D route enums; `4·C` formulas; audit; SIS occurrences.
- `akita-types` / `akita-transcript`: appended proof variants, sites, grinding sites, sumcheck tag.
- Prover and verifier: stage A with projection, stage B terms, forward projection, transpose evaluation.
- Tests: end-to-end on a hand-built schedule; rejection of an over-cap norm, a tampered image, and a
  wrapped-norm witness; legacy golden digests and existing `.aks` artifacts unchanged.

**Phase 3 — parameters and planner.** Per-role bases, undecomposed `z`, mixed-width storage and commit
kernels, energy propagation, completeness policy, cost model with verifier work, new schedule families.

**Phase 4 — coverage.** Chunked and multi-group responses, precommitted and setup groups, packing and
quotient lift, i.e. the root fold, and frozen-commitment pricing.

**Phase 5 — 64-bit field.**

**Phase 6 — masked folds** per §6, with its own spec.

**Phase 7 — jolt.** Pin bump, opt-in in `configs.rs`, regenerate six catalogs, update the root-fold kernel
in `trace_onehot/`, fix `runtime_chunking.rs`, re-check `fibonacci_ring_512`, docs.

## 7a. Consumers

- **jolt** (fp128 only, pins 13 crates, own root-fold kernel): phase 7 above.
- **Dovetail** (`a16z/dovetail`, pins `dev` @ e70338cd with `dev-protocol`, field 2^64−59): ordinary root,
  L∞ at the root and folds 1–2 in all 27 schedules, so the new mode would apply from the root. Its
  admission code reads the L∞ bound, opening basis and fold digit count and would refuse a projected-L2
  level; its catalog builder forces the root through L∞ sizing calls and would need public Euclidean
  equivalents. Its paper's Lemmas D.16/D.17 assume infinity-norm SIS over the small modulus. Expected
  gain at 32,768 signatures: root next witness 36M cells → about 8.6M (estimate); bytes limited because
  its terminal (about 47.6 of 75 kB) is already L2. It already absorbs a 2^-40 projection abort by seed
  retry inside the grinding nonce, a usable pattern for completeness here.

## 8. Decisions needed

1. **First milestone.** Recommended: clear, 128-bit, through phase 4.
2. **Projection certificates.** Re-pin the three under-136-bit fallback shapes here under the published
   theorem, or rely on the clipped-energy bound once it is written up (see report `13`).
3. **How the sync and the #503 port reach `dev`.** The working branch carries a `main` merge and an
   adapted copy of #503. `docs/branches.md` wants the sync as its own merge-commit PR.

## 9. Changes from draft 1

- `z` gets its own projection in stage A by default; the single-`W` projection is the special case.
- Completeness for filtered challenges is already proved in the paper (loosely); it was listed as open.
- The sumcheck-to-integer step is written in the paper but depends on digit ranges.
- Frozen-commitment pricing and the soundness-budget entry for the projection were missing.
- Euclidean B/D pricing is new analysis, not Akita's existing form.
- Four squares come from Aerie; LNP22 uses a binary slack. Whiteout App. C already specifies masked
  projections with four-square slack.
- The masked projection is an attempt loop, not one-shot.
- Proof-size gains are a hypothesis; the nearest prior art shows none.
- Input limit corrected to 2^26–2^28; range-tree degrees corrected to 3, 5, 5.
- The `{−1,0}` predicate becomes a plain sum.

## 10. Risks

- B/D and next-level A rank growth may eat the witness savings on some shapes.
- The 64-bit lift budget may force per-plane sums or wide projection shapes.
- The projection certificates for the shapes in use have no published or machine-checked proof.
- Stage 1 transport is shared with the binary root on `dev`.
- Appended enum tags differ across `dev`, `main` and Whiteout; the Euclidean table digest must not perturb
  existing catalogs.
- Whiteout rewrites the same stage files.
- This area has five recorded norm under-pricing fixes.
