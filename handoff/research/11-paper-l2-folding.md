# 11 — ℓ2 norm checks in folding schemes: 2026/721, SALSAA, PikkuFold, Neo/SuperNeo (+ RoKoko)

Read from the opencryptology.org copies (PDF + `pdftotext -layout`), 2026-12-25. Page numbers are PDF pages.
Sources:

- **[721]** Osadnik, "Improving LatticeFold+ with ℓ2-norm Checks", 2026/721 (13 pp) — read in full.
- **[SAL]** SALSAA, 2025/2124 (48 pp) — §2, §3.1–3.3, §4.2, §4.4, §4.5 (start), §5.1–5.2, §7.3, §8, App. A remark.
- **[PF]** PikkuFold, 2026/1809 (57 pp) — §1, §2.1, §2.6, §3 (all), §4 statement + remarks, §5.2, §6, §7.1, App. A (start).
- **[Neo]** Neo and SuperNeo, 2026/242 (60 pp) — §1 (problem 3, related work), §2.4, §4 defs, §6, §7.2–7.5, §8, App. B.2–B.4, B.6.
- **[RoKoko]** 2026/575 — *not on my list*; fetched from the same site because [SAL] §1.4 and a reader comment point to it
  and it is the only paper of this family with committed (gadget-decomposed) commitments. Skimmed §1–2, §3 defs, §6 (Π^fold-split), §9.
  File: `/tmp/claude-0/s/069108245065/scratchpad/papers/oc/p-2026-575/paper.{pdf,txt}`.
- LaBRADOR 2022/1341 §5.3 consulted for one passage only (digit norms).

Tags: **[quote]** verbatim (modulo pdftotext glyph damage), **[inferred]** my reading / derivation, not stated in the paper.

---

## 1. Per paper: what is checked, how wrap is excluded, what the theorem needs, norm growth

### 1.1 [721] Improving LatticeFold+ with ℓ2-norm checks

**Object and norm.** The ℓ2 norm of each *pre-fold* witness `w_j` of the committed linear relation `Ξ^lin_β`
(`A w = y`, `r^T M_i w = v_i`, `‖w‖ ≤ β`; §3.2, p.4). Both approximate and exact.

**Approximate step (projection), §4.3 p.8 "RoK Π^proj-KLNO25".** Block projection `I_{m/b} ⊗ Π`, `Π ← C^{256×b}`,
`b = 256·L`. Image `v` is **committed** (new `Ξ^lin` instance), not sent. Consistency is a sumcheck claim
`Σ_b MLE[c_1(I ⊗ Π)](b)·MLE[w_j](b) = t_j mod q` (p.8). JL statement used (Lemma 1, p.7) [quote]:
"for every vector w ∈ Z^d such that ‖w‖₂ ≤ q/125, we have √30‖w‖₂ < ‖Πw mod q‖₂ < √337‖w‖₂ … except with
probability 2^-128 over the choice Π ← C^{256×d}" (C: Pr[0]=1/2, Pr[±1]=1/4). These are the LaBRADOR heuristic
constants (see [PF] Remark 2, §1.3 below).

**Exact step, §4.4 p.9 "RoK Π^exact-KLOT25".** [quote] "‖w‖₂² = ct(⟨w, w̄⟩) where w̄ is the coordinate-wise complex
conjugate of w … conjugation corresponds to the automorphism X ↦ −X^{N−1}." Prover sends `u_j = ⟨w_j, w̄_j⟩`; verifier
checks `ct(u_j) ≤ β²`; sumcheck `Σ_b MLE[w](b)·MLE[w̄](b) = u_j mod q`, ending in two evaluation claims
(`MLE[w_j](r*)`, `MLE[w̄_j](r*)`).

**Wrap exclusion.** By the projection: [quote, p.9] "since ‖w‖₂² is already known to be small (i.e. less than α²β²),
the equality above holds over the integers (i.e. without mod q) for a sufficiently large modulus." [quote, p.10]
"The aforementioned reduction ensures that … the extracted witness has exactly the same norm as the original witness,
provided that the extracted witness is already guaranteed to be shortish."

**Why the image is not folded** (p.2, repeated p.8) [quote]: "we append an image relation (for the projected witness)
but we do not fold that image relation in the random-combination step. The reason is extraction. Random combination
introduces slack … If the image relation were folded as well, its extracted witness would also carry slack and would
no longer be a clean certificate for norm control of the original witness."

**Soundness theorem.** None. [quote, p.3] "we do not provide formal security proofs as they follow verbatim from the
similar proofs in [BC25b,KLOT25]."

**Chain and growth** (p.10): `(Ξ_β)^L —exact→ —proj→ (Ξ_β′)^L —hom+comb→ (Ξ_β″)² —decomp→ (Ξ_β‴)⁴`,
"β < β′ < β″ > β‴ … we can ensure that β‴ ≤ β". Extraction (reverse): decomposition grows the norm, combination gives a
relaxed witness, projection makes it "shortish", exact makes it "short". Net per-fold extracted growth: **none**
(original ℓ2 bound restored). Cost: accumulator becomes **4** instances (2 folded + 2 for the un-folded projection image).

**Objects needing bounds.** The witnesses `w_j` (un-decomposed), the projection image `v` (must be un-relaxed). The
decomposition halves `w = w_0 + ρ w_1` are new instances whose norm is checked in the *next* fold.

### 1.2 [SAL] SALSAA

**Object and norm.** Exact *canonical-embedding* ℓ2 norm of each column of the committed witness `W ∈ R^{m×r}` (norm of
a matrix = max over columns; §3.1 p.8, §5.1 p.28).

**Identity** (§2.1 p.5–6; Fig. 4, Lemma 4.8 p.17). Prover sends `t_i = ⟨w_i, w̄_i⟩ ∈ R_q` per column; verifier checks
`Trace(t_i) ≤ β²`; sumcheck claim `Σ_z (MLE[W] ⊙ MLE[W̄])(z) = t mod q`. `Trace(x)` is "the balanced representative …
comparisons such as Trace(x) ≤ β² are over Z" (p.8). Conjugate claim `MLE[W̄](r)` is turned into `MLE[W](r̄)`.

**Wrap exclusion: a prior relaxed bound + field-size condition, no projection inside the norm check.**
Setting 3.4 (p.10) [quote]: "the norm bounds satisfy 0 < β ≤ β′ and 4β′² < q, and the residue field is superpolynomial,
q^e = ω(poly(λ))." Lemma 4.8 (p.17) [quote]: "is knowledge sound with knowledge error κ = 0 for
Ξ^lin_{…,β} ← Ξ^sum_{…,β′}"; proof: the identity "also holds without mod q since Trace(Σ_j w_{j,i}·w̄_{j,i}) = ‖w_i‖²_{σ,2}
≤ β′² < q/2 by Setting 3.4, using the norm bound ‖W‖_{σ,2} ≤ β′ of the extracted witness."
The prior bound `β′` comes from the rest of the chain: the last witness is sent in clear, decomposition/split extraction
multiplies the bound by known factors, and `Π^⊗RP` (structured block projection, image committed and joined) removes
the fold's relaxation. Table 1 (p.28):

| RoK | correctness | extraction |
|---|---|---|
| `Π^fold` | `Ξ_{m,r,β} → Ξ_{m,rγβ}` | `Ξ_{m,r,β′} ← Ξ_{m,β′}` |
| `Π^b-decomp` | `Ξ_{r,β} → Ξ_{rℓ, ½√m·√(f̂φ)·b}` | `Ξ_{r,(b^ℓ−1)/(b−1)·β′} ← Ξ_{rℓ,β′}` |
| `Π^⊗RP` | `Ξ_{…,r,β} → Ξ_{…,r,β} × Ξ_{…,1,β̂}`, `β̂ = m_rp·β` | `Ξ_{…,r,β̃′} ← Ξ_{…,r,β′,ϱ} × Ξ_{…,1,β″}` |
| `Π^norm+` | `Ξ_{n̂,n,r,β} → Ξ_{n+1,n+1,r,β}` | `Ξ_{n̂,n,r,β} ← Ξ_{n+1,n+1,r,β′}` |

**Composition** (§5.2 p.29): `Π^norm+ → Π^b-decomp → Π^split → Π^⊗RP → Π^fold → Π^join → Π^batch+`, i.e. the exact norm is
taken on the **un-decomposed** running witness, *then* it is decomposed. [quote, p.29] "It preserves the norm of the
running witness without inflation, avoids increasing the witness width r, and only increases n by 1".
Folding scheme (§7.3 p.36–37): `Π^norm+ → Π^⊗RP → Π^fold → Π^join → Π^batch+ → Π^b-decomp`; `Π^norm+` "serves as a
'checkpoint' to ensure that the witness norm is bounded by β in the extraction direction"; after fold+join the norm is
`max(β̂, (r_acc+r)γβ)` and `ℓ` is chosen so decomposition returns to `β`.

**What the theorem needs.** Corollary 4.9 (p.18) [quote]: knowledge sound "with knowledge-error κ = (n̂ − n + 2(rφ/e + 2µ))/q^e
for Ξ^{lin-⊗}_{…,β} ∪ Ξ^sis_{n_com,2^µ,2β′} ← Ξ^{lin-⊗}_{…,β′}". Note the **SIS term at 2β′** (the *shortish* bound): it comes
from the sumcheck extractor (Lemma 4.4 proof, p.13), which obtains two accepting transcripts with witnesses `W, W′` each
only known to satisfy `β′`; "If W′ ≠ W, then any non-zero column of W′ − W is a solution w to Fw = 0". So in a RoK-chain
proof SIS must be hard at every norm that appears in extraction: Cor. 7.7 (p.37) "params := {(n_com, m, β_i)}_i be the
set of all possible parameters for Ξ^sis in the extraction direction of any RoK in the composition"; §8.2 (p.39) "accounting
for the norm growth during the extraction process".

**Growth per round.** Exact norm restored each round (`β ← β′`). Digits get only the deterministic honest bound
`½·b·√(m f̂ φ)` (correctness) and whatever `β′` extraction supplies; they are never range-checked.

**Embedding.** `‖x‖²_{σ,2} = Trace(⟨x, x̄⟩)`; Lemma 4.11 (p.18): for power-of-two `f`, `⟨cf(w), cf(v)⟩ = Trace(w̄·v)/φ`. SIS
(Def. 3.5, p.10) is stated in the coefficient norm. §6 (p.31): results relying on Lemma 4.11 are "restrict[ed] to
power-of-two cyclotomic rings … relies on the orthogonality of the power basis under the Hermitian trace form".

### 1.3 [PF] PikkuFold

**Object and norm.** Coefficient ℓ2 norm (Def. 5, p.6: "the undecorated norm is always the coefficient ℓ2-norm") of the
concatenated **fresh inputs** `w_all`, **approximate only**. The accumulator gets no norm check (Cyclo's additive-growth
trick: the accumulator is not multiplied by a challenge).

**Mechanism** (Fig. 2 p.18). Layered random projection `M = (I ⊗ M_{d−1})···(I ⊗ M_0)`; prover sends in clear
`v_tr = Tr(M·w_all) = P·coeff(w_all) mod q`; verifier checks `‖v_tr‖ ≤ ω`. Consistency: µ random points
`c_i ∈ Z_q^{log N_d}`, `(v_btd)_i = ⟨ĉ_i, v_proj⟩`, `Tr((v_btd)_i) = ⟨v_tr, ĉ_i⟩`, and sumcheck claims
`SC^proj_i: Σ_{b_1..b_d} LMLE[M](c_i, b_1,…,b_d)·MLE[w_all](b_d) = (v_btd)_i` — the layer boundaries are extra sumcheck
variables so the verifier evaluates each layer separately "and never materialises their product" (p.14). All claims
(projection + evaluation claims of different arity, padded by `Π(1−x_j)`) go into **one** ring sumcheck, leaving one
evaluation point (p.15, p.21).

**Wrap exclusion: the modular JL lower tail.** Def. 16 item 2 (p.11) [quote]: "For every integer q ≥ 2, every
0 < θ ≤ q/b(κ), and every w ∈ [±q/2]^m satisfying ‖w‖ ≥ θ, Pr[‖Jw mod q‖ ≤ α_rp(κ)θ] ≤ κ. The parameter b(κ) is the
wrap-around margin." Lemma 9 (p.15), layered version: for every `θ` with `θ·Π_{j<i} ℓ_j ≤ q/b_i` for every layer `i`, and
every `w ∈ [±q/2]^{r_0 m_0}` with `‖w‖ ≥ θ`: `Pr[‖Pw mod q‖ ≤ θ·Π ℓ_i] ≤ Σ r_i κ_i` (union bound over blocks *and* layers:
"setting κ_i := κ/(d r_i)").

**Theorem 1** (p.18–19) [quote, parameters]: `ω := √k·β_in·Π_j u_j`, `β′_in := ω / Π_j ℓ_j`, "Assume the modular projection
conditions β′_in·Π_{h<j} ℓ_h ≤ q/b_j for every j"; `β_out := β_acc + kΓ_C β_in`, `β′_acc := β′_out + kΓ_C β′_in`;
`β_sis := max{8Γ_C β′_out, 2β_bind ρ_bind}`, `β_bind := (k+1)β′_out(2Γ_C)^k`. Correct with error `κ_proj`; knowledge sound
for `(Ξ_{β′_in})^k × Ξ_{β′_acc} ∪ Ξ^SIS_{β_sis} ← Ξ_{β′_out}` with error
`k/|C| + kε_C + κ_proj + (log₂N_d/q)^µ + 1/q^e + (2Σν_j + 1)/q^a`.

**Proof structure that matters for us** (p.20–22). The fold extractor yields `w*_i := Δ_i^{-1} a_i mod q` — [quote, p.13]
"‖Δ^{-1}‖_op has no useful bound". Stage "Binding two independent extractions": run the extraction twice; either a SIS
break of norm `8Γ_C β′_out` (`x_i := a_i Δ̂_i − â_i Δ_i`) or the two runs define the same normalised vectors. Then [quote,
p.21] "The second transcript challenges are independent verifier coins with respect to the first transcript, so these
normalised vectors are independent of the projection matrix, trace-batching points, subfield-batching vector,
claim-batching coefficients, and sumcheck challenges of the second extraction", and [quote, p.22] "The vector w*_all is
fixed before P is sampled, and the verifier accepted only if ‖v_tr‖ ≤ ω. The modular lower-bound part of Lemma 9,
applied with threshold β′_in, now gives ‖w*_all‖ ≤ β′_in".

**Growth.** Extracted fresh norm `β′_in = √k·β_in·Π(u_j/ℓ_j)` (projection slack, multiplicative, per input only);
accumulator additive: `β′_t = β′_reset + t·kΓ_C·β′_in` (§7.1 p.43). Remark 3 (p.23) / App. A (p.52–53): [WF26] lets
`β_sis` be replaced "with the smaller bound 6Γ_C β′_out", at the price of "rewinding the prover with fixed folding
challenges z" and "a more involved statistical argument".

**Periodic exact reset** (§7.1 p.43–44): `Ξ_{β_cap} —Π^norm→ Ξ_{β_cap} —Π^dec→ (Ξ_{β_dig})^K —Π^fold→ Ξ_{KΓ_C β_dig}`:
SALSAA's exact norm on the **un-decomposed** accumulator, then centred base-`b` digits `w = Σ b^j w_j`, each digit a fresh
instance under the same key (`y_j := F w_j`, `y = Σ b^j y_j`), whose norm is then certified only by the projection of the
next fold.

**Certified ternary JL (§4, Theorem 2, p.26–27)** [quote]: χ on {−1,0,1} with Pr[0]=1/2, Pr[±1]=1/4; `J ∈ {−1,0,1}^{2λ×m}`
i.i.d.; "Pr[|⟨w,u_j⟩| > γ₁‖w‖] ≤ 2^{-(λ+1)}/(2λ)", "Pr[‖Jw‖² > β‖w‖²] ≤ 2^{-(λ+1)}", "Pr[‖Jw‖² ≤ α‖w‖²] ≤ 2^{-(λ+1)}",
"Moreover, for every integer q ≥ 2, every 0 < θ ≤ q/b, and every w ∈ [±q/2]^m satisfying ‖w‖ ≥ θ,
Pr[‖Jw mod q‖ ≤ √α·θ] ≤ 2^{-λ}." Table 1 (p.27), note α, β are **squared-norm** ratios:

| λ | rows 2λ | γ₁ | α | β | b |
|---|---|---|---|---|---|
| 64 | 128 | 6.97 | 13.53 | 171.8 | 73 |
| 96 | 192 | 8.43 | 20.45 | 257.5 | 100 |
| 128 | 256 | 9.66 | 27.37 | 343.2 | 126 |
| 192 | 384 | 11.75 | 41.21 | 514.6 | 176 |
| 256 | 512 | 13.51 | 55.05 | 686.0 | 224 |

"rounded conservatively: γ₁ and β upwards, α downwards, and b to the next integer." Remark 2 (p.11): the usual
(256, √30, √337, 125) of LaBRADOR were "chosen heuristically"; the certified values are slightly worse on all three
(27.37 < 30, 343.2 > 337, 126 > 125) — "a cost of only a few percent" (p.4). "Certified" = analytic reductions plus a
finite computation (Prop. 1 "Finite certificate", Sage notebook). Remark 4 (p.27): "For the spike w = e₁, the event
Jw = 0 already has probability 2^{-N} with N rows … our transform bound gives a positive α only once
N ln(Ψ^{-1}) > (λ+1) ln 2. Asymptotically, this requires N > 1.1623λ". Remark 5: `α(λ) ≈ 0.216λ − 0.300`, `β(λ) ~ 2.68λ`,
`b(λ) = Θ(λ)`.
[inferred] Per-layer slack at λ=128: squared ratio β/α = 12.54 (norm 3.54). Three layers: 12.54³ ≈ 2^10.9 squared — the
same order as the plan's "Q/H ≈ 2^10–2^15 at 160 outputs".

**Concrete** (§6 p.40–42): `q = 2^64 − 59` (estimates) or `2^50 − 2687` (implementation), witness coefficients uniform in
{−2^10,…,2^10} **undecomposed**, 3 layers × 256 rows, µ = 2; one fold 5.6–5.8 KB, prover 0.46–6.5 s, verifier 3.9–9.8 ms
(vs SALSAA 62–66 KB, 7.7–31.7 s, 0.42 ms). "The projections take about half of the prover time, and the sumcheck about a
quarter". [quote, p.41] "We use average-case bounds to choose the witness and honest-accumulator caps."

### 1.4 [Neo] Neo / SuperNeo

**Object and norm.** **ℓ∞**, exact, of the flattened coefficient vector `z^♭` of every committed input (`‖z^♭‖∞ < b`),
by a range polynomial in the single sumcheck (§7.3 p.30): `NC(X) := Σ_i γ^{i−1}·Π_{a=−b+1}^{b−1}(z̃_i^{♭,pad}(X) − a)`.
No projection. "ΠCCS … checks that the norms of all of the flattened witness vectors (all K + k of them) involved are
less than b."

**Wrap exclusion.** None needed: membership of each coordinate in {−b+1,…,b−1} is an algebraic set-membership statement
over the field; only `b, B = b^k < q/2` (Def. 1, p.18). Cost is degree `2b−1`, hence tiny `b` (all three parameter sets use
`b = 2`, `k = 13–14`, p.34).

**Framework** (§2.4 p.16–17; §6 p.27–28).
- Def. 17 (weak): there is an extractor producing a witness for the relaxed `R′₁ ⊇ R₁` (i), and for any uniqueness adversary
  two extractor outputs differ only with negligible probability (ii).
- Def. 18 (strong): (i) the output instances of two runs agree under `φ` (the commitments); (ii) *if* the prover's relaxed
  output witness is unique across runs, then an extractor gets a witness for the un-relaxed `R₁`.
- Theorem 12 (p.28) [quote]: "(i) Π₁ is strong (Definition 18) with respect to a function ϕ : U₂ → C and (ii) Π₂ is weak
  (Definition 17) with respect to the same function ϕ, then the sequential composition Π₂ ∘ Π₁ : R₁ → R₃ is a reduction
  of knowledge." Order: **strong first, weak second**.
- Lemma 7 (p.31): "ΠCCS : CCS(b,L)^K × CE(b,L)^k → CE(b,L)^{K+k} (CE(q/2,L)^{K+k}) is strong … for the function ϕ, which
  projects commitments". Lemma 8 (p.32): "ΠRLC : CE(b,L)^{K+k} (CE(q/2,L)^{K+k}) → CE(B,L) is weak". Theorem 13: `ΠDEC` is a
  plain RoK. [quote, p.52] "The norm bound q/2 is trivial because every coordinate of z_i^♭ ∈ F^{n_F} has norm at most
  (q−1)/2".
- §1 (p.11) lists "sum-check and random projections for the strong property, and special-sound protocols for the weak
  property".

**What the theorem needs.** Def. 22 (p.29): challenge set with expansion factor `T`, `(K+k)·T·(b−1) < B`; commitment
"homomorphic and (2B, C)-relaxed binding". §8 (p.34) [quote]: "we need the commitment scheme to be 4TB-binding … Ajtai's
commitment scheme is 4TB-binding if MSIS^∞_{n_R, 8TB} is hard." Proof of weak (p.53–54): two forks give `v₁, v₂` with
`‖v_i‖∞ < 2B`, `Δ_i ∈ C − C`, a "(2B, C)-relaxed binding collision". The bound `B` on the **fold output** is part of the
output relation `CE(B, L)`; it is re-established for the next fold by `ΠDEC` (digits) + the next `ΠCCS` range check
(`|z| ≤ Σ b^{i−1}(b−1) = b^k − 1 < B`, p.56).

**Pricing** (App. B.6 p.58–59) [quote]: `B_l2 = sqrt(n_R*d)*(8*T*B)`; `SIS.Parameters(…, length_bound=B_l2, norm=2)` — the
ℓ∞ problem is priced by its enclosing ℓ2 ball, with `T = 128` or `216` (ℓ∞ expansion factor `≤ 2φ·max‖ρ‖∞`, Theorem 5).

**Growth.** None across folds (digits `< b` → fold `< B = b^k` → `k` digits `< b`), at the cost of committing `k = 13–14`
binary digit vectors per fold.

**On ℓ2** (p.12) [quote]: "SALSAA [60] is the first lattice-based folding scheme that natively relies on ℓ2-norm
constraints rather than ℓ∞-norm constraints."

### 1.5 [RoKoko] (supplementary; closest structural relative of Akita in the ℓ2 family)

Committed folding + recursive (LaBRADOR-style, gadget-decomposed) commitments + SALSAA exact norm.
- [quote, p.9] "the prover folds the witness to Wc, whose gadget decomposition is packed together with all committed
  auxiliary data (Y_i, x_i) into a single vector ŵ … the prover computes the norm witness v = ⟨ŵ, ŵ̄⟩ whose trace is the
  squared canonical norm of ŵ: the verifier checks the bound on trace(v), and the sumcheck proves that v is the correct
  inner product, which yields an exact norm check without slack."
  So: **one exact ℓ2 norm on the packed digit vector** (digits of the fold response ‖ digits of commitments/cross-terms).
- Recomposition bound (p.12) [quote]: "cmp_{m,ℓ}(β′) := β′·(Σ_{j∈[ℓ]} b^{2j})^{1/2} … so that ‖G_ℓ y‖₂ ≤ cmp_{m,ℓ}(‖y‖₂) for
  every y ∈ R^{ℓm} by the Cauchy–Schwarz inequality." Honest digit bound: "the norm of y is at most β′ = √(φmℓ)·b/2".
  Commitment-digit bound (p.15): `β_x²[par_com] = Σ_i dcmp_{n_i,ℓ_i}(q/2)²` (deterministic).
- Wrap (p.31) [quote]: "Together with the verifier check on trace(v) and the side condition … r′·β′_w²·f̂ < q/2, we have
  ‖ŵ‖²_{σ,2} < q/2, so no wrap-around modulo q is possible; hence the equality lifts to integers". Remark 3 (p.33): for
  power-of-two rings check `ct(v) ≤ β̃²` instead, "The factor of f̂ is avoided together with the translations between the
  coefficient and canonical embeddings."
- Projection (p.8): block `I ⊗ J`; "crucially – the prover commits to the (gadget-decomposed) projection image rather than
  sending it in the clear".
- Parameters (p.46–49): `q ≈ 2^50`, φ = 128, e = 2; input ℓ∞ norm 2^31; "the committed witness consists of balanced
  base-2^16 digits"; "allow the prover to perform even more aggressive norm decomposition on the 'final level' of the
  recursive commitment. Then, a separate proof for the norm of the final level is provided (as an additional constraint
  in f_sc)." Abstract: ≈110 KB proofs, ~2.4× faster proving and ~140× faster verification than Greyhound.

---

## 2. Verdicts on D1–D5

### D1 — bound `z` un-decomposed (exact), virtualise onto unbounded `ẑ`; exact `Σw²` for `t̂`, `ê`
**Supported in spirit, not done in exactly this form by anyone.**

(a) *Exact norm of the recomposed vector, digits not exactly bounded.* Used by SALSAA (`Π^norm+ → Π^b-decomp`, Table 1 p.28:
extraction of the decomposition only recomposes, `(b^ℓ−1)/(b−1)·β′`, and the exact check sits on the recomposed witness),
by [721] (exact → … → decomp), and by PikkuFold §7.1 (`Π^norm → Π^dec`). In all three the digits are **not** range-checked;
they receive only an approximate/shortish bound that serves as the no-wrap premise. RoKoko and LaBRADOR do the opposite
(norm on the digits, bound on `Gẑ` by Cauchy–Schwarz — LaBRADOR §5.3: "This implies ‖z‖ = ‖z⁽⁰⁾ + b z⁽¹⁾‖ ≤ (1+b)β′"); Neo
does exact ℓ∞ on canonical-range digits.
Non-canonical digits: **never discussed explicitly** in any of the five. [inferred] They are harmless in every one of
these proofs because each decomposition extractor just recomposes (`w₁ := Σ b^{i−1} z_i`, Neo p.55–56; SALSAA Table 1) and uses
only a norm premise on the digits, never uniqueness of the digit representation.
Difference to note: in SALSAA/[721]/PikkuFold the digits are committed under the *same* key and the commitment decomposes
homomorphically (`y = Σ b^j y_j`), so "the recomposed vector" is itself an Ajtai-committed object. In Akita `z = Gẑ` is only
a linear image of the next-level committed vector. That exact case has no precedent in these papers; see (b).

(b) *Norm of a linear image of the committed vector.* No direct precedent in the four papers (Neo's `z^{♭,pad} = Pad·z^♭`
obtained as `ct(Emb(Trans(Pad))·z)` is formally a linear image but is the coefficient vector itself). It is nevertheless
sound by the statement PikkuFold actually proves: the modular lower tail holds for **every** `w ∈ [±q/2]^m`, and
`Π·w mod q` only has to be a claim the sumcheck can check mod q. [inferred] Take `w := lift(Gẑ* mod q)`; then
`Π w ≡ (ΠG)·ẑ* (mod q)` is linear in the committed `W`. So a projection of `Gẑ` (a `W·(GᵀΠᵀλ)` term) certifies
`‖lift(Gẑ)‖` directly, with **no** bound on `ẑ` and **no** `b^{2(δ−1)}` factor in the lift condition.

(c) *Shortness of committed commitment / cross-term digits.* [721], SALSAA, PikkuFold and Neo have none: commitments and
cross terms are sent in the clear (PikkuFold makes that its headline: "does not require any in-protocol commitments").
RoKoko: one exact ℓ2 check on `ŵ = digits(Wc) ‖ (Y_i, x_i)`, deterministic honest cap, base-2^16 digits, optional separate
norm claim for the last commitment level. LaBRADOR: one consolidated approximate ℓ2; §5.3 [quote]: "those checks only
serve to ensure that the outer and inner commitments are binding. So, when we consolidate the three checks into
‖z‖² + ‖t‖² + ‖g‖² + ‖h‖² ≤ γ² + γ₁² + γ₂² … A different approach would be to generalize R by allowing several norm checks,
which could be handled in the protocol with several parallel Johnson-Lindenstrauss projections." The plan's separate
exact `S_E`, `S_T` with one shared projection is the tighter variant of that "different approach".

### D2 — one structured projection sent in clear, tied by `W·(Πᵀλ)` in the same sumcheck; SIS from exact caps
**Supported; two conditions.**
- "Approximate projection, then exact norm, price from the exact bound" is the standard *norm-upgrading* pattern:
  [PF p.3] "Norm-upgrading techniques [LNP22, KLNO24, KLOT25] address this problem by proving the exact norm of a witness
  already known to satisfy a relaxed bound β′ ≥ β"; [SAL] Lemma 4.8; [721] §4.4; RoKoko p.4.
- Sending the image in clear and fusing its consistency claim with the other claims in one sumcheck with one terminal
  point is exactly PikkuFold Fig. 2. Fusing the exact-norm claim into the main sumcheck: [721] footnote 3 (p.10) "not
  execute the sumcheck protocol inside Π^exact, but instead also batch this sumcheck with the other sumcheck claims during
  the homogenization step"; SALSAA §8.1 (p.39) batches all sumchecks of a round ("we batch multiple sumcheck instances into a single protocol").
- Condition 1: the theorem must be the **modular** lower tail for arbitrary `w ∈ [±q/2]^m`, with a wrap margin at every
  layer of a structured projection ([PF] Def. 16.2, Lemma 9). The candidate being tested is a relaxed mod-q vector, not a
  short integer vector.
- Condition 2: "SIS priced from exact caps only" is true in a Neo-style proof (uniqueness comes from the *next* fold's
  relaxed binding at `8TB`), but **not** in a SALSAA-style RoK chain, where the sumcheck extractor needs SIS at `2β′`
  (shortish bound; Cor. 4.9). The spec's proof must not compare two candidates for `W` that are bounded only by `Q_W`.

### D3 — fold = weak, norm check = strong, relaxed binding at `8·γ·‖z‖`
**Matches Neo exactly**, including the constant: `(2B, C)`-relaxed binding ⇒ `MSIS at 8TB` (Neo p.34); PikkuFold's ℓ2 form
`‖x_i‖ ≤ 2·(2β′_out)·(2Γ_C) = 8Γ_C β′_out` (p.20, p.53). PikkuFold Remark 3 gives `6Γ_C β′_out` via [WF26] (a lead, not
verified for Akita's fold). Composition order is strong → weak; re-indexed for a recursive PCS: [norm check of `W_{L+1}`]
then [fold `L+1`]; the root fold is a bare weak reduction (relaxed PCS extraction; [SAL] p.39 on Greyhound: "allows for a
'relaxed' extraction, which is sufficient for general PCSs").

### D4 — `(1+ε)·E‖z‖²` cap, Markov + nonce retries; deterministic caps for digits
**Not in prior art; nothing warns against it.** Prior art uses either the worst-case operator-norm bound
(`β_out = β_acc + kΓ_C β_in`, [PF] Thm 1; `Ξ_β → Ξ_{rγβ}`, [SAL]; `(K+k)T(b−1) < B`, Neo — all with perfect norm
completeness) or heuristics ([PF] p.41 "We use average-case bounds to choose the witness and honest-accumulator caps").
The deterministic digit cap `n·(b/2)²` is exactly SALSAA's `½√m√(f̂φ)·b` and RoKoko's `√(φmℓ)·b/2`.
[inferred, own argument] The plan's open step ("operator-norm-filtered families have only a measured covariance") can be
closed exactly for power-of-two rings: if the challenge distribution is invariant under all Galois automorphisms
`X ↦ X^j` (true for uniform fixed-weight / fixed-composition signed families, and preserved by the filter because
`‖c‖_op = ‖c‖_{σ,∞}` is Galois-invariant — [PF] Lemma 2, p.7), then `E[c̄c]` is fixed by the whole Galois group, hence a
rational scalar equal to its constant term `E‖c‖²`. Therefore `E‖c·s‖² = ct(s̄ s·E[c̄c]) = E‖c‖²·‖s‖²` exactly, and cross terms
between independent challenges vanish because the family is closed under negation. No measurement or `1/Pr[filter]` loss
is needed. (To be checked against Akita's actual challenge families, in particular any that are not Galois-stable.)

### D5 — Euclidean pricing is energy-dependent, width-independent; win for `z`, not automatic for wide digit vectors
**Consistent.** Neo prices ℓ∞-SIS by the enclosing ℓ2 ball `√(n_R d)·8TB` with `T ∈ {128, 216}`; ℓ2-native schemes price
`8Γ_C·β` with `Γ_C ≈ 8–10` after rejection ([PF] Table 3 p.38: degree 128, 2^-128 target, γ from 31 with no rejection to
10.03 at ~64 trials). That is the plan's "κ₁ → γ" gain for `z`. For digit vectors, a deterministic cap `n(b/2)²` equals the
enclosing ball of the ℓ∞ bound, so exact-ℓ2 cannot beat an ℓ∞-specific estimate at equal basis; the gain is the basis.
Evidence the basis can grow: RoKoko runs "balanced base-2^16 digits" at `q ≈ 2^50`; PikkuFold and SALSAA commit 10–11-bit
coefficients undecomposed at 50–64-bit `q`; [721] uses `q = 2^64`, bound `B = 2^25`.

### (d) What [721] says about gains and caveats
- Prover: dominant norm-path term from `L·n·m·N·log_N β` ring additions (monomial commitments) to `L·m·256` additions,
  "reduced by a magnitude and is now independent of the witness norm bound" (p.2, p.11).
- Proof size: **no gain** — "About 110 KB for L = 5, or about 175 KB for L = 8" versus "About 100 KB … (L = 3)" (Table 1 p.11).
- Verifier: "No additional asymptotic blow-up"; heaviest step is `MLE[c₁(I ⊗ Π)](r)`, "magnitude of 1 ms".
- Modulus / norm: `L = 8, q = 2^64, N = 128, m = 2^20, B = 2^25, n = 12`, "chosen to almost match [BC25b], except for a
  smaller modulus q and a larger norm bound (because we use ℓ2 norms)" (p.11).
- Decomposition digits: unchanged (two halves); accumulator doubles to four instances.
- Caveats (p.3, §6 p.11–12): no formal proofs; "We ignored the impact of the union bound on proof soundness, i.e. we did not
  account for how many times the Johnson-Lindenstrauss lemma is applied"; "homogenization may contribute roughly 30–40% of
  prover computation"; JL constants are the heuristic ones.
- PikkuFold's later assessment of this approach (p.3): "Although Jw has a smaller dimension than w, it is still too long to
  send. The prover therefore commits to Jw … the accumulator must contain at least two commitments".

### (e) PikkuFold's certified biased-ternary modular JL — see §1.3 (Theorem 2 and table).

---

## 3. Techniques that would simplify or strengthen the plan

1. **Project the bounded linear image, not the literal `W`** (from D1(b)). One projection of `M·W` with
   `M = diag(G on the ẑ segment, I on ê, I on t̂, 0 elsewhere)` gives the integer lift for exactly the three objects that
   need it; the lift condition becomes `Q < q` with no `b^{2(δ−1)}` factor and no implied bound on `ẑ`, quotient digits,
   alignment or padding. Cost: the transpose evaluation needs the segment/`G` structure (the plan chose literal `W` to avoid
   a segment-embedding MLE). Most valuable on the 64-bit field, where the plan already expects the product not to fit.
2. **Make the projection acceptance bound as large as the lift allows.** Since the slack never enters SIS pricing, any `β′`
   with the wrap condition works ([SAL] Setting 3.4: "0 < β ≤ β′ and 4β′² < q"). On the 128-bit field this makes projection
   completeness a non-issue and removes the need to pick a completeness tier. [inferred]
3. **Layer boundaries as sumcheck variables** ([PF] Def. 24, p.17; p.14): the verifier evaluates each core separately at
   random points and never composes them; verifier 3.87–9.80 ms for two inputs of 2^25–2^29 coefficients each (Table 6, p.42). An option if the transpose
   evaluation (0.9–3.7M lookups) is too slow.
4. **Batching the clear projection outputs in a small field.** PikkuFold uses µ independent base-field points, error
   `(log₂N_d/q)^µ` (µ = 2). On the 64-bit field the plan's `λ` must come from the extension field or be repeated; a single
   base-field `λ` gives ≈ 2^-61.
5. **Per-column / per-segment exact sums in one sumcheck.** SALSAA proves `r` inner products `t_i` at once (Lemma 4.8,
   Cor. 4.9) with wrap condition per column; RoKoko adds "a separate proof for the norm of the final level … as an
   additional constraint". This is the precedent for `S_Z, S_E, S_T`, and [inferred] for *sharding* a segment on the 64-bit
   field (several `χ_k·W²` terms, each sum `< q`) — but sharding only helps the exact step; the no-wrap premise per shard
   still has to come from a projection.
6. **Coefficient-norm check via the constant term, not the trace** (RoKoko Remark 3; [721] uses `ct`): saves a factor `φ` of
   wrap headroom. Akita's coefficient-table sumcheck already has this for free.
7. **Weighted digit energy as a one-stage alternative to stage A** [inferred]: `‖Gẑ‖² ≤ δ·Σ_j b^{2j}‖ẑ_j‖²`, a single
   weighted `χ·W²` term in stage B, losing `√δ` in norm (0.5 bit at δ = 2) but removing stage A and the virtual claim.
   RoKoko's unweighted Cauchy–Schwarz (`cmp`) is much worse for a sub-Gaussian `z` whose low digits are uniform
   (≈ 2.5 bits of norm at δ = 2, ≈ 4 bits at δ = 9, for a 10σ range) — which is the quantitative case for D1's direct check.
8. **Exact scalar covariance by Galois invariance** (D4 above) — a proof instead of a measurement.
9. **`6Γ` instead of `8Γ`** ([PF] Remark 3 / App. A, [WF26]): possible 0.4-bit norm saving on A's collision radius if the
   fixed-challenge rewinding argument transfers.
10. **Consolidating `S_E` and `S_T`** (LaBRADOR §5.3, RoKoko) saves one clear integer and one term at up to 0.5 bit of norm
    on B and D; the plan's separate caps are the tighter choice. Listed only as a simplification option.

No paper avoids the projection with a field-size condition alone. SALSAA's "field-size condition" (`4β′² < q`) is a
condition *on top of* a prior bound that its chain gets from the structured projection; without a range proof, the only
alternatives named are subtractive challenge sets ([PF] p.3, approach A4: "such sets are very small, necessitating
amplification") or ℓ∞ range polynomials (Neo; cost linear in the bound).

---

## 4. Pitfalls documented in these papers that the plan does not state

1. **The projected vector must be fixed before the projection is sampled, and the extraction argument must make that
   true for the *extracted* candidate.** PikkuFold needs a second, independent extraction for this (p.21–22); Neo's strong
   definition has it built in (uniqueness across reruns with fresh coins; Def. 18(i) requires the commitments in the
   instance to be identical across reruns). For Akita: the commitment to `W` must be in the transcript before `seed_Π` (the
   plan has this), `S_Z, S_E, S_T, y_Π` before `λ, ρ, η` and the sumcheck challenges, and the spec's proof has to run the
   projection on the unique relaxed candidate with fresh coins.
2. **Modular, per-layer wrap margins** ([PF] Lemma 9: `θ·Π_{j<i} ℓ_j ≤ q/b_i` for every layer; union bound over blocks
   `κ_i = κ/(d·r_i)`). A structured projection's error is per block and per layer; the plan's gap 2 must check the
   tensor-train theorem states the modular version with these margins. Related sanity check: PikkuFold's certified
   analysis for i.i.d. biased-ternary rows gives a positive lower-tail constant only for `N > 1.1623(λ+1)` rows, i.e.
   `N ≥ 160` at λ = 136 — 160 outputs sit at the edge of what *that* analysis delivers, so the 160-output / 136-bit claim
   rests entirely on the tensor-train paper's own theorem. [inferred]
3. **Heuristic JL constants.** (256, √30, √337, 125) are heuristic ([PF] Remark 2); [721] uses them. Certified: 27.37 /
   343.2 / 126.
4. **Union bound / grinding over projections** ([721] §6 item 1). Every fold and every nonce retry is a fresh projection
   sample for the adversary.
5. **A projection image that is committed must stay un-relaxed** ([721] p.2, p.8; RoKoko p.8 "Y_i … have small norm and no
   slack (ϱ = 1) by definition"). Relevant to plan §5 option "keep `y_Π` hidden and hand its shortness to the ZK tail": the
   tail must certify `y_Π` exactly, not through another relaxed fold.
6. **Where SIS is priced depends on the proof style** (D2, condition 2): SALSAA Cor. 4.9 has a SIS term at `2β′`.
7. **Missing operator-norm factor in the backward extraction recurrence** (reader comment on PikkuFold; Akita paper
   App. J). Every unwinding through a fold multiplies by the challenge operator norm: `β′_acc = β′_out + kΓ_C β′_in`. Also
   the exponential `(2Γ_C)^{2k}` loss when denominators of several challenges are cleared jointly ([PF] App. A p.52–53);
   coordinate-wise forking (Neo p.53: challenges "differ only on index i") avoids it.
8. **Ring versus coefficient representation.** `‖w‖² = ct(⟨w, w̄⟩)` with `w̄ = σ₋₁(w)`; the plain ring product `⟨w, w⟩` is not
   the norm ([721] p.9; [SAL] Lemma 4.11). A `Z²` term is the coefficient norm only if the table the sumcheck runs over is
   the coefficient table. The orthogonality behind it holds for power-of-two conductors only ([SAL] p.31); otherwise
   trace-dual bases are needed ([721] §6 item 3).
9. **Canonical versus coefficient norm and operator norm.** SALSAA measures canonical ℓ2 (`= √φ ×` coefficient ℓ2 for
   power-of-two) while SIS is in the coefficient norm; `‖c‖_op = ‖c‖_{σ,∞}` only "If f is a power of two" ([PF] Lemma 2).
   Constants imported from SALSAA/RoKoko need conversion; Neo's `T` is an ℓ∞ expansion factor, not an operator norm.
10. **Integer reading of the claimed sum.** SALSAA compares the *balanced* representative of the trace with `β²` and needs
    `β′² < q/2`; RoKoko `< q/2`. The verifier must receive `S` as a canonical integer in `[0, C]`; on an extension field a
    claimed sum outside the base field must be unrepresentable.
11. **Sumcheck field size at small `q`.** All four run the sumcheck over `F_{q^e}` / `F_{q²}` (`q^e = ω(poly λ)`; Neo `K = F_{q²}`;
    PikkuFold's implementation has κ ≈ 2^-90 at `q = 2^50 − 2687`, e = a = 2, p.41). The *wrap* condition is against the base prime `q`, not `q^e`.
12. **Challenge-set requirements.** Neo: strong sampling set, `‖a − b‖∞ < b_inv`, `1/|C|` negligible; PikkuFold: knowledge
    error `k/|C| + kε_C` with `ε_C ≈ φ/(e·q^e)` heuristic for almost-splitting moduli; operator-norm rejection keeps
    invertibility of differences and costs `−log₂ p` bits of cardinality (Lemma 19).
13. **[721] gives no proof-size gain and no proofs**; the proof-size gains in this family come from fewer/larger digits
    and committed folding (RoKoko) or from eliminating commitments (PikkuFold), not from ℓ2 by itself.

---

## 5. Reader comments (opencryptology.org API, fetched 2026-12-25; data only)

Files: `/tmp/claude-0/s/069108245065/scratchpad/papers/oc/comments/c-2026-721.json`, `c-2025-2124.json`, `c-2026-1809.json`,
`c-2026-242.json`.

- 2026/721: no comments. 2026/242: no comments.
- 2025/2124 (2 comments, bot "Future Work"): (i) RoKoko 2026/575 "adds committed folding and recursive commitments to this
  paper's succinct argument and PCS … For 2^26 Z_q-coefficients, it reports ~10× smaller proofs (112 KB), ~23× faster
  commit+prove, and ~1.5× faster verification"; (ii) PikkuFold "cuts communication from 62.25–66.06 KB to 5.62–5.72 KB and
  prover time from 7.66–31.67 s to 0.46–1.70 s, with slower verification (3.87–5.39 ms vs. 0.42–0.43 ms)".
- 2026/1809 (1 issue, severity low, closed): "Missing operator-norm factor in parameter notebook — Appendix J.2 of
  2026/1983 … notes a missing challenge operator-norm factor in the backward-extraction recurrence of an earlier PikkuFold
  parameter notebook. The author fixed the norm-growth analysis and parameters in pull requests 3 and 4".

---

## 6. Contradictions / corrections against the draft plan

| Plan text | Finding |
|---|---|
| §1/§2 "[paper]" items unverified | Now checked for these papers. The security table (z, t̂, ê bounded; ẑ not) is consistent with the Neo framework. |
| §2 collision radius `64·γ²·C_Z` | Confirmed (Neo `8TB`, PikkuFold `8Γ_Cβ′_out`). `6Γ` exists via [WF26] (unverified for Akita). |
| §2 gap 2 "projection theorem" | Must be the modular lower tail for arbitrary `w ∈ [±q/2]^m` with per-layer margins and per-block union bound; an integer-only statement is insufficient. |
| §3 "one integer-lift bound ‖W‖² < Q_W … z through ‖Gẑ‖² ≤ (Σ b^{2j})‖ẑ‖²" | Sound (RoKoko's `cmp`), but lossy; projecting the linear image `Gẑ` is equally sound and removes the factor. The plan lists this only as a fallback. |
| §3 "SIS is priced from the exact caps, never from the projection" | True only for a Neo-style proof. A SALSAA-style proof needs SIS at twice the shortish bound. |
| §4 "Remaining non-proved step: … only a measured covariance" | Provable exactly for Galois-stable families in power-of-two rings (own argument, §2 D4). |
| §4 "ê, t̂: deterministic cap n·(b/2)²" | Matches SALSAA and RoKoko. |
| §4 "ê basis free, e.g. 2^12–2^32" | RoKoko runs base-2^16 digits at `q ≈ 2^50`; consistent. |
| Background brief: "proof size is likely better" | [721] reports no proof-size gain (110–175 KB vs 100 KB); gains there are prover-side only. Proof-size gains must come from the digit/basis change. |
| §5 item 2 hidden `y_Π` | [721]/RoKoko: a committed projection image must be certified without slack. |
| §3 D3 wording "the fold is weak, the norm check strong" | Matches Neo Lemmas 7–8; order in Theorem 12 is strong then weak, so the pairing is [norm check of `W_{L+1}`] + [fold `L+1`]. |
