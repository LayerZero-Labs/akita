# 09 — Paper pass: Whiteout (2026/3534) and the ZK norm-proof line (LNP22, BLNS23, LaZer toolkit, Aerie)

Sources (pdftotext of opencryptology.org copies; page numbers are the printed page numbers = PDF pages):

- **WO** = Whiteout, ePrint 2026/3534, `papers/oc/p-2026-3534/paper.txt` (71 pp). Read in full except the
  bibliography and the body of the Lemma 2.6/2.9 proofs in App. A. Eq. (7) and Thm 2.10 re-checked on the PDF.
- **LNP22** = 2022/284, read §1.3, §2.4, §2.6, §5.1–5.4.
- **BLNS23** = 2023/077, searched whole text; read §"instantiation" (p. ~28).
- **TK** = toolkit 2026/1289 (version stamped 2026-11-14), read §1, §2.3–2.4, §3.1–3.3, Thm 1, §3.5–3.6, App. A.1–A.3, D.1–D.2.
- **Aerie** = 2026/2501 (not in the task list, but WO names it as the source of both the structured projection
  and the four-square slack, so the relevant parts were read: §1.3, §2.5, §3.1, §4.1–4.2, Thm 5.1/5.2, Lemma A.6, App. B).
- Reader comments: `papers/oc/comments/{2026-3534,2026-1289,2022-284,2023-077}.json`.

"Inferred" marks my own reasoning; everything else is quoted or directly paraphrased with a locator.

---

## 0. Verdicts

| Claim | Verdict | Key locator |
|---|---|---|
| **W1** (projection + exact L2 only on the public Gaussian response, clear, one fused degree-3 sumcheck; projection = no-wrap only; SIS from exact cap; radius 8·Γ·‖z‖) | **Confirmed**, with the cap `√H_z` in place of `‖z‖` and `Γ = Γ_op = 192` | WO §1.2 p.9, Thm 2.10 p.17, §4.3–4.4 pp.29–33 (eq. 7), §5 p.35, Lemma 5.3 pp.37–38 |
| **W2** (masked folds keep the masked L∞ digit range proof; one-shot; 2^-136; no L2 there) | **Confirmed**. Paper additionally *requires* that masked folds reveal no norm/projection (Def. 3.2 (C2), §7.1 property 4) and names "cheaper masked folds" as open work | WO §3.1 p.19, §3.2 p.23, §4.1 p.25 (Lemma 4.1), p.42, §7.1 pp.51–52, §8 p.53 |
| **W3** (no four-square in Whiteout; four-square comes from LNP22/BLNS23/LaZer) | **First half confirmed, second half wrong, and one omission.** Whiteout's own protocol has no slack witness. But the paper attributes the four-square slack to **Aerie** [CDBT26, 2026/2501], not to LNP22 (which uses a **binary decomposition** of the slack) or BLNS23 (which only calls LNP22 Fig. 10). And WO §6.4 + **Appendix C** specify, prove and benchmark exactly "masked projections + four-square slack": Aerie's zero-knowledge aggregate, run inside Whiteout's masked prefix | WO p.9, p.34, §6.4 p.50, App. C pp.65–69; Aerie §2.5 p.8; LNP22 fn. 8 p.6, §5.2 pp.41–47 |

---

## 1. Whiteout's response proof (W1) — exact statements

### 1.1 Where it is applied
- WO Thm 1.1 (p.4): proof `π = (π̂_{≤k}, π_Σ, π_clr)`; "`π_clr` is a clear proof, ending in an Akita opening, that the
  committed response z satisfies ‖z‖₂² ≤ H_z, for a public bound H_z, and the verifier's deferred checks."
- §1.2 p.9: "Because z is simulatable, the prover may also reveal functions of it … Whiteout's prover instead reveals
  the exact squared norm S_z = ‖z‖₂², and the verifier checks S_z ≤ H_z for a public bound H_z from a chi-square tail
  bound. A sumcheck proves that Σ_i z_i² = S_z modulo q. To rule out wraparound modulo q, the prover also reveals a
  structured random projection Πz, for a matrix Π that the verifier chooses after the prover commits to z."
- p.9: "The norm check thus works on z directly, with no digits, no range check, and **no witness for the gap between
  the norm and its bound, such as Aerie's sum of four squares or a binary decomposition**."
- §1.3 p.11: "Whiteout goes further: it projects the Σ-protocol response z, which is already simulatable, and reveals
  both the projection and the exact squared norm. This costs no masking, adds no projection slack to the bound
  ‖z‖₂² ≤ H_z, and needs no digit or limb decomposition of z."

### 1.2 The projection theorem (WO §2.5 pp.16–17, App. B pp.62–65)
- Distribution: "A structured ternary projection Π: F_q^{2^{ν_z}} → F_q^{m_Π} factors 2^{ν_z} into L tensor radices and
  consists of G_Π independent groups of L fresh ternary cores, one per layer, whose entries are independent with
  Pr[−1] = Pr[1] = 1/4 and Pr[0] = 1/2 … The random oracle expands a projection seed into these entries, two bits per
  entry, and the implementation instantiates this expansion with ChaCha12." (p.16)
- Predicate: "the integer norm predicate P_Π(y_Π; C_z) checks in the clear that E(y_{Π,g}) ≤ C_z for every g ∈ [G_Π]"
  (per group, no shared terminal; p.16, p.63). `E(x) = ‖ctr_q(x)‖₂²`.
- Four parameters `(C_z, η_Π, ε_Π, δ_Π)`: acceptance threshold, contraction factor (lower bound on output/input squared
  norm), soundness error, completeness error.
- **Theorem 2.10** (p.17, "adapted from [CDBT26, Thm. 5.1 and Lemma A.6]"): "Fix q, ν_z, a bound H_z < q … Assume
  `Q_z := (C_z + 1)/η_Π < q` and (14).
  1. *Soundness.* For every vector z ∈ F_q^{2^{ν_z}} fixed independently of Π with E(z) ≥ Q_z,
     Pr_Π[P_Π(Πz mod q; C_z) = 1] ≤ ε_Π.
  2. *Exact integer lift.* If z satisfies E(z) < Q_z and Σ_x z_x² ≡ S_z (mod q) for an integer 0 ≤ S_z ≤ H_z, then
     E(z) = Σ_x ctr_q(z_x)² = S_z ≤ H_z over Z.
  3. *Completeness.* For every integer vector z with ‖z‖₂² ≤ H_z, Pr_Π[P_Π(Πz; C_z) = 0] ≤ δ_Π."
- "Item 2 removes Johnson–Lindenstrauss slack entirely: the projection only rules out modular wraparound
  (E(z) < Q_z < q), and the exact modular sum-of-squares identity then enforces the sharp bound ‖z‖₂² ≤ H_z." (p.17)
- Fan-in / no-wrap-inside-a-layer condition (App. B p.63): `τ_L := 2⌊√C_z⌋ + 1, τ_i := 2^{L−i} τ_L` (13),
  `f_i(τ_i − 1) ≤ (q − 1)/2` for 0 ≤ i < L (14), with fan-ins `f_0 = r_1`, `f_i = c_i r_{i+1}`.
- Per-group bound, **Lemma B.1** (p.63): for z fixed independently of Π with E(z) ≥ Q_z,
  `Pr[∀g, E(y_{Π,g}) ≤ C_z] ≤ ∏_g (ε_{F,g} + F_{P,g}(η_Π))`, `ε_{F,g} = 1 − ∏_i (1 − 2^{−c_i})`; `F_{P,g}` bounded by Aerie's
  outward-rounded exact-rational grid convolution (Aerie Lemma A.5).
- Honest rejection, **Lemma B.2** (p.64): `Pr[P_Π(Πz; C_z) = 0] ≤ G_Π (H_z/C_z)^r ∏_i (c_i/2)_r` (rising factorial; Markov on
  the r-th moment, Aerie Lemma A.7). "the planner sets C_z = ⌈H_z m / 2^32⌉ … r = 27 at t = 40 and r = 58 at t = 129".
- Default shape (p.64): "G_Π = 4, L = 3, radices (2^{ν_z−12}, 64, 64), widths (43, 43, 40), and m_Π = 160 clear outputs
  … target ε_Π ≤ 2^-136, which means that seed_Π needs no proof of work, and an honest rejection probability
  δ_Π ≤ 2^-129 (or ≤ 2^-40 under a tighter C_z)."
- **Slack** (p.65): "For the default shape, Q_z/H_z is 2^12.65 at δ_Π ≤ 2^-40 and 2^14.82 at δ_Π ≤ 2^-129. For ν_z < 14, the
  default shape drops its third layer and has widths (43, 40), with ratios 2^10.43 and 2^12.08."
- Planner checks at both moduli (p.65): "`Q_z < q` and `2^{ν_z} Q_z < (q − Q_z)²`". (The paper does not say what the
  second inequality is for; inferred: it gives `‖z‖₁ + Q_z < q` by Cauchy–Schwarz. The draft plan lists only `Q < q`.)
- Implementation-only bound (p.27, p.64): `β_∞` on `‖z‖_∞` "keeps the entries of z within signed 32-bit integers and … the
  intermediate projection sums within signed 64-bit integers"; worst case `1,849 · 2^{ν_z} · M_z ≤ 2^63 − 1`; "Knowledge
  soundness relies only on ‖z‖₂² ≤ H_z and c ∈ C, never on β_∞."

### 1.3 Exact-norm identity and the fused sumcheck (WO §4.3–4.4 pp.29–33)
- Integer checks (4), p.30: "`0 ≤ S_z ≤ H_z` and `P_Π(y_Π; C_z) = 1`. These checks involve only (y_Π, S_z)."
- Eq. (7), p.32 (PDF-checked): one ν-round degree-three sumcheck for
  `S_z + ⟨γ_Π, y_Π⟩ + γ_lin b̄ = Σ_x [ Z̃(x)(Z̃(x) + (Πᵀγ_Π)~(x)) + γ_lin(Ã_z(x)Z̃(x) + Ã_aux(x)Aux~(x)) + γ_bin eq_aux(τ_aux, x) Aux~(x)(Aux~(x)+1) ]`
  with `γ_Π ← F^{m_Π}` (one independent coefficient per projection output).
- Verifier cost of the projection term (p.32, p.64): "it uses γ_Π, the three layers of ternary cores, and r_z, and
  contracts one tensor factor per layer instead of forming Πᵀγ_Π"; "exactly 14,576 + 2^{ν_z−12} multiplications in F_q and
  913,664 + 172·2^{ν_z−12} ternary additions".

### 1.4 Transcript order
- p.29: "The prover sends (cm_z, cm_aux) and absorbs both into the transcript before any challenge of this stage. Since
  both are fixed before the verifier draws the seed, z is independent of Π, as Theorem 2.10(1) requires."
- Then: `seed_Π` → prover sends `(y_Π, S_z)` in clear and absorbs both → verifier checks (4) → `α_eval` and the product
  sumcheck → batching coins `γ_Π, (τ_row, τ_pad), τ_aux, (γ_lin, γ_bin)` → fused sumcheck → one Akita multi-group opening
  (pp.29–32; Figure 1 p.6; Protocol 4.4 step 4 p.34).
- PoW bits (Table 11 p.71): `seed_Π` 0 bits (ε_Π ≤ 2^-136); `γ_Π` 1 bit (error 1/q); fused mixing 2; fused sumcheck round
  2 (error 3/q). "Dropping the radix-16 digit-range sumcheck also drops the proof of work in its rounds." (p.70)

### 1.5 Soundness of the response reduction (Lemma 4.3, p.32–33; proof p.69–70)
- Statement: "Assume the embedded Akita multi-group opening returns consistent weak openings of (cm_z, cm_aux) or a
  binding collision, and that Π satisfies Theorem 2.10 with Q_z = (C_z+1)/η_Π < q and soundness error ε_Π. Then the
  response checkpoint, the checkpoint at the challenge seed_Π, either returns an Akita binding collision or enforces
  (a) all four conditions of (3), including ‖ctr_q(z)‖₂² ≤ H_z over Z …" Error before PoW:
  `ε_Π + (130 + 2ν_× + ν_row + 4ν + ν_aux)/q`.
- Proof of the norm part (p.69) — this is the template for the draft plan's "gap 1": "Use the embedded Akita opening
  certificate to fix the tables (z, w_aux) at the input of seed_Π. If two descendant transcripts … give different tables,
  they yield an Akita binding collision. … If E(z) ≥ Q_z, then by Theorem 2.10(1) the vector z, fixed before seed_Π is
  drawn, satisfies P_Π(Πz mod q; C_z) = 1 with probability at most ε_Π over seed_Π. Outside this bad set on seed_Π,
  verifier acceptance of (4) implies y_Π ≠ Πz (mod q). If instead H_z < E(z) < Q_z, then because Q_z < q, the integer sum
  E(z) lies strictly in (H_z, q) and cannot equal any accepted integer S_z ∈ [0, H_z] modulo q … In either case, the
  norm-and-projection residual R_norm(γ_Π) := (S_z − Σ_x Z(x)²) + ⟨γ_Π, y_Π − Πz⟩ is a nonzero affine polynomial in γ_Π … or
  a nonzero constant … it therefore vanishes with probability at most 1/q."

### 1.6 Security reduction: what is extracted, collision norm
- §2.2 p.13: lifts `c ∈ C` have `‖c‖_op < Γ_op = 192`; `‖δ_c v‖₂ ≤ Γ_Δ‖v‖₂`, `Γ_Δ := 2Γ_op = 384`; ℓ∞ factor would be
  `8Γ_Δ = 3072`. Weak opening: `A s̄ = t` and `‖δ_c s̄‖₂ ≤ β`.
- **Lemma 2.2** (p.13): two weak openings at radius β of one commitment are equal, "or δ'_c(δ_c s̄) − δ_c(δ'_c s̄') solves
  MSIS₂(A, 2Γ_Δ β)."
- **Lemma 5.3** (pp.37–38, three-label ℓ2 extraction): from three accepting executions with distinct lifts and
  `‖z_i‖₂² ≤ H_z`, "if the residual and pad commitments bind in ℓ2 at radius 4Γ_Δ√H_z, then
  s̄ = (c_1 − c_2)^{-1}(z_1 − z_2) satisfies M s̄ = t, Q_μ(1, s̄) = e_2, ct(e_2) = 0, ‖(c_1 − c_2) s̄‖₂ ≤ 2√H_z." Three
  responses because the Σ equations are quadratic in c.
- §5 p.35: "these commitments bind in ℓ2 if MSIS₂ at radius 4Γ_Δ√H_z is hard for all three matrices, where
  `4Γ_Δ√H_z = 8Γ_op√H_z = 1536√H_z`."
- Planner (p.44): ranks of `A_res, [B_res | B'_res], A_p` "sized by Akita's Euclidean SIS estimator for MSIS₂ at collision
  radius 4Γ_Δ√H_z = 1536√H_z".
- Earlier folds (p.25): "Earlier fold commitments (j < k) need only Akita's usual binding for differences of digit
  vectors (Lemma 5.1), because fold j + 1's range sumcheck checks their digits and salts exactly."
- Why ℓ2 (p.9, p.34): "Bounding the ℓ2 norm also gives a smaller Module-SIS radius than an ℓ∞ bound would."; an ℓ∞ check
  "must hold for all N entries at once, which costs a tail factor √(2 ln(2N/p_fail)) … Its digit count D also jumps
  whenever max_i |z_i| crosses a power of 16, and each jump multiplies by 16 the ℓ∞ radius at which the commitment must
  bind."

---

## 2. Whiteout's masked folds (W2)

### 2.1 What is masked
- Field messages by one-time pads committed before the first challenge; outer commitments (B and D) by leftover-hash
  salts with "2λ more bits of entropy than the commitment has bits"; salts become part of later witnesses and are
  checked there (§1.2 p.7, §4.1 pp.24–25).
- Checks of degree > 2 are flattened with auxiliary masked slots; e.g. "Akita's range check for the digits {−4,…,3}
  ends with the degree-four check s(s−2)(s−6)(s−12) = v … One auxiliary slot for z = s² turns this check into s·s = z and
  z·(z − 20s + 108) = v + 144s." (p.21)

### 2.2 Why range proofs remain
- §1.2 pp.6–7: "Whiteout relies on one property of this design: before the last fold, the verifier sees only field
  messages and compressed digests, and never a committed vector, an uncompressed commitment, or **a norm or projection
  of a committed vector**."
- §3.1 p.19: "Through fold k, the verifier must not check any response norm in the clear, because **one-time pads cannot
  mask the norm of hidden data**." Definition 3.2 (C2): "Every fold j ≤ k works over the shared prime q, and its verifier
  checks no response norm in the clear."
- §3.2 p.23: "The range sumcheck of fold k checks that the digits of w_k lie in the digit alphabet. Whiteout turns this
  sumcheck, like every other check of the masked prefix, into affine and product rows of R_res. Once ℓ2 binding of the
  residual commitment fixes w_k (Section 5.3), the decoded range sumcheck enforces the exact digit alphabet of w_k."
- §7.1 p.51–52, required structural properties: "4. *Norms proven inside the prefix.* Through cut level k, the base
  argument proves shortness algebraically, without revealing norms, projections, or responses. 5. *Small, range-checked
  residual.* … The committed witness is small, and fold k checks its range."

### 2.3 One-shot completeness sizing
- §4.1 p.25: "A fold retry that depends on the witness would leak information about the witness. In every masked fold,
  including fold k, Whiteout therefore enlarges the digit range of the fold response so that an honest response overflows
  with negligible probability, and the prover aborts on overflow instead of retrying."
- **Lemma 4.1** (p.25; proof p.69, Hoeffding per coefficient + union bound): blocks with coefficients bounded by β,
  challenges `‖c_i‖₂ ≤ β_c` with independent uniform signs, n output coefficients, digit interval `[−β_−, β_+]`:
  overflow probability ≤ `n(e^{−(β_−+1)²/(2ℓβ_c²β²)} + e^{−(β_++1)²/(2ℓβ_c²β²)})`; "Conditioning (c_1,…,c_ℓ) on a public event
  of probability at least p (such as independent operator-norm filtering) multiplies the bound by 1/p." `δ_fold` = sum over
  masked folds 0..k.
- Overflow is a "rerunnable" failure in the three-run wrapper (§4.5 p.33); ZK bound `3(2δ_fold + δ_LHL + δ_exh + δ_prec) + δ_key`
  (Thm 5.6 p.40); concrete: "δ_fold ≤ 2^-136, δ_LHL ≤ 2^-132 … δ_prec ≤ 2^-140" give distance < 2^-128 (p.42).
- Lemma 5.1 (p.36): the randomized prefix keeps Akita's backward extraction "with the widened maps at the diameters of
  their enforced alphabets and with recomputed collision radii for the inner matrices"; "Removing overflow retries only
  discards executions and adds no accepting branches."

### 2.4 Any discussion of L2 / projections inside masked folds, norm leakage, future work
- For Akita's own masked folds: **none**. The paper never proposes an L2/projection check inside folds 0..k.
- It does discuss the same mechanism for *other* base arguments and for an *application* whose own projections live in
  the masked prefix:
  - Table 10 / §7.1 p.52: "Greyhound … passes its folded response to LaBRADOR, which reveals a projection of that
    response in the clear. Greyhound therefore needs a range check or a **masked projection before the cut**."
    "**Masked checks can replace the squared norm that RoKoKo reveals in every round**". LaBRADOS: "With masked projection".
  - §6.4 p.50 + App. C (Aerie's ZK aggregate): see §3 below. Here the masked prefix does contain an exact-L2 statement
    with four-square slack and a revealed *masked* projection. This is the paper's own instance of the user's
    "masked projections plus four-square norm slack".
- Future work (§8 p.53): "Second, most of the overhead in proof size comes from the masked folds and the Σ-protocol
  (Section 6.1), and **cheaper masked folds would reduce it directly**."
- Leakage statements: bimodal rejection and Rej2 leak through the clear completion when applied to the Σ response
  (§4.6 p.34: "opening Mz − f = χct identifies χ whenever ct ≠ 0 … Revealing χ therefore leaks inner products with cs";
  Rej2 "an accepted z reveals that ⟨z, cs⟩ ≥ 0"). Bimodal is safe for projections whose sign stays committed (p.50, p.68).
- Side channels (p.44–45): masked folds' range-check sumcheck "looks up tables indexed by witness digits" and is not
  constant time.

---

## 3. What "masked projections plus four-square norm slack" needs, per the papers

### 3.a Exact L2 in zero knowledge: slack witness and no-wrap

**LNP22 — binary decomposition of the slack (not four squares).**
- fn. 8 p.6: "To prove the latter [‖s‖ ≤ β], one would commit to a vector b which is the binary representation of the
  integer β² − ‖s‖² and then prove that it is indeed binary and that ⟨b, (1, 2, 2², …, 0, …, 0)⟩ is β² − ‖s‖²; which
  implies that the latter is positive. Note that it is still a quadratic relation in the committed values s and b."
- §5.2 p.42: "we do not want to give away the exact norm of E_i s − v_i, but rather prove that it is lower than some
  bound. … we prove that (β_i^(e))² − ⟨E_i s − v_i, E_i s − v_i⟩ can be written with a binary representation x_i of length
  2 log(β_i^(e)) ≤ d. … both proofs are over Z rather than Z_q, so we need a third proof to lift the relations".
- Where the slack lives (p.43): "the prover appends a commitment to the binary representation vector x = (x_1‖…‖x_{υe})
  in the Ajtai part of the commitment to (s_1, m)" (fn. 14: "appending a commitment in the Ajtai part can only be done at
  the same time as the commitment to s_1").
- No-wrap covers the slack: the projected vector is `e^(e) = (E_1 s − v_1 ‖ … ‖ E_{υe} s − v_{υe} ‖ x')` with `x'` = slack bits
  and other binary data (eq. 61 p.43; Fig. 10 p.44). Statements (58)–(60) p.43; lift conditions p.46–47:
  `(B^(e))² + √((υ_e + k_bin)d)·B^(e) < q` for the binary identity and `2(max_i β_i^(e))² + (B^(e))² − 1 < q` for the norm identity.
- Approximate range proof = masked projection. **Lemma 2.9** (p.13): "Fix m, P ∈ N and a bound b ≤ P/41m, and let
  w ∈ [±P/2]^m with ‖w‖ ≥ b, and let y be an arbitrary vector … Then Pr_{R ← Bin_1^{256×m}}[‖Rw + y mod P‖ < ½ b√26] < 2^-128."
  It rests on **Lemma 2.8** (p.13): "Under the heuristic substitution of Bin_κ with the normal distribution of variance κ/2 …".
  Proposition 5.1 (p.39): conditions `s_3 ≥ γ√337 β, t ≥ 1.64, q ≥ 41(m_1+ℓ)·2√(256/26)·tγ√337 β`; proven approximate bound
  `‖s‖ ≤ 2√(256/26)·tγ√337 β (≤ 189γβ)`.

**BLNS23 — no norm technique of its own.** p.~28: "we apply the recent lattice-based zero-knowledge framework by
Lyubashevsky et al. [LNP22] … and we can apply directly the protocol from [LNP22, Figure 10] … additionally make use of
small optimizations (related to rejection sampling) introduced in the follow-up work [LN22]." The words
"four", "Lagrange", "sum of squares" do not occur in the paper. (The earlier note `07-papers.md` attributes four squares to
BLNS23 from memory; this text does not support that.)

**Toolkit (TK) — approximate norms only, binary proofs for alphabets.** It proves binariness by
`ct(⟨σ_{-1}(x̃ − 1), x̃⟩) = 0` plus an approximate norm proof so the identity holds over Z: "by letting 2·α²·md < q" (App. A.3
p.28). Norm bounds on witness vectors are approximate with slack (`c_LaBRADOS := 9.75/0.49`, `c_LNP-Lite ≃ 79.59`; §2.3
p.5, Thm 1 p.14). No four squares.

**Aerie — four squares, clear projection.**
- §2.5 p.8: "Lagrange's four-square theorem states that every nonnegative integer is a sum of four integer squares. Thus a
  squared-norm inequality ‖s‖₂² ≤ B … is equivalent to the existence of e ∈ Z⁴ such that ‖s‖₂² + ‖e‖₂² = B." **Lemma 2.1**:
  "Every integer 0 ≤ δ ≤ 70,265,242 is a sum of four squares of integers of magnitude at most 8191." (proof App. B via
  Legendre's three-square theorem.)
- Relation (p.9): "Exact norm. ‖s_{1,i}‖₂² + ‖s_{2,i}‖₂² + ‖e_i‖₂² = ⌊β²⌋" — the right-hand side is a public constant.
- The slack is committed with the witness and is inside the projected vector: "The prover sends the 156 norm outputs
  y_nrm = Π_nrm(S_1‖e)" (§4.2 p.13); "No width bound on S_1 or e is assumed: the norm projection supplies the bound needed to
  establish the norm equations over the integers." (p.16)
- Lift (Lemma A.6 p.34): "E★ + n·2047² < p (13). Each row's nonnegative squared norm is at most E(S) + n·2047² < p … Its
  residue equals ⌊β²⌋·live(i), an integer in [0, p) … The two integers therefore coincide."
- Thm 5.1 (p.15): `ζ = 1024^{-5}(33/32)^{1470}, ε_nrm = 2^-136, E★ = (Θ+1)/ζ`;
  "Pr[E(S) ≥ E★ ∧ ‖ctr_p Π_nrm(S)‖₂² ≤ Θ] ≤ ε_nrm" for S fixed before the matrices are sampled.

**Takeaways for an Akita masked fold (inferred from the above):**
1. The norm identity is `Σ_x χ(x)W(x)² + slack = C` with `C` a public schedule constant, so the sumcheck's input claim
   leaks nothing; the slack is committed inside `W` at the same time as `W` (LNP22 fn. 14, Aerie §4.2).
2. Whatever integers enter the mod-q identity must be covered by the no-wrap argument. Four squares are wide integers
   and must be inside the projected vector (Aerie). Binary slack bits (LNP22) need only an exact bit predicate; Akita
   already has an exact `{−1,0}` zero-test predicate (the paper's `Aux(Aux+1)` term, p.32), which is a field statement per
   entry and needs no lift, so the bits need not be projected; the lift condition becomes `Q_W + 2^{bits} < q`.
3. Four squares: 4 integers ≤ √C per norm claim, need a decomposition algorithm run on a secret gap (variable time).
   Binary slack: ≤ ⌈log₂ C⌉ bits per claim, trivial and constant time. Both are supported by the papers; Aerie picked
   four squares because its slack shares the width-14 group with `S_1` (p.12).

### 3.b Keeping the projection zero-knowledge

**LNP22 (§5.1 p.38, Fig. 9 p.40, Fig. 10 p.44).** "the prover commits to a Gaussian mask y of standard deviation s_3 for the
projection before receiving R. He then applies rejection sampling on the masked projection z := y + Rs, and computes a
zero-knowledge proof of the well-formedness of z." Bimodal variant: "the prover choses a random sign b ∈ {−1, 1}, computes
z := bRs + y, and runs the rejection sampling algorithm Rej0(z, bRs, s_3) … The extra cost is 1) a commitment to the
polynomial b and 2) a proof that b ∈ {−1, 1}." Mask and sign are committed (BDLOP part) before `R`. Parameters:
`s_3 = γ√337·β`, verifier check `‖z‖ ≤ t√256·s_3` with `t = 1.64`; acceptance `exp(−1/(2γ²))` (Lemma 2.14(3) p.15:
"M = exp(1/(2γ²)) … the probability that b = 0 is at least 1/M and the distribution of (v, z), conditioned on b = 0, is
identical to the product distribution ρ × D_s^ℓ"). Rej1 needs `M = exp(14/γ + 1/(2γ²))` and is only 2^-128-close; Rej2 leaks
`sign⟨z, v⟩` and needs Extended-MLWE.

**Toolkit, LNP-Lite (§3.2 pp.7–9, §3.3 pp.9–11).** Two-step masking, no bimodal:
- Step 1: `Π_i s_i + u_i = 2^{k_i} v_i^(1) + v_i^(0)` with a *uniform* mask `u_i ← [−2^{k_i−1}, 2^{k_i−1} − 1]^256`,
  `k_i := ⌈log(9.75 β_i)⌉`; low parts `v^(0)` are sent in clear (uniform); ternary carries `v^(1)` are committed; abort if
  more than `N = 83` carries (set so the abort has probability < 2^-128..2^-130, D.2 p.37).
- Step 2: a second projection of the carry vector, Gaussian-masked with Rej1: `z := Π̄ ṽ_1 + y`, `σ := γ·√337·√(4N)`.
- Result (Thm 1 p.14): norm slack `c_LNP-Lite := 4·9.75/0.49 ≃ 79.59`; modulus `q ≈ 2^31.6` suffices (vs `2^41.7`–`2^48.3` for
  the naive variants, p.8). "No Bimodal Rejection Sampling … In our case, for simplicity, we instead opted for the
  standard rejection sampling."
- Heuristic inputs (App. A.2 p.27): "These results use Gaussian tail bounds derived under the heuristic of [28] of the
  projection matrices with entries from the binomial distribution Bin_1, having instead normally distributed entries."
- Aborts: "parts of the protocol can be repeated until non-abort occurs, and thus the verifier sees only non-aborting
  transcripts" (p.31). No rejection-free variant.

**Whiteout Appendix C (pp.65–69) — masked structured projections, heuristic-free.** This is the closest match to the
target design.
- Setting (C.1 p.65–66): "Before the prover derives the seed, it commits masks w_y ∈ F_p^{c_T} and w_z ∈ F_p^c and signs
  β_y, β_z. The argument proves β_y² = β_z² = 1 and `y = w_y + β_y Π_nrm(S)`, `z = w_z + β_z Π_res(Δ)` over F_p. The verifier
  accepts the norm check if ‖ctr_p y‖₂² ≤ Θ".
- **Lemma C.1** (shifted Laplace bound, p.66): for ternary `a` and any fixed shift `s`,
  `E exp(−t‖aᵀX + s‖₂²/‖X‖_F²) ≤ E exp(−t‖aᵀX‖₂²/‖X‖_F²)`. "The Laplace transform is essential here, because a fixed shift can
  raise a small-ball probability. For a single input coordinate equal to 2 … Pr[|2a| ≤ 1] = 1/2 but Pr[|1 + 2a| ≤ 1] = 3/4."
- **Lemma C.2** (masked norm projection, p.66): "Fix S, w_y, and β_y ∈ {±1} before the norm cores are sampled. Assume
  Aerie's threshold conditions and `f_L(t_L − 1) + m ≤ (p − 1)/2` (15). For ζ > 0, set E★ = (Θ + 1)/ζ. Then
  `Pr[E(S) ≥ E★ ∧ ‖ctr_p y‖₂² ≤ Θ] ≤ 2^{−c_T} + Pr[Z_{c_T} Σ_g Y_g < ζ]` … The right side is the bound that Aerie's Lemma A.5
  certifies for the clear check". (Stated for Aerie's shared-terminal shape; the per-group predicate of Lemma B.1 would
  need the same argument re-done per group — inferred.)
- **Theorem C.4** (p.68): with masks and signs fixed before the seed, "the probability that both masked checks accept
  while E(S) ≥ E★ or Δ ≢ 0 (mod q_F) is at most max(ε_nrm, ε_res)." p.65: "With the masks and signs committed before the
  projection seed, each masked check satisfies the same bound as Aerie's clear check. … It needs no extra assumption on
  the projection and no heuristic estimate, unlike the masked bounds of LNP22 and the LaZer toolkit".
- Instantiation (C.4 p.68): "G = 4 groups of L = 3 cores of width 48, a terminal of width c_T = 180, and threshold
  Θ ≈ 2^76.45 or 2^77.50 … With ζ = 1024^{-4}(33/32)^{1223} ≈ 2^14.29, the bound of Lemma C.2 is below 2^-136.38. Aerie's
  threshold conditions hold with at least 7 bits of margin, condition (15) with at least 10 bits, and the lift condition
  E★ + n·2047² < p with 1.8 and 0.8 bits."
- Zero knowledge and attempts (C.5 p.68–69): "the prover commits to the signature array and Aerie's other sources … and
  makes at most 128 attempts. **Each attempt commits to fresh masks and signs, and the random oracle derives the projection
  seed from the transcript, that commitment, and a fresh 48-byte nonce.** After the first successful attempt, the prover
  absorbs its commitment, nonce, and outputs (y, z), and Whiteout proves the deferred checks and the masking relation.
  The proof contains no data from failed attempts." Widths: "σ_y = 1.5 T_y and σ_z = 2 T_z. Here T_y and T_z bound
  ‖Π_nrm(S)‖₂ and ‖Π_res(Δ)/q_F‖₂ for every honest witness of 2^16 signatures except with probability 2^-129 over the seed,
  by the moment bound of Aerie's Lemma A.7." "An attempt fails if either projection exceeds its bound, if either bimodal
  rejection step [DDLL13, LNP22] rejects, or if y or z fails the verifier's checks. Within the bounds, each rejection
  step accepts with probability exactly 1/M for its repetition rate M, and its output follows the mask distribution,
  independently of the signatures, signs, and seed. Both steps together accept after 1.42 attempts on average at
  N = 2^16, 1.19 at 2^15, and 1.04 at 2^13." (Check: `e^{1/(2·1.5²)}·e^{1/(2·2²)} = 1.249·1.133 = 1.415`.)
  "Bimodal rejection is safe here … because the signs stay in the committed witness, which Whiteout hides."
- Simulator distance (p.69): nonce guessing `Q_tot 2^-384` per attempt; "the real and simulated attempts then agree unless
  a projection exceeds its bound, with probability at most u = 2^-128 per attempt … u/a < 2^-127"; plus the LHL error for
  replacing committed values by zero. Leak statement (§6.4 p.51): "The proof reveals the masked projections and a random
  48-byte nonce. The encoded length of the masked projections varies, but it depends only on the masked values … The
  proof does not reveal how many attempts the prover made."

**Rejection-free / one-shot variants.**
- None of the four papers gives a rejection-free masked projection. Whiteout §4.6 p.33 rules out the two obvious ones
  for its own response: "A uniform mask on {−β_u,…,β_u}^N must be up to √N times wider than a Gaussian one … Flooding, a
  Gaussian mask wide enough to need no rejection, needs a width of order 2^128‖v‖₂ for distance 2^-128." No Rényi
  argument appears in any of them (searched).
- Gärtner/Pretzel iterative sampling is used only for the Σ response `(c, z)` (§2.4 pp.14–16, Thm 2.7: exact, success
  probability exactly `1/A`, `A = (MM')^64 ≈ 1.0133` at σ = 4B), not for projections.
- For a ~160-entry projection output, flooding is affordable where the field is wide (inferred): `σ ≈ 2^128·T` adds 128
  bits to the masked output, which fits no lift budget at 64 or 128 bits; so rejection (with hidden attempts) or a
  committed-digit projection (§3.c) are the options.

**Cost of the mask in lift budget (inferred from Aerie's two profiles).** Clear Aerie: `Θ = 2^72.11`, `ζ = 2^15.26`,
`E★ = 2^56.85`; "Over 2^64 − 59, Aerie's exact-lift condition holds with only 6 to 7 bits of margin" (WO p.34). ZK Aerie:
`Θ ≈ 2^76.45`, `ζ ≈ 2^14.29`, `E★ ≈ 2^62.16`, 1.8 bits of margin. So the masked profile spends ≈ 5.3 more bits of the modulus
for the same input norm, after re-shaping the projection (one layer fewer, wider cores). Structurally the masked
threshold is ≈ `γ²·c_T` times the clear one (Gaussian of width `γ·‖Π(S)‖` on each of `c_T` outputs): `1.5²·180 ≈ 2^8.7`.
Consequence: on the 128-bit field the mask is free (`q/Q_z > 2^40` today); on the 64-bit field a masked projection leaves
room for input energy only up to ≈ 2^41–2^44 instead of ≈ 2^49–2^51.

### 3.c How the toolkit makes LaBRADOR-style norm proofs ZK, and the cost
- Architecture (§1 p.2, §3 p.6, Fig. 1): hiding LaBRADOS iterations → LNP-Lite once → non-hiding LaBRADOS → LaBRADOR.
  "The sublinear-size protocol does not need to be fully zero-knowledge. It suffices if the inner prover messages, which
  are output, are simulatable."
- In the hiding LaBRADOS rounds the projection is **never revealed**: "LaBRADOS works by binary-decomposing the original
  messages of LaBRADOR, and sending outer commitments of them. … the verifier has to check that they are indeed binary
  and the correct openings to the outer commitments." "since the projections are no longer sent in the clear, one can
  prove individual norm bounds on the witness vectors … The downside is that, rather than checking the exact ℓ2-norm of
  the projections, the verifier only checks that they have been decomposed in binary with a certain number of bits. This
  leads to a slack factor of c_LaBRADOS := 9.75/0.49." (§2.3 p.5). Commitments "can be easily made hiding by appending a
  long enough uniform binary vector before committing and relying on the hardness of the M-LWE problem."
- WO's summary (§1.3 p.11): "Orthus and LaBRADOS commit to the binary decomposition of the projection under Module-LWE,
  which incurs multiplicative slack in the proven bound. LNP22 masks the projection with a Gaussian under bimodal
  rejection. LNP-Lite masks it in two steps … Its modulus of 2^28.4 to 2^30.7 also forces it to split its masked openings
  into two limbs. Compositions with LaBRADOR reveal projections of a witness that is already masked."
- Cost: TK Table 1/3 as measured by WO (Table 6 p.48, Table 7 p.49): ZK adds 16–27 KiB, 0.89–1.23 s proving, 472–585 ms
  verification on LaZer's expansion statement; LaZer's own figures "≈ +20 KB (≈ +20%)", "+2–6%" prover, "+6–7%" verifier
  on its largest instances. Hiding is computational (Module-LWE; ZK via Two-Secrets-Extended M-LWE, TK p.13–14).

---

## 4. Recommendation for the masked-fold variant (grounded in the above; the synthesis is inferred)

Three workable designs appear in the papers. In all of them the norm identity is `Σ χ·W² + slack = C` with a public `C`
and a committed slack, the sumcheck messages are pad-masked like any other, and the final product check becomes a
product row of the residual relation (WO §3.2 flattening). They differ only in how the no-wrap projection is handled.

**(i) Reveal a masked projection `y = w + β·Π(W‖slack)`** — Whiteout App. C / LNP22 Fig. 10.
- Sound: Lemma C.2 / Thm C.4, same bound as the clear check, no heuristic. Requires mask and sign committed **before**
  the seed, condition (15), and the lift sized for the masked threshold (`E★ = (Θ_masked + 1)/ζ`).
- Leaks: nothing beyond a sample of the mask distribution (exact under bimodal rejection inside the bounds; ≤ 2^-128 per
  attempt for the bound-exceeded event). The sign must stay committed (WO p.50).
- Not one-shot, and need not be: an attempt loop over (mask commitment, nonce, seed), hidden failed attempts, 1.04–1.42
  expected attempts at `γ = 1.5`; each attempt recomputes the forward projection because the seed changes (inferred from
  "the random oracle derives the projection seed from … that commitment, and a fresh … nonce").
- Costs: ≈ c_T masked field elements in clear per masked fold (< 1–2 kB), one small salted mask commitment, the masking
  relation (`⟨γ, y⟩ = ⟨γ, w⟩ + β·Σ W·Πᵀγ`, quadratic because of β) in the fold's relation sumcheck, and ≈ 5–9 bits of
  lift budget. Already implemented for Aerie on `a16z/aerie` branch `whiteout/e2e` (commit ec0b80c per WO p.42), so the
  mask sampling, bimodal rejection, attempt loop and simulator exist there.

**(ii) "Keep `y_Π` hidden and hand its shortness to Whiteout's Σ tail"** — not supported as written.
- The tail yields only a *weak opening* of the residual commitment (`‖δ_c s̄‖₂ ≤ 2√H_z`, Lemma 5.3); exact shortness of the
  residual witness comes from fold k's own (masked) range sumcheck (WO p.23, property 5 p.52). A hidden `y_Π` whose
  integer bound is never checked exactly gives no lift.
- The sound version of "hidden `y_Π`" is the LaBRADOS/Orthus one (TK §2.3): commit the **unmasked** projection outputs
  in bits after the seed, prove the bits with the exact `{−1,0}` predicate, prove `y_Π = Π·W` by the same `⟨γ, y_Π⟩`
  sumcheck term, and bound each output by its bit length. Sound without any masking lemma (the clear Theorem 2.10
  applies to the committed `y_Π`); leaks nothing; **no rejection sampling, fully one-shot**. Costs: ≈ 160 × (output
  bit-width) binary entries, one extra salted commitment per masked fold placed after `seed_Π` whose input must enter a
  later witness (WO property 2 p.51), and ℓ∞-instead-of-ℓ2 slack on the outputs (toolkit: `9.75/0.49`), which here only
  costs lift bits because SIS is priced from the exact caps (or zero extra bits if the per-group `Σ y_j²` is also proven
  exactly with a few slack bits — inferred).

**(iii) Do nothing in the prefix yet: use the clear projected-L2 levels only after the cut.**
- The completion is "an ordinary Akita opening" of simulatable data (WO p.9, p.29); it is 69.8 KiB of a 106.7 KiB proof
  (p.43). The clear-mode protocol of the draft plan applies there with no ZK work at all, and the completion root already
  commits `z` "one coordinate per entry" in "two digits in base 2^10" (p.44).

**Which is cheapest and sound (inferred):**
- 128-bit field: (i) is the lowest-risk route — it has a proved, implemented precedent and its only real cost (lift
  bits) is irrelevant there. (ii′) is cheaper per fold (no attempt loop, no extra clear bytes) but needs a new
  mid-fold commitment site and its own write-up.
- 64-bit field: prefer (ii′); the mask in (i) consumes ≈ 5–9 bits of a lift budget that is already binding.
- In every variant the following must be one-shot: the fold response cap `C_Z` (no witness-dependent nonce retry; overflow
  ⇒ rerunnable abort, charged as `δ_fold` in Thm 5.6), and the existence of the slack. The paper's one-shot tool is an ℓ∞
  Hoeffding bound (Lemma 4.1); an ℓ2 analogue is not in the paper and must be proven (or the deterministic bound used).
  The projection mask in (i) may retry; nothing else may.

---

## 5. Reported costs and parameter choices

- **σ and H_z**: `σ := ⌈iB/4⌉` with `i = 16`, i.e. `σ = 4B`, `B ≥ ‖s‖₂` a public budget (p.27); `A = (MM')^64 ≈ 1.01333`,
  expected attempts ≤ `A/p ≈ 1.013`, `T_att = 32` (pp.27–28, 37). `H_z := σ²(N + 2⌊√(89N)⌋ + 180)`,
  `Pr[‖z‖₂² > H_z] ≤ e^-89 < 2^-128` (Lemma 2.9 p.16); "At N ≈ 2^22, the factor 1 + 2√(89/N) + 180/N < 1.01 adds less than
  0.02 bits to log₂ H_z." `β_∞ := ⌈σ√((355/256)(40 + ⌈log₂(2N)⌉))⌉`, 2^-40. Example: mdoc, `B = 5,405` (p.46). Rej1 "with
  Akita's sparse challenges would need width 18αB" (p.9).
- **Projection topology**: default `G_Π = 4, L = 3`, radices `(2^{ν_z−12}, 64, 64)`, widths `(43, 43, 40)`, 160 outputs;
  two layers `(43, 40)` for `ν_z < 14`; `ε_Π ≤ 2^-136`, `δ_Π ≤ 2^-129` or `2^-40`; valid "For H_z ≤ 2^72 and ν_z ≤ 24" with
  `q/Q_z > 2^40` and "more than 65 bits of margin in (14)" (p.64). 64-bit prime: Aerie workloads `ν_z = 21`,
  `H_z ∈ [2^49.59, 2^50.10]`, radices `(2^11, 32, 32)`, `Q_z` between 29.4% and 42.1% of q (p.65). "Four-layer shapes can
  exceed 2^63 − 1 in the worst case, and two-layer shapes give the verifier larger cores."
- **Proof bytes**: "The bit-packed clear outputs y_Π take under 1 KB." (p.64) mdoc at k = 3: "The masked prefix takes
  12.0 KiB, the pad commitment 256 bytes, and the Σ-protocol's commitments, the revealed projection, and the completion's
  sumchecks 3.3 KiB. The completion opening is 69.8 KiB, 2.1 KiB less than the opening in the clear proof." Total
  +13.5 KiB over 93.2 KiB (p.43). Jolt 2^20–2^24: +7.0 to +13.4 KiB (Table 4 p.46).
- **Verifier**: +6.7 to +10.4 ms in Jolt. PCS row: "+11.3 ms … Most of this time goes to the clear completion's Akita
  opening (6.3 ms) and the fused sumcheck (4.9 ms, of which the matrix scan takes 3.6 ms)" (p.48) — so the projection
  transpose evaluation is inside the remaining ≤ 1.3 ms of the fused sumcheck (inferred). Operation count as in §1.3.
- **Prover**: +0.64 to +0.80 s on one thread, +0.15 to +0.20 s on 16 (p.45). Split (Table 5 p.47): prefix ≈ 0.87–1.05 s,
  tail (Σ + completion) ≈ 0.54–0.57 s at 2^20. No separate figure for the forward projection.
- **Completion root** (p.44): at k = 3 (`ν_z = 21`) "entries of up to 19 bits, sign included, become two digits in base
  2^10, and A_0 has 256 columns and rank 1 over R_512"; at k = 2, three digits in base 2^7; "Fold 0 of the completion
  then decomposes the much shorter folded vector into six balanced digits in base 8."
- **Aerie ZK aggregate** (the masked-projection data point; Table 9 p.52): +11.2 to +14.1 KiB, +0.15 to +0.29 s (16
  threads), +6.6 to +10.8 ms verification, for 2^10–2^16 Falcon-512 signatures over the 64-bit prime.

---

## 6. Reader comments (data only; all four threads are posts by one "Future Work" bot account)

- 2026/3534 (Whiteout): no comments.
- 2026/1289 (toolkit), #3358: points to WO §6.3 / Table 6 (the comparison quoted in §3.c). Nothing new.
- 2022/284 (LNP22):
  - #2381: says ePrint 2026/1920 (Jeudy–Sanders) §4 "improves this paper's approximate range proofs … Lemma 4.1 generalizes
    Lemma 2.9 to support projection dimension k = 128 (down from 256) and a modulus bound scaling with √M instead of M;
    Section 4.2 relaxes lifting proofs via controlled wrap-arounds". Relevant to masked-projection lift budgets on small
    moduli; not read here (not downloaded).
  - #2081: says 2026/3211 adds sum-check lookups to LNP22 "avoiding approximate range proofs". Tangential.
  - #421: simulation extractability; not relevant.
- 2023/077 (BLNS23), #2243: a bimodal-rejection variant that removes the ZKP from the blind signature; not relevant.

---

## 7. Items in the draft plan (`akita-projected-l2-plan.md`) that the papers contradict or sharpen

1. **§1 row 4 and §5 "No four-square mechanism exists anywhere" / "none of which exists".** In the Akita repo that may
   hold, but the paper describes, proves (App. C) and benchmarks (Table 9) the full combination — four-square slack
   (Aerie) + masked structured projection + bimodal rejection + attempt loop — running in Whiteout's masked prefix, and
   says the code is on `a16z/aerie` `whiteout/e2e` (ec0b80c). That branch was not in the eight research passes.
2. **Provenance of four squares.** Not LNP22 (binary slack, fn. 8 and §5.2) and not BLNS23 (black-box LNP22). It is
   Aerie §2.5 / Lemma 2.1. `07-papers.md` items 3 and line 96 should be corrected for BLNS23.
3. **§5 item 2, second option ("keep y_Π hidden and hand its shortness to the existing ZK tail").** The tail gives a weak
   opening only; exact shortness in the residual comes from fold k's range sumcheck. The sound hidden-projection design
   is the committed-bits one (§4 (ii′) above).
4. **§5 item 2, first option ("reveal a simulatable Π(W + mask)").** The paper's form is `w + β·Π(W‖slack)`: the mask lives
   in projection-output space (c_T ≈ 160–180 entries), not witness space, is committed with a sign before the seed, and
   needs rejection sampling with a hidden attempt loop. "Size the lift for the sum" is right; the measured price is ≈ 5
   bits (≈ 9 before re-shaping).
5. **§5 item 3 ("one-shot caps … deterministic bound").** Consistent with the paper's requirement, but note that the
   masked projection itself is *not* one-shot in the paper, and that the paper's one-shot fold sizing is a Hoeffding
   tail (Lemma 4.1), not a deterministic bound. An ℓ2 one-shot lemma is new work.
6. **§3 "Per-level selection is kept" / §6 phase ordering.** A level in the clear `ProjectedL2` mode reveals `y_Π` and
   exact norms, so it violates Def. 3.2 (C2) and property 4; Whiteout's planner must refuse such levels at folds ≤ k
   until the masked variant exists. Conversely, the clear mode can be used immediately in Whiteout's completion opening,
   which the plan does not mention and which is where ≈ 70 KiB of a Whiteout proof sits.
7. **§4 planner constraints.** Add from the paper: the fan-in condition (14) per layer, the second planner inequality
   `2^{ν} Q < (q − Q)²`, the 64-bit accumulator bound `1,849·2^{ν}·M ≤ 2^63 − 1`, and the validity window of the default
   shape (`H ≤ 2^72`, `ν ≤ 24`). The plan's figures `Q/H ≈ 2^10–2^15`, "≈ 2 bits for the 2^-129 tier", "≈ 0.9M lookups",
   "0.5–0.9 kB" and "64-bit: H ≲ 2^49–2^51" all agree with pp.64–65.
8. **§3 step 3 ("each |y| … against the plan").** The paper's soundness predicate is only the per-group squared norm
   `E(y_{Π,g}) ≤ C_z`; coordinate caps are an implementation overflow guard (`β_∞`), not part of the theorem.
9. **§2 gap 1** is answered in shape by the proof of Lemma 4.3 (p.69): fix the table by the opening certificate at the
   input of `seed_Π`, split on `E ≥ Q` / `H < E < Q`, then one affine-in-γ residual. Gap 2 (the probability statement) is
   Thm 2.10 + Lemma B.1/B.2 with Aerie's Lemma A.5 certificate; the paper states it but the numeric certificate is still
   external (exact-rational computation; Aerie mentions a Lean formalization "We will make … publicly available").
10. **W2 detail.** The paper mentions both radix-8 and radix-16 salts/digits in masked folds (p.12, p.21); it does not pin
    basis 8. The 2^-136 figure is `δ_fold` in the "Concrete privacy margin" paragraph (p.42).
