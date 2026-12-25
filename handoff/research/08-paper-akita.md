# 08 — Akita paper (ePrint 2026/1983) vs. the projected-L2 plan

Sources read (extracted text, with one PDF page checked to confirm that PDF page = printed page):

- Akita, 2026/1983, 179 pp. `papers/oc/p-2026-1983/paper.txt` (line numbers `L…` below refer to this file; `p.N` is the PDF/printed page).
- Hachi, 2026/156. `papers/oc/p-2026-156/paper.txt`.
- Greyhound, 2024/1293. `papers/oc/p-2024-1293/paper.txt`.
- Reader comments JSON in `papers/oc/comments/` (fetched 2026-12-25; all authored by one bot account, "Future Work"; treated as unverified pointers).

Everything marked **[inferred]** is my reading, not a statement in a paper. Nothing was posted anywhere.

---

## 0. Verdicts

| Claim | Verdict | One-line reason |
|---|---|---|
| C1 (bounds needed on exactly `z`, `t̂`, `ê`; not on `ẑ`, quotient digits, alignment) | **Confirmed, with three nuances** | Def. 10.22 / Lemma 10.23 / Table 3 need: a norm on `ι(c̄)s = Δz` (A), the certified alphabet of `t̂` (B), of `ê` (D), and `{−1,0}` for compression digits (F/H). `ẑ` is bounded only as the *mechanism* that bounds `z = Gẑ`. Nuances: (i) compression digits are a fourth bounded object; (ii) padding that is an input column of F/H is covered by the binariness span; (iii) in the paper the digit range of `ẑ` also carries the no-wrap premise of the norm check, so it is not free to drop. |
| C2 (exact Euclidean response check exists, fused with the range sum-check, no-wrap from digit ranges) | **Confirmed** | §2.8 (overview, p.19–20), §6.2 (p.49–52), Lemma 6.3/6.4, Prop. 6.5, Lemma 10.34. It is on `z` only, and "The digit range check remains in force for every witness segment". |
| C3 (fold = weak reduction, norm check = separate strong reduction) | **Confirmed in substance; "separate" is wrong in structure** | The paper says the weak fold and strong checks are *nested*, not sequential, and it does not use the strong-then-weak composition theorem as a black box (p.91). |

---

## 1. What must be bounded, in which norm, and for what

### 1.1 The weak opening and weak binding (Akita)

**Definition 10.22 (Weak opening for one fold), p.83:**

> "A weak opening of the fixed folding statement contains (s_{g,c,i}, t̂_{g,c,i}, ê_{g,c,i}, c̄_{g,c,i}) for every (g,c,i) and all active compression-chain openings. […]
> (i) Weak certificates. Each c̄_{g,c,i} is a unit in S_g and, for fixed challenge- and response-difference bounds, satisfies ‖ι_g(c̄)‖₁ ≤ κ̄_{1,g}, ‖ι_g(c̄)s‖_{∞,coef} ≤ β̄_{∞,g}. On a Euclidean route it also satisfies ‖ι_g(c̄)‖_{mul,2} ≤ κ̄_{mul,2,g}, ‖ι_g(c̄)s‖_{2,coef} ≤ β̄_{2,g}.
> (ii) Source. The source blocks, inner-image digits, and B/F openings satisfy Definition 10.21.
> (iii) Opening path. The scheduled shared D/H path authenticates the ordered vector ê := concat(ê_0,…,ê_{G−1}) against v_pub […]
> (v) Alphabets. Every digit vector lies in the alphabet certified for its segment."

Note what is *absent*: no bound on `s` itself, none on `ẑ`, none on quotient digits. The "digit vectors" of a weak opening are `t̂`, `ê` and the compression-chain digits.

**Lemma 10.23 (Weak binding for one fold), p.83:**

> "If they differ on any semantic block witness s_{g,c,i} or carried digit vector, then one can deterministically output a short nonzero kernel vector for A_g, B_g, D, or one of their compression maps. A collision other than for A_g is bounded by the diameter of the corresponding verifier-certified alphabet. For A_g, […] set r_i := ι_g(c̄_i)s_i and r′_i := ι_g(c̄′_i)s′_i […] The kernel vector z_A satisfies all of the following bounds:
> ‖z_A‖_{∞,coef} ≤ ‖c̄′_i‖₁‖r_i‖_∞ + ‖c̄_i‖₁‖r′_i‖_∞ (174)
> ‖z_A‖_{2,coef} ≤ min{ ‖c̄′_i‖₁‖r_i‖₂ + ‖c̄_i‖₁‖r′_i‖₂ ; ‖c̄′_i‖_{mul,2}‖r_i‖₂ + ‖c̄_i‖_{mul,2}‖r′_i‖₂ ; ‖c̄′_i‖₂‖r_i‖_{mul,2} + ‖c̄_i‖₂‖r′_i‖_{mul,2} } (175)
> Consequently […] ‖z_A‖_{∞,coef} ≤ 2κ̄₁β̄_∞ (176), ‖z_A‖_{2,coef} ≤ 2 min{κ̄₁β̄₂, κ̄_{mul,2}β̄₂, κ̄₂β̄_{mul,2}} (177)."

Proof (p.84): "Digit paths. Apply Lemma 4.3 to every B_g/(F_{g,j})_j chain and to the shared D/H chain. A difference in carried digits gives the corresponding matrix collision with the stated alphabet diameter. Source blocks. Assume therefore that all carried digit vectors agree […] z_A := ι_g(c̄′_i)(ι_g(c̄_i)s_i) − ι_g(c̄_i)(ι_g(c̄′_i)s′_i)."

### 1.2 Exact collision formulas the paper states

| SIS instance | ℓ∞ form | ℓ2 form | Where |
|---|---|---|---|
| **A** (nonterminal) | η_A = 2κ̄₁·Δ_f^cert, with Δ_f^cert = (b⋆−1)(b_z^{δ_f}−1)/(b_z−1) (50),(78); "radius p_A = ∞, η_{A,∞} = 8κ₁Z_∞" (Cor. 10.35(i)); with an ℓ1-mass-ω family "η_{A,g} = 4ω_g Δ^cert_{f,g}" | "η²_{A,2} = 64Γ²S_max" (Cor. 10.35(ii)); general: "‖z_A‖²_{2,coef} ≤ 64 min{κ₁²Z₂², Γ²Z₂², κ₂²Z_mul²}" (179) | p.38, p.45, p.85, p.90 |
| **A** (terminal) | "η_{A,term,∞} = 8κ_{1,term}Z_{∞,term}" (181) | "K_{mul,2,term} = 2Γ_term, B_{2,term} = 2√S_{max,term}, η²_{A,term,2} = 64Γ²_term S_{max,term}" (182) | p.87 |
| **A** across opening profiles | E_∞(ν,ν′) := K_{1,ν′}B_{∞,ν} + K_{1,ν}B_{∞,ν′} (164) | E_{2,1} := K_{1,ν′}B_{2,ν}+K_{1,ν}B_{2,ν′}; E_{2,2} := K_{mul,2,ν′}B_{2,ν}+K_{mul,2,ν}B_{2,ν′}; E_{2,3} := K_{2,ν′}B_{mul,2,ν}+K_{2,ν}B_{mul,2,ν′} (165); η_{A,C} = max over pairs (166). "The Euclidean choice is admissible only if P(ν,ν′) ≠ ∅ for every ordered pair in C." | p.79–80 |
| **A** with response chunks | Δ^cert_Σ := Σ_j Δ^cert_{rsp,j}; "η_{A,chunk} = 2κ̄₁Δ^cert_Σ" (242)–(245) | not given (chunking is ℓ∞-only in the analysed family) | p.111 |
| **B** | "η_{B,g} = b⋆ − 1" (49); MSIS_{q,d_B}(n_B, m_B, b⋆−1) for the single slice-width matrix; cross-profile: η_{K,C} := max_{ν,ν′} max_{x∈D_{K,ν}, y∈D_{K,ν′}} ‖x−y‖_{∞,coef} (167) | **none in the paper** | p.36, p.38, p.80 |
| **D** | "the diameter b⋆ − 1 of the balanced alphabet certified at level h" (occurrence-local) | **none** | p.80 |
| **F, H** (compression) | 1 ("Every compression map has input alphabet {−1,0} under all scanning profiles […] the fused binary constraint certifies the complete input span") | none | p.80, Lemma 4.3 p.37 |

Table 3 (p.80) gives p_I = ∞ for B, D, F, H and "∞ or 2" only for A. §3.3 (p.24): "Akita uses the coefficient-ℓ∞ problem for digit-alphabet collisions. An inner-commitment collision may instead use the Euclidean problem when the verifier certifies the required response norm, through one of the three pairings of Lemma 3.1."

So the plan's `64·γ²·C_Z` is exactly Cor. 10.35(ii) / (182). The plan's `4·C_T`, `4·C_E` (Euclidean B and D) are **not in Akita**; they are Greyhound's original form (§1.4).

Where the factor 8 comes from (Cor. 10.35 proof, p.90): "Taking two accepting openings doubles the challenge and response radii. The two terms that clear their weak-opening denominators supply the remaining factor of two."

Cor. 10.26 (p.85) also matters for an L2-only design: "Take centered integer lifts of the challenges and accepted responses, and form their differences over Z without reducing them modulo q. […] The argument does not assume that coefficient-wise reduction contracts a convolution operator norm and requires no no-wrap premise."

### 1.3 Object by object

**`z` (un-hatted response).** Hypothesis of Def. 10.22(i) through `ι(c̄)s = z^{(q,1)} − z^{(q,0)}` (Thm 10.31 proof, p.88–89: "which the certified response digits bound by Δ^cert_{f,g} and which satisfies any enforced Euclidean bounds"). Norm: ℓ∞ on the coefficient route, ℓ2 on the Euclidean route. Use: A collision only. At the terminal on the Euclidean route there is *no* coefficient bound at all: "On the Euclidean route, the norm check imposes no additional coefficient bound" (App. L.2, p.174), and "the verifier checks its scheduled coefficient-wise or squared-norm bound directly" (§8.2, p.61). So the paper already runs an L2-only A instance (terminal), which supports C1 for `z`.

**`ẑ` (response digits).** No lemma takes a bound on `ẑ` as a binding hypothesis. Its range is used only to derive the bound on `z`: "The next level certifies only that each transmitted digit lies in the possibly wider balanced base-b⋆ alphabet. Recomposition of an arbitrary accepted digit vector therefore gives the verifier-enforced coefficient envelope β^cert_fold = (b⋆/2)(b^{δ_f}−1)/(b−1)" (77), p.45; Remark 10.24 (p.84): "the folded response planes are bounded by the recomposition (77) of the certified alphabet, not by the norm of the honest response". Canonicity is not assumed: the honest prover uses canonical base-b digits, the verifier certifies only base-b⋆ membership, and the two differ (App. K.5, p.173). **But** on the Euclidean route the digit ranges of `ẑ` are the no-wrap premise (§2 below).

**`t̂` (inner-image digits).** Hypothesis of Def. 10.21(iii) ("every inner-image and compression-chain digit lies in the alphabet fixed by the commitment contract") and Def. 10.22(v). Norm: ℓ∞ (alphabet diameter b⋆−1). Use: B collision, so that `t̂` agrees across branches and then `A s = G t̂ = A s′`. Important operational rule (Remark 10.24, p.84): "A collision norm is thus a property of the level that scans a segment, not of the level that commits it." The `t̂` scanned at level h+1 are the inner-image digits of the commitment *being opened* at level h. Consequence **[inferred]**: switching the shortness mode of the level that scans a commitment's `t̂` changes the B instance of a commitment that may already be frozen (root commitments, setup-prefix commitments; §4.6 p.37: "Choosing that alphabet only at opening time cannot repair a matrix rank fixed earlier").

**`ê` (partial-evaluation digits).** Def. 10.22(iii),(v). Norm ℓ∞, diameter b⋆−1, occurrence-local. Use: D collision so that the partials fixed by `v_pub` before the fold challenges are the same across fold-challenge children.

**Compression digits `û_j`, `v̂_j`.** Must be in {−1,0}: Lemma 4.3 (p.37) hypothesis "with every coefficient of both ξ̂_j and ξ̂′_j in {−1,0} for every j, as certified by the fused binariness check on its complete digit span". "The range check at the common balanced alphabet does not by itself justify the compression maps' collision bound of one; the fused constraint w(w+1) = 0 supplies it" (p.37). The span includes padding: App. G (p.152) "m_j counts ring elements in its complete binary digit vector, including padding. The fused binary constraint covers every coefficient of that vector".

**Quotient digits.** No bound is used. The ring-switch lift is over Z_q[X], not Z[X] (Lemma 3.4, p.26: "M̃w̃ = h̃ + (X^d+1)r in (Z_q[X])^n"); soundness holds "for any choice of quotients" (Lemma 7.1(2), p.56). The paper says so directly when it defines the exact branch relation (p.89): "Conditions (ii) and (iii) do not depend on the quotient entries of w, which enter only through their alphabet in (i)." Their alphabet enters only because the range check is uniform over the whole table; no downstream lemma reads it **[inferred from Def. 10.22 and Cor. 10.32]**.

**Alignment / zero suffix / algebraic padding.** Not constrained to be zero: "The decoder imposes no zero condition on an algebraic-padding cell included in the commitment" (Def. 10.21, p.82); "Recording an honest padding embedding does not assert that every algebraic decommitment lies in its image" (p.30); the alignment zeros "are part of the committed vector" (p.44, p.174) and only pass through the uniform range check. Nuance **[inferred]**: any cell that is an *input column* of B, D, F or H must be inside that matrix's norm predicate. For L2 sums this is the analogue of the paper's rule for `z`: "The index set in (82) contains every coefficient used by A exactly once; the norm is not taken per ring row or per witness part" (p.49).

**Source `s` of the next level (the committed table `W` itself).** Never bounded for soundness. Remark 10.41 (p.96): "The source vector recovered by fold-challenge subtraction contains an inverse challenge difference and need not be the canonical, short gadget decomposition […] Recovering the canonical commitment state would require a separate canonicality or source-shortness argument […] Akita does not claim it."

### 1.4 Hachi and Greyhound

**Hachi, weak opening and Lemma 7 (p.16):** a weak opening is (s_i, t̂_i, c_i) with "‖c_i·s_i‖ ≤ β̄, ‖c_i‖₁ ≤ ω̄, c_i ∈ R_q^×, A s_i = G t̂_i, B t̂ = u and ‖t̂‖_∞ ≤ γ̄". "Lemma 7 (Weak Binding). […] outputs a vector z […] such that [A | B]z = 0 and 0 < ‖z‖_∞ ≤ max(2ω̄β̄, 2γ̄)." Lemma 8 (p.17–18): "(β̄, ω̄, γ̄) := (2b^k, 2ω, b) […] or solve MSIS_{q,d,n_B,δ2^r n_A,2b} or MSIS_{q,d,n_D,δ2^r,2b}", and its proof begins "let us reconstruct the vector z^{(j)} := J ẑ^{(j)}. Then, we have ‖z^{(j)}‖_∞ ≤ b^k". So in Hachi too, `ẑ` is bounded only to bound `z`.

**Greyhound, Lemma 2.11 (p.11–12) is stated in ℓ2:** weak opening "‖c_i·s_i‖ ≤ β̄, ‖c_i‖₁ ≤ κ̄, […] ‖(t̂_1,…,t̂_r)‖ ≤ γ̄"; "outputs a vector z ∈ R_q^{m+nδr} such that [A | B]z = 0 and 0 < ‖z‖ ≤ max(4κ̄β̄, 2γ̄)" (the proof line gives "‖c_j c′_j (s_j − s′_j)‖ ≤ ‖c′_j(c_j s_j)‖ + ‖c_j(c′_j s′_j)‖ ≤ 2κ̄β̄"). The verifier's check is one joint Euclidean bound on (ŵ, t̂, z) with `z` *not decomposed* (eq. (8), p.16), and the parameter table (p.20) has "γ̄: ℓ2 norm of z, γ̄ := sqrt(b₁²(n+1)δ₁rd + (rκb₀)²δ₀md); β̄: ℓ2 norm bound on extracted witness, 2γ̄". Lemma 3.2 (p.14): "or z ∈ R_q^{(n+1)δr} so that [B | D]z = 0 and 0 < ‖z‖ ≤ β̄."

So "exact L2 on `z`, `t̂`, `ê` and nothing else" is Greyhound's original relation. Akita's own benchmark recalibrates Greyhound "under Euclidean SIS collision bounds" for every matrix role (p.117). The Euclidean B/D collision `2‖t̂‖`, `2‖ê‖` is therefore established in the lineage, but absent from Akita's inventory.

---

## 2. How the paper's exact L2 check works

**Statement (§6.2, p.49).** With π: [N_A]×[δ_f] → [|w^{(h+1)}|] the injective map onto the `ẑ` cells,

> "z^Z_u := Σ_{a<δ_f} b^a w^{(h+1)}(π(u,a)) (81). Reducing z^Z_u modulo q gives coordinate u of the ring vector z = G_{b,m_A}ẑ. Centered reduction cannot increase its absolute value. Hence the exact integer quantity E_int(ẑ) := Σ_u (z^Z_u)² satisfies ‖z‖²_{2,coef} ≤ E_int(ẑ) (82). The Euclidean route requires the exact statement E_int(ẑ) = E_resp and E_resp ≤ S_max (83)".

`E_resp` is sent in "the canonical fixed-width unsigned encoding determined by S_max"; "The verifier rejects any noncanonical encoding and any decoded value outside [0, S_max]."

**Direct variant (p.50).** "A sum-check proves an equality in F_q. It determines the integer squared norm when both sides lie in [0,q), which the schedule checks in advance from the certified digit ranges. […] U_dir := N_A (Σ_a b^a B_{dig,a})² (84). The direct route is admissible only when max{U_dir, S_max} < q." Proves Σ_x z_int(x)² = E_resp (85).
**Lemma 6.3:** "Assume the range check accepts, the map π is injective with the scheduled image, and max{U_dir, S_max} < q. Then (85), together with the verifier's canonical decoding and comparison against S_max, implies E_int(ẑ) = E_resp ≤ S_max over the integers." Proof (App. D.1, p.141): "The accepted digit ranges place the left-hand integer in [0, U_dir], while canonical decoding and the public bound place the right-hand integer in [0, S_max]. Both intervals lie in [0,q), so equality of their residues in F_q is equality in Z."

**Digit-expanded ("limb") variant (p.50).** For fields where the square sum exceeds q: claims p_{t,a,a′} := Σ_{u∈I_t} z_a(u)z_{a′}(u) over public segments I_t with "|I_t| B_{dig,a} B_{dig,a′} < q/2" (87); "The verifier takes the unique centered integer lift p̄_{t,a,a′} ∈ (−q/2, q/2) and reconstructs E_resp = Σ_t (Σ_a b^{2a} p̄_{t,a,a} + 2Σ_{a<a′} b^{a+a′} p̄_{t,a,a′})" (88). Lemma 6.4, Prop. 6.5. N_pair = |{I_t}|·δ_f(δ_f+1)/2 (89). This is the 32-bit-field tail route (§2.8, p.19).

**Fusion (p.51).** "The norm proof shares the last sum-check of the range tree. The prover sends the norm claims after the earlier range-tree stages, immediately before this last sum-check". One sum-check for "Σ_x (P_rng(x) + ζ_norm P_norm(x)) = C_rng + ζ_norm C_norm" (90). "Fusion adds no sum-check rounds. The direct norm term has degree two and each digit-pair term degree three […] the fused stage uses the standard compressed format, which sends d_i + 1 field elements per round, one more than the equality-factored range message".

**Virtualisation onto the committed digits (p.51).** "η_norm z̃_int(r_virt) = η_norm Σ_{u∈[N_A]} eq(r_virt,u) Σ_a b^a w^{(h+1)}(π(u,a))" (91), merged into the Stage-2 relation sum-check (93). This is the plan's `K_virt(·; r_A)` term.

**Soundness accounting.** Lemma 10.34 (p.90): "an accepting range check, Stage 1 norm check, Stage 2 binding to the response digits, and integer reconstruction imply E_int(ẑ) = E_resp ≤ S_max, ‖z‖²_{2,coef} ≤ E_resp", extra error 2/|E| (direct) or (N_pair + δ_f)/|E| (digit-expanded).

**Does the paper discuss dropping the range proof, projections, or L2 for `t̂`/`ê`? No, on all three.**

- "The digit range check remains in force for every witness segment" (p.49); "On the Euclidean route, the same digit ranges remain in force and the next level additionally certifies E_int(ẑ) ≤ S_max" (p.45).
- "PikkuFold also proves a concrete modular Johnson–Lindenstrauss theorem; Akita uses no Johnson–Lindenstrauss projection" (p.10).
- B and D are ℓ∞ only (Table 3).
- Scope restriction (F1, p.64): "Nonterminal folds at levels 0 and 1, if present, use direct coefficient packing and coefficient-ℓ∞ response bounds […] The Euclidean route is used only for one recursive-witness response, at an evaluation-trace fold after setup openings and response chunking have ended, or at the terminal." §5.1 (p.40): "For simplicity, the squared-norm route is used only for a single recursive response". The paper frames these as simplifications ("the commitment and offloading identities do not require them", p.64). In the running example the L2 check is used at levels 4, 5 and T only (Table 2, p.18).

Hachi does discuss the trade-off the plan is built on (Hachi p.26): "although the sumcheck-based approach provides a faster verification time, reducing witness length after a single operation is slower. The reason is that we have to pick relatively small base b, as the sumcheck proof size consists of O(b) field elements. This implies longer decomposition δ, and thus longer witness for the next round. On the other hand, the random projection approach allows larger bases b (at a fairly small cost), which makes δ concretely smaller. This allows LaBRADOR to recurse further until the final witness is cheap enough to send in the clear (≈ 30KB)." And its stated reason for avoiding projections (Hachi p.3): "The main disadvantage of the random projection methodology is the verification time. […] the verifier has to operate on the projection matrix J of size O(λ·md) – linear in witness length".

---

## 3. From "sum-check accepted" to "integer identity on the extracted witness"

This gap (plan §2, gap 1) is closed in the paper. The argument has four parts.

**(a) What the strong checks deliver: the "exact branch relation" (p.89).** For a prefix ξ ending before α (so it contains the fold challenges and the successor payload) and a table w:

> "(i) every entry lies in the alphabet certified for its witness segment, and in {−1,0} on I_bin;
> (ii) every row of the schedule's mode-selected relation (Figure 5) holds as an identity in its native ring […];
> (iii) on a Euclidean route, the response digits in w satisfy E_int(ẑ) ≤ S_max.
> […] (a) It can be decided in polynomial time from ξ and w, so an extractor can test it. (b) It refers to no later challenge and to no short opening of the successor payload, so it is a property of the pair (ξ, w) alone. […] (c) It refers to no norm message."

**(b) Which table.** The table is not the prover's; it is decoded from the successor source that the *next* level's extraction authenticates (p.96): "a successor source σ is the data that an opening of the receiving level attaches to the payload bound in step 3, that is, the outgoing source that the recursive extractor authenticates. […] The decoder fixed by the schedule maps σ to a table w_σ on {0,1}^{μ′}". Two certificates with the same input at α and different sources give a kernel vector (Cor. 10.25).

**(c) Fiat–Shamir route: tests, not interpolation.** p.91: "Once the outgoing source is authenticated, the exact branch relation is a decidable property of it, and the checks between the outgoing commitment and the next fold challenge are public-coin tests of it. The Fiat–Shamir extractor tests the relation instead of interpolating". Lemma 10.42 (p.97) builds, for each fixed σ, a bit D(ξ;σ) and bad sets Bad_t(ξ;σ) with round-by-round soundness. The checkpoint is "the ring-reduction challenge α of every nonterminal level. It immediately follows the fold challenge and is the first challenge after the successor payload" (p.96).

**(d) The integer step itself (Lemma 10.42 proof, "Integer norms", p.98):**

> "Suppose that the norm obligation is false, so that the response digits lie in their ranges and E_int(ẑ_σ) > S_max, and that no verifier check fails on the prefix extended by the norm claims. The norm obligation is replaced by the field identities that the claims state. On the direct route, both sides of (85) are integers in [0,q), as in the proof of Lemma 6.3, and the decoded E_resp ≤ S_max differs from E_int(ẑ_σ), so the identity tested by the norm term is false. […] This holds for every choice of the norm claims, so the transition has an empty bad set, although the claims may depend on all earlier challenges."

The pending obligation is written "R_dig(σ) ⟹ E_int(ẑ_σ) ≤ S_max, where R_dig(σ) states that the response digits of w_σ lie in their certified ranges" (p.97). Remark 10.43 (p.98): "The ring reduction and the integer norms are the two Akita-specific transitions".

**Consequences for the plan [inferred].**

1. The range identity needs no no-wrap argument (membership of a field element in a root set). The norm identity does, and the paper gets it from `R_dig`. Removing the range proof removes `R_dig`; the projection has to supply the replacement premise "‖w_σ‖² (centered lift) < Q_W".
2. That replacement is a *new kind of transition*: the paper's integer-norm transition has an empty bad set; a projection has a non-empty bad set of statistical mass ε_Π over `seed_Π` (the event "‖w_σ‖ too large but ‖Π w_σ mod q‖ passes"). It fits Def. 10.16(vii) (p.77), which only asks for "a set Bad_j(ξ;w) ⊆ supp Ω_j of probability at most ε_j", and the table of Remark 10.43 would gain one row.
3. ε_Π is not of the form c/|E|, must be added to ε_int(sch) (194), and is multiplied by (Q_max+1) in the budget "(Q_max+1)ε_int(sch) ≤ 2^{−λ_FS}" (195), p.93. "The budget (195) does not use this factor [proof-of-work]" (p.71); the sharper address sum (211) may take a 2^{−g} factor at a protected site (Remark 10.18, p.78). A 2^{−136} lift error with zero PoW bits is consistent with the per-site target "2^{−g}D_alg 2^{−C} ≤ 2^{−128}" (146), but the schedule's claimed λ_FS has to be recomputed with it.
4. The *complete-tree* extractor (Thm 10.31/10.40) interpolates the strong checks ("Lemma 10.13 forces every Boolean range residual to be zero", p.91). A statistical projection test has no small special-soundness arity, so only the checkpoint route (Prop. 10.44, Thm 10.45/10.46) carries over; the spec should argue on that route.
5. Def. 10.16 requires "every plain stage to lie in a segment", and a segment starts at its checkpoint. If `seed_Π` is drawn after the successor commitment and *before* α (plan steps 2–4), then `seed_Π`, not α, is the first challenge after the payload and must be the checkpoint stage (or be drawn after α).
6. The relation must stay "a property of the pair (ξ, w) alone". Exact integer norms of the centered lift of `w_σ` are, so the three caps S_Z, S_E, S_T can replace (i) and (iii).

---

## 4. Does any proof step need per-coordinate (ℓ∞) smallness?

| Step | Uses ℓ∞ smallness? | Detail |
|---|---|---|
| A collision | No | (175)/(179) are pure ℓ2 statements; Cor. 10.26 "requires no no-wrap premise". The terminal already runs with no coefficient bound (p.174). |
| B, D collisions | Only as the choice of norm | The argument is "two accepted digit vectors with the same image" (Lemma 4.3); nothing depends on the alphabet beyond the diameter. With L2 it becomes ‖Δ‖₂ ≤ √C + √C′, as in Greyhound. B slicing survives: "the kernel vector restricts to some nonzero slice. Padding that restriction with zeros […] gives a nonzero kernel vector of B itself with the same norm" (p.37); the ℓ2 norm of a restriction is at most the total **[inferred]**. Cross-profile classes need √C_ν + √C_ν′ in place of (167) **[inferred]**. |
| F, H collisions | **Yes** | Needs {−1,0} on the complete input span. Keep the predicate. In the paper it has no challenge point of its own: "it is evaluated at r_virt, whose coordinates are the challenges of the last range sum-check" (p.98). Without a range sum-check it needs its own point (the plan already says so). |
| Gadget recomposition / canonicity | No | Explicitly disclaimed (Def. 10.21 "requires neither the canonical gadget decomposition of s_{g,c,i} nor a decoded vector in the image of an honest padding map"; Remark 10.41). |
| Quotient lift | No | Over Z_q[X]; any quotient entries (Lemma 7.1). |
| Challenge-difference invertibility | No (challenge-set property) | "every nonzero such difference is therefore invertible once 2c_max < q^{1/s_split}/√s_split" (p.23). |
| Subring embedding (packing folds) | No | Lemma 4.2 (p.33): "‖ι(c)‖_p = ‖c‖_p for p ∈ {1,2,∞}" and "‖ι(c)‖_{mul,2,R} = ‖c‖_{mul,2,S}"; "Lemma 4.2 also supplies the multiplication-operator bound used by a Euclidean security analysis; whether the schedule enables that response certificate is a separate admissibility decision" (p.34); Cor. 10.35: "no lane or extension-degree factor is added". |
| Extension-field packing ψ (k > 1) | No, but a factor appears | "packing can increase the coefficient ℓ∞ and ℓ1 norms by a factor of at most 2 and the ℓ2 norm by at most √2 […] They apply only to a bound stated before ψ. A norm stated on the centered ring coefficients of a folded response z, or on the ring coefficients reconstructed from its digits ẑ, is already measured in the ring-coefficient space of Module-SIS and receives no further factor" (p.23). Exact identity (329), p.170: ‖c‖₂² = Σ(a²_{t,0}+b²_{t,0}) + 2Σ_{j≥1}(a²_{t,j}+b²_{t,j}). Matters for honest source energy on the 64-bit field (k = 2). |
| Integer lift of the norm identity | **Yes, in the paper** | U_dir and (87) are built from per-digit bounds B_dig,a. This is the one place the projection must replace. |
| Response chunking | ℓ∞ in the paper | Triangle bound over chunks, factor N_chunk (p.111): "The factor N_chunk enters here because the aggregate rows do not identify which chunk changed". (C1), p.64: "A Euclidean certificate bounds the complete reconstructed response used by that equation." An exact norm of the aggregate z_Σ would avoid the factor **[inferred]**. |

Design notes that follow from the paper's own lemmas **[all inferred, not in the paper]**:

- *Digit-expanded reconstruction with an L2 premise.* If ‖W‖² ≤ Q_W, then for any two digit planes |Σ_u z_a(u)z_{a′}(u)| ≤ Q_W by Cauchy–Schwarz, with no segment partition. So the paper's (86)–(88) work under the single condition Q_W < q/2, replacing the plan's condition `C·b^{2(δ−1)}·Q_W < q` at the cost of δ_f(δ_f+1)/2 claims. This is a third option for the 64-bit field beside "more decomposition" and "a dedicated Z projection".
- *Binariness as a sum.* For integers, w(w+1) ≥ 0 with equality iff w ∈ {−1,0}. Under the same integer lift, Σ_{x∈I_bin} w(x)(w(x)+1) = 0 over Z already forces the compression predicate, without an equality point (needs 2Q_W < q).
- *Recomposition operator norm.* The plan's bound ‖Gẑ‖² ≤ (Σ_j b^{2j})‖ẑ‖² is the quantity the paper records as a past error source in RoKoKo (App. J.2, p.162): "For ℓ digits in radix 2^k, recomposition has Euclidean operator norm ρ_{k,ℓ} = (Σ_{i<ℓ} 2^{2ki})^{1/2}. The earlier implementation used k^{ℓ−1} instead. This underestimated extraction norms […] and […] checks used to justify lifting modular norm identities to integer bounds."

---

## 5. Completeness

**Framework (§10.2).** Honest admission (Def. 10.5, p.72): HAdm(z) := Enc(z) ∧ (‖z‖²_{2,coef} ≤ S_max on the Euclidean route), where Enc is "membership of the centered integer coefficients in the exact scheduled encoding domain", i.e. "the canonical decomposition fits in δ_f planes". Nonce retry: "A retry resamples the whole tuple, and the verifier enforces the common nonce limit" (p.44). Lemma 10.7: failure q_h(τ)^{N_try,h} conditioned on the prefix. The bound must be uniform over histories (p.73): "The retries at stage h reuse the sources fixed by τ, so the power in Lemma 10.7 must be taken before averaging over τ. An average bound does not suffice". Escape hatch (p.74): "Splitting the expectation […] gives ξ_h = η_h + δ_h^{N_try,h}. Since retries keep the prefix fixed, η_h is charged once rather than raised to the retry count. A proved high-probability bound on recursive source squared norms can thus replace a deterministic one."

**Three routes (p.74):** "1. Deterministic envelopes […] (Corollary K.9). 2. Tail bounds […] (Corollary K.10). 3. The response model of Appendix K.3 proposes the bounds […]. Its Gaussian surrogate motivates (152) but does not prove it for the actual integer response. The first two routes are certified […] Our optimized later-fold bounds use the third route, through the per-response premise (340)."

**What is heuristic.** Only later-fold completeness. §2.8 (p.20): "For later folds only, a Gaussian-inspired model proposes encoding thresholds and squared-norm bounds. Its predictions are not proved conditioned on the earlier transcript, so completeness for those parameters rests on the explicit premise of Appendix K.3. If the model is optimistic, the honest prover may exhaust its retries; extraction still uses the bounds actually enforced." §14 (p.121): "the response-model premise used for optimized later-fold schedules is heuristic. We would like to prove it rigorously or, failing that, to quantify the precise cost of switching to rigorously proven bounds (which can still be average-case rather than worst-case)." Soundness never depends on it (Thm 10.40: "The theorem makes no assumption about the distribution of honest responses").

**The provable L2 completeness the plan wants already exists as lemmas:**

- Lemma K.6 (p.165): ν₂(D) := λ_max(E_{c←D}[Mul(c)ᵀMul(c)]); "E[‖c∗s‖₂²] ≤ ν₂(D)‖s‖₂²"; for independent centered challenges "E‖Σ_a c_a∗s_a‖₂² ≤ Σ_a ν₂(D_a)‖s_a‖₂²".
- Lemma K.7 (p.166): for a fixed-weight signed sparse base family of squared norm κ₂², and a negation-closed accepted family of fraction ≥ α with multiplication norm ≤ Γ: "E[c] = 0, ν₂(D) ≤ min{Γ², κ₂²/α}. […] For a nonnegative integer squared-norm bound S, the probability of exceeding it is at most μ/(S+1)." Proof: "Under the unfiltered base family, independent fair signs make the coefficient cross terms vanish, while the fixed total squared norm gives E[Mul(c)ᵀMul(c)] = κ₂² I. Conditioning a nonnegative quadratic form on an event of probability at least α increases its expectation by at most 1/α."
- Cor. K.10 (p.167–168): S_max ≥ μ/ε² gives a certified per-nonce bound; "No independence between different responses at the same level is required."
- Encodability follows from the norm when the cap is small enough (p.171): "For an integer response, the deterministic condition S_max,h,r < (T_h,r + 1)² is an alternative sufficient route: in that case the squared-norm event itself implies encodability."
- Cor. K.9 (p.167): deterministic envelopes D_{h,r} := (Σ_a Γ_{h,a}√E_{h,r,a})² give q^rsp = 0, "without a modeled-response assumption". "Without an operator filter one may always use Γ_{h,a} = K_{1,h,a}."

With the certified filters of Table 12 (p.155) — d = 64: counts (31,11), ‖c‖₁ = 53, T = Γ = 18, accepted fraction p₀ ≥ 0.2349; d = 128: counts (31,0), ‖c‖₁ = 31, Γ = 13, p₀ ≥ 0.4803 — Lemma K.7 gives ν₂ ≤ min(324, 75/0.2349 ≈ 319) and ν₂ ≤ min(169, 31/0.4803 ≈ 64.5) **[my arithmetic]**, against 75 and 31 unfiltered. The paper's own caveat (p.172): "the accepted-fraction bound of Lemma K.7 can be much larger than the modeled conditional mean."

**Why digits hurt provable completeness (App. K.4, p.172).** The certified digit-energy bound Σ_i g_{b,δ}(z_i) ≤ N·A_{b,δ}(θ) + θS (344) "remains valid in the presence of correlations, carries, and earlier nonce selection", but "The resulting bound need not fit the next fold's existing budget. Carry patterns allowed by the preceding coefficient and norm bounds can already contribute too much digit squared norm". With an undecomposed `z` the next level's source energy from the response is at most the enforced cap, so the deterministic source envelope E_a required by Lemma K.7 comes for free **[inferred]**. This is the strongest paper-side argument for the plan's "as little decomposition as possible".

**Conditions the paper lists for removing the model premise (p.172):** "history-conditional squared norms and local second moments for the individual source segments, together with a covariance bound for the actual filtered challenges […] Such a check would remove the modeled-response premise only for schedules whose proposed parameters satisfy all these conditions." The "local second moments" are needed only for the coefficient (Enc) event; an L2-only admission predicate needs the first and third only **[inferred]**.

---

## 6. Parameters

**Challenge families and operator norms.** Base family (§3.2, p.23): fixed counts n_a of magnitude a, "‖c‖_∞ = c_max and ‖c‖₁ = ω", difference bounds 2ω, 2c_max. Operator filter Acc_Γ accepts only ‖c‖_{mul,2} ≤ Γ; certified in App. H (Thm H.1 sandwich, Thm H.2 accepted-support floor). Table 12 values above; both families certified with |C₀|p₀ ≥ 2^128. Fold error W/|C^acc|.

**The two independent gains (14), p.20:** "64κ₁² N_A Z_∞² → 64κ₁² S_max → 64Γ² S_max. The Euclidean certificate supplies the first arrow. The second is available when accepted challenges satisfy ‖cz‖₂ ≤ Γ‖z‖₂ […] The coefficient path instead bounds the collision directly in ℓ∞ as 8κ₁Z_∞; the planner compares the resulting Module-SIS ranks, not the norm radii in isolation". Size of the box-vs-ball loss (343), p.172: "N_A Z_∞²/S_max ≈ 2 log(2N_A/ε_∞)".

**SIS pricing (App. G, p.148–152).** Floor: quantum ADPS16 (2^{0.2650β}) ≥ 2^128 per instance; family-wide λ_fam > 125. "Coefficient-ℓ∞ instances use the direct infinity-norm attack equations with LGSA for the reduced-basis shape. Euclidean instances use the Euclidean attack equations. […] the norm is part of the instance supplied by the reduction, not an estimator-side conversion." "Production LGSA rows also include the ordinary Euclidean attack when it applies". Euclidean lookup (p.151): scalar dims n_sc = rd, m_sc = m_A d, L_sc = √C₂; "The bound S_max already sums the squares of all m_A d input coefficients, so the input width appears only in m_sc; multiplying C₂ by m_A or d would count those coordinates twice. The Euclidean table is keyed by the squared quantity C₂ […] lookup uses the least supported power-of-two bucket Ĉ₂ ≥ C₂. […] If the table has no supported bucket, dimension, or rank, the Euclidean route is unavailable". The paper has Euclidean rows for the A role only; B and D would be new roles. The paper does not state the table's range (the plan's "d ≤ 512, 2^84" is a repo fact).

**Why the range basis is limited.** §2.3 (p.15): "A larger base b shortens the digit decomposition, but the warm-up's range polynomial Q_b has degree b. Checking it directly widens the sum-check messages and adds prover arithmetic at every fold. […] A larger base still allows larger digit differences in the binding analysis". §6.1 (p.47–48): b⋆ ∈ {4,8,16,32,64}; product-tree shapes (d₀,…) = (2,0), (4,0), (2,4,0), (4,4,0), (2,4,4,0), i.e. 1, 1, 2, 2, 3 sequential μ′-round sum-checks with round degree d_i + 1. Common-alphabet rule (p.47): "The schedule separately records those bases and a single common range parameter b⋆ […] The range proof certifies this common bound; it does not identify the positional base of any segment"; so B and D pay b⋆ − 1 even when b₁ < b⋆ (Remark 10.24: "the value b₁ − 1 would underestimate the adversary whenever b₁ < b⋆"). The split the plan proposes (positional bases vs. what is certified) already exists in the paper; under L2 the certified quantity changes from one alphabet to per-role energy caps.

**Sum-check accounting (Table 4, p.115).** Range product stage i: μ′ rounds, degree d_i + 1, d_i elements per round (equality-factored); final range stage with a norm route: d_i + 1 elements; fused relation: μ′ rounds, degree 3, 3 elements. Per-level error (189), p.92.

**Proof-size breakdown.** The paper gives **no** terminal-vs-per-level byte breakdown. It gives totals: 57.7–63.7 KB (32-bit field, 2^27–2^35 bits, Table 5 p.117), a planner estimate "from 63,453 to 66,250 bytes" when offloading is added (p.16), commitments of 128 bytes, "every proof below 100 KB" in Jolt. The plan's "≈ 65% terminal (≈ 50 of 77.7 kB)" cannot be checked against the paper. Running-example shape (Table 2, p.18): N_h = 524,288 → 56,149 (+8,192 setup) → 54,408 → 7,120 → 2,704 → 1,134 → terminal 634 ring elements at d_A = 128; contraction is weak from level 1 to 2 and roughly ÷2.4–7.6 afterwards.

**Stated motivation for the Euclidean route in the tail (p.16):** "Quotient-free relation checks and explicit Euclidean certificates also become attractive when the recursive material they remove exceeds the proof machinery they add."

**Benchmark aside (p.117).** When calibrating Greyhound the authors "correct the Johnson–Lindenstrauss norm check: the original dense-sign projection does not match the distribution required by the certified lower-tail bound. We replace it with a sparse-ternary projection and use the corresponding norm slack √(128/29) in place of √2". So the authors already treat projection distribution and slack as certified quantities.

---

## 7. Reader comments (data only; unverified bot summaries)

- **2026/1983 (Akita):** one comment (#3360), not an issue: Whiteout (2026/3534) compiles sum-check arguments over Akita into statistical ZK. Nothing on norm checks or soundness.
- **2026/156 (Hachi):** one open issue, medium (#2421): "Base-field specialization check is not binding" for extension degree k > 2 (Akita App. J.1). Not about norms. "Section 3.1's generic reduction is unaffected."
- **2024/1293 (Greyhound):** #1142 "Terminal LaBRADOR instantiation needs updated bounds": 2026/2898 notes that Greyhound's "PCS security theorem and evaluation-proof size estimates rely on its terminal LaBRADOR instantiation […] which requires updated terminal norm and extraction bounds; its C implementation uses Rademacher rather than ternary projections". #2423 (open, low): truncated-output Ring-SIS mapping in the C implementation (Akita App. J.2).
- Present in the same folder and relevant to the projection the plan relies on:
  - **2022/1341 (LaBRADOR)** #1139, open issue, high: "2026/2898 (Wang, Xiang) constructs a 448-variable binary R1CS counterexample where Section 5.4's parameter rule fails completeness, shows […] Figure 3's norm check have mismatches, and refutes the numerical bounds in Lemmas 4.1–4.2 […] Later: 2026/1809 (Osadnik) proves certified non-heuristic constants for the 256-row ternary JL projection (Theorem 2, Table 1)."
  - **2022/284 (LNP22)** #2381: 2026/1920 "Lemma 4.1 generalizes Lemma 2.9 to support projection dimension k = 128 (down from 256) and a modulus bound scaling with √M instead of M".
  - **2026/2501** #3359: Whiteout "Appendix C proves soundness of its masked projections without heuristics."
  - **2026/1809 (PikkuFold)** #2426, closed: "Missing operator-norm factor in parameter notebook".

  Reading: the modular-JL constants of LaBRADOR Lemmas 4.1–4.2 are reported as refuted, so the spec should cite a certified statement (PikkuFold Thm 2, Whiteout App. C, or the repo's own certificate) and not the LaBRADOR lemma.

---

## 8. Where the draft plan and the paper disagree or the plan needs a correction

1. **§4 "Remaining non-proved step: operator-norm-filtered challenge families have only a *measured* covariance."** The paper proves the conditioning bound: ν₂(D) ≤ min{Γ², κ₂²/α} (Lemma K.7), with α certified (Thm H.2, Table 12). It is proved but loose (about ×4.3 at d = 64, ×2.1 at d = 128 over the unfiltered κ₂²).
2. **§2 gap 1 ("sumcheck accepted → integer identity", said to be unwritten).** It is written: exact branch relation (p.89), Lemma 10.42 "Integer norms" (p.98), Lemmas 6.3/6.4, Lemma 10.34. What is new for the plan is that the paper's proof uses the digit ranges (`R_dig`) as the no-wrap premise.
3. **§2 table, "compression digits … unchanged".** The predicate is unchanged, but its mechanism is not: today it rides on the last range sum-check's point `r_virt`. (The plan's §3 step 4 does account for this.)
4. **§2 table, "alignment, padding: no".** True for inter-segment alignment and the final zero suffix. False for padding that is an input column of a compression map (ring-completion padding is inside the binariness span) and, by the same logic, for any cell that feeds B or D.
5. **C3 wording.** The norm check is not a separate reduction composed after the fold; strong checks are nested below each fold-challenge child (p.91).
6. **§3/§6 scope.** The paper's analysed family uses the Euclidean route only for one unchunked recursive response at evaluation-trace folds (level ≥ 2) or the terminal, and keeps levels 0–1 on ℓ∞ (F1). Root folds, multi-group batches, setup-prefix groups and chunking under L2 are outside what the paper proves. The general machinery exists (occurrence profiles (165)–(166), canonical setup reference occurrences with B_{2,ν⁰} ≥ max‖s⁰‖₂ (163), Lemma 4.2 for subring challenges), but mixed classes need a Euclidean certificate on *every* occurrence in the class.
7. **§3 per-fold table, "3 at degree 4 (stage 1)" at basis 64.** The paper's shape for b⋆ = 64 is (d₀,d₁,d₂) = (2,4,4): three sum-checks with round degrees 3, 5, 5 sending 2, 4, 4 elements per round (one more on the last when a norm is fused). Re-check against the code.
8. **§4 "Proof bytes today are ≈ 65% terminal".** Not in the paper; no breakdown is published.
9. **Not a contradiction, but missing from the plan:** frozen commitments. B's collision norm belongs to the scanning level, so an L2-scanned root or setup-prefix commitment needs its B (and F) rank priced for the Euclidean radius when the commitment is formed (§4.6, Remark 10.24, (C5)).
10. **Not a contradiction, but missing:** the projection's soundness error is a new non-algebraic term in ε_int(sch) and in the (Q_max+1) budget, and the checkpoint stage must remain the first challenge after the successor commitment (§3 above).
