# 07 — Literature notes: L2 norm proofs, projections, and the LaBRADOR → Greyhound → Hachi → Akita lineage

## 0. ACCESS STATUS — READ THIS FIRST

**No paper PDF or abstract page was fetched or read in this run.**

- `WebFetch https://eprint.iacr.org/2022/1341` → `getaddrinfo ENOTFOUND eprint.iacr.org` (host outside the session's allowed network domains).
- `WebFetch https://eprint.iacr.org/2022/1341.pdf` → same error.
- `WebFetch https://iacr.org/archive/crypto2022/...pdf` → `ENOTFOUND iacr.org`.
- `WebFetch https://lattices-meet-hashes23.epfl.ch/slides/Seiler.pdf` → `ENOTFOUND`.
- `gh api repos/lazer-crypto/labrador/issues/2` → HTTP 403 "GitHub access to this repository is not enabled for this session".
- I stopped fetching after that (three hosts failed identically). **To read the PDFs, `eprint.iacr.org` has to be added to the session's allowed network hosts** (and optionally `github.com` repos `quangvdao/projection-certificates`, `quangvdao/fast-bool`, `lazer-crypto/labrador`, `Praz314159/JL-lean`).
- **`WebSearch` did work.** It returns a short machine summary of indexed pages (eprint abstract pages, a few PDF fragments, GitHub PR/issue pages, secondary write-ups). Everything tagged **[SEARCH]** below comes from those summaries: it is second-hand, abstract-level, and was not checked against the paper text.
- Everything tagged **[MEM]** is recalled from my training memory and is **unverified** in this run. Section/lemma numbers under [MEM] are best-effort and must be re-checked before being cited in a spec or a security argument.
- Everything tagged **[ANALYSIS]** is my own derivation, not a statement from any paper.
- No PDFs were saved locally (none could be downloaded).

Provenance summary per paper is in §12.

---

## 1. Headline findings for the redesign

1. **The literature moved a lot in 2026 and several papers are directly on-point; the caller's ID list missed most of them** [SEARCH]:
   - **Akita paper** = ePrint **2026/1983** (Dao, Bodaghi, Khajehpour, Vitto, Badakhshan, Georghiades, Liu, Zhang, Thaler). Already has an *exact* Euclidean norm check of the *reconstructed response*, fused with the range-check sumcheck ("Section 2.8"); its no-wrap bound comes from the per-entry digit ranges, **not** from a projection.
   - **Whiteout** = ePrint **2026/3534** (Dao, Georghiades, Khajehpour, Centelles; approved 2026-12-22). "Structured projections check the exact norm of the masked witness with no digits or range checks".
   - **Aerie** = ePrint **2026/2501** (Centelles, Dao, Badakhshan, Thaler). Source of the structured multi-layer ternary "norm projection" (156 outputs vs 526 for tensor-train), Theorem 5.1 "Norm Projection Bound", Appendix A.2.
   - **FastBool** = ePrint **2026/3264** (Dao). Same projection family, used to rule out wraparound mod the field characteristic for an unweighted integer identity; Lean-verified soundness error ≤ 2^-136 for the 64-bit and 128-bit primes, n ∈ [2^20, 2^34].
   - **Geng–Plançon TTRP** = ePrint **2026/2146**, "Succinct Shortness Check Under a Few Kilobytes via Tensor Train Random Projections".
   - **PikkuFold** = ePrint **2026/1809** (Osadnik): JL theorem for biased ternary matrices mod q with certified constants; layered ternary tensor-structured projections proven with one sumcheck.
   - **"Improving LatticeFold+ with ℓ2-norm Checks"** = ePrint **2026/721** (Osadnik): exactly "projection constraints + exact shortening step replaces ℓ∞ range checks".
   - **Serval / HyperWolf** = ePrint **2025/1903**: slack-free ℓ2 soundness via ring self-inner-product + binary validation against wraparound.
   - **Orthus** = ePrint **2026/398** and the public claim that its modular ℓ∞ JL lemma (Theorem 6) is false as originally stated.
2. **The pattern "projection for no-wrap + exact Σx² identity" is now standard** (LNP22 → SALSAA → 2026/721 → Aerie/FastBool → Whiteout). The projection is only ever used to lift a mod-q identity to the integers; the exact norm comes from the quadratic identity. [SEARCH for the existence of the pattern in each paper; details below.]
3. **Correction to the task brief** [MEM]: LNP22 (2022/284) itself proves `‖s‖ ≤ B` exactly by committing to the **binary decomposition of `B² − ‖s‖²`** (plus a bit-ness proof), not by four squares. The **four-square** trick (commit to `a ∈ Z^4` with `‖s‖² + ‖a‖² = B²`, then prove an exact norm *equality* with a public right-hand side) is from the follow-ups — Beullens–Lyubashevsky–Nguyen–Seiler blind signatures (ePrint 2023/077) and the LaZer library (ePrint 2024/1846) — and from the integer-commitment range-proof line (Couteau–Klooß–Lin–Reichle 2021/540, "Sharp" 2022/1153, which also has the three-square variant `4x(B−x)+1 = a²+b²+c²`). Verify before citing.
4. **Binding quantitative constraint for 64-bit fields** [ANALYSIS]: the modular-JL precondition (`b ≤ q/125` in LaBRADOR) is *not* what limits you. The exact identity `Σ x_i² ≡ N (mod q)` only lifts to Z if `‖x‖² < q`, i.e. `‖x‖ < √q ≈ 2^32` for a 64-bit prime and `< 2^64` for a 128-bit prime. The projection must therefore certify `‖x‖ < √q / (slack)`, and the un-decomposed fold response `z` must satisfy that with margin for the projection's completeness/soundness gap (≈ √(337/30) ≈ 3.35× for LaBRADOR-style two-sided 2^-128 tails, or ≈ 2.07× with a 50% prover-retry threshold). See §11.

---

## 2. LaBRADOR — ePrint 2022/1341

**Title**: LaBRADOR: Compact Proofs for R1CS from Module-SIS. **Authors**: Ward Beullens, Gregor Seiler (IBM Research Europe). CRYPTO 2023. [SEARCH: title, authors, 58 KB for R1CS mod 2^64+1 with 2^20 constraints.]

### 2.1 Projection lemma
- [SEARCH] The verifier samples `Π_i = (π_i^(j))_j ∈ χ^{256 × nd}`; the prover sends `p_j = Σ_i ⟨π_i^(j), s_i⟩`; the verifier checks `‖p‖ ≤ √128 · β` (arnaucube blog summary).
- [SEARCH] The JL-lean Lean formalisation lists the "BS23 concrete instance" as `κ = 2^-128, n = 256, [30, 337], b = 125`. This matches the constants I remember.
- [SEARCH] "Aggregating Falcon Signatures with LaBRADOR" (ePrint 2024/311) states that the modular JL projection (its Lemma 2.2) needs `√λ · b ≤ q / C₁`, attributes the modular lemma to an earlier reference (GHL21) "heuristically strengthened" in LaBRADOR, and notes the projection challenges are not uniform.
- [MEM] Statement as I remember it (LaBRADOR Lemma 2.2 / Section 2 "Johnson–Lindenstrauss projections"): entries of `Π ∈ {-1,0,1}^{256×m}` are i.i.d. with `Pr[0] = 1/2`, `Pr[+1] = Pr[−1] = 1/4`. For `w ∈ Z^m`: `E‖Πw‖² = 128‖w‖²`; `Pr[‖Πw‖² < 30‖w‖²] ≲ 2^-128` (lower tail); `Pr[‖Πw‖² > 337‖w‖²] ≲ 2^-128` (upper tail). **Modular version**: for `w ∈ [±q/2]^m` with `‖w‖ ≥ b` and `b ≤ q/125`, `Pr[‖Πw mod q‖ < √30 · b] ≲ 2^-128` (stated with a heuristic step in LaBRADOR; the rigorous GHL21/LNP22 version has weaker constants, see §4/§5).
- [MEM] Completeness is *not* overwhelming: the honest prover's `‖p‖ ≤ √128 β` holds with probability ≈ 1/2 (the threshold is the mean), so the prover restarts. Extracted bound: `‖s‖ ≤ √(128/30) β ≈ 2.07 β`. [SEARCH] Serval's paper independently describes this as "reducing the soundness slack to a small constant (notably 2) via modular Johnson–Lindenstrauss techniques".
- [SEARCH] LEASH (ePrint 2026/2898, "When LaBRADOR's Guarantees Go Astray") discusses that a failed norm check can lead to a restart or a change of parameters and that these responses are not interchangeable — relevant if we keep a retry-based completeness story; read before relying on prover retries.

### 2.2 Consistency of the projection with the commitment
- [MEM] `p` is sent **in the clear** (256 integers; LaBRADOR is not ZK). Each `p_j = Σ_i ⟨π_i^(j), s_i⟩` is rewritten as a constant-term constraint over the ring, `ct(Σ_i ⟨σ_{-1}(π_i^(j)), s_i⟩) = p_j`, and added to the family of constant-term dot-product constraints. These are aggregated with `⌈128 / log q⌉` random `Z_q`-linear combinations into ring constraints; the prover sends the non-constant coefficients of each aggregated polynomial (`b''^(k)`), and then everything is folded into one dot-product constraint.
- [MEM] Verifier cost of this step is **linear in the witness** (it must expand `Π` and compute `Π^T · ψ`). This is the cost "RoK and Roll" and the 2026 structured projections remove.
- [SEARCH] IBM slides: "the JL projection lets the prover collapse/aggregate the initial commitment to a single polynomial and prove with O(n²) garbage polynomials".

### 2.3 Exact norm
- [MEM] LaBRADOR's recursion does not contain a separate exact-norm sub-protocol: the norm claim on each level's input witness is the JL claim (slack ≈ 2), and the last level's witness is sent in the clear and its ℓ2 norm checked directly. The constraint language (dot-product constraints `Σ a_ij⟨s_i,s_j⟩ + Σ⟨φ_i,s_i⟩ = b`, plus constant-term versions) can express an exact norm as `ct⟨σ_{-1}(s), s⟩ = N`, which is how LNP22/LaZer-style exact norms are fed to it.
- [SEARCH] arnaucube notes: the proof consists of `(z, t, h, g)` with the norm checks grouped into a single inequality, and the next relation is written with `v = t ‖ g ‖ h`.

### 2.4 Which objects need norm bounds; decomposition
- [MEM] Amortisation: `z = Σ_i c_i s_i`, challenges with fixed `‖c‖² = τ = 71` and operator norm `≤ T = 15` (for d = 64: 23 zeros, 31 of ±1, 10 of ±2, rejection-sampled on operator norm). Inner commitments `t_i = A s_i`; garbage `g_ij = ⟨s_i, s_j⟩`, `h_ij = ½(⟨φ_i, s_j⟩ + ⟨φ_j, s_i⟩)`; outer commitments `u_1 = B·t̂ + C·ĝ`, `u_2 = D·ĥ`.
- [MEM] For the recursion, **`z` is split into only 2 parts** `z = z^(0) + b·z^(1)` (centered base `b`, chosen ≈ `√(√12 · γ / √(nd))` so the two halves balance against the digit vectors), `t` into `t_1` parts base `b_1`, `g` into `t_2` parts base `b_2`, `h` into `t_1` parts base `b_1`. The next witness is `(z^(0), z^(1))` re-chunked into `ν` vectors plus `v = t̂ ‖ ĝ ‖ ĥ` re-chunked into `μ` vectors, with **one combined ℓ2 bound** `β'² = (2/b²)γ² + γ_1² + γ_2²`, where `γ_1², γ_2²` are the uniform-digit variances `b_i² t_i / 12 × (number of coefficients)`. So in LaBRADOR the soundness argument needs a norm bound on the *concatenation* of (decomposed `z`, decomposed `t`, decomposed garbage) and never a per-digit ℓ∞ bound.
- [MEM] The binding rank `κ` of `A` is set so Module-SIS is hard at norm ≈ `max(8T(b+1)β', 2(b_1+1)β' + …)`: the factor `(b+1)` is the recomposition of the 2 parts, `2T`·2 comes from the weak-opening extraction `c̄·s̄ = z − z'`. I.e. the *un-decomposed* `z` norm (recomposed from parts) is what Module-SIS binding of `A` is measured against; the digits `t̂, ĝ, ĥ` are what the outer commitments' binding is measured against.
- [SEARCH] rokoko issue #94 ("Incorrect radix-recomposition norm factor invalidates SIS estimates and several q/2 injectivity checks") is a 2026 reminder that the recomposition factor is exactly where parameter scripts go wrong; Akita's paper also notes "a missing challenge operator-norm factor in the backward-extraction recurrence used by an earlier PikkuFold parameter notebook" [SEARCH].

### 2.5 ZK
- [MEM] None in LaBRADOR itself (p in the clear, z unmasked). ZK is obtained by putting LNP22 in front (LaZer, and 2026/1289 below).

### 2.6 Sizes
- [SEARCH] 58 KB for R1CS mod 2^64+1 with 2^20 constraints.

---

## 3. Greyhound — ePrint 2024/1293

**Title**: Greyhound: Fast Polynomial Commitments from Lattices. **Authors**: Ngoc Khanh Nguyen, Gregor Seiler. CRYPTO 2024. [SEARCH: title/authors; transparent, Module-SIS; three-round protocol with O(√N) verifier; composed with LaBRADOR; 53 KB evaluation proofs for degree ≤ 2^30; "we focus on runtime and leave proof-size optimisation to later work"; a fragment mentions "four masking terms for y because q is about 2^32".]

- [MEM] Structure: coefficient vector arranged as `r` columns `f_i ∈ R_q^m`; `s_i = G^{-1}(f_i)` (base-δ digits), inner commitments `t_i = A s_i`, `t̂_i = G^{-1}(t_i)`, outer commitment `u = B (t̂_1 ‖ … ‖ t̂_r)`. Evaluation: prover sends (a commitment to the digits `ŵ` of) the partial evaluations `w`, receives challenges `c_i`, answers `z = Σ c_i s_i`. Verifier relations: `⟨w, b⟩ = y`; `a^T G z = Σ c_i w_i`; `A z = Σ c_i G t̂_i`; `u = B t̂`; `v = D ŵ`; and shortness of `(ŵ, t̂, z)`.
- [MEM] The O(√N)-size transcript `(ŵ, t̂, z)` is the LaBRADOR witness; its shortness is one **combined ℓ2 bound** proven by LaBRADOR's JL projection (slack ≈ 2). `ŵ`, `t̂` are digit vectors; `z` is the fold of digit vectors and is *not* a digit vector.
- [MEM] Security: weak-binding / relaxed openings `(s̄_i, c̄_i)` with `A s̄_i = c̄_i-scaled t_i` and `‖c̄_i s̄_i‖ ≤ 2β'`; the binding norm of `A` scales with the **response `z`** norm, the binding norm of `B`/`D` with the digit vectors `t̂`/`ŵ`.
- [SEARCH] Later benchmarks quote Greyhound proofs of 42–56 KB depending on configuration; Akita's abstract says 58–68 KB (earlier version: 61–70 KB) "matching Greyhound's when both are calibrated to the same lattice-security target".

---

## 4. LNP22 — ePrint 2022/284

**Title**: Lattice-Based Zero-Knowledge Proofs and Applications: Shorter, Simpler, and More General. **Authors**: Vadim Lyubashevsky, Ngoc Khanh Nguyen, Maxime Plançon. CRYPTO 2022 (LNCS pp. 71–101). [SEARCH]

- [SEARCH] "A direct way to prove a tight ℓ2-norm bound; it does not require an equivocation with the ℓ∞ norm, nor any conversion to the CRT representation." "Using a cheap, approximate range proof, one can then lift the proof to be over Z instead of Z_q." Section 5.2 combines: quadratic relations over R_q and Z_q, an approximate ℓ∞ bound, an exact ℓ2 bound, and binariness of a vector.
- [SEARCH, via CALLA 2026/3211] LNP22's approximate range proofs "are sound only up to a slack factor of about 10³, need 256 extra integers and 256 dense linear constraints each, and force q to grow with the bounds".
- [SEARCH, via several 2026 papers] the upper-tail constant `√337` with 256 projection outputs: `Pr[‖wΠ‖ > √337·‖w‖] ≲ 2^-128`; another paper quotes slack `2·γ·√337·(256/26)`-type expressions, i.e. the `26` lower-tail constant.
- [MEM] Lemma 2.8: for `R ← Bin_1^{256×m}` (each entry `a − b` with `a, b` uniform bits, i.e. 0 w.p. 1/2, ±1 w.p. 1/4 each) and `w ∈ Z^m`: `Pr[‖Rw‖ < √26‖w‖] < 2^-128` and `Pr[‖Rw‖ > √337‖w‖] < 2^-128`. Lemma 2.9 (modular, rigorous): for `w ∈ [±q/2]^m` with `‖w‖ ≥ b`, `b ≤ q/(41 m)`: `Pr[‖Rw mod q‖ < ½·b·√26] < 2^-128`. Note the rigorous modular version loses a factor 2 and needs `b ≤ q/(41m)` (dimension-dependent!), versus LaBRADOR's heuristic `b ≤ q/125`, `√30`.
- [MEM] **Approximate range proof (ARP), ZK**: prover commits (BDLOP part) to a mask `y ∈ Z^256`, receives `R`, sends `z = y + R s` with rejection sampling (σ = γ·√337·B); proves the 256 linear equations `z_j = y_j + ⟨r_j, s⟩` as constant-term constraints (with the auto­morphism trick `ct(σ_{-1}(r_j)·s)`), batched with λ/log q masked "garbage" polynomials `g_j` with zero constant term; verifier checks `‖z‖ ≤ 1.64·σ·√256`-type bound. Soundness gives `‖s‖ ≤ ψ·B` with ψ in the hundreds-to-10³ range. **Nothing leaks from the projection because it is additively masked by a committed Gaussian and rejection-sampled.**
- [MEM] **Exact ℓ2 proof of `‖s‖ ≤ B`**: commit to `x ∈ {0,1}^{⌈log B²⌉}` = binary decomposition of `B² − ‖s‖²`; prove (i) `x` binary via `⟨x, x − 1⟩ = 0`, (ii) the constant-term identity `ct(⟨σ_{-1}(s), s⟩) + ⟨pow2, x⟩ = B² (mod q)`, (iii) an ARP on `(s, x)` showing the integer value of the left side is `< q` in absolute value, so (ii) holds over Z. No-wrap condition: `(ψ·B)² + B² < q` roughly (extracted approximate norm squared plus the slack term below `q`).
- [MEM] **Four squares** (BLNS23 2023/077, LaZer 2024/1846 — not LNP22 itself): find `a ∈ Z^4` with `‖s‖² + ‖a‖² = B²` (Lagrange; Rabin–Shallit to compute), commit to `a` alongside `s`, and prove the exact equality `ct(⟨σ_{-1}(s‖a), (s‖a)⟩) = B²`. Cheaper than the bit decomposition (4 extra coefficients instead of `log B²` bits + bit-ness proof). The ARP must cover `s ‖ a`.

---

## 5. GHL21 — ePrint 2021/1397

**Title**: Practical Non-interactive Publicly Verifiable Secret Sharing with Thousands of Parties. **Authors**: Craig Gentry, Shai Halevi, Vadim Lyubashevsky. EUROCRYPT 2022 (pp. 458–487). [SEARCH: identity only; the search returned nothing from the proof-of-smallness sections.]

- [MEM] Origin of the *modular* JL lemma for proofs of smallness: projecting with a `{0,±1}` matrix (probabilities 1/2, 1/4, 1/4) and arguing about `Rw mod q`. The ℓ∞ variant has a clean elementary proof: fix the largest coordinate `w_i`; conditioned on the rest of row `r`, the three values `a, a + w_i, a − w_i (mod q)` cannot all be small, giving `Pr[|⟨r, w⟩ mod q| < ½‖w‖_∞] ≤ 1/2` per row, hence `2^-n` over `n` rows. The ℓ2 variant combines this (for "wrap-around-prone" large vectors) with the integer JL tail (for vectors small enough not to wrap), which is why the rigorous statement carries the `q/(41 m)` precondition and the factor-2 loss.
- [SEARCH] **Orthus (ePrint 2026/398)** used a modular ℓ∞ JL lemma (its Theorem 6: 256-row ternary projection, threshold `0.74·b`) and a public GitHub issue (lazer-crypto/labrador #2) claims it is false as stated, with an explicit two-coordinate counterexample accepted with probability `(7/8)^256 ≈ 2^-49.3` instead of `< 2^-128`. The ePrint page records a revision in which "the bound in the infinity-norm JL lemma was changed, leading to an increased slack when proving ℓ2 norms". **Lesson for us: modular projection lemmas with ad-hoc constants have been wrong in the published literature this year; use a machine-checked certificate (Aerie/FastBool Lean certificates) or the conservative GHL21/LNP22 statements.**
- [SEARCH] The Akita paper says it accounts for the corrected parameter issues in Orthus and PikkuFold.

---

## 6. Hachi — ePrint 2026/156 (closest relative)

**Title**: Hachi: Efficient Lattice-Based Multilinear Polynomial Commitments over Extension Fields. **Authors**: Ngoc Khanh Nguyen, George O'Rourke, Jiapeng Zhang. [SEARCH]

What the search summaries establish [SEARCH]:
- Commitment "essentially identical to Greyhound except for the choice of ring"; keeps Greyhound's three-round protocol; multilinear polynomials over an extension field; succinct proofs and "square-root" verifier under Module-SIS.
- Integrates Greyhound with the **ring-switching** idea of Huang, Mao and Zhang: lift a ring relation to a polynomial identity with an explicit **quotient** and evaluate it at a random extension-field point, so the sumcheck runs over the extension field instead of the power-of-two cyclotomic ring ("prior work used sumcheck to prove exact norm bounds, but the sumcheck is executed over the ring, which is costly").
- **Norm check**: after ring switching the statements are field statements, so "we can use a standard range proof over a finite field". "The entries of z are digits, and a range proof over the field, itself a sumcheck, certifies them." A secondary survey: "Hachi proves the infinity norm through a range check on every digit, whose communication grows with the decomposition." FastBool: "Hachi and Akita check digit ranges with equality-weighted zero-checks."
- **Lemma 7 "Weak Binding"**: a deterministic extractor taking two weak openings. The Akita repo's `specs/archive/2026-Q3/weak-binding-norm-fix.md` describes its own fold-binding argument as "the batched-soundness form of Hachi's weak-binding lemma (Hachi, Lemma 7), specialised to a recursive random-linear-combination fold", with relaxed binding = Module-SIS at norm `4·T·B` (`T` = fold width `num_claims · B_live`, `B` = response-difference bound), following Nguyen–Setty SuperNeo (ePrint 2026/242, Theorem 4): *a random-linear fold is a weak reduction whose relaxed binding is measured against the fold response; a norm check is a strong reduction that makes the output witness short for the next input but does not lower the current fold's binding norm.*
- kafes-hachi docs: the complete protocol is the paper's Section 4.4; the paper's Section 3.2 checks the partial evaluations by two linear combinations "which do not bind them" (a point the Akita paper raises).
- ArkLib has a Lean formalisation effort for the mixed-degree quotient lift and an issue "prove profile inner-SIS is trivially solvable; correct quotient docs".

[MEM, low confidence — I could not re-read the paper]: per fold level, the prover (i) commits to the digits of the next witness (decomposed `z`, `t̂`, `ŵ`, and the quotient digits), (ii) runs a sumcheck over `F_{q^k}` for the ring-switched linear relations at the random evaluation point, and (iii) runs a zero-check sumcheck `Σ_x eq(τ, x) · ∏_{j ∈ digit range} (w(x) − j) = 0` for the ℓ∞ range of every committed coefficient; both reduce to evaluation claims on the committed digit polynomial, which is the next level's opening claim. The degree of the range sumcheck grows with the digit base, which is why the base is kept small and the number of digits per element is large. The security theorem needs: (a) ℓ∞ (hence ℓ2) bounds on every committed digit vector, (b) the recomposed `z` bound that follows from them, used for weak binding of `A`. **I could not confirm the theorem numbering or exact bounds; fetch the PDF before relying on this.**

Why this matters for the redesign [ANALYSIS]: Hachi's range check bounds *digits* because digits are what is committed for the next level. The quantity the weak-binding argument actually needs is the ℓ2 norm of the (recomposed) response `z` and of the digit vectors `t̂`, `ê` as whole vectors. An exact ℓ2 statement on `z` is strictly what LaBRADOR/Greyhound use (§2.4, §3) and removes the "ℓ∞-per-digit ⇒ ℓ2" looseness (factor up to √(digits·n) between the range-implied bound and the true norm).

---

## 7. Akita paper — ePrint 2026/1983

**Title**: Akita: A High-Performance Lattice-Based Polynomial Commitment Scheme. **Authors**: Dao, Bodaghi, Khajehpour, Vitto, Badakhshan, Georghiades, Liu, Zhang, Thaler. Received 2026-09-11, last of 3 revisions 2026-10-15; also hosted at assets.layerzero.network/pdf/akita.pdf (search summaries note the two PDFs differ in text). [SEARCH]

- [SEARCH] Abstract lists: an optimised digit range check; relation-specific ring dimensions and subring challenges; complementary methods for embedding field evaluations and checking ring relations; commitments compressed to 128 bytes; **exact Euclidean norm checks for tighter Module-SIS parameters**. Proofs 58–68 KB (earlier text: 61–70 KB), verification 10×–94× faster than Greyhound at matched security.
- [SEARCH] Introduction: "we verify exact, not approximate L2 norm, and we seamlessly integrate this check with the existing sum-check instances for range and ring-relation checks" (Section 2.8). "On the Euclidean route, [we] certify the squared norm of the reconstructed response, which can reduce the Module-SIS parameters of the inner commitment." The squared-norm check and the range check "serve different purposes: one connects the digits to the intended values, while the other limits the overall size of the coefficients."
- [SEARCH, FastBool's description] "Akita obtains the no-wrap bound for its exact norms from these per-entry ranges rather than from a projection." → **the current published design still needs the digit range check to make the exact-norm identity sound; the proposed redesign replaces exactly that dependency with a projection.**
- [SEARCH] Tradeoff statement: "We identify the tradeoff between this direct check and the quotient-lifting method used in Hachi, and use the direct check only at the tail of Akita."
- [SEARCH, conflicting] One summary attributes to the Akita paper: "We also correct the Johnson–Lindenstrauss norm check: the original dense-sign projection does not match the distribution required by the certified lower-tail bound. We replace it with a sparse-ternary projection." Another summary says the paper "states that Akita uses no Johnson–Lindenstrauss projection, which distinguishes it from PikkuFold's modular JL theorem." These may be different revisions or different contexts (e.g. the Greyhound/LaBRADOR-style tail vs. the main folds). **Unresolved; needs the PDF.** Either way: a ±1 "dense-sign" matrix is *not* the distribution (0 w.p. 1/2, ±1 w.p. 1/4) for which the 30/337 lower/upper tails were certified.
- [SEARCH] Follow-up: "Lattice-based Accumulation Scheme from Akita Polynomial Commitment Scheme" (ePrint 2026/3289).

---

## 8. Whiteout — ePrint 2026/3534

**Title**: Whiteout: Low-Overhead Statistical Zero Knowledge for Lattice-Based Succinct Arguments. **Authors**: Quang Dao, Markos Georghiades, Amirhossein Khajehpour, Alberto Centelles. Approved 2026-12-22. [SEARCH]

- [SEARCH] A compiler making any sumcheck-based argument over Akita **statistically** ZK while staying sound under Module-SIS (no Module-LWE hiding). Ports BlindFold to lattices: hide the prover's messages, defer the verifier's checks on them, randomise the witness for those checks, then **prove the randomised statement without zero knowledge**.
- [SEARCH] "The prover randomizes only the short witness left after a few Akita folds, using an LNP22-style Σ-protocol", which keeps the overhead nearly constant in the statement size.
- [SEARCH] "**Structured projections check the exact norm of the masked witness with no digits or range checks**, and Gärtner's iterative rejection sampling (CRYPTO 2025) narrows the mask."
- [SEARCH] Cost: +7–13 KiB proof, +2.2–25% single-thread proving time, +7–10 ms verification for Jolt traces of 2^20–2^24 cycles (press: total proof ≈ 105–115 KB); ">40× cheaper for the verifier than the LaZer toolkit's ZK".
- [SEARCH] Implementation trail: a16z/jolt PR #2342 (masking front end over committed pads), #2349 (Σ-protocol over a lattice pad commitment, `prove_sigma` masks the private vector with discrete Gaussian noise, design note `specs/whiteout-sigma.md`), #2361; LayerZero-Labs/akita issue #120 (protocol as implemented), PRs #496 (validate Whiteout settings and size the masked response), #498 (planner chooses Whiteout schedules by cut level), #503 (`akita-projection`: evaluate projections and their transpose; "the verifier computes the weighted sum without expanding the full matrix"; "at nu_z = 26 the three-layer Q128 plan needs 512 KiB for that accumulator"), #518 (validate projection plans; reproduce selected public coefficients without keeping every core), #525/#533/#534/#535.
- [ANALYSIS] In Whiteout the norm that is checked is the norm of an **already-masked** response (Gaussian mask + rejection sampling ⇒ its distribution, hence its norm and its projection, is simulatable), so the exact norm and the projection outputs can be revealed and **no four-square slack is needed there**. Four squares (or the LNP22 bit-decomposition) are needed only where the exact norm of an *unmasked secret-dependent* vector would otherwise be revealed — i.e. if the L2 check is applied to `z`, `t̂`, `ê` of the first folds *before* the Whiteout cut. In that regime the projection output itself must also be masked (LNP22 ARP style: `p = Π·x + y`, `y` a committed Gaussian, rejection sampling), because `Π·x` in the clear leaks 156–256 linear functionals of the witness.

---

## 9. The structured-projection family (verifier-efficient no-wrap proofs)

### 9.1 RoK, Paper, SISsors — ePrint 2024/1972
Klooß, Lai, Nguyen, Osadnik. ASIACRYPT 2024. "Toolkit for Lattice-Based Succinct Arguments". [SEARCH] Modular, verifier-succinct reductions of knowledge for bounded-norm satisfiability of structured-linear / inner-product relations "without any soundness gap" under vanishing-SIS; the norm-check `Π^norm` enforces `‖σ(W)‖₂ ≤ β` and is implemented through the inner-product protocol `Π^ip`. [MEM] i.e. exact ℓ2 via `⟨w, w̄⟩` whose trace/constant term is the squared canonical norm, quasi-linear prover.

### 9.2 RoK and Roll — ePrint 2025/1220
Klooß, Lai, Nguyen, Osadnik. ASIACRYPT 2025 (LNCS 16247, pp. 297–329); ePrint revised 2026-07-27. [SEARCH] First lattice SNARK with `Õ(λ)` communication and succinct verification. "Introduces **structured random projections**, which reduce witness dimension while keeping the ℓ2 norm approximately intact and preserving tensor structure." "Rather than lifting the projection claim to R_q in one go, gradually batch-and-lift the projection across a tower of intermediate ring extensions" (one-shot lifting would cost quadratic communication). The unstructured projection is used only when the witness is already small and is "sent in the clear, as in LaBRADOR".
[MEM, low confidence] The structured projection has the shape `I ⊗ J` with a small unstructured `J`, so it acts on one tensor factor and the image is again a tensor-structured (shorter) witness that is re-committed rather than revealed.

### 9.3 SALSAA — ePrint 2025/2124
Kuriyama, Lai, Osadnik, Tucci. [SEARCH] Extends RPS and RnR with sumcheck; linear-time prover; section "Norm-Check based on Sumcheck RoK" (`Π^norm` over the structured relation `Ξ^lin`); norm-check proof 2–3× smaller than RPS's and strictly linear-time (RPS/RnR quasi-linear). 2^28-element witness: 10.61 s prover, 41 ms verifier, 979 KB proof. Code: github.com/lattice-arguments/salsaa.
[SEARCH, via RoKoko] Mechanism: "the prover computes the norm witness `v = ⟨w, w⟩`, whose trace is the squared canonical norm of `w`; the verifier checks the bound on `trace(v)`, and the sumcheck proves that `v` is the correct inner product" — "an exact norm check without slack".

### 9.4 RoKoko — ePrint 2026/575
Klooß, Lai, Nguyen, Osadnik, Tucci; last revision 2026-09-09. [SEARCH] Linear-time prover, polylog communication/verifier; commits to cross-terms instead of sending them (as LaBRADOR does) while keeping verification succinct; Section 5.2 "Committed Coarse Random Projection"; has an *approximate range RoK* (approximate norm-check) in contrast to SALSAA's exact one; improves on RoK and Roll by `Θ(log λ)`. JL-lean formalises its "Conjecture 1 (asymptotic JL scaling)" as a conjecture, i.e. **RoKoko's projection scaling is conjectural**.

### 9.5 "Improving LatticeFold+ with ℓ2-norm Checks" — ePrint 2026/721
Michał Osadnik (blog version 2025-10-28, "More efficient Lattice Folding via ℓ₂-Norm Checks"). [SEARCH] "Combines random-projection constraints (in the spirit of RoK and Roll) with an exact shortening step (in the spirit of SALSAA) to recover the original witness ℓ2-norm bound at extraction time." Motivation: "prover performance is still dominated by expensive ℓ∞ range checks used to control witness growth during folding and extraction". Result: "substantially lower prover cost on the dominant norm-check path, while maintaining a similar proof size and verification cost." **This is the same swap proposed for Akita, in the folding setting; the closest prior art for the security argument.** Related: "Avoiding Product-Denominator Blowup in Lattice-Folding Extraction" (ePrint 2026/1841, Wang, Fu, Osadnik).

### 9.6 PikkuFold — ePrint 2026/1809
Michał Osadnik; 9 revisions, last 2026-09-15. [SEARCH] Folding with no in-protocol commitments beyond fresh inputs. "A Johnson–Lindenstrauss theorem for biased ternary matrices modulo q with certified concrete constants", plus analysis of a fixed-Hamming-weight short-challenge sampler. Per FastBool: "PikkuFold composes several layers of ternary tensor-structured matrices, bounds the norm of each block of a layer separately with a union bound over the blocks, and proves the composition with one sumcheck."

### 9.7 Geng–Plançon TTRP — ePrint 2026/2146
"Succinct Shortness Check Under a Few Kilobytes via Tensor Train Random Projections". [SEARCH] Brings tensor-train random projections (Definition 4, adapted from Rakhshan–Rabusseau) to lattice proofs; matrix description `Õ(λ)`, projected vector `O(λ)`; Theorem 3 bounds the probability of accepting an oversized input; "an approximate projection proof bounds the norm only up to a slack factor".

### 9.8 Aerie — ePrint 2026/2501
"Aerie: Efficient Aggregation of Falcon Signatures". Centelles, Dao, Badakhshan, Thaler. [SEARCH]
- "The **norm projection** bounds the squared norm of the committed input, so the field norm identities hold over the integers, and the residual projection shows that the integer Falcon residual is divisible by q." Theorem 5.1 "Norm Projection Bound"; Appendix A.2 instantiates the TTRP of [GP26] for comparison.
- **156 revealed field elements** for 32K Falcon-512 signatures vs **526** for the tensor-train construction at matched error bounds (Aerie Table 7).
- Structure (via FastBool / the Lean repo `quangvdao/projection-certificates`, formerly `aerie-projections`): multi-stage projection, "each stage multiplies the previous output by a fresh random ternary matrix and reduces modulo a prime"; PikkuFold-style layers; **four chains ending in one shared final 156-row matrix**; verifier accepts when the squared norm of all 156 outputs is at most a threshold; the analysis "bounds the squared norm of all blocks of a layer at once, instead of each block separately, while accounting for reduction modulo the prime". Entries modelled as i.i.d. ternary with probabilities (1/4, 1/2, 1/4) for (−1, 0, +1); AES-CTR sampler is outside the Lean model.
- 42.1 bytes/signature at 32,768 Falcon-512 signatures; 0.65 s on an M4 Max (vendor-reported).

### 9.9 FastBool — ePrint 2026/3264
"FastBool: Efficient Booleanity Checking via Structured Modular Projections". Quang Dao. Approved 2026-12-12. [SEARCH]
- Drops the equality weights of the usual zero-check and "uses the integer lift of LNP22": an **unweighted integer identity** that holds over Z only if every entry is a bit; "a structured projection check then rules out wraparound modulo the field characteristic".
- Each column of the projection `T` is "a product of small random ternary matrices, each of which is shared by many columns"; FastBool uses **four independent chains** (adapting Aerie's shared-final-matrix analysis).
- Lean-verified: for the 64-bit and 128-bit primes and every `n ∈ [2^20, 2^34]`, an independently sampled projection accepts any high-norm vector with probability ≤ **2^-136**, and rejects an honest bit vector with probability ≤ **2^-40** (stated for the 128-bit prime).
- Cost: n = 2^30 over `2^64 − 59`: 80 ms prover on one M4 Max core with SME2 vs 630 ms for an optimised eq-weighted baseline (7.8×; 1.3× without SME2; 1.7× on EPYC AVX-512). **Verifier is slower: 650 µs vs 20 µs** — the projection evaluation is the verifier cost to tune.
- Caveat from LayerZero-Labs/akita PR #503: the external FastBool certifier and full soundness certificates were not in that snapshot, so the 136-bit certification "could not be independently checked against its source" there.
- [ANALYSIS] FastBool is the unweighted-identity analogue of what we want: `Σ x_i(x_i − 1) = 0` there, `Σ x_i² = N` here. Same no-wrap role for the projection, same family of plans (`akita-projection` crate), and its completeness error (2^-40) / soundness error (2^-136) are *certified numbers*, not heuristics — this is the route to the "provable completeness bound without current heuristics" the redesign wants.

---

## 10. Other papers on the caller's list and neighbours

- **LatticeFold — ePrint 2024/257** (Boneh, Chen; ASIACRYPT 2025). [SEARCH] "Uses a novel technique with the sumcheck protocol to ensure that extracted witnesses are always low norm no matter how many rounds of folding." [MEM] Base-`b` decomposition and a degree-`(2b−1)` range polynomial `∏_{j=−(b−1)}^{b−1}(f − j)` in a sumcheck run over the ring: ℓ∞ per digit.
- **LatticeFold+ — ePrint 2025/247** (Boneh, Chen). [SEARCH] "Purely algebraic range proof." [MEM] Monomial-commitment range proof (prove committed entries are monomials `X^a`, read `a` back via a table polynomial), double commitments, no bit decomposition; still an ℓ∞ check and the dominant prover cost per 2026/721.
- **Lova — ePrint 2024/1964** (Fenzi, Knabenhans, Nguyen, Pham). [MEM only — the search returned nothing] Folding from unstructured SIS; exact Euclidean norm proof via the Gram matrix `S^T S` over the integers plus base decomposition.
- **Neo — ePrint 2025/294** (Nguyen, Setty) and **SuperNeo — ePrint 2026/242** (cited in the Akita repo spec for the weak/strong reduction framing: Theorem 4 + decomposition-reduction extractor). [MEM for Neo: CCS folding over small fields with pay-per-bit Ajtai commitments, decomposition + range polynomial in sumcheck.] The search returned nothing substantive on either.
- **Cyclo — ePrint 2026/359** (Garreta, Lipmaa, Luhaäär, Osadnik; EUROCRYPT 2026). [SEARCH] Avoids norm checks on the accumulator; range checks (a sumcheck) only on the fresh input witness; ≈30 KB proofs.
- **Serval / HyperWolf — ePrint 2025/1903** (Zhang, Chow, Gao, Xiao). [SEARCH] "Slack-Free ℓ2-Sound Polynomial Commitments from Lattices": "reduces exact ℓ2 enforcement to a (ring) self-inner-product argument plus a binary validation that avoids modular wraparound"; extractor returns a witness satisfying the same bound the relation states. I.e. no-wrap from binary decomposition, not from a projection.
- **Maltese — ePrint 2026/2067** (Cheng et al.). [SEARCH] Merkle tree of Ajtai hashes; sumchecks for norm checking, high-arity folding and norm decomposition; norm-check reduction with a "strong extraction" property used to correct high-norm witnesses.
- **Jindo — ePrint 2026/044** (Hwang, Lee, Seo, Song). [SEARCH] Client-side proving, cube-root verification/communication, evaluation hiding; nothing retrieved about its norm check.
- **Grand Danois** [SEARCH, secondary survey only] "integrates a Johnson–Lindenstrauss norm proof into the Greyhound relation".
- **A Toolkit for Succinct Lattice-Based Zero Knowledge Proofs — ePrint 2026/1289** (Biasioli, Bolboceanu, Lyubashevsky, Merino-Gallardo, Osadnik, Seiler, Steuer; CCS 2026). [SEARCH] First concrete ZK LaBRADOR: integrates the linear-size LNP22 ZK proof in front of LaBRADOR; incorporated the Orthus (2026/398) fixes, which increased proof size. NIST slides: ZK adds ≈10 KB to a ≈100 KB proof. Whiteout claims >40× cheaper verifier-side ZK than this toolkit.
- **LaZer — ePrint 2024/1846** (Lyubashevsky, Seiler, Steuer; CCS 2024), "The LaZer Library: Lattice-Based Zero Knowledge and Succinct Proofs for Quantum-Safe Privacy". (The brief's guess 2024/457 was wrong.) [SEARCH] Users specify relations and norm bounds; back ends are LaBRADOR or LNP22 linear-size proofs.
- **CALLA — ePrint 2026/3211**, "Confidential Assets from Lattice Lookup Arguments": source of the "LNP22 ARP slack ≈ 10³, 256 extra integers, 256 dense linear constraints, q grows with the bounds" summary.
- **Practical Product Proofs for Lattice Commitments — ePrint 2020/517** (Attema, Lyubashevsky, Seiler; CRYPTO 2020). [MEM only] Product/quadratic relations over BDLOP commitments using ring automorphisms and partially-splitting rings; the source of the automorphism/constant-term machinery (`ct⟨σ_{-1}(a), b⟩ = ⟨a, b⟩_Z`) that every exact-ℓ2 ring proof above relies on. Listed in the Akita book as background for multiplicative relations.

**IDs cited in the Akita repo that are *not* about norm proofs** (context from the repo files, titles confirmed there or by search):
- **2025/611** — Nair, Thaler, Zhu, "Proving CPU Executions in Small Space": prefix-suffix inner-product method for the streaming prover (cited in `specs/archive/2026-Q3/eor-streamed-prover.md`). Relevant only for streaming the new L2 sumcheck.
- **2024/1210** — "Some Improvements for the PIOP for ZeroCheck" (Dao–Thaler / Gruen split-eq): equality-polynomial factoring; relevant because the unweighted `Σ x²` sumcheck has *no* eq factor (compare FastBool's speedup from dropping eq weights).
- **2023/846** — Fenzi, Moghaddas, Nguyen, "Lattice-Based Polynomial Commitments: Towards Asymptotic and Concrete Efficiency" (introduces Power-Ring BASIS; predecessor of SLAP 2023/1469). Background only.
- **2022/676** — Bonnetain, Chailloux, Schrottenloher, Shen, "Finding Many Collisions via Reusable Quantum Walks"; **2024/1700** — Cho, Hhan, Kim, Lee, Shen, "Does Quantum Lattice Sieving Require Quantum RAM?"; **2021/999** — Ducas, van Woerden, "NTRU Fatigue"; **2012/090** — Langlois, Stehlé, "Worst-Case to Average-Case Reductions for Module Lattices". All four are cited in `specs/sis-quantum128-scalar-n-table.md` for the Module-SIS cost model (quantum sieving cost, overstretched/dense-sublattice regime, module reductions). They matter here only in that L2-norm SIS targets (Euclidean route) are priced by that estimator; the repo also has "use q as the Euclidean SIS triviality bound" (akita PR #27).

---

## 11. Synthesis for the Akita L2 redesign [ANALYSIS unless tagged]

### 11.1 What must be norm-bounded, and in which norm
From the LaBRADOR/Greyhound extraction ([MEM] §2.4, §3) and the SuperNeo/Hachi-Lemma-7 framing ([SEARCH] via the repo spec, §6):
- **`z` (un-decomposed fold response)** — the relaxed/weak binding of the inner matrix `A` is Module-SIS at a norm proportional to `‖z − z'‖` times the challenge-difference operator norm (`4·T·B` in the repo's wording). This is an ℓ2 statement about the *recomposed* `z`. An exact ℓ2 bound on `z` is the tightest possible input to that term; digit-range bounds give `‖z‖ ≤ (b/2)·√(#digits-weighted coefficients)`, which is loose.
- **`t̂` (digits of inner commitments) and `ê` (digits of the e/garbage/partial-evaluation term)** — these are the short pre-images under the outer matrices (`B`, `D`); their binding is Module-SIS at `2·‖t̂‖`, `2·‖ê‖` (difference of two openings). ℓ2 over the whole vector suffices; LaBRADOR uses a single combined bound over `(z-parts ‖ t̂ ‖ ĝ ‖ ĥ)`.
- **The next level's committed witness `ẑ`** only has to be short *for the next level's own argument*; if `z` is certified exactly and `ẑ` is tied to `z` by the linear recomposition `z = G·ẑ` inside the relation sumcheck, then a wrong (long) `ẑ` that still recomposes to the same `z` is not excluded by this level — it is excluded by the next level's own `z'`-norm and `t̂'`, `ê'` checks plus binding. This is the "two-stage" structure in the brief (stage 1: exact ℓ2 of `z`, virtualised to an evaluation claim on the next committed `ẑ`; stage 2: relation checks + ℓ2 of `t̂`, `ê`). The corresponding prior art for "norm check as a strong reduction separate from the fold's weak binding" is SuperNeo Thm 4 [SEARCH via repo] and 2026/721 [SEARCH].

### 11.2 No-wrap condition
- Exact identity over the field: `Σ_i x_i² = N` in `F_q` (or the constant term of `⟨x, σ_{-1}(x)⟩` in the ring; identical integer quantity).
- It lifts to Z iff `‖x‖² < q` and `0 ≤ N < q` (centered representatives). So the projection must prove `‖x‖ < √q`: **`< 2^32` for a 64-bit prime, `< 2^64` for a 128-bit prime.** For an extension field `F_{q^k}` over a small base prime the identity must be evaluated in the *base* field characteristic; the extension does not help with wraparound.
- The projection lemma's own precondition (LaBRADOR heuristic `b ≤ q/125`; LNP22 rigorous `b ≤ q/(41m)` [MEM]) is far weaker than `b < √q` for our `q`, so it is automatically met once the √q condition is.
- Margin: honest norm `β_honest`, acceptance threshold on `‖p‖`, and certified bound `β_sound = slack·β_honest` must satisfy `β_sound² < q`. With LaBRADOR-style constants the gap is `√(337/30) ≈ 3.35` for 2^-128 completeness and soundness simultaneously, or `√(128/30) ≈ 2.07` if the prover may retry on a ≈50% event [MEM]. FastBool's certified pair is (completeness error 2^-40, soundness error 2^-136) [SEARCH]; the slack factor for the Aerie/FastBool plans was not retrievable and must be read from the paper / `akita-projection` plan tables.
- Concretely for 64-bit: with `m` coefficients of typical magnitude `2^k`, need `m·2^{2k}·slack² < 2^64`; e.g. `m = 2^20`, slack² ≈ 11 → `k ≤ ~20`. The un-decomposed `z` after a wide first fold may violate this at 64 bits; options are (a) check `z` in a few chunks with separate norms/projections, (b) decompose `z` into 2 parts as LaBRADOR does and bound the concatenation, or (c) prove the identity over the 128-bit field / a second prime where available.

### 11.3 Projection choice
- Dense LaBRADOR-style (256 rows, i.i.d. (1/4,1/2,1/4) ternary): verifier cost linear in witness size (or a sumcheck against the MLE of `Π^T ψ`, which the verifier still cannot evaluate succinctly) [MEM].
- Structured ternary layered projections (PikkuFold / Aerie / FastBool; `akita-projection`): each column a product of small shared ternary cores, chains ending in a shared final matrix with **156** outputs; verifier evaluates the weighted transpose without expanding the matrix; Lean-certified error for the 64- and 128-bit primes and `n ∈ [2^20, 2^34]`; measured verifier cost ≈ 650 µs in FastBool [SEARCH]. This is "the better projections we now know".
- Tensor-train (GP26): 526 outputs at matched parameters [SEARCH] — worse.
- RoK-and-Roll `I ⊗ J`-style: projected vector stays long and is re-committed; designed for `Õ(λ)` SNARKs, heavier machinery [SEARCH/MEM].
- Whatever is chosen, **use a distribution that matches a certified lemma**: the published record this year includes one wrong modular JL lemma (Orthus Thm 6) and one distribution mismatch (the "dense-sign vs certified lower tail" correction attributed to the Akita paper) [SEARCH].

### 11.4 ZK
- Unmasked secret-dependent vectors (first folds before the Whiteout cut): hide the exact norm with four squares (`‖x‖² + a²+b²+c²+d² = B²`, `a..d` committed alongside `x`; the projection must then cover `x ‖ (a,b,c,d)`, and `B² < q`), or three squares on `4N(B²−N)+1`-style forms [MEM]; hide the projection by additive Gaussian masking with rejection sampling (LNP22 ARP) or by projecting an already-masked vector [MEM]. Revealing `Π·x` unmasked leaks ≥156 linear functionals of the witness.
- Masked responses (Whiteout's randomised witness): exact norm and projection outputs can be public; no four-square needed [SEARCH + ANALYSIS].
- Rejection-sampling width: Whiteout uses Gärtner's iterative rejection sampling (CRYPTO 2025) to narrow the mask [SEARCH] — narrower mask ⇒ smaller `‖z‖` ⇒ easier √q no-wrap and smaller Module-SIS norm.

### 11.5 Reported impact of L2 + projection vs ℓ∞ range proofs
- FastBool: 7.8× prover speedup at n = 2^30 on SME2 (1.3–1.7× elsewhere), verifier 650 µs vs 20 µs [SEARCH]. (Booleanity, not norm, but the same mechanism.)
- 2026/721: "substantially lower prover cost on the dominant norm-check path, similar proof size and verification cost" — no numbers retrieved [SEARCH].
- SALSAA: norm-check proof 2–3× smaller than RPS, linear-time prover [SEARCH].
- Aerie: 156 revealed values vs 526 for tensor-train [SEARCH].
- Whiteout: whole ZK layer (masking + Σ-protocol + projection-based exact norm, no digits/range checks) costs +7–13 KiB and +7–10 ms verification [SEARCH].
- Akita paper: exact Euclidean check "can reduce the Module-SIS parameters of the inner commitment" — no numbers retrieved [SEARCH].
- LNP22: exact ℓ2 instead of ℓ∞/approximate proofs is what brought lattice ZK proofs for Kyber-size secrets to the ≈13–15 KB range [MEM].

---

## 12. Provenance table

| Paper | ePrint | Fetched & read? | What these notes rest on |
|---|---|---|---|
| LaBRADOR | 2022/1341 | **No** (host blocked) | search summaries + memory |
| Greyhound | 2024/1293 | **No** | abstract via search + memory |
| Hachi | 2026/156 | **No** | search summaries (abstract, secondary) + repo spec + low-confidence memory |
| Practical product proofs | 2020/517 | **No** | memory only |
| LNP22 | 2022/284 | **No** | abstract via search + citing papers + memory |
| LaZer | 2024/1846 | **No** | search (identity/abstract) |
| Toolkit (ZK LaBRADOR) | 2026/1289 | **No** | search (abstract) |
| GHL21 PVSS | 2021/1397 | **No** | identity via search + memory |
| RoK, Paper, SISsors | 2024/1972 | **No** | search (abstract fragment) |
| RoK and Roll | 2025/1220 | **No** | search (abstract) |
| SALSAA | 2025/2124 | **No** | search (abstract) + RoKoko's description |
| RoKoko | 2026/575 | **No** | search (abstract, section title) |
| LatticeFold / LatticeFold+ | 2024/257, 2025/247 | **No** | one-line search + memory |
| Lova, Neo | 2024/1964, 2025/294 | **No** | memory only |
| SuperNeo | 2026/242 | **No** | Akita repo spec citation only |
| Improving LatticeFold+ with ℓ2 | 2026/721 | **No** | search (abstract) |
| PikkuFold | 2026/1809 | **No** | search (abstract) + FastBool's description |
| TTRP (Geng–Plançon) | 2026/2146 | **No** | search (abstract) |
| Aerie | 2026/2501 | **No** | search (abstract, fragments) |
| FastBool | 2026/3264 | **No** | search (abstract, fragments, repo READMEs) |
| Akita | 2026/1983 | **No** | search (abstract, intro fragments, secondary) |
| Whiteout | 2026/3534 | **No** | search (abstract, IACR news, PR descriptions) |
| Orthus | 2026/398 | **No** | search (GitHub issue summary, eprint revision note) |
| Serval/HyperWolf, Maltese, Jindo, Cyclo, CALLA, LEASH | 2025/1903, 2026/2067, 2026/044, 2026/359, 2026/3211, 2026/2898 | **No** | search (abstracts) |
| 2025/611, 2024/1210, 2023/846, 2022/676, 2024/1700, 2021/999, 2012/090 | — | **No** | titles from Akita repo files / search |

Local PDFs: none.

## 13. What to read first once eprint.iacr.org is reachable
1. Akita 2026/1983 §2.8 (exact norm, fused sumcheck) and the security theorem's norm requirements for `z`, `t̂`, `ê`.
2. Whiteout 2026/3534 — the structured-projection exact-norm check of the masked witness (protocol + lemma + parameters).
3. Aerie 2026/2501 Theorem 5.1 + Appendix A.2 and FastBool 2026/3264 (projection plan, slack factor, thresholds, Lean certificate scope).
4. Osadnik 2026/721 (security argument for swapping ℓ∞ range checks for projection + exact ℓ2 in a folding recursion).
5. Hachi 2026/156 Lemma 7 and §4.4; LaBRADOR 2022/1341 §2 (Lemma 2.2) and §5 (recursion norms); LNP22 2022/284 Lemmas 2.8/2.9 and the exact-norm section; BLNS23 2023/077 for four squares.
6. PikkuFold 2026/1809 (certified biased-ternary modular JL) and Orthus 2026/398 current Theorem 6 + the GitHub issue.
