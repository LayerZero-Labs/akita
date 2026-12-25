# Projected-L2 design corrections (supersedes the study model and parts of the spec)

Status: derivations by the lead, 2026-12-25. Items marked CHECK still need verification
against the paper text (`/tmp/claude-0/s/069108245065/scratchpad/papers/oc/p-2026-1983/paper.txt`)
or the code. Notation: fold level with source `s`, response `z = Σ_b c_b s_b`, response digits
`ẑ` (`z = G ẑ`, base `B`, `δ` digits), opening digits `ê`, inner-image digits `t̂`, next witness
`W = [ẑ | ê | t̂ | quotient digits | compression digits | pad]`, field modulus `q`.

## 1. What the first study got wrong

`crates/akita-sis-estimator/examples/projected_l2_study.rs` lines 293 and 322 require the whole
`‖z‖²` (line 293) and the whole `‖W‖²` (line 322) to sit below `q / slack`. Line 293 is not a
protocol requirement. It is what made the 64-bit field report "no schedule". The MSIS side was
never the obstacle there (the estimator is called directly; the root A collision is far below q).

## 2. Projection policy: one projection per level, over `[ẑ | ê | t̂]` only

What a projection buys: an integer lift. If the image is short, the centered lift of the
projected vector `w` has `‖w‖² ≤ Q` over the integers (Whiteout Thm 2.10). With `Q < q`, every
identity `Σ χ·w² = S (mod q)` with a verifier-checked `0 ≤ S ≤ cap < q` holds over the integers.
The slack `Q/H ≈ 2^12.1 … 2^14.8` only consumes lift room (`H·slack < q`). It never enters a
collision norm: the collision norms use the exact proved sums.

Consequences:
- One projection over the segments that carry a norm claim, `[ẑ | ê | t̂]`. Quotient digits need
  no bound (Lemma 7.1). Compression digits need only the exact predicate `w(w+1) = 0`, which
  holds in the field and needs no lift.
- The three exact sums `S_Ẑ` (per digit plane), `S_E`, `S_T` come from the same lifted vector
  with three indicator terms in the one degree-3 sumcheck over `W`.
- No separate projection of the un-hatted `z` is needed (the first study added one whenever `z`
  was decomposed; that is where "10–11 projections" came from). Expected: one per fold level.
- The lift budget is on the DIGIT norm: `(‖ẑ‖² + ‖ê‖² + ‖t̂‖²)_honest-cap · slack < q`.
  When it does not fit (64-bit field, large digits): split the projected vector into `k`
  separately projected segments, each with its own budget (cost: one image and one transpose
  evaluation per segment), or use smaller digits. The planner prices both.

## 3. Three ways to bound the un-hatted `‖z‖²`, all sound

Security needs `‖z‖_{2,coef} ≤ Z_2` for the centered ring response (Cor. 10.26, 10.35). Centered
reduction mod q never increases the norm, so any integer upper bound on `‖G ẑ‖` over Z works.

(a) Direct (`δ = 1`, `ẑ = z`): `S_Z = Σ χ_Z W²`. Exact. No extra sumcheck.
(b) Digit-norm triangle (`δ ≥ 2`): prove exact `S_k = ‖ẑ_k‖²` per digit plane (indicator terms
    in the W sumcheck), verifier computes `Z_2 := Σ_k B^k √S_k` over the integers/reals with
    upward rounding and checks `Z_2² ≤ cap`. No extra sumcheck, no cross terms. Loss versus
    exact: about `(s_top + 0.29)/s_top` in norm for 2 digits, where `s_top` is the top digit's
    standard deviation in digit units (3–20% typical). Honest cap derivable deterministically:
    lower digits `≤ n(B/2)²`, top digit `‖ẑ_top‖ ≤ (‖z‖ + ‖lower part‖)/B^{δ-1}`.
(c) Limb-Gram (`δ ≥ 2`): a degree-2 "response-norm" sumcheck over the z domain proves all
    `p_{kl} = <ẑ_k, ẑ_l>` (batched), each lifted because `|p_kl| ≤ ‖ẑ‖² < q/2` given the
    projection lift; the verifier computes `S_Z = Σ B^{k+l} p_kl` over the integers (this may
    exceed q: fine) and checks it against the cap. Exact. Costs `ν_z` rounds of degree 2 and
    `δ` plane evaluations that the W sumcheck then binds (this is the paper's digit-expanded
    route, Lemma 6.4 / Prop. 6.5, already implemented for selective L2). `δ(δ+1)/2` integers.

So the two-stage form (response-norm sumcheck, then relations) is needed only for (c). The
planner chooses (a), (b) or (c) per level by cost.

## 4. Strongest collision bounds the Akita proof supports

- A (inner commitment): `‖z_A‖² ≤ 64 · min{κ_1², Γ²}·Z_2²` (Cor. 10.26; `8 = 2·2·2`: challenge
  difference, response difference, two weak-opening terms). Tight for a negation-closed
  challenge family. `Z_2²` is the ENFORCED cap, so completeness margin costs security 1:1.
- For ring dimension ≥ 256 the code has no operator-norm filter, so `Γ = κ_1` (23, 19, 16, 14
  at 256/512/1024/2048). A certified filter at about `Γ ≈ 2.2–2.4·κ_2` (cf. d=64: 18 vs
  κ_2=8.66; d=128: 13 vs 5.57) would give `Γ ≈ 11` at d=256: a factor ≈ 4.4 in the A collision
  norm². CHECK: feasibility of the certificate, accepted fraction, challenge-space entropy.
- B, D: two openings with `‖t̂‖², ‖t̂'‖² ≤ C` differ by at most `2√C`: collision² `≤ 4C`.
  With the deterministic honest cap `C = L·(b/2)²` this equals the L2 norm of today's L∞
  diameter bound, and an L∞-bounded SIS instance is at least as hard as the L2 ball that
  contains it. So Euclidean B/D never lowers a rank on its own; what it buys is freedom from
  the range proof and any digit base. Their ranks hardly move proof bytes (payloads are
  compressed to 256 B) but they do move commitment time.

## 5. Completeness: what is provable

- CHECK (believed stronger than Lemma K.7): for a challenge family that is uniform on a set
  closed under negation and under the Galois automorphisms `x → x^j` (fixed-weight signed
  sparse families are; the operator-norm filter is invariant because automorphisms permute the
  roots), `E[|c(ζ_t)|² | accepted]` is the same for every root, hence equals `‖c‖_2² = κ_2²`
  exactly, hence `E[‖c·s‖² | accepted] = κ_2² ‖s‖²` with NO `1/α` loss, and with independent
  accepted challenges `E‖Σ c_b s_b‖² = κ_2² ‖s‖²` exactly (cross terms vanish by negation).
  Lemma K.7 only proves `min{Γ², κ_2²/α}`.
- Tail: Markov gives `Pr[‖z‖² > t κ_2² ‖s‖²] ≤ 1/t` for every witness; combined with the
  existing deterministic fold grinding (`first_jointly_accepted_nonce`) and an allowed nonce
  count `N_try`, failure `≤ t^{-N_try}`. Cost: `log2 t` bits of norm² and the soundness
  accounting of `N_try` (Theorem 10.9, Cor. 10.10). The worst-case witness really has an
  `e^{-t}`-like tail, so Markov is not far off at small `t`.
- Deterministic alternative (Lemma K.9): `‖z‖² ≤ (Σ_b Γ ‖s_b‖)²`. No grinding but costs up
  to a factor `(#blocks)·Γ²/κ_2²`.
- Digits: for provable completeness on every witness, lower digits must be capped at the
  worst case `(B/2)²` per cell, three times the uniform-digit value. (An affine public dither
  `z + τ`, `τ(i) = a_0 + Σ a_j i_j`, makes lower digits pairwise independent and uniform for any
  witness and would recover most of that by Chebyshev. Not designed in yet.)

## 6. Terminal geometry

Terminal bytes ≈ `B_term · n_A · d · |F_q|` (clear inner images `t`) + the clear response,
about `(L_last/B_term)·(log2 σ_z + ~2)` bits. Levers the first study underused or missed:
smaller `n_A·d` at the terminal when the Euclidean collision is tiny (128 or 192 instead of
256), the operator-norm filter for d ≥ 256, larger digits in the last committed witness (cells
carry about 3.8 bits of fixed overhead each in the clear response, so fewer, larger cells are
cheaper), and the choice of `B_term`. The model must be calibrated against the real byte
formula in `crates/akita-params/src/proof_size.rs` on the shipped catalog schedule before any
number is quoted.

## 7. Results that landed after these notes were written (see the numbered reports)

- Completeness (`17-completeness.md`): the exact-mean identity of §5 is PROVED for an ideal
  filter and for the unfiltered families; the implemented fixed-point filter tables are not
  exactly automorphism-invariant (off by one 2^-48 unit in most entries), so today the identity
  holds up to an uncertified `1+β` (β heuristically ~1e-12). Building the tables by reflection
  makes it exact. Fold nonces already cost zero soundness bits: the code uses Markov at
  `t = 40/39` with 4096 nonces (failure 2^-149.6). So the provable cap is
  `κ₂²·E_s·(40/39)` and the whole price of provable completeness is the deterministic envelope
  `E_s`: lower digit planes at `(B/2)²` per cell (attained by a real witness; ×2.67–3 over
  uniform). Exactly one Markov event per attempt is provable at that `t`. A dither recovers
  most of the factor but needs bit-plane parity dithers for integer `z` and its own nonce.
  Route (b) bound, tight: `Z₂ ≤ √S_top-part + B(B^{δ−1}−1)/(B−1)·√N`.
- Wide cells (`20-wide-digits.md`): the i8 wall is the packed store, the `ê`/`t̂` containers,
  the B/D/ring-switch kernels and one assert; cells ≤ 2^15 on the 128-bit field need no new
  SIMD or CRT profile; the verifier's terminal response is `i16`; the wide `i32` fold
  accumulator has no release overflow check; the 64-bit base CRT profile cannot carry a
  product term above 2^18.
- Scalar shift (`22-soft-caps-and-dither.md`), PROVED: the prover decomposes `z + T` for one
  public integer `T` chosen by residue histogram (greedy per plane, valid with carries). Every
  lower plane is then at most `N·(B²+2)/12`, the uniform value, for every witness and with no
  nonce; the top plane is at most `‖z‖²/M² + N/4`. The verifier needs the linear sums
  `⟨ẑ_k,1⟩` as well as `T` to keep the bound on the un-hatted `‖z‖` (δ small integers in route
  (b), one in route (c)); route (b) loss becomes `1 + 0.577/s_top` at two digits. Field
  segments shift fixed integer lifts (wrap mod q breaks the identity): 1.00–1.02× uniform when
  `log B` does not divide the field width, else 1.09–1.35× (≤1.006× with an extra carry plane);
  the root's `t̂` shift must be part of the commitment. Compression digits: one flip bit gives
  ≤ N/2. Sound: `T` is public, bounds use proved quantities only. So provable completeness for
  every witness costs about 2–20 proof bytes per level and O(1) verifier work, with ONE Markov
  event per attempt (`‖z‖² ≤ (40/39)·κ₂²·E_s`). Lower planes cannot be soft-capped over
  challenge randomness (the counterexample has probability 1); a single combined verifier cap
  would lose ×2 on A and more on B and D, so keep per-segment caps. LaBRADOR (lazer) uses
  model-based caps with 2^-40 tail factors and no retry; Pretzel's dither is a dense public
  per-coordinate offset its own proof does not rely on. Neither gives an every-witness bound.
