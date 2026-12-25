# Review of PR #544, round 1 (PREVIEW: nothing posted)

- PR: LayerZero-Labs/akita#544, draft, "feat(challenges): certify operator-norm filters for ring dimensions 256 and 512"
- Head reviewed: `3f78f969a04d46ad29c0368f4ede3de24a6a9618` (top commit only). Base: #543 `5cad4733611f8cc259bd02062fb45e26ab26cf83` (`quang/pl2-operator-norm-seam` → `dev`).
- Labels: `spec`, `implementation`. **No `run-full-tests`.**
- Discussion: one advisory bot comment (doc blast radius). No reviews and no inline threads.

## Verdict

**No BLOCKER or MAJOR finding.** The certificate argument is sound and the Rust predicate and containment match it. Both certificates reproduce byte for byte from the README commands. Every tamper I tried is rejected, except two that are still valid proofs. Four MINOR findings remain, about process, docs and the evidence for trust assumptions, plus five NITs. Before the PR is marked ready, the full test pass (`golden_proof_digests`) has to run on this head; it has not run yet (F1).

Usefulness: **supported, but it depends on #538.** The rows give a certified operator-norm bound of 11, in place of an ℓ1 bound of 23 or 19, which the projected L2 norm check needs. The cost is 2 bits of set size at D256 and none at D512. Nothing uses the rows yet, and the PR says so. The production code is small: two data rows, a 40-line table build, and the registrations at the declared seam.

## What I verified, and how

### Checker logic (`scripts/operator_norm/check_cert.py`, read in full)

- **Step 1, moments by CRT.** The true value `C(d,w)·M_m = Σ_supp E_signs[X^m]` is a Galois-invariant algebraic integer, so it is a rational integer in `[0, C(d,w)·B^m]`. The checker requires the certificate's numerators to be integers in that range (`:267-272`), the moduli to be distinct proven primes ≡ 1 (mod 2d) (`:273-275`), the reconstruction modulus to exceed `C(d,w)·B^degree` (`:276-279`), and agreement with every residue file (`:280-291`). Together these prove equality with the generator's values. M1 = w pins w, and the M2 closed form `2w²−w−w(w−1)/(d−1)` then pins d (I re-derived it). So residue files generated for a different shell cannot pass, even though the files do not record d or w.
- **Step 2, automorphisms.** For odd j, `c ↦ c(x^j)` permutes S, so every odd frequency has the law of X. This is correct as stated, and it is a lemma rather than a computed check.
- **Step 3, dual inequality.** `E[T_j(Z)]` is computed exactly from the moments (`:304-313`). The Sturm sequence uses positive multiples (`primitive_part`; `scaled_remainder` keeps `scale > 0`, and I checked the sign algebra in both branches of `lead`), so the sign-variation counts are exact. Zeros are skipped, and the endpoints are required to be strictly positive, so `V(lo) − V(hi)` counts the distinct roots in `(lo, hi)`. Sturm's theorem holds for non-squarefree Q too. The tail interval is `[2t/B − 1, 1]` with `t = τ²` (`:326-328`).
- **Steps 4–5, union bound and count.** `Γ ≥ τ ⟺ max_k X_k ≥ τ²` over the d/2 conjugate classes; `p0 = 1 − (d/2)q`; the comparison `N_raw·p0 ≥ 2^λ` is exact.
- **Rounding direction and containment.** τ = T − h/2^48 with h the least integer satisfying `h² > 8(w·4)²` (`:238-253`). In Rust, an accumulator error of at most r per coordinate gives `upper ≤ (|ĉ|·2^q + 2√2 r)²` by Minkowski, so the strict containment needs `h > 2√2 r`. Rust checks `8r² < h²` with `r = max_l1·4` and `eps_root ≤ 4` (`op_norm.rs` `strict_threshold_contains_shrunken_subset`). The accept direction is `(|R|+r)² + (|I|+r)² ≤ T²·2^{2q}`, which gives Γ ≤ T over the reals for every accepted challenge, independent of the certificate.
- **The link between the Python checker and the Rust predicate.** `certificate_rows_match_the_shipped_certificates` pins d, a, b, λ, T, q, ε and h of each Rust row to its JSON file. `op_norm_table` passes `max_l1 = config.l1_norm()`, which equals the `w` the checker uses. CI's "Script tests" job ran the checker on this head: 237 tests, OK.
- **Reflected tables.** `reflected::build_tables` maps `t → u ∈ [0, d/2]` through `octant_reduce`, and the base entries equal the signed entries (asserted in the tests). Each reflected entry inherits its base entry's error, so `eps_root` remains sound. With `T[t+d] = −T[t]`, the computed accumulators of `c(x^j)` at multiplier m equal those of c at `mj mod 2d`. The conjugate identities fold that back into the scanned half with `|R|` and `|I|` preserved. So the reflected predicate is exactly σ_j-invariant, and invariant under negation.

### Runs

| Check | Result |
|---|---|
| Shared checker on D128, D256 and D512 (`python3 -I`) | all pass; log2 = 128.563317, 129.080777, 132.009923; 0.3 s, 12.7 s, 10.9 s |
| `d64`/`d128` unchanged vs `origin/dev` | empty diff |
| **End-to-end reproduction, D512** (`gen_moments.py 512 19 70 … 2`, then `make_cert.py 512 19 70 11 132 …`) | 13 residue files and the certificate are **byte-identical**; 2 min 14 s + 49 s |
| **End-to-end reproduction, D256** (`gen_moments.py 256 23 74 … 2`, then `make_cert.py 256 23 74 11 129 …`) | 14 residue files and the certificate are **byte-identical**; 4 min 25 s + 58 s |
| `derive_dual.py`, both certificates | DERIVATION REPRODUCED |
| My own check that the certificate's Q meets the Hermite conditions (exact Chebyshev evaluation, not using `dual_poly.py`) | residual at most 2^-253.8 in value and 2^-246 in derivative, within the rounding bound |
| Exhaustive check of `moments_mod.cpp` at new shapes (my own enumeration) | matches at d=512, w=2 and d=256, w=2 (moments up to 12), d=16, w=6 (up to 14), d=32, w=4 (up to 12) |
| Monte Carlo check of M2–M8 on the real shells (2^20 draws; a sanity check, not a proof) | |z| ≤ 1.74 throughout |
| PR's Python tests, run locally | 6 tests OK in 116 s |
| `acargo test -p akita-challenges --release --features parallel` | lib: 100 passed, 1 ignored; integration tests: 1, 1 and 3 passed |
| D64/D128 mismatch counts, via a throwaway Rust probe | each of the three identities breaks at 120/128 (d=64) and 248/256 (d=128), always by exactly 1 unit; `C[2d−t] = C[t]` holds; reflecting would change 91/128 and 187/256 entries. Matches the description |
| Python port of `pool_len` | pools for W = 8 and 64 match the tests and the spec; every certified-rate run-out number in the spec and in `stream.rs` matches (table below) |

### Tamper tests (36 of my own, 18 per certificate, plus the PR's 6)

| Tamper | D256 | D512 |
|---|---|---|
| r37 += 2^-200, claimed values left stale | FAIL at the claimed q and p0 | same |
| r37 += 2^-200, claimed values recomputed | PASS (still a valid dual: correct) | same |
| r10 −= 2^-40, recomputed | FAIL at both Sturm checks (12/24 roots) | FAIL at Sturm (16 roots) |
| r0 −= 2^-63, recomputed | FAIL at Sturm on [−1,1] (28 roots) | FAIL (32 roots) |
| threshold 11→12 in one field only | FAIL at threshold, bound and tail start | same |
| threshold 11→10, all fields consistent | FAIL at Sturm on the tail | same |
| threshold 11→12, all fields consistent | PASS (a weaker true statement; Rust pins T, see below) | same |
| degree label changed only | KeyError, exit 1 (fails closed) | same |
| degree lowered and coefficients truncated, recomputed | FAIL at Sturm | same |
| degree raised past the residues | FAIL at the residues (and at the modulus for D256) | FAIL at the residues |
| ε 4→3 and 4→5 | FAIL at the contract, the margin and the bound | same |
| λ + 1 | FAIL at the support check | same |
| one residue + 1; check-prime file deleted | FAIL at the residues | same |
| numerator + the full modulus (same residues) | FAIL at the numerator range | same |
| one reconstruction prime removed | FAIL at the modulus bound | same |

Rust fault injection (throwaway edits in my worktree, all reverted):

- A base root entry shifted by +5 units, with the reflections consistent: `reflection_identities…` and `operator_norm_draws_stay_below_the_threshold_under_independent_enclosures` FAIL. The runtime containment check still builds the table, as expected, because it checks the *reported* `eps_root`, and the tests are the guard here.
- One reflected entry shifted by +1: both reflection tests FAIL.
- Margin 261→260: the pin test FAILS, and the runtime containment refuses the row.
- Threshold 11→12: the pin test FAILS.

### Existing schedules and CI

- Head: every job is green or skipped, including **Schedule artifact drift** and **Dev protocol schedule artifact drift**. The full test pass was **skipped**: the "Select the test pass" log shows `LABELLED: false`.
- Base #543: the full test pass ("Test") passed, including `golden_proof_digests::clear_catalog_rows_keep_their_golden_digests`.
- Static argument for this head: D64/D128 use `SignedEnclosure`, which this PR does not touch. The rows are appended, so the `TABLES` indices of D64/D128 do not move. `selective_l2_certificate` filters on `SelectiveL2`. Production rejections come only from `selective_l2_operator_norm_rejection` (`akita-params/src/schedule.rs:285-293`, `layout/params/precommitted.rs:551-560`), so the new rows are unreachable from schedules.
- **Not verified:** `golden_proof_digests` on the #544 head. The local release build of the `akita-pcs` integration test reached 10.6 GB RSS on this shared 15 GB machine, so I stopped it.

### Completeness

- **What happens when a pool runs out.** `decode` returns `None`. `FoldDraw::draw_fold_challenges` returns `None` (`fold_draw.rs:194-199`). The prover returns `Ok(None)` from the probe, for the terminal fold (`fold_grind.rs:107-111`) and for the multi-group fold (`:261-268`). Under `FoldResponseSearch::Grind`, `first_jointly_accepted_nonce` then moves to the next of the 4096 nonces. So **run-out is a per-attempt event**, and all groups at a level share the per-attempt slack.
- Exception: under `FoldResponseSearch::OneShot` (nonce_bits = 0, the zero-knowledge seam, akita#120), `accepted_fold_response` turns the first `None` into `FoldOverflow` (`fold_grind.rs:221-223`). That is a hard failure. No production code builds a one-shot fold response today.
- **The slack.** `(1−s)^4096 ≤ 2^-128` needs `s ≥ 0.02143`; Markov gives 1/40. The slack is therefore 0.00357 ≈ 2^-8.13 for a single level, and about 2^-8.3 when the budget is split over about 5 levels. The Markov 1/40 bound assumes the exact mean, which holds exactly for the reflected D256/D512 rows (β = 0).
- **Certified-rate run-out per group and attempt** (exact binomial tails, mpmath, using the exact `pool_len` port):

| Row | W ≤ 32 | ≤ 64 | 128 | 192 | 216 | 224 | 256 | crossover above 2^-8.3 |
|---|---|---|---|---|---|---|---|---|
| D256 (p_cert 0.1322) | −62.2 | −57.7 | −27.4 | −12.4 | −8.86 | −7.86 | −4.7 | **W = 221** |
| D512 (p_cert 0.5035) | −115.2 | −115.2 | −115.2 | — | — | — | −115.2 (W ≤ 512); W = 1024: −97.1 | none up to 1024 |

  **Safe:** D256 with W ≤ 216, or a sum over groups below the slack; D512 with any W ≤ 1024. **Not safe:** D256 with W ≥ 221, including 256, unless its pool grows. W = 217–220 is borderline, depending on how the budget is split. For context (these rows predate the PR): D64 crosses at W = 132 and D128 at W = 682.
- At the sizing rate every pool gives at most 2^-161.

## Findings

### F1. MINOR: the full test pass has not run on this head, and the description says CI runs it
- Where: PR description, Testing: "Not run locally (CI runs them): … the end-to-end and golden-digest tests in `akita-pcs`."
- Evidence: the labels are `spec` and `implementation`. In job 159984662951 ("Select the test pass"), `LABELLED: false`, and the result is "Full test pass for this pull_request event: false". Test, Test dev protocol and Test timing were skipped. `docs/branches.md` rule 1 (byte identity) is a MUST. The drift CI and the static argument above support it, but no golden run covers this head.
- Fix: add `run-full-tests` (the draft-PR convention), wait for it to pass, and reword the Testing note.
- PR-level: no inline anchor.

### F2. MINOR: the run-out table lists a D256 count that is not complete at the certified rate, and "never a failed proof" overstates
- Where: `specs/sparse-challenge-stream.md:285-290` (also `stream.rs:27-30`, which lists the same numbers).
- Evidence: see the completeness section. −4.7 per attempt is far above the ≈2^-8.3 per-attempt slack. The crossover is W = 221. The next sentence ("A count past these ranges is complete only under the measured rate") implies that the rows listed are complete. "Never a failed proof" is false once all 4096 nonces fail, and on a one-shot level.
- Fix: state that the numbers are per attempt, because a run-out costs one nonce. State the D256 safe range (W ≤ 216), and mark W = 256 as not covered. Reword "never a failed proof" to "a proof fails only if every nonce fails; a one-shot fold has no retry".
- Proposed inline comment (`specs/sparse-challenge-stream.md:285`):
  > [P3] -4.7 here is a per-attempt run-out at the certified rate. That's well above the ~2^-8.3 per-attempt slack that the 2^-128 / 4096-nonce target leaves next to Markov's 1/40, so W = 256 isn't complete at the certified rate, but the sentence below reads as if every listed row is. My port of `pool_len` puts the D256 crossover at W = 221 (W ≤ 216 stays below 2^-8.86). Could we state the safe range and say these are per-attempt numbers, since a run-out only costs a nonce (`fold_grind.rs` returns `Ok(None)` and moves on)? "Never a failed proof" also isn't true once all 4096 nonces fail, or on a `FoldResponseSearch::OneShot` level, where `accepted_fold_response` turns the first `None` into `FoldOverflow`.

### F3. MINOR: the open completeness item is answered by the code, but the description leaves it open
- Where: PR description, "Open items: Completeness at the certified rate … to be confirmed in review."
- Evidence: the prover retries, citations above. The spec already says "Running out costs the honest prover one more fold-response candidate".
- Fix: replace the open item with the per-attempt framing, the D256 safe range W ≤ 216, and the one-shot caveat for a later zero-knowledge combination. PR-level.

### F4. MINOR: the generator's validation is much narrower than the shapes the new certificates rely on
- Where: `scripts/operator_norm/README.md:62-67`; the evidence lives in `d128/validate_moment_generator.py`, which covers d=8, w=3 and moments up to 4.
- Evidence: soundness depends on the residue files being correct `moments_mod.cpp` outputs at d = 256 and 512 with moments up to 74. I enumerated d=512, w=2; d=256, w=2; d=16, w=6; and d=32, w=4 exhaustively, and all match. So there is no defect, but the documented assumption rests on a check far smaller than its use.
- Fix: extend the validation script to d ∈ {256, 512} at w = 2 and to a moderate w at a small d, with moments up to about 12. It runs in under a minute.
- Proposed inline comment (`scripts/operator_norm/README.md:66`):
  > [P3] The D256 and D512 certificates are only as good as `moments_mod.cpp` at d = 256/512 and moments up to 74, but the exhaustive validation this cites runs at d = 8, w = 3, moments ≤ 4. A quick exhaustive comparison at d ∈ {256, 512}, w = 2 and something like d = 16, w = 6, up to moment ~12, takes under a minute (I ran exactly that and it matches). Could we extend `validate_moment_generator.py` so the stated trust assumption is checked at the shapes we actually use?

### F5. NIT: `is_prime` overstates its proven range
- Where: `check_cert.py:159-161`.
- Evidence: per Jiang–Deng, bases 2…37 are deterministic below ψ12 ≈ 3.187e23. The value 3.3e24 is ψ13, which also needs base 41. There is no effect here, because every modulus is below 2^61.
- Fix: set the cutoff to 318665857834031151167461, or add base 41.
- Inline: "[nit] The twelve bases up to 37 are a proof only below ψ12 ≈ 3.19e23; 3.3e24 needs base 41 too. Harmless at 61-bit moduli, but the docstring and the cutoff should match."

### F6. NIT: a check label says "at most 4" while the check requires ε == 4
- Where: `check_cert.py:246-247`.
- Inline: "[nit] The check requires `eps == 4` exactly; the label says 'at most 4'."

### F7. NIT: one tamper assertion does not pin its stated purpose
- Where: `scripts/tests/test_operator_norm_certificates.py:152`.
- Evidence: the substring `roots=` also matches `roots=None`, which is the endpoint failure. So "negative between nodes, positive at both ends" is not what the test pins.
- Inline: "[nit] `roots=` also matches `roots=None`, the endpoint failure. A regex like `roots=[1-9]` would pin the 'positive at both ends' case this tamper is meant to exercise."

### F8. NIT: the "second proof" uses the same interpolation code that produced the certificate
- Where: `derive_dual.py:64-65`.
- Evidence: a bug in `dual_poly.hermite_interpolant` would be reproduced rather than caught. My independent condition check shows no such bug here.
- Fix: also check Q(x_i), Q′(x_i) and Q(t) directly on the unrounded polynomial.
- Inline: "[nit] This recomputes Q* with the same `hermite_interpolant` that `make_cert.py` used, so the Rolle argument is only as good as that helper. Checking Q(x_i) ∈ {0,1}, Q′(x_i) = 0 and Q(t) = 1 directly on the result would make the second proof independent of it."

### F9. NIT: deviations from the branch conventions
- Evidence: `docs/branches.md` "Put extension code in new files" asks for a default-off feature, and for edits to `main` files only as registrations at a declared seam. This PR adds no feature, with a reasoned justification. It adds 176 test lines to `sampler/stream/tests.rs`, changes an existing test's count from 600 to 900, and edits the `stream.rs` module doc, three specs and two book pages. Byte identity holds; the cost is more surface for conflicts at each sync.
- Fix: move the new tests into `reflected.rs` or `projected_l2.rs`, or record the deviation in #538. This is the maintainers' call, since the owner chose to keep the seam on dev. PR-level.

## Description accuracy (other)
- Every numeric claim I checked matches: p0, bit counts, margins, degrees, node counts, in-range, measured and sizing rates, pools, run-out tables, D64/D128 mismatch counts, reproduction byte-identity, and the 237 script tests.
- Small overstatement: the independent-enclosure test checks the `base_*` tables, not the transposed `freq_*_at` rows "of every row's runtime table". Its second half does exercise the runtime path end to end.
- "Floating point chose only the nodes" and "Monte Carlo is not a certificate" are accurately stated.

## Not done or not verified
- `golden_proof_digests` on the #544 head (F1).
- The workspace clippy modes locally (CI Clippy is green).
- The claims of report 17.
- Report 18's claims beyond the measured rates; 0.5714 and 0.7548 are consistent.
