# Spec: Galois collapse for subring coefficient packing

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#611](https://github.com/LayerZero-Labs/akita/pull/611) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | book/src/how/proving/root-fold-ring-switch.md |

This is the first of four specs that make `SubringCoefficientPacking` the only
opening method. They amend
[`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md) ("the
packing spec"), target `main`, and land in this order:

| Steps | Spec | Change |
|---|---|---|
| 1 to 3 | this spec | the collapse, and the admission rule `s \| d_A` |
| 4 | [`packing-fold-l2-route.md`](packing-fold-l2-route.md) | reduced evaluation and the L2 route for packing folds |
| 5 | [`packing-terminal.md`](packing-terminal.md) | the packing terminal |
| 6 | [`evaluation-trace-removal.md`](evaluation-trace-removal.md) | removal of `EvaluationTrace`, the tensor source encoding, and the extension opening reduction |

## Summary

Under packing over an extension field of degree `k > 1`, each partial opening
and the packing quotient have `k s` base-field coordinates today: the opening
is valued in the extension field `E`, and the challenge subring `S` has `s`
coordinates over the base field. The collapse is a short interactive step
between the claim batching and the commitment to the partial openings. The
prover sends `2(k - 1)` elements of `E` and the verifier draws one challenge.
Afterwards every partial opening is one element of `S` with `s` coordinates,
and the quotient has `s` coordinates. For `k = 1` nothing changes.

On the checked-in catalog, at unchanged geometry, the D columns of the 92
packing folds with `k > 1` fall from 113,162 to 28,332 on fp32 (`k = 4`) and
from 284,092 to 142,152 on fp64 (`k = 2`). Each such fold adds 96 bytes on
fp32 or 32 bytes on fp64, plus a grinding nonce of at most two bytes. The
admission rule `k s | d_A` then becomes `s | d_A`, which admits packing at
A-ring dimensions below `64 k`, for example `d_A = 128` on fp32.

## Intent

### Goal

Replace the `k s`-coordinate partial openings and quotient of a packing fold
by `s`-coordinate ones for `k` in `{2, 4}`, by reducing the fold's batched
`E`-valued claim to one claim that is `E`-linear in partial openings that
live in `S`. Then admit every production subring dimension that divides `d_A`.

### Invariants

- **Completeness.** For every admitted geometry an honest prover's collapse
  message, partial openings, and quotient satisfy every identity under
  [Architecture](#architecture), at every `tau` and `alpha`.
- **Soundness.** A prover that makes the verifier accept a false claim breaks
  one of: binding of the original or partial commitments, the existing claim
  batching, the collapse challenge (conditional bad fraction at most
  `(2k - 2)/|E|`), the fold-challenge extraction of the packing spec, the
  ring switch (at most `(2s - 1)/|E|`, unchanged), or the existing range,
  sum-check, and MSIS terms.
- **Transcript order.** The batching coefficients are drawn after every
  commitment, point, and claimed value of the fold is bound; the collapse
  challenge after them and after the collapse message. Every collapsed
  partial opening is bound after the collapse challenge and before any fold
  challenge.
- **`k = 1` is unchanged.** No collapse message, challenge, or grinding entry
  exists. Through step 2 the candidate domain is also today's, and every
  `k = 1` schedule keeps its geometry. Step 3 widens the domain for every `k`.
- **One method.** The `k s`-coordinate relation does not stay as a second
  method, flag, fallback, or planner candidate. The collapse adds no schedule
  field: `k` and the fold's opening methods determine it.
- **No panic.** The verifier rejects a malformed or truncated collapse
  message with an error; the element count comes from the validated schedule
  ([verifier no-panic contract](../docs/verifier-contract.md)).
- **Source moments.** From step 2 the planner's search state carries the
  source moments of a recursive witness without the tensor factor
  ([rule](evaluation-trace-removal.md#source-encoding-and-the-response-model)).
- **Old artifacts are rejected.** Every step from 2 to 6 raises the
  [versions and tags](#versions). A proof, descriptor, or catalog of the step
  before fails validation and is never reinterpreted.

### Non-Goals

- Collapsing to an intermediate field of degree `k' < k`, which leaves
  `(k / k') s` coordinates and still needs `k` terms in the `z_hat` weight.
- Zero-knowledge masks for the collapse message. Every element of the
  message is a `K`-linear function of the committed coefficients. It is
  therefore a private message of `PrivateProofChannel`, sent through
  `exchange_private_extension_group`. Until masks are specified, a masked
  channel rejects a packing fold or terminal with `k > 1` with an error. A
  mask design must work in base-field coordinates, because the Frobenius map
  is `K`-linear and not `E`-linear.
- Extension degree 8, new moduli, and backward-compatible decoding.
  Acceptance covers `Q32Offset99` (`k = 4`) and `Q64Offset59` (`k = 2`);
  `Q128Offset6A23801F` has `k = 1`. Catalogs and proofs are regenerated.

## Evaluation

### Acceptance Criteria

- [ ] A Rust reference model implements the definitions under
      [Architecture](#architecture) literally. The optimized prover and
      verifier agree with it, and the prepared Stage 2 weights equal its
      dense weights lane by lane, on fp32 and fp64, in both basis modes, on
      folds with several groups, with `rho > 1`, and with `slots > 1`.
- [ ] Honest proofs verify end to end on fp32, fp64, and fp128, and on a
      test-only schedule with a two-chunk packing fold on fp32 and on fp64.
      At step 2 every fp128 schedule keeps its geometry.
- [ ] The verifier rejects a mutated collapse element, a truncated collapse
      message, and a failed collapse grind; a masked channel rejects a
      packing fold with `k > 1`; prover and verifier emit the event order of
      [Transcript and grinding](#transcript-and-grinding).
- [ ] In the regenerated catalog every packing group has
      `partial = quotient = s`, `opening_method_census.py --mode transition`
      passes at steps 2 and 3, and `d_width_census.py` reports the collapsed
      D width for every packing fold.
- [ ] After step 3 the planner admits `(k, d_A, s) = (4, 128, 64)`, still
      rejects an unregistered `s` and an `s` that does not divide `d_A`, and
      its pruned search equals the unpruned search on the new domain.
- [ ] Each step rejects the proof, `.aks` artifact, and descriptor of the
      step before it, and records a decision for every regression.

### Testing Strategy

The Rust reference model is the main defense: dense arithmetic in `S`,
Frobenius by exponentiation, and the form `<lambda, U>` by definition.
`collapse_check.py` in the evidence folder is a Python model of the same
identities on one group and small parameters.

### Performance

`d_width_census.py --summary` evaluates today's D width formula and the
collapsed one on every checked-in schedule at `72d0519a4`
([output](evidence/galois-collapsed-packing/d-width-summary-72d0519a4.txt)).
Today's formula reproduces the artifact's width on all 278 packing folds. The
ratio per fold is 3.6 to 4 on the 38 fp32 folds, 10 of which need padding,
and 1.89 to 2 on the 54 fp64 folds, 11 of which need padding.

Example, the `fp32_dense` row `final=20:1;precommitted=20:1`: the root fold
has two groups, each with one claim, 32 blocks, 11 opening digits, `s = 64`,
and `d_D = 256`. Today D takes `2 * 32 * 11 = 704` ring columns. With the
collapse four blocks share one D ring element: `2 * 8 * 11 = 176` columns.
The next fold has 26 blocks and 8 digits: 208 columns today and
`ceil(26 / 4) * 8 = 56` after, with two unused slots per digit.

Per group with `B` pairs the prover adds about `2 k B s` multiplications in
`E`. Stage 2 and the verifier evaluate `k` structured `z_hat` terms where
they evaluate one today. None of this is measured yet.

Each of steps 2 to 6 runs the cases of `.github/workflows/profile-bench.yml`
on its merge base and head (three measured runs, medians) and regenerates
the catalog. A benchmark median that grows by more than 3 percent, and every
catalog row whose planner `proof_bytes` grow at all, needs a recorded
maintainer decision before the step merges. Step 2 adds a review report with
the medians of peak memory and proof length, which today's report lacks.

## Design

### Architecture

#### Notation

`K = F_q` is the base field, `E` its extension of degree `k`,
`sigma(x) = x^q` the Frobenius map, and `Tr` the trace to `K`. `d_A` is the
A-ring dimension, `s` the challenge subring dimension, `S = K[Y]/(Y^s + 1)`,
and `rho = d_A / s` the stride (`subring_embedding_stride`); `Y` maps to
`X^rho`. `ct(y) = y_0` and `m = s / (2k)`. `theta_0 = 1, ..., theta_(k-1)` is
the basis of `E` that `FpExtEncoding` documents. In a packing group `i`
ranges over the (claim, block) pairs, `x` over positions, and `a < rho`,
`j < s` over the coefficient index `a + rho j`. `f_(i,x,a,j)` in `K` is a
committed coefficient and `F_(i,x,a)(Y) = sum_j f_(i,x,a,j) Y^j`. The opening
point is `[r_pack | r_tail | r_M | r_B]`, `w` is the basis weight, and
`v_claim = sum w(r_B, block) w(r_M, x) w(r_pack, a) w(r_tail, j) f_(i,x,a,j)`.
Every weight is a polynomial in the coordinates of its point with prime-field
coefficients, which gives `sigma(w(r, u)) = w(sigma(r), u)`.

#### The field inside the subring

Hypotheses: `q` is an odd prime with `q = 5 mod 8` and `q > 2k - 2`; `k > 1`
and `s` are powers of two with `2k | s`. Both production extension profiles
meet them for every `s >= 64`. The map

```text
iota : E -> S,   iota(theta_0) = 1,   iota(theta_b) = Y^(b m) - Y^(s - b m)
```

is `embed_subfield` at ring dimension `s`, an injective ring homomorphism.
Its adjoint for the trace forms is

```text
P(y) = (y_0 / k) theta_0 + sum_(b>=1) ((y_(b m) - y_(s - b m)) / (2k)) theta_b,
(P1)  P(iota(x) y) = x P(y)          (P2)  Tr(P(y)) = ct(y).
```

`sigma` acts on the `theta` basis as a signed permutation. The prover and the
verifier apply it through that table and never by exponentiation.

#### The collapse

For `lambda` in `E` indexed by `(x, a)` and `U` in `S` indexed by `i`, define
the `E`-bilinear form

```text
<lambda, U> = P( sum_i U_i * sum_(x,a) iota(lambda_(x,a)) F_(i,x,a) ).
```

Let `v = sum gamma_claim v_claim` be the fold's batched target, with the
existing `EvaluationBatch` coefficients, and
`u_i = gamma_claim(i) w(r_B, block(i))`. (P1) and (P2) split `v` into `k`
branches, `r < k`:

```text
lambda^(r)_(x,a) = sigma^(-r)( w(r_M, x) w(r_pack, a) )
V_r              = sum_j iota( sigma^(-r)( w(r_tail, j) ) ) Y^(-j)
U^(r)_i          = iota( sigma^(-r)(u_i) ) V_r
A_r              = <lambda^(r), U^(r)>,          v = sum_(r<k) sigma^r(A_r).
```

Take the nodes `t_n = n` for `0 <= n <= 2k - 2` and the Lagrange basis
`L_0, ..., L_(k-1)` over the first `k` nodes. The polynomial

```text
H(T) = <sum_r L_r(T) lambda^(r), sum_r iota(L_r(T)) U^(r)>
     = sum_(r,r') L_r(T) L_r'(T) M[r][r'],      M[r][r'] = <lambda^(r), U^(r')>
```

has degree at most `2k - 2` and `H(t_r) = A_r`. A fold with several groups
sums the group forms and runs one collapse.

1. The prover sends `A_0, ..., A_(k-2)` and then `H(t_k), ..., H(t_(2k-2))`:
   `2(k - 1)` elements of `E`.
2. The verifier derives the last diagonal value from the target,
   `a_(k-1) = sigma^(-(k-1))( v - sum_(r<k-1) sigma^r(a_r) )`.
3. The verifier draws one challenge `tau` in `E`, interpolates `v* = H(tau)`
   through the `2k - 1` values, and sets `kappa_r = L_r(tau)`. Every
   denominator is a nonzero prime-field constant.
4. The remaining claim is `<lambda*, U*> = v*`, with
   `lambda* = sum_r kappa_r lambda^(r)` and `U* = sum_r iota(kappa_r) U^(r)`.

For `k = 2` the message is `(A_0, H(2))` with
`H(2) = M[0][0] - 2 (M[0][1] + M[1][0]) + 4 M[1][1]`. Write
`T_kappa(x) = sum_r kappa_r sigma^(-r)(x)`, a `K`-linear map on `E`; then
`lambda*_(x,a) = T_kappa( w(r_M, x) w(r_pack, a) )`.

#### Collapsed partial openings and the relations

The partial opening of pair `i` is

```text
e_i = sum_(x,a) iota(lambda*_(x,a)) F_(i,x,a)(Y) = sum_j iota( T_kappa(p_(i,j)) ) Y^j   in S,
```

where `p_i` is the packing spec's partial opening, with `k s` coordinates.
The prover still computes `p_i` and builds the collapse message from it;
`p_i` is never committed. `partial_base_field_width()` returns `s`.

*Scalar opening row.* The fold keeps its one row. Its target is `v*`, and its
weight on coordinate `j` of pair `i` is
`Omega(i, j) = sum_(r<k) kappa_r sigma^(-r)(u_i) omega_r(j)` with
`omega_r(j) = P(V_r Y^j)`. Each `omega_r(j)` is a sum of `2k - 1` shifted
tail weights at the point `sigma^(-r)(r_tail)`, times the constants `1/k`
and `theta_b / (2k)`.

*Consistency and quotient.* With fold challenges `c_i` in `S` and the folded
source `Z = sum_i c_i(X^rho) F_i`, the identity
`sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_i c_i e_i` holds in `S`. Over
`K[Y]` the difference of the two unreduced products is `(Y^s + 1) Q`, with
`Q` of `s` base-field coordinates in one coordinate plane.

*Ring switch and Stage 2.* The verifier checks the residual at `alpha` as
today; its degree is at most `2s - 1`. The partial-opening and quotient
weights are the packing spec's without the coordinate planes. The `z_hat`
weight is a sum of `k` terms of today's tensor form, one per Frobenius power:

```text
W_z(x, a) = iota(lambda*_(x,a))(alpha) = sum_(d<k) C_d w(sigma^d(r_M), x) w(sigma^d(r_pack), a),
```

where `C_d = sum_(r<k) psi_(d+r) sigma^(d+r)(kappa_r)` and
`psi_d = sum_(b<k) iota(theta_b)(alpha) sigma^d(theta*_b)`, with
`theta*_0 = 1/k` and `theta*_b = theta_b / (2k)`. Several terms now address
the same Stage 2 lane, and the prover adds every contribution into that
lane's weight; today `PreparedPackingLaneMap::add_segment` rejects a second
segment on a lane.

#### Layout of the partial openings

The D commitment binds the digits of the coordinates of each `e_i`. A D
source unit is a run of `max(s, d_D)` coordinates that D reads as whole ring
elements:

```text
slots         = max(s, d_D) / s        blocks per unit
ring_elements = max(s, d_D) / d_D      D ring elements per unit and digit
chunk_units   = ceil(chunk_blocks / slots).
```

Units are formed inside one witness chunk and one claim, never across either.
A group's D segment has
`num_claims * (sum of chunk_units) * ring_elements * L` ring columns for `L`
opening digits, and a coordinate's index is `projected_coefficient_index`
with the unit as its entry. When `d_D <= s` a unit is a block and the layout
is today's at width `s`. When `d_D > s` one D ring element holds the same
digit of `slots` consecutive blocks. Unused slots in a chunk's last unit hold
zeros and have zero weight in the scalar opening and consistency terms; the D
rows and the range check treat them as ordinary digits. Every D ring
dimension that is admissible today stays admissible.

#### Transcript and grinding

For a packing fold with `k > 1` the order becomes:

```text
commitments, points, claimed values   unchanged
claim batching coefficients           EvaluationBatch     (moved before the payload)
collapse message                      CollapseMessage     (new FoldSite)
collapse challenge tau                CollapseChallenge   (new GrindingSite)
partial-opening payload               OpeningPayload
fold response and everything after    unchanged
```

The batching draw keeps its function, count, and loss factor. It moves
because the payload now depends on `tau`, and `tau` needs the batched target.
The grinding plan gains one `CollapseChallenge` entry per packing fold with
`k > 1`: proof of work, multiplicity 1, loss factor
`polynomial_identity_loss_factor(2k - 2)`, which is 2 bits at `k = 2` and 3
at `k = 4`, at the first unused discriminator (17) and site family (117).
The collapse message has a schedule-derived count and no length prefix.

#### Admission

Step 2 keeps today's predicate, `k s | d_A` and `d_D | k s`. Step 3 replaces
it, for every `k`, by `s | d_A` with no condition between `d_D` and `s`.
Step 3 adds no SIS table entry: a newly admitted fold rounds its collision
target up to the smallest audited bound at `(profile, d_A)` with
`ceil_supported_linf_bound`, as every target without an exact entry does
today, and the candidate does not exist if no bound covers it. The planner
and the audit call the same function. fp128 rows may change from step 3.
`packing_factor` no longer exists; reports print `rho`.

#### What each component does

- **Prover:** draws the batching coefficients before the payload, builds the
  collapse message from the uncollapsed partials, applies `T_kappa`, and
  commits `s`-coordinate partials and an `s`-coordinate quotient.
- **Verifier:** reads exactly `2(k - 1)` elements, derives the last diagonal
  value, interpolates `v*`, and evaluates the `k`-term weights.
- **Planner:** prices width `s`, the D width above, and the collapse elements
  at `challenge_field_bytes` in `NonterminalLevelLayout`; the nonce is priced
  from the plan entry.
- **Schedule audit and setup:** compute the D width from the resolved chunk
  partition; a sum of per-chunk ceilings is not a function of the total.

#### Versions

Today `PROTOCOL_VERSION` is 8 and `AKITA_INSTANCE_DESCRIPTOR_VERSION`, which
is also the `.aks` `protocol_epoch`, is 6. Each step `N` from 2 to 6 raises
them to `N + 7` and `N + 5`, and puts `v(N + 7)` into the five tags
`PROTOCOL_TAG`, `STANDALONE_SESSION_TAG`, `COMMITMENT_DIGEST_TAG`,
`CONTEXT_DOMAIN`, and `FIELD_DIGEST_TAG`. `GRINDING_QUERY_POLICY_REVISION`
goes from 5 to 6 at step 2, when the site catalog gains `CollapseChallenge`,
and to 7 at step 6. Steps 2 to 4 keep the `.aks` schema and the layout of the
binary verifier view.

#### Security review

No maintainer has reviewed the soundness argument. Before the status moves to
`approved`, a maintainer security review must settle:

1. *Source binding before batching.* The original and recursive commitments
   fix the source that the moved `EvaluationBatch` argument needs, under the
   packing spec's weak-opening contract, without the payload.
2. *Claim identity.* Every claimed value in the batch is bound at its point
   before the draw, including setup-prefix claims and the predecessor's
   Stage 2 evaluation.
3. *Batching accounting.* `independent_batch_loss_factor` and its extraction
   tree still apply after the draw moves, with the same claim count.
4. *Collapse.* The derived diagonal value, the interpolation, and the single
   challenge give the conditional degree bound `2k - 2`.
5. *Extraction at the collapse site.* The `(2k - 1)`-child argument applies
   to complete accepting subtrees that share the extracted source.
6. *Fold extraction.* The packing spec's fold forks bind the collapsed
   partials through the same A, B, D, F, and H obligations, and its
   bounded-response and short-collision reasoning still applies.
7. *Padding.* Unused D slots can have zero scalar and consistency weight
   while staying ordinary D and range-check inputs.
8. *Ring switch.* The residual is fixed before `alpha`, its degree bound
   `2s - 1` holds for the width-`s` quotient, and the existing row
   aggregation and multi-group accounting apply.
9. *Complete-tree accounting.* The site's local loss and its debit in the
   complete extraction tree are consistent in the sense of
   [`specs/transcript-grinding.md`](transcript-grinding.md#fold-work-decision-and-total-security-accounting),
   together with the branching factors, the oracle-query count, and the
   extraction cost, or the target is raised. This spec does not prove it.
10. *Zero knowledge.* The `K`-linearity of the collapse message and its
    private-channel classification are right, and rejecting masked extension
    packing folds is enough until masks are specified.

### Alternatives Considered

- **Other collapse messages.** A binary-tree collapse sends the same
  `2(k - 1)` elements and needs two challenges and two nonces at `k = 4`.
  Sending the table entries costs `k^2 - 1` elements.
- **Keep the batching draw after the payload.** The collapse then needs a
  second batching challenge, with its own grinding site and nonce.
- **Require `d_D | s`, or form D source units across claims or chunks.** The
  first makes the D ring dimension of 36 of the 38 checked-in fp32 and fp64
  rows inadmissible. The second breaks the contiguous runs per (chunk, claim)
  that the tensor emission needs.

## Documentation

Step 2 updates `book/src/how/proving/root-fold-ring-switch.md`,
`book/src/how/transcript.md`, `book/src/how/verification.md`, and the packing
spec. On approval the four specs join the live set of `specs/PRUNING.md`.

## Execution

1. **Field maps and reference model.** The Frobenius table, `P`, the Rust
   reference model, and their tests. No protocol change.
2. **Collapse cutover.** One PR, because prover, verifier, and catalogs must
   change together. Admission stays today's. The source-moment rule and the
   benchmark review report land here, with the `step2-` catalog comparison.
3. **Wider admission.** The predicate `s | d_A`, the migrated planner tests,
   regenerated catalogs, and the `step3-` comparison.

### Open points

- No part has had a maintainer security review. The moved batching draw and
  item 9 above need it most.
- Prover time, verifier time, and memory are not measured, and the step-2
  catalog comparison cannot separate the collapse from the corrected source
  moments.
- What the SIS round-up costs the folds that step 3 admits is not known.
  Exact entries are left to the finer SIS tables spec of
  [#612](https://github.com/LayerZero-Labs/akita/pull/612).
- The sync to `dev` must check whether a masked channel reaches packing folds
  over an extension field there, and specify the masks first if it does.

## References

- [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md):
  the method this spec amends.
- [`specs/transcript-grinding.md`](transcript-grinding.md): the grinding plan
  and fold extraction.
- [`specs/evidence/galois-collapsed-packing/`](evidence/galois-collapsed-packing/README.md):
  the scripts and their outputs at `72d0519a4`.
