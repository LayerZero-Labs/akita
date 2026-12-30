# Spec: Galois-collapsed subring coefficient packing

| Field | Value |
|---|---|
| Author(s) | Quang Dao |
| Created | 2026-12-30 |
| Status | proposed |
| PR | [#611](https://github.com/LayerZero-Labs/akita/pull/611) (this spec); implementation PRs target `main` |
| Supersedes | |
| Superseded-by | |
| Book-chapter | book/src/how/proving/root-fold-ring-switch.md |

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, **SHOULD NOT**,
and **MAY** in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they
appear in all capitals.

This spec amends
[`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md),
called *the packing spec* below. It reuses that spec's notation and changes
only what it names. It is a change to the current protocol, so it targets
`main` ([`docs/branches.md`](../docs/branches.md)).

## Summary

Under `SubringCoefficientPacking` with extension degree `k > 1`, each partial
opening `e_i` and the packing quotient have `k s` base-field coordinates,
because the opening is `E`-valued and the challenge subring `S` is defined over
the base field. This spec adds a short interactive step, the *Galois collapse*,
that runs after the opening claims are bound and before the partial openings
are committed. The prover sends `2(k - 1)` elements of `E` per fold and the
verifier samples `log2(k)` challenges. Afterwards the partial opening of every
(claim, block) pair is one element of `S`, with `s` base-field coordinates, and
the packing quotient is one polynomial over the base field with `s`
coordinates.

After the collapse, a packing fold over an extension field has the witness
shapes that a `k = 1` packing fold has today. The differences are in public
weights that the verifier computes: the `z_hat` consistency weight and the
scalar opening weight are each a sum of `k` structured terms, one per power of
the Frobenius map. For `k = 1` the collapse is empty and the protocol is the
one in the packing spec.

The change has three effects:

- Partial-opening and quotient coordinates at every packing fold with `k > 1`
  drop by the factor `k`.
- The admission rule `k s | d_A` becomes `s | d_A`, which admits packing at
  A-ring dimensions below `64 k` (for example `d_A = 128` on the 32-bit
  profile).
- Each packing fold with `k > 1` adds `2(k - 1)` elements of `E` to the proof:
  96 bytes on the 32-bit profile (`k = 4`) and 32 bytes on the 64-bit profile
  (`k = 2`), plus at most two nonce bytes per collapse challenge.

The net effect on proof bytes depends on the planner and is measured, not
claimed; see [Performance](#performance).

## Intent

### Goal

Replace the `k s`-coordinate partial openings and quotient of
`SubringCoefficientPacking` by `s`-coordinate ones for every extension degree
`k` in `{2, 4}`, by reducing the `E`-valued opening claims of a fold to one
claim that is `E`-linear in partial openings that live in `S`.

The feature is done when the prover and verifier run the collapse at every
packing fold with `k > 1`, the planner prices and admits the collapsed
geometry, the catalogs are regenerated, and the acceptance criteria below
pass.

### Invariants

1. **Completeness.** For every admitted geometry, an honest prover's collapse
   messages, collapsed partial openings, and quotient satisfy the verifier's
   collapse recursion, the scalar opening row, the consistency identity over
   `K[Y]`, and the ring-switch identity at every `alpha`. The identities are
   stated in [Architecture](#architecture).
2. **Soundness.** A prover that makes the verifier accept a false opening
   claim breaks one of: binding of the original or partial commitments, the
   collapse challenges (error at most `(2 log2(k) + 1) / |E|` per fold before
   grinding), the fold-challenge extraction of the packing spec, the ring
   switch (error at most `(2s - 1)/|E|`, unchanged), or the existing range,
   sum-check, and MSIS terms. Each new challenge is a typed site in the
   grinding plan with its own loss factor.
3. **Transcript order.** Every collapse challenge is sampled after the
   commitment, the opening points, and every claimed value are bound and
   after the collapse messages it protects. Every coordinate of every
   collapsed partial opening is bound after the last collapse challenge and
   before any fold challenge.
4. **`k = 1` is unchanged.** With `k = 1` there are no collapse messages, no
   collapse challenges, and no new grinding sites, and every relation equals
   the packing spec's relation.
5. **One method.** `SubringCoefficientPacking` has one meaning per protocol
   version. The implementation MUST NOT keep the `k s`-coordinate relation
   as a second selectable method, flag, or fallback.
6. **No new schedule metadata.** The collapse is determined by `k` and `s`.
   The serialized opening method keeps its fields. The implementation MUST
   NOT add a per-candidate certificate, registry entry, or `PlannerPolicy`
   field for it.
7. **Verifier no-panic contract.** Malformed or truncated collapse messages
   are rejected with an error. Message counts come from the validated
   schedule, never from the proof.
8. **Unit differences and the A route are unchanged.** Fold challenges are
   still sampled in `S` from the audited family at dimension `s`, and the
   LS18 condition of the packing spec still gives unit differences. Every
   packing fold still uses the Linf A security route.
9. **Old artifacts are rejected.** `PROTOCOL_VERSION` and
   `AKITA_INSTANCE_DESCRIPTOR_VERSION` change, so a proof or catalog produced
   before this change fails validation and is never reinterpreted.

### Non-Goals

1. **Terminal.** The terminal keeps `EvaluationTrace` with the extension
   opening reduction. The packing spec keeps that terminal because, in its
   example (one claim, six blocks, `k = 4`, `s = 64`), a transparent packing
   terminal sends `6,144` bytes of raw partial openings against `3,616`
   opening bytes today. With the collapse the same partial openings take
   `1,536` bytes plus `96` bytes of collapse messages, so that comparison
   reverses. A packing terminal still has to be specified end to end,
   including how the final witness is bound and how the planner prices it.
   It is a follow-up.
2. **Reduced evaluation.** Packing still requires the quotient-lift relation
   mode. Reduced evaluation stays available only with `EvaluationTrace` at
   direct single-chunk folds.
3. **Removing `EvaluationTrace`, the tensor source encoding, or the extension
   opening reduction.** They stay wherever the level policy selects them
   today. Removing them depends on the two follow-ups above.
4. **An L2 route for packing folds.** The operator-norm identity in the
   packing spec still holds, and `s = d_A` makes the embedding the identity,
   but this spec does not admit an L2 packing candidate.
5. **Partial collapse to an intermediate field.** See
   [Alternatives Considered](#alternatives-considered).
6. **Zero-knowledge masking of the collapse messages.** The messages are
   linear in the witness. They go through the same proof-message interface as
   other field-element messages, so the zero-knowledge extension on `dev` can
   route them through its private-message seam. This spec does not define
   the masks. A mask design must work in base-field coordinates, because the
   Frobenius map is linear over the base field and not over `E`.
7. **Extension degree 8 and new moduli.** The algebra below holds for every
   power-of-two `k` with `2k | s` on a prime `q = 5 mod 8`. Acceptance covers
   the production profiles only: `Q32Offset99` with `k = 4` and `Q64Offset59`
   with `k = 2`. `Q128Offset6A23801F` has `k = 1`.
8. **D ring elements that span several blocks.** The first implementation
   keeps the rule that `d_D` divides the partial width, which is now `s`.
9. **Backward-compatible decoding.** Catalogs and proofs are regenerated, not
   aliased.

## Evaluation

### Acceptance Criteria

Algebra and completeness:

- [ ] `iota` is multiplicative, and the Frobenius coordinate map equals
      `frobenius_pow`, for `Ext2` over `2^64 - 59` and `FpExt4` over
      `2^32 - 99`, at every `s` in `{64, 128, 256, 512, 1024, 2048}`.
- [ ] `P` satisfies `P(iota(x) y) = x P(y)` and `Tr(P(y)) = y_0`, and matches
      its closed form on monomials.
- [ ] A slow reference model in Rust reproduces every identity in
      [Architecture](#architecture) and agrees with the production kernels on
      random inputs: collapse messages, collapsed partial openings, scalar
      opening row, quotient, and the `k`-term ring-switch evaluation. It
      covers both `BasisMode` values, stride `d_A / s = 1` and larger, several
      groups with different `s` in one fold, and several claims per group.
- [ ] The quotient computed from the uncollapsed fold product equals the
      quotient computed directly from the folded witness.

Soundness and transcript:

- [ ] The verifier rejects, with an error and without panicking, a proof
      with: one altered diagonal value; one altered cross term; one altered
      partial-opening coordinate; one altered quotient coordinate; a collapse
      message moved after the partial-opening payload; a truncated collapse
      message.
- [ ] A `logging-transcript` test asserts the site order of one packing fold
      with `k > 1`: claims bound, batching challenge, diagonal message, then
      message and challenge per round, then the partial-opening payload, then
      the fold challenges.
- [ ] The grinding plan contains one entry per collapse challenge with loss
      factors 1 (batching) and 2 (each round), and the plan cursor is fully
      consumed.
- [ ] With `k = 1`, a packing fold emits no collapse site, and every
      regenerated fp128 catalog row equals its row on the base commit in
      setup fields, first-direct capacity, proof bytes, fold levels, and the
      per-level methods, dimensions, and widths of
      `artifacts/schedule-catalog.tsv`.

Planner and sizing:

- [ ] Admission accepts exactly the candidates with `s | d_A`, `d_D | s`, and
      an audited challenge family at `s`; tests cover `d_A = 128` with
      `s in {64, 128}` at `k = 4`.
- [ ] The planner's proof-byte price for a fold equals the bytes of an actual
      proof for that fold, including collapse messages and nonces.
- [ ] `scripts/generate-schedule-artifacts.sh --check-catalog` passes on the
      regenerated catalog, and the comparison evidence described under
      [Performance](#performance) is checked in.

End to end:

- [ ] Prove and verify pass for the fp32 and fp64 dense, one-hot, and
      recursive catalog families, including a row with a precommitted group
      and a multi-chunk row.
- [ ] The repository gates in `AGENTS.md` pass: the three Clippy
      configurations, the full test pass, and the doc guardrails.

### Testing Strategy

The reference model is the main defense. It implements the definitions in
[Architecture](#architecture) literally (dense polynomial arithmetic in `S`,
Frobenius by exponentiation, the form `<lambda, U>` by definition) and is
compared with the optimized prover and verifier paths. A Python model of the
same identities is checked in at
[`specs/evidence/galois-collapsed-packing/collapse_check.py`](evidence/galois-collapsed-packing/collapse_check.py).
It passes for `q in {5, 13, 29, 37}`, `k in {2, 4, 8}`, `s in {8, 16}`, strides
1, 2, and 4, and both basis modes, with one group and one claim; run it with
`python3 specs/evidence/galois-collapsed-packing/collapse_check.py`. The
batching of several claims and groups is covered by the Rust reference model
only.

Existing packing tests stay green after their expected widths change from
`k s` to `s`. Golden transcript digests and schedule artifacts are regenerated
in the cutover PR.

### Performance

Three claims are made, each with its check.

1. **Width.** Per packing group with `k > 1`, committed partial-opening
   coordinates drop from `k s` to `s` per (claim, block) pair and digit, and
   quotient coordinates from `k s` to `s`. Check: the `partial=` and
   `quotient=` fields in `artifacts/schedule-catalog.tsv` equal `s`.
   Baseline example: in the `fp32_dense` row with one precommitted
   20-variable group, the root fold commits `2 * 32 * 11 * 256 = 180,224`
   partial-opening coordinates (`input_width` 704 at `d_D = 256`), which is
   5.3 percent of that fold's output witness length `3,407,872`. After the
   collapse the same fold commits `45,056`.
2. **Added bytes.** Each packing fold with `k > 1` adds exactly
   `2(k - 1) * ceil(bits(E) / 8)` bytes of collapse messages and at most two
   nonce bytes per collapse challenge. Check: the exact-pricing test above.
3. **Prover work.** The collapse adds about `(2k - 1) B s` multiplications in
   `E` per group with `B` (claim, block) pairs, and no pass over the witness.
   The D commitment and the quotient rows handle `k` times fewer
   coordinates. Check: the `dense_fp32`, `dense_fp64`, `onehot_fp32`, and
   `onehot_fp64` profile modes
   ([`book/src/usage/profiling.md`](../book/src/usage/profiling.md)) on the
   base and head commits, reported with the `run-benchmarks` label.
   Expected direction: total prover time does not increase.

Proof bytes are measured, not predicted. The cutover PR checks in
`base.tsv`, `head.tsv`, and `comparison.tsv` under
`specs/evidence/galois-collapsed-packing/`, in the format of
[`specs/evidence/subring-coefficient-packing/`](evidence/subring-coefficient-packing/README.md),
comparing `proof_bytes`, setup fields, and per-level methods for every
`(family, logical_key)`. Two facts bound what to expect:

- At folds that already use packing, the direct effect is the added collapse
  bytes against a witness that is a few percent shorter.
- At folds that use `EvaluationTrace` today, the extension opening reduction
  costs 560 to 656 bytes per level in the checked-in fp32 and fp64 rows, and
  about 1.9 to 2.8 KB per proof including the terminal. The wider admission
  rule lets the planner replace it at Linf single-chunk folds, at the price
  of the quotient-lift relation mode. Whether the planner takes that trade is
  the planner's result.

If a regenerated row has more proof bytes than the row it replaces, the PR
MUST list it and the maintainers decide whether the cutover proceeds.

### Verification status

- Checked numerically with the model above: every identity in
  [Architecture](#architecture), including the closed forms for `P`, the tail
  functionals, the quotient construction, and the `k`-term coefficients.
- Checked by reading code on `main` at `72d0519a4`: the extension-field
  basis and `embed_subfield`, the geometry and width functions, the D-width
  rule, the planner admission function, the verifier and prover term
  structures, catalog serialization, and the version constants.
- Not checked against code: the order of transcript events inside a fold as
  implemented, the shape of the grinding-site and fold-site enums, the
  private-message seam, and the terminal flow. The transcript and grinding
  requirements below are stated against the normative text of the packing
  spec and [`specs/transcript-grinding.md`](transcript-grinding.md).

## Design

### Architecture

#### Notation

`K = F_q`, `E` is the degree-`k` extension, `sigma(x) = x^q` is the Frobenius
map on `E`, and `Tr = sum_(r<k) sigma^r` is the trace to `K`. `d_A` is the
A-ring dimension, `s` the challenge subring dimension,
`S = K[Y]/(Y^s + 1)`, and `rho = d_A / s` is the embedding stride (the packing
spec writes it `k h`; the code calls it `subring_embedding_stride`). `Y` maps
to `X^rho`.

Within one packing group, `i` ranges over the (claim, block) pairs, `x` over
positions, `a < rho` and `j < s` over the coefficient index `a + rho j`, and
`f_(i,x,a,j)` in `K` is the committed coefficient. Write
`F_(i,x,a)(Y) = sum_j f_(i,x,a,j) Y^j` in `S`. The group's opening point
splits into `r_M`, `r_pack`, `r_tail`, and `r_B` as in the packing spec, with
`r_pack` now having `log2(rho)` coordinates. `w` is the schedule's `w_basis`.
For every claim the claimed value is

```text
v_claim = sum over (block, x, a, j) of
          w(r_B, block) w(r_M, x) w(r_pack, a) w(r_tail, j) f_(i,x,a,j).
```

Both basis modes satisfy `sigma(w(r, u)) = w(sigma(r), u)` with `sigma`
applied to each coordinate of `r`, because every weight is a polynomial in the
coordinates with coefficients in the prime field.

`ct(y) = y_0` is the constant coefficient of `y` in `S`.

#### The field inside the subring

`E` is stored in the basis `theta_0 = 1, theta_1, ..., theta_(k-1)` that
`FpExtEncoding` documents as the ring-subfield basis. Let `m = s / (2k)`.
The map

```text
iota : E -> S,   iota(theta_0) = 1,   iota(theta_b) = Y^(b m) - Y^(s - b m)
```

is `embed_subfield` at ring dimension `s`. It is an injective ring
homomorphism, so `S` is a vector space over `E`. It requires `2k | s`, which
holds for every production `s >= 64` and `k <= 4`.

`sigma` acts on the `theta` basis as a signed permutation that fixes
`theta_0` and depends only on `q mod 4k`. The implementation MUST apply
`sigma` through that table. It MUST NOT exponentiate on the proving or
verifying path.

Define `P : S -> E` by

```text
P(y) = (y_0 / k) theta_0 + sum_(b=1..k-1) ((y_(b m) - y_(s - b m)) / (2k)) theta_b.
```

`P` is the adjoint of `iota` for the trace forms: `Tr(x P(y)) = ct(iota(x) y)`
for all `x` in `E` and `y` in `S`. This follows from
`Tr(theta_a theta_b) = 0` for `a != b`, `Tr(theta_0^2) = k`, and
`Tr(theta_b^2) = 2k` for `b >= 1`. Two consequences are used below:

```text
(P1)  P(iota(x) y) = x P(y)          P is E-linear
(P2)  Tr(P(y)) = ct(y)
```

#### Trace split

For every finite family `a_n` in `E`, `y_n` in `S`, (P1) and (P2) give

```text
sum_n a_n ct(y_n) = sum_(r<k) sigma^r( P( sum_n iota(sigma^(-r)(a_n)) y_n ) ).
```

Apply this to `v_claim`, using `f_(i,x,a,j) = ct(Y^(-j) F_(i,x,a))`.
For a vector `lambda` in `E` indexed by `(x, a)` and a vector `U` in `S`
indexed by `i`, define the form

```text
<lambda, U> = P( sum_i U_i * sum_(x,a) iota(lambda_(x,a)) F_(i,x,a) )   in E.
```

It is `E`-bilinear: `<t lambda, U> = <lambda, iota(t) U> = t <lambda, U>`.
With weights `u_i` in `E` over the pairs of the group, define for each branch
`r < k`:

```text
lambda^(r)_(x,a) = sigma^(-r)( w(r_M, x) w(r_pack, a) )
V_r              = sum_j iota( sigma^(-r)( w(r_tail, j) ) ) Y^(-j)
U^(r)_i          = iota( sigma^(-r)(u_i) ) V_r
A_r              = <lambda^(r), U^(r)>.
```

Then `sum_i u_i (opening of pair i) = sum_(r<k) sigma^r(A_r)`.

#### Batching the claims of a fold

Let the fold consume `n` packing claims over all its groups. If `n = 1`, set
`zeta = 1`. Otherwise the verifier samples `zeta_1, ..., zeta_n` in `E` as one
challenge message. Set `u_i = zeta_claim(i) * w(r_B, block(i))` and

```text
v = sum over claims of zeta_claim * v_claim.
```

A fold has one form per group, each in that group's own `S`. Every value
below named `A_r`, a cross term, or `v*` is the sum of the group forms. The
sum is still `E`-bilinear in the node coefficients, so one collapse serves
the whole fold.

#### The collapse

The collapse runs only when `k > 1`.

1. The prover sends `A_0, ..., A_(k-2)` as one message. The verifier sets
   `a_r = A_r` for `r < k - 1` and

   ```text
   a_(k-1) = sigma^(-(k-1))( v - sum_(r<k-1) sigma^r(a_r) ).
   ```

2. The node list starts as the `k` branches in order, node `r` holding
   `(lambda^(r), U^(r), a_r)`. For each round `l = 1, ..., log2(k)`:
   - for every pair of adjacent nodes `(2n, 2n+1)` the prover sends the cross
     term
     `X_n = <lambda_(2n), U_(2n+1)> + <lambda_(2n+1), U_(2n)>`,
     all pairs of the round in one message;
   - the verifier samples one challenge `t_l` in `E`;
   - node `n` of the next list is
     `lambda_(2n) + t_l lambda_(2n+1)`,
     `U_(2n) + iota(t_l) U_(2n+1)`, and
     `a_(2n) + t_l X_n + t_l^2 a_(2n+1)`.
3. One node remains. Its claim is `v*`. With
   `gamma_r = product of t_l over the set bits l - 1 of r`, its vectors are

   ```text
   lambda* = sum_r gamma_r lambda^(r),      U*_i = sum_r iota(gamma_r) U^(r)_i,
   ```

   and the remaining claim is `<lambda*, U*> = v*`.

The prover sends `(k - 1) + (k/2 + k/4 + ... + 1) = 2(k - 1)` elements of
`E`, each in the canonical extension-field encoding used by other proof
messages.

Write `T_gamma(x) = sum_r gamma_r sigma^(-r)(x)`, a `K`-linear map on `E`.
Then `lambda*_(x,a) = T_gamma( w(r_M, x) w(r_pack, a) )`.

#### Collapsed partial openings

The partial opening of pair `i` is

```text
e_i = sum_(x,a) iota(lambda*_(x,a)) F_(i,x,a)(Y)      in S,
```

with `s` base-field coordinates in the layout `[claim][block][j]`. The map
from the block to `e_i` is `S`-linear.

The prover does not rescan the witness. Let `p_i` in `E^s` be the partial
opening of the packing spec, `p_(i,j) = sum_(x,a) w(r_M,x) w(r_pack,a) f_(i,x,a,j)`,
produced by the existing kernels. Then

```text
e_i = sum_j iota( T_gamma(p_(i,j)) ) Y^j.
```

Every collapse message is an `E`-linear combination of the `k x k` table

```text
G[a][b] = <lambda^(a), U^(b)> = sum_j omega_b(j) sigma^(-a)( D_(a-b)[j] ),
D_d[j]  = sum_i sigma^d(u_i) p_(i,j),
```

with `omega_b` defined below and indices of `D` taken modulo `k`. `D_0` is
the block contraction the scalar opening already computes.

#### Scalar opening row

The fold has one scalar opening row, replacing the per-group rows of the
packing spec:

```text
sum over groups, i, j of  Omega(i, j) e_(i,j) = v*,
Omega(i, j) = sum_(r<k) gamma_r sigma^(-r)(zeta_claim(i)) w(sigma^(-r)(r_B), block(i)) omega_r(j),
omega_r(j)  = P(V_r Y^j).
```

In closed form, let `w_r[j] = w(sigma^(-r)(r_tail), j)`, extended to all
integers by `w_r[j + s] = -w_r[j]`. Then

```text
omega_r(j) = (1/k) w_r[j] + sum_(b=1..k-1) (theta_b / (2k)) ( w_r[j - b m] + w_r[j + b m] ).
```

The Stage 2 weight on the digits of `e` is therefore a sum of `k` structured
terms, each the product of a scalar, a block weight at a conjugate point, a
length-`s` tail vector, and the gadget digit weight. Because every shift is a
multiple of `m`, each tail vector factors into a tensor over the low
`log2(m)` index bits and a dense vector of length `2k` over the high bits;
an implementation MAY use that factorization.

#### Consistency and the quotient

Fold challenges `c_i` are sampled in `S` and the folded source is
`Z = sum_i c_i(X^rho) F_i`, as in the packing spec. Write
`Z_(x,a)(Y) = sum_j z_(x, a + rho j) Y^j`. `S`-linearity gives, in `S`,

```text
sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_i c_i e_i.
```

Over `K[Y]` both sides are unreduced products of degree at most `2s - 2`, and

```text
N(Y) = sum_i c_i(Y) e_i(Y) - sum_(x,a) iota(lambda*_(x,a))(Y) Z_(x,a)(Y) = (Y^s + 1) Q(Y),
```

with `Q` in `K[Y]` of degree at most `s - 2`. `Q` has `s` base-field
coordinates and one coordinate plane. Unlike the packing spec, the second
product also wraps, because `iota(lambda*)` has degree up to `s - m`:

```text
Q = high_s( sum_i c_i e_i ) - high_s( sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) ),
```

where `high_s` takes the coefficients of degree `s` and above of the
unreduced product. The prover computes the second term without touching the
witness. Let `p_Z = sum_i c_i p_i` reduced in `E[Y]/(Y^s + 1)`, which the
existing fold kernel produces, and write the `theta` coordinates
`T_gamma(p_(Z,j)) = sum_b pi_(b,j) theta_b`. Then

```text
sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_(b<k) iota(theta_b)(Y) * ( sum_j pi_(b,j) Y^j )
```

as unreduced products, each with a multiplier of at most two nonzero
coefficients.

#### Ring switch and Stage 2 terms

The verifier samples `alpha` in `E` after `Q` and the next witness commitment
are bound, and checks `N(alpha) = (alpha^s + 1) Q(alpha)`. A false `N` is a
nonzero polynomial of degree at most `2s - 1`, so the error stays
`(2s - 1)/|E|`.

The three contributions of a packing group to the Stage 2 weight become:

- **Partial openings.** Weight `c_i(alpha) alpha^j G_open[digit]` on the
  digits of `e_i`. There are no coordinate planes.
- **Quotient.** Weight `-(alpha^s + 1) alpha^j` on the `s` coordinates of
  `Q`, with the existing digit layout.
- **`z_hat` consistency.** The weight on the digit at `(x, a, j)` is
  `iota(lambda*_(x,a))(alpha) alpha^j G[digit]`. The map
  `Psi(x) = iota(x)(alpha) = sum_b x_b theta_b(alpha)`, with
  `theta_b(alpha) = alpha^(b m) - alpha^(s - b m)`, is `K`-linear on `E`, so
  it is a combination of Frobenius powers:

  ```text
  Psi(T_gamma(x)) = sum_(q<k) C_q sigma^q(x),
  C_q   = sum_(r<k) psi_(q+r) sigma^(q+r)(gamma_r),
  psi_q = sum_(b<k) theta_b(alpha) sigma^q(theta*_b),
  ```

  with `theta*_0 = 1/k`, `theta*_b = theta_b / (2k)`, and indices modulo `k`.
  The weight is the sum of `k` terms

  ```text
  C_q * w(sigma^q(r_M), x) * w(sigma^q(r_pack), a) * alpha^j * G[digit],
  ```

  each of the tensor form the verifier already evaluates for the single
  `z_hat` term of the packing spec.

The A rows, B and D rows, the two evaluations `c_i(alpha)` and
`c_i(alpha^rho)`, and the native Stage 2 term are unchanged.

Verifier work per packing group grows from one to `k` tensor evaluations for
the `z_hat` term and for the scalar opening term, plus `O(k^2)` field
operations for the `C_q` and `O(k s)` for the tail vectors.

#### Transcript order

For a fold with packing groups and `k > 1`, the dependency order of the
packing spec becomes:

1. Bind the instance, schedule, opening method, dimensions, layouts, opening
   points, original commitments, and every claimed value `v_claim`.
2. If `n > 1`, sample the batching challenges `zeta`.
3. Bind the diagonal message `A_0, ..., A_(k-2)`.
4. For each round, bind the round's cross terms, then sample `t_l`.
5. Bind the complete D or H payload that commits to every base-field
   coordinate of every collapsed `e_i`.
6. Sample the subring fold challenges `c_i`.
7. Bind the folded witness, A and B data, the quotient `Q`, and the next
   witness commitment.
8. Sample `alpha`, the relation-row coefficients, and later sum-check
   challenges.

Steps 2 to 4 are new. Each new message and challenge has its own
domain-separated site, so a verifier cannot read a collapse message as any
other message. The verifier reads exactly `k - 1` elements in step 3 and
`k / 2^l` in round `l`; these counts come from the schedule.

Each of the challenges in steps 2 and 4 is one entry of the grinding plan of
[`specs/transcript-grinding.md`](transcript-grinding.md), with loss factor 1
for step 2 and 2 for each round. For the production fields, whose
cardinality is just below `2^128`, these give 1 and 2 grinding bits. The
plan digest that the descriptor binds changes accordingly.

#### Soundness argument

The packing spec's extraction is unchanged except that the partial-opening
ring is `S` instead of `C`. From two accepting transcripts that differ in
one fold challenge, with `delta = c_j - c'_j`,

```text
A (z - z') = delta(X^rho) t_j,
sum_(x,a) iota(lambda*_(x,a)) (G(z - z'))_(x,a) = delta(Y) e_j     in S.
```

`delta` is a unit in `S` by the LS18 condition, so the committed `e_j` equals
the collapsed partial opening of the extracted block. The functional
`lambda*` is fixed before `e_j` is bound, so it is the same in both
transcripts.

Let `F` be the blocks that the original commitment binds. The scalar opening
row then states `<lambda*, U*>_F = v*`. Suppose a claimed `v_claim` is false
for `F`:

- Batching: `v != sum_claim zeta_claim v_claim(F)` except with probability
  `1/|E|`.
- Diagonal: `a_(k-1)` is derived so that `sum_r sigma^r(a_r) = v`, so some
  `a_r` differs from the true `A_r(F)`.
- Round `l`: for a pair with a false claim, the verifier's update and the
  true value of the combined node are two different polynomials of degree
  at most 2 in `t_l`, by bilinearity. They agree at at most two points, so a
  false claim remains after the round except with probability `2/|E|`.

So `v* != <lambda*, U*>_F` except with probability
`(2 log2(k) + 1)/|E|`, which contradicts the accepted row. The theorem
statement of the packing spec gains these terms, each priced by its grinding
entry, and is otherwise unchanged.

#### Planner, geometry, and pricing

- **Width.** The partial and quotient width of a packing group is `s` for
  every `k`. `SubringCoefficientPackingGeometry::partial_base_field_width`
  and `OpeningMethod::physical_coefficient_width` return `s`. The relation
  row geometry has modulus dimension `s` and one coordinate plane.
- **Admission.** Conditions 2, 3, and 7 of the packing spec's candidate
  admission become `s | d_A`, `rho = d_A / s >= 1`, and `d_D | s`. The other
  conditions are unchanged. `packing_factor` (`h`) no longer exists; reports
  that print it print `rho`.
- **`d_D`.** Schedules that pair `s` with `s < d_D <= k s` today (for example
  `s = 64`, `d_D = 256` at the fp32 root) are no longer admissible. The
  planner chooses a smaller `d_D` or a larger `s`. This is the main planner
  risk, and the comparison evidence is its check.
- **Level policy.** Unchanged. Folds 0 and 1 and every multi-chunk
  nonterminal fold require packing with quotient lift; single-chunk folds at
  level 2 or later may use either method; the terminal uses
  `EvaluationTrace`. The packing domain at those later folds is no longer
  empty when `d_A < 64 k`.
- **Pricing.** `akita-params::layout::proof_size` gains one function for the
  collapse bytes of a fold: `2(k - 1)` challenge-field elements plus the
  nonce widths from the grinding plan, and zero when `k = 1`. The planner
  and the runtime schedule validation both call it.
- **Objective and policy.** The selection objective and `PlannerPolicy` are
  unchanged.

#### Serialization and versions

- The serialized `OpeningMethod` is unchanged: tag 1 followed by `s`.
- The proof stream gains the collapse messages at fixed positions with
  fixed, schedule-derived counts and no length prefix. A short read, a
  non-canonical field element, or a failed grind check is an error.
- `PROTOCOL_VERSION` goes from 8 to 9 and
  `AKITA_INSTANCE_DESCRIPTOR_VERSION` from 6 to 7. The second is the
  `protocol_epoch` of the schedule artifact envelope, so every `.aks` file on
  the old epoch is rejected.
- Every catalog family is regenerated with
  `scripts/generate-schedule-artifacts.sh` and validated with its
  `--check-catalog` mode and the CI drift job. The fp128 rows are expected
  to keep their schedules.

#### Affected code

| Area | Files | Change |
|---|---|---|
| Field maps | `crates/akita-types/src/field_reduction.rs` | Frobenius coordinate table, `P`, tests for `embed_subfield` on `Ext2` |
| Geometry | `crates/akita-params/src/layout/subring_packing_geometry.rs`, `layout/params/precommitted.rs`, `layout/relation_rhs_layout.rs`, `schedule.rs` | width `s`, admission, one plane |
| Pricing | `crates/akita-params/src/layout/proof_size.rs`, `crates/akita-schedules/src/runtime.rs` | collapse bytes |
| Relation | `crates/akita-types/src/proof/coefficient_packing_relation.rs`, `crates/akita-types/src/subring_coefficient_packing.rs` | conjugate points, `k`-term weights, no `beta_t` planes |
| Prover | `crates/akita-cpu-backend/src/arithmetic/coefficient_packing_fold.rs`, `opaque/witness_build/coefficient_packing.rs`, `opaque/witness_build/relation_quotient.rs`, `opaque/sumcheck/relation_range_image/coefficient_packing_terms.rs` | table `G`, collapse, quotient, lane weights |
| Verifier | `crates/akita-verifier/src/coefficient_packing_relation/compact.rs`, `packed_direct.rs`, `stages/stage2.rs`, `stages/ring_switch.rs` | collapse recursion, `k` tensor families, widths |
| Transcript | `crates/akita-transcript/src/proof_stream.rs`, `crates/akita-params/src/transcript_grinding/plan.rs`, `crates/akita-params/src/descriptor_bytes.rs` | sites, plan entries, versions |
| Planner | `crates/akita-planner/src/schedule_params/candidate/opening.rs`, `suffix_dp/candidates.rs`, report binaries | admission, pricing, reports |

The partial-opening kernels in
`crates/akita-cpu-backend/src/arithmetic/coefficient_packing.rs` and the
one-hot kernel are unchanged: they still produce `p_i`.

### Alternatives Considered

1. **Collapse to an intermediate field of degree `k' < k`.** The partial
   opening then lives in `E` tensored over that field with `S` and has
   `(k / k') s` coordinates, and the `z_hat` weight still needs `k` terms.
   Full collapse is admissible whenever `2k | s`, which every production
   geometry satisfies, so the intermediate case is never the better choice
   and is not built.
2. **Tail weights inside the functional.** Placing `V_r` in `lambda` instead
   of `U` gives the same messages but makes the prover multiply in `S` once
   per branch and (claim, block) pair. With `V_r` in `U`, the collapsed
   partial opening comes from the existing `p_i` by coordinate maps alone.
3. **One-round collapse.** Sending the `k^2 - 1` independent entries of the
   table `G` and combining them with one challenge costs more bytes than the
   tree (`15` against `6` elements at `k = 4`).
4. **One collapse per claim.** It avoids the batching challenge and costs
   `2(k - 1)` elements per claim instead of per fold.
5. **Keep the `k s` relation as a second planner candidate.** It would
   guarantee that no row gets worse, at the cost of two relation paths in the
   prover and verifier. Rejected under the single-source rule; the measured
   comparison decides the cutover instead.
6. **The alternatives the packing spec rejected.** That spec rules out an
   `S`-linear projection `p_i = e_(i,0) + eta e_(i,1) + ...` of the old
   partial opening because it does not preserve the `E`-valued opening, and
   a ring-valued interpolation whose opening operators are only `K`-linear.
   The collapse differs on both points. It replaces the claim itself, through
   prover messages and challenges, before any partial opening is bound, and
   the only map applied to the witness, `F -> e`, is `S`-linear. The
   `K`-linear Frobenius map is applied to public weights only.
7. **D ring elements spanning several blocks (`s | d_D`).** It would keep
   today's `d_D` choices. It changes the D layout and is left out of the
   first implementation; revisit it if the comparison evidence shows the
   `d_D | s` rule costs proof bytes.
8. **L2 route at `s = d_A`.** See Non-Goals.

## Documentation

- The cutover PR updates
  [`book/src/how/proving/root-fold-ring-switch.md`](../book/src/how/proving/root-fold-ring-switch.md)
  and the packing spec's sections on the partial opening, scalar opening,
  consistency quotient, Stage 2 terms, transcript order, candidate admission,
  and non-goals.
- When this spec is approved, add it to the live set in
  `specs/PRUNING.md`, `book/src/foundations/spec-index.md`, and
  `scripts/check-spec-references.sh`.
- After the cutover lands and the Book chapter carries the protocol, fold
  this record into the packing spec or archive it per `specs/PRUNING.md`.

## Execution

All PRs target `main`.

1. **Field maps and reference model.** Frobenius table, `P`, the Rust
   reference model, and their tests. No protocol change.
2. **Cutover.** Geometry, relation, prover, verifier, transcript sites,
   grinding plan, pricing, admission with `d_D | s` and the unchanged
   `k s | d_A` domain, version bumps, regenerated catalogs and golden
   digests, comparison evidence, and the documentation updates.
3. **Wider admission.** Relax the planner domain to `s | d_A`, regenerate the
   catalogs, and add a second comparison.

Step 2 is one PR because the prover, verifier, and catalogs must change
together for the test pass to stay green.

## References

- [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md):
  the method this spec amends.
- [`specs/transcript-grinding.md`](transcript-grinding.md): grinding plan,
  challenge sites, and fold extraction.
- [`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md):
  reduced evaluation, which this spec leaves unchanged.
- [`docs/branches.md`](../docs/branches.md): base-branch rule for protocol
  changes.
- Lyubashevsky and Seiler, "Short, Invertible Elements in Partially Splitting
  Cyclotomic Rings and Applications to Lattice-Based Zero-Knowledge Proofs"
  (LS18), for the unit-difference condition.
