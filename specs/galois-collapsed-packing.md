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
called *the packing spec* below. It changes only what it names. It is a
change to the current protocol, so it targets `main`
([`docs/branches.md`](../docs/branches.md)).

## Summary

Under `SubringCoefficientPacking` with extension degree `k > 1`, each partial
opening and the packing quotient have `k s` base-field coordinates, because
the opening is `E`-valued and the challenge subring `S` is defined over the
base field. This spec adds a short interactive step, the *Galois collapse*,
that runs after the opening claims are batched and before the partial
openings are committed. The prover sends `2(k - 1)` elements of `E` per fold
and the verifier samples `log2(k)` challenges. Afterwards the partial opening
of every (claim, block) pair is one element of `S`, with `s` base-field
coordinates, and the packing quotient is one polynomial over the base field
with `s` coordinates.

After the collapse, a packing fold over an extension field has the witness
shapes that a `k = 1` packing fold has today. The differences are in public
weights that the verifier computes: the `z_hat` consistency weight and the
scalar opening weight are each a sum of `k` structured terms, one per power
of the Frobenius map. For `k = 1` the collapse is empty and the protocol is
the one in the packing spec.

The change has four effects:

- Partial-opening and quotient coordinates at every packing fold with `k > 1`
  drop by the factor `k`.
- Every D ring dimension that is admissible today stays admissible. When
  `d_D > s`, one D ring element holds `d_D / s` consecutive partial openings.
- The admission rule `k s | d_A` becomes `s | d_A`, which admits packing at
  A-ring dimensions below `64 k` (for example `d_A = 128` on the 32-bit
  profile).
- Each packing fold with `k > 1` adds `2(k - 1)` elements of `E` to the
  proof: 96 bytes on the 32-bit profile (`k = 4`) and 32 bytes on the 64-bit
  profile (`k = 2`), plus at most two nonce bytes per collapse round.

This spec is also the first of three steps toward removing the extension
opening reduction from extension-field proofs. The other two steps, a packing
terminal and packing under reduced evaluation, are follow-ups; see
[Non-Goals](#non-goals) and [Performance](#performance) for the bytes each
one addresses.

## Intent

### Goal

Replace the `k s`-coordinate partial openings and quotient of
`SubringCoefficientPacking` by `s`-coordinate ones for every extension degree
`k` in `{2, 4}`, by reducing the batched `E`-valued opening claim of a fold
to one claim that is `E`-linear in partial openings that live in `S`.

The feature is done when the prover and verifier run the collapse at every
packing fold with `k > 1`, the planner prices and admits the collapsed
geometry, the catalogs are regenerated, and the acceptance criteria below
pass.

### Invariants

1. **Completeness.** For every admitted geometry, an honest prover's
   collapse messages, collapsed partial openings, and quotient satisfy the
   verifier's collapse recursion, the scalar opening row, the consistency
   identity over `K[Y]`, and the ring-switch identity at every `alpha`. The
   identities are stated in [Architecture](#architecture).
2. **Soundness.** A prover that makes the verifier accept a false opening
   claim breaks one of: binding of the original or partial commitments, the
   existing claim batching, a collapse round (conditional bad fraction at
   most `2 / |E|` per round, `log2(k)` rounds per fold), the fold-challenge
   extraction of the packing spec, the ring switch (error at most
   `(2s - 1)/|E|`, unchanged), or the existing range, sum-check, and MSIS
   terms. Each collapse round challenge is one entry of the grinding plan
   with loss factor 2.
3. **Transcript order.** The claim batching coefficients are drawn after
   every commitment, opening point, and claimed value of the fold is bound.
   Every collapse challenge is drawn after the batching coefficients and
   after the collapse messages it protects. Every coordinate of every
   collapsed partial opening is bound after the last collapse challenge and
   before any fold challenge.
4. **`k = 1` is unchanged.** With `k = 1` there are no collapse messages, no
   collapse challenges, and no new grinding entries. The order of messages
   and challenges and every relation equal the packing spec's.
5. **One method.** `SubringCoefficientPacking` has one meaning per protocol
   version. The implementation MUST NOT keep the `k s`-coordinate relation
   as a second selectable method, flag, or fallback.
6. **No new schedule metadata.** The collapse is determined by `k` and the
   fold's opening methods. The serialized opening method keeps its fields.
   The implementation MUST NOT add a per-candidate certificate, registry
   entry, or `PlannerPolicy` field for it.
7. **Verifier no-panic contract.** Malformed or truncated collapse messages
   are rejected with an error. Message counts come from the validated
   schedule, never from the proof.
8. **Unit differences and the A route are unchanged.** Fold challenges are
   still sampled in `S` from the audited family at dimension `s`, and the
   LS18 condition of the packing spec still gives unit differences. Every
   packing fold still uses the Linf A security route.
9. **Old artifacts are rejected.** `PROTOCOL_VERSION` and
   `AKITA_INSTANCE_DESCRIPTOR_VERSION` change, so a proof or catalog
   produced before this change fails validation and is never reinterpreted.

### Non-Goals

1. **Terminal.** The terminal keeps `EvaluationTrace` with the extension
   opening reduction. The packing spec keeps that terminal because, in its
   example (one claim, six blocks, `k = 4`, `s = 64`), a transparent packing
   terminal sends `6,144` bytes of raw partial openings against `3,616`
   opening bytes today. With the collapse the same partial openings take
   `1,536` bytes plus `96` bytes of collapse messages, so that comparison
   reverses. A packing terminal still has to be specified end to end,
   including how the final witness is bound and how the planner prices it.
   It is a follow-up spec.
2. **Reduced evaluation.** Packing still requires the quotient-lift relation
   mode. Reduced evaluation stays available only with `EvaluationTrace` at
   single-chunk folds
   ([`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md)).
   Packing under reduced evaluation is a follow-up spec.
3. **Removing `EvaluationTrace`, the tensor source encoding, or the
   extension opening reduction.** They stay wherever the level policy
   selects them today. Removing them depends on the two follow-ups above.
4. **An L2 route for packing folds.** The operator-norm identity in the
   packing spec still holds, and `s = d_A` makes the embedding the identity,
   but this spec does not admit an L2 packing candidate.
5. **Partial collapse to an intermediate field.** See
   [Alternatives Considered](#alternatives-considered).
6. **Zero-knowledge masking of the collapse messages.** For fixed public
   challenges, every collapse message is a `K`-linear function of the
   committed coefficients, so it is a private message in the sense of
   `PrivateProofChannel`
   (`crates/akita-transcript/src/proof_stream/private.rs`) and is sent
   through `exchange_private_extension_group`. This spec does not define
   masks for it. Until a mask design is specified, a masked channel MUST
   reject a packing fold with `k > 1` with an error, as the extension
   opening reduction rejects a masked channel today
   (`crates/akita-types/src/eor_sites.rs`). A mask design must work in
   base-field coordinates, because the Frobenius map is `K`-linear and not
   `E`-linear.
7. **Extension degree 8 and new moduli.** The algebra below holds under the
   hypotheses in [The field inside the subring](#the-field-inside-the-subring).
   Acceptance covers the production profiles only: `Q32Offset99` with
   `k = 4` and `Q64Offset59` with `k = 2`. `Q128Offset6A23801F` has `k = 1`.
8. **Backward-compatible decoding.** Catalogs and proofs are regenerated,
   not aliased.

## Evaluation

### Acceptance Criteria

Algebra and completeness:

- [ ] `iota` is multiplicative, and the Frobenius coordinate table equals
      exponentiation by `q` on random elements, for `Ext2` over `2^64 - 59`
      and `FpExt4` over `2^32 - 99`, at every `s` in
      `{64, 128, 256, 512, 1024, 2048}`. The tests include the constant
      basis element `theta_0` and check that the map has order `k`.
- [ ] `P` satisfies `P(iota(x) y) = x P(y)`, `Tr(P(y)) = y_0`, and
      `P(iota(x)) = x / k`, and matches its closed form on monomials.
- [ ] A slow reference model in Rust implements the definitions in
      [Architecture](#architecture) literally and agrees with the production
      kernels on random inputs for: the branch table from the contractions
      `D_d`, the collapse messages, the coefficients `kappa_r`, the collapsed
      partial openings, the scalar opening row, the quotient, and the signed
      `k`-term consistency row. It covers both `BasisMode` values, stride
      `d_A / s = 1` and larger, several groups with different `s` in one
      fold, several claims per group, a partial final block, and a
      zero-padded recursive input point.
- [ ] The quotient computed from the uncollapsed fold product equals the
      quotient computed directly from the folded witness.
- [ ] Layout tests cover `d_D < s`, `d_D = s`, and `d_D > s`, including a
      pair count that is not a multiple of `d_D / s` (six pairs with
      `d_D / s = 4`). They assert the flat index of every partial-opening
      digit, the D segment width, and that the Stage 2 and Stage 3 layouts
      give the same flat weights on the D scan.

Soundness and transcript:

- [ ] The verifier rejects, with an error and without panicking, a proof
      with: one altered diagonal value; one altered cross term; one altered
      partial-opening coordinate; one altered quotient coordinate; a
      collapse message moved after the partial-opening payload; a truncated
      collapse message; a non-canonical field element in a collapse message.
- [ ] A `logging-transcript` test asserts the event order of one packing
      fold with `k > 1` and of one with `k = 1`, as listed under
      [Transcript order](#transcript-order).
- [ ] For a fold with `k > 1` the grinding plan contains the
      `EvaluationBatch` entry (when the fold has more than one claim), then
      one `CollapseRound` entry with loss factor 2 per round, then
      `FoldResponse`. The prover and verifier plan cursors are fully
      consumed.
- [ ] A unit test with a channel whose `is_masked()` returns true asserts
      that a packing fold with `k > 1` is rejected with an error.
- [ ] With `k = 1`, a packing fold emits no collapse event, and every
      regenerated fp128 catalog row equals its row on the base commit in
      setup fields, first-direct capacity, proof bytes, fold levels, and the
      per-level methods, dimensions, and widths of
      `artifacts/schedule-catalog.tsv`.
- [ ] A proof and a schedule artifact produced on the base commit are
      rejected by the head verifier and artifact loader. Both fixtures are
      checked in as tests.
- [ ] A maintainer other than the author reviews the
      [Soundness argument](#soundness-argument) and records the result on
      the cutover PR. See [Risks](#risks).

Planner and sizing:

- [ ] Among candidates that meet every other admission condition of the
      packing spec, the planner keeps exactly those with `s | d_A`. Tests
      cover `d_A = 128` with `s in {64, 128}` at `k = 4`.
- [ ] The fixed bytes of the collapse messages in an actual proof equal
      `2(k - 1)` encoded elements of `E` per packing fold with `k > 1`, and
      equal the planner's price for them.
- [ ] The nonce maxima priced for the collapse rounds equal the widths in
      the grinding plan, and are counted once. The realized proof length is
      reported separately and is at most the planner's price. The parser
      bound of `crates/akita-schedules/src/runtime.rs` is still derived
      independently and covers the collapse messages.
- [ ] `scripts/generate-schedule-artifacts.sh --check-catalog` passes on the
      regenerated catalog, and the comparison evidence described under
      [Performance](#performance) is checked in.

End to end:

- [ ] Prove and verify pass for the fp32 and fp64 dense, one-hot, and
      recursive catalog families, including a row with a precommitted group.
- [ ] Prove and verify pass for two test-only schedules with a multi-chunk
      packing fold over an extension field: `Q32Offset99` (`k = 4`) with
      `BasisMode::Lagrange` and `Q64Offset59` (`k = 2`) with
      `BasisMode::Monomial`, each with two chunks at fold 0 and
      `SubringCoefficientPacking` at `s = 64`. No checked-in fp32 or fp64
      catalog row has a multi-chunk fold, so these schedules are built by
      the tests.
- [ ] The repository gates in `AGENTS.md` pass: the three Clippy
      configurations, the full test pass, and the doc guardrails.

### Testing Strategy

The reference model is the main defense. It implements the definitions in
[Architecture](#architecture) literally (dense polynomial arithmetic in `S`,
Frobenius by exponentiation, the form `<lambda, U>` by definition) and is
compared with the optimized prover and verifier paths.

A Python model of the same identities is checked in at
[`specs/evidence/galois-collapsed-packing/collapse_check.py`](evidence/galois-collapsed-packing/collapse_check.py).
Run it with
`python3 specs/evidence/galois-collapsed-packing/collapse_check.py`. Its
[README](evidence/galois-collapsed-packing/README.md) lists the identities
it asserts and the eight parameter tuples it runs. The model has one group.
It does not cover several groups, digits, the D layout, or the transcript;
the Rust reference model and the layout tests cover those.

Existing packing tests stay green after their expected widths change from
`k s` to `s`. Golden transcript digests and schedule artifacts are
regenerated in the cutover PR.

### Performance

**Width (exact).** Per packing group with `k > 1`, committed partial-opening
coordinates drop from `k s` to `s` per (claim, block) pair and digit, and
quotient coordinates from `k s` to `s`. Check: the `partial=` and
`quotient=` fields of `artifacts/schedule-catalog.tsv` equal `s`.

Example at unchanged geometry: in the `fp32_dense` row with one precommitted
20-variable group, the root fold has 64 pairs (two claims, 32 live blocks),
11 opening digits, `s = 64`, and `d_D = 256`. Today the D commitment takes
`64 * 11 = 704` ring columns, `180,224` coordinates, which is 5.3 percent of
that fold's output witness length `3,407,872`. With the collapse and the
same `d_D`, four pairs share a D ring element: `16 * 11 = 176` ring columns,
`45,056` coordinates.

**Added bytes (exact).** Each packing fold with `k > 1` adds
`2(k - 1)` encoded elements of `E`, 16 bytes each on both extension
profiles, and one grinding nonce of at most two bytes per collapse round.

**Prover work (counted, then measured).** Per group with `B` pairs, counting
multiplications in `E`:

| Step | Count | Note |
|---|---|---|
| Block contractions `D_d`, `d < k` | `k B s` | from the uncollapsed partials |
| Tail vectors `omega_r` | `k s` | plus `2(k - 1) k s` additions |
| Branch table `M` | `k^2 s` | every entry is used by the last round |
| `T_kappa` on every uncollapsed coordinate | `k B s` | `k^2 B s` base-field multiplications in matrix form |
| Quotient, second term | `k s` | on the reduced fold product |

The uncollapsed partial openings (`k s` coordinates per pair) are kept in
memory until the fold challenges are applied; that is `k B s` field elements
per group, as today. Three things shrink by the factor `k`: the D commitment
input, the first quotient term, and the quotient rows. Two things grow:

- Stage 2 carries `k` structured `z_hat` consistency terms instead of one
  when `rho > 1`. They share the factor `alpha^j` and differ in the position
  and `r_pack` weights. When `rho = 1` the `k` terms merge into one term
  with a combined position weight.
- The verifier evaluates `k` tensor families for the `z_hat` term and
  `k * max(1, d_D / s)` for the scalar opening term, instead of one each.

Check: the `dense_fp32`, `dense_fp64`, `onehot_fp32`, and `onehot_fp64`
profile modes ([`book/src/usage/profiling.md`](../book/src/usage/profiling.md))
on the base and head commits, reported with the `run-benchmarks` label. The
report gives total prover time, the Stage 2 phase time, peak memory, and
verifier time. The cutover PR MUST list any of these that grows by more than
3 percent, and the maintainers decide.

**Proof bytes (measured).** The cutover PR checks in `base.tsv`, `head.tsv`,
and `comparison.tsv` under `specs/evidence/galois-collapsed-packing/`. They
are produced with the `--catalog-snapshot`, `--catalog-baseline`, and
`--catalog-report` options of `gen_schedule_artifacts`, on the base and head
commits. For every `(family, logical_key)` the comparison gives
`proof_bytes`, the setup fields, and per level: the opening method, `d_A`,
`s`, the D ring dimension, the D rank, the D input width, and the extension
opening reduction bytes. Rows that disappear or become unsupported are
listed alongside rows whose proof bytes grow, and the maintainers decide
whether the cutover proceeds.

The checked-in catalog bounds what is at stake. It has 20 fp32 and 18 fp64
rows (`artifacts/schedule-catalog.tsv`), none with a multi-chunk fold.

| Quantity per proof | fp32 | fp64 |
|---|---|---|
| Proof bytes | 41,849 to 311,682 | 66,513 to 78,136 |
| Packing folds | 1 to 2 | 2 to 4 |
| Collapse bytes added by this spec | 96 to 192 | 64 to 128 |
| Extension opening reduction, nonterminal levels | 0 to 2,624 (mean 1,694) | 1,216 to 2,528 (mean 1,926) |
| Extension opening reduction, terminal | 560 to 688 | 560 |

A single level's extension opening reduction costs 560 to 752 bytes on fp32
and 560 to 720 on fp64. What this spec alone changes in proof bytes is the
added collapse bytes, the effect of a shorter witness on later levels, and
whatever the planner gains from the wider `s | d_A` domain. Every
nonterminal level that pays the extension opening reduction today uses
reduced evaluation, which packing does not support, so removing those bytes
needs the reduced-evaluation follow-up. The terminal bytes need the terminal
follow-up, which also shrinks the terminal's opening payload as in
Non-Goal 1.

### Risks

- **The soundness argument has had no independent adversarial review.** The
  automated review of this spec checked the honest-execution algebra, the
  code references, and the evaluation plan, and declined to assess
  soundness. A maintainer with responsibility for protocol security MUST
  review the argument before the status moves to `approved`.
- **The claim batching draw moves ahead of the partial-opening payload.**
  The current code draws it after the payload on purpose. The
  [Soundness argument](#soundness-argument) argues the batching step on
  the committed blocks instead. The security review MUST check that step
  specifically.
- **Zero knowledge with `k > 1`.** A masked channel rejects a packing fold
  with `k > 1` until masks for the collapse messages are specified. The
  sync to `dev` must check whether that extension supports extension
  fields at packing folds today, and specify the masks first if it does.
- **Arithmetic errors in the conjugate weights.** The `k`-term weights use
  Frobenius conjugates of the opening point and coefficients `C_d` that
  depend on `alpha` and the collapse challenges. The reference model and
  the differential tests are the defense.
- **Planner regressions.** The collapse adds bytes at every packing fold
  with `k > 1`. The comparison evidence is the check, and the cutover does
  not proceed on a regression without a maintainer decision.

### Verification status

- Checked numerically with the Python model: the identities listed in its
  README.
- Checked by reading code on `main` at `72d0519a4`: the extension-field
  basis and `embed_subfield`, the geometry and width functions, the witness
  index function for partial-opening digits, the D-width rule, the planner
  admission function, the verifier and prover term structures and signs,
  catalog serialization, the positional transcript rule, the versioned
  transcript tags, and the version constants.
- Checked by a separate read-only survey of the code at `a0e1a44ef`: the
  order of events in a packing fold on the prover and the verifier, the
  claim batching draw and its consumers, where the claimed values come
  from, the grinding plan entries, the field-element message functions and
  their pricing, the single scalar opening row, the terminal, and the
  level policy. [Transcript order](#transcript-order) cites the files.
- Not checked by anyone: the soundness argument. See [Risks](#risks).

## Design

### Architecture

#### Notation

`K = F_q`, `E` is the degree-`k` extension, `sigma(x) = x^q` is the Frobenius
map on `E`, and `Tr = sum_(r<k) sigma^r` is the trace to `K`. `d_A` is the
A-ring dimension, `s` the challenge subring dimension,
`S = K[Y]/(Y^s + 1)`, and `rho = d_A / s` is the embedding stride. `Y` maps
to `X^rho`. `ct(y) = y_0` is the constant coefficient of `y` in `S`.

Correspondence with the packing spec and the code:

| This spec | Packing spec | Code or meaning |
|---|---|---|
| `rho` | `k h` | `subring_embedding_stride` |
| `theta_b` | `beta_t` | canonical extension basis, `FpExtEncoding` |
| `gamma_claim` | "the existing claim batching coefficient" | the `EvaluationBatch` challenge |
| `p_i` | `e_i` | uncollapsed partial opening in `E[Y]/(Y^s + 1)`, prover-local |
| `e_i` | none | collapsed partial opening in `S`, committed |
| `Q` | `Q_pack` | packing consistency quotient |
| `kappa_r` | none | collapse coefficients |
| `M` | none | `k x k` branch table |
| `G_open`, `G_z`, `G_quot` | `G_open`, `G` | gadget digit weights of the partial openings, of `z_hat` (witness weight times fold weight), and of the quotient |

Indices: `r`, `r'`, and `d` are Frobenius exponents taken modulo `k`; `b` is
a basis index; `l` is a digit index. Within one packing group, `i` ranges
over the (claim, block) pairs with
`i = claim * num_live_blocks + block`, `x` over positions, `a < rho` and
`j < s` over the coefficient index `a + rho j`, and `f_(i,x,a,j)` in `K` is
the committed coefficient. Write `F_(i,x,a)(Y) = sum_j f_(i,x,a,j) Y^j` in
`S`.

The source point is stored in the order `[r_pack | r_tail | r_M | r_B]`,
each axis zero-padded past the source arity
(`crates/akita-types/src/subring_coefficient_packing.rs`). `r_pack` has
`log2(rho)` coordinates. `w` is the schedule's `w_basis`. For every claim the
claimed value is

```text
v_claim = sum over (block, x, a, j) of
          w(r_B, block) w(r_M, x) w(r_pack, a) w(r_tail, j) f_(i,x,a,j).
```

Both basis modes satisfy `sigma(w(r, u)) = w(sigma(r), u)` with `sigma`
applied to each coordinate of `r`, because every weight is a polynomial in
the coordinates with coefficients in the prime field.

#### The field inside the subring

Hypotheses for this section and everything that uses `iota` or `P`:

- `q` is an odd prime with `q = 5 mod 8`;
- `k > 1` and `s` are powers of two with `2k | s`;
- `E` is represented in the basis `theta_0 = 1, theta_1, ..., theta_(k-1)`
  that `FpExtEncoding` documents as the ring-subfield basis.

Both production extension profiles satisfy them for every `s >= 64`. When
`k = 1` none of this section applies: `iota` is the inclusion of `K` as
constants, `P = ct`, and there is no collapse.

Let `m = s / (2k)`. The map

```text
iota : E -> S,   iota(theta_0) = 1,
                 iota(theta_b) = Y^(b m) - Y^(s - b m)   for 1 <= b < k
```

is `embed_subfield` at ring dimension `s`. It is an injective ring
homomorphism, so `S` is a vector space over `E`.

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
`Tr(theta_b theta_b') = 0` for `b != b'`, `Tr(theta_0^2) = k`, and
`Tr(theta_b^2) = 2k` for `b >= 1`. Two consequences are used below:

```text
(P1)  P(iota(x) y) = x P(y)          P is E-linear
(P2)  Tr(P(y)) = ct(y)
```

`P` is normalized by the trace and is not a retraction onto `E`:
`P(iota(x)) = x / k`.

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
With weights `u_i` in `E` over the pairs of the group, define for each
branch `r < k`:

```text
lambda^(r)_(x,a) = sigma^(-r)( w(r_M, x) w(r_pack, a) )
V_r              = sum_j iota( sigma^(-r)( w(r_tail, j) ) ) Y^(-j)
U^(r)_i          = iota( sigma^(-r)(u_i) ) V_r
A_r              = <lambda^(r), U^(r)>.
```

Then `sum_i u_i (opening of pair i) = sum_(r<k) sigma^r(A_r)`.

#### The batched claim

The fold's claim batching is the existing one: `row_coefficients` in
`crates/akita-types/src/opening_claims.rs` at the `EvaluationBatch` site.
It draws one independent coefficient per opening claim, in the flat claim
order across all groups. A fold with a single claim draws nothing, has no
plan entry, and uses the coefficient 1. The batched target is

```text
v = sum over the fold's claims of gamma_claim * v_claim.
```

Only the position of the draw changes, and only when `k > 1`; see
[Transcript order](#transcript-order). Set
`u_i = gamma_claim(i) * w(r_B, block(i))`, where `gamma_claim(i)` is the
coefficient of the claim of pair `i`.

A fold has one form per group, each in that group's own `S`. Every value
below named `A_r`, a cross term, an entry of `M`, or `v*` is the sum of the
group forms. The sum is still `E`-bilinear in the node coefficients, so one
collapse serves the whole fold.

#### The collapse

The collapse runs only when `k > 1`.

1. The prover sends `A_0, ..., A_(k-2)` as one message. The verifier sets
   `a_r = A_r` for `r < k - 1` and

   ```text
   a_(k-1) = sigma^(-(k-1))( v - sum_(r<k-1) sigma^r(a_r) ).
   ```

2. The node list starts as the `k` branches in order, node `r` holding
   `(lambda^(r), U^(r), a_r)`. For each round `t = 1, ..., log2(k)`:
   - for every pair of adjacent nodes `(2n, 2n+1)` the prover sends the
     cross term
     `X_n = <lambda_(2n), U_(2n+1)> + <lambda_(2n+1), U_(2n)>`,
     all pairs of the round in one message;
   - the verifier draws one challenge `tau_t` in `E`;
   - node `n` of the next list is
     `lambda_(2n) + tau_t lambda_(2n+1)`,
     `U_(2n) + iota(tau_t) U_(2n+1)`, and
     `a_(2n) + tau_t X_n + tau_t^2 a_(2n+1)`.
3. One node remains. Its claim is `v*`. With
   `kappa_r = product of tau_t over the set bits t - 1 of r`, its vectors
   are

   ```text
   lambda* = sum_r kappa_r lambda^(r),      U*_i = sum_r iota(kappa_r) U^(r)_i,
   ```

   and the remaining claim is `<lambda*, U*> = v*`.

The prover sends `(k - 1) + (k/2 + k/4 + ... + 1) = 2(k - 1)` elements of
`E`, each in the canonical extension-field encoding used by other proof
messages.

Write `T_kappa(x) = sum_r kappa_r sigma^(-r)(x)`, a `K`-linear map on `E`.
Then `lambda*_(x,a) = T_kappa( w(r_M, x) w(r_pack, a) )`.

#### Collapsed partial openings

The partial opening of pair `i` is

```text
e_i = sum_(x,a) iota(lambda*_(x,a)) F_(i,x,a)(Y)      in S,
```

with `s` base-field coordinates. As a function of the committed block it is
`S`-linear, and its coefficients `iota(lambda*)` are public.

The prover computes it without a second pass over the witness. Let `p_i` in
`E^s` be the partial opening of the packing spec,
`p_(i,j) = sum_(x,a) w(r_M,x) w(r_pack,a) f_(i,x,a,j)`. Then

```text
e_i = sum_j iota( T_kappa(p_(i,j)) ) Y^j.
```

This applies the `K`-linear map `T_kappa` to values that depend on the
witness. It computes the same `e_i` as the definition because each `p_(i,j)`
is a `K`-linear combination of committed coefficients.

`p_i` is called the *uncollapsed* partial opening. It has `k s` base-field
coordinates and is a prover-local buffer; it is never committed or sent. The
dense kernel, the one-hot kernel, and the fold-product kernel keep producing
this shape. The geometry type therefore exposes two widths:
`partial_base_field_width() = s` for everything that is committed, laid
out, or priced, and an uncollapsed width `k s` that only those three prover
kernels and the collapse read.

Every collapse message is an `E`-linear combination of the `k x k` branch
table

```text
M[r][r'] = <lambda^(r), U^(r')> = sum_j omega_r'(j) sigma^(-r)( D_(r - r')[j] ),
D_d[j]   = sum_i sigma^d(u_i) p_(i,j),
```

with `omega` defined below. The diagonal message is `M[r][r]` and uses only
`D_0`. The cross terms of all rounds together use every off-diagonal entry.

#### Layout of the partial openings

The coordinates of `e_i` are laid out as `[claim][block][j]`. The D
commitment binds their gadget digits. Let `W` be the number of pairs of the
group, `L` the number of opening digits, and

```text
u     = max(s, d_D)     D source width
g     = u / s           pairs per source unit
c     = u / d_D         D ring elements per source unit and digit
units = ceil(W / g).
```

Both `s` and `d_D` are powers of two, so one divides the other and `g` and
`c` are integers with `g = 1` or `c = 1`. Coordinate `j` of digit `l` of
pair `i` is stored at

```text
unit        = floor(i / g)
offset      = (i mod g) s + j
subcolumn   = floor(offset / d_D)
coefficient = offset mod d_D
index       = ((unit c + subcolumn) L + l) d_D + coefficient
```

inside the group's partial-opening range. This is the existing
`projected_coefficient_index` of `crates/akita-params/src/witness.rs` with
source dimension `u` and `units` semantic entries. The D segment has
`units * c * L` ring columns. When `d_D <= s` this is today's layout with
partial width `s`. When `d_D > s`, one D ring element holds the same digit
of `g` consecutive pairs.

If `g` does not divide `W`, the last unit has `g - (W mod g)` unused slots
of `s` coordinates per digit. An honest prover writes zeros there. Their
weight in the scalar opening term and the consistency term is zero. The D
rows and the range check treat them as ordinary digits. Soundness does not
depend on their value, because no other relation reads them.

This replaces the packing spec's rule that `d_D` divides the partial width.
No divisibility between `d_D` and `s` is required.

#### Scalar opening row

The fold keeps its one scalar opening row, shared by all groups, at
`scalar_opening_row_index`. Two things change when `k > 1`. The target is
`v*` instead of `v`: today the verifier builds the target from one
authenticated sum per group
(`crates/akita-verifier/src/stages/opening_semantics.rs`), and with the
collapse it is the single fold value `v*` times the row weight. And the
weight on digit `l` of coordinate `j` of pair `i` is
`Omega(i, j) G_open[l]` with

```text
Omega(i, j) = sum_(r<k) kappa_r sigma^(-r)(gamma_claim(i))
                        w(sigma^(-r)(r_B), block(i)) omega_r(j),
omega_r(j)  = P(V_r Y^j).
```

In closed form, let `w_r[j] = w(sigma^(-r)(r_tail), j)`, extended to all
integers by `w_r[j + s] = -w_r[j]`. Then

```text
omega_r(j) = (1/k) w_r[j] + sum_(b=1..k-1) (theta_b / (2k)) ( w_r[j - b m] + w_r[j + b m] ).
```

The row is

```text
sum over groups, i, j, l of  Omega(i, j) G_open[l] e_hat_(i,j,l) = v*.
```

For `k = 1` it is the packing spec's row: `kappa_0 = 1`,
`omega_0(j) = w(r_tail, j)`, and `v* = v`.

The weight is a sum of `k` structured terms, each the product of a scalar, a
block weight at a conjugate point, a length-`s` tail vector, and the digit
weight. Because every shift is a multiple of `m`, each tail vector factors
into a tensor over the low `log2(m)` index bits and a dense vector of length
`2k` over the high bits; an implementation MAY use that factorization.

#### Consistency and the quotient

Fold challenges `c_i` are sampled in `S` and the folded source is
`Z = sum_i c_i(X^rho) F_i`, as in the packing spec. Write
`Z_(x,a)(Y) = sum_j z_(x, a + rho j) Y^j`. `S`-linearity gives, in `S`,

```text
sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_i c_i e_i.
```

Over `K[Y]` both sides are unreduced products of degree at most `2s - 2`.
Define the numerator

```text
N(Y) = sum_i c_i(Y) e_i(Y) - sum_(x,a) iota(lambda*_(x,a))(Y) Z_(x,a)(Y).
```

For an honest prover `N = (Y^s + 1) Q` with `Q` in `K[Y]` of degree at most
`s - 2`. `Q` is stored as `s` base-field coordinates in one coordinate
plane; the honest coefficient of `Y^(s-1)` is zero. Unlike the packing
spec, the second product also wraps, because `iota(lambda*)` has degree up
to `s - m`:

```text
Q = high_s( sum_i c_i e_i ) - high_s( sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) ),
```

where `high_s` takes the coefficients of degree `s` and above of the
unreduced product. The prover computes the second term from the reduced
fold product `p_Z = sum_i c_i p_i` in `E[Y]/(Y^s + 1)`, which the existing
fold kernel produces. Write the `theta` coordinates
`T_kappa(p_(Z,j)) = sum_b pi_(b,j) theta_b`. Then

```text
sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_(b<k) iota(theta_b)(Y) * ( sum_j pi_(b,j) Y^j )
```

as unreduced products, each with a multiplier of at most two nonzero
coefficients.

#### Ring switch and Stage 2 terms

The verifier draws `alpha` in `E` after `Q` and the next witness commitment
are bound. The residual is `R(Y) = N(Y) - (Y^s + 1) Q(Y)`, a polynomial of
degree at most `2s - 1` for any committed `Q` of `s` coordinates. The
verifier checks `R(alpha) = 0`. If `R` is not the zero polynomial this
holds with probability at most `(2s - 1)/|E|`, as in the packing spec.

At digit level the consistency row of a packing group is

```text
  sum_(i,j,l)     c_i(alpha) alpha^j G_open[l] e_hat_(i,j,l)
- sum_(x,a,j,l)   W_z(x, a)  alpha^j G_z[l]    z_hat_(x,a,j,l)
- (alpha^s + 1) sum_(j,l)    alpha^j G_quot[l] q_hat_(j,l)
= 0,
```

and it enters Stage 2 multiplied by the group's existing consistency
coefficient. The signs are those of the existing terms: partial openings
positive, `z_hat` and quotient negative. The partial-opening and quotient
weights are the packing spec's with the coordinate planes removed. The
`z_hat` weight is

```text
W_z(x, a) = iota(lambda*_(x,a))(alpha),
```

the evaluation at `alpha` of the representative of degree below `s`. The
map `Psi(x) = iota(x)(alpha) = sum_b x_b theta_b(alpha)` is `K`-linear on
`E`, with

```text
theta_0(alpha) = 1,
theta_b(alpha) = alpha^(b m) - alpha^(s - b m)   for 1 <= b < k.
```

So `Psi` composed with `T_kappa` is a combination of Frobenius powers:

```text
Psi(T_kappa(x)) = sum_(d<k) C_d sigma^d(x),
C_d   = sum_(r<k) psi_(d+r) sigma^(d+r)(kappa_r),
psi_d = sum_(b<k) theta_b(alpha) sigma^d(theta*_b),
```

with `theta*_0 = 1/k` and `theta*_b = theta_b / (2k)` for `b >= 1`. Hence

```text
W_z(x, a) = sum_(d<k) C_d w(sigma^d(r_M), x) w(sigma^d(r_pack), a),
```

a sum of `k` terms, each of the tensor form the verifier already evaluates
for the single `z_hat` term of the packing spec.

The A rows, B and D rows, the two evaluations `c_i(alpha)` and
`c_i(alpha^rho)`, and the native Stage 2 term are unchanged.

Verifier work per packing group grows from one to `k` tensor evaluations for
the `z_hat` term and to `k * g` for the scalar opening term, plus `O(k^2)`
field operations for the `C_d` and `O(k s)` for the tail vectors. When
`g > 1` the partial-opening part of the consistency term needs `g` tensor
families, because the pair index is split between the unit and the offset
inside a D ring element.

#### Transcript order

Messages carry no label. A message is identified by its position in the
schedule (`crates/akita-transcript/src/proof_stream.rs`), and the protocol
tag absorbed first names `PROTOCOL_VERSION`.

Today a packing fold runs in this order, at the root and at later folds
(`crates/akita-prover/src/protocol/prove/fold/mod.rs`,
`crates/akita-prover/src/protocol/ring_relation.rs`,
`crates/akita-verifier/src/fold/root.rs`, `fold/suffix.rs`):

```text
commitments and points          RootCommitment, RootPoint or GroupPoint
claimed values                  Openings
partial-opening payload         OpeningPayload
claim batching coefficients     EvaluationBatch
fold response and challenges    FoldResponse, FoldChallengeWork, FoldChallengeGroup
next witness                    NextWitnessPayload
alpha, tau_0, tau_1             RingSwitchAlpha, Tau0Point, Tau1Point
Stage 1, Stage 2, Stage 3
```

For a packing fold with `k > 1` the order becomes:

```text
commitments and points          unchanged
claimed values                  Openings
claim batching coefficients     EvaluationBatch            (moved)
diagonal message                CollapseDiagonal           (new)
per round: cross terms          CollapseCross              (new)
           challenge tau_t      CollapseRound              (new)
partial-opening payload         OpeningPayload
fold response and challenges    unchanged from here on
```

`CollapseDiagonal{level}` and `CollapseCross{level, round}` are new
`FoldSite` variants (`crates/akita-types/src/fold_sites.rs`).
`CollapseRound{level, round}` is a new `GrindingSite` variant
(`crates/akita-params/src/transcript_grinding.rs`). A packing fold with
`k = 1` keeps today's order and has none of the three.

Requirements:

- The `EvaluationBatch` draw keeps its function, count, and loss factor.
  Every consumer of the batching coefficients reads the vector drawn there.
  The coefficients are not drawn a second time.
- Every value the coefficients multiply is bound before the draw. Today's
  order already does this: the commitments, the points, and the claimed
  values at `Openings` precede the payload. At a later fold the witness
  claim is the predecessor's Stage 2 witness evaluation, absorbed again at
  that fold's `Openings`.
- The verifier reads exactly `k - 1` elements at `CollapseDiagonal` and
  `k / 2^t` at round `t`. These counts come from the schedule.
- Every coordinate of every collapsed partial opening is bound at
  `OpeningPayload`, after the last `tau_t` and before the fold response.

The prover code states that it delays the batching draw until the payload
has bound every opening digit. That order cannot be kept when `k > 1`: the
payload depends on `lambda*`, which depends on the collapse challenges, and
the collapse needs the batched target. The
[Soundness argument](#soundness-argument) says what replaces that
property: the batching step is argued on the committed blocks, which the
commitments bind before the draw, and not on the payload.

Grinding plan ([`specs/transcript-grinding.md`](transcript-grinding.md)),
in `append_nonterminal` of
`crates/akita-params/src/transcript_grinding/plan.rs`: the entry order of
a packing fold with `k > 1` is `EvaluationBatch` (when the fold has more
than one claim), then one `CollapseRound` entry per round with kind
`ProofOfWork` and loss factor 2, then `FoldResponse` and the existing
entries. For the production fields, whose cardinality is just below
`2^128`, loss factor 2 gives 2 grinding bits and a nonce width of 9 bits.
The plan digest that the descriptor binds changes accordingly.

#### Soundness argument

The argument is stated in the model the packing and transcript-grinding
specs use: each challenge has a bad set defined relative to the witness
that the commitments bind, and the bad fraction is priced by the grinding
plan.

*Order of the steps.* Three facts are used, in this order. First, the
fold-challenge extraction ties each committed `e_i` to the block that the
original commitment binds. Second, the collapse rounds tie the accepted
scalar row to the `k` branch values of those blocks. Third, the claim
batching ties the branch values to each claimed value. The blocks are
bound before the batching draw; the partial openings are bound after it
and after the collapse challenges. The argument therefore never reasons
about a partial opening that is fixed before the batching draw, which is
how it differs from the packing spec's order. In the extraction-tree form
used by `independent_batch_loss_factor`
(`crates/akita-params/src/transcript_grinding.rs`), the batching site has
one child per claim plus one, each collapse round has three children, and
every leaf yields the same blocks by binding.

*Extraction.* The packing spec's extraction is unchanged except that the
partial-opening ring is `S` instead of `E[Y]/(Y^s + 1)`. From two accepting
transcripts that differ in one fold challenge, with `delta = c_j - c'_j`,

```text
A (z - z') = delta(X^rho) t_j,
sum_(x,a) iota(lambda*_(x,a)) (G(z - z'))_(x,a) = delta(Y) e_j     in S.
```

`delta` is a unit in `S` by the LS18 condition, so the committed `e_j`
equals the collapsed partial opening of the extracted block. The functional
`lambda*` is fixed before `e_j` is bound, so it is the same in both
transcripts.

*Collapse.* Let `F` be the blocks that the original commitments bind, and
write `<.,.>_F` for the form evaluated on `F`. The accepted scalar opening
row states `<lambda*, U*>_F = v*`. Suppose the batched target is false,
`v != sum gamma_claim v_claim(F)`; the existing batching analysis covers the
step from a false claim to a false batched target, and it applies because
every claimed value and every committed block is bound before the draw.

- Diagonal. The verifier derives `a_(k-1)` so that
  `sum_r sigma^r(a_r) = v`. The true values satisfy
  `sum_r sigma^r(A_r(F)) = sum gamma_claim v_claim(F)`. So some `a_r`
  differs from `A_r(F)`.
- Round `t`. For a pair of nodes with at least one false claim, the
  verifier's update `a_(2n) + tau X_n + tau^2 a_(2n+1)` and the true value
  of the combined node are polynomials of degree at most 2 in `tau`, by
  bilinearity, and they differ in the constant or the quadratic
  coefficient. They agree at no more than two values of `tau`. All pairs of
  a round share `tau_t`, and it suffices that one false pair stays false.
  So a false claim remains after the round unless `tau_t` falls in a set of
  at most two values.

After `log2(k)` rounds `v* != <lambda*, U*>_F` unless some round challenge
fell in its bad set, which contradicts the accepted row. Each round is
3-special-sound: three accepting continuations with distinct `tau_t` and
the same extracted `F` force both child claims to be true.

The theorem statement of the packing spec gains `log2(k)` sites per fold
with bad fraction `2 / |E|`, each priced by its grinding entry, and is
otherwise unchanged.

#### Planner, geometry, and pricing

- **Width.** The committed partial and quotient width of a packing group is
  `s` for every `k`. `SubringCoefficientPackingGeometry::partial_base_field_width`
  and `OpeningMethod::physical_coefficient_width` return `s`. The relation
  row geometry has modulus dimension `s` and one coordinate plane.
- **D width.** `opening_d_segment_width` returns `units * c * L` as defined
  under [Layout of the partial openings](#layout-of-the-partial-openings).
  D ranks, compression source widths, and H compression geometry are
  recomputed from that width.
- **Admission.** Conditions 2 and 3 of the packing spec's candidate
  admission become `s | d_A` and `rho = d_A / s >= 1`. Condition 7
  (`d_D` divides the partial width) is removed. The other conditions are
  unchanged. `packing_factor` (`h`) no longer exists; reports that print it
  print `rho`.
- **Level policy.** Unchanged. Folds 0 and 1 and every multi-chunk
  nonterminal fold require packing with quotient lift; single-chunk folds
  at level 2 or later may use either method; the terminal uses
  `EvaluationTrace`. The packing domain at those later folds is no longer
  empty when `d_A < 64 k`.
- **Pricing.** `NonterminalLevelLayout` in
  `crates/akita-params/src/proof_size.rs` gains a count of collapse
  elements: `2(k - 1)` for a packing fold with `k > 1`, and zero otherwise.
  They are priced at `challenge_field_bytes`, like the Stage 2 witness
  evaluation. The planner, the runtime schedule validation, and the parser
  bound read that layout. Nonce bytes are priced by the existing
  grinding-plan path from the new plan entries, not by this count.
- **Objective and policy.** The selection objective and `PlannerPolicy` are
  unchanged.

#### Serialization and versions

Four encodings are involved.

- **Descriptor bytes.** `OpeningMethod` keeps its encoding: tag 1 followed
  by `s` as a little-endian `u64`
  (`crates/akita-params/src/layout/params/precommitted.rs`). The descriptor
  changes through the grinding plan digest and
  `AKITA_INSTANCE_DESCRIPTOR_VERSION`, which goes from 6 to 7.
- **Schedule artifacts.** The `.aks` files are JSON and keep their schema.
  Their envelope's `protocol_epoch` is `AKITA_INSTANCE_DESCRIPTOR_VERSION`
  (`crates/akita-schedules/src/artifact.rs`), so the loader rejects every
  artifact on epoch 6. Every catalog family is regenerated with
  `scripts/generate-schedule-artifacts.sh` and validated with its
  `--check-catalog` mode and the CI drift job. The fp128 rows are expected
  to keep their schedules.
- **Proof bytes.** The proof stream gains the collapse messages at fixed
  positions with fixed, schedule-derived counts and no length prefix, each
  element in the canonical extension-field encoding. A short read, a
  non-canonical field element, or a failed grind check is an error.
- **Transcript absorption.** `PROTOCOL_VERSION` goes from 8 to 9. The
  cutover updates every tag that spells the version:
  `PROTOCOL_TAG` (`akita-pcs/transcript/v8/...`),
  `STANDALONE_SESSION_TAG`, `COMMITMENT_DIGEST_TAG`, `CONTEXT_DOMAIN`, and
  `FIELD_DIGEST_TAG` in `crates/akita-transcript/src/proof_stream.rs` and
  `proof_stream/digest.rs`. A proof made under version 8 then fails at the
  first challenge.

#### Affected code

| Area | Files | Change |
|---|---|---|
| Field maps | `crates/akita-types/src/field_reduction.rs` | Frobenius coordinate table, `P`, tests for `embed_subfield` on `Ext2` |
| Geometry | `crates/akita-params/src/layout/subring_packing_geometry.rs`, `layout/params/precommitted.rs`, `layout/relation_rhs_layout.rs`, `witness.rs`, `layout/setup_projection.rs` | committed width `s`, uncollapsed width, D source units, admission, one plane |
| Pricing | `crates/akita-params/src/proof_size.rs`, `crates/akita-schedules/src/runtime.rs` | collapse element count, parser bound |
| Relation | `crates/akita-types/src/proof/coefficient_packing_relation.rs`, `crates/akita-types/src/subring_coefficient_packing.rs` | conjugate points, `k`-term weights, no `beta_t` planes |
| Prover kernels | `crates/akita-cpu-backend/src/arithmetic/coefficient_packing.rs`, `sources/onehot/ops.rs`, `arithmetic/coefficient_packing_fold.rs` | read the uncollapsed width; contractions `D_d`, table `M`, `T_kappa` |
| Prover relation | `crates/akita-cpu-backend/src/opaque/witness_build/coefficient_packing.rs`, `opaque/witness_build/relation_quotient.rs`, `opaque/sumcheck/relation_range_image/coefficient_packing_terms.rs` | collapsed partials, quotient, lane weights |
| Prover orchestration | `crates/akita-prover/src/protocol/ring_relation.rs`, `protocol/prove/fold/mod.rs` | batching draw before the payload, collapse messages, scalar target |
| Verifier | `crates/akita-verifier/src/fold/root.rs`, `fold/suffix.rs`, `claims.rs`, `stages/opening_claims/mod.rs`, `stages/opening_semantics.rs`, `coefficient_packing_relation/compact.rs`, `coefficient_packing_relation/packed_direct.rs`, `stages/stage2.rs`, `stages/ring_switch.rs` | event order, collapse recursion, `k` tensor families, widths |
| Transcript | `crates/akita-types/src/fold_sites.rs`, `crates/akita-params/src/transcript_grinding.rs`, `transcript_grinding/plan.rs`, `crates/akita-transcript/src/proof_stream.rs`, `proof_stream/digest.rs`, `crates/akita-params/src/descriptor_bytes.rs` | sites, plan entries, versions and tags |
| Planner | `crates/akita-planner/src/schedule_params/candidate/opening.rs`, `schedule_params/suffix_dp/candidates.rs`, report binaries | admission, pricing, reports |

### Alternatives Considered

1. **Collapse to an intermediate field of degree `k' < k`.** The partial
   opening then lives in `E` tensored over that field with `S` and has
   `(k / k') s` coordinates, and the `z_hat` weight still needs `k` terms.
   Full collapse is admissible whenever `2k | s` and gives the smallest
   width. Building a second collapse depth is a complexity decision; this
   spec makes no measured claim about it.
2. **Tail weights inside the functional.** Placing `V_r` in `lambda`
   instead of `U` gives the same messages but makes the prover multiply in
   `S` once per branch and pair. With `V_r` in `U`, the collapsed partial
   opening comes from the uncollapsed one by coordinate maps alone.
3. **One-round collapse.** After the verifier derives one diagonal entry,
   the table `M` has `k^2 - 1` entries to send if each is sent as its own
   element and all are combined with one challenge. That is 15 elements at
   `k = 4` against 6 for the tree.
4. **One collapse per claim.** It needs no batched target and costs
   `2(k - 1)` elements per claim instead of per fold.
5. **Keep the batching draw after the payload and add a second batching
   challenge for the collapse.** The collapse would then use its own
   coefficients, and the `EvaluationBatch` coefficients would have no
   claims left to batch in the scalar row, because the collapse has
   already reduced the fold to one claim. It costs one more grinding site
   and nonce per fold and two batching rules for one fold. Rejected; the
   existing draw moves instead.
6. **Keep the `k s` relation as a second planner candidate.** The planner
   would then choose per fold. That does not by itself guarantee that no
   row gets worse, because the objective ranks setup and work before proof
   bytes. It costs two relation paths in the prover and verifier. Rejected
   under the single-source rule; the measured comparison gates the cutover.
7. **The alternatives the packing spec rejected.** That spec rules out an
   `S`-linear projection `p_i = e_(i,0) + eta e_(i,1) + ...` of the old
   partial opening because it does not preserve the `E`-valued opening, and
   a ring-valued interpolation whose opening operators are only
   `K`-linear. The collapse differs on both points. It replaces the claim
   itself, through prover messages and challenges, before any partial
   opening is bound. And as a function of the committed witness, the
   partial opening `F -> e` is `S`-linear with public coefficients.
8. **Require `d_D | s`.** This is the direct analogue of the packing spec's
   rule and needs no padding. It makes the D ring dimension of 36 of the 38
   checked-in fp32 and fp64 rows inadmissible, and the packing spec forbids
   strengthening its rule to `d_D | s`. Rejected in favor of the source
   units above.
9. **L2 route at `s = d_A`.** See Non-Goals.

## Documentation

- The cutover PR updates
  [`book/src/how/proving/root-fold-ring-switch.md`](../book/src/how/proving/root-fold-ring-switch.md),
  [`book/src/how/transcript.md`](../book/src/how/transcript.md), and
  [`book/src/how/verification.md`](../book/src/how/verification.md), and the
  packing spec's sections on the partial opening, scalar opening,
  consistency quotient, B and D rows, Stage 2 terms, transcript order,
  candidate admission, and non-goals.
- When this spec is approved, add it to the live set in
  `specs/PRUNING.md`, `book/src/foundations/spec-index.md`, and
  `scripts/check-spec-references.sh`.
- After the cutover lands and the Book chapter carries the protocol, fold
  this record into the packing spec or archive it per `specs/PRUNING.md`.

## Execution

All PRs target `main`.

1. **Field maps and reference model.** Frobenius table, `P`, the Rust
   reference model, and their tests. No protocol change.
2. **Cutover.** Geometry and D source units, relation, prover, verifier,
   event order, grinding plan, pricing, the unchanged `k s | d_A` planner
   domain, version bumps, regenerated catalogs and golden digests,
   comparison evidence, and the documentation updates.
3. **Wider admission.** Relax the planner domain to `s | d_A`, regenerate
   the catalogs, and add a second comparison.

Step 2 is one PR because the prover, verifier, and catalogs must change
together for the test pass to stay green. Steps 2 and 3 each check in their
own comparison, so the effect of the geometry change and of the wider
domain can be read separately.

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
