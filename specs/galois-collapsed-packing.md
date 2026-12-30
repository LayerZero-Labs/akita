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
and the verifier samples one challenge. Afterwards the partial opening
of every (claim, block) pair is one element of `S`, with `s` base-field
coordinates, and the packing quotient is one polynomial over the base field
with `s` coordinates.

After the collapse, the partial openings and the quotient of a packing fold
over an extension field have the widths that a `k = 1` packing fold has
today. The D columns that store the partial openings can still differ from a
`k = 1` fold's, because of padding; see
[Layout of the partial openings](#layout-of-the-partial-openings). The other
differences are in public weights that the verifier computes: the `z_hat`
consistency weight and the scalar opening weight are each a sum of `k`
structured terms, one per power of the Frobenius map. For `k = 1` the
collapse is empty and the protocol is the one in the packing spec.

The change has four effects:

- Partial-opening and quotient coordinates at every packing fold with `k > 1`
  drop by the factor `k`.
- Every D ring dimension that is admissible today stays admissible. When
  `d_D > s`, one D ring element holds the partial openings of `d_D / s`
  consecutive blocks of one claim.
- In the last implementation step, the admission rule `k s | d_A` becomes
  `s | d_A`, which admits packing at A-ring dimensions below `64 k` (for
  example `d_A = 128` on the 32-bit profile).
- Each packing fold with `k > 1` adds `2(k - 1)` elements of `E` to the
  proof: 96 bytes on the 32-bit profile (`k = 4`) and 32 bytes on the 64-bit
  profile (`k = 2`), plus one grinding nonce of at most two bytes.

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
   collapse message, collapsed partial openings, and quotient satisfy the
   verifier's collapse interpolation, the scalar opening row, the consistency
   identity over `K[Y]`, and the ring-switch identity at every `alpha`. The
   identities are stated in [Architecture](#architecture).
2. **Soundness.** A prover that makes the verifier accept a false opening
   claim breaks one of: binding of the original or partial commitments, the
   existing claim batching, the collapse challenge (conditional bad fraction
   at most `(2k - 2) / |E|`, one challenge per fold), the fold-challenge
   extraction of the packing spec, the ring switch (error at most
   `(2s - 1)/|E|`, unchanged), or the existing range, sum-check, and MSIS
   terms. The collapse challenge is one entry of the grinding plan with
   loss factor `2k - 2`.
3. **Transcript order.** The claim batching coefficients are drawn after
   every commitment, opening point, and claimed value of the fold is bound.
   The collapse challenge is drawn after the batching coefficients and
   after the collapse message. Every coordinate of every collapsed partial
   opening is bound after the collapse challenge and before any fold
   challenge.
4. **`k = 1` is unchanged.** With `k = 1` there is no collapse message, no
   collapse challenge, and no new grinding entry. The order of messages and
   challenges and every relation equal the packing spec's. Through the
   cutover (step 2 of [Execution](#execution)) the candidate domain is also
   today's, so every `k = 1` schedule keeps its geometry and its D layout.
   Step 3 widens the domain for every `k`.
5. **One method.** `SubringCoefficientPacking` has one meaning per protocol
   version. The implementation MUST NOT keep the `k s`-coordinate relation
   as a second selectable method, flag, or fallback.
6. **No new schedule metadata.** The collapse is determined by `k` and the
   fold's opening methods. The serialized opening method keeps its fields.
   The implementation MUST NOT add a per-candidate certificate, registry
   entry, or `PlannerPolicy` field for it.
7. **Verifier no-panic contract.** A malformed or truncated collapse
   message is rejected with an error. Its element count comes from the
   validated schedule, never from the proof.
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
   `1,536` bytes plus `96` bytes of collapse message. That compares raw
   opening bytes only. Whether a packing terminal is smaller overall depends
   on how the final witness is bound and priced, and a follow-up spec has to
   work that out end to end.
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
6. **Zero-knowledge masking of the collapse message.** For fixed public
   challenges, every element of the collapse message is a `K`-linear
   function of the committed coefficients, so it is a private message in
   the sense of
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
      `D_d`, the collapse message, the coefficients `kappa_r`, the collapsed
      partial openings, the scalar opening row, the quotient, and the signed
      `k`-term consistency row. It covers both `BasisMode` values, stride
      `d_A / s = 1` and larger, several groups with different `s` in one
      fold, several claims per group, a partial final block, and a
      zero-padded recursive input point.
- [ ] The quotient computed from the uncollapsed fold product equals the
      quotient computed directly from the folded witness.
- [ ] A prover test reconstructs every original claimed value from the
      uncollapsed buffers before the collapse runs, at the root and at a
      recursive fold.
- [ ] Layout tests cover `d_D < s`, `d_D = s`, and `d_D > s`, with: a block
      count that is not a multiple of `d_D / s` (six blocks with
      `d_D / s = 4`); several claims; two chunks with unequal block counts;
      an empty chunk; and an inherited recursive chunk partition. They
      assert the witness index of every partial-opening digit, the setup-side
      D column of the same digit, the D segment width, zero scalar and
      consistency weight on every padding slot, and that the Stage 2 and
      Stage 3 layouts give the same flat weights on the D scan.

Soundness and transcript:

- [ ] The verifier rejects, with an error and without panicking, a proof
      with: one altered diagonal value; one altered extra evaluation; one
      altered partial-opening coordinate; one altered quotient coordinate;
      the collapse message moved after the partial-opening payload; a
      truncated collapse message; a non-canonical field element in the
      collapse message.
- [ ] `logging-transcript` tests assert the event order listed under
      [Transcript order](#transcript-order) for four packing folds with
      `k > 1` (a fold with a single claim, a root with several claims, a
      recursive fold whose successor consumes a setup prefix, and a fold
      whose successor is the terminal) and for one packing fold with
      `k = 1`.
- [ ] For a fold with `k > 1` the grinding plan contains the
      `EvaluationBatch` entry (when the fold has more than one claim), then
      one `CollapseChallenge` entry with loss factor `2k - 2`, then
      `FoldResponse`. The prover and verifier plan cursors are fully
      consumed.
- [ ] The canonical bytes of `GrindingSite::CollapseChallenge` and the
      digest of a plan that contains it have golden vectors for both
      transcript hash configurations, in
      `plan_encoding_covers_every_discriminator`
      (`crates/akita-params/src/transcript_grinding/tests.rs`).
- [ ] A unit test with a channel whose `is_masked()` returns true asserts
      that a packing fold with `k > 1` is rejected with an error.
- [ ] With `k = 1`, a packing fold emits no collapse event. After step 2,
      every regenerated fp128 catalog row equals its row on the base commit
      in setup fields, first-direct capacity, proof bytes, fold levels, and
      the per-level methods, dimensions, and widths of
      `artifacts/schedule-catalog.tsv`. Step 3 lists every fp128 row that
      changes.
- [ ] A proof and a schedule artifact produced on the base commit are
      rejected by the head verifier and artifact loader. Both fixtures are
      checked in as tests.
- [ ] A maintainer other than the author reviews the
      [Soundness argument](#soundness-argument) and records the result on
      the cutover PR. See [Risks](#risks).

Planner and sizing:

- [ ] After step 2 the admission predicate is today's, unchanged:
      `k s | d_A` and `d_D | k s`. No row of the step 2 catalog has a
      geometry outside that domain.
- [ ] After step 3, among candidates that meet every other admission
      condition of the packing spec, the planner keeps exactly those with
      `s | d_A`, for every `k`. Tests cover `d_A = 128` with
      `s in {64, 128}` at `k = 4`, and `k = 1` with `d_D > s`.
- [ ] The fixed bytes of the collapse message in an actual proof equal
      `2(k - 1)` encoded elements of `E` per packing fold with `k > 1`, and
      equal the planner's price for them.
- [ ] The nonce maximum priced for the collapse challenge equals the width
      in the grinding plan, and is counted once. The realized proof length
      is reported separately and is at most the planner's price. The parser
      bound of `crates/akita-schedules/src/runtime.rs` is still derived
      independently and covers the collapse message.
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

[`d_width_census.py`](evidence/galois-collapsed-packing/d_width_census.py)
reads the checked-in schedule artifacts and recomputes the D input width of
every packing fold under today's layout and under the layout of this spec,
with the witness chunk partition of `witness_block_ranges`, including
inherited chunk ends. It prints which of the two layouts the artifact's
width equals, and the catalog logical key of every row. Its `--self-test`
mode checks the partition and both width formulas on fixed cases. Its
output on the base commit is checked in next to it.

Existing packing tests stay green after their expected widths change from
`k s` to `s`. Golden transcript digests and schedule artifacts are
regenerated in the cutover PR.

### Performance

**Logical width (exact).** Per packing group with `k > 1`, the partial
opening of a (claim, block) pair has `s` coordinates per digit instead of
`k s`, and the quotient has `s` coordinates instead of `k s`. Check: the
`partial=` and `quotient=` fields of `artifacts/schedule-catalog.tsv` equal
`s`.

**D columns (exact, from the checked-in schedules).** The D commitment
input is counted in ring columns. Today a group takes
`claims * blocks * L * (k s / d_D)` columns. With the collapse it takes
`claims * (sum over chunks of ceil(chunk_blocks / slots)) * ring_elements * L`
columns, in the notation of
[Layout of the partial openings](#layout-of-the-partial-openings). The
ratio is `k` when `slots` divides every chunk's block count and smaller
otherwise, because of padding.

`d_width_census.py` evaluates both formulas on every checked-in schedule at
unchanged geometry. Today's formula reproduces the artifact's D input width
on all 278 packing folds. Of the 92 packing folds with `k > 1`, 21 need
padding.

| Profile | Packing folds | With padding | D columns today, summed | Collapsed, summed | Ratio per fold |
|---|---|---|---|---|---|
| fp32 (`k = 4`) | 38 | 10 | 113,162 | 28,332 | 3.6 to 4 |
| fp64 (`k = 2`) | 54 | 11 | 284,092 | 142,152 | 1.89 to 2 |

Two folds of the first `fp32_dense` row show both cases. Its root fold has
two groups, each with one claim, 32 live blocks, 11 opening digits,
`s = 64`, and `d_D = 256`. Today the D commitment takes
`2 * 32 * 11 = 704` ring columns, `180,224` coordinates, which is 5.3
percent of that fold's output witness length `3,407,872`. With the collapse
four blocks share a D ring element: `2 * 8 * 11 = 176` ring columns,
`45,056` coordinates. Its next fold has one claim, 26 blocks, and 8 digits:
`208` columns today and `ceil(26 / 4) * 8 = 56` with the collapse, a ratio
of 3.71, with two padding slots.

**Added bytes (exact).** Each packing fold with `k > 1` adds
`2(k - 1)` encoded elements of `E`, 16 bytes each on both extension
profiles, and one grinding nonce of at most two bytes.

**Prover work (counted, then measured).** Per group with `B` pairs. The
counts are algebraic; the benchmark below decides.

| Step | Count | Note |
|---|---|---|
| Block contractions `D_d`, `d < k` | `k B s` multiplications in `E` | from the uncollapsed partials |
| Tail vectors `omega_r` | `k s` entries | each a sum of `2k - 1` shifted tail weights times the fixed constants `1/k` and `theta_b / (2k)`; multiplication by a fixed basis element is a `K`-linear map with at most two nonzero entries per column, so the step needs no general multiplication in `E` beyond the `k` conjugate tail tables |
| Branch table `M` | at most `k^2 s` multiplications in `E` | the extra evaluations use every entry; the verifier derives one diagonal entry |
| Extra evaluations | `O(k^3)` field operations | combinations of `M` with prime-field constants |
| `T_kappa` on every uncollapsed coordinate | `k B s` multiplications in `E` | `k^2 B s` base-field multiplications in matrix form |
| Quotient, first term | `B` sparse challenge products of width `s` | on the collapsed partials; width `k s` today |
| Quotient, second term | `T_kappa` on the `s` coefficients of the reduced fold product, then at most `k - 1` two-term products of width `s` | `theta_0` is the constant 1 and adds nothing to the high half |

Buffers. The fold-product kernel today accumulates the reduced product and
its high half together
(`crates/akita-cpu-backend/src/arithmetic/coefficient_packing_fold.rs`).
With the collapse it still produces the reduced uncollapsed product `p_Z`
(`k s` coordinates), and the high half is accumulated from the collapsed
partial openings (`s` coordinates each). Per group the prover holds the
uncollapsed partials (`k B s` field elements, as today, until the fold
challenges are applied), `p_Z` (`k s`), the collapsed partials (`B s`), and
two high halves (`s` each).

Two things grow, counted as algebraic multiplicities:

- Stage 2 carries `k` structured `z_hat` consistency terms instead of one
  when `rho > 1`. They share the factor `alpha^j` and differ in the position
  and `r_pack` weights. When `rho = 1` the `k` terms merge into one term
  with a combined position weight.
- The verifier's `z_hat` weight is a sum of `k` terms of the existing tensor
  form, and its scalar opening weight a sum of `k * max(1, d_D / s)` such
  terms. The number of evaluator calls can be larger, because the compact
  evaluator already splits digit and block ranges into segments.

Check: the `dense_fp32`, `dense_fp64`, `onehot_fp32`, and `onehot_fp64`
profile modes ([`book/src/usage/profiling.md`](../book/src/usage/profiling.md))
on the base and head commits, reported with the `run-benchmarks` label. The
report gives total prover time, the prover spans
`stage2_opening_preparation`
(`crates/akita-prover/src/protocol/prove/fold/mod.rs`) and `stage2_sumcheck`
(`protocol/prove/fold/sumcheck.rs`), peak memory, verifier time, the
verifier's relation phase, and the serialized proof length.
`scripts/profile_bench_report.py` prints the verifier's relation phases and
runs with `AKITA_PROFILE_TRACE=0` by default, so it does not print the two
prover spans today. The cutover PR either extends the report to print them
or records them from a traced run of the same modes, and says which. It
MUST list any of these quantities that grows by more than 3 percent, and
the maintainers decide.

**Proof bytes (measured).** Steps 2 and 3 of [Execution](#execution) each
check in their own files under `specs/evidence/galois-collapsed-packing/`,
with the prefix `step2-` or `step3-`:

- `base.tsv`, `head.tsv`, `comparison.tsv`: the catalog snapshot of
  `gen_schedule_artifacts` on the base and head commits and their
  comparison (options `--catalog-snapshot`, `--catalog-baseline`,
  `--catalog-report`). They carry `proof_bytes`, the setup fields, and per
  level the opening method, `d_A`, `s`, the partial and quotient widths,
  and the extension opening reduction bytes. `proof_bytes` there is the
  planner's estimate (`expanded_schedule_proof_estimate_bytes`).
- `levels-base.tsv`, `levels-head.tsv`: the output of `d_width_census.py`
  on the same two commits. The catalog snapshot does not carry the D ring
  dimension, D rank, or D input width, and the base generator cannot be
  changed after the fact. The script reads the `.aks` artifacts of the
  checked-out commit (`open_matrix.sis_table_key.ring_dimension`,
  `open_matrix.output_rank`, `open_matrix.input_width`), so it gives those
  fields for both commits. An artifact stores its rows in row-digest
  order, not catalog order, so the script takes each row's logical key
  from the catalog rows of the same family sorted by `row_digest`, and
  checks the row count, the uniqueness of the keys, and the fold-level
  count of every row. On the head commit the artifact's D input width
  must equal `D_width_collapsed` for every packing fold, which the
  `matches` column reports as `collapsed` or `historical+collapsed`. A
  fold that reports `historical` or `neither` fails the step. The historical width is printed as `-` where `d_D` does not
  divide `k s`, which step 3 allows.

The comparison is keyed by `(family, logical_key)` over the union of both
sides. It lists rows that are removed, added, or unsupported alongside rows
whose proof bytes grow, and the maintainers decide whether the step
proceeds. The serialized proof lengths of the profile modes above are
reported next to the planner's estimates and not mixed with them.

The checked-in catalog bounds what is at stake. It has 20 fp32 and 18 fp64
rows (`artifacts/schedule-catalog.tsv`), none with a multi-chunk fold.

| Quantity per proof | fp32 | fp64 |
|---|---|---|
| Proof bytes | 41,849 to 311,682 | 66,513 to 78,136 |
| Packing folds | 1 to 2 | 2 to 4 |
| Collapse bytes added by this spec, without nonces | 96 to 192 | 64 to 128 |
| Extension opening reduction, nonterminal levels | 0 to 2,624 (mean 1,694) | 1,216 to 2,528 (mean 1,926) |
| Extension opening reduction, terminal | 560 to 688 | 560 |

A single level's extension opening reduction costs 560 to 752 bytes on fp32
and 560 to 720 on fp64. What this spec alone changes in proof bytes is the
added collapse bytes, the effect of a shorter witness on later levels, and
whatever the planner gains from the wider `s | d_A` domain. Every
nonterminal level that pays the extension opening reduction today uses
reduced evaluation, which packing does not support, so removing those bytes
needs the reduced-evaluation follow-up. The terminal bytes need the terminal
follow-up (Non-Goal 1).

### Risks

- **The soundness argument has had no independent adversarial review.** Two
  automated reviews of this spec checked the honest-execution algebra, the
  code references, and the evaluation plan, and declined to assess
  soundness. A maintainer with responsibility for protocol security MUST
  review the argument before the status moves to `approved`. The list
  below names what that review has to settle.
- **The claim batching draw moves ahead of the partial-opening payload.**
  The current code draws it after the payload on purpose. The
  [Soundness argument](#soundness-argument) argues the batching step on
  the committed blocks instead. The security review MUST check that step
  specifically.
- **Zero knowledge with `k > 1`.** A masked channel rejects a packing fold
  with `k > 1` until masks for the collapse message are specified. The
  sync to `dev` must check whether that extension supports extension
  fields at packing folds today, and specify the masks first if it does.
- **Arithmetic errors in the conjugate weights.** The `k`-term weights use
  Frobenius conjugates of the opening point and coefficients `C_d` that
  depend on `alpha` and the collapse challenge. The reference model and
  the differential tests are the defense.
- **Planner regressions.** The collapse adds bytes at every packing fold
  with `k > 1`. The comparison evidence is the check, and neither step
  proceeds on a regression without a maintainer decision.

Statements for the security review. The reviewer records a conclusion on
each:

1. *Source binding before batching.* The original and recursive commitments
   fix the source that the moved `EvaluationBatch` argument needs, under
   the weak-opening contract of the packing spec.
2. *Claim identity.* Every claimed value that enters the batch is bound at
   its point before the draw, including setup-prefix claims and the
   predecessor's Stage 2 evaluation.
3. *Batching accounting.* `independent_batch_loss_factor` and its
   coordinate-wise extraction tree still apply after the draw moves, with
   the same claim count.
4. *Collapse.* The derived diagonal value, the interpolation, and the
   single challenge give the stated conditional degree bound `2k - 2`.
5. *Extraction at the collapse site.* The `(2k - 1)`-child argument applies
   to complete accepting subtrees that share the extracted source.
6. *Fold extraction.* The fold forks of the packing spec bind the
   collapsed partial openings through the same A, B, D, F, and H
   obligations, and its bounded-response and short-collision reasoning
   still applies.
7. *Padding.* Unused D slots can have zero scalar and consistency weight
   while staying ordinary D and range-check inputs.
8. *Ring switch.* The residual is fixed before `alpha`, its degree bound
   `2s - 1` holds for the width-`s` quotient, and the existing row
   aggregation and multi-group accounting apply.
9. *Complete-tree accounting.* The new site's local loss and its debit in
   the complete tree, in the sense of
   [`specs/transcript-grinding.md`](transcript-grinding.md#fold-work-decision-and-total-security-accounting),
   are consistent, together with the branching factors, the oracle-query
   count, and the extraction cost.
10. *Zero knowledge.* The `K`-linearity of the collapse message and its
    private-channel classification are right, and rejecting masked
    extension packing folds is sufficient until masks are specified.

### Verification status

- Checked numerically with the Python model: the identities listed in its
  README, including the one-round collapse.
- Checked with `d_width_census.py` on `main` at `72d0519a4`: today's D
  width formula against all 278 packing folds of the checked-in schedules,
  and the D column counts in [Performance](#performance). The third
  automated review found that an earlier version of the script ignored
  inherited chunk ends and failed where `d_D` does not divide `k s`; the
  script now handles both and has regression cases for them.
- The fourth automated review (`gpt-6.3-astra`, high effort, on
  `2947023aa`) approved the spec against
  [`SPEC_REVIEW.md`](SPEC_REVIEW.md) with ambiguity 2.8 percent and no
  blocker or major finding. Its scope excluded a search for attacks. The
  maintainer security review under [Risks](#risks) is still required.
- Checked by reading code on `main` at `72d0519a4`: the extension-field
  basis and `embed_subfield`, the geometry and width functions, the witness
  index function for partial-opening digits, the D-width rule, the planner
  admission function, the verifier and prover term structures and signs,
  catalog serialization, the positional transcript rule, the versioned
  transcript tags, the version constants, and the rule that turns a loss
  factor into grinding bits and a nonce width.
- Checked by two separate read-only surveys of the code: the order of
  events in a packing fold on the prover and the verifier, the claim
  batching draw and its consumers, where the claimed values come from, the
  grinding plan entries and their canonical bytes, the field-element
  message functions and their pricing, the single scalar opening row, the
  terminal, the level policy, and how a group's partial-opening range is
  split across witness chunks and addressed from the setup side.
  [Transcript order](#transcript-order) and
  [Layout of the partial openings](#layout-of-the-partial-openings) cite
  the files.
- Checked by the second automated review, independently: the embedding
  basis, the Frobenius action, and the trace Gram matrix at both production
  primes for all six subring dimensions; the D index formula against
  `projected_coefficient_index`; and the catalog numbers above. That review
  read the binary-tree form of the collapse, which the one-round form
  replaced afterwards (see
  [Alternatives Considered](#alternatives-considered)).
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
| `kappa_r` | none | collapse coefficients, `L_r(tau)` |
| `M` | none | `k x k` branch table |
| `G_open`, `G_z`, `G_quot` | `G_open`, `G` | gadget digit weights of the partial openings, of `z_hat` (witness weight times fold weight), and of the quotient |

Indices: `r`, `r'`, and `d` are Frobenius exponents taken modulo `k`; `b` is
a basis index; `l` is a digit index; `n` is an interpolation node index.
Within one packing group, `i` ranges over the (claim, block) pairs with
`i = claim * num_live_blocks + block`. This index labels the pairs for the
algebra; [Layout of the partial openings](#layout-of-the-partial-openings)
says where a pair's digits are stored. `x` ranges over positions, `a < rho` and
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

- `q` is an odd prime with `q = 5 mod 8` and `q > 2k - 2`;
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

The fold uses the direct sum of the group forms. Each group keeps its own
`S`, opening point, dimensions, and pair indices, and every value below
named `A_r`, `H(T)`, an entry of `M`, or `v*` is the sum over the groups of
that group's value. The sum is still `E`-bilinear in the branch
coefficients, so one collapse serves the whole fold.

#### The collapse

The collapse runs only when `k > 1`. It uses the interpolation nodes
`t_n = n` for `0 <= n <= 2k - 2`, as elements of the prime field, and the
Lagrange basis `L_0, ..., L_(k-1)` of degree `k - 1` over the first `k`
nodes. For `T` in `E` define

```text
lambda(T) = sum_r L_r(T) lambda^(r),        U(T)_i = sum_r iota(L_r(T)) U^(r)_i,
H(T)      = <lambda(T), U(T)> = sum_(r,r') L_r(T) L_r'(T) M[r][r'],
M[r][r']  = <lambda^(r), U^(r')>.
```

`H` is a polynomial in `T` of degree at most `2k - 2` with coefficients in
`E`, and `H(t_r) = A_r` for `r < k`.

1. The prover sends one message of `2(k - 1)` elements of `E`: the diagonal
   values `A_0, ..., A_(k-2)`, then the evaluations
   `H(t_k), ..., H(t_(2k-2))`. Each element uses the canonical
   extension-field encoding of other proof messages.
2. The verifier sets `a_r = A_r` for `r < k - 1`, derives

   ```text
   a_(k-1) = sigma^(-(k-1))( v - sum_(r<k-1) sigma^r(a_r) ),
   ```

   and sets `a_n` to the received evaluation for `k <= n <= 2k - 2`.
3. The verifier draws one challenge `tau` in `E` and computes

   ```text
   v*      = sum_(n <= 2k-2) a_n * prod_(n' != n, n' <= 2k-2) (tau - t_n') / (t_n - t_n'),
   kappa_r = L_r(tau) = prod_(r' != r, r' < k) (tau - t_r') / (t_r - t_r').
   ```

   Every denominator is a nonzero constant of the prime field, because
   `q > 2k - 2`. The verifier inverts nothing that depends on `tau`, and a
   `tau` equal to a node needs no special case.
4. The remaining claim is `<lambda*, U*> = v*` with

   ```text
   lambda* = sum_r kappa_r lambda^(r),      U*_i = sum_r iota(kappa_r) U^(r)_i.
   ```

For `k = 2` the nodes are `0, 1, 2`, the basis is `L_0 = 1 - T`, `L_1 = T`,
and the message is `(A_0, H(2))` with
`H(2) = M[0][0] - 2 (M[0][1] + M[1][0]) + 4 M[1][1]`.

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
coordinates and is a prover-local buffer; it is never committed or sent.
Which width a piece of code uses follows from which representation it
handles:

- Every producer, validator, index calculation, and consumer of `p` uses
  `k s`. In `crates/akita-cpu-backend/src` these are the dense, one-hot, and
  fold-product kernels; the typed partial buffer and its length check
  (`opaque/operation_plans.rs`); the reconstruction of the original scalar
  openings from that buffer at the root (`opaque/owned.rs`,
  `arithmetic/coefficient_packing_fold.rs`) and at recursive folds
  (`opaque/recursive/witness/recursive_kernels.rs`); the fold input
  concatenation (`opaque/witness_build/coefficient_packing.rs`); and the
  collapse. The prover still reconstructs and checks the original claimed
  values from `p` before the batching draw.
- Every commitment and relation consumer of `e` uses `s`, with D padding
  computed by the layout below.

The geometry type exposes both: `partial_base_field_width() = s`, and an
uncollapsed width `k s`.

Every element of the collapse message is a combination of the `k x k`
branch table

```text
M[r][r'] = <lambda^(r), U^(r')> = sum_j omega_r'(j) sigma^(-r)( D_(r - r')[j] ),
D_d[j]   = sum_i sigma^d(u_i) p_(i,j),
```

with `omega` defined below. The diagonal values are `M[r][r]` and use only
`D_0`. The extra evaluations combine all `k^2` entries with the prime-field
coefficients `L_r(t_n) L_r'(t_n)`.

#### Layout of the partial openings

The D commitment binds the gadget digits of the coordinates of each `e_i`.
A *D source unit* is a run of `max(s, d_D)` coordinates that the D matrix
reads as whole ring elements. It is a different thing from a
`WitnessUnitLayout`, which is the `[Z | E | T]` range of one (chunk, group)
pair. For a packing group with `L` opening digits let

```text
source        = max(s, d_D)       coordinates per D source unit and digit
slots         = source / s        blocks per D source unit
ring_elements = source / d_D      D ring elements per D source unit and digit
```

Both `s` and `d_D` are powers of two, so one divides the other, `slots` and
`ring_elements` are integers, and at least one of them is 1.

A group's blocks are split across witness chunks by `witness_block_ranges`
(`crates/akita-params/src/witness/chunk_partition.rs`), and each chunk's
`WitnessUnitLayout` has its own partial-opening range, ordered by claim and
then by the chunk's local block. D source units are formed inside one
chunk and one claim, never across either boundary. For a chunk with
`chunk_blocks` live blocks of the group:

```text
chunk_units = ceil(chunk_blocks / slots).
```

Coordinate `j` of digit `l` of claim `claim` and local block `b` is stored,
inside the chunk's partial-opening range, at

```text
unit        = claim * chunk_units + floor(b / slots)
offset      = (b mod slots) * s + j
subcolumn   = floor(offset / d_D)
coefficient = offset mod d_D
index       = ((unit * ring_elements + subcolumn) * L + l) * d_D + coefficient.
```

This is `projected_coefficient_index` of
`crates/akita-params/src/witness.rs` with source dimension `source` and
`unit` as the semantic entry. The chunk's partial-opening range has
`num_claims * chunk_units * ring_elements * L` ring elements of `d_D`
coordinates.

On the setup side the group's D columns are ordered by claim, then by
chunk in the order of the block ranges, then by unit, subcolumn, and digit.
With `group_units` the sum of `chunk_units` over the chunks and
`units_before(chunk)` the sum over the earlier chunks:

```text
d_column = ((claim * group_units + units_before(chunk) + floor(b / slots)) * ring_elements
            + subcolumn) * L + l.
```

The group's D segment has `num_claims * group_units * ring_elements * L`
ring columns. Every (chunk, claim) pair is one contiguous run of columns on
the setup side and one contiguous run in the witness, which is the property
the existing tensor emission relies on
(`crates/akita-types/src/setup_contribution/plan/setup_index_weight.rs`,
`crates/akita-types/src/proof/witness_emission.rs`).

When `d_D <= s`, `slots = 1`, a unit is a block, and both formulas are
today's with partial width `s`. When `d_D > s`, one D ring element holds
the same digit of `slots` consecutive blocks of one claim in one chunk.

If `slots` does not divide `chunk_blocks`, the last unit of every claim in
that chunk has `slots - (chunk_blocks mod slots)` unused slots of `s`
coordinates per digit. An honest prover writes zeros there. Their weight in
the scalar opening term and the consistency term is zero. The D rows and
the range check treat them as ordinary digits. No other relation reads
them. A chunk with no live block of the group has no unit.

This replaces the packing spec's rule that `d_D` divides the partial width.
The layout needs no divisibility between `d_D` and `s`. Which pairs
`(s, d_D)` the planner admits is stated under
[Planner, geometry, and pricing](#planner-geometry-and-pricing).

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

The A rows, the B and D rows, the two evaluations `c_i(alpha)` and
`c_i(alpha^rho)`, and the native Stage 2 term keep their equations, and
each of `[Z | E | T]` keeps its internal coordinate order except for the
order of E defined by the layout above. No flat address is promised to
stay the same. The E range of a (chunk, group) can shrink. When it does,
the T range after it, the ranges of later groups and chunks, and the D
columns move. The D subcolumn count can change even when `slots = 1`. Every flat
witness offset and every setup projection is recomputed from the resolved
layout; no caller keeps an offset from the old geometry.

Counted as algebraic terms, the verifier's work per packing group grows
from one to `k` tensor terms for the `z_hat` weight and to `k * slots` for
the scalar opening weight, plus `O(k^2)` field operations for the `C_d` and
the interpolation and `O(k s)` for the tail vectors. When `slots > 1` the
partial-opening part of the consistency term has `slots` tensor terms,
because a block's index is split between the D source unit and the slot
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
claim batching coefficients     EvaluationBatch (absent for a single claim)
fold response and challenges    FoldResponse, FoldChallengeWork, FoldChallengeGroup
next witness                    NextWitnessPayload, or NextWitnessInnerState and
                                NextWitnessInnerStateDigest when the successor
                                is the terminal
alpha, tau_0, tau_1             RingSwitchAlpha, Tau0Point, Tau1Point
Stage 1, Stage 2
Stage 3                         only when a recursive successor consumes a
                                setup prefix
```

For a packing fold with `k > 1` the order becomes:

```text
commitments and points          unchanged
claimed values                  Openings
claim batching coefficients     EvaluationBatch            (moved)
collapse message                CollapseMessage            (new)
collapse challenge tau          CollapseChallenge          (new)
partial-opening payload         OpeningPayload
fold response and challenges    unchanged from here on
```

`CollapseMessage{level}` is a new `FoldSite` variant
(`crates/akita-types/src/fold_sites.rs`). `CollapseChallenge{level}` is a
new `GrindingSite` variant
(`crates/akita-params/src/transcript_grinding.rs`). A packing fold with
`k = 1` keeps today's order and has neither.

Requirements:

- The `EvaluationBatch` draw keeps its function, count, and loss factor.
  Every consumer of the batching coefficients reads the vector drawn there.
  The coefficients are not drawn a second time.
- Every value the coefficients multiply is bound before the draw. Today's
  order already does this: the commitments, the points, and the claimed
  values at `Openings` precede the payload. At a later fold the witness
  claim is the predecessor's Stage 2 witness evaluation, absorbed again at
  that fold's `Openings`.
- The verifier reads exactly `2(k - 1)` elements at `CollapseMessage`. The
  count comes from the schedule.
- Every coordinate of every collapsed partial opening is bound at
  `OpeningPayload`, after `tau` and before the fold response.

The prover code states that it delays the batching draw until the payload
has bound every opening digit. That order cannot be kept when `k > 1`: the
payload depends on `lambda*`, which depends on the collapse challenge, and
the collapse needs the batched target. The
[Soundness argument](#soundness-argument) says what replaces that
property: the batching step is argued on the committed blocks, which the
commitments bind before the draw, and not on the payload.

Grinding plan ([`specs/transcript-grinding.md`](transcript-grinding.md)),
in `append_nonterminal` of
`crates/akita-params/src/transcript_grinding/plan.rs`: the entry order of
a packing fold with `k > 1` is `EvaluationBatch` (when the fold has more
than one claim), then one `CollapseChallenge` entry, then `FoldResponse`
and the existing entries. The new entry has kind `ProofOfWork`,
multiplicity 1, and loss factor `polynomial_identity_loss_factor(2k - 2)`.
For the production fields, whose cardinality is just below `2^128`,
`ChallengeFieldOrder::grind_bits` gives 2 grinding bits at `k = 2` and 3 at
`k = 4`, and nonce widths of 9 and 10 bits, at most two bytes either way.

Canonical encoding of the new site, in the format of
`GrindingSite::append_canonical_bytes`: the discriminator byte `17`, the
first value not in use, followed by `level` as a little-endian `u32`. In
`GrindingSite::site_id` it takes the site family `117`, the first value not
in use there. Adding a site changes the site catalog, so
`GRINDING_QUERY_POLICY_REVISION` goes from 5 to 6. The previous site
addition, `FoldChallengeWork` in
[`specs/sparse-challenge-stream.md`](sparse-challenge-stream.md), advanced
it to 5 in the same way. `GRINDING_ENCODING_VERSION` stays 5, because the
layout of the policy bytes and the encoding of every existing entry are
unchanged. The value of the policy revision inside the policy bytes
changes. The plan digest that the descriptor binds changes with that value
and with the new entries.

#### Soundness argument

The argument is stated in the model the packing and transcript-grinding
specs use: each challenge has a bad set defined relative to the witness
that the commitments bind, and the bad fraction is priced by the grinding
plan.

*Three objects.* The *committed source* is what the original commitments
bind under the weak-opening contract of the packing spec. The *extracted
opening* `F` is the vector of blocks that the fold-challenge extraction
recovers from accepting transcripts; binding makes it the same at every
leaf of the extraction tree. The *honest decomposition* is the split of a
block into the coefficients `f_(i,x,a,j)` from which an honest prover
computes its messages. The argument below is about the extracted `F`. It
does not assume that the prover computed any message from it. Write
`<.,.>_F`, `A_r(F)`, and `H_F` for the form, the branch values, and the
polynomial `H` evaluated on `F`.

*Order of the steps.* Three facts are used, in this order. First, the
fold-challenge extraction ties each committed `e_i` to the block of `F`.
Second, the collapse challenge ties the accepted scalar row to the `k`
branch values of those blocks. Third, the claim batching ties the branch
values to each claimed value. The blocks are bound before the batching
draw; the partial openings are bound after it and after the collapse
challenge. The argument therefore never reasons about a partial opening
that is fixed before the batching draw, which is how it differs from the
packing spec's order. In the extraction-tree form used by
`independent_batch_loss_factor`
(`crates/akita-params/src/transcript_grinding.rs`), the batching site has
one child per claim plus one, the collapse site has `2k - 1` children, and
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

*Collapse.* The accepted scalar opening row states
`<lambda*, U*>_F = v*`, and `<lambda*, U*>_F = H_F(tau)` by the definition
of `kappa`. Suppose the batched target is false,
`v != sum gamma_claim v_claim(F)`; the existing batching analysis covers the
step from a false claim to a false batched target, and it applies because
every claimed value and every committed block is bound before the draw.

- Diagonal. The verifier derives `a_(k-1)` so that
  `sum_r sigma^r(a_r) = v`. The true values satisfy
  `sum_r sigma^r(A_r(F)) = sum gamma_claim v_claim(F)`. So `a_r` differs
  from `A_r(F)` for some `r < k`.
- Interpolation. Let `H^` be the polynomial of degree at most `2k - 2`
  through the points `(t_n, a_n)`; the verifier's `v*` is `H^(tau)`. `H^`
  and `H_F` both have degree at most `2k - 2`, and they differ at the node
  `t_r` above. So they agree at no more than `2k - 2` values of `tau`. The
  accepted row gives `H^(tau) = H_F(tau)`, so `tau` fell in that set.

The site is `(2k - 1)`-special-sound: `2k - 1` accepting continuations with
distinct `tau` and the same extracted `F` give `H^ = H_F`, hence
`a_r = A_r(F)` for every `r` and a true batched target.

The theorem statement of the packing spec gains one site per fold with
conditional bad fraction `(2k - 2) / |E|`, priced by its grinding entry
with local loss `2k - 2`, and is otherwise unchanged. That is a statement
about the local loss. The complete-tree accounting of
[`specs/transcript-grinding.md`](transcript-grinding.md#fold-work-decision-and-total-security-accounting)
also needs the site's debit in the full extraction tree, with its
branching factor `2k - 1`, to be at most the local loss or to be priced by
a higher target. This spec does not prove that; it is item 9 of the
security review list under [Risks](#risks).

#### Planner, geometry, and pricing

- **Width.** The committed partial and quotient width of a packing group is
  `s` for every `k`. `SubringCoefficientPackingGeometry::partial_base_field_width`
  and `OpeningMethod::physical_coefficient_width` return `s`. The relation
  row geometry has modulus dimension `s` and one coordinate plane.
- **D width.** `opening_d_segment_width`
  (`crates/akita-params/src/layout/params/precommitted.rs`) returns
  `num_claims * group_units * ring_elements * L` as defined under
  [Layout of the partial openings](#layout-of-the-partial-openings). D
  ranks, compression source widths, and H compression geometry are
  recomputed from that width.
- **Admission.** Today's predicate
  (`crates/akita-planner/src/schedule_params/candidate/opening.rs`)
  requires `k s | d_A` and `d_D | k s`, for every `k`. It changes in two
  steps (see [Execution](#execution)), with one rule for every `k` at each
  step:
  - Step 2 keeps both conditions. The candidate domain is today's. For
    `k = 1` they give `d_D | s`, so `slots = 1` and the D layout is today's.
    For `k > 1` they allow `d_D` up to `k s`, which is where `slots > 1`
    first occurs.
  - Step 3 replaces them by `s | d_A` and no condition between `d_D` and
    `s`. This admits `d_A < 64 k` for `k > 1`, and `d_D > s` for `k = 1`.
    fp128 rows may then change, and the step 3 comparison lists them.

  The other conditions of the packing spec are unchanged at both steps.
  From step 2 on, `packing_factor` (`h`) no longer exists; reports that
  print it print `rho`.
- **Level policy.** Unchanged. Folds 0 and 1 and every multi-chunk
  nonterminal fold require packing with quotient lift; single-chunk folds
  at level 2 or later may use either method; the terminal uses
  `EvaluationTrace`. After step 3 the packing domain at those later folds
  is no longer empty when `d_A < 64 k`.
- **Pricing.** `NonterminalLevelLayout` in
  `crates/akita-params/src/proof_size.rs` gains a count of collapse
  elements: `2(k - 1)` for a packing fold with `k > 1`, and zero otherwise.
  They are priced at `challenge_field_bytes`, like the Stage 2 witness
  evaluation. The planner, the runtime schedule validation, and the parser
  bound read that layout. Nonce bytes are priced by the existing
  grinding-plan path from the new plan entry, not by this count.
- **Objective and policy.** The selection objective and `PlannerPolicy` are
  unchanged.

#### Serialization and versions

Four encodings are involved.

- **Descriptor bytes.** `OpeningMethod` keeps its encoding: tag 1 followed
  by `s` as a little-endian `u64`
  (`crates/akita-params/src/layout/params/precommitted.rs`). The descriptor
  changes through the grinding plan digest (new site, discriminator 17, and
  `GRINDING_QUERY_POLICY_REVISION` 6; see
  [Transcript order](#transcript-order)) and through
  `AKITA_INSTANCE_DESCRIPTOR_VERSION`, which goes from 6 to 7.
- **Schedule artifacts.** The `.aks` files are JSON and keep their schema.
  Their envelope's `protocol_epoch` is `AKITA_INSTANCE_DESCRIPTOR_VERSION`
  (`crates/akita-schedules/src/artifact.rs`), so the loader rejects every
  artifact on epoch 6. Every catalog family is regenerated with
  `scripts/generate-schedule-artifacts.sh` and validated with its
  `--check-catalog` mode and the CI drift job. In step 2 the fp128 rows are
  expected to keep their schedules; in step 3 they may change.
- **Proof bytes.** The proof stream gains the collapse message at a fixed
  position with a fixed, schedule-derived count and no length prefix, each
  element in the canonical extension-field encoding. A short read, a
  non-canonical field element, or a failed grind check is an error.
- **Transcript absorption.** `PROTOCOL_VERSION` goes from 8 to 9. The
  cutover updates every tag that spells the version:
  `PROTOCOL_TAG` (`akita-pcs/transcript/v8/...`),
  `STANDALONE_SESSION_TAG`, `COMMITMENT_DIGEST_TAG`, `CONTEXT_DOMAIN`, and
  `FIELD_DIGEST_TAG` in `crates/akita-transcript/src/proof_stream.rs` and
  `proof_stream/digest.rs`. The version 9 verifier rejects a proof made
  under version 8. This spec does not promise where: the changed tags are
  inputs to the challenges the verifier derives, and a grind check, a
  relation check, or the end-of-stream check then fails. The test asserts
  the rejection and, separately, that the absorbed tags differ.

#### Affected code

| Area | Files | Change |
|---|---|---|
| Field maps | `crates/akita-types/src/field_reduction.rs` | Frobenius coordinate table, `P`, tests for `embed_subfield` on `Ext2` |
| Geometry | `crates/akita-params/src/layout/subring_packing_geometry.rs`, `layout/params/precommitted.rs`, `layout/relation_rhs_layout.rs`, `witness.rs`, `layout/setup_projection.rs` | committed width `s`, uncollapsed width, D source units, admission, one plane |
| Pricing | `crates/akita-params/src/proof_size.rs`, `crates/akita-schedules/src/runtime.rs` | collapse element count, parser bound |
| Relation | `crates/akita-types/src/proof/coefficient_packing_relation.rs`, `crates/akita-types/src/subring_coefficient_packing.rs` | conjugate points, `k`-term weights, no `beta_t` planes |
| Prover kernels | `crates/akita-cpu-backend/src/arithmetic/coefficient_packing.rs`, `sources/onehot/ops.rs`, `arithmetic/coefficient_packing_fold.rs` | read the uncollapsed width; contractions `D_d`, table `M`, `T_kappa` |
| Uncollapsed buffers | `crates/akita-cpu-backend/src/opaque/operation_plans.rs`, `opaque/owned.rs`, `opaque/recursive/witness/recursive_kernels.rs`, `opaque/witness_build/coefficient_packing.rs` | typed buffer length `k s` per pair, scalar reconstruction at the root and at recursive folds, fold input concatenation |
| Witness layout | `crates/akita-params/src/witness.rs`, `witness/chunk_partition.rs`, `crates/akita-types/src/proof/witness_emission.rs`, `crates/akita-types/src/setup_contribution/plan/setup_index_weight.rs` | D source units per (chunk, claim), setup-side D columns |
| Partition-dependent D width | `crates/akita-types/src/setup_contribution/plan/prepare.rs`, `crates/akita-schedules/src/audit.rs` | setup preparation divides the opening width by `d_D` today and must use `ring_elements`; the schedule audit computes the D width from total block counts today and must use the resolved chunk partition, because the sum of per-chunk ceilings is not a function of the total |
| Prover relation | `crates/akita-cpu-backend/src/opaque/witness_build/coefficient_packing.rs`, `opaque/witness_build/relation_quotient.rs`, `opaque/sumcheck/relation_range_image/coefficient_packing_terms.rs` | collapsed partials, quotient, lane weights |
| Prover orchestration | `crates/akita-prover/src/protocol/ring_relation.rs`, `protocol/prove/fold/mod.rs` | batching draw before the payload, collapse message, scalar target |
| Verifier | `crates/akita-verifier/src/fold/root.rs`, `fold/suffix.rs`, `claims.rs`, `stages/opening_claims/mod.rs`, `stages/opening_semantics.rs`, `coefficient_packing_relation/compact.rs`, `coefficient_packing_relation/packed_direct.rs`, `stages/stage2.rs`, `stages/ring_switch.rs` | event order, collapse interpolation, `k` tensor terms, widths |
| Transcript | `crates/akita-types/src/fold_sites.rs`, `crates/akita-params/src/transcript_grinding.rs`, `transcript_grinding/plan.rs`, `transcript_grinding/tests.rs`, `crates/akita-transcript/src/proof_stream.rs`, `proof_stream/digest.rs`, `crates/akita-params/src/descriptor_bytes.rs` | sites, plan entry and its canonical bytes, policy revision, versions and tags |
| Planner | `crates/akita-planner/src/schedule_params/candidate/opening.rs`, `schedule_params/suffix_dp/candidates.rs`, `bin/catalog_policy_report.rs`, `bin/catalog_snapshot.rs` | admission, pricing, reports |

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
3. **Binary-tree collapse.** The `k` branches are merged in `log2(k)`
   rounds. In each round the prover sends one cross term per pair of
   adjacent nodes and the verifier draws a challenge. It sends the same
   `2(k - 1)` elements. At `k = 2` it is this spec's collapse up to the
   choice of nodes. At `k = 4` it uses two challenges with bad fraction
   `2 / |E|` each, so two grinding entries of 2 bits and two nonces,
   against one entry of 3 bits and one nonce here, and its extraction tree
   has 9 leaves per fold against 7. Earlier revisions of this spec used
   it. Rejected: it costs one more transcript round and nonce at `k = 4`
   and sends no fewer field elements. The suggestion to interpolate came
   from the second automated review.
4. **Send the table entries individually.** After the verifier derives
   one diagonal entry, the table `M` has `k^2 - 1` entries to send if each
   is its own element and one challenge combines them. That is 15 elements
   at `k = 4` against 6. Powers of one challenge as branch coefficients
   need `3k - 4` elements, because the diagonal values are then not
   evaluations of `H`.
5. **One collapse per claim.** It needs no batched target and costs
   `2(k - 1)` elements per claim instead of per fold.
6. **Keep the batching draw after the payload and add a second batching
   challenge for the collapse.** The collapse would then use its own
   coefficients, and the `EvaluationBatch` coefficients would have no
   claims left to batch in the scalar row, because the collapse has
   already reduced the fold to one claim. It costs one more grinding site
   and nonce per fold and two batching rules for one fold. Rejected; the
   existing draw moves instead.
7. **Keep the `k s` relation as a second planner candidate.** The planner
   would then choose per fold. That does not by itself guarantee that no
   row gets worse, because the objective ranks setup and work before proof
   bytes. It costs two relation paths in the prover and verifier. Rejected
   under the single-source rule; the measured comparison gates the cutover.
8. **The alternatives the packing spec rejected.** That spec rules out an
   `S`-linear projection `p_i = e_(i,0) + eta e_(i,1) + ...` of the old
   partial opening because it does not preserve the `E`-valued opening, and
   a ring-valued interpolation whose opening operators are only
   `K`-linear. The collapse differs on both points. It replaces the claim
   itself, through prover messages and challenges, before any partial
   opening is bound. And as a function of the committed witness, the
   partial opening `F -> e` is `S`-linear with public coefficients.
9. **Require `d_D | s`.** This is the direct analogue of the packing spec's
   rule and needs no padding. It makes the D ring dimension of 36 of the 38
   checked-in fp32 and fp64 rows inadmissible, and the packing spec forbids
   strengthening its rule to `d_D | s`. Rejected in favor of the source
   units above.
10. **D source units across claims or chunks.** Filling a unit with blocks
    of two claims, or of two chunks, saves at most one partly used unit
    per (chunk, claim). It breaks the property that each (chunk, claim)
    pair is one contiguous run on the setup side and in the witness, which
    the tensor emission relies on. Rejected.
11. **L2 route at `s = d_A`.** See Non-Goals.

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
   event order, grinding plan, pricing, version bumps, regenerated catalogs
   and golden digests, the `step2-` comparison files, and the documentation
   updates. The admission predicate stays `k s | d_A` and `d_D | k s`.
3. **Wider admission.** Change the admission predicate to `s | d_A` with no
   condition between `d_D` and `s`, for every `k`. Regenerate the catalogs
   and check in the `step3-` comparison files.

Step 2 is one PR because the prover, verifier, and catalogs must change
together for the test pass to stay green. Steps 2 and 3 each check in their
own comparison under their own file names, so the effect of the geometry
change and of the wider domain can be read separately.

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
