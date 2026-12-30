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
called *the packing spec* below. It changes only what it names. It changes
the current protocol and therefore targets `main`
([`docs/branches.md`](../docs/branches.md)).

## Summary

This spec makes `SubringCoefficientPacking` the only opening method of the
protocol: at every fold, in both ring-relation modes, and at the terminal,
for every extension degree `k`. It then deletes `EvaluationTrace`, the tensor
source encoding, and the extension opening reduction. It has five parts.

1. **Galois collapse.** Under packing with `k > 1` today, each partial
   opening and the packing quotient have `k s` base-field coordinates,
   because the opening is `E`-valued and the challenge subring `S` is defined
   over the base field. The collapse is a short interactive step that runs
   after the opening claims are batched and before the partial openings are
   committed. The prover sends `2(k - 1)` elements of `E` per fold and the
   verifier samples one challenge. Afterwards the partial opening of every
   (claim, block) pair is one element of `S`, with `s` base-field
   coordinates, and the packing quotient is one polynomial over the base
   field with `s` coordinates. For `k = 1` the collapse is empty.
2. **Packing under reduced evaluation.** The packing consistency row gets a
   quotient-free form. A packing fold can then use the `ReducedEvaluation`
   relation mode. Today only `EvaluationTrace` folds can.
3. **L2 route for packing folds.** A packing fold whose subring dimension has
   a certified operator-norm challenge family can use the selective L2
   security route. Today every packing fold uses the Linf route.
4. **Packing terminal.** The terminal opens its source with collapsed
   packing and sends the partial openings in the clear. Today it always uses
   `EvaluationTrace`, with the extension opening reduction when `k > 1`.
5. **Removal.** With parts 2 to 4 in place no fold needs `EvaluationTrace`.
   The last step deletes it, the tensor source encoding that only its
   `k > 1` consumers use, and the extension opening reduction.

After part 1, the partial openings and the quotient of a packing fold over
an extension field have the widths that a `k = 1` packing fold has today.
The D columns that store the partial openings can still differ from a
`k = 1` fold's, because of padding; see
[Layout of the partial openings](#layout-of-the-partial-openings). The other
differences are in public weights that the verifier computes: the `z_hat`
consistency weight and the scalar opening weight are each a sum of `k`
structured terms, one per power of the Frobenius map.

Effects:

- Partial-opening and quotient coordinates at every packing fold with `k > 1`
  drop by the factor `k`.
- Every D ring dimension that is admissible today stays admissible. When
  `d_D > s`, one D ring element holds the partial openings of `d_D / s`
  consecutive blocks of one claim.
- The admission rule `k s | d_A` becomes `s | d_A`, which admits packing at
  A-ring dimensions below `64 k` (for example `d_A = 128` on the 32-bit
  profile).
- Every fold and the terminal send `2(k - 1)` elements of `E` when `k > 1`:
  96 bytes on the 32-bit profile (`k = 4`) and 32 bytes on the 64-bit profile
  (`k = 2`), plus one grinding nonce of at most two bytes.
- The extension opening reduction disappears from every proof. On the
  checked-in catalog its fixed message bytes are 560 to 3,184 per fp32 proof
  and 1,776 to 3,088 per fp64 proof. The removed fixed message bytes, less
  the maximum collapse charges at unchanged geometry, come to 330 to 2,498
  bytes on fp32 (mean 1,723) and 1,606 to 2,850 bytes on fp64 (mean 2,243).
  These are planner-side estimates, not measured proof lengths; see
  [Performance](#performance).
- Recursive witnesses are committed as canonical coefficient tables on every
  profile. The planner's response model multiplies the modeled mean energy
  of a tensor-encoded recursive witness by `(2k - 1)/k` (7/4 at `k = 4`, 3/2
  at `k = 2`). With the tensor encoding gone that factor no longer enters
  the modeled response caps of the extension profiles. This is a change to
  the model at fixed geometry and challenge configuration, before rounding;
  the spec claims no bytes for it. See [Source encoding](#source-encoding).
- The prover, the verifier, and the planner keep one opening method, one
  source encoding, and no opening-reduction sum-check.

## Intent

### Goal

Replace the `k s`-coordinate partial openings and quotient of
`SubringCoefficientPacking` by `s`-coordinate ones for every extension degree
`k` in `{2, 4}`, by reducing the batched `E`-valued opening claim of a fold
to one claim that is `E`-linear in partial openings that live in `S`. Then
make collapsed packing usable wherever `EvaluationTrace` is used today (at
reduced-evaluation folds, on the L2 route, and at the terminal) and delete
`EvaluationTrace`, the tensor source encoding, and the extension opening
reduction.

The feature is done when every fold and the terminal of every catalog row
use collapsed packing, the three deleted mechanisms no longer exist in the
code, the catalogs are regenerated, and the acceptance criteria below pass.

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
   today's. Every `k = 1` schedule therefore keeps its geometry and its D
   layout.
   Step 3 widens the domain for every `k`.
5. **One method.** `SubringCoefficientPacking` has one meaning per protocol
   version. The implementation MUST NOT keep the `k s`-coordinate relation
   as a second selectable method, flag, or fallback.
6. **No new schedule metadata for the collapse.** The collapse is
   determined by `k` and the fold's opening methods. The serialized opening
   method keeps its fields. The implementation MUST NOT add a per-candidate
   certificate, registry entry, or `PlannerPolicy` field for it. The one
   schedule field this spec adds is the terminal's opening method; see
   [Packing terminal](#packing-terminal).
7. **Verifier no-panic contract.** A malformed or truncated collapse
   message is rejected with an error. Its element count comes from the
   validated schedule, never from the proof.
8. **Unit differences, one challenge family per route.** Fold challenges
   are sampled in `S` at dimension `s`, at nonterminal folds and at the
   terminal. The route selects the family:
   - *Linf route.* The family is
     `SparseChallengeConfig::production_for_ring_dim(s)`, with no
     operator-norm rejection.
   - *L2 route.* The family is `selective_l2_challenge_config(s)`, filtered
     by `selective_l2_operator_norm_rejection(s, config)`. If either lookup
     returns nothing at `s`, the L2 candidate is ineligible; it is never
     replaced by another family or by an unfiltered one.

   The filtered family is a subset of its own certified parent shell, the
   shell that `selective_l2_challenge_config(s)` names. That shell need not
   be the production shell of the Linf route: at `s = 64` the L2 shell is
   `(31, 11)` and the production shell is `(31, 10)`. The LS18 condition of
   the packing spec depends on the modulus profile and on the coefficient
   bound `c_max <= 2`, which every one of these shells meets. The condition
   therefore gives unit differences for each shell and for every subset of
   one. One function, `FoldChallengeFamily::for_packing_route(s, route)`,
   maps the pair `(s, route)` to the family. Planner candidates, schedule
   validation, both artifact loaders, sampling, verifier replay, checked
   challenge advice, the canonical and embedded challenge views, and
   grinding pricing all take the family from that function; none of them
   reads a challenge configuration from the packing geometry. The full
   rule is in [L2 route for packing folds](#l2-route-for-packing-folds).
9. **Old artifacts are rejected.** The steps land in the order 1 to 6.
   `PROTOCOL_VERSION`, `AKITA_INSTANCE_DESCRIPTOR_VERSION`, and the five
   versioned transcript tags change at every step from 2 to 6, as the table
   in [Serialization and versions](#serialization-and-versions) lists. A
   proof, a descriptor, or a catalog produced under the preceding step
   therefore fails validation and is never reinterpreted.
10. **Reduced evaluation keeps its eligibility.** A packing fold may use
    `ReducedEvaluation` exactly where an `EvaluationTrace` fold may today:
    level 2 or later, single chunk, no incoming setup prefix, and only
    setup-direct child edges
    ([`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md)).
    A reduced-evaluation packing fold has no packing quotient and no other
    relation quotient.
11. **The terminal checks its relations in the clear.** A packing terminal
    adds no commitment, sum-check, or ring-switch challenge. Its only new
    challenge is the collapse challenge, and only when `k > 1`.
12. **One opening method after the last step.** After step 6 of
    [Execution](#execution) the code has no `EvaluationTrace` opening
    method, no `CommittedSourceEncoding`, and no extension opening
    reduction, and no flag or fallback that restores one.

### Non-Goals

1. **Reduced evaluation at folds 0 and 1, at multi-chunk folds, or with a
   setup prefix.** Those folds keep quotient lift, as the
   reduced-evaluation spec requires for every opening method. This spec
   changes which opening method a reduced-evaluation fold may use and
   leaves the eligibility of the mode alone.
2. **Partial collapse to an intermediate field.** See
   [Alternatives Considered](#alternatives-considered).
3. **Zero-knowledge masking of the collapse message.** For fixed public
   challenges, every element of the collapse message is a `K`-linear
   function of the committed coefficients. It is therefore a private message in
   the sense of
   `PrivateProofChannel`
   (`crates/akita-transcript/src/proof_stream/private.rs`) and is sent
   through `exchange_private_extension_group`. This spec does not define
   masks for it. Until a mask design is specified, a masked channel MUST
   reject a packing fold or terminal with `k > 1` with an error, as the
   extension opening reduction rejects a masked channel today
   (`crates/akita-types/src/eor_sites.rs`). A mask design must work in
   base-field coordinates, because the Frobenius map is `K`-linear and not
   `E`-linear.
4. **Extension degree 8 and new moduli.** The algebra below holds under the
   hypotheses in [The field inside the subring](#the-field-inside-the-subring).
   Acceptance covers the production profiles only: `Q32Offset99` with
   `k = 4` and `Q64Offset59` with `k = 2`. `Q128Offset6A23801F` has `k = 1`.
5. **New operator-norm certificates.** The L2 route for packing folds uses
   the two certified families that exist today: at dimension 64 the shell
   `(31, 11)` with threshold 18, and at dimension 128 the shell `(31, 0)`
   with threshold 13 (`crates/akita-challenges/src/config.rs`). Certifying a
   family at another dimension is separate work, and a packing fold at any
   other subring dimension stays on the Linf route.
6. **Backward-compatible decoding.** Catalogs and proofs are regenerated,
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
      [Transcript order](#transcript-order) for five packing folds with
      `k > 1` (a fold with a single claim, a root with several claims, a
      recursive fold whose successor consumes a setup prefix, a fold whose
      successor is the terminal, and a fold whose grinding plan has the
      optional `SetupBatch` entry after the Stage 2 rounds) and for one
      packing fold with `k = 1`. Each `k > 1` test asserts exactly one
      `CollapseMessage` event with the specified diagnostic site id and
      that no other event of the fold has that id. The `k = 1` test
      asserts that neither the collapse message nor the collapse challenge
      occurs, that the grinding plan has no collapse entry, and that the
      fold keeps the packing event order of `main`.
- [ ] A test with a zero-padded recursive input point asserts that the
      prover and the verifier absorb, at `GroupPoint` (and at
      `TerminalPoint` from step 5), the public point of the claim with its
      own coordinate count, and not the padded point that opening
      preparation builds from it. Altering one coordinate of the public
      point changes the batching coefficients and the collapse challenge.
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
- [ ] At each of steps 2 to 6, a proof and a schedule artifact produced
      under the immediately preceding step are rejected, each with an
      error, by the head verifier and the artifact loader. The preceding
      step's instance descriptor differs from the head descriptor of the
      same logical schedule, and their instance digests differ. The three
      fixtures of each step are checked in as tests. A test at each step
      asserts that step's row of the version table in [Serialization and versions](#serialization-and-versions):
      the two version constants, the five transcript tags, and the grinding
      revisions.
- [ ] At step 6 the retired values are reserved and never reused: the
      opening-method descriptor tag `0x00`, grinding-site discriminators 1
      and 2, diagnostic site families 101 and 102, sum-check protocol tag
      0, and transcript site family 2. A test asserts that no surviving
      variant encodes to a retired value and that every surviving value is
      the one it had before the step; the packing opening method keeps
      descriptor tag `0x01`. An `.aks` artifact that names the
      `EvaluationTrace` method or carries a `source_encoding` field fails
      to load with an error.
- [ ] Before the status of this spec moves to `approved`, a maintainer with
      responsibility for protocol security, other than the author, reviews
      the [Soundness argument](#soundness-argument) against the statements
      listed under [Risks](#risks). The review records a conclusion for
      each statement and the spec commit it read. That review is the
      authoritative one. On each implementation PR a reviewer then checks
      that the code conforms to the reviewed spec, and a change to the spec
      after the review reopens the statements it touches.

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
- [ ] For every L2 packing candidate, the planner and the schedule audit
      agree on the challenge configuration, operator-norm threshold,
      challenge set bits, response cap, physical norm shape, collision
      bound, SIS table key, A rank, matrix identity, and grinding plan,
      each from the dimension that the table in
      [L2 route for packing folds](#l2-route-for-packing-folds) assigns it.
      The planner computes the response cap from its source model. The
      audit does not run the source model: it reads the cap that the
      schedule froze, recomputes every other quantity from that cap, and
      compares the result with the schedule's matrix. Tests cover
      `s = d_A` at 64 and at 128, and `s = 64` with `d_A = 128`, at
      nonterminal folds and at the terminal. A further test alters, one at
      a time, the frozen cap, the norm shape, the table key, and the rank
      of an accepted schedule, and the audit rejects each. The altered cap
      of that test lies in another power-of-two bucket of the squared
      collision norm. The table key that the audit recomputes therefore
      differs from the stored one. A separate test replaces the cap by
      another value of the same bucket and leaves everything else as it
      is. The audit does not run the source model, and the altered
      schedule is consistent with its own cap. The test therefore asserts
      three things: the audit accepts the altered schedule; its row digest
      and its catalog digest differ from the original's; and guided search
      with the altered schedule as its own guide builds the model's cap
      and not the altered one. The rebuilt schedule then differs from the
      altered one, and regenerating the catalog restores the model's cap.
- [ ] L2 eligibility is enforced on the whole opening occurrence, for
      both opening methods, at every boundary of *The occurrence rule* in
      [L2 route for packing folds](#l2-route-for-packing-folds). A
      candidate fixture at level 3 with quotient lift, one chunk, a fold
      basis of at least 8, and a source moment calls
      `derive_fold_candidates` twice on the same request: with the direct
      topology it returns at least one L2 candidate, and with an incoming
      setup prefix it returns no L2 candidate and at least one Linf
      candidate. The fixture runs with an `EvaluationTrace` opening and
      with a packing opening at `s = d_A`, for the best and for the
      frontier fold policy. Guided search with a guide that names the L2
      route on the prefixed request returns an error. A schedule fixture
      takes an accepted L2 fold and adds a setup-prefix group to it:
      `validate_structure` rejects it, the audit rejects it, and the
      prover's L2 grinding rejects it with its one-group error. Further
      schedule fixtures put an L2 route at level 2, at a two-chunk fold,
      and at fold basis 4, at a fold and at the terminal, and
      `validate_structure` and the audit reject each. The `step4-`
      comparison shows no `EvaluationTrace` fold that left the L2 route
      because of this rule.
- [ ] The planner enumerates L2 packing candidates by the rule of
      [L2 route for packing folds](#l2-route-for-packing-folds): the seed
      key, the seeds of each of the five callers, the comparator rank,
      the matching of outer slices, and the guided and frozen cases. The
      independent enumeration of
      `crates/akita-planner/src/schedule_params/candidate/recursive/oracle.rs`
      returns nothing for a packing opening today, compares ranks without
      a guided case, and visits every split. Step 4 extends it to a
      packing opening with the occurrence rule, the dimension table, the
      resolver's family, and the guided waiver of the rank comparison,
      written without calling `append_selective_l2_candidates`. A test
      then compares, per caller, the L2 candidates the planner admits
      with the reference's L2 candidates restricted to the seed keys of
      that caller, where the test derives the seed keys itself from the
      reference's Linf candidates and the caller's row of the seed table.
      The two sets are equal. The existing comparison of the optimum of
      the pruned search with the exhaustive reference search
      (`crates/akita-planner/src/test/unpruned_search`) stays and gains
      packing requests. The domains cover both relation modes, at least
      three splits, `s = d_A` and `s < d_A`, both kinds of selection
      policy of the seed table, the combined search and the separate
      fold and terminal searches, a guided candidate on each route, a
      guided L2 candidate whose rank is not below the comparator's, and
      a state whose comparator is absent. From step 5 a terminal test
      covers adoption from a production Linf seed with a guide on each
      route and with none, and rejects a guide whose method, `s`, `d_A`,
      stored configuration, or route differs from the terminal built.
- [ ] Step 3 adds no SIS table entry and leaves
      `inner_challenge_mass_supported` unchanged. A test at a newly
      admitted pair `(d_A, s)` shows that the Linf collision target of a
      packing fold rounds up to the smallest audited table cell at
      `(profile, d_A)`, that the planner and the audit get the same cell,
      that a candidate with no covering cell is not enumerated, and that
      the audit rejects a schedule that claims one.
- [ ] An L2 packing candidate whose `s` has no certified family is not
      enumerated, and the audit rejects a schedule that claims one. A test
      asserts that neither path prices such a candidate with the L1 norm of
      its configuration.
- [ ] From step 2 through step 5 the response model carries the logical
      moments of every component and applies the tensor factor exactly
      once, and only to a recursive witness whose consumer is an
      `EvaluationTrace` fold or terminal with `k > 1`. A setup-prefix
      source and a precommitted source never receive it. A test prices one
      predecessor state with an `EvaluationTrace` consumer and with a
      packing consumer, in both enumeration orders, and gets in each order
      the two caps that pricing each consumer alone gives. A second test
      compares the pruned suffix search with the reference search on
      candidate sets that contain both consumers and gets the same optimum.
      Both tests land in step 2 on the geometry that step admits. Step 3
      adds a case with `s < d_A` at a newly admitted pair, and step 5 adds
      a terminal consumer of each method.
- [ ] The source moments follow the numerical order of
      [Source encoding](#source-encoding), from step 2. A rounding test
      takes a logical component of energy 129 at `k = 4`: the state holds
      130, an `EvaluationTrace` consumer selects 228, and a packing
      consumer selects 130. Two tests each price two consecutive levels
      on an extension profile, one with an `EvaluationTrace` fold followed
      by a packing fold and one with the two in the other order. Each
      asserts, at both levels, the state, the consumer's selected
      representation, the L2 cap, the Linf cap, and the successor's
      logical components before and after rounding, against values that
      the test computes from the formulas of that section without calling
      `next_source_moment` or `tensor_packed_moments`. The tests include a
      level with a setup prefix, whose source receives no factor. A test
      at `k = 1` asserts that every moment and cap equals the value on the
      base commit.
- [ ] A test fixes the column dimension of the Linf peak model: for a
      packing fold with `s < d_A` the cap equals the value that
      `response_linf_cap` gives at ring dimension `d_A` with a canonical
      source, as [Source encoding](#source-encoding) specifies.
- [ ] After each of steps 4, 5, and 6, a build with
      `response-model-diagnostics` runs the benchmark cases of
      [Performance](#performance) and the forced schedules that
      [Source encoding](#source-encoding) lists. The step PR records, for
      every required group of that section: the number of observations and
      of distinct proofs, the number of observations that exceed the
      envelope, the observation with the largest ratio of observed to
      modeled source energy as a pair of integers, the number of response
      retries, and the cap utilization. The report recovers the modeled
      energy from the frozen cap with the integer formula of that section
      and decides with the integer comparison `100 S > 103 M`; a test of
      the report covers `M = 133`, `S = 137`, `c = 31`, which exceeds the
      envelope, and `S = 136`, which does not. A required group with
      observations from fewer than three independently drawn proofs fails
      the step. The decision rule is in
      [Source encoding](#source-encoding).

Reduced evaluation, L2 route, and terminal:

- [ ] The reference model computes the reduced consistency row from its
      definition (dense multiplication in `S`, reduction, evaluation at
      `alpha`) and agrees with the production weights
      `kappa^S_(c_i,alpha)` and `W_z^red` on random inputs, for `k` in
      `{1, 2, 4}`, stride `rho = 1` and larger, and both basis modes. It
      also checks `Theta_b(j)` against the residue kernel of
      `iota(theta_b)`, the factorization `C_d(j) = alpha^(j_lo) Gamma_d[j_hi]`,
      and the relation between the kernels of `c_i(Y)` and `c_i(X^rho)`.
- [ ] For honest inputs, a quotient-lift packing fold and a
      reduced-evaluation packing fold check the same ring relation: with
      one witness and one set of challenges, both verifiers accept, and the
      evaluated residual of each mode equals that mode's own dense
      reference. The quotient-lift reference is the consistency identity
      over `K[Y]` evaluated at `alpha` with the quotient. The reduced
      reference is the product reduced in `S` and then evaluated at
      `alpha`. The two modes are not compared coordinate by coordinate,
      because their rows weight an altered coordinate differently
      (`c_i(alpha) alpha^j` against `kappa^S_(c_i,alpha)(j)`).
- [ ] Mutation fixtures alter one partial-opening coordinate and one
      `z_hat` coordinate. Each fixture is chosen so that its dense reference
      residual is nonzero in both modes, and each mode rejects it. Separate
      fixtures alter a coordinate whose weight is zero in one mode; for
      those the test asserts the residual that this mode's dense reference
      gives, and does not assert that this row rejects.
- [ ] A reduced-evaluation packing fold has no quotient segment in its
      witness layout, and the catalog report prints `quotient=0` for it
      and `quotient=s` for a quotient-lift packing fold
      ([Catalog report](#catalog-report)).
- [ ] Step 4 replaces the test
      `rejects_reduced_evaluation_without_trace_opening`
      (`crates/akita-types/src/schedule_tests/relation_mode.rs`) by a test
      that accepts a reduced-evaluation packing fold under the conditions
      of Invariant 10. The tests of the same file that reject a setup
      prefix in the reduced suffix and quotient lift after the cutover stay
      as they are. Step 4 also replaces the planner test
      `opening_domain_requires_packing_prefix_then_keeps_both_methods_until_cutover`
      (`crates/akita-planner/src/schedule_params/suffix_dp/candidates.rs`),
      which asserts that the reduced suffix has no packing work. Its
      replacement asserts that a single-chunk state at level 2 or later has
      packing work in both relation phases. Step 4 also changes one
      assertion of
      `relation_transition_authority_is_monotone_and_part_of_the_memo_identity`
      (`crates/akita-planner/src/test/suffix_dp.rs`): in the quotient
      prefix, `candidate_modes` at level 2 with one chunk and
      `RelationCandidateTopology::DirectCoefficientPacking` is
      `[QuotientLift]` today and `[QuotientLift, ReducedEvaluation]` from
      step 4, the value the same test asserts for
      `DirectEvaluationTrace`.
- [ ] `assert_fp32_dense`
      (`crates/akita-pcs/tests/small_field_drivers/reduced_eor.rs`), which
      the fp32 dense case of
      `crates/akita-pcs/tests/akita_small_field_e2e.rs` runs at 20
      variables, requires the selected schedule to contain a
      reduced-evaluation `EvaluationTrace` fold, and then checks that a
      truncated proof and two tampered proofs are rejected without a
      panic. A catalog of step 4 or step 5 may select packing at that
      fold, which would fail the test before step 6. Step 4 therefore
      splits it. The checks that need the opening reduction of a reduced
      fold move to a forced schedule with a reduced-evaluation
      `EvaluationTrace` fold, built under the test-only constraint of the
      forced-schedule item below; that fixture stays while
      `EvaluationTrace` is selectable and step 6 deletes it. The
      selected-catalog case stops requiring a method: it requires a
      reduced-evaluation fold of either method in the selected schedule
      and keeps the truncation and tampering checks. A forced schedule
      with a reduced-evaluation packing fold gets the same truncation and
      tampering checks, and it stays after step 6.
- [ ] Three more tests hold an assumption about the opening method that
      a later step breaks. Each is migrated at the step named, and its
      topology, challenge-hook, and proof-rejection coverage stays.

      | Test | Assumption today | Treatment |
      |---|---|---|
      | `feasible_packing_dimension_ignores_infeasible_smaller_dimensions`, `adaptive_nv36_minimizes_setup_envelope_before_first_direct_setup`, and `adaptive_search_supports_direct_multi_chunk_policy` (`crates/akita-planner/src/test/adaptive_search.rs`) | every reduced-evaluation fold of the selected schedule uses `EvaluationTrace` | Step 4 replaces the assertion by the reduced-mode eligibility conditions of Invariant 10 (level 2 or later, one chunk, no incoming setup prefix, only setup-direct child edges) and allows either admitted method |
      | `assert_w8r2_profile_shape` (`crates/akita-pcs/tests/distributed_setup_offload_e2e.rs`) | `packing_factor()` exists, and the W8R2 level-2 fold consumes the witness through `EvaluationTrace` | Step 2 replaces `packing_factor()` by the stride `rho` with the values the collapsed layout gives. The assertion on the level-2 method stays while the selected schedule keeps that method. If a regenerated catalog of step 4 or step 5 selects packing there, the test pins the method with the test-only constraint of the forced-schedule item below, and step 6 turns the assertion into the packing one |
      | `catalog_binding_revalidates_recursive_setup_prefix_challenge_hook` (`crates/akita-planner/src/test/setup_prefix_challenge_hook.rs`) | the dynamic W8R2 search at 38 variables finds a setup prefix opened through `EvaluationTrace` | While `EvaluationTrace` exists, the test forces that case with the test-only constraint when the search stops selecting it. Step 6 replaces the `EvaluationTrace` fixture by a setup prefix opened through packing. The test alters only the prefix's stored challenge configuration and requires catalog validation to reject it against the route resolver, even when an alternate runtime hook returns the altered configuration. A positive fixture with the resolver's configuration checks that the runtime hook does not override the packing family. The two-stage sequence of today's test (the alternate hook admits the altered configuration, then the trusted configuration rejects it) does not carry over, because a packing configuration is derived independently of the hook and a mismatch fails at catalog validation |

      The `packing_factor()` references must change at step 2, when the
      accessor disappears. Whether a selection assertion changes at
      step 4 or step 5 depends on which candidates win, and the step's
      PR reports which of these tests it touched.
- [ ] Each rejection site that
      [Packing under reduced evaluation](#packing-under-reduced-evaluation)
      lists has a test that fails at the base commit with that site's
      error and passes after step 4.
- [ ] From step 4 the reduced suffix keeps the eligible packing
      candidates at every later level. A test walks levels 2 to 5 of a
      single-chunk state in `ReducedEvaluationSuffix` and finds packing
      work at each level, in unconstrained search and in guided search.
      From step 5 the same test finds packing work whose purpose includes
      the terminal wherever `state_allows_terminal_seed` holds.
- [ ] Forced schedules prove and verify end to end, each built by the
      planner under a test-only constraint that fixes the opening method
      and relation mode of each level: two consecutive reduced-evaluation
      packing folds; during the coexistence of steps 4 and 5, a
      reduced-evaluation `EvaluationTrace` fold followed by a
      reduced-evaluation packing fold, and the same two in the other
      order; and, from step 5, a reduced-evaluation packing suffix that
      ends in a packing terminal. Each runs with a compressed payload and
      with a raw payload at the reduced levels where schedule validation
      accepts that combination, and a combination that validation rejects
      has a rejection test. For each schedule the test checks that the
      production CPU compilation of the relation weights equals the dense
      reference, that the verifier's direct evaluation of the row equals
      both, that guided search rebuilds the same schedule from its own
      main-row guide, and that the schedule audit accepts it.
- [ ] `candidate_modes` offers `ReducedEvaluation` for a packing fold
      exactly under the conditions of Invariant 10. Tests cover level 1
      (rejected), a multi-chunk fold at level 2 (rejected), a fold with an
      incoming setup prefix (rejected), and a single-chunk fold at level 2
      (offered).
- [ ] A packing fold or terminal on the L2 route draws from the family
      that `selective_l2_challenge_config(s)` and
      `selective_l2_operator_norm_rejection(s, config)` name. A test
      compares the operator norm of `c(X^rho)` on the A ring with the norm
      of `c` on `S` for `s` in `{64, 128}` and every admitted `d_A`, and
      checks that every drawn challenge is within the policy's threshold.
- [ ] Positive tests at `s = 64`, `d_A = 128`, on a nonterminal fold and on
      the terminal, follow one schedule through every boundary that reads
      the family. Schedule validation accepts the L2 shell `(31, 11)` with
      the D64 policy. The schedule round-trips through the `.aks` artifact
      and through the binary verifier view, and both loaders accept it.
      The prover's grinding preview, the prover's live draw, the
      verifier's ordinary replay, and the checked-advice replay produce
      the same challenges. `CoefficientPackingChallenges` builds the
      canonical view at dimension 64 and the embedded view at dimension
      128 from that draw, and the embedded view equals
      `embed_subring_positions` of the canonical one. The grinding plan
      prices the challenge with the certified set bits of that family.
- [ ] Negative tests at the same dimensions, each rejected with an error:
      the production D64 configuration `(31, 10)` on the L2 route; the L2
      shell `(31, 11)` on the Linf route; the L2 shell without its
      rejection policy; the D128 policy at `s = 64`; an L2 packing fold at
      a subring dimension with no certified family; and a family built at
      dimension `d_A` in place of `s`.
- [ ] `FoldChallengeFamily::for_packing_route` is the only function that
      maps `(s, route)` to a packing family, and every boundary in the
      table of [L2 route for packing folds](#l2-route-for-packing-folds)
      calls it. `FoldChallengeFamily::new` accepts an operator-norm policy
      on a packing domain and still rejects a dimension mismatch.
      `SubringCoefficientPackingGeometry` has no challenge configuration
      and no `fold_challenge_config` accessor. A test at each boundary of
      that table gives it a schedule whose stored configuration differs
      from the resolver's and gets an error.
- [ ] The verifier rejects, with an error and without panicking, a
      terminal proof with: one altered partial-opening coordinate; an
      altered last-block digest; one altered collapse element; a truncated
      `TerminalEFields`; the collapse message moved after
      `TerminalEFields`.
- [ ] `logging-transcript` tests assert the terminal order of
      [Packing terminal](#packing-terminal) for `k = 1`, `k = 2`, and
      `k = 4`, and the grinding plan of the terminal has one
      `CollapseChallenge` entry when `k > 1` and none of the
      extension-opening-reduction entries.
- [ ] The terminal's partial-opening payload in an actual proof is
      `(B - 1) s` base-field elements and equals the planner's price.
- [ ] `TerminalFoldParams` has a required `opening_method` field. Golden
      descriptor bytes and `.aks` round trips cover an `EvaluationTrace`
      terminal and a packing terminal with `s = d_A` at the same
      dimensions, and a packing terminal with `s < d_A`. The two
      descriptors at equal dimensions differ. A terminal record without the
      field is rejected.
- [ ] The binary verifier view has golden bytes at step 5 and at step 6,
      for the three terminals of the previous item at step 5 and for the
      two packing terminals at step 6. Each view round-trips through
      `from_verifier_view`, and the rows it yields have the row digests and
      the schedule identities of the same catalog loaded from its `.aks`
      file. One fixture at each step is the view of a proper subset of the
      catalog's rows: it carries the digest of every catalog row and the
      parameters of the selected rows only, it reproduces the catalog
      digest of the full catalog, it resolves each selected row, and it
      returns an error for a row whose parameters it does not carry. The
      loader rejects the view of the immediately preceding step
      on its header, before it decodes a row. It also rejects, with an
      error, a view whose method variant index is out of range, a step-6
      view that carries variant index 1, and a view with trailing bytes.
- [ ] Schedule validation rejects, with an error, a terminal whose method
      disagrees with: the source encoding its predecessor committed; the
      dimension of its challenge family; the route's challenge
      configuration; the width of its partial-opening payload; or the
      presence of extension-opening-reduction or collapse entries in its
      grinding plan.
- [ ] Terminal algebra tests check the A rows on the raw digit response
      (`A z`) and the consistency rows on the recomposed response (`G z`),
      for one block and for several blocks, for `s = d_A` and `s < d_A`,
      on both routes, and on a fixture with more than one inner digit. The
      multi-digit fixture is built by the test; no catalog terminal has
      more than one inner digit. The multi-digit fixture asserts the two
      operand lengths: `A` multiplies the raw response, which has one
      entry per digit, and the consistency rows read `G z`, which has one
      entry per recomposed coefficient. With more than one digit these
      lengths differ, and a test that hands `G z` to the A rows gets a
      length error and no result.
- [ ] The verifier recovers the last `t` block in the A ring with the
      embedded challenge and the last `e` block in `S` with the original
      challenge, and compares each with its own digest. Tests reject an
      altered `t` digest, an altered `e` digest, a last challenge that is
      not a unit, and a payload whose length disagrees with the schedule.
      After each recovery the test rechecks the sparse product that the
      recovery solved.
- [ ] The terminal converts the drawn challenges from `S` to the A ring
      once per draw, in `CoefficientPackingChallenges`, at the grinding
      preview, at the accepted response, and at the verifier's replay. A
      proof fixture with `s = 64` and `d_A = 128`, on each route, runs
      the response probe on the embedded positions, both recoveries, both
      digest comparisons, and the check of the predecessor's commitment.
      A test replaces the embedded positions by the canonical ones in the
      probe, and one replaces the canonical positions by the embedded ones
      in the `e` recovery; each makes the fixture fail.
- [ ] Terminal draws that the operator-norm filter cannot complete are
      handled as [Packing terminal](#packing-terminal) specifies. A prover
      test makes the filtered pool run out at the first nonces and gets
      the first accepted nonce after them. A prover test in which every
      nonce runs out gets the grinding error, never a panic and never an
      unfiltered challenge. A verifier test whose replay runs out gets
      `AkitaError::InvalidProof`. A test asserts that the preview and the
      live draw agree at the accepted nonce.
- [ ] The backend's terminal commitment preparation takes its source
      representation from the authenticated terminal method. Tests cover
      an `EvaluationTrace` terminal with `k > 1` (tensor source), a
      packing terminal with `k > 1` (canonical source), and both at
      `k = 1` (canonical source).

Removal:

- [ ] After step 6,
      `python3 specs/evidence/galois-collapsed-packing/removal_inventory.py --check-removed`
      passes. It searches the tracked Rust files for the removed names as
      whole identifier components (`eor`, `evaluation trace`,
      `opening reduction`, `source encoding`, `psi embed`, and the others
      the script lists), in snake case and in camel case. It does not match
      substrings: a name such as
      `tape_rejects_missing_excess_and_reordered_advice` stays. It reads
      every tracked Rust file of the repository, including `fuzz/` and
      `profile/`; the specs, the archive, and the evidence folders are
      outside it. The check passes only if four conditions hold: no
      removed identifier remains; every file that the inventory lists as
      a whole file or a test file is deleted; each of the two shared files
      is gone and its renamed file exists; and no tracked Rust path
      contains a removed module name. The script's `--self-test` keeps the
      regression cases for matching by identifier component.
- [ ] `opening_method_census.py` accepts the catalog of each step in the
      mode for that step and rejects it otherwise, as
      [Catalog report](#catalog-report) specifies:
      `--mode historical` on the base catalog;
      `--mode transition --step N` on the `stepN-` catalog for `N` in
      `{2, 3, 4, 5}`; and `--mode final` on the `step6-` catalog. Final
      mode requires packing for every witness group, precommitted group,
      setup prefix, and terminal, and rejects any `src=` or `eor=` field.
      In every mode the script compares each policy record with its
      artifact group and the terminal record with the artifact terminal,
      and rejects a row whose policy text and artifact disagree in a
      method, a subring dimension, an A-ring dimension, a route, a
      relation mode, or a source encoding. In final mode it rejects an
      artifact that carries `source_encoding` or names `EvaluationTrace`.
- [ ] Step 6 starts only when one command passes on the `step5-` catalog
      and its artifacts:
      `opening_method_census.py --mode transition --step 5 --packing-only --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv`.
      It passes when every row either selects packing for every group and
      for the terminal, or has an entry in the exception file. What a row
      selects is read from its artifact schedule, after the comparison of
      the previous item; a policy text that prints packing over a schedule
      with an `EvaluationTrace` fold or terminal fails the command. An entry
      names the row by family and logical key, gives the row's `step5-`
      proof bytes and its proof bytes when the planner may select only
      packing, and says where the maintainer recorded the decision. The
      script rejects an entry that names no row, that names a row which
      already selects only packing, that repeats a row, or whose
      `step5_proof_bytes` differs from the catalog. The file is checked in
      with its header and no entries.
- [ ] The `step6-` comparison lists every row whose proof bytes grow
      against `step5-`, for every profile. Every such row, on any profile,
      blocks the step until a maintainer decides.
      `opening_method_census.py --mode final --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv`
      passes on the `step6-` catalog: every row of the exception file has
      there the proof bytes that its entry gave as
      `forced_packing_proof_bytes`. The size a maintainer decided on is
      then the size step 6 produced.
- [ ] `scripts/check-doc-guardrails.sh` passes after the specs and Book
      chapters that describe the deleted mechanisms are updated or
      archived.

End to end:

- [ ] Prove and verify pass for the fp32 and fp64 dense, one-hot, and
      recursive catalog families, including a row with a precommitted group.
- [ ] After each of steps 4, 5, and 6, prove and verify pass for one row
      of every catalog family on every profile, and the serialized proof
      length is at most the planner's price. The forced schedules of the
      reduced-evaluation item above run in the same pass, because the
      catalog need not select the routes they exercise.
- [ ] Prove and verify pass for two test-only schedules with a multi-chunk
      packing fold over an extension field: `Q32Offset99` (`k = 4`) with
      `BasisMode::Lagrange` and `Q64Offset59` (`k = 2`) with
      `BasisMode::Monomial`, each with two chunks at fold 0 and
      `SubringCoefficientPacking` at `s = 64`. The tests build these
      schedules, because no checked-in fp32 or fp64 catalog row has a
      multi-chunk fold.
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

`--summary` prints the per-fold ratio of the two widths, the clear
partial-opening payload of every terminal, the inner digit count of the
terminals, and the worked example of [Performance](#performance) with its
logical key. The census has an `unused_slots` column: the number of pair
slots per level that the collapsed layout leaves empty. It is separate
from the `padding` column, which only says whether a level has any.

[`opening_method_census.py`](evidence/galois-collapsed-packing/opening_method_census.py)
joins every row of `artifacts/schedule-catalog.tsv` to its row in the
`.aks` artifact of the same family, parses the `policy` column record by
record, and checks the row against its artifact and against the rules of
one of three modes: historical (the base commit), transition (steps 2 to
5), and final (step 6). It rejects a missing, repeated, or unknown field,
an empty catalog, a repeated or missing logical key, and an artifact whose
`protocol_epoch` is not the epoch of the mode's step. It compares the
method, the subring dimension, the A-ring dimension, and the route of
every policy record, the relation mode and source encoding of every
level, and the terminal's method with the artifact, and it counts a
row's `EvaluationTrace` records from the artifact. Its `--self-test`
mode runs accepting and rejecting fixtures for every mode, including a
reduced packing fold, an L2 packing fold, a packing terminal with
`s = d_A` and with `s < d_A`, a policy that disagrees with its artifact,
and the fixtures that the evidence
[README](evidence/galois-collapsed-packing/README.md) tabulates. The modes
are specified under [Catalog report](#catalog-report). The transition and
final modes have run on fixtures only, because no catalog of steps 2 to 6
exists yet.

[`response_model_rules.py`](evidence/galois-collapsed-packing/response_model_rules.py)
restates the integer rounding, the tensor transform, and the cap formula
of `crates/akita-planner/src/response_model.rs`, fails if the constants in
that file differ from its own, and checks the three statements that
[Source encoding](#source-encoding) makes about them: the rounding order
against `main`'s, the exact recovery of the modeled energy from the
frozen cap, and the integer envelope decision.

[`benchmark_statistic_check.py`](evidence/galois-collapsed-packing/benchmark_statistic_check.py)
loads `scripts/profile_bench_report.py` of the checked-out commit,
combines three runs with the values 100, 120, and 101, and prints what
the combined summary reports for peak RSS and proof length next to the
median. This script records the base report's behavior. It reads the
ordinary combined summary and not the review report. Its output can
therefore stay as it is after step 2. Step 2 adds a reporting test that reads the
new review report and checks that both medians are 101, that all three
samples of each quantity are retained, and that the ordinary report
still gives the maximum RSS ([Performance](#performance)).

[`removal_inventory.py`](evidence/galois-collapsed-packing/removal_inventory.py)
lists the files that step 6 deletes or renames with their line counts, and
searches every tracked Rust file of the repository for the removed
identifiers. Its `--check-removed` mode is the step-6 gate that
[Removing `EvaluationTrace` and the extension opening reduction](#removing-evaluationtrace-and-the-extension-opening-reduction)
specifies.

The worked example of [Performance](#performance) and the outputs that
carry the suffix `72d0519a4` are historical evidence. They stay checked in
unchanged. Each of steps 2 to 6 adds its own comparison files with the
prefix `step2-` to `step6-` next to them and does not regenerate the
historical ones.

Existing packing tests stay green after their expected widths change from
`k s` to `s`. Golden transcript digests, golden descriptor bytes, and
schedule artifacts are regenerated at every step from 2 to 6, in the PR of
that step.

### Performance

**Logical width (exact).** Per packing group with `k > 1`, the partial
opening of a (claim, block) pair has `s` coordinates per digit instead of
`k s`, and the quotient has `s` coordinates instead of `k s`. Check: in
`artifacts/schedule-catalog.tsv` the `partial=` field of every packing
record equals `s`, and its `quotient=` field equals `s` under quotient lift
and `0` under reduced evaluation, which has no quotient
([Catalog report](#catalog-report)). `opening_method_census.py` asserts
both from step 2 on.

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

`d_width_census.py --summary` prints this table, the per-fold ratios
(`18/5` to `4` on fp32, `17/9` to `2` on fp64), and the worked example
below; its output is checked in as `d-width-summary-72d0519a4.txt`.

Two folds of one `fp32_dense` row show both cases: the row with logical key
`final=20:1;precommitted=20:1`, which is row 0 of the artifact
`artifacts/schedules/fp32_dense.aks`. Its root fold has
two groups, each with one claim, 32 live blocks, 11 opening digits,
`s = 64`, and `d_D = 256`. Today the D commitment takes
`2 * 32 * 11 = 704` ring columns, `180,224` coordinates, which is 5.3
percent of that fold's output witness length `3,407,872`. With the collapse
four blocks share a D ring element: `2 * 8 * 11 = 176` ring columns,
`45,056` coordinates. Its next fold has one claim, 26 blocks, and 8 digits:
`208` columns today and `ceil(26 / 4) * 8 = 56` with the collapse, a ratio
of 3.71. Per digit, seven D source units hold 28 block slots for the 26
blocks. Two slots therefore stay unused; over the 8 digits the census
counts 16 unused slots (`unused_slots`).

**Added bytes (exact).** Each packing fold with `k > 1` adds
`2(k - 1)` encoded elements of `E`, 16 bytes each on both extension
profiles, and one grinding nonce of at most two bytes.

**Prover work (counted, then measured).** Per group with `B` pairs. The
counts are algebraic; the benchmark below decides.

| Step | Count | Note |
|---|---|---|
| Block contractions `D_d`, `d < k` | `k B s` multiplications in `E` | from the uncollapsed partials |
| Tail vectors `omega_r` | `k s` entries, `O(k^2 s)` field operations | each entry is a sum of `2k - 1` shifted tail weights times the fixed constants `1/k` and `theta_b / (2k)`; the direct construction therefore costs `(2k - 1) k s` scaled additions; this spec specifies the direct construction, and a cheaper one is allowed only if it produces the same vectors; multiplication by a fixed basis element is a `K`-linear map with at most two nonzero entries per column; the step therefore needs no general multiplication in `E` beyond the `k` conjugate tail tables |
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
  when `rho > 1`. Under quotient lift they share the factor `alpha^j` and
  differ in the position and `r_pack` weights, and when `rho = 1` the `k`
  terms merge into one term with a combined position weight. Under
  reduced evaluation each term has its own factor `C_d(j)` over `j`
  ([Packing under reduced evaluation](#packing-under-reduced-evaluation)),
  so the `k` terms stay separate at every `rho`, including `rho = 1`.
- The verifier's `z_hat` weight is a sum of `k` terms of the existing tensor
  form, and its scalar opening weight a sum of `k * max(1, d_D / s)` such
  terms. The number of evaluator calls can be larger, because the compact
  evaluator already splits digit and block ranges into segments.

**Benchmark rule.** Each of steps 2 to 6 runs the same benchmark, on the
merge base and the head of its PR, with the `run-benchmarks` label. The
rule fixes what is run and how a result is read:

| Item | Value |
|---|---|
| Workload | The cases of groups 1 to 3 of `.github/workflows/profile-bench.yml`: `dense_fp32:30:1`, `onehot_fp32:31:1`, `dense_fp64:29:1`, `onehot_fp64:32:1`, `dense_fp128:28:1`, `onehot_fp128:33:1:direct`, `onehot_fp128:33:1:recursive` |
| Runner class | `GitHubRunner-Large-Public`, the runner of that workflow; base and head run on the same machine |
| Build | The workflow's `cargo build --release --example profile` with `-C target-cpu=x86-64-v3` |
| Warmup | One discarded process per case and binary (`AKITA_BENCH_WARMUPS=1`) |
| Samples | Three measured processes per case and binary (`AKITA_BENCH_RUNS=3`), base and head interleaved |
| Statistic | The median of the three measured runs, per case and quantity. `scripts/profile_bench_report.py` reports it for the times; the review report below computes it for peak memory and for the serialized proof length |
| Comparison | Head median divided by base median |

These are the settings of the workflow on the base commit. A step MUST NOT
change them in the PR whose result it reports.

*Peak memory and proof length.* `combine_case_run_summaries` in
`scripts/profile_bench_report.py` takes the median of the measured runs
for the timing and grinding quantities. For peak memory it reports the
maximum of `max_rss_kib` over the runs. For the serialized proof length
it keeps the value of the first successful run, and `proof_size_bytes`
is not among the per-run values it retains. Neither number is a median,
and the decision rule below reads neither. From step 2 the script writes
a review report next to its existing output. For every case and binary
the review report retains the serialized proof length and the peak RSS
of every measured process, gives the median of each, and gives the ratio
of the head median to the base median. The decision rule reads peak
memory and proof length from the review report. The maximum of the RSS
stays in the ordinary report under its own name. The step-2 PR makes
this change and adds a test to
`scripts/tests/test_profile_bench_report.py`: three measured runs with
the values 100, 120, and 101 for both quantities give the median 101 for
both in the review report, the review report retains all three samples
of each quantity, and the ordinary report still gives the maximum RSS,
120. The combined summary of the base commit
gives 120 for the RSS and 100 for the proof length
([`benchmark_statistic_check.py`](evidence/galois-collapsed-packing/benchmark_statistic_check.py),
checked in as `benchmark-statistic-72d0519a4.txt`). The samples and the
3 percent threshold do not change.

The quantities are: total prover time, the prover spans
`stage2_opening_preparation`
(`crates/akita-prover/src/protocol/prove/fold/mod.rs`) and `stage2_sumcheck`
(`protocol/prove/fold/sumcheck.rs`), peak memory, verifier time, the
verifier's relation phase, and the serialized proof length.
`scripts/profile_bench_report.py` prints the verifier's relation phases and
runs with `AKITA_PROFILE_TRACE=0` by default. It therefore does not print the two
prover spans today. The cutover PR either extends the report to print them
or records them from a traced run of the same cases, and says which.

Decision rule: for every case and quantity whose head median exceeds the
base median by more than 3 percent, the step PR MUST record a maintainer
decision, which either accepts the increase with its reason or requires a
fix before the merge. The author MAY re-run the workflow, and the record
then cites every run. The fp128 cases are in the workload because `k = 1`
proofs are expected not to change in steps 2 to 5 and because step 6
replaces their `EvaluationTrace` folds.

Two thresholds apply, to two kinds of number, and they do not conflict:

| Number | How it is obtained | Rule |
|---|---|---|
| Benchmark medians: times, and, from the review report, peak memory and serialized proof length | measured; the serialized length depends on the transcript through the grinding nonces and the response retries | a decision is needed above 3 percent, on every profile, fp128 included |
| The planner's `proof_bytes` per catalog row | computed, deterministic | every row that grows, on any profile and by any amount, is listed and needs a decision before the step merges |

An fp128 row is expected to keep its planner bytes at every step
([Risks](#risks)). The 3 percent threshold does not relax that
expectation: an fp128 row whose planner bytes grow by one byte is listed
and decided under the second rule.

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
  `open_matrix.output_rank`, `open_matrix.input_width`) and therefore gives those
  fields for both commits. Because an artifact stores its rows in row-digest
  order, not catalog order, the script takes each row's logical key
  from the catalog rows of the same family sorted by `row_digest`, and
  checks the row count, the uniqueness of the keys, and the fold-level
  count of every row. On the head commit the artifact's D input width
  must equal `D_width_collapsed` for every packing fold, which the
  `matches` column reports as `collapsed` or `historical+collapsed`. A
  fold that reports `historical` or `neither` fails the step. The
  historical width is printed as `-` where `d_D` does not divide `k s`,
  which step 3 allows.

The comparison is keyed by `(family, logical_key)` over the union of both
sides. It lists rows that are removed, added, or unsupported alongside rows
whose proof bytes grow, and the maintainers decide whether the step
proceeds. The serialized proof lengths of the profile modes above are
reported next to the planner's estimates and not mixed with them.

The step-2 comparison measures two changes together: the collapse, and the
corrected source moments of [Source encoding](#source-encoding), which stop
applying the tensor factor to a witness that a packing fold consumes. The
catalog cannot separate them, and the step-2 PR says so next to its
numbers. On fp128 the correction changes nothing, because the tensor
transform is the identity at `k = 1`.

**The extension opening reduction (exact, from the checked-in catalog).**
[`opening_method_census.py`](evidence/galois-collapsed-packing/opening_method_census.py)
reads the `policy` column of `artifacts/schedule-catalog.tsv` and sums, per
row, two quantities. The first is the fixed message bytes of the reduction
that this spec removes: the catalog's `eor=` field, which the script also
recomputes from the level's aggregate opening in the `.aks` artifact (the
number of claims and the largest arity,
[Catalog report](#catalog-report)). The second is the collapse
charge that this spec adds at every fold and at the terminal: 98 bytes per
message at `k = 4` and 34 at `k = 2`, each with the largest nonce the
collapse challenge can carry. The catalog has 20 fp32, 18 fp64, and 88
fp128 rows, none of the extension rows with a multi-chunk fold.

| Quantity per proof | fp32 (`k = 4`) | fp64 (`k = 2`) | fp128 |
|---|---|---|---|
| Proof bytes | 41,849 to 311,682 | 66,513 to 78,136 | 46,378 to 185,368 |
| Packing folds today | 1 to 2 | 2 to 4 | 1 to 3 |
| `EvaluationTrace` folds today, all with reduced evaluation | 0 to 4 | 2 to 4 | 0 to 6 |
| Opening reduction, nonterminal folds | 0 to 2,624 (mean 1,694) | 1,216 to 2,528 (mean 1,926) | 0 |
| Opening reduction, terminal | 560 to 688 | 560 | 0 |
| Collapse messages at every fold and the terminal | 196 to 686 | 170 to 272 | 0 |
| Removed fixed opening-reduction message bytes less maximum collapse charges, at unchanged geometry | 330 to 2,498 (mean 1,723) | 1,606 to 2,850 (mean 2,243) | 0 |
| The same, as a percent of the planner's proof bytes | 0.1 to 3.4 (mean 2.4) | 2.4 to 3.8 (mean 3.0) | 0 |

The two sides of the difference are not priced alike. The `eor=` field
holds the reduction's partial evaluations, sum-check messages, and claim
handles (`extension_opening_reduction_level_bytes`,
`crates/akita-params/src/layout/proof_size.rs`). It leaves out the nonces
of the reduction's own grinding entries, which `append_eor` adds to the
plan and which the removal also deletes. The collapse charge includes its
nonce at the maximum width. The difference therefore understates the bytes
that leave the grinding plan. `opening_method_census.py --grinding-entries`
counts the entries on both sides, each with one nonce
(`opening-method-grinding-entries-72d0519a4.txt`):

| Grinding entries per proof | fp32 (`k = 4`) | fp64 (`k = 2`) | fp128 |
|---|---|---|---|
| Opening-reduction entries removed | 16 to 92 (mean 65) | 54 to 94 (mean 76) | 0 |
| Collapse entries added | 2 to 7 (mean 6) | 5 to 8 (mean 7) | 0 |

The script does not price the removed nonces, because their widths come
from the grinding plan of each schedule and not from the catalog.

"Unchanged geometry" means every level keeps its dimensions, ranks, digit
counts, and block counts, and every `EvaluationTrace` fold becomes a
packing fold with `s = d_A`. The row is an estimate of what is at stake.
It is not a measured proof length. The planner re-selects the geometry at
every step, and the step comparisons are the measurement: they report the
planner's estimate and the serialized proof length of the benchmark cases
in separate columns.

Three further effects are not in the table, because the catalog fields do
not determine them:

- **Shorter partial openings.** The wider admission of step 3 lets the
  planner pick `s < d_A` where `k s | d_A` excludes it today. At a
  nonterminal fold a smaller `s` reduces the logical width of the partial
  openings and can shorten the witness of the next level. The physical
  saving depends on the chunk-local D source units, the unused slots, the
  relation mode, and alignment
  ([Layout of the partial openings](#layout-of-the-partial-openings)); the
  regenerated schedule comparison measures the resulting witness length.
  At the terminal the clear payload is exactly `(B - 1) s` base-field
  elements. Today that payload is `(B - 1) d_A` elements: 2,048 to 3,072
  bytes on the 15 L2 terminals of fp32 and 2,048 to 2,560 bytes on the 18
  L2 terminals of fp64, with `d_A` of 128 and 64
  (`d_width_census.py --summary`, from `e_field_elems` times the
  base-field element size). The five Linf terminals of fp32 send 2,048 to
  29,184 bytes. A smaller `s` also means the challenge family of the
  smaller dimension, which is why the planner decides.
- **No tensor factor.** The modeled mean energy of a recursive witness
  drops by the factor `k / (2k - 1)` where the model applied the tensor
  transform to it before, and only there. That is the case at step 2 for
  a witness that a packing fold consumes, because the base model applies
  the transform to every recursive witness on the extension profiles; and
  at steps 4 to 6 for a witness whose consumer changes from
  `EvaluationTrace` to packing. A root source, a setup-prefix source, and
  a precommitted source never had the factor and do not change. The
  factor holds for fixed logical moments, geometry, and challenge
  configuration, and before the model rounds; see
  [Source encoding](#source-encoding).
- **The width effect of part 1** on later levels, as before.

Because fp128 pays no opening reduction and has no tensor encoding, this spec
expects its proof bytes to stay equal; see
[Removing `EvaluationTrace` and the extension opening reduction](#removing-evaluationtrace-and-the-extension-opening-reduction).
The benchmark rule above includes the fp128 cases, and the step 6
comparison lists every fp128 row whose bytes change.

**Prover and verifier work for the later steps.** The extension opening
reduction is a sum-check over the whole source witness with
`opening_vars - log2(k)` rounds, preceded by a tensor packing pass over the
witness. Both disappear on the extension profiles. A reduced-evaluation
packing fold adds, per group, the kernel of each challenge at dimension
`s` and `k` tensor terms for the `z_hat` weight. Steps 4, 5, and 6 run
the benchmark under the same benchmark rule and the same decision rule.

### Risks

- **The soundness argument has had no independent adversarial review.**
  The automated reviews of this spec checked the honest-execution algebra,
  the code references, and the evaluation plan, and declined to assess
  soundness. A maintainer with responsibility for protocol security MUST
  review the argument before the status moves to `approved`. That
  pre-approval review is the authoritative one. It records a conclusion on
  each statement of the list below, together with the commit of this spec
  that it read. The implementation PRs do not repeat it. Their reviewers
  check that the code conforms to the reviewed spec, and any later change
  to this spec reopens the statements that the change touches.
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
  with `k > 1`. The comparison evidence is the check, and no step proceeds
  on a regression without a maintainer decision.
- **No part has a security review.** Five automated reviews have read
  all five parts. The first four returned `revise` and the fifth returned
  `approve` under `specs/SPEC_REVIEW.md`
  ([Verification status](#verification-status)). Each rederived the
  honest-execution algebra, and none searched for attacks. The automated
  approval says the design is specified completely enough to implement.
  It does not certify any security claim. The security review of the
  statements below, by a maintainer on a named commit, is outstanding,
  and the status of this spec stays `proposed` until it is done. Of the algebra of the
  restored parts, the Python model covers the reduced consistency row
  only.
- **`k = 1` equivalence is an expectation.** This spec expects a packing
  fold with `s = d_A` to cost what an `EvaluationTrace` fold costs on
  fp128, in bytes and in prover time. Nobody has measured it. The fp128
  cases of the benchmark rule in [Performance](#performance) measure the
  time, and the step 6 catalog comparison measures the bytes. The two
  have different thresholds, as that section tabulates: a benchmark
  median needs a decision above 3 percent, and a catalog row whose
  planner bytes grow at all needs one. If either rule is triggered, step
  6 waits for the maintainer decision.
- **The L2 shells differ from the production shells.** At dimension 64 the
  certified L2 family is the shell `(31, 11)` and the Linf family is
  `(31, 10)`. Code that derives the family from the dimension alone picks
  the wrong one on one of the two routes. Today the packing geometry
  stores the production configuration, and several readers take it from
  there. The single resolver of Invariant 8, the geometry without a
  configuration, and the tests at `s = 64`, `d_A = 128` through every
  boundary are the defense.
- **The response model is calibrated on today's routes.** The 3 percent
  source envelope of the selective L2 spec was fitted to
  `EvaluationTrace` folds with a tensor-encoded source. A packing fold on
  the L2 route reads a canonical source at a different challenge
  dimension. [Source encoding](#source-encoding) requires a diagnostic
  re-run after steps 4, 5, and 6, on the benchmark cases and on forced
  schedules that reach every required group, and gives its decision
  rule. That envelope is a bound on source energy. It is a different
  number from the 3 percent benchmark threshold of
  [Performance](#performance), which is about medians of time, memory,
  and serialized length.
- **The corrected source moments change schedules at step 2.** The base
  model applies the tensor factor to every recursive witness on the
  extension profiles, including one that a packing fold consumes. Step 2
  stops that. The modeled energy of those witnesses drops, and the
  planner may select other geometry. The step-2 comparison shows the
  result together with the collapse, and the diagnostics of step 4 are
  the first measurement on the L2 route.
- **Terminal completeness rests on a premise about single challenges.**
  The verifier inverts the last terminal challenge and rejects a proof
  whose last challenge is not a unit. The honest prover does not test for
  that and does not retry. Statement 19 below asks the review to confirm
  that no permitted family contains a non-unit.
- **Prover cost of reduced packing.** The reduced mode's prover builds a
  dense extension-field weight table. The `z_hat` weight of a packing fold
  has `k` terms where the evaluation-trace weight has one ring multiplier.
  The benchmark decides.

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
11. *Reduced consistency row.* The reduced difference `R^red` is fixed
    before `alpha`, its degree bound `s - 1` holds, the existing
    `RingSwitchAlpha` entry covers it, and the reduced-evaluation spec's
    argument applies to a row whose multipliers are `c_i` and
    `iota(lambda*_(x,a))`.
12. *L2 route.* The operator-norm identity carries the L2 fold argument to
    a packing fold, for `s = d_A` and for `s < d_A`, with each filtered
    family taken as a subset of its own certified parent shell: `(31, 11)`
    at dimension 64 and `(31, 0)` at dimension 128.
13. *Terminal.* The clear checks 2 to 4 give the extraction equations and
    the collapse argument without a ring switch. Check 2 is on the raw
    digit response, `A z = sum_i c_i(X^rho) t_i`, and the recomposition
    `G z` enters check 3 only.
14. *Removal.* No statement of the protocol's security argument depends on
    `EvaluationTrace`, the tensor encoding, or the extension opening
    reduction once every fold and the terminal use packing.
15. *Actual challenge families.* For the L2 shells actually selected,
    including the D64 shell `(31, 11)`, the unit-difference premise holds
    and the certificate's sampling premise holds: the sampler draws
    uniformly from the filtered set and the guaranteed set size is the
    certified exponent. Both hold in ordinary replay and in checked-advice
    replay, which use the same resolved family.
16. *Terminal recovery.* The last challenge is checked to be a unit before
    either recovery. The last `t` block is recovered in the A ring with
    the embedded challenge `c_(B-1)(X^rho)`, and the last `e` block in `S`
    with `c_(B-1)`. Each recovered block is bound by its own digest: the
    `t` digest that the predecessor fold absorbed and the `e` digest of
    the terminal. The digest-collision term of
    [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md)
    covers both and is inherited unchanged.
17. *L2 parameter consistency.* For one L2 packing fold or terminal, the
    physical response norm that the verifier enforces, the selected
    challenge policy, the collision bound, the identity of the A matrix
    and its SIS table key, and the set size in the grinding plan all
    describe the same route and the same dimensions, as the table in
    [L2 route for packing folds](#l2-route-for-packing-folds) assigns
    them. L2 eligibility is enforced on the whole opening occurrence at
    candidate proposal, schedule validation, artifact audit, grinding,
    and verification, and in guided reconstruction. A guide's waiver of
    the rank rule cannot waive the one-group, one-claim, one-chunk,
    level, basis, or certified-family condition.
18. *Transition and removal.* At every step from 2 to 5, each consumer
    that the step permits reads the source representation that its
    predecessor bound: a tensor source for the recursive witness that an
    `EvaluationTrace` fold or terminal with `k > 1` consumes, a canonical
    source otherwise. The exception inside an `EvaluationTrace` fold is
    its setup-prefix group: a setup prefix is a standalone commitment to
    a canonical source, and the fold reads it as canonical while it reads
    its recursive witness as a tensor source. The authenticated schedule
    determines the terminal's opening method and challenge domain
    uniquely, through the descriptor bytes of
    [Packing terminal](#packing-terminal).
19. *Terminal completeness.* An honest packing terminal is accepted only
    if the verifier can invert the last challenge, `c_(B-1)` in `S` and
    `c_(B-1)(X^rho)` in the A ring. This is a premise about one
    challenge. It is distinct from the unit-difference premise of
    statements 12 and 15, which is about the difference of two. The
    review confirms that every single challenge of each permitted family
    is a unit in both rings: the production shell of each admitted `s` on
    the Linf route, and the filtered shells `(31, 11)` at dimension 64
    and `(31, 0)` at dimension 128 on the L2 route. It also confirms the
    behavior that [Packing terminal](#packing-terminal) specifies when
    the filtered pool runs out: a failed nonce attempt for the prover and
    a rejection for the verifier, with no unfiltered draw on either side.
20. *Source representation by group.* For each kind of consumer the
    representation it reads is the one its authenticated predecessor
    bound, and schedule validation leaves no other choice:
    the recursive witness group of an `EvaluationTrace` fold with
    `k > 1` reads a tensor source; the recursive witness group of a
    packing fold reads a canonical source; a setup-prefix group reads a
    canonical source under either method; a precommitted group at the
    root reads a canonical source; and the terminal reads a tensor source
    exactly when its authenticated method is `EvaluationTrace` and
    `k > 1`. After step 6 every one of them reads a canonical source.

Statement 9 stands as written: the review either justifies the debit of
the new site in the complete tree or raises the target. A completed proof
of the statements is not expected before the review; the list states the
premises the review has to confirm.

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
  `2947023aa`) approved an earlier version of this spec against
  [`SPEC_REVIEW.md`](SPEC_REVIEW.md) with ambiguity 2.8 percent and no
  blocker or major finding. That version contained the collapse and the
  wider admission only, and listed reduced evaluation, the L2 route, the
  terminal, and the removal as non-goals. Its scope excluded a search for
  attacks. The maintainer security review under [Risks](#risks) is still
  required.
- Checked with `opening_method_census.py` on `main` at `72d0519a4`: the
  opening-reduction and collapse bytes in [Performance](#performance), and
  the grinding entry counts. In historical mode the script also joins
  every catalog row to its `.aks` row and checks, on every row: the
  artifact's `protocol_epoch`; the level count, and each level's witness
  lengths, chunk count, and group count against the artifact; the
  per-level `eor=` value against its formula on the level's aggregate
  opening; the source encoding against the consumer rule; the level
  policy; the cutover field; and the chain of witness lengths. Its
  transition and final modes have self-test fixtures only, because no
  catalog of those steps exists yet.
- Checked with `d_width_census.py --summary` on the same commit: the
  per-fold D width ratios, the terminal payload ranges by profile and
  route, and that all 126 terminals have one inner digit.
- Checked with `removal_inventory.py` on the same commit: the file list
  and line counts under
  [Removing `EvaluationTrace` and the extension opening reduction](#removing-evaluationtrace-and-the-extension-opening-reduction),
  over every tracked Rust file of the repository. On that commit
  `--check-removed` fails, as it must before step 6.
- A later automated review (`gpt-6.3-astra`, high effort, on
  `5892a3e52`) read all five parts and returned `revise` with two
  blockers, eight major findings, and two minor ones. It rederived the
  honest-execution algebra and found no error in the collapse, the scalar
  opening row, the consistency quotient, or the reduced consistency row,
  and one error in the terminal's A equation. It reproduced both census
  outputs. It did not search for attacks. The revision at `6afc70e8b`
  answered its findings.
- A further automated review (`gpt-6.3-astra`, high effort, on
  `6afc70e8b`) read all five parts and returned `revise` with eight major
  findings and two minor ones, no blocker, and ambiguity 13.0 percent. It
  asked for no part to be removed. It rederived the honest-execution
  algebra of the five relations and found no error, and it reproduced the
  six checked-in outputs. It did not search for attacks. Its findings
  concern the route resolver, the L2 candidate rule, the reduced-packing
  code sites and suffix, the source moments, the catalog checks, the
  binary verifier view, the diagnostics, the terminal's challenge views
  and completeness, two statements of cost, and the scope of the removal
  check. The revision at `362949827` answered them.
- A third full-scope automated review (`gpt-6.3-astra`, high effort, on
  `362949827`) returned `revise` with one blocker, five major findings,
  and three minor ones, and ambiguity 8.1 percent. It asked for no part
  to be removed. It rederived the honest-execution algebra and found no
  error, and it reproduced the six checked-in outputs byte for byte. It
  did not search for attacks. Its findings concern L2 eligibility at a
  fold with a setup prefix, the seeds and the justification of the L2
  comparator, the dimensions of the checked-in L2 folds, the rounding
  order of the source moments, the census's reading of the artifact's
  methods, the benchmark statistic for peak memory and proof length, two
  existing tests that the steps change, the diagnostics threshold, and
  two statements of status. The revision at `8f7980962` answered them.
- A fourth full-scope automated review (`gpt-6.3-astra`, high effort, on
  `8f7980962`) returned `revise` with one major finding and five minor
  ones, and ambiguity 2.7 percent. It asked for no part to be removed and
  judged all nine findings of the third review closed. It rederived the
  honest-execution algebra and found no error, and it reproduced the
  nine checked-in outputs byte for byte. It did not search for attacks.
  Its major finding is that the census did not read the polynomial count
  of a level's own witness group. Its minor findings concern a test
  geometry that no admitted fold has, the description of the benchmark
  evidence script, the scope of the comparison of the source moments
  with `main`, the wording of Alternative 2, and three more existing
  tests that the steps change. The revision at `c6e4926fd` answered
  them.
- A fifth full-scope automated review (`gpt-6.3-astra`, high effort, on
  `c6e4926fd`) returned `approve` with ambiguity 1.25 percent, every hard
  gate of `specs/SPEC_REVIEW.md` passing, and no blocker or major
  finding. It judged all six findings of the fourth review closed,
  rederived the honest-execution algebra of all five parts without
  finding an error, and reproduced the checked-in outputs. It did not
  search for attacks and does not replace the maintainer security
  review. Its four minor findings concern the tests of the old admission
  predicate that step 3 changes, the challenge-hook test after step 6,
  the `k = 1` transcript test, and the physical effect of a shorter
  partial opening. This revision applies them.
- Checked for this revision, with `opening_method_census.py` on `main`
  at `72d0519a4`: every policy record of the 126 catalog rows equals its
  artifact group in method, subring dimension, A-ring dimension, and
  route, every level in relation mode and source encoding, and every
  terminal in A-ring dimension and route; every L2 fold opens one group;
  and the L2 A matrices by profile, kind, and dimension
  (`--l2-dimensions`). The summary and the grinding-entry output did not
  change.
- Checked for this revision: the census took the claim count of a
  level's own witness group as one without reading the serialized count.
  It therefore could not show the one-polynomial condition of the
  occurrence rule. The census now reads every group's serialized count,
  requires a recursive witness group to be a singleton, and has
  rejecting fixtures for a sole two-polynomial L2 witness at an
  `EvaluationTrace` fold and at a packing fold, in step-5
  `--packing-only` mode and in final mode. Its three earlier outputs on
  `main` at `72d0519a4` did not change, and `--witness-polynomials`
  adds the count of witness groups by polynomial count.
- Checked for this revision, with `response_model_rules.py`: the two
  rounding orders of the source moments, the recovery of the modeled
  energy from the frozen cap, and the integer envelope decision
  ([Source encoding](#source-encoding)).
- Checked for this revision, with `benchmark_statistic_check.py` on the
  same commit: the combined benchmark summary reports the maximum of the
  peak RSS and the proof length of the first run, and retains no per-run
  proof length ([Performance](#performance)).
- Checked by reading code on `main` at `72d0519a4`, for this revision:
  the five callers of `append_selective_l2_candidates` and the seeds each
  passes; that the function attaches every setup prefix of the level
  search to an L2 slice; that the audit's traversal replays a recursive
  witness with one claim next to a separate setup-prefix group; the
  one-group check of the prover's L2 grinding; that `policy_of` pairs
  `recursive_setup_planning` with a setup search that admits an
  offloaded edge at levels 0 and 1 only; the independent L2 enumeration
  in `candidate/recursive/oracle.rs`; `guided_opening` and the two
  guide-matching functions; that `TerminalFoldParams::try_from_expanded_group`
  rejects an L2 group; `round_moment_up`, `from_components`, and the
  place where `next_source_moment` applies the tensor transform;
  `combine_case_run_summaries`; the tests of
  [Acceptance Criteria](#acceptance-criteria) that steps 2 and 4 change,
  with the five test functions of the migration table; and
  the header comment and the fields of the binary verifier view.
- Checked by reading code on `main` at `72d0519a4`, for this revision:
  every reader of the packing geometry's challenge configuration
  (`crates/akita-types/src/proof/fold_challenges.rs`,
  `proof/ring_relation.rs`, the planner's `candidate/opening.rs`) and
  `validate_schedule_challenge_hooks`; `append_selective_l2_candidates`,
  three of its five call sites, and the terminal's L2 adoption in
  `suffix_dp/terminal.rs`; the audit's replay of an L2 matrix from the
  frozen cap; the SIS coverage rule and its round-up; the three
  CPU-backend sites and the two planner sites that exclude reduced
  packing; `next_source_moment`, `tensor_packed_moments`, and the
  dimension passed to `response_linf_cap`; the parent-observable key;
  the binary verifier view's header and its postcard row encoding; the
  terminal grinding search, its preview, and its diagnostics event;
  `LastBlockRecovery`; `uses_tensor_source`; and the Rust consumers of
  the removed names under `fuzz/` and `profile/`.
- Checked by reading code on `main` at `72d0519a4`, for the restored
  parts: the reduced-evaluation eligibility and the places that reject it
  for packing; the ring-switch grinding entry; `FoldChallengeFamily::new`
  and the operator-norm policies; the terminal's parameters, order, and
  clear checks; the source-encoding rule and the tensor factor of the
  response model.
- Checked by reading code on the same commit, for this revision: the two
  D64 shells and the two operator-norm policies
  (`crates/akita-challenges/src/config.rs`); the builders that enforce the
  production family on a packing group; the fields of `TerminalFoldParams`
  and the order of its descriptor bytes; that the terminal's A rows
  multiply the raw response and that one `LastBlockRecovery` serves the
  `e` block and the `t` rows today
  (`crates/akita-verifier/src/terminal/direct.rs`); the L1 fallback in the
  threshold lookup of `crates/akita-schedules/src/candidate.rs`; the
  version constants and the five versioned tags; the grinding entries of
  `append_eor`; the `FoldSite` stages in use; and the points absorbed at
  `GroupPoint` and `TerminalPoint`.
- Checked numerically with the Python model, for the reduced consistency
  row: the residue kernels of the basis elements, the weights `C_d(j)` and
  their factorization into a power of `alpha` and a table entry, the
  weight `W_z^red` against its definition, the row itself with no quotient
  term, and the kernel of the embedded challenge at stride `rho`.
- Not checked numerically: the terminal identities. They are derived by
  hand in this spec. No checked-in script covers the terminal with more
  than one inner digit; the step 5 tests do.
- Not measured: prover time, verifier time, and memory for any part; the
  nonce bytes of the removed opening-reduction entries; the response
  energy of a packing fold on the L2 route; the effect of the corrected
  source moments, and of the rounding order of an `EvaluationTrace`
  consumer, on the step-2 catalog.
- Not established: which of the two L2 comparators of
  [Alternatives Considered](#alternatives-considered) admits more
  candidates, and whether a packing fold with `s = d_A` keeps the L2
  candidates of the `EvaluationTrace` fold it replaces. No script
  enumerates the planner's candidates; the step comparisons report the
  selected routes per row.
- Not checked: that every single challenge of each permitted family is a
  unit (statement 19 of [Risks](#risks)); and whether the planner can
  build a forced L2 packing schedule at each required pair of
  [Source encoding](#source-encoding) on each profile. The generated L2
  SIS table has rows at ring dimensions 32 to 512 on all three profiles,
  which is necessary and not sufficient. Where the planner cannot, the
  diagnostics rule requires a maintainer decision.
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
`log2(rho)` coordinates. `w` is the basis weight of the opening occurrence,
and the occurrence fixes it. At the root fold it is the weight of the
`BasisMode` that the caller passes to the opening call, `Lagrange` or
`Monomial`, one mode for all claims of the call. At every recursive fold
and at the terminal it is the Lagrange weight (`BasisMode::Lagrange`),
because the claims there are evaluations of the recursive witness at a
sum-check point. The schedule stores no basis. For every claim the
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
homomorphism, which makes `S` a vector space over `E`.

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
that group's value. Because the sum is still `E`-bilinear in the
branch coefficients, one collapse serves the whole fold.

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

Since both `s` and `d_D` are powers of two, one divides the other, `slots` and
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
the interpolation. A party that builds the tail vectors `omega_r`
directly computes `k s` entries, each a sum of `2k - 1` terms, which is
`O(k^2 s)` field operations; this spec specifies no cheaper construction.
When `slots > 1` the
partial-opening part of the consistency term has `slots` tensor terms,
because a block's index is split between the D source unit and the slot
inside a D ring element.

*Lane accumulation.* Several of these terms address the same physical
lane of the Stage 2 witness. The `k` terms of the `z_hat` weight cover the
same `z_hat` coordinates, and with `slots > 1` the `slots` terms of the
partial-opening weight cover the same D ring elements. The prover's
prepared linear terms assume one support segment per lane today:
`PreparedPackingLaneMap::add_segment` rejects a second segment on a lane,
and `PreparedProverLinearTerms::merge` rejects packing maps that overlap
(`crates/akita-cpu-backend/src/opaque/sumcheck/relation_range_image/evaluation_trace.rs`).
The Stage 2 implementation MUST add every contribution to a physical lane
into that lane's weight. It MUST NOT keep one contribution and drop the
others, and it MUST NOT reject the overlap. A differential test compares
the prepared Stage 2 weights with the dense weights of the reference model,
lane by lane, on a fold with `k = 4`, `rho > 1`, and `slots > 1` together.
The three conditions are not independent. `slots > 1` means `d_D > s`,
and `d_A >= d_D`
(`CommitmentRingDims::validate_role_projection`,
`crates/akita-params/src/layout/ring_dims.rs`), hence `rho > 1`: no
admitted fold has `slots > 1` alone. Under the step-2 admission
`k s | d_A`, `k = 4` forces `rho >= 4`. The test therefore isolates each
contribution with paired controls and does not ask for each condition
alone:

| `k` | `s` | `d_A` | `d_D` | What it isolates | From |
|---|---|---|---|---|---|
| 4 | 64 | 256 | 256 | all three conditions | step 2 |
| 4 | 64 | 256 | 64 | the same fold with `slots = 1`: against the row above, the slot accumulation | step 2 |
| 1 | 64 | 128 | 64 | the stride alone (`rho = 2`, `slots = 1`) | step 2 |
| 4 | 64 | 64 | 64 | the extension degree alone (`rho = slots = 1`) | step 3 |
| 1 | 64 | 128 | 128 | slot accumulation without the collapse | step 3 |

Each step runs every row that its admission rule permits.

#### Packing under reduced evaluation

Reduced evaluation
([`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md))
replaces the private quotient of a physical row by public weights. For a
public multiplier `A` and a private `W` in a ring `K[X]/(X^d + 1)`,

```text
(A W mod (X^d + 1))(alpha) = sum_(j<d) kappa_(A,alpha)(j) w_j,
kappa_(A,alpha)(j)         = (A X^j mod (X^d + 1))(alpha).
```

`kappa` is the *residue kernel* of `A` at native dimension `d`. Today the
mode requires `EvaluationTrace`, because the evaluation-trace consistency
row is the only consistency row with a reduced form: the verifier builds it
from the ring-valued opening multiplier, which a packing group does not
have (`crates/akita-verifier/src/relation/mod.rs`). This section gives the
packing consistency row its reduced form.

The A, B, D, F, and H rows of a packing fold need nothing new. They are the
rows of an evaluation-trace fold. The embedded challenge `c_i(X^rho)` is
an ordinary element of the A ring, and the existing kernel at dimension
`d_A` therefore applies to it.

Write `kappa^S` for the residue kernel at native dimension `s` in the
variable `Y`, and for a monomial write

```text
mu(t) = (Y^t mod (Y^s + 1))(alpha) = alpha^t          for 0 <= t < s,
                                     -alpha^(t - s)   for s <= t < 2s.
```

The consistency identity of [Consistency and the quotient](#consistency-and-the-quotient)
holds in `S`:

```text
sum_(x,a) iota(lambda*_(x,a)) Z_(x,a) = sum_i c_i e_i.
```

Under `ReducedEvaluation` the fold has no packing quotient `Q`. Its
consistency row is the evaluation at `alpha` of the reduced difference of
the two sides:

```text
  sum_(i,j,l)     kappa^S_(c_i,alpha)(j) G_open[l] e_hat_(i,j,l)
- sum_(x,a,j,l)   W_z^red(x, a, j)       G_z[l]    z_hat_(x,a,j,l)
= 0,

W_z^red(x, a, j) = kappa^S_(iota(lambda*_(x,a)), alpha)(j).
```

It enters Stage 2 with the group's existing consistency coefficient and the
signs of the quotient-lift row.

*The partial-opening weight.* `kappa^S_(c_i,alpha)` is the residue kernel of
the sparse challenge `c_i` at dimension `s`. The verifier evaluates its
multilinear extension over a partial-opening window with the kernel routine
it uses today for the challenge multipliers of the A rows, called with
native dimension `s` and the window's equality weights. A reduced packing
fold therefore needs two kernels per challenge, one at dimension `s` for
`c_i(Y)` and one at dimension `d_A` for `c_i(X^rho)`, where a quotient-lift
packing fold needs the two evaluations `c_i(alpha)` and `c_i(alpha^rho)`.
The two kernels are related by
`kappa_(c_i(X^rho),alpha)(a + rho j) = alpha^a kappa^S_(c_i,alpha^rho)(j)`,
and an implementation MAY use that.

*The `z_hat` weight.* The multiplier `iota(lambda*_(x,a))` is a combination
of the fixed elements `iota(theta_b)`, each with at most two nonzero
coefficients. Define

```text
Theta_0(j) = alpha^j,
Theta_b(j) = mu(b m + j) - mu(s - b m + j)     for 1 <= b < k,
```

the residue kernel of `iota(theta_b)`. Since the map
`x -> sum_b x_b Theta_b(j)` is `K`-linear on `E` for every `j`, the
derivation of [Ring switch and Stage 2 terms](#ring-switch-and-stage-2-terms)
applies with `theta_b(alpha)` replaced by `Theta_b(j)`:

```text
W_z^red(x, a, j) = sum_(d<k) C_d(j) w(sigma^d(r_M), x) w(sigma^d(r_pack), a),
C_d(j)   = sum_(r<k) psi_(d+r)(j) sigma^(d+r)(kappa_r),
psi_d(j) = sum_(b<k) Theta_b(j) sigma^d(theta*_b).
```

The quotient-lift weight is the special case in which nothing wraps:
`Theta_b(j) = theta_b(alpha) alpha^j` gives `W_z(x, a) alpha^j`. For `k = 1`
the multiplier is a constant of `K`, nothing wraps, and
`W_z^red(x, a, j) = w(r_M, x) w(r_pack, a) alpha^j`.

Every index shift in `Theta_b` is a multiple of `m = s / (2k)`. Write
`j = j_lo + m j_hi` with `j_lo < m` and `j_hi < 2k`. Then
`C_d(j) = alpha^(j_lo) Gamma_d[j_hi]` with a dense vector `Gamma_d` of length
`2k`, and the multilinear extension of `C_d` over a window is the product of
a power sequence over the low `log2(m)` index bits and a dense vector of
length `2k` over the high bits. The weight is a sum of `k` terms of tensor
form, as in the quotient-lift mode; the difference is that the factor over
`j` is `C_d(j)` per term and no longer the shared `alpha^j`.

*Ring switch.* Let `R^red` in `S` be the difference of the two sides of the
consistency identity, formed from the committed digits, as the
representative of degree below `s`. Every digit is bound by the next
witness commitment before `alpha` is drawn. The row states
`R^red(alpha) = 0`. If `R^red` is not zero this holds with probability at
most `(s - 1)/|E|`. The existing `RingSwitchAlpha` grinding entry prices
`2 d_max - 1` for the largest native dimension `d_max` of the fold
(`crates/akita-params/src/transcript_grinding/plan.rs`), and `s <= d_A`. The
entry therefore covers the row without change.

*Witness and layout.* A reduced-evaluation packing fold has the witness
`[Z | E | T]` per (chunk, group), with the partial openings laid out as in
[Layout of the partial openings](#layout-of-the-partial-openings), and no
quotient segment: `RelationQuotientLayout::ReducedEvaluation` has no rows,
and the packing consistency row is one of the rows that lose their quotient.
The scalar opening row is unchanged. It is a field claim and has no
quotient in either mode.

*Eligibility.* The conditions of the reduced-evaluation spec stay, with the
condition "opening method is `EvaluationTrace`" removed: level 2 or later,
a single chunk, no incoming setup prefix, and only setup-direct child
edges. `candidate_modes` (`crates/akita-params/src/ring_relation_mode.rs`)
offers `ReducedEvaluation` for a packing fold under those conditions, and
the one-way suffix rule is unchanged.

*Code that rejects the combination today.* Nine places reject a
reduced-evaluation packing fold or leave it out of the search, and step 4
changes each of them. Each has a test that fails at the base commit and
passes after the step:

| Place | What it does today |
|---|---|
| `validate_structure`, `crates/akita-params/src/schedule.rs` | rejects the schedule |
| `candidate_modes`, `crates/akita-params/src/ring_relation_mode.rs` | does not offer the mode |
| the reduced branch of `crates/akita-verifier/src/relation/mod.rs` | "reduced relation requires ring-multiplier openings" |
| `validate_coefficient_packing_group`, `crates/akita-types/src/proof/coefficient_packing_relation.rs` | "coefficient packing requires a quotient-lift witness layout" |
| `crates/akita-planner/src/schedule_params/relation_transition.rs` | "reduced-evaluation suffix requires a single-chunk direct EvaluationTrace fold after the required packing prefix" |
| `crates/akita-cpu-backend/src/opaque/relation_weights/compiler.rs` | "reduced relation requires a quotient-free evaluation-trace layout" |
| `crates/akita-cpu-backend/src/opaque/relation_weights/stage2.rs` | "reduced relation mode contains packing opening points" |
| `crates/akita-cpu-backend/src/opaque/relation_weights/reduced_dense.rs` | "reduced relation requires evaluation-trace openings" |
| `opening_work_domain`, `crates/akita-planner/src/schedule_params/suffix_dp/candidates.rs` | gives the reduced suffix an empty packing domain |

*Integration points.* These places reject nothing today. They build the
reduced row from the ring-valued opening multiplier, and step 4 gives each
of them the packing form of the row:
`crates/akita-types/src/proof/compression_relation_weights/reduced.rs`;
`crates/akita-verifier/src/setup_contribution/structured_reduced.rs`; and
`crates/akita-prover/src/protocol/prove/fold/mod.rs`. The three CPU-backend
files of the table also build the row once they stop rejecting: the
compiler accepts the reduced layout for a packing group, `stage2.rs`
passes packing opening points to the dense builder, and
`reduced_dense.rs` builds `kappa^S_(c_i,alpha)` and `W_z^red` for an
`OpeningFamily::SubringCoefficientPacking` group.

*The reduced suffix keeps packing.* Today the planner's packing domain is
empty in `ReducedEvaluationSuffix`, and the base commit rejects every
reduced-evaluation packing fold, the first one included. If step 4
changed only the admission of the first reduced fold, a schedule could
enter reduced evaluation with one packing fold and never use packing
again. From step 4
the packing domain of a state does not depend on the relation phase: in
`ReducedEvaluationSuffix` it is the constrained opening when a guide fixes
one, and `coefficient_packing_domain(k, dimensions)` otherwise, as in
`QuotientPrefix`. The eligible packing candidates therefore stay
available at every later level of the suffix, and two or more consecutive
reduced-evaluation packing folds are a normal schedule. While
`EvaluationTrace` exists (steps 4 and 5) both methods are available at
every level of the suffix, in either order.

*Purpose of packing work.* Through step 4 packing work has the purpose
`FoldOnly`, because the terminal is an `EvaluationTrace` terminal. From
step 5 packing work at a state has the purpose `TerminalAndFold` when
`state_allows_terminal_seed` holds for it and `FoldOnly` otherwise, the
rule that `EvaluationTrace` work follows today, in unconstrained search
and in guided search. `derive_recursive_candidate_views`
(`candidate/recursive/views.rs`) and `derive_terminal_candidates` accept a
packing opening from step 5, and a guide's terminal is rebuilt from its
`opening_method` and not as an `EvaluationTrace` opening at `d_A`.

*Forced schedules.* The catalog need not select any of these routes, so
the tests force them. A test-only constraint fixes the opening method and
the relation mode of each level, and the planner builds the schedule
under it with its production candidate construction. The required
schedules, and what each test checks, are in
[Acceptance Criteria](#acceptance-criteria).

*Catalog convention.* The catalog report prints `quotient=0` for a
reduced-evaluation packing group, because the fold has no quotient, and
`quotient=s` for a quotient-lift one. `partial=s` in both. The report has
no field for the quotient width a reduced fold would have had under
quotient lift. See [Catalog report](#catalog-report).

#### L2 route for packing folds

The packing spec proves that multiplication by the embedded challenge
`c(X^rho)` on the A ring is, after a coefficient permutation, a direct sum
of `rho` copies of multiplication by `c(Y)` on `S`. Its L2 operator norm
is therefore the operator norm of `c` at dimension `s`. It forbids using that to
select an L2 route. This spec lifts the restriction.

A packing group MAY use the selective L2 A route when all of the following
hold:

- the opening occurrence is L2-eligible, as *The occurrence rule* below
  defines it: the fold is at level 3 or later, it opens exactly one group,
  that group has one polynomial, the fold has one chunk and no incoming
  setup prefix, and its fold basis is at least 8;
- `selective_l2_challenge_config(s)` returns a configuration and
  `selective_l2_operator_norm_rejection(s, config)` returns a policy for
  it (`crates/akita-challenges/src/config.rs`). Today that means `s` is 64
  or 128;
- the planner's candidate rule below admits it. The rule states, for a
  packing fold, the two selection rules of
  [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the L2 rank is strictly smaller than a Linf comparator rank, and the
  planner builds L2 candidates only from seeds;
- the norm proof shape is valid for the physical response.

The same rule applies to the packing terminal. The planner derives the
terminal's L2 matrix with `selective_l2_inner_matrix` too, under the same
conditions and with the norm proof shape of a response that is checked in
the clear.

*The occurrence rule.* L2 eligibility is a property of the whole opening
occurrence of a fold, and not of its witness group alone. A fold is
L2-eligible when its level is at least 3, it opens exactly one group, that
group has one polynomial, the fold has one chunk and no incoming setup
prefix, and its fold basis is at least 8. A fold that opens a setup prefix
or a precommitted group next to its witness is not eligible, whatever its
witness group is. The polynomial count is the serialized count of the
group. A recursive fold's witness group has one polynomial: the witness
is the previous level's output, and the audit's traversal
(`visit_schedule_groups`, `crates/akita-schedules/src/traversal.rs`)
replays it with one claim and reads the serialized count at the root
only. A root witness group can hold several polynomials. In the
checked-in catalog 27 root witness groups have two polynomials, 7 have
four, and every recursive witness group has one
(`opening_method_census.py --witness-polynomials`, checked in as
`witness-polynomials-72d0519a4.txt`). The terminal opens one group with
one polynomial and one chunk by construction (`terminal_direct_suffix_cost`,
`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`, rejects
every other terminal). It is eligible when its level, which is the number
of nonterminal levels, is at least 3 and its fold basis is at least 8.

This is the restriction of every L2 fold that `main` can prove. `main`
states it in three places that do not agree on a setup prefix:

- `selective_l2_inner_matrix` (`crates/akita-schedules/src/candidate.rs`)
  requires level 3 or later, one claim, one chunk, and fold basis at
  least 8. Its callers pass the claim count of the witness group alone.
  `append_selective_l2_candidates` passes `num_claims: 1` and afterwards
  attaches every setup prefix of the level search to the L2 slice.
- The audit's traversal (`crates/akita-schedules/src/traversal.rs`) visits
  the setup prefix of a recursive fold as a separate group and replays the
  witness group with one claim.
- The prover's L2 grinding accepts one group only
  (`crates/akita-prover/src/protocol/fold_grind.rs`: "L2 fold grinding
  requires one scalar group").

On `main` the planner and the audit therefore accept an L2 fold with a
setup prefix at level 3 or later, and the prover rejects it. No policy
that `policy_of` (`crates/akita-config/src/lib.rs`) builds reaches that
case. A setup-prefixed fold follows an offloaded edge. With
`recursive_setup_planning` set, `policy_of` selects
`RecursiveSetupSearchPolicy::RootAndFirstChildV1`, which admits an
offloaded edge at levels 0 and 1 only
(`crates/akita-schedules/src/runtime.rs`). A prefixed fold is then at
level 1 or 2, below the L2 level. Without `recursive_setup_planning` the
search has no offloaded edge. The checked-in catalog agrees:
`opening_method_census.py` requires one group at every L2 record and
passes on every row. The rule therefore removes no candidate that `main`
can prove, for either opening method.

From step 4 the rule is enforced at every boundary, for an
`EvaluationTrace` fold and for a packing fold alike:

| Boundary | Rule from step 4 |
|---|---|
| `SelectiveL2CandidateGeometry` and `selective_l2_inner_matrix` | The geometry gains the field `num_groups`: the number of groups the fold opens, with a setup prefix and every precommitted group counted. `num_claims` becomes the polynomial count of the whole occurrence. The function returns no matrix unless both are 1, next to its existing conditions. A caller that has a prefix or a preceding group passes the true counts and never a constant |
| `append_selective_l2_candidates` | returns no candidate when the level search has an incoming setup prefix; builds L2 slices for the direct topology only and attaches no prefix to them (step 7 of the candidate rule) |
| Guided reconstruction, `crates/akita-planner/src/schedule_params/suffix_dp/candidates.rs` | a guide that names the L2 route at an occurrence that is not L2-eligible is an error. The waiver of the rank rule for a guided L2 candidate waives the rank comparison and nothing else |
| `validate_structure`, `crates/akita-params/src/schedule.rs` | rejects a recursive fold whose witness group has a serialized polynomial count other than one, on either route. Rejects an L2 A route at a fold that is not L2-eligible, by the fold's level index, its group entries with their serialized polynomial counts, its chunk count, and its fold basis, and at a terminal whose level is below 3 or whose fold basis is below 8 |
| The schedule audit, `crates/akita-schedules/src/audit.rs` | passes the fold's group count and the polynomial count of the whole occurrence to `selective_l2_inner_matrix`, and rejects the schedule when the replay returns no matrix |
| L2 grinding, `crates/akita-prover/src/protocol/fold_grind.rs` | unchanged: keeps its one-group check |

`validate_structure` is the schedule's structural check. The schedule
audit, the derivation of the grinding plan
(`crates/akita-params/src/transcript_grinding/plan.rs`), the backend's
admission (`crates/akita-cpu-backend/src/opaque/admission.rs`), and the
runtime's proof-shape derivation (`crates/akita-schedules/src/runtime.rs`)
call it. Each of them therefore rejects a schedule that breaks the rule.

*The challenge family, per route.* The schedule's route resolves the
family, and nothing else does:

| Route | Configuration | Rejection policy | Shell at `s = 64` | Shell at `s = 128` |
|---|---|---|---|---|
| Linf | `SparseChallengeConfig::production_for_ring_dim(s)` | none | `(31, 10)` | `(31, 0)` |
| L2 | `selective_l2_challenge_config(s)` | `selective_l2_operator_norm_rejection(s, config)`, required | `(31, 11)`, threshold 18 | `(31, 0)`, threshold 13 |

A shell `(a, b)` has `a` coefficients in `{1, -1}` and `b` in `{2, -2}`.
The Linf row holds at every production dimension; the L2 row exists at 64
and 128 only. If either L2 lookup returns nothing, the L2 candidate does
not exist. No code path substitutes the production configuration, an
unfiltered family, or a family at another dimension for it.

*One resolver.* Step 4 adds one function to
`crates/akita-challenges/src/fold_draw.rs`, and it is the only code that
turns the table above into a family:

```text
enum PackingChallengeRoute { Linf, L2 }

FoldChallengeFamily::for_packing_route(s, route) -> Result<FoldChallengeFamily>
  Linf: config = SparseChallengeConfig::production_for_ring_dim(s), no rejection
  L2:   config = selective_l2_challenge_config(s),
        rejection = selective_l2_operator_norm_rejection(s, config)
  a lookup that returns nothing is an error; there is no fallback
  result = FoldChallengeFamily::new(SubringCoefficientPacking { s }, s,
                                    config, rejection)
```

`PackingChallengeRoute` has no data. `crates/akita-params` converts an
`InnerCommitSecurityRoute` to it in one place: `Linf(_)` to `Linf` and
`L2 { .. }` to `L2`. The planner's packing candidate carries the same
two-valued route.

The schedule keeps its `fold_challenge_config` field for every group and
for the terminal, because the descriptor and the artifacts bind it. The
field is checked and never trusted: at each boundary below the stored
configuration must equal `for_packing_route(s, route).config()`, and the
family that is used is the resolver's.

`SubringCoefficientPackingGeometry`
(`crates/akita-params/src/layout/subring_packing_geometry.rs`) stores the
production configuration today and hands it to three readers. From step 4
it depends on dimensions only: `try_new(k, d_A, s)` keeps the check that
`s` has a production family, and the `fold_challenge_config` field and
accessor are deleted. A reader that needs a configuration calls the
resolver with the group's route.

Every boundary that reads a packing family changes as follows, and none is
left that derives a family another way:

| Boundary | Today | From step 4 |
|---|---|---|
| `FoldChallengeFamily::new`, `crates/akita-challenges/src/fold_draw.rs` | rejects an operator-norm policy on a packing domain | accepts it; keeps the dimension check `ring_d == s` |
| `validate_level_opening_execution`, `crates/akita-params/src/schedule.rs` | requires the production configuration and the Linf route for a packing group | requires the stored configuration to equal the resolver's for the group's route; rejects every other pairing |
| `fold_challenge_family` on the group parameters, `crates/akita-params/src/layout/params/precommitted.rs` | rejects a packing group on the L2 route | returns the resolver's family for the group's route |
| `TerminalFoldParams::fold_challenge_family`, `crates/akita-params/src/schedule.rs` | builds the family at `d_A` | from step 5, for a packing terminal, returns the resolver's family at `s` ([Packing terminal](#packing-terminal)) |
| The schedule audit, `crates/akita-schedules/src/audit.rs` | validates the configuration and looks up the policy at `d_A` | for a packing group or terminal, compares with the resolver at `s` |
| `validate_schedule_challenge_hooks`, `crates/akita-schedules/src/artifact.rs`, which the `.aks` loader and the verifier-view loader both call | expects the production configuration at `s` for a packing group; treats the terminal as `EvaluationTrace` at `d_A` | expects the resolver's configuration for the group's route; from step 5 reads the terminal's `opening_method` |
| `draw_group_fold_challenges`, `crates/akita-types/src/proof/fold_challenges.rs` | compares the family with the geometry's configuration | takes the family from the group parameters; the comparison with the geometry is deleted |
| `CoefficientPackingChallenges::new`, `crates/akita-types/src/proof/ring_relation.rs` | validates challenge weights against the geometry's configuration | takes the resolved family as an argument and validates against it |
| `PlannerOpeningCandidate::challenge_config`, `crates/akita-planner/src/schedule_params/candidate/opening.rs` | returns the geometry's configuration | returns the resolver's configuration for the candidate's route |
| `guided_opening`, `crates/akita-planner/src/schedule_params/suffix_dp/candidates.rs` | rebuilds a packing opening with the production configuration and compares it with the guide | requires the guide's stored configuration to equal `for_packing_route(s, route).config()` for the guide's own route; returns the packing opening on the Linf route, the request whose Linf candidates are the seeds of the candidate rule |

The prover's grinding preview, its live draw, the verifier's ordinary
replay, and the checked-advice replay all draw through
`FoldDraw::draw_fold_challenges` with the family that
`fold_challenge_family` returns, and therefore need no change of their
own. The grinding plan prices the challenge with
`FoldChallengeFamily::set_bits` of the same family: the entropy of the
shell on the Linf route and the certified exponent on the L2 route.

*Candidate rule.* The planner builds L2 packing candidates in
`append_selective_l2_candidates`
(`crates/akita-planner/src/schedule_params/candidate/recursive.rs`), the
function that builds the L2 candidates of an `EvaluationTrace` fold today.
For a packing request the rule is the one that function applies today,
with `s` in the places the dimension table below assigns to it and with
the occurrence rule above:

1. *When it runs.* It returns no candidate when the policy disables the
   selective L2 response model, when the state has no source moment, when
   there is no seed, when a guide names the Linf route, when the level
   search has an incoming setup prefix, or when
   `for_packing_route(s, L2)` is an error.
2. *Seeds.* A seed is a Linf candidate of the same request. For a packing
   request it is built with the production configuration at `s`, in
   guided and in unguided search. It contributes only its split
   `block_index_bits` and its relation mode, and the seed key is that
   pair. Seeds are visited in the order the caller lists them, and a
   repeated key is skipped. A modeled candidate is one built with the
   state's source moment; the callers also list candidates built without
   one, and those are never seeds. The function has five callers, and
   each keeps the seeds it passes today:

   | Caller | Seeds | Successor |
   |---|---|---|
   | `derive_best_fold_candidates`, `candidate/recursive.rs` | the best modeled Linf candidates | must contract |
   | `derive_fold_candidate_frontier`, `candidate/recursive/frontier.rs` | every modeled Linf candidate under the selection policy `MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6`, and the best modeled ones under every other | must contract |
   | `derive_terminal_candidates`, `candidate/recursive.rs` | quotient lift only: every modeled Linf candidate under that selection policy, and the best modeled ones under every other | need not contract |
   | `derive_recursive_candidate_views`, `candidate/recursive/views.rs`, for its terminal view | the best modeled Linf candidates of the terminal view | need not contract |
   | the same function, for its fold view | the best modeled Linf candidates of the fold view, per relation mode | must contract |

   Under that selection policy `derive_recursive_candidate_views` makes
   no call of its own: it returns the results of
   `derive_terminal_candidates` and `derive_fold_candidates`. Its two
   calls therefore run under the other selection policies only. Step 4
   removes the condition `!is_coefficient_packing()` at the two fold
   callers. Step 5 removes the rejection of a packing opening in
   `derive_terminal_candidates` and in `derive_recursive_candidate_views`.
3. *Cap.* The response cap is
   `source_moment.response_l2_sq_cap(c)` with `c` the
   `challenge_l2_sq_max` of the L2 configuration at `s`, and the source
   moment is the canonical one of a packing consumer
   ([Source encoding](#source-encoding)).
4. *Comparator.* For each seed key the function builds, with
   `candidate_core`, the Linf-priced core at the seed's split, the
   request's chunk count, and the request's digit counts, with the L2
   configuration at `s` as its challenge configuration. The comparator
   rank is the A rank of that core. The core is internal to the planner
   and is never emitted as a schedule. At `s = 64` it could not be one: a
   Linf packing fold carries the production shell `(31, 10)`, and the
   core carries `(31, 11)`. At `s = 128` the two shells are equal and the
   core has the configuration of a Linf candidate; the function still
   uses it for its rank and its slices only. If `candidate_core` returns
   no core, or the core has no slice in the seed's relation mode, the
   comparator is absent and the seed yields no L2 candidate.
5. *L2 matrix.* `selective_l2_inner_matrix` builds the L2 matrix from the
   core's A input width and fold digit count, the group count and the
   polynomial count of the occurrence (both 1), the request's chunk
   count, the fold basis, the cap, and the dimensions of the table below.
   If it returns nothing the seed yields no candidate.
6. *Rank rule.* Without a guide the L2 candidate is kept only if its rank
   is strictly smaller than the comparator rank. With a guide that names
   the L2 route the rank comparison is waived, so that a frozen schedule
   is rebuilt exactly; this is today's behavior. The waiver covers the
   rank comparison only. The occurrence rule, the certified family, the
   SIS coverage, and the norm proof shape hold for a guided candidate
   too.
7. *Outer slices.* The function rebuilds the slices of the core with the
   L2 matrix in place and keeps a slice only if some slice of the
   comparator has the same outer slice count. Every kept slice has the
   direct topology: no setup prefix is attached to it. It is dropped if
   its compression sources are unsupported, then finalized, and kept if
   the caller's successor policy admits it.

*Three configurations.* A packing fold on the L2 route involves three
challenge configurations, and each has one use:

| Configuration | Value | Use |
|---|---|---|
| the seed configuration | the production configuration at `s`, the Linf row of the route table | the request whose Linf candidates are the seeds, in guided and in unguided search |
| the comparator configuration | the L2 configuration at `s` | the internal core of step 4 and the L2 candidates that the function emits |
| the guide's stored configuration | what the frozen schedule carries | checked only: `guided_opening` requires it to equal `for_packing_route(s, route).config()` for the guide's route, and no candidate is built from it |

At `s = 128` the three are the same shell `(31, 0)`. The routes still
differ in the rejection policy and the challenge set bits, and guide
matching (`recursive_candidate_matches_guide`) compares the route kind as
well as the configuration. An `EvaluationTrace` fold keeps today's guided
behavior while it exists: `guided_opening` builds its request with the
guide's stored configuration.

*The terminal.* The terminal has its own adoption rule, also today's
(`crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`). It
starts from a terminal seed: a Linf candidate of
`derive_terminal_candidates` with no setup prefix, which for a packing
terminal carries the production configuration at `s`. The L2 group
candidates that the terminal callers of the table above append are not
terminal seeds: `TerminalFoldParams::try_from_expanded_group` rejects a
group on the L2 route, as today. From the seed the planner builds the
Linf terminal. It then builds the L2 matrix with one group, one claim,
one chunk, and the direct norm proof shape, and adopts it, together with
the configuration `for_packing_route(s, L2).config()`, when a guide names
the L2 route, or when no guide names a route and the L2 rank is strictly
smaller than the rank of that Linf terminal's own A matrix. A guide that
names the Linf route excludes it. The terminal's comparator is therefore
the production Linf terminal, as today.

In guided search, from step 5, a seed matches the guide's terminal only
if it has the guide's `opening_method` (which carries `s`), its `d_A`,
its positions per block, and its bases, is on the Linf route, and has no
setup prefix. This is `terminal_candidate_matches_guide`, which today
requires `EvaluationTrace` in place of the guide's method. The terminal
built from a matching seed is a candidate only if its route kind and its
stored challenge configuration equal the guide's, and the guide's stored
configuration equals the resolver's: `for_packing_route(s, route)` for a
packing terminal, and today's lookup at `d_A` for an `EvaluationTrace`
terminal.

*Why this comparator.* The fold comparator is the one that
`append_selective_l2_candidates` applies today, and the reason for
keeping it is continuity with that pruning rule. The function, the seed
key, the Linf-priced comparator core with the L2 configuration, and the
strict rank comparison are unchanged. At identical inputs the rule
therefore decides as it decides on `main`, and step 4 changes the opening
method of an L2 fold without changing the rule that prunes its
candidates. This
spec claims nothing about which comparator admits more candidates. The
challenge configuration enters the core's digit sizing, its model bounds,
and its table coverage as well as its rank. Two comparators can
therefore have different cores and different slices, and no inclusion
between their candidate sets is established.
[Alternatives Considered](#alternatives-considered) records the
comparator that was not adopted. Whether a packing fold keeps the L2
candidates of the `EvaluationTrace` fold it replaces is not established
either: the method changes the witness layout and the source moment, and
the step comparisons report the result per row. The comparator only
prunes: an admitted L2 candidate still competes with every Linf candidate
under the planner's objective.

*The planner computes the cap, the audit verifies it.* The planner is the
only code that runs the source model. The schedule freezes the cap in the
A matrix's route (`InnerCommitSecurityRoute::L2`). The audit reads the
frozen cap and recomputes, with `selective_l2_inner_matrix` and the
dimensions of the table below, the threshold, the collision bound, the
SIS table key, the rank, and the norm proof shape, and it requires the
result to equal the schedule's A matrix. It also recomputes the challenge
family with the resolver and the grinding plan from the public shape. It
does not check that the cap equals the model's value, as today; the
verifier enforces the frozen cap on the response, and the frozen cap is
what the SIS key is sized for.

*Which dimension each quantity uses.* An L2 packing fold has two
dimensions, and each quantity reads exactly one of them. The planner and
the audit replay MUST both follow this table:

| Quantity | Computed from |
|---|---|
| Challenge configuration, sampler, operator-norm filter and threshold, challenge set bits | `s` and the route |
| Modeled response cap | the source moments of the witness and the squared challenge mass `challenge_l2_sq_max` of the selected configuration |
| Collision bound for the SIS key | the certified operator-norm threshold at `s` and the response cap that the verifier enforces |
| Physical response length, norm proof shape, A matrix width, A rank, SIS ring dimension | the A-ring geometry at `d_A` |

The embedded challenge `c(X^rho)` has the coefficients of `c`; its
squared mass is therefore the one of the configuration at `s`. The response is a
vector over the A ring; its length, its norm proof, and the SIS
instance are therefore those of `d_A`.

`SelectiveL2CandidateGeometry` (`crates/akita-schedules/src/candidate.rs`)
has one `ring_dimension` field today, and `selective_l2_inner_matrix` uses
it for the policy lookup, the physical response length, and the SIS table
key. Step 4 gives the geometry the challenge dimension as a second field
and uses each where the table says. The same function takes the threshold
from the policy when the lookup succeeds and from the L1 norm of the
configuration when it fails. For a packing candidate that fallback MUST
NOT run: a failed lookup means the candidate does not exist, in the
planner (which returns no candidate) and in the audit (which rejects the
schedule).

*SIS table coverage.* The L2 table is keyed by profile, ring dimension,
and a power-of-two bucket of the squared collision norm
(`sis_l2_table_key_for_collision_sq`,
`crates/akita-params/src/sis/l2_table.rs`). An L2 packing fold looks it up
at `d_A` with its own collision norm rounded up to the next bucket. The
table has no entry per challenge family, and `s < d_A` therefore needs no
new entry.
If the table has no row for the bucket, the candidate does not exist. The
Linf side of the same question is in
[Planner, geometry, and pricing](#planner-geometry-and-pricing).

*Why the existing argument carries over.* Two facts do it. The
operator-norm identity above bounds the folded response on the A ring by
the threshold certified at dimension `s`. And the filtered family is a
subset of its own certified parent shell, the shell of the L2 row. By the
LS18 condition its challenge differences are units of `S`, and its
guaranteed size is the certified exponent that
`FoldChallengeFamily::set_bits` reports. The filtered family at `s = 64`
is not a subset of the production D64 family: the two shells have
different weights.

At `s = d_A` the embedding is the identity, and the family and the
threshold are the ones an `EvaluationTrace` fold on the L2 route at that
ring dimension uses today. On the checked-in catalog the A matrices on
the L2 route have these dimensions
(`opening_method_census.py --l2-dimensions`, checked in as
`l2-dimensions-72d0519a4.txt`):

| | fp32 | fp64 | fp128 |
|---|---|---|---|
| L2 folds at `d_A = 64` | 0 | 42 | 196 |
| L2 folds at `d_A = 128` | 24 | 2 | 0 |
| L2 terminals at `d_A = 64` | 0 | 18 | 81 |
| L2 terminals at `d_A = 128` | 15 | 0 | 0 |

The two fp64 folds at `d_A = 128` are the level-3 folds of
`fp64_dense_recursive` at `final=21:1` and `final=25:1`. Both dimensions
have a certified L2 family. Each of these folds and terminals therefore
has a packing candidate with `s = d_A` whose challenge family is the one
it uses today. That is a statement about the family and about nothing
else. Whether the planner keeps the L2 route for such a fold depends on
the occurrence rule, on the SIS sizing at the packing fold's own cap, and
on the comparator, and the `step4-` and `step5-` comparisons report it per
row. A candidate with `s = 64` at
`d_A = 128` trades shorter partial openings for the family of the smaller
dimension, which has a larger operator-norm threshold (18 at dimension 64
against 13 at dimension 128) and a larger squared challenge mass (75
against 31). The planner compares them by its objective.

#### Packing terminal

The terminal opens one claim on its source witness, sends the response `z`
in the clear, and checks its relations directly. Today it hard-codes
`EvaluationTrace` (`crates/akita-prover/src/protocol/prove/suffix.rs`,
`crates/akita-verifier/src/fold/terminal.rs`), runs the extension opening
reduction first when `k > 1`, and reads a tensor-encoded source. With this
spec the terminal is a packing fold with one claim whose relations are
checked in the clear.

*Schedule.* `TerminalFoldParams` (`crates/akita-params/src/schedule.rs`)
has no method field today; its fields are `blocks`, `inner`, `fold`,
`fold_challenge_config`, `response_shape`, and `input_witness_len`. Step 5
adds one required field, `opening_method: OpeningMethod`, declared after
`fold` and before `fold_challenge_config`. That is its position in the
descriptor bytes below, and the binary verifier view encodes struct
fields in declaration order
([Serialization and versions](#serialization-and-versions)). Through step
5 it is `EvaluationTrace` or
`SubringCoefficientPacking { challenge_subring_dimension: s }`. After
step 6 it is always the packing value. For a packing terminal, `s` is a
production dimension with `s | d_A` and, when `k > 1`, `2k | s`.

In an `.aks` artifact the field has the representation that the opening
method of a group already has:
`"opening_method": {"SubringCoefficientPacking": {"challenge_subring_dimension": 64}}`.
The field is required. A terminal record without it fails to load.

*Descriptor bytes.* Today the terminal's descriptor is the tag `3`, the
terminal group's bytes (`blocks`, `inner`, `fold`), the sparse challenge
configuration, the response shape, and `input_witness_len`
(`crates/akita-params/src/schedule/descriptor.rs`). Step 5 inserts the
opening method immediately after the group bytes and before the sparse
challenge configuration, in the encoding of
`OpeningMethod::append_descriptor_bytes`:

```text
EvaluationTrace              0x00
SubringCoefficientPacking    0x01 || LE64(s)
```

The other bytes keep their order. Two terminals that differ only in their
method therefore have different descriptors and different instance
digests, including an `EvaluationTrace` terminal and a packing terminal
with `s = d_A` at the same dimensions. After step 6 the packing method
keeps tag `0x01`, and tag `0x00` is reserved.

*What the method determines.* The terminal's method fixes each line of
this table. Schedule validation rejects a terminal in which any line
disagrees with the method:

| | `EvaluationTrace` terminal (through step 5) | Packing terminal |
|---|---|---|
| Source encoding that the predecessor commits | tensor when `k > 1`, canonical when `k = 1` | canonical |
| Opening preparation | extension opening reduction when `k > 1` | the collapse when `k > 1` |
| Grinding entries before `FoldResponse` | the `append_eor` entries when `k > 1` | one `CollapseChallenge` when `k > 1` |
| Challenge family | `EvaluationTrace` domain at `d_A` | `SubringCoefficientPacking { s }` at `s`, per route (Invariant 8) |
| Partial-opening payload | `(B - 1) d_A` base-field elements | `(B - 1) s` base-field elements |
| Verifier | today's terminal checks | the checks of this section |

The predecessor reads the terminal's method to choose its source encoding,
as `CommittedSourceEncoding::for_producer` does for a nonterminal consumer
today. The authenticated schedule therefore determines the terminal's
method, its challenge domain, and the encoding of its source.

`TerminalFoldParams::fold_challenge_family` returns the family of the
table's fourth line. For a packing terminal that is
`FoldChallengeFamily::for_packing_route(s, route)`, the resolver of
[L2 route for packing folds](#l2-route-for-packing-folds), which fails on
the L2 route when either lookup returns nothing. `split_last_e_block` and
the payload length use `s` as the block length for a packing terminal.

The backend prepares the terminal's source commitment from the same
method. `uses_tensor_source`
(`crates/akita-cpu-backend/src/opaque/recursive/commit.rs`) answers
`k > 1` for every terminal today. From step 5 it answers `true` for a
terminal exactly when the authenticated terminal method is
`EvaluationTrace` and `k > 1`, and the commit plan carries that method
from the validated schedule.

*Order.* The terminal has one claim. It therefore has no batching draw, and the
batched target `v` is the claimed value.

```text
point and claimed value        TerminalPoint, TerminalOpening
collapse message               CollapseMessage            (k > 1)
collapse challenge tau         CollapseChallenge          (k > 1)
partial openings               TerminalEFields, TerminalEDigest
fold response and challenges   FoldResponse, FoldChallengeWork, FoldChallengeGroup
response                       TerminalZPayload
```

`TerminalOpening` is always absorbed. Today it is skipped when the
extension opening reduction ran, because that reduction absorbs the claimed
value itself. The collapse message and challenge are the ones of
[The collapse](#the-collapse) with `u_i = w(r_B, block(i))`. The terminal's
`t` blocks arrive as before, in the predecessor's `NextWitnessInnerState`.

*Messages.* With `B` live blocks the prover sends the collapsed partial
openings `e_0, ..., e_(B-2)` as `(B - 1) s` base-field coordinates at
`TerminalEFields`, and the digest of `e_(B-1)` at `TerminalEDigest`, as the
terminal does for its `d_A`-coordinate blocks today. The terminal sends no
quotient.

*The response.* The terminal's source is committed digit by digit. Write
`F_hat_i` for the inner digit vector of block `i`, a vector over the A
ring with one entry per A column. The predecessor committed
`t_i = A F_hat_i`, and the block's source is the recomposition
`F_i = G F_hat_i` with the inner gadget `G`. The response is the fold of
the raw digit vectors,

```text
z = sum_i c_i(X^rho) F_hat_i,
```

so `A z = sum_i c_i(X^rho) t_i` and `G z = sum_i c_i(X^rho) F_i = Z`, the
folded source of [Consistency and the quotient](#consistency-and-the-quotient).
The A matrix multiplies the raw response. The gadget enters only where the
source itself is needed.

*Checks.* The verifier checks, in the clear:

1. the norm cap of `z` (L2 or Linf), unchanged;
2. the A rows on the raw response,

   ```text
   A z = sum_i c_i(X^rho) t_i,
   ```

   solved for the last `t` block and compared with its digest, unchanged
   from today's terminal (`ARowSides` in
   `crates/akita-verifier/src/terminal/direct.rs`);
3. the consistency identity in `S` on the recomposed response,

   ```text
   sum_(x,a) iota(lambda*_(x,a)) (G z)_(x,a) = sum_i c_i e_i,
   ```

   solved for `e_(B-1)` and compared with its digest;
4. the scalar opening row
   `sum_(i,j) Omega(i, j) e_(i,j) = v*` over all `B` blocks, with `Omega`
   as in [Scalar opening row](#scalar-opening-row) and `gamma_claim = 1`.
   For `k = 1` it is `sum_(i,j) w(r_B, block(i)) w(r_tail, j) e_(i,j) = v`.

Every catalog terminal has one inner digit today. There `G` is the
identity, and `A z` and `A G z` coincide. They differ as soon as the inner
decomposition has more than one digit, which is why the multi-digit test
of the acceptance criteria exists.

*Two recoveries.* The last challenge `c_(B-1)` is one element of `S`, and
the verifier uses it in two rings. Today one `LastBlockRecovery` serves
both blocks, because the challenge lives in the A ring. With `s < d_A`
the two differ:

| Recovered block | Ring | Challenge used | Relation solved | Bound by |
|---|---|---|---|---|
| last `t` block, one element per A row | A ring, dimension `d_A` | the embedded challenge `c_(B-1)(X^rho)` | check 2 | the `t` digest that the predecessor absorbed |
| last `e` block | `S`, dimension `s` | the original challenge `c_(B-1)` | check 3 | `TerminalEDigest` |

The verifier builds one recovery per ring. Each inverts its form of the
challenge and rejects with an error if it is not a unit. The two tests
agree: multiplication by `c_(B-1)(X^rho)` on the A ring is `rho` copies of
multiplication by `c_(B-1)` on `S`, and one is therefore invertible exactly when the
other is. Each recovery proposes its block from
the inverse, rechecks the sparse product of its own relation with the
proposed block, and then compares the block with its digest. Acceptance
never rests on the inversion alone, as
[`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md)
requires today. The verifier rejects a payload or a `t` state whose length
disagrees with the schedule before it recovers anything. At `s = d_A` the
two recoveries are in the same ring with the same challenge, as today.

*One conversion per draw.* A terminal draw yields the challenges as
sparse positions in `S`. The response and the A rows need them as
positions in the A ring. The terminal converts once per draw, by building
`CoefficientPackingChallenges`
(`crates/akita-types/src/proof/ring_relation.rs`) from the drawn batch,
the geometry, and the resolved family. Its constructor calls
`embed_subring_positions` once. Three places build it, and each reads the
challenges only through its two accessors:

| Place | `ambient_a()`, positions at `d_A` | `canonical()`, positions at `s` |
|---|---|---|
| The prover's grinding preview, `sample_terminal_fold_response` in `crates/akita-prover/src/protocol/fold_grind.rs` | the response probe (`ValidatedTerminalFoldProbePlan`) | not used |
| The prover's accepted response | the response `z` | not used |
| The verifier's replay, `crates/akita-verifier/src/terminal/direct.rs` | the A rows of check 2 and the recovery of the last `t` block | check 3 and the recovery of the last `e` block |

No other code converts a terminal challenge between the two rings, and no
routine that works in the A ring receives canonical positions. At
`s = d_A` the two views are equal.

*Draws that the filter cannot complete.* On the L2 route the
operator-norm filter can use up its pool, and
`FoldDraw::draw_fold_challenges` then returns no challenges. A packing
terminal handles that as the terminal does today:

- The prover's grinding search (`first_jointly_accepted_nonce`) counts a
  preview with no challenges as a failed attempt and tries the next
  nonce, as it does for a response above the cap. After
  `FOLD_RESPONSE_ATTEMPTS` failed attempts it returns an error. It never
  draws from an unfiltered family.
- At the accepted nonce the live draw must equal the preview. A
  difference is an internal error.
- A verifier replay that returns no challenges rejects the proof with
  `AkitaError::InvalidProof`.

*Completeness.* The honest prover never inverts a challenge, does not
test the last challenge, and has no retry for a non-unit. The verifier
inverts the last challenge and rejects when it is not a unit. An honest
proof is therefore accepted only if the last challenge of the accepted
draw is a unit of `S`, which by the direct-sum decomposition is the same
as the embedded challenge being a unit of the A ring. This spec relies on
the premise that every single challenge of a permitted family is a unit.
The packing spec states the LS18 condition for every nonzero element of
`S` whose coefficients stay below a bound that depends on the modulus
profile, and applies it to the difference of two challenges, whose
coefficients are at most `2 c_max`. A single challenge is nonzero and has
coefficients at most `c_max`. The same condition therefore covers it.
Today's terminal rests on the same premise at ring dimension `d_A`. Confirming it
for each permitted family at `s` is statement 19 of the security review
([Risks](#risks)). A family for which the review does not confirm it
needs an honest retry on a non-unit draw; this spec defines none, and the
review then reopens this section.

The left side of check 3 costs `(2k - 1) s` base-field multiplications per
`(x, a)` when each product with `iota(lambda*_(x,a))` is formed directly.
The recomposition `G z` is computed once and shared by all `(x, a)`.
An implementation MAY instead accumulate the `k` coordinate sums
`sum_(x,a) (lambda*_(x,a))_b (G z)_(x,a)` and apply the `k - 1` two-term
multipliers `iota(theta_b)` once each.

*Bytes.* The partial-opening payload is `(B - 1) s` base-field elements,
against `(B - 1) d_A` today. The terminal adds `2(k - 1)` elements of `E`
and one nonce when `k > 1`, and no longer sends the extension opening
reduction. At `s = d_A` the payload is unchanged and the terminal saves the
fixed message bytes of the reduction less the maximum collapse charge: 462
to 590 bytes on fp32 and 526 bytes on fp64 in the checked-in catalog
(560 to 688 less 98, and 560 less 34). The nonces of the reduction's
grinding entries leave as well and are not in these figures.

*No ring switch.* The terminal draws no `alpha`. Because checks 2 to 4 are exact
identities on values the verifier holds, the terminal adds no
ring-switch or sum-check error. Its error terms are the collapse challenge
and the fold-challenge extraction.

#### Source encoding

`CommittedSourceEncoding::TensorSubfieldProjection`
(`crates/akita-params/src/schedule/profiles.rs`) exists for one consumer:
an `EvaluationTrace` fold or terminal with `k > 1` reads its source through
the map `psi_embed` (`crates/akita-types/src/field_reduction.rs`), which
packs `d / k` extension elements into one ring element. Coordinate zero of
each element appears once and each of the other `k - 1` coordinates appears
twice. The sign of the second copy follows the negacyclic wrap: it is the
opposite sign where the copy's index stays below the ring dimension and
the same sign where it wraps. The planner's response model therefore
multiplies the modeled mean energy of a tensor-encoded recursive witness
by `(2k - 1)/k`, under its assumption that the extension coordinates are
exchangeable (`tensor_packed_moments` in
`crates/akita-planner/src/response_model.rs`).

A packing consumer reads the canonical coefficient table. Once every fold
and the terminal use packing, every commitment uses
`CanonicalCoefficientTable`, the encoding enum has one value, and step 6
deletes it together with `psi_embed`, the tensor witness packing, and the
factor `(2k - 1)/k` in the response model. `embed_subfield`, which is
`iota`, stays.

*What the removed factor is.* The factor is 7/4 on fp32 and 3/2 on fp64,
which is 0.81 and 0.58 bits. It is a statement about the model, and an
idealized one: at fixed geometry and a fixed challenge configuration,
removing it lowers the modeled mean energy of a recursive witness by that
factor, and the modeled squared response cap of an L2 fold or terminal by
the same factor before the model rounds upward (`round_moment_up` and
the ceilings of `response_l2_sq_cap`). It is not a
measured change of any response norm, and a packing consumer may also
select a different challenge configuration, which changes the cap through
the squared challenge mass. Whether a lower cap lowers a rank or a Rice
parameter depends on how finely the SIS table and the Rice parameter
resolve it, which the tier-1 proof-size spec
([#612](https://github.com/LayerZero-Labs/akita/pull/612)) addresses. This
spec claims no bytes for it; the step comparisons measure it.

*Source moments depend on the consumer, from step 2.* A recursive witness
on an extension profile already has two kinds of consumer on `main`: a
packing fold, which is mandatory at level 1 and with more than one chunk,
and an `EvaluationTrace` fold or terminal. Only the second reads a tensor
source. The planner computes the next source moment once per candidate
today, before the consumer is chosen (`next_source_moment`,
`crates/akita-planner/src/schedule_params/suffix_dp/source.rs`), and
applies the tensor factor whenever `k > 1`
(`crates/akita-planner/src/response_model.rs`). A witness that a packing
fold consumes therefore has a modeled energy that is too high by
`(2k - 1)/k`. Step 2 corrects this, and not step 4, because packing
consumers exist on `main` and step 3 admits more. From step 2 through
step 5:

- The search state carries the logical source moments: the component
  moments of the recursive witness without the tensor factor. The
  producer does not transform them.
- The consumer transforms them when it prices its own response. An
  `EvaluationTrace` fold or terminal with `k > 1` applies
  `tensor_packed_moments` once to the components of the recursive witness
  and then computes its caps. A packing fold or terminal, and every
  consumer with `k = 1`, computes its caps from the logical moments.
  *Numerical order* below fixes where each value is rounded and which
  value each computation reads.
- A setup-prefix source and a precommitted source are canonical for every
  consumer and never receive the factor. The root's source moments
  (`root_group_source_moments`) are unchanged.
- Because the state holds logical moments, two parents that differ only
  in the method of their consumer reach the same successor state. Every
  memoization and pruning key whose value includes a quantity priced by
  the consumer (a cap, a rank, a Rice parameter, a challenge set, a
  grinding entry, or a payload width) includes the consumer's
  `OpeningMethod`, which carries `s`. Today `ParentObservableKey` and
  `GrindingSuccessorKey::Terminal`
  (`crates/akita-planner/src/schedule_params/suffix_dp/state.rs`) carry
  no terminal method; step 5 adds it, because the terminal's method
  changes its source moment, its challenge set bits, its grinding
  entries, and its payload width.
- The same predecessor priced for both consumers gives the same two
  results in either enumeration order, and the pruned search agrees with
  the reference search. The acceptance criteria test both from step 2.

*Numerical order.* `SourceMomentEstimate::from_components` rounds the
energy and both peaks of every component upward to seven significant bits
(`round_moment_up`). The rounding exists to keep the state domain of the
suffix search bounded. `main` accumulates the logical components of the
successor, applies `tensor_packed_moments`, and rounds once. With the
transform at the consumer there are two possible orders, and they give
different numbers. From step 2 the order is this one:

1. *The state holds rounded logical components.* `next_source_moment`
   accumulates the logical components of the successor as it does today,
   applies no transform, and builds the state with one call of
   `from_components`. The state's `packing_ring_dimension` is the
   producer's `d_A`, as today.
2. *The consumer selects its representation.* An `EvaluationTrace` fold
   or terminal with `k > 1` applies `tensor_packed_moments` to the
   rounded energy and the rounded full-ring peak of every nonzero
   component of the state and passes the results through
   `from_components` once more, with the same `packing_ring_dimension`.
   A packing consumer, and every consumer with `k = 1`, selects the state
   unchanged.
3. *Everything the consumer prices reads the selected representation.*
   It is the consumer's only estimate of the recursive witness. The L2
   cap (`response_l2_sq_cap`), the Linf cap (`response_linf_cap`), the
   estimates of the response's digits and of its encoding, and the
   response's contribution to the successor's logical components (the
   source group that `next_source_moment` receives for the recursive
   witness) all read it. Where the selected representation differs from
   the state, nothing the consumer prices reads the state.
4. *Canonical sources stay canonical.* The source of a setup prefix and
   of a precommitted group is the same for every consumer, and
   `next_source_moment` receives it untransformed.
5. *The successor is rounded once.* The successor's accumulated logical
   components become the next state by item 1. The tensor factor never
   enters a state.

For identical incoming logical components at a single consumer, the
selected representations compare as follows. Write `R` for
`round_moment_up`, `T` for the tensor transform, and `e` for the
accumulated logical energy that the consumer receives:

```text
main, any consumer with k > 1:   R(T(e))
this order, packing:             R(e)
this order, EvaluationTrace:     R(T(R(e)))
```

| Consumer | Selected moment under this order | Against `main`, same `e` |
|---|---|---|
| any consumer with `k = 1` | `R(e)`, the state | equal: the transform is the identity and the rounding is idempotent |
| packing, `k > 1` | `R(e)`, the state | `R(e)` against `R(T(e))`. Before rounding the model is lower by the tensor factor, which is the correction this section makes. The rounded values need not be in that exact ratio |
| `EvaluationTrace`, `k > 1` | `R(T(R(e)))` | never lower, because `R` and `T` are monotone and `R(e) >= e`, and higher where the second rounding moves the value |

The tensor factor describes the energy model before rounding, and the
rounded comparison uses the three formulas. No ordering is claimed
across different predecessor states. Item 3 makes a consumer's selected
representation enter the logical components of its successor. An
earlier change of consumer can therefore change the `e` that a later
consumer receives. Fixed geometry and a fixed challenge configuration do not make
the end-to-end state monotone against `main`'s. The `step2-` comparison
measures that effect.

The last row is a modeling change for the `EvaluationTrace` folds and
terminals of fp32 and fp64, from step 2 until step 6 removes them. A
logical energy of 129 at `k = 4` gives 226 on `main`, 130 at a packing
consumer, and 228 at an `EvaluationTrace` consumer under this order.
Over the logical energies below `2^18` at `k` in `{2, 4}` the
`EvaluationTrace` value is never below `main`'s for the same `e`, and
its largest ratio to `main`'s is 58/57
([`response_model_rules.py`](evidence/galois-collapsed-packing/response_model_rules.py),
checked in as `response-model-rules-72d0519a4.txt`). The consumer's
second rounding is what keeps the value from falling below `main`'s:
without it a logical energy of 100 at `k = 4` gives 175 against `main`'s
176. The effect of this change on the `step2-` catalog is not measured;
the `step2-` comparison lists every row it changes.
[Alternatives Considered](#alternatives-considered) records the order
that reproduces `main`'s numbers and why it is not adopted.

From step 6 no consumer reads a tensor source and `tensor_packed_moments`
is deleted. The consumer's second rounding goes with it, and the state is
every consumer's representation. The keys keep the consumer's
`challenge_subring_dimension`, for the fold and for the terminal, because
the challenge set, the partial-opening payload, and the L2 threshold
still depend on `s`. They lose nothing else: the method has one variant,
and the subring dimension is its only field.

*Peak column of the Linf model.* The Linf response cap takes the larger
of an average variance and a peak variance (`response_linf_cap`). The
peak variance is computed for one coefficient column of the response,
which is a column of the A ring, from `ring_dimension * blocks_per_chunk`
source coefficients (`peak_column_second_moment_ppm`). For a packing fold
with `s < d_A` the planner calls it with ring dimension `d_A`, the value
today's call sites pass, and not with `s`: the response is a vector over
the A ring, and the model lets one of its coefficients draw on all
`d_A * blocks_per_chunk` source coefficients. The challenge enters through
its squared mass `challenge_l2_sq_max` at `s`, which the embedding
`c(X^rho)` does not change. A canonical source has equal full-ring and
local peaks. The stored `packing_ring_dimension`, which selects between
the two, therefore does not change the result for a packing consumer. It
matters only for an `EvaluationTrace` consumer of a tensor source, as
today, and step 6 deletes it with the local peak.

*Re-running the response diagnostics.* The response model's 3 percent
source envelope was calibrated on the routes that exist today
([`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)).
That spec states that a claim about model error must cite a
`response-model-diagnostics` data set and not the ordinary cap report.
Step 4 (packing folds on the L2 route), step 5 (the packing terminal),
and step 6 (every L2 fold and terminal on a canonical source) therefore
each produce such a data set.

*Groups.* An observation is one `fold_response_model` event of an
accepted response. The prover emits it for a nonterminal fold and for the
terminal (`crates/akita-prover/src/protocol/fold_grind.rs`). Step 4 adds
the fields `opening_method` and `challenge_subring_dimension` to the fold
event, and step 5 adds them to the terminal event, so that events can be
grouped. A group is a tuple of modulus profile, kind (nonterminal fold or
terminal), `s`, and `d_A`, on the L2 route with the packing method. The
required groups are:

| Step | Kind | Pairs `(s, d_A)` | Profiles |
|---|---|---|---|
| 4 | nonterminal fold | `(64, 64)`, `(128, 128)`, `(64, 128)`, `(128, 256)` | each of fp32, fp64, fp128 |
| 5 | the same folds, and the terminal | the same four | each |
| 6 | the same as step 5 | the same four | each |

Every other pair at which the step's catalog has an L2 packing fold or
terminal is also a required group. The four fixed pairs cover both
dimensions that have an L2 family, each with `s = d_A` and with
`s < d_A`.

*Where the observations come from.* The benchmark cases of
[Performance](#performance) supply the groups their schedules reach. For
every other required group the step uses a forced schedule: the test-only
constraint of
[Packing under reduced evaluation](#packing-under-reduced-evaluation),
extended to fix, at one level or at the terminal, the packing method at
`s`, the A ring dimension `d_A`, and the L2 route. The planner builds the
rest with its production candidate construction. Each group needs
observations from at least three proofs whose witnesses are drawn
independently; the decision rule below says how a group with fewer is
treated.

*Statistic.* The model's quantity is the modeled mean source energy `M`
of the consumer, before its envelope: the `mean_l2_sq` of the
representation the consumer selects. The schedule freezes the cap
`ceil(M * c * 1.03 * 40 / 39)`, which is `ceil(206 M c / 195)`, where `c`
is the squared challenge mass and `40/39` is the response-mean multiplier
(`response_l2_sq_cap`). The event reports the observed source energy `S`
as `source_l2_sq`, the mass `c` as `challenge_l2_sq`, and the frozen cap
as `response_l2_sq_cap`. The report recovers `M` from the event exactly:

```text
M = floor(195 * response_l2_sq_cap / (206 * challenge_l2_sq)).
```

The cap is the ceiling of `206 M c / 195`. The value
`195 cap / (206 c)` therefore lies in the interval from `M` to
`M + 195 / (206 c)`, which is shorter than one, and its floor is `M`. No schedule field and no event field is added for `M`.
`response_model_rules.py` checks the recovery for every `M` below `2^18`
at the three squared masses 71, 75, and 31 of the certified families.

An observation exceeds the envelope when

```text
100 * S > 103 * M
```

in integer arithmetic. The report MUST use this comparison. It MUST NOT
decide from a floating-point ratio, or from the cap without recovering
`M`: for `M = 133`, `S = 137`, and `c = 31` the cap is 4,356 and the
observation exceeds the envelope (13,700 against 13,699), while the ratio
`206 S c / (195 cap)` is 1.029976.

The step PR records, per group: the number of observations; the number of
distinct proofs and their witness seeds; the number of observations that
exceed the envelope; the observation with the largest `S / M`, as the
pair of integers `(S, M)`; the median of `S / M`, as a decimal for
reading; the number of response retries (`attempts - 1` summed); and the
maximum of `response_l2_sq / response_l2_sq_cap`.

*Decision rule.* A required group is complete when it has observations
from at least three proofs whose witnesses are drawn independently, each
from its own seed. A group that is not complete fails the step, whatever
its observations say: fewer than three proofs is treated as no evidence
and not as a pass. The step does not merge until the missing proofs are
added. If the planner cannot build a forced schedule for a required
group, the group stays incomplete; the step PR then records the
planner's error, and the step does not merge until a maintainer records
a decision for that group. If any observation of a complete group
exceeds the envelope, the step does not merge until either the model is
recalibrated for that route, with the catalog regenerated, or a
maintainer records a decision that accepts the route as measured, with
the reason. This threshold is about model error. It is separate from the
3 percent threshold of the benchmark rule, and one does not stand in for
the other.

#### Removing `EvaluationTrace` and the extension opening reduction

After steps 4 and 5 of [Execution](#execution) the planner can select
packing at every fold and at the terminal. Step 6 makes it the only
method and deletes what no schedule can reach:

| Deleted | Replaced by |
|---|---|
| `OpeningMethod::EvaluationTrace`, `OpeningFamily`, `FoldChallengeDrawDomain::EvaluationTrace` | `OpeningMethod` is the packing method; the draw domain is always a subring |
| `RingMultiplierOpeningPoint` and the evaluation-trace relation: the files `crates/akita-verifier/src/relation/evaluation_trace.rs` and `crates/akita-types/src/trace_weight/evaluation_trace.rs`, and the evaluation-trace items of the shared file `crates/akita-cpu-backend/src/opaque/sumcheck/relation_range_image/evaluation_trace.rs` (see below) | the packing consistency row in both relation modes |
| `CommittedSourceEncoding`, `psi_embed`, `pack_tensor_base_lift_i8_digits`, `recover_ring_subfield_inner_product`, `tensor_packed_moments`, and `crates/akita-cpu-backend/src/opaque/recursive/witness/tensor.rs` | the canonical coefficient table |
| The extension opening reduction: `eor_sites.rs`, `extension_opening_reduction.rs`, `prove/opening_reduction.rs`, `opaque/eor.rs`, `opaque/eor_plans.rs`, `arithmetic/extension_opening_reduction.rs`, `stages/opening_claims/extension_claim.rs`, `append_eor` and the terminal entries in the grinding plan, and the pricing in `layout/proof_size.rs` | the collapse |
| The terminal's hard-coded evaluation-trace path | [Packing terminal](#packing-terminal) |

*The shared CPU-backend file.* Despite its name,
`crates/akita-cpu-backend/src/opaque/sumcheck/relation_range_image/evaluation_trace.rs`
holds routines that packing uses. Step 6 deletes only its evaluation-trace
items: `EvaluationTraceSegment`, `EvaluationTraceTerm`,
`EvaluationTraceWeights`, `build_evaluation_trace_weights`, and
`PreparedProverLinearTerms::from_evaluation_trace`. These stay, with their
tests: `PreparedProverLinearTerms` and its other constructors and methods
(`from_response_norm_factors`, `from_coefficient_packing`, `merge`,
`fold_coefficients`, `drain_into_lane_weights`), `PreparedPackingLaneMap`,
`PreparedPackingSegment`, `PreparedLaneWeights`, `PreparedLaneTerm`,
`PreparedTraceSource`, `PreparedOpeningSupport`, `StructuredLinearWeights`,
`StructuredLinearSegment`, and `StructuredLinearTerm`. Step 6 renames the
file to `prepared_linear_terms.rs` in the same directory, and its test
file `evaluation_trace/tests.rs` to `prepared_linear_terms/tests.rs`. The
rename is part of that PR and has no effect on behavior.

*How much code leaves.* `removal_inventory.py` under
[`specs/evidence/galois-collapsed-packing/`](evidence/galois-collapsed-packing/)
lists the files, classifies each one, and counts its lines at a given
checkout. Its output on `main` at `72d0519a4` is checked in as
`removal-inventory-72d0519a4.txt`:

| Class | Files | Lines |
|---|---|---|
| Deleted whole | 10 | 3,816 |
| Tests and benchmarks of the removed code, deleted whole | 4 | 334 |
| Shared (the file above and its tests): only part leaves | 2 | 1,457 |

Step 6 therefore deletes 4,150 lines in whole files, and some part of the
1,457 lines in the two shared files, which the script does not split. The
count does not include branches inside other shared files (for example
the `EvaluationTrace` arms of the schedule, planner, prover, and verifier
dispatch) or the code that steps 2 to 5 add. The script reads every
tracked Rust file of the repository. It fails if a listed file is missing
or if a tracked Rust file anywhere in the repository has a removed module
name in its path and is not listed. The inventory therefore cannot
silently go stale.

*Removal check.* The step-6 PR must pass
`removal_inventory.py --check-removed`, which requires all four of:

1. no file that the inventory lists as deleted whole exists;
2. neither shared file exists under its old path;
3. both rename targets above exist;
4. no tracked Rust file contains a removed name.

Condition 4 covers the whole repository and not only `crates/`. Two Rust
consumers of the removed names are outside it on `72d0519a4`:
`fuzz/src/targets/challenges.rs` and
`profile/akita-recursion/glue/src/wire/tests.rs`. Step 6 changes both.

For condition 4 the script tokenizes every tracked Rust file into
identifiers, splits each identifier into its
words, and fails if a removed name appears as a whole run of words: `eor`,
`evaluation trace`, `opening reduction`, `extension opening`,
`extension claim`, `source encoding`, `tensor subfield`, `tensor packed`,
`tensor opening`, `pack tensor`, `psi embed`, `recover ring subfield`,
`ring multiplier opening`, `opening family`, and
`fold requires coefficient packing`. It matches words of identifiers, not
substrings: `reorder`, `error`, and `theorem` do not match `eor`. On
`72d0519a4` the check fails, as it must; the per-name counts are in
`removal-identifiers-72d0519a4.tsv`. The step-6 PR also deletes the Book
pages and spec text named under [Documentation](#documentation), which the
doc guardrails check for dead symbols.

For `k = 1` the replacement of an `EvaluationTrace` fold is the packing
fold with `s = d_A`. Both commit `d_A` coordinates per (claim, block) pair
and digit, draw from the same family, and run the same stages. This
spec therefore expects every fp128 row to keep its proof bytes. That is an
expectation and not a proof; the step 4 to 6 comparisons list every fp128
row that changes, and step 6 does not land on a regression without a
maintainer decision. A candidate with `s < d_A` is also available to the
planner for `k = 1`.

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
`k = 1` keeps today's order and has neither. The terminal's order is given
under [Packing terminal](#packing-terminal); its collapse entry replaces
the extension-opening-reduction entries of `append_terminal`. The relation
mode does not change the order of a fold.

*Diagnostic site id.* `FoldSite::id` gives `CollapseMessage{level}` the
family `SITE_FAMILY_FOLD_BINDING`, the fold's level, and stage 6. Stages
1, 2, 4, and 5 of that family are `GroupPoint`, `Openings`,
`TerminalOpening`, and `TerminalPoint`; stage 3 is retired and the
transcript tests assert that it is never absorbed
(`crates/akita-pcs/tests/embedded_transcript.rs`). Stage 6 is the first
value never used. The nonterminal fold and the terminal use the same
variant and the same id, as the `FoldResponse` grinding site does,
because a level has one or the other. Site ids are recorded by
`logging-transcript` and are not absorbed. The choice therefore changes
no proof and no challenge. The transcript
tests assert the id and that no other event of the fold carries it.

*The point that is absorbed.* `GroupPoint` and `TerminalPoint` absorb the
public point of the claim, with its own number of coordinates: the
verifier reads it from the claims (`group_point`), and the prover from
the request's plan. Opening preparation later builds a zero-padded point
in the order `[r_pack | r_tail | r_M | r_B]` from it. That padded point is
never absorbed. Because the zero padding is a function of the schedule,
the absorbed point and the schedule determine the padded point and every
conjugate point `sigma^r` of it.

*`SetupBatch`.* A fold whose grinding plan has the optional `SetupBatch`
entry draws that batch after the Stage 2 batch and the Stage 2 sum-check
rounds, and before the Stage 3 rounds when there are any. Because the
collapse changes nothing after `FoldResponse`, the entry keeps its
position.
The transcript tests cover one such fold with `k > 1`.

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
in use there. Because adding a site changes the site catalog,
`GRINDING_QUERY_POLICY_REVISION` goes from 5 to 6 at step 2. The previous
site addition, `FoldChallengeWork` in
[`specs/sparse-challenge-stream.md`](sparse-challenge-stream.md), advanced
it to 5 in the same way. `GRINDING_ENCODING_VERSION` stays 5, because the
layout of the policy bytes and the encoding of every existing entry are
unchanged. The value of the policy revision inside the policy bytes
changes. The plan digest that the descriptor binds changes with that value
and with the new entries. `FOLD_COORDINATE_ORACLE_REVISION` stays 2: the
fold-coordinate oracle is not changed by any step.

Steps 3 to 5 add and retire no site, and the revision stays 6. Step 5 uses
the `CollapseChallenge` site at the terminal's level, with the same
encoding. Step 6 retires the sites of the extension opening reduction.
That changes the site catalog again, and the revision goes from 6 to 7.
The retired values are reserved and never reused:

| Encoding | Retired at step 6 |
|---|---|
| `GrindingSite::append_canonical_bytes` discriminator | `1` (`ExtensionOpeningPoint`), `2` (`ExtensionOpeningClaimBatch`) |
| `GrindingSite::site_id` family | `101`, `102` |
| `SumcheckProtocol::tag` | `0` (`ExtensionOpeningReduction`); `SumcheckProtocol::from_tag(0)` returns `None` |
| transcript site family | `2` (`SITE_FAMILY_EXTENSION_OPENING_REDUCTION`) |
| `OpeningMethod` descriptor tag | `0x00` (`EvaluationTrace`) |

A test asserts for each line that no live variant encodes to the retired
value.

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

Since `delta` is a unit in `S` by the LS18 condition, the committed `e_j`
equals the collapsed partial opening of the extracted block. The functional
`lambda*` is fixed before `e_j` is bound and is therefore the same in both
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
  accepted row gives `H^(tau) = H_F(tau)`. Hence `tau` fell in that set.

The site is `(2k - 1)`-special-sound: `2k - 1` accepting continuations with
distinct `tau` and the same extracted `F` give `H^ = H_F`, hence
`a_r = A_r(F)` for every `r` and a true batched target.

*Reduced evaluation.* The extraction and collapse steps do not depend on
the relation mode. The mode changes only how the consistency identity in
`S` is checked: the quotient-lift row checks a polynomial identity over
`K[Y]` at `alpha` with error `(2s - 1)/|E|`, and the reduced row checks the
reduced difference `R^red` at `alpha` with error `(s - 1)/|E|`. Both
identities imply the identity in `S` that the extraction step uses. The
reduced-evaluation spec's argument for its rows applies to this row,
because its multipliers `c_i` and `iota(lambda*_(x,a))` are public and
fixed before `alpha`, and its private inputs are digits that the next
witness commitment binds before `alpha`.

*L2 route.* The fold-challenge extraction and the bounded-response
reasoning of an L2 fold use two properties of the family: unit differences,
and the operator-norm bound on the folded response. The family of an L2
packing fold is the selective-L2 family of dimension `s`, filtered by its
operator-norm policy. It is a subset of its own certified parent shell,
which at `s = 64` is not the production shell of an Linf packing fold.
Both properties hold for it by
[L2 route for packing folds](#l2-route-for-packing-folds), under the
conditions that Invariant 8 states; statements 15 and 17 of the security
review list under [Risks](#risks) cover them.

*Terminal.* The terminal's argument is the fold argument without the ring
switch. Two accepting terminal transcripts that differ in one fold
challenge, with `delta = c_j - c'_j`, give

```text
A (z - z') = delta(X^rho) t_j,
sum_(x,a) iota(lambda*_(x,a)) (G(z - z'))_(x,a) = delta(Y) e_j     in S,
```

from checks 2 and 3, which the verifier evaluates exactly. The first is on
the raw response and binds `(z - z') / delta(X^rho)` as an opening of
`t_j`; the second is on its recomposition and ties `e_j` to that opening.
For the last block the verifier has the recovered `t_(B-1)` and `e_(B-1)`
in place of sent ones. Each recovery rechecks its relation and compares
the block with a digest that was absorbed before the fold challenges.
The recovered block is therefore the one the prover fixed, except with the digest
collision probability that
[`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md)
states for the two digests today. That term covers both recoveries and is
inherited unchanged; statement 16 of the security review list covers the
step from one ring to two. The collapse step then applies to check 4. The
terminal has no batching site. That an honest terminal proof is accepted
rests on the last challenge being a unit; statement 19 covers that
premise, and statement 20 covers which sources are canonical.

The theorem statement of the packing spec gains one site per fold and one
at the terminal, each with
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
    `k = 1` they give `d_D | s`, hence `slots = 1`, and the D layout is
    today's.
    For `k > 1` they allow `d_D` up to `k s`, which is where `slots > 1`
    first occurs.
  - Step 3 replaces them by `s | d_A` and no condition between `d_D` and
    `s`. This admits `d_A < 64 k` for `k > 1`, and `d_D > s` for `k = 1`.
    fp128 rows may then change, and the step 3 comparison lists them.

  The other conditions of the packing spec are unchanged at both steps.
  From step 2 on, `packing_factor` (`h`) no longer exists; reports that
  print it print `rho` ([Catalog report](#catalog-report)).
- **SIS coverage at step 3.** Step 3 adds no SIS table entry and changes
  no coverage rule. The Linf A table has, per profile and ring dimension,
  a list of audited collision bounds. The list is derived from the
  production challenge families that satisfy the historical condition
  `s = d_A` or `k s | d_A` (`inner_challenge_mass_supported`,
  `crates/akita-params/src/sis/coverage.rs`). A packing fold admitted by
  step 3 with `k s` not dividing `d_A` has no entry of its own in that
  list. Its collision target rounds up to the smallest listed bound at
  `(profile, d_A)` that is at least the target
  (`ceil_supported_linf_bound`), the rule that every target without an
  exact entry follows today, and its rank is the rank of that cell. The
  fold is priced for a bound at least as large as its own. If no listed
  bound covers the target, the candidate does not exist: the planner does
  not enumerate it and the audit rejects a schedule that claims it. Both
  call the same function. The step-3 comparison shows what the rounding
  costs; adding exact entries for the new pairs is left to the tier-1
  proof-size spec
  ([#612](https://github.com/LayerZero-Labs/akita/pull/612)), which
  changes the table's granularity.
- **Level policy.** Folds 0 and 1 and every multi-chunk nonterminal fold
  require packing with quotient lift, as today. Through step 3 the rest is
  today's: single-chunk folds at level 2 or later may use either method,
  and the terminal uses `EvaluationTrace`. After step 3 the packing domain
  at those later folds is no longer empty when `d_A < 64 k`. Step 4 lets a
  packing fold at level 2 or later use `ReducedEvaluation` and, at level 3
  or later, the L2 route. From step 4 the packing domain of a state is the
  same in `QuotientPrefix` and in `ReducedEvaluationSuffix`, so that
  packing stays available at every level after the cutover
  ([Packing under reduced evaluation](#packing-under-reduced-evaluation)).
  Step 5 adds the packing terminal as a candidate, and packing work at a
  state that allows a terminal has the purpose `TerminalAndFold`.
  Step 6 removes `EvaluationTrace` from the candidate set, and with it
  `fold_requires_coefficient_packing` and the terminal's method choice.
- **L2 candidates.** The candidate rule, its seeds, its comparator, and
  the cap are under
  [L2 route for packing folds](#l2-route-for-packing-folds). A packing
  candidate carries its route, and its challenge configuration comes from
  the resolver.
- **Terminal candidates.** From step 5, for a terminal at A-ring
  dimension `d_A` the planner enumerates the `EvaluationTrace` terminal
  (through step 5) and one packing terminal for every production
  dimension `s` that divides `d_A`. Each candidate carries its
  `opening_method`. On the Linf route a packing terminal uses the
  production family of dimension `s`. On the L2 route it uses the
  selective-L2 family of dimension `s` with its operator-norm policy, and
  the candidate does not exist when either lookup fails; the planner never
  prices it with the L1 bound of an unfiltered family. The quantities of
  the terminal's L2 sizing follow the table under
  [L2 route for packing folds](#l2-route-for-packing-folds). The
  terminal's partial-opening payload is priced at `(B - 1) s` base-field
  elements plus the collapse elements.
- **Response model.** From step 2 the search state carries logical source
  moments, and the consumer applies the tensor transform when it prices
  its response. The keys that memoize a parent's pricing include the
  consumer's method through step 5 and its subring dimension afterwards.
  From step 6 no source moment carries a tensor factor.
  [Source encoding](#source-encoding) gives the rules, the dimension of
  the Linf peak model, and the diagnostic re-run.
- **Packing-only generation.** Step 5 adds the option `--packing-only` to
  `gen_schedule_artifacts`
  (`crates/akita-planner/src/bin/gen_schedule_artifacts.rs`). With it the
  planner removes `EvaluationTrace` from the candidate set of every fold
  and of the terminal and changes nothing else. Its catalog is not
  checked in. It supplies `forced_packing_proof_bytes` for the exception
  list of [Catalog report](#catalog-report): the proof size a row gets
  when the planner may select only packing, under step 5's rules.
- **Pricing.** `NonterminalLevelLayout` in
  `crates/akita-params/src/proof_size.rs` gains a count of collapse
  elements: `2(k - 1)` for a packing fold with `k > 1`, and zero otherwise.
  The terminal's layout gains the same count from step 5.
  They are priced at `challenge_field_bytes`, like the Stage 2 witness
  evaluation. The planner, the runtime schedule validation, and the parser
  bound read that layout. Nonce bytes are priced by the existing
  grinding-plan path from the new plan entry, not by this count.
- **Objective and policy.** The selection objective and `PlannerPolicy` are
  unchanged.

#### Catalog report

`catalog_policy_report`
(`crates/akita-planner/src/bin/catalog_policy_report.rs`) writes the
`policy` column of `artifacts/schedule-catalog.tsv`: one record per level,
one per group of the level, and one for the terminal. The steps change
the record format as follows, and `opening_method_census.py` has one mode
per format.

| Catalog | Group record of a packing fold | Fold record | Terminal record |
|---|---|---|---|
| Base (`72d0519a4`) | `s`, `h = d_A / (k s)`, `partial = quotient = k s`, `src`, `dA`, `sec` | has `eor` | `T[method=ET,src,eor,input,dA,sec]` |
| Steps 2 and 3 | `rho = d_A / s` in place of `h`; `partial = quotient = s` | unchanged | unchanged |
| Step 4 | also `quotient=0` under reduced evaluation, and `sec=L2` | unchanged | unchanged |
| Step 5 | unchanged | unchanged | `T[method,s,src,eor,input,dA,sec]`, with `method` one of `ET` and `PACK`, and `s=-` for `ET` |
| Step 6 | no `src` | no `eor` | `T[method=PACK,s,input,dA,sec]` |

An `EvaluationTrace` group record prints `-` for `s`, the ratio, and the
two widths in every format that still has one. `quotient=0` is the
convention for a group that commits no quotient; it is a count of
coordinates and not a missing value.

`opening_method_census.py` reads the catalog and joins every row to its
schedule in `artifacts/schedules/*.aks`, because the `policy` text does
not print everything the checks need. The rows of one family are stored
in row-digest order in the `.aks` file; the script sorts the family's
catalog rows by `row_digest` and pairs them in order. From the artifact
it reads, per level, the witness lengths, the chunk count, the number of
groups, the aggregate opening (the claim count, and the largest arity
over the level's witness and its preceding groups), and the fold basis.

*The policy text is checked against the artifact.* The `policy` column is
a report, and the schedule is what the prover and the verifier run. The
script therefore also reads from the artifact everything the policy text
prints about a method, and requires the two to agree:

| Policy text | Artifact field it must equal |
|---|---|
| the `witness=` record's method, `s`, `dA`, and `sec` | the level's last group entry: `opening.opening_method`, the dimension and the kind of `profile.inner.matrix.security_route` |
| each `preN=` or `prefix=` record's method, `s`, `dA`, and `sec` | the preceding group entry in the same position |
| the level's `rel=` | `params.ring_relation_mode` |
| the witness record's `src=` | `params.source_encoding`, while the format has one |
| the terminal record's `dA` and `sec` | the dimension and the kind of the terminal's `inner.matrix.security_route` |
| the terminal record's method and `s`, from step 5 | the terminal's `opening_method` |

Before step 5 the artifact terminal has no `opening_method` field, and
the script rejects a row that carries one. From step 5 the field is
required. In final mode the script rejects an artifact level that carries
`source_encoding`, and, through the comparison, an artifact group or
terminal that names `EvaluationTrace`. An artifact with an unknown
method, route, relation mode, or source encoding is rejected.

The number of `EvaluationTrace` records of a row, which decides
`--packing-only`, is counted from the artifact's methods after this
comparison and not from the policy text. A catalog whose policy text
prints packing for a schedule that keeps an `EvaluationTrace` fold or
terminal is rejected in every mode, and cannot pass the precondition of
step 6.

The three modes of `opening_method_census.py`:

- `--mode historical` (the default) accepts the base format. It requires
  `k s | d_A` for a packing record, `EvaluationTrace` at every
  reduced-evaluation fold, the Linf route at every packing fold, and an
  `EvaluationTrace` terminal. Its summary is the checked-in
  `opening-method-census-72d0519a4.txt`.
- `--mode transition --step N`, for `N` in `{2, 3, 4, 5}`, accepts the
  format of step `N` and only that format. Step 2 requires `k s | d_A`;
  from step 3 it requires `s | d_A`. Steps 2 and 3 still reject reduced
  evaluation at a packing fold and the L2 route at a packing fold; steps 4
  and 5 accept both. A packing record on the L2 route needs level 3 or
  later, one chunk, one group with one claim, and `s` in `{64, 128}`.
  Step 5 accepts
  either terminal method, and requires `s | d_A` for a packing terminal,
  with `s` in `{64, 128}` on the L2 route. In every step the `src` field
  of a record must be the encoding that the record's own method reads
  (tensor exactly for the witness group of an `EvaluationTrace` fold at
  level 1 or later, or of an `EvaluationTrace` terminal, with `k > 1`),
  and `eor` must be the reduction's price for an `EvaluationTrace`
  consumer with `k > 1` and zero otherwise.
- `--mode transition --step 5 --packing-only --exceptions FILE` is the
  precondition of step 6, and the one rule that decides it. It passes
  exactly when the rows that still have an `EvaluationTrace` record are
  the rows of the exception list. The list is
  `specs/evidence/galois-collapsed-packing/step6-exceptions.tsv`, a TSV
  with the columns `family`, `logical_key`, `step5_proof_bytes`,
  `forced_packing_proof_bytes`, and `decision`. The script fails on a row
  with an `EvaluationTrace` record that the list does not name, on a
  listed row that is not in the catalog or selects only packing, on a
  listed row whose `step5_proof_bytes` differs from the catalog's
  `proof_bytes`, on a repeated row, on a size that is not a number, and
  on an empty `decision`. The file is checked in with its header and no
  entry. A maintainer adds an entry only with a recorded decision, and
  `decision` says where it is recorded.
- `--mode final` accepts the step-6 format. Every witness group,
  precommitted group, setup prefix, and terminal is a packing record. A
  record that carries `src` or `eor` is rejected as having an unknown
  field, and so is an `ET` record. With `--exceptions FILE` it also
  requires every listed row to be in the catalog with `proof_bytes` equal
  to the entry's `forced_packing_proof_bytes`.

Every mode also checks what holds in every format:

- The catalog has at least one row, and no `(family, logical_key)`
  repeats. A header-only catalog fails.
- The catalog and the artifact directory have the same families and the
  same number of rows per family.
- The artifact's `protocol_epoch` is the one of the mode: 6 for the base
  catalog, `N + 5` after step `N`, and 11 after step 6. A catalog of one
  step is therefore rejected under every other step, including steps 2
  to 4, whose record formats overlap.
- Per level, the catalog's input length, output length, chunk count, and
  number of group records equal the artifact's, and every chunk count is
  at least one.
- The level names are consecutive, a level's input length is the previous
  level's output length, the terminal's input is the last output, folds 0
  and 1 and every multi-chunk fold use packing, the group records of one
  level use one method, reduced evaluation starts at level 2 or later
  with one chunk and no setup prefix and is not followed by quotient
  lift, and the `cutover` field names the first reduced level.
- For an `EvaluationTrace` consumer with `k > 1`, `eor` equals the price
  of the level's aggregate opening,
  `16 * (claims * (k + 1) + 2 * (arity - log2 k))` bytes, with the claim
  count and the arity read from the artifact. A level that opens its
  witness and a setup prefix has two claims.
- Every artifact group has a positive integer polynomial count, and the
  witness group of every recursive level has the count one. The claim
  count of a level is the sum of the serialized counts of all its
  groups, the level's own witness included. A root witness group keeps
  its serialized count.
- A record on the L2 route meets the occurrence rule of
  [L2 route for packing folds](#l2-route-for-packing-folds): level 3 or
  later, one chunk, one group with one claim, a fold basis of at least 8,
  and a certified family at the route's dimension. The claim count is
  the serialized one. A sole witness group that stores two polynomials
  is therefore rejected, for an `EvaluationTrace` fold and for a packing
  fold, in every mode and under `--packing-only`. The
  terminal's level is the number of nonterminal levels. A terminal that follows only
  levels 0 and 1 is therefore at level 2 and is rejected on the L2
  route.
- Every policy record equals its artifact group, and the terminal record
  its artifact terminal, as the table above states.
- A record with a missing, repeated, or unknown field is rejected.

`--l2-dimensions` prints, in every mode, the number of A matrices on the
L2 route by profile, kind (nonterminal fold or terminal), and A-ring
dimension, and lists the L2 folds whose dimension is not the most common
one of their profile. `--witness-polynomials` prints, in every mode, the
number of witness groups by profile, kind (root or recursive level), and
serialized polynomial count.

The transition and final modes are tested on fixtures in the script's
`--self-test` and not on a real catalog, because no catalog of those
steps exists yet. Each step's PR runs its mode on the catalog it
regenerates. The self-test has rejecting fixtures for a witness record, a
precommitted record, a setup-prefix record, and a terminal record that
disagree with the artifact; for a step-5 policy that prints a packing
terminal with `s = d_A` over an artifact terminal that names
`EvaluationTrace`; for a step-5 policy that prints packing everywhere
over a schedule that keeps its `EvaluationTrace` folds and terminal, alone
and under `--packing-only`; and for a final-mode artifact that carries
`source_encoding` or names `EvaluationTrace`.

#### Serialization and versions

*Order and versions.* The six steps land in the order 1 to 6, each on
the one before. No step is skipped and no two are swapped. Each of steps
2 to 6 changes which schedules are valid or what a schedule means, and
each therefore raises `PROTOCOL_VERSION` and `AKITA_INSTANCE_DESCRIPTOR_VERSION` by
one. The values today are 8 and 6
(`crates/akita-transcript/src/proof_stream.rs`,
`crates/akita-params/src/descriptor_bytes.rs`):

| After step | `PROTOCOL_VERSION` | `AKITA_INSTANCE_DESCRIPTOR_VERSION` and `.aks` `protocol_epoch` | Tags | `GRINDING_QUERY_POLICY_REVISION` |
|---|---|---|---|---|
| base, and 1 | 8 | 6 | `v8` | 5 |
| 2 | 9 | 7 | `v9` | 6 |
| 3 | 10 | 8 | `v10` | 6 |
| 4 | 11 | 9 | `v11` | 6 |
| 5 | 12 | 10 | `v12` | 6 |
| 6 | 13 | 11 | `v13` | 7 |

`GRINDING_ENCODING_VERSION` stays 5 and `FOLD_COORDINATE_ORACLE_REVISION`
stays 2 at every step. The `.aks` envelope's own `version` field
(`ARTIFACT_VERSION`) stays 1: the envelope does not change.

"Tags" are the five strings that spell the protocol version. Each step
replaces the version number in all five:

| Constant | Value today |
|---|---|
| `PROTOCOL_TAG` | `akita-pcs/transcript/v8/sha3` or `akita-pcs/transcript/v8/keccak` |
| `STANDALONE_SESSION_TAG` | `akita-pcs/standalone-session/v8` |
| `COMMITMENT_DIGEST_TAG` | `akita-pcs/commitment-digest/v8` |
| `CONTEXT_DOMAIN` | `akita-pcs/native-context/v8` |
| `FIELD_DIGEST_TAG` | `akita-pcs/field-digest/v8` |

They are in `crates/akita-transcript/src/proof_stream.rs` and
`proof_stream/digest.rs`. A test asserts, for the step's version `N`,
that each of the five constants contains `/vN`, in the manner of the
existing tag tests in `crates/akita-transcript/src/proof_stream/tests.rs`.

*What each step permits.* One table for the whole transition. A cell
names what a schedule of that step may select; "ET" is `EvaluationTrace`
and "PACK" is packing.

| After step | Methods at folds | Methods at the terminal | Relation mode of a packing fold | Route of a packing fold | Source encodings | Committed width of a packing group | Admission | Grinding sites |
|---|---|---|---|---|---|---|---|---|
| base, and 1 | ET, PACK | ET | quotient lift | Linf | canonical, tensor | `k s` | `k s` divides `d_A`, `d_D` divides `k s` | reduction sites |
| 2 | ET, PACK | ET | quotient lift | Linf | canonical, tensor | `s` | as at base | adds `CollapseChallenge` at packing folds with `k > 1` |
| 3 | ET, PACK | ET | quotient lift | Linf | canonical, tensor | `s` | `s` divides `d_A` | as at step 2 |
| 4 | ET, PACK | ET | quotient lift, reduced evaluation | Linf, L2 | canonical, tensor | `s` | as at step 3 | as at step 2 |
| 5 | ET, PACK | ET, PACK | as at step 4 | as at step 4 | canonical, tensor | `s` | as at step 3 | adds `CollapseChallenge` at a packing terminal with `k > 1` |
| 6 | PACK | PACK | as at step 4 | as at step 4 | canonical | `s` | as at step 3 | reduction sites retired |

Through step 5 an `EvaluationTrace` consumer with `k > 1` runs the
extension opening reduction and reads its recursive witness as a tensor
source. Every other consumer reads a canonical source. A setup-prefix
group and a precommitted group are canonical for every consumer at every
step, including an `EvaluationTrace` consumer with `k > 1`; schedule
validation fixes that today (`crates/akita-params/src/schedule.rs`).
Folds 0 and 1 and every multi-chunk fold use packing with quotient lift
at every step.

*Rejection of the previous step.* Each step's PR checks in fixtures made
at the step before it (one proof, one `.aks` artifact, and one instance
descriptor per profile) and asserts that the new code rejects them:

- The artifact loader rejects the old `.aks` file, because its
  `protocol_epoch` is not the current `AKITA_INSTANCE_DESCRIPTOR_VERSION`
  (`crates/akita-schedules/src/artifact.rs`). Steps 5 and 6 also change
  the schema, and the loader denies unknown and missing fields.
- The old descriptor bytes differ from the new ones for the same logical
  schedule, and the instance digests differ with them. A test asserts the
  inequality.
- The verifier rejects the old proof. This spec does not promise where:
  the changed tags are inputs to the challenges the verifier derives, and
  a grind check, a relation check, or the end-of-stream check then fails.
  The test asserts the rejection and, separately, that the absorbed tags
  differ.

The encodings change as follows.

- **Descriptor bytes, step 2.** `OpeningMethod` keeps its encoding
  (`OpeningMethod::append_descriptor_bytes`,
  `crates/akita-params/src/layout/params/precommitted.rs`): `0x00` for
  `EvaluationTrace`, and `0x01` followed by `s` as a little-endian `u64`
  for packing. The descriptor changes through the grinding plan digest
  (new site, discriminator 17, and the policy revision; see
  [Transcript order](#transcript-order)) and through the descriptor
  version.
- **Descriptor bytes, steps 3 and 4.** The layout is unchanged. The
  descriptor version changes, and the bytes of a schedule that selects a
  newly admitted candidate differ through the existing fields: the opening
  method, the ring relation mode, the challenge configuration, and the
  norm proof shape.
- **Descriptor bytes, step 5.** The terminal's descriptor gains the
  opening method after the group bytes, as
  [Packing terminal](#packing-terminal) specifies.
- **Descriptor bytes, step 6.** The source-encoding bytes leave the
  descriptor. The opening method keeps `0x01` followed by `s`, at the
  folds and at the terminal; `0x00` is reserved. The retired grinding and
  transcript values are listed under
  [Transcript order](#transcript-order).
- **Schedule artifacts.** The `.aks` files are JSON. Because their
  envelope's `protocol_epoch` is `AKITA_INSTANCE_DESCRIPTOR_VERSION`, at
  every step the loader rejects every artifact of the step before. Steps 2 to 4
  keep the schema. Step 5 adds the required `opening_method` field to the
  terminal record. Step 6 removes the `source_encoding` field from the
  fold parameters, and an artifact that names `EvaluationTrace` or carries
  `source_encoding` fails to load. At every step every catalog family is
  regenerated with `scripts/generate-schedule-artifacts.sh` and validated
  with its `--check-catalog` mode and the CI drift job. In step 2 the
  fp128 rows are expected to keep their schedules; from step 3 they may
  change.
- **Binary verifier view.** `to_verifier_view` and `from_verifier_view`
  (`crates/akita-schedules/src/artifact/verifier_view.rs`) carry, in a
  postcard encoding, the row digest of every row of the catalog and the
  parameters of the selected rows only. A view of a proper subset of the
  rows holds fewer schedules than the `.aks` file and reproduces the same
  catalog digest. Postcard writes struct
  fields in declaration order with no names, and an enum variant as its
  index. A view starts with the magic `AKSCVFY2`, whose last byte is the
  view's format version, and the `protocol_epoch`; the loader decodes
  those two fields alone and rejects a view of another format or epoch
  before it decodes a row. The steps change the view as follows:

  | After step | Magic | Row encoding |
  |---|---|---|
  | 2, 3, 4 | `AKSCVFY2` | unchanged; the epoch alone rejects the view of the step before |
  | 5 | `AKSCVFY3` | `TerminalFoldParams` gains `opening_method` after `fold` and before `fold_challenge_config`; `OpeningMethod` keeps variant index 0 for `EvaluationTrace` and 1 for packing |
  | 6 | `AKSCVFY4` | the `source_encoding` field leaves the fold parameters (`crates/akita-params/src/layout/params.rs`); `OpeningMethod` has the single variant `SubringCoefficientPacking`, at variant index 0 |

  At step 6 the single variant moves to index 0 in the binary view. Its
  JSON form in the `.aks` file and its descriptor tag `0x01` do not
  change, because JSON names the variant and the descriptor encoding is
  written by hand. A step-6 loader therefore rejects a view whose method
  index is 1 as an unknown variant. The loader also rejects trailing
  bytes after the last row. Every view is regenerated at steps 5 and 6,
  with golden bytes as the acceptance criteria require.
- **Proof bytes.** From step 2 the proof stream gains the collapse message
  at a fixed position with a fixed, schedule-derived count and no length
  prefix, each element in the canonical extension-field encoding. A short
  read, a non-canonical field element, or a failed grind check is an
  error. From step 5 the same holds at a packing terminal, whose
  partial-opening payload has `(B - 1) s` base-field elements. Step 6
  removes the messages and nonces of the extension opening reduction from
  every proof.
- **Golden values.** Golden transcript digests, golden descriptor bytes,
  and schedule artifacts are regenerated in the PR of each step from 2 to
  6.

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
| Planner | `crates/akita-planner/src/schedule_params/candidate/opening.rs`, `schedule_params/suffix_dp/candidates.rs`, `bin/catalog_policy_report.rs`, `bin/catalog_snapshot.rs`, `bin/gen_schedule_artifacts.rs` | admission, pricing, reports, the `--packing-only` option (step 5) |
| Reduced packing | `crates/akita-params/src/ring_relation_mode.rs`, `schedule.rs`, `witness/tail.rs`, `crates/akita-types/src/proof/coefficient_packing_relation.rs`, `crates/akita-verifier/src/relation/mod.rs`, `setup_contribution/structured_reduced.rs`, `crates/akita-cpu-backend/src/opaque/relation_weights/compiler.rs`, `relation_weights/reduced_dense.rs`, `stage2.rs`, `crates/akita-planner/src/schedule_params/relation_transition.rs`, `suffix_dp/candidates.rs`, `candidate/recursive/views.rs` | reduced consistency row, kernel at dimension `s`, eligibility, the nine rejection sites, packing in the reduced suffix, purpose of packing work, forced schedules |
| L2 route | `crates/akita-challenges/src/fold_draw.rs`, `crates/akita-params/src/layout/subring_packing_geometry.rs`, `schedule.rs`, `layout/params/precommitted.rs`, `crates/akita-types/src/proof/fold_challenges.rs`, `proof/ring_relation.rs`, `crates/akita-schedules/src/candidate.rs`, `audit.rs`, `artifact.rs`, `crates/akita-planner/src/schedule_params/candidate/opening.rs`, `candidate/recursive.rs`, `recursive/frontier.rs`, `recursive/views.rs`, `recursive/oracle.rs`, `suffix_dp/candidates.rs`, `suffix_dp/terminal.rs` | the resolver `for_packing_route` and every boundary of its table, a geometry without a challenge configuration, the challenge dimension and the group count in the L2 candidate geometry, the occurrence rule at every boundary of its table, the L2 candidate rule for packing folds at its five callers, the extended reference enumeration, audit replay at dimension `s` |
| SIS coverage | `crates/akita-params/src/sis/coverage.rs`, `sis/ajtai_key/table.rs`, `sis/l2_table.rs` | no change; step 3 relies on the existing round-up |
| Response model | `crates/akita-planner/src/response_model.rs`, `schedule_params/suffix_dp/source.rs`, `suffix_dp/state.rs`, `crates/akita-prover/src/protocol/fold_grind.rs` | rounded logical source moments from step 2, tensor transform and second rounding by the consumer, method in the keys, grouping fields of the diagnostics events |
| Benchmark report | `scripts/profile_bench_report.py`, `scripts/tests/test_profile_bench_report.py` | the review report with the per-run values and the medians of peak memory and proof length (step 2) |
| Terminal | `crates/akita-params/src/schedule.rs`, `schedule/descriptor.rs`, `layout/tail_segments.rs`, `transcript_grinding/plan.rs`, `crates/akita-prover/src/protocol/prove/suffix.rs`, `protocol/fold_grind.rs`, `crates/akita-cpu-backend/src/opaque/recursive/commit.rs`, `crates/akita-verifier/src/fold/terminal.rs`, `terminal/direct.rs`, `crates/akita-schedules/src/artifact.rs`, `artifact/verifier_view.rs`, `runtime.rs`, `crates/akita-planner/src/schedule_params/suffix_dp/terminal.rs`, `candidate/recursive.rs`, `bin/catalog_policy_report.rs` | `opening_method` field, its descriptor bytes, and its place in the binary verifier view; collapse at the terminal; checks in `S`; one conversion per draw; two recoveries; source commitment by method; pricing; terminal candidates; terminal record of the catalog report |
| Removal | the files that `removal_inventory.py` lists (see [Removing `EvaluationTrace` and the extension opening reduction](#removing-evaluationtrace-and-the-extension-opening-reduction)), and `crates/akita-params/src/schedule/profiles.rs`, `layout/params.rs`, `layout/params/precommitted.rs`, `transcript_grinding.rs`, `transcript_grinding/plan.rs`, `crates/akita-transcript/src/proof_stream.rs`, `crates/akita-planner/src/response_model.rs`, `crates/akita-schedules/src/artifact/verifier_view.rs`, `fuzz/src/targets/challenges.rs`, `profile/akita-recursion/glue/src/wire/tests.rs` | deletion, the two renames, retired values, the consumers outside `crates/` |

### Alternatives Considered

1. **Collapse to an intermediate field of degree `k' < k`.** The partial
   opening then lives in `E` tensored over that field with `S` and has
   `(k / k') s` coordinates, and the `z_hat` weight still needs `k` terms.
   Full collapse is admissible whenever `2k | s` and gives the smallest
   width. Building a second collapse depth is a complexity decision; this
   spec makes no measured claim about it.
2. **Tail weights inside the functional.** Placing `V_r` in `lambda`
   instead of `U` gives a collapse message with the same count of
   elements of `E` and the same interpolation degree. The transmitted
   extra evaluations can differ: the entry `M[r][r']` then carries `V_r`
   where the adopted table carries `V_(r')`. The diagonal values `A_r`
   are the same, and the off-diagonal entries, which enter
   `H(t_k), ..., H(t_(2k-2))`, need not agree. The alternative also
   makes the prover multiply in `S` once per branch and pair. With `V_r`
   in `U`, the collapsed partial opening comes from the uncollapsed one
   by coordinate maps alone.
3. **Binary-tree collapse.** The `k` branches are merged in `log2(k)`
   rounds. In each round the prover sends one cross term per pair of
   adjacent nodes and the verifier draws a challenge. It sends the same
   `2(k - 1)` elements. At `k = 2` it is this spec's collapse up to the
   choice of nodes. At `k = 4` it uses two challenges with bad fraction
   `2 / |E|` each, hence two grinding entries of 2 bits and two nonces,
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
11. **Keep `EvaluationTrace` for `k = 1`.** The base-field profile pays no
    extension opening reduction and uses no tensor encoding. It therefore gains
    no bytes from the removal. Keeping the method for it would keep two
    consistency rows, two terminal paths, and two draw domains in the
    prover and the verifier for one profile. Rejected under the
    single-source rule, with the fp128 comparison as the gate.
12. **Keep the extension opening reduction and move it under packing.**
    The reduction turns an `E`-valued claim into a base-field-compatible
    one with a sum-check of `opening_vars - log2(k)` rounds, at two
    elements of `E` per round. The collapse does the same job for packing
    with `2(k - 1)` elements and one challenge, because the partial
    openings already carry the `Y` direction. Rejected.
13. **A packing terminal that commits its partial openings.** The terminal
    exists to end the recursion with clear values. Committing would add a
    D matrix and a relation at the last level. Rejected.
14. **Allow the L2 route only at `s = d_A`.** That is the case with no new
    argument, since the embedding is the identity. Because the
    operator-norm identity for `s < d_A` is already proved and tested by
    the packing spec, excluding it would only shrink the planner's domain. Rejected.
15. **Compare an L2 packing candidate with the production Linf candidate
    at the same geometry.** The second automated review on `6afc70e8b`
    suggested this comparator. It is the candidate a schedule could
    actually select, which makes the rule easy to state. At `s = 128` the
    production shell and the L2 shell are equal, and the two comparators
    are priced with the same configuration. At `s = 64` they are priced
    with different shells, `(31, 10)` and `(31, 11)`. Which of the two
    admits more L2 candidates is not established: the configuration
    enters the core's digit sizing, model bounds, and table coverage as
    well as its rank, and nothing has enumerated the two candidate sets.
    Not adopted, for continuity: this spec keeps the comparator of
    `append_selective_l2_candidates` and states it exactly
    ([L2 route for packing folds](#l2-route-for-packing-folds)), so that
    step 4 changes the opening method of an L2 fold and not the rule that
    prunes its candidates. A later change may replace the comparator for
    every fold at once, with a catalog comparison.
16. **Keep the challenge configuration in the packing geometry and add a
    second geometry for the L2 route.** The geometry would then carry the
    resolved configuration and policy. Every reader would still have to
    know which of the two it holds. Rejected in favor of a geometry that
    depends on dimensions only and one resolver that takes the route.
17. **Carry unrounded logical source moments in the search state.** The
    third automated review recommended this order: the state holds the
    accumulated logical components without rounding, and the consumer
    applies the tensor transform and rounds once. It reproduces `main`'s
    numbers for an `EvaluationTrace` consumer exactly. Not adopted: the
    source moment is part of the state of the suffix search, and `main`
    rounds it to seven significant bits to keep that state domain bounded
    and reusable (`SourceMomentEstimate::from_components`). An unrounded
    state would give up that bound for every profile, in order to keep
    the numbers of a consumer that step 6 deletes. The adopted order
    rounds the state and lets an `EvaluationTrace` consumer round a
    second time. For identical incoming logical components at one
    consumer, that never lowers its moment below `main`'s. No ordering is
    claimed across different predecessor states
    ([Source encoding](#source-encoding)).

## Documentation

- The cutover PR updates
  [`book/src/how/proving/root-fold-ring-switch.md`](../book/src/how/proving/root-fold-ring-switch.md),
  [`book/src/how/transcript.md`](../book/src/how/transcript.md), and
  [`book/src/how/verification.md`](../book/src/how/verification.md), and the
  packing spec's sections on the partial opening, scalar opening,
  consistency quotient, B and D rows, Stage 2 terms, transcript order,
  candidate admission, and non-goals.
- Step 4 updates
  [`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md)
  and [`book/src/how/proving/ring-relation-checking.md`](../book/src/how/proving/ring-relation-checking.md):
  reduced evaluation no longer requires `EvaluationTrace`, and the packing
  consistency row has a reduced form. It also updates the packing spec's
  rule that every packing fold uses the Linf route.
- Step 5 updates the terminal page of the Book,
  [`book/src/how/verifying/terminal.md`](../book/src/how/verifying/terminal.md):
  its sections on the two ring checks, the recovery of the scalar opening,
  the sparse products and the A matrix, and the recomputation of the last
  block describe the packing terminal, the check `A z` on the raw response
  against the check on `G z`, and the two recoveries. It also updates the
  terminal summary in
  [`book/src/how/verification.md`](../book/src/how/verification.md) and
  [`specs/recompute-last-terminal-block.md`](recompute-last-terminal-block.md).
- Step 6 removes the Book and spec text that describes `EvaluationTrace`,
  the tensor source encoding, and the extension opening reduction,
  including
  [`book/src/how/proving/field-ring-reduction.md`](../book/src/how/proving/field-ring-reduction.md)
  and
  [`book/src/how/proving/extension-opening-reduction.md`](../book/src/how/proving/extension-opening-reduction.md),
  and archives the specs that only describe them per `specs/PRUNING.md`.
- When this spec is approved, add it to the live set in
  `specs/PRUNING.md`, `book/src/foundations/spec-index.md`, and
  `scripts/check-spec-references.sh`.
- After the cutover lands and the Book chapter carries the protocol, fold
  this record into the packing spec or archive it per `specs/PRUNING.md`.

## Execution

All PRs target `main`. The steps land in the order 1 to 6. Each of steps
2 to 6 raises the versions and tags of its line in the version table of
[Serialization and versions](#serialization-and-versions), checks in the
rejection fixtures of the step before it, regenerates the catalogs and
the golden values, runs `opening_method_census.py` in the mode for the
step, and reports the benchmark under the rule of
[Performance](#performance).

1. **Field maps and reference model.** Frobenius table, `P`, the Rust
   reference model, and their tests. No protocol change.
2. **Collapse cutover.** Geometry and D source units, relation, prover,
   verifier, event order, grinding plan, pricing, version bumps,
   regenerated catalogs and golden digests, the `step2-` comparison files,
   and the documentation updates. The admission predicate stays
   `k s | d_A` and `d_D | k s`. The response model carries rounded
   logical source moments from this step, and the consumer applies the
   tensor transform in the numerical order of
   [Source encoding](#source-encoding); the two-consumer tests and the
   rounding tests land here. The tests that read `packing_factor()`
   move to the stride ([Acceptance Criteria](#acceptance-criteria)).
   The benchmark script gains the review
   report with the medians of peak memory and proof length
   ([Performance](#performance)), with its test.
3. **Wider admission.** Change the admission predicate to `s | d_A` with no
   condition between `d_D` and `s`, for every `k`. The SIS tables and
   their coverage rule do not change
   ([Planner, geometry, and pricing](#planner-geometry-and-pricing)).
   Regenerate the catalogs and check in the `step3-` comparison files.
   Migrate the tests that encode the old predicate: the geometry rejection
   of `(k, d_A, s) = (4, 128, 64)` in
   `crates/akita-params/src/layout/subring_packing_geometry.rs`, the
   exact-domain tests in
   `crates/akita-planner/src/schedule_params/candidate/opening.rs`, and
   the fp32 W2R1 fixture in
   `crates/akita-planner/src/test/adaptive_search.rs` that treats an
   all-128 dimension domain as an infeasible packing domain. The
   registered dimensions that divide `d_A` no longer depend on `k`.
   Replace the W2R1 fixture by a constrained packing domain that is empty
   under the new predicate, and compare the production search with the
   unpruned search on the newly admitted 128-dimensional domain. Keep the
   negative tests for unregistered dimensions and for dimensions that do
   not divide `d_A`.
4. **Reduced evaluation and the L2 route for packing folds.** The reduced
   consistency row at the nine code sites of
   [Packing under reduced evaluation](#packing-under-reduced-evaluation),
   the kernel at dimension `s`, packing in the reduced suffix, the route
   resolver and every boundary of its table, the geometry without a
   challenge configuration, the challenge dimension in the L2 candidate
   geometry and in the audit, the occurrence rule at every boundary of
   its table and for both methods, the L2 candidate rule with the
   extended reference enumeration, the reduced-opening and
   method-selection test migrations listed under
   [Acceptance Criteria](#acceptance-criteria), and the forced
   schedules. `EvaluationTrace` stays selectable. Regenerate the catalogs,
   check in the `step4-` files, and run the response diagnostics of
   [Source encoding](#source-encoding) for the fold groups.
5. **Packing terminal.** The terminal's `opening_method` field, its
   descriptor bytes and its place in the binary verifier view, the
   collapse at the terminal, the checks in `S`, the one conversion per
   draw and the two recoveries, the source commitment prepared by the
   terminal's method, pricing, the method in the planner's keys, the
   planner's terminal candidates, and the `--packing-only` option of
   `gen_schedule_artifacts`. The evaluation-trace terminal stays
   selectable. Regenerate the catalogs, check in the `step5-` files, and
   run the response diagnostics for the fold and terminal groups.
6. **Removal.** Delete `EvaluationTrace`, the tensor source encoding, and
   the extension opening reduction, with the schema, verifier-view, and
   descriptor changes under
   [Serialization and versions](#serialization-and-versions) and the
   retired values under [Transcript order](#transcript-order). Regenerate
   the catalogs, check in the `step6-` files, run
   `removal_inventory.py --check-removed`, and run the response
   diagnostics again. Before this step starts, one command must pass on
   the `step5-` catalog:

   ```text
   opening_method_census.py --mode transition --step 5 --packing-only \
       --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv
   ```

   It passes when the rows that still select `EvaluationTrace` somewhere
   are exactly the rows of the exception file
   ([Catalog report](#catalog-report)). The file starts empty, and the
   command therefore first passes only when every fold and terminal of
   every row selects packing. If it fails, step 5 is not finished: the planner's
   candidate set or its pricing is corrected there, under the rules of
   this spec, or a maintainer records a decision on a remaining row and
   adds its entry, with the proof bytes that `--packing-only` generation
   gives the row. After step 6 regenerates the catalog,
   `opening_method_census.py --mode final --exceptions` on the same file
   checks that each listed row has the proof bytes its entry predicted.

Step 2 is one PR because the prover, verifier, and catalogs must change
together for the test pass to stay green. Each of steps 2 to 6 checks in
its own comparison under its own file names, which lets a reader see the
effect of each change separately. Step 5 builds on step 4: the packing
terminal uses the route resolver that step 4 introduces and the logical
source moments that step 2 introduces. Step 6 needs all of them.

## References

- [`specs/subring-coefficient-packing.md`](subring-coefficient-packing.md):
  the method this spec amends.
- [`specs/transcript-grinding.md`](transcript-grinding.md): grinding plan,
  challenge sites, and fold extraction.
- [`specs/quotient-free-tail-ring-relations.md`](quotient-free-tail-ring-relations.md):
  reduced evaluation. This spec gives the packing consistency row its
  reduced form and removes that spec's requirement of `EvaluationTrace`.
- Tier-1 proof-size spec, [#612](https://github.com/LayerZero-Labs/akita/pull/612):
  SIS table granularity and the Rice parameter, which decide how much of
  the lower response bound turns into bytes.
- [`docs/branches.md`](../docs/branches.md): base-branch rule for protocol
  changes.
- Lyubashevsky and Seiler, "Short, Invertible Elements in Partially Splitting
  Cyclotomic Rings and Applications to Lattice-Based Zero-Knowledge Proofs"
  (LS18), for the unit-difference condition.
