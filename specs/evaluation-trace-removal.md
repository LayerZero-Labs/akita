# Spec: Removal of EvaluationTrace and the extension opening reduction

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#611](https://github.com/LayerZero-Labs/akita/pull/611) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | book/src/how/proving/root-fold-ring-switch.md |

This is the last of four specs that make `SubringCoefficientPacking` the only
opening method. It is step 6 of the order in
[`galois-collapse.md`](galois-collapse.md). It also states the source-moment
rule that the planner follows from step 2, because that rule exists only as
long as two opening methods do.

## Summary

After steps 1 to 5 every fold and the terminal can use packing. This step
deletes what only the `EvaluationTrace` method needs: the method itself, the
tensor encoding of a recursive witness, and the extension opening reduction,
a sum-check that turns an extension-field opening claim into a base-field one
before every `EvaluationTrace` fold and terminal on fp32 and fp64.

At unchanged geometry, with every `EvaluationTrace` fold replaced by a
packing fold with `s = d_A`, the series removes 330 to 2,498 bytes per fp32
proof (mean 1,723) and 1,606 to 2,850 bytes per fp64 proof (mean 2,243), and
nothing on fp128. That is the reduction's fixed message bytes less the
collapse messages that replace it. It also removes 16 to 94 grinding entries
per proof, whose nonces are not in those numbers, and deletes 4,150 lines of
Rust in whole files.

## Intent

### Goal

Make `SubringCoefficientPacking` the only opening method in the prover, the
verifier, the planner, the schedule format, and the descriptor, and delete
the tensor source encoding and the extension opening reduction with it.

### Invariants

- **Nothing selects the removed method first.** Step 6 starts only when the
  [gate](#the-step-6-gate) passes on the step-5 catalog.
- **Source moments follow the consumer.** From step 2 the planner's search
  state holds the rounded logical source moments of a recursive witness, and
  only an `EvaluationTrace` consumer with `k > 1` applies the tensor factor
  ([rule](#source-encoding-and-the-response-model)).
- **Canonical sources stay canonical.** A setup-prefix source and a
  precommitted source never receive the tensor factor, under either method.
- **`k = 1` is equivalent.** An `EvaluationTrace` fold at `k = 1` becomes a
  packing fold with `s = d_A`, which has the same coordinates, challenge
  family, and stages. Every fp128 row whose bytes change is listed.
- **Retired values stay reserved.** No later change reuses a retired
  discriminator, tag, or site family.
- **Removal is checked by a script.** `removal_inventory.py --check-removed`
  passes: no removed file and no removed name remains in tracked Rust.
- **Old artifacts are rejected.** A step-5 proof, descriptor, `.aks`
  artifact, or binary verifier view fails validation.

### Non-Goals

- Bytes from the lower modeled energy. Removing the tensor factor lowers the
  modeled mean energy of a recursive witness by `k / (2k - 1)` before
  rounding. Whether that lowers a rank or a Rice parameter depends on the
  granularity of the SIS table and the Rice parameter, which the proof-size
  specs of [#612](https://github.com/LayerZero-Labs/akita/pull/612) address.
  This spec claims no bytes for it.
- Keeping `EvaluationTrace` for any profile
  ([Alternatives](#alternatives-considered)).

## Evaluation

### Acceptance Criteria

- [ ] From step 2, the planner prices the same predecessor for a packing and
      an `EvaluationTrace` consumer with the same two results in either
      enumeration order, and its pruned search equals the reference search.
- [ ] The gate command passes on the step-5 catalog before step 6 starts.
- [ ] After step 6, `removal_inventory.py --check-removed` passes, and
      `opening_method_census.py --mode final --exceptions` passes on the
      step-6 catalog.
- [ ] The step-6 comparison lists every row, on every profile, whose proof
      bytes grow against step 5, each with a maintainer decision.
- [ ] Honest proofs verify for one row of every catalog family on every
      profile, and the serialized proof length is at most the planner's
      price.
- [ ] The verifier and both artifact loaders reject every retired value:
      `OpeningMethod` tag `0x00`, `GrindingSite` discriminators 1 and 2,
      `SumcheckProtocol` tag 0, and a `source_encoding` field.
- [ ] The response diagnostics pass on the step-6 catalog.
- [ ] `./scripts/check-doc-guardrails.sh` passes after the Book pages and
      specs of the deleted mechanisms are removed or archived.

### Testing Strategy

The census script and the inventory script carry this step.
[`opening_method_census.py`](evidence/galois-collapsed-packing/opening_method_census.py)
compares every catalog record with its `.aks` artifact, in a transition mode
per step and a final mode. Its transition and final modes have run on
fixtures only. [`removal_inventory.py`](evidence/galois-collapsed-packing/removal_inventory.py)
lists what leaves and, with `--check-removed`, fails if any of it remains.
[`response_model_rules.py`](evidence/galois-collapsed-packing/response_model_rules.py)
checks the rounding statements below for every logical energy below `2^18`.

### Performance

`opening_method_census.py` reads the catalog at `72d0519a4` (20 fp32, 18
fp64, and 88 fp128 rows) and recomputes each number from the `.aks` artifact
([output](evidence/galois-collapsed-packing/opening-method-census-72d0519a4.txt)).

| Per proof | fp32 (`k = 4`) | fp64 (`k = 2`) |
|---|---|---|
| Planner proof bytes | 41,849 to 311,682 | 66,513 to 78,136 |
| Opening reduction, nonterminal folds | 0 to 2,624 (mean 1,694) | 1,216 to 2,528 (mean 1,926) |
| Opening reduction, terminal | 560 to 688 | 560 |
| Collapse messages, every fold and the terminal | 196 to 686 | 170 to 272 |
| Removed less added | 330 to 2,498 (mean 1,723) | 1,606 to 2,850 (mean 2,243) |
| The same, percent of proof bytes | 0.1 to 3.4 (mean 2.4) | 2.4 to 3.8 (mean 3.0) |
| Grinding entries removed | 16 to 92 (mean 65) | 54 to 94 (mean 76) |
| Collapse entries added | 2 to 7 (mean 6) | 5 to 8 (mean 7) |

A collapse message is charged 98 bytes at `k = 4` and 34 at `k = 2`, with its
largest nonce. The reduction's side leaves out the nonces of its own grinding
entries, and the difference therefore understates what leaves the proof.
These are planner-side estimates at unchanged geometry and not measured
proofs. The planner re-selects the geometry at every step, and the step
comparisons, with the benchmark rule of
[`galois-collapse.md`](galois-collapse.md#performance), are the measurement.
fp128 has no opening reduction and no tensor encoding; its bytes are
expected to stay equal, which is not proved.

The reduction is also a sum-check over the whole source witness with
`opening_vars - log2(k)` rounds, preceded by a tensor packing pass. Both
leave the prover on the extension profiles. Their time is not measured.

## Design

### Architecture

#### Source encoding and the response model

`CommittedSourceEncoding::TensorSubfieldProjection` exists for one consumer.
An `EvaluationTrace` fold or terminal with `k > 1` reads its source through
`psi_embed`, which stores coordinate zero of each extension element once and
every other coordinate twice. The planner therefore multiplies the modeled
mean energy of a tensor-encoded recursive witness by `(2k - 1)/k`
(`tensor_packed_moments`): 7/4 on fp32 and 3/2 on fp64.

`main` applies that factor to every recursive witness on an extension
profile, before the consumer is chosen. A witness that a packing fold
consumes is therefore modeled too high by `(2k - 1)/k`. Step 2 corrects this.
From step 2 through step 5:

1. **The state holds rounded logical components.** `next_source_moment`
   accumulates the successor's components, applies no transform, and builds
   the state with one call of `SourceMomentEstimate::from_components`, which
   rounds upward to seven significant bits (`round_moment_up`).
2. **The consumer selects its representation.** An `EvaluationTrace`
   consumer with `k > 1` applies `tensor_packed_moments` to the rounded state
   and rounds once more. A packing consumer, and every consumer with `k = 1`,
   uses the state unchanged.
3. **Everything the consumer prices reads the selected representation:** the
   L2 and Linf caps, the digit and encoding estimates, and the response's
   contribution to the successor's components.
4. **Canonical sources stay canonical.** A setup-prefix source and a
   precommitted source reach `next_source_moment` untransformed.
5. **The successor is rounded once.** The tensor factor never enters a state.

Write `R` for the rounding, `T` for the transform, and `e` for the logical
energy one consumer receives. `main` selects `R(T(e))` for every consumer
with `k > 1`. Under this rule a packing consumer selects `R(e)` and an
`EvaluationTrace` consumer selects `R(T(R(e)))`, which is never below
`main`'s value for the same `e`; the largest ratio is 58/57 over the logical
energies below `2^18`
([`response-model-rules-72d0519a4.txt`](evidence/galois-collapsed-packing/response-model-rules-72d0519a4.txt)).
Example at `k = 4`: a logical energy of 129 gives 226 on `main`, 130 at a
packing consumer, and 228 at an `EvaluationTrace` consumer. Without the
second rounding an energy of 100 would give 175 against `main`'s 176. The
rule claims no ordering across different predecessor states, because a
consumer's selected representation enters its successor's components.

Two parents that differ only in their consumer's method reach the same
successor state. Every memoization and pruning key whose value depends on the
consumer therefore includes the consumer's `OpeningMethod` through step 5 and
its subring dimension afterwards. For a packing fold with `s < d_A` the Linf
peak model still uses ring dimension `d_A`, because the response is a vector
over the A ring.

From step 6 no consumer reads a tensor source. `tensor_packed_moments` and
the second rounding go, and the state is every consumer's representation.

#### What step 6 deletes

- **The method:** `OpeningMethod::EvaluationTrace`, `OpeningFamily`,
  `FoldChallengeDrawDomain::EvaluationTrace`, `RingMultiplierOpeningPoint`,
  the evaluation-trace relation files, `fold_requires_coefficient_packing`,
  and the terminal's hard-coded `EvaluationTrace` path.
- **The tensor encoding:** `CommittedSourceEncoding`, `psi_embed`,
  `pack_tensor_base_lift_i8_digits`, `recover_ring_subfield_inner_product`,
  and `tensor_packed_moments`. `embed_subfield`, which is `iota`, stays.
- **The opening reduction:** its prover, verifier, and backend files, its
  pricing, and the `append_eor` and terminal entries of the grinding plan.

`removal_inventory.py` lists the files at `72d0519a4`
([output](evidence/galois-collapsed-packing/removal-inventory-72d0519a4.txt)):
10 source files (3,816 lines) and 4 test or bench files (334 lines) leave
whole, and 2 shared files (1,457 lines) lose part. One shared file, the CPU
backend's `relation_range_image/evaluation_trace.rs`, keeps its packing items
and becomes `prepared_linear_terms.rs`. `--check-removed` requires that no
listed whole file exists, that neither shared file exists under its old path,
that both rename targets exist, and that no tracked Rust file, including the
fuzz and recursion-profile crates, contains a removed identifier
([list](evidence/galois-collapsed-packing/removal-identifiers-72d0519a4.tsv)).

#### Retired values

These values are retired and stay reserved:

- `GrindingSite` discriminators 1 (`ExtensionOpeningPoint`) and 2
  (`ExtensionOpeningClaimBatch`), with site families 101 and 102;
- `SumcheckProtocol` tag 0, for which `from_tag(0)` returns `None`;
- transcript site family 2, `SITE_FAMILY_EXTENSION_OPENING_REDUCTION`;
- `OpeningMethod` descriptor tag `0x00`. Packing keeps tag `0x01`.

`GRINDING_QUERY_POLICY_REVISION` rises from 6 to 7, because the site catalog
loses two sites. The [versions and tags](galois-collapse.md#versions) rise to
13, 11, and `v13`. The binary verifier view changes its magic from `AKSCVFY3`
to `AKSCVFY4`: the fold parameters lose `source_encoding`, and
`OpeningMethod` has one variant at index 0. The catalog's records lose their
`src` and `eor` fields, and the terminal record is
`T[method=PACK,s,input,dA,sec]`.

#### The step-6 gate

Step 6 starts only when this command passes on the step-5 catalog and its
artifacts:

```text
opening_method_census.py --mode transition --step 5 --packing-only \
    --exceptions specs/evidence/galois-collapsed-packing/step6-exceptions.tsv
```

It passes when the rows that still select `EvaluationTrace` at a fold or at
the terminal are exactly the rows of the
[exception file](evidence/galois-collapsed-packing/step6-exceptions.tsv). The
script reads what a row selects from its artifact schedule and not from the
policy text. The file is checked in with its header and no entry, and the
command therefore first passes only when every row selects packing
everywhere. If it fails, step 5 is not finished: the planner's candidates or
pricing are corrected there, or a maintainer records a decision for the row
and adds its entry. An entry names the row, its step-5 proof bytes, the proof
bytes that `gen_schedule_artifacts --packing-only` gives it, and where the
decision is recorded. After step 6 the final mode checks that each listed row
has the bytes its entry predicted.

#### What each component does

- **Prover and verifier:** have one opening path, one consistency row per
  relation mode, one terminal, and one draw domain for fold challenges.
- **Planner:** enumerates packing only. Its search state has no source
  encoding and no tensor factor.
- **Schedule format, audit, and loaders:** have no `source_encoding` field
  and reject the retired values.
- **Transcript:** no extension opening reduction runs before a fold or the
  terminal. The collapse of the first spec is the only opening preparation.

#### Security review

A maintainer security review must settle these before approval. The numbers
are those of the series.

- **14, removal.** No security statement depends on `EvaluationTrace`, the
  tensor encoding, or the extension opening reduction once every fold and the
  terminal use packing.
- **18 and 20, source representation during the transition.** From step 2
  through step 5 every consumer reads the source representation its
  predecessor bound, by group:
  - the recursive witness of an `EvaluationTrace` fold or terminal with
    `k > 1` is tensor-encoded;
  - the recursive witness of a packing fold or terminal, and of every
    consumer with `k = 1`, is canonical;
  - a setup-prefix group is canonical under either method, including inside
    an `EvaluationTrace` fold;
  - a precommitted group at the root is canonical.

  After step 6 every source is canonical. The clause that the authenticated
  schedule determines the terminal's method is in the
  [terminal spec](packing-terminal.md#security-review).

### Alternatives Considered

- **Keep `EvaluationTrace` for `k = 1`.** fp128 has no opening reduction and
  no tensor encoding, and gains no bytes from the removal. Keeping the
  method would keep two consistency rows, two terminal paths, and two draw
  domains for one profile. Rejected under the single-source rule, with the
  fp128 comparison as the gate.
- **Keep the opening reduction under packing.** The reduction costs a
  sum-check of `opening_vars - log2(k)` rounds at two extension elements per
  round. The collapse does the same job with `2(k - 1)` elements and one
  challenge, because the partial openings already carry the `Y` direction.
  Rejected.
- **Carry unrounded logical moments in the search state and round once at
  the consumer.** This order reproduces `main`'s numbers for an
  `EvaluationTrace` consumer exactly. Not adopted: `main` rounds the source
  moment to keep the state domain of the suffix search bounded and reusable.
  An unrounded state would give that up for every profile, to keep the
  numbers of a consumer that step 6 deletes.

## Documentation

Step 6 deletes `book/src/how/proving/field-ring-reduction.md` and
`book/src/how/proving/extension-opening-reduction.md`, updates the pages that
link to them, and archives the specs that only describe the deleted
mechanisms under [`specs/PRUNING.md`](PRUNING.md).

## Execution

The source-moment rule lands at step 2, with the collapse. Step 6 is one PR
after the gate passes: the deletions, the retired values, the versions and
the new view magic, the final catalog format, the regenerated catalogs, the
`step6-` comparison, `removal_inventory.py --check-removed`, the final census
mode, and the response diagnostics.

### Open points

- The effect of the corrected source moments, and of the second rounding at
  an `EvaluationTrace` consumer, on the step-2 catalog is not measured. The
  step-2 comparison lists every row it changes.
- The `k = 1` equivalence is an expectation. The fp128 comparison at step 6
  tests it.
- The nonce bytes of the removed grinding entries are not priced, and prover
  and verifier time are not measured.
- The transition and final census modes have run on fixtures only.
- The gate may fail for rows where packing costs more than `EvaluationTrace`
  under step 5's rules. Each such row needs a planner correction at step 5 or
  a maintainer decision.
- No part has had a maintainer security review.

## References

- [`galois-collapse.md`](galois-collapse.md),
  [`packing-fold-l2-route.md`](packing-fold-l2-route.md), and
  [`packing-terminal.md`](packing-terminal.md): the other three specs of the
  series.
- [`specs/evidence/galois-collapsed-packing/`](evidence/galois-collapsed-packing/README.md):
  the scripts, their outputs at `72d0519a4`, and the exception file.
