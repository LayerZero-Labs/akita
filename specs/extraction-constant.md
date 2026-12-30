# Spec: Extraction constant

| Field         | Value                          |
|---------------|--------------------------------|
| Author(s)     | Quang Dao                      |
| Created       | 2026-12-30                     |
| Status        | proposed                       |
| PR            | [#612](https://github.com/LayerZero-Labs/akita/pull/612) |
| Supersedes    |                                |
| Superseded-by |                                |
| Book-chapter  | how/security.md                |

## Summary

On the Euclidean route an A matrix is sized against the squared collision
norm `C * Gamma^2 * S`. `Gamma` is the operator-norm threshold of the
challenge family, `S` is the verifier's cap on the squared norm of the
response, and `C = 64` is the constant of the weak-binding extractor. That
extractor compares two accepted openings and loses a factor of two three
times.

This spec proposes an extractor that collects more accepting transcripts at
one challenge coordinate and bounds an average over pairs. It gives
`C = 256/9` (1.17 bits less squared norm) on every Euclidean-route matrix,
and `C = 1543/100` (2.05 bits less) on a fold with at most eight fold
challenges, where the fold pays for it with more grinding bits.

A planner prototype that re-planned all 126 catalog rows with
[finer SIS tables](finer-sis-tables.md) and `256/9` shortened the fp32 and
fp64 rows by about 3% at the median and 38 of 88 fp128 rows, and lengthened
none.

The extractor is not proven here. The spec states the construction, the list
of things a written proof must establish, and the mechanism by which a
schedule selects a constant. The planner policy allows only `64` until
maintainers accept the review.

## Intent

### Goal

Make the extraction constant a per-matrix value of the schedule, chosen by
the planner from a set that the planner policy allows, and specify what a
security review must establish before the policy allows `256/9` and
`1543/100`.

### Invariants

- **Nothing is selected before its review.** The policy allows a constant
  only after maintainers accept the review items it needs. A policy that
  allows only `64` sizes every matrix as today.
- **The schedule states the constant.** Every Euclidean-route matrix stores
  its constant in the instance descriptor. The verifier, the planner and the
  schedule audit compute the collision bound from that stored value with one
  function.
- **The audit recomputes.** It rejects a tag outside the policy's allowed
  set, a matrix that fails
  [matrix admission](finer-sis-tables.md#matrix-admission) at the recomputed
  bound, tag 2 on a fold with more than eight fold challenges, and a
  grinding entry whose loss factor does not follow from the tags.
- **A larger tag needs a strict gain.** The planner picks a smaller constant
  only where it lowers a rank or shortens the terminal.
- **The grinding plan carries the cost.** A fold with a `1543/100` matrix
  has `F + 1` more grinding bits, and the planner counts the wider nonce in
  the bytes it compares.
- **Unchanged.** The verifier's checks, the response cap `S`, the challenge
  families, the SIS estimator and the security target.

### Non-Goals

- Proving the extractor in this spec. The written proof is a separate
  document that maintainers review.
- Changing the constant of the infinity-norm route
  ([Alternatives](#alternatives-considered)).

## Evaluation

### Acceptance Criteria

- [ ] `role_a_collision_l2_sq_for_response_bound` takes the constant as an
      argument, and no other code computes the Euclidean collision bound.
- [ ] Under a policy that allows only `64`, every matrix keeps the key and
      rank it has in the PR before.
- [ ] With `256/9` allowed, a matrix whose rank is the same under both
      constants stores tag 0, and a matrix whose rank is lower under `256/9`
      stores tag 1.
- [ ] The audit rejects a descriptor with an unknown tag, a tag outside the
      allowed set, and a stored key that does not match the bound recomputed
      from the stored tag.
- [ ] A fold with eight fold challenges and tag 2 is accepted with the loss
      factor `8 * 2^9`. The same fold with nine challenges is rejected by
      the planner and by the audit, also when the nine are split over two
      groups.
- [ ] The written proof covers items 1 to 10 of the
      [review list](#review-list) before a PR sets the allowed set to
      `{64, 256/9}`, and all twelve before `{64, 256/9, 1543/100}`.
- [ ] Each enabling PR regenerates the catalog under the
      [byte limit](finer-sis-tables.md#no-row-gets-longer) and reports the
      change of `proof_bytes` per row, the matrices that changed tag, and
      the prover's grinding time on the folds that carry tag 2.

### Testing Strategy

Unit tests cover the bound function at each constant (rounding up, overflow
rejected), the allowed-set field, the selection rule where the rank does and
does not change, the descriptor round trip with each tag, and the loss
factor. Audit tests mutate a valid schedule: a wrong tag, a wrong key, a
wrong loss factor. An end-to-end test proves and verifies a schedule that
selects each allowed constant.

### Performance

The prototype patches the planner's pricing and re-plans all 126 catalog
rows. It does not produce proofs. Change of the catalog's `proof_bytes`
against `main`, with eighth-octave tables and `256/9` on every
Euclidean-route matrix
([`replan/results.txt`](evidence/tier1-proof-size-optimizations/replan/results.txt),
variant `ladder8-c256`):

| Profile | Rows | Median | Mean | Best row |
|---|---|---|---|---|
| fp32 | 20 | -3.23% | -2.76% | -5.49% |
| fp64 | 18 | -3.00% | -3.32% | -4.94% |
| fp128 | 88 | 0 | -0.58% | -6.47% |

No row grows. In the combined re-plan of the
[six specs](finer-sis-tables.md#how-the-six-specs-fit-together) the constant
accounts for about half of the fp64 gain: without it the fp64 median is
-3.65% in place of -6.50%.

`1543/100` needs a fold with at most eight fold challenges. Every
Euclidean-route terminal of the catalog has five to seven. Of the
nonterminal matrices, 28, 38 and 140 (fp32, fp64, fp128) are on such a fold
(census of the catalog). In the combined re-plan with `1543/100` on the
terminals only, all 18 fp64 terminals move from ring dimension 64 and rank 8
to ring dimension 128 and rank 3, and the fp64 range becomes -6.04% to
-8.69%. The prototype does not price the added grinding bits. The evidence
folder also has a run with `1543/100` on every matrix. It is a comparison
only: 144 of the 264 Euclidean-route fold matrices of its schedules have
more than eight blocks and could not select the constant.

`256/9` changes sizing and no computation. Under `1543/100` the prover
grinds `F + 1` more bits on that fold, which the PR measures.

## Design

### Architecture

#### The extractor

The setting is the extraction contract of
[`specs/transcript-grinding.md`](transcript-grinding.md), section "Fold
extraction from accepting children". One fold is fixed with its commitments
and its response nonce. Every challenge of the fold is fixed except one
coordinate (one claim and block). Each accepting child has a complete
accepting subtree.

For two accepting children that differ at that coordinate, write
`u = c - c'` for the challenge difference and `v = z - z'` for the response
difference. A *line* is the set of accepting children that differ only at
that coordinate, and the *slope* of a pair is `v / u` modulo `q`. Two pairs
`e` and `f` with different slopes give the nonzero kernel vector

```text
D_ef = u_f * v_e - u_e * v_f
```

of the A matrix. The extractor of `main` bounds `||D_ef||` for one pair `e`
and one pair `f` by the triangle inequality: `8 * Gamma * Z` with
`Z = sqrt(S)`, hence `C = 64`. The proposal collects more points per line
and bounds the average of `||D_ef||^2` over pairs. Some pair is at most the
average.

1. **Centering identity.** For vectors `a_1, ..., a_s`, the mean of
   `||a_j - a_k||^2` over unordered pairs is
   `k_s * (mean ||a_j||^2 - ||mean a_j||^2)` with `k_s = 2s / (s - 1)`.
2. **Two lines with one slope each.** Take `s` points on one line and `t` on
   another, where the pairs within each line share a slope and the two
   slopes differ. Averaging over the pairs and applying claim 1 gives a
   nonzero collision with `||D_ef|| <= 2 * sqrt(k_s * k_t) * Gamma * Z`. At
   `s = t = 4` this is `(16/3) * Gamma * Z`, that is, `C = 256/9`.
3. **One line with two slopes.** A line of `t >= 3` points with two
   different slopes gives a nonzero collision of norm at most
   `I_t * Gamma * Z` with `I_t = sqrt(27 (t - 1) / (2 (t - 2)))`. `I_4 = 4.5`.
   Because `I_t <= 4t / (t - 1)` for `t >= 4`, this case is never worse than
   claim 2 at the same number of points.

**Fewer extractor calls.** Four points at every coordinate would multiply
the extractor's work at every level of the transcript tree. The proposal
keeps two points everywhere except at the one coordinate where two openings
disagree. There it asks for a third point only when the first two responses
are farther apart than `sqrt(3) * Z`. Three vectors of norm at most `Z` are
never all pairwise that far apart, because their squared pairwise distances
sum to at most `9 Z^2`. By Mantel's theorem at most half of the ordered
pairs drawn with replacement are far. A near pair is combined with one fresh
line of 49 points, which gives
`sqrt(k_49) * (2 + sqrt(3)) ≈ 5.3326`, below `16/3`.

**Three slopes.** On a fold with `F <= 8` fold challenges, three different
slopes at one coordinate and nine points per line give
`max(I_9, (18/8) * sqrt(3)) ≈ 3.928`, that is, `C ≈ 15.43`, stored as
`1543/100`. The extractor then tests up to `2^(F+1)` combinations, which
multiplies the knowledge error of that fold by `2^(F+1)`.

[`extraction_constants_check.py`](evidence/tier1-proof-size-optimizations/extraction_constants_check.py)
checks the arithmetic of this section numerically. It does not establish
the extractor.

#### Review list

The written proof MUST establish each item. Items 1 to 10 gate `256/9`, and
all twelve gate `1543/100`.

1. The slope when `u` is not invertible, and a line whose pairs have neither
   a common slope nor two different slopes.
2. For every comparison of two pairs: the common binding target, group and
   coordinate, the fixed prefix, and the complete accepting subtree of each
   child, as the extraction contract states them for the pairwise extractor.
3. Every nonzero difference of two accepted challenges is a unit, for each
   challenge family and for its embedding into the matrix ring on a
   coefficient-packing fold, or the exceptions are treated in full.
4. Claim 2, including that the average is over the extractor's own sampling
   distribution, that its points are distinct, and that the returned pair is
   nonzero.
5. The weight argument behind `I_t` in claim 3.
6. The near-pair procedure: its sampling distribution, what the extractor
   does when an extension gives no accepting child, its success probability
   and its cost.
7. The expected number of extractor calls over the whole transcript tree,
   with its derivation, and that it meets the polynomial-time condition of
   the extraction contract for every schedule depth and every `F` that a
   schedule may select. This spec has no such figure.
8. The knowledge error over the whole tree. The extractor asks for up to 49
   children at one coordinate and chooses its calls adaptively, where the
   accounting of `specs/transcript-grinding.md` prices a family of pairs.
   The accounting must be redone, including the nonce trials of the response
   search and the augmented response of
   [truncated terminal inner images](truncated-terminal-inner-images.md).
9. The grinding debit. The proposal is no added loss for `256/9`. If the
   review finds one, `extraction_loss_factor` below takes the reviewed value
   in the enabling PR.
10. The Euclidean collision bound at every fold geometry where a schedule
    may select the constant: the root fold, fold levels 1 and 2, later
    levels, the terminal, several claims, several chunks, a fold whose
    groups use different routes or families, a frozen matrix, and
    coefficient-packing folds. Today's Euclidean route exists only at fold
    level 3 and above with one claim and one chunk;
    [Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md)
    reaches the others.
11. For `1543/100`: the conditions under which the three-slope construction
    returns consistent openings or a nonzero collision within the bound.
12. For `1543/100`: the factor `2^(F+1)`, and that the fold's proof-of-work
    entry carries it as `F + 1` bits.

The review approves combinations, not a constant alone: constant, route,
fold geometry of item 10 and, at a terminal, the truncation mode. The policy
fields of this spec and of the two sibling specs encode exactly the approved
combinations.

#### The constant in a schedule

The constants have stable tags, never reused. The names are new.

| Tag | `(num, den)` | Name |
|---|---|---|
| 0 | `(64, 1)` | `ExtractionConstant::Pairwise` |
| 1 | `(256, 9)` | `ExtractionConstant::FourPoint` |
| 2 | `(1543, 100)` | `ExtractionConstant::ThreeSlope` |

```text
collision_l2_sq = ceil( num * Gamma^2 * S / den )
```

with checked `u128` products; an overflow rejects the candidate.
`role_a_collision_l2_sq_for_response_bound`
(`crates/akita-params/src/sis/norm_bound.rs`) computes it.

- **Allowed set.** The planner policy gains one byte, a mask with bit `i`
  set when tag `i` may be selected. The valid values are 1, 3 and 7. The
  policy digest absorbs it. It is 1 until a review is accepted.
- **Selected value.** The `L2` variant of `InnerCommitSecurityRoute`
  (`crates/akita-params/src/sis/physical_l2.rs`) gains the field
  `extraction`, as does the `L2FromLinf` variant of
  [Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md).
  The instance descriptor writes the tag as the last byte of the route's
  body, which makes the selection part of the trusted schedule bytes.

**Selection.** On a nonterminal matrix the planner takes, among the allowed
tags the matrix admits, the smallest pair `(rank, tag)`. A larger tag
therefore needs a strictly lower rank. At a terminal the constant is one
coordinate of the terminal search that
[truncated terminal inner images](truncated-terminal-inner-images.md)
defines; that search compares bytes and orders the constant tag after the
rank, the drop count, the mode and the route. A review changes the allowed
set, not the rule.

The audit recomputes the bound from the stored tag and checks that the tag
is allowed and the matrix admitted. It does not check that the planner would
have selected that tag: a stored tag larger than the rule's is accepted.

#### Grinding

`F` is the number of fold challenges of the fold that folds the matrix's
blocks, as `fold_challenge_runs`
(`crates/akita-params/src/transcript_grinding/plan.rs`) counts it: the sum
over the fold's groups of `num_polynomials * live_blocks`. A fold has one
`F` and one proof-of-work entry. The terminal has `F` equal to its block
count.

Tag 2 is admissible only when the matrix's fold has `F <= 8`. The loss
factor of the fold's entry is one new function:

```text
extraction_loss_factor(tags of the fold's matrices, F):
    F                 when no matrix of the fold has tag 2
    F * 2^(F + 1)     when one does
```

`GrindingRun::fold_challenge_work` takes it as its `loss_factor` and derives
the target and the nonce width as today. The audit recomputes the loss
factor from the descriptor's tags.

Worked example: a terminal with `F = 5` and a 128-bit challenge set has a
grinding target of 3 bits under tags 0 and 1 and of 9 bits under tag 2. Its
nonce has 10 or 16 bits, which is 2 or 3 bytes. Tag 2 costs that terminal
one byte and six more grinding bits, and the planner selects it only when
the lower rank saves more.

### Alternatives Considered

- **Four points at every coordinate.** It gives `256/9` without the
  near-pair step, and it multiplies the extractor's work at every level of
  the transcript tree. The proposal avoids that at the price of review
  items 6 and 7.
- **A smaller constant on the infinity-norm route.** The lines of this spec
  could be extended to tighten the infinity-norm extraction constant below
  8. No calculation of the result exists. A proposal must come with a
  script that derives the constant for every production challenge family
  and counts, on the catalog, the matrices whose rank falls, next to the
  counts of
  [Euclidean pricing of infinity-norm folds](euclidean-pricing-of-linf-folds.md)
  on the same matrices.

## Documentation

`book/src/how/security.md` states the collision bound and gains the constant
and its selection.
[`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md)
derives `64` and gets a pointer to this spec.
[`specs/transcript-grinding.md`](transcript-grinding.md) gains the loss
factor of tag 2 once its review is accepted.

## Execution

Two PRs to `main`, after [finer SIS tables](finer-sis-tables.md) and
[truncated terminal inner images](truncated-terminal-inner-images.md), whose
terminal search the constant joins.

1. **`256/9`**, after maintainers accept items 1 to 10. The PR adds the
   type, the argument of the bound function, the policy mask, the
   descriptor byte, the audit rules and the loss-factor function, sets the
   mask to 3 and regenerates the catalog. The descriptor version, the
   policy digest and the golden proof digests change; `PROTOCOL_VERSION`
   does not. Its audit rejects tag 2 in every schedule.
2. **`1543/100`**, after maintainers accept all twelve items. The mask
   becomes 7, `GRINDING_QUERY_POLICY_REVISION` advances and the catalog is
   regenerated.

### Open points

- The extractor has no written proof. Every item of the review list is
  open, and the numerical checks cover arithmetic only.
- The expected number of extractor calls has no derivation (item 7).
- The prototype applied each constant to every Euclidean-route matrix or to
  every terminal. It did not run the selection rule, did not restrict
  `1543/100` to folds with `F <= 8` except in the terminal-only run, and did
  not price the added grinding bits.
- The prover's grinding time under tag 2 is not measured.
- If the review of item 9 finds a debit for `256/9`, its gain shrinks by
  the bytes of a wider nonce on every fold that selects it.

## References

- [`specs/selective-l2-fold-security-sizing.md`](selective-l2-fold-security-sizing.md):
  the Euclidean route and the constant `64`.
- [`specs/transcript-grinding.md`](transcript-grinding.md): the extraction
  contract and the grinding plan.
- [`specs/evidence/tier1-proof-size-optimizations/`](evidence/tier1-proof-size-optimizations/README.md):
  `extraction_constants_check.py`, the census of fold challenges, and the
  re-planned catalogs.
