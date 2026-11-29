# Spec: wide-column single-group binary roots (`wide-c-v1`)

| Field         | Value                                   |
|---------------|-----------------------------------------|
| Author(s)     | LayerZero Labs                          |
| Created       | 2026-11-09                              |
| Status        | proposed                                |
| PR            |                                         |
| Supersedes    | the wide-m rows of binary-source-wide-root.md (kept as `c256`) |
| Superseded-by |                                         |
| Book-chapter  |                                         |

## Summary

[binary-source-wide-root.md](binary-source-wide-root.md) grows one P128 binary group to `2^26`
carriers by keeping `C = 256` columns and widening the q24 matrix to `m = N / 1024` ring rows
(ten parity digits from `m = 16384`). This change grows `C` instead and keeps
`m = min(N / 1024, 8192)` up to `2^25` carriers:

    C = clamp(N / 2^15, 256, 1024):  2^18..2^23 -> 256,  2^24 -> 512,  2^25 -> 1024,  2^26 -> 1024 (m = 16384)
                                      2^27 -> 1024 (m = 32768),  2^28 -> 1024 (m = 65536)

It stays inside the multigroup envelope `m_b <= 8192` up to `2^25`, prices the extra column
coordinates with the existing fold-challenge work (`g = log2(C / 256)` bits), and needs no change
to the challenge family, the response interval, the matrix ranks or the setup labels.

Above `2^25` the columns stay at `C = 1024` and `m = N / 4096` grows: `2^26` (as before), and
`2^27`, `2^28` (added for large traces). `2^28` is the last single-block size: `m = 65536` is
the widest certified q24 width and the parity carry still fits ten digits. From `2^29` the same A is
applied per block of 65536 ring rows, with deeper parity carries and a thirteen-byte projection
([binary-source-block-rows.md](binary-source-block-rows.md)); the planner may also choose narrower
blocks at any size. Above `2^26` every size is admitted for one identity only
(`binary-claim` on `wide-c-v1`, one polynomial; [Admitted identities](#admitted-identities)).

## Intent

### Goal

Smaller outgoing witness, A typed prefix, A adjoint and suffix (all proportional to `m`) at
`2^24` and `2^25` carriers, with every induced Module-SIS instance at or above 169 modeled
quantum bits (ADPS16) at its verifier-enforced radius and every Fiat–Shamir site at or below
`2^-128` per query.

### Invariants

- Two catalog identities: `c256` (the c256 geometry; catalogs, rows and proof bytes unchanged) and
  `wide-c-v1`. Sizes up to `2^23` carriers have the same descriptor under both.
- Column work `g = max(0, log2 C - 8)` comes from the existing plan
  (`binary_root_grinding_plan` -> `GrindingRun::fold_challenge_work(0, C, 136)`); the direct tape
  `18 (4C + 1024)` bytes is squeezed in the same squeeze run as the work check.
- Value carry depth is the least of 6 and 7 that holds the honest carry `243 C`
  (`BinaryEvaluationBounds::value_carry_digits`); parity depth is the least of 9 and 10 while a
  column fits one A block of 65536 ring rows (every row up to `2^28`), and at most 12 for the block
  rows above (11 or 12; [binary-source-block-rows.md](binary-source-block-rows.md) (d)). Deeper
  carries are rejected.
- The response interval stays `[-2340, 1755]`, hence the A comparison radius `4 Γ Δ = 1,506,960`.
- Admission (`BinaryRootColumnPolicy::admit`): `C` a power of two in `256..1024`, the default A
  blocks (one block of `m <= 65536` rows, in `256..65536`) or an evidenced split
  (`BINARY_EVIDENCED_A_BLOCKS`, `wide-c-v1` only), both carry lifts, `2 U_J < P` with twelve-byte
  projections up to `m = 65536` (thirteen for block rows), `g <= 2`, honest response tail bound
  `<= 2^-1` per attempt. Every source descriptor admits its A blocks
  (`BinaryIndexMap::admit_a_blocks`), and P128 B and D fail closed above the certified rank-two
  width (`P128_DIGIT_COMMITMENT_MAX_WIDTH`).
- Above `2^26` carriers only the evidenced identity is admitted (below).

### Admitted identities

The evidence of the `2^27..2^32` rows (catalogs, every SIS and Fiat–Shamir instance; real proofs at
`2^27` and `2^28`; [Evaluation](#evaluation) and
[binary-source-block-rows.md](binary-source-block-rows.md)) covers one identity:
`binary-claim` on `wide-c-v1`, i.e. one P128 binary polynomial with a word claim, no prime planes,
no ordinary group, `C = 1024` columns and padded-stride root lanes. Every other identity of those
sizes fails closed, although the geometry arithmetic would admit several of them:

- `BinaryRootColumnPolicy::columns` rejects every policy other than `wide-c-v1` above `2^26`
  (`BINARY_ROOT_ANY_IDENTITY_MAX_LOG_CARRIERS`): `c512` (`m = 65536` at `2^27`), `c1024`, `c{C}-dense`
  and `wide-c-dense-v1`.
- `BinaryRootWitnessPlan::for_profile` and `with_ordinary` (prover, verifier and planner build every
  root through them) call `admit_large_root_identity`, which rejects above `2^26` the mixed claim
  shapes (`binary-and-prime-claims[-plus-ordinary]`: prime planes, an ordinary group), roots
  without a word claim, more than one polynomial, the P64 field, interleaved lanes and any column
  count other than `wide-c-v1`'s.

A column split into several A blocks is admitted only for this identity and only at the rows of
`BINARY_EVIDENCED_A_BLOCKS` (the default blocks at `2^29..2^32` and the narrower planner candidates
with committed evidence, [binary-source-block-rows.md](binary-source-block-rows.md), "Admitted
block rows"): every other width fails closed when its descriptor is built, because the root B
width `243 C P G` grows with the block count and each width has its own binding instance. Up to
`2^26` every identity is admitted as before with one A block per column and the stage-one
envelope: twelve-byte projections (`U_J < 2^95`, hence 5 / 2 / 1 polynomials at `C = 1024` and
`2^26` / `2^27` / `2^28`), nine or ten parity digits and six or seven value digits. Extending the
large rows or the splits to another identity needs its own catalogs, probe run and proofs.

### Non-Goals

No multigroup, no P64 root, no challenge-weight change, no five-digit response (a fifth base-8
digit gives `Δ = 32767` and a comparison radius above `(q-1)/2`, where q24 SIS is trivial).

## Evaluation

### Exact arithmetic

`python3 -I scripts/binary_source_checks.py` adds `wide_columns_v1` (all asserted, `2^18..2^28`):

| N | C | m | g | parity digits | value digits | value no-wrap | parity no-wrap | projection bits | response tail (log2/attempt) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2^24 | 512 | 8192 | 1 | 9 | 7 | 3,392,073 | 217,375,304 | 92 | -71.0 |
| 2^25 | 1024 | 8192 | 2 | 9 | 7 | 4,387,401 | 217,657,928 | 92 | -23.8 |
| 2^26 | 1024 | 16384 | 2 | 10 | 7 | 4,387,401 | 1,355,100,744 | 93 | -22.8 |
| 2^27 | 1024 | 32768 | 2 | 10 | 7 | 4,387,401 | 1,482,502,728 | 94 | -21.8 |
| 2^28 | 1024 | 65536 | 2 | 10 | 7 | 4,387,401 | 1,737,306,696 | 95 | -20.8 |

At `2^27` and `2^28` the honest parity carries are 127,684,608 and 255,086,592, inside the
ten-digit reach 460,175,067; the projection needs 94 and 95 bits, inside the twelve-byte signed
envelope and below `P / 2`; the value carry, column work, tape and B/D widths are those of `2^25`
(they depend on `C` only). `2^29` is not a single-block row: its honest parity carry 509,890,560
exceeds the ten-digit reach and `m = 131072` is outside the certified q24 widths
(`wide_columns_rejected_2_29`); it and the larger sizes are block rows
([binary-source-block-rows.md](binary-source-block-rows.md), `block_rows`).

The projection bits above are per polynomial. `U_J = (q - 1) a L_R` grows with
`a = 3 * 648 * polynomials`; twelve-byte messages hold `U_J < 2^95`, so they hold a bounded
polynomial count (`projection_max_polynomials`):

| N | C | m | `U_J / 2^95` per polynomial | polynomials with twelve-byte projections |
|---:|---:|---:|---:|---:|
| 2^26 | 1024 | 16384 | 0.19 | 5 |
| 2^27 | 1024 | 32768 | 0.37 | 2 |
| 2^28 | 1024 | 65536 | 0.74 | 1 |

Before the block rows (stage 1) `BinaryResidualBounds` rejected more polynomials; with block
rows it widens the message to the least width that holds `U_J` (thirteen bytes) and only requires
`2 U_J < P` (`projection_envelope_limits_the_polynomials_of_the_wide_rows`). Above `2^26` the
identity gate (one polynomial) is binding either way.

The response tail uses a new exhaustive fact: after reduction modulo `Y^162 + Y^81 + 1`, one
challenge term contributes `-1`, `0` or `1` to each response coefficient for every 128-bit source
word (`response_term_reach = [1, 1]`). With independent signs, Hoeffding over at most `46 C` terms
and a union over `162 M` coefficients bounds the probability that an honest attempt leaves the
interval; `C = 2048` at `m = 8192` gives `2^-0.24` and is not admitted.

### SIS

B (image digits, degree 64 mod P, rank 2, width `243 C`) and D (U digits, rank 2, width
`162 C / 64`) at radius 7; q24 A rank 3 at the widths `m` above (already certified); the suffix
instances of each planned row (`estimate_schedule_security`). Results and CSVs: the wide-column analysis
evidence (`akita-B-notes/sis/`). P128 B/D keep their frozen rank 2. The `2^27` and `2^28` rows
keep B/D at the `C = 1024` widths of `2^25` and use the q24 A cells `m = 32768, 65536` of the
same certificate table (`data/q24_infinity_cells.csv`).

Every instance of the planned `2^26..2^28` rows (root B, D, A and every suffix instance) is
proven at least 169 modeled quantum bits (ADPS16): the production search is proven-pruned at
the 169-bit target, so its `169.07` is a certified lower bound shared by most instances, not an
estimate. Re-estimated without early classification
([evidence](evidence/binary-source-wide-columns/README.md), `probe --exact`):

| N | binding instance | exact quantum bits | margin | root A / B / D (exact) | classical (proven) |
|---:|---|---:|---:|---|---:|
| 2^26 | recursive fold 0 setup prefix A (d 256, rank 3, width 9216) | 171.46 | 2.46 | 212.80 / 354.04 / 672.84 | >= 128.19 |
| 2^27 | recursive fold 1 setup prefix A (d 64, rank 10, width 22,528, linf 427,818,804) | **169.34** | **0.34** | 212.80 / 354.04 / 672.84 | >= 128.19 |
| 2^28 | recursive fold 2 final group B (d 64, rank 1, width 12,288, linf 15) | 171.46 | 2.46 | 212.80 / 354.04 / 672.84 | >= 128.19 |

The binding instance of the three rows is the `2^27` level-1 setup-prefix A at 169.34 bits,
0.34 bits above the target. Root A is 212.80 bits at every width `m = 16384..65536` (the best
attack uses fewer columns), so the larger rows cost the root nothing. Classically every instance
is proven at least 128.19 bits (ADPS16 classical, proven-pruned at 128; the L2 instances are exact
at 191.26..229.51).

### Fiat–Shamir

Root column challenges: `I = C`, `g` work bits, per-query rate `2^-g C / |S46| = 2^-128.30`
(margin 0.30 bit; 0 against the plan's floored `2^136`). The extraction star at the root has
arity `1 + C`. Every other root site keeps its loss; `tau_0`, Stage 1 and Stage 2 take the
round counts of the smaller outgoing domain.

In the planned `2^26..2^28` rows every grinding-backed run has at least `log2 P` bits per query
with grinding counted (`log2 P = 128 - 1.2e-36`, printed 128.000: the established convention for
proof-of-work runs whose grind equals `log2(loss)`), and every fold-challenge work run has
`set_bits + g - log2(loss) >= 128` (at the root `136 + 2 - 10 = 128` against the floored family
size `2^136`; 128.30 unfloored).

### Testing

- `geometry.rs`: labels, the policy table for `2^18..2^28` (one block), the block rows
  `2^29..2^32`, planner block widths, legacy admission and `C = 2048` rejection; only `wide-c-v1`
  above `2^26` (`only_wide_c_v1_is_admitted_above_two_to_the_twenty_six`).
- `root_plan_tests.rs`: `large_roots_admit_only_the_evidenced_identity` (prime planes, no word
  claim, ordinary group, interleaved lanes, two polynomials, P64 and `c512` fail at `2^27..2^32`
  and plan at `2^26`).
- `projection_tests.rs`: twelve-byte projections hold 5 / 2 / 1 polynomials at `2^26` / `2^27` /
  `2^28`.
- `evaluation_bounds.rs`: seven-digit value carry at `C = 512, 1024` (eight at `C = 4096`),
  eleven and twelve parity digits for the block rows.
- `root_plan_tests.rs`: the value segment takes seven digits for `C >= 512`.
- `projection_tests.rs`: the twelve-byte projection envelope covers every carry-admitted
  geometry up to `C = 2048` (the old pin rejected `C = 512` through the six-digit value carry;
  the new boundary is `C = 4096`).
- `tests/fold_kernel_wide.rs`: the twenty-plane counter equals the reference at `C = 512..16384`,
  at the exact `2^20 - 1` boundary, and on all geometry/profile rejections.
- Example: `--geometry wide-c-v1|c256|c512|c1024`; catalog identity tests.

## Design

The column count is a geometry function of the catalog policy; descriptors carry `C` as before.
The CPU fold uses a twenty-plane carry-save counter when the weight sum exceeds `i16::MAX`
(`46 C > 32767` from `C = 1024`), in a new module; the narrow kernel is unchanged otherwise.
