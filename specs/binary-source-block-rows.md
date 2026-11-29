# Spec: block-diagonal A for binary roots (`wide-c-v1`, any size up to 2^32 carriers)

| Field         | Value                                   |
|---------------|-----------------------------------------|
| Author(s)     | LayerZero Labs                          |
| Created       | 2026-11-13                              |
| Status        | implemented; review fixes applied        |
| PR            |                                         |
| Supersedes    |                                         |
| Superseded-by |                                         |
| Book-chapter  |                                         |

## Summary

`wide-c-v1` with one A block stops at `2^28` carriers: there `C = 1024` and `m = N / (4C) = 65536`,
the widest certified q24 width, and the parity carry takes ten digits. Beyond it, `C` cannot grow
(the four-digit response tail fails at `C = 2048`) and growing the width of A makes the typed setup
prefix, which stores A, about one field element per carrier.

This spec keeps one polynomial, one word claim, one carrier field switch, one terminal and one U
table over all `N` carriers, and applies the **same** A (rank 3, width `m_A`) to each block of
`m_A` ring rows of every column:

    N = 2^k:  C = clamp(N / 2^15, 256, 1024),  M = N / C scalar rows,  m = M / 4 ring rows,
              m_A = A block width (a power of two in 256..65536 dividing m),
              G = m / m_A blocks,   A' = diag(A, ..., A)   (G copies, rank 3G, width m).

The default width is `m_A = min(m, 65536)`: one block up to `2^28` carriers (every existing row,
byte for byte) and `G = 2, 4, 8, 16` at `2^29..2^32`. Any split other than one block per column is
admitted only at the evidenced rows ([Admitted block rows](#admitted-block-rows)), for one P128
polynomial with a word claim; the planner chooses among them (geometry label `wide-c-v1-a{m_A}`) and
the descriptor binds the width.

The column challenges `c_b` are shared by all blocks. Only the A side of the root sees blocks: the
image of each column is computed per block (`T_(g,b) = A f_(g,b)`, so B binds `G` times as many
image digits), and the A identity holds per block.

## Notation

As in `binary-source-checkpoint.md` (Section 1): `R = Z[Y]/Psi`, `Psi = Phi_1944`, `S`, `iota`,
`w = 46`, `Gamma = 2w = 92`, `q = 14,253,409`, `B_A = (q - 1)/2`, `BT = 9,586,980`,
`BZ = 2340`, `Delta = 4095`, `S46`, `D = 648`, `r = 3`. A source column `b` (`0 <= b < C`) is a
vector of `m` ring elements; ring row `j` lies in block `g = j / m_A` (the high carrier-address
bits). Write `f_(g,b)` for block `g` of column `b`, and likewise `z_g` for block `g` of the
response `z = sum_b iota(c_b) f_b` (computed on scalar components as today; packing is
unchanged). The A owners of a group are its (polynomial, block) pairs, polynomial-major:
owner `o = p G + g`.

## (a) SIS / binding: diag(A, ..., A) reduces to A with the same norm

**Lemma A.** Let `h = (h_0, ..., h_(G-1))` with `h_g in R^(m_A)`, `h != 0`, and
`A' h = 0 mod q`, i.e. `A h_g = 0 mod q` for every `g`. Then some `h_g != 0`, `A h_g = 0 mod q`
and `||h_g||_infinity <= ||h||_infinity`.

*Proof.* `A' h = (A h_0, ..., A h_(G-1))`. A nonzero `h` has a nonzero block `h_g`; it is a
kernel vector of A, and the infinity norm of a sub-vector is at most that of the vector. ∎

Every use of q24 SIS in the root analysis produces such an `h` blockwise (see (b)), so the
assumption is exactly the existing one: q24 Module-SIS for A (rank 3, width `m_A`, infinity
radius `4 Gamma Delta = 1,506,960`). Every width `256..65536` is certified at `>= 169.07` modeled
quantum bits (`data/q24_infinity_cells.csv`; re-estimated below). The radius does not depend on
`G` or `m_A`.

B (outer commitment of the image digits, degree 64 mod P, rank 2, radius 7) binds the image digit
table of all blocks: width `243 C P G` (497,664; 995,328; 1,990,656; 3,981,312 at `2^29..2^32`).
D binds U, which has one digit per scalar coefficient of each column's row partial over all `M`
rows: width `ceil(162 C / 64) = 2592`, unchanged.

Unlike A, B is not saturated in its width: its P128 rank is frozen at 2, and it loses about 20
modeled quantum bits per doubling of `G` (exact quantum: 354.0 at 248,832, 248.3 at 3,981,312,
170.9 at 95,551,488, 165.6 at 127,401,984, 132.0 at 1,019,215,872; `evidence/.../widths-exact.tsv`).
The generated SIS table certifies rank two up to **106,021,444** columns (`q128, d 64, rank 2,
radius 7`, an exact cutoff whose successor is below 169 bits), and
`BinaryFieldProfile::digit_commitment_rank` fails closed above it for B and D
(`P128_DIGIT_COMMITMENT_MAX_WIDTH`). Every admitted row is far below: at most 1,990,656 (B
270.6 bits exact); see [Admitted block rows](#admitted-block-rows). This is why a split is
admitted only with its own evidence.

## (b) Extraction: column challenges shared across blocks

The root fold relation per block is (Theorem 2, per block):

    RA_(g,i) = rem_Psi( sum_(j < m_A) A_(i,j) z_(g,j) - sum_b iota(c_b) T_((g,b), i) ),   RA = 0 mod q.

**Lemma B (combiner).** Let a central accepting child and, for one column `b`, a neighbor share the
source commitment, its authenticated image table `T` (all blocks), the D-bound U and EP tables,
and all column challenges except `c_b != c_b^(b)`. Put `a_b = z - z^(b)`, `s_b = c_b - c_b^(b)`.
Then for every block `g`

    A a_(g,b) = iota(s_b) T_(g,b) mod q,     ||a_(g,b)||_infinity <= Delta = 4095,

so `f*_(g,b) = a_(g,b) / iota(s_b)` is a weak opening of block `g` of column `b`, for all blocks at
once. Two weak openings of one block that differ give
`h_g = iota(s'_b) a_(g,b) - iota(s_b) a'_(g,b)`, `A h_g = 0 mod q`,
`0 < ||h_g||_infinity <= 4 Gamma Delta = 1,506,960 < q`.

*Proof.* Subtract the two children's per-block relations `RA_(g,*) = 0`: every column other than
`b` has the same challenge and image in both, so its terms cancel in every block; the response
coefficients of both children lie in the same verifier-enforced interval of length 4096 (all
rows of all blocks are range-checked), giving the diameter bound. The rest is Theorem 3 of
`binary-source-checkpoint.md` applied to block `g` with the same `s_b` (Theorem 1 makes `s_b`
nonzero in the number field; no inversion modulo q). ∎

The combiner is the existing flat indexed combiner over `I = C` coordinates (one central child,
`C` neighbors), independent of `G`: blocks add no fold coordinate, because they share `c_b`. The
extraction debit stays `C / |S46| = 2^-126.30` per query before work, priced with the existing
column-challenge work `g = 2` (Fiat–Shamir, below). The binary and prime lifts (Theorem 4) and
agreement (Theorem 5) read the extracted source column `f*_b` (all blocks concatenated) exactly as
today: they never involve A.

## (c) A-identity projection, per-block residual

The residual `RA` has `G r D` coordinates per polynomial, A-owner-major. Seven independent
uniform rows `J_l in {0, ..., q - 1}^(G r D)` (in the code: one batching `rho` row per A owner and
A row, `BinaryResidualBounds::residual_rows() = r G`) give authenticated
`y_l = <J_l, RA> mod P`.

- **Soundness:** for a fixed residual that is nonzero modulo q, condition each row on every
  coordinate but one nonzero one: exactly one of q values cancels. The error is `q^-7`
  (166.35 bits) for any `G`, as in Theorem 2. The rows are independent across blocks, so a
  residual that is nonzero in any block is caught; batching all blocks with one shared row per
  A row would let opposite residuals of two blocks cancel (tested: `BlockRho`).
- **No wrap:** each block's residual has the single-block bound with `m = m_A`:
  `LR = 972 m_A B_A BZ + C Gamma BT`. Then `|y_l| <= UJ = (q - 1) G r D LR`; admission requires
  `2 UJ < P` (99 bits at `2^32`).
- **Byte envelope:** `y_l` is sent in twelve signed bytes when `UJ < 2^95`, else in thirteen
  (`BinaryResidualBounds::projection_bytes`). Admission bounds the width by the column
  (`binary_projection_max_bytes`): a column of at most 65536 ring rows (every row up to `2^28`,
  with any number of blocks) must keep `UJ < 2^95`, exactly the stage-one envelope that also caps
  the polynomial count (5 / 2 / 1 at `2^26` / `2^27` / `2^28`); longer columns (the block rows)
  must keep `UJ < 2^103`. The default block rows `2^29..2^32` need 96..99 bits (thirteen bytes);
  narrower blocks at `<= 2^28` leave `G m_A = m` and so `UJ` nearly unchanged (the column term
  grows by `G`), twelve bytes.

## (d) Acceptance and the honest response tail

The verifier range-checks every response coefficient of every block. The honest tail is the
existing sub-Gaussian bound (`geometry.rs`, `honest_response_tail_log2`): per coefficient,
Hoeffding over at most `46 C` independent signed terms (`response_term_reach = [1, 1]`); the
union runs over all `2 * 162 * M` coefficients. With shared challenges the coefficients of
different blocks are not independent, but the union bound does not need independence:
`2^-19.83, -18.83, -17.83, -16.83` per attempt at `2^29..2^32`. Rejection only costs prover
retries (the nonce is in the plan); it is not a soundness event. It does not depend on `m_A`.

The parity identity of Theorem 4 sums over all `M` rows: its honest carry is
`floor(3 Hpar / 2)` with `Hpar = 162 * 4M + 4 C w`. The carry depth is the least admitted depth
whose positive reach holds it (`BinaryEvaluationBounds`): nine or ten while a column fits one A
block of 65536 rows (every row up to `2^28`, unchanged and enforced), and for the block rows
**11** at `2^29..2^31` and **12** at `2^32` (positive reaches 3,681,400,539 and 29,451,204,315),
at most twelve; every malicious no-wrap bound `3 Hpar + 2 BK` stays below P (largest
86,690,837,064). The value lift is six or seven digits (seven at `C = 1024`; wider columns are
rejected). Neither depends on `m_A`.

## (e) Uses of A beyond binding

- **Uniformity of A.** A is the seed-derived public matrix of rank 3 and width `m_A` (its setup
  label is unchanged; its profile identity binds the width). `A'` is not uniform over width `m`,
  but no argument needs it: every SIS instance is produced per block (Lemma A, Lemma B). No
  hiding, leakage or hybrid argument over A exists in the PCS analysis (the protocol is not
  zero-knowledge).
- **Typed setup prefix and Stage 3.** The prefix stores A once (`m_A` rows of `4096` cells), plus
  the B/D digit setup (B `G` times wider). Stage 3 reduces the A rows of the root relation to one
  prefix evaluation: the A weights are `sum_o eq(owner point, o) * rho_o` contracted against the
  same adjoint — the existing owner contraction of `BinaryAProduct`, with A owners in place of
  polynomials. The verifier work grows by `O(G r D)` field operations to combine `rho`.
- **Direct A weights (prover).** `binary_direct_a_weights` computes one adjoint per A owner and
  rank row over the `m_A` rows of A; the response weights are their concatenation, in the
  response's own polynomial-major row order.

## Admitted block rows

A column of more than one A block is admitted only at these rows (`BINARY_EVIDENCED_A_BLOCKS`),
all `wide-c-v1` (`C = 1024`) and, by the root identity gate, one P128 polynomial with a word claim
on padded-stride lanes. Each has a committed planned catalog
([`evidence/binary-source-block-rows/`](evidence/binary-source-block-rows/): `catalogs/` for the
default blocks, `catalogs-narrow/` for the narrower planner candidates), every SIS instance
re-estimated exactly (`probe-29-32-exact.tsv`, `probe-narrow-exact.tsv`; every instance is also
proven >= 128.188 classical bits), every Fiat–Shamir run at 128 bits per query or above
(`probe-29-32.tsv`, `probe-narrow.tsv`, `FSMIN 128.000`), and real proofs or measurements (below).

| N | m_A | G | binding instance (exact quantum bits) | margin | root B width / exact | root A / D exact | projection bytes | parity digits |
|---:|---:|---:|---|---:|---|---|---:|---:|
| 2^26 | 8192 | 2 | rec. fold 1 setup prefix A (169.335) | 0.34 | 497,664 / 323.30 | 212.80 / 672.84 | 12 | 10 |
| 2^27 | 16384 | 2 | rec. fold 1 setup prefix A (169.335) | 0.34 | 497,664 / 323.30 | 212.80 / 672.84 | 12 | 10 |
| 2^28 | 32768 | 2 | rec. fold 1 setup prefix A (169.335) | 0.34 | 497,664 / 323.30 | 212.80 / 672.84 | 12 | 10 |
| 2^28 | 16384 | 4 | rec. fold 2 final group B (171.455) | 2.46 | 995,328 / 295.48 | 212.80 / 672.84 | 12 | 10 |
| 2^29 | 65536 | 2 | rec. fold 1 setup prefix A (169.335) | 0.34 | 497,664 / 323.30 | 212.80 / 672.84 | 13 | 11 |
| 2^29 | 32768 | 4 | rec. fold 1 setup prefix A (169.335) | 0.34 | 995,328 / 295.48 | 212.80 / 672.84 | 13 | 11 |
| 2^30 | 65536 | 4 | rec. fold 1 setup prefix A (169.335) | 0.34 | 995,328 / 295.48 | 212.80 / 672.84 | 13 | 11 |
| 2^30 | 32768 | 8 | rec. fold 1 setup prefix A (169.335) | 0.34 | 1,990,656 / 270.57 | 212.80 / 672.84 | 13 | 11 |
| 2^31 | 65536 | 8 | rec. fold 1 setup prefix A (169.335) | 0.34 | 1,990,656 / 270.57 | 212.80 / 672.84 | 13 | 11 |
| 2^32 | 65536 | 16 | rec. fold 1 shared D (171.985) | 2.99 | 3,981,312 / 248.31 | 212.80 / 672.84 | 13 | 12 |

The setup-prefix A instance (d 64, rank 10, width 22,528, radius 427,818,804) binds most rows at
169.335, the same instance and value as the single-block `2^27` row. Rows up to `2^28` with one
block per column stay as before (stage one).

**Rows below 0.1 bit of margin are not admitted.** The only planned candidate below it is `2^32`
with `m_A = 32768` (`G = 32`, B 7,962,624): its binding instance, recursive fold 1 shared D (d 64,
rank 1, width 13,568, radius 15), is 169.070 exact, 0.07 bits above the target. It passes the
policy (`>= 169`), but it has no measured benefit (above `2^29` narrower blocks raise the image
table, the B width and the witness, and the `2^32` row does not fit the measurement host), and a
0.07-bit margin leaves no room for an estimator revision. It fails closed, as do `2^31` with
`m_A = 32768` (not measured) and every other width. Every admitted row is at least 0.33 bits above
the target; that margin is the one the stage-one `2^27` row already carries.

Every other split is rejected when its descriptor is built, including the certified q24 widths
without evidence: `2^29` with `m_A = 256` (B 127,401,984: 165.6 bits) and `2^32` with
`m_A = 256` (B 1,019,215,872: 132.0 bits) would also exceed the rank-two B cutoff, and `2^26`
with `m_A = 256` or any other identity with several blocks has no evidence.

## Encoding and identities

- `BinaryIndexMap` carries `a_block_rows` (default `min(m, 65536)`). `admit_a_blocks` admits one
  block per column of at most 65536 rows or a row of `BINARY_EVIDENCED_A_BLOCKS`; every source
  descriptor (`BinarySourceDescriptor::new`, hence `from_bytes`) and `with_a_block_rows` run it, so
  an unevidenced width, including an unevidenced default above `2^28`, has no descriptor. Only with
  `test-support`, sources below `2^18` carriers (smaller than every planned root) may use any
  power-of-two width that divides `m`, so small fixtures exercise several blocks and polynomials.
- The root plan (`admit_large_root_identity`) admits a source of several A blocks only for one
  P128 polynomial with a word claim, no prime planes or ordinary group, `wide-c-v1` columns and
  padded-stride lanes, at every size (test-only fixtures exempt).
- `BinarySourceDescriptor` encodes as before when `G = 1`. With `G >= 2` it encodes as v3: version
  byte 3, the six tags, one lane-layout byte (1 padded stride, 2 interleaved runs), then
  `m_A` as a little-endian `u64`. Each geometry has one encoding: v1/v2 with `G >= 2` and v3 with
  `G = 1` are rejected.
- The A profile identity binds the A width `m_A`; the B profile identity binds `243 C G`.
- Root witness: response `P m` elements (unchanged), images `P G C r` (A-owner, column, A row),
  U and carries per polynomial; the P64 quotient segment has one element per A owner and A row.
- The commitment computes the images with the existing limb kernel over `P C G` chunks of
  `4 m_A` carriers (a column's block is contiguous in kernel order) and regroups them
  A-owner-major.
- The multigroup roster admits single-block sources only.

## Fiat–Shamir

Column challenges: `I = C` coordinates (shared by blocks), `g = 2` work bits, per query
`2^-128.30`, as at `2^25..2^28`. The projection rows `J`, the output batching, and every sumcheck
keep their per-query losses; their round counts grow with the outgoing domain (the planned rows'
grinding plans are evaluated per row by the probe).

## Evaluation

`python3 -I scripts/binary_source_checks.py` adds `block_rows` (asserted):

| N | C | m | G | B width | parity digits | parity no-wrap | projection bits / bytes | response tail (log2/attempt) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2^29 | 1024 | 131072 | 2 | 497,664 | 11 | 10,836,849,224 | 96 / 13 | -19.8 |
| 2^30 | 1024 | 262144 | 4 | 995,328 | 11 | 11,856,065,096 | 97 / 13 | -18.8 |
| 2^31 | 1024 | 524288 | 8 | 1,990,656 | 11 | 13,894,496,840 | 98 / 13 | -17.8 |
| 2^32 | 1024 | 1048576 | 16 | 3,981,312 | 12 | 86,690,837,064 | 99 / 13 | -16.8 |

SIS (same estimator and policy as the earlier geometries, `EstimateConfig::akita_infinity_table`,
Quantum169BitADPS16; "proven" is the proven-pruned lower bound): every suffix instance of each
planned row is at `169.07` or above and every Fiat–Shamir run at 128 bits per query or above
(grinding counted); re-estimated exactly, the binding instance of every admitted row is at least
169.335 ([Admitted block rows](#admitted-block-rows)). Root B rank 2 at the admitted widths
497,664..3,981,312 is 323.30..248.31 bits exact and certified up to 106,021,444 (the curve is in
`widths-exact.tsv`); D at 2592 is 672.84; q24 A rank 3 at every width 256..65536 is 212.80 (radius
1,506,960). Catalogs, probe output and the probe:
[`evidence/binary-source-block-rows/`](evidence/binary-source-block-rows/) and
[`evidence/binary-source-wide-columns/`](evidence/binary-source-wide-columns/); summary, real
proofs at `2^28..2^30` and the measured cost per block width in
the development measurements.

`python3 -I scripts/binary_source_checks.py` also lists, per size `2^22..2^32`, the planner's block
candidates (`block_candidates`: the default and the evidenced narrower widths, exactly the admitted
set) with their B width, projection bytes and carry depths, and the rejected splits
(`block_rejections`), and asserts that every candidate keeps every lift, the stage-one envelope
while a column fits one A block, and a root B within the rank-two cutoff.

## Testing

- `akita-params`: P128 B/D keep rank two up to the generated rank-two cutoff 106,021,444 and fail
  closed one column beyond it (also at the review's 127,401,984 and 1,019,215,872).
- `akita-types`: the admitted splits are exactly the evidenced set at every planned size and
  power-of-two width, also through descriptor encoding; the review's counterexamples (`2^29` and
  `2^32` with `m_A = 256`, `2^26` with `m_A = 256` and eight polynomials, `2^32` with
  `m_A = 32768`) have no descriptor; test-only widths exist only below `2^18` carriers; block
  identities at `2^26..2^30` admit only one P128 polynomial with a word claim on padded-stride
  lanes; twelve-byte projections up to 65536 rows per column, thirteen only for block rows, never
  more; nine or ten parity digits up to 65536 rows per column, at most twelve above; descriptor v3
  encoding and canonicity; block-row admission `2^29..2^32`; synthetic `2^29..2^32` root plans.
  Oracles at several polynomials and blocks: direct A weights against an independent integer
  residual per A owner (padded and interleaved lanes, structured evaluation against the dense
  table), and the Stage 3 A product against the independent signed remainder over A owners.
- `akita-cpu-backend`: the image kernel's regrouping against a naive per-block product, and the
  factored residual, limb-CRT remainders and reference relation row for row, at
  `(P, G) = (2, 2), (3, 4), (2, 4)`; a forged block image is refused.
- `akita-pcs` `binary_source_end_to_end`: real prove/verify over two and four test-width blocks
  (padded and interleaved lanes) with one polynomial, and two or three polynomials over two or four
  blocks (with and without prime planes); every existing digit fault and four block faults
  (`BlockImage`, `BlockResponse`, `SwappedBlocks`, `BlockRho`); projection-byte mutations and every
  Stage 3 message on the block fixtures; the same proof under another A block width; the
  thirteen-byte projection wire at the block-row geometry. All are rejected.
- Full size (`binary_source_full_size`): real prove and verify at `2^28` (one block, unchanged
  bytes), `2^29` (`G = 2`) and `2^30` (`G = 4`) with thirteen-byte projections, and every evidenced
  narrower width up to `2^30` (the development measurements).
- Rows up to `2^28` with the default width keep their descriptor, catalog, proof bytes and pins.

## For a downstream security note (TeX delta)

Replace "q24 root A, width m" by "q24 root A, width m_A (default min(m, 65536), or an evidenced
narrower width), applied per block of m_A ring rows"; add Lemma A and Lemma B; the projection
no-wrap and byte envelope per (c) (twelve bytes up to 65536 rows per column, thirteen for block
rows); the parity carry depth per (d) (at most twelve); the root B width `243 C G` per row with the
fail-closed rank-two cutoff 106,021,444 per (a); the admitted identity and block rows with their
binding instances ([Admitted block rows](#admitted-block-rows)); the extraction debit and column
work are unchanged. A downstream integration that raises its largest trace size also needs the
ledger rows and pins of `2^29..2^32`; it is not part of this change.
