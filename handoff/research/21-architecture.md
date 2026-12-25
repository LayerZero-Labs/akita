# 21 — Architecture for flexible shortness, radix and cell width in Akita

Checkout: `/home/user/akita`, branch `quang/serene-planck-fyxx8a`, HEAD `728e8009f`.
Nothing in the repository was modified, no cargo command was run, nothing was written to GitHub.

Marking convention. **READ (file:line)** means I read that code on this HEAD.
**INFERRED** means a conclusion I drew and did not verify by running code.
All paths are relative to `/home/user/akita/crates/` unless they start with `/`.

Vocabulary used throughout:

- *Segment*: one stretch of the next witness `W = [ẑ | ê | t̂ | quotient digits | compression digits | alignment | pad]`.
- *Encoding*: how a segment's integers are written as digits (radix and depth).
- *Statement*: what a fold proves about a segment's cells (for example "every cell is in the alphabet" or "the squared Euclidean norm is at most C").
- *Carrier*: the machine integer type the prover stores cells in.
- *Key*: the short-integer-solution table entry a matrix is priced against.
- *Level grammar*: the ordered list of messages, challenges and sumchecks of one fold.

---

> **Naming decision (lead, after owner feedback; overrides the names used below).**
> Use the paper's and the code base's existing vocabulary ("norm check", "range check",
> "collision", "shape", "response / opening / inner-image digits"), not new metaphors.
>
> | Name below | Use instead | Reason |
> |---|---|---|
> | `LevelGrammar` | `FoldProofShape` | the code already says `…Shape` for "which messages a proof part has" (`Stage1StageShape`, `TerminalResponseShape`); it is derived from `FoldParams` |
> | `Shortness` | `NormCheck { DigitRange, ProjectedL2 }` | the paper and book say "range check" and "norm check" |
> | `Statement` | `SegmentBound { DigitRange(..), L2Squared { cap }, NegativeBinary, Unbounded }` | matches `ScheduleSisBound { Linf, L2Squared }`; "statement" already means the public input of a relation |
> | `WitnessSegment::{Response, Opening, Outer, Quotient, Compression}` | `{ResponseDigits, OpeningDigits, InnerImageDigits, QuotientDigits, CompressionDigits}` | the paper's ẑ, ê, t̂, quotient and compression digits; "outer" named the matrix, not the segment |
> | `ResponseBound::{DigitTriangle, Proved}` | `ResponseNorm::{FromDigitNorms, Exact(..)}` | says what the verifier learns |
> | `LevelBounds` | `HonestMagnitudes` | completeness-only bounds on the honest prover |
> | `WitnessCells`, `CellSlab`, `CellKernel`, "carrier" | `WitnessCoeffs`, `CoeffSlab`, `CoeffKernel`, "storage width" | "coefficient" is the standard word; with L2 the entries are no longer digits |
> | `Stage2Terms` | `RelationSumcheckTerms` | names the sumcheck, not its position |
> | `collision_bound`, `SisKey`, `CommitMatrix<R>` | unchanged | already the paper's terms |

## 0. The diagnosis in one paragraph

One number, `log_basis`, currently decides four independent things: the encoding, the statement, the carrier, and the key.
- Encoding: `GadgetDigits { log_basis, num_digits }` — READ `akita-params/src/layout/geometry.rs:148-190`.
- Statement: `DigitRangePlan::new` accepts only bases 4, 8, 16, 32, 64 — READ `akita-params/src/layout/digit_range.rs:135-154`.
- Carrier: `SignedDigitKernel::for_log_basis` (at most 8 bits for `i8`, 16 for `i16`) — READ `akita-params/src/signed_digit.rs`; 28 validator call sites in non-test code (`validate_i8_*`, `validate_i16*`) — READ `rg` count, for example `akita-cpu-backend/src/validation.rs:4-31`, `akita-cpu-backend/src/commitment/api.rs:150-157, 232-235`.
- Key: collision bound `2^log_basis − 1` — READ `akita-params/src/sis/norm_bound.rs:28-44`, `akita-params/src/sis/ajtai_key.rs:757`.

A second symptom follows from the first: the level grammar is derived independently by four owners, which then cross-check each other at run time.
- Proof bytes: `nonterminal_level_layout` — READ `akita-params/src/proof_size.rs:158-195`.
- Transcript sites: `append_nonterminal` — READ `akita-params/src/transcript_grinding/plan.rs:192-348`.
- Prover cross-check — READ `akita-prover/src/protocol/prove/fold/mod.rs:630-649`.
- Verifier cross-check — READ `akita-verifier/src/stages/stage1.rs:246-255`.

The end state separates the four meanings and gives the level grammar one owner. Everything else in this note is a consequence.

---

# Part A — End state

## A.1 The four separated concepts and their owners

| Concept | Type (end state) | Single owner | Stored or derived |
|---|---|---|---|
| Encoding | `GadgetDigits` per role (exists) | `akita-params/src/layout/geometry.rs` | stored |
| Statement | `Statement` per segment, inside `Shortness` | `akita-params/src/layout/level_grammar.rs` (new) | derived by one parse step from stored parameters |
| Carrier | `WitnessCarrier` | `akita-cpu-backend/src/sources/witness_cells.rs` (new) | derived from the level's cell bound |
| Key | `SisKey` inside `CommitMatrix<R>` | `akita-params/src/sis/ajtai_key.rs` | stored |
| Link statement → key | `collision_bound(role, statement, family)` | `akita-params/src/sis/norm_bound.rs` | pure function |

The rule that keeps this from becoming a split brain: **the level holds what is proved, the matrix holds what is priced, and exactly one function maps a statement to the price it requires.** Schedule validation asserts "key ≥ required price"; the estimator and the audit call the same function. No consumer other than the short-integer-solution layer reads a key; no consumer other than `LevelGrammar::derive` reads the stored route fields to learn a statement.

## A.2 Axis 3 first: one level grammar (the central abstraction)

### Hard-coded today

- The four independent derivations and two run-time cross-checks listed in section 0.
- Five or more separate constructions of `DigitRangePlan::new(1 << log_basis_open)?.route_shape(rounds, route)` — READ `akita-params/src/proof_size.rs:173-174`, `akita-params/src/transcript_grinding/plan.rs:255-278`; the prover and verifier copies are the cross-checks above.
- Stage 1 always carries one range-image element — READ `akita-params/src/proof_size.rs:26-42`.
- Stage 2 has fixed degree 3 — READ `akita-params/src/proof_size.rs:191`.
- The statement proved about the fold response is stored inside the A-matrix route: `InnerCommitSecurityRoute::L2 { table_key, response_l2_sq_cap, norm_proof_shape }` — READ `akita-params/src/sis/physical_l2.rs:139-177`. That one variant mixes a key, a statement and a proof shape.

### What is already right

- `NonterminalLevelLayout { .., stage1_shape: DigitRangeRouteShape, stage2_sumcheck, .. }` — READ `akita-params/src/proof_size.rs:46-54` — is already a struct of shapes. It is nearly the grammar; its defect is that only the byte counter reads it.
- Transcript order is already enforced mechanically: `grind_query` fails when the requested site is not the next plan entry — READ `akita-types/src/transcript_grinding/replay.rs:265-271`. So the prover and verifier cannot silently disagree with the plan about order.
- `DigitRangeRouteShape` already folds the optional physical-L2 norm sumcheck into the Stage-1 shape — READ `akita-params/src/layout/digit_range.rs:271-298, 383-390`.

### The abstraction

Promote `NonterminalLevelLayout` to `LevelGrammar`, derive it once per level by one function, and make every consumer take `&LevelGrammar`.

```rust
// crates/akita-params/src/layout/level_grammar.rs   (new module; owner of level grammar)

/// One stretch of the next witness that a statement can be about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WitnessSegment { Response, Opening, Outer, Quotient, Compression }

/// What a fold proves about one segment's cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Statement {
    /// Every cell lies in the balanced alphabet of the plan's base.
    Alphabet(DigitRangePlan),
    /// The squared Euclidean norm of the segment, over the integers, is at most `sq_cap`.
    L2 { sq_cap: u128 },
    /// Every cell is 0 or −1.
    NegativeBinary,
    /// Nothing is proved. No bound in this level may depend on these cells' size.
    Unbounded,
}

/// How the level establishes shortness. One variant per legal combination;
/// a level that mixes a digit-range proof with a projection cannot be written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shortness {
    /// Stage-1 digit-range sumcheck over every live cell. `route` already
    /// contains the optional exact response-norm sumcheck (selective L2).
    DigitRange { alphabet: DigitRangePlan, route: DigitRangeRouteShape },
    /// No Stage-1 range sumcheck: one projection over the short segments and
    /// square terms in Stage 2.
    ProjectedL2(ProjectedL2Shape),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedL2Shape {
    pub projection: ProjectionShape,          // rows, lift slack, number of chunks
    pub response_digits_sq_cap: u128,         // ẑ
    pub opening_sq_cap: u128,                 // ê
    pub outer_sq_cap: u128,                   // t̂
    pub response: ResponseBound,
}

/// How the bound on the recomposed response `z` (the preimage of A) is obtained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponseBound {
    /// From the per-digit-plane norms by the triangle inequality. No extra proof.
    DigitTriangle,
    /// Exact squared norm by its own sumcheck (direct or limb-Gram): the
    /// existing physical-L2 engine, unchanged.
    Proved(PhysicalL2NormShape),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelGrammar {
    shortness: Shortness,
    stage2: Stage2Shape,       // rounds, term set, degree = terms.degree()
    setup: SetupShape,         // Stage 3
    // the remaining fields of today's NonterminalLevelLayout, unchanged
}

impl LevelGrammar {
    /// The only place that reads stored route fields to learn the grammar.
    pub fn derive(params: &CommittedGroupParams, witness: &WitnessLayout,
                  field: FieldProfile) -> Result<Self, AkitaError>;
    pub fn shortness(&self) -> &Shortness;
    /// Total: every segment has exactly one statement.
    pub fn statement(&self, segment: WitnessSegment) -> Statement;
    pub fn proof_bytes(&self, sizes: &ElementSizes) -> Result<usize, AkitaError>;
    pub fn append_sites(&self, level: u32, out: &mut GrindingPlanBuilder) -> Result<(), AkitaError>;
}
```

Consumers and what each stops doing:

| Consumer | Today | End state |
|---|---|---|
| Proof size | builds its own shapes (`proof_size.rs:158-195`) | `grammar.proof_bytes()` |
| Grinding plan | rebuilds shapes (`plan.rs:255-305`) | `grammar.append_sites()` |
| Prover fold | rebuilds and compares (`fold/mod.rs:630-649`) | `match grammar.shortness()`; comparison deleted |
| Verifier Stage 1 | rebuilds and compares (`stage1.rs:246-255`) | same; comparison deleted |
| Short-integer-solution occurrences | hard-codes `Linf` for B and D (`sis_occurrences.rs:376-402`) | `collision_bound(role, grammar.statement(seg), family)` |
| Audit | rebuilds the L2 matrix and re-prices B at the opening basis (`akita-schedules/src/audit.rs:339-408`) | same function as the line above |
| Backend | receives a `DigitRangePlan` and a 16-field plan | receives the mode-specific part of the grammar (sections A.7, A.9) |

### Why a struct of shapes and not a step interpreter

A stronger form would make the grammar an ordered list of steps that the prover and verifier *interpret*. I reject it. `prove_fold` and `verify_fold` are straight-line code (READ `akita-prover/src/protocol/prove/fold/mod.rs:519-770`, `akita-verifier/src/fold/mod.rs:101-262`); an interpreter would turn typed locals into a state bag, and order is already enforced by the grinding cursor. A struct of shapes with one `match` on `Shortness` in each orchestrator is the smallest change that removes the duplication.

### Does selective L2 become an instance? Yes, in memory; no change on the wire

- In memory, selective L2 is `Shortness::DigitRange { route }` where `route` has a norm shape. Projected L2 with an exact response norm reuses the same `PhysicalL2NormShape` under `ResponseBound::Proved`. So the physical-L2 engine has two callers and stops being a special case of the A route.
- On the wire, `InnerCommitSecurityRoute::{Linf, L2, LinfSmallModulus}` keep their layout. `LevelGrammar::derive` is the parse step that turns the flat, append-only stored form into the nested form in which illegal states cannot be written. New stored forms are appended (section A.5).
- Consequence for bytes: none for existing schedules. Schedule artifacts are JSON (READ `/home/user/akita/artifacts/schedules/fp128_dense.aks`, top-level keys `magic, version, protocol_epoch, policy_digest, family_name, rows`), and the repository already has precedents for adding fields without changing existing bytes: a hand-written `Serialize` that omits unset fields for human-readable formats (READ `akita-params/src/layout/params.rs:138-162`) and a test that an enum selector preserves old JSON and postcard bytes (READ `akita-schedules/src/artifact.rs:942-959`).
- I do **not** recommend moving `response_l2_sq_cap` out of the stored A route now. That would change existing artifact and descriptor bytes and belongs under the `dev-protocol` feature (READ `akita-params/Cargo.toml:30-33`), whose table is empty today. If `dev-protocol` opens for another reason, fold the migration in then.

### Invariants enforced in `derive` (typed errors, release builds)

1. Every key's norm kind matches its segment's statement kind (an `Alphabet` statement cannot be priced by an L2 key and the reverse).
2. Key price ≥ `collision_bound(role, statement, family)` for A, B and D.
3. For `ProjectedL2`: the integer-lift budget `(Σ segment caps) · slack < q` holds per projection chunk (generalises `validate_integer_soundness`, READ `akita-params/src/sis/physical_l2.rs:265-334`).
4. `ResponseBound::DigitTriangle` only inside `ProjectedL2` (true by construction of the enum).
5. For a precommitted group, the opening level's statement is admissible for the frozen commit profile's B key. This is a cross-struct check and stays a run-time validation in `GroupOpenPhaseParams::validate` (READ `akita-params/src/layout/params/precommitted.rs:401-470`), which today contains its special case `log_basis_open ≥ outer log_basis`.

### Deleted

Both run-time grammar cross-checks; the duplicated `route_shape` constructions; `stage1_proof_bytes`'s unconditional range-image element (it becomes part of the `DigitRange` variant); the fixed `3` for the Stage-2 degree.

## A.3 Axis 5: geometry versus plans

**Today.** Geometry lives in `WitnessLayout` (READ `akita-params/src/witness.rs:83-114`, accessors `:990-1100`) and `relation_address_geometry` (READ `akita-params/src/layout/params.rs:464-479`). Until the in-flight `pl2-seams` branch, the relation geometry type `RelationRangeImagePlan` (READ `akita-types/src/proof/relation_range_image.rs:414`) also carried a `DigitRangePlan`, so geometry could not be built without choosing a statement.

**End state.** Geometry answers "where is each cell and how long is each segment"; the grammar answers "what is said about it". Geometry never contains a plan. `WitnessLayout` stays the owner and gains one typed addressing function that every position-dependent consumer uses:

```rust
impl WitnessLayout {
    /// Coefficient intervals of one segment, ascending and disjoint.
    pub fn segment_intervals(&self, segment: WitnessSegment)
        -> impl Iterator<Item = Range<usize>> + '_;
}
```

Consumers: the projection (which cells it covers), the Stage-2 square terms (interval weights), the compression binary term (today `negative_binary_support_intervals`), the range proof's live mask (`live_coeff_len`). INFERRED: today these are separate purpose-specific accessors and there is no segment enum; I found none with `rg "enum .*Segment"`.

**Already right:** `WitnessLayout` as the single geometry owner; `FoldParams { params, input_witness_len, output_witness_len }` (READ `akita-params/src/schedule.rs:120-128`) as the per-level record. `LevelGrammar` is derived from them and is not serialized.

## A.4 Axis 2: radix

**Today.** Radix is already per role: `RoleParams<M> { digits: GadgetDigits, matrix: M }` (READ `geometry.rs:197-250`). What is hard-coded:
- the opening alphabet must be in {4, …, 64} (`digit_range.rs:135-154`);
- outer and opening bases must fit `i8` (`akita-cpu-backend/src/commitment/api.rs:150-157, 232-235`);
- every `GadgetDigits` must fit a 16-bit kernel (`geometry.rs:148-190`);
- the fold response `ẑ` has no encoding of its own: it shares `log_basis_open` with `ê` (READ `GroupOpeningPlan { .., log_basis_open, num_digits_open, num_digits_fold }`, `precommitted.rs:104-177`);
- `witness_log_basis()` is the maximum over roles (READ `layout/params.rs:553-558`) and drives the carrier.

**Decisions.**

1. **Keep power-of-two radices. Reject general radices.** Every decomposition kernel is shift-and-mask (`balanced_decompose_pow2_*`, READ `akita-cpu-backend/src/sources/signed_blocks.rs:10`). INFERRED: a fractional exponent buys at most one bit of digit magnitude, hence under two bits of squared collision norm, which is at most two of the power-of-two buckets of the L2 table (READ `akita-params/src/sis/l2_table.rs:42-43`), and usually zero rows of rank. Under an L2 statement the digits also need not fill their alphabet, which removes the remaining motive.
2. **`GadgetDigits` stays the encoding type; no pervasive `LogBasis` newtype.** The 28 width validators disappear because the carrier is derived from the level's cell bound in one place (section A.6), not because a newtype re-validates.
3. **Give `ẑ` its own encoding.** `GroupOpeningPlan` exposes `response_digits() -> GadgetDigits` and `opening_digits() -> GadgetDigits`. For existing schedules both return the same base and the stored form is unchanged; a separate stored base is appended when a schedule selects it. INFERRED: `z` and `e` have very different magnitudes (fold response versus field-sized evaluation), so their optimal radices differ once the shared range scanner no longer ties them.
4. **Ceilings come from capacity, not from constants.** The alphabet ceiling (64) belongs to `Statement::Alphabet` only. The carrier ceiling belongs to `WitnessCarrier::for_bound`. The transform ceiling belongs to the existing capacity law `2 · width · D · ⌊q/2⌋ · rhs_abs_bound < Π primes` (READ `akita-algebra/src/ntt/crt.rs:101-137`).

**Deleted:** `validate_i8_setup_log_basis`, `validate_i8_input_log_basis`, `signed_digit_kernel_for_setup` and their call sites; the planner's hard range `opening_basis_range` 3..=6 for levels whose statement is L2 (it stays for `Alphabet` levels).

## A.5 Axis 4: security routes for A, B and D

**Today.**
- A: `InnerCommitMatrixParams { output_rank, input_width, security_route }` — READ `akita-params/src/sis/ajtai_key.rs:126-133`.
- B and D: `LinfCommitMatrix<R> { output_rank, input_width, sis_table_key: SisTableKey, role: PhantomData<R> }` with sealed role markers — READ `ajtai_key.rs:560-630`. B and D cannot hold an L2 key.
- The estimator hard-codes `Linf(matrix.coeff_linf_bound())` for B and D — READ `akita-params/src/schedule/sis_occurrences.rs:376-402`.
- The audit separately re-prices B at the opening basis, with the comment "The shared witness scanner certifies the opening alphabet for t_hat too" — READ `akita-schedules/src/audit.rs:383-395`. So B's bound has two owners that agree only by convention.
- `z_linf_cap: Option<u128>` uses `None` to mean "an L2 check applies instead" — READ `akita-params/src/layout/tail_segments.rs:53-80`, consumed at `akita-types/src/proof/tail_segments.rs:198`.
- The operator bound used for collisions ("rejection threshold if filtered, otherwise ℓ1") is open-coded in the planner — READ `akita-schedules/src/candidate.rs:63-69`.

**End state.**

```rust
// crates/akita-params/src/sis/ajtai_key.rs
pub enum SisKey {
    Linf(SisTableKey),
    LinfSmallModulus { key: SisTableKey, prime: SmallPrime },
    L2(SisL2TableKey),
}
pub struct CommitMatrix<R: MatrixRole> {
    output_rank: usize, input_width: usize, key: SisKey, role: PhantomData<R>,
}
pub type OuterCommitMatrix = CommitMatrix<Outer>;
pub type OpenCommitMatrix  = CommitMatrix<Open>;

// crates/akita-params/src/sis/norm_bound.rs — the only statement → price map
pub fn collision_bound(role: MatrixRoleKind, statement: Statement,
                       family: &FoldChallengeFamily) -> Result<ScheduleSisBound, AkitaError>;
```

- `ScheduleSisBound { Linf(u128), L2Squared(u128) }` already exists (READ `sis_occurrences.rs:13-19`) and is the right return type.
- A keeps `InnerCommitSecurityRoute` as its stored form. Unifying A into `CommitMatrix<Inner>` is the natural last step but changes stored bytes, so it waits for `dev-protocol` (section A.2).
- Role typing through a sealed marker is already right and stays. The trait is renamed `MatrixRole` because it stops being L∞-only (names track semantics).
- `z_linf_cap: Option<u128>` becomes `terminal_response: Statement` read from the grammar.

**Where caps live.** In the level's `Statement`, exposed by `LevelGrammar::statement`. The verifier's cap check, the estimator's occurrence and the audit all read that value. A's exact cap stays physically stored in its route for wire reasons, but `derive` is its only reader.

**Deleted:** `coeff_linf_bound()` on the matrix, the audit's private re-pricing of B and D, the open-coded operator bound in `candidate.rs`.

## A.6 Axis 1: witness cell storage and arithmetic width

### Hard-coded today

| What | Where (READ) | Limit |
|---|---|---|
| Witness cell store | `PackedSignedDigits { storage: Arc<Vec<u8>>, bit_width: u8, bounds: SignedDigitBounds }`, bounds are `u8` — `akita-cpu-backend/src/sources/packed_digits/mod.rs:26-74` | cells fit 8 bits |
| `ê`/`t̂` containers | `DigitBlocks { digits: Vec<i8>, .. }` — `akita-types/src/proof/containers.rs:342-349` (prover data in a verifier-reachable crate; used only by `akita-types` and `akita-cpu-backend`) | `i8` |
| Width decision | `u8::try_from(witness_log_basis)` at the builder; 28 validator call sites | scattered |
| Stage-2 first bind | `CompactPairFoldLut`, `num_values²` field elements — `akita-sumcheck/src/compact_fold.rs:15-99`; loop reads `compact_witness.get(2*j).map_or(0, i32::from)` — `akita-cpu-backend/src/opaque/sumcheck/relation_range_image/dense_terms.rs:80-130` | table size quadratic in alphabet |
| Fold accumulators | wide `i32` with plain `+=` — `akita-cpu-backend/src/sources/poly_helpers/mod.rs:161-300` | no release-build overflow check across blocks |
| Transform capacity | `CrtI8CapacityProfile`, `safe_crt_chunk_width` — `akita-cpu-backend/src/kernels/linear/capacity.rs:1-116` | named for `i8` |
| Verifier terminal response | `Vec<i16>`, `i16::try_from` — `akita-types/src/proof/tail_segments.rs:190-215`; `akita-verifier/src/terminal/ntt.rs:10-30` | `i16` |

### A measured fact that changes the priority

I scanned all 23 shipped schedule artifacts (`/home/user/akita/artifacts/schedules/*.aks`, 798 group-levels) with `/tmp/claude-0/s/069108245065/scratchpad/work/scan_aks.py`, computing the worst-case fold-response magnitude under the model `2^(inner log basis − 1) · live blocks · (count_pm1 + 2·count_pm2)`.

- READ (scan output): the maximum is 2,080,374,784 ≈ 2^30.95, at the root of `fp128_dense` (inner log basis 16, 2048 live blocks, challenge ℓ1 = 31). `i32::MAX` is 2,147,483,647. No level exceeds it; the margin is 3.2 %.
- INFERRED: the model (that this product bounds the `i32` response accumulator) is mine; I did not trace every accumulator.

So the existing catalog is safe by 3 %, and nothing in a release build would report a schedule that is not. Any radix or block-count increase crosses the line silently. Deriving widths from validated bounds is therefore a correctness seam for today's code, not only an enabler.

### What is already right (and should be copied, not replaced)

- The commitment side already has exactly the pattern I recommend: an enum of carriers at the boundary, `SignedValues<'a> { I8, I16, I32, DecodedI8(&dyn SignedBlockDecoder) }` (READ `akita-cpu-backend/src/commitment/source.rs:128-133`), and a monomorphized trait inside kernels, `SignedStorage { type Value: Copy + Into<i64> + SmallSignedValue; .. }` (READ `akita-cpu-backend/src/sources/signed_blocks.rs:30-58`). A level's witness is the next level's commitment source, so **a wide witness needs no new abstraction on the commitment side**: it is handed over as `SignedValues::I16`.
- Width is already chosen from a bound, once per challenge and outside the cell loop: `prepare_challenge` picks a narrow `i16` kernel when `digit_abs_bound · mass ≤ i16::MAX` and the wide plan otherwise (READ `akita-cpu-backend/src/sources/poly_helpers/decompose_fold_partitioned.rs:77-120`). `DigitPlanes { I8, I16 }` exists (READ `akita-cpu-backend/src/sources/block_digits.rs:561-564`).
- The prover's opaque traits expose no cell type; handles are backend-private (the one exception is `import_root_witness(_digits: Vec<i8>)`, READ `akita-prover/src/backend/traits.rs:101-110`, used by the binary root only). Carriers therefore stay inside the CPU backend.
- The terminal limit is already a named, validated constant: `TERMINAL_RESPONSE_WIRE_LINF_LIMIT` (READ `akita-params/src/sis/norm_bound.rs:135-138`).

### The abstraction

**Bounds, owned by `akita-params`, proved at schedule validation:**

```rust
// crates/akita-params/src/schedule/bounds.rs  (new)
/// Honest-prover magnitude bounds of one level. Completeness only:
/// no soundness argument may read these.
pub struct LevelBounds {
    pub cell_abs: u64,              // largest cell magnitude over all segments
    pub fold_response_abs: u64,     // cell bound · live blocks · challenge ℓ1
}
impl FoldParams { pub fn bounds(&self) -> Result<LevelBounds, AkitaError>; }
```

Schedule validation rejects, with a typed error, a level whose `fold_response_abs` exceeds the accumulator the backend ships (`i32` today). A 64-bit accumulator path is **not** added until a schedule needs one: it would be an abstraction with no instance.

**Carrier, owned by the CPU backend, chosen once per level:**

```rust
// crates/akita-cpu-backend/src/sources/witness_cells.rs  (new)
pub(crate) enum WitnessCells { Packed(PackedSignedDigits), I16(Arc<[i16]>) }

impl WitnessCells {
    /// Total function of the level's cell bound; the only width decision.
    pub(crate) fn carrier_for(cell_abs: u64) -> Result<WitnessCarrier, AkitaError>;
    /// One branch per call, never per cell.
    #[inline]
    pub(crate) fn dispatch<K: CellKernel>(&self, kernel: K) -> K::Output {
        match self {
            Self::Packed(cells) => kernel.run(&cells.view()),
            Self::I16(cells)    => kernel.run(&I16Cells(cells)),
        }
    }
}

pub(crate) trait CellSlab: Sync {
    type Cell: Copy + Into<i32> + SmallSignedValue + Send + Sync;
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> Self::Cell;                    // zero past the live length
    fn decode_range(&self, start: usize, out: &mut [Self::Cell]);
}
pub(crate) trait CellKernel { type Output; fn run<S: CellSlab>(self, cells: &S) -> Self::Output; }
```

**Enum of carriers versus trait versus generic parameter.**
- A generic parameter on handles (`RecursiveWitness<C>`) does not survive the backend boundary: handle types are opaque associated types, so the parameter would have to be erased by an enum anyway, one layer further out and at more call sites.
- A trait object (`&dyn CellSlab`) puts a virtual call on every cell read in the Stage-2 first round. Rejected.
- Enum at storage plus a monomorphized kernel trait gives one predictable branch per kernel invocation and identical machine code inside. It is what the commitment side already does.

**Why existing configurations run exactly today's loops.**
- `Shortness::DigitRange` implies an alphabet of at most 64, hence `carrier_for` returns `Packed`. The Stage-1 digit-range engine, the class-indexed quotient prefix and the lookup-table first bind are instantiated for `Packed` only; they are never made generic. This is an invariant of `carrier_for` plus the grammar, checked where the session is built.
- For `Packed`, `CellKernel::run::<PackedSignedDigitView>` is the current function body after inlining; the added cost is one enum match per round.
- Only three kernels become generic: the Stage-2 compact first round (direct `left + r·(right − left)` instead of the quadratic lookup table when the alphabet is large), the relation-witness readers, and the new projection kernel. In the unfactored path the first bind materializes the witness as a field vector (READ `relation_range_image/round_flow.rs:133-158`), so nothing later depends on the carrier. The quotient-factored prefix (`CompactQuotientPrefix`, READ `relation_range_image/mod.rs:122`) keeps compact cells for longer and stays `Packed`-only.

**One carrier per witness, not per segment.** A witness with segments of different radices is stored at the widest. INFERRED: the cost is memory on the largest recursive witness; it is acceptable because the first fold's output is already much smaller than the committed polynomial. Per-segment carriers would put a dispatch at every segment boundary inside every kernel.

**No `I32` carrier now.** The 64-bit transform with three 30-bit primes cannot hold one term for cells above 2^18 at ring dimension 256 (from note `20-wide-digits.md`), and every encoding is capped at 16 bits by `GadgetDigits::validate`. Two carriers cover the horizon.

**Transform capacity.** `CrtI8CapacityProfile` becomes `CrtCapacityProfile::for_cell_abs(bound)`; the law itself (`crt.rs:101-137`) already takes the bound as a parameter and does not change.

**Verifier terminal response.** Stays `i16`. It is a wire-format property with a named, validated limit.

### Deleted

`DigitBlocks` from `akita-types` (moves into the CPU backend beside its only users); the 28 width validators; `u8::try_from(witness_log_basis)`; the `u8` fields of `SignedDigitBounds` as the cross-carrier bound type (they remain private to `Packed`).

## A.7 Axis 6: Stage-2 term composition

### Today

- Verifier, one formula: `batching · eq(stage1_point, r) · w(w+1) + w · (relation + packing) + compression_oracle + row_weight · w · trace(r) + w · K_virt`, with a zero-coefficient short-circuit — READ `akita-verifier/src/stages/stage2.rs:268-354`; input claim assembled through the claim algebra `G::add / G::scale / G::constant` — READ `stage2.rs:373-413`.
- Prover plan: `ValidatedRelationSessionPlan` with 16 flat fields, among them the correlated triples `stage1_point, range_image_evaluation, batching_coefficient` and `physical_l2_claim, physical_l2` — READ `akita-prover/src/backend/plans/relation.rs:102-212`.
- CPU compile step: `CompiledStage2Weights { response_norm, ordinary, linear, binary_intervals }`; the response-norm weights are added in place into the dense reduced table, with a sparse fallback for the quotient-factored form — READ `akita-cpu-backend/src/opaque/relation_weights/stage2.rs:10-46`.
- Round state: `RelationRoundState { split_eq: GruenSplitEq<E>, additional_relation_terms, linear_terms, .. }`, weight oracle `RelationWeightOracle { QuotientFactored, ReducedDense, Structured(Box<dyn StructuredRelationWeights<E>>) }` — READ `relation_range_image/mod.rs`, `weight_oracle.rs:70-94`.

### The abstraction: a two-accumulator normal form, a closed term set

Every Stage-2 summand is of the form

    Σ_x  L(x) · w(x)  +  Q(x) · w(x)·(w(x)+1)

because `w² = w(w+1) − w`. Existing terms: relation, packing, trace, virtual openings and response-norm weights go to `L`; the range image and the compression binary check go to `Q`. Projected L2 adds a per-segment indicator to `Q` (and its negative to `L`) and the transposed projection `Πᵀλ` to `L`. INFERRED: `compression_oracle` is of the `Q` kind; I did not read `evaluate_compression_oracle` (`stage2.rs:482-524`) line by line.

This is a term *list*, not an expression tree. I reject a general term algebra with trait objects: the set is closed, small, and the hot loop needs exactly two weights per address.

```rust
// crates/akita-types/src/stage2/terms.rs   (new; verifier-reachable, plain data)
pub struct Stage2Terms<'a, F, E> {
    pub relation: RelationTerm<'a, F, E>,
    pub shortness: ShortnessTerms<'a, E>,
    pub response_norm: Option<ResponseNormTerm<'a, E>>,
    pub compression_binary: Option<BinaryIntervalsTerm<'a, E>>,
    pub linear_openings: Option<LinearOpeningsTerm<'a, E>>,
}
pub enum ShortnessTerms<'a, E> {
    /// Today: eq(stage1_point, ·) with its claimed evaluation and batching coefficient.
    RangeImage { point: &'a [E], evaluation: E, batching: E },
    /// Projected L2: indicator of each short segment with its coefficient,
    /// and the projection consistency weight.
    ProjectedL2 { squares: SegmentSquares<'a, E>, projection: ProjectionTerm<'a, E> },
}
pub struct TermWeights<E> { pub linear: E, pub quadratic: E }

impl<F, E> Stage2Terms<'_, F, E> {
    /// The single owner of the weight sum at the sumcheck point.
    pub fn weights_at(&self, point: &[E]) -> Result<TermWeights<E>, AkitaError>;
    pub fn degree(&self) -> usize;
}
```

- Verifier: `expected = L(r)·w + Q(r)·w(w+1)`. The input claim stays in `akita-verifier` because it must go through the claim algebra for a masking verifier; each term contributes one line there.
- Prover: `begin_stage2(relation_handle, Stage2SessionPlan { geometry, terms })`. The plan is plain data so that a backend other than the CPU one can compile it.
- CPU backend: compiles terms into a closed set of weight representations. Existing ones: dense table, quotient-factored, structured (`StructuredRelationWeights`, already a seam with a test and a binary-root instance), split equality table, sparse list. New ones: **interval weights** for segment indicators, and a **streamed addend** for `Πᵀλ`.

### Why the existing degree-3 loop does not change

- For a `DigitRange` level the term set is exactly today's, and compilation produces exactly `CompiledStage2Weights` as it does now. The seam only changes who decides which terms are present (the grammar instead of sixteen fields).
- The range-image term remains the split-equality path with `CompactNorm::add(w0: i64, dw: i64, e_in)` (READ `relation_range_image/norm.rs`). No new branch is added inside the pair loop: the phase and the set of active weight representations are fixed per round.
- Linear terms of every kind are merged into the one dense table at compile time when the level is reduced-dense, as `add_response_norm_weights` already does. `Πᵀλ` follows the same route there; only the quotient-factored root needs the streamed form.

### The new interval kernel (extension, not seam)

An indicator of an interval, after binding the low `j` variables, is constant on all but at most two blocks per interval boundary. So `Σ χ·w²` needs no equality-table multiply; interior pairs are a degree-2 computation and only boundary pairs are degree 3. The round polynomial stays degree 3 on the wire. INFERRED from the structure of the multilinear extension of an interval; not measured.

### Sharing

The weight evaluators at a point (interval indicator, projection) live in `akita-types` / `akita-projection` and are the verifier's code. The prover's tables are tested against them at a random point (an algebraic property, not a second implementation).

### Deleted

The sixteen-field plan; the flat formula in `expected_output_claim`; the per-mode arguments of `begin_root_relation(.., _stage1_point, _range_image_evaluation, _batching)` (READ `traits.rs:232-293`), which take `ShortnessTerms::RangeImage` instead.

## A.8 Axis 7: challenge families and operator-norm filters

**Today.** Two hard-coded constants `OperatorNormRejection::D64_SELECTIVE_L2` (threshold 18) and `D128_SELECTIVE_L2` (threshold 13), validated by matching on those constants; `selective_l2_challenge_config(ring_d)` returns `None` at ring dimension 256 and above — READ `akita-challenges/src/config.rs:34-125`. The sampler's acceptance rates and the certified set size are a second `match` on the same constants — READ `akita-challenges/src/sampler/stream.rs:93-120`. The family selection rule is restated by the planner's hook check — READ `akita-schedules/src/artifact.rs:844-875` — beside the real owner `fold_challenge_family()` — READ `akita-params/src/layout/params/precommitted.rs:544-583`.

**End state.** A certificate is data; adding a ring dimension is adding a row with its evidence.

```rust
// crates/akita-challenges/src/operator_norm.rs  (new)
pub struct OperatorNormCertificate {
    pub ring_dimension: usize,
    pub config: SparseChallengeConfig,
    pub rejection: OperatorNormRejection,
    pub accept_rate: (u128, u128),
    pub fail_bits: (u128, u128),
    pub accepted_set_log2: u32,
}
pub const OPERATOR_NORM_CERTIFICATES: &[OperatorNormCertificate] = &[/* D = 64, D = 128 */];
pub fn operator_norm_certificate(ring_dimension: usize) -> Option<&'static OperatorNormCertificate>;

impl FoldChallengeFamily {
    /// The operator-norm bound collision pricing may use: the certified
    /// rejection threshold when the family is filtered, otherwise the ℓ1 norm.
    pub fn collision_operator_bound(&self) -> u128;
}
```

**Already right:** `FoldChallengeDistribution { SignedSparse, BinaryRoot }` as a closed enum; `fold_challenge_family()` as the one value read by pricing and both draws. No family trait is needed.

**Deleted:** the three `match`-on-constant sites; the open-coded bound at `akita-schedules/src/candidate.rs:63-69`; the restated selection rule in the artifact hook check (it compares against `fold_challenge_family()` instead).

## A.9 Axis 8: backend trait surface

**Today.** `OpaqueStage1Kernel` is the digit-range engine: `begin_stage1`, `stage1_round_polynomial(session, step: Stage1Step, ..)` with `Stage1Step { Product(usize), RangeLeaf, FusedRangeNorm }`, `stage1_public_transition`, `finish_stage1`; `begin_root_digit_range(.., _range: DigitRangePlan)` defaults to an error — READ `akita-prover/src/backend/traits.rs:171-229`, `backend/metadata.rs:179-225`. `OpaqueStage2Kernel::begin_stage2(relation_handle, plan)` — READ `traits.rs:232-293`. Implementors: the CPU backend and three test backends (READ `akita-cpu-backend/src/opaque/mod.rs:378,428,576`; `akita-prover/tests/external_backend.rs:308`; `akita-pcs/tests/dynamic_backends/private_cpu.rs:293`; `akita-pcs/tests/binary_end_to_end/delegation.rs:229`). The binary root reuses the Stage-1 and Stage-2 session transports. `akita-metal` implements none of these traits (from note `06-dev-delta.md`).

**End state.**

1. `OpaqueStage1Kernel` is unchanged and is honestly named for what it is: the digit-range engine. A projected-L2 level does not open a Stage-1 session. The binary root keeps working because nothing it uses moves.
2. One new capability on the relation-witness trait, defaulting to a typed "unsupported" error in the way `begin_root_digit_range` already does:
   ```rust
   /// Segment projections and exact segment square norms of the prepared witness.
   fn project_segments(&self, witness: &Self::RelationWitness, plan: &ProjectionPlan<'_, F>)
       -> Result<SegmentProjection<F>, AkitaError> { Err(unsupported("projected L2")) }
   ```
   It is a method, not a new trait: there is one production implementor.
3. `begin_stage2` takes `Stage2SessionPlan { geometry, terms: Stage2Terms }` (section A.7).
4. `Stage1PublicTransition::PhysicalL2Claims` and the fused step stay; they belong to `ResponseBound::Proved` and `DigitRange` with a norm shape alike.
5. Plans crossing the trait are plain data (no closures, no trait objects). `Box<dyn StructuredRelationWeights>` stays CPU-internal. This is the only constraint the Metal library and the binary-root transports place on the design today.
6. `import_root_witness(Vec<i8>)` is left alone. Replacing it with a one-variant enum would be an abstraction without a second instance.

**Deleted:** nothing from the Stage-1 trait. The sixteen-field plan type.

---

# Part B — Performance guardrails

## B.1 What exists

| Tool | Where (READ) | What it measures |
|---|---|---|
| Criterion, CPU kernels | `akita-cpu-backend/benches/`: `range_sumcheck_rounds` (ids `digit_range/direct_leaf_round_0`, `relation_range_image/round_0`), `digit_range` (group `digit_range_session`, ids `basis{b}_live{n}`), `decompose_fold` (`decompose_fold/dense_*`, `decompose_fold/tight_suffix`), `ntt_matvec` (including `ntt_matvec_q{32,64,128}/exact_i16/r4_w128`), `quotient_kernels`, `root_kernels`, `sumcheck_driver`, `sumcheck_driver_counts`, `coefficient_packing` | inner loops |
| Criterion, verifier | `akita-verifier/benches/{relation_evaluator, evaluation_trace}` (feature `benchmark-support`) | verifier evaluators |
| Criterion, end to end | `akita-pcs/benches/akita_e2e` | whole protocol at fp128 |
| A/B comparison | `/home/user/akita/scripts/bench_ab.py` | difference of medians of two saved criterion baselines |
| Profile harness | `akita-pcs/examples/profile` | phases setup, commit, prove, encode, verify |
| Continuous integration | `/home/user/akita/.github/workflows/profile-bench.yml`: on pushes to `main` and on pull requests labelled `run-benchmarks`; three runs, one warm-up, interleaved merge-base baseline; cases `dense_fp32:30`, `onehot_fp32:31`, `dense_fp64:29`, `onehot_fp64:32`, `dense_fp128:28`, `onehot_fp128:33` (direct and recursive), multi-group and multi-chunk fp128 | percent change per phase |
| Byte neutrality | `akita-pcs/tests/golden_proof_digests.rs` (five rows); `/home/user/akita/scripts/generate-schedule-artifacts.sh`, `check-external-schedule-artifacts.sh` | exact proof and schedule bytes |

Gaps. INFERRED from reading the report scripts: continuous integration reports percent change but has no pass/fail threshold. READ (`rg` over `.github/workflows/ci.yml`): there is no code-size or generic-instantiation check. READ `/home/user/akita/docs/branches.md:120-122`: comparing proof bytes against `main` is the author's duty until a test on `main` pins them.

## B.2 Tolerances (proposed policy, applied per pull request)

- **Bytes:** exact. Golden digests unchanged, schedule artifacts regenerate identically. No tolerance.
- **Kernel benchmarks:** two saved criterion baselines on the same idle machine, compared with `bench_ab.py`. A median slowdown above 2 % that criterion reports as significant blocks the pull request; between 1 % and 2 % requires one repeat.
- **End to end:** label the pull request `run-benchmarks`. Prove, commit and verify phase change within ±3 % on every case (three interleaved runs do not resolve less). A breach is repeated once before it blocks.
- **Verifier:** `relation_evaluator` and `evaluation_trace` within ±2 %.

## B.3 Which measurement proves which step

| Step (Part C) | Touches a hot loop? | Required evidence |
|---|---|---|
| S1 geometry without a plan | no | bytes; one `run-benchmarks` run |
| S2 level bounds, one carrier decision | no (constructor only) | bytes; `decompose_fold/*`, `digit_range_session/*` |
| S3 level grammar | no | bytes; verifier benches; one `run-benchmarks` run |
| S4 Stage-2 terms | plan and compile step; pair loop untouched | `range_sumcheck_rounds/relation_range_image/round_0`, `sumcheck_driver`, `relation_evaluator`; `run-benchmarks` |
| S5 keys and price map | no (parameters only) | bytes; schedule artifacts identical |
| S6 challenge certificates | sampler set-up, not the draw loop | bytes (challenges are transcript-bound, so golden digests catch any change) |
| E3 projection and interval kernels | new loops | new criterion group; this pull request sets the baseline |
| E5 wide carrier | yes: first-round dispatch | every `range_sumcheck_rounds`, `digit_range`, `decompose_fold`, `ntt_matvec` id at ±2 %; `run-benchmarks`; code-size numbers below |

## B.4 Compile-time and code-size risk of generics

- The only new generic dimension is the carrier, with two instances, on three kernels (Stage-2 compact first round, relation-witness readers, projection). Those kernels are already generic over the field, the extension field and the ring dimension, so the first-round code is instantiated twice per existing instance. The rest of the sumcheck is carrier-free.
- The Stage-1 engine and the quotient-prefix path are deliberately not generic (section A.6).
- Required in the E5 pull request body, measured before and after: `cargo llvm-lines -p akita-cpu-backend` (budget: +3 % lines), the `.text` size of the release profile example (budget: +2 %), and `cargo build --timings` for `akita-cpu-backend` (budget: +5 % wall time). INFERRED: these tools are not wired in this repository; the numbers are a manual step.
- Seams S1–S6 add no generic parameters. `CommitMatrix<R>` replaces `LinfCommitMatrix<R>` one for one.

---

# Part C — Path

Rules followed (READ `/home/user/akita/docs/branches.md`): a seam lands on `main` first with an `Extension seam:` doc comment and a tracking issue and may be carried on `dev`; extension code lives in new modules behind an off-by-default feature and is selected at run time, never by the feature; with the extension unselected, set-up, commitment, proof and transcript bytes are identical; serialized enums only append.

## C.1 Seams (base `main`, carried on `dev`; each byte-neutral)

| # | Pull request | Main files | Tests | Depends on |
|---|---|---|---|---|
| S1 | Relation geometry without a digit-range plan; relation plan derived before challenges (branch `quang/pl2-seams`, two commits, 19 files, +197/−200) | `akita-types/src/proof/relation_range_image.rs`, prover and verifier ring switch | existing; golden digests | — |
| S2 | Level bounds proved at schedule validation; one owner of the carrier decision (absorbs `quang/pl2-witness-cells-seam`) | new `akita-params/src/schedule/bounds.rs`; `akita-params/src/schedule.rs`; `akita-cpu-backend/src/opaque/recursive/witness/`; `akita-cpu-backend/src/validation.rs` | every shipped level's response bound fits `i32` (ground truth: shipped artifacts); one synthetic over-bound level is rejected with a typed error | — |
| S3 | `LevelGrammar`: one derivation, four consumers; delete both cross-checks | new `akita-params/src/layout/level_grammar.rs`; `proof_size.rs`; `transcript_grinding/plan.rs`; `akita-prover/src/protocol/prove/fold/mod.rs`; `akita-verifier/src/stages/stage1.rs` | golden digests; schedule artifacts identical; existing proof-size tests | S1 |
| S4 | Stage-2 terms: `Stage2Terms` replaces the sixteen-field plan; verifier in two-accumulator form | new `akita-types/src/stage2/terms.rs`; `akita-prover/src/backend/{plans/relation.rs, traits.rs}`; `akita-cpu-backend/src/opaque/{relation_weights/stage2.rs, recursive/witness/stage_sessions.rs}`; `akita-verifier/src/stages/stage2.rs`; three test backends | golden digests; existing Stage-2 tests | S3 |
| S5 | `SisKey`, `CommitMatrix<R>`, `collision_bound`; estimator and audit read it; `z_linf_cap: Option` becomes a statement (this is what `quang/pl2-euclidean-outer-keys` should contain) | `akita-params/src/sis/{ajtai_key, norm_bound}.rs`; `schedule/sis_occurrences.rs`; `layout/tail_segments.rs`; `akita-schedules/src/{audit, candidate}.rs`; `akita-types/src/proof/tail_segments.rs` | schedule artifacts identical; existing audit tests | — (uses `Statement`; if S3 is not merged, define `Statement` here) |
| S6 | Operator-norm certificate table; `collision_operator_bound` | `akita-challenges/src/{config, family}.rs`, new `operator_norm.rs`, `sampler/{stream, mod}.rs`; `akita-schedules/src/{candidate, artifact}.rs` | golden digests; existing sampler tests | — |

Parallelism: S1, S2, S5 and S6 touch disjoint files and can run at once. S3 follows S1. S4 follows S3 (both edit the fold orchestration). Each is one sitting: S3 and S4 are the largest, at roughly the size of S1 each (INFERRED).

## C.2 Extension (base `dev`, feature `projected-l2`, off by default, selected by the schedule)

| # | Pull request | Content | Tests | Depends on |
|---|---|---|---|---|
| E1 | Grammar and wire | `Shortness::ProjectedL2`, `ProjectedL2Shape`; appended stored forms (opening-plan shortness field omitted when absent, L2 key for B and D, response-bound variant); appended `GrindingSite` and `SumcheckProtocol` identifiers; proof container fields. Engines return a typed "unsupported" error. | serialization round trip; existing artifacts and golden digests identical with the feature on | S3, S5 |
| E2 | Verifier | projection check, segment-square weights, L2 `collision_bound` for B and D | rejection tests: altered projection image, norm above cap, wrong segment interval | E1, S4 |
| E3 | CPU kernels | `project_segments`, exact segment norms, interval weights, streamed `Πᵀλ` | tables equal the verifier evaluators at a random point; new criterion group | E1, S4 |
| E4 | Prover orchestration, planner opt-in | `prove_fold` branch, `PlannerPolicy` switch, one end-to-end case, one golden digest row for the new mode | end-to-end prove and verify; proof size equals `grammar.proof_bytes()` | E2, E3 |
| E5 | Wide carrier | `WitnessCells::I16`, direct first bind, own radix for `ẑ`, ceilings lifted for L2 statements | property test of the direct first bind against field folding; Part B.4 numbers | S2; independent of E1–E4 |
| E6 | Planner search and ring dimension 256 | per-segment radices, L2 keys for B and D, artifacts under `artifacts/schedules-dev`; a certificate row for dimension 256 with its evidence | artifact drift; audit | E4, E5, S6 |

Parallelism: E2 and E3 at once; E5 at once with E1–E4.

Hazards on the path.
- Identifier collisions with the zero-knowledge branch `whiteout/e2e` (from note `06-dev-delta.md`: site family 14, `SumcheckProtocol` 6, site identifier 117, discriminator 19). Reserve the new identifiers in E1 in agreement with that branch.
- Feature gating of shared enums. INFERRED recommendation: keep the data variants (`Shortness::ProjectedL2`, `SisKey::L2`) ungated so that discriminants never depend on features, and gate only the engines. Confirm this against the wording of `docs/branches.md` before E1.
- `akita-params` may not depend on `akita-types`, the prover, the verifier or the CPU backend (READ `/home/user/akita/scripts/check-crate-deps.sh`). `LevelGrammar`, `Statement` and `LevelBounds` are therefore plain data in `akita-params`; `Stage2Terms` is in `akita-types`.

## C.3 The three in-flight branches

**`quang/pl2-seams`** (worktree `/home/user/wt/pl2-seams`; commits `1dc73b1be`, `25a401185`; clean tree). Fits the end state as it is: it is S1. Removing the `DigitRangePlan` from `RelationRangeImagePlan` is the geometry/plan separation of section A.3; splitting `ring_switch_relation_plan` from `ring_switch_finalize` on both sides makes geometry available before any challenge, which `LevelGrammar` needs. Changes I would ask for: none in content. Follow-up, not in this pull request: rename `RelationRangeImagePlan` when the second shortness mode lands, since the name will then describe one mode.

**`quang/pl2-witness-cells-seam`** (worktree `/home/user/wt/pl2-cells`; no commits; uncommitted diff in nine files, +60/−59). Direction fits, but as it stands it is only a privacy seam: fields become private and readers go through `packed_digits()`, which still returns the concrete `PackedSignedDigits`. Three changes:
1. Commit it, and make it S2 by adding the part that has value today: the width decision takes the level's validated cell bound from `akita-params` instead of `u8::try_from(witness_log_basis)`, and the `i32` response bound is validated for the catalog.
2. Do not introduce the `WitnessCells` enum here. With one variant it is an abstraction without a second instance; it arrives with `I16` in E5. The seam's job is that the call sites E5 must touch are exactly the callers of one accessor.
3. Keep the `Extension seam:` comments, and add the tracking issue the branch contract requires.

**`quang/pl2-euclidean-outer-keys`** (worktree `/home/user/wt/pl2-keys`; no commits, clean tree — empty). It should become S5, and it should be scoped as "one statement-to-price function and a key enum for B and D", not as "L2 keys for the outer matrix". The byte-neutral seam is: `SisKey`, `CommitMatrix<R>`, `collision_bound`, and moving the estimator, the audit and the terminal cap onto it. The L2 variant for B and D is first *used* in E1.

---

# Part D — Where reasonable engineers would disagree

**1. Enum of carriers with monomorphized kernels, or one wider carrier everywhere, or a type parameter.**
Recommendation: enum at storage, generic kernel trait, two carriers (section A.6). Widening everything to `i16` is simpler but gives up bit-packed storage and the lookup-table first bind, which is a regression on every existing level. A type parameter is erased at the backend boundary anyway.
Evidence that would change it: if the E5 code-size numbers exceed the budgets in B.4, or if the peak memory of the profile harness shows the widest-segment carrier costs more than about 10 % on a recursive level, move to per-segment storage (same trait, a slab per segment).

**2. Statement on the level and key on the matrix, with the existing A route kept on the wire; or migrate the wire now.**
Recommendation: keep existing stored bytes; make `LevelGrammar::derive` the single reader; treat selective L2 as an instance in memory only (section A.2). The cost is one asymmetry: A's cap is stored in its route while B's and D's are stored on the level.
Evidence that would change it: `dev-protocol` opening for another grammar-replacing change (for example zero knowledge). Then unify A into `CommitMatrix<Inner>` in the same epoch, since the bytes move anyway.

**3. Struct of shapes plus a closed term list, or a step interpreter and an open term algebra.**
Recommendation: struct of shapes; one `match` on `Shortness` in each orchestrator; closed `Stage2Terms` in two-accumulator form (sections A.2, A.7). Order is already enforced by the grinding cursor.
Evidence that would change it: a third shortness mode, or the zero-knowledge branch needing to interleave its own messages inside Stage 1 at positions the struct cannot name. Two modes do not justify an interpreter; three might.

**4. Power-of-two radices only, or general radices.**
Recommendation: power of two only (section A.4).
Evidence that would change it: a planner run in which a fractional radix saves at least one row of rank or one digit plane at several catalog points after per-segment radices and L2 keys are in. It can only be measured after E6, so it does not block anything.

---

# Open facts I did not verify

- INFERRED: whether the model behind the `i32` scan covers every accumulator (S2 must confirm it by reading `poly_helpers/mod.rs:161-300` against `LevelBounds`).
- INFERRED: that `PhysicalL2NormProofShape` is a pure function of other stored parameters (needed for `derive` to recompute it; `validate_integer_soundness` suggests so).
- Not checked: whether `akita-projection` can panic on verifier-controlled input; the verifier's no-panic contract requires `ProjectionShape` to be validated in `akita-params` before any evaluator call.
- Not checked: whether the binary encoding of parameter descriptors is hand-written or derived; E1 must confirm that appended fields leave existing descriptor bytes unchanged (golden digests will show it).
- Not read: `evaluate_compression_oracle` in detail; `book/src/how/architecture.md`; note `01-protocol-main.md`.
