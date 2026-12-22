# Akita Crate Graph

Akita is split into small workspace crates so verifier-oriented consumers can
depend on public proof replay without pulling prover-only polynomial backends,
setup expansion, examples, or benchmark harnesses.
Narrative crate index: [`book/src/how/architecture.md`](../book/src/how/architecture.md).

There is **no** `akita-scheme` crate: the end-to-end `AkitaCommitmentScheme`
orchestration lives in `akita-pcs`.

## Crate index

| Crate | Role |
|-------|------|
| `akita-error` | Shared protocol error and reusable checked integer formulas |
| `jolt-field` (external) | Shared field traits, prime and extension fields, packed and unreduced kernels, parallel helpers |
| `jolt-poly` (external) | Multilinear points and equality polynomials |
| `jolt-transcript` (external) | Shared transcript interfaces and channels |
| `jolt-zk` (external) | Masking sessions, pad layouts, and residual relations |
| `jolt-inlines-ntt` (external) | Optional NTT kernels for `akita-algebra` |
| `akita-serialization` | Serialization, validation, compression traits |
| `akita-projection` | Projection plans, seeded coefficients, forward and transpose evaluation, and response encoding |
| `akita-algebra` | Modules, NTTs, cyclotomic rings, polynomials |
| `akita-transcript` | Fiat-Shamir transcript and descriptor preamble |
| `akita-challenges` | Challenge sampling helpers |
| `jolt-sumcheck` (external) | Shared single-instance sumcheck verifier traversal and shapes (`visit_single_rounds`, `SingleReduction`, `SumcheckShape`) |
| `akita-params` | Parameter geometry, sizing, SIS tables, schedules, compression plans, witness layout, dispatch, and grinding plans |
| `akita-types` | Proof, setup, and claim wire values, shared protocol math, and native transcript replay |
| `akita-sis-estimator` | Offline scalar SIS attack-cost estimation and artifact certification |
| `akita-planner` | `Cfg`-free schedule search and optional preset-driven artifact emission |
| `akita-schedules` | Versioned artifacts, row audit, and validated owned catalogs |
| `akita-config` | Presets, `CommitmentConfig`, and artifact-family policy binding |
| `akita-setup` | Setup construction and optional cache |
| `akita-verifier` | Verifier replay (no prover polynomial backends) |
| `akita-prover` | Generic protocol sequencing and opaque backend contracts |
| `akita-cpu-backend` | Owning CPU sources, commitments, witness arithmetic, and caches |
| `akita-pcs` | Umbrella orchestration, examples, integration tests |
| `akita-constant-time` | Dedicated worker pool for secret prover operations, with Arm data-independent timing where supported |
| `akita-zk-common` | Whiteout public setup, schedule manifests, proof types, and shared arithmetic |
| `akita-zk-prover` | Pad commitments, response sampling, and completion proofs |
| `akita-zk-verifier` | Masked prefix replay, residual checks, and verification of the clear completion |
| `akita-zk` | Public Whiteout API for standalone openings and Jolt masking |

## Dependency Layers

Each arrow points from a workspace crate to a direct Akita or Jolt dependency
in its Cargo manifest. Dotted arrows name the feature that enables an optional
dependency. The graph omits development and build dependencies.

```mermaid
graph TD
  Error["akita-error"]
  Ser["akita-serialization"]
  Field["jolt-field (external)"]
  Projection["akita-projection"]
  Algebra["akita-algebra"]
  Transcript["akita-transcript"]
  Challenges["akita-challenges"]
  Sumcheck["jolt-sumcheck (external)"]
  Params["akita-params"]
  Types["akita-types"]
  SisEstimator["akita-sis-estimator"]
  Planner["akita-planner"]
  Schedules["akita-schedules"]
  Config["akita-config"]
  Verifier["akita-verifier"]
  Prover["akita-prover"]
  Cpu["akita-cpu-backend"]
  Setup["akita-setup"]
  Pcs["akita-pcs"]
  ConstantTime["akita-constant-time"]
  Common["akita-zk-common"]
  ZkProver["akita-zk-prover"]
  ZkVerifier["akita-zk-verifier"]
  Zk["akita-zk"]
  Poly["jolt-poly (external)"]
  JoltTranscript["jolt-transcript (external)"]
  JoltZk["jolt-zk (external)"]
  Inline["jolt-inlines-ntt (external)"]

  Error --> JoltZk
  Ser --> Field
  Ser --> Poly
  Algebra --> Error
  Algebra --> Field
  Algebra --> Ser
  Algebra -. ntt-inline .-> Inline
  Algebra --> Poly
  Projection --> Error
  Projection --> Algebra
  Projection --> Field
  Transcript --> Error
  Transcript --> Field
  Transcript --> Sumcheck
  Transcript --> JoltTranscript
  Challenges --> Error
  Challenges --> Field
  Challenges --> Transcript
  Params --> Error
  Params --> Algebra
  Params --> Challenges
  Params --> Field
  Params --> Ser
  Params --> Sumcheck
  Params --> Transcript
  Params --> Projection
  Params --> JoltTranscript
  Types --> Params
  Types --> Error
  Types --> Algebra
  Types --> Challenges
  Types --> Field
  Types --> Ser
  Types --> Sumcheck
  Types --> Transcript
  Types --> Poly
  Types --> JoltTranscript
  Types --> JoltZk
  SisEstimator --> Params
  Planner --> Error
  Planner --> Challenges
  Planner --> Schedules
  Planner --> Params
  Planner -. catalog-gen .-> Config
  Planner -. catalog-security .-> SisEstimator
  Schedules --> Error
  Schedules --> Challenges
  Schedules --> Params
  Config --> Params
  Config --> Error
  Config --> Challenges
  Config --> Field
  Config --> Transcript
  Config --> Types
  Config --> Schedules
  Config --> Ser
  Verifier --> Params
  Verifier --> Error
  Verifier --> Algebra
  Verifier --> Challenges
  Verifier --> Config
  Verifier --> Field
  Verifier --> Ser
  Verifier --> Transcript
  Verifier --> Types
  Verifier --> Poly
  Verifier --> Sumcheck
  Verifier --> JoltTranscript
  Verifier --> JoltZk
  Prover --> Params
  Prover --> Error
  Prover --> Algebra
  Prover --> Challenges
  Prover --> Config
  Prover --> Field
  Prover --> Ser
  Prover --> Transcript
  Prover --> Types
  Prover --> Poly
  Prover --> JoltTranscript
  Prover --> JoltZk
  Cpu --> Prover
  Cpu --> Params
  Cpu --> Error
  Cpu --> Algebra
  Cpu --> Challenges
  Cpu --> Config
  Cpu --> Field
  Cpu --> Ser
  Cpu --> Transcript
  Cpu --> Types
  Cpu --> Poly
  Cpu --> JoltTranscript
  Setup --> Params
  Setup --> Error
  Setup --> Config
  Setup --> Field
  Setup --> Cpu
  Setup --> Ser
  Setup --> Types
  Pcs --> Params
  Pcs --> Error
  Pcs --> Algebra
  Pcs --> Challenges
  Pcs --> Config
  Pcs --> Field
  Pcs --> Prover
  Pcs --> Cpu
  Pcs --> Ser
  Pcs --> Setup
  Pcs --> Transcript
  Pcs --> Types
  Pcs --> Verifier
  Common --> Algebra
  Common --> Challenges
  Common --> Config
  Common --> Error
  Common --> Params
  Common --> Projection
  Common --> Ser
  Common --> Types
  Common --> Field
  Common --> Poly
  Common --> JoltTranscript
  Common --> JoltZk
  ZkProver --> Algebra
  ZkProver --> Config
  ZkProver --> ConstantTime
  ZkProver --> Error
  ZkProver --> Params
  ZkProver --> Projection
  ZkProver --> Prover
  ZkProver --> Ser
  ZkProver --> Transcript
  ZkProver --> Types
  ZkProver --> Common
  ZkProver --> Field
  ZkProver --> JoltTranscript
  ZkProver --> JoltZk
  ZkVerifier --> Algebra
  ZkVerifier --> Config
  ZkVerifier --> Error
  ZkVerifier --> Params
  ZkVerifier --> Projection
  ZkVerifier --> Ser
  ZkVerifier --> Transcript
  ZkVerifier --> Types
  ZkVerifier --> Verifier
  ZkVerifier --> Common
  ZkVerifier --> Field
  ZkVerifier --> Poly
  ZkVerifier --> Sumcheck
  ZkVerifier --> JoltTranscript
  ZkVerifier --> JoltZk
  Zk -. prover .-> Config
  Zk --> Params
  Zk -. prover .-> Prover
  Zk -. prover .-> Ser
  Zk -. prover .-> Transcript
  Zk --> Types
  Zk -. prover .-> Verifier
  Zk --> Common
  Zk -. prover .-> ZkProver
  Zk --> ZkVerifier
  Zk --> Field
  Zk --> JoltTranscript
  Zk --> JoltZk
```

## Ownership Rules

- `akita-error` owns `AkitaError` and the reusable exact `usize` formulas in
  `akita_error::checked`. The formulas return `Option` and do not choose a
  protocol error variant. Callers map failure at the boundary where its meaning
  is known. Generic checked helpers must not be redefined in downstream crates.
- `akita-planner` is the offline schedule search and artifact emission engine.
  Normal planner search is `Cfg`-free and depends on `akita-params`,
  `akita-challenges`, `akita-error`, and `akita-schedules`. The optional
  `catalog-gen` feature also enables `akita-config`, allowing artifact-emission
  binaries to name concrete `CommitmentConfig` presets.
- `akita-sis-estimator` owns the offline scalar SIS cost model and table
  certification logic. It depends on inert schedule and matrix descriptions in
  `akita-params`. The planner's optional `catalog-security` feature uses it to
  report direct modeled costs for expanded artifact rows; normal planner,
  schedule, prover, and verifier builds do not depend on the estimator.
- `akita-schedules` owns canonical artifact encoding, bounded decoding, semantic
  row audit, and the immutable `ValidatedScheduleCatalog` indexes used at runtime.
  Tracked `.aks` family files are deterministic planner output but are never
  linked into the crate. It depends only on `akita-error`, `akita-params`, and
  `akita-challenges`.
- `akita-config` owns concrete runtime presets, the single `CommitmentConfig`
  policy trait, and the `TrustedScheduleCatalog<Cfg>` capability that binds a
  validated catalog to one exact preset. Applications load artifact bytes and
  pass the resulting bound catalog explicitly; configs do not own or resolve
  static rows.
- `akita-verifier` stays prover-free (no polynomial backends, no setup
  expansion) and is directly `<Cfg>`-generic. It receives the catalog explicitly
  and resolves only the statement's row digest. Verifier-reachable
  schedule resolution must reject malformed input with `AkitaError`, never panic
  (see [`docs/verifier-contract.md`](verifier-contract.md)).
- `akita-prover` owns protocol sequencing, transcripts, checked public plans,
  proof assembly, and opaque operation contracts. Its production dependency
  graph never reaches `akita-cpu-backend`, including through optional features.
- `akita-cpu-backend` owns imported sources, retained commitment material,
  opening and recursive witness arithmetic, EOR and Stage 1/2/3 computation,
  prepared setup resources, and caches. Applications share one `CpuBackend`
  explicitly through `Arc`; each backend has an independent logical identity.
  Reusable commitments retain their sources and admit independent proof sessions.
  It has one dev-only edge, not drawn in the graph above: its relation tests
  check prover witnesses against the verifier's setup-contribution evaluators
  (`DirectScan`), so `akita-verifier` is a `[dev-dependencies]` entry. It must
  never become a normal dependency: `scripts/check-crate-deps.sh
  akita-cpu-backend` walks normal edges only and forbids `akita-verifier`.
  The cpu-backend `parallel` feature forwards `akita-verifier/parallel`, so
  those tests run the scan with the same parallelism as the prover side.
- `akita-setup` owns application-side setup persistence. Restoring an artifact
  requires backend validation before it becomes an opaque commitment handle;
  serialized process-local identities carry no authority.
- `akita-params` owns parameter geometry, sizing, SIS tables (`akita_params::sis`),
  schedule contracts, compression plans, witness layout, dispatch, and grinding
  plans. It does not depend on `akita-types`; schedules and the SIS estimator
  use it directly without pulling in wire proof values.
- `akita-types` owns proof/setup/claim wire values, shared protocol math, and
  native transcript replay. Offline search and compact emission machinery live
  in `akita-planner`.
- `akita-pcs` is the broad umbrella crate: it owns the end-to-end
  `AkitaCommitmentScheme` orchestration for clear openings and hosts examples
  and integration tests.
- Both Whiteout engines use `akita-zk-common` for public data and arithmetic.
  The common crate depends on neither engine. In `akita-projection`, the
  prover applies the seeded projection and the verifier evaluates its
  transpose at the sumcheck point.
- `akita-zk-prover` uses `akita-prover` for the masked folds and
  `akita-constant-time` for selected secret operations. Only its tests
  depend on `akita-zk-verifier`.
- `akita-zk-verifier` uses `akita-verifier` for the masked folds and the clear
  completion opening. Its dependency graph excludes both provers, the CPU
  backend, and the secret worker pool.
- `akita-zk` always exposes verification. Its default `prover` feature adds
  proving and connects the two engines. The standalone prover calls the
  verifier's prefix code to derive the same remaining equations from the
  public statement. This keeps the verifier dependency out of the prover
  engine itself.

CI runs `scripts/check-crate-deps.sh` to guard the important one-way boundaries,
including that `akita-prover` and `akita-verifier` source does not name
`akita_planner::` paths directly. Runtime `akita-config` depends on
`akita-schedules`, not `akita-planner`; only the planner's optional catalog
generation path adds the reverse configuration dependency. Add new forbidden
edges there whenever a crate gets split further.

Successor export/import contracts and directed `Edge<A, B>` bridges live in
`akita-prover`. The CPU backend exposes typed packets and a checked public import
constructor. The generic coordinator erases packets only for bridge dispatch;
packet encoding and conversion belong to backend implementations. PCS integration
tests implement external bridges using the public CPU packet API.
