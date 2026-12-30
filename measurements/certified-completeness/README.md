# Proved completeness bounds: measurement mode

Measurement only. Do not merge this branch.

This branch starts from `main` at `d50f700fb`. It adds a measurement mode to
`akita-planner` and a Jolt driver that plans five shapes. The question it
answers: how much proof size does Akita lose if every level after the root
uses only response bounds that come with a proof, instead of the moment model
`SelectiveL2ResponseModelId::TypedProtocolMomentsV1`?

## Proved and modeled bounds

Soundness does not depend on how bounds are chosen. The verifier enforces the
scheduled bounds, and the extractor uses only those. Completeness depends on
the choice. If a scheduled bound is too small, an honest prover can run out
of retries.

- At the root, the bounds are proved: deterministic envelopes, or tail bounds
  over the fresh challenge for every source that meets the public conditions.
- At recursive levels and the terminal, the shipped planner sets response
  bounds with the moment model (`response_model.rs`). The model predicts the
  conditional mean of the response's squared norm, adds a 3% envelope fitted
  on measured schedules (worst observed error 2.24%), then applies a
  distribution-free Markov bound. The model sizes ℓ∞ levels too: with the
  model on, the planner offers modeled ℓ∞ candidates (`modeled_linf_cap` in
  `candidate/recursive.rs`) next to the universal ℓ∞ and selective-ℓ2
  candidates. With `SelectiveL2ResponseModelId::Disabled`, only universal
  (distribution-free) ℓ∞ candidates remain.

## What the mode changes

The mode is off unless `AKITA_CERT` is set. With the variable unset, the
planner output is unchanged: the shipped runs below reproduce Jolt's
`jolt-fp128-onehot-k16.aks` and Akita's `fp32_dense_recursive.aks` rows
exactly (apart from `root_accumulated_setup_prefix_len = 0`, which is not
serialized). With `AKITA_CERT` set:

- ℓ2 levels stay. Their bounds come only from two proved results: the
  squared-norm bound for a filtered challenge family, ν₂ ≤ min(Γ², κ²/α),
  followed by Markov; and a Bernstein bound on each coefficient.
- At ℓ2 levels the planner tries two digit sizings, each with acceptance at
  least 1/40 per attempt: digits that cover the whole ℓ2 ball (ℓ2 bound at
  Markov failure 39/40), or Bernstein digits at failure 1/2 (ℓ2 bound at
  Markov failure 0.475).
- Every source digit is charged its worst-case energy (b/2)², not the
  uniform-digit energy (b²+2)/12.
- The modeled ℓ∞ caps are off. The root fold does not change.

Switches:

| Variable | Effect |
|---|---|
| `AKITA_CERT=alpha` | ν₂ = min(Γ², κ²/α) with the certified acceptance floors α = 0.2349 (κ² = 75, Γ = 18) and α = 0.4803 (κ² = 31, Γ = 13). |
| `AKITA_CERT=sym` | ν₂ = κ². This holds if the accepted challenge family is invariant under X ↦ X^j for every odd j (see "Open problems"). |
| `AKITA_CERT_REJ=16` | The planner assumes that the honest prover also retries at ℓ∞ levels when ‖z‖² exceeds 16 times its mean. That bounds the next level's source energy and lowers the proved acceptance there from 1/8 to 1/16. The prover on this branch does not implement the rule. |
| `AKITA_CERT_BERN=alpha` | Under `sym`, keep α in the Bernstein bound. Same sizes in every measured row. |
| `AKITA_LINF=universal` or `model` | Override the ℓ∞ digit sizing: distribution-free or modeled caps. |
| `AKITA_CERT_PREFIX=uniform` | Charge uniform field sources their uniform-digit energy instead of the worst case. Same sizes in every measured row (measured only with the earlier `_coveronly` revision). |

## Rerun

1. Check out Jolt at `5ab378ef9` (the commit that pins Akita `d50f700f`).
2. Append `jolt-patch.toml` to Jolt's root `Cargo.toml`, with
   `AKITA_CHECKOUT` replaced by the absolute path of this checkout.
3. Copy `proved_bounds.rs` to `crates/jolt-akita/examples/`.
4. Build: `cargo build --release -p jolt-akita --example proved_bounds`.
5. Run `target/release/examples/proved_bounds`. It prints one JSON line per
   plan. With no variable set it plans each shape twice, with the moment
   model and with `Disabled`. With `AKITA_CERT` set it plans each shape once
   and labels the row from the switches, for example `cert_sym_rej16`. In
   the recorded runs each plan took 0.4 to 20 seconds (`plan_seconds`).

## Results

Bytes are the planner's estimate `estimated_direct_proof_payload_bytes`. The
five shapes: Jolt one-hot k = 16 with 56 polynomials at T = 2^28 and 2^24
(`jolt_k16_nv32_p56`, `jolt_k16_nv28_p56`), and dense fp32 at 2^30, 2^28 and
2^26 coefficients.

| Shape | Modeled | `Disabled` | `alpha` | `sym` | `sym` + `REJ=16` |
|---|---|---|---|---|---|
| Jolt k16, T = 2^28 | 89,030 | 152,500 (+71%) | 100,356 (+12.7%) | 97,068 (+9.0%) | 96,296 (+8.2%) |
| Jolt k16, T = 2^24 | 85,606 | 151,860 (+77%) | 99,284 (+16.0%) | 94,752 (+10.7%) | 94,248 (+10.1%) |
| fp32 dense 2^30 | 73,882 | 93,108 (+26%) | 89,524 (+21.2%) | 85,416 (+15.6%) | 84,511 (+14.4%) |
| fp32 dense 2^28 | 73,002 | 92,852 (+27%) | 88,228 (+20.9%) | 84,456 (+15.7%) | 84,227 (+15.4%) |
| fp32 dense 2^26 | 70,040 | 88,868 (+27%) | 85,284 (+21.8%) | 81,176 (+15.9%) | 80,285 (+14.6%) |

- Most of the growth is in the terminal response. With `Disabled`, Jolt's
  terminal response grows from 49,206 to 111,684 bytes and fp32 2^30's from
  45,882 to 66,116.
- The modeled ℓ2 bounds with universal ℓ∞ sizing (`AKITA_LINF=universal`,
  no `AKITA_CERT`) cost fp32 +4.0% to +5.2%, and shrink Jolt by 3.3% and
  0.4%. On Jolt the whole gap to the proved schedule is the terminal
  response (54,820 to 68,664 bytes).
- The default planner misses a smaller Jolt schedule: 86,116 bytes at
  T = 2^28 with universal ℓ∞ sizing, against 89,030 with its own modeled
  caps.

Files:

- `proved-bounds-d50f700f.tsv`: modeled and `Disabled` rows.
- `proved-bounds-certified-d50f700f.tsv`: every `AKITA_CERT` and
  `AKITA_LINF` row. Rows whose model ends in `_coveronly` come from an
  earlier revision without the Bernstein option.

## Open problems

- `sym` is not yet valid for the shipped sampler. The operator-norm filter is
  Galois-invariant in exact arithmetic, but the fixed-point predicate is
  invariant only if its cosine and sine tables satisfy the half-turn and
  conjugation identities exactly. `build_tables` in
  `akita-challenges/src/sampler/op_norm.rs` rounds each reflected enclosure
  separately (floor of the midpoint), so C[31] = 13811322488556 but
  C[33] = −13811322488557. A fix would round the first octant once and
  reflect the integers, then recheck the certificates' containment margin.
- The remaining gap is the worst-case digit energy, (b/2)² instead of
  (b²+2)/12, about 3× in the ℓ2 bound. Completeness for every witness and
  every setup cannot avoid it: a root witness of digits −b/2 with an odd
  number of blocks forces the lowest digit plane of the level-1 response to
  b/2. Every certified schedule keeps ℓ2 only at the terminal.
