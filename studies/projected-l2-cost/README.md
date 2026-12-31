# Projected-L2 set: proof bytes under commit-work and setup-read caps

A study on `dev` at b59ccbcba. It changes no schedule. It asks how many
proof bytes the three projected-L2 set rows would cost under three
constraints:

- a `2^16` root inner radix, which halves the root's digit coefficients;
- a per-level cap on the verifier's setup reads;
- no projected reduced-evaluation level whose B or D ring differs from its A
  ring.

## Method

`crates/akita-planner/examples/projected_l2_cost_study.rs` replays variants
of each row's shipped shape through `find_schedule_replaying` and the
trusted-catalog audit, under the row's own family policy. Every result keeps
the catalog row's setup field elements (`2^21`) or fewer.

The search is a local one, not the every-level planner search:

- **Score.** Candidates are scored by how far they break the constraint,
  then by modelled proof bytes.
- **Seeds.** For `equal-ratio`, B and D are set to the A ring on every
  evaluation-trace level. For `root16`, a `2^16` root inner radix is tried
  on A rings 512 and 1024.
- **Sweeps.** Each sweep tries every single-attribute change of the levels
  that break the constraint and their neighbours, or of every level once
  the constraint holds. The attributes are:
  - the A ring, with positions holding A's width;
  - the B and D rings;
  - positions per block, from ×¼ to ×4;
  - the opening radix, from `2^3` to `2^8`;
  - the response digits;
  - the opening;
  - the root inner radix.
- **Stop.** A run ends after one full sweep with the constraint held, or
  after 4 sweeps.
- **Caps.** Each run uses 4 threads (3 for the wide-capacity runs).

**Setup reads** are `d·rank·width` summed over A, B and D at each fold level,
plus A at the terminal. A `readsN` cap holds each level to `N` times the
catalog row's reads at the same fold level, and the terminal to `N` times
the catalog terminal's. A level past the catalog's last is held to `N`
times that last level.

**Bytes** are the planner's byte model (`objective.proof_bytes`), the
figures in the catalog snapshots. Native proofs come out 1.7–2.3 KB smaller.
The model figures are:

| Row | Catalog | Shipped set row |
| --- | --- | --- |
| fp128 dense `2^26` | 77,707 | 60,592 (−22.0%) |
| fp128 one-hot `2^30` | 76,321 | 59,603 (−21.9%) |
| fp64 dense `2^26` | 75,062 | 61,204 (−18.5%) |

**Security.** Every admitted schedule passes the trusted-catalog audit. The
audit prices each A, B and D key at the 169-bit (NIST category 3) target,
and checks each projected level's honest-abort budget and the
pool-exhaustion margin. No tool computes the schedule's 2^-128
honest-failure bound itself; that remains an open acceptance item of
`specs/projected-l2-norm-check.md`.

**The `2^16` root.** On the current prover capacity a `2^16` root is
refused for two reasons. Its witness cells leave the `I16` store, and the
`I32` store is not built. Its honest fold response leaves the `i32`
accumulator, whose wider form #610 removed. The `root16` run used a build
with both capacities raised (`wide-capacity.patch`: `I32` cells and `i64`
responses). That patch changes no byte model.

## Results

The reads columns give setup reads in millions per level, root first, then
the terminal and the total.

| Row | Constraint | Proof bytes | vs shipped | vs catalog | Root digit coefficients | Setup reads (M), per level / terminal / total | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense | catalog | 77,707 | | | 2^29 | 4.21, 0.92, 1.24, 0.29, 0.25, 0.16 / 0.066 / 7.13 | |
| dense | shipped | 60,592 | | −22.0% | 2^30 | 6.29, 3.39, 0.99, 0.41, 0.26, 0.19 / 0.082 / 11.61 | meets the ×4 cap |
| dense | ×2 reads | **60,963** | **+0.61%** | −21.6% | 2^30 | 6.29, **1.37**, 0.74, 0.55, 0.32, 0.19 / 0.082 / **9.53** | level 1 A 512×1×512, packed at 64 |
| dense | ×1 reads | none | | | | | root 6.29M against a 4.21M cap |
| dense | equal ratio | 62,583 | +3.29% | −19.5% | 2^30 | 6.29, 3.82, 0.91, 0.42, 0.24, 0.10 / 0.082 / 11.86 | |
| dense | `2^16` root | 61,043 | +0.74% | −21.4% | **2^29** | 9.44, 3.79, 1.02, 0.63, 0.32, 0.19 / 0.082 / 15.46 | needs 2^22 setup, twice the catalog's; none found at 2^21 |
| one-hot | catalog | 76,321 | | | 2^30 | 4.92, 0.73, 1.27, 0.40, 0.25, 0.16 / 0.066 / 7.78 | |
| one-hot | shipped | 59,603 | | −21.9% | 2^30 | 5.51, 1.49, 0.58, 0.34, 0.26 / 0.082 / 8.25 | meets the ×4 cap |
| one-hot | ×2 reads | 59,603 | +0.00% | −21.9% | 2^30 | 5.51, 1.35, 0.58, 0.34, 0.26 / 0.082 / 8.11 | level 1 B at 128 |
| one-hot | ×1 reads | none | | | | | root 5.51M against a 4.92M cap |
| one-hot | equal ratio | 60,115 | +0.86% | −21.2% | 2^30 | 5.51, 1.49, 0.28, 0.24, 0.20 / 0.082 / 7.79 | B and D at the A ring on levels 2–4 |
| fp64 | catalog | 75,062 | | | 2^28 | 3.93, 1.51, 0.72, 0.35, 0.39, 0.26 / 0.131 / 7.28 | |
| fp64 | shipped | 61,204 | | −18.5% | 2^28 | 3.93, 2.34, 0.85, 0.45, 0.52, 0.39, 0.31 / 0.131 / 8.93 | meets the ×2 and ×4 caps |
| fp64 | equal ratio | 66,264 | +8.27% | −11.7% | 2^28 | | seed only |

The one-hot root has one inner digit, and the fp64 root is its policy's L∞
root at `2^16` already, so the `2^16` root constraint applies to the dense
row alone. Where the shipped row already meets a cap, its own row is the
answer.

### Not run

- **fp64 under the ×1 cap, and the fp64 equal-ratio descent.** Each fp64
  replay re-plans the policy root: about 6 minutes, and 3.5 GB per thread.
- **The `2^16` root combined with a read cap.** No `2^16` root was found at
  the catalog's setup, and the cap only removes candidates.

## Level geometry of the candidates

Each level is listed as `d × rank × width` for A, B and D, then its digits
and radices. "inner" is the A digits, "ê" the opening digits and "ẑ" the
response digits.

**dense, ×2 reads (60,963 bytes)**

- **L0:** A 512×1×4096, B 128×1×16384, D 128×1×16384; inner 16 digits of
  radix 2^8, ê 32×2^4, ẑ 4×2^5.
- **L1:** A 512×1×512, B 64×2×5016, D 32×3×4818; ê 33×2^4, ẑ 2×2^5; packed
  at 64.
- **L2:** A 128×2×1024, B 32×3×3328, D 32×3×1664; ê 26×2^5, ẑ 2×2^5.
- **L3:** A 64×4×512, B 32×3×3696, D 32×2×924; ê 33×2^4, ẑ 2×2^5.
- **L4:** A 64×4×512, B 32×3×1664, D 32×2×416; ê 26×2^5, ẑ 2×2^5.
- **L5:** A 128×2×256, B 32×4×680, D 32×3×340; ê 17×2^8, ẑ `Direct` at 2^8.
- **Terminal:** A 64×5×256.

**dense, `2^16` root (61,043 bytes, 2^22 setup)**

- **L0:** A 512×2×4096, B 128×1×32768, D 128×1×8192; inner 8 digits of radix
  2^16, ê 32×2^4, ẑ 4×2^5.
- **L1:** A 64×7×4096, B 64×2×12558, D 32×3×3588; ê 26×2^5, ẑ 2×2^6.
- **L2:** A 64×5×1024, B 32×3×5980, D 32×3×1196.
- **L3:** A 64×5×512, B 32×3×4290, D 32×2×858.
- **L4:** A 64×4×512, B 32×3×1664, D 32×2×416.
- **L5:** A 128×2×256, B 32×4×680, D 32×3×340.
- **Terminal:** A 64×5×256.

The other candidates' full geometry is in `results/`.

## Recommendation

These variants are candidate inputs to the planner's own search
(`quang/pl2-planner-search`), not schedules to adopt directly. `variants.tsv`
lists each priced variant on one line: model bytes, setup, first-direct
capacity (from the snapshots; not recorded for the variants), setup reads per
level and in total. No prover or verifier time was measured.

On the numbers alone:

- **Adopt the dense ×2-reads shape** (pending a native proof). It costs
  +0.61% modelled bytes. It cuts total setup reads by 18% and level 1's by
  60%, keeps the catalog setup, and stays 21.6% below the catalog. Its
  level 1 takes the L∞ catalog's own A geometry, a single A row at ring
  512.
- **The one-hot ×2-reads shape is free but small:** −1.7% reads at the same
  bytes. The one-hot equal-ratio shape, at +0.86% bytes, halves the dot
  products on its three reduced levels and trims reads by 5.6%. It is at the
  edge of the bar.
- **Do not adopt the `2^16` root.** It halves root commit digits, but needs
  twice the catalog's setup, raises setup reads by 33%, and needs an `I32`
  cell store and `i64` responses that the prover lacks.
- **Do not adopt equal ratios on dense (+3.3%) or fp64 (+8.3%).**
- **No ×1 cap is reachable** on the dense or one-hot root by this search. The
  projected root's B and D images alone exceed the catalog root's reads.
