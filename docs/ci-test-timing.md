# CI test timing

Design spec: [`specs/archive/2026-Q3/ci-test-timing.md`](../specs/archive/2026-Q3/ci-test-timing.md).

Every pull request run of the workspace test pass gets an upserted timing comment (marker `<!-- akita-ci-test-timing -->`) showing run wall time vs a main baseline and per-test outliers from the nextest JUnit output. A pull request runs the pass only when it carries the `run-full-tests` label. The merge queue runs it before every merge into `main`, and `nightly-full-tests.yml` runs it each night on the heads of `main` and `dev` that have no passing run yet.

## How CI runs tests

- **`test`** in `.github/workflows/full-tests.yml` runs the workspace nextest merge gate (`--profile ci --cargo-profile ci-test`). One job on the large runner compiles and runs the whole suite: compilation dominates the job, so shards would each repeat it. The runner's CPU also takes the AVX-512 paths that the kernels select at runtime. `Full tests gate` is the required status check.
- **Generic CI and Jolt smoke jobs** load tracked external schedule artifacts at runtime.
- **`test-schedule-artifact-drift`** regenerates the schedules that default builds load. It writes every family artifact to a temporary directory and rejects any byte difference from `artifacts/schedules/`.
- **`test-dev-protocol-drift`** does the same for `artifacts/schedules-dev/`, the set for the dev protocol.
- **`test-projected-l2-drift`** does the same for `artifacts/schedules-projected-l2/`, the projected-L2 schedule set (`projected-l2` feature), and also runs the generator's tests, the set's trusted-artifact guard, the planner's set-family tests, and `catalog_security --check` on the set. It has a 50-minute timeout; the 64-bit row's every-level search took 534 s on the CI runner, and 917 s on one thread of a four-core machine running two other planner jobs (`projected_l2_replay --search fp64-dense 26`).
- **`test-dev-protocol`** in `.github/workflows/full-tests.yml` runs the same nextest command as `test` with `dev-protocol` on, under the same policy and gate. It uploads no timing artifacts.
- **`test-timing`** merges the JUnit output into `summary.json` (schema v2, single pass `ci`) and uploads artifact `ci-test-timing-data`. The comment compares against the latest successful merge queue run into `main`.

## Local repro

Copy the `Run tests` invocation from `.github/workflows/full-tests.yml`, then check the report scripts:

```bash
python3 -m unittest discover -s scripts/tests -p "test_ci_test_timing_report.py"
```

For timing artifact layout and renderer trust boundary, see the spec linked above.
