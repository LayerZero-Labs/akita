# Matched comparison with the LaZer toolkit

This example proves the statement of the LaZer toolkit's
`python/succinct_zkp/benchmark_expansion.py` (with `output_in_witness = True`)
with Akita, in the clear and with Whiteout zero knowledge. The Whiteout paper
compares it with LaZer on the same statement, at $2^6$ to $2^{16}$ outputs.

| File | Contents |
|---|---|
| `main.rs` | statement, witness check, clear proving and timing |
| `matrix.rs`, `witness.rs` | LaZer's public matrices and the expansion witness |
| `sumcheck.rs` | the sumcheck for the expansion relation |
| `zk.rs` | the same proof with Whiteout zero knowledge |
| `run_matched.sh` | runs both systems on one pinned core |
| `summarize.py` | turns the logs into the paper's table |
| `lazer/oh_run.py` | runs one LaZer benchmark case and prints its timings |
| `lazer/*.patch` | the timing-only changes to the LaZer build |

## Build

Build this example from the Akita repository root:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release -p akita-zk --example lazer_prg
```

The binary is `target/release/examples/lazer_prg`. `LAZER_PRG_MODE` selects
`clear`, `zk` or `both`; `LAZER_PRG_REPS` sets the number of timed runs, which
follow one untimed warm-up proof. Each run prints one `BENCH_JSON` line with
the medians of its timed runs.

Build LaZer from <https://github.com/lazer-crypto/lazer> at commit `51baa16`
(submodule `src/labrados` at `18b6814`):

1. Apply `lazer/makefile-timing.patch` in the LaZer root. It adds
   `-DTIMING -DTIMING_DEPTH=8` to `LABRADOR_CFLAGS`, which makes Labrador print
   its timing tree.
2. Apply `lazer/labrados-phase-profiler.patch` in `src/labrados`. It records
   the time of each prover and verifier phase with `clock_gettime` and prints
   the totals after each proof. It changes no computation.
3. Run `make all` in the root, then `make` in `python` and in
   `python/succinct_zkp`, as LaZer's README describes.
4. Copy `lazer/oh_run.py` into `python/succinct_zkp`.

## Run

```sh
AKITA_BIN=target/release/examples/lazer_prg LAZER_DIR=/path/to/lazer \
LAZER_VENV=/path/to/venv ./run_matched.sh OUT_DIR
python3 -I summarize.py OUT_DIR --json OUT_DIR/summary.json
```

`run_matched.sh` runs five processes per size and mode, all on one core with
one thread. Every process runs one untimed warm-up proof and three timed
proofs and verifications. No process is rerun or excluded. `summarize.py`
takes the median of each process's timed runs and reports the median over
processes, with the smallest and largest process medians.

Before the first proof, `LAZER_PRG_TRACE=path` checks this example's witness
against a trace written by LaZer's `expand_internal`.

At $2^6$ outputs the example also flips one bit of the witness. It asserts
that the clear verifier rejects a proof of the false witness, that the
zero-knowledge prover refuses it or the verifier rejects the proof, and that
the zero-knowledge verifier rejects an honest proof checked against the
commitment to the false witness.
