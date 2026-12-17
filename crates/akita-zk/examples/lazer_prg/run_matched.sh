#!/bin/bash
# Matched PRG-expansion benchmark: this example (Whiteout on Akita) against the
# LaZer toolkit's benchmark_expansion.py, on one pinned core with one thread.
#
# Usage: run_matched.sh OUT_DIR
#
# Environment:
#   AKITA_BIN   this example, built with
#               RUSTFLAGS="-C target-cpu=native" cargo build --release -p akita-zk --example lazer_prg
#   LAZER_DIR   LaZer toolkit checkout built with -DTIMING; its python/succinct_zkp
#               directory must contain oh_run.py from this directory
#   LAZER_VENV  Python virtual environment with LaZer's Python dependencies
#   ROUNDS      number of processes per size and mode (default 5)
#   CPU         core to pin every process to (default 3)
#   SIZES       log2 of the output counts (default "6 8 10 12 14 16")
#
# Rule: every process runs one untimed warm-up proof and then three timed
# proofs and verifications. A round runs every size and mode once; within a
# size, odd rounds run Whiteout clear, Whiteout ZK, LaZer ZK, LaZer clear and
# even rounds the reverse. No process is rerun or excluded. summarize.py
# takes the median of each process's three timed runs and then the median
# over processes.
set -u
OUT=${1:?usage: run_matched.sh OUT_DIR}
mkdir -p "$OUT"
ROUNDS=${ROUNDS:-5}
CPU=${CPU:-3}
SIZES=${SIZES:-"6 8 10 12 14 16"}
LOG="$OUT/run.log"

note() { echo "== r$1 $2 2^$3 $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg)" >> "$LOG"; }

akita() { # mode size round
  note "$3" "whiteout-$1" "$2"
  /usr/bin/time -v taskset -c "$CPU" env RAYON_NUM_THREADS=1 LAZER_PRG_MODE="$1" LAZER_PRG_REPS=3 \
    "$AKITA_BIN" "$2" > "$OUT/whiteout-$1-$2-r$3.log" 2>&1
  echo "   exit=$?" >> "$LOG"
}

lazer() { # zk(0|1) size round
  local mode=clear; [ "$1" = 1 ] && mode=zk
  note "$3" "lazer-$mode" "$2"
  # Four repetitions: summarize.py drops repetition 0 as the warm-up.
  ( cd "$LAZER_DIR/python/succinct_zkp" && . "$LAZER_VENV/bin/activate" \
    && LD_LIBRARY_PATH="$LAZER_DIR" PYTHONUNBUFFERED=1 \
       /usr/bin/time -v taskset -c "$CPU" python3 oh_run.py expansion $((1 << $2)) "$1" 4 ) \
    > "$OUT/lazer-$mode-$2-r$3.log" 2>&1
  echo "   exit=$?" >> "$LOG"
}

{ echo "start $(date -u +%FT%TZ) rounds=$ROUNDS cpu=$CPU sizes=$SIZES";
  echo "akita_bin sha256 $(sha256sum "$AKITA_BIN" | cut -d' ' -f1)";
  echo "lazer $(git -C "$LAZER_DIR" rev-parse HEAD 2>/dev/null)"; } >> "$LOG"

for r in $(seq 1 "$ROUNDS"); do
  for s in $SIZES; do
    if [ $((r % 2)) = 1 ]; then
      akita clear "$s" "$r"; akita zk "$s" "$r"; lazer 1 "$s" "$r"; lazer 0 "$s" "$r"
    else
      lazer 0 "$s" "$r"; lazer 1 "$s" "$r"; akita zk "$s" "$r"; akita clear "$s" "$r"
    fi
  done
done
echo "ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
