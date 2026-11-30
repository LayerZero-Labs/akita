#!/usr/bin/env bash
# Complete experimental binary grouped opening; never part of default tests.
set -euo pipefail
cd "$(dirname "$0")/.."

log_carriers=22
shape=binary-and-prime-claims
field=p128
geometry=wide-c-v1
dev_protocol=0
plan_only=0
while (($#)); do
  case "$1" in
    --log-carriers) log_carriers="${2:?missing log-carriers}"; shift 2 ;;
    --shape) shape="${2:?missing shape}"; shift 2 ;;
    --field) field="${2:?missing field}"; shift 2 ;;
    --geometry) geometry="${2:?missing geometry}"; shift 2 ;;
    --dev-protocol) dev_protocol=1; shift ;;
    --plan-only) plan_only=1; shift ;;
    --help|-h)
      echo 'Usage: scripts/binary-full-size.sh --log-carriers 10|18..28 --shape binary-claim|binary-and-prime-claims|binary-and-prime-claims-plus-ordinary [--field p128|p64] [--geometry wide-c-v1|c256|c512|c1024] [--dev-protocol] [--plan-only] (above 26: p128 binary-claim on wide-c-v1 only)'
      exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$log_carriers" in 10|18|19|20|21|22|23|24|25|26|27|28) ;; *) echo 'log-carriers must be 10 or 18 through 28' >&2; exit 2 ;; esac
case "$shape" in binary-claim|binary-and-prime-claims|binary-and-prime-claims-plus-ordinary) ;; *) echo "unknown shape: $shape" >&2; exit 2 ;; esac
case "$field" in p128|p64) ;; *) echo 'field must be p128 or p64' >&2; exit 2 ;; esac
: "${CARGO_TARGET_DIR:?use the supplied CARGO_TARGET_DIR}"
features=parallel,binary-measurements,transcript-blake2b,logging-transcript
if ((dev_protocol)); then features+=,dev-protocol; fi
echo "measurement_commit=$(git rev-parse HEAD)"
if [[ -n "$(git status --porcelain)" ]]; then
  echo 'measurement_tree=dirty'
else
  echo 'measurement_tree=clean'
fi
echo "measurement_host=$(uname -sm)"
echo "measurement_load_before_build=$(uptime)"
rtk cargo build --release -p akita-pcs --example binary_full_size --no-default-features --features "$features"
echo "measurement_load_before_run=$(uptime)"
fixture_dir=$(mktemp -d "$PWD/.binary-full-size.XXXXXX")
trap 'rm -rf "$fixture_dir"' EXIT
if ((plan_only)); then
  "$CARGO_TARGET_DIR/release/examples/binary_full_size" \
    --log-carriers "$log_carriers" --shape "$shape" --field "$field" --geometry "$geometry" --fixture "$fixture_dir" --phase plan
  exit
fi
"$CARGO_TARGET_DIR/release/examples/binary_full_size" \
  --log-carriers "$log_carriers" --shape "$shape" --field "$field" --geometry "$geometry" --fixture "$fixture_dir" --phase prove | tee "$fixture_dir/prover.log"
"$CARGO_TARGET_DIR/release/examples/binary_full_size" \
  --log-carriers "$log_carriers" --shape "$shape" --field "$field" --geometry "$geometry" --fixture "$fixture_dir" --phase verify
echo "measurement_load_after_run=$(uptime)"
