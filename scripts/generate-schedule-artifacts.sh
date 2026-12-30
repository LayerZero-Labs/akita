#!/usr/bin/env bash

# Regenerate the checked-in schedule artifacts.
#
# With `--dev` as the first argument, regenerate the dev-only set in
# `artifacts/schedules-dev`, priced for the `dev-protocol` wire
# format. With `--projected-l2`, regenerate the projected-L2 set in
# `artifacts/schedules-projected-l2`, priced for the current wire format.
# Otherwise regenerate `artifacts/schedules`.
#
# Extension seam: projected L2 norm check (#538), the `--projected-l2` set.

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel 2>/dev/null)"
if [ -z "$repo_root" ]; then
    echo "error: must be run inside a git repository" >&2
    exit 2
fi

cd "$repo_root"

planner_features="catalog-gen"
artifact_dir="artifacts/schedules"
artifact_set=()
if [ "${1:-}" = "--dev" ]; then
    shift
    planner_features="catalog-gen,dev-protocol"
    artifact_dir="artifacts/schedules-dev"
elif [ "${1:-}" = "--projected-l2" ]; then
    shift
    planner_features="catalog-gen,projected-l2"
    artifact_dir="artifacts/schedules-projected-l2"
    artifact_set=(--artifact-set projected-l2)
fi
for arg in "$@"; do
    if [ "$arg" = "--check-catalog" ]; then
        planner_features="$planner_features,catalog-check"
        break
    fi
done

cargo run --release -p akita-planner --features "$planner_features" --bin gen_schedule_artifacts -- \
    "$artifact_dir" ${artifact_set[@]+"${artifact_set[@]}"} "$@"
