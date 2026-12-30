#!/usr/bin/env bash
set -euo pipefail

# With no package argument, run every built-in dependency policy.
if [[ $# -eq 0 ]]; then
  for pkg in akita-error akita-projection akita-params akita-sis-estimator \
    akita-verifier akita-types akita-prover akita-cpu-backend akita-config \
    akita-schedules akita-planner akita-setup akita-zk-common akita-zk-verifier \
    akita-zk-prover akita-zk; do
    AKITA_REQUIRE_PACKAGE=1 "$0" "$pkg"
  done
  exit 0
fi

pkg="$1"
shift

# A failed metadata command or invalid package list must never count as a skip.
metadata="$(cargo metadata --offline --format-version 1 --no-deps)"
package_names="$(jq -er '
  .packages | if type == "array" and all(.[]; (.name | type) == "string")
  then .[].name else error("invalid Cargo package list") end
' <<<"$metadata")"
if ! grep -Fxq -- "$pkg" <<<"$package_names"; then
  if [[ "${AKITA_REQUIRE_PACKAGE:-0}" == 1 || "${pkg}" == akita-zk-common || "${pkg}" == akita-projection ||
        "${pkg}" == akita-zk-verifier || "${pkg}" == akita-zk-prover || "${pkg}" == akita-zk ]]; then
    echo "required package ${pkg} is missing from the workspace" >&2
    exit 1
  fi
  echo "${pkg} not present yet; skipping dependency hygiene check"
  exit 0
fi

if [ "$#" -gt 0 ]; then
  forbidden=("$@")
else
  case "${pkg}" in
    akita-error)
      forbidden=(akita-constant-time)
      ;;
    akita-projection)
      forbidden=(akita-params akita-types akita-prover akita-verifier akita-cpu-backend akita-pcs akita-setup akita-config akita-schedules akita-planner akita-constant-time)
      ;;
    akita-params)
      forbidden=(akita-types akita-prover akita-verifier akita-cpu-backend akita-pcs akita-setup akita-config akita-schedules akita-planner akita-constant-time)
      ;;
    akita-sis-estimator)
      forbidden=(akita-types)
      ;;
    akita-verifier)
      forbidden=(akita-planner akita-prover akita-cpu-backend akita-pcs akita-constant-time)
      ;;
    akita-types)
      forbidden=(akita-planner akita-config akita-prover akita-verifier akita-cpu-backend akita-setup akita-pcs akita-constant-time)
      ;;
    akita-prover)
      forbidden=(akita-planner akita-verifier akita-cpu-backend akita-setup akita-pcs)
      ;;
    akita-cpu-backend)
      forbidden=(akita-planner akita-verifier akita-setup akita-pcs)
      ;;
    akita-config)
      forbidden=(akita-planner akita-prover akita-cpu-backend akita-verifier akita-pcs)
      ;;
    akita-schedules)
      forbidden=(akita-types akita-planner akita-config akita-prover akita-cpu-backend akita-verifier akita-setup akita-pcs)
      ;;
    akita-planner)
      # `akita-planner` is offline-only. It may use `akita-config` behind its
      # catalog-generation feature, but it must never pull in protocol-layer
      # prover/verifier/setup crates.
      forbidden=(akita-prover akita-cpu-backend akita-verifier akita-setup akita-pcs)
      ;;
    akita-zk-common)
      forbidden=(akita-prover akita-verifier akita-zk-prover akita-zk-verifier akita-planner akita-setup akita-pcs akita-cpu-backend akita-constant-time)
      ;;
    akita-zk-verifier)
      forbidden=(akita-planner akita-prover akita-zk-prover akita-cpu-backend akita-pcs akita-setup akita-constant-time)
      ;;
    akita-zk-prover)
      forbidden=(akita-planner akita-verifier akita-zk-verifier akita-cpu-backend akita-setup akita-pcs)
      ;;
    akita-zk)
      forbidden=(akita-planner akita-setup akita-pcs akita-cpu-backend)
      ;;
    akita-setup)
      forbidden=(akita-verifier akita-pcs)
      ;;
    *)
      echo "no default forbidden dependency set for ${pkg}; pass forbidden packages explicitly" >&2
      exit 2
      ;;
  esac
fi

# Walk both the default-feature graph and the all-features graph so an
# opt-in feature can't sneak a forbidden crate into a downstream build.
# Verifier tests must also remain independent of the prover and PCS layers;
# otherwise test-only reverse edges can conceal a production layering error.
edge_kinds="normal"
if [[ "${pkg}" = akita-verifier || "${pkg}" = akita-zk-common || "${pkg}" = akita-zk-verifier ]]; then
  edge_kinds="normal,dev"
fi
default_tree="$(cargo tree -p "${pkg}" --edges "${edge_kinds}")"
all_features_tree="$(cargo tree -p "${pkg}" --edges "${edge_kinds}" --all-features)"

for label in default all-features; do
  case "${label}" in
    default)      tree="${default_tree}" ;;
    all-features) tree="${all_features_tree}" ;;
  esac
  for candidate in "${forbidden[@]}"; do
    if grep -qE "(^|[[:space:]])${candidate}([[:space:]]|$)" <<<"${tree}"; then
      echo "forbidden dependency found in ${pkg} (${label}): ${candidate}" >&2
      exit 1
    fi
  done
done

echo "${pkg} dependency hygiene check passed"

if [[ "${pkg}" = "akita-verifier" || "${pkg}" = "akita-types" ]]; then
  # Tests may use OS entropy. Check only production edges, including every
  # verifier-side feature with each mutually exclusive transcript backend.
  # akita-types/prover intentionally enables entropy and is not a verifier mode.
  verifier_features="$(jq -er --arg pkg "${pkg}" '
    .packages[] | select(.name == $pkg) | .features | keys
    | map(select(. != "default" and . != "prover" and (startswith("transcript-") | not)))
    | join(",")' <<<"$metadata")"
  for mode in default transcript-keccak transcript-blake2b; do
    feature_args=(--locked)
    if [[ "${mode}" != default ]]; then
      feature_args=(--locked --no-default-features --features "${verifier_features:+${verifier_features},}${mode}")
    fi
    normal_tree="$(cargo tree --color never -p "${pkg}" --edges normal --prefix none "${feature_args[@]}")"
    if grep -E '^(getrandom|chacha20) ' <<<"${normal_tree}"; then
      echo "${pkg} reaches prover entropy or ChaCha through normal edges (${mode})" >&2
      exit 1
    fi
  done
  echo "${pkg} verifier entropy closure check passed"
fi

if [ "${pkg}" = "akita-prover" ]; then
  # Kernel contracts are backend-neutral under every feature combination.
  # Keep CPU storage, resource policy, routing, and portable witness artifacts
  # out of generic source as well as out of the production dependency graph.
  if rg --line-number --glob '*.rs' \
      '\b(CpuBackend|CpuProverConsumer|ComputeBackendSetup|LevelProveStacks|ProverConsumerFactory|SetupSourceFactory|NttCacheOwnerId|PortableCommitmentHandle|PreparedCommitmentResources)\b' \
      crates/akita-prover/src; then
    echo "CPU execution or witness storage leaked into generic prover contracts" >&2
    exit 1
  fi
  if rg --line-number --glob '*.rs' '\b(PackedSignedDigits|PackedNegativeBinary|read_portable|import_encoded)\b' crates/akita-prover/src; then
    echo "backend transfer readers or codecs leaked into generic prover code" >&2
    exit 1
  fi
fi

if [ "${pkg}" = "akita-verifier" ]; then
  # Spongefish's `yolocrypto` feature exposes raw sponge state for prover-side
  # nonce search. Only prover features may enable it, so the verifier's
  # production graph must not, under default or all features. Dev edges are
  # excluded because verifier tests use the prover-side transcript.
  for feature_args in "" "--all-features"; do
    # shellcheck disable=SC2086
    spongefish_features="$(cargo tree -p "${pkg}" --edges normal,build,features --invert spongefish ${feature_args})"
    if grep -q 'spongefish feature "yolocrypto"' <<<"${spongefish_features}"; then
      echo "akita-verifier enables spongefish/yolocrypto (${feature_args:-default features})" >&2
      grep -B2 -A8 'yolocrypto' <<<"${spongefish_features}" >&2
      exit 1
    fi
  done
  echo "akita-verifier spongefish feature check passed"
fi

if [[ "${pkg}" == akita-zk-common || "${pkg}" == akita-projection || "${pkg}" == akita-zk-verifier ]]; then
  for mode in default all-features; do
    feature_args=(--locked)
    if [[ "${mode}" = all-features ]]; then
      feature_args+=(--all-features)
    fi
    normal_tree="$(cargo tree --color never -p "${pkg}" --edges normal --prefix none "${feature_args[@]}")"
    if grep -E '^(getrandom|chacha20) ' <<<"${normal_tree}"; then
      echo "${pkg} reaches prover entropy or ChaCha through normal edges (${mode})" >&2
      exit 1
    fi
    feature_tree="$(cargo tree --color never -p "${pkg}" --edges normal,build,features "${feature_args[@]}")"
    if grep -E '(spongefish feature "yolocrypto"|jolt-transcript feature "prover-grinding"|jolt-zk feature "(prover|masking-prover|blindfold)")' <<<"${feature_tree}"; then
      echo "${pkg} enables a prover-only feature (${mode})" >&2
      exit 1
    fi
  done
  echo "${pkg} verifier entropy and prover feature checks passed"
fi
