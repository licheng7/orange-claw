#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

KUBECTL="${KUBECTL:-kubectl}"
NAMESPACE="${NAMESPACE:-orange-claw}"
IMAGE="${IMAGE:-local/orange-channel-web-ui:latest}"
REPLICAS="${REPLICAS:-1}"
CPU_REQUEST="${CPU_REQUEST:-50m}"
CPU_LIMIT="${CPU_LIMIT:-250m}"
MEMORY_REQUEST="${MEMORY_REQUEST:-64Mi}"
MEMORY_LIMIT="${MEMORY_LIMIT:-256Mi}"

TMP_DIR=$(mktemp -d)
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

for manifest in "$SCRIPT_DIR"/k8s/*.yaml; do
  [ -f "$manifest" ] || continue
  output="$TMP_DIR/$(basename "$manifest")"
  sed \
    -e "s|__IMAGE__|$IMAGE|g" \
    -e "s|__REPLICAS__|$REPLICAS|g" \
    -e "s|__CPU_REQUEST__|$CPU_REQUEST|g" \
    -e "s|__CPU_LIMIT__|$CPU_LIMIT|g" \
    -e "s|__MEMORY_REQUEST__|$MEMORY_REQUEST|g" \
    -e "s|__MEMORY_LIMIT__|$MEMORY_LIMIT|g" \
    "$manifest" > "$output"
done

"$KUBECTL" create namespace "$NAMESPACE" --dry-run=client -o yaml | "$KUBECTL" apply -f -
"$KUBECTL" apply -n "$NAMESPACE" -f "$TMP_DIR"
