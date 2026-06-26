#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd)

IMAGE_REGISTRY="${IMAGE_REGISTRY:-local}"
IMAGE_NAME="${IMAGE_NAME:-orange-channel-web-ui}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
IMAGE="${IMAGE_REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}"
DOCKERFILE="${DOCKERFILE:-$SCRIPT_DIR/Dockerfile}"
PLATFORM="${PLATFORM:-}"
PUSH_IMAGE="${PUSH_IMAGE:-false}"

build_args=""
if [ -n "$PLATFORM" ]; then
  build_args="--platform $PLATFORM"
fi

echo "Building $IMAGE"
# shellcheck disable=SC2086
docker build $build_args -f "$DOCKERFILE" -t "$IMAGE" "$PROJECT_ROOT"

if [ "$PUSH_IMAGE" = "true" ]; then
  docker push "$IMAGE"
fi

echo "$IMAGE"
