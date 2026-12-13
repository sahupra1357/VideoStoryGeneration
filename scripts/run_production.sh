#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
manifest="${1:-input/production_manifest.json}"
mode="${2:-economy}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv run video-studio validate --manifest "$manifest"
uv run video-studio estimate --manifest "$manifest" --mode "$mode"
uv run video-studio produce --manifest "$manifest" --mode "$mode"
