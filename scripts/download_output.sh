#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project="${1:?Usage: scripts/download_output.sh PROJECT_ID}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv run video-studio download --project "$project"
