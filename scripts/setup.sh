#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
command -v uv >/dev/null || { echo "Install uv first: brew install uv"; exit 1; }
command -v ffmpeg >/dev/null || { echo "Install FFmpeg first: brew install ffmpeg"; exit 1; }
uv sync --extra dev
uv run video-studio validate --manifest input/production_manifest.json
uv run video-studio doctor
echo "Local setup complete. Modal authentication and volume creation are separate one-time steps."
