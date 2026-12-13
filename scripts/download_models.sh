#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VIDEO_STUDIO_BILLABLE_AUTHORIZED:?Set only after explicit spending authorization}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
uv run modal run modal_app.py::download_models
