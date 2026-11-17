#!/usr/bin/env bash
# g5k-dispatch's `pending` command for the captions: prints the work items as JSON. Runs in the dispatcher job,
# whose environment is in $DISPATCH_SCRATCH (deleted with that job).
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="${DISPATCH_SCRATCH:?run by g5k-dispatch}/georeset"
export UV_CACHE_DIR="$ROOT/uv-cache" UV_PROJECT_ENVIRONMENT="$ROOT/venv" UV_LINK_MODE=copy
export PYTHONPATH="$SRC/src"
export HF_TOKEN="$(cat "$HOME/.hf_token")"
UV="${DISPATCH_UV:?run by g5k-dispatch}"
"$UV" run --project "$SRC" --frozen --no-dev --quiet python -m recovery caption-pending
