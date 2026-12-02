#!/usr/bin/env bash
# Runs one pipeline command in a Grid'5000 CPU job: python -m georeset_photos COMMAND [OPTIONS], with the embed
# dependencies (CPU torch) installed on the node's /tmp and deleted at the end. Submit it from a frontend, for
# example in the Abaca queue, which has no daytime quota:
#   oarsub -q abaca -p gpu_count=0 -l host=1,walltime=1:00 -O georeset-work/logs/%jobid%.out \
#       -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/cpu_job.sh card"
# The repository it runs is the one this script sits in (georeset/ or any other copy of it).
# Commands run this way: card, verify, landscape-score, landscape-mosaic preview|publish, mapillary-fetch,
# index-recovered, maps, origin, reshard, shape (python -m georeset_photos lists them all).
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: cpu_job.sh COMMAND [OPTIONS]" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE="/tmp/georeset-cpu-${OAR_JOB_ID:-$$}"
trap 'rm -rf "$BASE"' EXIT
mkdir -p "$BASE/bin" "$BASE/work"
curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export UV_CACHE_DIR="$BASE/uv-cache" UV_PROJECT_ENVIRONMENT="$BASE/venv" UV_LINK_MODE=copy
export UV_PYTHON_PREFERENCE=only-system HF_HOME="$BASE/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_TOKEN="$(cat "$HOME/.hf_token")" RECOVERY_ROOT="$BASE/work" PYTHONPATH="$ROOT/src"
# The card and the explorer sample need no torch: the other commands need torch and matplotlib.
case "$1" in
    card | explorer) SYNC_GROUPS=(--group "$1") ;;
    *) SYNC_GROUPS=(--group embed --group maps) ;;
esac
"$BASE/bin/uv" sync --project "$ROOT" --frozen --no-default-groups "${SYNC_GROUPS[@]}" -q
cd "$ROOT"
"$BASE/venv/bin/python" -m georeset_photos "$@"
