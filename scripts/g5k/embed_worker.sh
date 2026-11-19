#!/usr/bin/env bash
# One embedding job on a GPU: unpacks the caption environment on the node (CUDA torch, transformers, pyarrow),
# then embeds one part of a source with python -m recovery embed, on the GPU, in bfloat16. Submit it on a site
# where the caption environment is prepared (~/georeset-env), from its frontend, for example:
#   oarsub -q abaca -l gpu=1,walltime=4:00 -p "cluster='musa'" -n embed-gpu -O georeset-work/logs/%jobid%.out \
#       -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/embed_worker.sh mapillary 0/8 180"
# The environment and the model are deleted at the end. Nothing is committed by the script itself.
set -euo pipefail
SOURCE="${1:?usage: embed_worker.sh SOURCE K/N BUDGET_MINUTES}"
PART="${2:?usage: embed_worker.sh SOURCE K/N BUDGET_MINUTES}"
BUDGET="${3:?usage: embed_worker.sh SOURCE K/N BUDGET_MINUTES}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
# The virtualenv (about 9 GB) goes to the node's disk when it has 30 GB free, to memory otherwise.
LOCAL="/tmp/georeset-embed-$JOB"
[ "$(df --output=avail -k /tmp | tail -1)" -gt 31457280 ] || LOCAL="/dev/shm/georeset-embed-$JOB"
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL"

zstd -q -d -c "$HOME/georeset-env/venv.tar.zst" | tar -C "$LOCAL" -xf -
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_TOKEN="$(cat "$HOME/.hf_token")" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export XDG_CACHE_HOME="$LOCAL/xdg" PYTHONPATH="$HOME/georeset/src" RECOVERY_ROOT="$LOCAL/work"
# A CPU fallback would be far too slow, and bfloat16 needs Ampere or newer (compute capability 8 or more):
# stop unless torch sees such a GPU.
"$LOCAL/venv/bin/python" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" \
    || { echo "no CUDA device of compute capability 8 or more" >&2; exit 1; }
"$LOCAL/venv/bin/python" -m recovery embed --source "$SOURCE" --part "$PART" --budget-minutes "$BUDGET"
