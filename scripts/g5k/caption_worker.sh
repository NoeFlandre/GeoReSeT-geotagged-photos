#!/usr/bin/env bash
# One caption worker: a one-GPU job the dispatcher submits. Unpacks the caption environment of the model on the
# node, copies the model into memory, and captions shards of the site's queue until the queue stays empty or
# BUDGET_MINUTES pass (python -m georeset_photos caption). Everything it writes on the node is deleted at the end.
#   bash georeset/scripts/g5k/caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL
set -euo pipefail
BUDGET="${1:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL}"
COMMIT="${2:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL}"
NAME="${3:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
# The site folders of the model (georeset_photos/g5k/models.py): its virtualenv and its model files.
read -r VENV MODEL_FOLDER _ _ COMMAND ARG < <(PYTHONPATH="$HOME/georeset/src" python3 -m georeset_photos.g5k.models "$NAME")
ENV="$HOME/$VENV"
# The virtualenv (about 9 GB) goes to the node's disk when it has 30 GB free, to memory otherwise.
LOCAL="/tmp/georeset-$JOB"
[ "$(df --output=avail -k /tmp | tail -1)" -gt 31457280 ] || LOCAL="/dev/shm/georeset-venv-$JOB"
MODEL="/dev/shm/georeset-model-$JOB"
trap 'rm -rf "$LOCAL" "$MODEL"' EXIT
mkdir -p "$LOCAL" "$MODEL"

zstd -q -d -c "$ENV/venv.tar.zst" | tar -C "$LOCAL" -xf -
cp -r "$HOME/$MODEL_FOLDER/." "$MODEL/"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{printf "%d", $1 / 1024}')

export HF_TOKEN="$(cat "$HOME/.hf_token")" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export VLLM_CACHE_ROOT="$LOCAL/vllm" TORCHINDUCTOR_CACHE_DIR="$LOCAL/inductor" TRITON_CACHE_DIR="$LOCAL/triton"
export XDG_CACHE_HOME="$LOCAL/xdg" PYTHONPATH="$HOME/georeset/src"
# The FlashInfer sampler compiles its kernels with nvcc, which the nodes lack; vLLM falls back to torch.
export VLLM_USE_FLASHINFER_SAMPLER=0
"$LOCAL/venv/bin/python" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" \
    || { echo "no CUDA device of compute capability 8 or more" >&2; exit 1; }
EXTRA=""
[ "$COMMAND" = "caption" ] && EXTRA="--gpu-memory-gb $GPU_GB --code-commit $COMMIT"
"$LOCAL/venv/bin/python" -m georeset_photos "$COMMAND" --work-dir "$HOME/georeset-work" --job "$JOB" --model "$ARG" \
    --model-dir "$MODEL" --budget-minutes "$BUDGET" $EXTRA
