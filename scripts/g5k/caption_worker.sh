#!/usr/bin/env bash
# One caption worker: a one-GPU job the dispatcher submits. Unpacks the site's caption environment on the
# node, copies the model into memory, and captions shards of the site's queue until the queue stays empty or
# BUDGET_MINUTES pass (python -m recovery caption). Everything it writes on the node is deleted at the end.
#   bash georeset/scripts/g5k/caption_worker.sh BUDGET_MINUTES CODE_COMMIT
set -euo pipefail
BUDGET="${1:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT}"
COMMIT="${2:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
ENV="$HOME/georeset-env"
# The virtualenv (about 9 GB) goes to the node's disk when it has 30 GB free, to memory otherwise.
LOCAL="/tmp/georeset-$JOB"
[ "$(df --output=avail -k /tmp | tail -1)" -gt 31457280 ] || LOCAL="/dev/shm/georeset-venv-$JOB"
MODEL="/dev/shm/georeset-model-$JOB"
trap 'rm -rf "$LOCAL" "$MODEL"' EXIT
mkdir -p "$LOCAL" "$MODEL"

zstd -q -d -c "$ENV/venv.tar.zst" | tar -C "$LOCAL" -xf -
cp -r "$ENV/model/." "$MODEL/"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{printf "%d", $1 / 1024}')

export HF_TOKEN="$(cat "$HOME/.hf_token")" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export VLLM_CACHE_ROOT="$LOCAL/vllm" TORCHINDUCTOR_CACHE_DIR="$LOCAL/inductor" TRITON_CACHE_DIR="$LOCAL/triton"
export XDG_CACHE_HOME="$LOCAL/xdg" PYTHONPATH="$HOME/georeset/src"
# The FlashInfer sampler compiles its kernels with nvcc, which the nodes lack; vLLM falls back to torch.
export VLLM_USE_FLASHINFER_SAMPLER=0
"$LOCAL/venv/bin/python" -m recovery caption --work-dir "$HOME/georeset-work" --job "$JOB" \
    --model-dir "$MODEL" --gpu-memory-gb "$GPU_GB" --budget-minutes "$BUDGET" --code-commit "$COMMIT"
