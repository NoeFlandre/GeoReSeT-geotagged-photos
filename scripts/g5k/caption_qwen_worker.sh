#!/usr/bin/env bash
# One Qwen3.5-9B caption job on a GPU: unpacks the Qwen environment on the node, copies the model snapshot into
# memory, then captions one part of a source with python -m recovery caption-qwen. Submit it from a frontend where
# ~/georeset-qwen-env/venv.tar.zst exists (see build_qwen_env.sh), for example:
#   oarsub -q abaca -l gpu=1,walltime=2:30 -p "cluster='vercors17'" -n caption-qwen -O georeset-work/logs/%jobid%.out \
#       -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/caption_qwen_worker.sh mapillary 0/16 120 <commit>"
set -euo pipefail
SOURCE="${1:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET_MINUTES CODE_COMMIT}"
PART="${2:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET_MINUTES CODE_COMMIT}"
BUDGET="${3:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET_MINUTES CODE_COMMIT}"
COMMIT="${4:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET_MINUTES CODE_COMMIT}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LOCAL="/tmp/georeset-qwen-$JOB"
[ "$(df --output=avail -k /tmp | tail -1)" -gt 31457280 ] || LOCAL="/dev/shm/georeset-qwen-$JOB"
MODEL="$HOME/georeset-qwen-model"  # downloaded once per site by prepare_qwen_model.sh
trap 'rm -rf "$LOCAL"' EXIT
mkdir -p "$LOCAL"

zstd -q -d -c "$HOME/georeset-qwen-env/venv.tar.zst" | tar -C "$LOCAL" -xf -
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_TOKEN="$(cat "$HOME/.hf_token")" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export XDG_CACHE_HOME="$LOCAL/xdg" PYTHONPATH="$HOME/georeset/src" RECOVERY_ROOT="$LOCAL/work"
export VLLM_CACHE_ROOT="$LOCAL/vllm" TORCHINDUCTOR_CACHE_DIR="$LOCAL/inductor" TRITON_CACHE_DIR="$LOCAL/triton"
"$LOCAL/venv/bin/python" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" \
    || { echo "no CUDA device of compute capability 8 or more" >&2; exit 1; }
[ -f "$MODEL/.complete-$REVISION" ] || { echo "model not prepared on this site: run prepare_qwen_model.sh" >&2; exit 1; }
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{printf "%d", $1 / 1024}')
"$LOCAL/venv/bin/python" -m recovery caption-qwen --source "$SOURCE" --part "$PART" --budget-minutes "$BUDGET" \
    --model-dir "$MODEL" --gpu-memory-gb "$GPU_GB" --code-commit "$COMMIT" --work-dir "$LOCAL/work"
