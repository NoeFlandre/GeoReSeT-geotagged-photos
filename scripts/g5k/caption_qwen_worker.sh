#!/usr/bin/env bash
# One Qwen3.5-9B caption job on a GPU. Arguments: SOURCE K/N BUDGET_MINUTES CODE_COMMIT [CHAIN SITE CLUSTER]
#   CHAIN is a comma-separated list of SOURCE:K/N parts still to do after this one, on the same site and cluster.
#   At start the job queues its successor (oarsub -a) with the first part of CHAIN, so one job per chain waits.
# The Qwen environment and the model (prepared once per site by prepare_qwen_model.sh) are copied to the node's
# memory, read from there, and deleted at the end. Nothing is committed by the script itself.
set -euo pipefail
SOURCE="${1:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET CODE_COMMIT [CHAIN SITE CLUSTER]}"
PART="${2:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET CODE_COMMIT [CHAIN SITE CLUSTER]}"
BUDGET="${3:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET CODE_COMMIT [CHAIN SITE CLUSTER]}"
COMMIT="${4:?usage: caption_qwen_worker.sh SOURCE K/N BUDGET CODE_COMMIT [CHAIN SITE CLUSTER]}"
CHAIN="${5:-}"
SITE="${6:-}"
CLUSTER="${7:-}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LOCAL="/tmp/georeset-qwen-$JOB"
[ "$(df --output=avail -k /tmp | tail -1)" -gt 31457280 ] || LOCAL="/dev/shm/georeset-qwen-$JOB"
MODEL="/dev/shm/georeset-qwen-model-$JOB"
trap 'rm -rf "$LOCAL" "$MODEL"' EXIT
mkdir -p "$LOCAL" "$MODEL"

# successor first, so that the chain goes on whatever happens to this job
if [ -n "$CHAIN" ] && [ -n "$SITE" ]; then
  NEXT="${CHAIN%%,*}"
  REST=""; [ "$NEXT" != "$CHAIN" ] && REST="${CHAIN#*,}"
  NEXT_SOURCE="${NEXT%%:*}"; NEXT_PART="${NEXT#*:}"
  ssh -n -o BatchMode=yes "$SITE.grid5000.fr" "cd /home/nflandre/georeset-work && oarsub -a $JOB -q abaca -l gpu=1,walltime=4:00 -p \"cluster='$CLUSTER'\" -n caption-qwen -O /home/nflandre/georeset-work/logs/%jobid%.out -E /home/nflandre/georeset-work/logs/%jobid%.err \"bash /home/nflandre/georeset/scripts/g5k/caption_qwen_worker.sh $NEXT_SOURCE $NEXT_PART 210 $COMMIT ${REST:--} $SITE $CLUSTER\"" >/dev/null 2>&1 \
    || echo "could not queue the successor of $JOB" >&2
fi

zstd -q -d -c "$HOME/georeset-qwen-env/venv.tar.zst" | tar -C "$LOCAL" -xf -
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export HF_TOKEN="$(cat "$HOME/.hf_token")" HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1
export XDG_CACHE_HOME="$LOCAL/xdg" PYTHONPATH="$HOME/georeset/src" RECOVERY_ROOT="$LOCAL/work"
export VLLM_CACHE_ROOT="$LOCAL/vllm" TORCHINDUCTOR_CACHE_DIR="$LOCAL/inductor" TRITON_CACHE_DIR="$LOCAL/triton"
"$LOCAL/venv/bin/python" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" \
    || { echo "no CUDA device of compute capability 8 or more" >&2; exit 1; }
[ -f "$HOME/georeset-qwen-model/.complete-$REVISION" ] || { echo "model not prepared on this site" >&2; exit 1; }
cp -r "$HOME/georeset-qwen-model/." "$MODEL/"
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{printf "%d", $1 / 1024}')
"$LOCAL/venv/bin/python" -m recovery caption-qwen --source "$SOURCE" --part "$PART" --budget-minutes "$BUDGET" \
    --model-dir "$MODEL" --gpu-memory-gb "$GPU_GB" --code-commit "$COMMIT" --work-dir "$LOCAL/work"
