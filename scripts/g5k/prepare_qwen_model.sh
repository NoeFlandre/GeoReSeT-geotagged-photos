#!/usr/bin/env bash
# Downloads the Qwen3.5-9B snapshot once into ~/georeset-qwen-model on this site, so that every caption job reads
# the local copy instead of pulling 18 GB from the Hub. Run it as an OAR CPU job, once per site:
#   oarsub -q abaca -p gpu_count=0 -l host=1,walltime=1:00 -O georeset-work/logs/%jobid%.out \
#       -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/prepare_qwen_model.sh"
set -euo pipefail
REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DEST="$HOME/georeset-qwen-model"
[ -f "$DEST/.complete-$REVISION" ] && { echo "already there: $DEST"; exit 0; }
mkdir -p "$DEST"
curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin-prep" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$HOME/.local/bin-prep:$PATH" UV_CACHE_DIR="/tmp/uv-prep-$OAR_JOB_ID"
HF_TOKEN="$(cat "$HOME/.hf_token")" uvx --from huggingface_hub hf download Qwen/Qwen3.5-9B --revision "$REVISION" --local-dir "$DEST"
touch "$DEST/.complete-$REVISION"
rm -rf "$UV_CACHE_DIR"
echo "downloaded to $DEST"
