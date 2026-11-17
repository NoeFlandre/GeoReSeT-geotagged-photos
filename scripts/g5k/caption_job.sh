#!/usr/bin/env bash
# Gemma 4 E4B captions on Grid'5000. Modes:
#   prepare  CPU job, once per site: the caption-env venv and the model files, on the shared home ($HOME).
#   pilot    GPU job: 400 photos per source (about 2,000) with prompt PILOT_PROMPT (default caption-v2), into
#            $HOME/georeset-caption-pilot-<prompt> (local files, no upload).
#   work     GPU job, submitted by g5k-dispatch (scripts/g5k/caption.dispatch.yaml): WORK_KEY is the source,
#            SHARD_INDEX / SHARD_COUNT its part, PROMPT_VERSION the prompt. Captions go to the Hub; the job stops
#            after 40 minutes.
set -euo pipefail
MODE="${1:?usage: caption_job.sh prepare|pilot|work}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_DIR="$REPO/scripts/g5k/caption-env"
PY="$ENV_DIR/.venv/bin/python"
export HF_HOME="$HOME/.cache/georeset-hf" UV_CACHE_DIR="$HOME/.cache/georeset-uv" UV_LINK_MODE=copy
export HF_TOKEN="$(cat "$HOME/.hf_token")"
export PATH="$HOME/.local/bin:$PATH"

prepare() {
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.11.32/install.sh \
        | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
    uv sync --project "$ENV_DIR" --frozen
    PYTHONPATH="$REPO/src" "$PY" -c "import recovery.caption as c; from huggingface_hub import snapshot_download; snapshot_download(c.MODEL, revision=c.MODEL_REVISION)"
}

# Per-job scratch on the node: deleted when the job ends. Caches of vLLM and torch stay there too.
job() {
    WORK="/tmp/georeset-caption-${OAR_JOB_ID:-$$}"
    mkdir -p "$WORK"
    HFDIR="/dev/shm/georeset-hf-${OAR_JOB_ID:-$$}"
    trap 'rm -rf "$WORK" "$HFDIR"' EXIT
    export RECOVERY_ROOT="$WORK/recovery" VLLM_CACHE_ROOT="$WORK/vllm"
    # The FlashInfer sampler needs nvcc to compile its kernels, which the nodes lack; vLLM falls back to torch.
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export TORCHINDUCTOR_CACHE_DIR="$WORK/inductor" XDG_CACHE_HOME="$WORK/xdg" PYTHONPATH="$REPO/src"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    # The model comes from the Hub into memory (/dev/shm): reading it from the shared home took 15-20 minutes a job,
    # and the node's disk is too small for it. Deleted when the job ends.
    export HF_HOME="$HFDIR"
    PYTHONPATH="$REPO/src" "$PY" -c "import recovery.caption as c; from huggingface_hub import snapshot_download; snapshot_download(c.MODEL, revision=c.MODEL_REVISION)"
}

case "$MODE" in
    prepare) prepare ;;
    pilot)
        job
        PROMPT="${PILOT_PROMPT:-caption-v2}"
        "$PY" -m recovery caption --pilot "$HOME/georeset-caption-pilot-$PROMPT" --per-source 400 \
            --prompt-version "$PROMPT" --max-new-tokens 1024 --code-commit "$(git -C "$REPO" rev-parse HEAD)"
        ;;
    work)
        job
        "$PY" -m recovery caption --source "${WORK_KEY:?set by g5k-dispatch}" \
            --part "${SHARD_INDEX:?}/${SHARD_COUNT:?}" --budget-minutes 40 \
            --prompt-version "${PROMPT_VERSION:?set by g5k-dispatch}" \
            --code-commit "$(git -C "$REPO" rev-parse HEAD)"
        ;;
    *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
