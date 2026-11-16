#!/usr/bin/env bash
# Gemma 4 E4B captions on Grid'5000. Modes:
#   prepare  CPU job, once per site: the caption-env venv and the model files, on the shared home ($HOME).
#   pilot    GPU job: the first photos of each source into $HOME/georeset-caption-pilot (local files, no upload),
#            then 50 per source with a small first budget, to test that cut captions are generated again.
#   work     GPU job, submitted by g5k-dispatch (scripts/g5k/caption.dispatch.yaml): WORK_KEY is the source,
#            SHARD_INDEX / SHARD_COUNT its part. Captions go to the Hub; the job stops after 40 minutes.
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
    trap 'rm -rf "$WORK"' EXIT
    export RECOVERY_ROOT="$WORK/recovery" VLLM_CACHE_ROOT="$WORK/vllm"
    # The FlashInfer sampler needs nvcc to compile its kernels, which the nodes lack; vLLM falls back to torch.
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export TORCHINDUCTOR_CACHE_DIR="$WORK/inductor" XDG_CACHE_HOME="$WORK/xdg" PYTHONPATH="$REPO/src"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
}

case "$MODE" in
    prepare) prepare ;;
    pilot)
        job
        COMMIT="$(git -C "$REPO" rev-parse HEAD)"
        "$PY" -m recovery caption --pilot "$HOME/georeset-caption-pilot" --per-source 400 \
            --max-new-tokens 1024 --code-commit "$COMMIT"
        # The same path with a budget too small for most captions: every cut caption must be generated again.
        "$PY" -m recovery caption --pilot "$HOME/georeset-caption-pilot-retry" --per-source 50 \
            --max-new-tokens 128 --code-commit "$COMMIT"
        ;;
    work)
        job
        "$PY" -m recovery caption --source "${WORK_KEY:?set by g5k-dispatch}" \
            --part "${SHARD_INDEX:?}/${SHARD_COUNT:?}" --budget-minutes 40 \
            --code-commit "$(git -C "$REPO" rev-parse HEAD)"
        ;;
    *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
