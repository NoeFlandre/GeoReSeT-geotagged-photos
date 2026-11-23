#!/usr/bin/env bash
# Builds the Qwen caption environment (vLLM nightly, transformers, pillow, pyarrow, huggingface_hub) and packs it
# to ~/georeset-qwen-env/venv.tar.zst, for the Qwen caption GPU jobs. Run it as an OAR CPU job, once per site:
#   oarsub -q abaca -l gpu=1,walltime=1:30 -p "cluster='vercors17'" -O georeset-work/logs/%jobid%.out \
#       -E georeset-work/logs/%jobid%.err "bash georeset/scripts/g5k/build_qwen_env.sh"
# Run it on a GPU node: --torch-backend=auto picks the CUDA build that matches the node's driver, and the
# build fails unless torch sees a GPU afterwards.
set -euo pipefail
JOB="${OAR_JOB_ID:?run as an OAR job}"
ENV="$HOME/georeset-qwen-env"
BASE="/tmp/georeset-qwen-build-$JOB"
trap 'rm -rf "$BASE"' EXIT
mkdir -p "$ENV" "$BASE/bin"
curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$BASE/bin:$PATH" UV_CACHE_DIR="$BASE/cache" UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-system
uv venv -q --python 3.13 "$BASE/venv"
VIRTUAL_ENV="$BASE/venv" uv pip install -q --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly \
    vllm transformers pillow pyarrow huggingface_hub
"$BASE/venv/bin/python" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "torch cannot see a GPU: build it on a GPU node" >&2; exit 1; }
tar -C "$BASE" -cf - venv | zstd -q -T0 -o "$ENV/venv.tar.zst.partial"
mv "$ENV/venv.tar.zst.partial" "$ENV/venv.tar.zst"
echo "built $ENV/venv.tar.zst"
