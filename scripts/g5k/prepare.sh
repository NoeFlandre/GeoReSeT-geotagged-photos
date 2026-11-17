#!/usr/bin/env bash
# Prepares the caption environment of a site, in a CPU job the dispatcher submits there:
#   ~/georeset-env/venv.tar.zst   the caption-env virtualenv (vLLM), unpacked by each worker on its node
#   ~/georeset-env/model          the model files of src/recovery/model.txt
# then writes FINGERPRINT to ~/georeset-work/READY. About 20 GB in all, under the 25 GB home quota.
#   bash georeset/scripts/g5k/prepare.sh FINGERPRINT
set -euo pipefail
FINGERPRINT="${1:?usage: prepare.sh FINGERPRINT}"
CODE="$HOME/georeset"
ENV="$HOME/georeset-env"
NEW="$ENV.new"
BUILD="/tmp/georeset-prepare-${OAR_JOB_ID:-$$}"
trap 'rm -rf "$BUILD" "$NEW"' EXIT
rm -rf "$NEW"
mkdir -p "$BUILD/bin" "$NEW" "$HOME/georeset-work"

curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$BUILD/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export UV_CACHE_DIR="$BUILD/cache" UV_PROJECT_ENVIRONMENT="$BUILD/venv" UV_PYTHON_PREFERENCE=only-system UV_LINK_MODE=copy
"$BUILD/bin/uv" sync --project "$CODE/scripts/g5k/caption-env" --frozen --python /usr/bin/python3 -q
tar -C "$BUILD" -cf - venv | zstd -q -T0 -3 -o "$NEW/venv.tar.zst"

# The model is kept when its revision did not change, so a new environment does not download it again.
read -r MODEL_REF < "$CODE/src/recovery/model.txt"
if [ "$(cat "$ENV/model.ref" 2>/dev/null)" = "$MODEL_REF" ]; then
    mv "$ENV/model" "$NEW/model"
else
    HF_TOKEN="$(cat "$HOME/.hf_token")" HF_HOME="$BUILD/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 \
        "$BUILD/venv/bin/python" -c 'import sys
from huggingface_hub import snapshot_download
repo, revision = sys.argv[1].split("@")
snapshot_download(repo, revision=revision, local_dir=sys.argv[2])' "$MODEL_REF" "$NEW/model"
fi
echo "$MODEL_REF" > "$NEW/model.ref"
rm -rf "$ENV"
mv "$NEW" "$ENV"
echo "$FINGERPRINT" > "$HOME/georeset-work/READY"
du -sh "$ENV"
