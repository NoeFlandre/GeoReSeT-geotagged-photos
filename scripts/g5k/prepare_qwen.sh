#!/usr/bin/env bash
# Checks the Qwen caption environment of a site, in a CPU job the dispatcher submits there. The environment is
# built once on a GPU node (build_qwen_env.sh) and the model copied once (prepare_qwen_model.sh); this only checks
# that both are there, then writes FINGERPRINT to ~/georeset-work/READY. It downloads and builds nothing.
#   bash georeset/scripts/g5k/prepare_qwen.sh FINGERPRINT
set -euo pipefail
FINGERPRINT="${1:?usage: prepare_qwen.sh FINGERPRINT}"
REVISION="$(grep -oP 'QWEN_REVISION = "\K[0-9a-f]+' "$HOME/georeset/src/recovery/caption.py")"
[ -f "$HOME/georeset-qwen-env/venv.tar.zst" ] || { echo "no Qwen environment on this site" >&2; exit 1; }
[ -f "$HOME/georeset-qwen-model/.complete-$REVISION" ] || { echo "no Qwen model on this site" >&2; exit 1; }
mkdir -p "$HOME/georeset-work"
echo "$FINGERPRINT" > "$HOME/georeset-work/READY"
