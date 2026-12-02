#!/usr/bin/env bash
# Starts the caption dispatcher, from the Nancy frontend, unless one is already running or waiting.
#   bash georeset/scripts/g5k/start.sh
set -euo pipefail
cd "$HOME"
mkdir -p georeset-work/logs
if oarstat -u -J | python3 -c 'import json, sys; sys.exit(not any(j["name"] == "gdisp" for j in json.load(sys.stdin).values()))' 2>/dev/null; then
    echo "a dispatcher is already running or waiting:" && oarstat -u | grep gdisp
    exit 0
fi
eval "$(PYTHONPATH=georeset/src python3 -m georeset_photos.g5k.oar)"
