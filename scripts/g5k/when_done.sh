#!/usr/bin/env bash
# Waits until the OAR jobs listed in $1 (space-separated ids) have all ended, then runs the rest of the command
# line. Every id must be running or waiting when this starts, so a mistyped id stops it instead of running early.
#   bash georeset/scripts/g5k/when_done.sh "7000001 7000002" bash georeset/scripts/g5k/cpu_job.sh index-recovered
set -uo pipefail
IDS="${1:?usage: when_done.sh \"JOB IDS\" COMMAND...}"
shift
for id in $IDS; do
    oarstat -j "$id" 2>/dev/null | grep -q " [WRLH] " || { echo "job $id is not running or waiting" >&2; exit 1; }
done
for id in $IDS; do
    while oarstat -j "$id" 2>/dev/null | grep -q " [WRLH] "; do sleep 60; done
done
"$@"
