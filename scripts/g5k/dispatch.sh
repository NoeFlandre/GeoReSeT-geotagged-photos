#!/usr/bin/env bash
# The dispatcher job: python -m georeset_photos dispatch, in an Abaca CPU job of 12 hours. It first queues its
# successor (oarsub -a), which starts when this job ends for any reason, so the dispatcher outlives its own
# walltime and crashes without anyone watching. Start the first one from the Nancy frontend:
#   bash georeset/scripts/g5k/start.sh
# The successor is cancelled when the dispatcher exits 0 (every caption is on the Hub; a CPU job then rebuilds
# the dataset card) or 4 (an older dispatcher runs), and after 5 crashes in a row within 10 minutes of their start.
set -uo pipefail
cd "$HOME"
JOB="${OAR_JOB_ID:?run as an OAR job}"
SITE="$(hostname -f | cut -d. -f2)"
WORK="$HOME/georeset-work"
FAILS="$WORK/dispatch-failures"
BASE="/tmp/georeset-dispatch-$JOB"
mkdir -p "$WORK/logs" "$BASE/bin"
trap 'rm -rf "$BASE"' EXIT
frontend() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$SITE.grid5000.fr" "$@"; }

NEXT_COMMAND="$(PYTHONPATH="$HOME/georeset/src" python3 -m georeset_photos.g5k.oar "$JOB")"
NEXT="$(frontend "$NEXT_COMMAND" | sed -n 's/^OAR_JOB_ID=//p')"
echo "dispatcher $JOB on $(hostname), successor ${NEXT:-none}: $(date)"

curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export UV_CACHE_DIR="$BASE/uv-cache" UV_PROJECT_ENVIRONMENT="$BASE/venv" UV_LINK_MODE=copy
export UV_PYTHON_PREFERENCE=only-system HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH="$HOME/georeset/src"
export HF_TOKEN="$(cat "$HOME/.hf_token")"
export CODE_COMMIT="$(cat "$HOME/georeset/COMMIT" 2>/dev/null || echo unknown)"
"$BASE/bin/uv" sync --project "$HOME/georeset" --frozen --no-default-groups -q

START=$(date +%s)
"$BASE/venv/bin/python" -m georeset_photos dispatch --site "$SITE" --job-id "$JOB" --budget-minutes 690 \
    --model lfm-embed --abaca-only --stage "$BASE/stage"
STATUS=$?
echo "dispatcher $JOB stopped with status $STATUS: $(date)"
case "$STATUS" in
    0)
        rm -f "$FAILS"
        [ -n "$NEXT" ] && frontend oardel "$NEXT"
        # Every caption is on the Hub: rebuild the dataset card with the final counts.
        frontend "oarsub -q abaca -n gcard -p gpu_count=0 -l host=1,walltime=1:00 -O georeset-work/logs/%jobid%.out -E georeset-work/logs/%jobid%.err 'bash georeset/scripts/g5k/cpu_job.sh card'"
        ;;
    4) rm -f "$FAILS"; [ -n "$NEXT" ] && frontend oardel "$NEXT" ;;
    3) rm -f "$FAILS" ;;
    *)
        if [ $(($(date +%s) - START)) -lt 600 ]; then
            COUNT=$(($(cat "$FAILS" 2>/dev/null || echo 0) + 1))
            echo "$COUNT" > "$FAILS"
            if [ "$COUNT" -ge 5 ] && [ -n "$NEXT" ]; then frontend oardel "$NEXT"; fi
        else
            rm -f "$FAILS"
        fi
        ;;
esac
exit 0
