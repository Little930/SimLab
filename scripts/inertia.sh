#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0
root=$(cd "$(dirname "$0")/.." && pwd -P)
code="$root/tools/inertia"
py="$root/runtime/omnigibson/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mode=${1:---dry-run}
if (($#)); then shift; fi
stamp=$(date +%Y%m%d_%H%M%S_%N)
out="$root/runs/inertia_$stamp"
case "$mode" in
  --help|-h)
    echo "Usage: bash scripts/inertia.sh --run|--dry-run [--ids ID ...] [--physx | --inputs DIR|FILE] [--gpus 0 ...]"
    echo "       bash scripts/inertia.sh --resume|--status RUN_DIR [options]"
    echo "       bash scripts/inertia.sh --replay BATCH_DIR"
    exec python3 -B "$code/run.py" --help ;;
  --status|--resume)
    out=$(realpath -e "${1:?supply a queue directory}")
    shift
    [[ "$(dirname "$out")" == "$root/runs" && "$(basename "$out")" =~ ^inertia_[0-9]{8}_[0-9]{6}_[0-9]+$ && -f "$out/queue.json" ]] || { echo 'Invalid inertia queue' >&2; exit 2; } ;;
  --run|--dry-run) ;;
  --replay)
    [[ $# == 1 ]] || { echo "Supply one captured batch directory" >&2; exit 2; }
    batch=$(realpath -e "$1")
    [[ -f "$batch/complete.json" && -f "$batch/traces.npy" ]] || { echo 'Expected a completed 43-rig batch' >&2; exit 2; }
    out="$root/runs/inertia_replay_$stamp" ;;
  *) echo 'Use bash scripts/inertia.sh --help' >&2; exit 2 ;;
esac
export INERTIA_OUT="$out"
if [[ "$mode" == --dry-run || "$mode" == --status ]]; then
    exec python3 -B "$code/run.py" "$mode" "$@"
fi
if [[ "$mode" != --resume ]]; then mkdir "$out"; fi
echo "$out"
export TMPDIR="$out/tmp"
mkdir -p "$TMPDIR"
if [[ "$mode" == --replay ]]; then
    printf '%s\n' "$batch" > "$out/source.txt"
    cd "$out"
    "$py" -B -u "$code/solve.py" "$batch" "$out" 2>&1 | tee "$out/replay.log"
else
    python3 -B -u "$code/run.py" "$mode" "$@" 2>&1 | tee "$out/queue_$stamp.log"
fi
