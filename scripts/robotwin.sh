#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
root=$(cd "$(dirname "$0")/.." && pwd -P)
mode=${1:-both}
if (( $# )); then shift; fi
if [[ -f "$root/activate.sh" ]]; then source "$root/activate.sh"; fi
: "${ROBOTWIN_PATH:?Set ROBOTWIN_PATH to the RoboTwin root containing assets}"
sim=${ROBOTWIN_PYTHON:-"$root/sim-python"}
export TURBOVLA_REPO_ROOT="$root/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SIMLAB_COMMIT=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)
out="${RUN_DIR:-$root/run/${mode}_$(date +%Y%m%d_%H%M%S_%N)}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
echo "$out"
if [[ "$mode" == eval ]]; then
    "$sim" -B "$root/tools/run.py" eval --out "$out"
    export ROBOTWIN_PATH="$out/workspace" ROBOTWIN_LOG_ROOT="$out/logs" ROBOTWIN_AUTO_INSTALL_DEPS=0
    exec bash "$root/src/scripts/robotwin/evaluate.sh" "$@"
fi
"$sim" -Bu "$root/tools/run.py" "$mode" --out "$out" "$@" 2>&1 | tee "$out/run.log"
