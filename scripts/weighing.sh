#!/usr/bin/env bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${RUN_ID:-}" && ! "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then echo "Invalid RUN_ID" >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd)
source "${BEHAVIOR_ACTIVATE:-$root/activate.sh}"
export IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg
export OMNIGIBSON_HEADLESS=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd "$root"
if [[ "${1:-}" == report ]]; then exec python scripts/report.py "$2"; fi
if [[ $# == 0 || "$1" == all ]]; then set -- apple joint cloth water rope sponge; fi
dir="$root/runs/${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$root/runs"
mkdir "$dir"
echo "$dir"
cp scripts/{measure.py,dispatch.py,weighing.sh} "$root/tools/weighing/digital_scale.py" "$dir/"
if [[ -f scripts/report.py ]]; then cp scripts/report.py "$dir/"; fi
cd "$dir"
mkdir tmp
export TMPDIR="$PWD/tmp"
ulimit -c 0
status=0
python -u dispatch.py "$@" || status=1
if [[ -f report.py ]]; then python report.py .; fi
exit "$status"
