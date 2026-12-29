#!/usr/bin/env bash
set -eo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
usage() {
    echo 'Usage: method/inertia_patch/run.sh [category-model ...] [--file list.txt] [-- COMMAND ...]'
    echo 'Without COMMAND, export overrides under ~/experiment/runs/. No implicit model list.'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# == 0 ]]; then usage >&2; exit 2; fi
assets=()
if [[ $1 == --only ]]; then
    [[ $# -ge 2 ]] || { usage >&2; exit 2; }
    assets+=("$2")
    shift 2
else
    while [[ $# -gt 0 && $1 != -- ]]; do assets+=("$1"); shift; done
fi
if [[ ${1:-} == -- ]]; then
    shift
    [[ $# -gt 0 ]] || { usage >&2; exit 2; }
fi
data=$(realpath -e "${OMNIGIBSON_DATA_PATH:-$here/../../BEHAVIOR-1K/datasets}")
if [[ -n ${OMNIGIBSON_DATA_PATH:-} && $(realpath -m "$OMNIGIBSON_DATA_PATH") != "$data" ]]; then
    echo "Unexpected OMNIGIBSON_DATA_PATH" >&2
    exit 2
fi
run=$(realpath "$here/../../runs")
parent=$(realpath -e "${VLA_BUILD_PARENT:-$run}")
[[ "$parent" == "$run" || "$parent" == "$run/"* ]] || exit 2
out=$(mktemp -d "$parent/inertia_patch_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Output: $out" >&2
keep=0
cleanup() {
    rm -rf -- "$out/tmp" "$out/mounts"
    if [[ $keep == 0 ]]; then rm -rf -- "$out/objects"; fi
}
trap cleanup EXIT
mkdir "$out/tmp"
(
    source "$here/../../activate.sh"
    export TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
    export PATCH_DATA="$data" PATCH_OUT="$out"
    isaac="$CONDA_PREFIX/lib/python3.11/site-packages/isaacsim"
    usd=("$isaac"/extscache/omni.usd.libs-*)
    export PYTHONPATH="${usd[0]}:$PYTHONPATH"
    export LD_LIBRARY_PATH="${usd[0]}/bin:$isaac/kit:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    python -B "$here/build.py" "${assets[@]}"
) >&2
if [[ $# == 0 ]]; then
    keep=1
elif [[ -s $out/mounts ]]; then
    bwrap --dev-bind / / --args 3 --setenv B1K_INERTIA_PATCH "$out/report.json" -- "$@" 3<"$out/mounts"
else
    B1K_INERTIA_PATCH="$out/report.json" "$@"
fi
