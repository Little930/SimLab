#!/bin/bash
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if (($# == 0)); then echo "Usage: bash scripts/mass_com.sh [--micro] category-model [...]" >&2; exit 2; fi
for key in "$@"; do
  [[ "$key" == --micro || "$key" =~ ^[a-zA-Z0-9_]+-[a-zA-Z0-9_]+$ ]] || { echo "Invalid asset ID" >&2; exit 2; }
done
gpu=${GPU:-0}
[[ "$gpu" =~ ^[0-7]$ ]] || exit 2
id=${RUN_ID:-mass_com_$(date +%Y%m%d_%H%M%S_%N)}
[[ "$id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
out="$root/runs/$id"
umask 077
mkdir "$out"
echo "$out"
exec >"$out/worker.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
source "$root/activate.sh"
cd "$out"
mkdir tmp
export TMPDIR="$out/tmp"
export OMNIGIBSON_HEADLESS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNIGIBSON_GPU_ID=0 CUDA_DEVICE_ORDER=PCI_BUS_ID

uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]] || exit 1
export CUDA_VISIBLE_DEVICES="$uuid"
info=$(grep -l -F "$uuid" /proc/driver/nvidia/gpus/*/information)
minor=$(awk '/Device Minor:/ {print $NF}' "$info")
[[ "$minor" =~ ^[0-9]+$ ]] || exit 1
dev="/dev/nvidia$minor"
echo "AssetLab GPU $gpu: $uuid via $dev"
isolate=(bwrap --bind / / --dev /dev --dev-bind /dev/shm /dev/shm)
for node in "$dev" /dev/nvidiactl /dev/nvidia-modeset /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
  isolate+=(--dev-bind "$node" "$node")
done
[[ "$("${isolate[@]}" nvidia-smi --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]] || exit 1
exec "${isolate[@]}" python -B -u "$root/tools/mass_com/resident_com.py" "$out" "${ENVELOPE:-0.46}" "$@" --num-envs "${NUM_ENVS:-32}"
