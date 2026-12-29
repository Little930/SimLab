#!/bin/bash
set -eo pipefail
root=$(realpath "$(dirname "$0")/../..")
here=$(cd "$(dirname "$0")" && pwd)
source "$root/activate.sh"
cd "$2"
mkdir -p tmp cache
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1
umask 077
export OMNIGIBSON_HEADLESS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNIGIBSON_GPU_ID=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
gpu=$1; shift
[[ "$gpu" =~ ^[0-7]$ ]] || exit 1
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
exec "${isolate[@]}" python -B -u "$here/capture.py" "$@"
