set -eo pipefail
root=$(realpath "$(dirname "$0")/../..")
umask 077
ulimit -c 0
here=$(dirname "$0")
out=$1
gpu=$2
py="$root/runtime/omnigibson/bin/python"
shift 2
source "$root/activate.sh"
cd "$out"
mkdir -p tmp
export TMPDIR="$out/tmp"
export OMNIGIBSON_HEADLESS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNIGIBSON_GPU_ID=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]] || exit 1
export CUDA_VISIBLE_DEVICES="$uuid"
info=$(grep -l -F "$uuid" /proc/driver/nvidia/gpus/*/information)
minor=$(awk '/Device Minor:/ {print $NF}' "$info")
[[ "$minor" =~ ^[0-9]+$ ]] || exit 1
dev="/dev/nvidia$minor"
isolate=(bwrap --bind / / --dev /dev --dev-bind /dev/shm /dev/shm)
for node in "$dev" /dev/nvidiactl /dev/nvidia-modeset /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
  isolate+=(--dev-bind "$node" "$node")
done
[[ "$("${isolate[@]}" nvidia-smi --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]] || exit 1
echo "GPU $gpu: $uuid" >worker.log
"${isolate[@]}" python -B -u "$here/capture.py" "$@" >>worker.log 2>&1
test -s reference.json
exec "$py" -B "$here/reduce.py" "$out" "$out"
