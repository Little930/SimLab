# Source in Bash. Keep the policy environment separate from the simulator.
export EXPERIMENT_ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")"
export RLC_HOME="$EXPERIMENT_ROOT/runtime/rlc"
export RLC_REPO="$EXPERIMENT_ROOT/rlc-vla"
export RLC_MODEL="$EXPERIMENT_ROOT/models/behavior2026_vla"
export UV_PROJECT_ENVIRONMENT="$RLC_HOME" UV_NO_SYNC=1 UV_CACHE_DIR="$EXPERIMENT_ROOT/runs/_cache/rlc/cache/uv"
source "$RLC_HOME/bin/activate" || return 1
export PATH="$EXPERIMENT_ROOT/runtime/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export B1K_REPO="$EXPERIMENT_ROOT/BEHAVIOR-1K"
export PYTHONPATH="$RLC_REPO/src:$RLC_REPO/openpi/src:$RLC_REPO/openpi/packages/openpi-client/src:$B1K_REPO/OmniGibson:$B1K_REPO/bddl3:$B1K_REPO/joylo"
export OMNIGIBSON_DATA_PATH="${OMNIGIBSON_DATA_PATH:-$B1K_REPO/datasets}"
export OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID
export XDG_CACHE_HOME="$EXPERIMENT_ROOT/runs/_cache/rlc/cache" HF_HOME="$EXPERIMENT_ROOT/runs/_cache/rlc/cache/hf" TMPDIR="$EXPERIMENT_ROOT/runs/_cache/rlc/tmp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
cd "$RLC_REPO" || return 1
