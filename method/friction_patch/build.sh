#!/usr/bin/env bash
# Isaac Sim 5.1 (omni.physx 107.3.26, sm_86 or sm_89)
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:-baseline}
case $mode in baseline|no_floor) ;; *) echo "usage: $0 [baseline|no_floor] [source.tar.gz]" >&2; exit 2;; esac
archive=${2:-}
devices=${VLA_BUILD_GPUS:-${GPU:-0}}
caps=$(nvidia-smi -i "$devices" --query-gpu=compute_cap --format=csv,noheader,nounits | LC_ALL=C sort -u)
case "$caps" in
  8.6|8.9) arch=${caps/./} ;;
  *) echo "Expected one supported GPU architecture (8.6 or 8.9) for $devices, got: $caps" >&2; exit 2 ;;
esac
if [[ -n "$archive" ]]; then archive=$(realpath "$archive"); fi
root=$(realpath "$here/../..")
parent=$(realpath -e "${VLA_BUILD_PARENT:-$root/runs}")
[[ "$parent" == "$root/runs" || "$parent" == "$root/runs/"* ]] || { echo "Build output must be under runs/" >&2; exit 1; }
out=$(mktemp -d "$parent/physx_${mode}_XXXXXXXX")
cd "$out"
out=$(pwd -P)
echo "$out"
exec >build.log 2>&1
echo "Selected GPUs $devices, CUDA target sm_$arch"
if [[ -n "$archive" ]]; then
  case $(sha256sum "$archive" | cut -d' ' -f1) in
    d0ab8ca8d732a2584d5ec522ac948dac2f13c96227f5e8df2c87038b03bc090a|ad03533523d2f38a79ae440c33f5ab147cf063e895ef796cc33a4d099298c406) ;;
    *) echo "Unknown source archive" >&2; exit 1;;
  esac
  tar -xzf "$archive" --strip-components=1 PhysX-107.3-omni-and-physx-5.6.1/physx
else
  # Never patch, configure or compile in the reference source tree.
  cp -a --reflink=auto "$root/physx" ./physx
fi
[[ -z $(find physx -type l -print -quit) ]] || exit 1
find physx -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >source.sha256
echo "176a471de5b47fc012561acb1a3a8c2ae415215dc72b01277c61ccdf331e0bea  source.sha256" | sha256sum -c -
# Match this host's CPU plugin layout (PxcNpThreadContext::mLocalChangeTouch at 0x5e38).
h=physx/include/geomutils/PxContactBuffer.h
grep -q 'MAX_CONTACTS = 256;' "$h"
sed -i 's/MAX_CONTACTS = 256;/MAX_CONTACTS = 255;/' "$h"
if [[ $mode == no_floor ]]; then
  git apply --check "$here/no_floor.patch"
  git apply "$here/no_floor.patch"
  if grep -q minNormalForce physx/source/gpusolver/src/CUDA/solver.cuh; then exit 1; fi
fi
export PATH=$root/runtime/cuda-12.8/bin:$PATH TMPDIR="$out"
export CC=/usr/bin/gcc-9 CXX=/usr/bin/g++-9
gpu_cmake=physx/source/compiler/cmakegpu/CMakeLists.txt
sed -i -E "s/GENERATE_ARCH_CODE_LIST\\(SASS \".*\" PTX \".*\"\\)/GENERATE_ARCH_CODE_LIST(SASS \"$arch\" PTX \"$arch\")/;s/ -t0 / -t2 /" "$gpu_cmake"
grep -Fq "GENERATE_ARCH_CODE_LIST(SASS \"$arch\" PTX \"$arch\")" "$gpu_cmake"
cmake -S physx/compiler/public -B build -DPHYSX_ROOT_DIR="$out/physx" -DTARGET_BUILD_PLATFORM=linux -DCMAKE_BUILD_TYPE=profile -DPX_GENERATE_GPU_PROJECTS_ONLY=ON -DPX_GENERATE_GPU_PROJECTS=ON -DPX_GENERATE_STATIC_LIBRARIES=ON -DPX_OUTPUT_LIB_DIR="$out/bin" -DPX_OUTPUT_BIN_DIR="$out/bin" -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-9 -DCMAKE_CUDA_COMPILER=$root/runtime/cuda-12.8/bin/nvcc
flags=build/sdk_gpu_source_bin/CMakeFiles/PhysXGpu.dir/flags.make
mapfile -t opts < <(sed -n 's/^CXX_\(INCLUDES\|DEFINES\) = //p' "$flags" | tr ' ' '\n' | grep '^-')
"$CXX" -x c++ -std=c++14 -fsyntax-only -Wno-invalid-offsetof "${opts[@]}" - <<'CPP'
#include "PxcNpThreadContext.h"
using namespace physx;
static_assert(sizeof(PxContactPoint)==80,"Unexpected contact point format");
static_assert(sizeof(PxContactBuffer)==20416,"Unexpected contact buffer format");
static_assert(__builtin_offsetof(PxcNpThreadContext,mMaxPatches)==0x5e0c,"Thread ABI mismatch");
static_assert(__builtin_offsetof(PxcNpThreadContext,mMaterialManager)+sizeof(void*)==0x5e38,"Bitmap ABI mismatch");
CPP
cmake --build build --target PhysXGpu -j 10
cd build/sdk_gpu_source_bin
sed 's/libPhysXGpu\.so/libPhysXGpu_64.so/g' CMakeFiles/PhysXGpu.dir/link.txt >relink.sh
bash relink.sh
lib="$out/bin/bin/linux.x86_64/profile/libPhysXGpu_64.so"
readelf -d "$lib" | grep 'SONAME.*libPhysXGpu_64.so'
echo "$lib"
echo "$mode" >"$out/mode"
sha256sum "$lib" >"$out/library.sha256"
