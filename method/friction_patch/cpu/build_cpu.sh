#!/usr/bin/env bash
# Run in a private, versioned runs/ tree on the Linux build host.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
project=$(realpath "$here/../../..")
archive=$(realpath -e "${1:-$here/omni.tar.gz}")
compat=ce3cd3b1ea2c5fe74fc7f44b883487165d7325503af0a2ddbe9f70361449bd57
echo "$compat  $here/kit_compat.patch" | sha256sum -c -
sha=d0ab8ca8d732a2584d5ec522ac948dac2f13c96227f5e8df2c87038b03bc090a
patch_sha=245dbeab134882ff3d966ec7b2d4090660670b0cc4c2ce4e33f8191b4c089145
installed=03fbf17e6f0dc3f9006c8c00aa0ca572a72fd69498874df6dd900dac726c9909
kit=107.3.3+isaac.229672.69cbf6ad.gl
name=libomni.physx.plugin.so
sys="$project/runtime/behavior/lib/python3.11/site-packages/isaacsim/extscache/omni.physx-107.3.26+107.3.3.lx64.r.cp311.u353/bin/$name"
[[ "$(uname -m)" == x86_64 ]]
printf '%s  %s\n' "$installed" "$sys" "$sha" "$archive" "$patch_sha" "$here/cpu_no_floor.patch" | sha256sum -c -
for x in gcc-11 g++-11 make cmake patch git python3 readelf; do command -v "$x"; done
out=$(mktemp -d "$project/runs/physx_cpu_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")
echo "$out"
cd "$out"
exec > build.log 2>&1
trap 'rc=$?; echo "$rc" >status; date -Is' EXIT
echo $$ > pid
export TMPDIR="$out/tmp" PM_PACKAGES_ROOT="$out/packman" XDG_CACHE_HOME="$out/cache"
export CC=gcc-11 CXX=g++-11 PYTHONDONTWRITEBYTECODE=1
export PHYSICS_BUILD_SHA=09ff24f3279b735e672ff27b155cbf49f6296f4d
export PHYSICS_BUILD_BRANCH=107.3-omni-and-physx-5.6.1 PHYSICS_BUILD_DATE=Oct-21-2025 PHYSICS_BUILD_VERSION=107.3.0-oss
mkdir -p "$TMPDIR" "$PM_PACKAGES_ROOT" "$XDG_CACHE_HOME"
tar --no-same-owner -xzf "$archive" --strip-components=1
test -f physx/source/lowleveldynamics/src/DyTGSContactPrep.cpp
test -f omni/extensions/runtime/source/omni.physx/plugins/OmniPhysX.cpp
patch -p1 -F0 <"$here/kit_compat.patch"
patch -p1 -F0 <"$here/cpu_no_floor.patch"
grep -Fq '107.3.0+feature.199947.b0a86421.gl' omni/deps/kit-sdk-target-deps.packman.xml
sed -i "s/107.3.0+feature.199947.b0a86421.gl/$kit/" omni/deps/kit-sdk-target-deps.packman.xml
# Build host libraries with the full SDK layout without building an unrelated GPU solver.
cmake -S physx/compiler/public -B sdk -DPHYSX_ROOT_DIR="$out/physx" \
  -DTARGET_BUILD_PLATFORM=linux -DCMAKE_BUILD_TYPE=checked -DPX_GENERATE_GPU_PROJECTS=OFF \
  -DCMAKE_CXX_FLAGS=-UDISABLE_CUDA_PHYSX -DPX_GENERATE_STATIC_LIBRARIES=ON \
  -DPX_BUILDPVDRUNTIME=ON -DPX_OUTPUT_LIB_DIR="$out/physx" -DPX_OUTPUT_BIN_DIR="$out/physx" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
grep -q -- '-UDISABLE_CUDA_PHYSX' sdk/sdk_source_bin/CMakeFiles/PhysX.dir/flags.make
lib="$out/physx/bin/linux.x86_64/checked"

mode=no_floor
mkdir "$mode"
echo "$mode SDK"; date -Is
cmake --build sdk -j "${JOBS:-4}"
(cd "$lib"; for f in *_static.a libPVDRuntime.so; do
  [[ -f "$f" ]] || continue
  [[ -e "${f%.*}_64.${f##*.}" ]] || ln -s "$f" "${f%.*}_64.${f##*.}"
done)
sha256sum "$lib/libPhysX_static_64.a" > "$mode/sdk.sha256"
echo "$mode plugin"; date -Is

(cd omni && ./build.sh -g -r --devphysx --no-symbols)
[[ "$(realpath omni/_build/target-deps/physx)" == "$out/physx" ]]
[[ "$(realpath omni/_build/target-deps/kit_sdk_release)" == *"$kit.manylinux_2_35_x86_64.release" ]]
mapfile -t mk < <(find omni/_compiler -mindepth 2 -maxdepth 2 -type f -name Makefile)
[[ ${#mk[@]} == 1 ]]
make_dir=$(dirname "${mk[0]}")
cfg=$(sed -nE 's/^[[:space:]]*ifeq[[:space:]]*\(\$\(config\),[[:space:]]*(release[^)]*)\).*/\1/p' "${mk[0]}" | grep -E '^release(_x86_64|_x64)?$' | head -1)
[[ $cfg == release* ]]
make -C "$make_dir" -j "${PLUGIN_JOBS:-2}" config="$cfg" omni.physx.plugin
mapfile -t plugins < <(find omni/_build -type f -path "*/release/extsPhysics/omni.physx/bin/$name")
[[ ${#plugins[@]} == 1 ]]
mv "${plugins[0]}" "$mode/$name"
readelf -d "$mode/$name" >"$mode/dynamic.txt"
sha256sum "$mode/$name" > "$mode/plugin.sha256"
printf '%s  %s\n' "$installed" "$sys" | sha256sum -c -
python3 -B - "$installed" "$sha" "$patch_sha" "$kit" "$compat" "$mode" <<'PY'
import json, sys
from pathlib import Path

installed, source, patch, kit, compat, mode = sys.argv[1:]
p = Path(mode)
info = dict(
    kit=kit, mode=mode, installed_sha256=installed, source_sha256=source,
    patch_sha256=patch, compat_sha256=compat,
    sha256=(p / "plugin.sha256").read_text().split()[0],
    sdk_sha256=(p / "sdk.sha256").read_text().split()[0],
)
if info["sha256"] == installed:
    raise SystemExit("Unexpected unmodified CPU plugin")
(p / "build.json").write_text(json.dumps(info, indent=2) + "\n")
PY
echo 'Built no_floor CPU plugin. Isaac Sim validation outstanding.'
