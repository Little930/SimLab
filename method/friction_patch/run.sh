#!/usr/bin/env bash
# Use the selected build only in this process tree, in the activated BEHAVIOR 2026 environment.
set -euo pipefail
if (( $# < 2 )); then echo "usage: $0 BUILD_DIRECTORY COMMAND [ARGS...]" >&2; exit 2; fi
out=$(realpath "$1")
shift
root=$(realpath "$(dirname "$0")/../..")
sys=$root/runtime/behavior/lib/python3.11/site-packages/isaacsim/extscache/omni.physx.foundation-107.3.26+107.3.3.lx64.r.cp311.u353/bin/libPhysXGpu_64.so
lib="$out/bin/bin/linux.x86_64/profile/libPhysXGpu_64.so"
case $(cat "$out/mode") in baseline|no_floor) ;; *) echo "Unknown build" >&2; exit 1;; esac
echo "c79411ebb67351828aeb1c48d5ebdcc9fbb5dc9f7dc8c96f8178999a59b9c6a9  $sys" | sha256sum --check --status || { echo "Unexpected Isaac Sim library" >&2; exit 1; }
[[ $(sha256sum "$lib") == "$(cat "$out/library.sha256")" ]] || { echo "Build checksum mismatch" >&2; exit 1; }
echo "PhysX GPU $(cat "$out/mode") from $out" >&2
exec bwrap --bind / / --dev-bind /dev /dev --ro-bind "$lib" "$sys" -- "$@"
