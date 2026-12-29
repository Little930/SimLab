#!/bin/bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
here="$root/tools/friction"
export PYTHONDONTWRITEBYTECODE=1
exec python3 -B "$here/entry.py" "$root" "$@"
